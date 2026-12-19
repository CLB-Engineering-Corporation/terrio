// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Benchmarks GeoTIFF eager (`open_raster`) and lazy (`LazyRaster::read_window`) decoding across
//! `DEFLATE+Pred3` Float32 DEM, `ZSTD+Pred3` Float32 DEM, and `DEFLATE+Pred2` 3-band chunky RGB,
//! comparing `TERRIO_SIMD=scalar` vs runtime AVX2 on the same binary with 0-bit pixel parity.
//!
//! Usage:
//!   cargo run --release --example geotiff_read_bench -- [--size 4096] [--iters 3] [--threads 1]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use terrio::raster::RasterData;
use terrio::{DataType, LazyRaster, Raster, RasterConfig, RasterDataset, RasterWriteOptions, Window, WindowOptions};

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn raster_data_hash(data: &RasterData) -> u64 {
    match data {
        RasterData::U8(v) => fnv1a64(v),
        RasterData::F32(v) => {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &x in v {
                for b in x.to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            h
        }
        other => fnv1a64(&other.to_f64_vec().iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()),
    }
}

fn make_dem_f32(size: usize) -> RasterDataset {
    let mut rng = 0x517c_c1b7_2722_0a95u64;
    let mut data = Vec::with_capacity(size * size);
    let half = size as f32 * 0.5;
    for r in 0..size {
        for c in 0..size {
            let dy = r as f32 - half;
            let dx = c as f32 - half;
            if r % 97 == 0 && c % 13 == 0 {
                data.push(-9999.0);
            } else {
                let elev = 120.0 + 40.0 * (dx * 0.008).sin() + 30.0 * (dy * 0.006).cos();
                let noise = ((xorshift64(&mut rng) & 0xFFFF) as f32 / 65535.0 - 0.5) * 4.0;
                data.push(elev + noise);
            }
        }
    }
    let cfg = RasterConfig { cols: size, rows: size, bands: 1, data_type: DataType::F32, nodata: -9999.0, ..Default::default() };
    RasterDataset::new(Raster::from_data_native(cfg, RasterData::F32(data)).expect("valid DEM"), true)
}

fn make_rgb_u8(size: usize) -> RasterDataset {
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let pixels = size * size;
    let mut data = Vec::with_capacity(3 * pixels);
    for b in 0..3usize {
        for i in 0..pixels {
            let r = i / size;
            let c = i % size;
            let base = ((r * 3 + c * 5 + b * 41) & 0xFF) as u8;
            let jitter = (xorshift64(&mut rng) & 0x1F) as u8;
            data.push(base.wrapping_add(jitter));
        }
    }
    let cfg = RasterConfig { cols: size, rows: size, bands: 3, data_type: DataType::U8, ..Default::default() };
    RasterDataset::new(Raster::from_data_native(cfg, RasterData::U8(data)).expect("valid RGB"), false)
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let m = samples.len() / 2;
    if samples.len() % 2 == 1 { samples[m] } else { 0.5 * (samples[m - 1] + samples[m]) }
}

fn bench_open(name: &str, path: &Path, iters: usize) -> (String, f64, u64) {
    let p = path.to_str().expect("utf8 path");
    let warm = terrio::open_raster(p).expect("open_raster warmup");
    let hash = raster_data_hash(&warm.raster.data);
    drop(warm);
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let ds = terrio::open_raster(p).expect("open_raster");
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(raster_data_hash(&ds.raster.data), hash);
    }
    (name.to_string(), median_ms(times), hash)
}

fn bench_lazy(name: &str, path: &Path, size: usize, iters: usize) -> (String, f64, u64) {
    let p = path.to_str().expect("utf8 path");
    let mut lazy = LazyRaster::open(p).expect("LazyRaster::open");
    let win = Window::full(size, size);
    let opts = WindowOptions::default();
    let warm = lazy.read_window(win, &opts).expect("lazy warmup");
    let hash = raster_data_hash(&warm.raster.data);
    drop(warm);
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let ds = lazy.read_window(win, &opts).expect("lazy read");
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(raster_data_hash(&ds.raster.data), hash);
    }
    (name.to_string(), median_ms(times), hash)
}

fn run_worker(dir: &Path, size: usize, iters: usize) {
    terrio::block_cache::set_max_bytes(0);
    let dem_def = dir.join("dem_deflate_p3.tif");
    let dem_zst = dir.join("dem_zstd_p3.tif");
    let rgb_def = dir.join("rgb_deflate_p2.tif");

    for (name, ms, hash) in [
        bench_open("open_dem_f32_deflate_p3", &dem_def, iters),
        bench_lazy("lazy_dem_f32_deflate_p3", &dem_def, size, iters),
        bench_open("open_dem_f32_zstd_p3", &dem_zst, iters),
        bench_lazy("lazy_dem_f32_zstd_p3", &dem_zst, size, iters),
        bench_open("open_rgb_u8x3_deflate_p2", &rgb_def, iters),
        bench_lazy("lazy_rgb_u8x3_deflate_p2", &rgb_def, size, iters),
    ] {
        println!("RESULT {name} {ms:.4} {hash:016x}");
    }
}

fn parse_results(stdout: &str) -> Vec<(String, f64, String)> {
    let mut rows = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<_> = line.split_whitespace().collect();
        if parts.first() == Some(&"RESULT") && parts.len() == 4 {
            let ms: f64 = parts[2].parse().expect("valid ms");
            rows.push((parts[1].to_string(), ms, parts[3].to_string()));
        }
    }
    rows
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut size = 4096usize;
    let mut iters = 3usize;
    let mut threads: Option<usize> = None;
    let mut worker_dir: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--size" => {
                i += 1;
                size = args[i].parse().expect("--size expects integer");
                assert!(size > 0, "--size must be > 0");
            }
            "--iters" => {
                i += 1;
                iters = args[i].parse().expect("--iters expects integer");
                assert!(iters > 0, "--iters must be > 0");
            }
            "--threads" => {
                i += 1;
                let t: usize = args[i].parse().expect("--threads expects integer");
                assert!(t > 0, "--threads must be > 0");
                threads = Some(t);
            }
            "--worker-dir" => {
                i += 1;
                worker_dir = Some(PathBuf::from(&args[i]));
            }
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }

    if let Some(dir) = worker_dir {
        run_worker(&dir, size, iters);
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let dem = make_dem_f32(size);
    let rgb = make_rgb_u8(size);

    let write_case = |ds: &RasterDataset, fname: &str, comp: &str, pred: &str| {
        let p = tmp.path().join(fname);
        let opts = RasterWriteOptions {
            compression: Some(comp.into()),
            tile_size: Some(256),
            creation_options: vec![("PREDICTOR".into(), pred.into())],
            ..Default::default()
        };
        terrio::write_raster_dataset(ds, p.to_str().expect("utf8"), &opts).expect("write fixture");
    };
    write_case(&dem, "dem_deflate_p3.tif", "DEFLATE", "3");
    write_case(&dem, "dem_zstd_p3.tif", "ZSTD", "3");
    write_case(&rgb, "rgb_deflate_p2.tif", "DEFLATE", "2");
    drop((dem, rgb));

    let exe = std::env::current_exe().expect("current_exe");
    let run_child = |mode: &str| {
        let mut cmd = Command::new(&exe);
        cmd.args(["--worker-dir", tmp.path().to_str().expect("utf8 tempdir"), "--size", &size.to_string(), "--iters", &iters.to_string()])
            .env("TERRIO_SIMD", mode);
        if let Some(t) = threads {
            cmd.env("RAYON_NUM_THREADS", t.to_string());
        }
        let out = cmd.output().expect("spawn worker");
        if !out.status.success() {
            panic!("worker {mode} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        }
        parse_results(&String::from_utf8_lossy(&out.stdout))
    };

    let scalar_rows = run_child("scalar");
    let avx2_rows = run_child("avx2");
    let avx2_map: BTreeMap<String, (f64, String)> = avx2_rows.into_iter().map(|(k, ms, h)| (k, (ms, h))).collect();

    println!(
        "=== Terrio GeoTIFF Read Benchmark (size={size}x{size}, threads={}, iters={iters}) ===",
        threads.map_or_else(|| "default".into(), |t| t.to_string())
    );
    println!("{:<28} {:>11} {:>11} {:>9} {:>10}", "Workload", "Scalar(ms)", "AVX2(ms)", "Speedup", "Parity");
    for (name, s_ms, s_hash) in &scalar_rows {
        let (a_ms, a_hash) = avx2_map.get(name).expect("matching AVX2 row");
        assert_eq!(s_hash, a_hash, "hash mismatch for {name}: scalar={s_hash} avx2={a_hash}");
        println!("{name:<28} {s_ms:>11.3} {a_ms:>11.3} {:>8.2}x {:>10}", s_ms / a_ms, "0-BIT");
    }
}
