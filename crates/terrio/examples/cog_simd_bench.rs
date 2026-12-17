// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//! Micro-benchmarks for TIFF Predictor 2/3 encode and end-to-end COG write benchmarks
//! (ZSTD + Predictor 2/3 + masked AVERAGE / BILINEAR overviews), comparing `TERRIO_SIMD=scalar`
//! vs runtime-dispatched AVX2 on the same binary and asserting byte-identical decoded base and
//! overview pixels (P7).
//!
//! Usage:
//!   cargo run --release --example cog_simd_bench -- [--size 4096] [--iters 3] [--threads 1]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use terrio::formats::RasterDriver;
use terrio::memory::write_raster_bytes;
use terrio::raster::RasterData;
use terrio::{DataType, LazyRaster, Raster, RasterConfig, RasterDataset, RasterWriteOptions, TileEncoder, Window, WindowOptions};

const NODATA_F32: f32 = -9999.0;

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

fn raster_data_bytes(data: &RasterData) -> Vec<u8> {
    match data {
        RasterData::U8(v) => v.clone(),
        RasterData::U16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        RasterData::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        RasterData::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        other => other.to_f64_vec().iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

fn make_dem_f32(size: usize) -> RasterDataset {
    let mut rng = 0x517c_c1b7_2722_0a95u64;
    let mut data = Vec::with_capacity(size * size);
    let half = size as f32 * 0.5;
    let hole_r2 = (size as f32 * 0.14).powi(2);
    for r in 0..size {
        for c in 0..size {
            let dy = r as f32 - half;
            let dx = c as f32 - half;
            if dx * dx + dy * dy < hole_r2 || (r % 97 == 0 && c % 13 == 0) {
                data.push(NODATA_F32);
            } else if r == 7 && c % 11 == 0 {
                // Exercise signed-zero parity under masked overview resampling.
                data.push(-0.0);
            } else {
                let elev = 120.0 + 40.0 * (dx * 0.008).sin() + 30.0 * (dy * 0.006).cos();
                let noise = ((xorshift64(&mut rng) & 0xFFFF) as f32 / 65535.0 - 0.5) * 4.0;
                data.push(elev + noise);
            }
        }
    }
    let cfg = RasterConfig { cols: size, rows: size, bands: 1, data_type: DataType::F32, nodata: NODATA_F32 as f64, ..Default::default() };
    RasterDataset::new(Raster::from_data_native(cfg, RasterData::F32(data)).expect("valid f32 DEM"), true)
}

fn make_rgb_u8(size: usize) -> RasterDataset {
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let pixels = size * size;
    let mut data = Vec::with_capacity(3 * pixels);
    for band in 0..3usize {
        for i in 0..pixels {
            let r = i / size;
            let c = i % size;
            let base = ((r * 3 + c * 5 + band * 41) & 0xFF) as u8;
            let jitter = (xorshift64(&mut rng) & 0x1F) as u8;
            data.push(base.wrapping_add(jitter));
        }
    }
    let cfg = RasterConfig { cols: size, rows: size, bands: 3, data_type: DataType::U8, ..Default::default() };
    RasterDataset::new(Raster::from_data_native(cfg, RasterData::U8(data)).expect("valid 3xByte raster"), false)
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn bench_predictor_case(
    name: &str,
    predictor: u16,
    width: usize,
    height: usize,
    stride: usize,
    size: usize,
    iters: usize,
) -> (String, f64, u64) {
    let row_samples = width * stride;
    let total_bytes = height * row_samples * size;
    let mut rng = 0xa5a5_5a5a_1234_5678u64 ^ ((predictor as u64) << 32) ^ (size as u64) ^ ((stride as u64) << 8);
    let mut src = vec![0u8; total_bytes];
    for chunk in src.as_chunks_mut::<8>().0 {
        *chunk = xorshift64(&mut rng).to_le_bytes();
    }
    let mut work = vec![0u8; total_bytes];

    // Warmup
    work.copy_from_slice(&src);
    TileEncoder::bench_apply_predictor(&mut work, predictor, row_samples, stride, size);
    let hash = fnv1a64(&work);

    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        work.copy_from_slice(&src);
        let t0 = Instant::now();
        TileEncoder::bench_apply_predictor(&mut work, predictor, row_samples, stride, size);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    (name.to_string(), median_ms(times), hash)
}

fn bench_cog_write(
    name: &str,
    ds: &RasterDataset,
    predictor: &str,
    resampling: &str,
    iters: usize,
    dump_path: Option<&Path>,
) -> (String, f64, u64) {
    let opts = RasterWriteOptions {
        driver: Some(RasterDriver::Cog),
        compression: Some("ZSTD".into()),
        tile_size: Some(512),
        creation_options: vec![("PREDICTOR".into(), predictor.into()), ("OVERVIEW_RESAMPLING".into(), resampling.into())],
        ..Default::default()
    };

    // Warmup & capture reference output bytes.
    let bytes = write_raster_bytes(ds, "bench.tif", &opts).expect("COG write failed");
    let hash = fnv1a64(&bytes);
    if let Some(p) = dump_path {
        std::fs::write(p, &bytes).expect("failed to write dump COG");
    }

    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = write_raster_bytes(ds, "bench.tif", &opts).expect("COG write failed");
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(out.len(), bytes.len());
    }
    (name.to_string(), median_ms(times), hash)
}

fn run_worker(mode: &str, cog_size: usize, pred_iters: usize, cog_iters: usize, dump_dir: Option<&Path>) {
    let enabled = TileEncoder::bench_avx2_enabled();
    println!("MODE {mode} avx2_active={enabled}");

    let pred_cases: [(&str, u16, usize, usize, usize, usize); 8] = [
        ("pred2_u8x3_512x512", 2, 512, 512, 3, 1),
        ("pred2_u16_512x512", 2, 512, 512, 1, 2),
        ("pred2_u32_512x512", 2, 512, 512, 1, 4),
        ("pred3_f32_512x512", 3, 512, 512, 1, 4),
        ("pred2_u8x3_4096x4096", 2, 4096, 4096, 3, 1),
        ("pred2_u16_4096x4096", 2, 4096, 4096, 1, 2),
        ("pred2_u32_4096x4096", 2, 4096, 4096, 1, 4),
        ("pred3_f32_4096x4096", 3, 4096, 4096, 1, 4),
    ];

    for (name, pred, w, h, stride, size) in pred_cases {
        let iters = if w == 512 { pred_iters } else { (pred_iters / 3).max(3) };
        let (k, ms, hash) = bench_predictor_case(name, pred, w, h, stride, size, iters);
        println!("RESULT {k} {ms:.4} {hash:016x}");
    }

    let dem = make_dem_f32(cog_size);
    let rgb = make_rgb_u8(cog_size);

    let cog_cases: [(&str, &RasterDataset, &str, &str); 3] = [
        ("cog_zstd_pred3_f32_nodata_average", &dem, "3", "AVERAGE"),
        ("cog_zstd_pred3_f32_nodata_bilinear", &dem, "3", "BILINEAR"),
        ("cog_zstd_pred2_3xbyte_average", &rgb, "2", "AVERAGE"),
    ];

    for (name, ds, pred, resamp) in cog_cases {
        let dump = dump_dir.map(|d| d.join(format!("{mode}_{name}.tif")));
        let (k, ms, hash) = bench_cog_write(name, ds, pred, resamp, cog_iters, dump.as_deref());
        println!("RESULT {k} {ms:.4} {hash:016x}");
    }
}

fn verify_cog_p7_parity(name: &str, scalar_path: &Path, avx2_path: &Path) -> usize {
    let s_bytes = std::fs::read(scalar_path).expect("read scalar COG");
    let a_bytes = std::fs::read(avx2_path).expect("read avx2 COG");
    assert_eq!(s_bytes, a_bytes, "P7 FAIL: raw COG file bytes differ for {name}");

    let mut s_lazy = LazyRaster::from_tiff_bytes(s_bytes).expect("open scalar COG").expect("valid scalar TIFF");
    let mut a_lazy = LazyRaster::from_tiff_bytes(a_bytes).expect("open avx2 COG").expect("valid avx2 TIFF");
    assert_eq!(s_lazy.width(), a_lazy.width());
    assert_eq!(s_lazy.height(), a_lazy.height());
    assert_eq!(s_lazy.overviews(), a_lazy.overviews());

    let bands: Vec<usize> = (1..=s_lazy.band_count()).collect();
    let base_win = Window::full(s_lazy.width(), s_lazy.height());
    let base_opts = WindowOptions { bands: bands.clone(), overview: None };
    let s_base = raster_data_bytes(&s_lazy.read_window(base_win, &base_opts).expect("decode scalar base").raster.data);
    let a_base = raster_data_bytes(&a_lazy.read_window(base_win, &base_opts).expect("decode avx2 base").raster.data);
    assert_eq!(s_base, a_base, "P7 FAIL: decoded base pixels differ for {name}");

    let ovrs = s_lazy.overviews();
    for (idx, &(ow, oh)) in ovrs.iter().enumerate() {
        let ov_win = Window::full(ow, oh);
        let ov_opts = WindowOptions { bands: bands.clone(), overview: Some(idx) };
        let s_ov = raster_data_bytes(&s_lazy.read_window(ov_win, &ov_opts).expect("decode scalar ovr").raster.data);
        let a_ov = raster_data_bytes(&a_lazy.read_window(ov_win, &ov_opts).expect("decode avx2 ovr").raster.data);
        assert_eq!(s_ov, a_ov, "P7 FAIL: decoded overview {idx} ({ow}x{oh}) pixels differ for {name}");
    }
    ovrs.len()
}

fn parse_results(stdout: &str) -> (bool, Vec<(String, f64, String)>) {
    let mut avx2_active = false;
    let mut rows = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<_> = line.split_whitespace().collect();
        if parts.first() == Some(&"MODE") {
            avx2_active = parts.contains(&"avx2_active=true");
        } else if parts.first() == Some(&"RESULT") && parts.len() == 4 {
            let ms: f64 = parts[2].parse().expect("valid ms");
            rows.push((parts[1].to_string(), ms, parts[3].to_string()));
        }
    }
    (avx2_active, rows)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut cog_size = 4096usize;
    let mut cog_iters = 3usize;
    let mut pred_iters = 15usize;
    let mut threads: Option<usize> = None;
    let mut worker: Option<String> = None;
    let mut dump_dir: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--size" => {
                i += 1;
                cog_size = args[i].parse().expect("--size expects integer");
                assert!(cog_size > 0, "--size must be > 0");
            }
            "--iters" => {
                i += 1;
                cog_iters = args[i].parse().expect("--iters expects integer");
                assert!(cog_iters > 0, "--iters must be > 0");
            }
            "--pred-iters" => {
                i += 1;
                pred_iters = args[i].parse().expect("--pred-iters expects integer");
                assert!(pred_iters > 0, "--pred-iters must be > 0");
            }
            "--threads" => {
                i += 1;
                let t: usize = args[i].parse().expect("--threads expects integer");
                assert!(t > 0, "--threads must be > 0");
                threads = Some(t);
            }
            "--worker" => {
                i += 1;
                worker = Some(args[i].clone());
            }
            "--dump-dir" => {
                i += 1;
                dump_dir = Some(PathBuf::from(&args[i]));
            }
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }

    if let Some(mode) = worker {
        run_worker(&mode, cog_size, pred_iters, cog_iters, dump_dir.as_deref());
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let tmp = tempfile::tempdir().expect("tempdir");

    let run_child = |mode: &str| {
        let mut cmd = Command::new(&exe);
        cmd.args([
            "--worker",
            mode,
            "--size",
            &cog_size.to_string(),
            "--iters",
            &cog_iters.to_string(),
            "--pred-iters",
            &pred_iters.to_string(),
            "--dump-dir",
            tmp.path().to_str().expect("utf8 tempdir"),
        ])
        .env("TERRIO_SIMD", mode);
        if let Some(t) = threads {
            cmd.env("RAYON_NUM_THREADS", t.to_string());
        }
        let out = cmd.output().expect("spawn benchmark worker");
        if !out.status.success() {
            panic!("worker {mode} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        }
        parse_results(&String::from_utf8_lossy(&out.stdout))
    };

    let (scalar_avx2, scalar_rows) = run_child("scalar");
    let (avx2_active, avx2_rows) = run_child("avx2");
    assert!(!scalar_avx2, "TERRIO_SIMD=scalar must disable AVX2 dispatch");

    let avx2_map: BTreeMap<String, (f64, String)> = avx2_rows.into_iter().map(|(k, ms, h)| (k, (ms, h))).collect();

    println!(
        "=== Terrio COG & Predictor SIMD Benchmark (cog_size={cog_size}x{cog_size}, threads={}, cog_iters={cog_iters}, pred_iters={pred_iters}, avx2_active={avx2_active}) ===",
        threads.map_or_else(|| "default".into(), |t| t.to_string())
    );
    println!("{:<38} {:>11} {:>11} {:>9} {:>10}", "Workload", "Scalar(ms)", "AVX2(ms)", "Speedup", "Parity");
    for (name, s_ms, s_hash) in &scalar_rows {
        let (a_ms, a_hash) = avx2_map.get(name).expect("matching AVX2 row");
        assert_eq!(s_hash, a_hash, "hash mismatch for {name}: scalar={s_hash} avx2={a_hash}");
        let speedup = s_ms / a_ms;
        println!("{name:<38} {s_ms:>11.3} {a_ms:>11.3} {speedup:>8.2}x {:>10}", "EXACT");
    }

    println!("\n=== P7 Decoded Base + Overview Pixel Parity Check ===");
    for cog_name in ["cog_zstd_pred3_f32_nodata_average", "cog_zstd_pred3_f32_nodata_bilinear", "cog_zstd_pred2_3xbyte_average"] {
        let sp = tmp.path().join(format!("scalar_{cog_name}.tif"));
        let ap = tmp.path().join(format!("avx2_{cog_name}.tif"));
        let ov_count = verify_cog_p7_parity(cog_name, &sp, &ap);
        println!("P7 PASS: {cog_name} (raw file + base + {ov_count} overview levels byte-identical)");
    }
}
