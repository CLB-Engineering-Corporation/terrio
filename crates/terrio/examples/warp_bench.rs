// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Benchmark for `ops::warp` point kernels (bilinear, cubic) on a synthetic UTM source.
//!
//! Warps a `size` x `size` UTM zone 33N source (10 m pixels) of `f32` and `u8` values to
//! EPSG:4326 and EPSG:3857 with bilinear and cubic resampling, and prints the median time of
//! each case with an FNV-1a digest of the output's bits. Run once with `TERRIO_WARP_SCALAR=1`
//! (the scalar kernels and per-pixel footprints) and once without, on the same host: equal
//! digests are 0-ULP parity of every output value.
//!
//! Usage:
//!   cargo run --release --no-default-features --features geotiff --example warp_bench -- \
//!       [--size 4096] [--threads 8] [--iters 3] [--polar]

use std::time::Instant;
use terrio::crs::SpatialRef;
use terrio::ops::Resampling;
use terrio::ops::warp::{WarpOptions, warp};
use terrio::raster::RasterData;
use terrio::{DataType, Raster, RasterConfig, RasterDataset};

fn fnv1a(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

fn digest(data: &RasterData) -> u64 {
    match data {
        RasterData::F32(v) => fnv1a(v.iter().flat_map(|x| x.to_bits().to_le_bytes())),
        RasterData::U8(v) => fnv1a(v.iter().copied()),
        other => fnv1a(other.to_f64_vec().into_iter().flat_map(|x| x.to_bits().to_le_bytes())),
    }
}

fn source(size: usize, data_type: DataType, epsg: u32, gt: [f64; 6]) -> RasterDataset {
    let cfg = RasterConfig {
        cols: size,
        rows: size,
        bands: 1,
        x_min: gt[0],
        y_min: gt[3] + gt[5] * size as f64,
        cell_size: gt[1],
        cell_size_y: Some(-gt[5]),
        nodata: 0.0,
        data_type,
        crs: terrio::raster::CrsInfo::from_epsg(epsg),
        metadata: vec![],
    };
    // A smooth field with high-frequency texture, so the kernels' weights all matter.
    let value = |c: usize, r: usize| {
        let (x, y) = (c as f64 / size as f64, r as f64 / size as f64);
        let smooth = 0.5 + 0.25 * (6.0 * x).sin() * (5.0 * y).cos();
        let texture = (((c * 7919) ^ (r * 104_729)) % 97) as f64 / 97.0;
        0.8 * smooth + 0.2 * texture
    };
    let data = match data_type {
        DataType::U8 => RasterData::U8((0..size * size).map(|i| (1.0 + 254.0 * value(i % size, i / size)) as u8).collect()),
        _ => RasterData::F32((0..size * size).map(|i| (1000.0 * value(i % size, i / size)) as f32).collect()),
    };
    RasterDataset::new(Raster::from_data_native(cfg, data).expect("valid raster"), true)
}

fn median_ms(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// The CPU time of the process so far, in milliseconds (Windows; NaN elsewhere): on a busy host,
/// steadier than the wall time of a run on one thread.
fn cpu_ms() -> f64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct FileTime {
            low: u32,
            high: u32,
        }
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn GetProcessTimes(
                process: isize,
                creation: *mut FileTime,
                exit: *mut FileTime,
                kernel: *mut FileTime,
                user: *mut FileTime,
            ) -> i32;
        }
        let (mut c, mut e, mut k, mut u) = (FileTime::default(), FileTime::default(), FileTime::default(), FileTime::default());
        // SAFETY: four valid FILETIME pointers and the current process's pseudo handle.
        let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
        let ticks = |t: &FileTime| ((t.high as u64) << 32 | t.low as u64) as f64;
        if ok != 0 { (ticks(&k) + ticks(&u)) / 1e4 } else { f64::NAN }
    }
    #[cfg(not(windows))]
    {
        f64::NAN
    }
}

fn min_ms(times: &[f64]) -> f64 {
    times.iter().copied().fold(f64::INFINITY, f64::min)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mut size, mut threads, mut iters, mut polar) = (4096usize, None::<usize>, 3usize, false);
    let mut et: Option<f64> = None;
    let mut methods = vec![Resampling::Bilinear, Resampling::Cubic];
    let mut only: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--size" => {
                i += 1;
                size = args[i].parse().expect("invalid --size");
            }
            "--threads" => {
                i += 1;
                threads = Some(args[i].parse().expect("invalid --threads"));
            }
            "--iters" => {
                i += 1;
                iters = args[i].parse().expect("invalid --iters");
            }
            "--polar" => polar = true,
            "--et" => {
                i += 1;
                et = Some(args[i].parse().expect("invalid --et"));
            }
            "--nearest" => methods = vec![Resampling::Nearest],
            "--only" => {
                i += 1;
                only = Some(args[i].clone());
            }
            other => panic!("unknown argument {other}"),
        }
        i += 1;
    }
    if let Some(t) = threads {
        // SAFETY: called at startup before any threads are spawned.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", t.to_string()) };
    }
    // The values `ops::warp` reads `TERRIO_WARP_SCALAR` as turning its fast paths off.
    let scalar = matches!(std::env::var("TERRIO_WARP_SCALAR").ok().as_deref(), Some("1" | "true" | "TRUE" | "yes" | "YES"));
    let mode = if scalar { "scalar" } else { "dispatch" };
    println!("warp_bench: size={size}, threads={}, iters={iters}, mode={mode}", threads.map_or("default".into(), |t| t.to_string()));
    let (src_epsg, gt, targets): (u32, [f64; 6], &[u32]) = if polar {
        // Polar stereographic north (EPSG:3413) around the pole, to geographic and Web Mercator.
        (3413, [-(size as f64) * 50.0, 100.0, 0.0, size as f64 * 50.0, 0.0, -100.0], &[4326, 3857])
    } else {
        (32633, [400_000.0, 10.0, 0.0, 5_500_000.0, 0.0, -10.0], &[4326, 3857])
    };
    for data_type in [DataType::F32, DataType::U8] {
        let src = source(size, data_type, src_epsg, gt);
        for &epsg in targets {
            for &resampling in &methods {
                let case = format!("{data_type:?} {src_epsg}->{epsg} {resampling:?}");
                if only.as_ref().is_some_and(|o| !case.contains(o.as_str())) {
                    continue;
                }
                let mut o = WarpOptions { dst_srs: Some(SpatialRef::from_epsg(epsg).unwrap()), resampling, ..Default::default() };
                if let Some(et) = et {
                    o.error_threshold = et;
                }
                if polar && epsg == 3857 {
                    o.extent = Some((-20_037_508.34, 8_000_000.0, 20_037_508.34, 20_037_508.34));
                }
                let mut times = Vec::with_capacity(iters);
                let mut cpu = Vec::with_capacity(iters);
                let mut last = None;
                for _ in 0..iters {
                    let (t0, c0) = (Instant::now(), cpu_ms());
                    let out = warp(&[&src], &o).expect("warp");
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                    cpu.push(cpu_ms() - c0);
                    last = Some(out);
                }
                let out = last.expect("one iteration");
                let min = min_ms(&times);
                println!(
                    "{case}: min {min:.1} ms, median {:.1} ms, cpu min {:.1} ms (out {}x{}) digest={:016x}",
                    median_ms(&mut times),
                    min_ms(&cpu),
                    out.raster.cols,
                    out.raster.rows,
                    digest(&out.raster.data)
                );
            }
        }
    }
}
