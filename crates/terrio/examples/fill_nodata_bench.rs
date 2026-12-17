// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Synthetic DEM benchmark and bit-exact parity harness for [`terrio::ops::fill_nodata`].
//!
//! Builds a deterministic `Float32` DEM with circular void disks (`r = 2..=40`) plus `0.2%`
//! single-pixel voids (~7.4% total holes), times both an embedded verbatim copy of the original
//! serial algorithm and the parallel `fill_nodata` implementation, and asserts 0 differing pixels
//! (bit-exact `f32::to_bits()`).
//!
//! ```sh
//! cargo run --release --no-default-features --features geotiff -p terrio --example fill_nodata_bench -- --size 4096 --iters 3
//! ```

use std::time::Instant;
use terrio::ops::fill_nodata::{FillNodataOptions, Interpolation, fill_nodata, fill_nodata_serial_reference};
use terrio::raster::RasterData;
use terrio::{DataType, Raster, RasterConfig, RasterDataset};

const NODATA: f32 = -9999.0;

struct Args {
    size: usize,
    threads: Option<usize>,
    iters: usize,
    max_distance: f64,
    smoothing: usize,
    interpolation: Interpolation,
    skip_serial: bool,
    only_serial: bool,
}

fn parse_args() -> Args {
    let mut args = Args {
        size: 4096,
        threads: None,
        iters: 3,
        max_distance: 100.0,
        smoothing: 2,
        interpolation: Interpolation::InverseDistance,
        skip_serial: false,
        only_serial: false,
    };
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--size" => {
                i += 1;
                args.size = raw[i].parse().expect("--size expects a positive integer");
                assert!(args.size > 0, "--size must be > 0");
            }
            "--threads" => {
                i += 1;
                args.threads = Some(raw[i].parse().expect("--threads expects a positive integer"));
            }
            "--iters" => {
                i += 1;
                args.iters = raw[i].parse().expect("--iters expects a positive integer");
                assert!(args.iters > 0, "--iters must be > 0");
            }
            "--max-distance" => {
                i += 1;
                args.max_distance = raw[i].parse().expect("--max-distance expects a float");
            }
            "--smoothing" => {
                i += 1;
                args.smoothing = raw[i].parse().expect("--smoothing expects a nonnegative integer");
            }
            "--interp" => {
                i += 1;
                args.interpolation = Interpolation::parse(&raw[i]).expect("--interp expects inv_dist or nearest");
            }
            "--skip-serial" => {
                args.skip_serial = true;
            }
            "--only-serial" => {
                args.only_serial = true;
            }
            "--help" | "-h" => {
                eprintln!(
                    "usage: fill_nodata_bench [--size N] [--threads T] [--iters K] [--max-distance D] [--smoothing S] [--interp inv_dist|nearest] [--skip-serial|--only-serial]"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    args
}

/// Generates a deterministic synthetic F32 DEM with disks (r=2..=40) + 0.2% single-pixel voids (~7.4% holes).
fn build_synthetic_dem(size: usize) -> (RasterDataset, usize) {
    let n = size * size;
    let mut data = vec![0.0f32; n];
    let inv = 1.0 / size as f32;
    for y in 0..size {
        let fy = y as f32 * inv;
        let cy = 25.0 * (fy * 11.0).cos();
        let row = &mut data[y * size..(y + 1) * size];
        for (x, dst) in row.iter_mut().enumerate() {
            let fx = x as f32 * inv;
            *dst = 250.0 + 60.0 * (fx * 13.0).sin() + cy + 0.02 * (x as f32 - y as f32);
        }
    }

    let mut state = 0x517C_C1B7_2722_0A95u64;
    let mut next_u64 = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };

    // Mean disk area for uniform r in 2..=40 is ~1783.4 px; lambda = 0.0747 yields ~7.2% disk holes.
    let num_disks = ((n as f64 * 0.0747) / 1783.4).round().max(1.0) as usize;
    for _ in 0..num_disks {
        let cx = (next_u64() as usize % size) as isize;
        let cy = (next_u64() as usize % size) as isize;
        let r = (2 + (next_u64() as usize % 39)) as isize;
        let r2 = r * r;
        let y0 = (cy - r).max(0);
        let y1 = (cy + r).min(size as isize - 1);
        let x0 = (cx - r).max(0);
        let x1 = (cx + r).min(size as isize - 1);
        for y in y0..=y1 {
            let dy = y - cy;
            let dy2 = dy * dy;
            let row_off = y as usize * size;
            for x in x0..=x1 {
                let dx = x - cx;
                if dx * dx + dy2 <= r2 {
                    data[row_off + x as usize] = NODATA;
                }
            }
        }
    }

    // Add 0.2% single-pixel voids (1 in 500 pixels).
    for v in &mut data {
        if next_u64() % 500 == 0 {
            *v = NODATA;
        }
    }

    let holes = data.iter().filter(|&&v| v == NODATA).count();
    let cfg = RasterConfig {
        cols: size,
        rows: size,
        bands: 1,
        cell_size: 1.0,
        nodata: NODATA as f64,
        data_type: DataType::F32,
        ..Default::default()
    };
    let raster = Raster::from_data_native(cfg, RasterData::F32(data)).expect("valid F32 raster");
    (RasterDataset::new(raster, true), holes)
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    let m = times.len() / 2;
    if times.len() % 2 == 1 { times[m] } else { 0.5 * (times[m - 1] + times[m]) }
}

fn count_diff_pixels(a: &RasterDataset, b: &RasterDataset) -> usize {
    let (RasterData::F32(av), RasterData::F32(bv)) = (&a.raster.data, &b.raster.data) else {
        panic!("expected F32 outputs");
    };
    assert_eq!(av.len(), bv.len());
    av.iter().zip(bv).filter(|&(x, y)| x.to_bits() != y.to_bits()).count()
}

fn main() {
    let args = parse_args();
    if let Some(t) = args.threads {
        // SAFETY: called on the main thread before terrio starts its rayon thread pool.
        unsafe {
            std::env::set_var("RAYON_NUM_THREADS", t.to_string());
        }
    }

    let (ds, holes) = build_synthetic_dem(args.size);
    let n = args.size * args.size;
    let hole_pct = 100.0 * holes as f64 / n as f64;
    let opts = FillNodataOptions {
        max_distance: args.max_distance,
        interpolation: args.interpolation,
        smoothing_iterations: args.smoothing,
        ..Default::default()
    };

    println!(
        "fill_nodata_bench: size={}x{} ({:.2} Mpx), holes={} ({:.2}%), max_distance={}, smoothing={}, interp={:?}, iters={}, threads={}",
        args.size,
        args.size,
        n as f64 / 1e6,
        holes,
        hole_pct,
        args.max_distance,
        args.smoothing,
        args.interpolation,
        args.iters,
        args.threads.map_or_else(|| "default".to_string(), |t| t.to_string()),
    );

    if args.only_serial {
        let _warm = fill_nodata_serial_reference(&ds, &opts).expect("serial reference failed");
        let mut ser_ms = Vec::with_capacity(args.iters);
        for _ in 0..args.iters {
            let t0 = Instant::now();
            let out = fill_nodata_serial_reference(&ds, &opts).expect("serial reference failed");
            std::hint::black_box(&out.raster.data);
            ser_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let ser_med = median(ser_ms.clone());
        let ser_min = ser_ms.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "serial_ref: median={ser_med:.2} ms ({:.2} Mpx/s), min={ser_min:.2} ms, runs={ser_ms:?}",
            (n as f64 / 1e6) / (ser_med / 1e3)
        );
        return;
    }

    if args.skip_serial {
        let _warm = fill_nodata(&ds, &opts).expect("parallel fill_nodata failed");
        let mut par_ms = Vec::with_capacity(args.iters);
        for _ in 0..args.iters {
            let t0 = Instant::now();
            let out = fill_nodata(&ds, &opts).expect("parallel fill_nodata failed");
            std::hint::black_box(&out.raster.data);
            par_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let par_med = median(par_ms.clone());
        let par_min = par_ms.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "parallel: median={par_med:.2} ms ({:.2} Mpx/s), min={par_min:.2} ms, runs={par_ms:?}",
            (n as f64 / 1e6) / (par_med / 1e3)
        );
        return;
    }

    // Warmup both paths once and assert strict bit-exact parity against verbatim `850aac58` serial reference.
    let par_ref = fill_nodata(&ds, &opts).expect("parallel fill_nodata failed");
    let ser_ref = fill_nodata_serial_reference(&ds, &opts).expect("serial reference failed");
    let diffs = count_diff_pixels(&par_ref, &ser_ref);
    assert_eq!(diffs, 0, "bit-exact parity failed: {diffs} differing pixels out of {n}");
    drop(par_ref);
    drop(ser_ref);

    let mut par_ms = Vec::with_capacity(args.iters);
    let mut ser_ms = Vec::with_capacity(args.iters);
    for i in 0..args.iters {
        if i % 2 == 0 {
            let t0 = Instant::now();
            let out = fill_nodata(&ds, &opts).expect("parallel fill_nodata failed");
            std::hint::black_box(&out.raster.data);
            par_ms.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            let out = fill_nodata_serial_reference(&ds, &opts).expect("serial reference failed");
            std::hint::black_box(&out.raster.data);
            ser_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        } else {
            let t1 = Instant::now();
            let out = fill_nodata_serial_reference(&ds, &opts).expect("serial reference failed");
            std::hint::black_box(&out.raster.data);
            ser_ms.push(t1.elapsed().as_secs_f64() * 1e3);

            let t0 = Instant::now();
            let out = fill_nodata(&ds, &opts).expect("parallel fill_nodata failed");
            std::hint::black_box(&out.raster.data);
            par_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    let par_med = median(par_ms.clone());
    let par_min = par_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let ser_med = median(ser_ms.clone());
    let ser_min = ser_ms.iter().copied().fold(f64::INFINITY, f64::min);
    println!("parallel:   median={par_med:.2} ms ({:.2} Mpx/s), min={par_min:.2} ms, runs={par_ms:?}", (n as f64 / 1e6) / (par_med / 1e3));
    println!("serial_ref: median={ser_med:.2} ms ({:.2} Mpx/s), min={ser_min:.2} ms, runs={ser_ms:?}", (n as f64 / 1e6) / (ser_med / 1e3));
    println!("speedup:    {:.2}x (median vs verbatim 850aac58 serial), parity=0 differing pixels (strict f32::to_bits)", ser_med / par_med);
}
