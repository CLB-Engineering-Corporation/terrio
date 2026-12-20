// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Benchmarks the typed [`terrio::ops::calc`] evaluator: a few element-wise expressions, a
//! three-call sequential chain and the equivalent single nested expression.
//!
//! ```sh
//! cargo run --release --no-default-features --features geotiff -p terrio --example calc_bench -- --size 4096 --threads 4
//! ```

use std::time::Instant;
use terrio::ops::calc::{CalcInput, CalcOptions, calc};
use terrio::raster::RasterData;
use terrio::{DataType, Raster, RasterConfig, RasterDataset};

fn make_f32_ds(size: usize, seed: u64, nodata: Option<f64>) -> RasterDataset {
    let n = size * size;
    let mut s = seed;
    let nd = nodata.unwrap_or(-9999.0) as f32;
    let data: Vec<f32> = (0..n)
        .map(|i| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if nodata.is_some() && i % 13 == 0 {
                nd
            } else {
                let r = (s >> 32) as u32;
                (r % 10_000) as f32 * 0.0005
            }
        })
        .collect();
    let cfg = RasterConfig {
        cols: size,
        rows: size,
        bands: 1,
        data_type: DataType::F32,
        nodata: nodata.unwrap_or(-9999.0),
        ..Default::default()
    };
    RasterDataset::new(Raster::from_data_native(cfg, RasterData::F32(data)).expect("valid raster"), nodata.is_some())
}

fn median_ms(mut times: Vec<f64>) -> f64 {
    times.sort_by(|a, b| a.total_cmp(b));
    let m = times.len() / 2;
    if times.len() % 2 == 1 { times[m] } else { 0.5 * (times[m - 1] + times[m]) }
}

/// Runs 1 discarded warmup, then times `iters` runs and returns the median in milliseconds.
fn time_median<T>(iters: usize, mut f: impl FnMut() -> T) -> f64 {
    drop(f());
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        drop(out);
    }
    median_ms(times)
}

fn run_chain(a: &RasterDataset, b: &RasterDataset) -> RasterDataset {
    let d = calc(
        &[CalcInput { name: "A".into(), ds: a, band: 1 }, CalcInput { name: "B".into(), ds: b, band: 1 }],
        &CalcOptions { calc: vec!["A - B".into()], output_type: Some(DataType::F32), ..Default::default() },
    )
    .expect("step 1");
    let m = calc(
        &[CalcInput { name: "D".into(), ds: &d, band: 1 }],
        &CalcOptions { calc: vec!["where(D > 0.5, D, 0)".into()], output_type: Some(DataType::F32), ..Default::default() },
    )
    .expect("step 2");
    calc(
        &[CalcInput { name: "M".into(), ds: &m, band: 1 }],
        &CalcOptions {
            calc: vec!["where(M > 2.0, 3, where(M > 0.5, 2, where(M > 0.0, 1, 0)))".into()],
            output_type: Some(DataType::U8),
            ..Default::default()
        },
    )
    .expect("step 3")
}

fn bench_size(size: usize, iters: usize) {
    let n = size * size;
    println!("\n=== Grid {size}x{size} ({:.2} Mpx) ===", n as f64 / 1e6);
    let a = make_f32_ds(size, 0x1111_2222_3333_4444, Some(-9999.0));
    let b = make_f32_ds(size, 0x5555_6666_7777_8888, Some(-9999.0));
    let inputs = [CalcInput { name: "A".into(), ds: &a, band: 1 }, CalcInput { name: "B".into(), ds: &b, band: 1 }];

    // 1. A + B (f32 -> f32, with nodata)
    let o_add = CalcOptions { calc: vec!["A + B".into()], output_type: Some(DataType::F32), ..Default::default() };
    let ms = time_median(iters, || calc(&inputs, &o_add).expect("A+B"));
    println!("A + B (f32->f32, nodata):      {ms:8.2} ms");

    // 2. A + B (f32 -> f32, hide_nodata=true)
    let o_add_h = CalcOptions { calc: vec!["A + B".into()], output_type: Some(DataType::F32), hide_nodata: true, ..Default::default() };
    let ms = time_median(iters, || calc(&inputs, &o_add_h).expect("A+B hide"));
    println!("A + B (f32->f32, no-nodata):   {ms:8.2} ms");

    // 3. 3-step sequential chain (3 calc calls -> Byte)
    let ms_chain = time_median(iters, || run_chain(&a, &b));
    println!("3-step chain (3 calls->Byte):  {ms_chain:8.2} ms");

    // 4. Single nested expression (-> Byte)
    let o_reclass = CalcOptions {
        calc: vec!["where((A - B) > 2.0, 3, where((A - B) > 0.5, 2, where((A - B) > 0.0, 1, 0)))".into()],
        output_type: Some(DataType::U8),
        ..Default::default()
    };
    let ms_rc = time_median(iters, || calc(&inputs, &o_reclass).expect("reclass"));
    println!("1-expr reclass (nested->Byte): {ms_rc:8.2} ms");
    println!("  [1-expr vs 3-step chain] speedup={:5.2}x", ms_chain / ms_rc);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut threads: Option<usize> = None;
    let mut sizes: Vec<usize> = Vec::new();
    let mut iters: usize = 3;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                threads = Some(args.get(i).expect("--threads requires N").parse().expect("invalid --threads"));
            }
            "--size" => {
                i += 1;
                sizes.push(args.get(i).expect("--size requires N").parse().expect("invalid --size"));
            }
            "--iters" => {
                i += 1;
                iters = args.get(i).expect("--iters requires N").parse().expect("invalid --iters");
                assert!(iters > 0, "--iters must be > 0");
            }
            other => {
                eprintln!("unknown argument: {other}");
                eprintln!("usage: calc_bench [--threads N] [--size N] [--iters K]");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    if let Some(t) = threads {
        // SAFETY: invoked at process startup before spawning any threads or initializing terrio's pool.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", t.to_string()) };
    }
    if sizes.is_empty() {
        sizes = vec![4096, 16384];
    }
    println!("calc_bench: threads={} iters={} sizes={sizes:?}", threads.map_or_else(|| "default".into(), |t| t.to_string()), iters);
    for size in sizes {
        bench_size(size, iters);
    }
}
