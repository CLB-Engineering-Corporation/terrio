// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Benchmarks the fused typed [`terrio::ops::calc`] evaluator against the unfused reference
//! evaluator on the exact same binary, verifying 0 differing pixels on every case.
//!
//! ```sh
//! cargo run --release --no-default-features --features geotiff -p terrio --example calc_bench -- --size 4096 --threads 4
//! ```

use std::time::Instant;
use terrio::ops::calc::{CalcInput, CalcOptions, calc, calc_unfused};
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

fn diff_pixels(a: &RasterData, b: &RasterData) -> usize {
    assert_eq!(a.data_type(), b.data_type());
    assert_eq!(a.len(), b.len());
    match (a, b) {
        (RasterData::F32(x), RasterData::F32(y)) => x.iter().zip(y).filter(|&(&u, &v)| u.to_bits() != v.to_bits()).count(),
        (RasterData::U8(x), RasterData::U8(y)) => x.iter().zip(y).filter(|&(&u, &v)| u != v).count(),
        _ => a.to_f64_vec().iter().zip(b.to_f64_vec()).filter(|&(&u, v)| u.to_bits() != v.to_bits()).count(),
    }
}

fn median_ms(mut times: Vec<f64>) -> f64 {
    times.sort_by(|a, b| a.total_cmp(b));
    let m = times.len() / 2;
    if times.len() % 2 == 1 { times[m] } else { 0.5 * (times[m - 1] + times[m]) }
}

/// Runs 1 discarded warmup per path, then interleaves `ref` and `opt` across `iters` rounds.
fn time_interleaved<T>(iters: usize, mut f_ref: impl FnMut() -> T, mut f_opt: impl FnMut() -> T) -> (f64, T, f64, T) {
    let mut last_ref = f_ref();
    let mut last_opt = f_opt();
    let mut t_ref = Vec::with_capacity(iters);
    let mut t_opt = Vec::with_capacity(iters);
    for i in 0..iters {
        if i % 2 == 0 {
            let t0 = Instant::now();
            last_ref = f_ref();
            t_ref.push(t0.elapsed().as_secs_f64() * 1000.0);
            let t1 = Instant::now();
            last_opt = f_opt();
            t_opt.push(t1.elapsed().as_secs_f64() * 1000.0);
        } else {
            let t1 = Instant::now();
            last_opt = f_opt();
            t_opt.push(t1.elapsed().as_secs_f64() * 1000.0);
            let t0 = Instant::now();
            last_ref = f_ref();
            t_ref.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    (median_ms(t_ref), last_ref, median_ms(t_opt), last_opt)
}

fn run_chain(a: &RasterDataset, b: &RasterDataset, fused: bool) -> RasterDataset {
    let eval = if fused { calc } else { calc_unfused };
    let d = eval(
        &[CalcInput { name: "A".into(), ds: a, band: 1 }, CalcInput { name: "B".into(), ds: b, band: 1 }],
        &CalcOptions { calc: vec!["A - B".into()], output_type: Some(DataType::F32), ..Default::default() },
    )
    .expect("step 1");
    let m = eval(
        &[CalcInput { name: "D".into(), ds: &d, band: 1 }],
        &CalcOptions { calc: vec!["where(D > 0.5, D, 0)".into()], output_type: Some(DataType::F32), ..Default::default() },
    )
    .expect("step 2");
    eval(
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
    let (ms_ref, out_ref, ms_fus, out_fus) =
        time_interleaved(iters, || calc_unfused(&inputs, &o_add).expect("unfused A+B"), || calc(&inputs, &o_add).expect("fused A+B"));
    let diffs = diff_pixels(&out_fus.raster.data, &out_ref.raster.data);
    println!(
        "A + B (f32->f32, nodata):     unfused={ms_ref:8.2} ms  fused={ms_fus:8.2} ms  speedup={:5.2}x  diff={diffs}",
        ms_ref / ms_fus
    );
    assert_eq!(diffs, 0);
    drop((out_ref, out_fus));

    // 2. A + B (f32 -> f32, hide_nodata=true)
    let o_add_h = CalcOptions { calc: vec!["A + B".into()], output_type: Some(DataType::F32), hide_nodata: true, ..Default::default() };
    let (ms_ref, out_ref, ms_fus, out_fus) = time_interleaved(
        iters,
        || calc_unfused(&inputs, &o_add_h).expect("unfused A+B hide"),
        || calc(&inputs, &o_add_h).expect("fused A+B hide"),
    );
    let diffs = diff_pixels(&out_fus.raster.data, &out_ref.raster.data);
    println!(
        "A + B (f32->f32, no-nodata):  unfused={ms_ref:8.2} ms  fused={ms_fus:8.2} ms  speedup={:5.2}x  diff={diffs}",
        ms_ref / ms_fus
    );
    assert_eq!(diffs, 0);
    drop((out_ref, out_fus));

    // 3. 3-step sequential chain (3 calc calls -> Byte)
    let (ms_chain_ref, out_chain_ref, ms_chain_fus, out_chain_fus) =
        time_interleaved(iters, || run_chain(&a, &b, false), || run_chain(&a, &b, true));
    let diffs = diff_pixels(&out_chain_fus.raster.data, &out_chain_ref.raster.data);
    println!(
        "3-step chain (3 calls->Byte): unfused={ms_chain_ref:8.2} ms  fused={ms_chain_fus:8.2} ms  speedup={:5.2}x  diff={diffs}",
        ms_chain_ref / ms_chain_fus
    );
    assert_eq!(diffs, 0);
    drop((out_chain_ref, out_chain_fus));

    // 4. Single fused expression (where((A-B) > 2.0, 3, where((A-B) > 0.5, 2, where((A-B) > 0.0, 1, 0))) -> Byte)
    let o_reclass = CalcOptions {
        calc: vec!["where((A - B) > 2.0, 3, where((A - B) > 0.5, 2, where((A - B) > 0.0, 1, 0)))".into()],
        output_type: Some(DataType::U8),
        ..Default::default()
    };
    let (ms_rc_ref, out_rc_ref, ms_rc_fus, out_rc_fus) = time_interleaved(
        iters,
        || calc_unfused(&inputs, &o_reclass).expect("unfused reclass"),
        || calc(&inputs, &o_reclass).expect("fused reclass"),
    );
    let diffs = diff_pixels(&out_rc_fus.raster.data, &out_rc_ref.raster.data);
    println!(
        "1-expr reclass (nested->Byte):unfused={ms_rc_ref:8.2} ms  fused={ms_rc_fus:8.2} ms  speedup={:5.2}x  diff={diffs}",
        ms_rc_ref / ms_rc_fus
    );
    println!("  [cross-workload: 1-expr fused vs 3-step unfused chain] speedup={:5.2}x", ms_chain_ref / ms_rc_fus);
    assert_eq!(diffs, 0);
    drop((out_rc_ref, out_rc_fus));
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
