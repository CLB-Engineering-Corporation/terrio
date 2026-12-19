// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Benchmarks repeated multi-plane bilinear and cubic reprojection (`T` planes of `size x size`
//! `f32` from EPSG:32614 to EPSG:3857) using [`BilinearWarpPlan`] / [`CubicWarpPlan`] vs calling
//! [`terrio::ops::warp::warp`] per plane, asserting 0-bit (`to_bits()`) parity on the first and
//! last planes.
//!
//! Usage:
//!   cargo run --release --example warp_plan_bench -- [--size 4096] [--planes 20] [--threads 8]

use std::time::Instant;

use terrio::crs::SpatialRef;
use terrio::ops::warp::{BilinearWarpPlan, CubicWarpPlan, KernelVersion, Nodata, ResampleWarpOptions, WarpOptions, suggested_grid, warp};
use terrio::ops::{Grid, Resampling};
use terrio::raster::RasterData;
use terrio::{DataType, Raster, RasterConfig, RasterDataset};

fn make_f32_ds(grid: Grid, data: Vec<f32>, nodata: Option<f64>, srs: &SpatialRef) -> RasterDataset {
    let gt = grid.geo_transform;
    let cfg = RasterConfig {
        cols: grid.width,
        rows: grid.height,
        bands: 1,
        data_type: DataType::F32,
        nodata: nodata.unwrap_or(-9999.0),
        x_min: gt[0],
        y_min: gt[3] + gt[5] * grid.height as f64,
        cell_size: gt[1],
        cell_size_y: Some(-gt[5]),
        crs: srs.to_crs_info(),
        ..Default::default()
    };
    RasterDataset::new(Raster::from_data_native(cfg, RasterData::F32(data)).expect("raster"), nodata.is_some())
}

fn make_plane(w: usize, h: usize, seed: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(w * h);
    for idx in 0..(w * h) {
        let hval = (idx as u32).wrapping_mul(2_654_435_761).wrapping_add(seed.wrapping_mul(40_503));
        if hval.is_multiple_of(5) {
            out.push(-9999.0);
        } else if hval.is_multiple_of(31) {
            out.push(-0.0);
        } else {
            out.push(((hval % 10_000) as f32) * 0.002);
        }
    }
    out
}

fn assert_bits_eq(got: &[f32], exp: &[f32], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len mismatch");
    let diffs = got.iter().zip(exp).filter(|&(&a, &b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(diffs, 0, "{ctx}: {diffs} differing bit patterns");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut size = 2048usize;
    let mut planes = 20usize;
    let mut threads: Option<usize> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--size" => {
                i += 1;
                size = args[i].parse().expect("--size expects integer");
                assert!(size > 0, "--size must be > 0");
            }
            "--planes" => {
                i += 1;
                planes = args[i].parse().expect("--planes expects integer");
                assert!(planes > 0, "--planes must be > 0");
            }
            "--threads" => {
                i += 1;
                let t: usize = args[i].parse().expect("--threads expects integer");
                assert!(t > 0, "--threads must be > 0");
                threads = Some(t);
            }
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }

    if let Some(t) = threads {
        // SAFETY: invoked at process startup before spawning threads or initializing terrio's pool.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", t.to_string()) };
    }

    let src_srs = SpatialRef::from_epsg(32614).expect("EPSG:32614");
    let dst_srs = SpatialRef::from_epsg(3857).expect("EPSG:3857");
    let src_gt = [600_000.0, 10.0, 0.0, 3_360_000.0, 0.0, -10.0];
    let src_grid = Grid { width: size, height: size, geo_transform: src_gt };
    let (dst_gt, dst_w, dst_h) = suggested_grid(size, size, src_gt, &src_srs, &dst_srs).expect("suggested_grid");
    let dst_grid = Grid { width: dst_w, height: dst_h, geo_transform: dst_gt };
    let dst_len = dst_w * dst_h;
    let kv = KernelVersion::Gdal313;

    let inputs: Vec<Vec<f32>> = (0..planes).map(|p| make_plane(size, size, p as u32 + 1)).collect();
    let plan_opts = ResampleWarpOptions { error_threshold: 0.125, kernel_version: kv, ..Default::default() };

    println!(
        "=== Terrio WarpPlan Benchmark ({size}x{size} -> {dst_w}x{dst_h}, T={planes} planes, threads={}, kv={kv:?}) ===",
        threads.map_or_else(|| "default".into(), |t| t.to_string())
    );

    for (name, resampling, is_bilinear) in [("Bilinear", Resampling::Bilinear, true), ("Cubic", Resampling::Cubic, false)] {
        let warp_opts = WarpOptions {
            dst_srs: Some(dst_srs.clone()),
            dst_transform: Some(dst_gt),
            size: Some((dst_w, dst_h)),
            resampling,
            kernel_version: kv,
            src_nodata: Nodata::Values(vec![-9999.0]),
            dst_nodata: Nodata::Values(vec![-9999.0]),
            error_threshold: 0.125,
            ..Default::default()
        };

        let mut first_ref = Vec::new();
        let mut last_ref = Vec::new();
        let t0 = Instant::now();
        for (idx, plane) in inputs.iter().enumerate() {
            let ds = make_f32_ds(src_grid, plane.clone(), Some(-9999.0), &src_srs);
            let out = warp(&[&ds], &warp_opts).expect("warp");
            if idx == 0 {
                first_ref = out.raster.data.as_f32_slice().expect("f32").to_vec();
            } else if idx + 1 == planes {
                last_ref = out.raster.data.as_f32_slice().expect("f32").to_vec();
            }
        }
        let warp_total_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t_build0 = Instant::now();
        let (mem_bytes, wide, apply_ms, first_got, last_got) = if is_bilinear {
            let plan = BilinearWarpPlan::with_options(src_grid, &src_srs, dst_grid, &dst_srs, &plan_opts).expect("BilinearWarpPlan");
            let build_ms = t_build0.elapsed().as_secs_f64() * 1000.0;
            let mut dst = vec![0.0f32; dst_len];
            let mut first = Vec::new();
            let mut last = Vec::new();
            let t_apply0 = Instant::now();
            for (idx, plane) in inputs.iter().enumerate() {
                plan.apply_f32(plane, Some(-9999.0), Some(-9999.0), &mut dst).expect("apply_f32");
                if idx == 0 {
                    first = dst.clone();
                } else if idx + 1 == planes {
                    last = dst.clone();
                }
            }
            let apply_ms = t_apply0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "{name:<8}: warp={warp_total_ms:8.1} ms  plan(build={build_ms:6.1} ms + apply={apply_ms:7.1} ms = {:8.1} ms)  amortized={:5.2}x  steady={:5.2}x  mem={:.1} MiB  wide={}",
                build_ms + apply_ms,
                warp_total_ms / (build_ms + apply_ms),
                warp_total_ms / apply_ms,
                plan.memory_bytes() as f64 / (1024.0 * 1024.0),
                plan.uses_wide_footprint()
            );
            (plan.memory_bytes(), plan.uses_wide_footprint(), apply_ms, first, last)
        } else {
            let plan = CubicWarpPlan::with_options(src_grid, &src_srs, dst_grid, &dst_srs, &plan_opts).expect("CubicWarpPlan");
            let build_ms = t_build0.elapsed().as_secs_f64() * 1000.0;
            let mut dst = vec![0.0f32; dst_len];
            let mut first = Vec::new();
            let mut last = Vec::new();
            let t_apply0 = Instant::now();
            for (idx, plane) in inputs.iter().enumerate() {
                plan.apply_f32(plane, Some(-9999.0), Some(-9999.0), &mut dst).expect("apply_f32");
                if idx == 0 {
                    first = dst.clone();
                } else if idx + 1 == planes {
                    last = dst.clone();
                }
            }
            let apply_ms = t_apply0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "{name:<8}: warp={warp_total_ms:8.1} ms  plan(build={build_ms:6.1} ms + apply={apply_ms:7.1} ms = {:8.1} ms)  amortized={:5.2}x  steady={:5.2}x  mem={:.1} MiB  wide={}",
                build_ms + apply_ms,
                warp_total_ms / (build_ms + apply_ms),
                warp_total_ms / apply_ms,
                plan.memory_bytes() as f64 / (1024.0 * 1024.0),
                plan.uses_wide_footprint()
            );
            (plan.memory_bytes(), plan.uses_wide_footprint(), apply_ms, first, last)
        };
        let _ = (mem_bytes, wide, apply_ms);
        assert_bits_eq(&first_got, &first_ref, &format!("{name} plane 0"));
        if planes > 1 {
            assert_bits_eq(&last_got, &last_ref, &format!("{name} plane {}", planes - 1));
        }
    }
    println!("0-BIT PARITY VERIFIED (first & last planes)");
}
