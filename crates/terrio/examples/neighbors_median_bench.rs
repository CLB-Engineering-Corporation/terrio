// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Benchmarks Terrio's fast 0-ULP bit-exact CPU focal median against the verbatim pre-change
//! reference baseline (`order_row` for `k = 3`, `pixel_value` + `median_of` for `k >= 5`) and
//! asserts 0 bit differences (`to_bits()`) on every pixel.
//!
//! ```sh
//! cargo run --release -p terrio --no-default-features --features geotiff --example neighbors_median_bench -- \
//!     --size 4096 --threads 8 --iters 3
//! ```

use std::time::Instant;
use terrio::ops::neighbors::{NeighborMethod, NeighborsNodata, NeighborsOptions, neighbors};
use terrio::{DataType, Raster, RasterConfig, RasterDataset, raster::RasterData};

/// Verbatim pre-change `median_of` from `ops::neighbors`.
fn ref_median_of(values: &mut [f64]) -> f64 {
    let n = values.len();
    let (below, mid, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    let mid = *mid;
    if n % 2 == 1 { mid } else { (below.iter().copied().max_by(f64::total_cmp).unwrap_or(mid) + mid) / 2.0 }
}

/// Verbatim pre-change `pixel_value` for an equal-weight (`c = 1.0`) median pass without nodata.
fn ref_pixel_median(src: &[f32], width: usize, height: usize, x: usize, y: usize, radius: isize, values: &mut Vec<f64>) -> f32 {
    values.clear();
    for dy in -radius..=radius {
        let yy = (y as isize + dy).clamp(0, height as isize - 1) as usize;
        let row = &src[yy * width..(yy + 1) * width];
        for dx in -radius..=radius {
            let xx = (x as isize + dx).clamp(0, width as isize - 1) as usize;
            values.push(f64::from(row[xx]));
        }
    }
    ref_median_of(values) as f32
}

/// Verbatim pre-change `order_row` for `k = 3` (9 equal-weight taps, `c = 1.0`, interior columns).
fn ref_order_row_3x3(src: &[f32], width: usize, y: usize, out: &mut [f32]) {
    const LANES: usize = 32;
    const TAPS: [(isize, isize); 9] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)];
    let total_key = |v: f64| {
        let b = v.to_bits() as i64;
        b ^ ((((b >> 63) as u64) >> 1) as i64)
    };
    let mut vals = [[0.0f64; LANES]; 9];
    let mut keys = [[0i64; LANES]; 9];
    for x0 in (0..out.len()).step_by(LANES) {
        let m = LANES.min(out.len() - x0);
        for (t, &(dy, dx)) in TAPS.iter().enumerate() {
            let from = (y as isize + dy) as usize * width + (1isize + dx) as usize + x0;
            for l in 0..m {
                let v = f64::from(src[from + l]);
                vals[t][l] = v;
                keys[t][l] = total_key(v);
            }
        }
        let mut hi = [0.0f64; LANES];
        for i in 0..9 {
            let mut rank = [0usize; LANES];
            for (j, kj) in keys.iter().enumerate() {
                for l in 0..LANES {
                    let ki = keys[i][l];
                    rank[l] += usize::from(kj[l] < ki || (j < i && kj[l] == ki));
                }
            }
            for l in 0..LANES {
                if rank[l] == 4 {
                    hi[l] = vals[i][l];
                }
            }
        }
        for (o, r) in out[x0..x0 + m].iter_mut().zip(&hi) {
            *o = *r as f32;
        }
    }
}

/// Multi-threaded verbatim pre-change median baseline matching `ops::neighbors::filter`.
fn ref_filter_median(src: &[f32], width: usize, height: usize, k: usize, threads: usize) -> Vec<f32> {
    let radius = (k / 2) as isize;
    let mut output = vec![0.0f32; width * height];
    let workers = threads.max(1).min(height.max(1));
    let rows_per_worker = height.div_ceil(workers);
    std::thread::scope(|s| {
        for (t_idx, chunk) in output.chunks_mut(rows_per_worker * width).enumerate() {
            let y0 = t_idx * rows_per_worker;
            s.spawn(move || {
                let mut scratch = Vec::with_capacity(k * k);
                for (dy, row) in chunk.chunks_mut(width).enumerate() {
                    let y = y0 + dy;
                    if k == 3 && y >= 1 && y + 1 < height && width > 2 {
                        ref_order_row_3x3(src, width, y, &mut row[1..width - 1]);
                        row[0] = ref_pixel_median(src, width, height, 0, y, 1, &mut scratch);
                        row[width - 1] = ref_pixel_median(src, width, height, width - 1, y, 1, &mut scratch);
                    } else {
                        for (x, dst) in row.iter_mut().enumerate() {
                            *dst = ref_pixel_median(src, width, height, x, y, radius, &mut scratch);
                        }
                    }
                }
            });
        }
    });
    output
}

fn synthetic_dem(width: usize, height: usize) -> Vec<f32> {
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        let yf = y as f32 * 0.004;
        for x in 0..width {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let noise = (((seed >> 40) as f32) / 16_777_216.0 - 0.5) * 6.0;
            let xf = x as f32 * 0.004;
            let elev = 250.0 + 120.0 * xf.sin() * yf.cos() + 35.0 * (xf * 3.1 + yf * 2.3).sin() + noise;
            out.push(elev);
        }
    }
    out
}

fn main() -> terrio::Result<()> {
    let mut size = 4096usize;
    let mut threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut iters = 3usize;
    let mut kernels = vec![3usize, 5, 9, 15, 31];

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--size" => {
                i += 1;
                size = args[i].parse().expect("valid --size");
                assert!(size > 0, "--size must be at least 1");
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("valid --threads");
            }
            "--iters" => {
                i += 1;
                iters = args[i].parse().expect("valid --iters");
                assert!(iters > 0, "--iters must be at least 1");
            }
            "--kernels" => {
                i += 1;
                kernels = args[i].split(',').map(|s| s.parse().expect("valid kernel size")).collect();
            }
            other => {
                eprintln!("unknown argument: {other}");
                eprintln!("usage: neighbors_median_bench [--size N] [--threads T] [--iters I] [--kernels 3,5,9,15,31]");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    // SAFETY: invoked at process startup before spawning any worker threads or starting terrio's pool.
    unsafe {
        std::env::set_var("RAYON_NUM_THREADS", threads.to_string());
    }

    let src = synthetic_dem(size, size);
    let config = RasterConfig { cols: size, rows: size, bands: 1, data_type: DataType::F32, ..Default::default() };
    let raster = Raster::from_data_native(config, RasterData::F32(src.clone()))?;
    let ds = RasterDataset::new(raster, false);
    let pixels = (size * size) as f64;

    println!("grid={size}x{size} ({:.2} Mpx), threads={threads}, iters={iters}", pixels / 1e6);
    println!("{:<4} {:>10} {:>10} {:>9} {:>10} {:>9}", "k", "ref_ms", "fast_ms", "speedup", "fast_Mpx/s", "bit_diffs");

    for &k in &kernels {
        let opts = NeighborsOptions {
            kernels: vec!["equal".into()],
            methods: vec![NeighborMethod::Median],
            size: Some(k),
            output_type: DataType::F32,
            nodata: NeighborsNodata::None,
            ..Default::default()
        };

        // Warm up & verify 0-ULP bit-exact parity against verbatim reference.
        let t_ref0 = Instant::now();
        let ref_out = ref_filter_median(&src, size, size, k, threads);
        let mut best_ref = t_ref0.elapsed().as_secs_f64() * 1e3;
        for _ in 1..iters {
            let t0 = Instant::now();
            let r = ref_filter_median(&src, size, size, k, threads);
            std::hint::black_box(&r);
            best_ref = best_ref.min(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut fast_out = Vec::new();
        let mut best_fast = f64::INFINITY;
        for iter in 0..iters {
            let t0 = Instant::now();
            let out_ds = neighbors(&ds, &opts)?;
            let elapsed = t0.elapsed().as_secs_f64() * 1e3;
            best_fast = best_fast.min(elapsed);
            if iter == 0 {
                let RasterData::F32(vals) = out_ds.raster.data else {
                    panic!("expected F32 output");
                };
                fast_out = vals;
            }
        }

        assert_eq!(fast_out.len(), ref_out.len(), "output length mismatch for k={k}");
        let diffs = fast_out.iter().zip(&ref_out).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let speedup = best_ref / best_fast;
        let mpx_s = (pixels / 1e6) / (best_fast / 1e3);
        println!("{k:<4} {best_ref:>10.2} {best_fast:>10.2} {speedup:>8.2}x {mpx_s:>10.2} {diffs:>9}");
        assert_eq!(diffs, 0, "0-ULP parity failed for k={k}: {diffs} bit differences");
    }

    Ok(())
}
