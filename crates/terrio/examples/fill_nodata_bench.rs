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
use terrio::ops::fill_nodata::{FillNodataOptions, Interpolation, fill_nodata};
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
    };
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--size" => {
                i += 1;
                args.size = raw[i].parse().expect("--size expects a positive integer");
            }
            "--threads" => {
                i += 1;
                args.threads = Some(raw[i].parse().expect("--threads expects a positive integer"));
            }
            "--iters" => {
                i += 1;
                args.iters = raw[i].parse().expect("--iters expects a positive integer");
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
            "--help" | "-h" => {
                eprintln!(
                    "usage: fill_nodata_bench [--size N] [--threads T] [--iters K] [--max-distance D] [--smoothing S] [--interp inv_dist|nearest] [--skip-serial]"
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

#[inline]
fn gdal_real_equal32(a: f32, b: f32) -> bool {
    a == b || (a - b).abs() < f32::EPSILON * (a + b).abs() * 2.0
}

/// Verbatim serial baseline matching the pre-optimization `ops::fill_nodata` for F32 rasters.
fn fill_nodata_serial_baseline(ds: &RasterDataset, o: &FillNodataOptions<'_>) -> RasterDataset {
    let r = &ds.raster;
    let (w, h) = (r.cols, r.rows);
    let n = w * h;
    let RasterData::F32(src_slice) = &r.data else {
        panic!("benchmark baseline expects F32 input");
    };
    let raw: Vec<f64> = src_slice.iter().map(|&v| v as f64).collect();
    let nd = r.nodata;
    let nd32 = nd as f32;
    let mut valid: Vec<bool> = raw.iter().map(|&v| !(nd.is_nan() && v.is_nan() || gdal_real_equal32(v as f32, nd32))).collect();

    let mut out_data = src_slice.clone();
    if valid.iter().all(|v| *v) || valid.iter().all(|v| !*v) {
        let raster = Raster::from_data_native(
            RasterConfig { cols: w, rows: h, bands: 1, cell_size: 1.0, nodata: nd, data_type: DataType::F32, ..Default::default() },
            RasterData::F32(out_data),
        )
        .unwrap();
        return RasterDataset::new(raster, true);
    }

    let original = valid.clone();
    let mut values: Vec<f32> = raw.iter().map(|v| *v as f32).collect();
    let max = if o.max_distance == 0.0 { w.max(h) as f64 + 1.0 } else { o.max_distance };
    let limit = max.floor().min(w.max(h) as f64 + 1.0) as usize;
    let mut top = vec![usize::MAX; n];
    let mut last = vec![usize::MAX; w];
    for y in 0..h {
        for x in 0..w {
            if original[y * w + x] {
                last[x] = y;
            }
            if last[x] != usize::MAX && (y - last[x]) as f64 <= max {
                top[y * w + x] = last[x];
            }
        }
    }
    last.fill(usize::MAX);
    let mut filled = vec![false; n];
    for y in (0..h).rev() {
        for x in 0..w {
            let p = y * w + x;
            if original[p] {
                continue;
            }
            let mut distances = [max + 1.0; 4];
            let mut samples = [0f32; 4];
            let mut search = limit;
            let mut step = 0;
            while step <= search {
                let left = x.saturating_sub(step);
                let right = x.saturating_add(step).min(w - 1);
                for (q, cx, cy) in
                    [(0, left, top[y * w + left]), (1, left, last[left]), (2, right, top[y * w + right]), (3, right, last[right])]
                {
                    if cy == usize::MAX || (step == 0 && q >= 2) {
                        continue;
                    }
                    let dx = cx as f64 - x as f64;
                    let dy = cy as f64 - y as f64;
                    let sq = dx * dx + dy * dy;
                    if sq < distances[q] * distances[q] {
                        distances[q] = sq.sqrt();
                        samples[q] = raw[cy * w + cx] as f32;
                    }
                }
                if step != 0 && step & 3 == 0 {
                    search = distances.iter().copied().fold(0.0, f64::max).floor().min(w.max(h) as f64 + 1.0) as usize;
                }
                step += 1;
            }
            let mut accepted = true;
            let result = match o.interpolation {
                Interpolation::Nearest => {
                    let mut best = max + 1.0;
                    let mut value = None;
                    for q in 0..4 {
                        if distances[q] < best {
                            best = distances[q];
                            value = Some(samples[q]);
                        }
                    }
                    value.map(|v| {
                        if best <= max {
                            v
                        } else {
                            accepted = false;
                            0.0
                        }
                    })
                }
                Interpolation::InverseDistance => {
                    let (mut weights, mut sum) = (0.0, 0.0);
                    for q in 0..4 {
                        if distances[q] <= max {
                            let weight = 1.0 / distances[q];
                            weights += weight;
                            sum += samples[q] as f64 * weight;
                        }
                    }
                    (weights > 0.0).then(|| (sum / weights) as f32)
                }
            };
            if let Some(value) = result {
                values[p] = value;
                valid[p] = accepted;
                filled[p] = true;
            }
        }
        for x in 0..w {
            if original[y * w + x] {
                last[x] = y;
            }
        }
    }
    valid = values.iter().map(|&v| !(nd.is_nan() && v.is_nan() || gdal_real_equal32(v, nd32))).collect();
    for _ in 0..o.smoothing_iterations {
        let mut next = values.clone();
        for y in 1..h.saturating_sub(1) {
            for x in 0..w {
                let p = y * w + x;
                if !filled[p] {
                    continue;
                }
                let (mut sum, mut count) = (0f32, 0f32);
                for cy in y - 1..=y + 1 {
                    for cx in x.saturating_sub(1)..=x.saturating_add(1).min(w - 1) {
                        if valid[cy * w + cx] {
                            sum += values[cy * w + cx];
                            count += 1.0;
                        }
                    }
                }
                if count > 0.0 {
                    next[p] = sum / count;
                }
            }
        }
        values = next;
    }
    for p in 0..n {
        if filled[p] {
            out_data[p] = values[p];
        }
    }
    let raster = Raster::from_data_native(
        RasterConfig { cols: w, rows: h, bands: 1, cell_size: 1.0, nodata: nd, data_type: DataType::F32, ..Default::default() },
        RasterData::F32(out_data),
    )
    .unwrap();
    RasterDataset::new(raster, true)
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
    av.iter().zip(bv).filter(|&(x, y)| !(x.is_nan() && y.is_nan()) && x.to_bits() != y.to_bits()).count()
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

    // Warmup parallel once and retain output for bit-exact parity comparison.
    let par_ref = fill_nodata(&ds, &opts).expect("parallel fill_nodata failed");
    let mut par_ms = Vec::with_capacity(args.iters);
    for _ in 0..args.iters {
        let t0 = Instant::now();
        let out = fill_nodata(&ds, &opts).expect("parallel fill_nodata failed");
        std::hint::black_box(&out.raster.data);
        par_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let par_med = median(par_ms.clone());
    let par_min = par_ms.iter().copied().fold(f64::INFINITY, f64::min);
    println!("parallel: median={par_med:.2} ms ({:.2} Mpx/s), min={par_min:.2} ms, runs={par_ms:?}", (n as f64 / 1e6) / (par_med / 1e3));

    if !args.skip_serial {
        let ser_ref = fill_nodata_serial_baseline(&ds, &opts);
        let diffs = count_diff_pixels(&par_ref, &ser_ref);
        assert_eq!(diffs, 0, "bit-exact parity failed: {diffs} differing pixels out of {n}");
        let mut ser_ms = Vec::with_capacity(args.iters);
        for _ in 0..args.iters {
            let t0 = Instant::now();
            let out = fill_nodata_serial_baseline(&ds, &opts);
            std::hint::black_box(&out.raster.data);
            ser_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let ser_med = median(ser_ms.clone());
        let ser_min = ser_ms.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "serial:   median={ser_med:.2} ms ({:.2} Mpx/s), min={ser_min:.2} ms, runs={ser_ms:?}",
            (n as f64 / 1e6) / (ser_med / 1e3)
        );
        println!("speedup:  {:.2}x (median), parity=0 differing pixels (bit-exact f32::to_bits)", ser_med / par_med);
    }
}
