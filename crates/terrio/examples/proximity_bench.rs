// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Benchmarks [`ProximityMethod::Gdal`] vs [`ProximityMethod::Exact`] (Meijster parallel exact
//! EDT), prints timings, speedup, and the fraction of pixels where GDAL's 2-pass heuristic
//! diverges from exact Euclidean distance, and verifies bit-exact `1T == NT` determinism.
//!
//! ```sh
//! cargo run --release -p terrio --no-default-features --features geotiff \
//!     --example proximity_bench -- --size 4096 --iters 3
//! ```

use std::process::Command;
use std::time::Instant;
use terrio::ops::proximity::{ProximityMethod, ProximityOptions, proximity};
use terrio::raster::RasterData;
use terrio::{DataType, Raster, RasterConfig, RasterDataset};

struct Cli {
    size: usize,
    threads: Option<usize>,
    iters: usize,
    seed_step: u64,
    worker_1t: bool,
}

fn parse_args() -> Cli {
    let mut cli = Cli { size: 4096, threads: None, iters: 3, seed_step: 1024, worker_1t: false };
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--size" => {
                i += 1;
                cli.size = args.get(i).expect("--size needs a value").parse().expect("valid --size");
            }
            "--threads" => {
                i += 1;
                cli.threads = Some(args.get(i).expect("--threads needs a value").parse().expect("valid --threads"));
            }
            "--iters" => {
                i += 1;
                cli.iters = args.get(i).expect("--iters needs a value").parse::<usize>().expect("valid --iters").max(1);
            }
            "--seed-step" => {
                i += 1;
                cli.seed_step = args.get(i).expect("--seed-step needs a value").parse::<u64>().expect("valid --seed-step").max(2);
            }
            "--worker-1t" => {
                cli.worker_1t = true;
            }
            other => {
                eprintln!("usage: proximity_bench [--size N] [--threads N] [--iters N] [--seed-step N]");
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    cli
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn build_synthetic_mask(size: usize, seed_step: u64) -> (RasterDataset, usize) {
    let n = size * size;
    let mut state = 0x464C_4F4F_4450_524Fu64;
    let mut pixels = vec![0u8; n];
    let mut targets = 0usize;
    for p in &mut pixels {
        if splitmix64(&mut state).is_multiple_of(seed_step) {
            *p = 1;
            targets += 1;
        }
    }
    if targets == 0 && !pixels.is_empty() {
        pixels[n / 2] = 1;
        targets = 1;
    }
    let cfg = RasterConfig { cols: size, rows: size, bands: 1, data_type: DataType::U8, ..Default::default() };
    let raster = Raster::from_data_native(cfg, RasterData::U8(pixels)).expect("valid synthetic raster");
    let mut ds = RasterDataset::new(raster, false);
    ds.set_geo_transform([0.0, 1.0, 0.0, size as f64, 0.0, -1.0]);
    (ds, targets)
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// Minimal FIPS 180-4 SHA-256 over `f32` bit patterns for exact `1T == NT` verification without
/// external dependencies.
fn sha256_f32_bits(values: &[f32]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];
    let compress = |h: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    };

    let mut block = [0u8; 64];
    let mut used = 0usize;
    let total_bytes = (values.len() as u64) * 4;
    for &v in values {
        let bytes = v.to_bits().to_le_bytes();
        block[used..used + 4].copy_from_slice(&bytes);
        used += 4;
        if used == 64 {
            compress(&mut h, &block);
            used = 0;
        }
    }
    block[used] = 0x80;
    used += 1;
    if used > 56 {
        block[used..64].fill(0);
        compress(&mut h, &block);
        block.fill(0);
    } else {
        block[used..56].fill(0);
    }
    block[56..64].copy_from_slice(&(total_bytes * 8).to_be_bytes());
    compress(&mut h, &block);

    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

fn time_method(ds: &RasterDataset, method: ProximityMethod, iters: usize) -> terrio::Result<(RasterDataset, Vec<f64>)> {
    let opts = ProximityOptions { output_type: DataType::F32, method, ..Default::default() };
    let mut times = Vec::with_capacity(iters);
    let mut last = None;
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = proximity(ds, &opts)?;
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        last = Some(out);
    }
    Ok((last.expect("at least 1 iter"), times))
}

fn f32_slice(ds: &RasterDataset) -> &[f32] {
    match &ds.raster.data {
        RasterData::F32(v) => v.as_slice(),
        _ => panic!("expected Float32 output"),
    }
}

fn main() -> terrio::Result<()> {
    let cli = parse_args();

    // If `--threads N` was requested and doesn't match RAYON_NUM_THREADS, re-exec cleanly so
    // terrio's per-process pool initializes with the requested thread count (zero unsafe env mutation).
    if !cli.worker_1t
        && let Some(t) = cli.threads
    {
        let desired = t.max(1).to_string();
        if std::env::var("RAYON_NUM_THREADS").ok().as_deref() != Some(desired.as_str()) {
            let exe = std::env::current_exe().expect("current_exe");
            let status = Command::new(exe)
                .args(std::env::args().skip(1))
                .env("RAYON_NUM_THREADS", &desired)
                .status()
                .expect("re-exec with RAYON_NUM_THREADS");
            std::process::exit(status.code().unwrap_or(1));
        }
    }

    let (ds, targets) = build_synthetic_mask(cli.size, cli.seed_step);

    if cli.worker_1t {
        let (out, mut times) = time_method(&ds, ProximityMethod::Exact, cli.iters)?;
        let med = median_ms(&mut times);
        let digest = sha256_f32_bits(f32_slice(&out));
        println!("WORKER_1T {med:.3} {digest}");
        return Ok(());
    }

    let (gdal_out, mut gdal_times) = time_method(&ds, ProximityMethod::Gdal, cli.iters)?;
    let (exact_out, mut exact_times) = time_method(&ds, ProximityMethod::Exact, cli.iters)?;

    let gdal_med = median_ms(&mut gdal_times);
    let exact_med = median_ms(&mut exact_times);
    let exact_digest_nt = sha256_f32_bits(f32_slice(&exact_out));

    // Spawn a 1-thread child process to verify Exact 1T == NT bit-exact identity and measure 1T scaling.
    let exe = std::env::current_exe().expect("current_exe");
    let child = Command::new(exe)
        .args([
            "--size",
            &cli.size.to_string(),
            "--iters",
            &cli.iters.to_string(),
            "--seed-step",
            &cli.seed_step.to_string(),
            "--worker-1t",
        ])
        .env("RAYON_NUM_THREADS", "1")
        .output()
        .expect("spawn 1T verification worker");
    assert!(child.status.success(), "1T verification worker failed: {}", String::from_utf8_lossy(&child.stderr));
    let stdout = String::from_utf8_lossy(&child.stdout);
    let line = stdout.lines().find(|l| l.starts_with("WORKER_1T ")).expect("WORKER_1T output line");
    let parts: Vec<&str> = line.split_whitespace().collect();
    let exact_1t_med: f64 = parts[1].parse().expect("valid 1T median ms");
    let exact_digest_1t = parts[2];

    assert_eq!(exact_digest_nt, exact_digest_1t, "Exact 1T vs NT bit-identity mismatch! 1T={exact_digest_1t} NT={exact_digest_nt}");

    // Measure GDAL 2-pass heuristic discrepancy vs exact EDT.
    let gdal_px = f32_slice(&gdal_out);
    let exact_px = f32_slice(&exact_out);
    let total = gdal_px.len();
    let mut diff_px = 0usize;
    let mut max_abs_diff = 0.0f32;
    let mut exact_gt_gdal = 0usize;
    for (&g, &e) in gdal_px.iter().zip(exact_px) {
        let d = (g - e).abs();
        if d > 1e-4 {
            diff_px += 1;
        }
        if d > max_abs_diff {
            max_abs_diff = d;
        }
        if e > g + 1e-5 {
            exact_gt_gdal += 1;
        }
    }
    assert_eq!(exact_gt_gdal, 0, "exact EDT exceeded GDAL heuristic on {exact_gt_gdal} pixels");

    let threads_label = std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "auto".to_string());
    println!("proximity_bench: {}x{} ({total} px, {targets} targets, iters={}, threads={threads_label})", cli.size, cli.size, cli.iters);
    println!("  Gdal (serial 2-pass):   median {gdal_med:8.2} ms  (all: {gdal_times:.2?})");
    println!("  Exact (Meijster 1T):    median {exact_1t_med:8.2} ms");
    println!(
        "  Exact (Meijster NT):    median {exact_med:8.2} ms  (all: {exact_times:.2?})  [{:.2}x vs Gdal, {:.2}x vs 1T]",
        gdal_med / exact_med,
        exact_1t_med / exact_med
    );
    println!(
        "  Gdal vs Exact diff:     {diff_px}/{total} px ({:.4}%), max |gdal - exact| = {max_abs_diff:.4} px",
        (diff_px as f64 / total as f64) * 100.0
    );
    println!("  Exact 1T == NT bits:    PASS (sha256={exact_digest_nt})");
    Ok(())
}
