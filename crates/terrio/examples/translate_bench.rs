// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Benchmark for slice-wise typed conversion & rescaling in `ops::translate`:
//! 1. `f32 -> U16 --scale` (auto min/max + linear rescale + nodata skipping)
//! 2. `f32 -> I16` (direct retype with half-away-from-zero rounding & clamping)
//!
//! Computes SHA-256 of the raw little-endian output sample bytes and verifies 0-ULP / 0-bit
//! parity against a pure scalar reference implementation. Set `TERRIO_NO_SIMD_CONVERT=1` to
//! benchmark the scalar fallback path on the same host and compare SHA-256 digests.
//!
//! Usage:
//!   cargo run --release --no-default-features --features geotiff --example translate_bench -- \
//!       [--size 4096] [--threads 4] [--iters 5]

use std::time::Instant;
use terrio::ops::translate::{Scale, TranslateOptions, translate};
use terrio::raster::RasterData;
use terrio::{DataType, Raster, RasterConfig, RasterDataset};

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
    0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
    0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
    0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
    0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let process_block = |h: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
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
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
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
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    };
    let (chunks, rem) = data.as_chunks::<64>();
    for block in chunks {
        process_block(&mut h, block);
    }
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total_blocks = if rem.len() < 56 { 1 } else { 2 };
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[total_blocks * 64 - 8..total_blocks * 64].copy_from_slice(&bit_len.to_be_bytes());
    process_block(&mut h, tail[..64].try_into().expect("64-byte block"));
    if total_blocks == 2 {
        process_block(&mut h, tail[64..128].try_into().expect("64-byte block"));
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{word:08x}");
    }
    hex
}

fn u16_le_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i16_le_bytes(vals: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn ref_scale_f32_to_u16(src: &[f32], nodata: f64, out_nodata: f64) -> Vec<u16> {
    let mut smin = f64::NAN;
    let mut smax = f64::NAN;
    for &x in src {
        let v = x as f64;
        if !v.is_nan() && v != nodata {
            smin = smin.min(v);
            smax = smax.max(v);
        }
    }
    let (smin, mut smax) = if smin.is_nan() { (0.0, 0.0) } else { (smin, smax) };
    if smax == smin {
        smax += 0.1;
    }
    let (dmin, dmax) = (0.0f64, 65535.0f64);
    let ratio = (dmax - dmin) / (smax - smin);
    let offset = dmin - smin * ratio;
    let fill = if out_nodata.is_nan() { 0.0 } else { out_nodata.round().clamp(0.0, 65535.0) } as u16;
    src.iter()
        .map(|&x| {
            let v = x as f64;
            if v == nodata {
                fill
            } else {
                let s = (v * ratio + offset) as f32 as f64;
                if s.is_nan() { 0u16 } else { s.round().clamp(0.0, 65535.0) as u16 }
            }
        })
        .collect()
}

fn ref_convert_f32_to_i16(src: &[f32]) -> Vec<i16> {
    src.iter()
        .map(|&x| {
            let v = x as f64;
            if v.is_nan() { 0i16 } else { v.round().clamp(-32768.0, 32767.0) as i16 }
        })
        .collect()
}

fn build_synthetic_f32(size: usize, nodata: f32) -> Vec<f32> {
    let n = size * size;
    let mut out = Vec::with_capacity(n);
    let mut state: u32 = 0x1234_5678;
    let specials = [0.5f32, -0.5, 1.5, -1.5, 2.5, -2.5, -0.0, 0.0, f32::NAN, 40000.0, -40000.0, f32::MIN_POSITIVE];
    for i in 0..n {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let v = if i % 11 == 0 {
            nodata
        } else if i % 1021 == 0 {
            specials[(i / 1021) % specials.len()]
        } else {
            ((state & 0x0003_FFFF) as f32 * 0.25) - 32768.0
        };
        out.push(v);
    }
    out
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() {
    assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 self-test failed");

    let mut size: usize = 4096;
    let mut threads: Option<usize> = None;
    let mut iters: usize = 5;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--size" => {
                i += 1;
                size = args.get(i).expect("--size requires a value").parse().expect("invalid --size");
            }
            "--threads" => {
                i += 1;
                threads = Some(args.get(i).expect("--threads requires a value").parse().expect("invalid --threads"));
            }
            "--iters" => {
                i += 1;
                iters = args.get(i).expect("--iters requires a value").parse().expect("invalid --iters");
            }
            other => panic!("unknown argument: {other}"),
        }
        i += 1;
    }
    if let Some(t) = threads {
        // SAFETY: called at startup before any threads are spawned.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", t.to_string()) };
    }

    let simd_disabled = matches!(std::env::var("TERRIO_NO_SIMD_CONVERT").ok().as_deref(), Some("1" | "true" | "TRUE" | "yes" | "YES"));
    let mode = if simd_disabled {
        "scalar (TERRIO_NO_SIMD_CONVERT)"
    } else {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") { "runtime-dispatch (AVX2 on x86_64)" } else { "scalar fallback (no AVX2)" }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            "scalar fallback (non-x86_64)"
        }
    };

    let nodata = -9999.0f32;
    let pixels = build_synthetic_f32(size, nodata);
    let cfg = RasterConfig {
        cols: size,
        rows: size,
        bands: 1,
        x_min: 0.0,
        y_min: 0.0,
        cell_size: 1.0,
        cell_size_y: Some(1.0),
        nodata: nodata as f64,
        data_type: DataType::F32,
        crs: Default::default(),
        metadata: vec![],
    };
    let ds = RasterDataset::new(Raster::from_data_native(cfg, RasterData::F32(pixels.clone())).expect("valid raster"), true);
    let mpix = (size * size) as f64 / 1e6;

    println!(
        "translate_bench: size={size}x{size} ({mpix:.2} MPix), threads={}, iters={iters}, mode={mode}",
        threads.map_or_else(|| "default".into(), |t| t.to_string())
    );

    // Workload 1: f32 -> U16 --scale (with nodata)
    let opts_u16 = TranslateOptions {
        output_type: Some(DataType::U16),
        scale: Some(Scale { src: None, dst: Some((0.0, 65535.0)) }),
        assign_nodata: Some(Some(0.0)),
        ..Default::default()
    };
    let _warm = translate(&ds, &opts_u16).expect("warmup u16");
    let mut times_u16 = Vec::with_capacity(iters);
    let mut last_u16 = None;
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = translate(&ds, &opts_u16).expect("translate u16");
        times_u16.push(t0.elapsed().as_secs_f64() * 1e3);
        last_u16 = Some(out);
    }
    let out_u16 = last_u16.expect("at least one iter");
    let RasterData::U16(got_u16) = &out_u16.raster.data else { panic!("expected U16 output") };
    let ref_u16 = ref_scale_f32_to_u16(&pixels, nodata as f64, 0.0);
    let diffs_u16 = got_u16.iter().zip(&ref_u16).filter(|(a, b)| a != b).count();
    let sha_u16 = sha256_hex(&u16_le_bytes(got_u16));
    let ref_sha_u16 = sha256_hex(&u16_le_bytes(&ref_u16));
    assert_eq!(diffs_u16, 0, "f32 -> U16 --scale had {diffs_u16} mismatched pixels");
    assert_eq!(sha_u16, ref_sha_u16, "f32 -> U16 --scale SHA-256 mismatch");
    let med_u16 = median_ms(&mut times_u16);
    println!(
        "  [f32 -> U16 --scale + nodata] median={med_u16:.2} ms ({:.1} MPix/s) min={:.2} ms sha256={sha_u16} parity=PASS (0 diffs)",
        mpix / (med_u16 / 1e3),
        times_u16[0]
    );

    // Workload 2: f32 -> I16
    let opts_i16 = TranslateOptions { output_type: Some(DataType::I16), ..Default::default() };
    let _warm = translate(&ds, &opts_i16).expect("warmup i16");
    let mut times_i16 = Vec::with_capacity(iters);
    let mut last_i16 = None;
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = translate(&ds, &opts_i16).expect("translate i16");
        times_i16.push(t0.elapsed().as_secs_f64() * 1e3);
        last_i16 = Some(out);
    }
    let out_i16 = last_i16.expect("at least one iter");
    let RasterData::I16(got_i16) = &out_i16.raster.data else { panic!("expected I16 output") };
    let ref_i16 = ref_convert_f32_to_i16(&pixels);
    let diffs_i16 = got_i16.iter().zip(&ref_i16).filter(|(a, b)| a != b).count();
    let sha_i16 = sha256_hex(&i16_le_bytes(got_i16));
    let ref_sha_i16 = sha256_hex(&i16_le_bytes(&ref_i16));
    assert_eq!(diffs_i16, 0, "f32 -> I16 had {diffs_i16} mismatched pixels");
    assert_eq!(sha_i16, ref_sha_i16, "f32 -> I16 SHA-256 mismatch");
    let med_i16 = median_ms(&mut times_i16);
    println!(
        "  [f32 -> I16]                  median={med_i16:.2} ms ({:.1} MPix/s) min={:.2} ms sha256={sha_i16} parity=PASS (0 diffs)",
        mpix / (med_i16 / 1e3),
        times_i16[0]
    );
}
