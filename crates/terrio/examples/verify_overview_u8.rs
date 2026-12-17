// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//! Exhaustive bitwise equivalence verifier for `terrio`'s 2x2 `u8`/`u16` AVERAGE overview kernels
//! (`scalar`, `Average::row_scalar`, AVX2, and AVX-512F).
//!
//! Usage:
//!   cargo run --release -p terrio --no-default-features --features geotiff \
//!       --example verify_overview_u8 -- [--threads N]

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;
use terrio::ops::verify_avg2x2;

#[derive(Clone, Copy)]
struct NodataConfig {
    has_nodata: bool,
    work_nodata: f64,
    replacement: f64,
}

impl NodataConfig {
    fn u8_configs() -> [Self; 4] {
        [
            Self { has_nodata: false, work_nodata: 0.0, replacement: 0.0 },
            Self { has_nodata: true, work_nodata: 0.0, replacement: verify_avg2x2::replacement_value_u8(0.0) },
            Self { has_nodata: true, work_nodata: 127.0, replacement: verify_avg2x2::replacement_value_u8(127.0) },
            Self { has_nodata: true, work_nodata: 255.0, replacement: verify_avg2x2::replacement_value_u8(255.0) },
        ]
    }

    fn u16_configs() -> [Self; 4] {
        [
            Self { has_nodata: false, work_nodata: 0.0, replacement: 0.0 },
            Self { has_nodata: true, work_nodata: 0.0, replacement: verify_avg2x2::replacement_value_u16(0.0) },
            Self { has_nodata: true, work_nodata: 32768.0, replacement: verify_avg2x2::replacement_value_u16(32768.0) },
            Self { has_nodata: true, work_nodata: 65535.0, replacement: verify_avg2x2::replacement_value_u16(65535.0) },
        ]
    }

    fn adversarial_fills(self, max_val: f64) -> [f64; 5] {
        [f64::NAN, -0.0, max_val, 0.0, self.work_nodata]
    }
}

#[derive(Clone, Copy)]
struct IsaFlags {
    avx2: bool,
    avx512f: bool,
}

impl IsaFlags {
    fn detect() -> Self {
        Self { avx2: verify_avg2x2::has_avx2(), avx512f: verify_avg2x2::has_avx512f() }
    }
}

struct ModeReport {
    name: &'static str,
    checked: u64,
    mismatches: u64,
    elapsed_secs: f64,
}

#[inline]
fn first_bit_mismatch(a: &[f64], b: &[f64]) -> Option<usize> {
    let mut all_eq = true;
    for (&x, &y) in a.iter().zip(b.iter()) {
        all_eq &= x.to_bits() == y.to_bits();
    }
    if all_eq {
        return None;
    }
    a.iter().zip(b.iter()).position(|(&x, &y)| x.to_bits() != y.to_bits())
}

#[allow(clippy::too_many_arguments)]
fn report_mismatch(
    mismatches: &AtomicU64,
    isa: &str,
    mode: &str,
    r0: &[f64],
    r1: &[f64],
    v0: Option<&[bool]>,
    v1: Option<&[bool]>,
    cfg: Option<NodataConfig>,
    idx: usize,
    scalar_val: f64,
    simd_val: f64,
) {
    let prev = mismatches.fetch_add(1, Ordering::Relaxed);
    if prev < 16 {
        let a = r0[2 * idx];
        let b = r0[2 * idx + 1];
        let c = r1[2 * idx];
        let d = r1[2 * idx + 1];
        let mask_bits: u8 = match (v0, v1) {
            (Some(mv0), Some(mv1)) => {
                u8::from(mv0[2 * idx])
                    | (u8::from(mv0[2 * idx + 1]) << 1)
                    | (u8::from(mv1[2 * idx]) << 2)
                    | (u8::from(mv1[2 * idx + 1]) << 3)
            }
            _ => 0b1111,
        };
        let (has_nd, nd, rep) = cfg.map_or((false, 0.0, 0.0), |c| (c.has_nodata, c.work_nodata, c.replacement));
        eprintln!(
            "COUNTEREXAMPLE [{mode} / {isa}]: a={a:?} b={b:?} c={c:?} d={d:?} mask=0b{mask_bits:04b} \
             has_nodata={has_nd} nd={nd:?} rep={rep:?} \
             scalar={scalar_val:?} ({:#018x}) simd={simd_val:?} ({:#018x})",
            scalar_val.to_bits(),
            simd_val.to_bits(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn check_unmasked_batch(
    mode: &str,
    isa: IsaFlags,
    r0: &[f64],
    r1: &[f64],
    out_scalar: &mut [f64],
    out_avx2: &mut [f64],
    out_avx512: &mut [f64],
    mismatches: &AtomicU64,
) {
    verify_avg2x2::scalar_u8_u16_unmasked(r0, r1, out_scalar);

    #[cfg(target_arch = "x86_64")]
    {
        if isa.avx2 {
            verify_avg2x2::avx2_u8_u16_unmasked(r0, r1, out_avx2);
            if let Some(idx) = first_bit_mismatch(out_scalar, out_avx2) {
                report_mismatch(mismatches, "AVX2", mode, r0, r1, None, None, None, idx, out_scalar[idx], out_avx2[idx]);
            }
        }
        if isa.avx512f {
            verify_avg2x2::avx512f_u8_u16_unmasked(r0, r1, out_avx512);
            if let Some(idx) = first_bit_mismatch(out_scalar, out_avx512) {
                report_mismatch(mismatches, "AVX-512F", mode, r0, r1, None, None, None, idx, out_scalar[idx], out_avx512[idx]);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (mode, isa, out_avx2, out_avx512, mismatches);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn check_masked_batch(
    mode: &str,
    isa: IsaFlags,
    r0: &[f64],
    r1: &[f64],
    v0: &[bool],
    v1: &[bool],
    cfg: NodataConfig,
    out_scalar: &mut [f64],
    out_avx2: &mut [f64],
    out_avx512: &mut [f64],
    mismatches: &AtomicU64,
) {
    verify_avg2x2::scalar_u8_u16_masked(r0, r1, v0, v1, cfg.has_nodata, cfg.work_nodata, cfg.replacement, out_scalar);

    #[cfg(target_arch = "x86_64")]
    {
        if isa.avx2 {
            verify_avg2x2::avx2_u8_u16_masked(r0, r1, v0, v1, cfg.has_nodata, cfg.work_nodata, cfg.replacement, out_avx2);
            if let Some(idx) = first_bit_mismatch(out_scalar, out_avx2) {
                report_mismatch(mismatches, "AVX2", mode, r0, r1, Some(v0), Some(v1), Some(cfg), idx, out_scalar[idx], out_avx2[idx]);
            }
        }
        if isa.avx512f {
            verify_avg2x2::avx512f_u8_u16_masked(r0, r1, v0, v1, cfg.has_nodata, cfg.work_nodata, cfg.replacement, out_avx512);
            if let Some(idx) = first_bit_mismatch(out_scalar, out_avx512) {
                report_mismatch(mismatches, "AVX-512F", mode, r0, r1, Some(v0), Some(v1), Some(cfg), idx, out_scalar[idx], out_avx512[idx]);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (mode, isa, out_avx2, out_avx512, mismatches);
}

/// Phase 1: Exhaustive 2^32 u8^4 unmasked 2x2 AVERAGE.
fn run_u8_unmasked_exhaustive(threads: usize, isa: IsaFlags) -> ModeReport {
    let t0 = Instant::now();
    let next_a = AtomicUsize::new(0);
    let mismatches = AtomicU64::new(0);
    let checked = AtomicU64::new(0);

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut r0 = [0.0f64; 512];
                let mut r1 = [0.0f64; 512];
                for d in 0..256usize {
                    r1[2 * d + 1] = d as f64;
                }
                let mut out_scalar = [0.0f64; 256];
                let mut out_avx2 = [0.0f64; 256];
                let mut out_avx512 = [0.0f64; 256];
                let mut local_checked = 0u64;

                loop {
                    let a = next_a.fetch_add(1, Ordering::Relaxed);
                    if a >= 256 {
                        break;
                    }
                    let af = a as f64;
                    for b in 0..256usize {
                        let bf = b as f64;
                        for d in 0..256usize {
                            r0[2 * d] = af;
                            r0[2 * d + 1] = bf;
                        }
                        for c in 0..256usize {
                            let cf = c as f64;
                            for d in 0..256usize {
                                r1[2 * d] = cf;
                            }
                            check_unmasked_batch(
                                "u8-unmasked",
                                isa,
                                &r0,
                                &r1,
                                &mut out_scalar,
                                &mut out_avx2,
                                &mut out_avx512,
                                &mismatches,
                            );
                            local_checked += 256;
                        }
                    }
                }
                checked.fetch_add(local_checked, Ordering::Relaxed);
            });
        }
    });

    ModeReport {
        name: "u8 unmasked (exhaustive 2^32)",
        checked: checked.load(Ordering::Relaxed),
        mismatches: mismatches.load(Ordering::Relaxed),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    }
}

/// Phase 2a: Exhaustive masked k=4 (`0b1111`, all 2^32 u8^4 x 4 nodata configs).
fn run_u8_masked_k4_exhaustive(threads: usize, isa: IsaFlags) -> ModeReport {
    let t0 = Instant::now();
    let next_a = AtomicUsize::new(0);
    let mismatches = AtomicU64::new(0);
    let checked = AtomicU64::new(0);
    let configs = NodataConfig::u8_configs();

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut r0 = [0.0f64; 512];
                let mut r1 = [0.0f64; 512];
                let v0 = [true; 512];
                let v1 = [true; 512];
                for d in 0..256usize {
                    r1[2 * d + 1] = d as f64;
                }
                let mut out_scalar = [0.0f64; 256];
                let mut out_avx2 = [0.0f64; 256];
                let mut out_avx512 = [0.0f64; 256];
                let mut local_checked = 0u64;

                loop {
                    let a = next_a.fetch_add(1, Ordering::Relaxed);
                    if a >= 256 {
                        break;
                    }
                    let af = a as f64;
                    for b in 0..256usize {
                        let bf = b as f64;
                        for d in 0..256usize {
                            r0[2 * d] = af;
                            r0[2 * d + 1] = bf;
                        }
                        for c in 0..256usize {
                            let cf = c as f64;
                            for d in 0..256usize {
                                r1[2 * d] = cf;
                            }
                            for &cfg in &configs {
                                check_masked_batch(
                                    "u8-masked-k4",
                                    isa,
                                    &r0,
                                    &r1,
                                    &v0,
                                    &v1,
                                    cfg,
                                    &mut out_scalar,
                                    &mut out_avx2,
                                    &mut out_avx512,
                                    &mismatches,
                                );
                                local_checked += 256;
                            }
                        }
                    }
                }
                checked.fetch_add(local_checked, Ordering::Relaxed);
            });
        }
    });

    ModeReport {
        name: "u8 masked k=4 (2^32 x 4 nodata configs)",
        checked: checked.load(Ordering::Relaxed),
        mismatches: mismatches.load(Ordering::Relaxed),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    }
}

#[inline]
fn set_slot_all(r0: &mut [f64; 512], r1: &mut [f64; 512], slot: usize, val: f64) {
    match slot {
        0 => {
            for i in 0..256 {
                r0[2 * i] = val;
            }
        }
        1 => {
            for i in 0..256 {
                r0[2 * i + 1] = val;
            }
        }
        2 => {
            for i in 0..256 {
                r1[2 * i] = val;
            }
        }
        3 => {
            for i in 0..256 {
                r1[2 * i + 1] = val;
            }
        }
        _ => unreachable!(),
    }
}

#[inline]
fn set_slot_ramp(r0: &mut [f64; 512], r1: &mut [f64; 512], slot: usize) {
    match slot {
        0 => {
            for i in 0..256 {
                r0[2 * i] = i as f64;
            }
        }
        1 => {
            for i in 0..256 {
                r0[2 * i + 1] = i as f64;
            }
        }
        2 => {
            for i in 0..256 {
                r1[2 * i] = i as f64;
            }
        }
        3 => {
            for i in 0..256 {
                r1[2 * i + 1] = i as f64;
            }
        }
        _ => unreachable!(),
    }
}

fn fill_mask_uniform(v0: &mut [bool; 512], v1: &mut [bool; 512], mask: u8) {
    let va = (mask & 1) != 0;
    let vb = (mask & 2) != 0;
    let vc = (mask & 4) != 0;
    let vd = (mask & 8) != 0;
    for i in 0..256 {
        v0[2 * i] = va;
        v0[2 * i + 1] = vb;
        v1[2 * i] = vc;
        v1[2 * i + 1] = vd;
    }
}

/// Phase 2b: Exhaustive masked k=3 (4 patterns x 2^24 valid tuples x 4 nodata configs x 5 adversarial fills).
fn run_u8_masked_k3_exhaustive(threads: usize, isa: IsaFlags) -> ModeReport {
    let t0 = Instant::now();
    let patterns: [u8; 4] = [0b0111, 0b1011, 0b1101, 0b1110];
    let configs = NodataConfig::u8_configs();
    let total_units = patterns.len() * 256;
    let next_unit = AtomicUsize::new(0);
    let mismatches = AtomicU64::new(0);
    let checked = AtomicU64::new(0);

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut r0 = [0.0f64; 512];
                let mut r1 = [0.0f64; 512];
                let mut v0 = [false; 512];
                let mut v1 = [false; 512];
                let mut out_scalar = [0.0f64; 256];
                let mut out_avx2 = [0.0f64; 256];
                let mut out_avx512 = [0.0f64; 256];
                let mut local_checked = 0u64;

                loop {
                    let unit = next_unit.fetch_add(1, Ordering::Relaxed);
                    if unit >= total_units {
                        break;
                    }
                    let mask = patterns[unit / 256];
                    let x0 = (unit % 256) as f64;
                    fill_mask_uniform(&mut v0, &mut v1, mask);

                    let mut valid_slots = [0usize; 3];
                    let mut nv = 0usize;
                    let mut inv_slot = 0usize;
                    for slot in 0..4 {
                        if (mask & (1 << slot)) != 0 {
                            valid_slots[nv] = slot;
                            nv += 1;
                        } else {
                            inv_slot = slot;
                        }
                    }

                    set_slot_all(&mut r0, &mut r1, valid_slots[0], x0);
                    set_slot_ramp(&mut r0, &mut r1, valid_slots[2]);

                    for x1 in 0..256usize {
                        set_slot_all(&mut r0, &mut r1, valid_slots[1], x1 as f64);
                        for &cfg in &configs {
                            for adv in cfg.adversarial_fills(255.0) {
                                set_slot_all(&mut r0, &mut r1, inv_slot, adv);
                                check_masked_batch(
                                    "u8-masked-k3",
                                    isa,
                                    &r0,
                                    &r1,
                                    &v0,
                                    &v1,
                                    cfg,
                                    &mut out_scalar,
                                    &mut out_avx2,
                                    &mut out_avx512,
                                    &mismatches,
                                );
                                local_checked += 256;
                            }
                        }
                    }
                }
                checked.fetch_add(local_checked, Ordering::Relaxed);
            });
        }
    });

    ModeReport {
        name: "u8 masked k=3 (4*2^24 x 4 nodata x 5 adv)",
        checked: checked.load(Ordering::Relaxed),
        mismatches: mismatches.load(Ordering::Relaxed),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    }
}

/// Phase 2c: Exhaustive masked k=2, k=1, k=0 across ALL valid u8 tuples, ALL adversarial masked-out
/// tuples (5^(4-k)), and ALL 4 nodata configs.
fn run_u8_masked_k0_k1_k2_exhaustive(isa: IsaFlags) -> ModeReport {
    let t0 = Instant::now();
    let configs = NodataConfig::u8_configs();
    let mismatches = AtomicU64::new(0);
    let mut checked = 0u64;

    let mut r0 = [0.0f64; 512];
    let mut r1 = [0.0f64; 512];
    let mut v0 = [false; 512];
    let mut v1 = [false; 512];
    let mut out_scalar = [0.0f64; 256];
    let mut out_avx2 = [0.0f64; 256];
    let mut out_avx512 = [0.0f64; 256];

    // k = 2 (6 patterns): all 2^16 valid pairs x 25 adversarial pairs x 4 nodata configs.
    for mask in [0b0011u8, 0b0101, 0b0110, 0b1001, 0b1010, 0b1100] {
        fill_mask_uniform(&mut v0, &mut v1, mask);
        let mut valid_slots = [0usize; 2];
        let mut inv_slots = [0usize; 2];
        let (mut nv, mut ni) = (0usize, 0usize);
        for slot in 0..4 {
            if (mask & (1 << slot)) != 0 {
                valid_slots[nv] = slot;
                nv += 1;
            } else {
                inv_slots[ni] = slot;
                ni += 1;
            }
        }
        set_slot_ramp(&mut r0, &mut r1, valid_slots[1]);
        for &cfg in &configs {
            let advs = cfg.adversarial_fills(255.0);
            for &adv0 in &advs {
                set_slot_all(&mut r0, &mut r1, inv_slots[0], adv0);
                for &adv1 in &advs {
                    set_slot_all(&mut r0, &mut r1, inv_slots[1], adv1);
                    for x0 in 0..256usize {
                        set_slot_all(&mut r0, &mut r1, valid_slots[0], x0 as f64);
                        check_masked_batch(
                            "u8-masked-k2",
                            isa,
                            &r0,
                            &r1,
                            &v0,
                            &v1,
                            cfg,
                            &mut out_scalar,
                            &mut out_avx2,
                            &mut out_avx512,
                            &mismatches,
                        );
                        checked += 256;
                    }
                }
            }
        }
    }

    // k = 1 (4 patterns): all 256 valid values x 125 adversarial triples x 4 nodata configs.
    for mask in [0b0001u8, 0b0010, 0b0100, 0b1000] {
        fill_mask_uniform(&mut v0, &mut v1, mask);
        let mut valid_slot = 0usize;
        let mut inv_slots = [0usize; 3];
        let mut ni = 0usize;
        for slot in 0..4 {
            if (mask & (1 << slot)) != 0 {
                valid_slot = slot;
            } else {
                inv_slots[ni] = slot;
                ni += 1;
            }
        }
        set_slot_ramp(&mut r0, &mut r1, valid_slot);
        for &cfg in &configs {
            let advs = cfg.adversarial_fills(255.0);
            for &adv0 in &advs {
                set_slot_all(&mut r0, &mut r1, inv_slots[0], adv0);
                for &adv1 in &advs {
                    set_slot_all(&mut r0, &mut r1, inv_slots[1], adv1);
                    for &adv2 in &advs {
                        set_slot_all(&mut r0, &mut r1, inv_slots[2], adv2);
                        check_masked_batch(
                            "u8-masked-k1",
                            isa,
                            &r0,
                            &r1,
                            &v0,
                            &v1,
                            cfg,
                            &mut out_scalar,
                            &mut out_avx2,
                            &mut out_avx512,
                            &mismatches,
                        );
                        checked += 256;
                    }
                }
            }
        }
    }

    // k = 0 (1 pattern: 0b0000): all 625 adversarial 4-tuples x 4 nodata configs (packed in batches of 25).
    let mut k0_r0 = [0.0f64; 50];
    let mut k0_r1 = [0.0f64; 50];
    let k0_v0 = [false; 50];
    let k0_v1 = [false; 50];
    let mut k0_sc = [0.0f64; 25];
    let mut k0_a2 = [0.0f64; 25];
    let mut k0_a5 = [0.0f64; 25];
    for &cfg in &configs {
        let advs = cfg.adversarial_fills(255.0);
        for &a in &advs {
            for &b in &advs {
                let mut idx = 0usize;
                for &c in &advs {
                    for &d in &advs {
                        k0_r0[2 * idx] = a;
                        k0_r0[2 * idx + 1] = b;
                        k0_r1[2 * idx] = c;
                        k0_r1[2 * idx + 1] = d;
                        idx += 1;
                    }
                }
                check_masked_batch(
                    "u8-masked-k0",
                    isa,
                    &k0_r0,
                    &k0_r1,
                    &k0_v0,
                    &k0_v1,
                    cfg,
                    &mut k0_sc,
                    &mut k0_a2,
                    &mut k0_a5,
                    &mismatches,
                );
                checked += 25;
            }
        }
    }

    ModeReport {
        name: "u8 masked k=0..2 (all tuples x 5^(4-k) adv x 4 nd)",
        checked,
        mismatches: mismatches.load(Ordering::Relaxed),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    }
}

/// Phase 2d: Mixed-lane mask stress, partial-tile tail lengths 1..=33 (P2), and `Average::row_scalar` parity.
fn run_mixed_lane_and_row_scalar_suite(isa: IsaFlags) -> ModeReport {
    let t0 = Instant::now();
    let configs = NodataConfig::u8_configs();
    let mismatches = AtomicU64::new(0);
    let mut checked = 0u64;

    // 1. All widths 1..=33 exercising AVX-512F -> AVX2 -> scalar remainder dispatch and row_scalar parity.
    for dst_w in 1..=33usize {
        let src_w = dst_w * 2;
        let r0_u: Vec<f64> = (0..src_w).map(|i| ((i * 53 + dst_w * 11) % 256) as f64).collect();
        let r1_u: Vec<f64> = (0..src_w).map(|i| ((i * 97 + dst_w * 17) % 256) as f64).collect();
        let mut sc_u = vec![0.0; dst_w];
        let mut a2_u = vec![0.0; dst_w];
        let mut a5_u = vec![0.0; dst_w];
        check_unmasked_batch("tail-u8-unmasked", isa, &r0_u, &r1_u, &mut sc_u, &mut a2_u, &mut a5_u, &mismatches);
        let row_sc_u = verify_avg2x2::row_scalar_u8_u16(&r0_u, &r1_u, None, None, false, None);
        if let Some(idx) = first_bit_mismatch(&sc_u, &row_sc_u) {
            report_mismatch(&mismatches, "row_scalar", "tail-u8-unmasked", &r0_u, &r1_u, None, None, None, idx, sc_u[idx], row_sc_u[idx]);
        }
        let mut disp_u = vec![0.0; dst_w];
        verify_avg2x2::dispatched_u8_u16_unmasked(&r0_u, &r1_u, &mut disp_u);
        if let Some(idx) = first_bit_mismatch(&sc_u, &disp_u) {
            report_mismatch(&mismatches, "dispatched", "tail-u8-unmasked", &r0_u, &r1_u, None, None, None, idx, sc_u[idx], disp_u[idx]);
        }
        checked += dst_w as u64;

        for &cfg in &configs {
            let advs = [f64::NAN, -0.0, 255.0, 0.0, cfg.work_nodata, f64::INFINITY, f64::NEG_INFINITY];
            let mut r0 = vec![0.0; src_w];
            let mut r1 = vec![0.0; src_w];
            let mut v0 = vec![false; src_w];
            let mut v1 = vec![false; src_w];
            for col in 0..dst_w {
                let pat = (col + dst_w) % 16;
                let va = (pat & 1) != 0;
                let vb = (pat & 2) != 0;
                let vc = (pat & 4) != 0;
                let vd = (pat & 8) != 0;
                v0[2 * col] = va;
                v0[2 * col + 1] = vb;
                v1[2 * col] = vc;
                v1[2 * col + 1] = vd;
                // Deliberately trigger nodata collision on every 3rd column.
                let hit_nd = col % 3 == 0 && cfg.has_nodata;
                r0[2 * col] =
                    if va { if hit_nd { cfg.work_nodata } else { ((col * 31 + 1) % 256) as f64 } } else { advs[col % advs.len()] };
                r0[2 * col + 1] =
                    if vb { if hit_nd { cfg.work_nodata } else { ((col * 67 + 2) % 256) as f64 } } else { advs[(col + 1) % advs.len()] };
                r1[2 * col] =
                    if vc { if hit_nd { cfg.work_nodata } else { ((col * 89 + 3) % 256) as f64 } } else { advs[(col + 2) % advs.len()] };
                r1[2 * col + 1] =
                    if vd { if hit_nd { cfg.work_nodata } else { ((col * 113 + 5) % 256) as f64 } } else { advs[(col + 3) % advs.len()] };
            }
            let mut sc_m = vec![0.0; dst_w];
            let mut a2_m = vec![0.0; dst_w];
            let mut a5_m = vec![0.0; dst_w];
            check_masked_batch("tail-u8-masked", isa, &r0, &r1, &v0, &v1, cfg, &mut sc_m, &mut a2_m, &mut a5_m, &mismatches);
            let nd_opt = cfg.has_nodata.then_some(cfg.work_nodata);
            let row_sc_m = verify_avg2x2::row_scalar_u8_u16(&r0, &r1, Some(&v0), Some(&v1), false, nd_opt);
            if let Some(idx) = first_bit_mismatch(&sc_m, &row_sc_m) {
                report_mismatch(
                    &mismatches,
                    "row_scalar",
                    "tail-u8-masked",
                    &r0,
                    &r1,
                    Some(&v0),
                    Some(&v1),
                    Some(cfg),
                    idx,
                    sc_m[idx],
                    row_sc_m[idx],
                );
            }
            let mut disp_m = vec![0.0; dst_w];
            verify_avg2x2::dispatched_u8_u16_masked(&r0, &r1, &v0, &v1, cfg.has_nodata, cfg.work_nodata, cfg.replacement, &mut disp_m);
            if let Some(idx) = first_bit_mismatch(&sc_m, &disp_m) {
                report_mismatch(
                    &mismatches,
                    "dispatched",
                    "tail-u8-masked",
                    &r0,
                    &r1,
                    Some(&v0),
                    Some(&v1),
                    Some(cfg),
                    idx,
                    sc_m[idx],
                    disp_m[idx],
                );
            }
            checked += dst_w as u64;
        }
    }

    // 2. All 16x16 adjacent-lane mask pairs in an 8-lane vector (tests AVX2 4-lane and AVX-512F 8-lane cross-lane isolation).
    let mut r0 = [0.0f64; 16];
    let mut r1 = [0.0f64; 16];
    let mut v0 = [false; 16];
    let mut v1 = [false; 16];
    let mut sc = [0.0f64; 8];
    let mut a2 = [0.0f64; 8];
    let mut a5 = [0.0f64; 8];
    for &cfg in &configs {
        let advs = cfg.adversarial_fills(255.0);
        for m0 in 0..16u8 {
            for m1 in 0..16u8 {
                for lane in 0..8usize {
                    let mask = if lane % 2 == 0 { m0 } else { m1 };
                    let va = (mask & 1) != 0;
                    let vb = (mask & 2) != 0;
                    let vc = (mask & 4) != 0;
                    let vd = (mask & 8) != 0;
                    v0[2 * lane] = va;
                    v0[2 * lane + 1] = vb;
                    v1[2 * lane] = vc;
                    v1[2 * lane + 1] = vd;
                    r0[2 * lane] = if va { cfg.work_nodata } else { advs[lane % advs.len()] };
                    r0[2 * lane + 1] = if vb { ((m0 as usize * 17 + lane * 13) % 256) as f64 } else { advs[(lane + 1) % advs.len()] };
                    r1[2 * lane] = if vc { ((m1 as usize * 19 + lane * 7) % 256) as f64 } else { advs[(lane + 2) % advs.len()] };
                    r1[2 * lane + 1] = if vd { cfg.work_nodata } else { advs[(lane + 3) % advs.len()] };
                }
                check_masked_batch("mixed-lane-16x16", isa, &r0, &r1, &v0, &v1, cfg, &mut sc, &mut a2, &mut a5, &mismatches);
                checked += 8;
            }
        }
    }

    ModeReport {
        name: "mixed-lane 16x16 & widths 1..=33 + row_scalar",
        checked,
        mismatches: mismatches.load(Ordering::Relaxed),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    }
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Phase 3: Structured `u16` verification:
/// - Full 11^4 = 14,641 boundary Cartesian product (unmasked + all 16 masks x 4 nodata configs + `row_scalar`).
/// - 10,000,000 deterministic xorshift64 random `u16` 4-tuples (unmasked + masked across all 4 nodata configs).
fn run_u16_structured(threads: usize, isa: IsaFlags) -> ModeReport {
    let t0 = Instant::now();
    let boundaries: [u16; 11] = [0, 1, 2, 3, 255, 256, 32767, 32768, 65533, 65534, 65535];
    let configs = NodataConfig::u16_configs();
    let mismatches = AtomicU64::new(0);
    let checked = AtomicU64::new(0);

    // 3a. Full 11^4 = 14,641 Cartesian product of u16 boundaries.
    const N_BOUND: usize = 11 * 11 * 11 * 11;
    let mut br0 = Vec::with_capacity(2 * N_BOUND);
    let mut br1 = Vec::with_capacity(2 * N_BOUND);
    for &a in &boundaries {
        for &b in &boundaries {
            for &c in &boundaries {
                for &d in &boundaries {
                    br0.push(a as f64);
                    br0.push(b as f64);
                    br1.push(c as f64);
                    br1.push(d as f64);
                }
            }
        }
    }
    let mut b_sc = vec![0.0; N_BOUND];
    let mut b_a2 = vec![0.0; N_BOUND];
    let mut b_a5 = vec![0.0; N_BOUND];
    check_unmasked_batch("u16-boundary-unmasked", isa, &br0, &br1, &mut b_sc, &mut b_a2, &mut b_a5, &mismatches);
    let row_sc = verify_avg2x2::row_scalar_u8_u16(&br0, &br1, None, None, true, None);
    if let Some(idx) = first_bit_mismatch(&b_sc, &row_sc) {
        report_mismatch(&mismatches, "row_scalar", "u16-boundary-unmasked", &br0, &br1, None, None, None, idx, b_sc[idx], row_sc[idx]);
    }
    checked.fetch_add(N_BOUND as u64, Ordering::Relaxed);

    let mut bv0 = vec![false; 2 * N_BOUND];
    let mut bv1 = vec![false; 2 * N_BOUND];
    let mut mr0 = vec![0.0; 2 * N_BOUND];
    let mut mr1 = vec![0.0; 2 * N_BOUND];
    for mask in 0..16u8 {
        let va = (mask & 1) != 0;
        let vb = (mask & 2) != 0;
        let vc = (mask & 4) != 0;
        let vd = (mask & 8) != 0;
        for i in 0..N_BOUND {
            bv0[2 * i] = va;
            bv0[2 * i + 1] = vb;
            bv1[2 * i] = vc;
            bv1[2 * i + 1] = vd;
        }
        for &cfg in &configs {
            let advs = cfg.adversarial_fills(65535.0);
            for i in 0..N_BOUND {
                mr0[2 * i] = if va { br0[2 * i] } else { advs[i % advs.len()] };
                mr0[2 * i + 1] = if vb { br0[2 * i + 1] } else { advs[(i + 1) % advs.len()] };
                mr1[2 * i] = if vc { br1[2 * i] } else { advs[(i + 2) % advs.len()] };
                mr1[2 * i + 1] = if vd { br1[2 * i + 1] } else { advs[(i + 3) % advs.len()] };
            }
            check_masked_batch("u16-boundary-masked", isa, &mr0, &mr1, &bv0, &bv1, cfg, &mut b_sc, &mut b_a2, &mut b_a5, &mismatches);
            checked.fetch_add(N_BOUND as u64, Ordering::Relaxed);
        }
    }

    // 3b. 10,000,000 deterministic xorshift64 random u16 tuples (unmasked + masked x 4 nodata configs).
    const TOTAL_RANDOM: usize = 10_000_000;
    const BATCH: usize = 1024;
    let total_batches = TOTAL_RANDOM / BATCH;
    let remainder = TOTAL_RANDOM % BATCH;
    let next_batch = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut r0_u = [0.0f64; 2 * BATCH];
                let mut r1_u = [0.0f64; 2 * BATCH];
                let mut r0_m = [0.0f64; 2 * BATCH];
                let mut r1_m = [0.0f64; 2 * BATCH];
                let mut v0 = [false; 2 * BATCH];
                let mut v1 = [false; 2 * BATCH];
                let mut sc = [0.0f64; BATCH];
                let mut a2 = [0.0f64; BATCH];
                let mut a5 = [0.0f64; BATCH];
                let mut local_checked = 0u64;

                loop {
                    let b_idx = next_batch.fetch_add(1, Ordering::Relaxed);
                    let len = if b_idx < total_batches {
                        BATCH
                    } else if b_idx == total_batches && remainder > 0 {
                        remainder
                    } else {
                        break;
                    };
                    // Deterministic per-batch seed so results are independent of thread scheduling.
                    let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ ((b_idx as u64).wrapping_add(1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    if rng == 0 {
                        rng = 1;
                    }
                    for i in 0..len {
                        let word = xorshift64(&mut rng);
                        let a = (word & 0xFFFF) as u16;
                        let b = ((word >> 16) & 0xFFFF) as u16;
                        let c = ((word >> 32) & 0xFFFF) as u16;
                        let d = ((word >> 48) & 0xFFFF) as u16;
                        r0_u[2 * i] = a as f64;
                        r0_u[2 * i + 1] = b as f64;
                        r1_u[2 * i] = c as f64;
                        r1_u[2 * i + 1] = d as f64;

                        let mword = xorshift64(&mut rng);
                        v0[2 * i] = (mword & 1) != 0;
                        v0[2 * i + 1] = (mword & 2) != 0;
                        v1[2 * i] = (mword & 4) != 0;
                        v1[2 * i + 1] = (mword & 8) != 0;
                    }

                    check_unmasked_batch(
                        "u16-rand-unmasked",
                        isa,
                        &r0_u[..2 * len],
                        &r1_u[..2 * len],
                        &mut sc[..len],
                        &mut a2[..len],
                        &mut a5[..len],
                        &mismatches,
                    );
                    local_checked += len as u64;

                    for &cfg in &configs {
                        let advs = cfg.adversarial_fills(65535.0);
                        for i in 0..len {
                            r0_m[2 * i] = if v0[2 * i] { r0_u[2 * i] } else { advs[i % advs.len()] };
                            r0_m[2 * i + 1] = if v0[2 * i + 1] { r0_u[2 * i + 1] } else { advs[(i + 1) % advs.len()] };
                            r1_m[2 * i] = if v1[2 * i] { r1_u[2 * i] } else { advs[(i + 2) % advs.len()] };
                            r1_m[2 * i + 1] = if v1[2 * i + 1] { r1_u[2 * i + 1] } else { advs[(i + 3) % advs.len()] };
                        }
                        check_masked_batch(
                            "u16-rand-masked",
                            isa,
                            &r0_m[..2 * len],
                            &r1_m[..2 * len],
                            &v0[..2 * len],
                            &v1[..2 * len],
                            cfg,
                            &mut sc[..len],
                            &mut a2[..len],
                            &mut a5[..len],
                            &mismatches,
                        );
                        local_checked += len as u64;
                    }
                }
                checked.fetch_add(local_checked, Ordering::Relaxed);
            });
        }
    });

    ModeReport {
        name: "u16 structured (11^4 x 65 + 10M rand x 5)",
        checked: checked.load(Ordering::Relaxed),
        mismatches: mismatches.load(Ordering::Relaxed),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    }
}

fn parse_threads() -> usize {
    let mut args = std::env::args().skip(1);
    let mut threads = 4usize;
    while let Some(arg) = args.next() {
        if arg == "--threads" {
            let v = args.next().expect("missing value after --threads");
            threads = v.parse().expect("--threads must be a positive integer");
            assert!(threads >= 1, "--threads must be >= 1");
        } else if let Some(rest) = arg.strip_prefix("--threads=") {
            threads = rest.parse().expect("--threads must be a positive integer");
            assert!(threads >= 1, "--threads must be >= 1");
        } else {
            panic!("unknown argument: {arg} (expected [--threads N])");
        }
    }
    threads
}

fn main() {
    let threads = parse_threads();
    let isa = IsaFlags::detect();
    let wall_t0 = Instant::now();

    println!("=== Terrio 2x2 u8/u16 AVERAGE Exhaustive Equivalence Verifier ===");
    println!("Target arch : {}", std::env::consts::ARCH);
    println!("CPU features: scalar=true, avx2={}, avx512f={}", isa.avx2, isa.avx512f);
    println!("Threads     : {threads}");
    println!();

    let reports = [
        run_u8_unmasked_exhaustive(threads, isa),
        run_u8_masked_k4_exhaustive(threads, isa),
        run_u8_masked_k3_exhaustive(threads, isa),
        run_u8_masked_k0_k1_k2_exhaustive(isa),
        run_mixed_lane_and_row_scalar_suite(isa),
        run_u16_structured(threads, isa),
    ];

    let mut total_checked = 0u64;
    let mut total_mismatches = 0u64;
    println!("{:<52} | {:>16} | {:>10} | {:>9}", "Mode", "Inputs Checked", "Mismatches", "Time (s)");
    println!("{:-<52}-+-{:-<16}-+-{:-<10}-+-{:-<9}", "", "", "", "");
    for r in &reports {
        println!("{:<52} | {:>16} | {:>10} | {:>9.3}", r.name, r.checked, r.mismatches, r.elapsed_secs);
        total_checked += r.checked;
        total_mismatches += r.mismatches;
    }
    println!("{:-<52}-+-{:-<16}-+-{:-<10}-+-{:-<9}", "", "", "", "");
    println!("{:<52} | {:>16} | {:>10} | {:>9.3}", "TOTAL", total_checked, total_mismatches, wall_t0.elapsed().as_secs_f64());

    if total_mismatches > 0 {
        eprintln!("\nFAILED: {total_mismatches} bit-level mismatch(es) detected.");
        std::process::exit(1);
    }
    println!("\nPASS: 0 bit-level mismatches across all {total_checked} verified windows.");
}
