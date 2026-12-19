// SPDX-FileCopyrightText: Copyright (c) 2003, Frank Warmerdam <warmerdam@pobox.com>
// SPDX-FileCopyrightText: Copyright (c) 2007-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//
// Derived from (translated to Rust and modified), through `Kernel::bilinear` and `Kernel::cubic`:
//   GDAL v3.13.3:
//     alg/gdalwarpkernel.cpp (`GWKBilinearResample4Sample`, `GWKCubicResample4Sample`)

//! The four-tap bilinear and cubic kernels ([`Kernel::bilinear`], [`Kernel::cubic`]) of a row's
//! pixels at once, four pixels to an AVX2 vector (x86-64, detected at run time).
//!
//! A pixel whose taps all lie inside the window and are all valid is computed in the vector with
//! the scalar kernel's operations in the scalar kernel's order: products and sums of `f64` lanes
//! (`vmulpd`, `vaddpd`, `vsubpd`, `vdivpd`), never fused (the functions enable `avx2` only, not
//! `fma`, so no `vfmadd*` can be emitted; `scripts/check_asm_gate.py` checks it). Each lane rounds
//! as the scalar code rounds, so its value has the scalar value's bits. The other pixels (at the
//! window's edges, with an invalid tap, or wrapping around a periodic source) take the scalar
//! kernel, and so does a lane whose value is NaN: which NaN a sum of two NaNs gives depends on its
//! operands' order, which the compiler may swap in either code.

use super::Kernel;
#[cfg(target_arch = "x86_64")]
use super::floor_i;
use crate::pixel::Pixel;

/// A pixel a row defers to [`values`]: its index in the row and its source point in the window.
pub(super) type Pending = (u32, f64, f64);

/// Whether [`values`] runs its AVX2 kernels on this CPU.
pub(super) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The values of band `b` at the `pending` points, `cubic` or bilinear: `out[j]` is what
/// [`Kernel::cubic`] or [`Kernel::bilinear`] gives `pending[j]`, bit for bit.
pub(super) fn values<T: Pixel>(k: &Kernel<T>, b: usize, cubic: bool, pending: &[Pending], out: &mut Vec<Option<f64>>) {
    out.clear();
    out.resize(pending.len(), None);
    #[cfg(target_arch = "x86_64")]
    if available() {
        // SAFETY: `available()` found AVX2 on this CPU.
        unsafe {
            if cubic {
                cubic_avx2(k, b, pending, out);
            } else {
                bilinear_avx2(k, b, pending, out);
            }
        }
        return;
    }
    for (o, &(_, fx, fy)) in out.iter_mut().zip(pending) {
        *o = if cubic { k.cubic(b, fx, fy) } else { k.bilinear(b, fx, fy) };
    }
}

/// The index in `k`'s band of window pixel `(x, y)` (both inside the window).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn index<T: Pixel>(k: &Kernel<T>, x: i64, y: i64) -> usize {
    ((k.win.sy as i64 + y - k.src.origin.1 as i64) * k.src.width as i64 + k.win.sx as i64 + x - k.src.origin.0 as i64) as usize
}

/// The two values of `v` from `at`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pair<V>(v: &[V], at: usize) -> &[V; 2] {
    v[at..at + 2].try_into().expect("two values")
}

/// The four values of `v` from `at`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn quad<V>(v: &[V], at: usize) -> &[V; 4] {
    v[at..at + 4].try_into().expect("four values")
}

/// Lanes gathered for a vector: their place in `pending`, their points, first taps and values.
/// Lanes past `count` keep an earlier group's values: computed, never read.
#[cfg(target_arch = "x86_64")]
struct Lanes<const N: usize> {
    count: usize,
    at: [usize; 4],
    fx: [f64; 4],
    fy: [f64; 4],
    ix: [f64; 4],
    iy: [f64; 4],
    /// `taps[t][lane]`: tap `t` of each lane, in the scalar kernel's order.
    taps: [[f64; 4]; N],
}

#[cfg(target_arch = "x86_64")]
impl<const N: usize> Lanes<N> {
    fn new() -> Self {
        Self { count: 0, at: [0; 4], fx: [1.0; 4], fy: [1.0; 4], ix: [0.0; 4], iy: [0.0; 4], taps: [[0.0; 4]; N] }
    }

    /// Adds the lane of `pending[j]` and its first taps `(ix, iy)`, whose tap values `taps`
    /// sets ([`Lanes::row`]); returns the lane.
    #[inline(always)]
    fn push(&mut self, j: usize, (fx, fy): (f64, f64), (ix, iy): (i64, i64)) -> usize {
        let l = self.count;
        self.at[l] = j;
        (self.fx[l], self.fy[l], self.ix[l], self.iy[l]) = (fx, fy, ix as f64, iy as f64);
        self.count += 1;
        l
    }

    /// Sets taps `first..first + K` of lane `l` to the values of `row`.
    #[inline(always)]
    fn row<T: Pixel, const K: usize>(&mut self, l: usize, first: usize, row: &[T; K]) {
        for (t, v) in row.iter().enumerate() {
            self.taps[first + t][l] = v.to_f64();
        }
    }
}

/// [`Kernel::bilinear`] of band `b` at the `pending` points, four interior pixels to a vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn bilinear_avx2<T: Pixel>(k: &Kernel<T>, b: usize, pending: &[Pending], out: &mut [Option<f64>]) {
    use std::arch::x86_64::*;
    let (w, h) = (k.win.sw as i64, k.win.sh as i64);
    let (band, mask) = (k.src.bands[b], k.src.valid[b].as_deref());
    let width = k.src.width;
    let flush = |lanes: &Lanes<4>, out: &mut [Option<f64>]| {
        // SAFETY: the array holds four `f64`.
        let load = |a: &[f64; 4]| unsafe { _mm256_loadu_pd(a.as_ptr()) };
        let (one, onehalf, zero) = (_mm256_set1_pd(1.0), _mm256_set1_pd(1.5), _mm256_setzero_pd());
        // rx = 1.5 - (sx - ix), as `Kernel::bilinear`.
        let rx = _mm256_sub_pd(onehalf, _mm256_sub_pd(load(&lanes.fx), load(&lanes.ix)));
        let ry = _mm256_sub_pd(onehalf, _mm256_sub_pd(load(&lanes.fy), load(&lanes.iy)));
        let (sx, sy) = (_mm256_sub_pd(one, rx), _mm256_sub_pd(one, ry));
        let m = [_mm256_mul_pd(rx, ry), _mm256_mul_pd(sx, ry), _mm256_mul_pd(rx, sy), _mm256_mul_pd(sx, sy)];
        let (mut acc, mut div) = (zero, zero);
        for (t, m) in m.iter().enumerate() {
            div = _mm256_add_pd(div, *m);
            acc = _mm256_add_pd(acc, _mm256_mul_pd(load(&lanes.taps[t]), *m));
        }
        // `acc` when the weights sum to exactly 1, else `acc / div`.
        let v = _mm256_blendv_pd(_mm256_div_pd(acc, div), acc, _mm256_cmp_pd::<_CMP_EQ_OQ>(div, one));
        // Lanes the scalar kernel computes: no weight (no value), or a NaN.
        let scalar = _mm256_or_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(div, _mm256_set1_pd(0.00001)), _mm256_cmp_pd::<_CMP_UNORD_Q>(v, v));
        let scalar = _mm256_movemask_pd(scalar);
        let mut values = [0.0; 4];
        // SAFETY: the array holds four `f64`.
        unsafe { _mm256_storeu_pd(values.as_mut_ptr(), v) };
        for (l, value) in values.iter().enumerate().take(lanes.count) {
            let j = lanes.at[l];
            out[j] = if scalar & (1 << l) != 0 { k.bilinear(b, pending[j].1, pending[j].2) } else { Some(*value) };
        }
    };
    let mut lanes = Lanes::<4>::new();
    for (j, &(_, fx, fy)) in pending.iter().enumerate() {
        let ix = floor_i(fx - 0.5);
        let iy = floor_i(fy - 0.5);
        // Compared so that no index overflows; a point that is not finite takes the scalar kernel.
        if !(fx.is_finite() && fy.is_finite() && w >= 2 && h >= 2 && ix >= 0 && ix <= w - 2 && iy >= 0 && iy <= h - 2) {
            out[j] = k.bilinear(b, fx, fy);
            continue;
        }
        let at = index(k, ix, iy);
        if let Some(m) = mask {
            let (top, bottom) = (pair(m, at), pair(m, at + width));
            if !(top[0] & top[1] & bottom[0] & bottom[1]) {
                out[j] = k.bilinear(b, fx, fy);
                continue;
            }
        }
        let l = lanes.push(j, (fx, fy), (ix, iy));
        lanes.row(l, 0, pair(band, at));
        lanes.row(l, 2, pair(band, at + width));
        if lanes.count == 4 {
            flush(&lanes, out);
            lanes.count = 0;
        }
    }
    if lanes.count > 0 {
        flush(&lanes, out);
    }
}

/// [`Kernel::cubic`] of band `b` at the `pending` points, four interior pixels to a vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn cubic_avx2<T: Pixel>(k: &Kernel<T>, b: usize, pending: &[Pending], out: &mut [Option<f64>]) {
    use std::arch::x86_64::*;
    let (w, h) = (k.win.sw as i64, k.win.sh as i64);
    let (band, mask) = (k.src.bands[b], k.src.valid[b].as_deref());
    let width = k.src.width;
    let flush = |lanes: &Lanes<16>, out: &mut [Option<f64>]| {
        // SAFETY: the array holds four `f64`.
        let load = |a: &[f64; 4]| unsafe { _mm256_loadu_pd(a.as_ptr()) };
        // `Kernel::cubic`'s weights, operation for operation.
        let weights = |x: __m256d| {
            let half = _mm256_mul_pd(_mm256_set1_pd(0.5), x);
            let three = _mm256_mul_pd(_mm256_set1_pd(3.0), x);
            let half2 = _mm256_mul_pd(half, x);
            let (one, minus_one) = (_mm256_set1_pd(1.0), _mm256_set1_pd(-1.0));
            [
                _mm256_mul_pd(half, _mm256_add_pd(minus_one, _mm256_mul_pd(x, _mm256_sub_pd(_mm256_set1_pd(2.0), x)))),
                _mm256_add_pd(one, _mm256_mul_pd(half2, _mm256_add_pd(_mm256_set1_pd(-5.0), three))),
                _mm256_mul_pd(half, _mm256_add_pd(one, _mm256_mul_pd(x, _mm256_sub_pd(_mm256_set1_pd(4.0), three)))),
                _mm256_mul_pd(half2, _mm256_add_pd(minus_one, x)),
            ]
        };
        let half = _mm256_set1_pd(0.5);
        let cx = weights(_mm256_sub_pd(_mm256_sub_pd(load(&lanes.fx), half), load(&lanes.ix)));
        let cy = weights(_mm256_sub_pd(_mm256_sub_pd(load(&lanes.fy), half), load(&lanes.iy)));
        let mut rows = [_mm256_setzero_pd(); 4];
        for (j, r) in rows.iter_mut().enumerate() {
            let mut acc = _mm256_setzero_pd();
            for (i, w) in cx.iter().enumerate() {
                acc = _mm256_add_pd(acc, _mm256_mul_pd(*w, load(&lanes.taps[4 * j + i])));
            }
            *r = acc;
        }
        let sum = _mm256_add_pd(
            _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(cy[0], rows[0]), _mm256_mul_pd(cy[1], rows[1])), _mm256_mul_pd(cy[2], rows[2])),
            _mm256_mul_pd(cy[3], rows[3]),
        );
        let nan = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(sum, sum));
        let mut values = [0.0; 4];
        // SAFETY: the array holds four `f64`.
        unsafe { _mm256_storeu_pd(values.as_mut_ptr(), sum) };
        for (l, value) in values.iter().enumerate().take(lanes.count) {
            let j = lanes.at[l];
            out[j] = if nan & (1 << l) != 0 { k.cubic(b, pending[j].1, pending[j].2) } else { Some(*value) };
        }
    };
    let mut lanes = Lanes::<16>::new();
    for (j, &(_, fx, fy)) in pending.iter().enumerate() {
        let ix = floor_i(fx - 0.5);
        // `Kernel::cubic` truncates the row (a point above the middle of the window's first row
        // falls back to bilinear either way).
        let iy = (fy - 0.5) as i64;
        // Compared so that no index overflows (`as` saturates a huge row to `i64::MAX`); a point
        // that is not finite takes the scalar kernel.
        if !(fx.is_finite() && fy.is_finite() && w >= 4 && h >= 4 && ix >= 1 && ix <= w - 3 && iy >= 1 && iy <= h - 3) {
            out[j] = k.cubic(b, fx, fy);
            continue;
        }
        let first = index(k, ix - 1, iy - 1);
        let rows = [first, first + width, first + 2 * width, first + 3 * width];
        if let Some(m) = mask
            && !rows.iter().all(|&r| {
                let q = quad(m, r);
                q[0] & q[1] & q[2] & q[3]
            })
        {
            out[j] = k.cubic(b, fx, fy);
            continue;
        }
        let l = lanes.push(j, (fx, fy), (ix, iy));
        for (r, &at) in rows.iter().enumerate() {
            lanes.row(l, 4 * r, quad(band, at));
        }
        if lanes.count == 4 {
            flush(&lanes, out);
            lanes.count = 0;
        }
    }
    if lanes.count > 0 {
        flush(&lanes, out);
    }
}
