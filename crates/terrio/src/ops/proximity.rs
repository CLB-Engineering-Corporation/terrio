// SPDX-FileCopyrightText: Copyright (c) 2008, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2009-2010, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//
// Derived from (translated to Rust and modified):
//   GDAL v3.13.3:
//     alg/gdalproximity.cpp

//! Distance to target pixels: an equivalent of `gdal_proximity.py` (GDAL's
//! `GDALComputeProximity()`), plus an opt-in parallel exact Euclidean Distance Transform
//! ([`ProximityMethod::Exact`], Meijster 2000).
//!
//! By default ([`ProximityMethod::Gdal`]), the band is read as 32-bit integers; target pixels are
//! the non-zero ones or those with given values; distances propagate in two passes (down then up,
//! each sweeping left and right) from the nearest target found so far, and are rounded through the
//! output type between the passes when that type is a signed integer, as GDAL stores them in the
//! output band.

use super::{BandView, Grid, build_raster, build_raster_data};
use crate::{Error, RasterDataset, Result};
use wbraster::DataType;
use wbraster::raster::RasterData;

/// Distance-transform algorithm used by [`proximity`].
///
/// Differences between [`Gdal`](Self::Gdal) and [`Exact`](Self::Exact):
/// - `Gdal` reproduces GDAL's 2-pass serial heuristic (`GDALComputeProximity`), which rounds
///   intermediate distances through signed integer output types between passes and may differ
///   from true Euclidean distance on ~0.1–0.3% of pixels.
/// - `Exact` computes true 2D Euclidean distances (`sqrt(dx^2 + dy^2)` in `f64` from `i64`
///   squared distances), compares `dist <= max_dist` in exact `f64` pixel units before
///   multiplying by `dist_mult` (georeferenced scale), and casts once to `output_type`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ProximityMethod {
    /// GDAL's 2-pass serial heuristic (`GDALComputeProximity`, default for exact GDAL parity).
    #[default]
    Gdal,
    /// Parallel exact Euclidean Distance Transform (Meijster 2000), using 64-bit squared
    /// distances (overflow-safe beyond 46,340 px) and fork-safe parallelism via `crate::par`.
    Exact,
}

impl ProximityMethod {
    /// Parses `"gdal"` or `"exact"` (case-insensitive).
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "gdal" => Ok(Self::Gdal),
            "exact" => Ok(Self::Exact),
            other => Err(Error::InvalidArgument(format!("unrecognized proximity method '{other}' (gdal, exact)"))),
        }
    }
}

/// Options for [`proximity`], named after `gdal_proximity.py`'s.
#[derive(Debug, Clone)]
pub struct ProximityOptions {
    /// The source band, from 1 (`-srcband`).
    pub band: usize,
    /// The target pixel values (`-values`). Non-zero pixels by default.
    pub values: Vec<i32>,
    /// Distances in georeferenced units (the pixel width) rather than pixels (`-distunits GEO`).
    pub geo_units: bool,
    /// The largest distance computed; pixels farther get `nodata` (`-maxdist`).
    pub max_distance: Option<f64>,
    /// The value of pixels beyond `max_distance` or without target (`-nodata`); 65535 by
    /// default. It is not declared as the output's nodata value, as in GDAL.
    pub nodata: Option<f64>,
    /// Keep the source's nodata pixels as `nodata` (`-use_input_nodata YES`).
    pub use_input_nodata: bool,
    /// Give pixels within `max_distance` this value rather than their distance
    /// (`-fixed-buf-val`).
    pub fixed_value: Option<f64>,
    /// The output type (`-ot`), Float32 by default.
    pub output_type: DataType,
    /// Distance-transform algorithm to run ([`ProximityMethod::Gdal`] by default).
    pub method: ProximityMethod,
}

impl Default for ProximityOptions {
    fn default() -> Self {
        Self {
            band: 1,
            values: Vec::new(),
            geo_units: false,
            max_distance: None,
            nodata: None,
            use_input_nodata: false,
            fixed_value: None,
            output_type: DataType::F32,
            method: ProximityMethod::Gdal,
        }
    }
}

/// Parses `gdal_proximity.py`'s `-values` list, `1,2,3`.
pub fn parse_values(s: &str) -> Vec<i32> {
    s.split(',').filter(|t| !t.is_empty()).map(super::dem::atoi).collect()
}

/// GDAL's conversion of a value to an integer type (`GDALCopyWords`): NaN becomes 0, others are
/// rounded half away from zero and clamped.
pub(crate) fn float_to_int(v: f64, dt: DataType) -> f64 {
    if v.is_nan() {
        return 0.0;
    }
    let (lo, hi) = super::type_range(dt);
    let unsigned = matches!(dt, DataType::U8 | DataType::U16 | DataType::U32 | DataType::U64);
    let r = if unsigned || v > 0.0 { v + 0.5 } else { v - 0.5 };
    r.clamp(lo, hi).trunc()
}

/// A `Float32` value as stored in a band of type `dt`, rounded in single precision as GDAL does.
pub(crate) fn store(v: f32, dt: DataType) -> f64 {
    match dt {
        DataType::F32 | DataType::F64 => v as f64,
        _ if v.is_nan() => 0.0,
        _ => {
            let (lo, hi) = super::type_range(dt);
            let unsigned = matches!(dt, DataType::U8 | DataType::U16 | DataType::U32 | DataType::U64);
            let r = if unsigned || v > 0.0 { v + 0.5 } else { v - 0.5 };
            (r as f64).clamp(lo, hi).trunc()
        }
    }
}

/// Reads a band as GDAL reads it into integers of type `dt` (`Float32` values are rounded in
/// single precision).
pub(crate) fn read_ints(ds: &RasterDataset, band: usize, dt: DataType) -> Vec<f64> {
    let single = ds.raster.data_type == DataType::F32;
    super::band_f64(&ds.raster, band - 1).into_iter().map(|v| if single { store(v as f32, dt) } else { float_to_int(v, dt) }).collect()
}

#[allow(clippy::too_many_arguments)]
fn process_line(
    src: &[i32],
    near_x: &mut [i32],
    near_y: &mut [i32],
    forward: bool,
    line: i32,
    max_dist: f64,
    prox: &mut [f32],
    src_nodata: Option<f64>,
    targets: &[i32],
) {
    let n = src.len() as i32;
    let (start, end, step) = if forward { (0, n, 1) } else { (n - 1, -1, -1) };
    let sq = |x1: f64, x2: f64, y1: f64, y2: f64| (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
    let mut i = start;
    while i != end {
        let p = i as usize;
        let is_target = if targets.is_empty() { src[p] != 0 } else { targets.contains(&src[p]) };
        if is_target {
            prox[p] = 0.0;
            near_x[p] = i;
            near_y[p] = line;
            i += step;
            continue;
        }
        let m = max_dist.max(n as f64);
        let mut near = m * m * 2.0;
        if near_x[p] != -1 {
            let d = sq(near_x[p] as f64, i as f64, near_y[p] as f64, line as f64);
            if d < near {
                near = d;
            } else {
                near_x[p] = -1;
                near_y[p] = -1;
            }
        }
        let last = i - step;
        if i != start && near_x[last as usize] != -1 {
            let l = last as usize;
            let d = sq(near_x[l] as f64, i as f64, near_y[l] as f64, line as f64);
            if d < near {
                near = d;
                near_x[p] = near_x[l];
                near_y[p] = near_y[l];
            }
        }
        let tr = i + step;
        if tr != end && near_x[tr as usize] != -1 {
            let t = tr as usize;
            let d = sq(near_x[t] as f64, i as f64, near_y[t] as f64, line as f64);
            if d < near {
                near = d;
                near_x[p] = near_x[t];
                near_y[p] = near_y[t];
            }
        }
        if near_x[p] != -1
            && src_nodata.is_none_or(|nd| src[p] as f64 != nd)
            && near <= max_dist * max_dist
            && (prox[p] < 0.0 || near < (prox[p] as f64) * (prox[p] as f64))
        {
            prox[p] = near.sqrt() as f32;
        }
        i += step;
    }
}

/// Computes the distance of every pixel to the nearest target pixel, as `gdal_proximity.py`
/// does (default [`ProximityMethod::Gdal`]), or via parallel exact Euclidean Distance Transform
/// ([`ProximityMethod::Exact`]). The output has the source's size and georeferencing, and no
/// nodata value.
pub fn proximity(ds: &RasterDataset, o: &ProximityOptions) -> Result<RasterDataset> {
    if o.band == 0 || o.band > ds.raster.bands {
        return Err(Error::InvalidArgument(format!("the raster has no band {}", o.band)));
    }
    if o.method == ProximityMethod::Exact {
        return proximity_exact(ds, o);
    }
    let (w, h) = (ds.raster.cols, ds.raster.rows);
    let dist_mult = if o.geo_units { ds.geo_transform()[1].abs() } else { 1.0 };
    let max_dist = match o.max_distance {
        Some(d) => d / dist_mult,
        None => (w + h) as f64,
    };
    let src_nodata = if o.use_input_nodata { ds.band_nodata(o.band) } else { None };
    let fill = o.nodata.unwrap_or(65535.0) as f32;
    // GDAL keeps the first pass in the output band when its type is signed, in a temporary
    // Float32 band otherwise.
    let work_type = match o.output_type {
        DataType::U8 | DataType::U16 | DataType::U32 | DataType::U64 => DataType::F32,
        t => t,
    };
    let src: Vec<i32> = read_ints(ds, o.band, DataType::I32).into_iter().map(|v| v as i32).collect();
    let mut first = vec![0f32; w * h];
    let (mut near_x, mut near_y) = (vec![-1i32; w], vec![-1i32; w]);
    let mut prox = vec![0f32; w];
    for line in 0..h {
        let s = &src[line * w..(line + 1) * w];
        prox.iter_mut().for_each(|p| *p = -1.0);
        process_line(s, &mut near_x, &mut near_y, true, line as i32, max_dist, &mut prox, src_nodata, &o.values);
        process_line(s, &mut near_x, &mut near_y, false, line as i32, max_dist, &mut prox, src_nodata, &o.values);
        for (f, p) in first[line * w..(line + 1) * w].iter_mut().zip(&prox) {
            *f = store(*p, work_type) as f32;
        }
    }
    near_x.iter_mut().for_each(|v| *v = -1);
    near_y.iter_mut().for_each(|v| *v = -1);
    let mut out = vec![0f64; w * h];
    for line in (0..h).rev() {
        let s = &src[line * w..(line + 1) * w];
        prox.copy_from_slice(&first[line * w..(line + 1) * w]);
        process_line(s, &mut near_x, &mut near_y, false, line as i32, max_dist, &mut prox, src_nodata, &o.values);
        process_line(s, &mut near_x, &mut near_y, true, line as i32, max_dist, &mut prox, src_nodata, &o.values);
        for (dst, p) in out[line * w..(line + 1) * w].iter_mut().zip(&prox) {
            let v = if *p < 0.0 {
                fill
            } else if *p > 0.0 {
                match o.fixed_value {
                    Some(f) => f as f32,
                    None => *p * dist_mult as f32,
                }
            } else {
                *p
            };
            *dst = store(v, o.output_type);
        }
    }
    build_raster(Grid::of(&ds.raster), vec![out], o.output_type, None, &ds.crs(), |v, _| v)
}

/// Sentinel vertical distance meaning "no target pixel in this column".
const EXACT_INF: u32 = u32::MAX;

/// Smallest integer `x` where parabola `f_u(x) = (x - u)^2 + gu^2` is less than or equal to
/// `f_i(x) = (x - i)^2 + gi^2`, for `i < u`.
///
/// Equals `ceil(((u^2 - i^2) + (gu^2 - gi^2)) / (2 * (u - i)))`. Uses fast 64-bit arithmetic when
/// inputs are within `2_000_000_000` (avoiding `i32` overflow at `46,341` px) and 128-bit
/// arithmetic beyond that so squared coordinates and distances never overflow.
#[inline]
fn sep(i: i64, u: i64, gi: i64, gu: i64) -> i128 {
    debug_assert!(i < u);
    const I64_SAFE_LIMIT: i64 = 2_000_000_000;
    if i >= 0 && u <= I64_SAFE_LIMIT && (0..=I64_SAFE_LIMIT).contains(&gi) && (0..=I64_SAFE_LIMIT).contains(&gu) {
        let num = (u * u - i * i) + (gu * gu - gi * gi);
        let den = 2 * (u - i);
        (num + den - 1).div_euclid(den) as i128
    } else {
        let (i, u, gi, gu) = (i as i128, u as i128, gi as i128, gu as i128);
        let num = (u * u - i * i) + (gu * gu - gi * gi);
        let den = 2 * (u - i);
        (num + den - 1).div_euclid(den)
    }
}

/// Reads sample `idx` from `view` as GDAL's `I32` integer representation, matching [`read_ints`].
#[inline]
fn read_i32_at(view: BandView<'_>, idx: usize) -> i32 {
    match view {
        BandView::U8(v) => v[idx] as i32,
        BandView::I8(v) => v[idx] as i32,
        BandView::U16(v) => v[idx] as i32,
        BandView::I16(v) => v[idx] as i32,
        BandView::I32(v) => v[idx],
        BandView::U32(v) => float_to_int(v[idx] as f64, DataType::I32) as i32,
        BandView::U64(v) => float_to_int(v[idx] as f64, DataType::I32) as i32,
        BandView::I64(v) => float_to_int(v[idx] as f64, DataType::I32) as i32,
        BandView::F32(v) => store(v[idx], DataType::I32) as i32,
        BandView::F64(v) => float_to_int(v[idx], DataType::I32) as i32,
    }
}

#[inline]
fn is_target_val(v: i32, targets: &[i32]) -> bool {
    if targets.is_empty() { v != 0 } else { targets.contains(&v) }
}

/// Fills `dst[0..w]` with `0` for target pixels and `EXACT_INF` for non-target pixels on one row.
fn mark_row_targets(view: BandView<'_>, row_off: usize, targets: &[i32], dst: &mut [u32]) {
    let w = dst.len();
    if targets.is_empty() {
        match view {
            BandView::U8(v) => {
                for (d, &s) in dst.iter_mut().zip(&v[row_off..row_off + w]) {
                    *d = if s != 0 { 0 } else { EXACT_INF };
                }
            }
            BandView::I8(v) => {
                for (d, &s) in dst.iter_mut().zip(&v[row_off..row_off + w]) {
                    *d = if s != 0 { 0 } else { EXACT_INF };
                }
            }
            BandView::U16(v) => {
                for (d, &s) in dst.iter_mut().zip(&v[row_off..row_off + w]) {
                    *d = if s != 0 { 0 } else { EXACT_INF };
                }
            }
            BandView::I16(v) => {
                for (d, &s) in dst.iter_mut().zip(&v[row_off..row_off + w]) {
                    *d = if s != 0 { 0 } else { EXACT_INF };
                }
            }
            BandView::I32(v) => {
                for (d, &s) in dst.iter_mut().zip(&v[row_off..row_off + w]) {
                    *d = if s != 0 { 0 } else { EXACT_INF };
                }
            }
            _ => {
                for (x, d) in dst.iter_mut().enumerate() {
                    *d = if read_i32_at(view, row_off + x) != 0 { 0 } else { EXACT_INF };
                }
            }
        }
    } else {
        for (x, d) in dst.iter_mut().enumerate() {
            *d = if is_target_val(read_i32_at(view, row_off + x), targets) { 0 } else { EXACT_INF };
        }
    }
}

/// Top-down step for one row inside a horizontal band: `cur[x] = 0` if target, else `prev[x] + 1`.
fn scan_row_down(view: BandView<'_>, row_off: usize, targets: &[i32], prev: &[u32], cur: &mut [u32]) {
    let w = cur.len();
    if targets.is_empty() {
        match view {
            BandView::U8(v) => {
                for ((d, &p), &s) in cur.iter_mut().zip(prev).zip(&v[row_off..row_off + w]) {
                    *d = if s != 0 {
                        0
                    } else if p == EXACT_INF {
                        EXACT_INF
                    } else {
                        p + 1
                    };
                }
            }
            BandView::I16(v) => {
                for ((d, &p), &s) in cur.iter_mut().zip(prev).zip(&v[row_off..row_off + w]) {
                    *d = if s != 0 {
                        0
                    } else if p == EXACT_INF {
                        EXACT_INF
                    } else {
                        p + 1
                    };
                }
            }
            BandView::U16(v) => {
                for ((d, &p), &s) in cur.iter_mut().zip(prev).zip(&v[row_off..row_off + w]) {
                    *d = if s != 0 {
                        0
                    } else if p == EXACT_INF {
                        EXACT_INF
                    } else {
                        p + 1
                    };
                }
            }
            BandView::I32(v) => {
                for ((d, &p), &s) in cur.iter_mut().zip(prev).zip(&v[row_off..row_off + w]) {
                    *d = if s != 0 {
                        0
                    } else if p == EXACT_INF {
                        EXACT_INF
                    } else {
                        p + 1
                    };
                }
            }
            _ => {
                for (x, (d, &p)) in cur.iter_mut().zip(prev).enumerate() {
                    *d = if read_i32_at(view, row_off + x) != 0 {
                        0
                    } else if p == EXACT_INF {
                        EXACT_INF
                    } else {
                        p + 1
                    };
                }
            }
        }
    } else {
        for (x, (d, &p)) in cur.iter_mut().zip(prev).enumerate() {
            *d = if is_target_val(read_i32_at(view, row_off + x), targets) {
                0
            } else if p == EXACT_INF {
                EXACT_INF
            } else {
                p + 1
            };
        }
    }
}

/// Converts an `f64` value to `dt`'s stored representation, matching GDAL's integer rounding
/// (`GDALCopyWords`) while keeping full `f64` precision for `DataType::F64`.
#[inline]
fn store_exact_f64(v: f64, dt: DataType) -> f64 {
    match dt {
        DataType::F64 => v,
        DataType::F32 => v as f32 as f64,
        _ => {
            let r = float_to_int(v, dt);
            if r == 0.0 { 0.0 } else { r }
        }
    }
}

trait ExactOut: Copy + Send {
    fn from_f64(v: f64) -> Self;
}

impl ExactOut for u8 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        float_to_int(v, DataType::U8) as u8
    }
}
impl ExactOut for i8 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        float_to_int(v, DataType::I8) as i8
    }
}
impl ExactOut for u16 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        float_to_int(v, DataType::U16) as u16
    }
}
impl ExactOut for i16 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        float_to_int(v, DataType::I16) as i16
    }
}
impl ExactOut for u32 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        float_to_int(v, DataType::U32) as u32
    }
}
impl ExactOut for i32 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        float_to_int(v, DataType::I32) as i32
    }
}
impl ExactOut for u64 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        float_to_int(v, DataType::U64) as u64
    }
}
impl ExactOut for i64 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        float_to_int(v, DataType::I64) as i64
    }
}
impl ExactOut for f32 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}
impl ExactOut for f64 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
}

struct ExactPhase2<'a> {
    w: usize,
    h: usize,
    band_rows: usize,
    num_bands: usize,
    view: BandView<'a>,
    g: &'a [u32],
    carry_down: &'a [u32],
    carry_up: &'a [u32],
    dist_mult: f64,
    max_dist: f64,
    fill: f64,
    fixed_value: Option<f64>,
    nodata_i32: Option<i32>,
}

/// Evaluates Phase 2 (horizontal lower envelope of parabolas) for one row into `out_row`,
/// reusing scratch slices `s` and `t` of length `w`.
#[inline]
fn exact_phase2_row<T: ExactOut>(g_row: &[u32], row_off: usize, p: &ExactPhase2<'_>, s: &mut [usize], t: &mut [usize], out_row: &mut [T]) {
    let w = p.w;
    let zero_val = T::from_f64(0.0);
    let fill_val = T::from_f64(p.fill);
    let fixed_val = p.fixed_value.map(T::from_f64);

    // Build the lower envelope of parabolas f_u(x) = (x - u)^2 + g_row[u]^2.
    let mut len = 0usize;
    for (u, &gu) in g_row.iter().enumerate() {
        if gu == EXACT_INF {
            continue;
        }
        if len == 0 {
            s[0] = u;
            t[0] = 0;
            len = 1;
            continue;
        }
        while len > 0 {
            let prev = s[len - 1];
            let cross = sep(prev as i64, u as i64, g_row[prev] as i64, gu as i64);
            if cross <= t[len - 1] as i128 {
                len -= 1;
            } else {
                if cross < w as i128 {
                    s[len] = u;
                    t[len] = cross as usize;
                    len += 1;
                }
                break;
            }
        }
        if len == 0 {
            s[0] = u;
            t[0] = 0;
            len = 1;
        }
    }

    if len == 0 {
        out_row.fill(fill_val);
        return;
    }

    // 3_000_000_000^2 * 2 = 1.8e19 < u64::MAX (1.844e19), so squared distance fits in u64.
    let fits_u64 = p.w <= 3_000_000_000 && p.h <= 3_000_000_000;
    for k in 0..len {
        let x0 = t[k];
        let x1 = if k + 1 < len { t[k + 1] } else { w };
        let sx = s[k];
        let gy = g_row[sx] as u64;
        let gy_sq_u64 = gy.wrapping_mul(gy);
        let gy_sq_u128 = (gy as u128) * (gy as u128);
        for (x, dst) in (x0..x1).zip(&mut out_row[x0..x1]) {
            let dx = x.abs_diff(sx) as u64;
            if dx == 0 && gy == 0 {
                *dst = zero_val;
                continue;
            }
            if let Some(nd) = p.nodata_i32
                && read_i32_at(p.view, row_off + x) == nd
            {
                *dst = fill_val;
                continue;
            }
            let min_sq = if fits_u64 {
                (dx * dx + gy_sq_u64) as f64
            } else {
                let dx128 = dx as u128;
                (dx128 * dx128 + gy_sq_u128) as f64
            };
            let dist = min_sq.sqrt();
            *dst = if dist <= p.max_dist {
                match fixed_val {
                    Some(fv) => fv,
                    None => T::from_f64(dist * p.dist_mult),
                }
            } else {
                fill_val
            };
        }
    }
}

/// Runs Phase 2 in parallel over horizontal row bands via `crate::par::chunks_mut_coarse`.
/// Each band allocates `s`, `t` (and `g_row` when fusing cross-band vertical carries) once and
/// reuses them across all rows in the band.
fn run_exact_phase2<T: ExactOut>(out: &mut [T], p: &ExactPhase2<'_>) {
    let w = p.w;
    let band_rows = p.band_rows;
    crate::par::chunks_mut_coarse(out, band_rows * w, |band_idx, out_band| {
        let band_h = out_band.len() / w;
        let r0 = band_idx * band_rows;
        let mut s = vec![0usize; w];
        let mut t = vec![0usize; w];
        if p.num_bands == 1 {
            for dy in 0..band_h {
                let y = r0 + dy;
                let off = y * w;
                let g_row = &p.g[off..off + w];
                let out_row = &mut out_band[dy * w..(dy + 1) * w];
                exact_phase2_row(g_row, off, p, &mut s, &mut t, out_row);
            }
        } else {
            let c_down = &p.carry_down[band_idx * w..(band_idx + 1) * w];
            let c_up = &p.carry_up[band_idx * w..(band_idx + 1) * w];
            let has_above = band_idx > 0;
            let has_below = band_idx + 1 < p.num_bands;
            let mut g_row = vec![0u32; w];
            for dy in 0..band_h {
                let y = r0 + dy;
                let off = y * w;
                let g_local = &p.g[off..off + w];
                let add_down = (dy + 1) as u32;
                let add_up = (band_h - dy) as u32;
                for x in 0..w {
                    let mut v = g_local[x];
                    if has_above {
                        let cd = c_down[x];
                        if cd != EXACT_INF {
                            v = v.min(cd + add_down);
                        }
                    }
                    if has_below {
                        let cu = c_up[x];
                        if cu != EXACT_INF {
                            v = v.min(cu + add_up);
                        }
                    }
                    g_row[x] = v;
                }
                let out_row = &mut out_band[dy * w..(dy + 1) * w];
                exact_phase2_row(&g_row, off, p, &mut s, &mut t, out_row);
            }
        }
    });
}

/// Parallel exact Euclidean Distance Transform (Meijster 2000) with 64-bit / 128-bit squared
/// distances and fork-safe parallelism via `crate::par`.
fn proximity_exact(ds: &RasterDataset, o: &ProximityOptions) -> Result<RasterDataset> {
    let grid = Grid::of(&ds.raster);
    super::north_up(&grid)?;
    let (w, h) = (ds.raster.cols, ds.raster.rows);
    if w == 0 || h == 0 {
        let data = RasterData::new_filled(o.output_type, 0, 0.0);
        return build_raster_data(grid, data, 1, None, &ds.crs());
    }
    if h >= EXACT_INF as usize {
        return Err(Error::InvalidArgument(format!("raster height {h} exceeds exact proximity limit")));
    }

    let dist_mult = if o.geo_units { ds.geo_transform()[1].abs() } else { 1.0 };
    let max_dist = match o.max_distance {
        Some(d) => d / dist_mult,
        None => f64::INFINITY,
    };
    let src_nodata = if o.use_input_nodata { ds.band_nodata(o.band) } else { None };
    let nodata_i32 = src_nodata.and_then(|nd| {
        if nd.is_finite() && nd.fract() == 0.0 && (i32::MIN as f64..=i32::MAX as f64).contains(&nd) { Some(nd as i32) } else { None }
    });
    let fill = o.nodata.unwrap_or(65535.0);
    let view = BandView::of(&ds.raster, o.band - 1);
    let targets = o.values.as_slice();

    // Phase 1a: row-major vertical nearest-target scan in parallel horizontal bands.
    let band_rows = crate::par::chunk_len(h, 16).min(h);
    let num_bands = h.div_ceil(band_rows);
    let mut g = vec![0u32; w * h];
    crate::par::chunks_mut_coarse(&mut g, band_rows * w, |band_idx, g_band| {
        let band_h = g_band.len() / w;
        let r0 = band_idx * band_rows;
        // Local top-down pass.
        mark_row_targets(view, r0 * w, targets, &mut g_band[..w]);
        for dy in 1..band_h {
            let (prev_part, rest) = g_band.split_at_mut(dy * w);
            let prev = &prev_part[(dy - 1) * w..dy * w];
            let cur = &mut rest[..w];
            scan_row_down(view, (r0 + dy) * w, targets, prev, cur);
        }
        // Local bottom-up pass (leaves row band_h - 1 untouched as bottom_down boundary, and
        // updates row 0 to hold the exact top_up boundary for this band).
        for dy in (0..band_h - 1).rev() {
            let (head, tail) = g_band.split_at_mut((dy + 1) * w);
            let cur = &mut head[dy * w..(dy + 1) * w];
            let next = &tail[..w];
            for (c, &n) in cur.iter_mut().zip(next) {
                if n != EXACT_INF {
                    *c = (*c).min(n + 1);
                }
            }
        }
    });

    // Phase 1b: propagate band-boundary vertical distances across bands (O(num_bands * w)).
    let (carry_down, carry_up) = if num_bands > 1 {
        let mut c_down = vec![EXACT_INF; num_bands * w];
        for b in 1..num_bands {
            let prev_r0 = (b - 1) * band_rows;
            let prev_r1 = (b * band_rows).min(h);
            let prev_len = (prev_r1 - prev_r0) as u32;
            let prev_bottom = &g[(prev_r1 - 1) * w..prev_r1 * w];
            let (src_part, dst_part) = c_down.split_at_mut(b * w);
            let prev_carry = &src_part[(b - 1) * w..b * w];
            let cur_carry = &mut dst_part[..w];
            for x in 0..w {
                let carried = prev_carry[x];
                let via_prev = if carried == EXACT_INF { EXACT_INF } else { carried + prev_len };
                cur_carry[x] = prev_bottom[x].min(via_prev);
            }
        }
        let mut c_up = vec![EXACT_INF; num_bands * w];
        for b in (0..num_bands - 1).rev() {
            let next_r0 = (b + 1) * band_rows;
            let next_r1 = ((b + 2) * band_rows).min(h);
            let next_len = (next_r1 - next_r0) as u32;
            let next_top = &g[next_r0 * w..(next_r0 + 1) * w];
            let (dst_part, src_part) = c_up.split_at_mut((b + 1) * w);
            let cur_carry = &mut dst_part[b * w..(b + 1) * w];
            let next_carry = &src_part[..w];
            for x in 0..w {
                let carried = next_carry[x];
                let via_next = if carried == EXACT_INF { EXACT_INF } else { carried + next_len };
                cur_carry[x] = next_top[x].min(via_next);
            }
        }
        (c_down, c_up)
    } else {
        (Vec::new(), Vec::new())
    };

    // Fast path: if no column has any target pixel, every output pixel is `fill`.
    let last_row = &g[(h - 1) * w..h * w];
    let any_target = if num_bands == 1 {
        last_row.iter().any(|&v| v != EXACT_INF)
    } else {
        let last_carry = &carry_down[(num_bands - 1) * w..num_bands * w];
        last_row.iter().zip(last_carry).any(|(&v, &c)| v != EXACT_INF || c != EXACT_INF)
    };
    if !any_target {
        let fill_converted = store_exact_f64(fill, o.output_type);
        let data = RasterData::new_filled(o.output_type, w * h, fill_converted);
        return build_raster_data(Grid::of(&ds.raster), data, 1, None, &ds.crs());
    }

    // Phase 2: parallel horizontal lower-envelope pass, writing directly into typed output data.
    let params = ExactPhase2 {
        w,
        h,
        band_rows,
        num_bands,
        view,
        g: &g,
        carry_down: &carry_down,
        carry_up: &carry_up,
        dist_mult,
        max_dist,
        fill,
        fixed_value: o.fixed_value,
        nodata_i32,
    };
    let mut data = RasterData::new_filled(o.output_type, w * h, 0.0);
    match &mut data {
        RasterData::U8(buf) => run_exact_phase2(buf, &params),
        RasterData::I8(buf) => run_exact_phase2(buf, &params),
        RasterData::U16(buf) => run_exact_phase2(buf, &params),
        RasterData::I16(buf) => run_exact_phase2(buf, &params),
        RasterData::U32(buf) => run_exact_phase2(buf, &params),
        RasterData::I32(buf) => run_exact_phase2(buf, &params),
        RasterData::U64(buf) => run_exact_phase2(buf, &params),
        RasterData::I64(buf) => run_exact_phase2(buf, &params),
        RasterData::F32(buf) => run_exact_phase2(buf, &params),
        RasterData::F64(buf) => run_exact_phase2(buf, &params),
    }
    build_raster_data(Grid::of(&ds.raster), data, 1, None, &ds.crs())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ds(values: Vec<f64>, w: usize, h: usize) -> RasterDataset {
        let grid = Grid { width: w, height: h, geo_transform: [0.0, 10.0, 0.0, h as f64 * 10.0, 0.0, -10.0] };
        build_raster(grid, vec![values], DataType::U8, None, &crate::crs::SpatialRef::default(), super::super::convert_value).unwrap()
    }

    fn ds_typed(values: Vec<f64>, w: usize, h: usize, dt: DataType, nodata: Option<f64>) -> RasterDataset {
        let grid = Grid { width: w, height: h, geo_transform: [0.0, 10.0, 0.0, h as f64 * 10.0, 0.0, -10.0] };
        build_raster(grid, vec![values], dt, nodata, &crate::crs::SpatialRef::default(), super::super::convert_value).unwrap()
    }

    /// Reference O(W * H * |targets|) brute-force exact Euclidean oracle.
    fn brute_force_exact(ds: &RasterDataset, o: &ProximityOptions) -> Vec<f64> {
        let (w, h) = (ds.raster.cols, ds.raster.rows);
        let src: Vec<i32> = read_ints(ds, o.band, DataType::I32).into_iter().map(|v| v as i32).collect();
        let dist_mult = if o.geo_units { ds.geo_transform()[1].abs() } else { 1.0 };
        let max_dist = match o.max_distance {
            Some(d) => d / dist_mult,
            None => f64::INFINITY,
        };
        let src_nodata = if o.use_input_nodata { ds.band_nodata(o.band) } else { None };
        let fill = o.nodata.unwrap_or(65535.0);
        let mut targets: Vec<(usize, usize)> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if is_target_val(src[y * w + x], &o.values) {
                    targets.push((x, y));
                }
            }
        }
        // Independent output cast (does not call internal `store_exact_f64` helper).
        let cast_out = |v: f64| -> f64 {
            match o.output_type {
                DataType::F32 => (v as f32) as f64,
                DataType::F64 => v,
                dt => {
                    let r = float_to_int(v, dt);
                    if r == 0.0 { 0.0 } else { r }
                }
            }
        };
        let mut out = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if is_target_val(src[idx], &o.values) {
                    out[idx] = cast_out(0.0);
                    continue;
                }
                if src_nodata.is_some_and(|nd| src[idx] as f64 == nd) || targets.is_empty() {
                    out[idx] = cast_out(fill);
                    continue;
                }
                let mut best_sq = u128::MAX;
                for &(tx, ty) in &targets {
                    let dx = x.abs_diff(tx) as u128;
                    let dy = y.abs_diff(ty) as u128;
                    let sq = dx * dx + dy * dy;
                    if sq < best_sq {
                        best_sq = sq;
                    }
                }
                let dist = (best_sq as f64).sqrt();
                let val = if dist <= max_dist {
                    match o.fixed_value {
                        Some(f) => f,
                        None => dist * dist_mult,
                    }
                } else {
                    fill
                };
                out[idx] = cast_out(val);
            }
        }
        out
    }

    fn assert_exact_matches_oracle(src: &RasterDataset, o: &ProximityOptions, label: &str) {
        let mut exact_opts = o.clone();
        exact_opts.method = ProximityMethod::Exact;
        let out = proximity(src, &exact_opts).unwrap();
        assert_eq!(out.nodata(), None, "{label}: output must declare no nodata");
        assert_eq!(out.raster.data_type, o.output_type, "{label}: output data type mismatch");
        let expected = brute_force_exact(src, &exact_opts);
        let (w, h) = (src.raster.cols, src.raster.rows);
        for y in 0..h {
            for x in 0..w {
                let got = out.raster.get(0, y as isize, x as isize);
                let exp = expected[y * w + x];
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "{label}: 0-ULP mismatch at ({x}, {y}): got {got} (0x{:016x}) vs expected {exp} (0x{:016x})",
                    got.to_bits(),
                    exp.to_bits()
                );
            }
        }
    }

    /// Deterministic SplitMix64 PRNG for reproducible test grids.
    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[test]
    fn distances() {
        assert_eq!(ProximityMethod::parse("gdal").unwrap(), ProximityMethod::Gdal);
        assert_eq!(ProximityMethod::parse("EXACT").unwrap(), ProximityMethod::Exact);
        assert!(ProximityMethod::parse("unknown").is_err());
        let mut v = vec![0.0; 25];
        v[12] = 1.0;
        let src = ds(v, 5, 5);
        let out = proximity(&src, &ProximityOptions::default()).unwrap();
        assert_eq!(out.raster.get(0, 2, 2), 0.0);
        assert_eq!(out.raster.get(0, 2, 4), 2.0);
        assert!((out.raster.get(0, 0, 0) - 8f64.sqrt()).abs() < 1e-6);
        assert_eq!(out.nodata(), None);
        let geo =
            proximity(&src, &ProximityOptions { geo_units: true, max_distance: Some(15.0), nodata: Some(-1.0), ..Default::default() })
                .unwrap();
        assert_eq!(geo.raster.get(0, 2, 3), 10.0);
        assert_eq!(geo.raster.get(0, 0, 0), -1.0);
        let fixed = proximity(&src, &ProximityOptions { fixed_value: Some(5.0), output_type: DataType::U8, ..Default::default() }).unwrap();
        assert_eq!(fixed.raster.get(0, 0, 0), 5.0);
        assert_eq!(fixed.raster.get(0, 2, 2), 0.0);
        let none = proximity(&src, &ProximityOptions { values: parse_values("7,8"), ..Default::default() }).unwrap();
        assert_eq!(none.raster.get(0, 2, 2), 65535.0);
    }

    #[test]
    fn exact_matches_brute_force_oracle_randomized_and_adversarial() {
        // 1. Randomized grids across densities, shapes, and output types (U8, I16, F32, F64).
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let shapes = [(1, 1), (1, 47), (47, 1), (13, 61), (37, 19), (64, 64), (73, 41)];
        let output_types = [DataType::U8, DataType::I16, DataType::F32, DataType::F64];
        for &(w, h) in &shapes {
            for &pct in &[1u64, 7, 40] {
                let mut vals = vec![0.0; w * h];
                for p in &mut vals {
                    if splitmix64(&mut rng) % 100 < pct {
                        *p = 1.0;
                    }
                }
                let src = ds(vals, w, h);
                for &ot in &output_types {
                    assert_exact_matches_oracle(
                        &src,
                        &ProximityOptions { output_type: ot, ..Default::default() },
                        &format!("rand {w}x{h} {pct}% {ot:?}"),
                    );
                }
            }
        }

        // 2. Adversarial diagonal corridors and sparse extreme corners.
        let (w, h) = (53, 53);
        let mut diag = vec![0.0; w * h];
        for i in 0..w {
            if i.is_multiple_of(7) {
                diag[i * w + i] = 1.0;
                diag[i * w + (w - 1 - i)] = 1.0;
            }
        }
        diag[w - 1] = 1.0;
        diag[(h - 1) * w] = 1.0;
        let diag_ds = ds(diag, w, h);
        for &ot in &output_types {
            assert_exact_matches_oracle(&diag_ds, &ProximityOptions { output_type: ot, ..Default::default() }, &format!("diagonal {ot:?}"));
        }

        // 3. No targets and all targets (including with fixed_value, max_distance=0, use_input_nodata).
        let empty_targets = ds(vec![0.0; 19 * 23], 19, 23);
        assert_exact_matches_oracle(
            &empty_targets,
            &ProximityOptions { nodata: Some(-42.5), output_type: DataType::F64, ..Default::default() },
            "no-targets F64",
        );
        assert_exact_matches_oracle(
            &empty_targets,
            &ProximityOptions { output_type: DataType::U8, ..Default::default() },
            "no-targets U8 clamped",
        );

        let all_targets = ds_typed(vec![5.0; 17 * 13], 17, 13, DataType::I16, Some(5.0));
        assert_exact_matches_oracle(
            &all_targets,
            &ProximityOptions {
                fixed_value: Some(9.0),
                max_distance: Some(0.0),
                use_input_nodata: true,
                nodata: Some(-1.0),
                output_type: DataType::F64,
                ..Default::default()
            },
            "all-targets overrides fixed/maxdist/nodata",
        );

        // 4. Options: geo_units, max_distance (including 0.0), fixed_value, use_input_nodata, values.
        let mut rich = vec![0.0; 29 * 31];
        rich[2 * 29 + 3] = 2.0; // target
        rich[25 * 29 + 21] = 7.0; // target
        rich[10 * 29 + 14] = -99.0; // nodata barrier (non-target)
        rich[11 * 29 + 14] = -99.0;
        rich[12 * 29 + 14] = -99.0;
        rich[5 * 29 + 5] = 4.0; // non-target when values=[2,7]
        let rich_ds = ds_typed(rich, 29, 31, DataType::I16, Some(-99.0));

        for &ot in &output_types {
            assert_exact_matches_oracle(
                &rich_ds,
                &ProximityOptions {
                    values: vec![2, 7],
                    geo_units: true,
                    max_distance: Some(85.0),
                    nodata: Some(-10.0),
                    use_input_nodata: true,
                    output_type: ot,
                    ..Default::default()
                },
                &format!("rich geo+maxdist+nodata {ot:?}"),
            );
            assert_exact_matches_oracle(
                &rich_ds,
                &ProximityOptions {
                    values: vec![2, 7],
                    max_distance: Some(0.0),
                    nodata: Some(-5.0),
                    fixed_value: Some(99.0),
                    use_input_nodata: true,
                    output_type: ot,
                    ..Default::default()
                },
                &format!("rich maxdist=0+fixed {ot:?}"),
            );
            assert_exact_matches_oracle(
                &rich_ds,
                &ProximityOptions {
                    values: vec![2, 7],
                    max_distance: Some(12.0),
                    nodata: Some(250.0),
                    fixed_value: Some(17.0),
                    output_type: ot,
                    ..Default::default()
                },
                &format!("rich fixed_value {ot:?}"),
            );
        }

        // 5. Float input with NaN and fractional values (read_i32_at parity with read_ints).
        let f32_vals = vec![0.0, 0.4, 0.6, f64::NAN, -0.6, 0.0, 0.0, 1.4, 0.0];
        let f32_ds = ds_typed(f32_vals, 3, 3, DataType::F32, None);
        assert_exact_matches_oracle(
            &f32_ds,
            &ProximityOptions { output_type: DataType::F64, ..Default::default() },
            "f32 fractional+nan input",
        );
    }

    #[test]
    fn exact_handles_empty_raster() {
        for (w, h) in [(0, 0), (0, 5), (5, 0)] {
            let grid = Grid { width: w, height: h, geo_transform: [0.0, 1.0, 0.0, 10.0, 0.0, -1.0] };
            let src =
                build_raster_data(grid, RasterData::new_filled(DataType::U8, 0, 0.0), 1, None, &crate::crs::SpatialRef::default()).unwrap();
            let out = proximity(&src, &ProximityOptions { method: ProximityMethod::Exact, ..Default::default() }).unwrap();
            assert_eq!((out.raster.cols, out.raster.rows), (w, h));
            assert_eq!(out.raster.data.len(), 0);
        }
    }

    #[test]
    fn sep_overflow_safety_beyond_i32_and_i64() {
        // Every case verifies the exact defining inequality of sep(i, u, gi, gu) in i128:
        //   f_u(x*) <= f_i(x*)   AND   f_i(x* - 1) < f_u(x* - 1)
        // where f_k(x) = (x - k)^2 + g_k^2.
        let cases: &[(i64, i64, i64, i64)] = &[
            // Beyond i32 sqrt limit (46,341^2 > i32::MAX):
            (100_000, 100_005, 120_000, 110_000),
            (0, 50_000, 60_000, 50_000),
            (100_000, 200_000, 150_000, 150_000),
            (123_456, 123_457, 200_000, 0),       // steep negative crossing
            (123_456, 123_457, 0, 200_000),       // steep positive crossing
            (500_000, 500_010, 500_001, 500_001), // exact integer tie at midpoint 500_005
            // Beyond i64 sqrt limit (~3.03e9^2 > i64::MAX), exercising the i128 fallback:
            (3_000_000_000, 3_000_000_010, 3_500_000_000, 3_400_000_000),
            (0, 3_000_000_000, 4_000_000_000, 3_000_000_000),
            (4_000_000_000, 4_000_000_001, 0, 4_000_000_000),
            // Exact boundary ties at small coordinates:
            (0, 1, 1, 0),
            (0, 2, 0, 0),
            (0, 1, 10, 0),
        ];
        let eval = |x: i128, k: i64, gk: i64| -> i128 {
            let dx = x - k as i128;
            let gy = gk as i128;
            dx * dx + gy * gy
        };
        for &(i, u, gi, gu) in cases {
            let x_star = sep(i, u, gi, gu);
            let fi_at = eval(x_star, i, gi);
            let fu_at = eval(x_star, u, gu);
            assert!(fu_at <= fi_at, "sep({i}, {u}, {gi}, {gu}) = {x_star}: expected f_u(x*) <= f_i(x*), got {fu_at} > {fi_at}");
            let fi_prev = eval(x_star - 1, i, gi);
            let fu_prev = eval(x_star - 1, u, gu);
            assert!(fi_prev < fu_prev, "sep({i}, {u}, {gi}, {gu}) = {x_star}: expected f_i(x*-1) < f_u(x*-1), got {fi_prev} >= {fu_prev}");
        }
    }

    #[test]
    fn exact_thread_count_determinism() {
        let (w, h) = (257, 193);
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut vals = vec![0.0; w * h];
        for v in &mut vals {
            let r = splitmix64(&mut rng) % 200;
            *v = if r == 0 {
                1.0
            } else if r == 1 {
                -99.0
            } else {
                0.0
            };
        }
        let src = ds_typed(vals, w, h, DataType::I16, Some(-99.0));
        for &ot in &[DataType::F32, DataType::F64] {
            let opts = ProximityOptions {
                values: vec![1],
                use_input_nodata: true,
                max_distance: Some(95.0),
                nodata: Some(-1.0),
                output_type: ot,
                method: ProximityMethod::Exact,
                ..Default::default()
            };
            let t1 = crate::par::with_max_threads(Some(1), || proximity(&src, &opts).unwrap());
            for cap in [Some(2), Some(4), None] {
                let tn = crate::par::with_max_threads(cap, || proximity(&src, &opts).unwrap());
                for y in 0..h {
                    for x in 0..w {
                        assert_eq!(
                            t1.raster.get(0, y as isize, x as isize).to_bits(),
                            tn.raster.get(0, y as isize, x as isize).to_bits(),
                            "bit divergence between 1T and {cap:?}T for {ot:?} at ({x}, {y})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exact_improves_on_gdal_voronoi_heuristic() {
        // Classic 3-seed disconnected discrete Voronoi cell counterexample on 15x15:
        //   S1 = (5, 12): d^2(0,0) = 169  (true minimum, exact distance = 13.0)
        //   S2 = (11, 7): d^2(0,0) = 170, beats S1 at (1,0) [149 < 160] and (1,1) [136 < 137]
        //   S3 = (1, 13): d^2(0,0) = 170, beats S1 at (0,1) [145 < 146]
        // Because all three 8-neighbors of (0,0) belong to S2 or S3, GDAL's 2-pass local
        // propagation cannot reach (0,0) from S1 and reports sqrt(170) ~= 13.0384, whereas
        // Meijster's exact EDT reports 13.0.
        let (w, h) = (15, 15);
        let mut vals = vec![0.0; w * h];
        vals[12 * w + 5] = 1.0;
        vals[7 * w + 11] = 1.0;
        vals[13 * w + 1] = 1.0;
        let src = ds(vals, w, h);
        let gdal_out = proximity(&src, &ProximityOptions { output_type: DataType::F32, ..Default::default() }).unwrap();
        let exact_out =
            proximity(&src, &ProximityOptions { output_type: DataType::F32, method: ProximityMethod::Exact, ..Default::default() })
                .unwrap();
        let oracle =
            brute_force_exact(&src, &ProximityOptions { output_type: DataType::F32, method: ProximityMethod::Exact, ..Default::default() });
        for y in 0..h {
            for x in 0..w {
                let e = exact_out.raster.get(0, y as isize, x as isize);
                let g = gdal_out.raster.get(0, y as isize, x as isize);
                assert_eq!(e.to_bits(), oracle[y * w + x].to_bits());
                assert!(e <= g + 1e-5, "exact distance {e} should never exceed GDAL heuristic {g} at ({x}, {y})");
            }
        }
        let exact_00 = exact_out.raster.get(0, 0, 0);
        let gdal_00 = gdal_out.raster.get(0, 0, 0);
        assert_eq!(exact_00, 13.0, "exact EDT at (0,0) must be sqrt(169) = 13.0");
        assert!(gdal_00 > 13.03, "expected GDAL 2-pass heuristic at (0,0) to report sqrt(170) ~= 13.0384, got {gdal_00}");
    }
}
