// SPDX-FileCopyrightText: Copyright (c) 2008, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2009-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2015, Sean Gillies <sean@mapbox.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//
// Derived from (translated to Rust and modified):
//   GDAL v3.12.2:
//     alg/rasterfill.cpp

//! Fill raster holes with GDAL's four-quadrant interpolation and optional 3×3 smoothing.
//!
//! Adapted from GDAL 3.12.2's `alg/rasterfill.cpp` (MIT; see NOTICE). Searches and
//! smoothing use Float32 samples as GDAL does. Original valid samples are copied exactly.

use crate::{Error, RasterDataset, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use wbraster::{DataType, raster::RasterData};

const FLAG_ORIG: u8 = 1;
const FLAG_FILLED: u8 = 2;
const FLAG_VALID: u8 = 4;

/// How values surrounding a hole are combined.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Interpolation {
    /// Inverse-distance weighting of the closest sample in each quadrant.
    #[default]
    InverseDistance,
    /// The nearest quadrant sample, with GDAL's tie-breaking order.
    Nearest,
}

impl Interpolation {
    /// Parses `inv_dist` or `nearest`, case-insensitively.
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "inv_dist" => Ok(Self::InverseDistance),
            "nearest" => Ok(Self::Nearest),
            _ => Err(Error::InvalidArgument(format!("unknown fill interpolation '{name}' (inv_dist, nearest)"))),
        }
    }
}

/// Options for [`fill_nodata`].
#[derive(Debug, Clone)]
pub struct FillNodataOptions<'a> {
    /// The band to fill, from 1. The output contains only this band.
    pub band: usize,
    /// Validity mask, row by row: zero marks holes; nonzero marks donors.
    /// Overrides nodata. Without it, the selected band's nodata defines holes.
    /// A caller with a lazy raster can pass its [`crate::LazyRaster::read_mask`] result.
    pub mask: Option<&'a [u8]>,
    /// Maximum search distance in pixels (100 by default); 0 searches the whole image.
    pub max_distance: f64,
    /// Interpolation method.
    pub interpolation: Interpolation,
    /// Number of 3×3 mean-filter passes on filled pixels. First/last rows are
    /// unchanged, matching GDAL. Original valid pixels are never smoothed.
    pub smoothing_iterations: usize,
}

impl Default for FillNodataOptions<'_> {
    fn default() -> Self {
        Self { band: 1, mask: None, max_distance: 100.0, interpolation: Interpolation::default(), smoothing_iterations: 0 }
    }
}

/// Converts band 1 of a validity-mask raster to bytes, as GDAL reads a mask.
/// Rejects a different size. The georeferencing is deliberately ignored.
pub fn raster_mask(mask: &RasterDataset, width: usize, height: usize) -> Result<Vec<u8>> {
    if mask.complex || mask.raster.bands == 0 || (mask.raster.cols, mask.raster.rows) != (width, height) {
        return Err(Error::InvalidArgument("the mask must be a real raster of the input's size".into()));
    }
    Ok(super::proximity::read_ints(mask, 1, DataType::U8).into_iter().map(|v| v as u8).collect())
}

trait RowIdx: Copy + Eq + Send + Sync {
    const NONE: Self;
    const ZERO: Self;
    fn from_usize(v: usize) -> Self;
    fn to_usize(self) -> usize;
}

impl RowIdx for u32 {
    const NONE: Self = u32::MAX;
    const ZERO: Self = 0;

    #[inline(always)]
    fn from_usize(v: usize) -> Self {
        v as u32
    }

    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}

impl RowIdx for usize {
    const NONE: Self = usize::MAX;
    const ZERO: Self = 0;

    #[inline(always)]
    fn from_usize(v: usize) -> Self {
        v
    }

    #[inline(always)]
    fn to_usize(self) -> usize {
        self
    }
}

enum SrcF32<'a> {
    Borrowed(&'a [f32]),
    Owned(Vec<f32>),
}

impl SrcF32<'_> {
    #[inline]
    fn as_slice(&self) -> &[f32] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v,
        }
    }
}

struct SearchSpec {
    w: usize,
    h: usize,
    max: f64,
    limit: usize,
    max_dy: usize,
    max_diag: f64,
    interpolation: Interpolation,
    dt: DataType,
}

fn make_output(ds: &RasterDataset, band_nodata: Option<f64>, data: RasterData) -> RasterDataset {
    let r = &ds.raster;
    let raster = wbraster::Raster {
        cols: r.cols,
        rows: r.rows,
        bands: 1,
        x_min: r.x_min,
        y_min: r.y_min,
        cell_size_x: r.cell_size_x,
        cell_size_y: r.cell_size_y,
        nodata: band_nodata.unwrap_or(r.nodata),
        data_type: r.data_type,
        crs: r.crs.clone(),
        metadata: r.metadata.clone(),
        data,
    };
    let mut out = RasterDataset::with_driver(raster, ds.driver, band_nodata.is_some());
    out.affine = ds.affine;
    out.geolocation = ds.geolocation.clone();
    out
}

/// Builds per-pixel flags (`FLAG_ORIG | FLAG_VALID` for original valid donors, `0` for holes).
/// Returns `None` when all pixels are valid or all pixels are invalid (no work to do).
fn build_flags(r: &wbraster::Raster, start: usize, n: usize, band_nodata: Option<f64>, mask: Option<&[u8]>) -> Option<Vec<u8>> {
    let chunk = crate::par::chunk_len(n, 1 << 16);
    let has_valid = AtomicBool::new(false);
    let has_invalid = AtomicBool::new(false);
    let mut flags = vec![0u8; n];

    match mask {
        Some(m) => {
            crate::par::chunks_mut_coarse(&mut flags, chunk, |i, fl| {
                let base = i * chunk;
                let len = fl.len();
                let mut v_any = false;
                let mut inv_any = false;
                for (f, &mv) in fl.iter_mut().zip(&m[base..base + len]) {
                    if mv != 0 {
                        *f = FLAG_ORIG | FLAG_VALID;
                        v_any = true;
                    } else {
                        inv_any = true;
                    }
                }
                if v_any {
                    has_valid.store(true, Ordering::Relaxed);
                }
                if inv_any {
                    has_invalid.store(true, Ordering::Relaxed);
                }
            });
        }
        None => match band_nodata {
            Some(nd) if super::is_integer(r.data_type) => {
                let (lo, hi) = super::type_range(r.data_type);
                if !nd.is_finite() || nd.fract() != 0.0 || nd < lo || nd > hi {
                    return None;
                }
                // Compare 64-bit samples in their own type: f64 would merge
                // adjacent integers above 2^53 and incorrectly fill donors.
                fn fill_int_flags<T: crate::pixel::Pixel>(
                    src: &[T],
                    nd: f64,
                    flags: &mut [u8],
                    chunk: usize,
                    has_valid: &AtomicBool,
                    has_invalid: &AtomicBool,
                ) {
                    let nd_t = T::from_f64(nd);
                    crate::par::chunks_mut_coarse(flags, chunk, |i, fl| {
                        let base = i * chunk;
                        let len = fl.len();
                        let mut v_any = false;
                        let mut inv_any = false;
                        for (f, &x) in fl.iter_mut().zip(&src[base..base + len]) {
                            if x != nd_t {
                                *f = FLAG_ORIG | FLAG_VALID;
                                v_any = true;
                            } else {
                                inv_any = true;
                            }
                        }
                        if v_any {
                            has_valid.store(true, Ordering::Relaxed);
                        }
                        if inv_any {
                            has_invalid.store(true, Ordering::Relaxed);
                        }
                    });
                }
                crate::pixel::with_data!(&r.data, v => {
                    fill_int_flags(&v[start..start + n], nd, &mut flags, chunk, &has_valid, &has_invalid);
                });
            }
            Some(nd) => {
                let dt = r.data_type;
                match &r.data {
                    RasterData::F32(v) => {
                        let src = &v[start..start + n];
                        crate::par::chunks_mut_coarse(&mut flags, chunk, |i, fl| {
                            let base = i * chunk;
                            let len = fl.len();
                            let mut v_any = false;
                            let mut inv_any = false;
                            for (f, &x) in fl.iter_mut().zip(&src[base..base + len]) {
                                if super::gdal_nodata_valid(x as f64, nd, DataType::F32) {
                                    *f = FLAG_ORIG | FLAG_VALID;
                                    v_any = true;
                                } else {
                                    inv_any = true;
                                }
                            }
                            if v_any {
                                has_valid.store(true, Ordering::Relaxed);
                            }
                            if inv_any {
                                has_invalid.store(true, Ordering::Relaxed);
                            }
                        });
                    }
                    RasterData::F64(v) => {
                        let src = &v[start..start + n];
                        crate::par::chunks_mut_coarse(&mut flags, chunk, |i, fl| {
                            let base = i * chunk;
                            let len = fl.len();
                            let mut v_any = false;
                            let mut inv_any = false;
                            for (f, &x) in fl.iter_mut().zip(&src[base..base + len]) {
                                if super::gdal_nodata_valid(x, nd, DataType::F64) {
                                    *f = FLAG_ORIG | FLAG_VALID;
                                    v_any = true;
                                } else {
                                    inv_any = true;
                                }
                            }
                            if v_any {
                                has_valid.store(true, Ordering::Relaxed);
                            }
                            if inv_any {
                                has_invalid.store(true, Ordering::Relaxed);
                            }
                        });
                    }
                    _ => {
                        let view = super::BandView::of(r, start / n);
                        crate::par::chunks_mut_coarse(&mut flags, chunk, |i, fl| {
                            let base = i * chunk;
                            let mut v_any = false;
                            let mut inv_any = false;
                            for (j, f) in fl.iter_mut().enumerate() {
                                if super::gdal_nodata_valid(view.get(base + j), nd, dt) {
                                    *f = FLAG_ORIG | FLAG_VALID;
                                    v_any = true;
                                } else {
                                    inv_any = true;
                                }
                            }
                            if v_any {
                                has_valid.store(true, Ordering::Relaxed);
                            }
                            if inv_any {
                                has_invalid.store(true, Ordering::Relaxed);
                            }
                        });
                    }
                }
            }
            None => return None,
        },
    }

    if has_valid.load(Ordering::Relaxed) && has_invalid.load(Ordering::Relaxed) { Some(flags) } else { None }
}

/// Computes the nearest original-valid row at or above (`top`, clamped to `max_dy`) and strictly
/// below (`below`, unclamped to match GDAL's bottom-up scan including the 1-pixel search fringe)
/// using a cache-friendly two-pass parallel row-strip prefix/suffix scan.
fn compute_column_scans<I: RowIdx>(flags: &[u8], w: usize, h: usize, max_dy: usize) -> (Vec<I>, Vec<I>) {
    let n = w * h;
    let mut top = vec![I::ZERO; n];
    let mut below = vec![I::ZERO; n];
    let threads = crate::par::threads();
    let num_strips = if threads <= 1 || h < 64 { 1 } else { (threads * 2).min(h / 16).max(1) };

    if num_strips <= 1 {
        let mut last = vec![I::NONE; w];
        for y in 0..h {
            let row_off = y * w;
            let f_row = &flags[row_off..row_off + w];
            let t_row = &mut top[row_off..row_off + w];
            let y_idx = I::from_usize(y);
            for x in 0..w {
                if f_row[x] & FLAG_ORIG != 0 {
                    last[x] = y_idx;
                }
                let l = last[x];
                t_row[x] = if l != I::NONE && y - l.to_usize() <= max_dy { l } else { I::NONE };
            }
        }
        last.fill(I::NONE);
        for y in (0..h).rev() {
            let row_off = y * w;
            let f_row = &flags[row_off..row_off + w];
            let b_row = &mut below[row_off..row_off + w];
            let y_idx = I::from_usize(y);
            for x in 0..w {
                b_row[x] = last[x];
                if f_row[x] & FLAG_ORIG != 0 {
                    last[x] = y_idx;
                }
            }
        }
        return (top, below);
    }

    let strip_rows = h.div_ceil(num_strips);
    let actual_strips = h.div_ceil(strip_rows);

    // Pass 1: per-strip first/last original donor row in each column (early-exits once all columns hit).
    let summaries: Vec<(Vec<I>, Vec<I>)> = crate::par::map_range_coarse(actual_strips, |s| {
        let y0 = s * strip_rows;
        let y1 = (y0 + strip_rows).min(h);
        let first = if s > 0 {
            let mut v = vec![I::NONE; w];
            let mut rem = w;
            for y in y0..y1 {
                let f_row = &flags[y * w..(y + 1) * w];
                let y_idx = I::from_usize(y);
                for x in 0..w {
                    if v[x] == I::NONE && f_row[x] & FLAG_ORIG != 0 {
                        v[x] = y_idx;
                        rem -= 1;
                    }
                }
                if rem == 0 {
                    break;
                }
            }
            v
        } else {
            Vec::new()
        };
        let last = if s + 1 < actual_strips {
            let mut v = vec![I::NONE; w];
            let mut rem = w;
            for y in (y0..y1).rev() {
                let f_row = &flags[y * w..(y + 1) * w];
                let y_idx = I::from_usize(y);
                for x in 0..w {
                    if v[x] == I::NONE && f_row[x] & FLAG_ORIG != 0 {
                        v[x] = y_idx;
                        rem -= 1;
                    }
                }
                if rem == 0 {
                    break;
                }
            }
            v
        } else {
            Vec::new()
        };
        (first, last)
    });

    // Tiny sequential prefix/suffix reduction across the strip boundaries.
    let mut incoming_top: Vec<Vec<I>> = Vec::with_capacity(actual_strips);
    incoming_top.push(vec![I::NONE; w]);
    for s in 0..actual_strips - 1 {
        let prev = &incoming_top[s];
        let strip_last = &summaries[s].1;
        let mut next = vec![I::NONE; w];
        for x in 0..w {
            next[x] = if strip_last[x] != I::NONE { strip_last[x] } else { prev[x] };
        }
        incoming_top.push(next);
    }

    let mut incoming_below: Vec<Vec<I>> = vec![Vec::new(); actual_strips];
    incoming_below[actual_strips - 1] = vec![I::NONE; w];
    for s in (0..actual_strips - 1).rev() {
        let next_b = &incoming_below[s + 1];
        let strip_first = &summaries[s + 1].0;
        let mut cur = vec![I::NONE; w];
        for x in 0..w {
            cur[x] = if strip_first[x] != I::NONE { strip_first[x] } else { next_b[x] };
        }
        incoming_below[s] = cur;
    }
    drop(summaries);

    // Pass 2: fill `top` (top-down) and `below` (bottom-up) per strip while `flags` stays hot in L2.
    struct StripWork<'a, I> {
        top: &'a mut [I],
        below: &'a mut [I],
        last: Vec<I>,
        next: Vec<I>,
    }
    let strip_px = strip_rows * w;
    let work: Vec<StripWork<'_, I>> = top
        .chunks_mut(strip_px)
        .zip(below.chunks_mut(strip_px))
        .zip(incoming_top)
        .zip(incoming_below)
        .map(|(((top, below), last), next)| StripWork { top, below, last, next })
        .collect();

    crate::par::for_each_owned_coarse(work, |s, mut strip| {
        let y0 = s * strip_rows;
        let rows = strip.top.len() / w;
        for ry in 0..rows {
            let y = y0 + ry;
            let f_row = &flags[y * w..(y + 1) * w];
            let t_row = &mut strip.top[ry * w..(ry + 1) * w];
            let y_idx = I::from_usize(y);
            for x in 0..w {
                if f_row[x] & FLAG_ORIG != 0 {
                    strip.last[x] = y_idx;
                }
                let l = strip.last[x];
                t_row[x] = if l != I::NONE && y - l.to_usize() <= max_dy { l } else { I::NONE };
            }
        }
        for ry in (0..rows).rev() {
            let y = y0 + ry;
            let f_row = &flags[y * w..(y + 1) * w];
            let b_row = &mut strip.below[ry * w..(ry + 1) * w];
            let y_idx = I::from_usize(y);
            for x in 0..w {
                b_row[x] = strip.next[x];
                if f_row[x] & FLAG_ORIG != 0 {
                    strip.next[x] = y_idx;
                }
            }
        }
    });

    (top, below)
}

/// Runs the column scans and parallel 4-quadrant hole search using row index type `I`.
fn run_search<I: RowIdx>(src: &[f32], values: &mut [f32], flags: &mut [u8], spec: &SearchSpec) {
    let (w, h) = (spec.w, spec.h);
    let (top, below) = compute_column_scans::<I>(flags, w, h, spec.max_dy);

    let threads = crate::par::threads();
    let chunk_rows = (h / (threads * 16).max(1)).clamp(1, 16);
    let chunk_px = chunk_rows * w;
    let w_m1 = w - 1;
    let max = spec.max;
    let max_p1 = max + 1.0;
    let max_p1_sq = max_p1 * max_p1;
    let limit = spec.limit;
    let max_diag = spec.max_diag;
    let interpolation = spec.interpolation;
    let dt = spec.dt;

    let work: Vec<(&mut [f32], &mut [u8])> = values.chunks_mut(chunk_px).zip(flags.chunks_mut(chunk_px)).collect();

    crate::par::for_each_owned_coarse(work, |c, (val_chunk, flag_chunk)| {
        let y_base = c * chunk_rows;
        let rows = val_chunk.len() / w;
        for ry in 0..rows {
            let y = y_base + ry;
            let row_off = ry * w;
            let val_row = &mut val_chunk[row_off..row_off + w];
            let flag_row = &mut flag_chunk[row_off..row_off + w];
            let top_row = &top[y * w..(y + 1) * w];
            let below_row = &below[y * w..(y + 1) * w];
            let y_f = y as f64;

            for x in 0..w {
                if flag_row[x] & FLAG_ORIG != 0 {
                    continue;
                }
                let x_f = x as f64;
                let mut distances = [max_p1; 4];
                // Cached `distances[q] * distances[q]` preserves GDAL's exact
                // `sq < fl(sqrt(s))^2` rounding tie rule without repeating the multiply.
                let mut dist_sq = [max_p1_sq; 4];
                let mut samples = [0f32; 4];
                let mut search = limit;

                // step == 0: cx = x, dx = 0, only lower-indexed quadrants q = 0 (top) and q = 1 (below).
                let cy0 = top_row[x];
                if cy0 != I::NONE {
                    let cy = cy0.to_usize();
                    let dy = cy as f64 - y_f;
                    let sq = dy * dy;
                    if sq < dist_sq[0] {
                        let d = sq.sqrt();
                        distances[0] = d;
                        dist_sq[0] = d * d;
                        samples[0] = src[cy * w + x];
                    }
                }
                let cy1 = below_row[x];
                if cy1 != I::NONE {
                    let cy = cy1.to_usize();
                    let dy = cy as f64 - y_f;
                    let sq = dy * dy;
                    if sq < dist_sq[1] {
                        let d = sq.sqrt();
                        distances[1] = d;
                        dist_sq[1] = d * d;
                        samples[1] = src[cy * w + x];
                    }
                }

                let mut step = 1usize;
                while step <= search {
                    let left = x.saturating_sub(step);
                    let right = x.saturating_add(step).min(w_m1);
                    let dx_l = left as f64 - x_f;
                    let dx_l_sq = dx_l * dx_l;
                    let dx_r = right as f64 - x_f;
                    let dx_r_sq = dx_r * dx_r;

                    if dx_l_sq >= dist_sq[0].max(dist_sq[1]) && dx_r_sq >= dist_sq[2].max(dist_sq[3]) {
                        break;
                    }

                    if dx_l_sq < dist_sq[0] {
                        let cy0 = top_row[left];
                        if cy0 != I::NONE {
                            let cy = cy0.to_usize();
                            let dy = cy as f64 - y_f;
                            let sq = dx_l_sq + dy * dy;
                            if sq < dist_sq[0] {
                                let d = sq.sqrt();
                                distances[0] = d;
                                dist_sq[0] = d * d;
                                samples[0] = src[cy * w + left];
                            }
                        }
                    }
                    if dx_l_sq < dist_sq[1] {
                        let cy1 = below_row[left];
                        if cy1 != I::NONE {
                            let cy = cy1.to_usize();
                            let dy = cy as f64 - y_f;
                            let sq = dx_l_sq + dy * dy;
                            if sq < dist_sq[1] {
                                let d = sq.sqrt();
                                distances[1] = d;
                                dist_sq[1] = d * d;
                                samples[1] = src[cy * w + left];
                            }
                        }
                    }
                    if dx_r_sq < dist_sq[2] {
                        let cy2 = top_row[right];
                        if cy2 != I::NONE {
                            let cy = cy2.to_usize();
                            let dy = cy as f64 - y_f;
                            let sq = dx_r_sq + dy * dy;
                            if sq < dist_sq[2] {
                                let d = sq.sqrt();
                                distances[2] = d;
                                dist_sq[2] = d * d;
                                samples[2] = src[cy * w + right];
                            }
                        }
                    }
                    if dx_r_sq < dist_sq[3] {
                        let cy3 = below_row[right];
                        if cy3 != I::NONE {
                            let cy = cy3.to_usize();
                            let dy = cy as f64 - y_f;
                            let sq = dx_r_sq + dy * dy;
                            if sq < dist_sq[3] {
                                let d = sq.sqrt();
                                distances[3] = d;
                                dist_sq[3] = d * d;
                                samples[3] = src[cy * w + right];
                            }
                        }
                    }

                    if step & 3 == 0 {
                        search = distances.iter().copied().fold(0.0, f64::max).floor().min(max_diag) as usize;
                    }
                    step += 1;
                }

                let mut accepted = true;
                let result = match interpolation {
                    Interpolation::Nearest => {
                        let mut best = max_p1;
                        let mut value = None;
                        for q in 0..4 {
                            if distances[q] < best {
                                best = distances[q];
                                value = Some(samples[q]);
                            }
                        }
                        // GDAL marks a candidate in the one-pixel search fringe as
                        // filled, writes zero, but excludes it from smoothing donors.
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
                    // GDAL stores the interpolation into the destination type before smoothing.
                    val_row[x] = super::convert_value(value as f64, dt) as f32;
                    flag_row[x] |= FLAG_FILLED | if accepted { FLAG_VALID } else { 0 };
                }
            }
        }
    });
}

/// Fills holes in one band using GDAL's four-quadrant search. Returns a single-band
/// raster with the source's type, nodata and georeferencing. Pixels without donors
/// within the search fringe are unchanged. As in GDAL, nearest interpolation
/// writes zero when a quadrant candidate lies just beyond the distance limit
/// (but less than one pixel beyond it). Complex bands are rejected.
///
/// ```no_run
/// use terrio::ops::fill_nodata::{fill_nodata, FillNodataOptions};
/// let src = terrio::open_raster("dem.tif")?;
/// let filled = fill_nodata(&src, &FillNodataOptions::default())?;
/// terrio::write_raster_dataset(&filled, "filled.tif", &Default::default())?;
/// # Ok::<(), terrio::Error>(())
/// ```
pub fn fill_nodata(ds: &RasterDataset, o: &FillNodataOptions<'_>) -> Result<RasterDataset> {
    let r = &ds.raster;
    let (w, h) = (r.cols, r.rows);
    if ds.complex {
        return Err(Error::Unsupported("fill nodata requires real-valued bands".into()));
    }
    if o.band == 0 || o.band > r.bands || w == 0 || h == 0 {
        return Err(Error::InvalidArgument("fill nodata needs a nonempty raster and an existing band (from 1)".into()));
    }
    if !o.max_distance.is_finite() || o.max_distance < 0.0 {
        return Err(Error::InvalidArgument("maximum search distance must be finite and nonnegative".into()));
    }
    if o.mask.is_some_and(|m| m.len() != w * h) {
        return Err(Error::InvalidArgument("the mask's size differs from the raster's".into()));
    }
    let n = w * h;
    let start = (o.band - 1) * n;
    let band_nodata = ds.band_nodata(o.band);

    let Some(mut flags) = build_flags(r, start, n, band_nodata, o.mask) else {
        // Copy only the selected band when nothing needs filling.
        let data = crate::pixel::map_data!(&r.data, v => v[start..start + n].to_vec());
        return Ok(make_output(ds, band_nodata, data));
    };

    // Borrow F32 bands directly without allocating a widened f64 copy; convert other types once
    // via `Pixel::to_f64(x) as f32` to preserve exact band_f64 -> f32 rounding semantics.
    let chunk = crate::par::chunk_len(n, 1 << 16);
    let src_f32 = match &r.data {
        RasterData::F32(v) => SrcF32::Borrowed(&v[start..start + n]),
        _ => {
            let mut buf = vec![0.0f32; n];
            crate::pixel::with_data!(&r.data, v => {
                let band_slice = &v[start..start + n];
                crate::par::chunks_mut_coarse(&mut buf, chunk, |i, o_chunk| {
                    let base = i * chunk;
                    let len = o_chunk.len();
                    for (dst, &x) in o_chunk.iter_mut().zip(&band_slice[base..base + len]) {
                        *dst = crate::pixel::Pixel::to_f64(x) as f32;
                    }
                });
            });
            SrcF32::Owned(buf)
        }
    };

    let mut values = vec![0.0f32; n];
    {
        let src_slice = src_f32.as_slice();
        crate::par::chunks_mut_coarse(&mut values, chunk, |i, dst| {
            let base = i * chunk;
            dst.copy_from_slice(&src_slice[base..base + dst.len()]);
        });
    }

    let max_diag = w.max(h) as f64 + 1.0;
    let max = if o.max_distance == 0.0 { max_diag } else { o.max_distance };
    // A donor beyond the image diagonal can never improve a result. Bounding the
    // scan also avoids converting an unbounded user distance to an integer.
    let limit = max.floor().min(max_diag) as usize;
    let max_dy = if max >= h as f64 { h } else { max.floor() as usize };
    let spec = SearchSpec { w, h, max, limit, max_dy, max_diag, interpolation: o.interpolation, dt: r.data_type };

    if h < u32::MAX as usize {
        run_search::<u32>(src_f32.as_slice(), &mut values, &mut flags, &spec);
    } else {
        run_search::<usize>(src_f32.as_slice(), &mut values, &mut flags, &spec);
    }
    drop(src_f32);

    // An implicit nodata mask is recomputed from the interpolated band by GDAL.
    // An explicit mask instead keeps the donor flags set by the search (notably
    // for zero values in nearest interpolation's search fringe).
    if o.smoothing_iterations > 0 && h > 2 {
        let dt = r.data_type;
        if o.mask.is_none() {
            match band_nodata {
                Some(nd) => {
                    crate::par::chunks_mut_coarse(&mut flags, chunk, |i, fl| {
                        let base = i * chunk;
                        let len = fl.len();
                        for (f, &v) in fl.iter_mut().zip(&values[base..base + len]) {
                            if super::gdal_nodata_valid(v as f64, nd, dt) {
                                *f |= FLAG_VALID;
                            } else {
                                *f &= !FLAG_VALID;
                            }
                        }
                    });
                }
                None => {
                    crate::par::chunks_mut_coarse(&mut flags, chunk, |_, fl| {
                        for f in fl.iter_mut() {
                            *f |= FLAG_VALID;
                        }
                    });
                }
            }
        }

        let mut next = vec![0.0f32; n];
        next[..w].copy_from_slice(&values[..w]);
        next[(h - 1) * w..].copy_from_slice(&values[(h - 1) * w..]);

        let threads = crate::par::threads();
        let interior_rows = h - 2;
        let smooth_chunk_rows = (interior_rows / (threads * 8).max(1)).clamp(1, 32);
        let smooth_chunk_px = smooth_chunk_rows * w;

        for iter in 0..o.smoothing_iterations {
            let copy_unfilled = iter == 0;
            crate::par::chunks_mut_coarse(&mut next[w..(h - 1) * w], smooth_chunk_px, |c, next_chunk| {
                let y_base = 1 + c * smooth_chunk_rows;
                let rows = next_chunk.len() / w;
                for ry in 0..rows {
                    let y = y_base + ry;
                    let next_row = &mut next_chunk[ry * w..(ry + 1) * w];
                    let f_curr = &flags[y * w..(y + 1) * w];
                    let v_curr = &values[y * w..(y + 1) * w];
                    if copy_unfilled {
                        next_row.copy_from_slice(v_curr);
                    }
                    if !f_curr.iter().any(|&f| f & FLAG_FILLED != 0) {
                        continue;
                    }
                    let f_prev = &flags[(y - 1) * w..y * w];
                    let f_next = &flags[(y + 1) * w..(y + 2) * w];
                    let v_prev = &values[(y - 1) * w..y * w];
                    let v_next = &values[(y + 1) * w..(y + 2) * w];

                    for x in 0..w {
                        if f_curr[x] & FLAG_FILLED == 0 {
                            continue;
                        }
                        let (mut sum, mut count) = (0f32, 0f32);
                        if x > 0 && x + 1 < w {
                            for (vr, fr) in [(v_prev, f_prev), (v_curr, f_curr), (v_next, f_next)] {
                                for cx in x - 1..=x + 1 {
                                    if fr[cx] & FLAG_VALID != 0 {
                                        sum += vr[cx];
                                        count += 1.0;
                                    }
                                }
                            }
                        } else {
                            let x0 = x.saturating_sub(1);
                            let x1 = x.saturating_add(1).min(w - 1);
                            for (vr, fr) in [(v_prev, f_prev), (v_curr, f_curr), (v_next, f_next)] {
                                for cx in x0..=x1 {
                                    if fr[cx] & FLAG_VALID != 0 {
                                        sum += vr[cx];
                                        count += 1.0;
                                    }
                                }
                            }
                        }
                        next_row[x] = if count > 0.0 { sum / count } else { v_curr[x] };
                    }
                }
            });
            std::mem::swap(&mut values, &mut next);
        }
    }

    let dt = r.data_type;
    let out_data = if dt == DataType::F32 {
        RasterData::F32(values)
    } else {
        macro_rules! writeback {
            ($src:expr, $t:ty) => {{
                let src_band = &$src[start..start + n];
                let mut dst = vec![<$t>::default(); n];
                crate::par::chunks_mut_coarse(&mut dst, chunk, |i, out_chunk| {
                    let base = i * chunk;
                    let len = out_chunk.len();
                    out_chunk.copy_from_slice(&src_band[base..base + len]);
                    let fl = &flags[base..base + len];
                    let vals = &values[base..base + len];
                    for j in 0..len {
                        if fl[j] & FLAG_FILLED != 0 {
                            out_chunk[j] = super::convert_value(vals[j] as f64, dt) as $t;
                        }
                    }
                });
                dst
            }};
        }
        match &r.data {
            RasterData::U8(v) => RasterData::U8(writeback!(v, u8)),
            RasterData::I8(v) => RasterData::I8(writeback!(v, i8)),
            RasterData::U16(v) => RasterData::U16(writeback!(v, u16)),
            RasterData::I16(v) => RasterData::I16(writeback!(v, i16)),
            RasterData::U32(v) => RasterData::U32(writeback!(v, u32)),
            RasterData::I32(v) => RasterData::I32(writeback!(v, i32)),
            RasterData::U64(v) => RasterData::U64(writeback!(v, u64)),
            RasterData::I64(v) => RasterData::I64(writeback!(v, i64)),
            RasterData::F32(_) => unreachable!("handled above"),
            RasterData::F64(v) => RasterData::F64(writeback!(v, f64)),
        }
    };

    Ok(make_output(ds, band_nodata, out_data))
}

/// Verbatim copy of the pre-optimization serial `fill_nodata` implementation (`850aac58`)
/// retained strictly for differential parity testing and apples-to-apples benchmarking.
#[doc(hidden)]
pub fn fill_nodata_serial_reference(ds: &RasterDataset, o: &FillNodataOptions<'_>) -> Result<RasterDataset> {
    let r = &ds.raster;
    let (w, h) = (r.cols, r.rows);
    if ds.complex {
        return Err(Error::Unsupported("fill nodata requires real-valued bands".into()));
    }
    if o.band == 0 || o.band > r.bands || w == 0 || h == 0 {
        return Err(Error::InvalidArgument("fill nodata needs a nonempty raster and an existing band (from 1)".into()));
    }
    if !o.max_distance.is_finite() || o.max_distance < 0.0 {
        return Err(Error::InvalidArgument("maximum search distance must be finite and nonnegative".into()));
    }
    if o.mask.is_some_and(|m| m.len() != w * h) {
        return Err(Error::InvalidArgument("the mask's size differs from the raster's".into()));
    }
    let n = w * h;
    let start = (o.band - 1) * n;
    let raw = super::band_f64(r, o.band - 1);
    let band_nodata = ds.band_nodata(o.band);
    let mut valid: Vec<bool> = match o.mask {
        Some(m) => m.iter().map(|v| *v != 0).collect(),
        None => match band_nodata {
            Some(nd) if super::is_integer(r.data_type) => {
                let (lo, hi) = super::type_range(r.data_type);
                if !nd.is_finite() || nd.fract() != 0.0 || nd < lo || nd > hi {
                    vec![true; n]
                } else {
                    fn mask<T: crate::pixel::Pixel>(v: &[T], nd: f64) -> Vec<bool> {
                        let nd = T::from_f64(nd);
                        v.iter().map(|x| *x != nd).collect()
                    }
                    crate::pixel::with_data!(&r.data, v => mask(&v[start..start + n], nd))
                }
            }
            Some(nd) => super::sieve::nodata_mask(&raw, nd, r.data_type),
            None => vec![true; w * h],
        },
    };
    let raster = wbraster::Raster {
        cols: w,
        rows: h,
        bands: 1,
        x_min: r.x_min,
        y_min: r.y_min,
        cell_size_x: r.cell_size_x,
        cell_size_y: r.cell_size_y,
        nodata: band_nodata.unwrap_or(r.nodata),
        data_type: r.data_type,
        crs: r.crs.clone(),
        metadata: r.metadata.clone(),
        data: crate::pixel::map_data!(&r.data, v => v[start..start + n].to_vec()),
    };
    let mut out = RasterDataset::with_driver(raster, ds.driver, band_nodata.is_some());
    out.affine = ds.affine;
    out.geolocation = ds.geolocation.clone();
    if valid.iter().all(|v| *v) || valid.iter().all(|v| !*v) {
        return Ok(out);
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
                values[p] = super::convert_value(value as f64, r.data_type) as f32;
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
    if o.mask.is_none() {
        valid = match band_nodata {
            Some(nd) => super::sieve::nodata_mask(&values.iter().map(|v| *v as f64).collect::<Vec<_>>(), nd, r.data_type),
            None => vec![true; n],
        };
    }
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
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            if filled[p] {
                out.raster.set(0, y as isize, x as isize, super::convert_value(values[p] as f64, r.data_type))?;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{Grid, build_raster, convert_value};
    use wbraster::DataType;

    fn source(values: Vec<f64>, w: usize, h: usize, nodata: Option<f64>) -> RasterDataset {
        build_raster(
            Grid { width: w, height: h, geo_transform: [0.0, 1.0, 0.0, h as f64, 0.0, -1.0] },
            vec![values],
            DataType::F32,
            nodata,
            &Default::default(),
            convert_value,
        )
        .unwrap()
    }

    fn source_typed(values: Vec<f64>, w: usize, h: usize, dt: DataType, nodata: Option<f64>) -> RasterDataset {
        build_raster(
            Grid { width: w, height: h, geo_transform: [0.0, 1.0, 0.0, h as f64, 0.0, -1.0] },
            vec![values],
            dt,
            nodata,
            &Default::default(),
            convert_value,
        )
        .unwrap()
    }

    fn assert_raster_bit_identical(actual: &RasterDataset, expected: &RasterDataset, ctx: &str) {
        assert_eq!(actual.raster.data_type, expected.raster.data_type, "{ctx}: dtype");
        assert_eq!(actual.raster.cols, expected.raster.cols, "{ctx}: cols");
        assert_eq!(actual.raster.rows, expected.raster.rows, "{ctx}: rows");
        match (&actual.raster.data, &expected.raster.data) {
            (RasterData::F32(a), RasterData::F32(b)) => {
                assert_eq!(a.len(), b.len(), "{ctx}: len");
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{ctx}: f32 mismatch at {i}: actual={x} ({:#x}) vs expected={y} ({:#x})",
                        x.to_bits(),
                        y.to_bits()
                    );
                }
            }
            (RasterData::F64(a), RasterData::F64(b)) => {
                assert_eq!(a.len(), b.len(), "{ctx}: len");
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{ctx}: f64 mismatch at {i}: actual={x} ({:#x}) vs expected={y} ({:#x})",
                        x.to_bits(),
                        y.to_bits()
                    );
                }
            }
            (RasterData::U8(a), RasterData::U8(b)) => assert_eq!(a, b, "{ctx}"),
            (RasterData::I8(a), RasterData::I8(b)) => assert_eq!(a, b, "{ctx}"),
            (RasterData::U16(a), RasterData::U16(b)) => assert_eq!(a, b, "{ctx}"),
            (RasterData::I16(a), RasterData::I16(b)) => assert_eq!(a, b, "{ctx}"),
            (RasterData::U32(a), RasterData::U32(b)) => assert_eq!(a, b, "{ctx}"),
            (RasterData::I32(a), RasterData::I32(b)) => assert_eq!(a, b, "{ctx}"),
            (RasterData::U64(a), RasterData::U64(b)) => assert_eq!(a, b, "{ctx}"),
            (RasterData::I64(a), RasterData::I64(b)) => assert_eq!(a, b, "{ctx}"),
            _ => panic!("{ctx}: mismatched RasterData variants"),
        }
    }

    fn assert_parity_all_modes(ds: &RasterDataset, o: &FillNodataOptions<'_>, ctx: &str) {
        let ref_out = fill_nodata_serial_reference(ds, o).unwrap();
        let par_out = fill_nodata(ds, o).unwrap();
        let one_out = crate::par::with_max_threads(Some(1), || fill_nodata(ds, o)).unwrap();
        let eight_out = crate::par::with_max_threads(Some(8), || fill_nodata(ds, o)).unwrap();
        assert_raster_bit_identical(&par_out, &ref_out, &format!("{ctx} (par vs serial ref)"));
        assert_raster_bit_identical(&one_out, &ref_out, &format!("{ctx} (1T vs serial ref)"));
        assert_raster_bit_identical(&eight_out, &ref_out, &format!("{ctx} (8T vs serial ref)"));
        assert_raster_bit_identical(&par_out, &one_out, &format!("{ctx} (par vs 1T)"));
    }

    /// Deterministic synthetic DEM with disks + single-pixel voids + edge holes + negative zero.
    fn synthetic_dem(w: usize, h: usize, nodata: f64) -> Vec<f64> {
        let mut data = vec![0.0f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let fx = x as f64 / w as f64;
                let fy = y as f64 / h as f64;
                data[y * w + x] = 100.0 + 40.0 * (fx * 9.0).sin() + 25.0 * (fy * 7.0).cos() + 0.1 * (x as f64 - y as f64);
            }
        }
        // Carve deterministic disks (including on edges/corners) and single-pixel voids.
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            s.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let n_disks = ((w * h) / 2500).max(6);
        for d in 0..n_disks {
            let cx = if d == 0 {
                0isize
            } else if d == 1 {
                w as isize - 1
            } else {
                (next_u64() as usize % w) as isize
            };
            let cy = if d == 0 {
                0isize
            } else if d == 1 {
                h as isize - 1
            } else {
                (next_u64() as usize % h) as isize
            };
            let r = (2 + (next_u64() as usize % 19)) as isize;
            for dy in -r..=r {
                let y = cy + dy;
                if y < 0 || y >= h as isize {
                    continue;
                }
                for dx in -r..=r {
                    let x = cx + dx;
                    if x >= 0 && x < w as isize && dx * dx + dy * dy <= r * r {
                        data[y as usize * w + x as usize] = nodata;
                    }
                }
            }
        }
        for v in &mut data {
            if next_u64() % 200 == 0 {
                *v = nodata;
            }
        }
        data
    }

    #[test]
    fn gdal_quadrants_and_ties() {
        let ds = source(vec![0., 1., 2., 3., -9999., 5., 6., 7., 8.], 3, 3, Some(-9999.));
        let options = FillNodataOptions { max_distance: 1.0, ..Default::default() };
        let filled = fill_nodata(&ds, &options).unwrap();
        assert_eq!(super::super::band_f64(&filled.raster, 0), vec![0., 1., 2., 3., (13.0f32 / 3.0) as f64, 5., 6., 7., 8.]);
        let nearest = fill_nodata(&ds, &FillNodataOptions { interpolation: Interpolation::Nearest, ..options }).unwrap();
        assert_eq!(nearest.raster.get(0, 1, 1), 1.0);
        assert_eq!(ds.raster.get(0, 1, 1), -9999.0);
    }

    #[test]
    fn masks_distance_nan_and_edges() {
        let ds = source(vec![9., 0., 0., 0., 0., 0.], 6, 1, None);
        let mask = [1, 0, 0, 0, 0, 0];
        let filled = fill_nodata(&ds, &FillNodataOptions { mask: Some(&mask), max_distance: 2.0, ..Default::default() }).unwrap();
        assert_eq!(super::super::band_f64(&filled.raster, 0), vec![9., 9., 9., 0., 0., 0.]);
        let filled = fill_nodata(&ds, &FillNodataOptions { mask: Some(&mask), max_distance: 0.0, ..Default::default() }).unwrap();
        assert_eq!(super::super::band_f64(&filled.raster, 0), vec![9.; 6]);
        let ds = source(vec![f64::NAN, 7., f64::NAN], 1, 3, Some(f64::NAN));
        let filled = fill_nodata(&ds, &Default::default()).unwrap();
        assert_eq!(super::super::band_f64(&filled.raster, 0), vec![7.; 3]);
        let empty = fill_nodata(&ds, &FillNodataOptions { mask: Some(&[0, 0, 0]), smoothing_iterations: 2, ..Default::default() }).unwrap();
        assert!(empty.raster.get(0, 0, 0).is_nan());
        assert_eq!(empty.raster.get(0, 1, 0), 7.0);
    }

    #[test]
    fn preserves_typed_donors_and_rotated_grid() {
        let mut ds = source(vec![1., 0., 3.], 3, 1, Some(0.));
        ds.raster.data = RasterData::U64(vec![9_007_199_254_740_993, 0, 9_007_199_254_740_995]);
        ds.raster.data_type = DataType::U64;
        ds.affine = Some([3., 2., 1., 4., 1., -2.]);
        let filled = fill_nodata(&ds, &FillNodataOptions { smoothing_iterations: 3, ..Default::default() }).unwrap();
        assert_eq!(filled.affine, ds.affine);
        let RasterData::U64(v) = &filled.raster.data else {
            panic!("dtype changed");
        };
        assert_eq!(v[0], 9_007_199_254_740_993);
        assert_eq!(v[2], 9_007_199_254_740_995);
        ds.raster.nodata = 9_007_199_254_740_992.0;
        let unchanged = fill_nodata(&ds, &FillNodataOptions::default()).unwrap();
        let RasterData::U64(v) = &unchanged.raster.data else {
            panic!("dtype changed");
        };
        assert_eq!(v, &[9_007_199_254_740_993, 0, 9_007_199_254_740_995]);
    }

    #[test]
    fn rejects_invalid_options() {
        let ds = source(vec![1.], 1, 1, None);
        for distance in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(fill_nodata(&ds, &FillNodataOptions { max_distance: distance, ..Default::default() }).is_err());
        }
        assert!(fill_nodata(&ds, &FillNodataOptions { band: 0, ..Default::default() }).is_err());
        assert!(fill_nodata(&ds, &FillNodataOptions { mask: Some(&[]), ..Default::default() }).is_err());
        assert!(Interpolation::parse("cubic").is_err());
    }

    #[test]
    fn differential_parity_interpolations_masks_and_smoothing() {
        // Height >= 128 exercises multi-strip parallel column scans and multi-chunk search/smoothing.
        let (w, h) = (137, 193);
        let nodata = -9999.0;
        let data = synthetic_dem(w, h, nodata);
        let ds = source(data.clone(), w, h, Some(nodata));
        let explicit_mask: Vec<u8> = data.iter().map(|&v| u8::from(v != nodata)).collect();

        for interp in [Interpolation::InverseDistance, Interpolation::Nearest] {
            for smooth in [0, 1, 2] {
                for max_dist in [6.5, 25.0, 0.0] {
                    let o_implicit = FillNodataOptions {
                        max_distance: max_dist,
                        interpolation: interp,
                        smoothing_iterations: smooth,
                        ..Default::default()
                    };
                    assert_parity_all_modes(&ds, &o_implicit, &format!("implicit {interp:?} s={smooth} d={max_dist}"));

                    let o_explicit = FillNodataOptions {
                        mask: Some(&explicit_mask),
                        max_distance: max_dist,
                        interpolation: interp,
                        smoothing_iterations: smooth,
                        ..Default::default()
                    };
                    assert_parity_all_modes(&ds, &o_explicit, &format!("explicit {interp:?} s={smooth} d={max_dist}"));
                }
            }
        }
    }

    #[test]
    fn differential_parity_fringe_edges_nan_neg_zero_and_all_valid_or_nodata() {
        // 1-pixel search fringe for Nearest (both above and strictly below) + explicit vs implicit mask.
        let (w, h) = (21, 97);
        let mut data = vec![-9999.0; w * h];
        // Valid pixels only on row 0, row 96, and a sparse interior band so below-fringe triggers at max_distance=3.2.
        for x in 0..w {
            data[x] = 10.0 + x as f64;
            data[(h - 1) * w + x] = 50.0 + x as f64;
            if x % 3 == 0 {
                data[48 * w + x] = -0.0;
            }
        }
        let ds = source(data.clone(), w, h, Some(-9999.0));
        let mask: Vec<u8> = data.iter().map(|&v| u8::from(v != -9999.0)).collect();
        for interp in [Interpolation::Nearest, Interpolation::InverseDistance] {
            for smooth in [0, 1, 2] {
                for max_dist in [0.5, 3.2, 10.0] {
                    assert_parity_all_modes(
                        &ds,
                        &FillNodataOptions {
                            max_distance: max_dist,
                            interpolation: interp,
                            smoothing_iterations: smooth,
                            ..Default::default()
                        },
                        &format!("fringe-implicit {interp:?} s={smooth} d={max_dist}"),
                    );
                    assert_parity_all_modes(
                        &ds,
                        &FillNodataOptions {
                            mask: Some(&mask),
                            max_distance: max_dist,
                            interpolation: interp,
                            smoothing_iterations: smooth,
                            ..Default::default()
                        },
                        &format!("fringe-explicit {interp:?} s={smooth} d={max_dist}"),
                    );
                }
            }
        }

        // NaN nodata + negative zero donors across multi-strip height.
        let mut nan_data = synthetic_dem(64, 130, f64::NAN);
        nan_data[5] = -0.0;
        nan_data[64 * 65 + 31] = -0.0;
        let ds_nan = source(nan_data, 64, 130, Some(f64::NAN));
        for interp in [Interpolation::InverseDistance, Interpolation::Nearest] {
            for smooth in [0, 2] {
                assert_parity_all_modes(
                    &ds_nan,
                    &FillNodataOptions { max_distance: 15.0, interpolation: interp, smoothing_iterations: smooth, ..Default::default() },
                    &format!("nan {interp:?} s={smooth}"),
                );
            }
        }

        // All-valid and all-nodata edge cases.
        let ds_all_valid = source(vec![42.0; 128 * 96], 128, 96, Some(-9999.0));
        assert_parity_all_modes(&ds_all_valid, &FillNodataOptions { smoothing_iterations: 2, ..Default::default() }, "all-valid");
        let ds_all_nodata = source(vec![-9999.0; 128 * 96], 128, 96, Some(-9999.0));
        assert_parity_all_modes(&ds_all_nodata, &FillNodataOptions { smoothing_iterations: 2, ..Default::default() }, "all-nodata");
    }

    #[test]
    fn differential_parity_multiple_data_types() {
        let (w, h) = (96, 140);
        let cases = [
            (DataType::F32, -9999.0, -1e6, 1e6),
            (DataType::F64, -9999.0, -1e6, 1e6),
            (DataType::U8, 0.0, 1.0, 250.0),
            (DataType::I8, -128.0, -100.0, 100.0),
            (DataType::I16, -32768.0, -500.0, 500.0),
            (DataType::U16, 65535.0, 10.0, 40000.0),
            (DataType::U32, 0.0, 1.0, 50000.0),
            (DataType::I32, -9999.0, -5000.0, 5000.0),
            (DataType::U64, 0.0, 1.0, 10000.0),
            (DataType::I64, -9999.0, -5000.0, 5000.0),
        ];
        for (dt, nd, lo, hi) in cases {
            let mut vals = synthetic_dem(w, h, nd);
            for v in &mut vals {
                if *v != nd {
                    *v = (*v).clamp(lo, hi);
                }
            }
            let ds = source_typed(vals, w, h, dt, Some(nd));
            for interp in [Interpolation::InverseDistance, Interpolation::Nearest] {
                for smooth in [0, 1, 2] {
                    assert_parity_all_modes(
                        &ds,
                        &FillNodataOptions {
                            max_distance: 20.0,
                            interpolation: interp,
                            smoothing_iterations: smooth,
                            ..Default::default()
                        },
                        &format!("dtype {dt:?} {interp:?} s={smooth}"),
                    );
                }
            }
        }
    }

    #[test]
    fn differential_parity_fl_sqrt_sq_tie_rule() {
        // Construct distances where fl(sqrt(s))^2 > s (e.g., s = 2 -> sqrt(2)^2 > 2 in f64,
        // s = 5 -> sqrt(5)^2 > 5, s = 10 -> sqrt(10)^2 > 10) with distinct donor values at
        // equal-squared-distance positions so any violation of GDAL's exact tie rule is caught.
        let (w, h) = (17, 17);
        let mut data = vec![-9999.0; w * h];
        for y in 0..h {
            for x in 0..w {
                if (x == 0 || x == w - 1 || y == 0 || y == h - 1) || ((x + y) % 5 == 0 && (x != 8 || y != 8)) {
                    data[y * w + x] = (y * 100 + x) as f64 + 0.125;
                }
            }
        }
        // Explicitly place distinct donors at (7,6) & (6,7) [sq=5] and (5,7) & (7,5) [sq=10] around (8,8).
        data[6 * w + 7] = 111.5;
        data[7 * w + 6] = 222.5;
        data[5 * w + 7] = 333.5;
        data[7 * w + 5] = 444.5;
        data[8 * w + 8] = -9999.0;
        let ds = source(data, w, h, Some(-9999.0));
        for interp in [Interpolation::InverseDistance, Interpolation::Nearest] {
            for smooth in [0, 2] {
                assert_parity_all_modes(
                    &ds,
                    &FillNodataOptions { max_distance: 12.0, interpolation: interp, smoothing_iterations: smooth, ..Default::default() },
                    &format!("sqrt-tie {interp:?} s={smooth}"),
                );
            }
        }
    }

    #[test]
    fn differential_parity_degenerate_1d_grids() {
        for (w, h) in [(1, 1), (1, 19), (19, 1), (1, 128), (128, 1)] {
            let mut vals = vec![-9999.0; w * h];
            for (i, v) in vals.iter_mut().enumerate() {
                if i % 3 == 0 {
                    *v = 10.0 + i as f64 * 1.25;
                }
            }
            let ds = source(vals, w, h, Some(-9999.0));
            for interp in [Interpolation::InverseDistance, Interpolation::Nearest] {
                for smooth in [0, 2] {
                    assert_parity_all_modes(
                        &ds,
                        &FillNodataOptions {
                            max_distance: 10.0,
                            interpolation: interp,
                            smoothing_iterations: smooth,
                            ..Default::default()
                        },
                        &format!("1d {w}x{h} {interp:?} s={smooth}"),
                    );
                }
            }
        }
    }
}
