// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2007-2010, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 1999, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2007-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2009, Phil Vachon <philippe at cowpig.ca>
// SPDX-FileCopyrightText: Copyright (c) 2025, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//
// Derived from (translated to Rust and modified):
//   GDAL v3.12.0:
//     gcore/overview.cpp
//     gcore/gdal_misc.cpp
//   GDAL v3.13.2:
//     gcore/overview.cpp (GDALResampleChunkC32R)
//     gcore/gdal_priv_templates.hpp (sGDALCopyWord from float to signed integers)

//! Real-band overview arithmetic follows `gcore/overview.cpp` in GDAL 3.12.0: the source windows of
//! each overview pixel, nearest neighbour at `0.5 + i * ratio`, the coverage-weighted average in
//! GDAL's work data type (with its factor-of-two paths, the order of their additions included, and
//! its replacement of averages equal to the nodata value), and the most frequent value. Terrio's
//! minimum and maximum (which GDAL's `gdaladdo` does not offer) use the same windows. Complex bands
//! average as GDAL 3.13.2's `GDALResampleChunkC32R`: an unweighted window, in `CFloat32`.
//!
//! The windows are clamped to the source chunk GDAL reads them from, so the per-band chunking of
//! `GDALRegenerateOverviewsEx` (full-width chunks of source rows) is reproduced by computing each
//! chunk's overview rows from that chunk only (see [`ex_chunk_rows`]).

use crate::drivers::gtiff_write::AddOverviewsResampling as Method;
use crate::raster::DataType;

/// The type GDAL computes averages in (`GDALGetOvrWorkDataType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Work {
    U8,
    U16,
    F32,
    F64,
}

fn work_type(dt: DataType) -> Work {
    match dt {
        DataType::U8 => Work::U8,
        DataType::U16 => Work::U16,
        DataType::I8 | DataType::I16 | DataType::F32 => Work::F32,
        _ => Work::F64,
    }
}

/// The size in bytes of the values GDAL reads a chunk in, for its chunk sizes: of a complex value
/// (both parts) when `complex`, which GDAL averages in `CFloat32`.
pub(crate) fn work_size(method: Method, dt: DataType, complex: bool) -> usize {
    if complex {
        return 2 * if method == Method::Average { 4 } else { dt.size_bytes() };
    }
    match method {
        Method::Average => match work_type(dt) {
            Work::U8 => 1,
            Work::U16 => 2,
            Work::F32 => 4,
            Work::F64 => 8,
        },
        _ => dt.size_bytes(),
    }
}

/// The source rows of each chunk `GDALRegenerateOverviewsEx` reads a band of `width` x `height`
/// pixels in blocks of `block_rows` rows by, for overviews up to `max_factor` times smaller:
/// `None` when it hands the band to `GDALRegenerateOverviewsMultiBand` instead (chunks over 10 MB
/// of a tiled band that is not `complex`), whose windows are not clamped.
pub(crate) fn ex_chunk_rows(
    width: usize,
    height: usize,
    block: (usize, usize),
    max_factor: usize,
    value_size: usize,
    complex: bool,
) -> Option<usize> {
    let rows = block.1.max(2 * max_factor).max(1);
    if ex_chunk_oversized(width, block, max_factor, value_size) {
        // GDAL hands tiled bands to GDALRegenerateOverviewsMultiBand, except complex ones.
        return if block.0 < width && !complex { None } else { Some(rows) };
    }
    let size = |rows: usize| value_size * rows * width;
    let mut rows = rows;
    while size(rows) < EX_CHUNK_MAX / 2 {
        rows *= 2;
    }
    Some(rows.min(height.max(1)).max(1))
}

/// GDAL's `GDAL_OVR_CHUNK_MAX_SIZE` default: the bytes of a chunk `GDALRegenerateOverviewsEx` reads.
const EX_CHUNK_MAX: usize = 10 * 1024 * 1024;

/// Whether the smallest chunk `GDALRegenerateOverviewsEx` would read (of [`ex_chunk_rows`]) is over
/// its maximum size, when it computes the overviews some other way.
pub(crate) fn ex_chunk_oversized(width: usize, block: (usize, usize), max_factor: usize, value_size: usize) -> bool {
    value_size * block.1.max(2 * max_factor).max(1) * width > EX_CHUNK_MAX
}

/// The rows of each chunk of [`ex_chunk_rows`] rows: `(source rows, overview rows)` for an
/// overview of `out_rows` rows of an image of `rows` rows, as `GDALRegenerateOverviewsEx` assigns
/// them.
pub(crate) fn ex_chunks(rows: usize, out_rows: usize, chunk: usize) -> Vec<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    let ratio = rows as f64 / out_rows as f64;
    let mut out = Vec::new();
    let mut y = 0;
    while y < rows {
        let n = chunk.min(rows - y);
        let d0 = (0.5 + y as f64 / ratio) as usize;
        let d1 = if y + n == rows { out_rows } else { ((0.5 + (y + n) as f64 / ratio) as usize).min(out_rows) };
        if d0 < out_rows {
            out.push((y..y + n, d0..d1.max(d0)));
        }
        y += n;
    }
    out
}

/// A source band: its values over rows `rows` (all `width` columns) of an image of `height` rows,
/// and which are valid (for the methods other than nearest: GDAL's nodata or mask band).
pub(crate) struct Band<'a> {
    pub(crate) values: &'a [f64],
    pub(crate) valid: Option<&'a [bool]>,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) rows: std::ops::Range<usize>,
}

/// What the overview is computed as.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Target {
    /// The overview's size.
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// The data type of the source and the overview.
    pub(crate) data_type: DataType,
    /// The band's nodata value.
    pub(crate) nodata: Option<f64>,
    pub(crate) method: Method,
    /// Whether the band is a part (real or imaginary) of a complex band, which GDAL averages with
    /// `GDALResampleChunkC32R`: unweighted, in `CFloat32`, without nodata or mask.
    pub(crate) complex: bool,
}

/// Computes overview rows `out_rows` (all columns) of `band`, its windows clamped to the source
/// rows `chunk`, with the factor-of-two average's groups of pixels counted from column
/// `group_origin`. Returns the overview values (of the overview's data type, as `f64`).
pub(crate) fn resample(
    band: &Band,
    t: &Target,
    out_rows: std::ops::Range<usize>,
    chunk: std::ops::Range<usize>,
    group_origin: usize,
) -> Vec<f64> {
    // Coarse row groups preserve each pixel's visitation/tie order. Workers fill
    // disjoint output slices directly and reuse their mode counters.
    if t.method == Method::Mode {
        let mut out = vec![0.0; out_rows.len() * t.width];
        if out_rows.len() > 16 && out.len() >= 65536 {
            crate::par::chunks_mut_coarse(&mut out, 16 * t.width, |i, rows| {
                mode_rows(band, t, out_rows.start + i * 16, chunk.clone(), rows);
            });
        } else {
            mode_rows(band, t, out_rows.start, chunk, &mut out);
        }
        return out;
    }
    if t.complex && t.method == Method::Average {
        return complex_average(band, t, out_rows, chunk);
    }
    let rx = band.width as f64 / t.width as f64;
    let ry = band.height as f64 / t.height as f64;
    let (cx0, cx1) = (0usize, band.width);
    let (cy0, cy1) = (chunk.start.max(band.rows.start), chunk.end.min(band.rows.end));
    let at = |x: usize, y: usize| band.values[(y - band.rows.start) * band.width + x];
    let ok = |x: usize, y: usize| band.valid.is_none_or(|v| v[(y - band.rows.start) * band.width + x]);
    let mut out = Vec::with_capacity(out_rows.len() * t.width);
    match t.method {
        Method::Nearest => {
            let xs: Vec<usize> = (0..t.width).map(|i| ((0.5 + i as f64 * rx) as usize).max(cx0).min(cx1 - 1)).collect();
            for i in out_rows {
                let y = ((0.5 + i as f64 * ry) as usize).max(cy0).min(cy1 - 1);
                out.extend(xs.iter().map(|&x| at(x, y)));
            }
        }
        _ => {
            let xs: Vec<XWindow> = (0..t.width).map(|i| XWindow::new(i, rx, cx0, cx1)).collect();
            let spacing_two = xs.windows(2).all(|w| w[0].x1 == w[1].x0) && xs.iter().all(|w| w.x1 - w.x0 == 2);
            let unit_x_weights = spacing_two && xs.iter().all(|w| w.left == 1.0 && w.right == 1.0);
            let average = Average::new(t);
            for i in out_rows {
                let (y0, y1, fy0, fy1) = window(i, ry, cy0, cy1);
                match t.method {
                    Method::Average => average.row(&mut out, band, &xs, (y0, y1, fy0, fy1), spacing_two, unit_x_weights, group_origin),
                    Method::Mode => unreachable!(),
                    Method::Min | Method::Max => {
                        for w in &xs {
                            let mut best: Option<f64> = None;
                            for y in y0..y1 {
                                for x in w.x0..w.x1 {
                                    let v = at(x, y);
                                    let valid = ok(x, y) && !v.is_nan() && t.nodata.is_none_or(|nd| v != nd);
                                    if valid {
                                        best = Some(match best {
                                            None => v,
                                            Some(b) if t.method == Method::Min => b.min(v),
                                            Some(b) => b.max(v),
                                        });
                                    }
                                }
                            }
                            out.push(best.unwrap_or(t.nodata.unwrap_or(0.0)));
                        }
                    }
                    Method::Nearest => unreachable!(),
                }
            }
        }
    }
    out
}

/// The source window `[start, end)` of overview line or column `i` of `out` lines at `ratio`, in a
/// source of `size` lines whose lines from `lo` are read, as `GDALResampleChunkC32R` takes it: it
/// may be empty.
fn complex_window(i: usize, out: usize, ratio: f64, size: usize, lo: usize) -> (usize, usize) {
    let mut a = ((0.5 + i as f64 * ratio) as usize).max(lo);
    let mut b = (0.5 + (i + 1) as f64 * ratio) as usize;
    if b == a {
        b += 1;
    }
    if b > size || i + 1 == out {
        if a == size && size > lo {
            a = size - 1;
        }
        b = size;
    }
    (a, b)
}

/// The average of a part of a complex band, as GDAL's `GDALResampleChunkC32R` (GDAL 3.13): the
/// values in `CFloat32` summed in `f64` over unweighted windows, always clamped to the source
/// chunk's last line, the mean back in `CFloat32`, then stored in the band's type. GDAL
/// ignores nodata and masks there.
fn complex_average(band: &Band, t: &Target, out_rows: std::ops::Range<usize>, chunk: std::ops::Range<usize>) -> Vec<f64> {
    let rx = band.width as f64 / t.width as f64;
    let ry = band.height as f64 / t.height as f64;
    let (cy0, cy1) = (chunk.start.max(band.rows.start), chunk.end.min(band.rows.end));
    let xs: Vec<(usize, usize)> = (0..t.width).map(|i| complex_window(i, t.width, rx, band.width, 0)).collect();
    let mut out = Vec::with_capacity(out_rows.len() * t.width);
    for i in out_rows {
        let (y0, y1) = complex_window(i, t.height, ry, band.height, cy0);
        let y1 = y1.min(cy1);
        for &(x0, x1) in &xs {
            let (mut total, mut count) = (0.0f64, 0usize);
            for y in y0..y1 {
                let row = &band.values[(y - band.rows.start) * band.width..];
                for &v in &row[x0..x1] {
                    total += v as f32 as f64;
                    count += 1;
                }
            }
            // An empty overlap explicitly produces zero rather than dividing by zero.
            // This also defines the result for a window clipped outside the source chunk.
            let mean = if count == 0 { 0.0f32 } else { (total / count as f64) as f32 };
            out.push(store_cfloat32(mean, t.data_type));
        }
    }
    out
}

/// A part of a `CFloat32` value written to a complex band of `dt` parts (GDAL's `sGDALCopyWord`
/// from `float`): integers rounded half away from zero in `float` and clamped, NaN as 0.
/// The `float` addition itself rounds at large magnitudes, as in GDAL 3.13.2: for example,
/// 8388609.0 plus 0.5 becomes 8388610.0 before conversion to CInt32.
fn store_cfloat32(v: f32, dt: DataType) -> f64 {
    if !matches!(dt, DataType::I16 | DataType::I32) {
        return v as f64;
    }
    if v.is_nan() {
        return 0.0;
    }
    let rounded = if v >= 0.0 { v + 0.5 } else { v - 0.5 };
    match dt {
        DataType::I16 => rounded.clamp(i16::MIN as f32, i16::MAX as f32).trunc() as f64,
        _ if v >= i32::MAX as f32 => i32::MAX as f64,
        _ if v <= i32::MIN as f32 => i32::MIN as f64,
        _ => rounded.trunc() as f64,
    }
}

/// Fill consecutive Mode rows without allocating a second output buffer.
fn mode_rows(band: &Band, t: &Target, first: usize, chunk: std::ops::Range<usize>, out: &mut [f64]) {
    let rx = band.width as f64 / t.width as f64;
    let ry = band.height as f64 / t.height as f64;
    let (cy0, cy1) = (chunk.start.max(band.rows.start), chunk.end.min(band.rows.end));
    let at = |x: usize, y: usize| band.values[(y - band.rows.start) * band.width + x];
    let ok = |x: usize, y: usize| band.valid.is_none_or(|v| v[(y - band.rows.start) * band.width + x]);
    let xs: Vec<_> = (0..t.width).map(|i| XWindow::new(i, rx, 0, band.width)).collect();
    let mut mode = Mode::new();
    for (i, row) in out.chunks_mut(t.width).enumerate() {
        let (y0, y1, _, _) = window(first + i, ry, cy0, cy1);
        for (value, w) in row.iter_mut().zip(&xs) {
            *value = mode.sample(w, (y0, y1), &at, &ok, band.valid.is_some(), t);
        }
    }
}

/// The source window `[start, end)` of overview line or column `i` at `ratio`, clamped to
/// `[lo, hi)`, with the weights GDAL gives its first and last source lines.
fn window(i: usize, ratio: f64, lo: usize, hi: usize) -> (usize, usize, f64, f64) {
    let f0 = i as f64 * ratio;
    let mut a = ((f0 + 1e-8) as usize).max(lo);
    let f1 = (i + 1) as f64 * ratio;
    let mut b = (f1 - 1e-8).ceil() as usize;
    if b == a {
        b += 1;
    }
    b = b.min(hi);
    if a >= b {
        a = b.saturating_sub(1);
    }
    let first = if a + 1 == b { 1.0 } else { 1.0 - (f0 - a as f64) };
    let last = 1.0 - (b as f64 - f1);
    (a, b, first, last)
}

/// A column's source window and weights (GDAL's `PrecomputedXValue`).
struct XWindow {
    x0: usize,
    x1: usize,
    left: f64,
    right: f64,
    full_line: f64,
}

impl XWindow {
    fn new(i: usize, ratio: f64, lo: usize, hi: usize) -> Self {
        let (x0, x1, left, right) = window(i, ratio, lo, hi);
        let mut full_line = left;
        if x0 + 1 < x1 {
            full_line += (x1 - x0 - 2) as f64;
            full_line += right;
        }
        Self { x0, x1, left, right, full_line }
    }
}

/// GDAL's average (`GDALResampleChunk_AverageOrRMS_T`), in its work type.
struct Average {
    work: Work,
    data_type: DataType,
    nodata: Option<f64>,
    /// The nodata value in the work type, and its replacement.
    work_nodata: f64,
    replacement: f64,
}

impl Average {
    fn new(t: &Target) -> Self {
        let work = work_type(t.data_type);
        let to_work = |v: f64| match work {
            Work::U8 => (v as i64).clamp(0, 255) as f64,
            Work::U16 => (v as i64).clamp(0, 65535) as f64,
            Work::F32 => v as f32 as f64,
            Work::F64 => v,
        };
        let work_nodata = t.nodata.map_or(0.0, to_work);
        let replacement = t.nodata.map_or(0.0, |nd| to_work(replacement_value(t.data_type, nd)));
        Self { work, data_type: t.data_type, nodata: t.nodata, work_nodata, replacement }
    }

    /// A value of the work type as the overview stores it (GDALCopyWords to its type).
    fn store(&self, v: f64) -> f64 {
        match (self.work, self.data_type) {
            (Work::U8, _) | (Work::U16, _) | (Work::F64, DataType::F64) | (Work::F32, DataType::F32) => v,
            _ => super::convert_value(v, self.data_type),
        }
    }

    fn finish(&self, v: f64) -> f64 {
        let v = match self.work {
            Work::F32 => v as f32 as f64,
            _ => v,
        };
        let v = if self.nodata.is_some() && v == self.work_nodata { self.replacement } else { v };
        self.store(v)
    }

    #[allow(clippy::too_many_arguments)]
    fn row(
        &self,
        out: &mut Vec<f64>,
        band: &Band,
        xs: &[XWindow],
        (y0, y1, bottom, top): (usize, usize, f64, f64),
        spacing_two: bool,
        unit_x_weights: bool,
        group_origin: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        if spacing_two && y1 == y0 + 2 && !xs.is_empty() {
            let n = xs.len();
            let x0 = xs[0].x0;
            let row0_start = (y0 - band.rows.start) * band.width + x0;
            let row1_start = (y0 + 1 - band.rows.start) * band.width + x0;
            let r0 = &band.values[row0_start..row0_start + 2 * n];
            let r1 = &band.values[row1_start..row1_start + 2 * n];
            match band.valid {
                None => {
                    if self.work == Work::F32 {
                        let g0 = group_origin.min(n);
                        let grouped_end = g0 + (n - g0) / 4 * 4;
                        let q = 0.25f32;
                        for i in 0..g0 {
                            let (a, b, c, d) = (r0[2 * i] as f32, r0[2 * i + 1] as f32, r1[2 * i] as f32, r1[2 * i + 1] as f32);
                            out.push(self.store((q * a + q * b + q * c + q * d) as f64));
                        }
                        if grouped_end > g0 {
                            let count = grouped_end - g0;
                            let start = out.len();
                            out.resize(start + count, 0.0);
                            let dst = &mut out[start..start + count];
                            simd::avg2x2_f32_unmasked(&r0[2 * g0..2 * grouped_end], &r1[2 * g0..2 * grouped_end], dst);
                            if self.data_type != DataType::F32 {
                                for v in dst {
                                    *v = self.store(*v);
                                }
                            }
                        }
                        for i in grouped_end..n {
                            let (a, b, c, d) = (r0[2 * i] as f32, r0[2 * i + 1] as f32, r1[2 * i] as f32, r1[2 * i + 1] as f32);
                            out.push(self.store((q * a + q * b + q * c + q * d) as f64));
                        }
                        return;
                    }
                    if matches!(self.work, Work::U8 | Work::U16) {
                        let start = out.len();
                        out.resize(start + n, 0.0);
                        simd::avg2x2_u8_u16_unmasked(r0, r1, &mut out[start..start + n]);
                        return;
                    }
                }
                Some(valid) if unit_x_weights && bottom == 1.0 && top == 1.0 => {
                    let v0 = &valid[row0_start..row0_start + 2 * n];
                    let v1 = &valid[row1_start..row1_start + 2 * n];
                    if self.work == Work::F32 {
                        let start = out.len();
                        out.resize(start + n, 0.0);
                        let dst = &mut out[start..start + n];
                        simd::avg2x2_f32_masked(r0, r1, v0, v1, self.nodata.is_some(), self.work_nodata, self.replacement, dst);
                        if self.data_type != DataType::F32 {
                            for v in dst {
                                *v = self.store(*v);
                            }
                        }
                        return;
                    }
                    if matches!(self.work, Work::U8 | Work::U16) {
                        let start = out.len();
                        out.resize(start + n, 0.0);
                        simd::avg2x2_u8_u16_masked(
                            r0,
                            r1,
                            v0,
                            v1,
                            self.nodata.is_some(),
                            self.work_nodata,
                            self.replacement,
                            &mut out[start..start + n],
                        );
                        return;
                    }
                }
                _ => {}
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = unit_x_weights;
        self.row_scalar(out, band, xs, (y0, y1, bottom, top), spacing_two, group_origin);
    }

    #[allow(clippy::too_many_arguments)]
    fn row_scalar(
        &self,
        out: &mut Vec<f64>,
        band: &Band,
        xs: &[XWindow],
        (y0, y1, bottom, top): (usize, usize, f64, f64),
        spacing_two: bool,
        group_origin: usize,
    ) {
        let at = |x: usize, y: usize| band.values[(y - band.rows.start) * band.width + x];
        let ok = |x: usize, y: usize| band.valid.is_none_or(|v| v[(y - band.rows.start) * band.width + x]);
        let masked = band.valid.is_some();
        let integer = matches!(self.work, Work::U8 | Work::U16);
        if spacing_two && y1 == y0 + 2 && !masked {
            // Factor-of-two windows without a nodata mask: GDAL's optimized paths.
            let group = match self.work {
                Work::F32 => 4,
                Work::F64 => 2,
                _ => 1,
            };
            let n = xs.len();
            let tail = n - group_origin.min(n);
            let grouped_end = group_origin.min(n) + tail / group * group;
            for (i, w) in xs.iter().enumerate() {
                let (a, b, c, d) = (at(w.x0, y0), at(w.x0 + 1, y0), at(w.x0, y0 + 1), at(w.x0 + 1, y0 + 1));
                let v = if integer {
                    ((a + b + c + d) as u64 + 2) as f64 / 4.0
                } else {
                    let in_group = i >= group_origin && i < grouped_end;
                    match (self.work, in_group) {
                        (Work::F32, true) => {
                            let q = 0.25f32;
                            let (a, b, c, d) = (a as f32, b as f32, c as f32, d as f32);
                            ((q * a + q * c) + (q * b + q * d)) as f64
                        }
                        (Work::F32, false) => {
                            let q = 0.25f32;
                            let (a, b, c, d) = (a as f32, b as f32, c as f32, d as f32);
                            (q * a + q * b + q * c + q * d) as f64
                        }
                        (_, true) => (0.25 * a + 0.25 * c) + (0.25 * b + 0.25 * d),
                        (_, false) => 0.25 * a + 0.25 * b + 0.25 * c + 0.25 * d,
                    }
                };
                let v = if integer { v.floor() } else { v };
                out.push(self.store(v));
            }
            return;
        }
        let mut full_column = bottom;
        if y0 + 1 < y1 {
            full_column += (y1 - y0 - 2) as f64;
            full_column += top;
        }
        for w in xs {
            if !masked {
                let (mul, inv) = if integer {
                    (1.0, 1.0)
                } else {
                    let m = ((y1 - y0) * (w.x1 - w.x0)) as f64;
                    (m, 1.0 / m)
                };
                let mut total = 0.0;
                for y in y0..y1 {
                    let mut line = at(w.x0, y) * inv * w.left;
                    if w.x0 + 1 < w.x1 {
                        for x in w.x0 + 1..w.x1 - 1 {
                            line += at(x, y) * inv;
                        }
                        line += at(w.x1 - 1, y) * inv * w.right;
                    }
                    let wy = if y == y0 {
                        bottom
                    } else if y + 1 == y1 {
                        top
                    } else {
                        1.0
                    };
                    total += line * wy;
                }
                let weight = w.full_line * full_column;
                let v = if integer { (total / weight + 0.5).floor() } else { mul * (total / weight) };
                out.push(self.finish(v));
                continue;
            }
            let (mut count, mut total, mut weight) = (0usize, 0.0, 0.0);
            for y in y0..y1 {
                let (mut line, mut line_weight) = (0.0, 0.0);
                if ok(w.x0, y) {
                    count += 1;
                    line_weight = w.left;
                    line = at(w.x0, y) * w.left;
                }
                if w.x0 < w.x1 - 1 {
                    for x in w.x0 + 1..w.x1 - 1 {
                        if ok(x, y) {
                            count += 1;
                            line_weight += 1.0;
                            line += at(x, y);
                        }
                    }
                    let x = w.x1 - 1;
                    if ok(x, y) {
                        count += 1;
                        line_weight += w.right;
                        line += at(x, y) * w.right;
                    }
                }
                let wy = if y == y0 {
                    bottom
                } else if y + 1 == y1 {
                    top
                } else {
                    1.0
                };
                total += line * wy;
                weight += line_weight * wy;
            }
            if count == 0 {
                out.push(self.store(self.work_nodata));
                continue;
            }
            let v = if integer { (total / weight + 0.5).floor() } else { total / weight };
            out.push(self.finish(v));
        }
    }
}

#[inline]
fn scalar_u8_u16_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
    for (i, dst) in out.iter_mut().enumerate() {
        let (a, b, c, d) = (r0[2 * i], r0[2 * i + 1], r1[2 * i], r1[2 * i + 1]);
        *dst = (((a + b + c + d) as u64 + 2) as f64 / 4.0).floor();
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn scalar_u8_u16_masked(
    r0: &[f64],
    r1: &[f64],
    v0: &[bool],
    v1: &[bool],
    has_nodata: bool,
    work_nodata: f64,
    replacement: f64,
    out: &mut [f64],
) {
    for (i, dst) in out.iter_mut().enumerate() {
        let (a, b, c, d) = (r0[2 * i], r0[2 * i + 1], r1[2 * i], r1[2 * i + 1]);
        let (va, vb, vc, vd) = (v0[2 * i], v0[2 * i + 1], v1[2 * i], v1[2 * i + 1]);
        let mut count = 0usize;
        let (mut l0, mut w0) = (0.0, 0.0);
        if va {
            count += 1;
            w0 = 1.0;
            l0 = a;
        }
        if vb {
            count += 1;
            w0 += 1.0;
            l0 += b;
        }
        let (mut l1, mut w1) = (0.0, 0.0);
        if vc {
            count += 1;
            w1 = 1.0;
            l1 = c;
        }
        if vd {
            count += 1;
            w1 += 1.0;
            l1 += d;
        }
        if count == 0 {
            *dst = work_nodata;
            continue;
        }
        let total = (0.0 + l0) + l1;
        let weight = w0 + w1;
        let v = (total / weight + 0.5).floor();
        *dst = if has_nodata && v == work_nodata { replacement } else { v };
    }
}

/// Runtime-dispatched x86-64 AVX2 / AVX-512F 2x2 AVERAGE reduction kernels.
///
/// Every path preserves 0 ULP bitwise equality with [`Average::row_scalar`] on all non-NaN outputs
/// (`-0.0` and infinities included). `f32` NaN outputs are NaN in both, but their sign and payload
/// bits are unspecified:
/// - Unmasked `f32` (`in_group`) uses exact IEEE-754 mul/add in GDAL's order
///   `((0.25f32 * a + 0.25f32 * c) + (0.25f32 * b + 0.25f32 * d))` without FMA contraction.
/// - Masked 2x2 paths use exact `(+0.0 + (a_m + b_m)) + (c_m + d_m)` in `f64`, then exact
///   division, work-type rounding, nodata-collision replacement, and empty-window fill.
/// - Unmasked `u8`/`u16` uses exact `((a + b) + c) + d` and integer `(sum + 2) >> 2` when in
///   the exact `i32` range, falling back to scalar otherwise.
#[cfg(target_arch = "x86_64")]
mod simd {
    use super::{scalar_u8_u16_masked, scalar_u8_u16_unmasked};
    use std::arch::x86_64::*;

    const MAX_I32_SAFE: f64 = 2_147_483_645.0;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load4_pd(src: &[f64; 4]) -> __m256d {
        // SAFETY: `src` is a valid reference to 4 contiguous `f64` values (32 bytes); unaligned load.
        unsafe { _mm256_loadu_pd(src.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store4_pd(dst: &mut [f64; 4], v: __m256d) {
        // SAFETY: `dst` is a valid mutable reference to 4 contiguous `f64` values (32 bytes); unaligned store.
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), v) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load8_pd(src: &[f64; 8]) -> __m512d {
        // SAFETY: `src` is a valid reference to 8 contiguous `f64` values (64 bytes); unaligned load.
        unsafe { _mm512_loadu_pd(src.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn store8_pd(dst: &mut [f64; 8], v: __m512d) {
        // SAFETY: `dst` is a valid mutable reference to 8 contiguous `f64` values (64 bytes); unaligned store.
        unsafe { _mm512_storeu_pd(dst.as_mut_ptr(), v) }
    }

    #[inline]
    fn scalar_f32_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        let q = 0.25f32;
        for (i, dst) in out.iter_mut().enumerate() {
            let (a, b, c, d) = (r0[2 * i] as f32, r0[2 * i + 1] as f32, r1[2 * i] as f32, r1[2 * i + 1] as f32);
            *dst = ((q * a + q * c) + (q * b + q * d)) as f64;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn scalar_f32_masked(
        r0: &[f64],
        r1: &[f64],
        v0: &[bool],
        v1: &[bool],
        has_nodata: bool,
        work_nodata: f64,
        replacement: f64,
        out: &mut [f64],
    ) {
        for (i, dst) in out.iter_mut().enumerate() {
            let (a, b, c, d) = (r0[2 * i], r0[2 * i + 1], r1[2 * i], r1[2 * i + 1]);
            let (va, vb, vc, vd) = (v0[2 * i], v0[2 * i + 1], v1[2 * i], v1[2 * i + 1]);
            let mut count = 0usize;
            let (mut l0, mut w0) = (0.0, 0.0);
            if va {
                count += 1;
                w0 = 1.0;
                l0 = a;
            }
            if vb {
                count += 1;
                w0 += 1.0;
                l0 += b;
            }
            let (mut l1, mut w1) = (0.0, 0.0);
            if vc {
                count += 1;
                w1 = 1.0;
                l1 = c;
            }
            if vd {
                count += 1;
                w1 += 1.0;
                l1 += d;
            }
            if count == 0 {
                *dst = work_nodata;
                continue;
            }
            let total = (0.0 + l0) + l1;
            let weight = w0 + w1;
            let v = (total / weight) as f32 as f64;
            *dst = if has_nodata && v == work_nodata { replacement } else { v };
        }
    }

    /// AVX2 2x2 unmasked `f32` average (`((0.25*a + 0.25*c) + (0.25*b + 0.25*d))`), 4 pixels/iter.
    #[target_feature(enable = "avx2")]
    pub(super) fn avx2_avg2x2_f32_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        let q = _mm256_set1_ps(0.25f32);
        let n4 = out.len() / 4;
        for g in 0..n4 {
            let s = g * 8;
            let f0_lo = _mm256_cvtpd_ps(load4_pd(r0[s..s + 4].try_into().expect("4 f64")));
            let f0_hi = _mm256_cvtpd_ps(load4_pd(r0[s + 4..s + 8].try_into().expect("4 f64")));
            let v0 = _mm256_set_m128(f0_hi, f0_lo);
            let f1_lo = _mm256_cvtpd_ps(load4_pd(r1[s..s + 4].try_into().expect("4 f64")));
            let f1_hi = _mm256_cvtpd_ps(load4_pd(r1[s + 4..s + 8].try_into().expect("4 f64")));
            let v1 = _mm256_set_m128(f1_hi, f1_lo);
            let vsum = _mm256_add_ps(_mm256_mul_ps(q, v0), _mm256_mul_ps(q, v1));
            let h = _mm256_hadd_ps(vsum, vsum);
            let px = _mm_movelh_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps::<1>(h));
            let d = g * 4;
            store4_pd((&mut out[d..d + 4]).try_into().expect("4 f64"), _mm256_cvtps_pd(px));
        }
        let done = n4 * 4;
        if done < out.len() {
            scalar_f32_unmasked(&r0[2 * done..], &r1[2 * done..], &mut out[done..]);
        }
    }

    /// AVX-512F+DQ 2x2 unmasked `f32` average, 8 pixels/iter with AVX2 remainder.
    #[target_feature(enable = "avx512f,avx512dq,avx2")]
    pub(super) fn avx512f_avg2x2_f32_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        let q = _mm512_set1_ps(0.25f32);
        let idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0);
        let idx_odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0);
        let n8 = out.len() / 8;
        for g in 0..n8 {
            let s = g * 16;
            let f0_lo = _mm512_cvtpd_ps(load8_pd(r0[s..s + 8].try_into().expect("8 f64")));
            let f0_hi = _mm512_cvtpd_ps(load8_pd(r0[s + 8..s + 16].try_into().expect("8 f64")));
            let v0 = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(f0_lo), f0_hi);
            let f1_lo = _mm512_cvtpd_ps(load8_pd(r1[s..s + 8].try_into().expect("8 f64")));
            let f1_hi = _mm512_cvtpd_ps(load8_pd(r1[s + 8..s + 16].try_into().expect("8 f64")));
            let v1 = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(f1_lo), f1_hi);
            let vsum = _mm512_add_ps(_mm512_mul_ps(q, v0), _mm512_mul_ps(q, v1));
            let evens = _mm512_castps512_ps256(_mm512_permutexvar_ps(idx_even, vsum));
            let odds = _mm512_castps512_ps256(_mm512_permutexvar_ps(idx_odd, vsum));
            let px = _mm256_add_ps(evens, odds);
            let d = g * 8;
            store8_pd((&mut out[d..d + 8]).try_into().expect("8 f64"), _mm512_cvtps_pd(px));
        }
        let done = n8 * 8;
        if done < out.len() {
            avx2_avg2x2_f32_unmasked(&r0[2 * done..], &r1[2 * done..], &mut out[done..]);
        }
    }

    /// AVX2 2x2 unmasked `u8`/`u16` average, 4 pixels/iter.
    #[target_feature(enable = "avx2")]
    pub(super) fn avx2_avg2x2_u8_u16_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        let zero = _mm256_setzero_pd();
        let max_safe = _mm256_set1_pd(MAX_I32_SAFE);
        let two = _mm_set1_epi32(2);
        let n4 = out.len() / 4;
        for g in 0..n4 {
            let s = g * 8;
            let r0_lo = load4_pd(r0[s..s + 4].try_into().expect("4 f64"));
            let r0_hi = load4_pd(r0[s + 4..s + 8].try_into().expect("4 f64"));
            let r1_lo = load4_pd(r1[s..s + 4].try_into().expect("4 f64"));
            let r1_hi = load4_pd(r1[s + 4..s + 8].try_into().expect("4 f64"));
            let ab = _mm256_permute4x64_pd::<0xD8>(_mm256_hadd_pd(r0_lo, r0_hi));
            let c = _mm256_permute4x64_pd::<0xD8>(_mm256_unpacklo_pd(r1_lo, r1_hi));
            let d = _mm256_permute4x64_pd::<0xD8>(_mm256_unpackhi_pd(r1_lo, r1_hi));
            let abcd = _mm256_add_pd(_mm256_add_pd(ab, c), d);
            let in_range = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(abcd, zero), _mm256_cmp_pd::<_CMP_LE_OQ>(abcd, max_safe));
            let dst_off = g * 4;
            if _mm256_movemask_pd(in_range) == 0b1111 {
                let sum_i32 = _mm256_cvttpd_epi32(abcd);
                let avg_i32 = _mm_srli_epi32::<2>(_mm_add_epi32(sum_i32, two));
                store4_pd((&mut out[dst_off..dst_off + 4]).try_into().expect("4 f64"), _mm256_cvtepi32_pd(avg_i32));
            } else {
                scalar_u8_u16_unmasked(&r0[s..s + 8], &r1[s..s + 8], &mut out[dst_off..dst_off + 4]);
            }
        }
        let done = n4 * 4;
        if done < out.len() {
            scalar_u8_u16_unmasked(&r0[2 * done..], &r1[2 * done..], &mut out[done..]);
        }
    }

    /// AVX-512F 2x2 unmasked `u8`/`u16` average, 8 pixels/iter with AVX2 remainder.
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) fn avx512f_avg2x2_u8_u16_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        let zero = _mm512_setzero_pd();
        let max_safe = _mm512_set1_pd(MAX_I32_SAFE);
        let two = _mm256_set1_epi32(2);
        let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let n8 = out.len() / 8;
        for g in 0..n8 {
            let s = g * 16;
            let r0_lo = load8_pd(r0[s..s + 8].try_into().expect("8 f64"));
            let r0_hi = load8_pd(r0[s + 8..s + 16].try_into().expect("8 f64"));
            let r1_lo = load8_pd(r1[s..s + 8].try_into().expect("8 f64"));
            let r1_hi = load8_pd(r1[s + 8..s + 16].try_into().expect("8 f64"));
            let a = _mm512_permutex2var_pd(r0_lo, idx_even, r0_hi);
            let b = _mm512_permutex2var_pd(r0_lo, idx_odd, r0_hi);
            let c = _mm512_permutex2var_pd(r1_lo, idx_even, r1_hi);
            let d = _mm512_permutex2var_pd(r1_lo, idx_odd, r1_hi);
            let abcd = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(a, b), c), d);
            let in_range = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(abcd, zero) & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(abcd, max_safe);
            let dst_off = g * 8;
            if in_range == 0xFF {
                let sum_i32 = _mm512_cvttpd_epi32(abcd);
                let avg_i32 = _mm256_srli_epi32::<2>(_mm256_add_epi32(sum_i32, two));
                store8_pd((&mut out[dst_off..dst_off + 8]).try_into().expect("8 f64"), _mm512_cvtepi32_pd(avg_i32));
            } else {
                scalar_u8_u16_unmasked(&r0[s..s + 16], &r1[s..s + 16], &mut out[dst_off..dst_off + 8]);
            }
        }
        let done = n8 * 8;
        if done < out.len() {
            avx2_avg2x2_u8_u16_unmasked(&r0[2 * done..], &r1[2 * done..], &mut out[done..]);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn bool4_mask_pd(b0: bool, b1: bool, b2: bool, b3: bool) -> __m256d {
        let m = |b: bool| if b { f64::from_bits(!0u64) } else { 0.0 };
        _mm256_setr_pd(m(b0), m(b1), m(b2), m(b3))
    }

    #[inline]
    fn bool8_kmask(v: &[bool], offset: usize) -> __mmask8 {
        let mut k = 0u8;
        for lane in 0..8 {
            if v[lane * 2 + offset] {
                k |= 1u8 << lane;
            }
        }
        k
    }

    /// AVX2 2x2 masked `f32` or `u8`/`u16` average, 4 pixels/iter.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn avx2_avg2x2_masked<const INTEGER: bool>(
        r0: &[f64],
        r1: &[f64],
        v0: &[bool],
        v1: &[bool],
        has_nodata: bool,
        work_nodata: f64,
        replacement: f64,
        out: &mut [f64],
    ) {
        let zero = _mm256_setzero_pd();
        let one = _mm256_set1_pd(1.0);
        let half = _mm256_set1_pd(0.5);
        let v_nd = _mm256_set1_pd(work_nodata);
        let v_rep = _mm256_set1_pd(replacement);
        let n4 = out.len() / 4;
        for g in 0..n4 {
            let s = g * 8;
            let r0_lo = load4_pd(r0[s..s + 4].try_into().expect("4 f64"));
            let r0_hi = load4_pd(r0[s + 4..s + 8].try_into().expect("4 f64"));
            let r1_lo = load4_pd(r1[s..s + 4].try_into().expect("4 f64"));
            let r1_hi = load4_pd(r1[s + 4..s + 8].try_into().expect("4 f64"));
            let a = _mm256_permute4x64_pd::<0xD8>(_mm256_unpacklo_pd(r0_lo, r0_hi));
            let b = _mm256_permute4x64_pd::<0xD8>(_mm256_unpackhi_pd(r0_lo, r0_hi));
            let c = _mm256_permute4x64_pd::<0xD8>(_mm256_unpacklo_pd(r1_lo, r1_hi));
            let d = _mm256_permute4x64_pd::<0xD8>(_mm256_unpackhi_pd(r1_lo, r1_hi));
            let ma = bool4_mask_pd(v0[s], v0[s + 2], v0[s + 4], v0[s + 6]);
            let mb = bool4_mask_pd(v0[s + 1], v0[s + 3], v0[s + 5], v0[s + 7]);
            let mc = bool4_mask_pd(v1[s], v1[s + 2], v1[s + 4], v1[s + 6]);
            let md = bool4_mask_pd(v1[s + 1], v1[s + 3], v1[s + 5], v1[s + 7]);
            let line0 = _mm256_add_pd(_mm256_and_pd(a, ma), _mm256_and_pd(b, mb));
            let line1 = _mm256_add_pd(_mm256_and_pd(c, mc), _mm256_and_pd(d, md));
            let total = _mm256_add_pd(_mm256_add_pd(zero, line0), line1);
            let w0 = _mm256_add_pd(_mm256_and_pd(one, ma), _mm256_and_pd(one, mb));
            let w1 = _mm256_add_pd(_mm256_and_pd(one, mc), _mm256_and_pd(one, md));
            let weight = _mm256_add_pd(w0, w1);
            let empty = _mm256_cmp_pd::<_CMP_EQ_OQ>(weight, zero);
            let mean = _mm256_div_pd(total, weight);
            let mut val = if INTEGER { _mm256_floor_pd(_mm256_add_pd(mean, half)) } else { _mm256_cvtps_pd(_mm256_cvtpd_ps(mean)) };
            if has_nodata {
                let eq_nd = _mm256_cmp_pd::<_CMP_EQ_OQ>(val, v_nd);
                val = _mm256_blendv_pd(val, v_rep, eq_nd);
            }
            val = _mm256_blendv_pd(val, v_nd, empty);
            let dst_off = g * 4;
            store4_pd((&mut out[dst_off..dst_off + 4]).try_into().expect("4 f64"), val);
        }
        let done = n4 * 4;
        if done < out.len() {
            if INTEGER {
                scalar_u8_u16_masked(
                    &r0[2 * done..],
                    &r1[2 * done..],
                    &v0[2 * done..],
                    &v1[2 * done..],
                    has_nodata,
                    work_nodata,
                    replacement,
                    &mut out[done..],
                );
            } else {
                scalar_f32_masked(
                    &r0[2 * done..],
                    &r1[2 * done..],
                    &v0[2 * done..],
                    &v1[2 * done..],
                    has_nodata,
                    work_nodata,
                    replacement,
                    &mut out[done..],
                );
            }
        }
    }

    /// AVX-512F 2x2 masked `f32` or `u8`/`u16` average, 8 pixels/iter with AVX2 remainder.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) fn avx512f_avg2x2_masked<const INTEGER: bool>(
        r0: &[f64],
        r1: &[f64],
        v0: &[bool],
        v1: &[bool],
        has_nodata: bool,
        work_nodata: f64,
        replacement: f64,
        out: &mut [f64],
    ) {
        let zero = _mm512_setzero_pd();
        let one = _mm512_set1_pd(1.0);
        let half = _mm512_set1_pd(0.5);
        let v_nd = _mm512_set1_pd(work_nodata);
        let v_rep = _mm512_set1_pd(replacement);
        let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let n8 = out.len() / 8;
        for g in 0..n8 {
            let s = g * 16;
            let r0_lo = load8_pd(r0[s..s + 8].try_into().expect("8 f64"));
            let r0_hi = load8_pd(r0[s + 8..s + 16].try_into().expect("8 f64"));
            let r1_lo = load8_pd(r1[s..s + 8].try_into().expect("8 f64"));
            let r1_hi = load8_pd(r1[s + 8..s + 16].try_into().expect("8 f64"));
            let a = _mm512_permutex2var_pd(r0_lo, idx_even, r0_hi);
            let b = _mm512_permutex2var_pd(r0_lo, idx_odd, r0_hi);
            let c = _mm512_permutex2var_pd(r1_lo, idx_even, r1_hi);
            let d = _mm512_permutex2var_pd(r1_lo, idx_odd, r1_hi);
            let ka = bool8_kmask(&v0[s..s + 16], 0);
            let kb = bool8_kmask(&v0[s..s + 16], 1);
            let kc = bool8_kmask(&v1[s..s + 16], 0);
            let kd = bool8_kmask(&v1[s..s + 16], 1);
            let line0 = _mm512_add_pd(_mm512_maskz_mov_pd(ka, a), _mm512_maskz_mov_pd(kb, b));
            let line1 = _mm512_add_pd(_mm512_maskz_mov_pd(kc, c), _mm512_maskz_mov_pd(kd, d));
            let total = _mm512_add_pd(_mm512_add_pd(zero, line0), line1);
            let w0 = _mm512_add_pd(_mm512_maskz_mov_pd(ka, one), _mm512_maskz_mov_pd(kb, one));
            let w1 = _mm512_add_pd(_mm512_maskz_mov_pd(kc, one), _mm512_maskz_mov_pd(kd, one));
            let weight = _mm512_add_pd(w0, w1);
            let empty_k = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(weight, zero);
            let mean = _mm512_div_pd(total, weight);
            let mut val = if INTEGER {
                _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(_mm512_add_pd(mean, half))
            } else {
                _mm512_cvtps_pd(_mm512_cvtpd_ps(mean))
            };
            if has_nodata {
                let eq_k = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(val, v_nd);
                val = _mm512_mask_blend_pd(eq_k, val, v_rep);
            }
            val = _mm512_mask_blend_pd(empty_k, val, v_nd);
            let dst_off = g * 8;
            store8_pd((&mut out[dst_off..dst_off + 8]).try_into().expect("8 f64"), val);
        }
        let done = n8 * 8;
        if done < out.len() {
            avx2_avg2x2_masked::<INTEGER>(
                &r0[2 * done..],
                &r1[2 * done..],
                &v0[2 * done..],
                &v1[2 * done..],
                has_nodata,
                work_nodata,
                replacement,
                &mut out[done..],
            );
        }
    }

    pub(super) fn avg2x2_f32_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        if out.len() >= 8
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            // SAFETY: CPU feature detection above confirmed AVX-512F, AVX-512DQ, and AVX2.
            return unsafe { avx512f_avg2x2_f32_unmasked(r0, r1, out) };
        }
        if out.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection above confirmed AVX2.
            return unsafe { avx2_avg2x2_f32_unmasked(r0, r1, out) };
        }
        scalar_f32_unmasked(r0, r1, out);
    }

    pub(super) fn avg2x2_u8_u16_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        if out.len() >= 8 && std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection above confirmed AVX-512F and AVX2.
            return unsafe { avx512f_avg2x2_u8_u16_unmasked(r0, r1, out) };
        }
        if out.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection above confirmed AVX2.
            return unsafe { avx2_avg2x2_u8_u16_unmasked(r0, r1, out) };
        }
        scalar_u8_u16_unmasked(r0, r1, out);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn avg2x2_f32_masked(
        r0: &[f64],
        r1: &[f64],
        v0: &[bool],
        v1: &[bool],
        has_nodata: bool,
        work_nodata: f64,
        replacement: f64,
        out: &mut [f64],
    ) {
        if out.len() >= 8 && std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection above confirmed AVX-512F and AVX2.
            return unsafe { avx512f_avg2x2_masked::<false>(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out) };
        }
        if out.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection above confirmed AVX2.
            return unsafe { avx2_avg2x2_masked::<false>(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out) };
        }
        scalar_f32_masked(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn avg2x2_u8_u16_masked(
        r0: &[f64],
        r1: &[f64],
        v0: &[bool],
        v1: &[bool],
        has_nodata: bool,
        work_nodata: f64,
        replacement: f64,
        out: &mut [f64],
    ) {
        if out.len() >= 8 && std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection above confirmed AVX-512F and AVX2.
            return unsafe { avx512f_avg2x2_masked::<true>(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out) };
        }
        if out.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection above confirmed AVX2.
            return unsafe { avx2_avg2x2_masked::<true>(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out) };
        }
        scalar_u8_u16_masked(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out);
    }
}

/// Verification-only entry points exposing the exact production 2x2 `u8`/`u16` AVERAGE kernels
/// (scalar, [`Average::row_scalar`], AVX2, and AVX-512F) for exhaustive equivalence testing.
///
/// For every integer input tuple `(a, b, c, d)` in `0..=65535`, `scalar_u8_u16_unmasked` computes
/// `((s + 2) >> 2)` while [`Average::row_scalar`] computes `(s / 4.0 + 0.5).floor()`; because
/// `s / 4.0` is dyadic and exact in IEEE-754 `f64`, `floor((s + 2) / 4) == floor(s / 4 + 0.5)`
/// holds identically for all `s in 0..=262140`.
///
/// Callers invoking `avx2_*` or `avx512f_*` directly must gate on [`has_avx2`] / [`has_avx512f`].
#[doc(hidden)]
pub mod verify_avg2x2 {
    use super::*;

    /// Returns `true` when the host CPU supports AVX2 (`x86_64` only).
    #[inline]
    pub fn has_avx2() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Returns `true` when the host CPU supports AVX-512F + AVX2 (`x86_64` only).
    #[inline]
    pub fn has_avx512f() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Production `replacement_value` for `DataType::U8`.
    #[inline]
    pub fn replacement_value_u8(nd: f64) -> f64 {
        replacement_value(DataType::U8, nd)
    }

    /// Production `replacement_value` for `DataType::U16`.
    #[inline]
    pub fn replacement_value_u16(nd: f64) -> f64 {
        replacement_value(DataType::U16, nd)
    }

    /// Production scalar 2x2 unmasked `u8`/`u16` average kernel.
    #[inline]
    pub fn scalar_u8_u16_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        assert_eq!(r0.len(), 2 * out.len(), "r0 must have 2 * out.len() elements");
        assert_eq!(r1.len(), 2 * out.len(), "r1 must have 2 * out.len() elements");
        super::scalar_u8_u16_unmasked(r0, r1, out);
    }

    /// Production scalar 2x2 masked `u8`/`u16` average kernel.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn scalar_u8_u16_masked(
        r0: &[f64],
        r1: &[f64],
        v0: &[bool],
        v1: &[bool],
        has_nodata: bool,
        work_nodata: f64,
        replacement: f64,
        out: &mut [f64],
    ) {
        assert_eq!(r0.len(), 2 * out.len(), "r0 must have 2 * out.len() elements");
        assert_eq!(r1.len(), 2 * out.len(), "r1 must have 2 * out.len() elements");
        assert_eq!(v0.len(), 2 * out.len(), "v0 must have 2 * out.len() elements");
        assert_eq!(v1.len(), 2 * out.len(), "v1 must have 2 * out.len() elements");
        super::scalar_u8_u16_masked(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out);
    }

    /// Calls production [`Average::row_scalar`] on a 2-row factor-of-2 strip (`u8` or `u16`).
    pub fn row_scalar_u8_u16(
        r0: &[f64],
        r1: &[f64],
        v0: Option<&[bool]>,
        v1: Option<&[bool]>,
        is_u16: bool,
        nodata: Option<f64>,
    ) -> Vec<f64> {
        assert_eq!(r0.len(), r1.len(), "r0 and r1 must have equal length");
        assert!(r0.len().is_multiple_of(2), "row length must be even");
        let src_w = r0.len();
        let dst_w = src_w / 2;
        let mut values = Vec::with_capacity(2 * src_w);
        values.extend_from_slice(r0);
        values.extend_from_slice(r1);
        let valid_buf = match (v0, v1) {
            (Some(a), Some(b)) => {
                assert_eq!(a.len(), src_w);
                assert_eq!(b.len(), src_w);
                let mut v = Vec::with_capacity(2 * src_w);
                v.extend_from_slice(a);
                v.extend_from_slice(b);
                Some(v)
            }
            (None, None) => None,
            _ => panic!("v0 and v1 must both be Some or both be None"),
        };
        let dt = if is_u16 { DataType::U16 } else { DataType::U8 };
        let target = Target { width: dst_w, height: 1, data_type: dt, nodata, method: Method::Average, complex: false };
        let band = Band { values: &values, valid: valid_buf.as_deref(), width: src_w, height: 2, rows: 0..2 };
        let xs: Vec<XWindow> = (0..dst_w).map(|i| XWindow::new(i, 2.0, 0, src_w)).collect();
        let average = Average::new(&target);
        let mut out = Vec::with_capacity(dst_w);
        average.row_scalar(&mut out, &band, &xs, (0, 2, 1.0, 1.0), true, 0);
        out
    }

    /// Production runtime-dispatched 2x2 unmasked `u8`/`u16` average kernel.
    #[inline]
    pub fn dispatched_u8_u16_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        assert_eq!(r0.len(), 2 * out.len(), "r0 must have 2 * out.len() elements");
        assert_eq!(r1.len(), 2 * out.len(), "r1 must have 2 * out.len() elements");
        #[cfg(target_arch = "x86_64")]
        simd::avg2x2_u8_u16_unmasked(r0, r1, out);
        #[cfg(not(target_arch = "x86_64"))]
        super::scalar_u8_u16_unmasked(r0, r1, out);
    }

    /// Production runtime-dispatched 2x2 masked `u8`/`u16` average kernel.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn dispatched_u8_u16_masked(
        r0: &[f64],
        r1: &[f64],
        v0: &[bool],
        v1: &[bool],
        has_nodata: bool,
        work_nodata: f64,
        replacement: f64,
        out: &mut [f64],
    ) {
        assert_eq!(r0.len(), 2 * out.len(), "r0 must have 2 * out.len() elements");
        assert_eq!(r1.len(), 2 * out.len(), "r1 must have 2 * out.len() elements");
        assert_eq!(v0.len(), 2 * out.len(), "v0 must have 2 * out.len() elements");
        assert_eq!(v1.len(), 2 * out.len(), "v1 must have 2 * out.len() elements");
        #[cfg(target_arch = "x86_64")]
        simd::avg2x2_u8_u16_masked(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out);
        #[cfg(not(target_arch = "x86_64"))]
        super::scalar_u8_u16_masked(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out);
    }

    /// Production AVX2 2x2 unmasked `u8`/`u16` average kernel.
    ///
    /// Panics if the host CPU does not support AVX2.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn avx2_u8_u16_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        assert!(has_avx2(), "CPU does not support AVX2");
        assert_eq!(r0.len(), 2 * out.len(), "r0 must have 2 * out.len() elements");
        assert_eq!(r1.len(), 2 * out.len(), "r1 must have 2 * out.len() elements");
        // SAFETY: `has_avx2()` above verified AVX2 support.
        unsafe { simd::avx2_avg2x2_u8_u16_unmasked(r0, r1, out) };
    }

    /// Production AVX-512F 2x2 unmasked `u8`/`u16` average kernel.
    ///
    /// Panics if the host CPU does not support AVX-512F + AVX2.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn avx512f_u8_u16_unmasked(r0: &[f64], r1: &[f64], out: &mut [f64]) {
        assert!(has_avx512f(), "CPU does not support AVX-512F + AVX2");
        assert_eq!(r0.len(), 2 * out.len(), "r0 must have 2 * out.len() elements");
        assert_eq!(r1.len(), 2 * out.len(), "r1 must have 2 * out.len() elements");
        // SAFETY: `has_avx512f()` above verified AVX-512F and AVX2 support.
        unsafe { simd::avx512f_avg2x2_u8_u16_unmasked(r0, r1, out) };
    }

    /// Production AVX2 2x2 masked `u8`/`u16` average kernel.
    ///
    /// Panics if the host CPU does not support AVX2.
    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn avx2_u8_u16_masked(
        r0: &[f64],
        r1: &[f64],
        v0: &[bool],
        v1: &[bool],
        has_nodata: bool,
        work_nodata: f64,
        replacement: f64,
        out: &mut [f64],
    ) {
        assert!(has_avx2(), "CPU does not support AVX2");
        assert_eq!(r0.len(), 2 * out.len(), "r0 must have 2 * out.len() elements");
        assert_eq!(r1.len(), 2 * out.len(), "r1 must have 2 * out.len() elements");
        assert_eq!(v0.len(), 2 * out.len(), "v0 must have 2 * out.len() elements");
        assert_eq!(v1.len(), 2 * out.len(), "v1 must have 2 * out.len() elements");
        // SAFETY: `has_avx2()` above verified AVX2 support.
        unsafe { simd::avx2_avg2x2_masked::<true>(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out) };
    }

    /// Production AVX-512F 2x2 masked `u8`/`u16` average kernel.
    ///
    /// Panics if the host CPU does not support AVX-512F + AVX2.
    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn avx512f_u8_u16_masked(
        r0: &[f64],
        r1: &[f64],
        v0: &[bool],
        v1: &[bool],
        has_nodata: bool,
        work_nodata: f64,
        replacement: f64,
        out: &mut [f64],
    ) {
        assert!(has_avx512f(), "CPU does not support AVX-512F + AVX2");
        assert_eq!(r0.len(), 2 * out.len(), "r0 must have 2 * out.len() elements");
        assert_eq!(r1.len(), 2 * out.len(), "r1 must have 2 * out.len() elements");
        assert_eq!(v0.len(), 2 * out.len(), "v0 must have 2 * out.len() elements");
        assert_eq!(v1.len(), 2 * out.len(), "v1 must have 2 * out.len() elements");
        // SAFETY: `has_avx512f()` above verified AVX-512F and AVX2 support.
        unsafe { simd::avx512f_avg2x2_masked::<true>(r0, r1, v0, v1, has_nodata, work_nodata, replacement, out) };
    }
}

#[allow(unexpected_cfgs)]
mod kani_harness {
    #[cfg(kani)]
    mod kani_proofs {
        use super::super::*;

        /// Exactness guard matching `simd::MAX_I32_SAFE`.
        const MAX_I32_SAFE: f64 = 2_147_483_645.0;

        /// Staged Kani harness (not yet executed; requires Linux `cargo kani`) over a hand-written
        /// scalar model of the AVX2/AVX-512F integer rounding steps (`cvttpd_epi32`, `add_epi32`,
        /// `srli_epi32::<2>`, `cvtepi32_pd`) on `u16^4`.
        ///
        /// Note: Kani cannot symbolically execute x86 SIMD intrinsics directly, so this harness
        /// models the integer step semantics and checks exact agreement with production
        /// `scalar_u8_u16_unmasked`; it does NOT formally verify the SIMD intrinsic bodies.
        /// For every `(a, b, c, d) in u16^4`, it asserts:
        /// 1. `((a + b) + c) + d` in IEEE-754 `f64` equals the exact integer sum `a + b + c + d`,
        /// 2. the `simd::MAX_I32_SAFE` guard `[0.0, 2_147_483_645.0]` always holds,
        /// 3. truncating `sum_f64` to `i32`, adding `2`, and logically shifting right by `2`
        ///    cannot overflow `i32` and equals `(exact_sum + 2) >> 2`,
        /// 4. production `scalar_u8_u16_unmasked` produces the bit-identical `f64` result, and
        /// 5. the rounded result stays within `0..=65535`.
        #[kani::proof]
        fn prove_u16_unmasked_integer_path_exactness() {
            let a: u16 = kani::any();
            let b: u16 = kani::any();
            let c: u16 = kani::any();
            let d: u16 = kani::any();

            let (af, bf, cf, df) = (a as f64, b as f64, c as f64, d as f64);
            let exact_sum: u32 = a as u32 + b as u32 + c as u32 + d as u32;
            let expected_int: u32 = (exact_sum + 2) >> 2;

            // AVX2 / AVX-512F left-to-right f64 sum and range-guard exactness assumptions.
            let sum_f64 = ((af + bf) + cf) + df;
            assert!(sum_f64 == exact_sum as f64);
            assert!(sum_f64 >= 0.0 && sum_f64 <= MAX_I32_SAFE);

            // Models `_mm*_cvttpd_epi32`, `_mm*_add_epi32(_, 2)`, `_mm*_srli_epi32::<2>`, `_mm*_cvtepi32_pd`.
            let sum_i32 = sum_f64 as i32;
            assert!(sum_i32 >= 0);
            let sum_plus_2 = sum_i32.checked_add(2).expect("u16 sum + 2 fits in i32");
            let avg_i32 = ((sum_plus_2 as u32) >> 2) as i32;
            assert!(avg_i32 as u32 == expected_int);
            assert!(expected_int <= u16::MAX as u32);
            let simd_model_f64 = avg_i32 as f64;

            let mut out = [0.0f64; 1];
            scalar_u8_u16_unmasked(&[af, bf], &[cf, df], &mut out);
            assert!(out[0].to_bits() == simd_model_f64.to_bits());
            assert!(out[0].to_bits() == (expected_int as f64).to_bits());
        }

        /// Same bounded symbolic proof specialized to `u8^4`, confirming output stays in `0..=255`.
        #[kani::proof]
        fn prove_u8_unmasked_integer_path_exactness() {
            let a: u8 = kani::any();
            let b: u8 = kani::any();
            let c: u8 = kani::any();
            let d: u8 = kani::any();

            let (af, bf, cf, df) = (a as f64, b as f64, c as f64, d as f64);
            let exact_sum: u32 = a as u32 + b as u32 + c as u32 + d as u32;
            let expected_int: u32 = (exact_sum + 2) >> 2;
            assert!(expected_int <= u8::MAX as u32);

            let sum_f64 = ((af + bf) + cf) + df;
            assert!(sum_f64 == exact_sum as f64);
            assert!(sum_f64 >= 0.0 && sum_f64 <= MAX_I32_SAFE);
            let avg_i32 = (((sum_f64 as i32) + 2) as u32 >> 2) as i32;

            let mut out = [0.0f64; 1];
            scalar_u8_u16_unmasked(&[af, bf], &[cf, df], &mut out);
            assert!(out[0].to_bits() == (avg_i32 as f64).to_bits());
            assert!(out[0].to_bits() == (expected_int as f64).to_bits());
        }

        /// Staged Kani harness (not yet executed; requires Linux `cargo kani`) over the scalar
        /// `u16` masked path (`scalar_u8_u16_masked`, not the SIMD intrinsic bodies):
        /// verifies empty-window fill, nodata-collision avoidance, output range `[0, 65535]`,
        /// and exact agreement with `(a + b + c + d + 2) >> 2` when all 4 pixels are valid and
        /// `has_nodata == false`.
        #[kani::proof]
        fn prove_u16_masked_invariants() {
            let a: u16 = kani::any();
            let b: u16 = kani::any();
            let c: u16 = kani::any();
            let d: u16 = kani::any();
            let va: bool = kani::any();
            let vb: bool = kani::any();
            let vc: bool = kani::any();
            let vd: bool = kani::any();
            let has_nodata: bool = kani::any();
            let nd: u16 = kani::any();

            let work_nodata = nd as f64;
            let rep = replacement_value(DataType::U16, work_nodata);
            let mut out = [0.0f64; 1];
            scalar_u8_u16_masked(
                &[a as f64, b as f64],
                &[c as f64, d as f64],
                &[va, vb],
                &[vc, vd],
                has_nodata,
                work_nodata,
                rep,
                &mut out,
            );

            if !(va || vb || vc || vd) {
                assert!(out[0].to_bits() == work_nodata.to_bits());
            } else {
                assert!(out[0] >= 0.0 && out[0] <= u16::MAX as f64);
                if has_nodata {
                    assert!(out[0] != work_nodata);
                } else if va && vb && vc && vd {
                    let expected = ((a as u32 + b as u32 + c as u32 + d as u32 + 2) >> 2) as f64;
                    assert!(out[0].to_bits() == expected.to_bits());
                }
            }
        }
    }
}

/// GDAL's `GDALGetNoDataReplacementValue`: the value an average equal to the nodata value is
/// replaced with.
fn replacement_value(dt: DataType, nd: f64) -> f64 {
    let (lo, hi) = super::type_range(dt);
    match dt {
        DataType::F32 => {
            if nd.is_nan() || nd.is_infinite() || nd < -(f32::MAX as f64) || nd > f32::MAX as f64 {
                return 0.0;
            }
            let f = nd as f32;
            (if f == f32::MAX { f.next_down() } else { f.next_up() }) as f64
        }
        DataType::F64 => {
            if nd.is_nan() || nd.is_infinite() {
                return 0.0;
            }
            if nd == f64::MAX { nd.next_down() } else { nd.next_up() }
        }
        _ => {
            if nd.is_nan() || nd < lo || nd > hi {
                return 0.0;
            }
            if nd >= hi { hi - 1.0 } else { nd + 1.0 }
        }
    }
}

/// GDAL's mode (`GDALResampleChunk_ModeT`): the first value to reach the highest count. Byte bands
/// leave out the nodata value only (not the mask); others leave out what the mask does.
struct Mode {
    bytes: [u64; 256],
    touched: Vec<usize>,
    seen: Vec<(f64, u64)>,
    counts: std::collections::HashMap<u64, usize>,
}

impl Mode {
    fn new() -> Self {
        Self { bytes: [0; 256], touched: Vec::new(), seen: Vec::new(), counts: Default::default() }
    }

    fn sample(
        &mut self,
        w: &XWindow,
        (y0, y1): (usize, usize),
        at: &impl Fn(usize, usize) -> f64,
        ok: &impl Fn(usize, usize) -> bool,
        masked: bool,
        t: &Target,
    ) -> f64 {
        // Signed integers are compared as unsigned values of their size: an out-of-range nodata
        // value leaves the empty windows at 0.
        let in_range = |nd: f64| match t.data_type {
            DataType::F64 | DataType::F32 => !nd.is_nan(),
            DataType::I8 => (-128.0..=127.0).contains(&nd),
            DataType::U8 => (0.0..=255.0).contains(&nd),
            DataType::U16 | DataType::I16 => (0.0..=65535.0).contains(&nd),
            DataType::U32 | DataType::I32 => (0.0..=4294967295.0).contains(&nd),
            DataType::U64 | DataType::I64 => (0.0..18446744073709551615.0).contains(&nd),
        };
        let empty = t.nodata.filter(|nd| in_range(*nd)).unwrap_or(0.0);
        if t.data_type == DataType::U8 {
            for i in self.touched.drain(..) {
                self.bytes[i] = 0;
            }
            let (mut best, mut high) = (empty, 0);
            for y in y0..y1 {
                for x in w.x0..w.x1 {
                    let v = at(x, y);
                    if t.nodata.is_some() && v == empty {
                        continue;
                    }
                    // Decoded Byte samples (or 0/1 mask samples) are integers in 0..=255.
                    debug_assert!(v.is_finite() && (0.0..=255.0).contains(&v) && v.fract() == 0.0);
                    let i = v as usize;
                    if self.bytes[i] == 0 {
                        self.touched.push(i);
                    }
                    self.bytes[i] += 1;
                    if self.bytes[i] > high {
                        best = v;
                        high = self.bytes[i];
                    }
                }
            }
            return best;
        }
        let (seen, counts) = (&mut self.seen, &mut self.counts);
        seen.clear();
        counts.clear();
        let mut best = 0;
        for y in y0..y1 {
            for x in w.x0..w.x1 {
                let v = at(x, y);
                let valid = !masked || ok(x, y);
                if !valid {
                    continue;
                }
                let key = if v == 0.0 {
                    0
                } else if v.is_nan() {
                    f64::NAN.to_bits()
                } else {
                    v.to_bits()
                };
                match counts.get(&key).copied() {
                    Some(i) => {
                        seen[i].1 += 1;
                        if seen[i].1 > seen[best].1 {
                            best = i;
                        }
                    }
                    None => {
                        counts.insert(key, seen.len());
                        seen.push((v, 1));
                    }
                }
            }
        }
        if seen.is_empty() { empty } else { seen[best].0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(width: usize, height: usize, data_type: DataType, nodata: Option<f64>, method: Method) -> Target {
        Target { width, height, data_type, nodata, method, complex: false }
    }

    #[test]
    fn factor_two_averages_round_as_gdal() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let band = Band { values: &values, valid: None, width: 4, height: 2, rows: 0..2 };
        // (1 + 2 + 5 + 6 + 2) / 4 and (3 + 4 + 7 + 8 + 2) / 4, as integers.
        assert_eq!(resample(&band, &target(2, 1, DataType::U8, None, Method::Average), 0..1, 0..2, 0), vec![4.0, 6.0]);
        let v = resample(&band, &target(2, 1, DataType::F32, None, Method::Average), 0..1, 0..2, 0);
        assert_eq!(v, vec![3.5, 5.5]);
    }

    #[test]
    fn averages_equal_to_nodata_are_replaced() {
        let values = vec![0.0, 2.0, 1.0, 1.0];
        let valid = vec![false, true, true, true];
        let band = Band { values: &values, valid: Some(&valid), width: 2, height: 2, rows: 0..2 };
        // (2 + 1 + 1) / 3 rounds to 1, the nodata value: GDAL stores 2.
        assert_eq!(resample(&band, &target(1, 1, DataType::U8, Some(1.0), Method::Average), 0..1, 0..2, 0), vec![2.0]);
    }

    #[test]
    fn modes_take_the_first_value_to_lead() {
        // 7 is the first to reach a count of 2; 5 only ties it.
        let values = vec![5.0, 7.0, 7.0, 5.0];
        let band = Band { values: &values, valid: None, width: 4, height: 1, rows: 0..1 };
        assert_eq!(resample(&band, &target(1, 1, DataType::I16, None, Method::Mode), 0..1, 0..1, 0), vec![7.0]);
        // A NaN nodata value leaves an empty window at 0.
        let nan = [f64::NAN; 4];
        let valid = [false; 4];
        let band = Band { values: &nan, valid: Some(&valid), width: 4, height: 1, rows: 0..1 };
        assert_eq!(resample(&band, &target(1, 1, DataType::F64, Some(f64::NAN), Method::Mode), 0..1, 0..1, 0), vec![0.0]);
    }

    /// GDAL 3.13.3 mode ignores masks on Byte bands, but excludes numeric nodata.
    #[test]
    fn byte_mode_resets_counts_and_preserves_ties_and_nodata() {
        let values = [5.0, 7.0, 7.0, 5.0, 5.0, 5.0, 7.0, 7.0, 0.0, 0.0, 0.0, 0.0];
        let mask = [false; 12];
        let band = Band { values: &values, valid: Some(&mask), width: 12, height: 1, rows: 0..1 };
        assert_eq!(resample(&band, &target(3, 1, DataType::U8, Some(0.0), Method::Mode), 0..1, 0..1, 0), [7.0, 5.0, 0.0]);
        let mut mode = Mode::new();
        let t = target(1, 1, DataType::F64, None, Method::Mode);
        let w = XWindow::new(0, 4.0, 0, 4);
        assert!(mode.sample(&w, (0, 1), &|_, _| f64::NAN, &|_, _| true, false, &t).is_nan());
        assert_eq!(mode.sample(&w, (0, 1), &|x, _| [5.0, 7.0, 7.0, 5.0][x], &|_, _| true, false, &t), 7.0);
    }

    #[test]
    fn parallel_mode_matches_individual_rows_on_uneven_grids() {
        let values: Vec<_> = (0..1031 * 263).map(|i| ((i * 7 + i / 1031) % 256) as f64).collect();
        let band = Band { values: &values, valid: None, width: 1031, height: 263, rows: 0..263 };
        for dt in [DataType::U8, DataType::I16, DataType::F64] {
            let t = target(517, 131, dt, Some(0.0), Method::Mode);
            let parallel = resample(&band, &t, 0..131, 0..263, 0);
            let serial: Vec<_> = (0..131).flat_map(|y| resample(&band, &t, y..y + 1, 0..263, 0)).collect();
            assert_eq!(parallel, serial);
        }
    }

    #[test]
    fn chunks_assign_every_overview_row_once() {
        let chunks = ex_chunks(1773, 887, 256);
        assert_eq!(chunks.first().unwrap().1.start, 0);
        assert_eq!(chunks.last().unwrap().1.end, 887);
        for w in chunks.windows(2) {
            assert_eq!(w[0].1.end, w[1].1.start);
        }
    }

    fn complex_target(width: usize, height: usize, data_type: DataType) -> Target {
        Target { complex: true, ..target(width, height, data_type, None, Method::Average) }
    }

    #[test]
    fn complex_averages_take_unweighted_windows_in_cfloat32() {
        // 5 columns to 2 (ratio 2.5): GDALResampleChunkC32R takes columns [0, 3) and [3, 5) whole,
        // where the real average weights the shared column.
        let values = vec![1.0, 2.0, 4.0, 8.0, 16.0];
        let band = Band { values: &values, valid: None, width: 5, height: 1, rows: 0..1 };
        assert_eq!(resample(&band, &complex_target(2, 1, DataType::F32), 0..1, 0..1, 0), vec![(7.0f64 / 3.0) as f32 as f64, 12.0]);
        // Float64 parts are read and averaged in CFloat32.
        let values = vec![0.1, 0.2];
        let band = Band { values: &values, valid: None, width: 2, height: 1, rows: 0..1 };
        let mean = ((0.1f32 as f64 + 0.2f32 as f64) / 2.0) as f32 as f64;
        assert_eq!(resample(&band, &complex_target(1, 1, DataType::F64), 0..1, 0..1, 0), vec![mean]);
        // Nodata and masks do not count.
        let values = vec![0.0, 4.0];
        let band = Band { values: &values, valid: Some(&[false, true]), width: 2, height: 1, rows: 0..1 };
        let t = Target { nodata: Some(0.0), ..complex_target(1, 1, DataType::F32) };
        assert_eq!(resample(&band, &t, 0..1, 0..1, 0), vec![2.0]);
    }

    #[test]
    fn complex_integer_averages_round_half_away_from_zero() {
        let values = vec![1.0, 0.0, -1.0, 0.0, -3.0, 0.0, 40000.0, 40000.0];
        let band = Band { values: &values, valid: None, width: 8, height: 1, rows: 0..1 };
        assert_eq!(resample(&band, &complex_target(4, 1, DataType::I16), 0..1, 0..1, 0), vec![1.0, -1.0, -2.0, 32767.0]);
        assert_eq!(store_cfloat32(f32::NAN, DataType::I32), 0.0);
        assert_eq!(store_cfloat32(3e9, DataType::I32), i32::MAX as f64);
        assert_eq!(store_cfloat32(-2.5, DataType::I32), -3.0);
        assert_eq!(store_cfloat32(8_388_609.0, DataType::I32), 8_388_610.0);
        assert_eq!(store_cfloat32(-8_388_609.0, DataType::I32), -8_388_610.0);
    }

    fn resample_scalar_reference(
        band: &Band,
        t: &Target,
        out_rows: std::ops::Range<usize>,
        chunk: std::ops::Range<usize>,
        group_origin: usize,
    ) -> Vec<f64> {
        let rx = band.width as f64 / t.width as f64;
        let ry = band.height as f64 / t.height as f64;
        let (cy0, cy1) = (chunk.start.max(band.rows.start), chunk.end.min(band.rows.end));
        let xs: Vec<XWindow> = (0..t.width).map(|i| XWindow::new(i, rx, 0, band.width)).collect();
        let spacing_two = xs.windows(2).all(|w| w[0].x1 == w[1].x0) && xs.iter().all(|w| w.x1 - w.x0 == 2);
        let average = Average::new(t);
        let mut out = Vec::with_capacity(out_rows.len() * t.width);
        for i in out_rows {
            let (y0, y1, fy0, fy1) = window(i, ry, cy0, cy1);
            average.row_scalar(&mut out, band, &xs, (y0, y1, fy0, fy1), spacing_two, group_origin);
        }
        out
    }

    fn assert_bits_eq(actual: &[f64], expected: &[f64], context: &str) {
        assert_samples(actual, expected, context, |a, b| a.to_bits() == b.to_bits());
    }

    /// The `f32` kernels' parity with their scalar reference: see [`same_f32_sample`].
    fn assert_f32_parity(actual: &[f64], expected: &[f64], context: &str) {
        assert_samples(actual, expected, context, same_f32_sample);
    }

    /// Bit equality, except that two NaNs match whatever their sign and payload. Rust leaves the
    /// NaN bits of float arithmetic unspecified, and `-O3` may commute the scalar reference's
    /// operands, so NaN results have NaN-class parity only (as in `fuzz/simd_overview_diff`).
    fn same_f32_sample(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    fn assert_samples(actual: &[f64], expected: &[f64], context: &str, same: fn(f64, f64) -> bool) {
        assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
        for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                same(a, b),
                "{context}: bit mismatch at index {i}: actual={a:?} ({:#018x}) != expected={b:?} ({:#018x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    #[test]
    fn f32_parity_is_bit_exact_outside_nan() {
        assert!(same_f32_sample(f64::NAN, f64::from_bits(0xfff8_0000_1234_0000)));
        for (a, b) in [(0.0, -0.0), (f64::INFINITY, f64::NEG_INFINITY), (1.0, 1.0f64.next_up()), (f64::NAN, 0.0), (0.0, f64::NAN)] {
            assert!(!same_f32_sample(a, b), "{a:?} {b:?}");
        }
    }

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn edge_f32_pool() -> Vec<f64> {
        vec![
            0.0f32 as f64,
            (-0.0f32) as f64,
            1.0,
            -1.0,
            -9999.0,
            -9999.0f32.next_up() as f64,
            -9999.0f32.next_down() as f64,
            f32::from_bits(1) as f64,
            (-f32::from_bits(1)) as f64,
            (f32::MIN_POSITIVE / 16.0) as f64,
            (-f32::MIN_POSITIVE / 16.0) as f64,
            f32::MIN_POSITIVE as f64,
            f32::MAX as f64,
            f32::MIN as f64,
            f32::INFINITY as f64,
            f32::NEG_INFINITY as f64,
            f32::NAN as f64,
            (-f32::NAN) as f64,
            f32::from_bits(0x7fc0_1234) as f64,
            f32::from_bits(0xffc0_5678) as f64,
            0.1f32 as f64,
            0.3f32 as f64,
            1e-30f32 as f64,
            1e30f32 as f64,
        ]
    }

    #[test]
    fn simd_average_2x2_f32_bitwise_parity_unmasked_and_masked() {
        let pool = edge_f32_pool();
        let mut rng = 0x5EED_CAFE_1234_ABCDu64;
        let nodatas = [None, Some(-9999.0), Some(0.0), Some(f64::NAN), Some(f32::MAX as f64)];

        // Test even widths (exact 2x2 factor), odd widths (non-factor-of-2 fallback),
        // multiples of 4/8/16 and remainders, plus varied group_origin values.
        for &(src_w, src_h) in &[(2usize, 2usize), (4, 2), (6, 4), (8, 4), (10, 4), (16, 4), (18, 4), (34, 6), (66, 4), (65, 5), (17, 3)] {
            let dst_w = src_w.div_ceil(2);
            let dst_h = src_h.div_ceil(2);
            let mut values = Vec::with_capacity(src_w * src_h);
            for i in 0..src_w * src_h {
                let r = xorshift64(&mut rng);
                let v = if i % 3 == 0 {
                    pool[(r as usize) % pool.len()]
                } else {
                    let f = ((r as i32) as f32) * 1e-6;
                    f as f64
                };
                values.push(v);
            }

            // Unmasked parity across DataType::F32 and DataType::I16 with varied group_origin
            for dt in [DataType::F32, DataType::I16] {
                for group_origin in 0..=7 {
                    let band = Band { values: &values, valid: None, width: src_w, height: src_h, rows: 0..src_h };
                    let t = target(dst_w, dst_h, dt, None, Method::Average);
                    let got = resample(&band, &t, 0..dst_h, 0..src_h, group_origin);
                    let expected = resample_scalar_reference(&band, &t, 0..dst_h, 0..src_h, group_origin);
                    let context = format!("unmasked {dt:?} {src_w}x{src_h} g0={group_origin}");
                    if dt == DataType::F32 {
                        assert_f32_parity(&got, &expected, &context);
                    } else {
                        assert_bits_eq(&got, &expected, &context);
                    }
                }
            }

            // Masked parity across all nodata configurations, covering all 16 2x2 validity bit patterns
            let mut valid = Vec::with_capacity(src_w * src_h);
            for y in 0..src_h {
                for x in 0..src_w {
                    let cell = (y / 2) * dst_w + (x / 2);
                    let pat = cell % 16;
                    let bit = (y % 2) * 2 + (x % 2);
                    let ok = if cell < 16 { ((pat >> bit) & 1) != 0 } else { (xorshift64(&mut rng) & 3) != 0 };
                    valid.push(ok);
                }
            }
            for &nd in &nodatas {
                let band = Band { values: &values, valid: Some(&valid), width: src_w, height: src_h, rows: 0..src_h };
                let t = target(dst_w, dst_h, DataType::F32, nd, Method::Average);
                let got = resample(&band, &t, 0..dst_h, 0..src_h, 0);
                let expected = resample_scalar_reference(&band, &t, 0..dst_h, 0..src_h, 0);
                assert_f32_parity(&got, &expected, &format!("masked f32 {src_w}x{src_h} nd={nd:?}"));
            }
        }
    }

    #[test]
    fn simd_average_2x2_f32_nodata_collision_and_signed_zero_edges() {
        // Construct 20 output columns (40 source columns) exercising:
        // - exact nodata collision (-9999.0 from averaging -10000.0, -9998.0, -10000.0, -9998.0) -> next_up(-9999.0f32)
        // - all four -0.0 valid -> +0.0 (not -0.0, matching scalar total = +0.0 + line0 + line1)
        // - single -0.0 valid -> +0.0
        // - all invalid -> work_nodata (-9999.0)
        // - invalid Inf/NaN ignored cleanly without poisoning finite valid siblings
        // - subnormal average + finite nodata = 0.0 collision
        let dst_w = 20usize;
        let src_w = dst_w * 2;
        let mut r0 = vec![0.0f64; src_w];
        let mut r1 = vec![0.0f64; src_w];
        let mut v0 = vec![true; src_w];
        let mut v1 = vec![true; src_w];

        let set = |r0: &mut [f64], r1: &mut [f64], v0: &mut [bool], v1: &mut [bool], col: usize, vals: [f64; 4], mask: [bool; 4]| {
            r0[2 * col] = vals[0];
            r0[2 * col + 1] = vals[1];
            r1[2 * col] = vals[2];
            r1[2 * col + 1] = vals[3];
            v0[2 * col] = mask[0];
            v0[2 * col + 1] = mask[1];
            v1[2 * col] = mask[2];
            v1[2 * col + 1] = mask[3];
        };

        // Exact nodata collision with -9999.0
        set(&mut r0, &mut r1, &mut v0, &mut v1, 0, [-10000.0, -9998.0, -10000.0, -9998.0], [true, true, true, true]);
        set(&mut r0, &mut r1, &mut v0, &mut v1, 1, [-9999.0, 123.0, -9999.0, 456.0], [true, false, true, false]);
        // All -0.0 valid
        set(&mut r0, &mut r1, &mut v0, &mut v1, 2, [-0.0, -0.0, -0.0, -0.0], [true, true, true, true]);
        // Single -0.0 valid in each slot
        set(&mut r0, &mut r1, &mut v0, &mut v1, 3, [-0.0, 1.0, 2.0, 3.0], [true, false, false, false]);
        set(&mut r0, &mut r1, &mut v0, &mut v1, 4, [1.0, -0.0, 2.0, 3.0], [false, true, false, false]);
        set(&mut r0, &mut r1, &mut v0, &mut v1, 5, [1.0, 2.0, -0.0, 3.0], [false, false, true, false]);
        set(&mut r0, &mut r1, &mut v0, &mut v1, 6, [1.0, 2.0, 3.0, -0.0], [false, false, false, true]);
        // All invalid
        set(&mut r0, &mut r1, &mut v0, &mut v1, 7, [1.0, 2.0, 3.0, 4.0], [false, false, false, false]);
        // Invalid Inf / NaN must not poison valid finite siblings
        set(&mut r0, &mut r1, &mut v0, &mut v1, 8, [f64::INFINITY, 10.0, f64::NAN, 20.0], [false, true, false, true]);
        // Subnormals
        let sub = f32::from_bits(1) as f64;
        set(&mut r0, &mut r1, &mut v0, &mut v1, 9, [sub, sub, -sub, sub], [true, true, true, true]);
        // Valid NaN propagation
        set(&mut r0, &mut r1, &mut v0, &mut v1, 10, [f32::NAN as f64, 1.0, 2.0, 3.0], [true, true, true, true]);
        // Exact nodata collision at lane > 8 (tests AVX-512F second chunk & AVX2 tail)
        set(&mut r0, &mut r1, &mut v0, &mut v1, 15, [-9999.0, -9999.0, -9999.0, -9999.0], [true, true, true, true]);
        set(&mut r0, &mut r1, &mut v0, &mut v1, 19, [-10000.0, -9998.0, 0.0, 0.0], [true, true, false, false]);

        let mut values = r0.clone();
        values.extend_from_slice(&r1);
        let mut valid = v0.clone();
        valid.extend_from_slice(&v1);

        let band = Band { values: &values, valid: Some(&valid), width: src_w, height: 2, rows: 0..2 };
        let t = target(dst_w, 1, DataType::F32, Some(-9999.0), Method::Average);
        let got = resample(&band, &t, 0..1, 0..2, 0);
        let expected = resample_scalar_reference(&band, &t, 0..1, 0..2, 0);
        assert_f32_parity(&got, &expected, "f32 nodata collision and signed-zero edges");
        assert!(got[10].is_nan(), "a valid NaN propagates");
        // Verify collision columns really got replaced by next_up(-9999.0f32)
        let rep = (-9999.0f32).next_up() as f64;
        assert_eq!(got[0].to_bits(), rep.to_bits());
        assert_eq!(got[1].to_bits(), rep.to_bits());
        assert_eq!(got[7].to_bits(), (-9999.0f64).to_bits());
        assert_eq!(got[8].to_bits(), 15.0f64.to_bits());
        assert_eq!(got[15].to_bits(), rep.to_bits());
        assert_eq!(got[19].to_bits(), rep.to_bits());
    }

    #[test]
    fn simd_average_2x2_u8_u16_bitwise_parity() {
        let mut rng = 0xDEAD_BEEF_CAFE_0001u64;
        for dt in [DataType::U8, DataType::U16] {
            let max_val = if dt == DataType::U8 { 255u64 } else { 65535u64 };
            for &(src_w, src_h) in &[(2usize, 2usize), (8, 4), (18, 4), (34, 4), (66, 6), (33, 5)] {
                let dst_w = src_w.div_ceil(2);
                let dst_h = src_h.div_ceil(2);
                let values: Vec<f64> = (0..src_w * src_h).map(|_| (xorshift64(&mut rng) % (max_val + 1)) as f64).collect();
                let valid: Vec<bool> = (0..src_w * src_h).map(|_| !xorshift64(&mut rng).is_multiple_of(5)).collect();

                let band_u = Band { values: &values, valid: None, width: src_w, height: src_h, rows: 0..src_h };
                let t_u = target(dst_w, dst_h, dt, None, Method::Average);
                let got_u = resample(&band_u, &t_u, 0..dst_h, 0..src_h, 0);
                let exp_u = resample_scalar_reference(&band_u, &t_u, 0..dst_h, 0..src_h, 0);
                assert_bits_eq(&got_u, &exp_u, &format!("unmasked {dt:?} {src_w}x{src_h}"));

                for nd in [None, Some(0.0), Some(1.0), Some(max_val as f64)] {
                    let band_m = Band { values: &values, valid: Some(&valid), width: src_w, height: src_h, rows: 0..src_h };
                    let t_m = target(dst_w, dst_h, dt, nd, Method::Average);
                    let got_m = resample(&band_m, &t_m, 0..dst_h, 0..src_h, 0);
                    let exp_m = resample_scalar_reference(&band_m, &t_m, 0..dst_h, 0..src_h, 0);
                    assert_bits_eq(&got_m, &exp_m, &format!("masked {dt:?} {src_w}x{src_h} nd={nd:?}"));
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_direct_avx2_and_avx512f_match_scalar_bit_for_bit() {
        let pool = edge_f32_pool();
        let mut rng = 0x1357_2468_9ACE_BDF0u64;
        for dst_w in [4usize, 7, 8, 12, 15, 16, 19, 32, 37] {
            let src_w = dst_w * 2;
            let r0: Vec<f64> = (0..src_w)
                .map(|i| {
                    if i % 4 == 0 {
                        pool[(xorshift64(&mut rng) as usize) % pool.len()]
                    } else {
                        ((xorshift64(&mut rng) as i32) as f32 * 1e-5) as f64
                    }
                })
                .collect();
            let r1: Vec<f64> = (0..src_w)
                .map(|i| {
                    if i % 5 == 0 {
                        pool[(xorshift64(&mut rng) as usize) % pool.len()]
                    } else {
                        ((xorshift64(&mut rng) as i32) as f32 * 1e-5) as f64
                    }
                })
                .collect();
            let v0: Vec<bool> = (0..src_w).map(|_| (xorshift64(&mut rng) & 3) != 0).collect();
            let v1: Vec<bool> = (0..src_w).map(|_| (xorshift64(&mut rng) & 3) != 0).collect();

            let mut values = r0.clone();
            values.extend_from_slice(&r1);
            let mut valid = v0.clone();
            valid.extend_from_slice(&v1);
            let band_u = Band { values: &values, valid: None, width: src_w, height: 2, rows: 0..2 };
            let band_m = Band { values: &values, valid: Some(&valid), width: src_w, height: 2, rows: 0..2 };

            let t_u = target(dst_w, 1, DataType::F32, None, Method::Average);
            let exp_u = resample_scalar_reference(&band_u, &t_u, 0..1, 0..2, 0);
            let grouped = dst_w / 4 * 4;

            let nd = -9999.0;
            let rep = (-9999.0f32).next_up() as f64;
            let t_m = target(dst_w, 1, DataType::F32, Some(nd), Method::Average);
            let exp_m = resample_scalar_reference(&band_m, &t_m, 0..1, 0..2, 0);

            if std::arch::is_x86_feature_detected!("avx2") {
                let mut got_u = vec![0.0; grouped];
                unsafe { simd::avx2_avg2x2_f32_unmasked(&r0[..grouped * 2], &r1[..grouped * 2], &mut got_u) };
                assert_f32_parity(&got_u, &exp_u[..grouped], &format!("direct avx2 f32 unmasked w={dst_w}"));

                let mut got_m = vec![0.0; dst_w];
                unsafe { simd::avx2_avg2x2_masked::<false>(&r0, &r1, &v0, &v1, true, nd, rep, &mut got_m) };
                assert_f32_parity(&got_m, &exp_m, &format!("direct avx2 f32 masked w={dst_w}"));
            }
            if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2") {
                let mut got_u = vec![0.0; grouped];
                unsafe { simd::avx512f_avg2x2_f32_unmasked(&r0[..grouped * 2], &r1[..grouped * 2], &mut got_u) };
                assert_f32_parity(&got_u, &exp_u[..grouped], &format!("direct avx512f f32 unmasked w={dst_w}"));

                let mut got_m = vec![0.0; dst_w];
                unsafe { simd::avx512f_avg2x2_masked::<false>(&r0, &r1, &v0, &v1, true, nd, rep, &mut got_m) };
                assert_f32_parity(&got_m, &exp_m, &format!("direct avx512f f32 masked w={dst_w}"));
            }
        }
    }

    #[test]
    fn verify_avg2x2_matches_row_scalar_across_masks_and_tails() {
        let adversarial = [f64::NAN, -0.0, 255.0, 0.0, 127.0, f64::INFINITY, f64::NEG_INFINITY];
        for dst_w in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 19] {
            let src_w = dst_w * 2;
            let mut r0 = vec![0.0f64; src_w];
            let mut r1 = vec![0.0f64; src_w];
            let mut v0 = vec![true; src_w];
            let mut v1 = vec![true; src_w];
            for col in 0..dst_w {
                let pat = col % 16;
                let va = (pat & 1) != 0;
                let vb = (pat & 2) != 0;
                let vc = (pat & 4) != 0;
                let vd = (pat & 8) != 0;
                v0[2 * col] = va;
                v0[2 * col + 1] = vb;
                v1[2 * col] = vc;
                v1[2 * col + 1] = vd;
                r0[2 * col] = if va { ((col * 37) % 256) as f64 } else { adversarial[col % adversarial.len()] };
                r0[2 * col + 1] = if vb { ((col * 53 + 1) % 256) as f64 } else { adversarial[(col + 1) % adversarial.len()] };
                r1[2 * col] = if vc { ((col * 71 + 2) % 256) as f64 } else { adversarial[(col + 2) % adversarial.len()] };
                r1[2 * col + 1] = if vd { ((col * 97 + 3) % 256) as f64 } else { adversarial[(col + 3) % adversarial.len()] };
            }

            // Unmasked (use clean u8 inputs)
            let r0_u: Vec<f64> = (0..src_w).map(|i| ((i * 29 + 7) % 256) as f64).collect();
            let r1_u: Vec<f64> = (0..src_w).map(|i| ((i * 43 + 13) % 256) as f64).collect();
            let exp_row_u = verify_avg2x2::row_scalar_u8_u16(&r0_u, &r1_u, None, None, false, None);
            let mut sc_u = vec![0.0; dst_w];
            verify_avg2x2::scalar_u8_u16_unmasked(&r0_u, &r1_u, &mut sc_u);
            assert_bits_eq(&sc_u, &exp_row_u, &format!("scalar vs row_scalar unmasked w={dst_w}"));
            let mut disp_u = vec![0.0; dst_w];
            verify_avg2x2::dispatched_u8_u16_unmasked(&r0_u, &r1_u, &mut disp_u);
            assert_bits_eq(&disp_u, &exp_row_u, &format!("dispatched vs row_scalar unmasked w={dst_w}"));

            // Masked with None, 0.0, 127.0, 255.0
            for nd in [None, Some(0.0), Some(127.0), Some(255.0)] {
                let exp_row_m = verify_avg2x2::row_scalar_u8_u16(&r0, &r1, Some(&v0), Some(&v1), false, nd);
                let work_nd = nd.unwrap_or(0.0);
                let rep = nd.map_or(0.0, verify_avg2x2::replacement_value_u8);
                let mut sc_m = vec![0.0; dst_w];
                verify_avg2x2::scalar_u8_u16_masked(&r0, &r1, &v0, &v1, nd.is_some(), work_nd, rep, &mut sc_m);
                assert_bits_eq(&sc_m, &exp_row_m, &format!("scalar vs row_scalar masked w={dst_w} nd={nd:?}"));
                let mut disp_m = vec![0.0; dst_w];
                verify_avg2x2::dispatched_u8_u16_masked(&r0, &r1, &v0, &v1, nd.is_some(), work_nd, rep, &mut disp_m);
                assert_bits_eq(&disp_m, &exp_row_m, &format!("dispatched vs row_scalar masked w={dst_w} nd={nd:?}"));
            }
        }
    }
}
