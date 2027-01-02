// SPDX-FileCopyrightText: (c) 2024 info@hobu.co
// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//
// Derived from (translated to Rust and modified):
//   GDAL v3.13.3:
//     alg/viewshed/viewshed_executor.cpp
//     alg/viewshed/cumulative.cpp

//! Single-observer and cumulative viewsheds using GDAL's Wang (2000) edge recurrence.
//!
//! Requires a north-up projected DEM whose horizontal and vertical units agree. Numeric
//! input nodata is treated as elevation, as in GDAL: this can
//! produce misleading occlusion. Nonfinite elevations in the processed window are rejected.
//! Dataset masks are not interpreted. Fill or crop missing elevations for meaningful results.
//!
//! The recurrence is adapted from GDAL's `alg/viewshed/viewshed_executor.cpp` (MIT, see NOTICE).
use super::{Grid, build_raster};
use crate::raster::{DataType, RasterData};
use crate::{Error, RasterDataset, Result};

/// Information written by a viewshed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ViewshedMode {
    /// Byte visibility, 255 visible, 0 invisible.
    #[default]
    Normal,
    /// Minimum visible elevation above the vertical datum (Float64).
    Dem,
    /// Minimum visible height above the DEM surface (Float64).
    Ground,
    /// Sum visibility from regularly spaced observers, scaled to Byte 0–255.
    Cumulative,
}
impl ViewshedMode {
    /// Parses NORMAL, DEM, GROUND or ACCUM, case-insensitively.
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_uppercase().as_str() {
            "NORMAL" => Ok(Self::Normal),
            "DEM" => Ok(Self::Dem),
            "GROUND" => Ok(Self::Ground),
            "ACCUM" => Ok(Self::Cumulative),
            _ => Err(Error::InvalidArgument("viewshed mode must be NORMAL, DEM, GROUND or ACCUM".into())),
        }
    }
}

/// Options for [`viewshed`]. Heights use DEM units and distances use projected CRS units.
#[derive(Debug, Clone)]
pub struct ViewshedOptions {
    /// Source band, from 1.
    pub band: usize,
    /// Observer easting in the DEM CRS. The containing pixel supplies its elevation.
    pub observer_x: f64,
    /// Observer northing in the DEM CRS.
    pub observer_y: f64,
    /// Observer height above the DEM (default 2); see outside-observer behavior below.
    pub observer_height: f64,
    /// Target height above the DEM, used only in NORMAL mode (default 0).
    pub target_height: f64,
    /// Maximum distance; zero means unlimited. Also crops the output rectangle.
    pub max_distance: f64,
    /// Curvature coefficient, equal to 1 minus atmospheric refraction coefficient.
    /// Ignored in ACCUM, matching GDAL 3.13.3 (its temporary rasters have no CRS).
    /// Zero disables curvature, 1 uses no refraction. None uses GDAL's Earth/non-Earth default.
    pub curvature_coefficient: Option<f64>,
    /// Output information.
    pub mode: ViewshedMode,
    /// Value outside the maximum distance (default 0).
    pub out_of_range: u8,
    /// Observer spacing in pixels for ACCUM (default 10). Must be positive.
    pub observer_spacing: usize,
}
impl Default for ViewshedOptions {
    fn default() -> Self {
        Self {
            band: 1,
            observer_x: 0.0,
            observer_y: 0.0,
            observer_height: 2.0,
            target_height: 0.0,
            max_distance: 0.0,
            curvature_coefficient: None,
            mode: ViewshedMode::Normal,
            out_of_range: 0,
            observer_spacing: 10,
        }
    }
}

/// Computes visibility or minimum visible height in O(width × height) time.
///
/// The observer is snapped to its containing pixel, as in GDAL. Ground/DEM modes ignore
/// target height. The output has no nodata value: nonfinite input is an error, and out-of-range
/// pixels have `out_of_range`. ACCUM ignores observer coordinates and places observers at
/// pixel (0, 0) and every `observer_spacing` pixels along both axes. Output covers the
/// complete input, with visibility sums scaled by floor((255 / maximum sum) * sum),
/// as in GDAL 3.13.3. Work is O(observers × pixels), shared out among
/// threads: each takes 4 bytes per pixel besides the elevations, and fewer run on rasters where
/// that would exceed 1 GiB, but at least four, up to the configured thread count. The result does
/// not depend on the number of threads.
/// Outside observers follow GDAL: the nearest raster edge starts unobstructed. If observer X
/// is outside, observer height is absolute; if only Y is outside, elevation is sampled on the
/// nearest row at observer X. Distances use the snapped observer pixel. Curvature uses the CRS
/// ellipsoid's semi-major axis in metres, matching GDAL even for non-metre projected units;
/// use coefficient zero or convert the DEM to metres for physical consistency in that case.
pub fn viewshed(ds: &RasterDataset, o: &ViewshedOptions) -> Result<RasterDataset> {
    if o.mode == ViewshedMode::Cumulative {
        return cumulative(ds, o);
    }
    let (grid, output) = single(ds, o)?;
    let output_type = if o.mode == ViewshedMode::Normal { DataType::U8 } else { DataType::F64 };
    Ok(build_raster(grid, vec![output], output_type, None, &ds.crs(), |v, _| v)?.unreferenced_as(ds))
}

/// Checks the dataset and the options every observer shares, and returns the geotransform.
fn validate(ds: &RasterDataset, o: &ViewshedOptions) -> Result<[f64; 6]> {
    let invalid = |s: &str| Error::InvalidArgument(s.into());
    if ds.complex || o.band == 0 || o.band > ds.raster.bands {
        return Err(invalid("viewshed requires a real source band"));
    }
    let crs = ds.crs();
    if crs.is_unknown() || crs.is_geographic() || crs.is_rotated_pole() {
        return Err(invalid("viewshed requires a projected DEM (horizontal and vertical units must agree)"));
    }
    let gt = ds.geo_transform();
    super::north_up(&Grid::of(&ds.raster))?;
    if gt.iter().any(|v| !v.is_finite()) || gt[1] <= 0.0 || gt[5] >= 0.0 || gt[2] != 0.0 || gt[4] != 0.0 {
        return Err(invalid("viewshed requires a finite north-up geotransform"));
    }
    if [o.observer_x, o.observer_y, o.observer_height, o.target_height, o.max_distance].iter().any(|v| !v.is_finite())
        || o.max_distance < 0.0
        || o.curvature_coefficient.is_some_and(|v| !v.is_finite())
    {
        return Err(invalid("viewshed options must be finite; maximum distance must be nonnegative"));
    }
    Ok(gt)
}

/// The pixel column or row of an observer coordinate, from the origin and pixel size of its axis.
fn observer_pixel(coordinate: f64, origin: f64, size: f64) -> Result<isize> {
    let p = (coordinate - origin) / size;
    if !p.is_finite() || p.abs() > i32::MAX as f64 {
        return Err(Error::InvalidArgument("viewshed observer pixel coordinates are out of range".into()));
    }
    // GDAL truncates toward zero, including coordinates just outside the top/left edge.
    Ok(p as isize)
}

/// A vector of `n` copies of `value`, or a resource error when it cannot be allocated.
fn filled<T: Clone>(n: usize, value: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::ResourceLimit(format!("cannot allocate {n} viewshed pixels")))?;
    v.resize(n, value);
    Ok(v)
}

/// Reads the elevations of columns `xs` and rows `ys` of a band, rejecting nonfinite ones.
fn elevations(ds: &RasterDataset, band: usize, xs: std::ops::Range<usize>, ys: std::ops::Range<usize>) -> Result<Vec<f64>> {
    let src = super::BandView::of(&ds.raster, band - 1);
    let n = xs.len() * ys.len();
    let mut z = Vec::new();
    z.try_reserve_exact(n).map_err(|_| Error::ResourceLimit(format!("cannot allocate {n} viewshed elevations")))?;
    for y in ys {
        for x in xs.clone() {
            let v = src.get(y * ds.raster.cols + x);
            if !v.is_finite() {
                return Err(Error::InvalidArgument(
                    "viewshed input contains nonfinite elevations in the processed window; fill or crop them first".into(),
                ));
            }
            z.push(v);
        }
    }
    Ok(z)
}

/// Runs one observer over the window its maximum distance selects.
fn single(ds: &RasterDataset, o: &ViewshedOptions) -> Result<(Grid, Vec<f64>)> {
    let gt = validate(ds, o)?;
    let (w, h) = (ds.raster.cols, ds.raster.rows);
    let (ox, oy) = (observer_pixel(o.observer_x, gt[0], gt[1])?, observer_pixel(o.observer_y, gt[3], gt[5])?);
    let (mut x0, mut y0, mut x1, mut y1) = (0, 0, w, h);
    if o.max_distance > 0.0 {
        let (rx, ry) = (o.max_distance / gt[1], o.max_distance / -gt[5]);
        x0 = ((ox as f64 - rx + 1e-8).floor().max(0.0) as usize).min(w);
        y0 = ((oy as f64 - ry + 1e-8).floor().max(0.0) as usize).min(h);
        x1 = ((ox as f64 + rx - 1e-8).ceil() + 1.0).min(w as f64) as usize;
        y1 = ((oy as f64 + ry - 1e-8).ceil() + 1.0).min(h as f64) as usize;
    }
    if x1 <= x0 || y1 <= y0 {
        return Err(Error::InvalidArgument("viewshed maximum distance does not intersect the DEM".into()));
    }
    let (nw, nh) = (x1 - x0, y1 - y0);
    let z = elevations(ds, o.band, x0..x1, y0..y1)?;
    // A zero coefficient needs no ellipsoid lookup.
    let a = if o.curvature_coefficient == Some(0.0) {
        6_378_137.0
    } else {
        ds.crs().to_wkt().as_deref().and_then(crate::crs::semi_major_axis).unwrap_or(6_378_137.0)
    };
    let coeff = o.curvature_coefficient.unwrap_or(if (a / 6_378_137.0 - 1.0).abs() > 0.05 { 1.0 } else { 0.85714 });
    let surface = Surface {
        z: &z,
        width: nw,
        height: nh,
        cell: (gt[1], gt[5]),
        observer_height: o.observer_height,
        max_distance: o.max_distance,
        curvature: coeff / (2.0 * a),
    };
    let mut out = filled(nw * nh, 0.0)?;
    let mut rows = Rows::new(nw)?;
    surface.sweep((ox - x0 as isize, oy - y0 as isize), &mut rows, |p, sight| {
        out[p] = match (sight, o.mode) {
            (None, _) => o.out_of_range as f64,
            (Some(s), ViewshedMode::Dem) => z[p] + (s.horizon - s.surface).max(0.0),
            (Some(s), ViewshedMode::Ground) => 0.0 + (s.horizon - s.surface).max(0.0),
            (Some(s), ViewshedMode::Normal | ViewshedMode::Cumulative) => {
                if s.visible(o.target_height) {
                    255.0
                } else {
                    0.0
                }
            }
        };
    });
    let mut output_gt = gt;
    output_gt[0] += x0 as f64 * gt[1];
    output_gt[3] += y0 as f64 * gt[5];
    Ok((Grid { width: nw, height: nh, geo_transform: output_gt }, out))
}

/// The read-only DEM window and parameters observers share, on one thread or several.
struct Surface<'a> {
    z: &'a [f64],
    width: usize,
    height: usize,
    /// Pixel width and (negative) height.
    cell: (f64, f64),
    observer_height: f64,
    /// Zero is unlimited.
    max_distance: f64,
    /// Elevation drop per squared distance.
    curvature: f64,
}

/// Heights at a pixel in range, relative to the observer.
struct Sight {
    surface: f64,
    horizon: f64,
    /// At a pixel that nothing can hide.
    unobstructed: bool,
}

impl Sight {
    fn visible(&self, target_height: f64) -> bool {
        // Not `>=`: overflow of extreme elevations can make a NaN, which hides nothing.
        let hidden = self.surface + target_height < self.horizon;
        self.unobstructed || !hidden
    }
}

/// The rows of horizon heights a sweep keeps: its recurrence reads only the previous and current
/// rows, and the observer row again when it turns to the second half of the raster.
struct Rows {
    observer: Vec<f64>,
    previous: Vec<f64>,
    current: Vec<f64>,
}

impl Rows {
    fn new(width: usize) -> Result<Self> {
        Ok(Self { observer: filled(width, 0.0)?, previous: filled(width, 0.0)?, current: filled(width, 0.0)? })
    }
}

impl Surface<'_> {
    /// Calls `emit` once per pixel with what the observer at pixel (`ox`, `oy`) of the window
    /// (possibly outside it) sees there, or with `None` beyond the maximum distance.
    #[inline]
    fn sweep(&self, (ox, oy): (isize, isize), rows: &mut Rows, mut emit: impl FnMut(usize, Option<Sight>)) {
        let (nw, nh) = (self.width, self.height);
        let (start_x, start_y) = (ox.clamp(0, nw as isize - 1) as usize, oy.clamp(0, nh as isize - 1) as usize);
        let inside_x = ox >= 0 && ox < nw as isize;
        let inside_y = oy >= 0 && oy < nh as isize;
        // GDAL samples the nearest row when Y is outside but X is inside; when X is
        // outside, the observer height is absolute and intervening space is unobstructed.
        let observer = self.observer_height + if inside_x { self.z[start_y * nw + start_x] } else { 0.0 };
        let limit = self.max_distance * self.max_distance;
        // Sweep the observer row first, then each half of the raster, always away from the observer.
        for y in std::iter::once(start_y).chain((0..start_y).rev()).chain(start_y + 1..nh) {
            if y == start_y + 1 {
                std::mem::swap(&mut rows.previous, &mut rows.observer);
            } else {
                std::mem::swap(&mut rows.previous, &mut rows.current);
            }
            let previous = &rows.previous[..nw];
            let current = &mut rows.current[..nw];
            let j = (y as isize).abs_diff(oy);
            let dy2 = ((y as f64 - oy as f64) * self.cell.1).powi(2);
            let r2 = |x: usize| ((x as f64 - ox as f64) * self.cell.0).powi(2) + dy2;
            let out_of_range = |x: usize| self.max_distance > 0.0 && r2(x) > limit;
            for (x, (c, &z)) in current.iter_mut().zip(&self.z[y * nw..(y + 1) * nw]).enumerate() {
                // Beyond the maximum distance the recurrence reads unadjusted elevations, as in GDAL.
                *c = if out_of_range(x) { z } else { z - (self.curvature * r2(x) + observer) };
            }
            for x in std::iter::once(start_x).chain((0..start_x).rev()).chain(start_x + 1..nw) {
                let p = y * nw + x;
                if out_of_range(x) {
                    emit(p, None);
                    continue;
                }
                let i = (x as isize).abs_diff(ox);
                let surface = current[x];
                let boundary = (y == start_y && !inside_y) || (x == start_x && !inside_x);
                let horizon = if boundary || i.max(j) <= 1 {
                    surface
                } else if i == 0 {
                    previous[x] * j as f64 / (j - 1) as f64
                } else {
                    let prev_x = if x as isize > ox { x - 1 } else { x + 1 };
                    if j == 0 {
                        current[prev_x] * i as f64 / (i - 1) as f64
                    } else if i == j {
                        previous[prev_x] * i as f64 / (i - 1) as f64
                    } else if i > j {
                        (previous[prev_x] * j as f64 + current[prev_x] * (i - j) as f64) / (i - 1) as f64
                    } else {
                        (previous[prev_x] * i as f64 + previous[x] * (j - i) as f64) / (j - 1) as f64
                    }
                };
                emit(p, Some(Sight { surface, horizon, unobstructed: boundary || (j == 0 && i <= 1) }));
                current[x] = surface.max(horizon);
            }
            if y == start_y {
                rows.observer.copy_from_slice(&rows.current);
            }
        }
    }
}

/// Memory the per-thread visibility counts of [`cumulative`] may take together before threads
/// are left out.
const COUNTS_BUDGET: usize = 1 << 30;

/// How many workers count visibility, each with 4 bytes per pixel of its own. Four always may, up
/// to `threads`: with the shared elevations they take 24 bytes per pixel.
fn cumulative_workers(pixels: usize, observers: usize, threads: usize) -> usize {
    let affordable = (COUNTS_BUDGET / pixels.saturating_mul(4).max(1)).max(4);
    threads.min(observers).min(affordable).max(1)
}

/// GDAL 3.13.3 cumulative observer grid and Byte normalization. Reuses the normal
/// recurrence on the full DEM; counters are checked before allocating or running.
///
/// Observers are shared out among threads that each count in integers, so that the sums do not
/// depend on which thread ran which observer.
fn cumulative(ds: &RasterDataset, o: &ViewshedOptions) -> Result<RasterDataset> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    if o.observer_spacing == 0 {
        return Err(Error::InvalidArgument("cumulative observer spacing must be positive".into()));
    }
    if o.max_distance != 0.0 {
        return Err(Error::InvalidArgument("maximum distance cannot be used in cumulative mode".into()));
    }
    let (w, h) = (ds.raster.cols, ds.raster.rows);
    let observers = w.div_ceil(o.observer_spacing).checked_mul(h.div_ceil(o.observer_spacing));
    let Some(observers) = observers.filter(|&n| n <= u32::MAX as usize) else {
        return Err(Error::InvalidArgument("cumulative visibility exceeds UInt32 counter capacity".into()));
    };
    if o.curvature_coefficient.is_some_and(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument("viewshed options must be finite".into()));
    }
    // Observer coordinates are ignored, so they need not be finite.
    let gt = validate(ds, &ViewshedOptions { observer_x: 0.0, observer_y: 0.0, ..o.clone() })?;
    // Through coordinates and back, as GDAL places its observers.
    let pixels = |n: usize, origin: f64, size: f64| -> Result<Vec<isize>> {
        (0..n).step_by(o.observer_spacing).map(|i| observer_pixel(origin + (i as f64 + 0.5) * size, origin, size)).collect()
    };
    let (xs, ys) = (pixels(w, gt[0], gt[1])?, pixels(h, gt[3], gt[5])?);
    let z = elevations(ds, o.band, 0..w, 0..h)?;
    // GDAL's cumulative executors write to MEM datasets without a CRS, so their
    // calcHeightAdjFactor() returns zero even when a coefficient was supplied.
    let surface =
        Surface { z: &z, width: w, height: h, cell: (gt[1], gt[5]), observer_height: o.observer_height, max_distance: 0.0, curvature: 0.0 };
    let next = AtomicUsize::new(0);
    let counts = crate::par::map_range_coarse(cumulative_workers(w * h, observers, crate::par::threads()), |_| {
        // Nothing is left for a worker that starts late, or after another when they run in turn.
        if next.load(Relaxed) >= observers {
            return Ok(None);
        }
        // Allocated before an observer is claimed: the others do the work of a worker that fails.
        let (mut sums, mut rows) = (filled(w * h, 0u32)?, Rows::new(w)?);
        loop {
            let n = next.fetch_add(1, Relaxed);
            if n >= observers {
                return Ok(Some(sums));
            }
            surface.sweep((xs[n / ys.len()], ys[n % ys.len()]), &mut rows, |p, sight| {
                sums[p] += u32::from(sight.is_some_and(|s| s.visible(o.target_height)));
            });
        }
    });
    drop(z);
    let sums = merge_counts(counts)?;
    let max = sums.iter().copied().max().unwrap_or(0);
    let factor = if max == 0 { 0.0 } else { 255.0 / f64::from(max) };
    let bytes = sums.into_iter().map(|n| (factor * f64::from(n)).floor() as u8).collect();
    Ok(super::build_raster_data(Grid::of(&ds.raster), RasterData::U8(bytes), 1, None, &ds.crs())?.unreferenced_as(ds))
}

/// Adds up the workers' counts. A worker that got its memory ran until no observer was left, so
/// one is enough for a complete result; a failure matters only when all failed.
fn merge_counts(counts: Vec<Result<Option<Vec<u32>>>>) -> Result<Vec<u32>> {
    let (mut sums, mut failure) = (None::<Vec<u32>>, None);
    for part in counts {
        match (part, &mut sums) {
            (Ok(Some(part)), Some(sums)) => sums.iter_mut().zip(part).for_each(|(sum, n)| *sum += n),
            (Ok(Some(part)), None) => sums = Some(part),
            (Ok(None), _) => {}
            (Err(e), _) => failure = Some(e),
        }
    }
    match (sums, failure) {
        (Some(sums), _) => Ok(sums),
        (None, Some(e)) => Err(e),
        (None, None) => Ok(Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn dem(v: Vec<f64>, w: usize, h: usize, nd: Option<f64>) -> RasterDataset {
        build_raster(
            Grid { width: w, height: h, geo_transform: [0.0, 10.0, 0.0, h as f64 * 10.0, 0.0, -10.0] },
            vec![v],
            DataType::F64,
            nd,
            &crate::crs::SpatialRef::from_epsg(32611).unwrap(),
            |v, _| v,
        )
        .unwrap()
    }
    #[test]
    fn cumulative_ridge_spacing_and_full_extent() {
        let src = dem(vec![0.0, 0.0, 10.0, 0.0, 0.0], 5, 1, None);
        let o =
            ViewshedOptions { mode: ViewshedMode::Cumulative, observer_spacing: 2, curvature_coefficient: Some(0.0), ..Default::default() };
        let out = viewshed(&src, &o).unwrap();
        assert_eq!(super::super::band_f64(&out.raster, 0), [170.0, 170.0, 255.0, 170.0, 170.0]);
        assert_eq!(out.geo_transform(), src.geo_transform());
        assert_eq!(out.nodata(), None);
        assert!(viewshed(&src, &ViewshedOptions { max_distance: 1.0, ..o.clone() }).is_err());
        assert!(viewshed(&src, &ViewshedOptions { observer_spacing: 0, ..o }).is_err());
    }
    /// GDAL 3.13.3 intentionally floors the rounded binary64 product, including at maximum.
    #[test]
    fn cumulative_normalization_preserves_reference_rounding() {
        for (n, expected) in [(7, 255.0), (25, 254.0)] {
            let src = dem(vec![0.0; n], n, 1, None);
            let out =
                viewshed(&src, &ViewshedOptions { mode: ViewshedMode::Cumulative, observer_spacing: 1, ..Default::default() }).unwrap();
            assert!(super::super::band_f64(&out.raster, 0).iter().all(|v| *v == expected));
        }
    }
    /// Sums of separate NORMAL viewsheds, for any number of threads.
    #[test]
    fn cumulative_matches_separate_observers_on_any_thread_count() {
        for (w, h, spacing) in [(23, 17, 1), (40, 9, 3), (9, 40, 4), (31, 1, 2), (1, 31, 2), (12, 12, 50), (1, 1, 1)] {
            let z = (0..w * h).map(|p| ((p * 7919 + p / w * 104_729) % 97) as f64 / 3.0).collect();
            let src = dem(z, w, h, None);
            for (observer_height, target_height) in [(2.0, 0.0), (20.0, 5.0), (-30.0, -90.0)] {
                let one = ViewshedOptions { observer_height, target_height, curvature_coefficient: Some(0.0), ..Default::default() };
                let mut sums = vec![0.0; w * h];
                for (x, y) in (0..w).step_by(spacing).flat_map(|x| (0..h).step_by(spacing).map(move |y| (x, y))) {
                    let (observer_x, observer_y) = ((x as f64 + 0.5) * 10.0, ((h - y) as f64 - 0.5) * 10.0);
                    let out = viewshed(&src, &ViewshedOptions { observer_x, observer_y, ..one.clone() }).unwrap();
                    for (sum, v) in sums.iter_mut().zip(super::super::band_f64(&out.raster, 0)) {
                        *sum += v / 255.0;
                    }
                }
                let max = sums.iter().copied().fold(0.0, f64::max);
                let expected: Vec<f64> = sums.iter().map(|n| (255.0 / max * n).floor()).collect();
                let o = ViewshedOptions {
                    mode: ViewshedMode::Cumulative,
                    observer_spacing: spacing,
                    // Ignored in this mode.
                    curvature_coefficient: Some(1.0),
                    observer_x: f64::NAN,
                    ..one
                };
                for threads in [1, 2, 4, 8] {
                    let out = crate::par::with_max_threads(Some(threads), || viewshed(&src, &o)).unwrap();
                    assert_eq!(super::super::band_f64(&out.raster, 0), expected, "{w}x{h} spacing {spacing}, {threads} threads");
                }
            }
        }
    }
    #[test]
    fn cumulative_rejects_nonfinite_elevations() {
        let mut src = dem(vec![0.0; 30], 6, 5, None);
        src.raster.set(0, 4, 5, f64::NAN).unwrap();
        let o = ViewshedOptions { mode: ViewshedMode::Cumulative, ..Default::default() };
        assert!(matches!(viewshed(&src, &o), Err(Error::InvalidArgument(_))));
    }
    #[test]
    fn cumulative_memory_bounds() {
        assert_eq!(cumulative_workers(1 << 20, 10_000, 8), 8);
        assert_eq!(cumulative_workers(1 << 20, 3, 8), 3);
        assert_eq!(cumulative_workers(1 << 25, 10_000, 64), 8);
        assert_eq!(cumulative_workers(usize::MAX, 10_000, 64), 4);
        // The floor of four never exceeds the configured threads.
        for threads in 1..=3 {
            assert_eq!(cumulative_workers(usize::MAX, 10_000, threads), threads);
        }
        assert_eq!(cumulative_workers(0, 0, 8), 1);
        assert!(matches!(filled(usize::MAX, 0u32), Err(Error::ResourceLimit(_))));
        // A worker without memory leaves its observers to the others.
        let failed = || Err(Error::ResourceLimit(String::new()));
        assert_eq!(merge_counts(vec![failed(), Ok(Some(vec![1, 2])), Ok(None), Ok(Some(vec![3, 4]))]).unwrap(), [4, 6]);
        assert!(matches!(merge_counts(vec![failed(), failed()]), Err(Error::ResourceLimit(_))));
    }
    #[test]
    fn ridge_heights_targets_and_radius() {
        let src = dem(vec![0.0, 0.0, 10.0, 0.0, 0.0], 5, 1, None);
        let mut o = ViewshedOptions { observer_x: 5.0, observer_y: 5.0, curvature_coefficient: Some(0.0), ..Default::default() };
        let v = viewshed(&src, &o).unwrap();
        assert_eq!(super::super::band_f64(&v.raster, 0), [255.0, 255.0, 255.0, 0.0, 0.0]);
        o.mode = ViewshedMode::Ground;
        let ground = viewshed(&src, &o).unwrap();
        assert_eq!(super::super::band_f64(&ground.raster, 0), [0.0, 0.0, 0.0, 14.0, 18.0]);
        o.mode = ViewshedMode::Normal;
        o.target_height = 14.0;
        let v = viewshed(&src, &o).unwrap();
        assert_eq!(v.raster.get(0, 0, 3), 255.0);
        assert_eq!(v.raster.get(0, 0, 4), 0.0);
        o.max_distance = 20.0;
        let v = viewshed(&src, &o).unwrap();
        assert_eq!((v.raster.cols, v.raster.rows), (3, 1));
    }
    #[test]
    fn nodata_and_validation() {
        let mut src = dem(vec![0.0, -9999.0, 0.0], 3, 1, Some(-9999.0));
        let o = ViewshedOptions { observer_x: 5.0, observer_y: 5.0, curvature_coefficient: Some(0.0), ..Default::default() };
        assert!(viewshed(&src, &o).is_ok(), "numeric nodata follows GDAL");
        src.raster.set(0, 0, 1, f64::NAN).unwrap();
        assert!(viewshed(&src, &o).is_err());
        let local = ViewshedOptions { max_distance: 1.0, ..o.clone() };
        // The radius crop includes the immediate neighbor, like GDAL.
        assert!(viewshed(&src, &local).is_err());
        assert!(viewshed(&src, &ViewshedOptions { observer_x: f64::INFINITY, ..o }).is_err());
        assert_eq!(ViewshedMode::parse("ACCUM").unwrap(), ViewshedMode::Cumulative);
    }
    #[test]
    fn outside_observers_and_radius_mask() {
        let src = dem(vec![0.0; 25], 5, 5, None);
        let o = ViewshedOptions {
            observer_x: -15.0,
            observer_y: 25.0,
            max_distance: 25.0,
            curvature_coefficient: Some(0.0),
            out_of_range: 7,
            ..Default::default()
        };
        let out = viewshed(&src, &o).unwrap();
        assert_eq!((out.raster.cols, out.raster.rows), (3, 5));
        assert_eq!(
            super::super::band_f64(&out.raster, 0),
            [255.0, 7.0, 7.0, 255.0, 255.0, 7.0, 255.0, 255.0, 7.0, 255.0, 255.0, 7.0, 255.0, 7.0, 7.0]
        );
        let north = viewshed(&src, &ViewshedOptions { observer_x: 25.0, observer_y: 65.0, mode: ViewshedMode::Ground, ..o }).unwrap();
        assert_eq!(super::super::band_f64(&north.raster, 0), [0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0]);
    }
    #[test]
    fn curvature_and_symmetry() {
        let src = dem(vec![0.0; 81], 9, 9, None);
        let o = ViewshedOptions {
            observer_x: 45.0,
            observer_y: 45.0,
            observer_height: 0.0,
            curvature_coefficient: Some(1.0),
            ..Default::default()
        };
        let v = viewshed(&src, &o).unwrap();
        assert_eq!(v.raster.get(0, 4, 8), 0.0);
        for y in 0..9 {
            for x in 0..9 {
                assert_eq!(v.raster.get(0, y, x), v.raster.get(0, 8 - y, 8 - x));
            }
        }
        let flat = viewshed(&src, &ViewshedOptions { curvature_coefficient: Some(0.0), ..o }).unwrap();
        assert!(super::super::band_f64(&flat.raster, 0).iter().all(|v| *v == 255.0));
    }
}
