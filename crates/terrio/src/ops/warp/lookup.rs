//! Reusable nearest-neighbor warp lookup table ([`NearestWarpPlan`]).
//!
//! Precomputes the exact destination-to-source nearest-neighbor pixel mapping once for a
//! `(source grid, source CRS) -> (destination grid, destination CRS)` pair using the same
//! [`super::GenImgProj`], [`super::Approx`], world-lattice span anchoring, longitude-wrap, and
//! edge-retry rules as [`super::warp`] with [`super::Resampling::Nearest`] (GDAL 3.13.3 parity).
//! Subsequent planes on the identical grids apply the table via fork-safe parallel gather
//! ([`crate::par`]) with zero per-plane coordinate transformations.

use super::{Approx, GenImgProj, KernelVersion, WarpContext, grid_invariant_configured, is_pixel_translation};
use crate::crs::{SpatialRef, TransformOptions};
use crate::ops::{Grid, Resampling, invert_gt};
use crate::pixel::RasterElement;
use crate::{Error, Result};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use wbraster::DataType;

/// Sentinel stored in [`LookupIndices::U32`] for destination pixels outside the source grid or
/// whose inverse coordinate transformation failed.
const UNMAPPED_U32: u32 = u32::MAX;

/// Sentinel stored in [`LookupIndices::U64`] for destination pixels outside the source grid or
/// whose inverse coordinate transformation failed.
const UNMAPPED_U64: u64 = u64::MAX;

/// Options controlling how a [`NearestWarpPlan`] computes destination-to-source pixel indices.
#[derive(Debug, Clone)]
pub struct NearestWarpOptions {
    /// Maximum error, in source pixels, of the approximate transformer (`-et`; `0.0` for exact
    /// transforms). Defaults to `0.125`, matching [`super::WarpOptions::error_threshold`].
    pub error_threshold: f64,
    /// Coordinate operation selection controls, matching [`super::WarpOptions::transform_options`].
    pub transform_options: TransformOptions,
    /// Anchor approximate-transformer spans to the output pixel lattice so results do not depend
    /// on chunking, matching [`super::WarpOptions::grid_invariant`].
    pub grid_invariant: bool,
    /// Treat an unrotated geographic source covering one turn of longitude as periodic, matching
    /// [`super::WarpOptions::periodic_longitude`].
    pub periodic_longitude: bool,
}

impl Default for NearestWarpOptions {
    fn default() -> Self {
        Self {
            error_threshold: 0.125,
            transform_options: TransformOptions::default(),
            grid_invariant: grid_invariant_configured(),
            periodic_longitude: true,
        }
    }
}

/// Compact flat-index storage for [`NearestWarpPlan`].
#[derive(Debug, Clone)]
enum LookupIndices {
    /// Flat source pixel index (`row * src_width + col`), or [`UNMAPPED_U32`] when unmapped.
    /// Used whenever `src_width * src_height < u32::MAX`.
    U32(Vec<u32>),
    /// Flat source pixel index (`row * src_width + col`), or [`UNMAPPED_U64`] when unmapped.
    /// Used when `src_width * src_height >= u32::MAX`.
    U64(Vec<u64>),
}

impl LookupIndices {
    fn memory_bytes(&self) -> usize {
        match self {
            Self::U32(indices) => indices.len() * std::mem::size_of::<u32>(),
            Self::U64(indices) => indices.len() * std::mem::size_of::<u64>(),
        }
    }
}

/// Precomputed nearest-neighbor warp lookup table for repeated single-band warps between two fixed
/// grids and CRSs.
///
/// Each destination pixel stores its exact nearest-neighbor source pixel index (or an unmapped
/// sentinel), computed with the same [`super::Resampling::Nearest`] coordinate pipeline as
/// [`super::warp`]. Applying the plan to a source slice via [`Self::apply_f32`] or
/// [`Self::apply`] performs a parallel gather over [`crate::par`] without repeating CRS or
/// approximate-transformer work.
#[derive(Debug, Clone)]
pub struct NearestWarpPlan {
    src_grid: Grid,
    dst_grid: Grid,
    indices: LookupIndices,
    valid_pixels: usize,
}

impl NearestWarpPlan {
    /// Builds a reusable nearest-neighbor lookup plan between `src_grid` (in `src_srs`) and
    /// `dst_grid` (in `dst_srs`) with the given `error_threshold` (in source pixels; `0.125`
    /// matches GDAL's default, `0.0` forces exact per-pixel coordinate transforms).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if either grid is empty, overflows `usize`, has a
    /// non-finite or non-invertible geotransform, or if `error_threshold` is negative or
    /// non-finite. Returns [`Error::Crs`] when the CRS transformation cannot be created or is
    /// refused by policy.
    pub fn new(src_grid: Grid, src_srs: &SpatialRef, dst_grid: Grid, dst_srs: &SpatialRef, error_threshold: f64) -> Result<Self> {
        Self::with_options(src_grid, src_srs, dst_grid, dst_srs, &NearestWarpOptions { error_threshold, ..Default::default() })
    }

    /// Builds a reusable nearest-neighbor lookup plan with explicit [`NearestWarpOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if either grid is empty, overflows `usize`, has a
    /// non-finite or non-invertible geotransform, or if `options.error_threshold` is negative or
    /// non-finite. Returns [`Error::Crs`] when the CRS transformation cannot be created or is
    /// refused by policy.
    pub fn with_options(
        src_grid: Grid,
        src_srs: &SpatialRef,
        dst_grid: Grid,
        dst_srs: &SpatialRef,
        options: &NearestWarpOptions,
    ) -> Result<Self> {
        if src_grid.width == 0 || src_grid.height == 0 {
            return Err(Error::InvalidArgument("source grid dimensions must be non-zero".into()));
        }
        if dst_grid.width == 0 || dst_grid.height == 0 {
            return Err(Error::InvalidArgument("destination grid dimensions must be non-zero".into()));
        }
        let src_len = src_grid
            .width
            .checked_mul(src_grid.height)
            .ok_or_else(|| Error::InvalidArgument("source grid pixel count overflows usize".into()))?;
        let dst_len = dst_grid
            .width
            .checked_mul(dst_grid.height)
            .ok_or_else(|| Error::InvalidArgument("destination grid pixel count overflows usize".into()))?;
        if !src_grid.geo_transform.iter().all(|v| v.is_finite()) || invert_gt(&src_grid.geo_transform).is_none() {
            return Err(Error::InvalidArgument("the source geotransform is not invertible".into()));
        }
        if !dst_grid.geo_transform.iter().all(|v| v.is_finite()) || invert_gt(&dst_grid.geo_transform).is_none() {
            return Err(Error::InvalidArgument("the destination geotransform is not invertible".into()));
        }
        if !options.error_threshold.is_finite() || options.error_threshold < 0.0 {
            return Err(Error::InvalidArgument("error_threshold must be finite and non-negative".into()));
        }

        let mut t = GenImgProj::with_options(src_grid.geo_transform, src_srs, dst_srs, &options.transform_options)?;
        t.set_dst_gt(dst_grid.geo_transform);
        t.check_policy()?;

        let translation = t.ct.is_none() && is_pixel_translation(&src_grid.geo_transform, &dst_grid.geo_transform);
        let ctx = WarpContext {
            kernel_version: KernelVersion::default(),
            grid_invariant: options.grid_invariant,
            periodic_longitude: options.periodic_longitude,
            t: &t,
            approx: Approx { base: &t, max_error: options.error_threshold, check_aliasing: options.grid_invariant },
            src_w: src_grid.width,
            src_h: src_grid.height,
            resampling: Resampling::Nearest,
            translation,
            memory_limit: f64::INFINITY,
            resident: true,
            guessed: false,
            missed: AtomicBool::new(false),
            bands: 1,
            out_bits: 32,
            source_bits: 32,
            src_has_nodata: false,
            global_validity: false,
            dst_has_nodata: false,
            cutline: false,
            unified_center: false,
            source_extra: None,
            sample_all: false,
            src_grid: std::sync::OnceLock::new(),
            poles: std::sync::OnceLock::new(),
            sum_scale: 1.0,
        };

        let use_u32 = (src_len as u64) < u64::from(UNMAPPED_U32);
        let (indices, valid_pixels) = if use_u32 {
            let (table, valid) = build_lookup_table(&ctx, dst_grid.width, dst_grid.height, dst_len, UNMAPPED_U32, |idx| idx as u32);
            (LookupIndices::U32(table), valid)
        } else {
            let (table, valid) = build_lookup_table(&ctx, dst_grid.width, dst_grid.height, dst_len, UNMAPPED_U64, |idx| idx as u64);
            (LookupIndices::U64(table), valid)
        };

        t.check_policy()?;

        Ok(Self { src_grid, dst_grid, indices, valid_pixels })
    }

    /// Source grid dimensions `(width, height)` (i.e. `(cols, rows)`).
    pub fn src_shape(&self) -> (usize, usize) {
        (self.src_grid.width, self.src_grid.height)
    }

    /// Destination grid dimensions `(width, height)` (i.e. `(cols, rows)`).
    pub fn dst_shape(&self) -> (usize, usize) {
        (self.dst_grid.width, self.dst_grid.height)
    }

    /// Source grid specification (dimensions and geotransform).
    pub fn src_grid(&self) -> Grid {
        self.src_grid
    }

    /// Destination grid specification (dimensions and geotransform).
    pub fn dst_grid(&self) -> Grid {
        self.dst_grid
    }

    /// Destination GDAL-order geotransform `[x_origin, x_res, x_rot, y_origin, y_rot, y_res]`.
    pub fn dst_geo_transform(&self) -> [f64; 6] {
        self.dst_grid.geo_transform
    }

    /// Number of destination pixels that map inside the source grid.
    pub fn valid_pixel_count(&self) -> usize {
        self.valid_pixels
    }

    /// Size of the lookup index buffer in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.indices.memory_bytes()
    }

    /// Applies this nearest-neighbor plan to a single-band `f32` plane in parallel.
    ///
    /// Destination pixels outside the source extent, or whose nearest source pixel matches
    /// `src_nodata` (using `is_nan()` when `src_nodata` is `Some(v)` with `v.is_nan()`), are
    /// written with `dst_nodata`. All other mapped pixels copy the source value bit-for-bit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `src.len() != src_width * src_height` or
    /// `dst.len() != dst_width * dst_height` without modifying `dst`.
    pub fn apply_f32(&self, src: &[f32], src_nodata: Option<f32>, dst_nodata: f32, dst: &mut [f32]) -> Result<()> {
        self.validate_slices(src.len(), dst.len())?;
        let chunk_len = crate::par::chunk_len(dst.len(), 1 << 16);
        match (&self.indices, src_nodata) {
            (LookupIndices::U32(indices), None) => {
                apply_u32_chunks(indices, dst, chunk_len, |idx| src.get(idx as usize).copied().unwrap_or(dst_nodata));
            }
            (LookupIndices::U32(indices), Some(nd)) if nd.is_nan() => {
                apply_u32_chunks(indices, dst, chunk_len, |idx| match src.get(idx as usize) {
                    Some(&v) if !v.is_nan() => v,
                    _ => dst_nodata,
                });
            }
            (LookupIndices::U32(indices), Some(nd)) => {
                apply_u32_chunks(indices, dst, chunk_len, |idx| match src.get(idx as usize) {
                    Some(&v) if v != nd => v,
                    _ => dst_nodata,
                });
            }
            (LookupIndices::U64(indices), None) => {
                apply_u64_chunks(indices, dst, chunk_len, |idx| {
                    usize::try_from(idx).ok().and_then(|i| src.get(i)).copied().unwrap_or(dst_nodata)
                });
            }
            (LookupIndices::U64(indices), Some(nd)) if nd.is_nan() => {
                apply_u64_chunks(indices, dst, chunk_len, |idx| match usize::try_from(idx).ok().and_then(|i| src.get(i)) {
                    Some(&v) if !v.is_nan() => v,
                    _ => dst_nodata,
                });
            }
            (LookupIndices::U64(indices), Some(nd)) => {
                apply_u64_chunks(indices, dst, chunk_len, |idx| match usize::try_from(idx).ok().and_then(|i| src.get(i)) {
                    Some(&v) if v != nd => v,
                    _ => dst_nodata,
                });
            }
        }
        Ok(())
    }

    /// Applies this nearest-neighbor plan to a single-band typed slice (`u8`, `i8`, `u16`, `i16`,
    /// `u32`, `i32`, `u64`, `i64`, `f32`, or `f64`) in parallel.
    ///
    /// Destination pixels outside the source extent, or whose nearest source pixel matches
    /// `src_nodata` (matching `NaN` with `NaN` for floating-point types), are written with
    /// `dst_nodata`. All other mapped pixels copy the source value bit-for-bit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `src.len() != src_width * src_height` or
    /// `dst.len() != dst_width * dst_height` without modifying `dst`.
    pub fn apply<T: RasterElement>(&self, src: &[T], src_nodata: Option<T>, dst_nodata: T, dst: &mut [T]) -> Result<()> {
        self.validate_slices(src.len(), dst.len())?;
        let chunk_len = crate::par::chunk_len(dst.len(), 1 << 16);
        match (&self.indices, src_nodata) {
            (LookupIndices::U32(indices), None) => {
                apply_u32_chunks(indices, dst, chunk_len, |idx| src.get(idx as usize).copied().unwrap_or(dst_nodata));
            }
            (LookupIndices::U32(indices), Some(nd)) if is_nan_element(nd) => {
                apply_u32_chunks(indices, dst, chunk_len, |idx| match src.get(idx as usize) {
                    Some(&v) if !is_nan_element(v) => v,
                    _ => dst_nodata,
                });
            }
            (LookupIndices::U32(indices), Some(nd)) => {
                apply_u32_chunks(indices, dst, chunk_len, |idx| match src.get(idx as usize) {
                    Some(&v) if v != nd => v,
                    _ => dst_nodata,
                });
            }
            (LookupIndices::U64(indices), None) => {
                apply_u64_chunks(indices, dst, chunk_len, |idx| {
                    usize::try_from(idx).ok().and_then(|i| src.get(i)).copied().unwrap_or(dst_nodata)
                });
            }
            (LookupIndices::U64(indices), Some(nd)) if is_nan_element(nd) => {
                apply_u64_chunks(indices, dst, chunk_len, |idx| match usize::try_from(idx).ok().and_then(|i| src.get(i)) {
                    Some(&v) if !is_nan_element(v) => v,
                    _ => dst_nodata,
                });
            }
            (LookupIndices::U64(indices), Some(nd)) => {
                apply_u64_chunks(indices, dst, chunk_len, |idx| match usize::try_from(idx).ok().and_then(|i| src.get(i)) {
                    Some(&v) if v != nd => v,
                    _ => dst_nodata,
                });
            }
        }
        Ok(())
    }

    fn validate_slices(&self, src_len: usize, dst_len: usize) -> Result<()> {
        let expected_src = self.src_grid.width * self.src_grid.height;
        if src_len != expected_src {
            return Err(Error::InvalidArgument(format!(
                "source slice has {src_len} pixels, expected {expected_src} ({}x{})",
                self.src_grid.width, self.src_grid.height
            )));
        }
        let expected_dst = self.dst_grid.width * self.dst_grid.height;
        if dst_len != expected_dst {
            return Err(Error::InvalidArgument(format!(
                "destination slice has {dst_len} pixels, expected {expected_dst} ({}x{})",
                self.dst_grid.width, self.dst_grid.height
            )));
        }
        Ok(())
    }
}

/// Builds the flat destination-to-source lookup table across rows in parallel using the exact
/// coordinate transformation, longitude wrap, edge retry, and nearest-pixel rounding of
/// [`WarpContext::warp_row_with`].
fn build_lookup_table<I: Copy + Send>(
    ctx: &WarpContext<'_>,
    dst_w: usize,
    dst_h: usize,
    dst_len: usize,
    sentinel: I,
    pack: impl Fn(usize) -> I + Sync + Send,
) -> (Vec<I>, usize) {
    let mut table = vec![sentinel; dst_len];
    let src_w = ctx.src_w;
    let src_h = ctx.src_h;
    let (src_wf, src_hf) = (src_w as f64, src_h as f64);
    let wrap = ctx.source_wrap();
    let bounds = (0, 0, src_w, src_h);
    let rows_per_chunk = crate::par::chunk_len(dst_h, 1);
    let chunk_elems = rows_per_chunk * dst_w;
    let valid_pixels = AtomicUsize::new(0);

    crate::par::chunks_mut_coarse(&mut table, chunk_elems, |chunk_idx, out_chunk| {
        let row_start = chunk_idx * rows_per_chunk;
        let row_count = out_chunk.len() / dst_w;
        let mut xs = vec![0.0f64; dst_w];
        let mut ys = vec![0.0f64; dst_w];
        let mut ok = vec![false; dst_w];
        let mut local_valid = 0usize;

        for r in 0..row_count {
            let row = row_start + r;
            let y = row as f64 + 0.5;
            for (col, x) in xs.iter_mut().enumerate() {
                *x = col as f64 + 0.5;
            }
            ys.fill(y);
            ok.fill(false);
            ctx.transform_row(&mut xs, &mut ys, &mut ok);

            let out_row = &mut out_chunk[r * dst_w..(r + 1) * dst_w];
            for col in 0..dst_w {
                let point = ok[col].then_some((xs[col], ys[col]));
                let Some((px, py)) = ctx.source_point(wrap, point, col as f64 + 0.5, y, bounds) else {
                    continue;
                };
                if px < 0.0 || py < 0.0 || px + 1e-10 > src_wf || py + 1e-10 > src_hf {
                    continue;
                }
                let mut ix = (px + 1e-10) as usize;
                let mut iy = (py + 1e-10) as usize;
                if ix == src_w {
                    ix -= 1;
                }
                if iy == src_h {
                    iy -= 1;
                }
                out_row[col] = pack(iy * src_w + ix);
                local_valid += 1;
            }
        }
        valid_pixels.fetch_add(local_valid, Ordering::Relaxed);
    });

    (table, valid_pixels.into_inner())
}

#[inline(always)]
fn is_nan_element<T: RasterElement>(v: T) -> bool {
    matches!(T::DATA_TYPE, DataType::F32 | DataType::F64) && crate::pixel::Pixel::to_f64(v).is_nan()
}

fn apply_u32_chunks<T: Copy + Send>(indices: &[u32], dst: &mut [T], chunk_len: usize, sample: impl Fn(u32) -> T + Sync + Send) {
    crate::par::chunks_mut_coarse(dst, chunk_len, |chunk_idx, out_chunk| {
        let start = chunk_idx * chunk_len;
        let idx_chunk = &indices[start..start + out_chunk.len()];
        for (d, &idx) in out_chunk.iter_mut().zip(idx_chunk) {
            *d = sample(idx);
        }
    });
}

fn apply_u64_chunks<T: Copy + Send>(indices: &[u64], dst: &mut [T], chunk_len: usize, sample: impl Fn(u64) -> T + Sync + Send) {
    crate::par::chunks_mut_coarse(dst, chunk_len, |chunk_idx, out_chunk| {
        let start = chunk_idx * chunk_len;
        let idx_chunk = &indices[start..start + out_chunk.len()];
        for (d, &idx) in out_chunk.iter_mut().zip(idx_chunk) {
            *d = sample(idx);
        }
    });
}

#[cfg(test)]
mod warp_lookup {
    use super::*;
    use crate::ops::warp::{Nodata, WarpOptions, suggested_grid, warp};
    use crate::ops::{Resampling, build_raster_data};
    use wbraster::raster::RasterData;

    /// Builds a realistic EPSG:2277 (NAD83 / Texas South Central, US survey feet) source grid and
    /// an EPSG:3857 destination grid expanded past every source edge so unmapped border pixels and
    /// curved projected boundaries are exercised.
    fn texas_2277_to_3857_grids(src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> (Grid, SpatialRef, Grid, SpatialRef) {
        let src_srs = SpatialRef::from_epsg(2277).unwrap();
        let dst_srs = SpatialRef::from_epsg(3857).unwrap();
        // Central Texas (near Austin) in EPSG:2277 US survey feet, 10 ft pixels.
        let src_gt = [3_110_000.0, 10.0, 0.0, 10_070_000.0, 0.0, -10.0];
        let src_grid = Grid { width: src_w, height: src_h, geo_transform: src_gt };
        let (sug_gt, sug_w, sug_h) = suggested_grid(src_w, src_h, src_gt, &src_srs, &dst_srs).unwrap();
        // Expand destination extent by 15% on each side so all four edges include unmapped pixels.
        let width_m = sug_gt[1] * sug_w as f64;
        let height_m = (-sug_gt[5]) * sug_h as f64;
        let min_x = sug_gt[0] - 0.15 * width_m;
        let max_y = sug_gt[3] + 0.15 * height_m;
        let dx = (1.30 * width_m) / dst_w as f64;
        let dy = (1.30 * height_m) / dst_h as f64;
        let dst_grid = Grid { width: dst_w, height: dst_h, geo_transform: [min_x, dx, 0.0, max_y, 0.0, -dy] };
        (src_grid, src_srs, dst_grid, dst_srs)
    }

    fn make_f32_plane(w: usize, h: usize, nodata: Option<f32>, seed: u32) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h);
        for row in 0..h {
            for col in 0..w {
                let idx = (row * w + col) as u32;
                let hval = idx.wrapping_mul(2_654_435_761).wrapping_add(seed.wrapping_mul(40_503));
                if let Some(nd) = nodata
                    && hval.is_multiple_of(7)
                {
                    // For NaN nodata, alternate canonical and non-canonical negative NaN bits.
                    if nd.is_nan() && hval.is_multiple_of(14) {
                        out.push(f32::from_bits(0xffc0_0001));
                    } else {
                        out.push(nd);
                    }
                    continue;
                }
                if hval.is_multiple_of(19) {
                    out.push(-0.0);
                } else if hval.is_multiple_of(23) {
                    out.push(0.0);
                } else {
                    out.push(((hval % 10_000) as f32) * 0.0125 - 25.0);
                }
            }
        }
        out
    }

    fn assert_f32_bits_identical(got: &[f32], expected: &[f32], context: &str) {
        assert_eq!(got.len(), expected.len(), "{context}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "{context}: pixel {i} bit mismatch: got {g:?} (0x{:08x}) != expected {e:?} (0x{:08x})",
                g.to_bits(),
                e.to_bits()
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reference_warp(
        src_grid: Grid,
        src_srs: &SpatialRef,
        dst_grid: Grid,
        dst_srs: &SpatialRef,
        data: RasterData,
        src_nodata: Option<f64>,
        dst_nodata: Option<f64>,
        error_threshold: f64,
        memory_limit: Option<f64>,
    ) -> RasterData {
        let ds = build_raster_data(src_grid, data, 1, src_nodata, src_srs).unwrap();
        let mut opts = WarpOptions {
            dst_srs: Some(dst_srs.clone()),
            dst_transform: Some(dst_grid.geo_transform),
            size: Some((dst_grid.width, dst_grid.height)),
            resampling: Resampling::Nearest,
            src_nodata: match src_nodata {
                Some(v) => Nodata::Values(vec![v]),
                None => Nodata::None,
            },
            dst_nodata: match dst_nodata {
                Some(v) => Nodata::Values(vec![v]),
                None => Nodata::None,
            },
            error_threshold,
            ..Default::default()
        };
        if let Some(limit) = memory_limit {
            opts.memory_limit = limit;
        }
        warp(&[&ds], &opts).unwrap().raster.data
    }

    #[test]
    fn epsg_2277_to_3857_f32_bit_identical_approx_and_exact() {
        let (src_grid, src_srs, dst_grid, dst_srs) = texas_2277_to_3857_grids(67, 53, 73, 61);

        for error_threshold in [0.125, 0.0] {
            let plan = NearestWarpPlan::new(src_grid, &src_srs, dst_grid, &dst_srs, error_threshold).unwrap();
            assert_eq!(plan.src_shape(), (67, 53));
            assert_eq!(plan.dst_shape(), (73, 61));
            assert_eq!(plan.dst_geo_transform(), dst_grid.geo_transform);
            assert_eq!(plan.memory_bytes(), 73 * 61 * std::mem::size_of::<u32>());
            assert!(plan.valid_pixel_count() > 0 && plan.valid_pixel_count() < 73 * 61);

            // 1. NaN nodata (including non-canonical NaN bits in source).
            let src_nan = make_f32_plane(67, 53, Some(f32::NAN), 1);
            let expected_nan = reference_warp(
                src_grid,
                &src_srs,
                dst_grid,
                &dst_srs,
                RasterData::F32(src_nan.clone()),
                Some(f64::NAN),
                Some(f64::NAN),
                error_threshold,
                None,
            );
            let expected_nan = expected_nan.as_f32_slice().unwrap();

            let mut got_f32 = vec![1234.5f32; 73 * 61];
            plan.apply_f32(&src_nan, Some(f32::NAN), f32::NAN, &mut got_f32).unwrap();
            assert_f32_bits_identical(&got_f32, expected_nan, &format!("NaN apply_f32 et={error_threshold}"));

            let mut got_generic = vec![-777.0f32; 73 * 61];
            plan.apply(&src_nan, Some(f32::NAN), f32::NAN, &mut got_generic).unwrap();
            assert_f32_bits_identical(&got_generic, expected_nan, &format!("NaN apply<f32> et={error_threshold}"));

            // 2. Finite nodata (-9999.0).
            let src_finite = make_f32_plane(67, 53, Some(-9999.0), 2);
            let expected_finite = reference_warp(
                src_grid,
                &src_srs,
                dst_grid,
                &dst_srs,
                RasterData::F32(src_finite.clone()),
                Some(-9999.0),
                Some(-9999.0),
                error_threshold,
                None,
            );
            let expected_finite = expected_finite.as_f32_slice().unwrap();

            let mut got_f32 = vec![f32::NAN; 73 * 61];
            plan.apply_f32(&src_finite, Some(-9999.0), -9999.0, &mut got_f32).unwrap();
            assert_f32_bits_identical(&got_f32, expected_finite, &format!("finite apply_f32 et={error_threshold}"));

            let mut got_generic = vec![f32::NAN; 73 * 61];
            plan.apply(&src_finite, Some(-9999.0), -9999.0, &mut got_generic).unwrap();
            assert_f32_bits_identical(&got_generic, expected_finite, &format!("finite apply<f32> et={error_threshold}"));

            // 3. No source nodata (None), destination fill 0.0 (valid 0.0 / -0.0 preserved).
            let src_none = make_f32_plane(67, 53, None, 3);
            let expected_none = reference_warp(
                src_grid,
                &src_srs,
                dst_grid,
                &dst_srs,
                RasterData::F32(src_none.clone()),
                None,
                None,
                error_threshold,
                None,
            );
            let expected_none = expected_none.as_f32_slice().unwrap();

            let mut got_f32 = vec![99.0f32; 73 * 61];
            plan.apply_f32(&src_none, None, 0.0, &mut got_f32).unwrap();
            assert_f32_bits_identical(&got_f32, expected_none, &format!("none apply_f32 et={error_threshold}"));
        }
    }

    #[test]
    fn epsg_2277_to_3857_wide_row_matches_chunked_warp_across_512_spans() {
        // Width > 512 crosses multiple SPAN=512 world-lattice spans; tiny memory_limit forces
        // `warp` into many output chunks to verify chunk-independent bit-for-bit parity.
        let (src_grid, src_srs, dst_grid, dst_srs) = texas_2277_to_3857_grids(193, 29, 577, 19);
        let plan = NearestWarpPlan::new(src_grid, &src_srs, dst_grid, &dst_srs, 0.125).unwrap();
        let src = make_f32_plane(193, 29, Some(-9999.0), 42);

        let expected = reference_warp(
            src_grid,
            &src_srs,
            dst_grid,
            &dst_srs,
            RasterData::F32(src.clone()),
            Some(-9999.0),
            Some(-9999.0),
            0.125,
            Some(8192.0),
        );
        let expected = expected.as_f32_slice().unwrap();

        let mut got = vec![0.0f32; 577 * 19];
        plan.apply_f32(&src, Some(-9999.0), -9999.0, &mut got).unwrap();
        assert_f32_bits_identical(&got, expected, "wide 577x19 chunked warp parity");
    }

    #[test]
    fn u16_and_multi_type_slices_bit_identical() {
        let (src_grid, src_srs, dst_grid, dst_srs) = texas_2277_to_3857_grids(45, 37, 51, 43);
        let plan = NearestWarpPlan::new(src_grid, &src_srs, dst_grid, &dst_srs, 0.125).unwrap();

        // u16 with explicit nodata 65535.
        let src_u16: Vec<u16> = (0..(45 * 37)).map(|i| if i % 11 == 0 { u16::MAX } else { ((i * 131 + 7) % 60_000) as u16 }).collect();
        let expected_u16 = reference_warp(
            src_grid,
            &src_srs,
            dst_grid,
            &dst_srs,
            RasterData::U16(src_u16.clone()),
            Some(u16::MAX as f64),
            Some(u16::MAX as f64),
            0.125,
            None,
        );
        let mut got_u16 = vec![123u16; 51 * 43];
        plan.apply(&src_u16, Some(u16::MAX), u16::MAX, &mut got_u16).unwrap();
        assert_eq!(got_u16, expected_u16.as_u16_slice().unwrap());

        // u16 with no source nodata, fill 0 (valid 0 pixels preserved).
        let src_u16_none: Vec<u16> = (0..(45 * 37)).map(|i| (i % 17) as u16).collect();
        let expected_u16_none =
            reference_warp(src_grid, &src_srs, dst_grid, &dst_srs, RasterData::U16(src_u16_none.clone()), None, None, 0.125, None);
        let mut got_u16_none = vec![999u16; 51 * 43];
        plan.apply(&src_u16_none, None, 0u16, &mut got_u16_none).unwrap();
        assert_eq!(got_u16_none, expected_u16_none.as_u16_slice().unwrap());

        // u8, i16, i32, u32, and f64 with NaN nodata.
        let src_u8: Vec<u8> = (0..(45 * 37)).map(|i| if i % 9 == 0 { 255 } else { (i % 250) as u8 }).collect();
        let expected_u8 =
            reference_warp(src_grid, &src_srs, dst_grid, &dst_srs, RasterData::U8(src_u8.clone()), Some(255.0), Some(255.0), 0.125, None);
        let mut got_u8 = vec![0u8; 51 * 43];
        plan.apply(&src_u8, Some(255u8), 255u8, &mut got_u8).unwrap();
        assert_eq!(got_u8, expected_u8.as_u8_slice().unwrap());

        let src_i16: Vec<i16> = (0..(45 * 37)).map(|i| if i % 8 == 0 { -9999 } else { (i as i16).wrapping_mul(13) }).collect();
        let expected_i16 = reference_warp(
            src_grid,
            &src_srs,
            dst_grid,
            &dst_srs,
            RasterData::I16(src_i16.clone()),
            Some(-9999.0),
            Some(-9999.0),
            0.125,
            None,
        );
        let mut got_i16 = vec![0i16; 51 * 43];
        plan.apply(&src_i16, Some(-9999i16), -9999i16, &mut got_i16).unwrap();
        assert_eq!(got_i16, expected_i16.as_i16_slice().unwrap());

        let src_i32: Vec<i32> = (0..(45 * 37)).map(|i| if i % 13 == 0 { -1 } else { i * 1000 }).collect();
        let expected_i32 =
            reference_warp(src_grid, &src_srs, dst_grid, &dst_srs, RasterData::I32(src_i32.clone()), Some(-1.0), Some(-1.0), 0.125, None);
        let mut got_i32 = vec![0i32; 51 * 43];
        plan.apply(&src_i32, Some(-1i32), -1i32, &mut got_i32).unwrap();
        assert_eq!(got_i32, expected_i32.as_i32_slice().unwrap());

        let src_f64: Vec<f64> = (0..(45 * 37)).map(|i| if i % 7 == 0 { f64::NAN } else { (i as f64) * 0.375 - 10.0 }).collect();
        let expected_f64 = reference_warp(
            src_grid,
            &src_srs,
            dst_grid,
            &dst_srs,
            RasterData::F64(src_f64.clone()),
            Some(f64::NAN),
            Some(f64::NAN),
            0.125,
            None,
        );
        let mut got_f64 = vec![0.0f64; 51 * 43];
        plan.apply(&src_f64, Some(f64::NAN), f64::NAN, &mut got_f64).unwrap();
        for (i, (&g, &e)) in got_f64.iter().zip(expected_f64.as_f64_slice().unwrap()).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "f64 pixel {i} mismatch: {g:?} vs {e:?}");
        }
    }

    #[test]
    fn multi_plane_reuse_of_same_plan_matches_warp() {
        let (src_grid, src_srs, dst_grid, dst_srs) = texas_2277_to_3857_grids(51, 39, 59, 47);
        let plan = NearestWarpPlan::new(src_grid, &src_srs, dst_grid, &dst_srs, 0.125).unwrap();
        let mut dst = vec![0.0f32; 59 * 47];

        for plane_id in 0..5u32 {
            let nodata = if plane_id % 2 == 0 { f32::NAN } else { -9999.0 };
            let src = make_f32_plane(51, 39, Some(nodata), plane_id + 100);
            // Pre-fill dst with sentinel garbage to ensure every pixel is rewritten.
            dst.fill(42_424.25);
            plan.apply_f32(&src, Some(nodata), nodata, &mut dst).unwrap();

            let expected = reference_warp(
                src_grid,
                &src_srs,
                dst_grid,
                &dst_srs,
                RasterData::F32(src),
                Some(nodata as f64),
                Some(nodata as f64),
                0.125,
                None,
            );
            assert_f32_bits_identical(&dst, expected.as_f32_slice().unwrap(), &format!("plane {plane_id}"));
        }
    }

    #[test]
    fn degenerate_single_row_col_and_same_crs_grids_match_warp() {
        let srs = SpatialRef::from_epsg(3857).unwrap();
        for (sw, sh, dw, dh) in [(1, 1, 5, 5), (1, 17, 7, 19), (17, 1, 19, 7)] {
            let src_grid = Grid { width: sw, height: sh, geo_transform: [100.0, 10.0, 0.0, 500.0, 0.0, -10.0] };
            let dst_grid = Grid { width: dw, height: dh, geo_transform: [90.0, 7.0, 0.0, 510.0, 0.0, -7.0] };
            let plan = NearestWarpPlan::new(src_grid, &srs, dst_grid, &srs, 0.125).unwrap();
            let src = make_f32_plane(sw, sh, Some(-9999.0), 7);
            let expected =
                reference_warp(src_grid, &srs, dst_grid, &srs, RasterData::F32(src.clone()), Some(-9999.0), Some(-9999.0), 0.125, None);
            let mut got = vec![0.0f32; dw * dh];
            plan.apply_f32(&src, Some(-9999.0), -9999.0, &mut got).unwrap();
            assert_f32_bits_identical(&got, expected.as_f32_slice().unwrap(), &format!("{sw}x{sh}->{dw}x{dh}"));
        }
    }

    #[test]
    fn validation_errors_and_no_dst_mutation_on_length_mismatch() {
        let srs = SpatialRef::from_epsg(3857).unwrap();
        let ok_grid = Grid { width: 4, height: 3, geo_transform: [0.0, 1.0, 0.0, 3.0, 0.0, -1.0] };

        // Empty dimensions.
        assert!(NearestWarpPlan::new(Grid { width: 0, ..ok_grid }, &srs, ok_grid, &srs, 0.125).is_err());
        assert!(NearestWarpPlan::new(ok_grid, &srs, Grid { height: 0, ..ok_grid }, &srs, 0.125).is_err());
        // Overflowing dimensions.
        assert!(NearestWarpPlan::new(Grid { width: usize::MAX, height: 2, ..ok_grid }, &srs, ok_grid, &srs, 0.125).is_err());
        // Non-invertible or non-finite geotransforms.
        assert!(NearestWarpPlan::new(Grid { geo_transform: [0.0; 6], ..ok_grid }, &srs, ok_grid, &srs, 0.125).is_err());
        assert!(
            NearestWarpPlan::new(ok_grid, &srs, Grid { geo_transform: [f64::NAN, 1.0, 0.0, 0.0, 0.0, -1.0], ..ok_grid }, &srs, 0.125)
                .is_err()
        );
        // Invalid error_threshold.
        assert!(NearestWarpPlan::new(ok_grid, &srs, ok_grid, &srs, -0.1).is_err());
        assert!(NearestWarpPlan::new(ok_grid, &srs, ok_grid, &srs, f64::NAN).is_err());
        assert!(NearestWarpPlan::new(ok_grid, &srs, ok_grid, &srs, f64::INFINITY).is_err());

        let plan = NearestWarpPlan::new(ok_grid, &srs, ok_grid, &srs, 0.0).unwrap();
        assert_eq!(plan.src_grid(), ok_grid);
        assert_eq!(plan.dst_grid(), ok_grid);
        assert_eq!(plan.valid_pixel_count(), 12);

        let src = vec![1.0f32; 12];
        let mut dst = vec![7.0f32; 12];
        // Wrong source length must error without touching dst.
        assert!(matches!(plan.apply_f32(&src[..11], None, 0.0, &mut dst), Err(Error::InvalidArgument(_))));
        assert_eq!(dst, vec![7.0f32; 12]);
        // Wrong destination length must error without touching dst.
        assert!(matches!(plan.apply_f32(&src, None, 0.0, &mut dst[..10]), Err(Error::InvalidArgument(_))));
        assert_eq!(dst, vec![7.0f32; 12]);

        let src_u16 = vec![1u16; 12];
        let mut dst_u16 = vec![9u16; 12];
        assert!(matches!(plan.apply(&src_u16[..5], None, 0u16, &mut dst_u16), Err(Error::InvalidArgument(_))));
        assert_eq!(dst_u16, vec![9u16; 12]);
        assert!(matches!(plan.apply(&src_u16, None, 0u16, &mut dst_u16[..5]), Err(Error::InvalidArgument(_))));
        assert_eq!(dst_u16, vec![9u16; 12]);
    }

    #[test]
    fn u64_index_storage_handles_valid_nodata_and_sentinel() {
        let grid = Grid { width: 2, height: 2, geo_transform: [0.0, 1.0, 0.0, 2.0, 0.0, -1.0] };
        let plan =
            NearestWarpPlan { src_grid: grid, dst_grid: grid, indices: LookupIndices::U64(vec![3, UNMAPPED_U64, 1, 0]), valid_pixels: 3 };
        assert_eq!(plan.memory_bytes(), 4 * std::mem::size_of::<u64>());
        assert_eq!(plan.valid_pixel_count(), 3);

        // f32 with NaN nodata.
        let src_f32 = [10.0f32, f32::NAN, 30.0, -5.5];
        let mut dst_f32 = [0.0f32; 4];
        plan.apply_f32(&src_f32, Some(f32::NAN), -9999.0, &mut dst_f32).unwrap();
        assert_f32_bits_identical(&dst_f32, &[-5.5, -9999.0, -9999.0, 10.0], "u64 apply_f32 NaN");

        // f32 with finite nodata.
        let src_f32_fin = [10.0f32, -9999.0, 30.0, -5.5];
        plan.apply_f32(&src_f32_fin, Some(-9999.0), -1.0, &mut dst_f32).unwrap();
        assert_f32_bits_identical(&dst_f32, &[-5.5, -1.0, -1.0, 10.0], "u64 apply_f32 finite");

        // f32 with no nodata.
        plan.apply_f32(&src_f32_fin, None, 0.0, &mut dst_f32).unwrap();
        assert_f32_bits_identical(&dst_f32, &[-5.5, 0.0, -9999.0, 10.0], "u64 apply_f32 none");

        // Generic u16 and f64 with NaN nodata.
        let src_u16 = [10u16, 65535, 30, 40];
        let mut dst_u16 = [0u16; 4];
        plan.apply(&src_u16, Some(65535u16), 999u16, &mut dst_u16).unwrap();
        assert_eq!(dst_u16, [40, 999, 999, 10]);

        let src_f64 = [1.5f64, f64::NAN, 3.5, 4.5];
        let mut dst_f64 = [0.0f64; 4];
        plan.apply(&src_f64, Some(f64::NAN), -1.0, &mut dst_f64).unwrap();
        assert_eq!(dst_f64, [4.5, -1.0, -1.0, 1.5]);
    }
}
