// SPDX-FileCopyrightText: Copyright (c) 2002, i3 - information integration and imaging Fort Collin, CO
// SPDX-FileCopyrightText: Copyright (c) 2008-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2021, CLS
// SPDX-FileCopyrightText: Copyright (c) 2003, Frank Warmerdam <warmerdam@pobox.com>
// SPDX-FileCopyrightText: Copyright (c) 2007-2012, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2002, i3 - information integration and imaging Fort Collins, CO
// SPDX-FileCopyrightText: Copyright (c) 2007-2015, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2015, Faza Mahamood
// SPDX-FileCopyrightText: Copyright (c) 1999, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2007-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2008-2012, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//
// Derived from (translated to Rust and modified):
//   GDAL v3.13.3:
//     alg/gdaltransformer.cpp
//     alg/gdalwarpoperation.cpp
//     alg/gdalwarpkernel.cpp

//! Reusable warp lookup and resampling plans ([`NearestWarpPlan`], [`BilinearWarpPlan`],
//! [`CubicWarpPlan`]).
//!
//! Precomputes the destination-to-source pixel mapping (nearest) or source coordinates and local
//! footprint scales (bilinear, cubic) once for a
//! `(source grid, source CRS) -> (destination grid, destination CRS)` pair using the same
//! [`super::GenImgProj`], [`super::Approx`], world-lattice span anchoring, longitude-wrap,
//! edge-retry, and footprint-scale rules as [`super::warp`] (GDAL 3.12.1 / 3.13.3 parity).
//! Subsequent planes on the identical grids apply the plan via fork-safe parallel gather
//! ([`crate::par`]) with zero per-plane coordinate transformations.

use super::{
    Approx, GenImgProj, KernelVersion, WarpContext, copy_word, floor_i, grid_invariant_configured, is_pixel_translation, is_value_exact_as,
    next_up_f32, off_nodata, working_type,
};
use crate::crs::{SpatialRef, TransformOptions};
use crate::ops::{Grid, Resampling, invert_gt, warp_round};
use crate::pixel::{Pixel, RasterElement};
use crate::raster::{DataType, RasterData};
use crate::{Error, Result};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
/// [`Self::apply_data`] gathers the source values in parallel, without repeating CRS or
/// approximate-transformer work.
///
/// With [`NearestWarpOptions::grid_invariant`] (the default), `warp` samples each destination pixel
/// the same way whatever window of the destination it computes, so the plan gives the pixels of a
/// warp of the whole destination and of warps of any of its windows; a plan of a window is a plan
/// whose destination grid is that window. Without it (`TERRIO_WARP_GRID=GDAL`), `warp`'s
/// approximate transformer depends on the windows and chunks it computes, and its pixels can
/// differ from the plan's where those boundaries fall.
#[derive(Debug, Clone)]
pub struct NearestWarpPlan {
    src_grid: Grid,
    dst_grid: Grid,
    indices: LookupIndices,
    valid_pixels: usize,
    kernel_version: KernelVersion,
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
        let kernel_version = KernelVersion::default();
        let ctx = WarpContext {
            kernel_version,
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
            src_has_alpha: false,
            dst_has_alpha: false,
            global_validity: false,
            dst_has_nodata: false,
            cutline: false,
            unified_center: false,
            source_extra: None,
            sample_all: false,
            src_grid: std::sync::OnceLock::new(),
            poles: std::sync::OnceLock::new(),
            sum_scale: 1.0,
            seq_accum: false,
            shared_window: None,
            whole_window_valid: std::sync::OnceLock::new(),
            area_tolerance: std::sync::OnceLock::new(),
        };

        let use_u32 = (src_len as u64) < u64::from(UNMAPPED_U32);
        let (indices, valid_pixels) = if use_u32 {
            let (table, valid) = build_lookup_table(&ctx, dst_grid.width, dst_grid.height, dst_len, UNMAPPED_U32, |idx| idx as u32)?;
            (LookupIndices::U32(table), valid)
        } else {
            let (table, valid) = build_lookup_table(&ctx, dst_grid.width, dst_grid.height, dst_len, UNMAPPED_U64, |idx| idx as u64)?;
            (LookupIndices::U64(table), valid)
        };

        t.check_policy()?;

        Ok(Self { src_grid, dst_grid, indices, valid_pixels, kernel_version })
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

    /// The source pixel (`row * src_width + col`) that destination pixel `dst_index`
    /// (`row * dst_width + col`) samples, or `None` when it falls outside the source or its
    /// coordinates could not be transformed, or `dst_index` is outside the destination.
    pub fn source_index(&self, dst_index: usize) -> Option<usize> {
        match &self.indices {
            LookupIndices::U32(indices) => indices.get(dst_index).filter(|&&i| i != UNMAPPED_U32).map(|&i| i as usize),
            LookupIndices::U64(indices) => indices.get(dst_index).filter(|&&i| i != UNMAPPED_U64).and_then(|&i| usize::try_from(i).ok()),
        }
    }

    /// Size of the lookup index buffer in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.indices.memory_bytes()
    }

    /// Applies this plan to a single-band `f32` plane, in parallel, as [`super::warp`] with
    /// [`super::Resampling::Nearest`] warps it with these source and destination nodata values
    /// given explicitly: `None` stands for [`super::Nodata::None`], not for `warp`'s default
    /// ([`super::Nodata::Auto`], which gives the output the source's nodata value).
    ///
    /// Destination pixels outside the source, or whose source pixel is `src_nodata` (any NaN
    /// matching a NaN `src_nodata`), get `dst_nodata`, or 0 without one. Every other pixel copies
    /// its source value bit for bit, except that with a `dst_nodata`, a source value equal to it
    /// is moved off it to the next representable value, as `warp` and GDAL's `AvoidNoData()` move
    /// it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `src.len() != src_width * src_height` or
    /// `dst.len() != dst_width * dst_height`, without modifying `dst`.
    pub fn apply_f32(&self, src: &[f32], src_nodata: Option<f32>, dst_nodata: Option<f32>, dst: &mut [f32]) -> Result<()> {
        self.apply_slice(src, src_nodata, dst_nodata, DataType::F32, dst)
    }

    /// Applies this plan to a single-band plane of any data type, as [`Self::apply_f32`], and
    /// returns the destination plane in the same type. A `src_nodata` the plane's type cannot
    /// hold exactly is ignored, as `warp` ignores it.
    ///
    /// Planes that `warp` computes in a wider type than their own are refused rather than given
    /// other pixels: 64-bit integers (which `warp` stores through `f64`), a `dst_nodata` the
    /// plane's type cannot hold exactly, and any other plane whose working type (GDAL's
    /// `GDALWarpResolveWorkingDataType()`, such as `Int16` for an `Int8` plane in the GDAL 3.12
    /// mode) is not its own type. Warp those with [`super::warp`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `src` does not hold `src_width * src_height` values,
    /// [`Error::Unsupported`] for the planes above, and an error if the destination plane cannot
    /// be allocated.
    pub fn apply_data(&self, src: &RasterData, src_nodata: Option<f64>, dst_nodata: Option<f64>) -> Result<RasterData> {
        let data_type = src.data_type();
        let src_nodata = src_nodata.filter(|&v| is_value_exact_as(v, data_type));
        let refused = |why: &str| Err(Error::Unsupported(format!("a nearest warp plan applied to a {data_type:?} plane {why}: use warp")));
        if matches!(data_type, DataType::I64 | DataType::U64) {
            return refused("(warp stores 64-bit integers through f64)");
        }
        if dst_nodata.is_some_and(|v| !is_value_exact_as(v, data_type)) {
            return refused("with a destination nodata value the type cannot hold");
        }
        let work_type = working_type(self.kernel_version, data_type, data_type, &[src_nodata], &[dst_nodata]);
        if work_type != data_type {
            return refused(&format!("(warp computes it as {work_type:?})"));
        }
        fn run<T: Pixel>(
            plan: &NearestWarpPlan,
            src: &[T],
            src_nodata: Option<f64>,
            dst_nodata: Option<f64>,
            data_type: DataType,
        ) -> Result<Vec<T>> {
            let len = plan.dst_grid.width * plan.dst_grid.height;
            plan.validate_slices(src.len(), len)?;
            let mut dst = crate::dataset::fallible::filled_now(len, T::default(), "the warped plane")?;
            plan.apply_slice(src, src_nodata.map(T::from_f64), dst_nodata.map(T::from_f64), data_type, &mut dst)?;
            Ok(dst)
        }
        Ok(match src {
            RasterData::U8(v) => RasterData::U8(run(self, v, src_nodata, dst_nodata, DataType::U8)?),
            RasterData::I8(v) => RasterData::I8(run(self, v, src_nodata, dst_nodata, DataType::I8)?),
            RasterData::U16(v) => RasterData::U16(run(self, v, src_nodata, dst_nodata, DataType::U16)?),
            RasterData::I16(v) => RasterData::I16(run(self, v, src_nodata, dst_nodata, DataType::I16)?),
            RasterData::U32(v) => RasterData::U32(run(self, v, src_nodata, dst_nodata, DataType::U32)?),
            RasterData::I32(v) => RasterData::I32(run(self, v, src_nodata, dst_nodata, DataType::I32)?),
            RasterData::U64(v) => RasterData::U64(run(self, v, src_nodata, dst_nodata, DataType::U64)?),
            RasterData::I64(v) => RasterData::I64(run(self, v, src_nodata, dst_nodata, DataType::I64)?),
            RasterData::F32(v) => RasterData::F32(run(self, v, src_nodata, dst_nodata, DataType::F32)?),
            RasterData::F64(v) => RasterData::F64(run(self, v, src_nodata, dst_nodata, DataType::F64)?),
        })
    }

    /// Applies this plan to a single-band slice of one pixel type, as [`Self::apply_f32`].
    fn apply_slice<T: Pixel>(
        &self,
        src: &[T],
        src_nodata: Option<T>,
        dst_nodata: Option<T>,
        data_type: DataType,
        dst: &mut [T],
    ) -> Result<()> {
        self.validate_slices(src.len(), dst.len())?;
        let chunk_len = crate::par::chunk_len(dst.len(), 1 << 16);
        let fill = dst_nodata.unwrap_or_default();
        // As `warp` with an output nodata value, a valid source value equal to it is moved off it,
        // as GDAL's `AvoidNoData()` moves it.
        let moved = dst_nodata.map(|nd| T::from_f64(super::off_nodata(nd.to_f64(), data_type)));
        let nan_nodata = src_nodata.is_some_and(is_nan_element);
        let is_nodata = |v: T| if nan_nodata { is_nan_element(v) } else { src_nodata == Some(v) };
        let sample = |v: Option<&T>| match v {
            Some(&v) if !is_nodata(v) => match moved {
                Some(moved) if Some(v) == dst_nodata => moved,
                _ => v,
            },
            _ => fill,
        };
        match &self.indices {
            LookupIndices::U32(indices) => apply_u32_chunks(indices, dst, chunk_len, |idx| sample(src.get(idx as usize))),
            LookupIndices::U64(indices) => {
                apply_u64_chunks(indices, dst, chunk_len, |idx| sample(usize::try_from(idx).ok().and_then(|i| src.get(i))))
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
///
/// Allocates `dst_len` entries of `I` (4 bytes per destination pixel, or 8 bytes for sources with
/// at least `2^32 - 1` pixels) fallibly, returning an error if the table or row scratch buffers
/// exceed usable memory or fail to allocate.
fn build_lookup_table<I: Copy + Send>(
    ctx: &WarpContext<'_>,
    dst_w: usize,
    dst_h: usize,
    dst_len: usize,
    sentinel: I,
    pack: impl Fn(usize) -> I + Sync + Send,
) -> Result<(Vec<I>, usize)> {
    crate::dataset::fallible::check_usable(dst_len.checked_mul(size_of::<I>()), || format!("a {dst_w}x{dst_h} warp lookup table"))
        .map_err(Error::ResourceLimit)?;
    let mut table = crate::dataset::fallible::filled_now(dst_len, sentinel, "the warp lookup table")?;
    let src_w = ctx.src_w;
    let src_h = ctx.src_h;
    let (src_wf, src_hf) = (src_w as f64, src_h as f64);
    let wrap = ctx.source_wrap();
    let bounds = (0, 0, src_w, src_h);
    let rows_per_chunk = crate::par::chunk_len(dst_h, 1);
    let chunk_elems = rows_per_chunk * dst_w;
    let valid_pixels = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let alloc_err: std::sync::Mutex<Option<std::io::Error>> = std::sync::Mutex::new(None);

    crate::par::chunks_mut_coarse(&mut table, chunk_elems, |chunk_idx, out_chunk| {
        if failed.load(Ordering::Relaxed) {
            return;
        }
        let row_start = chunk_idx * rows_per_chunk;
        let row_count = out_chunk.len() / dst_w;
        let alloc_scratch = || -> std::io::Result<(Vec<f64>, Vec<f64>, Vec<bool>)> {
            let xs = crate::dataset::fallible::filled_now(dst_w, 0.0f64, "warp lookup row x coordinates")?;
            let ys = crate::dataset::fallible::filled_now(dst_w, 0.0f64, "warp lookup row y coordinates")?;
            let ok = crate::dataset::fallible::filled_now(dst_w, false, "warp lookup row validity mask")?;
            Ok((xs, ys, ok))
        };
        let (mut xs, mut ys, mut ok) = match alloc_scratch() {
            Ok(bufs) => bufs,
            Err(e) => {
                if let Ok(mut slot) = alloc_err.lock() {
                    slot.get_or_insert(e);
                }
                failed.store(true, Ordering::Relaxed);
                return;
            }
        };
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

    if let Some(e) = alloc_err.into_inner().ok().flatten() {
        return Err(e.into());
    }
    Ok((table, valid_pixels.into_inner()))
}

#[inline(always)]
fn is_nan_element<T: Pixel>(v: T) -> bool {
    v.to_f64().is_nan()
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

/// Options controlling how a [`BilinearWarpPlan`] or [`CubicWarpPlan`] computes destination-to-source
/// coordinates and local footprint scales.
#[derive(Debug, Clone)]
pub struct ResampleWarpOptions {
    /// Maximum error, in source pixels, of the approximate transformer (`-et`; `0.0` for exact
    /// transforms). Defaults to `0.125`, matching [`super::WarpOptions::error_threshold`].
    pub error_threshold: f64,
    /// Coordinate operation selection controls, matching [`super::WarpOptions::transform_options`].
    pub transform_options: TransformOptions,
    /// Which GDAL release's kernel-scale threshold and footprint arithmetic to match. Defaults to
    /// [`KernelVersion::default`], matching [`super::WarpOptions::kernel_version`].
    pub kernel_version: KernelVersion,
    /// Anchor approximate-transformer spans to the output pixel lattice so results do not depend
    /// on chunking, matching [`super::WarpOptions::grid_invariant`].
    ///
    /// Must be `true` for [`BilinearWarpPlan`] and [`CubicWarpPlan`]; setting `false` (including
    /// via `TERRIO_WARP_GRID=GDAL`) returns [`Error::InvalidArgument`] because chunk-dependent
    /// reference mode computes per-chunk source window scales.
    pub grid_invariant: bool,
    /// Treat an unrotated geographic source covering one turn of longitude as periodic, matching
    /// [`super::WarpOptions::periodic_longitude`].
    pub periodic_longitude: bool,
}

impl Default for ResampleWarpOptions {
    fn default() -> Self {
        Self {
            error_threshold: 0.125,
            transform_options: TransformOptions::default(),
            kernel_version: KernelVersion::default(),
            grid_invariant: grid_invariant_configured(),
            periodic_longitude: true,
        }
    }
}

/// Local kernel-scale storage for [`SampleWarpPlan`].
#[derive(Debug, Clone)]
enum ScaleMode {
    /// Every valid destination pixel qualifies for the fixed 2x2 bilinear / 4x4 cubic fast kernel
    /// (`xscale >= 0.95 && yscale >= 0.95` for `Gdal312`, `> 0.5` for `Gdal313`). Zero extra memory.
    AllFast,
    /// Constant downsampling scales across the entire grid (affine warp).
    Uniform(f64, f64),
    /// Per-pixel scales `(xscale, yscale)` for CRS-reprojected warps where at least one valid pixel
    /// triggers the wide-footprint separable kernel.
    PerPixel(Vec<(f64, f64)>),
}

impl ScaleMode {
    fn memory_bytes(&self) -> usize {
        match self {
            Self::AllFast | Self::Uniform(_, _) => 0,
            Self::PerPixel(s) => s.len() * std::mem::size_of::<(f64, f64)>(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlanKernel {
    Bilinear,
    Cubic,
}

/// Shared precomputed coordinate and scale table backing [`BilinearWarpPlan`] and [`CubicWarpPlan`].
#[derive(Debug, Clone)]
struct SampleWarpPlan {
    src_grid: Grid,
    dst_grid: Grid,
    /// Precomputed source coordinates `(sx, sy)` per destination pixel; `(f64::NAN, f64::NAN)`
    /// marks unmapped pixels.
    coords: Vec<(f64, f64)>,
    scales: ScaleMode,
    periodic_x: bool,
    kernel_version: KernelVersion,
    degenerate: bool,
    valid_pixels: usize,
}

#[inline(always)]
fn is_four_scale(xscale: f64, yscale: f64, kv: KernelVersion) -> bool {
    match kv {
        KernelVersion::Gdal312 => xscale >= 0.95 && yscale >= 0.95,
        KernelVersion::Gdal313 => xscale > 0.5 && yscale > 0.5,
    }
}

impl SampleWarpPlan {
    fn build(
        resampling: Resampling,
        src_grid: Grid,
        src_srs: &SpatialRef,
        dst_grid: Grid,
        dst_srs: &SpatialRef,
        options: &ResampleWarpOptions,
    ) -> Result<Self> {
        if src_grid.width == 0 || src_grid.height == 0 {
            return Err(Error::InvalidArgument("source grid dimensions must be non-zero".into()));
        }
        if dst_grid.width == 0 || dst_grid.height == 0 {
            return Err(Error::InvalidArgument("destination grid dimensions must be non-zero".into()));
        }
        let _src_len = src_grid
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
        if !options.grid_invariant {
            return Err(Error::InvalidArgument(
                "BilinearWarpPlan and CubicWarpPlan require grid_invariant: true; \
                 grid_invariant: false (TERRIO_WARP_GRID=GDAL) computes per-chunk source window scales"
                    .into(),
            ));
        }

        let mut t = GenImgProj::with_options(src_grid.geo_transform, src_srs, dst_srs, &options.transform_options)?;
        t.set_dst_gt(dst_grid.geo_transform);
        t.check_policy()?;

        let translation = t.ct.is_none() && is_pixel_translation(&src_grid.geo_transform, &dst_grid.geo_transform);
        let ctx = WarpContext {
            kernel_version: options.kernel_version,
            grid_invariant: options.grid_invariant,
            periodic_longitude: options.periodic_longitude,
            t: &t,
            approx: Approx { base: &t, max_error: options.error_threshold, check_aliasing: options.grid_invariant },
            src_w: src_grid.width,
            src_h: src_grid.height,
            resampling,
            translation,
            memory_limit: f64::INFINITY,
            resident: true,
            guessed: false,
            missed: AtomicBool::new(false),
            bands: 1,
            out_bits: 32,
            source_bits: 32,
            src_has_nodata: false,
            src_has_alpha: false,
            dst_has_alpha: false,
            global_validity: false,
            dst_has_nodata: false,
            cutline: false,
            unified_center: false,
            source_extra: None,
            sample_all: false,
            src_grid: std::sync::OnceLock::new(),
            poles: std::sync::OnceLock::new(),
            sum_scale: 1.0,
            seq_accum: false,
            shared_window: None,
            whole_window_valid: std::sync::OnceLock::new(),
            area_tolerance: std::sync::OnceLock::new(),
        };

        let periodic_x = ctx.global_longitude_turn().is_some();
        let degenerate = src_grid.width == 1 || src_grid.height == 1;
        let dst_w = dst_grid.width;
        let dst_h = dst_grid.height;
        let (src_w, src_h) = (src_grid.width, src_grid.height);
        let (src_wf, src_hf) = (src_w as f64, src_h as f64);
        let wrap = ctx.source_wrap();
        let bounds = (0, 0, src_w, src_h);
        let kv = options.kernel_version;

        let per_pixel_scales = !degenerate && ctx.scales_from_corners();
        let rows_per_chunk = crate::par::chunk_len(dst_h, 1);
        let chunk_elems = rows_per_chunk * dst_w;
        let num_chunks = dst_len.div_ceil(chunk_elems);
        // Memory footprint: `coords` holds 16 B/px (`ScaleMode::AllFast` and `ScaleMode::Uniform`
        // plans stay at 16 B/px total). When CRS reprojection triggers per-pixel downsampling
        // scales, the finished `ScaleMode::PerPixel` plan retains 32 B/px (`coords` + `flat`),
        // with ~48 B/px peak during wide-plan construction while per-chunk scale buffers are
        // flattened into `flat`.
        let mut coords = Vec::new();
        coords.try_reserve_exact(dst_len).map_err(|_| {
            Error::ResourceLimit(format!("destination grid ({dst_w}x{dst_h}) exceeds available memory for warp plan coordinates"))
        })?;
        coords.resize(dst_len, (f64::NAN, f64::NAN));
        let valid_pixels = AtomicUsize::new(0);
        type ScaleChunkSlot = std::sync::Mutex<Option<Vec<(f64, f64)>>>;
        let mut chunk_scales: Vec<ScaleChunkSlot> = Vec::new();
        if per_pixel_scales {
            chunk_scales.try_reserve_exact(num_chunks).map_err(|_| {
                Error::ResourceLimit(format!("destination grid ({dst_w}x{dst_h}) exceeds available memory for warp plan scale chunks"))
            })?;
            chunk_scales.resize_with(num_chunks, || std::sync::Mutex::new(None));
        }

        crate::par::chunks_mut_coarse(&mut coords, chunk_elems, |chunk_idx, out_chunk| {
            let chunk_len_local = out_chunk.len();
            let row_start = chunk_idx * rows_per_chunk;
            let row_count = chunk_len_local / dst_w;
            let mut xs = vec![0.0f64; dst_w];
            let mut ys = vec![0.0f64; dst_w];
            let mut ok = vec![false; dst_w];
            let mut local_valid = 0usize;
            let mut top = per_pixel_scales.then(|| ctx.corner_row(0, row_start, dst_w));
            let mut local_scales: Option<Vec<(f64, f64)>> = None;

            for r in 0..row_count {
                let row = row_start + r;
                let y = row as f64 + 0.5;
                for (col, x) in xs.iter_mut().enumerate() {
                    *x = col as f64 + 0.5;
                }
                ys.fill(y);
                ok.fill(false);
                ctx.transform_row(&mut xs, &mut ys, &mut ok);

                let row_scales = if let Some(top_row) = top.take() {
                    let bottom = ctx.corner_row(0, row + 1, dst_w);
                    let s = ctx.scales_between(0, row, dst_w, &top_row, &bottom);
                    top = Some(bottom);
                    Some(s)
                } else {
                    None
                };

                let out_row = &mut out_chunk[r * dst_w..(r + 1) * dst_w];
                for col in 0..dst_w {
                    let point = ok[col].then_some((xs[col], ys[col]));
                    let Some((px, py)) = ctx.source_point(wrap, point, col as f64 + 0.5, y, bounds) else {
                        continue;
                    };
                    if px < 0.0 || py < 0.0 || px + 1e-10 > src_wf || py + 1e-10 > src_hf {
                        continue;
                    }
                    out_row[col] = (px, py);
                    local_valid += 1;
                    if let Some(ref rs) = row_scales {
                        let (sx, sy) = rs[col];
                        if !is_four_scale(sx, sy, kv) {
                            let buf = local_scales.get_or_insert_with(|| vec![(1.0, 1.0); chunk_len_local]);
                            buf[r * dst_w + col] = (sx, sy);
                        }
                    }
                }
            }
            if let Some(buf) = local_scales {
                *chunk_scales[chunk_idx].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(buf);
            }
            valid_pixels.fetch_add(local_valid, Ordering::Relaxed);
        });

        let scales = if degenerate {
            ScaleMode::AllFast
        } else if per_pixel_scales {
            let chunks: Vec<Option<Vec<(f64, f64)>>> =
                chunk_scales.into_iter().map(|m| m.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner)).collect();
            if chunks.iter().any(Option::is_some) {
                let mut flat = Vec::new();
                flat.try_reserve_exact(dst_len).map_err(|_| {
                    Error::ResourceLimit(format!("destination grid ({dst_w}x{dst_h}) exceeds available memory for warp plan scales"))
                })?;
                for (ci, maybe_chunk) in chunks.into_iter().enumerate() {
                    let len = (dst_len - ci * chunk_elems).min(chunk_elems);
                    match maybe_chunk {
                        Some(v) => flat.extend_from_slice(&v),
                        None => flat.resize(flat.len() + len, (1.0, 1.0)),
                    }
                }
                ScaleMode::PerPixel(flat)
            } else {
                ScaleMode::AllFast
            }
        } else {
            let (xs, ys) = ctx.pixel_scales_row(0, 0, 1)[0];
            if is_four_scale(xs, ys, kv) { ScaleMode::AllFast } else { ScaleMode::Uniform(xs, ys) }
        };

        t.check_policy()?;

        Ok(Self { src_grid, dst_grid, coords, scales, periodic_x, kernel_version: kv, degenerate, valid_pixels: valid_pixels.into_inner() })
    }

    fn memory_bytes(&self) -> usize {
        self.coords.len() * std::mem::size_of::<(f64, f64)>() + self.scales.memory_bytes()
    }

    fn uses_wide_footprint(&self) -> bool {
        !matches!(self.scales, ScaleMode::AllFast)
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

    fn apply_f32(&self, kind: PlanKernel, src: &[f32], src_nodata: Option<f32>, dst_nodata: Option<f32>, dst: &mut [f32]) -> Result<()> {
        self.validate_slices(src.len(), dst.len())?;
        let fill = dst_nodata.unwrap_or(0.0);
        let avoid_nd = dst_nodata.filter(|nd| !nd.is_nan());
        match src_nodata {
            None => self.apply_f32_with(kind, src, NoValid, fill, avoid_nd, dst),
            Some(nd) if nd.is_nan() => self.apply_f32_with(kind, src, NanF32Valid, fill, avoid_nd, dst),
            Some(nd) => self.apply_f32_with(kind, src, FiniteF32Valid(nd), fill, avoid_nd, dst),
        }
        Ok(())
    }

    fn apply_f32_with<V: ValidPred<f32>>(
        &self,
        kind: PlanKernel,
        src: &[f32],
        valid: V,
        fill: f32,
        avoid_nd: Option<f32>,
        dst: &mut [f32],
    ) {
        let (src_w, src_h) = (self.src_grid.width, self.src_grid.height);
        let periodic_x = self.periodic_x;
        let kv = self.kernel_version;
        let chunk_len = crate::par::chunk_len(dst.len(), 1 << 14);
        let coords = &self.coords;
        let round_f32 = move |val: f64| -> f32 {
            let mut f = val as f32;
            if let Some(nd) = avoid_nd
                && f == nd
            {
                f = if f == f32::MAX { f32::from_bits(f.to_bits() - 1) } else { next_up_f32(f) };
            }
            f
        };

        if self.degenerate {
            crate::par::chunks_mut_coarse(dst, chunk_len, |chunk_idx, out_chunk| {
                let start = chunk_idx * chunk_len;
                let c_slice = &coords[start..start + out_chunk.len()];
                for (d, &(sx, sy)) in out_chunk.iter_mut().zip(c_slice) {
                    if sx.is_nan() {
                        *d = fill;
                        continue;
                    }
                    let ix = ((sx + 1e-10) as usize).min(src_w - 1);
                    let iy = ((sy + 1e-10) as usize).min(src_h - 1);
                    let v = src[iy * src_w + ix];
                    *d = if valid.is_valid(v) { round_f32(v as f64) } else { fill };
                }
            });
            return;
        }

        match &self.scales {
            ScaleMode::AllFast => {
                crate::par::chunks_mut_coarse(dst, chunk_len, |chunk_idx, out_chunk| {
                    let start = chunk_idx * chunk_len;
                    let c_slice = &coords[start..start + out_chunk.len()];
                    for (d, &(sx, sy)) in out_chunk.iter_mut().zip(c_slice) {
                        if sx.is_nan() {
                            *d = fill;
                            continue;
                        }
                        if V::HAS_NODATA {
                            let ix_c = ((sx + 1e-10) as usize).min(src_w - 1);
                            let iy_c = ((sy + 1e-10) as usize).min(src_h - 1);
                            if !valid.is_valid(src[iy_c * src_w + ix_c]) {
                                *d = fill;
                                continue;
                            }
                        }
                        let sample = match kind {
                            PlanKernel::Bilinear => sample_bilinear(src, src_w, src_h, periodic_x, valid, sx, sy),
                            PlanKernel::Cubic => sample_cubic(src, src_w, src_h, periodic_x, valid, sx, sy),
                        };
                        *d = match sample {
                            Some(v) => round_f32(v),
                            None => fill,
                        };
                    }
                });
            }
            &ScaleMode::Uniform(xscale, yscale) => {
                let method = match kind {
                    PlanKernel::Bilinear => Resampling::Bilinear,
                    PlanKernel::Cubic => Resampling::Cubic,
                };
                crate::par::chunks_mut_coarse(dst, chunk_len, |chunk_idx, out_chunk| {
                    let start = chunk_idx * chunk_len;
                    let c_slice = &coords[start..start + out_chunk.len()];
                    for (d, &(sx, sy)) in out_chunk.iter_mut().zip(c_slice) {
                        if sx.is_nan() {
                            *d = fill;
                            continue;
                        }
                        if V::HAS_NODATA {
                            let ix_c = ((sx + 1e-10) as usize).min(src_w - 1);
                            let iy_c = ((sy + 1e-10) as usize).min(src_h - 1);
                            if !valid.is_valid(src[iy_c * src_w + ix_c]) {
                                *d = fill;
                                continue;
                            }
                        }
                        let sample = sample_general(src, src_w, src_h, periodic_x, valid, method, xscale, yscale, sx, sy);
                        *d = match sample {
                            Some(v) => round_f32(v),
                            None => fill,
                        };
                    }
                });
            }
            ScaleMode::PerPixel(scales) => {
                let method = match kind {
                    PlanKernel::Bilinear => Resampling::Bilinear,
                    PlanKernel::Cubic => Resampling::Cubic,
                };
                crate::par::chunks_mut_coarse(dst, chunk_len, |chunk_idx, out_chunk| {
                    let start = chunk_idx * chunk_len;
                    let c_slice = &coords[start..start + out_chunk.len()];
                    let s_slice = &scales[start..start + out_chunk.len()];
                    for ((d, &(sx, sy)), &(xscale, yscale)) in out_chunk.iter_mut().zip(c_slice).zip(s_slice) {
                        if sx.is_nan() {
                            *d = fill;
                            continue;
                        }
                        if V::HAS_NODATA {
                            let ix_c = ((sx + 1e-10) as usize).min(src_w - 1);
                            let iy_c = ((sy + 1e-10) as usize).min(src_h - 1);
                            if !valid.is_valid(src[iy_c * src_w + ix_c]) {
                                *d = fill;
                                continue;
                            }
                        }
                        let sample = if is_four_scale(xscale, yscale, kv) {
                            match kind {
                                PlanKernel::Bilinear => sample_bilinear(src, src_w, src_h, periodic_x, valid, sx, sy),
                                PlanKernel::Cubic => sample_cubic(src, src_w, src_h, periodic_x, valid, sx, sy),
                            }
                        } else {
                            sample_general(src, src_w, src_h, periodic_x, valid, method, xscale, yscale, sx, sy)
                        };
                        *d = match sample {
                            Some(v) => round_f32(v),
                            None => fill,
                        };
                    }
                });
            }
        }
    }

    fn apply<T: RasterElement>(
        &self,
        kind: PlanKernel,
        src: &[T],
        src_nodata: Option<T>,
        dst_nodata: Option<T>,
        dst: &mut [T],
    ) -> Result<()> {
        self.validate_slices(src.len(), dst.len())?;
        let fill = dst_nodata.unwrap_or_default();
        let avoid_nd = dst_nodata.and_then(|nd| {
            let f = Pixel::to_f64(nd);
            (!f.is_nan()).then_some(f)
        });
        // The type `warp` computes and stores in (GDAL's `GDALWarpResolveWorkingDataType()`), in
        // which values are moved off the output nodata value.
        let work_type = working_type(
            self.kernel_version,
            T::DATA_TYPE,
            T::DATA_TYPE,
            &[src_nodata.map(Pixel::to_f64)],
            &[dst_nodata.map(Pixel::to_f64)],
        );
        match src_nodata {
            None => self.apply_generic_with(kind, src, NoValid, fill, avoid_nd, work_type, dst),
            Some(nd) if is_nan_element(nd) => self.apply_generic_with(kind, src, NanValid, fill, avoid_nd, work_type, dst),
            Some(nd) => self.apply_generic_with(kind, src, FiniteGenericValid(nd), fill, avoid_nd, work_type, dst),
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_generic_with<T: RasterElement, V: ValidPred<T>>(
        &self,
        kind: PlanKernel,
        src: &[T],
        valid: V,
        fill: T,
        avoid_nd: Option<f64>,
        work_type: DataType,
        dst: &mut [T],
    ) {
        let (src_w, src_h) = (self.src_grid.width, self.src_grid.height);
        let periodic_x = self.periodic_x;
        let kv = self.kernel_version;
        let out_type = T::DATA_TYPE;
        let chunk_len = crate::par::chunk_len(dst.len(), 1 << 14);
        let coords = &self.coords;
        let round_t = move |val: f64| -> T {
            let mut v = warp_round(val, work_type);
            if let Some(nd) = avoid_nd
                && v == nd
            {
                v = off_nodata(v, work_type);
            }
            T::from_f64(copy_word(v, work_type, out_type))
        };

        if self.degenerate {
            crate::par::chunks_mut_coarse(dst, chunk_len, |chunk_idx, out_chunk| {
                let start = chunk_idx * chunk_len;
                let c_slice = &coords[start..start + out_chunk.len()];
                for (d, &(sx, sy)) in out_chunk.iter_mut().zip(c_slice) {
                    if sx.is_nan() {
                        *d = fill;
                        continue;
                    }
                    let ix = ((sx + 1e-10) as usize).min(src_w - 1);
                    let iy = ((sy + 1e-10) as usize).min(src_h - 1);
                    let v = src[iy * src_w + ix];
                    *d = if valid.is_valid(v) { round_t(Pixel::to_f64(v)) } else { fill };
                }
            });
            return;
        }

        match &self.scales {
            ScaleMode::AllFast => {
                crate::par::chunks_mut_coarse(dst, chunk_len, |chunk_idx, out_chunk| {
                    let start = chunk_idx * chunk_len;
                    let c_slice = &coords[start..start + out_chunk.len()];
                    for (d, &(sx, sy)) in out_chunk.iter_mut().zip(c_slice) {
                        if sx.is_nan() {
                            *d = fill;
                            continue;
                        }
                        if V::HAS_NODATA {
                            let ix_c = ((sx + 1e-10) as usize).min(src_w - 1);
                            let iy_c = ((sy + 1e-10) as usize).min(src_h - 1);
                            if !valid.is_valid(src[iy_c * src_w + ix_c]) {
                                *d = fill;
                                continue;
                            }
                        }
                        let sample = match kind {
                            PlanKernel::Bilinear => sample_bilinear(src, src_w, src_h, periodic_x, valid, sx, sy),
                            PlanKernel::Cubic => sample_cubic(src, src_w, src_h, periodic_x, valid, sx, sy),
                        };
                        *d = match sample {
                            Some(v) => round_t(v),
                            None => fill,
                        };
                    }
                });
            }
            &ScaleMode::Uniform(xscale, yscale) => {
                let method = match kind {
                    PlanKernel::Bilinear => Resampling::Bilinear,
                    PlanKernel::Cubic => Resampling::Cubic,
                };
                crate::par::chunks_mut_coarse(dst, chunk_len, |chunk_idx, out_chunk| {
                    let start = chunk_idx * chunk_len;
                    let c_slice = &coords[start..start + out_chunk.len()];
                    for (d, &(sx, sy)) in out_chunk.iter_mut().zip(c_slice) {
                        if sx.is_nan() {
                            *d = fill;
                            continue;
                        }
                        if V::HAS_NODATA {
                            let ix_c = ((sx + 1e-10) as usize).min(src_w - 1);
                            let iy_c = ((sy + 1e-10) as usize).min(src_h - 1);
                            if !valid.is_valid(src[iy_c * src_w + ix_c]) {
                                *d = fill;
                                continue;
                            }
                        }
                        let sample = sample_general(src, src_w, src_h, periodic_x, valid, method, xscale, yscale, sx, sy);
                        *d = match sample {
                            Some(v) => round_t(v),
                            None => fill,
                        };
                    }
                });
            }
            ScaleMode::PerPixel(scales) => {
                let method = match kind {
                    PlanKernel::Bilinear => Resampling::Bilinear,
                    PlanKernel::Cubic => Resampling::Cubic,
                };
                crate::par::chunks_mut_coarse(dst, chunk_len, |chunk_idx, out_chunk| {
                    let start = chunk_idx * chunk_len;
                    let c_slice = &coords[start..start + out_chunk.len()];
                    let s_slice = &scales[start..start + out_chunk.len()];
                    for ((d, &(sx, sy)), &(xscale, yscale)) in out_chunk.iter_mut().zip(c_slice).zip(s_slice) {
                        if sx.is_nan() {
                            *d = fill;
                            continue;
                        }
                        if V::HAS_NODATA {
                            let ix_c = ((sx + 1e-10) as usize).min(src_w - 1);
                            let iy_c = ((sy + 1e-10) as usize).min(src_h - 1);
                            if !valid.is_valid(src[iy_c * src_w + ix_c]) {
                                *d = fill;
                                continue;
                            }
                        }
                        let sample = if is_four_scale(xscale, yscale, kv) {
                            match kind {
                                PlanKernel::Bilinear => sample_bilinear(src, src_w, src_h, periodic_x, valid, sx, sy),
                                PlanKernel::Cubic => sample_cubic(src, src_w, src_h, periodic_x, valid, sx, sy),
                            }
                        } else {
                            sample_general(src, src_w, src_h, periodic_x, valid, method, xscale, yscale, sx, sy)
                        };
                        *d = match sample {
                            Some(v) => round_t(v),
                            None => fill,
                        };
                    }
                });
            }
        }
    }
}

trait ValidPred<T: Copy>: Copy + Send + Sync {
    const HAS_NODATA: bool;
    fn is_valid(self, v: T) -> bool;
}

#[derive(Clone, Copy)]
struct NoValid;
impl<T: Copy> ValidPred<T> for NoValid {
    const HAS_NODATA: bool = false;
    #[inline(always)]
    fn is_valid(self, _v: T) -> bool {
        true
    }
}

#[derive(Clone, Copy)]
struct NanF32Valid;
impl ValidPred<f32> for NanF32Valid {
    const HAS_NODATA: bool = true;
    #[inline(always)]
    fn is_valid(self, v: f32) -> bool {
        !v.is_nan()
    }
}

#[derive(Clone, Copy)]
struct NanValid;
impl<T: RasterElement> ValidPred<T> for NanValid {
    const HAS_NODATA: bool = true;
    #[inline(always)]
    fn is_valid(self, v: T) -> bool {
        !is_nan_element(v)
    }
}

#[derive(Clone, Copy)]
struct FiniteF32Valid(f32);
impl ValidPred<f32> for FiniteF32Valid {
    const HAS_NODATA: bool = true;
    #[inline(always)]
    fn is_valid(self, v: f32) -> bool {
        v != self.0
    }
}

/// Compares source pixels against a finite nodata value directly in `T`.
///
/// Matches [`super::warp`]'s `f64` nodata comparison for all element types up to 32-bit and `f64`.
/// For `i64`/`u64` values with magnitude above `2^53`, this checks exact 64-bit integer equality
/// rather than comparing after lossy `f64` conversion (matching [`NearestWarpPlan::apply`]).
#[derive(Clone, Copy)]
struct FiniteGenericValid<T: Copy>(T);
impl<T: RasterElement> ValidPred<T> for FiniteGenericValid<T> {
    const HAS_NODATA: bool = true;
    #[inline(always)]
    fn is_valid(self, v: T) -> bool {
        v != self.0
    }
}

#[inline(always)]
fn wrap_column(x: i64, w: i64, periodic_x: bool) -> i64 {
    if periodic_x { x.rem_euclid(w) } else { x }
}

/// Bit-exact mirror of [`super::Kernel::bilinear`] (`GWKBilinearResample4Sample`).
#[inline(always)]
fn sample_bilinear<T: Pixel, V: ValidPred<T>>(
    src: &[T],
    src_w: usize,
    src_h: usize,
    periodic_x: bool,
    valid: V,
    sx: f64,
    sy: f64,
) -> Option<f64> {
    let (w, h) = (src_w as i64, src_h as i64);
    let mut ix = floor_i(sx - 0.5);
    let mut iy = floor_i(sy - 0.5);
    let mut rx = 1.5 - (sx - ix as f64);
    let mut ry = 1.5 - (sy - iy as f64);
    let (mut last_x, mut last_y) = (1, 1);
    if ix == -1 && !periodic_x {
        ix = 0;
        rx = 1.0;
        last_x = 0;
    }
    if iy == -1 {
        iy = 0;
        ry = 1.0;
        last_y = 0;
    }
    let (mut acc, mut div) = (0.0, 0.0);
    for (dx, dy, m) in [(0, 0, rx * ry), (1, 0, (1.0 - rx) * ry), (0, 1, rx * (1.0 - ry)), (1, 1, (1.0 - rx) * (1.0 - ry))] {
        if dx > last_x || dy > last_y {
            continue;
        }
        let x = wrap_column(ix + dx, w, periodic_x);
        let y = iy + dy;
        if x >= 0 && x < w && y >= 0 && y < h {
            let v = src[(y as usize) * src_w + (x as usize)];
            if valid.is_valid(v) {
                div += m;
                acc += Pixel::to_f64(v) * m;
            }
        }
    }
    if div == 1.0 {
        Some(acc)
    } else if div < 0.00001 {
        None
    } else {
        Some(acc / div)
    }
}

/// Bit-exact mirror of [`super::Kernel::cubic`] (`GWKCubicResample4Sample`).
#[inline(always)]
fn sample_cubic<T: Pixel, V: ValidPred<T>>(
    src: &[T],
    src_w: usize,
    src_h: usize,
    periodic_x: bool,
    valid: V,
    sx: f64,
    sy: f64,
) -> Option<f64> {
    let (w, h) = (src_w as i64, src_h as i64);
    let ix = floor_i(sx - 0.5);
    let iy = (sy - 0.5) as i64;
    if (!periodic_x && (ix - 1 < 0 || ix + 2 >= w)) || iy - 1 < 0 || iy + 2 >= h {
        return sample_bilinear(src, src_w, src_h, periodic_x, valid, sx, sy);
    }
    let weights = |x: f64| {
        let half = 0.5 * x;
        let three = 3.0 * x;
        let half2 = half * x;
        [half * (-1.0 + x * (2.0 - x)), 1.0 + half2 * (-5.0 + three), half * (1.0 + x * (4.0 - three)), half2 * (-1.0 + x)]
    };
    let cx = weights(sx - 0.5 - ix as f64);
    let mut rows = [0.0; 4];
    if !periodic_x {
        let x0 = (ix - 1) as usize;
        for (j, r) in rows.iter_mut().enumerate() {
            let y = (iy - 1 + j as i64) as usize;
            let base = y * src_w + x0;
            let taps = &src[base..base + 4];
            let mut acc = 0.0;
            for i in 0..4 {
                let v = taps[i];
                if !valid.is_valid(v) {
                    return sample_bilinear(src, src_w, src_h, periodic_x, valid, sx, sy);
                }
                acc += cx[i] * Pixel::to_f64(v);
            }
            *r = acc;
        }
    } else {
        for (j, r) in rows.iter_mut().enumerate() {
            let y = (iy - 1 + j as i64) as usize;
            let row_off = y * src_w;
            let mut acc = 0.0;
            for (i, &wt) in cx.iter().enumerate() {
                let x = wrap_column(ix - 1 + i as i64, w, true) as usize;
                let v = src[row_off + x];
                if !valid.is_valid(v) {
                    return sample_bilinear(src, src_w, src_h, periodic_x, valid, sx, sy);
                }
                acc += wt * Pixel::to_f64(v);
            }
            *r = acc;
        }
    }
    let cy = weights(sy - 0.5 - iy as f64);
    Some(cy[0] * rows[0] + cy[1] * rows[1] + cy[2] * rows[2] + cy[3] * rows[3])
}

/// Bit-exact mirror of [`super::Kernel::general`] (`GWKResample`) for Bilinear / Cubic downsampling.
#[allow(clippy::too_many_arguments)]
fn sample_general<T: Pixel, V: ValidPred<T>>(
    src: &[T],
    src_w: usize,
    src_h: usize,
    periodic_x: bool,
    valid: V,
    method: Resampling,
    xscale: f64,
    yscale: f64,
    sx: f64,
    sy: f64,
) -> Option<f64> {
    let radius = method.radius();
    let xr = if xscale < 1.0 { (radius as f64 / xscale).ceil() as i64 } else { radius as i64 };
    let yr = if yscale < 1.0 { (radius as f64 / yscale).ceil() as i64 } else { radius as i64 };
    let first = ((radius + 1) % 2) as i64;
    let (init_x, init_y) = (first - xr, first - yr);
    let ix = floor_i(sx - 0.5);
    let iy = floor_i(sy - 0.5);
    let dx = sx - 0.5 - ix as f64;
    let dy = sy - 0.5 - iy as f64;
    let (w, h) = (src_w as i64, src_h as i64);
    let (mut j0, mut j1) = (init_y, yr);
    if iy + j0 < 0 {
        j0 = -iy;
    }
    if iy + j1 >= h {
        j1 = h - iy - 1;
    }
    let (mut i0, mut i1) = (init_x, xr);
    if !periodic_x && ix + i0 < 0 {
        i0 = -ix;
    }
    if !periodic_x && ix + i1 >= w {
        i1 = w - ix - 1;
    }
    let wfn = |d: f64, s: f64| if s < 1.0 { method.weight(d * s) } else { method.weight(d) };
    let mut wxs = [0.0f64; 64];
    let nx = (i1 - i0 + 1).max(0) as usize;
    let hoisted = nx <= wxs.len();
    if hoisted {
        for (n, wt) in wxs[..nx].iter_mut().enumerate() {
            *wt = wfn((i0 + n as i64) as f64 - dx, xscale);
        }
    }
    let (mut acc, mut wsum) = (0.0, 0.0);
    for j in j0..j1 + 1 {
        let wy = wfn(j as f64 - dy, yscale);
        let line = ((iy + j) as usize) * src_w;
        let (mut la, mut lw) = (0.0, 0.0);
        if hoisted && !periodic_x && nx > 0 {
            let start = line + (ix + i0) as usize;
            let (taps, ws) = (&src[start..start + nx], &wxs[..nx]);
            if !V::HAS_NODATA {
                for (&v, &wx) in taps.iter().zip(ws) {
                    la += Pixel::to_f64(v) * wx;
                    lw += wx;
                }
            } else {
                for (&v, &wx) in taps.iter().zip(ws) {
                    if valid.is_valid(v) {
                        la += Pixel::to_f64(v) * wx;
                        lw += wx;
                    }
                }
            }
        } else {
            for i in i0..i1 + 1 {
                let at = line + wrap_column(ix + i, w, periodic_x) as usize;
                let v = src[at];
                if !valid.is_valid(v) {
                    continue;
                }
                let wx = if hoisted { wxs[(i - i0) as usize] } else { wfn(i as f64 - dx, xscale) };
                la += Pixel::to_f64(v) * wx;
                lw += wx;
            }
        }
        acc += la * wy;
        wsum += lw * wy;
    }
    if wsum < 0.000001 {
        return None;
    }
    if !(0.99999..=1.00001).contains(&wsum) { Some(acc / wsum) } else { Some(acc) }
}

/// Precomputed bilinear warp plan for repeated single-band warps between two fixed grids and CRSs.
///
/// Stores each destination pixel's exact source coordinate `(sx, sy)` (and local footprint scales
/// only when downsampling triggers the wide-footprint kernel), matching [`super::warp`] with
/// [`Resampling::Bilinear`] and `grid_invariant: true` bit-for-bit on non-NaN values (0 ULP, no
/// FMA; NaN values preserve NaN class rather than exact NaN payload/sign bits) across repeated
/// planes without repeating CRS or approximate-transformer work.
///
/// Requires `grid_invariant: true`; chunk-dependent `grid_invariant: false`
/// (`TERRIO_WARP_GRID=GDAL`) mode is rejected with [`Error::InvalidArgument`].
///
/// Memory footprint is `16 B/px` for standard/uniform-scale plans and `32 B/px` when per-pixel
/// downsampling scales are stored, with `~48 B/px` peak during wide-plan construction while
/// per-chunk scale buffers are flattened.
#[derive(Debug, Clone)]
pub struct BilinearWarpPlan(SampleWarpPlan);

impl BilinearWarpPlan {
    /// Builds a reusable bilinear warp plan between `src_grid` (in `src_srs`) and `dst_grid`
    /// (in `dst_srs`) with the given `error_threshold` (`0.125` matches GDAL's default; `0.0`
    /// forces exact per-pixel transforms).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if either grid is empty, overflows `usize`, has a
    /// non-finite or non-invertible geotransform, if `error_threshold` is negative or non-finite,
    /// or if `grid_invariant` is `false` (including via `TERRIO_WARP_GRID=GDAL`). Returns
    /// [`Error::ResourceLimit`] if the plan buffers cannot be allocated, and [`Error::Crs`] when
    /// the CRS transformation cannot be created or is refused by policy.
    pub fn new(src_grid: Grid, src_srs: &SpatialRef, dst_grid: Grid, dst_srs: &SpatialRef, error_threshold: f64) -> Result<Self> {
        Self::with_options(src_grid, src_srs, dst_grid, dst_srs, &ResampleWarpOptions { error_threshold, ..Default::default() })
    }

    /// Builds a reusable bilinear warp plan with explicit [`ResampleWarpOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`], [`Error::ResourceLimit`], or [`Error::Crs`] under the
    /// same conditions as [`Self::new`].
    pub fn with_options(
        src_grid: Grid,
        src_srs: &SpatialRef,
        dst_grid: Grid,
        dst_srs: &SpatialRef,
        options: &ResampleWarpOptions,
    ) -> Result<Self> {
        Ok(Self(SampleWarpPlan::build(Resampling::Bilinear, src_grid, src_srs, dst_grid, dst_srs, options)?))
    }

    /// Source grid dimensions `(width, height)`.
    pub fn src_shape(&self) -> (usize, usize) {
        (self.0.src_grid.width, self.0.src_grid.height)
    }

    /// Destination grid dimensions `(width, height)`.
    pub fn dst_shape(&self) -> (usize, usize) {
        (self.0.dst_grid.width, self.0.dst_grid.height)
    }

    /// Source grid specification (dimensions and geotransform).
    pub fn src_grid(&self) -> Grid {
        self.0.src_grid
    }

    /// Destination grid specification (dimensions and geotransform).
    pub fn dst_grid(&self) -> Grid {
        self.0.dst_grid
    }

    /// Destination GDAL-order geotransform `[x_origin, x_res, x_rot, y_origin, y_rot, y_res]`.
    pub fn dst_geo_transform(&self) -> [f64; 6] {
        self.0.dst_grid.geo_transform
    }

    /// Number of destination pixels that map inside the source grid.
    pub fn valid_pixel_count(&self) -> usize {
        self.0.valid_pixels
    }

    /// Size of the precomputed coordinate and scale buffers in bytes (`16 B/px` for
    /// standard/uniform-scale plans, `32 B/px` when per-pixel scales are stored).
    pub fn memory_bytes(&self) -> usize {
        self.0.memory_bytes()
    }

    /// Whether any valid destination pixel requires the wide-footprint downsampling kernel rather
    /// than the 2x2 bilinear fast path.
    pub fn uses_wide_footprint(&self) -> bool {
        self.0.uses_wide_footprint()
    }

    /// Applies this bilinear plan to a single-band `f32` plane in parallel.
    ///
    /// Pass `dst_nodata: None` to match `Nodata::None` (fills unmapped/masked pixels with `0.0`
    /// without `AvoidNoData` nudging), or `Some(nd)` to match `Nodata::Values([nd])` (fills with
    /// `nd` and nudges finite interpolated collisions off `nd` identically to [`super::warp`]).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `src.len() != src_width * src_height` or
    /// `dst.len() != dst_width * dst_height` without modifying `dst`.
    pub fn apply_f32(&self, src: &[f32], src_nodata: Option<f32>, dst_nodata: Option<f32>, dst: &mut [f32]) -> Result<()> {
        self.0.apply_f32(PlanKernel::Bilinear, src, src_nodata, dst_nodata, dst)
    }

    /// Applies this bilinear plan to a single-band typed slice (`u8`, `i8`, `u16`, `i16`, `u32`,
    /// `i32`, `u64`, `i64`, `f32`, or `f64`) in parallel.
    ///
    /// Source nodata (`src_nodata`) is compared directly in `T`, which matches [`super::warp`]'s
    /// `f64` nodata comparison for all element types except `i64`/`u64` values with magnitude
    /// above `2^53`, where this method performs exact 64-bit integer equality rather than lossy
    /// `f64` comparison. Destination nodata collision avoidance operates on the `f64` resampled
    /// value, matching [`super::warp`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `src.len() != src_width * src_height` or
    /// `dst.len() != dst_width * dst_height` without modifying `dst`.
    pub fn apply<T: RasterElement>(&self, src: &[T], src_nodata: Option<T>, dst_nodata: Option<T>, dst: &mut [T]) -> Result<()> {
        self.0.apply(PlanKernel::Bilinear, src, src_nodata, dst_nodata, dst)
    }
}

/// Precomputed cubic-convolution warp plan for repeated single-band warps between two fixed grids
/// and CRSs.
///
/// Stores each destination pixel's exact source coordinate `(sx, sy)` (and local footprint scales
/// only when downsampling triggers the wide-footprint kernel), matching [`super::warp`] with
/// [`Resampling::Cubic`] and `grid_invariant: true` bit-for-bit on non-NaN values (0 ULP, no FMA,
/// including edge/nodata bilinear fallback; NaN values preserve NaN class rather than exact NaN
/// payload/sign bits) across repeated planes without repeating CRS or approximate-transformer work.
///
/// Requires `grid_invariant: true`; chunk-dependent `grid_invariant: false`
/// (`TERRIO_WARP_GRID=GDAL`) mode is rejected with [`Error::InvalidArgument`].
///
/// Memory footprint is `16 B/px` for standard/uniform-scale plans and `32 B/px` when per-pixel
/// downsampling scales are stored, with `~48 B/px` peak during wide-plan construction while
/// per-chunk scale buffers are flattened.
#[derive(Debug, Clone)]
pub struct CubicWarpPlan(SampleWarpPlan);

impl CubicWarpPlan {
    /// Builds a reusable cubic warp plan between `src_grid` (in `src_srs`) and `dst_grid`
    /// (in `dst_srs`) with the given `error_threshold` (`0.125` matches GDAL's default; `0.0`
    /// forces exact per-pixel transforms).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if either grid is empty, overflows `usize`, has a
    /// non-finite or non-invertible geotransform, if `error_threshold` is negative or non-finite,
    /// or if `grid_invariant` is `false` (including via `TERRIO_WARP_GRID=GDAL`). Returns
    /// [`Error::ResourceLimit`] if the plan buffers cannot be allocated, and [`Error::Crs`] when
    /// the CRS transformation cannot be created or is refused by policy.
    pub fn new(src_grid: Grid, src_srs: &SpatialRef, dst_grid: Grid, dst_srs: &SpatialRef, error_threshold: f64) -> Result<Self> {
        Self::with_options(src_grid, src_srs, dst_grid, dst_srs, &ResampleWarpOptions { error_threshold, ..Default::default() })
    }

    /// Builds a reusable cubic warp plan with explicit [`ResampleWarpOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`], [`Error::ResourceLimit`], or [`Error::Crs`] under the
    /// same conditions as [`Self::new`].
    pub fn with_options(
        src_grid: Grid,
        src_srs: &SpatialRef,
        dst_grid: Grid,
        dst_srs: &SpatialRef,
        options: &ResampleWarpOptions,
    ) -> Result<Self> {
        Ok(Self(SampleWarpPlan::build(Resampling::Cubic, src_grid, src_srs, dst_grid, dst_srs, options)?))
    }

    /// Source grid dimensions `(width, height)`.
    pub fn src_shape(&self) -> (usize, usize) {
        (self.0.src_grid.width, self.0.src_grid.height)
    }

    /// Destination grid dimensions `(width, height)`.
    pub fn dst_shape(&self) -> (usize, usize) {
        (self.0.dst_grid.width, self.0.dst_grid.height)
    }

    /// Source grid specification (dimensions and geotransform).
    pub fn src_grid(&self) -> Grid {
        self.0.src_grid
    }

    /// Destination grid specification (dimensions and geotransform).
    pub fn dst_grid(&self) -> Grid {
        self.0.dst_grid
    }

    /// Destination GDAL-order geotransform `[x_origin, x_res, x_rot, y_origin, y_rot, y_res]`.
    pub fn dst_geo_transform(&self) -> [f64; 6] {
        self.0.dst_grid.geo_transform
    }

    /// Number of destination pixels that map inside the source grid.
    pub fn valid_pixel_count(&self) -> usize {
        self.0.valid_pixels
    }

    /// Size of the precomputed coordinate and scale buffers in bytes (`16 B/px` for
    /// standard/uniform-scale plans, `32 B/px` when per-pixel scales are stored).
    pub fn memory_bytes(&self) -> usize {
        self.0.memory_bytes()
    }

    /// Whether any valid destination pixel requires the wide-footprint downsampling kernel rather
    /// than the 4x4 cubic fast path.
    pub fn uses_wide_footprint(&self) -> bool {
        self.0.uses_wide_footprint()
    }

    /// Applies this cubic plan to a single-band `f32` plane in parallel.
    ///
    /// Pass `dst_nodata: None` to match `Nodata::None` (fills unmapped/masked pixels with `0.0`
    /// without `AvoidNoData` nudging), or `Some(nd)` to match `Nodata::Values([nd])` (fills with
    /// `nd` and nudges finite interpolated collisions off `nd` identically to [`super::warp`]).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `src.len() != src_width * src_height` or
    /// `dst.len() != dst_width * dst_height` without modifying `dst`.
    pub fn apply_f32(&self, src: &[f32], src_nodata: Option<f32>, dst_nodata: Option<f32>, dst: &mut [f32]) -> Result<()> {
        self.0.apply_f32(PlanKernel::Cubic, src, src_nodata, dst_nodata, dst)
    }

    /// Applies this cubic plan to a single-band typed slice (`u8`, `i8`, `u16`, `i16`, `u32`,
    /// `i32`, `u64`, `i64`, `f32`, or `f64`) in parallel.
    ///
    /// Source nodata (`src_nodata`) is compared directly in `T`, which matches [`super::warp`]'s
    /// `f64` nodata comparison for all element types except `i64`/`u64` values with magnitude
    /// above `2^53`, where this method performs exact 64-bit integer equality rather than lossy
    /// `f64` comparison. Destination nodata collision avoidance operates on the `f64` resampled
    /// value, matching [`super::warp`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `src.len() != src_width * src_height` or
    /// `dst.len() != dst_width * dst_height` without modifying `dst`.
    pub fn apply<T: RasterElement>(&self, src: &[T], src_nodata: Option<T>, dst_nodata: Option<T>, dst: &mut [T]) -> Result<()> {
        self.0.apply(PlanKernel::Cubic, src, src_nodata, dst_nodata, dst)
    }
}

#[cfg(test)]
mod warp_lookup {
    use super::*;
    use crate::ops::warp::{Nodata, WarpOptions, suggested_grid, warp};
    use crate::ops::{Resampling, build_raster_data};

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
            plan.apply_f32(&src_nan, Some(f32::NAN), Some(f32::NAN), &mut got_f32).unwrap();
            assert_f32_bits_identical(&got_f32, expected_nan, &format!("NaN apply_f32 et={error_threshold}"));

            let mut got_generic = vec![-777.0f32; 73 * 61];
            plan.apply_slice(&src_nan, Some(f32::NAN), Some(f32::NAN), DataType::F32, &mut got_generic).unwrap();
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
            plan.apply_f32(&src_finite, Some(-9999.0), Some(-9999.0), &mut got_f32).unwrap();
            assert_f32_bits_identical(&got_f32, expected_finite, &format!("finite apply_f32 et={error_threshold}"));

            let mut got_generic = vec![f32::NAN; 73 * 61];
            plan.apply_slice(&src_finite, Some(-9999.0), Some(-9999.0), DataType::F32, &mut got_generic).unwrap();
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
            plan.apply_f32(&src_none, None, None, &mut got_f32).unwrap();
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
        plan.apply_f32(&src, Some(-9999.0), Some(-9999.0), &mut got).unwrap();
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
        plan.apply_slice(&src_u16, Some(u16::MAX), Some(u16::MAX), DataType::U16, &mut got_u16).unwrap();
        assert_eq!(got_u16, expected_u16.as_u16_slice().unwrap());

        // u16 with no source nodata, fill 0 (valid 0 pixels preserved).
        let src_u16_none: Vec<u16> = (0..(45 * 37)).map(|i| (i % 17) as u16).collect();
        let expected_u16_none =
            reference_warp(src_grid, &src_srs, dst_grid, &dst_srs, RasterData::U16(src_u16_none.clone()), None, None, 0.125, None);
        let mut got_u16_none = vec![999u16; 51 * 43];
        plan.apply_slice(&src_u16_none, None, None, DataType::U16, &mut got_u16_none).unwrap();
        assert_eq!(got_u16_none, expected_u16_none.as_u16_slice().unwrap());

        // u8, i16, i32, u32, and f64 with NaN nodata.
        let src_u8: Vec<u8> = (0..(45 * 37)).map(|i| if i % 9 == 0 { 255 } else { (i % 250) as u8 }).collect();
        let expected_u8 =
            reference_warp(src_grid, &src_srs, dst_grid, &dst_srs, RasterData::U8(src_u8.clone()), Some(255.0), Some(255.0), 0.125, None);
        let mut got_u8 = vec![0u8; 51 * 43];
        plan.apply_slice(&src_u8, Some(255u8), Some(255u8), DataType::U8, &mut got_u8).unwrap();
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
        plan.apply_slice(&src_i16, Some(-9999i16), Some(-9999i16), DataType::I16, &mut got_i16).unwrap();
        assert_eq!(got_i16, expected_i16.as_i16_slice().unwrap());

        let src_i32: Vec<i32> = (0..(45 * 37)).map(|i| if i % 13 == 0 { -1 } else { i * 1000 }).collect();
        let expected_i32 =
            reference_warp(src_grid, &src_srs, dst_grid, &dst_srs, RasterData::I32(src_i32.clone()), Some(-1.0), Some(-1.0), 0.125, None);
        let mut got_i32 = vec![0i32; 51 * 43];
        plan.apply_slice(&src_i32, Some(-1i32), Some(-1i32), DataType::I32, &mut got_i32).unwrap();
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
        plan.apply_slice(&src_f64, Some(f64::NAN), Some(f64::NAN), DataType::F64, &mut got_f64).unwrap();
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
            plan.apply_f32(&src, Some(nodata), Some(nodata), &mut dst).unwrap();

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

    /// With the default stable grid, a warp of any window of the destination (bands of rows,
    /// columns, interior blocks) gives the plan's pixels for that window.
    #[test]
    fn plan_matches_warps_of_destination_windows() {
        let (src_grid, src_srs, dst_grid, dst_srs) = texas_2277_to_3857_grids(301, 257, 389, 331);
        let src = make_f32_plane(301, 257, Some(f32::NAN), 7);
        let plan = NearestWarpPlan::new(src_grid, &src_srs, dst_grid, &dst_srs, 0.125).unwrap();
        let mut planned = vec![0.0f32; 389 * 331];
        plan.apply_f32(&src, Some(f32::NAN), Some(f32::NAN), &mut planned).unwrap();
        let warp_window = |x0: usize, y0: usize, w: usize, h: usize| {
            let mut gt = dst_grid.geo_transform;
            gt[0] += x0 as f64 * gt[1];
            gt[3] += y0 as f64 * gt[5];
            let window = Grid { width: w, height: h, geo_transform: gt };
            let data = RasterData::F32(src.clone());
            reference_warp(src_grid, &src_srs, window, &dst_srs, data, Some(f64::NAN), Some(f64::NAN), 0.125, None)
                .as_f32_slice()
                .unwrap()
                .to_vec()
        };
        let cut = |x0: usize, y0: usize, w: usize, h: usize| -> Vec<f32> {
            (y0..y0 + h).flat_map(|r| planned[r * 389 + x0..r * 389 + x0 + w].iter().copied()).collect()
        };
        for band_rows in [1, 64, 100] {
            let banded: Vec<f32> = (0..331).step_by(band_rows).flat_map(|y0| warp_window(0, y0, 389, band_rows.min(331 - y0))).collect();
            assert_f32_bits_identical(&banded, &planned, &format!("bands of {band_rows} rows"));
        }
        for (x0, y0, w, h) in [(37, 0, 100, 331), (150, 77, 123, 91), (0, 40, 1, 200)] {
            assert_f32_bits_identical(&warp_window(x0, y0, w, h), &cut(x0, y0, w, h), &format!("window {x0},{y0} {w}x{h}"));
        }
        let mut mapped = 0;
        for (i, &v) in planned.iter().enumerate() {
            if let Some(s) = plan.source_index(i) {
                mapped += 1;
                // Nodata (NaN) source pixels are written as the destination nodata.
                assert!(if src[s].is_nan() { v.is_nan() } else { v.to_bits() == src[s].to_bits() }, "pixel {i}");
            }
        }
        assert_eq!((mapped, plan.source_index(389 * 331)), (plan.valid_pixel_count(), None));
    }

    #[test]
    fn apply_data_matches_typed_slices_and_warp() {
        let (src_grid, src_srs, dst_grid, dst_srs) = texas_2277_to_3857_grids(41, 33, 47, 37);
        let plan = NearestWarpPlan::new(src_grid, &src_srs, dst_grid, &dst_srs, 0.125).unwrap();
        let values: Vec<u16> = (0..41 * 33).map(|i| (i % 500) as u16).collect();
        let expected =
            reference_warp(src_grid, &src_srs, dst_grid, &dst_srs, RasterData::U16(values.clone()), Some(7.0), Some(9.0), 0.125, None);
        let got = plan.apply_data(&RasterData::U16(values.clone()), Some(7.0), Some(9.0)).unwrap();
        assert_eq!(got.as_u16_slice(), expected.as_u16_slice());
        let mut typed = vec![0u16; 47 * 37];
        plan.apply_slice(&values, Some(7), Some(9), DataType::U16, &mut typed).unwrap();
        assert_eq!(got.as_u16_slice(), Some(typed.as_slice()));
        let src = make_f32_plane(41, 33, Some(f32::NAN), 3);
        let mut f32_dst = vec![0.0f32; 47 * 37];
        plan.apply_f32(&src, Some(f32::NAN), Some(-1.0), &mut f32_dst).unwrap();
        let got = plan.apply_data(&RasterData::F32(src), Some(f64::NAN), Some(-1.0)).unwrap();
        assert_f32_bits_identical(got.as_f32_slice().unwrap(), &f32_dst, "apply_data f32");
        assert!(matches!(plan.apply_data(&RasterData::U8(vec![0; 5]), None, None), Err(Error::InvalidArgument(_))));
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
            plan.apply_f32(&src, Some(-9999.0), Some(-9999.0), &mut got).unwrap();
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
        assert!(matches!(plan.apply_f32(&src[..11], None, None, &mut dst), Err(Error::InvalidArgument(_))));
        assert_eq!(dst, vec![7.0f32; 12]);
        // Wrong destination length must error without touching dst.
        assert!(matches!(plan.apply_f32(&src, None, None, &mut dst[..10]), Err(Error::InvalidArgument(_))));
        assert_eq!(dst, vec![7.0f32; 12]);

        let src_u16 = vec![1u16; 12];
        let mut dst_u16 = vec![9u16; 12];
        assert!(matches!(plan.apply_slice(&src_u16[..5], None, None, DataType::U16, &mut dst_u16), Err(Error::InvalidArgument(_))));
        assert_eq!(dst_u16, vec![9u16; 12]);
        assert!(matches!(plan.apply_slice(&src_u16, None, None, DataType::U16, &mut dst_u16[..5]), Err(Error::InvalidArgument(_))));
        assert_eq!(dst_u16, vec![9u16; 12]);
    }

    #[test]
    fn u64_index_storage_handles_valid_nodata_and_sentinel() {
        let grid = Grid { width: 2, height: 2, geo_transform: [0.0, 1.0, 0.0, 2.0, 0.0, -1.0] };
        let plan = NearestWarpPlan {
            src_grid: grid,
            dst_grid: grid,
            indices: LookupIndices::U64(vec![3, UNMAPPED_U64, 1, 0]),
            valid_pixels: 3,
            kernel_version: KernelVersion::default(),
        };
        assert_eq!(plan.memory_bytes(), 4 * std::mem::size_of::<u64>());
        assert_eq!(plan.valid_pixel_count(), 3);

        // f32 with NaN nodata.
        let src_f32 = [10.0f32, f32::NAN, 30.0, -5.5];
        let mut dst_f32 = [0.0f32; 4];
        plan.apply_f32(&src_f32, Some(f32::NAN), Some(-9999.0), &mut dst_f32).unwrap();
        assert_f32_bits_identical(&dst_f32, &[-5.5, -9999.0, -9999.0, 10.0], "u64 apply_f32 NaN");

        // f32 with finite nodata.
        let src_f32_fin = [10.0f32, -9999.0, 30.0, -5.5];
        plan.apply_f32(&src_f32_fin, Some(-9999.0), Some(-1.0), &mut dst_f32).unwrap();
        assert_f32_bits_identical(&dst_f32, &[-5.5, -1.0, -1.0, 10.0], "u64 apply_f32 finite");

        // f32 with no nodata.
        plan.apply_f32(&src_f32_fin, None, None, &mut dst_f32).unwrap();
        assert_f32_bits_identical(&dst_f32, &[-5.5, 0.0, -9999.0, 10.0], "u64 apply_f32 none");

        // Generic u16 and f64 with NaN nodata.
        let src_u16 = [10u16, 65535, 30, 40];
        let mut dst_u16 = [0u16; 4];
        plan.apply_slice(&src_u16, Some(65535u16), Some(999u16), DataType::U16, &mut dst_u16).unwrap();
        assert_eq!(dst_u16, [40, 999, 999, 10]);

        let src_f64 = [1.5f64, f64::NAN, 3.5, 4.5];
        let mut dst_f64 = [0.0f64; 4];
        plan.apply_slice(&src_f64, Some(f64::NAN), Some(-1.0), DataType::F64, &mut dst_f64).unwrap();
        assert_eq!(dst_f64, [4.5, -1.0, -1.0, 1.5]);
    }

    /// A source nodata value the plane's type cannot hold is ignored, as `warp` ignores it, and
    /// planes `warp` computes in a wider type than their own are refused.
    #[test]
    fn apply_data_ignores_unusable_source_nodata_and_refuses_wider_working_types() {
        let (src_grid, src_srs, dst_grid, dst_srs) = texas_2277_to_3857_grids(41, 37, 47, 43);
        let plan = NearestWarpPlan::new(src_grid, &src_srs, dst_grid, &dst_srs, 0.125).unwrap();
        let values: Vec<u16> = (0..41 * 37).map(|i| (i % 13) as u16).collect();
        for src_nodata in [-9999.0, 2.4, f64::NAN] {
            let got = plan.apply_data(&RasterData::U16(values.clone()), Some(src_nodata), Some(9.0)).unwrap();
            let want = reference_warp(
                src_grid,
                &src_srs,
                dst_grid,
                &dst_srs,
                RasterData::U16(values.clone()),
                Some(src_nodata),
                Some(9.0),
                0.125,
                None,
            );
            assert_eq!(got.as_u16_slice().unwrap(), want.as_u16_slice().unwrap(), "u16, source nodata {src_nodata}");
        }
        let floats: Vec<f32> = (0..41 * 37).map(|i| if i % 5 == 0 { 0.1 } else { i as f32 }).collect();
        let got = plan.apply_data(&RasterData::F32(floats.clone()), Some(0.1), Some(-1.0)).unwrap();
        let want = reference_warp(src_grid, &src_srs, dst_grid, &dst_srs, RasterData::F32(floats), Some(0.1), Some(-1.0), 0.125, None);
        assert_f32_bits_identical(got.as_f32_slice().unwrap(), want.as_f32_slice().unwrap(), "f32, source nodata 0.1");

        let unsupported = |r: Result<RasterData>| matches!(r, Err(Error::Unsupported(_)));
        let bytes = RasterData::U8(vec![255; 41 * 37]);
        assert!(unsupported(plan.apply_data(&bytes, None, Some(256.0))));
        assert!(unsupported(plan.apply_data(&bytes, None, Some(7.5))));
        assert!(unsupported(plan.apply_data(&RasterData::I64(vec![1; 41 * 37]), None, None)));
        assert!(unsupported(plan.apply_data(&RasterData::U64(vec![1; 41 * 37]), None, None)));
        let int8 = plan.apply_data(&RasterData::I8(vec![-128; 41 * 37]), None, Some(-128.0));
        assert_eq!(unsupported(int8), KernelVersion::default() == KernelVersion::Gdal312);
    }

    #[allow(clippy::too_many_arguments)]
    fn reference_warp_method(
        method: Resampling,
        src_grid: Grid,
        src_srs: &SpatialRef,
        dst_grid: Grid,
        dst_srs: &SpatialRef,
        data: RasterData,
        src_nodata: Option<f64>,
        dst_nodata: Option<f64>,
        error_threshold: f64,
        kernel_version: KernelVersion,
        memory_limit: Option<f64>,
    ) -> RasterData {
        let ds = build_raster_data(src_grid, data, 1, src_nodata, src_srs).unwrap();
        let mut opts = WarpOptions {
            dst_srs: Some(dst_srs.clone()),
            dst_transform: Some(dst_grid.geo_transform),
            size: Some((dst_grid.width, dst_grid.height)),
            resampling: method,
            kernel_version,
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
    fn bilinear_and_cubic_plans_2277_to_3857_bit_identical_fast_and_wide() {
        // Test both near-1:1 (AllFast under Gdal313, mixed under Gdal312) and 2x downsampled (PerPixel wide).
        let src_srs = SpatialRef::from_epsg(2277).unwrap();
        let dst_srs = SpatialRef::from_epsg(3857).unwrap();
        let src_gt = [3_110_000.0, 10.0, 0.0, 10_070_000.0, 0.0, -10.0];
        let src_grid = Grid { width: 67, height: 53, geo_transform: src_gt };
        let (sug_gt, sug_w, sug_h) = suggested_grid(67, 53, src_gt, &src_srs, &dst_srs).unwrap();
        let fast_dst = Grid { width: sug_w, height: sug_h, geo_transform: sug_gt };
        let (_, _, expanded_dst, _) = texas_2277_to_3857_grids(67, 53, 41, 33);

        for (label, dst_grid) in [("fast_1to1", fast_dst), ("downsample_wide", expanded_dst)] {
            for kv in [KernelVersion::Gdal312, KernelVersion::Gdal313] {
                for et in [0.125, 0.0] {
                    let opts = ResampleWarpOptions { error_threshold: et, kernel_version: kv, ..Default::default() };
                    let b_plan = BilinearWarpPlan::with_options(src_grid, &src_srs, dst_grid, &dst_srs, &opts).unwrap();
                    let c_plan = CubicWarpPlan::with_options(src_grid, &src_srs, dst_grid, &dst_srs, &opts).unwrap();
                    assert_eq!(b_plan.src_shape(), (67, 53));
                    assert_eq!(c_plan.dst_shape(), (dst_grid.width, dst_grid.height));
                    if label == "fast_1to1" && kv == KernelVersion::Gdal313 {
                        assert!(!b_plan.uses_wide_footprint());
                        assert_eq!(b_plan.memory_bytes(), dst_grid.width * dst_grid.height * 16);
                    }
                    if label == "downsample_wide" {
                        assert!(b_plan.uses_wide_footprint());
                        assert!(c_plan.uses_wide_footprint());
                    }

                    let dst_len = dst_grid.width * dst_grid.height;
                    for (nd_label, src_nd, dst_nd) in
                        [("nan", Some(f32::NAN), Some(f32::NAN)), ("finite", Some(-9999.0f32), Some(-9999.0f32)), ("none", None, None)]
                    {
                        let src = make_f32_plane(67, 53, src_nd, 17);
                        let src_nd_f64 = src_nd.map(f64::from);
                        let dst_nd_f64 = dst_nd.map(f64::from);

                        let exp_b = reference_warp_method(
                            Resampling::Bilinear,
                            src_grid,
                            &src_srs,
                            dst_grid,
                            &dst_srs,
                            RasterData::F32(src.clone()),
                            src_nd_f64,
                            dst_nd_f64,
                            et,
                            kv,
                            None,
                        );
                        let mut got_b = vec![123.0f32; dst_len];
                        b_plan.apply_f32(&src, src_nd, dst_nd, &mut got_b).unwrap();
                        assert_f32_bits_identical(
                            &got_b,
                            exp_b.as_f32_slice().unwrap(),
                            &format!("bilinear f32 {label} {kv:?} et={et} {nd_label}"),
                        );
                        let mut got_bg = vec![-77.0f32; dst_len];
                        b_plan.apply(&src, src_nd, dst_nd, &mut got_bg).unwrap();
                        assert_f32_bits_identical(
                            &got_bg,
                            exp_b.as_f32_slice().unwrap(),
                            &format!("bilinear generic {label} {kv:?} et={et} {nd_label}"),
                        );

                        let exp_c = reference_warp_method(
                            Resampling::Cubic,
                            src_grid,
                            &src_srs,
                            dst_grid,
                            &dst_srs,
                            RasterData::F32(src.clone()),
                            src_nd_f64,
                            dst_nd_f64,
                            et,
                            kv,
                            None,
                        );
                        let mut got_c = vec![123.0f32; dst_len];
                        c_plan.apply_f32(&src, src_nd, dst_nd, &mut got_c).unwrap();
                        assert_f32_bits_identical(
                            &got_c,
                            exp_c.as_f32_slice().unwrap(),
                            &format!("cubic f32 {label} {kv:?} et={et} {nd_label}"),
                        );
                        let mut got_cg = vec![-77.0f32; dst_len];
                        c_plan.apply(&src, src_nd, dst_nd, &mut got_cg).unwrap();
                        assert_f32_bits_identical(
                            &got_cg,
                            exp_c.as_f32_slice().unwrap(),
                            &format!("cubic generic {label} {kv:?} et={et} {nd_label}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bilinear_and_cubic_multi_type_avoid_nodata_and_chunked_span_parity() {
        // 1) Wide row > 512 with tiny memory_limit forcing chunked warp.
        let (src_grid, src_srs, dst_grid, dst_srs) = texas_2277_to_3857_grids(193, 29, 577, 19);
        let b_plan = BilinearWarpPlan::new(src_grid, &src_srs, dst_grid, &dst_srs, 0.125).unwrap();
        let c_plan = CubicWarpPlan::new(src_grid, &src_srs, dst_grid, &dst_srs, 0.125).unwrap();
        let src = make_f32_plane(193, 29, Some(-9999.0), 42);
        let exp_b = reference_warp_method(
            Resampling::Bilinear,
            src_grid,
            &src_srs,
            dst_grid,
            &dst_srs,
            RasterData::F32(src.clone()),
            Some(-9999.0),
            Some(-9999.0),
            0.125,
            KernelVersion::default(),
            Some(8192.0),
        );
        let mut got_b = vec![0.0f32; 577 * 19];
        b_plan.apply_f32(&src, Some(-9999.0), Some(-9999.0), &mut got_b).unwrap();
        assert_f32_bits_identical(&got_b, exp_b.as_f32_slice().unwrap(), "bilinear wide chunked");

        let exp_c = reference_warp_method(
            Resampling::Cubic,
            src_grid,
            &src_srs,
            dst_grid,
            &dst_srs,
            RasterData::F32(src.clone()),
            Some(-9999.0),
            Some(-9999.0),
            0.125,
            KernelVersion::default(),
            Some(8192.0),
        );
        let mut got_c = vec![0.0f32; 577 * 19];
        c_plan.apply_f32(&src, Some(-9999.0), Some(-9999.0), &mut got_c).unwrap();
        assert_f32_bits_identical(&got_c, exp_c.as_f32_slice().unwrap(), "cubic wide chunked");

        // 2) Same-CRS affine upsampling + downsampling with AvoidNoData collisions across u8/i8/u16/i16/f32/f64.
        let srs = SpatialRef::from_epsg(3857).unwrap();
        let src_g = Grid { width: 32, height: 24, geo_transform: [0.0, 10.0, 0.0, 240.0, 0.0, -10.0] };
        let dst_down = Grid { width: 15, height: 11, geo_transform: [-5.0, 22.0, 0.0, 245.0, 0.0, -22.0] };
        let b_aff = BilinearWarpPlan::new(src_g, &srs, dst_down, &srs, 0.125).unwrap();
        let c_aff = CubicWarpPlan::new(src_g, &srs, dst_down, &srs, 0.125).unwrap();
        assert!(b_aff.uses_wide_footprint());

        // Constant 5.0 with dst_nodata = Some(5.0) forces AvoidNoData off_nodata nudge on every valid pixel!
        let src_f32_hit = vec![5.0f32; 32 * 24];
        let exp_hit = reference_warp_method(
            Resampling::Bilinear,
            src_g,
            &srs,
            dst_down,
            &srs,
            RasterData::F32(src_f32_hit.clone()),
            None,
            Some(5.0),
            0.125,
            KernelVersion::default(),
            None,
        );
        let mut got_hit = vec![0.0f32; 15 * 11];
        b_aff.apply_f32(&src_f32_hit, None, Some(5.0), &mut got_hit).unwrap();
        assert_f32_bits_identical(&got_hit, exp_hit.as_f32_slice().unwrap(), "bilinear AvoidNoData f32");

        let src_i8: Vec<i8> = (0..(32 * 24)).map(|i| if i % 5 == 0 { -128 } else { ((i % 200) as i16 - 100) as i8 }).collect();
        let exp_i8 = reference_warp_method(
            Resampling::Cubic,
            src_g,
            &srs,
            dst_down,
            &srs,
            RasterData::I8(src_i8.clone()),
            Some(-128.0),
            Some(-128.0),
            0.125,
            KernelVersion::default(),
            None,
        );
        let mut got_i8 = vec![0i8; 15 * 11];
        c_aff.apply(&src_i8, Some(-128i8), Some(-128i8), &mut got_i8).unwrap();
        assert_eq!(got_i8, exp_i8.as_i8_slice().unwrap(), "cubic i8 parity");

        let src_u16: Vec<u16> = (0..(32 * 24)).map(|i| if i % 9 == 0 { 0 } else { (i * 53 % 50_000) as u16 }).collect();
        let exp_u16 = reference_warp_method(
            Resampling::Bilinear,
            src_g,
            &srs,
            dst_down,
            &srs,
            RasterData::U16(src_u16.clone()),
            Some(0.0),
            Some(0.0),
            0.125,
            KernelVersion::default(),
            None,
        );
        let mut got_u16 = vec![1u16; 15 * 11];
        b_aff.apply(&src_u16, Some(0u16), Some(0u16), &mut got_u16).unwrap();
        assert_eq!(got_u16, exp_u16.as_u16_slice().unwrap(), "bilinear u16 AvoidNoData parity");

        // 3) Degenerate 1x1 / 1x17 / 17x1 grids.
        for (sw, sh, dw, dh) in [(1, 1, 5, 5), (1, 17, 7, 19), (17, 1, 19, 7)] {
            let sg = Grid { width: sw, height: sh, geo_transform: [100.0, 10.0, 0.0, 500.0, 0.0, -10.0] };
            let dg = Grid { width: dw, height: dh, geo_transform: [90.0, 7.0, 0.0, 510.0, 0.0, -7.0] };
            let bp = BilinearWarpPlan::new(sg, &srs, dg, &srs, 0.125).unwrap();
            let cp = CubicWarpPlan::new(sg, &srs, dg, &srs, 0.125).unwrap();
            let s = make_f32_plane(sw, sh, Some(-9999.0), 9);
            for (method, got_b_or_c) in [(Resampling::Bilinear, true), (Resampling::Cubic, false)] {
                let exp = reference_warp_method(
                    method,
                    sg,
                    &srs,
                    dg,
                    &srs,
                    RasterData::F32(s.clone()),
                    Some(-9999.0),
                    Some(-9999.0),
                    0.125,
                    KernelVersion::default(),
                    None,
                );
                let mut got = vec![0.0f32; dw * dh];
                if got_b_or_c {
                    bp.apply_f32(&s, Some(-9999.0), Some(-9999.0), &mut got).unwrap();
                } else {
                    cp.apply_f32(&s, Some(-9999.0), Some(-9999.0), &mut got).unwrap();
                }
                assert_f32_bits_identical(&got, exp.as_f32_slice().unwrap(), &format!("degenerate {method:?} {sw}x{sh}"));
            }
        }
    }

    #[test]
    fn bilinear_and_cubic_periodic_longitude_and_validation() {
        // Global EPSG:4326 -> EPSG:3857 spanning antimeridian exercises `periodic_x == true`.
        let src_srs = SpatialRef::from_epsg(4326).unwrap();
        let dst_srs = SpatialRef::from_epsg(3857).unwrap();
        let src_grid = Grid { width: 36, height: 18, geo_transform: [-180.0, 10.0, 0.0, 90.0, 0.0, -10.0] };
        let dst_grid = Grid { width: 40, height: 20, geo_transform: [-20_000_000.0, 1_000_000.0, 0.0, 10_000_000.0, 0.0, -1_000_000.0] };
        let opts = ResampleWarpOptions { kernel_version: KernelVersion::Gdal313, ..Default::default() };
        let b_plan = BilinearWarpPlan::with_options(src_grid, &src_srs, dst_grid, &dst_srs, &opts).unwrap();
        let c_plan = CubicWarpPlan::with_options(src_grid, &src_srs, dst_grid, &dst_srs, &opts).unwrap();
        let src = make_f32_plane(36, 18, Some(-9999.0), 33);

        for (method, is_bi) in [(Resampling::Bilinear, true), (Resampling::Cubic, false)] {
            let exp = reference_warp_method(
                method,
                src_grid,
                &src_srs,
                dst_grid,
                &dst_srs,
                RasterData::F32(src.clone()),
                Some(-9999.0),
                Some(-9999.0),
                0.125,
                KernelVersion::Gdal313,
                None,
            );
            let mut got = vec![0.0f32; 40 * 20];
            if is_bi {
                b_plan.apply_f32(&src, Some(-9999.0), Some(-9999.0), &mut got).unwrap();
            } else {
                c_plan.apply_f32(&src, Some(-9999.0), Some(-9999.0), &mut got).unwrap();
            }
            assert_f32_bits_identical(&got, exp.as_f32_slice().unwrap(), &format!("periodic {method:?}"));
        }

        // Slice length mismatch must error without mutating dst.
        let mut dst = vec![7.0f32; 40 * 20];
        assert!(matches!(b_plan.apply_f32(&src[..10], None, None, &mut dst), Err(Error::InvalidArgument(_))));
        assert_eq!(dst, vec![7.0f32; 40 * 20]);
        assert!(matches!(c_plan.apply_f32(&src, None, None, &mut dst[..10]), Err(Error::InvalidArgument(_))));
        assert_eq!(dst, vec![7.0f32; 40 * 20]);
    }

    #[test]
    fn bilinear_and_cubic_reject_non_grid_invariant() {
        // Cropped destination extent under GDAL 3.12 (and GDAL 3.13) with grid_invariant: false
        // must be rejected explicitly rather than computing wrong whole-source scales.
        let src_srs = SpatialRef::from_epsg(2277).unwrap();
        let dst_srs = SpatialRef::from_epsg(3857).unwrap();
        let src_gt = [3_110_000.0, 10.0, 0.0, 10_070_000.0, 0.0, -10.0];
        let src_grid = Grid { width: 128, height: 128, geo_transform: src_gt };
        let (sug_gt, sug_w, sug_h) = suggested_grid(128, 128, src_gt, &src_srs, &dst_srs).unwrap();
        // Crop to the inner quarter of the suggested destination grid.
        let cropped_dst = Grid {
            width: (sug_w / 2).max(1),
            height: (sug_h / 2).max(1),
            geo_transform: [
                sug_gt[0] + sug_gt[1] * (sug_w as f64 * 0.25),
                sug_gt[1],
                0.0,
                sug_gt[3] + sug_gt[5] * (sug_h as f64 * 0.25),
                0.0,
                sug_gt[5],
            ],
        };

        for kv in [KernelVersion::Gdal312, KernelVersion::Gdal313] {
            let opts = ResampleWarpOptions { grid_invariant: false, kernel_version: kv, ..Default::default() };
            let b_err = BilinearWarpPlan::with_options(src_grid, &src_srs, cropped_dst, &dst_srs, &opts).unwrap_err();
            assert!(
                matches!(&b_err, Error::InvalidArgument(msg) if msg.contains("grid_invariant")),
                "expected InvalidArgument mentioning grid_invariant for bilinear {kv:?}, got {b_err:?}"
            );
            let c_err = CubicWarpPlan::with_options(src_grid, &src_srs, cropped_dst, &dst_srs, &opts).unwrap_err();
            assert!(
                matches!(&c_err, Error::InvalidArgument(msg) if msg.contains("grid_invariant")),
                "expected InvalidArgument mentioning grid_invariant for cubic {kv:?}, got {c_err:?}"
            );
        }
    }

    #[test]
    fn bilinear_and_cubic_reject_huge_destination_allocation() {
        // Choose dimensions whose pixel count fits in `usize` (2^61 on 64-bit, 2^29 on 32-bit)
        // while `dst_len * size_of::<(f64, f64)>()` exceeds `isize::MAX`, verifying fallible
        // `try_reserve_exact` returns `Err(Error::ResourceLimit(_))` instead of panicking.
        let srs = SpatialRef::from_epsg(3857).unwrap();
        let src_grid = Grid { width: 4, height: 4, geo_transform: [0.0, 1.0, 0.0, 4.0, 0.0, -1.0] };
        let huge_w = 1usize << (usize::BITS / 2 - 2);
        let huge_h = 1usize << (usize::BITS / 2 - 1);
        let huge_dst = Grid { width: huge_w, height: huge_h, geo_transform: [0.0, 1.0, 0.0, 4.0, 0.0, -1.0] };

        let b_err = BilinearWarpPlan::new(src_grid, &srs, huge_dst, &srs, 0.125).unwrap_err();
        assert!(matches!(b_err, Error::ResourceLimit(_)), "expected ResourceLimit for bilinear huge dst, got {b_err:?}");
        let c_err = CubicWarpPlan::new(src_grid, &srs, huge_dst, &srs, 0.125).unwrap_err();
        assert!(matches!(c_err, Error::ResourceLimit(_)), "expected ResourceLimit for cubic huge dst, got {c_err:?}");
    }
}
