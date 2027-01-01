// SPDX-FileCopyrightText: Copyright (c) 2006, 2009 Matthew Perry
// SPDX-FileCopyrightText: Copyright (c) 2009-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2018 Jorge Aparicio
// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT AND SunPro
//
// Derived from (translated to Rust and modified):
//   GDAL v3.12.2 and v3.13.3:
//     apps/gdaldem_lib.cpp
//   fdlibm, as FreeBSD's msun and the Rust `libm` crate v0.2.16 have it (`fdlibm_atan_nonneg`,
//   `atan2_approx`):
//     src/s_atan.c (libm: src/math/atan.rs)
//     src/e_atan2.c (libm: src/math/atan2.rs)

//! Terrain analysis: an equivalent of `gdaldem`.
//!
//! Hillshade (with combined, multidirectional and Igor shading), slope, aspect, color relief,
//! the Terrain Ruggedness Index (Riley and Wilson), the Topographic Position Index and
//! roughness, computed as GDAL 3.12 computes them so that results can be compared pixel for
//! pixel:
//!
//! - every algorithm moves a 3×3 window over the band, reading Byte, Int16 and UInt16 bands as
//!   32-bit integers and the other types as `Float32`, with the arithmetic done in the same types
//!   and in the same order as GDAL;
//! - nodata is handled as GDAL handles it: a window whose centre is nodata gives nodata, and a
//!   window with a nodata neighbour gives nodata, or with `compute_edges` uses the centre value in
//!   place of the neighbour;
//! - the outermost rows and columns are nodata, or with `compute_edges` are computed from windows
//!   extended by linear extrapolation;
//! - the horizontal scale of geographic rasters is derived from the ellipsoid and the centre
//!   latitude unless given, as `gdaldem` does since GDAL 3.11 (or, as an option of terrio's own,
//!   [`DemOptions::geodesic_scale`], per row from the ellipsoid's radii of curvature);
//! - on x86-64, the default hillshade uses the same approximate reciprocal square root as GDAL's
//!   SSE code path on the rows where it uses it.

use super::Grid;
use super::window::avx2_rows;
use crate::raster::DataType;
use crate::raster::RasterData;
use crate::{Error, RasterDataset, Result};
use std::f64::consts::PI;

const D2R: f64 = PI / 180.0;
const R2D: f64 = 180.0 / PI;

/// How the gradient of a 3×3 window is computed (`-alg`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GradientAlg {
    /// Horn's formula (the default), better on rough terrain.
    #[default]
    Horn,
    /// Zevenbergen and Thorne's formula, better on smooth terrain.
    ZevenbergenThorne,
}

impl GradientAlg {
    /// Parses `Horn` or `ZevenbergenThorne` (case-insensitive).
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "horn" => Ok(Self::Horn),
            "zevenbergenthorne" => Ok(Self::ZevenbergenThorne),
            _ => Err(Error::InvalidArgument(format!("invalid gradient algorithm '{s}' (Horn, ZevenbergenThorne)"))),
        }
    }
}

/// The Terrain Ruggedness Index formula (`-alg` of `gdaldem TRI`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TriAlg {
    /// Riley et al. (1999): the square root of the sum of squared differences (the default).
    #[default]
    Riley,
    /// Wilson et al. (2007): the mean absolute difference, for bathymetry.
    Wilson,
}

impl TriAlg {
    /// Parses `Riley` or `Wilson` (case-insensitive).
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "riley" => Ok(Self::Riley),
            "wilson" => Ok(Self::Wilson),
            _ => Err(Error::InvalidArgument(format!("invalid TRI algorithm '{s}' (Riley, Wilson)"))),
        }
    }
}

/// The hillshade variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Shading {
    /// Lighting from one direction (`-az`, `-alt`).
    #[default]
    Standard,
    /// Hillshade combined with slope (`-combined`).
    Combined,
    /// Lighting from 225°, 270°, 315° and 360° combined (`-multidirectional`).
    MultiDirectional,
    /// Igor's shading, which darkens only the slopes facing away from the light (`-igor`).
    Igor,
}

impl Shading {
    /// Parses `Standard`, `Combined`, `MultiDirectional` or `Igor` (case-insensitive).
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "standard" => Ok(Self::Standard),
            "combined" => Ok(Self::Combined),
            "multidirectional" => Ok(Self::MultiDirectional),
            "igor" => Ok(Self::Igor),
            _ => Err(Error::InvalidArgument(format!("invalid hillshade shading '{s}' (Standard, Combined, MultiDirectional, Igor)"))),
        }
    }
}

/// How colors are chosen for values between the entries of a color file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorSelection {
    /// Linear interpolation between the surrounding entries (the default).
    #[default]
    Interpolate,
    /// The color of the nearest entry (`-nearest_color_entry`).
    Nearest,
    /// Only exact entries; other values get transparent black (`-exact_color_entry`).
    Exact,
}

/// Options for the DEM operations, named after `gdaldem`'s. Each operation uses the ones that
/// apply to it.
#[derive(Debug, Clone)]
pub struct DemOptions {
    /// GDAL arithmetic version; 3.12 by default (not `TERRIO_GDAL_COMPAT`: the 3.13 profile covers
    /// slope and standard hillshade only).
    /// Standard hillshade in 3.13 follows CPU-dependent SIMD rounding; it is not bit-portable.
    pub kernel_version: super::warp::KernelVersion,
    /// The band to process, from 1 (`-b`).
    pub band: usize,
    /// Vertical exaggeration, for hillshade (`-z`).
    pub z: f64,
    /// Ratio of vertical to horizontal units, for both axes (`-s`; `111120` for a geographic
    /// raster in metres). By default derived from the CRS.
    pub scale: Option<f64>,
    /// The ratio for the horizontal axis (`-xscale`); needs `yscale`.
    pub xscale: Option<f64>,
    /// The ratio for the vertical axis (`-yscale`); needs `xscale`.
    pub yscale: Option<f64>,
    /// Azimuth of the light, in degrees clockwise from north (`-az`).
    pub azimuth: f64,
    /// Altitude of the light, in degrees above the horizon (`-alt`).
    pub altitude: f64,
    /// The hillshade variant.
    pub shading: Shading,
    /// The gradient formula for hillshade, slope and aspect (`-alg`).
    pub gradient: GradientAlg,
    /// Slope as a percentage rather than in degrees (`-p`).
    pub slope_percent: bool,
    /// Aspect as a trigonometric angle (counterclockwise from east) rather than an azimuth
    /// (`-trigonometric`).
    pub trigonometric: bool,
    /// Aspect of 0 rather than nodata for flat areas (`-zero_for_flat`).
    pub zero_for_flat: bool,
    /// The TRI formula (`-alg` of TRI).
    pub tri: TriAlg,
    /// Compute values at the raster edges and next to nodata too (`-compute_edges`).
    pub compute_edges: bool,
    /// Color selection for color relief.
    pub color_selection: ColorSelection,
    /// Add an alpha band to the color relief (`-alpha`).
    pub alpha: bool,
    /// For the operations written to a path a strip of rows at a time ([`dem_to_path`],
    /// [`color_relief_to_path`]): about how much memory, in MiB, the strips in flight may take
    /// (read ahead, computed, being written), which sets their height (like `gdalwarp -wm`). By
    /// default, strips of about 64 MiB of input values, as `dem_to_path` always used (about
    /// 300 to 550 MiB in flight for a Float32 DEM). The values do not depend on it. Below one row
    /// of the input's blocks, each strip decodes the blocks it touches again: slower, same values.
    pub max_memory_mib: Option<f64>,
    /// Per-row ellipsoidal horizontal scales for a geographic DEM (`--geodesic-scale`), for
    /// hillshade, slope and aspect: not a `gdaldem` option, and off by default.
    ///
    /// `gdaldem` (since GDAL 3.11), and terrio by default, convert degrees to metres with one scale
    /// for the whole raster, `a·cos(φc)` metres per radian east and `a` north at the centre
    /// latitude `φc`. Rows away from the centre are then skewed: over 35°N–45°N, the east-west
    /// gradient by `N(φ)·cos φ / (a·cos φc)` (+7.0 % at 35°N to −7.4 % at 45°N) and the
    /// north-south one by `M(φ) / a` (−0.34 % to −0.17 %). With this option each row `r` takes the
    /// scales at the latitude `φ` of its
    /// pixel centres: east-west `N(φ)·cos φ`, north-south `M(φ)`, per radian, with
    /// `N(φ) = a / √(1 − e² sin² φ)` and `M(φ) = a (1 − e²) / (1 − e² sin² φ)^{3/2}` from the
    /// CRS's ellipsoid `(a, f)` (WGS 84, with a warning, when the CRS does not give one). Aspect,
    /// which `gdaldem` takes from the raw differences of elevation regardless of pixel size, then
    /// also takes the gradient in metres, as does the aspect term of Igor's hillshade. Latitudes are
    /// geodetic: a planetocentric CRS on an ellipsoid is refused.
    ///
    /// Refused with `scale`, `xscale` or `yscale`; for TRI, TPI, roughness and color relief
    /// (which do not depend on the pixel size); for a CRS that is not geographic (projected, geocentric,
    /// rotated-pole or unknown; a compound CRS of a geographic and a vertical CRS is accepted);
    /// for a geotransform with a non-finite or zero term; and when a row's centre latitude is
    /// not strictly between −90° and 90° (or the raster extends beyond the poles).
    pub geodesic_scale: bool,
}

impl Default for DemOptions {
    fn default() -> Self {
        Self {
            kernel_version: super::warp::KernelVersion::Gdal312,
            band: 1,
            z: 1.0,
            scale: None,
            xscale: None,
            yscale: None,
            azimuth: 315.0,
            altitude: 45.0,
            shading: Shading::Standard,
            gradient: GradientAlg::Horn,
            slope_percent: false,
            trigonometric: false,
            zero_for_flat: false,
            tri: TriAlg::Riley,
            compute_edges: false,
            color_selection: ColorSelection::Interpolate,
            alpha: false,
            max_memory_mib: None,
            geodesic_scale: false,
        }
    }
}

/// Refuses the options set for a terrain product that does not use them: `product` is `None` for
/// color relief, and `set` tells for each option whether the caller set it (`kernel_version`: to
/// other than 3.12). Options go by the names the bindings give them, in snake or camel case; the
/// error shows the name as given.
///
/// ```
/// use terrio::ops::dem::{DemProduct, check_options_apply};
///
/// assert!(check_options_apply(Some(DemProduct::Slope), &[("percent", true), ("azimuth", false)]).is_ok());
/// assert!(check_options_apply(Some(DemProduct::Slope), &[("slope_percent", true)]).is_ok());
/// assert!(check_options_apply(Some(DemProduct::Aspect), &[("percent", true)]).is_err());
/// ```
pub fn check_options_apply(product: Option<DemProduct>, set: &[(&str, bool)]) -> Result<()> {
    use DemProduct::{Aspect, Hillshade, Slope};
    for (name, _) in set.iter().filter(|(_, set)| *set) {
        let (applies, to) = match name.replace('_', "").to_ascii_lowercase().as_str() {
            "z" | "azimuth" | "altitude" | "combined" | "multidirectional" | "igor" => (product == Some(Hillshade), "hillshade only"),
            "scale" | "xscale" | "yscale" => (matches!(product, Some(Hillshade | Slope)), "hillshade and slope only"),
            "percent" | "slopepercent" => (product == Some(Slope), "slope only"),
            "trigonometric" | "zeroforflat" => (product == Some(Aspect), "aspect only"),
            "alpha" | "exactcolorentry" | "nearestcolorentry" => (product.is_none(), "color-relief only"),
            // A terrain product without 3.13 arithmetic yet is refused as unsupported when computed.
            "computeedges" | "kernelversion" => (product.is_some(), "the terrain products, not to color-relief"),
            _ => return Err(Error::InvalidArgument(format!("unknown terrain option '{name}'"))),
        };
        if !applies {
            return Err(Error::InvalidArgument(format!("{name} applies to {to}")));
        }
    }
    Ok(())
}

impl DemOptions {
    fn validate(&self) -> Result<()> {
        let bad = |what: &str| Err(Error::InvalidArgument(format!("invalid value for {what}")));
        if self.z.is_nan() || self.z <= 0.0 {
            return bad("z");
        }
        if self.scale.is_some_and(|s| s.is_nan() || s <= 0.0) {
            return bad("scale");
        }
        if self.xscale.is_some_and(|s| s.is_nan() || s <= 0.0) {
            return bad("xscale");
        }
        if self.yscale.is_some_and(|s| s.is_nan() || s <= 0.0) {
            return bad("yscale");
        }
        if self.altitude.is_nan() || self.altitude <= 0.0 {
            return bad("altitude");
        }
        if self.scale.is_some() && (self.xscale.is_some() || self.yscale.is_some()) {
            return Err(Error::InvalidArgument("scale and xscale/yscale exclude each other".into()));
        }
        if self.xscale.is_some() != self.yscale.is_some() {
            return Err(Error::InvalidArgument("xscale and yscale go together".into()));
        }
        if self.max_memory_mib.is_some_and(|m| m.is_nan() || m <= 0.0) {
            return bad("max_memory_mib");
        }
        if self.geodesic_scale && (self.scale.is_some() || self.xscale.is_some()) {
            return Err(Error::InvalidArgument("geodesic_scale and scale/xscale/yscale exclude each other".into()));
        }
        Ok(())
    }
}

/// A source pixel type of the 3×3 algorithms: `i32` for Byte, Int16 and UInt16 bands, `f32` for
/// the others, as GDAL reads them.
trait Px: Copy + PartialOrd + Send + Sync {
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn abs(self) -> Self;
    fn f64(self) -> f64;
    fn f32(self) -> f32;
    /// `ComputeVal()`'s nodata test.
    fn is_nodata(self, nd: Self, nd_is_nan: bool) -> bool;
    /// The test that flags a line as holding nodata.
    fn line_nodata(self, nd: Self) -> bool;
    /// `INTERPOL()`: `2a - b`, kept off the nodata value.
    fn interpol(a: Self, b: Self, has_nd: bool, nd: Self) -> Self;
}

/// GDAL's `ARE_REAL_EQUAL()` for floats.
#[inline]
fn are_real_equal(a: f32, b: f32) -> bool {
    a == b || (a - b).abs() < f32::EPSILON * (a + b).abs() * 2.0
}

impl Px for i32 {
    #[inline]
    fn add(self, o: Self) -> Self {
        self.wrapping_add(o)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        self.wrapping_sub(o)
    }
    #[inline]
    fn abs(self) -> Self {
        self.wrapping_abs()
    }
    #[inline]
    fn f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn is_nodata(self, nd: Self, _: bool) -> bool {
        self == nd
    }
    #[inline]
    fn line_nodata(self, nd: Self) -> bool {
        self == nd
    }
    #[inline]
    fn interpol(a: Self, b: Self, has_nd: bool, nd: Self) -> Self {
        if has_nd && (a == nd || b == nd) {
            return nd;
        }
        let v = (2 * a as i64 - b as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        if has_nd && v == nd {
            return if v == i32::MAX { i32::MAX - 1 } else { v + 1 };
        }
        v
    }
}

impl Px for f32 {
    #[inline]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline]
    fn abs(self) -> Self {
        f32::abs(self)
    }
    #[inline]
    fn f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn f32(self) -> f32 {
        self
    }
    #[inline]
    fn is_nodata(self, nd: Self, nd_is_nan: bool) -> bool {
        if nd_is_nan { self.is_nan() } else { are_real_equal(self, nd) }
    }
    #[inline]
    fn line_nodata(self, nd: Self) -> bool {
        self == nd || self.is_nan()
    }
    #[inline]
    fn interpol(a: Self, b: Self, has_nd: bool, nd: Self) -> Self {
        if has_nd && (are_real_equal(a, nd) || are_real_equal(b, nd)) {
            return nd;
        }
        let v = 2.0 * a - b;
        if has_nd && are_real_equal(v, nd) {
            return nd * (1.0 + 3.0 * f32::EPSILON);
        }
        v
    }
}

/// `((w[a] + w[b]) + w[b]) + w[c]`, GDAL's weighted sum of three window cells.
#[inline]
fn sum121<T: Px>(w: &[T; 9], a: usize, b: usize, c: usize) -> T {
    w[a].add(w[b]).add(w[b]).add(w[c])
}

/// Horn's gradient numerators, as `((w0 + w3 + w3 + w6) - (w2 + w5 + w5 + w8))` and
/// `((w6 + w7 + w7 + w8) - (w0 + w1 + w1 + w2))`.
#[inline]
fn horn<T: Px>(w: &[T; 9]) -> (T, T) {
    (sum121(w, 0, 3, 6).sub(sum121(w, 2, 5, 8)), sum121(w, 6, 7, 8).sub(sum121(w, 0, 1, 2)))
}

/// The gradient `(x, y)` of a window scaled by the inverse resolutions.
#[inline]
fn gradient<T: Px>(w: &[T; 9], alg: GradientAlg, inv_ew: f64, inv_ns: f64) -> (f64, f64) {
    match alg {
        GradientAlg::Horn => {
            let (x, y) = horn(w);
            (x.f64() * inv_ew, y.f64() * inv_ns)
        }
        GradientAlg::ZevenbergenThorne => (w[3].sub(w[5]).f64() * inv_ew, w[7].sub(w[1]).f64() * inv_ns),
    }
}

/// The parameters of the standard, combined and Igor hillshades (`GDALHillshadeAlgData`).
#[derive(Debug, Clone, Copy)]
struct HillshadeParams {
    alg: GradientAlg,
    inv_ns: f64,
    inv_ew: f64,
    sin_alt: f64,
    az: f64,
    z_factor: f64,
    cos_az_mul_cos_alt_mul_z: f64,
    sin_az_mul_cos_alt_mul_z: f64,
    square_z: f64,
    sin_alt_mul_254: f64,
    cos_az_mul_cos_alt_mul_z_mul_254: f64,
    sin_az_mul_cos_alt_mul_z_mul_254: f64,
    square_z_mul_square_inv_res: f64,
    cos_az_mul_cos_alt_mul_z_mul_254_mul_inv_res: f64,
    sin_az_mul_cos_alt_mul_z_mul_254_mul_inv_res: f64,
    /// Igor's aspect from the gradient in metres ([`DemOptions::geodesic_scale`]) rather than
    /// from the raw differences, as `gdaldem` takes it.
    metric_aspect: bool,
}

impl HillshadeParams {
    fn new(gt: &[f64; 6], o: &DemOptions, xscale: f64, yscale: f64) -> Self {
        let inv_ns = 1.0 / (gt[5] * yscale);
        let inv_ew = 1.0 / (gt[1] * xscale);
        let sin_alt = (o.altitude * D2R).sin();
        let az = o.azimuth * D2R;
        let z_factor = o.z / if o.gradient == GradientAlg::ZevenbergenThorne { 2.0 } else { 8.0 };
        let cos_alt_mul_z = (o.altitude * D2R).cos() * z_factor;
        let cos_az_mul_cos_alt_mul_z = az.cos() * cos_alt_mul_z;
        let sin_az_mul_cos_alt_mul_z = az.sin() * cos_alt_mul_z;
        let square_z = z_factor * z_factor;
        let sin_alt_mul_254 = 254.0 * sin_alt;
        let cos_az_mul_cos_alt_mul_z_mul_254 = 254.0 * cos_az_mul_cos_alt_mul_z;
        let sin_az_mul_cos_alt_mul_z_mul_254 = 254.0 * sin_az_mul_cos_alt_mul_z;
        let same_res = gt[1] == -gt[5] && xscale == yscale;
        Self {
            alg: o.gradient,
            inv_ns,
            inv_ew,
            sin_alt,
            az,
            z_factor,
            cos_az_mul_cos_alt_mul_z,
            sin_az_mul_cos_alt_mul_z,
            square_z,
            sin_alt_mul_254,
            cos_az_mul_cos_alt_mul_z_mul_254,
            sin_az_mul_cos_alt_mul_z_mul_254,
            square_z_mul_square_inv_res: if same_res { square_z * inv_ew * inv_ew } else { 0.0 },
            cos_az_mul_cos_alt_mul_z_mul_254_mul_inv_res: if same_res { cos_az_mul_cos_alt_mul_z_mul_254 * -inv_ew } else { 0.0 },
            sin_az_mul_cos_alt_mul_z_mul_254_mul_inv_res: if same_res { sin_az_mul_cos_alt_mul_z_mul_254 * inv_ew } else { 0.0 },
            metric_aspect: o.geodesic_scale,
        }
    }

    fn standard<T: Px>(&self, w: &[T; 9]) -> f32 {
        let (x, y) = gradient(w, self.alg, self.inv_ew, self.inv_ns);
        let xx_plus_yy = x * x + y * y;
        let cang = (self.sin_alt_mul_254 - (y * self.cos_az_mul_cos_alt_mul_z_mul_254 - x * self.sin_az_mul_cos_alt_mul_z_mul_254))
            / (1.0 + self.square_z * xx_plus_yy).sqrt();
        (if cang <= 0.0 { 1.0 } else { 1.0 + cang }) as f32
    }

    /// The x and y numerators of the same-resolution hillshade, accumulated as GDAL does.
    #[inline]
    fn same_res_acc<T: Px>(w: &[T; 9]) -> (f64, f64) {
        let mut acc_x = w[0].sub(w[8]);
        let six_minus_two = w[6].sub(w[2]);
        let mut acc_y = acc_x;
        let three_minus_five = w[3].sub(w[5]);
        let one_minus_seven = w[1].sub(w[7]);
        acc_x = acc_x.add(three_minus_five);
        acc_y = acc_y.add(one_minus_seven);
        acc_x = acc_x.add(three_minus_five);
        acc_y = acc_y.add(one_minus_seven);
        acc_x = acc_x.add(six_minus_two);
        acc_y = acc_y.sub(six_minus_two);
        (acc_x.f64(), acc_y.f64())
    }

    fn same_res<T: Px>(&self, w: &[T; 9]) -> f32 {
        let (x, y) = Self::same_res_acc(w);
        let xx_plus_yy = x * x + y * y;
        let cang = (self.sin_alt_mul_254
            + (x * self.sin_az_mul_cos_alt_mul_z_mul_254_mul_inv_res + y * self.cos_az_mul_cos_alt_mul_z_mul_254_mul_inv_res))
            / (1.0 + self.square_z_mul_square_inv_res * xx_plus_yy).sqrt();
        (if cang <= 0.0 { 1.0 } else { 1.0 + cang }) as f32
    }

    fn combined<T: Px>(&self, w: &[T; 9]) -> f32 {
        let cang = self.combined_cang(w, f64::acos, f64::atan);
        if cang <= 0.0 { 1.0 } else { (1.0 + 254.0 * cang) as f32 }
    }

    /// [`Self::combined`] with arccosines and arctangents the compiler vectorizes, and whether the
    /// window must be recomputed: `cang` is within about `1e-15` of libm's, so the value can only
    /// differ near an `f32` midpoint (on either side of `cang <= 0` within that both give `1.0`).
    #[inline(always)]
    fn combined_fast<T: Px>(&self, w: &[T; 9]) -> (f32, bool) {
        let acos = |q: f64| 2.0 * fdlibm_atan_nonneg(((1.0 - q) / (1.0 + q)).sqrt());
        let cang = self.combined_cang(w, acos, fdlibm_atan_nonneg);
        let (v, redo) = f32_within(1.0 + 254.0 * cang);
        (if cang <= 0.0 { 1.0 } else { v }, redo)
    }

    #[inline(always)]
    fn combined_cang<T: Px>(&self, w: &[T; 9], acos: impl Fn(f64) -> f64, atan: impl Fn(f64) -> f64) -> f64 {
        const INV_SQUARE_OF_HALF_PI: f64 = 1.0 / ((PI * PI) / 4.0);
        let (x, y) = gradient(w, self.alg, self.inv_ew, self.inv_ns);
        let xx_plus_yy = x * x + y * y;
        let slope = xx_plus_yy * self.square_z;
        let cang = acos((self.sin_alt - (y * self.cos_az_mul_cos_alt_mul_z - x * self.sin_az_mul_cos_alt_mul_z)) / (1.0 + slope).sqrt());
        1.0 - cang * atan(slope.sqrt()) * INV_SQUARE_OF_HALF_PI
    }

    fn igor<T: Px>(&self, w: &[T; 9]) -> f32 {
        (255.0 * self.igor_shadowness(w, f64::atan, f64::atan2)) as f32
    }

    /// [`Self::igor`] with arctangents the compiler vectorizes, and whether the window must be
    /// recomputed. The shadowness is continuous in the angles (the aspect difference is a distance
    /// on the circle), so it is within about `1e-14` of libm's and the value can only differ near
    /// an `f32` midpoint.
    #[inline(always)]
    fn igor_fast<T: Px>(&self, w: &[T; 9]) -> (f32, bool) {
        f32_within(255.0 * self.igor_shadowness(w, fdlibm_atan_nonneg, atan2_approx))
    }

    /// `z_factor > 0`, so `atan` gets `x >= 0` (or NaN).
    #[inline(always)]
    fn igor_shadowness<T: Px>(&self, w: &[T; 9], atan: impl Fn(f64) -> f64, atan2: impl Fn(f64, f64) -> f64) -> f64 {
        let (gx, gy) = gradient(w, self.alg, self.inv_ew, self.inv_ns);
        let slope_degrees = atan((gx * gx + gy * gy).sqrt() * self.z_factor) * R2D;
        let (dx, dy) = aspect_gradient(w, self.alg);
        // In metres, oriented by the geotransform's signs as [`aspect_scaled`] is.
        let (dx, dy) = if self.metric_aspect { (dx * self.inv_ew, -dy * self.inv_ns) } else { (dx, dy) };
        let aspect = atan2(dy, -dx);
        let slope_strength = slope_degrees / 90.0;
        // GDAL's DifferenceBetweenAngles(); `aspect % (PI * 2.0)` is `aspect`, which is in `-PI..=PI`.
        let a1 = if aspect < 0.0 { PI * 2.0 + aspect } else { aspect };
        let mut aspect_diff = (a1 - normalize_angle(PI * 3.0 / 2.0 - self.az, PI * 2.0)).abs();
        if aspect_diff > PI {
            aspect_diff = PI * 2.0 - aspect_diff;
        }
        let aspect_strength = 1.0 - aspect_diff / PI;
        1.0 - slope_strength * aspect_strength
    }
}

avx2_rows! {
    /// Columns `1..width - 1` of a row (see [`Kernel::row`]): [`HillshadeParams::same_res`] on
    /// rows checked for nodata; on the others, on x86-64, as GDAL's SSE code path, four pixels at a
    /// time with an approximate reciprocal square root refined by one Newton-Raphson step, the last
    /// columns with [`HillshadeParams::same_res`] (elsewhere every column, as GDAL without SSE).
    fn same_res_row[T: Px](hs: &HillshadeParams, l1: &[T], l2: &[T], l3: &[T], o: &mut [f32], check: bool) {
        let w = o.len();
        let mut j = 1;
        if check {
            while j + LANES < w {
                let (a, b, c) = window_rows::<T, LANES>(l1, l2, l3, j);
                for (k, o) in o[j..j + LANES].iter_mut().enumerate() {
                    *o = hs.same_res(&[a[k], a[k + 1], a[k + 2], b[k], b[k + 1], b[k + 2], c[k], c[k + 1], c[k + 2]]);
                }
                j += LANES;
            }
        } else {
            #[cfg(target_arch = "x86_64")]
            while j + 4 < w {
                let (a, b, c) = window_rows::<T, 4>(l1, l2, l3, j);
                let (mut num, mut denom) = ([0.0f64; 4], [0.0f64; 4]);
                for k in 0..4 {
                    let win = [a[k], a[k + 1], a[k + 2], b[k], b[k + 1], b[k + 2], c[k], c[k + 1], c[k + 2]];
                    let (x, y) = HillshadeParams::same_res_acc(&win);
                    num[k] = hs.sin_alt_mul_254
                        + hs.sin_az_mul_cos_alt_mul_z_mul_254_mul_inv_res * x
                        + hs.cos_az_mul_cos_alt_mul_z_mul_254_mul_inv_res * y;
                    denom[k] = 1.0 + hs.square_z_mul_square_inv_res * (x * x + y * y);
                }
                let r = approx_inv_sqrt4(denom);
                for k in 0..4 {
                    let res = (num[k] * r[k]) as f32 + 1.0;
                    o[j + k] = if 1.0 > res { 1.0 } else { res };
                }
                j += 4;
            }
        }
        while j + 1 < w {
            o[j] = hs.same_res(&[l1[j - 1], l1[j], l1[j + 1], l2[j - 1], l2[j], l2[j + 1], l3[j - 1], l3[j], l3[j + 1]]);
            j += 1;
        }
    }
}

/// GDAL's `ApproxADivByInvSqrtB()` reciprocal square root of four values: `_mm_rsqrt_ps` on
/// the values rounded to single precision, then one Newton-Raphson step in double precision.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn approx_inv_sqrt4(b: [f64; 4]) -> [f64; 4] {
    use std::arch::x86_64::{_mm_loadu_ps, _mm_rsqrt_ps, _mm_storeu_ps};
    let mut r = b.map(|v| v as f32);
    // SAFETY: SSE is part of the x86-64 baseline; the loads and stores are of the 4 floats of `r`.
    unsafe { _mm_storeu_ps(r.as_mut_ptr(), _mm_rsqrt_ps(_mm_loadu_ps(r.as_ptr()))) };
    std::array::from_fn(|k| {
        let r = r[k] as f64;
        r * (1.5 - (b[k] * 0.5) * (r * r))
    })
}

/// The three rows of the windows of `N` pixels from column `j`: columns `j - 1..j + N + 1`.
#[inline(always)]
fn window_rows<'a, T: Px, const N: usize>(l1: &'a [T], l2: &'a [T], l3: &'a [T], j: usize) -> (&'a [T], &'a [T], &'a [T]) {
    let r = j - 1..j + N + 1;
    (&l1[r.clone()], &l2[r.clone()], &l3[r])
}

fn normalize_angle(angle: f64, normalizer: f64) -> f64 {
    let a = angle % normalizer;
    if a < 0.0 { normalizer + a } else { a }
}

/// The parameters of the multidirectional hillshade.
#[derive(Debug, Clone, Copy)]
struct MultiDirectionalParams {
    alg: GradientAlg,
    inv_ns: f64,
    inv_ew: f64,
    square_z: f64,
    sin_alt_mul_127: f64,
    sin_alt_mul_254: f64,
    cos_alt_mul_z_mul_127: f64,
    cos225_az_mul_cos_alt_mul_z_mul_127: f64,
}

impl MultiDirectionalParams {
    fn new(gt: &[f64; 6], o: &DemOptions, xscale: f64, yscale: f64) -> Self {
        let z_factor = o.z / if o.gradient == GradientAlg::ZevenbergenThorne { 2.0 } else { 8.0 };
        let cos_alt_mul_z = (o.altitude * D2R).cos() * z_factor;
        Self {
            alg: o.gradient,
            inv_ns: 1.0 / (gt[5] * yscale),
            inv_ew: 1.0 / (gt[1] * xscale),
            square_z: z_factor * z_factor,
            sin_alt_mul_127: 127.0 * (o.altitude * D2R).sin(),
            sin_alt_mul_254: 254.0 * (o.altitude * D2R).sin(),
            cos_alt_mul_z_mul_127: 127.0 * cos_alt_mul_z,
            cos225_az_mul_cos_alt_mul_z_mul_127: 127.0 * (225.0 * D2R).cos() * cos_alt_mul_z,
        }
    }

    fn shade<T: Px>(&self, w: &[T; 9]) -> f32 {
        let (x, y) = gradient(w, self.alg, self.inv_ew, self.inv_ns);
        let xx = x * x;
        let yy = y * y;
        let xx_plus_yy = xx + yy;
        if xx_plus_yy == 0.0 {
            return (1.0 + self.sin_alt_mul_254) as f32;
        }
        let clamp0 = |v: f64| if v <= 0.0 { 0.0 } else { v };
        let val225 = clamp0(self.sin_alt_mul_127 + (x - y) * self.cos225_az_mul_cos_alt_mul_z_mul_127);
        let val270 = clamp0(self.sin_alt_mul_127 - x * self.cos_alt_mul_z_mul_127);
        let val315 = clamp0(self.sin_alt_mul_127 + (x + y) * self.cos225_az_mul_cos_alt_mul_z_mul_127);
        let val360 = clamp0(self.sin_alt_mul_127 - y * self.cos_alt_mul_z_mul_127);
        let weight_225 = 0.5 * xx_plus_yy - x * y;
        let weight_270 = xx;
        let weight_315 = xx_plus_yy - weight_225;
        let weight_360 = yy;
        let cang = ((weight_225 * val225 + weight_270 * val270 + weight_315 * val315 + weight_360 * val360) / xx_plus_yy)
            / (1.0 + self.square_z * xx_plus_yy).sqrt();
        (1.0 + cang) as f32
    }
}

/// GDAL 3.13 changed terrain arithmetic and parameters to Float32.
#[derive(Clone, Copy)]
struct Float32Terrain {
    alg: GradientAlg,
    inv_ew: f32,
    inv_ns: f32,
    sin_alt: f32,
    cos_az: f32,
    sin_az: f32,
    square_z: f32,
    same_res: bool,
    same_square: f32,
    same_x: f32,
    same_y: f32,
}
impl Float32Terrain {
    fn new(gt: &[f64; 6], o: &DemOptions, xs: f64, ys: f64) -> Self {
        let inv_ew = (1.0 / (gt[1] * xs)) as f32;
        let inv_ns = (1.0 / (gt[5] * ys)) as f32;
        let alt = o.altitude as f32 * D2R as f32;
        let az = o.azimuth as f32 * D2R as f32;
        let z = (o.z / if o.gradient == GradientAlg::Horn { 8.0 } else { 2.0 }) as f32;
        let ca = alt.cos() * z;
        let cos_az = az.cos() * ca;
        let sin_az = az.sin() * ca;
        let square_z = z * z;
        Self {
            alg: o.gradient,
            inv_ew,
            inv_ns,
            sin_alt: 254.0 * alt.sin(),
            cos_az: 254.0 * cos_az,
            sin_az: 254.0 * sin_az,
            square_z,
            same_res: gt[1] == -gt[5] && xs == ys,
            same_square: square_z * inv_ew * inv_ew,
            same_x: (254.0 * sin_az) * inv_ew,
            same_y: (254.0 * cos_az) * -inv_ew,
        }
    }
    fn numerator<T: Px>(&self, w: &[T; 9]) -> (f32, f32) {
        let (x, y) = match self.alg {
            GradientAlg::Horn => horn(w),
            GradientAlg::ZevenbergenThorne => (w[3].sub(w[5]), w[7].sub(w[1])),
        };
        (x.f32(), y.f32())
    }
    fn shade<T: Px>(&self, w: &[T; 9], multi: bool) -> f32 {
        let (num, den) = if self.same_res && self.alg == GradientAlg::Horn {
            let (x, y) = HillshadeParams::same_res_acc(w);
            let (x, y) = (x as f32, y as f32);
            let terms =
                if multi { (self.sin_alt + self.same_x * x) + self.same_y * y } else { self.sin_alt + (x * self.same_x + y * self.same_y) };
            (terms, 1.0 + self.same_square * (x * x + y * y))
        } else {
            let (x, y) = self.numerator(w);
            let (x, y) = (x * self.inv_ew, y * self.inv_ns);
            (self.sin_alt - (y * self.cos_az - x * self.sin_az), 1.0 + self.square_z * (x * x + y * y))
        };
        let ratio = divide_sqrt_f32(num, den, multi);
        if ratio <= 0.0 { 1.0 } else { 1.0 + ratio }
    }
}

/// Match GDAL 3.13's x86 estimate/refinement path, not a cross-CPU bit pattern.
/// Intel and AMD rsqrt estimates can differ; non-x86 uses exact division/sqrt.
#[inline]
fn divide_sqrt_f32(numerator: f32, denominator: f32, multi: bool) -> f32 {
    if !multi {
        return numerator / denominator.sqrt();
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_cvtss_f32, _mm_rsqrt_ss, _mm_set_ss};
        // SAFETY: SSE is in the x86-64 baseline. GDAL refines the estimate in Float32.
        let estimate = unsafe { _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(denominator))) };
        numerator * (estimate * (1.5 - (denominator * 0.5) * (estimate * estimate)))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        numerator / denominator.sqrt()
    }
}

/// Slope, in degrees or percent, with GDAL 3.13's Float32 arithmetic.
fn slope_f32<T: Px>(w: &[T; 9], alg: GradientAlg, ew: f64, ns: f64, percent: bool) -> f32 {
    let (x, y, div) = match alg {
        GradientAlg::Horn => {
            let (x, y) = horn(w);
            (x.f32(), y.f32(), 8.0)
        }
        GradientAlg::ZevenbergenThorne => (w[3].sub(w[5]).f32(), w[7].sub(w[1]).f32(), 2.0),
    };
    let dx = x * (1.0 / ew as f32);
    let dy = y * (1.0 / ns as f32);
    let root = (dx * dx + dy * dy).sqrt();
    if percent { (100.0 / div) * root } else { (root * (1.0 / div)).atan() * R2D as f32 }
}

/// The tangent of the slope: the gradient's norm over the window's span.
#[inline(always)]
fn slope_tangent<T: Px>(w: &[T; 9], alg: GradientAlg, ewres_xscale: f64, nsres_yscale: f64) -> f64 {
    let (dx, dy, div) = match alg {
        GradientAlg::Horn => {
            let (x, y) = horn(w);
            (x.f64() / ewres_xscale, y.f64() / nsres_yscale, 8.0)
        }
        GradientAlg::ZevenbergenThorne => (w[3].sub(w[5]).f64() / ewres_xscale, w[7].sub(w[1]).f64() / nsres_yscale, 2.0),
    };
    (dx * dx + dy * dy).sqrt() / div
}

/// Slope, in degrees or percent.
fn slope<T: Px>(w: &[T; 9], alg: GradientAlg, ewres_xscale: f64, nsres_yscale: f64, percent: bool) -> f32 {
    let t = slope_tangent(w, alg, ewres_xscale, nsres_yscale);
    if percent { (100.0 * t) as f32 } else { (t.atan() * R2D) as f32 }
}

avx2_rows! {
    /// [`slope`] in degrees over columns `1..width - 1` of the row `l2` (see [`Kernel::row`]), in
    /// groups of [`LANES`] the compiler vectorizes: the tangents, then their arctangents with
    /// [`atan_degrees_f32`]. Bit-identical to [`slope`]. One loop per gradient, `alg` a constant in
    /// each.
    fn slope_degrees_row[T: Px](l1: &[T], l2: &[T], l3: &[T], o: &mut [f32], alg: GradientAlg, ew: f64, ns: f64) {
        match alg {
            GradientAlg::Horn => slope_degrees_lanes(l1, l2, l3, o, GradientAlg::Horn, ew, ns),
            GradientAlg::ZevenbergenThorne => slope_degrees_lanes(l1, l2, l3, o, GradientAlg::ZevenbergenThorne, ew, ns),
        }
    }
}

#[inline(always)]
fn slope_degrees_lanes<T: Px>(l1: &[T], l2: &[T], l3: &[T], o: &mut [f32], alg: GradientAlg, ew: f64, ns: f64) {
    let w = o.len();
    let mut j = 1;
    while j + LANES < w {
        let (a, b, c) = lane_rows(l1, l2, l3, j);
        let mut u = [0.0f64; LANES];
        for (k, u) in u.iter_mut().enumerate() {
            *u = slope_tangent(&[a[k], a[k + 1], a[k + 2], b[k], b[k + 1], b[k + 2], c[k], c[k + 1], c[k + 2]], alg, ew, ns);
        }
        atan_degrees_f32(&u, &mut o[j..j + LANES]);
        j += LANES;
    }
    while j + 1 < w {
        o[j] = slope(&[l1[j - 1], l1[j], l1[j + 1], l2[j - 1], l2[j], l2[j + 1], l3[j - 1], l3[j], l3[j + 1]], alg, ew, ns, false);
        j += 1;
    }
}

/// `(u.atan() * R2D) as f32` for each `u >= 0` (or NaN): fdlibm's arctangent, and `f64::atan`
/// for the values [`f32_near`] flags.
#[inline(always)]
fn atan_degrees_f32(u: &[f64; LANES], out: &mut [f32]) {
    let mut deg = [0.0f64; LANES];
    for (d, &x) in deg.iter_mut().zip(u) {
        *d = fdlibm_atan_nonneg(x) * R2D;
    }
    let mut redo = false;
    for (o, &d) in out.iter_mut().zip(&deg) {
        let (v, r) = f32_near(d);
        *o = v;
        redo |= r;
    }
    if redo {
        for ((o, &d), &x) in out.iter_mut().zip(&deg).zip(u) {
            if f32_near(d).1 {
                *o = (x.atan() * R2D) as f32;
            }
        }
    }
}

/// The windows a row kernel computes together.
const LANES: usize = 16;

/// `d as f32`, and whether `d`, computed within a few ulps of libm's value, must be recomputed:
/// when a value within 64 ulps of it could round to another `f32`, or it is NaN or tiny. (The 29
/// low mantissa bits are what the cast rounds away; `1 << 28` is the midpoint.)
#[inline(always)]
fn f32_near(d: f64) -> (f32, bool) {
    let low = d.to_bits() & ((1 << 29) - 1);
    (d as f32, (low.wrapping_sub((1 << 28) - 64) <= 128) | !(d.abs() >= 1e-30 || d == 0.0))
}

/// `v as f32`, and whether `v`, computed within `1e-10` of libm's value, must be recomputed: when
/// a value that close could round to another `f32`, or it is not finite.
#[inline(always)]
fn f32_within(v: f64) -> (f32, bool) {
    const E: f64 = 1e-10;
    (v as f32, ((v + E) as f32 != (v - E) as f32) | !v.is_finite())
}

/// fdlibm's `atan2` (`e_atan2.c`) without branches: `atan(|y / x|)` moved to `x`'s half-plane and
/// given `y`'s sign. Within a few ulps of libm's. Where `y` is `±0` it gives libm's value exactly:
/// `±0` when `x` is `+0` or positive, `±pi` when `x` is `-0` or negative (signed as `y`), and NaN
/// when `x` is NaN.
#[inline(always)]
fn atan2_approx(y: f64, x: f64) -> f64 {
    const PI_LO: f64 = f64::from_bits(0x3CA1_A626_3314_5C07);
    let z = if y == 0.0 && !x.is_nan() { 0.0 } else { fdlibm_atan_nonneg((y / x).abs()) };
    (if x.is_sign_negative() { PI - (z - PI_LO) } else { z }).copysign(y)
}

/// fdlibm's `atan` (FreeBSD `s_atan.c`, as the `libm` crate has it) for `x >= 0`, with the
/// argument reduction chosen by selects rather than branches; the same operations, so the same
/// result, for `0 <= x < 2^66`. Below `2^-27`, where fdlibm returns `x`, `x - x * (s1 + s2)` rounds
/// to `x` too: `s1 + s2` is under `2^-55`, less than half an ulp of `x` relative to it.
#[inline(always)]
fn fdlibm_atan_nonneg(x: f64) -> f64 {
    // fdlibm's constants, by their bits.
    const ATANHI: [f64; 4] = [
        f64::from_bits(0x3FDD_AC67_0561_BB4F), // atan(0.5)
        f64::from_bits(0x3FE9_21FB_5444_2D18), // atan(1)
        f64::from_bits(0x3FEF_730B_D281_F69B), // atan(1.5)
        f64::from_bits(0x3FF9_21FB_5444_2D18), // atan(inf)
    ];
    const ATANLO: [f64; 4] = [
        f64::from_bits(0x3C7A_2B7F_222F_65E2),
        f64::from_bits(0x3C81_A626_3314_5C07),
        f64::from_bits(0x3C70_0788_7AF0_CBBD),
        f64::from_bits(0x3C91_A626_3314_5C07),
    ];
    const AT: [f64; 11] = [
        f64::from_bits(0x3FD5_5555_5555_550D),
        f64::from_bits(0xBFC9_9999_9998_EBC4),
        f64::from_bits(0x3FC2_4924_9200_83FF),
        f64::from_bits(0xBFBC_71C6_FE23_1671),
        f64::from_bits(0x3FB7_45CD_C54C_206E),
        f64::from_bits(0xBFB3_B0F2_AF74_9A6D),
        f64::from_bits(0x3FB1_0D66_A0D0_3D51),
        f64::from_bits(0xBFAD_DE2D_52DE_FD9A),
        f64::from_bits(0x3FA9_7B4B_2476_0DEB),
        f64::from_bits(0xBFA2_B444_2C6A_6C2F),
        f64::from_bits(0x3F90_AD3A_E322_DA11),
    ];
    // |x| < 7/16: no reduction; then atan(1/2), atan(1), atan(3/2) and atan(inf) plus a reduced
    // x. Every candidate is computed and one selected, which the compiler vectorizes.
    let sel = |c: bool, a: f64, b: f64| if c { a } else { b };
    let (b0, b1, b2, b3) = (x >= 0.4375, x >= 0.6875, x >= 1.1875, x >= 2.4375);
    let num = sel(b3, -1.0, sel(b2, x - 1.5, sel(b1, x - 1.0, sel(b0, 2.0 * x - 1.0, x))));
    let den = sel(b3, x, sel(b2, 1.0 + 1.5 * x, sel(b1, x + 1.0, sel(b0, 2.0 + x, 1.0))));
    let hi = sel(b3, ATANHI[3], sel(b2, ATANHI[2], sel(b1, ATANHI[1], sel(b0, ATANHI[0], 0.0))));
    let lo = sel(b3, ATANLO[3], sel(b2, ATANLO[2], sel(b1, ATANLO[1], sel(b0, ATANLO[0], 0.0))));
    let x = num / den;
    let z = x * x;
    let w = z * z;
    let s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
    let s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
    // With hi = lo = 0 this is fdlibm's `x - x * (s1 + s2)`: negating a rounded difference is exact.
    hi - ((x * (s1 + s2) - lo) - x)
}

/// Aspect, as an azimuth or a trigonometric angle; `flat` for flat areas.
fn aspect<T: Px>(w: &[T; 9], alg: GradientAlg, azimuth: bool, flat: f32) -> f32 {
    let (dx, dy) = aspect_gradient(w, alg);
    aspect_of((dy.atan2(-dx) / D2R) as f32, dx, dy, azimuth, flat)
}

/// [`aspect`] with an arctangent the compiler vectorizes, and whether to recompute it (see
/// [`f32_near`]).
#[inline(always)]
fn aspect_fast<T: Px>(w: &[T; 9], alg: GradientAlg, azimuth: bool, flat: f32) -> (f32, bool) {
    let (dx, dy) = aspect_gradient(w, alg);
    let (a, redo) = f32_near(atan2_approx(dy, -dx) / D2R);
    (aspect_of(a, dx, dy, azimuth, flat), redo)
}

/// The aspect's `(dx, dy)`, the opposite of the gradient's x.
#[inline(always)]
fn aspect_gradient<T: Px>(w: &[T; 9], alg: GradientAlg) -> (f64, f64) {
    match alg {
        GradientAlg::Horn => (sum121(w, 2, 5, 8).sub(sum121(w, 0, 3, 6)).f64(), sum121(w, 6, 7, 8).sub(sum121(w, 0, 1, 2)).f64()),
        GradientAlg::ZevenbergenThorne => (w[5].sub(w[3]).f64(), w[7].sub(w[1]).f64()),
    }
}

/// [`aspect`] of the gradient in metres, for [`DemOptions::geodesic_scale`]: `dx` (the difference
/// along increasing columns) times `inv_ew = 1 / (gt[1]·xscale)`, and `dy` (along increasing rows)
/// times `inv_ns = −1 / (gt[5]·yscale)`. The signs of the geotransform orient the aspect: a north-up
/// grid (`gt[5] < 0`) has `inv_ns > 0`, as [`aspect`] assumes, and a south-up or east-to-west grid
/// gives the same compass aspect.
fn aspect_scaled<T: Px>(w: &[T; 9], alg: GradientAlg, inv_ew: f64, inv_ns: f64, azimuth: bool, flat: f32) -> f32 {
    let (dx, dy) = aspect_gradient(w, alg);
    let (dx, dy) = (dx * inv_ew, dy * inv_ns);
    aspect_of((dy.atan2(-dx) / D2R) as f32, dx, dy, azimuth, flat)
}

/// The aspect from the angle `a` of `(-dx, dy)` in degrees.
#[inline(always)]
fn aspect_of(mut a: f32, dx: f64, dy: f64, azimuth: bool, flat: f32) -> f32 {
    if dx == 0.0 && dy == 0.0 {
        a = flat;
    } else if azimuth {
        a = if a > 90.0 { 450.0 - a } else { 90.0 - a };
    } else if a < 0.0 {
        a += 360.0;
    }
    if a == 360.0 { 0.0 } else { a }
}

fn tri_wilson<T: Px>(w: &[T; 9]) -> f32 {
    let c = w[4];
    let s = w[0].sub(c).abs().add(w[1].sub(c).abs()).add(w[2].sub(c).abs()).add(w[3].sub(c).abs());
    let s = s.add(w[5].sub(c).abs()).add(w[6].sub(c).abs()).add(w[7].sub(c).abs()).add(w[8].sub(c).abs());
    s.f32() * 0.125
}

fn tri_riley<T: Px>(w: &[T; 9]) -> f32 {
    let sq = |k: usize| {
        let d = w[k].sub(w[4]).f64();
        d * d
    };
    (sq(0) + sq(1) + sq(2) + sq(3) + sq(5) + sq(6) + sq(7) + sq(8)).sqrt() as f32
}

fn tpi<T: Px>(w: &[T; 9]) -> f32 {
    let s = w[0].add(w[1]).add(w[2]).add(w[3]).add(w[5]).add(w[6]).add(w[7]).add(w[8]);
    w[4].f32() - s.f32() * 0.125
}

fn roughness<T: Px>(w: &[T; 9]) -> f32 {
    let (mut lo, mut hi) = (w[0], w[0]);
    for &v in &w[1..] {
        if v > hi {
            hi = v;
        }
        if v < lo {
            lo = v;
        }
    }
    hi.sub(lo).f32()
}

/// A 3×3 algorithm `f`, with the optional vectorized version GDAL uses on rows free of nodata.
/// Generic rather than `dyn Fn`, so the algorithm is inlined into `process`'s loop.
struct Kernel<F, M, R> {
    f: F,
    /// The value of one window as GDAL's SSE path computes it, which `process` calls for columns
    /// `1, 1 + 4, ...` in groups of four on rows free of nodata (only the GDAL 3.13 kernel's
    /// Horn hillshade on x86-64 when `gt[1] == -gt[5]` and the x and y scales are equal).
    multi: Option<M>,
    /// Computes columns `1..width - 1` of a row from the rows above, at and below it, and whether
    /// the row is checked for nodata, giving the values `f` (and `multi` on unchecked rows) give,
    /// except the default Horn hillshade when `gt[1] == -gt[5]` and the x and y scales are equal,
    /// whose unchecked rows give GDAL's SSE values on x86-64 ([`same_res_row`]);
    /// `process` then recomputes the windows holding nodata.
    row: Option<R>,
}

/// A 3×3 algorithm, see [`Kernel::f`].
type WindowFn<T> = fn(&[T; 9]) -> f32;

/// A whole-row version of a kernel, see [`Kernel::row`].
type RowFn<T> = fn(&[T], &[T], &[T], &mut [f32], bool);

/// A kernel whose rows compute `f` over [`LANES`] windows at a time, which the compiler
/// vectorizes as far as `f` allows; window by window, the values `f` gives.
#[allow(clippy::type_complexity)]
fn single<T: Px, F: Fn(&[T; 9]) -> f32 + Copy>(f: F) -> Kernel<F, WindowFn<T>, impl Fn(&[T], &[T], &[T], &mut [f32], bool)> {
    guarded(
        f,
        #[inline(always)]
        move |w: &[T; 9]| (f(w), false),
    )
}

/// A kernel whose rows compute `fast` over [`LANES`] windows at a time, which gives `f`'s value
/// or flags the window for `f` to compute.
#[allow(clippy::type_complexity)]
fn guarded<T: Px, F, G>(f: F, fast: G) -> Kernel<F, WindowFn<T>, impl Fn(&[T], &[T], &[T], &mut [f32], bool)>
where
    F: Fn(&[T; 9]) -> f32 + Copy,
    G: Fn(&[T; 9]) -> (f32, bool) + Copy,
{
    Kernel { f, multi: None, row: Some(move |l1: &[T], l2: &[T], l3: &[T], o: &mut [f32], _: bool| row_of(&f, &fast, l1, l2, l3, o)) }
}

avx2_rows! {
    /// [`guarded`]'s columns `1..width - 1` of the row `l2` (see [`Kernel::row`]).
    fn row_of[T: Px, F: Fn(&[T; 9]) -> f32, G: Fn(&[T; 9]) -> (f32, bool)](
        f: &F, fast: &G, l1: &[T], l2: &[T], l3: &[T], o: &mut [f32],
    ) {
        let w = o.len();
        let mut j = 1;
        while j + LANES < w {
            let (a, b, c) = lane_rows(l1, l2, l3, j);
            let win = |k: usize| [a[k], a[k + 1], a[k + 2], b[k], b[k + 1], b[k + 2], c[k], c[k + 1], c[k + 2]];
            let (mut redo, mut any) = ([false; LANES], false);
            for (k, (o, r)) in o[j..j + LANES].iter_mut().zip(&mut redo).enumerate() {
                (*o, *r) = fast(&win(k));
                any |= *r;
            }
            if any {
                for (k, o) in o[j..j + LANES].iter_mut().enumerate().filter(|&(k, _)| redo[k]) {
                    *o = f(&win(k));
                }
            }
            j += LANES;
        }
        while j + 1 < w {
            o[j] = f(&[l1[j - 1], l1[j], l1[j + 1], l2[j - 1], l2[j], l2[j + 1], l3[j - 1], l3[j], l3[j + 1]]);
            j += 1;
        }
    }
}

/// The three rows of the windows of [`LANES`] pixels from column `j`, as arrays (no bounds checks
/// in the lanes).
#[inline(always)]
fn lane_rows<'a, T: Px>(l1: &'a [T], l2: &'a [T], l3: &'a [T], j: usize) -> (&'a [T; LANES + 2], &'a [T; LANES + 2], &'a [T; LANES + 2]) {
    match (l1[j - 1..j + LANES + 1].try_into(), l2[j - 1..j + LANES + 1].try_into(), l3[j - 1..j + LANES + 1].try_into()) {
        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
        _ => unreachable!("the windows are LANES + 2 wide"),
    }
}

/// The rows of a band a 3×3 algorithm runs over: `src` holds rows `src_rows` of a band of
/// `width` × `height` pixels, and the algorithm computes rows `out_rows`, which `src_rows` covers
/// with a row more on each side (where the band has one).
struct Rows<'a, T> {
    src: &'a [T],
    width: usize,
    height: usize,
    src_rows: std::ops::Range<usize>,
    out_rows: std::ops::Range<usize>,
}

/// `GDALGeneric3x3Processing()`: runs a 3×3 algorithm over rows of a band, returning the rows
/// computed. The values do not depend on how the band is split in rows.
fn process<T: Px, F, M, R>(rows: Rows<T>, nodata: Option<T>, dst_nodata: f32, edges: bool, k: &Kernel<F, M, R>) -> Vec<f32>
where
    F: Fn(&[T; 9]) -> f32 + Sync,
    M: Fn(&[T; 9]) -> f32 + Sync,
    R: Fn(&[T], &[T], &[T], &mut [f32], bool) + Sync,
{
    let Rows { src, width: w, height: h, src_rows, out_rows } = rows;
    let (s0, o0, o1) = (src_rows.start, out_rows.start, out_rows.end);
    let mut out = vec![dst_nodata; w * (o1 - o0)];
    if w == 0 || h == 0 || o1 <= o0 {
        return out;
    }
    let has_nd = nodata.is_some();
    let nd = nodata.unwrap_or_else(|| src[0]);
    let nd_nan = has_nd && nd.f64().is_nan();
    let line_nd: Vec<bool> = (0..src_rows.len()).map(|r| has_nd && src[r * w..(r + 1) * w].iter().any(|v| v.line_nodata(nd))).collect();
    let line_nd = |r: usize| line_nd[r - s0];
    let row = |r: usize| &src[(r - s0) * w..(r - s0 + 1) * w];
    let interpol = |a: T, b: T| T::interpol(a, b, has_nd, nd);
    let compute = |mut win: [T; 9], check: bool| -> f32 {
        if check {
            if win[4].is_nodata(nd, nd_nan) {
                return dst_nodata;
            }
            for i in 0..9 {
                if win[i].is_nodata(nd, nd_nan) {
                    if edges {
                        win[i] = win[4];
                    } else {
                        return dst_nodata;
                    }
                }
            }
        }
        (k.f)(&win)
    };

    // The first row.
    if o0 == 0 && edges && w >= 2 && h >= 2 {
        let (r0, r1) = (row(0), row(1));
        for j in 0..w {
            let (jmin, jmax) = (j.saturating_sub(1), (j + 1).min(w - 1));
            let win = [
                interpol(r0[jmin], r1[jmin]),
                interpol(r0[j], r1[j]),
                interpol(r0[jmax], r1[jmax]),
                r0[jmin],
                r0[j],
                r0[jmax],
                r1[jmin],
                r1[j],
                r1[jmax],
            ];
            out[j] = compute(win, has_nd);
        }
    }

    // The inner rows.
    let inner = |i: usize, o: &mut [f32]| {
        let (l1, l2, l3) = (row(i - 1), row(i), row(i + 1));
        let check = has_nd && (line_nd(i - 1) || line_nd(i) || line_nd(i + 1));
        if edges && w >= 2 {
            let win = [interpol(l1[0], l1[1]), l1[0], l1[1], interpol(l2[0], l2[1]), l2[0], l2[1], interpol(l3[0], l3[1]), l3[0], l3[1]];
            o[0] = compute(win, check);
        }
        let win_at = |j: usize| [l1[j - 1], l1[j], l1[j + 1], l2[j - 1], l2[j], l2[j + 1], l3[j - 1], l3[j], l3[j + 1]];
        let mut j = 1;
        // For a row kernel, the runs of nodata columns `start..end` of the three rows, found per
        // output row rather than kept for every row of the strip. Rows of speckled nodata go one
        // pixel at a time (`window::dirty_runs`).
        let nd_runs: [Vec<(usize, usize)>; 3] = match &k.row {
            Some(_) if check => [l1, l2, l3].map(|r| super::window::dirty_runs(r, |v: T| v.is_nodata(nd, nd_nan))),
            _ => Default::default(),
        };
        let dense = nd_runs.iter().any(|runs| super::window::is_dense(runs, w));
        if let Some(row) = k.row.as_ref().filter(|_| !dense) {
            row(l1, l2, l3, o, check);
            if check {
                // The windows with nodata, from the nodata runs of the three rows.
                for (from, to) in super::window::dirty_windows(nd_runs.iter().map(|r| &r[..]), 1, w) {
                    for (j, v) in o.iter_mut().enumerate().take(to.min(w - 1)).skip(from.max(1)) {
                        *v = compute(win_at(j), true);
                    }
                }
            }
            j = w.saturating_sub(1).max(1);
        } else if let Some(multi) = &k.multi
            && !check
        {
            while j + 4 < w {
                for (jj, v) in o.iter_mut().enumerate().skip(j).take(4) {
                    *v = multi(&win_at(jj));
                }
                j += 4;
            }
        }
        while j + 1 < w {
            o[j] = compute(win_at(j), check);
            j += 1;
        }
        if edges && w >= 2 {
            let j = w - 1;
            let win = [
                l1[j - 1],
                l1[j],
                interpol(l1[j], l1[j - 1]),
                l2[j - 1],
                l2[j],
                interpol(l2[j], l2[j - 1]),
                l3[j - 1],
                l3[j],
                interpol(l3[j], l3[j - 1]),
            ];
            o[j] = compute(win, check);
        }
    };
    // The inner rows this computes.
    let (i0, i1) = (o0.max(1), o1.min(h.saturating_sub(1)));
    if i1 > i0 {
        let body = &mut out[(i0 - o0) * w..(i1 - o0) * w];
        // A single row (as `DemOptions::geodesic_scale` computes them) on this thread.
        #[cfg(not(target_family = "wasm"))]
        if i1 - i0 == 1 {
            inner(i0, body);
        } else {
            let threads = crate::par::threads().min(16);
            let rows_per = (i1 - i0).div_ceil(threads).max(1);
            std::thread::scope(|s| {
                for (c, chunk) in body.chunks_mut(rows_per * w).enumerate() {
                    let inner = &inner;
                    s.spawn(move || {
                        for (k, o) in chunk.chunks_mut(w).enumerate() {
                            inner(i0 + c * rows_per + k, o);
                        }
                    });
                }
            });
        }
        #[cfg(target_family = "wasm")]
        for (k, o) in body.chunks_mut(w).enumerate() {
            inner(i0 + k, o);
        }
    }

    // The last row.
    if o1 == h && edges && w >= 2 && h >= 2 {
        let (l1, l2) = (row(h - 2), row(h - 1));
        let o = &mut out[(h - 1 - o0) * w..];
        for j in 0..w {
            let (jmin, jmax) = (j.saturating_sub(1), (j + 1).min(w - 1));
            let win = [
                l1[jmin],
                l1[j],
                l1[jmax],
                l2[jmin],
                l2[j],
                l2[jmax],
                interpol(l2[jmin], l1[jmin]),
                interpol(l2[j], l1[j]),
                interpol(l2[jmax], l1[jmax]),
            ];
            o[j] = compute(win, has_nd);
        }
    }
    out
}

/// A band read as GDAL's DEM tools read it (a `Float32` band as it is stored).
enum Band<'a> {
    Int(Vec<i32>, Option<i32>),
    Float(std::borrow::Cow<'a, [f32]>, Option<f32>),
}

fn read_band(ds: &RasterDataset, band: usize) -> Result<Band<'_>> {
    let r = &ds.raster;
    if band == 0 || band > r.bands {
        return Err(Error::InvalidArgument(format!("unable to fetch band #{band}")));
    }
    let n = r.rows * r.cols;
    let s = (band - 1) * n;
    let nodata = ds.band_nodata(band);
    macro_rules! int {
        ($v:expr, $lo:expr, $hi:expr) => {{
            let nd = nodata.and_then(|d| {
                let rounded = (d + 0.5).floor();
                ((d - rounded).abs() < 1e-2 && ($lo..=$hi).contains(&d)).then_some(rounded as i32)
            });
            Band::Int($v[s..s + n].iter().map(|x| *x as i32).collect(), nd)
        }};
    }
    macro_rules! float {
        ($v:expr) => {
            Band::Float(std::borrow::Cow::Owned($v[s..s + n].iter().map(|x| *x as f32).collect()), nodata.map(|d| d as f32))
        };
    }
    Ok(match &r.data {
        RasterData::U8(v) => int!(v, 0.0, 255.0),
        RasterData::I16(v) => int!(v, -32768.0, 32767.0),
        RasterData::U16(v) => int!(v, 0.0, 65535.0),
        RasterData::I8(v) => float!(v),
        RasterData::U32(v) => float!(v),
        RasterData::I32(v) => float!(v),
        RasterData::U64(v) => float!(v),
        RasterData::I64(v) => float!(v),
        RasterData::F32(v) => Band::Float(std::borrow::Cow::Borrowed(&v[s..s + n]), nodata.map(|d| d as f32)),
        RasterData::F64(v) => float!(v),
    })
}

/// The horizontal scales: given, or derived from the CRS as `gdaldem` does (degrees converted
/// to metres on the ellipsoid at the centre latitude; projected units converted to metres).
fn scales(ds: &RasterDataset, o: &DemOptions) -> (f64, f64) {
    if let Some(s) = o.scale {
        return (s, s);
    }
    if let (Some(x), Some(y)) = (o.xscale, o.yscale) {
        return (x, y);
    }
    let srs = ds.crs();
    let Some(wkt) = srs.to_wkt() else { return (1.0, 1.0) };
    let gt = ds.geo_transform();
    if srs.is_angular() {
        let ang = wkt_unit(&wkt, &["ANGLEUNIT[", "UNIT["]).unwrap_or(0.0174532925199433);
        let Some(a) = wkt_semi_major(&wkt) else { return (1.0, 1.0) };
        let yscale = ang * a;
        let mean_lat = (gt[3] + ds.raster.rows as f64 * gt[5] / 2.0) * ang;
        (yscale * mean_lat.cos(), yscale)
    } else if wkt.trim_start().starts_with("PROJCS") || wkt.trim_start().starts_with("PROJCRS") {
        let u = wkt_unit(&wkt, &["LENGTHUNIT[", "UNIT["]).unwrap_or(1.0);
        (u, u)
    } else {
        (1.0, 1.0)
    }
}

/// Warns that a geographic DEM spanning more than a degree of latitude takes one horizontal
/// scale (that of its centre latitude, as `gdaldem` does; none for aspect), which
/// [`DemOptions::geodesic_scale`] gives per row instead.
fn warn_single_scale(ds: &RasterDataset, product: DemProduct) {
    let srs = ds.crs();
    if !srs.is_geographic() {
        return;
    }
    let Some(period) = srs.longitude_period().filter(|p| p.is_finite() && *p > 0.0) else { return };
    let span = (ds.raster.rows as f64 * ds.geo_transform()[5] * 360.0 / period).abs();
    if !span.is_finite() || span <= 1.0 {
        return;
    }
    let how = if product == DemProduct::Aspect {
        "takes no horizontal scale (raw elevation differences, as gdaldem does)"
    } else {
        "takes the horizontal scale of its centre latitude for every row, as gdaldem does"
    };
    let name = format!("{product:?}").to_ascii_lowercase();
    crate::warnings::warn(format!(
        "dem: {name} of a geographic DEM spanning {span:.1}° of latitude {how}; geodesic_scale (--geodesic-scale) scales each row"
    ));
}

/// The horizontal scales of each row of a geographic DEM, for [`DemOptions::geodesic_scale`]: metres
/// per CRS unit east-west `N(φ)·cos φ·k` and north-south `M(φ)·k` at the latitude `φ` of the row's
/// pixel centres, `k` radians per unit.
#[derive(Debug, Clone, Copy)]
struct RowScales {
    /// The semi-major axis, in metres.
    a: f64,
    /// The first eccentricity squared.
    e2: f64,
    /// Radians per CRS angular unit.
    rad: f64,
    /// The latitude of the top edge and the row height, in CRS units.
    top: f64,
    dy: f64,
}

impl RowScales {
    /// The scales of a DEM's rows: refused unless its CRS is geographic, its geotransform finite
    /// and its row centres strictly between the poles.
    fn new(ds: &RasterDataset) -> Result<Self> {
        let srs = ds.crs();
        if !srs.is_geographic() {
            return Err(Error::InvalidArgument(format!(
                "geodesic_scale needs a geographic CRS (longitude/latitude), not {}",
                if srs.is_unknown() { "an unknown CRS".to_string() } else { srs.label() }
            )));
        }
        // N(φ) and M(φ) take geodetic latitudes, which a planetocentric CRS on an ellipsoid has not.
        if srs.is_planetocentric_ellipsoid() {
            return Err(Error::InvalidArgument(format!(
                "geodesic_scale needs geodetic latitudes, not the planetocentric latitudes of {}",
                srs.label()
            )));
        }
        // One longitude revolution in the CRS's angular units: 360 for degrees, 2π for radians.
        let rad = match srs.longitude_period() {
            Some(p) if p.is_finite() && p > 0.0 => 2.0 * PI / p,
            _ => return Err(Error::InvalidArgument("geodesic_scale: the geographic CRS has no angular unit".into())),
        };
        let (a, rf) = match srs.to_wkt().as_deref().and_then(crate::crs::horizontal_ellipsoid) {
            Some((a, rf)) if a.is_finite() && a > 0.0 && rf.is_finite() && (rf == 0.0 || rf > 1.0) => (a, rf),
            _ => {
                crate::warnings::warn(format!("dem: the ellipsoid of {} is unknown: geodesic_scale uses WGS 84's", srs.label()));
                (6_378_137.0, 298.257_223_563)
            }
        };
        let f = if rf == 0.0 { 0.0 } else { 1.0 / rf };
        let gt = ds.geo_transform();
        if gt.iter().any(|v| !v.is_finite()) || gt[1] == 0.0 || gt[5] == 0.0 {
            return Err(Error::InvalidArgument(format!("geodesic_scale: invalid geotransform {gt:?}")));
        }
        let s = Self { a, e2: f * (2.0 - f), rad, top: gt[3], dy: gt[5] };
        let h = ds.raster.rows;
        // The raster's edges, then its rows' centres (the first and last are the extremes).
        let tol = 1e-9;
        let deg = |v: f64| (v * rad).to_degrees();
        let edges = [deg(gt[3]), deg(gt[3] + h as f64 * gt[5])];
        if edges.iter().any(|e| e.abs() > 90.0 + tol) {
            return Err(Error::InvalidArgument(format!(
                "geodesic_scale: the raster spans latitudes {:.9}° to {:.9}°, beyond the poles",
                edges[0], edges[1]
            )));
        }
        for r in if h > 0 { vec![0, h - 1] } else { Vec::new() } {
            let phi = s.latitude(r);
            if !(phi.is_finite() && phi.abs() < PI / 2.0 && phi.cos() > 0.0) {
                return Err(Error::InvalidArgument(format!(
                    "geodesic_scale: row {r} is centred at latitude {:.9}°, at or beyond a pole",
                    phi.to_degrees()
                )));
            }
        }
        Ok(s)
    }

    /// The latitude of row `r`'s pixel centres, in radians.
    fn latitude(&self, r: usize) -> f64 {
        (self.top + (r as f64 + 0.5) * self.dy) * self.rad
    }

    /// `(xscale, yscale)` of row `r`: metres per CRS unit east-west and north-south.
    fn at(&self, r: usize) -> (f64, f64) {
        let phi = self.latitude(r);
        let w = 1.0 - self.e2 * phi.sin().powi(2);
        let n = self.a / w.sqrt();
        let m = self.a * (1.0 - self.e2) / (w * w.sqrt());
        (n * phi.cos() * self.rad, m * self.rad)
    }
}

/// The conversion factor of the last unit node of a WKT with one of these keywords.
fn wkt_unit(wkt: &str, keys: &[&str]) -> Option<f64> {
    let upper = wkt.to_ascii_uppercase();
    let pos = keys.iter().filter_map(|k| upper.rfind(k).map(|p| p + k.len())).max()?;
    let rest = &wkt[pos..];
    let comma = rest.find(',')?;
    let tail = &rest[comma + 1..];
    let end = tail.find([',', ']'])?;
    tail[..end].trim().parse().ok()
}

/// The semi-major axis of a WKT's ellipsoid.
fn wkt_semi_major(wkt: &str) -> Option<f64> {
    let upper = wkt.to_ascii_uppercase();
    let pos = ["ELLIPSOID[", "SPHEROID["].iter().filter_map(|k| upper.find(k).map(|p| p + k.len())).min()?;
    let rest = &wkt[pos..];
    let quote_end = rest.strip_prefix('"').and_then(|r| r.find('"').map(|p| p + 2)).unwrap_or(0);
    let rest = &rest[quote_end..];
    let rest = rest.trim_start_matches([',', ' ']);
    let end = rest.find([',', ']'])?;
    rest[..end].trim().parse().ok()
}

/// A terrain product of a DEM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemProduct {
    /// Shaded relief (Byte, nodata 0).
    Hillshade,
    /// Slope (Float32, nodata -9999).
    Slope,
    /// Aspect (Float32, nodata -9999 unless `zero_for_flat`).
    Aspect,
    /// Terrain Ruggedness Index (Float32, nodata -9999).
    Tri,
    /// Topographic Position Index (Float32, nodata -9999).
    Tpi,
    /// Roughness: the largest difference within the window (Float32, nodata -9999).
    Roughness,
}

impl DemProduct {
    /// Parses a `gdaldem` mode name: `hillshade` (or `shade`), `slope`, `aspect`, `TRI`, `TPI`,
    /// `roughness`.
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "hillshade" | "shade" => Self::Hillshade,
            "slope" => Self::Slope,
            "aspect" => Self::Aspect,
            "tri" => Self::Tri,
            "tpi" => Self::Tpi,
            "roughness" => Self::Roughness,
            other => return Err(Error::InvalidArgument(format!("unknown DEM processing '{other}'"))),
        })
    }
}

/// A terrain product of a DEM band, set up from the DEM's metadata.
struct Terrain {
    product: DemProduct,
    o: DemOptions,
    gt: [f64; 6],
    xscale: f64,
    yscale: f64,
    /// The scales of each row, with [`DemOptions::geodesic_scale`].
    rows: Option<RowScales>,
    width: usize,
    height: usize,
    out_type: DataType,
    dst_nodata: Option<f64>,
}

impl Terrain {
    /// `ds` is only read for its metadata.
    fn new(ds: &RasterDataset, product: DemProduct, o: &DemOptions) -> Result<Self> {
        o.validate()?;
        if o.kernel_version == super::warp::KernelVersion::Gdal313
            && (!matches!(product, DemProduct::Slope | DemProduct::Hillshade)
                || (product == DemProduct::Hillshade && o.shading != Shading::Standard))
        {
            return Err(Error::Unsupported("GDAL 3.13 terrain arithmetic currently supports slope and standard hillshade".into()));
        }
        if o.shading != Shading::Standard && product != DemProduct::Hillshade {
            return Err(Error::InvalidArgument("combined, multidirectional and Igor shading apply to hillshade only".into()));
        }
        let gt = ds.geo_transform();
        // Gradients take the pixel sizes from the geotransform's diagonal (as gdaldem does), which a
        // rotated grid doesn't have.
        if matches!(product, DemProduct::Hillshade | DemProduct::Slope | DemProduct::Aspect) && (gt[2] != 0.0 || gt[4] != 0.0) {
            return Err(Error::Unsupported("hillshade, slope and aspect of rotated grids are not supported".into()));
        }
        if o.band == 0 || o.band > ds.raster.bands {
            return Err(Error::InvalidArgument(format!("unable to fetch band #{}", o.band)));
        }
        let gradient = matches!(product, DemProduct::Hillshade | DemProduct::Slope | DemProduct::Aspect);
        if o.geodesic_scale && !gradient {
            return Err(Error::InvalidArgument("geodesic_scale applies to hillshade, slope and aspect".into()));
        }
        let rows = if o.geodesic_scale { Some(RowScales::new(ds)?) } else { None };
        if gradient && !o.geodesic_scale && o.scale.is_none() && o.xscale.is_none() {
            warn_single_scale(ds, product);
        }
        let (xscale, yscale) = scales(ds, o);
        let (out_type, dst_nodata) = match product {
            DemProduct::Hillshade => (DataType::U8, Some(0.0)),
            DemProduct::Aspect if o.zero_for_flat => (DataType::F32, None),
            _ => (DataType::F32, Some(-9999.0)),
        };
        Ok(Self { product, o: o.clone(), gt, xscale, yscale, rows, width: ds.raster.cols, height: ds.raster.rows, out_type, dst_nodata })
    }

    /// The output's metadata, without pixels.
    fn header(&self, ds: &RasterDataset) -> Result<RasterDataset> {
        let mut out = super::raster_header(Grid::of(&ds.raster), self.out_type, 1, self.dst_nodata, &ds.crs())?;
        // A rotated or south-up input keeps its geotransform.
        if let Some(gt) = ds.affine {
            out.set_geo_transform(gt);
        }
        Ok(out.unreferenced_as(ds))
    }

    /// Computes rows `out_rows` from rows `src_rows` of the band, in the output's type.
    fn compute(&self, band: &Band, src_rows: std::ops::Range<usize>, out_rows: std::ops::Range<usize>) -> RasterData {
        let values = match &self.rows {
            None => self.values(band, &src_rows, src_rows.clone(), out_rows, self.xscale, self.yscale),
            // A row at a time, each with its scales, from its window's rows.
            Some(scales) => {
                let (o0, n) = (out_rows.start, out_rows.len());
                crate::par::map_range(n, |k| {
                    let r = o0 + k;
                    let (xscale, yscale) = scales.at(r);
                    let rows = r.saturating_sub(1).max(src_rows.start)..(r + 2).min(src_rows.end);
                    self.values(band, &src_rows, rows, r..r + 1, xscale, yscale)
                })
                .concat()
            }
        };
        // The values as they are stored: bytes, or the Float32 values themselves.
        if self.out_type == DataType::U8 {
            RasterData::U8(crate::par::map_range(values.len(), |i| float_to_byte(values[i]) as u8))
        } else {
            RasterData::F32(values)
        }
    }

    /// Computes rows `out_rows` from rows `rows` (within `src_rows`, the rows the band holds),
    /// with these horizontal scales.
    fn values(
        &self,
        band: &Band,
        src_rows: &std::ops::Range<usize>,
        rows: std::ops::Range<usize>,
        out_rows: std::ops::Range<usize>,
        xscale: f64,
        yscale: f64,
    ) -> Vec<f32> {
        let (product, o, gt) = (self.product, &self.o, self.gt);
        let (w, h) = (self.width, self.height);
        let dst_nd = self.dst_nodata.unwrap_or(0.0) as f32;
        let geodesic = self.rows.is_some();
        let src = (rows.start - src_rows.start) * w..(rows.end - src_rows.start) * w;
        macro_rules! run {
            ($t:ty, $src:expr, $nd:expr) => {{
                let hs = HillshadeParams::new(&gt, o, xscale, yscale);
                let md = MultiDirectionalParams::new(&gt, o, xscale, yscale);
                let use_float32 = o.kernel_version == super::warp::KernelVersion::Gdal313;
                let float32_terrain = Float32Terrain::new(&gt, o, xscale, yscale);
                let same_res = gt[1] == -gt[5] && xscale == yscale;
                let (ew, ns) = (gt[1] * xscale, gt[5] * yscale);
                let azimuth = !o.trigonometric;
                // GDAL's vectorized standard hillshade applies (on x86_64).
                let simd = cfg!(target_arch = "x86_64") && o.shading == Shading::Standard && o.gradient == GradientAlg::Horn && same_res;
                let rows = Rows { src: &$src[src.clone()], width: w, height: h, src_rows: rows.clone(), out_rows: out_rows.clone() };
                let (nd, edges) = ($nd, o.compute_edges);
                // One `process` per algorithm, each with its closure inlined.
                match product {
                    DemProduct::Hillshade if use_float32 && simd => {
                        let f = move |w: &[$t; 9]| float32_terrain.shade(w, false);
                        let multi = move |w: &[$t; 9]| float32_terrain.shade(w, true);
                        process(rows, nd, dst_nd, edges, &Kernel { f, multi: Some(multi), row: None::<RowFn<$t>> })
                    }
                    DemProduct::Hillshade if use_float32 => {
                        process(rows, nd, dst_nd, edges, &single(move |w: &[$t; 9]| float32_terrain.shade(w, false)))
                    }
                    DemProduct::Hillshade => match o.shading {
                        Shading::MultiDirectional => process(rows, nd, dst_nd, edges, &single(move |w: &[$t; 9]| md.shade(w))),
                        Shading::Combined => process(
                            rows,
                            nd,
                            dst_nd,
                            edges,
                            &guarded(
                                move |w: &[$t; 9]| hs.combined(w),
                                #[inline(always)]
                                move |w: &[$t; 9]| hs.combined_fast(w),
                            ),
                        ),
                        Shading::Igor => process(
                            rows,
                            nd,
                            dst_nd,
                            edges,
                            &guarded(
                                move |w: &[$t; 9]| hs.igor(w),
                                #[inline(always)]
                                move |w: &[$t; 9]| hs.igor_fast(w),
                            ),
                        ),
                        Shading::Standard if o.gradient == GradientAlg::Horn && same_res => {
                            let f = move |w: &[$t; 9]| hs.same_res(w);
                            let row = move |a: &[$t], b: &[$t], c: &[$t], o: &mut [f32], check: bool| same_res_row(&hs, a, b, c, o, check);
                            process(rows, nd, dst_nd, edges, &Kernel { f, multi: None::<WindowFn<$t>>, row: Some(row) })
                        }
                        Shading::Standard => process(rows, nd, dst_nd, edges, &single(move |w: &[$t; 9]| hs.standard(w))),
                    },
                    DemProduct::Slope => {
                        let (alg, percent) = (o.gradient, o.slope_percent);
                        if use_float32 {
                            process(rows, nd, dst_nd, edges, &single(move |w: &[$t; 9]| slope_f32(w, alg, ew, ns, percent)))
                        } else if !percent {
                            let f = move |w: &[$t; 9]| slope(w, alg, ew, ns, false);
                            let row =
                                move |a: &[$t], b: &[$t], c: &[$t], o: &mut [f32], _: bool| slope_degrees_row(a, b, c, o, alg, ew, ns);
                            process(rows, nd, dst_nd, edges, &Kernel { f, multi: None::<WindowFn<$t>>, row: Some(row) })
                        } else {
                            process(rows, nd, dst_nd, edges, &single(move |w: &[$t; 9]| slope(w, alg, ew, ns, true)))
                        }
                    }
                    DemProduct::Aspect if geodesic => {
                        let (alg, inv_ew, inv_ns) = (o.gradient, 1.0 / ew, -1.0 / ns);
                        process(rows, nd, dst_nd, edges, &single(move |w: &[$t; 9]| aspect_scaled(w, alg, inv_ew, inv_ns, azimuth, dst_nd)))
                    }
                    DemProduct::Aspect => {
                        let alg = o.gradient;
                        let f = move |w: &[$t; 9]| aspect(w, alg, azimuth, dst_nd);
                        process(
                            rows,
                            nd,
                            dst_nd,
                            edges,
                            &guarded(
                                f,
                                #[inline(always)]
                                move |w: &[$t; 9]| aspect_fast(w, alg, azimuth, dst_nd),
                            ),
                        )
                    }
                    DemProduct::Tri if o.tri == TriAlg::Wilson => process(rows, nd, dst_nd, edges, &single(tri_wilson::<$t>)),
                    DemProduct::Tri => process(rows, nd, dst_nd, edges, &single(tri_riley::<$t>)),
                    DemProduct::Tpi => process(rows, nd, dst_nd, edges, &single(tpi::<$t>)),
                    DemProduct::Roughness => process(rows, nd, dst_nd, edges, &single(roughness::<$t>)),
                }
            }};
        }
        match band {
            Band::Int(v, nd) => run!(i32, v, *nd),
            Band::Float(v, nd) => run!(f32, v, *nd),
        }
    }
}

/// Estimates the uncompressed byte size (`width * height * dtype_bytes`) of a terrain product
/// without reading or computing pixels, validating options and source metadata as [`dem`] does.
pub fn planned_output_bytes(ds: &RasterDataset, product: DemProduct, o: &DemOptions) -> Result<u128> {
    let t = Terrain::new(ds, product, o)?;
    Ok((t.width as u128) * (t.height as u128) * (t.out_type.size_bytes() as u128))
}

/// Estimates the uncompressed byte size (`width * height * bands`) of a `color-relief` output
/// without reading or computing pixels, validating band bounds as [`color_relief`] does.
pub fn planned_color_relief_output_bytes(ds: &RasterDataset, o: &DemOptions) -> Result<u128> {
    if o.band == 0 || o.band > ds.raster.bands {
        return Err(Error::InvalidArgument(format!("unable to fetch band #{}", o.band)));
    }
    let nbands = if o.alpha { 4u128 } else { 3u128 };
    Ok((ds.raster.cols as u128) * (ds.raster.rows as u128) * nbands)
}

/// Computes a terrain product of a DEM band, as `gdaldem` does.
pub fn dem(ds: &RasterDataset, product: DemProduct, o: &DemOptions) -> Result<RasterDataset> {
    let t = Terrain::new(ds, product, o)?;
    let h = ds.raster.rows;
    let data = {
        let band = read_band(ds, o.band)?;
        t.compute(&band, 0..h, 0..h)
    };
    let mut out = t.header(ds)?;
    out.raster.data = data;
    Ok(out)
}

/// Computes a terrain product of a DEM band and writes it to `path`, as `gdaldem` does, reading
/// the DEM and writing a GeoTIFF output a strip of rows at a time: neither is held whole (other
/// formats are written whole). The values are those of [`dem`].
///
/// A DEM that is also the output (`path` is the file `src` reads) is read whole first, so that
/// writing does not truncate it; [`DemOptions::max_memory_mib`] is then refused.
///
/// ```no_run
/// use terrio::ops::dem::{DemOptions, DemProduct, dem_to_path};
///
/// let mut src = terrio::open_raster_lazy("dem.tif")?;
/// dem_to_path(&mut src, DemProduct::Hillshade, &DemOptions::default(), "hillshade.tif", &Default::default())?;
/// # Ok::<(), terrio::Error>(())
/// ```
pub fn dem_to_path(
    src: &mut crate::LazyRaster,
    product: DemProduct,
    o: &DemOptions,
    path: &str,
    options: &crate::RasterWriteOptions,
) -> Result<()> {
    o.validate()?;
    let mut options = options.clone();
    src.keep_source_mask(&mut options, path);
    let options = &options;
    if overwrites_input(src, o, path)? {
        return crate::write_raster_dataset(&dem(&src.read()?, product, o)?, path, options);
    }
    let out_bytes = if product == DemProduct::Hillshade { 1 } else { 4 };
    let rows = strip_rows(src, o, out_bytes);
    dem_in_strips(src, product, o, path, options, rows)
}

/// Whether `path` is the file `src` reads, which is then read whole first instead of in strips:
/// a memory budget, which could not be honored, is refused.
fn overwrites_input(src: &crate::LazyRaster, o: &DemOptions, path: &str) -> Result<bool> {
    let overwrites = super::strips::overwrites(path, &src.input_paths()?);
    if overwrites && o.max_memory_mib.is_some() {
        return Err(Error::InvalidArgument(
            "max_memory_mib does not apply to an output that is also the input, which is read whole".into(),
        ));
    }
    Ok(overwrites)
}

/// The rows of the strips of a DEM read a strip at a time, `row` bytes in flight per row: as many
/// as `max_memory_mib` holds, at least one, whole rows of the input's blocks when they fit; without
/// a budget, about 64 MiB of input values, less under a memory limit ([`super::strips::strip_rows`]).
fn budget_rows(src: &crate::LazyRaster, max_memory_mib: Option<f64>, row: usize) -> usize {
    let block = src.block_size().map(|b| b.1);
    let Some(mib) = max_memory_mib else {
        return super::strips::strip_rows(src.width(), 1, src.data_type().size_bytes().max(4), block);
    };
    let rows = ((mib * 1048576.0) as usize / row.max(1)).max(1);
    match block.filter(|b| *b > 1 && rows >= *b) {
        Some(b) => rows / b * b,
        None => rows,
    }
}

/// The rows of the strips a DEM operation written a strip at a time processes, for an output of
/// `out_bytes` bytes per pixel (all bands): as many rows as `max_memory_mib` holds (see
/// [`budget_rows`]). About three strips of input values (read ahead, read, worked on) and three of
/// output (computed, queued, being written) are in flight, with the `f64` values of one strip (8
/// bytes a pixel) and its 4-byte copy in [`read_band`].
fn strip_rows(src: &crate::LazyRaster, o: &DemOptions, out_bytes: usize) -> usize {
    let value = src.data_type().size_bytes().max(4);
    budget_rows(src, o.max_memory_mib, src.width().max(1) * (3 * value + 8 + 4 + 3 * out_bytes))
}

/// Computes a terrain product of a DEM band from a [`LazyRaster`](crate::LazyRaster) without
/// writing to disk, reading only the selected band a strip of rows at a time into the output
/// [`RasterDataset`]. The values are those of [`dem`].
pub fn dem_lazy(src: &mut crate::LazyRaster, product: DemProduct, o: &DemOptions) -> Result<RasterDataset> {
    o.validate()?;
    let header = src.header();
    if header.raster.cols == 0 || header.raster.rows == 0 {
        return dem(&header, product, o);
    }
    let out_bytes = if product == DemProduct::Hillshade { 1 } else { 4 };
    let rows = strip_rows(src, o, out_bytes);
    let t = Terrain::new(&header, product, o)?;
    let mut out = super::strips::StripWriter::in_memory(&t.header(&header)?)?;
    write_dem_strips(src, &t, o.band, &mut out, rows)?;
    out.into_dataset()
}

/// [`dem_to_path`] in strips of `rows` rows.
fn dem_in_strips(
    src: &mut crate::LazyRaster,
    product: DemProduct,
    o: &DemOptions,
    path: &str,
    options: &crate::RasterWriteOptions,
    rows: usize,
) -> Result<()> {
    let header = src.header();
    let t = Terrain::new(&header, product, o)?;
    let mut out = super::strips::StripWriter::create(&t.header(&header)?, path, options)?;
    write_dem_strips(src, &t, o.band, &mut out, rows)?;
    out.finish()
}

fn write_dem_strips(
    src: &mut crate::LazyRaster,
    t: &Terrain,
    band: usize,
    out: &mut super::strips::StripWriter,
    rows: usize,
) -> Result<()> {
    let (w, h) = (t.width, t.height);
    let read = crate::WindowOptions { bands: vec![band], ..Default::default() };
    // Rows `y0..y1` of strip `i`, read with a row more on each side, for the 3×3 window.
    let span = |i: usize| {
        let (y0, y1) = (i * rows, ((i + 1) * rows).min(h));
        (y0, y1, y0.saturating_sub(1), (y1 + 1).min(h))
    };
    super::strips::pipelined(
        h.div_ceil(rows),
        |i| {
            let (_, _, s0, s1) = span(i);
            src.read_window(crate::Window::new(0, s0, w, s1 - s0), &read)
        },
        |i, strip| {
            let (y0, y1, s0, s1) = span(i);
            out.write(t.compute(&read_band(&strip, 1)?, s0..s1, y0..y1), y1 - y0)
        },
    )
}

/// GDAL's conversion of a `Float32` value to a byte: NaN becomes 0, others are rounded half up
/// and clamped.
fn float_to_byte(v: f32) -> f64 {
    if v.is_nan() { 0.0 } else { ((v + 0.5).clamp(0.0, 255.0) as u8) as f64 }
}

/// Shaded relief of a DEM band (`gdaldem hillshade`).
pub fn hillshade(ds: &RasterDataset, o: &DemOptions) -> Result<RasterDataset> {
    dem(ds, DemProduct::Hillshade, o)
}

/// Slope of a DEM band (`gdaldem slope`).
pub fn slope_map(ds: &RasterDataset, o: &DemOptions) -> Result<RasterDataset> {
    dem(ds, DemProduct::Slope, o)
}

/// Aspect of a DEM band (`gdaldem aspect`).
pub fn aspect_map(ds: &RasterDataset, o: &DemOptions) -> Result<RasterDataset> {
    dem(ds, DemProduct::Aspect, o)
}

/// One entry of a color file: a value and its color.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorEntry {
    /// The value (NaN for a NaN nodata value).
    pub value: f64,
    /// Red.
    pub r: i32,
    /// Green.
    pub g: i32,
    /// Blue.
    pub b: i32,
    /// Alpha.
    pub a: i32,
}

/// A color file, parsed as `gdaldem color-relief` parses it: lines of `value R G B [A]` or
/// `value colorname [A]`, where the value may be `nv` (the nodata value) or a percentage of the
/// band's range, and separators are spaces, tabs, commas or colons. GMT `.cpt` files (with a
/// `COLOR_MODEL = RGB` comment) are read too.
#[derive(Debug, Clone, PartialEq)]
pub struct ColorMap {
    /// The entries, in file order.
    pub entries: Vec<ColorEntry>,
}

impl ColorMap {
    /// Parses a color file's text for a band, whose nodata value resolves `nv` and whose range
    /// resolves percentages: `range` when given (GDAL uses the statistics cached in the
    /// dataset's `.aux.xml`, see [`pam_statistics`]), otherwise the band's minimum and maximum.
    pub fn parse(text: &str, ds: &RasterDataset, band: usize, range: Option<(f64, f64)>) -> Result<Self> {
        Self::parse_with(text, ds.band_nodata(band), range, || band_range(ds, band))
    }

    /// [`ColorMap::parse`] for a DEM read by window: percentages, when there are some and no
    /// `range` is given, are of the band's range read a strip of rows at a time (a pass over the
    /// band before it is colored), the strips taking about `max_memory_mib` MiB (as
    /// [`DemOptions::max_memory_mib`]).
    pub fn parse_lazy(
        text: &str,
        src: &mut crate::LazyRaster,
        band: usize,
        range: Option<(f64, f64)>,
        max_memory_mib: Option<f64>,
    ) -> Result<Self> {
        if max_memory_mib.is_some_and(|m| m.is_nan() || m <= 0.0) {
            return Err(Error::InvalidArgument("invalid max_memory_mib".into()));
        }
        let nodata = src.header().band_nodata(band);
        Self::parse_with(text, nodata, range, || lazy_band_range(src, band, max_memory_mib))
    }

    fn parse_with(
        text: &str,
        nodata: Option<f64>,
        range: Option<(f64, f64)>,
        band_range: impl FnOnce() -> Result<(f64, f64)>,
    ) -> Result<Self> {
        let mut band_range = Some(band_range);
        let mut range = range;
        let mut entries = Vec::new();
        let mut gmt = false;
        for line in text.split(['\n', '\r']) {
            if line.starts_with('#') && line.contains("COLOR_MODEL") {
                if !line.contains("COLOR_MODEL = RGB") {
                    return Err(Error::InvalidArgument("only COLOR_MODEL = RGB is supported".into()));
                }
                gmt = true;
            }
            if line.is_empty() || line.starts_with('#') || line.starts_with('/') {
                continue;
            }
            let t: Vec<&str> = line.split([' ', ',', '\t', ':']).filter(|s| !s.is_empty()).collect();
            if gmt && t.len() == 8 {
                for k in [0, 4] {
                    entries.push(ColorEntry { value: atof(t[k]), r: atoi(t[k + 1]), g: atoi(t[k + 2]), b: atoi(t[k + 3]), a: 255 });
                }
            } else if gmt && t.len() == 4 {
                if t[0].eq_ignore_ascii_case("N")
                    && let Some(nd) = nodata
                {
                    entries.push(ColorEntry { value: nd, r: atoi(t[1]), g: atoi(t[2]), b: atoi(t[3]), a: 255 });
                }
            } else if !gmt && t.len() >= 2 {
                let value = if t[0].eq_ignore_ascii_case("nv") {
                    match nodata {
                        Some(nd) => nd,
                        None => continue,
                    }
                } else if t[0].len() > 1 && t[0].ends_with('%') {
                    let pct = atof(t[0]) / 100.0;
                    if !(0.0..=1.0).contains(&pct) {
                        return Err(Error::InvalidArgument(format!("wrong value for a percentage: {}", t[0])));
                    }
                    let (lo, hi) = match range {
                        Some(r) => r,
                        None => *range.insert(band_range.take().expect("computed once")()?),
                    };
                    lo + pct * (hi - lo)
                } else {
                    atof(t[0])
                };
                let entry = if t.len() >= 4 {
                    ColorEntry { value, r: atoi(t[1]), g: atoi(t[2]), b: atoi(t[3]), a: if t.len() >= 5 { atoi(t[4]) } else { 255 } }
                } else {
                    let (r, g, b) = named_color(t[1]).ok_or_else(|| Error::InvalidArgument(format!("unknown color: {}", t[1])))?;
                    ColorEntry { value, r, g, b, a: if t.len() >= 3 { atoi(t[2]) } else { 255 } }
                };
                entries.push(entry);
            }
        }
        if entries.is_empty() {
            return Err(Error::InvalidArgument("no color association found in the color file".into()));
        }
        Ok(Self { entries })
    }
}

/// The minimum and maximum of a band cached in a GDAL `.aux.xml` file next to a dataset
/// (`STATISTICS_MINIMUM` and `STATISTICS_MAXIMUM`), as `gdaldem` uses them for percentages.
pub fn pam_statistics(path: &str, band: usize) -> Option<(f64, f64)> {
    let xml = std::fs::read_to_string(format!("{path}.aux.xml")).ok()?;
    let start = xml.find(&format!("<PAMRasterBand band=\"{band}\""))?;
    let block = &xml[start..];
    let block = &block[..block.find("</PAMRasterBand>").unwrap_or(block.len())];
    let value = |key: &str| -> Option<f64> {
        let tag = format!("<MDI key=\"{key}\">");
        let i = block.find(&tag)? + tag.len();
        let rest = &block[i..];
        rest[..rest.find('<')?].trim().parse().ok()
    };
    Some((value("STATISTICS_MINIMUM")?, value("STATISTICS_MAXIMUM")?))
}

/// The minimum and maximum of a band's valid values.
fn band_range(ds: &RasterDataset, band: usize) -> Result<(f64, f64)> {
    if band == 0 || band > ds.raster.bands {
        return Err(Error::InvalidArgument(format!("unable to fetch band #{band}")));
    }
    let nodata = ds.band_nodata(band);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in super::band_f64(&ds.raster, band - 1) {
        if v.is_nan() || nodata.is_some_and(|nd| super::is_nodata(v, nd)) {
            continue;
        }
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if lo > hi {
        return Err(Error::InvalidArgument("the band has no valid value to compute percentages from".into()));
    }
    Ok((lo, hi))
}

/// The minimum and maximum of the valid values of a band read by window, a strip of rows at a
/// time: as many rows as `max_memory_mib` holds of the values read and their `f64` copy.
fn lazy_band_range(src: &mut crate::LazyRaster, band: usize, max_memory_mib: Option<f64>) -> Result<(f64, f64)> {
    if band == 0 || band > src.band_count() {
        return Err(Error::InvalidArgument(format!("unable to fetch band #{band}")));
    }
    let header = src.header();
    let nodata = header.band_nodata(band);
    let (w, h) = (src.width(), src.height());
    let rows = budget_rows(src, max_memory_mib, w.max(1) * (src.data_type().size_bytes() + 8));
    let read = crate::WindowOptions { bands: vec![band], ..Default::default() };
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for y in (0..h).step_by(rows.max(1)) {
        let strip = src.read_window(crate::Window::new(0, y, w, rows.min(h - y)), &read)?;
        for v in super::band_f64(&strip.raster, 0) {
            if v.is_nan() || nodata.is_some_and(|nd| super::is_nodata(v, nd)) {
                continue;
            }
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo > hi {
        return Err(Error::InvalidArgument("the band has no valid value to compute percentages from".into()));
    }
    Ok((lo, hi))
}

/// GDAL's named colors.
fn named_color(name: &str) -> Option<(i32, i32, i32)> {
    const COLORS: [(&str, f32, f32, f32); 16] = [
        ("white", 1.00, 1.00, 1.00),
        ("black", 0.00, 0.00, 0.00),
        ("red", 1.00, 0.00, 0.00),
        ("green", 0.00, 1.00, 0.00),
        ("blue", 0.00, 0.00, 1.00),
        ("yellow", 1.00, 1.00, 0.00),
        ("magenta", 1.00, 0.00, 1.00),
        ("cyan", 0.00, 1.00, 1.00),
        ("aqua", 0.00, 0.75, 0.75),
        ("grey", 0.75, 0.75, 0.75),
        ("gray", 0.75, 0.75, 0.75),
        ("orange", 1.00, 0.50, 0.00),
        ("brown", 0.75, 0.50, 0.25),
        ("purple", 0.50, 0.00, 1.00),
        ("violet", 0.50, 0.00, 1.00),
        ("indigo", 0.00, 0.50, 1.00),
    ];
    COLORS
        .iter()
        .find(|c| c.0.eq_ignore_ascii_case(name))
        .map(|c| ((255.0f32 * c.1) as i32, (255.0f32 * c.2) as i32, (255.0f32 * c.3) as i32))
}

/// C's `atof()`: the longest numeric prefix, 0 when there is none.
pub(crate) fn atof(s: &str) -> f64 {
    let s = s.trim_start();
    let lower = s.to_ascii_lowercase();
    let unsigned = lower.trim_start_matches(['+', '-']);
    let neg = lower.starts_with('-');
    for (word, v) in [("infinity", f64::INFINITY), ("inf", f64::INFINITY), ("nan", f64::NAN)] {
        if unsigned.starts_with(word) && lower.len() - unsigned.len() <= 1 {
            return if neg { -v } else { v };
        }
    }
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let digits_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i == digits_start || &s[digits_start..i] == "." {
        return 0.0;
    }
    let mantissa_end = i;
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut k = i + 1;
        if k < b.len() && (b[k] == b'+' || b[k] == b'-') {
            k += 1;
        }
        let exp_digits = k;
        while k < b.len() && b[k].is_ascii_digit() {
            k += 1;
        }
        if k > exp_digits {
            i = k;
        }
    }
    s[..i].parse().or_else(|_| s[..mantissa_end].parse()).unwrap_or(0.0)
}

/// C's `atoi()`: the leading integer, 0 when there is none.
pub(crate) fn atoi(s: &str) -> i32 {
    let s = s.trim_start();
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    s[..i].parse::<i64>().map(|v| v as i32).unwrap_or(0)
}

/// Sorts the entries and adjusts duplicates and the neighbours of the nodata value, as
/// `GDALColorReliefProcessColors()` does.
fn process_colors(c: &mut Vec<ColorEntry>, nodata: Option<f64>, mode: ColorSelection) {
    let cmp = |a: &ColorEntry, b: &ColorEntry| {
        let less = |a: &ColorEntry, b: &ColorEntry| (a.value.is_nan() && !b.value.is_nan()) || a.value < b.value;
        if less(a, b) {
            std::cmp::Ordering::Less
        } else if less(b, a) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    };
    c.sort_by(cmp);
    let initial = c.len();
    let mut repeated = 0usize;
    for i in 1..initial {
        let (prev, cur) = (c[i - 1], c[i]);
        if mode != ColorSelection::Exact && nodata.is_some_and(|nd| cur.value == nd) {
            let v = cur.value.next_down();
            if v > prev.value {
                c.push(ColorEntry { value: v, ..prev });
            }
        } else if mode != ColorSelection::Exact && nodata.is_some_and(|nd| prev.value == nd) {
            let v = prev.value.next_up();
            if v < cur.value {
                c.push(ColorEntry { value: v, ..cur });
            }
        } else if repeated == 0 && cur.value == prev.value {
            repeated = i;
        } else if repeated != 0 && cur.value != prev.value {
            let (total, left) = if repeated >= 2 {
                let lower = c[repeated - 2];
                (cur.value - lower.value, prev.value - lower.value)
            } else {
                (cur.value - prev.value, 0.0)
            };
            let count = i - repeated + 1;
            if total > prev.value.abs() * count as f64 * f64::EPSILON {
                let mut m = 0.5 - count as f64 * left / total;
                for e in &mut c[repeated - 1..i] {
                    e.value += (prev.value.abs() * m) * f64::EPSILON;
                    m += 1.0;
                }
            }
            repeated = 0;
        }
    }
    if c.len() != initial {
        c.sort_by(cmp);
    }
}

/// `GDALColorReliefGetRGBA()`: the color of a value.
fn rgba(c: &[ColorEntry], v: f64, mode: ColorSelection) -> [i32; 4] {
    let col = |e: &ColorEntry| [e.r, e.g, e.b, e.a];
    if c.is_empty() {
        return [0; 4];
    }
    let mut lower = 0;
    if c[0].value.is_nan() {
        if v.is_nan() || c.len() == 1 {
            // In GDAL 3.12.2 / 3.13.3's GDALColorReliefGetRGBA (apps/gdaldem_lib.cpp), `size_t`
            // bounds `lower = 1, upper = 0` wrap on `upper - lower` in the first iteration; the
            // NaN comparison at `mid = 0` is false and resets `lower = 0`, after which the loop
            // exits with `idx = upper + 1 == nColorAssociation`, returning `[0; 4]` for Exact and
            // `pasColorAssociation[0]` otherwise.
            return if !v.is_nan() && mode == ColorSelection::Exact { [0; 4] } else { col(&c[0]) };
        }
        lower = 1;
    }
    let mut upper = c.len() - 1;
    let i = loop {
        let mid = (lower + upper) / 2;
        if upper - lower <= 1 {
            break if v <= c[lower].value {
                lower
            } else if v <= c[upper].value {
                upper
            } else {
                upper + 1
            };
        } else if c[mid].value >= v {
            upper = mid;
        } else {
            lower = mid;
        }
    };
    if i == 0 {
        return if mode == ColorSelection::Exact && c[0].value != v { [0; 4] } else { col(&c[0]) };
    }
    if i == c.len() {
        return if mode == ColorSelection::Exact && c[i - 1].value != v { [0; 4] } else { col(&c[i - 1]) };
    }
    if c[i - 1].value == v {
        return col(&c[i - 1]);
    }
    if c[i].value == v {
        return col(&c[i]);
    }
    if mode == ColorSelection::Exact {
        return [0; 4];
    }
    if mode == ColorSelection::Nearest && c[i - 1].value != v {
        let k = if v - c[i - 1].value < c[i].value - v { i - 1 } else { i };
        return col(&c[k]);
    }
    if c[i - 1].value.is_nan() {
        return col(&c[i]);
    }
    let ratio = (v - c[i - 1].value) / (c[i].value - c[i - 1].value);
    let lerp = |a: i32, b: i32| ((0.5 + a as f64 + ratio * (b - a) as f64) as i32).clamp(0, 255);
    let (a, b) = (col(&c[i - 1]), col(&c[i]));
    [lerp(a[0], b[0]), lerp(a[1], b[1]), lerp(a[2], b[2]), lerp(a[3], b[3])]
}

/// The color relief of a DEM band as a virtual raster (`gdaldem color-relief -of VRT`): three
/// Byte bands (four with `alpha`), each a `ComplexSource` of the band with a lookup table from
/// the color map, as GDAL builds them. `src_path` is the DEM's path, written in the VRT (relative
/// to `vrt_path`'s directory when the DEM is below it); `ds` is the DEM read from it.
///
/// GDAL reads the pixels of such a VRT by interpolating its lookup tables, which differs from
/// [`color_relief`] by rounding only (and not at all with exact or nearest color entries).
pub fn color_relief_vrt(
    ds: &RasterDataset,
    src_path: &str,
    colors: &ColorMap,
    o: &DemOptions,
    vrt_path: Option<&str>,
) -> Result<super::vrt::VrtDataset> {
    use super::vrt::{VrtBand, VrtDataset, VrtSource};
    no_geodesic_color(o)?;
    // The VRT is written over the DEM it reads from: that would destroy the DEM, so it is refused.
    if vrt_path.is_some_and(|p| super::strips::overwrites(p, &[src_path.to_string()])) {
        return Err(Error::InvalidArgument("a VRT output cannot replace the DEM it is built from".into()));
    }
    let r = &ds.raster;
    if o.band == 0 || o.band > r.bands {
        return Err(Error::InvalidArgument(format!("unable to fetch band #{}", o.band)));
    }
    let mut c = colors.entries.clone();
    if c.is_empty() {
        return Err(Error::InvalidArgument("the color map is empty".into()));
    }
    process_colors(&mut c, ds.band_nodata(o.band), o.color_selection);
    let vrt_dir = vrt_path.and_then(|p| std::path::Path::new(p).parent());
    let (filename, relative_to_vrt) = super::mosaic::source_path(src_path, vrt_dir);
    let (w, h) = (r.cols as f64, r.rows as f64);
    let nbands = if o.alpha { 4 } else { 3 };
    let bands = (0..nbands)
        .map(|band| {
            let component = |e: &ColorEntry| f64::from([e.r, e.g, e.b, e.a][band]);
            // GDALGenerateVRTColorRelief(): each entry, with the midpoints between entries for
            // the nearest entry and zero just around them for exact entries.
            let mut lut = Vec::new();
            for (i, e) in c.iter().enumerate() {
                if i > 0 && o.color_selection == ColorSelection::Nearest && e.value != c[i - 1].value.next_up() {
                    let mid = (e.value + c[i - 1].value) / 2.0;
                    lut.push((mid.next_down(), component(&c[i - 1])));
                    lut.push((mid, component(e)));
                } else {
                    if o.color_selection == ColorSelection::Exact {
                        lut.push((e.value.next_down(), 0.0));
                    }
                    lut.push((e.value, component(e)));
                }
                if o.color_selection == ColorSelection::Exact {
                    lut.push((e.value.next_up(), 0.0));
                }
            }
            let source = VrtSource {
                filename: filename.clone(),
                relative_to_vrt,
                band: o.band,
                src_rect: [0.0, 0.0, w, h],
                dst_rect: [0.0, 0.0, w, h],
                complex: true,
                nodata: None,
                scale: None,
                lut: Some(lut),
                resampling: super::Resampling::Nearest,
                properties: Some((r.cols, r.rows, r.data_type)),
            };
            let interp = ["Red", "Green", "Blue", "Alpha"][band];
            VrtBand {
                data_type: DataType::U8,
                nodata: None,
                description: None,
                color_interp: Some(interp.into()),
                scale: None,
                offset: None,
                sources: vec![source],
            }
        })
        .collect();
    let crs = ds.crs();
    Ok(VrtDataset {
        width: r.cols,
        height: r.rows,
        geo_transform: Some(ds.geo_transform()),
        srs: (!crs.is_unknown()).then_some(crs),
        bands,
    })
}

/// A color map set up to color a DEM band as `gdaldem color-relief` does.
struct Relief {
    entries: Vec<ColorEntry>,
    mode: ColorSelection,
    nbands: usize,
    data_type: DataType,
    /// The colors of every value of Byte, Int16 and UInt16 bands, which are read as integers.
    cache: Option<Vec<[i32; 4]>>,
}

impl Relief {
    /// `ds` is only read for its metadata.
    fn new(ds: &RasterDataset, colors: &ColorMap, o: &DemOptions) -> Result<Self> {
        let r = &ds.raster;
        if o.band == 0 || o.band > r.bands {
            return Err(Error::InvalidArgument(format!("unable to fetch band #{}", o.band)));
        }
        let mut c = colors.entries.clone();
        if c.is_empty() {
            return Err(Error::InvalidArgument("the color map is empty".into()));
        }
        process_colors(&mut c, ds.band_nodata(o.band), o.color_selection);
        // Byte, Int16 and UInt16 are read as integers, the other types as Float32.
        let exact = matches!(r.data_type, DataType::U8 | DataType::I16 | DataType::U16);
        let cache: Option<Vec<[i32; 4]>> = exact.then(|| {
            let offset = if r.data_type == DataType::I16 { 32768 } else { 0 };
            let len = if r.data_type == DataType::U8 { 256 } else { 65536 };
            (0..len).map(|i| rgba(&c, (i - offset) as f64, o.color_selection)).collect()
        });
        Ok(Self { entries: c, mode: o.color_selection, nbands: if o.alpha { 4 } else { 3 }, data_type: r.data_type, cache })
    }

    /// The colors of the values of a band, as Byte bands, band after band.
    fn colors(&self, band: &super::BandView) -> RasterData {
        self.colors_range(band, 0, band.len())
    }

    /// The colors of pixels `start..start + n` of a band, as Byte bands, band after band.
    fn colors_range(&self, band: &super::BandView, start: usize, n: usize) -> RasterData {
        let offset = if self.data_type == DataType::I16 { 32768 } else { 0 };
        let color = |v: f64| match &self.cache {
            Some(table) => table[(v as i64 + offset) as usize],
            None => rgba(&self.entries, v as f32 as f64, self.mode),
        };
        let mut out = vec![0u8; n * self.nbands];
        if n == 0 {
            return RasterData::U8(out);
        }
        let (first, rest) = out.split_at_mut(n);
        let mut planes: Vec<&mut [u8]> = vec![first];
        let mut rest = rest;
        for _ in 1..self.nbands {
            let (p, r) = rest.split_at_mut(n);
            planes.push(p);
            rest = r;
        }
        // In chunks of pixels, in parallel: every band of a chunk at once.
        let len = crate::par::chunk_len(n, 1 << 16);
        let mut chunks: Vec<Vec<&mut [u8]>> = Vec::new();
        let mut planes: Vec<std::slice::ChunksMut<'_, u8>> = planes.into_iter().map(|p| p.chunks_mut(len)).collect();
        while let Some(first) = planes[0].next() {
            let mut c = vec![first];
            for p in planes.iter_mut().skip(1) {
                c.extend(p.next());
            }
            chunks.push(c);
        }
        crate::par::for_each_owned(chunks, |k, mut bands| {
            for i in 0..bands[0].len() {
                let px = color(band.get(start + k * len + i));
                for (b, out) in bands.iter_mut().enumerate() {
                    out[i] = px[b] as u8;
                }
            }
        });
        RasterData::U8(out)
    }
}

/// Colors a DEM band with a color map (`gdaldem color-relief`): three Byte bands (four with
/// `alpha`), without nodata.
pub fn color_relief(ds: &RasterDataset, colors: &ColorMap, o: &DemOptions) -> Result<RasterDataset> {
    no_geodesic_color(o)?;
    color_relief_of(ds, colors, o)
}

/// Color relief does not depend on the pixel size: [`DemOptions::geodesic_scale`] is refused
/// rather than ignored.
fn no_geodesic_color(o: &DemOptions) -> Result<()> {
    if o.geodesic_scale {
        return Err(Error::InvalidArgument(
            "geodesic_scale applies to hillshade, slope, aspect and shaded relief, not color relief".into(),
        ));
    }
    Ok(())
}

/// [`color_relief`], whatever `o.geodesic_scale` (which [`shaded_relief`] gives its hillshade).
fn color_relief_of(ds: &RasterDataset, colors: &ColorMap, o: &DemOptions) -> Result<RasterDataset> {
    let relief = Relief::new(ds, colors, o)?;
    let r = &ds.raster;
    super::north_up(&Grid::of(r))?;
    let data = relief.colors(&super::BandView::of(r, o.band - 1));
    Ok(super::build_raster_data(Grid::of(r), data, relief.nbands, None, &ds.crs())?.unreferenced_as(ds))
}

/// Colors a DEM band with a color map as [`color_relief`] does and writes the result to `path`,
/// reading the DEM and writing a GeoTIFF output a strip of rows at a time: neither is held whole
/// (other formats are written whole). The values are those of [`color_relief`]. A DEM that is
/// also the output is read whole first, and [`DemOptions::max_memory_mib`] is then refused.
///
/// ```no_run
/// use terrio::ops::dem::{ColorMap, DemOptions, color_relief_to_path};
///
/// let mut src = terrio::open_raster_lazy("dem.tif")?;
/// let colors = ColorMap::parse_lazy("0 0 0 255\n1000 255 255 255\nnv 0 0 0 0", &mut src, 1, None, None)?;
/// let o = DemOptions { alpha: true, ..Default::default() };
/// color_relief_to_path(&mut src, &colors, &o, "relief.tif", &Default::default())?;
/// # Ok::<(), terrio::Error>(())
/// ```
pub fn color_relief_to_path(
    src: &mut crate::LazyRaster,
    colors: &ColorMap,
    o: &DemOptions,
    path: &str,
    options: &crate::RasterWriteOptions,
) -> Result<()> {
    o.validate()?;
    no_geodesic_color(o)?;
    let mut options = options.clone();
    src.keep_source_mask(&mut options, path);
    let options = &options;
    if overwrites_input(src, o, path)? {
        return crate::write_raster_dataset(&color_relief(&src.read()?, colors, o)?, path, options);
    }
    let rows = strip_rows(src, o, if o.alpha { 4 } else { 3 });
    color_relief_in_strips(src, colors, o, path, options, rows)
}

/// Colors a DEM band from a [`LazyRaster`](crate::LazyRaster) without writing to disk, reading
/// only the selected band a strip of rows at a time into the output [`RasterDataset`]. The values
/// are those of [`color_relief`].
pub fn color_relief_lazy(src: &mut crate::LazyRaster, colors: &ColorMap, o: &DemOptions) -> Result<RasterDataset> {
    if o.max_memory_mib.is_some_and(|m| m.is_nan() || m <= 0.0) {
        return Err(Error::InvalidArgument("invalid max_memory_mib".into()));
    }
    let header = src.header();
    if header.raster.cols == 0 || header.raster.rows == 0 {
        return color_relief(&header, colors, o);
    }
    let rows = strip_rows(src, o, if o.alpha { 4 } else { 3 });
    let relief = Relief::new(&header, colors, o)?;
    let grid = Grid::of(&header.raster);
    super::north_up(&grid)?;
    let out_header = super::raster_header(grid, DataType::U8, relief.nbands, None, &header.crs())?.unreferenced_as(&header);
    let mut out = super::strips::StripWriter::in_memory(&out_header)?;
    write_color_relief_strips(src, &relief, o.band, header.raster.cols, header.raster.rows, &mut out, rows)?;
    out.into_dataset()
}

/// [`color_relief_to_path`] in strips of `rows` rows.
fn color_relief_in_strips(
    src: &mut crate::LazyRaster,
    colors: &ColorMap,
    o: &DemOptions,
    path: &str,
    options: &crate::RasterWriteOptions,
    rows: usize,
) -> Result<()> {
    let header = src.header();
    let relief = Relief::new(&header, colors, o)?;
    let grid = Grid::of(&header.raster);
    super::north_up(&grid)?;
    let out_header = super::raster_header(grid, DataType::U8, relief.nbands, None, &header.crs())?.unreferenced_as(&header);
    let mut out = super::strips::StripWriter::create(&out_header, path, options)?;
    write_color_relief_strips(src, &relief, o.band, header.raster.cols, header.raster.rows, &mut out, rows)?;
    out.finish()
}

fn write_color_relief_strips(
    src: &mut crate::LazyRaster,
    relief: &Relief,
    band: usize,
    w: usize,
    h: usize,
    out: &mut super::strips::StripWriter,
    rows: usize,
) -> Result<()> {
    let read = crate::WindowOptions { bands: vec![band], ..Default::default() };
    super::strips::pipelined(
        h.div_ceil(rows),
        |i| {
            let (y0, y1) = (i * rows, ((i + 1) * rows).min(h));
            src.read_window(crate::Window::new(0, y0, w, y1 - y0), &read)
        },
        |_, strip| out.write(relief.colors(&super::BandView::of(&strip.raster, 0)), strip.raster.rows),
    )
}

/// How [`shaded_relief`] darkens a color relief with a hillshade.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HillshadeBlend {
    /// How much the hillshade darkens the colors, from 0 (not at all) to 1: each color component
    /// is multiplied by `1 - strength * (1 - shade / 255)`.
    pub strength: f64,
}

impl Default for HillshadeBlend {
    fn default() -> Self {
        Self { strength: 0.6 }
    }
}

impl HillshadeBlend {
    fn validate(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.strength) {
            return Err(Error::InvalidArgument(format!("invalid hillshade strength {} (0 to 1)", self.strength)));
        }
        Ok(())
    }

    /// Darkens rows of a color relief (`relief`: Byte bands, band after band, the alpha band last
    /// when `alpha`) with a hillshade of the same rows (`shade`: Byte, 0 for nodata). Pixels that
    /// are transparent or without a hillshade keep their colors, so that the color carried under
    /// alpha 0 (the color file's `nv` entry) is not darkened: averaged into overviews, a darkened
    /// one would draw a dark fringe along the raster's edge. The arithmetic is in `f32`, the
    /// product truncated to a byte, as NumPy computes
    /// `(rgb.astype(float32) * (1 - s * (1 - shade / 255))).clip(0, 255).astype(uint8)`.
    fn apply(&self, relief: &mut [u8], shade: &[u8], alpha: bool) {
        let n = shade.len();
        let s = self.strength as f32;
        let (rgb, rest) = relief.split_at_mut(3 * n);
        let a: Option<&[u8]> = alpha.then(|| &rest[..n]);
        let factor = |i: usize| -> Option<f32> {
            let shade = shade[i];
            (shade > 0 && a.is_none_or(|a| a[i] > 0)).then(|| 1.0f32 - s * (1.0f32 - shade as f32 / 255.0f32))
        };
        let (r, gb) = rgb.split_at_mut(n);
        let (g, b) = gb.split_at_mut(n);
        let len = crate::par::chunk_len(n, 1 << 16).max(1);
        let chunks: Vec<_> = r.chunks_mut(len).zip(g.chunks_mut(len).zip(b.chunks_mut(len))).collect();
        crate::par::for_each_owned(chunks, |k, (r, (g, b))| {
            for i in 0..r.len() {
                if let Some(f) = factor(k * len + i) {
                    for c in [&mut r[i], &mut g[i], &mut b[i]] {
                        *c = (*c as f32 * f).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        });
    }
}

/// A color relief darkened by a hillshade, in one pass: the color relief of [`color_relief`]
/// (three Byte bands, four with `o.alpha`) multiplied by the hillshade of [`hillshade`] with the
/// same options (multidirectional, `z`, scales, `compute_edges`...), as [`HillshadeBlend`]
/// describes. Transparent pixels and pixels without a hillshade keep their colors.
pub fn shaded_relief(ds: &RasterDataset, colors: &ColorMap, o: &DemOptions, blend: &HillshadeBlend) -> Result<RasterDataset> {
    blend.validate()?;
    let mut relief = color_relief_of(ds, colors, o)?;
    let shade = dem(ds, DemProduct::Hillshade, o)?;
    let (RasterData::U8(rgb), RasterData::U8(s)) = (&mut relief.raster.data, &shade.raster.data) else {
        return Err(Error::InvalidData("expected Byte bands".into()));
    };
    blend.apply(rgb, s, o.alpha);
    Ok(relief)
}

/// [`shaded_relief`] of a DEM read by window, written to `path` a strip of rows at a time:
/// neither the DEM nor the output is held whole (other formats than GeoTIFF are written whole).
/// The values are those of [`shaded_relief`]. A DEM that is also the output is read whole first.
pub fn shaded_relief_to_path(
    src: &mut crate::LazyRaster,
    colors: &ColorMap,
    o: &DemOptions,
    blend: &HillshadeBlend,
    path: &str,
    options: &crate::RasterWriteOptions,
) -> Result<()> {
    o.validate()?;
    blend.validate()?;
    if overwrites_input(src, o, path)? {
        return crate::write_raster_dataset(&shaded_relief(&src.read()?, colors, o, blend)?, path, options);
    }
    let rows = strip_rows(src, o, if o.alpha { 5 } else { 4 });
    shaded_relief_in_strips(src, colors, o, blend, path, options, rows)
}

/// [`shaded_relief_to_path`] in strips of `rows` rows.
fn shaded_relief_in_strips(
    src: &mut crate::LazyRaster,
    colors: &ColorMap,
    o: &DemOptions,
    blend: &HillshadeBlend,
    path: &str,
    options: &crate::RasterWriteOptions,
    rows: usize,
) -> Result<()> {
    let header = src.header();
    let relief = Relief::new(&header, colors, o)?;
    let t = Terrain::new(&header, DemProduct::Hillshade, o)?;
    let grid = Grid::of(&header.raster);
    super::north_up(&grid)?;
    let out_header = super::raster_header(grid, DataType::U8, relief.nbands, None, &header.crs())?;
    let mut out = super::strips::StripWriter::create(&out_header, path, options)?;
    let (w, h) = (t.width, t.height);
    let read = crate::WindowOptions { bands: vec![o.band], ..Default::default() };
    // Rows `y0..y1` of strip `i`, read with a row more on each side, for the hillshade's window.
    let span = |i: usize| {
        let (y0, y1) = (i * rows, ((i + 1) * rows).min(h));
        (y0, y1, y0.saturating_sub(1), (y1 + 1).min(h))
    };
    super::strips::pipelined(
        h.div_ceil(rows),
        |i| {
            let (_, _, s0, s1) = span(i);
            src.read_window(crate::Window::new(0, s0, w, s1 - s0), &read)
        },
        |i, strip| {
            let (y0, y1, s0, s1) = span(i);
            let RasterData::U8(shade) = t.compute(&read_band(&strip, 1)?, s0..s1, y0..y1) else {
                return Err(Error::InvalidData("expected a Byte hillshade".into()));
            };
            // The strip's own rows, without the extra ones.
            let n = w * (y1 - y0);
            let view = super::BandView::of(&strip.raster, 0);
            let colors = relief.colors_range(&view, (y0 - s0) * w, n);
            let RasterData::U8(mut rgba) = colors else { return Err(Error::InvalidData("expected Byte colors".into())) };
            blend.apply(&mut rgba, &shade, o.alpha);
            out.write(RasterData::U8(rgba), y1 - y0)
        },
    )?;
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::Grid;
    use crate::ops::build_raster;

    fn dem_ds(values: Vec<f64>, w: usize, h: usize, dt: DataType, nodata: Option<f64>, res: f64) -> RasterDataset {
        let grid = Grid { width: w, height: h, geo_transform: [0.0, res, 0.0, h as f64 * res, 0.0, -res] };
        build_raster(grid, vec![values], dt, nodata, &crate::crs::SpatialRef::default(), super::super::convert_value).unwrap()
    }

    #[test]
    fn shading_parse_accepts_each_variant_case_insensitively() {
        assert_eq!(Shading::parse("standard").unwrap(), Shading::Standard);
        assert_eq!(Shading::parse("Combined").unwrap(), Shading::Combined);
        assert_eq!(Shading::parse("MultiDirectional").unwrap(), Shading::MultiDirectional);
        assert_eq!(Shading::parse("IGOR").unwrap(), Shading::Igor);
    }

    #[test]
    fn shading_parse_rejects_unknown_name_listing_valid_names() {
        let Err(Error::InvalidArgument(m)) = Shading::parse("bogus") else { panic!("expected InvalidArgument") };
        for n in ["bogus", "Standard", "Combined", "MultiDirectional", "Igor"] {
            assert!(m.contains(n), "{m}");
        }
    }

    fn plane(w: usize, h: usize) -> Vec<f64> {
        (0..h).flat_map(|r| (0..w).map(move |c| (c as f64) * 10.0 + (r as f64) * 5.0)).collect()
    }

    /// Every product computed a few rows at a time, written as a GeoTIFF and in another format,
    /// is the product of the whole band.
    #[test]
    fn strips_give_the_whole_band_values() {
        let dir = tempfile::tempdir().unwrap();
        let values: Vec<f64> = (0..13 * 11).map(|i| ((i * 37 % 101) as f64) * 3.5 - 40.0).collect();
        let mut v = values.clone();
        v[20] = -9999.0;
        v[13 * 10 + 4] = -9999.0;
        for (dt, nodata) in [(DataType::F32, Some(-9999.0)), (DataType::I16, None)] {
            let ds = dem_ds(v.clone(), 13, 11, dt, nodata, 10.0);
            let input = dir.path().join("dem.tif");
            crate::write_raster_dataset(&ds, input.to_str().unwrap(), &Default::default()).unwrap();
            let products =
                [DemProduct::Hillshade, DemProduct::Slope, DemProduct::Aspect, DemProduct::Tri, DemProduct::Tpi, DemProduct::Roughness];
            for (product, edges) in products.iter().flat_map(|p| [(*p, false), (*p, true)]) {
                let o = DemOptions { compute_edges: edges, ..Default::default() };
                let whole = dem(&ds, product, &o).unwrap();
                for (rows, ext) in [(1, "tif"), (2, "tif"), (4, "tif"), (11, "tif"), (3, "asc")] {
                    let out = dir.path().join(format!("out.{ext}"));
                    let mut src = crate::open_raster_lazy(input.to_str().unwrap()).unwrap();
                    dem_in_strips(&mut src, product, &o, out.to_str().unwrap(), &Default::default(), rows).unwrap();
                    let back = crate::open_raster(out.to_str().unwrap()).unwrap();
                    let (a, b) = (super::super::band_f64(&whole.raster, 0), super::super::band_f64(&back.raster, 0));
                    assert_eq!(a, b, "{dt:?} {product:?} edges {edges} rows {rows} {ext}");
                    assert_eq!(back.nodata(), whole.nodata());
                }
            }
        }
    }

    /// A color relief computed a few rows at a time, written as a GeoTIFF and in another format,
    /// is the color relief of the whole band: band types read as integers (through the lookup
    /// table) and as floats, nodata (`nv`) with alpha, percentages of the band's range read by
    /// window, and every color selection.
    #[test]
    fn color_relief_strips_give_the_whole_band_colors() {
        let dir = tempfile::tempdir().unwrap();
        let mut v: Vec<f64> = (0..17 * 13).map(|i| ((i * 37 % 101) as f64) * 3.5 - 40.0).collect();
        v[20] = -9999.0;
        v[17 * 12 + 4] = -9999.0;
        let text = "-40 0 0 255
50% 0 255 0 200
100 255 0 0
100% white
nv 10 20 30 0
";
        for (dt, nodata) in [(DataType::F32, Some(-9999.0)), (DataType::I16, Some(-9999.0)), (DataType::F64, None), (DataType::U8, None)] {
            let values: Vec<f64> = if dt == DataType::U8 { v.iter().map(|x| x.clamp(0.0, 255.0)).collect() } else { v.clone() };
            let ds = dem_ds(values, 17, 13, dt, nodata, 10.0);
            let input = dir.path().join("dem.tif");
            crate::write_raster_dataset(&ds, input.to_str().unwrap(), &Default::default()).unwrap();
            let map = ColorMap::parse(text, &ds, 1, None).unwrap();
            let mut lazy = crate::open_raster_lazy(input.to_str().unwrap()).unwrap();
            assert_eq!(ColorMap::parse_lazy(text, &mut lazy, 1, None, None).unwrap(), map, "{dt:?}");
            // A row at a time.
            assert_eq!(ColorMap::parse_lazy(text, &mut lazy, 1, None, Some(1e-9)).unwrap(), map, "{dt:?}");
            assert!(ColorMap::parse_lazy(text, &mut lazy, 1, None, Some(0.0)).is_err());
            for (alpha, mode) in [(true, ColorSelection::Interpolate), (false, ColorSelection::Nearest), (true, ColorSelection::Exact)] {
                let o = DemOptions { alpha, color_selection: mode, ..Default::default() };
                let whole = color_relief(&ds, &map, &o).unwrap();
                for (rows, ext) in [(1, "tif"), (2, "tif"), (5, "tif"), (13, "tif"), (3, "png")] {
                    let out = dir.path().join(format!("relief.{ext}"));
                    let mut src = crate::open_raster_lazy(input.to_str().unwrap()).unwrap();
                    color_relief_in_strips(&mut src, &map, &o, out.to_str().unwrap(), &Default::default(), rows).unwrap();
                    let back = crate::open_raster(out.to_str().unwrap()).unwrap();
                    assert_eq!(back.raster.bands, whole.raster.bands);
                    assert_eq!(
                        back.raster.data.to_f64_vec(),
                        whole.raster.data.to_f64_vec(),
                        "{dt:?} alpha {alpha} {mode:?} rows {rows} {ext}"
                    );
                    assert_eq!(back.geo_transform(), whole.geo_transform());
                    assert_eq!(back.nodata(), whole.nodata());
                }
            }
        }
    }

    /// A memory budget sets the strip height only: tiny budgets (a row per strip), and the
    /// output written over the DEM it reads (read whole first) give the same values.
    #[test]
    fn memory_budgets_and_overwrites_keep_the_values() {
        let dir = tempfile::tempdir().unwrap();
        let v: Vec<f64> = (0..40 * 30).map(|i| ((i * 53 % 211) as f64) * 1.5).collect();
        let ds = dem_ds(v, 40, 30, DataType::F32, None, 5.0);
        let input = dir.path().join("dem.tif");
        let input = input.to_str().unwrap();
        crate::write_raster_dataset(&ds, input, &Default::default()).unwrap();
        let mut src = crate::open_raster_lazy(input).unwrap();
        assert_eq!(strip_rows(&src, &DemOptions { max_memory_mib: Some(1e-9), ..Default::default() }, 4), 1);
        assert!(strip_rows(&src, &DemOptions { max_memory_mib: Some(1.0), ..Default::default() }, 4) > 30);
        // Without a budget, the strips dem_to_path has always used.
        assert_eq!(strip_rows(&src, &DemOptions::default(), 1), crate::ops::strips::strip_rows(40, 1, 4, src.block_size().map(|b| b.1)));
        assert!(
            dem_to_path(
                &mut src,
                DemProduct::Slope,
                &DemOptions { max_memory_mib: Some(0.0), ..Default::default() },
                "x.tif",
                &Default::default()
            )
            .is_err()
        );
        for budget in [None, Some(1e-9), Some(0.002)] {
            let o = DemOptions {
                compute_edges: true,
                shading: Shading::MultiDirectional,
                max_memory_mib: budget,
                alpha: true,
                ..Default::default()
            };
            let out = dir.path().join("out.tif");
            let out = out.to_str().unwrap();
            dem_to_path(&mut src, DemProduct::Hillshade, &o, out, &Default::default()).unwrap();
            assert_eq!(
                crate::open_raster(out).unwrap().raster.data.to_f64_vec(),
                dem(&ds, DemProduct::Hillshade, &o).unwrap().raster.data.to_f64_vec(),
                "{budget:?}"
            );
            let map = ColorMap::parse(
                "0 0 0 0
300 255 255 255",
                &ds,
                1,
                None,
            )
            .unwrap();
            color_relief_to_path(&mut src, &map, &o, out, &Default::default()).unwrap();
            assert_eq!(
                crate::open_raster(out).unwrap().raster.data.to_f64_vec(),
                color_relief(&ds, &map, &o).unwrap().raster.data.to_f64_vec(),
                "{budget:?}"
            );
        }
        // Over its own input.
        let copy = dir.path().join("copy.tif");
        let copy = copy.to_str().unwrap();
        std::fs::copy(input, copy).unwrap();
        let mut src = crate::open_raster_lazy(copy).unwrap();
        // A budget cannot apply to a DEM read whole: refused, before the output is written.
        let budget = DemOptions { max_memory_mib: Some(64.0), ..Default::default() };
        assert!(dem_to_path(&mut src, DemProduct::Slope, &budget, copy, &Default::default()).is_err());
        let map = ColorMap::parse_lazy(
            "0 0 0 0
300 255 255 255",
            &mut src,
            1,
            None,
            None,
        )
        .unwrap();
        assert!(color_relief_to_path(&mut src, &map, &budget, copy, &Default::default()).is_err());
        assert!(shaded_relief_to_path(&mut src, &map, &budget, &HillshadeBlend::default(), copy, &Default::default()).is_err());
        dem_to_path(&mut src, DemProduct::Slope, &DemOptions::default(), copy, &Default::default()).unwrap();
        drop(src);
        assert_eq!(
            crate::open_raster(copy).unwrap().raster.data.to_f64_vec(),
            dem(&ds, DemProduct::Slope, &DemOptions::default()).unwrap().raster.data.to_f64_vec()
        );
    }

    /// The shaded relief is the color relief darkened by the hillshade as ras2cng's NumPy step
    /// computes it (`rgb * (1 - s * (1 - shade / 255))` in float32, truncated, where alpha and the
    /// hillshade are not 0); transparent pixels keep the `nv` color; strips give the same values.
    #[test]
    fn shaded_relief_is_the_blend_of_relief_and_hillshade() {
        let dir = tempfile::tempdir().unwrap();
        let mut v: Vec<f64> = (0..23 * 19).map(|i| ((i * 37 % 101) as f64) * 3.5 + ((i / 23) as f64) * 9.0).collect();
        for i in [0, 50, 51, 23 * 18 + 22, 200] {
            v[i] = -9999.0;
        }
        let ds = dem_ds(v, 23, 19, DataType::F32, Some(-9999.0), 10.0);
        let input = dir.path().join("dem.tif");
        let input = input.to_str().unwrap();
        crate::write_raster_dataset(&ds, input, &Default::default()).unwrap();
        let map = ColorMap::parse("0 10 200 30\n300 250 120 20\n600 255 255 255\nnv 10 200 30 0", &ds, 1, None).unwrap();
        for (alpha, edges, strength) in [(true, true, 0.6), (false, true, 1.0), (true, false, 0.25)] {
            let o = DemOptions { alpha, compute_edges: edges, shading: Shading::MultiDirectional, ..Default::default() };
            let blend = HillshadeBlend { strength };
            let relief = color_relief(&ds, &map, &o).unwrap().raster.data.to_f64_vec();
            let shade = dem(&ds, DemProduct::Hillshade, &o).unwrap().raster.data.to_f64_vec();
            let n = shade.len();
            let mut expected = relief.clone();
            for i in 0..n {
                let visible = !alpha || relief[3 * n + i] > 0.0;
                if visible && shade[i] > 0.0 {
                    let f = 1.0f32 - strength as f32 * (1.0f32 - shade[i] as f32 / 255.0f32);
                    for b in 0..3 {
                        expected[b * n + i] = (relief[b * n + i] as f32 * f).clamp(0.0, 255.0) as u8 as f64;
                    }
                }
            }
            let whole = shaded_relief(&ds, &map, &o, &blend).unwrap();
            assert_eq!(whole.raster.data.to_f64_vec(), expected, "alpha {alpha} edges {edges}");
            if alpha {
                // A nodata pixel: transparent, with the `nv` color, not darkened.
                assert_eq!([0, 1, 2, 3].map(|b| whole.raster.get(b, 0, 0)), [10.0, 200.0, 30.0, 0.0]);
            }
            for rows in [1, 2, 7, 19] {
                let out = dir.path().join("shaded.tif");
                let mut src = crate::open_raster_lazy(input).unwrap();
                shaded_relief_in_strips(&mut src, &map, &o, &blend, out.to_str().unwrap(), &Default::default(), rows).unwrap();
                let back = crate::open_raster(out.to_str().unwrap()).unwrap();
                assert_eq!(back.raster.data.to_f64_vec(), expected, "alpha {alpha} edges {edges} rows {rows}");
            }
        }
        assert!(shaded_relief(&ds, &map, &DemOptions::default(), &HillshadeBlend { strength: 1.5 }).is_err());
    }

    #[test]
    fn a_vrt_cannot_replace_its_dem() {
        let dir = tempfile::tempdir().unwrap();
        let v: Vec<f64> = (0..40 * 30).map(|i| ((i * 53 % 211) as f64) * 1.5).collect();
        let ds = dem_ds(v, 40, 30, DataType::F32, None, 5.0);
        let input = dir.path().join("dem.tif");
        let input = input.to_str().unwrap();
        crate::write_raster_dataset(&ds, input, &Default::default()).unwrap();
        let map = ColorMap::parse("0 0 0 0\n300 255 255 255", &ds, 1, None).unwrap();
        let o = DemOptions::default();
        assert!(color_relief_vrt(&ds, input, &map, &o, Some(input)).is_err());
        #[cfg(unix)]
        {
            let link = dir.path().join("link.tif");
            std::fs::hard_link(input, &link).unwrap();
            assert!(color_relief_vrt(&ds, input, &map, &o, link.to_str()).is_err());
        }
        // The DEM is unchanged by the refusals.
        assert_eq!(crate::open_raster(input).unwrap().raster.data.to_f64_vec(), ds.raster.data.to_f64_vec());
        // A VRT beside the DEM is written.
        let vrt = dir.path().join("relief.vrt");
        let vrt = vrt.to_str().unwrap();
        color_relief_vrt(&ds, input, &map, &o, Some(vrt)).unwrap().write(vrt).unwrap();
        assert!(std::fs::read_to_string(vrt).unwrap().starts_with("<VRTDataset"));
    }

    #[test]
    fn gradients_of_rotated_grids_are_refused() {
        let mut ds = dem_ds(plane(6, 5), 6, 5, DataType::F32, None, 10.0);
        ds.set_geo_transform([0.0, 0.0, 10.0, 0.0, 10.0, 0.0]);
        for product in [DemProduct::Hillshade, DemProduct::Slope, DemProduct::Aspect] {
            assert!(matches!(dem(&ds, product, &DemOptions::default()), Err(Error::Unsupported(_))), "{product:?}");
        }
        // Window statistics don't use the pixel size, and keep the rotated geotransform.
        let tri = dem(&ds, DemProduct::Tri, &DemOptions::default()).unwrap();
        assert_eq!(tri.geo_transform(), [0.0, 0.0, 10.0, 0.0, 10.0, 0.0]);
    }

    /// Captured from GDAL 3.13.3 on this Float32 3x3 source, without SIMD columns.
    #[test]
    fn float32_terrain_matches_gdal_golden_values() {
        let ds = dem_ds(vec![942.315, 946.702, 951.43, 945.132, 943.95, 959.37, 948.15, 954.318, 960.01], 3, 3, DataType::F32, None, 3.5);
        let options = DemOptions { kernel_version: super::super::warp::KernelVersion::Gdal313, ..Default::default() };
        let slope = slope_map(&ds, &options).unwrap();
        // One ULP allows platform libm rounding in atan; benchmark gates stay exact.
        let bits = (slope.raster.get(0, 1, 1) as f32).to_bits();
        assert!(bits.abs_diff(1115697630) <= 1, "slope differs from GDAL 3.13.3 by more than one ULP");
        let hillshade = hillshade(&ds, &options).unwrap();
        assert_eq!(hillshade.raster.get(0, 1, 1), 236.0);
    }

    /// Pseudo-random values in `0..1`, without a dependency.
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn fast_angles_round_as_libm() {
        let mut seed = 7;
        let mut u: Vec<f64> = (0..200_000).map(|i| lcg(&mut seed) * [1e-3, 0.5, 3.0, 100.0][i % 4]).collect();
        for b in [0.4375f64, 0.6875, 1.1875, 2.4375] {
            u.extend([b, f64::from_bits(b.to_bits() - 1), f64::from_bits(b.to_bits() + 1)]);
        }
        let specials = [0.0, 1e-300, 1e-12, 2f64.powi(-27), 1e20, 2f64.powi(66), f64::INFINITY, f64::NAN];
        u.extend(specials);
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        let mut redone = 0;
        for &x in &u {
            let (v, redo) = f32_near(fdlibm_atan_nonneg(x) * R2D);
            redone += redo as usize;
            assert!(redo || same(v, (x.atan() * R2D) as f32), "atan({x})");
        }
        // Pairs of every sign, axis and ratio.
        let mut pairs: Vec<(f64, f64)> =
            (0..200_000).map(|i| ((lcg(&mut seed) - 0.5) * 500.0, (lcg(&mut seed) - 0.5) * [1e-6, 1.0, 500.0, 1e8][i % 4])).collect();
        for a in specials.into_iter().chain([1.0, 3.5]) {
            for b in specials.into_iter().chain([1.0, 3.5]) {
                pairs.extend([(a, b), (-a, b), (a, -b), (-a, -b)]);
            }
        }
        for &(y, x) in &pairs {
            let (v, redo) = f32_near(atan2_approx(y, x) / D2R);
            redone += redo as usize;
            assert!(redo || same(v, (y.atan2(x) / D2R) as f32), "atan2({y}, {x})");
        }
        assert!(redone < (u.len() + pairs.len()) / 1000, "{redone} recomputed");
    }

    #[test]
    fn fast_hillshades_round_as_libm() {
        let mut seed = 11;
        let gt = [0.0, 30.0, 0.0, 0.0, 0.0, -30.0];
        let (mut redone, mut n) = (0, 0);
        for alg in [GradientAlg::Horn, GradientAlg::ZevenbergenThorne] {
            for (az, alt, z) in [(315.0, 45.0, 1.0), (100.0, 20.0, 3.0), (0.0, 89.0, 0.1), (270.0, 1.0, 10.0)] {
                let o = DemOptions { gradient: alg, azimuth: az, altitude: alt, z, ..DemOptions::default() };
                let hs = HillshadeParams::new(&gt, &o, 1.0, 1.0);
                for i in 0..50_000 {
                    let scale = [0.0, 1.0, 30.0, 1000.0][i % 4];
                    let w: [f32; 9] = std::array::from_fn(|_| (lcg(&mut seed) * scale) as f32);
                    for (fast, exact, what) in
                        [(hs.combined_fast(&w), hs.combined(&w), "combined"), (hs.igor_fast(&w), hs.igor(&w), "igor")]
                    {
                        n += 1;
                        redone += fast.1 as usize;
                        assert!(
                            fast.1 || fast.0.to_bits() == exact.to_bits(),
                            "{what} {alg:?} {az} {alt} {z} {w:?}: {} vs {exact}",
                            fast.0
                        );
                    }
                }
            }
        }
        assert!(redone < n / 100, "{redone} of {n} recomputed");
    }

    /// Runs `k` over a `w` × `h` band, as one chunk of rows.
    fn run_kernel<T: Px, F, M, R>(src: &[T], w: usize, h: usize, nodata: Option<T>, edges: bool, k: &Kernel<F, M, R>) -> Vec<f32>
    where
        F: Fn(&[T; 9]) -> f32 + Sync,
        M: Fn(&[T; 9]) -> f32 + Sync,
        R: Fn(&[T], &[T], &[T], &mut [f32], bool) + Sync,
    {
        process(Rows { src, width: w, height: h, src_rows: 0..h, out_rows: 0..h }, nodata, -9999.0, edges, k)
    }

    /// `f` one window at a time, without a row version.
    fn scalar<T, F: Fn(&[T; 9]) -> f32>(f: F) -> Kernel<F, WindowFn<T>, RowFn<T>> {
        Kernel { f, multi: None, row: None }
    }

    /// Asserts [`single`]'s row path gives `f`'s values, with and without the edges.
    fn rows_match_scalar<T: Px, F: Fn(&[T; 9]) -> f32 + Copy + Sync>(src: &[T], w: usize, h: usize, nodata: Option<T>, what: &str, f: F) {
        rows_match_guarded(src, w, h, nodata, what, f, move |v: &[T; 9]| (f(v), false));
    }

    /// Asserts [`guarded`]'s row path gives `f`'s values, with and without the edges.
    fn rows_match_guarded<T: Px, F, G>(src: &[T], w: usize, h: usize, nodata: Option<T>, what: &str, f: F, fast: G)
    where
        F: Fn(&[T; 9]) -> f32 + Copy + Sync,
        G: Fn(&[T; 9]) -> (f32, bool) + Copy + Sync,
    {
        for edges in [false, true] {
            let fast = run_kernel(src, w, h, nodata, edges, &guarded(f, fast));
            let slow = run_kernel(src, w, h, nodata, edges, &scalar(f));
            let bad = fast.iter().zip(&slow).position(|(a, b)| a.to_bits() != b.to_bits());
            assert!(bad.is_none(), "{what}, edges {edges}: pixel {bad:?}: {} vs {}", fast[bad.unwrap()], slow[bad.unwrap()]);
        }
    }

    /// Every algorithm [`single`] runs, row path against the scalar kernel.
    fn every_single_kernel<T: Px>(src: &[T], w: usize, h: usize, nodata: Option<T>, what: &str) {
        let gt = [0.0, 30.0, 0.0, 0.0, 0.0, -30.0];
        for alg in [GradientAlg::Horn, GradientAlg::ZevenbergenThorne] {
            let what = format!("{what} {alg:?}");
            let o = DemOptions { gradient: alg, azimuth: 100.0, altitude: 30.0, z: 3.0, ..DemOptions::default() };
            let (hs, md, f32t) = (
                HillshadeParams::new(&gt, &o, 1.0, 1.0),
                MultiDirectionalParams::new(&gt, &o, 1.0, 1.0),
                Float32Terrain::new(&gt, &o, 1.0, 1.0),
            );
            rows_match_scalar(src, w, h, nodata, &format!("{what} standard"), move |v: &[T; 9]| hs.standard(v));
            rows_match_scalar(src, w, h, nodata, &format!("{what} combined"), move |v: &[T; 9]| hs.combined(v));
            rows_match_scalar(src, w, h, nodata, &format!("{what} igor"), move |v: &[T; 9]| hs.igor(v));
            rows_match_guarded(
                src,
                w,
                h,
                nodata,
                &format!("{what} fast combined"),
                move |v: &[T; 9]| hs.combined(v),
                move |v: &[T; 9]| hs.combined_fast(v),
            );
            rows_match_guarded(
                src,
                w,
                h,
                nodata,
                &format!("{what} fast igor"),
                move |v: &[T; 9]| hs.igor(v),
                move |v: &[T; 9]| hs.igor_fast(v),
            );
            for edges in [false, true] {
                let f = move |v: &[T; 9]| slope(v, alg, 30.0, -30.0, false);
                let row = move |a: &[T], b: &[T], c: &[T], o: &mut [f32], _: bool| slope_degrees_row(a, b, c, o, alg, 30.0, -30.0);
                let fast = run_kernel(src, w, h, nodata, edges, &Kernel { f, multi: None::<WindowFn<T>>, row: Some(row) });
                let slow = run_kernel(src, w, h, nodata, edges, &scalar(f));
                assert!(fast.iter().zip(&slow).all(|(a, b)| a.to_bits() == b.to_bits()), "{what} slope row, edges {edges}");
            }
            rows_match_scalar(src, w, h, nodata, &format!("{what} multidirectional"), move |v: &[T; 9]| md.shade(v));
            rows_match_scalar(src, w, h, nodata, &format!("{what} 3.13 hillshade"), move |v: &[T; 9]| f32t.shade(v, false));
            for percent in [false, true] {
                rows_match_scalar(src, w, h, nodata, &format!("{what} slope {percent}"), move |v: &[T; 9]| {
                    slope(v, alg, 30.0, -30.0, percent)
                });
                rows_match_scalar(src, w, h, nodata, &format!("{what} 3.13 slope {percent}"), move |v: &[T; 9]| {
                    slope_f32(v, alg, 30.0, -30.0, percent)
                });
            }
            for azimuth in [false, true] {
                let f = move |v: &[T; 9]| aspect(v, alg, azimuth, -9999.0);
                rows_match_scalar(src, w, h, nodata, &format!("{what} aspect {azimuth}"), f);
                rows_match_guarded(src, w, h, nodata, &format!("{what} fast aspect {azimuth}"), f, move |v: &[T; 9]| {
                    aspect_fast(v, alg, azimuth, -9999.0)
                });
            }
        }
        rows_match_scalar(src, w, h, nodata, &format!("{what} TRI Wilson"), tri_wilson::<T>);
        rows_match_scalar(src, w, h, nodata, &format!("{what} TRI Riley"), tri_riley::<T>);
        rows_match_scalar(src, w, h, nodata, &format!("{what} TPI"), tpi::<T>);
        rows_match_scalar(src, w, h, nodata, &format!("{what} roughness"), roughness::<T>);
    }

    #[test]
    fn single_kernel_rows_give_the_scalar_values() {
        let (w, h) = (53, 40);
        let mut seed = 5;
        let mut src: Vec<f32> = (0..w * h).map(|_| (lcg(&mut seed) * 500.0) as f32).collect();
        // Flat areas, and steps along one axis only (signed zero gradients).
        src[20 * w..23 * w].fill(7.0);
        for (i, v) in src[30 * w..33 * w].iter_mut().enumerate() {
            *v = (i % w) as f32;
        }
        src[33 * w..36 * w].fill(3.0);
        for r in 33..36 {
            src[r * w + 5..r * w + 40].iter_mut().for_each(|v| *v = r as f32);
        }
        let ints: Vec<i32> = src.iter().map(|&v| v as i32).collect();
        every_single_kernel(&src, w, h, None, "f32");
        every_single_kernel(&ints, w, h, None, "i32");
        for nodata in [f32::NAN, -9999.0] {
            let mut src = src.clone();
            for (i, v) in src.iter_mut().enumerate() {
                if (i / w) % 7 == 0 && lcg(&mut seed) < 0.05 {
                    *v = nodata;
                }
            }
            src[5 * w + 10..5 * w + 30].fill(nodata);
            if !nodata.is_nan() {
                // NaN beside a finite nodata value is a value: its windows stay on the row path.
                for i in [12 * w + 3, 25 * w + 40, 26 * w + 41, 38 * w + 52] {
                    src[i] = f32::NAN;
                }
            }
            every_single_kernel(&src, w, h, Some(nodata), &format!("f32 nodata {nodata}"));
            let ints: Vec<i32> = src.iter().map(|&v| if v.is_nan() { -9999 } else { v as i32 }).collect();
            every_single_kernel(&ints, w, h, Some(-9999), "i32 nodata");
        }
    }

    /// Rows too narrow for a group of 16 windows, or just wide enough for one: the row kernels'
    /// tails against the scalar kernel.
    #[test]
    fn narrow_rows_give_the_scalar_values() {
        let mut seed = 11;
        for w in [1, 2, 3, 17, 18, 19] {
            let h = 6;
            let mut src: Vec<f32> = (0..w * h).map(|_| (lcg(&mut seed) * 500.0) as f32).collect();
            every_single_kernel(&src, w, h, None, &format!("width {w}"));
            src[(h / 2) * w + w / 2] = f32::NAN;
            every_single_kernel(&src, w, h, Some(f32::NAN), &format!("width {w} nodata"));
        }
    }

    #[test]
    fn row_kernels_give_the_scalar_values_around_nodata() {
        let mut seed = 3;
        // Also rows too narrow for a group of 4 or 16 windows, or just wide enough for one.
        for ((w, h), nodata) in [(53, 40), (2, 9), (3, 9), (5, 9), (6, 9), (17, 9), (18, 9)]
            .into_iter()
            .flat_map(|size| [f32::NAN, -9999.0].map(|nd| (size, nd)))
        {
            let mut src: Vec<f32> = (0..w * h).map(|_| (lcg(&mut seed) * 500.0) as f32).collect();
            // Scattered nodata, a run, and rows without any.
            for (i, v) in src.iter_mut().enumerate() {
                if (i / w) % 7 == 0 && lcg(&mut seed) < 0.05 {
                    *v = nodata;
                }
            }
            src[5 * w + w / 5..5 * w + w * 3 / 5].fill(nodata);
            for edges in [false, true] {
                let hs = HillshadeParams::new(&[0.0, 30.0, 0.0, 0.0, 0.0, -30.0], &DemOptions::default(), 1.0, 1.0);
                let row = move |a: &[f32], b: &[f32], c: &[f32], o: &mut [f32], check: bool| same_res_row(&hs, a, b, c, o, check);
                let f = move |v: &[f32; 9]| hs.same_res(v);
                let fast = run_kernel(&src, w, h, Some(nodata), edges, &Kernel { f, multi: None::<WindowFn<f32>>, row: Some(row) });
                // GDAL's SSE formula, one pixel at a time, on rows without nodata.
                #[cfg(target_arch = "x86_64")]
                let multi = Some(move |v: &[f32; 9]| {
                    use std::arch::x86_64::{_mm_cvtss_f32, _mm_rsqrt_ss, _mm_set_ss};
                    let (x, y) = HillshadeParams::same_res_acc(v);
                    let num = hs.sin_alt_mul_254
                        + hs.sin_az_mul_cos_alt_mul_z_mul_254_mul_inv_res * x
                        + hs.cos_az_mul_cos_alt_mul_z_mul_254_mul_inv_res * y;
                    let b = 1.0 + hs.square_z_mul_square_inv_res * (x * x + y * y);
                    // SAFETY: SSE is part of the x86-64 baseline.
                    let r = unsafe { _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(b as f32))) } as f64;
                    let res = (num * (r * (1.5 - (b * 0.5) * (r * r)))) as f32 + 1.0;
                    if 1.0 > res { 1.0 } else { res }
                });
                #[cfg(not(target_arch = "x86_64"))]
                let multi = None::<WindowFn<f32>>;
                let scalar = run_kernel(&src, w, h, Some(nodata), edges, &Kernel { f, multi, row: None::<RowFn<f32>> });
                assert!(
                    fast.iter().zip(&scalar).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "hillshade width {w}, nodata {nodata}, edges {edges}"
                );
            }
        }
    }

    #[test]
    fn slope_of_a_plane() {
        let ds = dem_ds(plane(6, 5), 6, 5, DataType::F32, None, 10.0);
        let out = slope_map(&ds, &DemOptions::default()).unwrap();
        let v = out.raster.get(0, 2, 2);
        let expected = ((1.0f64 + 0.25).sqrt()).atan().to_degrees();
        assert!((v - expected).abs() < 1e-4, "{v} != {expected}");
        assert_eq!(out.raster.get(0, 0, 0), -9999.0);
        assert_eq!(out.nodata(), Some(-9999.0));
        let edges = slope_map(&ds, &DemOptions { compute_edges: true, ..Default::default() }).unwrap();
        // Corners repeat their column rather than extrapolating it, as in GDAL.
        assert!((edges.raster.get(0, 0, 1) - expected).abs() < 1e-4);
        assert!((edges.raster.get(0, 2, 0) - expected).abs() < 1e-4);
    }

    #[test]
    fn aspect_of_a_plane() {
        // Rising to the east: the slope faces west (270°).
        let ds = dem_ds(plane(5, 5).iter().enumerate().map(|(i, _)| (i % 5) as f64).collect(), 5, 5, DataType::I16, None, 1.0);
        let out = aspect_map(&ds, &DemOptions::default()).unwrap();
        assert_eq!(out.raster.get(0, 2, 2), 270.0);
        let trig = aspect_map(&ds, &DemOptions { trigonometric: true, ..Default::default() }).unwrap();
        assert_eq!(trig.raster.get(0, 2, 2), 180.0);
        let flat = dem_ds(vec![1.0; 25], 5, 5, DataType::I16, None, 1.0);
        assert_eq!(aspect_map(&flat, &DemOptions::default()).unwrap().raster.get(0, 2, 2), -9999.0);
        let zero = aspect_map(&flat, &DemOptions { zero_for_flat: true, ..Default::default() }).unwrap();
        assert_eq!(zero.raster.get(0, 2, 2), 0.0);
        assert_eq!(zero.nodata(), None);
    }

    #[test]
    fn nodata_neighbours() {
        let mut v = plane(5, 5);
        v[6] = -1.0;
        let ds = dem_ds(v, 5, 5, DataType::F32, Some(-1.0), 1.0);
        let out = dem(&ds, DemProduct::Roughness, &DemOptions::default()).unwrap();
        assert_eq!(out.raster.get(0, 2, 2), -9999.0);
        assert_ne!(out.raster.get(0, 2, 3), -9999.0);
        let edges = dem(&ds, DemProduct::Roughness, &DemOptions { compute_edges: true, ..Default::default() }).unwrap();
        assert_ne!(edges.raster.get(0, 2, 2), -9999.0);
        assert_eq!(edges.raster.get(0, 1, 1), -9999.0);
    }

    #[test]
    fn tri_tpi() {
        let mut v = vec![0.0; 9];
        v[4] = 8.0;
        let ds = dem_ds(v, 3, 3, DataType::F32, None, 1.0);
        let o = DemOptions::default();
        assert_eq!(dem(&ds, DemProduct::Tpi, &o).unwrap().raster.get(0, 1, 1), 8.0);
        assert_eq!(dem(&ds, DemProduct::Tri, &DemOptions { tri: TriAlg::Wilson, ..o.clone() }).unwrap().raster.get(0, 1, 1), 8.0);
        let riley = dem(&ds, DemProduct::Tri, &o).unwrap().raster.get(0, 1, 1);
        assert!((riley - (8.0f64 * 64.0).sqrt()).abs() < 1e-4);
    }

    #[test]
    fn hillshade_flat_is_sin_alt() {
        let ds = dem_ds(vec![100.0; 36], 6, 6, DataType::F32, None, 30.0);
        let out = hillshade(&ds, &DemOptions::default()).unwrap();
        // 1 + 254 * sin(45°) = 180.6
        assert_eq!(out.raster.get(0, 2, 2), 181.0);
        assert_eq!(out.raster.get(0, 0, 0), 0.0);
        let md = hillshade(&ds, &DemOptions { shading: Shading::MultiDirectional, ..Default::default() }).unwrap();
        assert_eq!(md.raster.get(0, 2, 2), 181.0);
    }

    #[test]
    fn color_map_parsing() {
        let ds = dem_ds(vec![0.0, 50.0, 100.0, -1.0], 2, 2, DataType::F32, Some(-1.0), 1.0);
        let text = "# comment\n0% blue\n100 255,0,0\n50%:white:128\nnv 0 0 0 0\n";
        let m = ColorMap::parse(text, &ds, 1, None).unwrap();
        assert_eq!(m.entries.len(), 4);
        assert_eq!(m.entries[2], ColorEntry { value: 50.0, r: 255, g: 255, b: 255, a: 128 });
        let out = color_relief(&ds, &m, &DemOptions { alpha: true, ..Default::default() }).unwrap();
        assert_eq!(out.raster.bands, 4);
        assert_eq!(out.raster.get(0, 1, 1), 0.0);
        assert_eq!(out.raster.get(3, 1, 1), 0.0);
        assert_eq!(out.raster.get(2, 0, 0), 255.0);
        assert_eq!(out.raster.get(0, 1, 0), 255.0);
        assert_eq!(atof("12.5%"), 12.5);
        assert_eq!(atoi("12abc"), 12);

        // GDAL 3.13.3 DEMProcessing (MEM, nv 10 20 30 255) yields that RGBA at every pixel
        // in the default mode; exact mode gives transparent black at valid unmatched pixels.
        let nan_ds = dem_ds(vec![f64::NAN, 10.0, 20.0, 30.0], 2, 2, DataType::F32, Some(f64::NAN), 1.0);
        let nv_only = ColorMap::parse("nv 10 20 30 255\n", &nan_ds, 1, None).unwrap();
        let out_nv = color_relief(&nan_ds, &nv_only, &DemOptions { alpha: true, ..Default::default() }).unwrap();
        assert_eq!(out_nv.raster.get(0, 0, 0), 10.0);
        assert_eq!(out_nv.raster.get(0, 0, 1), 10.0);
        let out_exact =
            color_relief(&nan_ds, &nv_only, &DemOptions { alpha: true, color_selection: ColorSelection::Exact, ..Default::default() })
                .unwrap();
        assert_eq!(out_exact.raster.get(0, 0, 0), 10.0);
        assert_eq!(out_exact.raster.get(0, 0, 1), 0.0);
    }

    #[test]
    fn wkt_parameters() {
        let wkt = r#"GEOGCRS["NAD83",DATUM["North American Datum 1983",ELLIPSOID["GRS 1980",6378137,298.257222101,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],CS[ellipsoidal,2],ANGLEUNIT["degree",0.0174532925199433]]"#;
        assert_eq!(wkt_semi_major(wkt), Some(6378137.0));
        assert_eq!(wkt_unit(wkt, &["ANGLEUNIT[", "UNIT["]), Some(0.0174532925199433));
        let wkt1 = r#"GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],UNIT["degree",0.0174532925199433]]"#;
        assert_eq!(wkt_semi_major(wkt1), Some(6378137.0));
    }

    #[test]
    fn planned_dem_output_bytes_match_output_buffers() {
        let ds = dem_ds(vec![100.0; 24], 6, 4, DataType::F32, None, 30.0);
        let opts = DemOptions::default();

        let hs = dem(&ds, DemProduct::Hillshade, &opts).unwrap();
        let hs_actual = (hs.raster.cols * hs.raster.rows * hs.raster.bands * hs.raster.data_type.size_bytes()) as u128;
        assert_eq!(planned_output_bytes(&ds, DemProduct::Hillshade, &opts).unwrap(), hs_actual);
        assert_eq!(hs_actual, 24);

        let slp = dem(&ds, DemProduct::Slope, &opts).unwrap();
        let slp_actual = (slp.raster.cols * slp.raster.rows * slp.raster.bands * slp.raster.data_type.size_bytes()) as u128;
        assert_eq!(planned_output_bytes(&ds, DemProduct::Slope, &opts).unwrap(), slp_actual);
        assert_eq!(slp_actual, 96);

        let cmap = ColorMap::parse("0 0 0 0\n200 255 255 255\n", &ds, 1, None).unwrap();
        let rgb = color_relief(&ds, &cmap, &opts).unwrap();
        let rgb_actual = (rgb.raster.cols * rgb.raster.rows * rgb.raster.bands * rgb.raster.data_type.size_bytes()) as u128;
        assert_eq!(planned_color_relief_output_bytes(&ds, &opts).unwrap(), rgb_actual);
        assert_eq!(rgb_actual, 72);

        let alpha_opts = DemOptions { alpha: true, ..opts.clone() };
        let rgba = color_relief(&ds, &cmap, &alpha_opts).unwrap();
        let rgba_actual = (rgba.raster.cols * rgba.raster.rows * rgba.raster.bands * rgba.raster.data_type.size_bytes()) as u128;
        assert_eq!(planned_color_relief_output_bytes(&ds, &alpha_opts).unwrap(), rgba_actual);
        assert_eq!(rgba_actual, 96);

        // Terrain-only options like `z = 0` do not fail in-memory color-relief planning.
        let zero_z = DemOptions { z: 0.0, ..opts.clone() };
        assert_eq!(planned_color_relief_output_bytes(&ds, &zero_z).unwrap(), rgb_actual);
        assert_eq!(color_relief(&ds, &cmap, &zero_z).unwrap().raster.bands, 3);

        // Out-of-range band errors before returning a byte estimate.
        let bad_band = DemOptions { band: 2, ..opts };
        assert!(planned_output_bytes(&ds, DemProduct::Slope, &bad_band).is_err());
        assert!(planned_color_relief_output_bytes(&ds, &bad_band).is_err());
    }

    #[test]
    fn dem_lazy_and_color_relief_lazy_match_whole_raster_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.tif");
        let grid = Grid { width: 8, height: 10, geo_transform: [0.0, 30.0, 0.0, 300.0, 0.0, -30.0] };
        let b1: Vec<f64> = (0..80).map(|i| 100.0 + i as f64).collect();
        let b2: Vec<f64> = (0..80).map(|i| 50.0 + (i % 9) as f64 * 7.5 + (i / 8) as f64 * 3.0).collect();
        let whole = build_raster(
            grid,
            vec![b1, b2],
            DataType::F32,
            Some(-9999.0),
            &crate::crs::SpatialRef::from_epsg(3857).unwrap(),
            super::super::convert_value,
        )
        .unwrap();
        crate::write_raster_dataset(&whole, path.to_str().unwrap(), &Default::default()).unwrap();

        let opts = DemOptions { band: 2, max_memory_mib: Some(0.0001), z: 0.0, ..Default::default() };
        let slp_opts = DemOptions { band: 2, max_memory_mib: Some(0.0001), ..Default::default() };
        let mut lazy = crate::open_raster_lazy(path.to_str().unwrap()).unwrap();
        let slp_lazy = dem_lazy(&mut lazy, DemProduct::Slope, &slp_opts).unwrap();
        let slp_whole = dem(&whole, DemProduct::Slope, &slp_opts).unwrap();
        assert_eq!(slp_lazy.raster.data.data_type(), slp_whole.raster.data.data_type());
        assert!(slp_lazy.raster.data.to_f64_vec().iter().zip(slp_whole.raster.data.to_f64_vec()).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(slp_lazy.raster.cols, slp_whole.raster.cols);
        assert_eq!(slp_lazy.raster.rows, slp_whole.raster.rows);
        assert_eq!(slp_lazy.geo_transform(), slp_whole.geo_transform());
        assert_eq!(slp_lazy.crs().authority_code(), slp_whole.crs().authority_code());
        assert_eq!(slp_lazy.band_nodata(1), slp_whole.band_nodata(1));
        assert_eq!(slp_lazy.band_metadata, slp_whole.band_metadata);

        let cmap_lazy = ColorMap::parse_lazy("50 0 0 255\n150 255 255 0", &mut lazy, 2, None, None).unwrap();
        let cr_lazy = color_relief_lazy(&mut lazy, &cmap_lazy, &opts).unwrap();
        let cr_whole = color_relief(&whole, &cmap_lazy, &opts).unwrap();
        assert_eq!(cr_lazy.raster.data.to_f64_vec(), cr_whole.raster.data.to_f64_vec());
        assert_eq!(cr_lazy.raster.bands, 3);
        assert_eq!(cr_lazy.geo_transform(), cr_whole.geo_transform());
        assert_eq!(cr_lazy.crs().authority_code(), cr_whole.crs().authority_code());
        assert_eq!(cr_lazy.band_nodata(1), cr_whole.band_nodata(1));
        assert_eq!(cr_lazy.band_metadata, cr_whole.band_metadata);
    }

    #[test]
    fn check_options_apply_accepts_slope_percent_aliases() {
        for name in ["percent", "slope_percent", "slopePercent"] {
            assert!(check_options_apply(Some(DemProduct::Slope), &[(name, true)]).is_ok());
            let err = check_options_apply(Some(DemProduct::Aspect), &[(name, true)]).unwrap_err();
            assert!(err.to_string().contains(&format!("{name} applies to slope only")), "{err}");
        }
    }
}

/// [`DemOptions::geodesic_scale`] on metric ramps over 35°N–45°N in EPSG:4326, its refusals, and the
/// warning of the default single scale.
#[cfg(test)]
mod geodesic_tests {
    use super::*;
    use crate::crs::SpatialRef;
    use crate::ops::{Grid, build_raster};

    const A: f64 = 6_378_137.0;
    const F: f64 = 1.0 / 298.257_223_563;
    const RES: f64 = 0.05;
    const W: usize = 21;
    const H: usize = 200;
    /// The column at longitude 0, where an east-west ramp has no north-south gradient.
    const MID: usize = 10;
    const K: f64 = 0.1;

    fn radii(phi: f64) -> (f64, f64) {
        let e2 = F * (2.0 - F);
        let w = 1.0 - e2 * phi.sin().powi(2);
        (A / w.sqrt(), A * (1.0 - e2) / w.powf(1.5))
    }

    fn lat(r: usize) -> f64 {
        (45.0 - (r as f64 + 0.5) * RES).to_radians()
    }

    /// The meridian arc from 40°N to `phi`, in metres (Simpson's rule).
    fn arc(phi: f64) -> f64 {
        let (p0, n) = (40f64.to_radians(), 2000);
        let h = (phi - p0) / n as f64;
        let mut s = radii(p0).1 + radii(phi).1;
        for i in 1..n {
            s += radii(p0 + i as f64 * h).1 * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        s * h / 3.0
    }

    /// Elevations rising `K` metres a metre east (along each row's parallel, from longitude 0)
    /// and/or north (along the meridian, from 40°N).
    fn ramp(east: bool, north: bool) -> Vec<f64> {
        ramp_k(east, north, K)
    }

    /// [`ramp`] rising `k` metres a metre.
    fn ramp_k(east: bool, north: bool, k: f64) -> Vec<f64> {
        (0..H)
            .flat_map(|r| {
                let phi = lat(r);
                let (n, _) = radii(phi);
                let z_north = if north { k * arc(phi) } else { 0.0 };
                (0..W).map(move |c| {
                    let x = n * phi.cos() * ((c as f64 - MID as f64) * RES).to_radians();
                    z_north + if east { k * x } else { 0.0 }
                })
            })
            .collect()
    }

    fn geographic(values: Vec<f64>, srs: &SpatialRef, gt: [f64; 6], h: usize) -> RasterDataset {
        let grid = Grid { width: W, height: h, geo_transform: gt };
        build_raster(grid, vec![values], DataType::F32, None, srs, super::super::convert_value).unwrap()
    }

    fn mosaic(values: Vec<f64>) -> RasterDataset {
        geographic(values, &SpatialRef::from_epsg(4326).unwrap(), [-(MID as f64 + 0.5) * RES, RES, 0.0, 45.0, 0.0, -RES], H)
    }

    fn band(out: &RasterDataset) -> Vec<f64> {
        super::super::band_f64(&out.raster, 0)
    }

    fn geodesic() -> DemOptions {
        DemOptions { geodesic_scale: true, ..Default::default() }
    }

    /// The largest relative error of the slope's tangent at the middle column of the inner rows.
    fn worst_slope(out: &[f64], want: f64, percent: bool) -> f64 {
        (1..H - 1)
            .map(|r| {
                let v = out[r * W + MID];
                let t = if percent { v / 100.0 } else { v.to_radians().tan() };
                (t / want - 1.0).abs()
            })
            .fold(0.0, f64::max)
    }

    /// Slope of east-west, north-south and diagonal metric ramps is flat to 1e-4 with per-row
    /// scales, for both gradients, both kernel versions and in percent; the default single scale
    /// is off by up to 7.4 % (east-west) and 0.34 % (north-south).
    #[test]
    fn geodesic_slope_of_metric_ramps_is_flat() {
        for (east, north, want, default_err) in
            [(true, false, K, 0.07), (false, true, K, 0.003), (true, true, K * std::f64::consts::SQRT_2, 0.03)]
        {
            let ds = mosaic(ramp(east, north));
            let base = worst_slope(&band(&slope_map(&ds, &DemOptions::default()).unwrap()), want, false);
            assert!(base > default_err, "default {east} {north}: {base}");
            for gradient in [GradientAlg::Horn, GradientAlg::ZevenbergenThorne] {
                for kernel_version in [super::super::warp::KernelVersion::Gdal312, super::super::warp::KernelVersion::Gdal313] {
                    for slope_percent in [false, true] {
                        let o = DemOptions { gradient, kernel_version, slope_percent, ..geodesic() };
                        let err = worst_slope(&band(&slope_map(&ds, &o).unwrap()), want, slope_percent);
                        assert!(err < 1e-4, "{east} {north} {gradient:?} {kernel_version:?} {slope_percent}: {err}");
                    }
                }
            }
        }
    }

    /// Aspect of the ramps is that of the gradient in metres with per-row scales: 270° (facing
    /// west), 180° and 225°; raw differences (the default) skew the diagonal by the pixels'
    /// aspect ratio.
    #[test]
    fn geodesic_aspect_of_metric_ramps_is_flat() {
        for (east, north, want) in [(true, false, 270.0), (false, true, 180.0), (true, true, 225.0)] {
            let ds = mosaic(ramp(east, north));
            let worst = |out: &[f64]| (1..H - 1).map(|r| (out[r * W + MID] - want).abs()).fold(0.0, f64::max);
            for gradient in [GradientAlg::Horn, GradientAlg::ZevenbergenThorne] {
                let o = DemOptions { gradient, ..geodesic() };
                let err = worst(&band(&aspect_map(&ds, &o).unwrap()));
                assert!(err < 1e-3, "{east} {north} {gradient:?}: {err}");
            }
            if east && north {
                // atan(N cos φ / M) instead of 45° from 225°: about 7.6° at 40°N.
                assert!(worst(&band(&aspect_map(&ds, &DemOptions::default()).unwrap())) > 5.0);
            }
        }
    }

    /// The hillshade of the diagonal ramp is the same in every row with per-row scales (to a
    /// level, for rounding), and that of the default single scale at the centre latitude.
    #[test]
    fn geodesic_hillshade_of_metric_ramps_is_flat() {
        let ds = mosaic(ramp(true, true));
        for shading in [Shading::Standard, Shading::Combined, Shading::Igor, Shading::MultiDirectional] {
            let o = DemOptions { shading, ..geodesic() };
            let out = band(&hillshade(&ds, &o).unwrap());
            let col: Vec<f64> = (1..H - 1).map(|r| out[r * W + MID]).collect();
            let (lo, hi) = col.iter().fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
            assert!(hi - lo <= 1.0, "{shading:?}: {lo}..{hi}");
            let default = band(&hillshade(&ds, &DemOptions { shading, ..Default::default() }).unwrap());
            assert!((default[H / 2 * W + MID] - out[H / 2 * W + MID]).abs() <= 1.0, "{shading:?}");
        }
    }

    /// The hillshade of a steep (45°) diagonal metric ramp, with every shading (Igor's aspect term
    /// included), is flat across 35°N–45°N with per-row scales and that of the same plane in a
    /// projected CRS in metres.
    #[test]
    fn geodesic_hillshade_of_a_steep_ramp_matches_the_metric_plane() {
        let ds = mosaic(ramp_k(true, true, 1.0));
        let step = 1000.0;
        let plane: Vec<f64> = (0..H).flat_map(|r| (0..W).map(move |c| (c as f64 + (H - 1 - r) as f64) * step)).collect();
        let utm = geographic(plane, &SpatialRef::from_epsg(32611).unwrap(), [500000.0, step, 0.0, 4500000.0, 0.0, -step], H);
        for shading in [Shading::Standard, Shading::Combined, Shading::Igor, Shading::MultiDirectional] {
            for gradient in [GradientAlg::Horn, GradientAlg::ZevenbergenThorne] {
                let o = DemOptions { shading, gradient, ..geodesic() };
                let out = band(&hillshade(&ds, &o).unwrap());
                let want = band(&hillshade(&utm, &DemOptions { shading, gradient, ..Default::default() }).unwrap())[H / 2 * W + MID];
                for r in 1..H - 1 {
                    let v = out[r * W + MID];
                    assert!((v - want).abs() <= 1.0, "{shading:?} {gradient:?} row {r}: {v} != {want}");
                }
            }
        }
    }

    /// A south-up or east-to-west grid of the same DEM gives the same slope, aspect and hillshade
    /// (every shading) with per-row scales: the geotransform's signs orient the gradient.
    #[test]
    fn geodesic_values_do_not_depend_on_the_grid_orientation() {
        let v = ramp_k(true, true, 0.5);
        let north_up = mosaic(v.clone());
        let gt = [-(MID as f64 + 0.5) * RES, RES, 0.0, 45.0, 0.0, -RES];
        // Rows (south-up) or columns (east-to-west) reversed, with the geotransform to match. The
        // windows' Float32 sums then round in another order: degrees agree to 2e-3, hillshades to
        // a level (a wrong orientation would turn the aspect by 180°).
        let flipped = |rows: bool| {
            let f: Vec<f64> = (0..H)
                .flat_map(|r| (0..W).map(move |c| if rows { (H - 1 - r, c) } else { (r, W - 1 - c) }))
                .map(|(r, c)| v[r * W + c])
                .collect();
            let mut ds = mosaic(f);
            ds.set_geo_transform(if rows { [gt[0], RES, 0.0, 35.0, 0.0, RES] } else { [-gt[0], -RES, 0.0, 45.0, 0.0, -RES] });
            ds
        };
        let unflip = |out: Vec<f64>, rows: bool| -> Vec<f64> {
            (0..H)
                .flat_map(|r| (0..W).map(move |c| if rows { (H - 1 - r, c) } else { (r, W - 1 - c) }))
                .map(|(r, c)| out[r * W + c])
                .collect()
        };
        for rows in [true, false] {
            let ds = flipped(rows);
            let products: Vec<(String, DemProduct, DemOptions, f64)> =
                [("slope".to_string(), DemProduct::Slope, geodesic(), 2e-3), ("aspect".to_string(), DemProduct::Aspect, geodesic(), 2e-3)]
                    .into_iter()
                    .chain(
                        [Shading::Standard, Shading::Combined, Shading::Igor, Shading::MultiDirectional]
                            .map(|shading| (format!("{shading:?}"), DemProduct::Hillshade, DemOptions { shading, ..geodesic() }, 1.0)),
                    )
                    .collect();
            for (name, product, o, tol) in products {
                let want = band(&dem(&north_up, product, &o).unwrap());
                let got = unflip(band(&dem(&ds, product, &o).unwrap()), rows);
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert!((a - b).abs() <= tol, "{name} south-up {rows} pixel {i}: {a} != {b}");
                }
            }
        }
    }

    /// Color relief does not depend on the pixel size: per-row scales are refused for it, whole,
    /// to a path and as a VRT, and a shaded relief gives them to its hillshade.
    #[test]
    fn geodesic_scale_is_refused_for_color_relief() {
        let dir = tempfile::tempdir().unwrap();
        let ds = mosaic(ramp_k(true, true, 1.0));
        let input = dir.path().join("dem.tif");
        let input = input.to_str().unwrap();
        crate::write_raster_dataset(&ds, input, &Default::default()).unwrap();
        let map = ColorMap::parse("-5000 0 0 255\n5000 255 0 0\n", &ds, 1, None).unwrap();
        let o = geodesic();
        let refused = |r: Result<()>| matches!(r, Err(Error::InvalidArgument(m)) if m.contains("geodesic_scale"));
        assert!(refused(color_relief(&ds, &map, &o).map(|_| ())));
        let mut src = crate::open_raster_lazy(input).unwrap();
        let out = dir.path().join("relief.tif");
        assert!(refused(color_relief_to_path(&mut src, &map, &o, out.to_str().unwrap(), &Default::default())));
        assert!(!out.exists());
        assert!(refused(color_relief_vrt(&ds, input, &map, &o, Some(dir.path().join("r.vrt").to_str().unwrap())).map(|_| ())));
        let blend = HillshadeBlend::default();
        let shaded = shaded_relief(&ds, &map, &o, &blend).unwrap();
        assert_ne!(
            shaded.raster.data.to_f64_vec(),
            shaded_relief(&ds, &map, &DemOptions::default(), &blend).unwrap().raster.data.to_f64_vec()
        );
        let out = dir.path().join("shaded.tif");
        shaded_relief_to_path(&mut src, &map, &o, &blend, out.to_str().unwrap(), &Default::default()).unwrap();
        assert_eq!(crate::open_raster(out.to_str().unwrap()).unwrap().raster.data.to_f64_vec(), shaded.raster.data.to_f64_vec());
    }

    /// Planetocentric latitudes on an ellipsoid are not the geodetic latitudes `N(φ)` and `M(φ)`
    /// take: refused (a planetocentric sphere's are the same, and accepted).
    #[test]
    fn geodesic_scale_refuses_planetocentric_ellipsoids() {
        let gt = [-(MID as f64 + 0.5) * RES, RES, 0.0, 45.0, 0.0, -RES];
        let v = ramp(true, false);
        let geoc = SpatialRef::parse("+proj=longlat +geoc +ellps=WGS84 +no_defs").unwrap();
        assert!(geoc.is_geographic());
        assert!(
            matches!(slope_map(&geographic(v.clone(), &geoc, gt, H), &geodesic()), Err(Error::InvalidArgument(m)) if m.contains("planetocentric"))
        );
        let sphere = SpatialRef::parse("+proj=longlat +geoc +R=6371000 +no_defs").unwrap();
        slope_map(&geographic(v, &sphere, gt, H), &geodesic()).unwrap();
    }

    /// Per-row scales give the same bits on one thread as on many, and a strip at a time as whole.
    #[test]
    fn geodesic_values_do_not_depend_on_threads_or_strips() {
        let dir = tempfile::tempdir().unwrap();
        let mut v = ramp(true, true);
        v[5 * W + 3] = -9999.0;
        let ds = {
            let grid = Grid { width: W, height: H, geo_transform: [-(MID as f64 + 0.5) * RES, RES, 0.0, 45.0, 0.0, -RES] };
            build_raster(grid, vec![v], DataType::F32, Some(-9999.0), &SpatialRef::from_epsg(4326).unwrap(), super::super::convert_value)
                .unwrap()
        };
        let input = dir.path().join("dem.tif");
        crate::write_raster_dataset(&ds, input.to_str().unwrap(), &Default::default()).unwrap();
        for product in [DemProduct::Hillshade, DemProduct::Slope, DemProduct::Aspect] {
            for compute_edges in [false, true] {
                let o = DemOptions { compute_edges, ..geodesic() };
                let bits = |d: &RasterDataset| d.raster.data.to_f64_vec().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                let many = dem(&ds, product, &o).unwrap();
                let one = crate::par::with_max_threads(Some(1), || dem(&ds, product, &o).unwrap());
                assert_eq!(bits(&one), bits(&many), "{product:?} {compute_edges}");
                for rows in [1, 3, 64] {
                    let out = dir.path().join("out.tif");
                    let mut src = crate::open_raster_lazy(input.to_str().unwrap()).unwrap();
                    dem_in_strips(&mut src, product, &o, out.to_str().unwrap(), &Default::default(), rows).unwrap();
                    let back = crate::open_raster(out.to_str().unwrap()).unwrap();
                    assert_eq!(bits(&back), bits(&many), "{product:?} {compute_edges} rows {rows}");
                }
            }
        }
    }

    /// A compound CRS of a geographic and a vertical CRS takes the geographic CRS's scales, and a
    /// geographic CRS in radians those of the same latitudes in degrees.
    #[test]
    fn geodesic_scale_reads_compound_crs_and_radians() {
        let v = ramp(true, true);
        let degrees = band(&slope_map(&mosaic(v.clone()), &geodesic()).unwrap());
        let compound = SpatialRef::compound(4326, 5773).unwrap();
        let gt = [-(MID as f64 + 0.5) * RES, RES, 0.0, 45.0, 0.0, -RES];
        assert_eq!(band(&slope_map(&geographic(v.clone(), &compound, gt, H), &geodesic()).unwrap()), degrees);
        let radians = SpatialRef::from_wkt(
            r#"GEOGCS["WGS 84 (radians)",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["radian",1]]"#,
        );
        assert!(radians.is_geographic());
        let gt_rad = gt.map(f64::to_radians);
        let out = band(&slope_map(&geographic(v, &radians, gt_rad, H), &geodesic()).unwrap());
        let worst = out.iter().zip(&degrees).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-4, "{worst}");
    }

    /// Per-row scales are refused for CRSs that are not geographic, geotransforms with a
    /// non-finite or zero term, rows at or beyond a pole, explicit scales and products that do
    /// not depend on the pixel size; a whole-globe grid is accepted.
    #[test]
    fn geodesic_scale_fails_closed() {
        let gt = [-(MID as f64 + 0.5) * RES, RES, 0.0, 45.0, 0.0, -RES];
        let refused =
            |ds: &RasterDataset, product: DemProduct, o: &DemOptions| matches!(dem(ds, product, o), Err(Error::InvalidArgument(_)));
        let v = ramp(true, false);
        for code in [3857, 4978] {
            let srs = SpatialRef::from_epsg(code).unwrap();
            assert!(refused(&geographic(v.clone(), &srs, gt, H), DemProduct::Slope, &geodesic()), "EPSG:{code}");
        }
        assert!(refused(&geographic(v.clone(), &SpatialRef::default(), gt, H), DemProduct::Slope, &geodesic()));
        if let Ok(rotated) = SpatialRef::parse("+proj=ob_tran +o_proj=longlat +o_lat_p=40 +o_lon_p=0 +lon_0=0 +datum=WGS84 +no_defs") {
            assert!(rotated.is_rotated_pole());
            assert!(refused(&geographic(v.clone(), &rotated, gt, H), DemProduct::Slope, &geodesic()));
        }
        let ds = mosaic(v.clone());
        for product in [DemProduct::Tri, DemProduct::Tpi, DemProduct::Roughness] {
            assert!(refused(&ds, product, &geodesic()), "{product:?}");
        }
        assert!(refused(&ds, DemProduct::Slope, &DemOptions { scale: Some(111120.0), ..geodesic() }));
        assert!(refused(&ds, DemProduct::Slope, &DemOptions { xscale: Some(1.0), yscale: Some(1.0), ..geodesic() }));
        for bad in [f64::NAN, f64::INFINITY] {
            let mut ds = mosaic(v.clone());
            ds.set_geo_transform([gt[0], gt[1], 0.0, bad, 0.0, gt[5]]);
            assert!(refused(&ds, DemProduct::Slope, &geodesic()), "{bad}");
        }
        let wgs84 = SpatialRef::from_epsg(4326).unwrap();
        // The whole globe, from 90°N (to within 1e-9°) to 90°S, in 1° rows: accepted.
        // A south-up grid (positive `dy`) is built north-up, then given its geotransform.
        let globe = |top: f64, dy: f64, h: usize| {
            let mut ds = geographic(vec![0.0; W * h], &wgs84, [-180.0, 1.0, 0.0, top, 0.0, -dy.abs()], h);
            ds.set_geo_transform([-180.0, 1.0, 0.0, top, 0.0, dy]);
            ds
        };
        for top in [90.0, 90.0 + 5e-10] {
            let out = band(&slope_map(&globe(top, -1.0, 180), &geodesic()).unwrap());
            assert!(out.iter().all(|v| v.is_finite()));
        }
        // Beyond a pole, north-up and south-up.
        assert!(refused(&globe(90.5, -1.0, 180), DemProduct::Slope, &geodesic()));
        assert!(refused(&globe(-90.5, 1.0, 180), DemProduct::Slope, &geodesic()));
        assert!(refused(&globe(89.5, 1.0, 2), DemProduct::Slope, &geodesic()));
        // A row centred on the pole.
        assert!(refused(&globe(90.0 + 1e-10, -2e-10, 1), DemProduct::Hillshade, &geodesic()));
    }

    /// The default single scale over more than a degree of latitude is reported, once; not for a
    /// narrower DEM, with per-row or given scales, or for products without a horizontal scale.
    #[test]
    fn single_scale_over_a_wide_latitude_span_warns() {
        let ds = mosaic(ramp(true, false));
        let _ = crate::warnings::take();
        let warned = |product: DemProduct, o: &DemOptions| {
            dem(&ds, product, o).unwrap();
            crate::warnings::take().iter().any(|w| w.contains("geodesic_scale"))
        };
        assert!(warned(DemProduct::Slope, &DemOptions::default()));
        assert!(warned(DemProduct::Aspect, &DemOptions::default()));
        assert!(warned(DemProduct::Hillshade, &DemOptions::default()));
        assert!(!warned(DemProduct::Slope, &geodesic()));
        assert!(!warned(DemProduct::Slope, &DemOptions { scale: Some(111120.0), ..Default::default() }));
        assert!(!warned(DemProduct::Tri, &DemOptions::default()));
        let narrow = geographic(vec![0.0; W * 10], &SpatialRef::from_epsg(4326).unwrap(), [0.0, RES, 0.0, 45.0, 0.0, -RES], 10);
        dem(&narrow, DemProduct::Slope, &DemOptions::default()).unwrap();
        assert!(crate::warnings::take().is_empty());
        // An infinite row height reports no span.
        let mut infinite = mosaic(ramp(true, false));
        infinite.set_geo_transform([0.0, RES, 0.0, 45.0, 0.0, f64::NEG_INFINITY]);
        let _ = dem(&infinite, DemProduct::Slope, &DemOptions::default());
        assert!(!crate::warnings::take().iter().any(|w| w.contains("inf")));
    }
}
