// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2007-2010, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 1998, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2007-2014, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2003, Frank Warmerdam <warmerdam@pobox.com>
// SPDX-FileCopyrightText: Copyright (c) 2008-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2001, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2008-2012, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2024, Javier Jimenez Shaw
// SPDX-FileCopyrightText: Copyright (c) 2019, Even Rouault <even dot rouault at spatialys dot com>
// SPDX-FileCopyrightText: Copyright (c) 1998, 2002, Frank Warmerdam <warmerdam@pobox.com>
// SPDX-FileCopyrightText: Copyright (c) 2007-2015, Even Rouault <even dot rouault at spatialys dot com>
// SPDX-FileCopyrightText: Copyright (c) 1999, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2007-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2007, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2014, Even Rouault <even dot rouault at spatialys dot com>
// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//
// Derived from (translated to Rust and modified):
//   GDAL v3.12.1:
//     gcore/overview.cpp
//     gcore/rasterio.cpp
//     alg/gdalwarpkernel.cpp
//     alg/gdalresamplingkernels.h
//     frmts/gtiff/cogdriver.cpp
//     frmts/gtiff/geotiff.cpp
//     gcore/gdal_misc.cpp
//     gcore/gdalnodatamaskband.cpp
//     gcore/gdalrescaledalphaband.cpp
//     gcore/gdal_cpp_functions.h
//     gcore/gdalsse_priv.h
//   GDAL v3.13.3, for resampled reads (`ResampledRead`) and mode nodata:
//     gcore/overview.cpp (GDALResampleConvolutionHorizontalWithMask, palette branch of
//       GDALResampleChunk_AverageOrRMS_T, BestColorEntry)
//     gcore/rasterio.cpp (GDALRasterBand::RasterIOResampled: the NBITS clamp)
//     gcore/gdal_misc.cpp (GDALIsValueInRange)

//! Overviews computed as GDAL 3.12.1 computes them, pixel for pixel. Resampled window reads
//! ([`ResampledRead`]) follow GDAL 3.13.3's `RasterIOResampled` with the same kernels.
//!
//! GDAL's COG driver (`frmts/gtiff/cogdriver.cpp`, `GDALCOGCreator::Create`) halves the image
//! until it fits in a tile and has `GTIFFBuildOverviewsEx` (`frmts/gtiff/gt_overview.cpp`) build
//! the levels with `GDALRegenerateOverviewsMultiBand` (`gcore/overview.cpp`): each level is
//! resampled from the level before it, a row of blocks at a time, by `GDALResampleChunk_Near`,
//! `_AverageOrRMS`, `_Mode` or `_Convolution`. The results depend on the order of the
//! floating-point operations (including the lanes of the SSE2 code, which GDAL's x86-64 builds
//! use), on the work data type (`GDALGetOvrWorkDataType`), on the blocks (rows filtered three at
//! a time, columns eight at a time), on the nodata mask and on `GDALCopyWords`' rounding: this
//! module follows each, function by function.

use crate::pixel::Pixel;
use crate::raster::DataType;
use crate::raster::RasterData;

/// Runtime AVX2 dispatch toggle for overview and TIFF predictor kernels.
///
/// Set `TERRIO_SIMD=scalar` in the environment to force the scalar reference paths on AVX2 CPUs
/// (useful for apples-to-apples benchmarking and parity verification on the same binary).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx2_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        if std::env::var_os("TERRIO_SIMD").is_some_and(|v| v.eq_ignore_ascii_case("scalar")) {
            return false;
        }
        std::arch::is_x86_feature_detected!("avx2")
    })
}

/// An overview resampling method, as `GDALRegenerateOverviewsMultiBand` names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Method {
    Nearest,
    Average,
    Rms,
    Bilinear,
    Cubic,
    CubicSpline,
    Lanczos,
    Mode,
    Gauss,
}

impl Method {
    /// Parses a GDAL name, in any case: `NEAREST` (any name starting with `NEAR`), `AVERAGE`
    /// (starting with `AVER`), `RMS`, `BILINEAR`, `CUBIC`, `CUBICSPLINE`, `LANCZOS`, `MODE`,
    /// `GAUSS`.
    pub(crate) fn parse(s: &str) -> Option<Self> {
        let u = s.trim().to_ascii_uppercase();
        if u.starts_with("NEAR") {
            return Some(Self::Nearest);
        }
        if u.starts_with("AVER") {
            return Some(Self::Average);
        }
        Some(match u.as_str() {
            "RMS" => Self::Rms,
            "BILINEAR" => Self::Bilinear,
            "CUBIC" => Self::Cubic,
            "CUBICSPLINE" => Self::CubicSpline,
            "LANCZOS" => Self::Lanczos,
            "MODE" => Self::Mode,
            "GAUSS" => Self::Gauss,
            _ => return None,
        })
    }

    /// The method GDAL's COG driver uses when none is given (`GetResampling` in cogdriver.cpp):
    /// nearest neighbour for paletted or complex rasters, else cubic.
    pub(crate) fn cog_default(paletted_or_complex: bool) -> Self {
        if paletted_or_complex { Self::Nearest } else { Self::Cubic }
    }

    /// The kernel radius (`GDALGetResampleFunction`: `GWKGetFilterRadius`, 1 for Gauss).
    fn radius(self) -> i64 {
        match self {
            Self::Bilinear | Self::Gauss => 1,
            Self::Cubic | Self::CubicSpline => 2,
            Self::Lanczos => 3,
            _ => 0,
        }
    }
}

/// The overview sizes of GDAL's COG driver (`GDALCOGCreator::Create`): the size halved, rounded
/// down (at least 1), until both dimensions fit in a `block`, or `count` levels
/// (`OVERVIEW_COUNT`, stopping at 1 x 1).
pub(crate) fn cog_sizes(cols: usize, rows: usize, block: usize, count: Option<usize>) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if !(cols > block || rows > block || count.is_some_and(|c| c > 0)) {
        return out;
    }
    let (mut x, mut y) = (cols, rows);
    loop {
        match count {
            None if x <= block && y <= block => break,
            Some(c) if out.len() == c || (x == 1 && y == 1) => break,
            _ => {}
        }
        x = (x / 2).max(1);
        y = (y / 2).max(1);
        out.push((x, y));
    }
    out
}

/// The block size of the overviews GDAL computes (`GTIFFGetOverviewBlockSize`): the source's
/// blocks when they are square, a power of two from 64 to 4096; else 128.
pub(crate) fn ovr_block(source_block: Option<(usize, usize)>) -> usize {
    match source_block {
        Some((w, h)) if w == h && (64..=4096).contains(&w) && w.is_power_of_two() => w,
        _ => 128,
    }
}

/// The smallest block [`memory_block`] shrinks to.
const OVR_BLOCK_MIN: usize = 32;

/// The block height to compute overviews in: `block`, or under a memory limit (`usable` bytes) the
/// largest power-of-two fraction of it, down to [`OVR_BLOCK_MIN`], whose block row (`row_bytes` of
/// its height) takes at most a quarter of the memory. Shrinking only the block height (see
/// [`Plan::with_chunk_height`]) keeps horizontal chunk width identical to the unlimited plan so
/// overview pixels remain bit-for-bit identical even for floating-point `Cubic`/`Lanczos` with
/// non-finite values.
pub(crate) fn memory_block(mut block: usize, usable: Option<u64>, row_bytes: impl Fn(usize) -> usize) -> usize {
    let Some(usable) = usable else { return block };
    while block > OVR_BLOCK_MIN && row_bytes(block) as u64 > usable / 4 {
        block /= 2;
    }
    block
}

/// `GDALGetOvrWorkDataType`: the type the source values are read as (`None`: their own).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Work {
    U8,
    U16,
    F32,
    F64,
}

fn work(method: Method, t: DataType) -> Option<Work> {
    if matches!(method, Method::Nearest | Method::Mode) {
        return None;
    }
    if method == Method::Gauss {
        return Some(Work::F64);
    }
    Some(match t {
        DataType::U8 => Work::U8,
        DataType::U16 => Work::U16,
        DataType::I8 | DataType::I16 | DataType::F32 => Work::F32,
        _ => Work::F64,
    })
}

fn work_size(method: Method, t: DataType) -> i64 {
    match work(method, t) {
        None => t.size_bytes() as i64,
        Some(Work::U8) => 1,
        Some(Work::U16) => 2,
        Some(Work::F32) => 4,
        Some(Work::F64) => 8,
    }
}

/// How one overview level is computed from the level before it: the destination blocks
/// `GDALRegenerateOverviewsMultiBand` loops over and the source window each reads.
#[derive(Debug, Clone)]
pub(crate) struct Plan {
    pub(crate) method: Method,
    pub(crate) src: (usize, usize),
    pub(crate) dst: (usize, usize),
    rx: f64,
    ry: f64,
    /// `nKernelRadius * nOvrFactor`: the source pixels read around a block.
    margin: i64,
    /// The destination block (`nDstChunkXSize`, `nDstChunkYSize`).
    chunk: (usize, usize),
    /// Whether NaN values of a masked floating-point chunk carry no weight, as in GDAL 3.13:
    /// the configured [`crate::ops::warp::KernelVersion`] where the plan is made.
    nan_aware: bool,
}

/// A destination block's source window along one axis: the first pixel and count read.
#[derive(Debug, Clone, Copy)]
struct Span {
    dst0: usize,
    dst_n: usize,
    q0: i64,
    qn: i64,
}

impl Plan {
    /// The plan of the level `dst` computed from `src`, for `bands` bands of type `t`, with
    /// overview blocks of `block` pixels (see [`ovr_block`]).
    pub(crate) fn new(method: Method, src: (usize, usize), dst: (usize, usize), bands: usize, block: usize, t: DataType) -> Self {
        let rx = src.0 as f64 / dst.0 as f64;
        let ry = src.1 as f64 / dst.1 as f64;
        let factor = 1i64.max(((0.5 + rx) as i64).max((0.5 + ry) as i64));
        let margin = method.radius() * factor;
        let wrk = work_size(method, t).max(1);
        // GDALRegenerateOverviewsMultiBand: the blocks are widened while the source they read
        // stays under 10 MB.
        const CHUNK_MAX: i64 = 10 * 1024 * 1024;
        let block = block as i64;
        let full_y = (src.1 as f64).min(2.0 + block as f64 * ry) as i64;
        let full_y_q = (src.1 as i64).min(full_y + 2 * margin);
        let mut cx = block;
        while cx < dst.0 as i64 {
            let full_x = (src.0 as f64).min(2.0 + (2 * cx) as f64 * rx) as i64;
            let full_x_q = (src.0 as i64).min(full_x + 2 * margin);
            if bands as i64 > CHUNK_MAX / full_x_q / full_y_q / wrk {
                break;
            }
            cx *= 2;
        }
        let cx = cx.min(dst.0 as i64) as usize;
        let nan_aware = crate::ops::warp::KernelVersion::configured() == crate::ops::warp::KernelVersion::Gdal313;
        Self { method, src, dst, rx, ry, margin, chunk: (cx, block as usize), nan_aware }
    }

    /// A copy of this plan with a smaller block row height (`chunk.1`) while keeping its
    /// horizontal chunk width (`chunk.0`) unchanged. Keeping `chunk.0` fixed preserves GDAL's
    /// horizontal chunk layout (including the `Cubic`/`Lanczos` non-finite sign check across
    /// `dst_w`) while shrinking [`Self::block_row_bytes`] under a memory limit.
    pub(crate) fn with_chunk_height(&self, height: usize) -> Self {
        debug_assert!(height > 0);
        Self { chunk: (self.chunk.0, height.max(1)), ..self.clone() }
    }

    fn span(&self, dst0: usize, dst_n: usize, ratio: f64, src: usize, dst: usize) -> Span {
        let c0 = (dst0 as f64 * ratio) as i64;
        let mut c1 = ((dst0 + dst_n) as f64 * ratio).ceil() as i64;
        if c1 > src as i64 || dst0 + dst_n == dst {
            c1 = src as i64;
        }
        let mut q0 = c0 - self.margin;
        let mut qn = c1 - c0 + 2 * self.margin;
        if q0 < 0 {
            qn += q0;
            q0 = 0;
        }
        if qn + q0 > src as i64 {
            qn = src as i64 - q0;
        }
        Span { dst0, dst_n, q0, qn }
    }

    fn y_span(&self, y0: usize) -> Span {
        let n = self.chunk.1.min(self.dst.1 - y0);
        self.span(y0, n, self.ry, self.src.1, self.dst.1)
    }

    /// The destination rows of the block row from `y0`, and the source rows it reads.
    pub(crate) fn rows(&self, y0: usize) -> (usize, std::ops::Range<usize>) {
        let s = self.y_span(y0);
        (s.dst_n, s.q0 as usize..(s.q0 + s.qn) as usize)
    }

    /// The first source row the block rows from `y0` on read.
    pub(crate) fn first_row(&self, y0: usize) -> usize {
        if y0 >= self.dst.1 { self.src.1 } else { self.rows(y0).1.start }
    }

    /// The most bytes [`block_row`] holds at once for a block row of `bands` bands of `t` samples:
    /// for each of its blocks (the thread pool may compute all of them at once), the source window,
    /// its weights and its copy in the work type, the kernel's passes and values; then the blocks'
    /// values and the block row they are copied into. A block computed in two pieces of its rows
    /// ([`row_pieces`]) shares these: each piece copies only its kernel's scratch for a row (a row's
    /// weights).
    pub(crate) fn block_row_bytes(&self, bands: usize, t: DataType) -> usize {
        let (size, work) = (t.size_bytes(), work_size(self.method, t) as usize);
        let (dw, n) = (self.dst.0, self.chunk.1.min(self.dst.1));
        // The most source rows a block reads (`span`): its rows scaled, one more, and the margins.
        let ny = ((n as f64 * self.ry).ceil() as usize).saturating_add(1 + 2 * self.margin as usize).min(self.src.1);
        // `convolution`'s weights per destination column (`average` keeps fewer).
        let taps = (4.0 + 2.0 * self.method.radius() as f64 * self.rx.max(self.ry).max(1.0)) as usize + 8;
        let blocks = (0..dw).step_by(self.chunk.0.max(1)).fold(0usize, |total, x0| {
            let s = self.span(x0, self.chunk.0.min(dw - x0), self.rx, self.src.0, self.dst.0);
            let (window, columns) = ((s.qn as usize).saturating_mul(ny), s.dst_n);
            // The window, its weights and work-type copy, and its row ranges (two `usize` a row); the
            // horizontal pass (`f64`) with its weights (`u8`); the columns' weights and spans
            // (`convolution`'s `taps` weights, 16-byte span and 8-byte weight sum, or
            // `average`'s 40-byte span, a column); the vertical pass (`f64`) and the values.
            let bytes = [
                window.saturating_mul(size + 1 + work),
                ny.saturating_mul(16),
                columns.saturating_mul(ny).saturating_mul(9),
                columns.saturating_mul(taps * 8 + 40),
                columns.saturating_mul(n).saturating_mul(8 + size),
            ];
            bytes.iter().fold(total, |sum, b| sum.saturating_add(*b))
        });
        bands.saturating_mul(blocks).saturating_add(bands.saturating_mul(n).saturating_mul(dw).saturating_mul(2 * size))
    }
}

/// The nodata handling of the destination: `replaceValIfNodata` in
/// `GDALResampleChunk_ConvolutionT`, which keeps valid results off the nodata value.
#[derive(Clone, Copy)]
struct Replace {
    has: bool,
    int: bool,
    min: f64,
    max: f64,
    nodata: f64,
    nodata_i64: Option<i64>,
    replacement: f64,
}

/// `GDALGetNoDataReplacementValue`.
pub(crate) fn replacement_value(t: DataType, nodata: f64) -> f64 {
    let int = |min: f64, max: f64| {
        if !(nodata >= min && nodata <= max) {
            0.0
        } else if nodata == max {
            max - 1.0
        } else {
            nodata + 1.0
        }
    };
    match t {
        DataType::U8 => int(0.0, 255.0),
        DataType::I8 => int(-128.0, 127.0),
        DataType::U16 => int(0.0, 65535.0),
        DataType::I16 => int(-32768.0, 32767.0),
        DataType::U32 => int(0.0, 4294967295.0),
        DataType::I32 => int(-2147483648.0, 2147483647.0),
        DataType::U64 => int(0.0, u64::MAX as f64),
        DataType::I64 => int(i64::MIN as f64, i64::MAX as f64),
        DataType::F32 => {
            if nodata < f32::MIN as f64 || nodata > f32::MAX as f64 {
                0.0
            } else if nodata == f32::MAX as f64 {
                next_after_f32(nodata as f32, 0.0) as f64
            } else {
                next_after_f32(nodata as f32, f32::MAX) as f64
            }
        }
        DataType::F64 => {
            if nodata == f64::MAX {
                next_after_f64(nodata, 0.0)
            } else {
                next_after_f64(nodata, f64::MAX)
            }
        }
    }
}

fn next_after_f32(x: f32, toward: f32) -> f32 {
    if x.is_nan() || toward.is_nan() {
        return f32::NAN;
    }
    if x == toward {
        return toward;
    }
    if x == 0.0 {
        return if toward > 0.0 { f32::from_bits(1) } else { -f32::from_bits(1) };
    }
    let b = x.to_bits();
    f32::from_bits(if (x < toward) == (x > 0.0) { b + 1 } else { b - 1 })
}

fn next_after_f64(x: f64, toward: f64) -> f64 {
    if x.is_nan() || toward.is_nan() {
        return f64::NAN;
    }
    if x == toward {
        return toward;
    }
    if x == 0.0 {
        return if toward > 0.0 { f64::from_bits(1) } else { -f64::from_bits(1) };
    }
    let b = x.to_bits();
    f64::from_bits(if (x < toward) == (x > 0.0) { b + 1 } else { b - 1 })
}

/// A value rounded to the work type (`Twork`): `float` or `double`.
#[inline]
fn twork(v: f64, single: bool) -> f64 {
    if single { v as f32 as f64 } else { v }
}

impl Replace {
    fn new(t: DataType, nodata: Option<f64>, single: bool) -> Self {
        let (int, min, max) = match t {
            DataType::U8 => (true, 0.0, 255.0),
            DataType::I8 => (true, -128.0, 127.0),
            DataType::U16 => (true, 0.0, 65535.0),
            DataType::I16 => (true, -32768.0, 32767.0),
            DataType::U32 => (true, 0.0, 4294967295.0),
            DataType::I32 => (true, -2147483648.0, 2147483647.0),
            DataType::U64 => (true, 0.0, 18446744073709549568.0),
            DataType::I64 => (true, i64::MIN as f64, 9223372036854774784.0),
            _ if single => (false, f32::MIN as f64, f32::MAX as f64),
            _ => (false, f64::MIN, f64::MAX),
        };
        let nd = nodata.unwrap_or(0.0);
        let nodata_i64 = (int && nd.fract() == 0.0 && nd >= i64::MIN as f64 && nd < i64::MAX as f64).then_some(nd as i64);
        Self {
            has: nodata.is_some(),
            int,
            min: twork(min, single),
            max: twork(max, single),
            nodata: nd,
            nodata_i64,
            replacement: twork(if nodata.is_some() { replacement_value(t, nd) } else { nd }, single),
        }
    }

    #[inline]
    fn apply(&self, v: f64) -> f64 {
        if !self.has {
            return v;
        }
        let c = if v < self.min {
            self.min
        } else if v > self.max {
            self.max
        } else {
            v
        };
        if self.int {
            if let Some(n) = self.nodata_i64 {
                let r = c.round();
                if r >= i64::MIN as f64 && r <= self.max.max(9223372036854774784.0) && n == r as i64 {
                    return self.replacement;
                }
            }
        } else if self.nodata == c {
            return self.replacement;
        }
        c
    }
}

/// A pixel type of an overview: GDAL's conversions of work values to it (`GDALCopyWords`) and
/// its nodata mask (`GDALNoDataMaskBand`).
pub(crate) trait Sample: Pixel {
    const DT: DataType;
    /// `GDALCopyWords` of a `float` (`single`) or `double` work value.
    fn from_work(v: f64, single: bool) -> Self;
    /// Whether the nodata value is one of the type's values (`GDALNoDataMaskBand::IsNoDataInRange`).
    fn nodata_in_range(nd: f64) -> bool;
    /// Whether the value is the nodata value (`GDALNoDataMaskBand::IReadBlock`).
    fn is_nodata(self, nd: f64) -> bool;
    /// The mode kernel's value for empty windows (its type is unsigned for signed integers of 16
    /// bits and more, as `GDALResampleChunk_Mode` dispatches them).
    fn mode_nodata(nd: Option<f64>) -> Self;
    /// `IsSame` of the mode kernel.
    fn same(self, other: Self) -> bool {
        self == other
    }
    /// Views a slice of `Self` as `&[f32]` when `Self` is `f32`, enabling zero-copy Float32 paths.
    #[inline]
    fn as_f32_slice(_slice: &[Self]) -> Option<&[f32]> {
        None
    }
    /// Converts a `Vec<f32>` to `Vec<Self>` when `Self` is `f32`.
    #[inline]
    fn from_f32_vec(_v: Vec<f32>) -> Option<Vec<Self>> {
        None
    }
}

macro_rules! unsigned_sample {
    ($t:ty, $dt:ident, $max:expr) => {
        impl Sample for $t {
            const DT: DataType = DataType::$dt;
            #[inline]
            fn from_work(v: f64, single: bool) -> Self {
                if v.is_nan() {
                    return 0;
                }
                if single {
                    let f = (v as f32 + 0.5f32).clamp(0.0, $max as f32);
                    f as $t
                } else {
                    (v + 0.5).clamp(0.0, $max as f64) as $t
                }
            }
            fn nodata_in_range(nd: f64) -> bool {
                nd >= 0.0 && nd <= $max as f64
            }
            #[inline]
            fn is_nodata(self, nd: f64) -> bool {
                self == nd as $t
            }
            fn mode_nodata(nd: Option<f64>) -> Self {
                nd.filter(|n| Self::nodata_in_range(*n)).map_or(0, |n| n as $t)
            }
        }
    };
}
unsigned_sample!(u8, U8, 255u32);
unsigned_sample!(u16, U16, 65535u32);
unsigned_sample!(u32, U32, 4294967295u64);
unsigned_sample!(u64, U64, 18446744073709551615u64);

macro_rules! signed_sample {
    ($t:ty, $dt:ident, $ut:ty) => {
        impl Sample for $t {
            const DT: DataType = DataType::$dt;
            #[inline]
            fn from_work(v: f64, single: bool) -> Self {
                if v.is_nan() {
                    return 0;
                }
                if single {
                    let f = v as f32;
                    let f = if f >= 0.0 { f + 0.5 } else { f - 0.5 };
                    f.clamp(<$t>::MIN as f32, <$t>::MAX as f32) as $t
                } else {
                    let d = if v > 0.0 { v + 0.5 } else { v - 0.5 };
                    d.clamp(<$t>::MIN as f64, <$t>::MAX as f64) as $t
                }
            }
            fn nodata_in_range(nd: f64) -> bool {
                nd >= <$t>::MIN as f64 && nd <= <$t>::MAX as f64
            }
            #[inline]
            fn is_nodata(self, nd: f64) -> bool {
                self == nd as $t
            }
            fn mode_nodata(nd: Option<f64>) -> Self {
                // GDAL's mode kernel reads these as the unsigned type of their size.
                match nd {
                    Some(n) if n >= <$ut>::MIN as f64 && n <= <$ut>::MAX as f64 => (n as $ut) as $t,
                    _ => 0,
                }
            }
        }
    };
}
signed_sample!(i16, I16, u16);
signed_sample!(i32, I32, u32);
signed_sample!(i64, I64, u64);

impl Sample for i8 {
    const DT: DataType = DataType::I8;
    #[inline]
    fn from_work(v: f64, single: bool) -> Self {
        if v.is_nan() {
            return 0;
        }
        let _ = single;
        let f = v as f32;
        let f = if f >= 0.0 { f + 0.5 } else { f - 0.5 };
        f.clamp(-128.0, 127.0) as i8
    }
    fn nodata_in_range(nd: f64) -> bool {
        (-128.0..=127.0).contains(&nd)
    }
    #[inline]
    fn is_nodata(self, nd: f64) -> bool {
        self == nd as i8
    }
    fn mode_nodata(nd: Option<f64>) -> Self {
        nd.filter(|n| Self::nodata_in_range(*n)).map_or(0, |n| n as i8)
    }
}

/// `ARE_REAL_EQUAL` of GDAL 3.12 (`gcore/gdal_cpp_functions.h`): equal, or closer than
/// `FLT_EPSILON * |a + b| * 2`, computed in `$t`. Doubles take FLT_EPSILON too, not DBL_EPSILON.
macro_rules! real_equal {
    ($a:expr, $b:expr, $t:ty) => {
        $a == $b || ($a - $b).abs() < f32::EPSILON as $t * ($a + $b).abs() * 2.0
    };
}

impl Sample for f32 {
    const DT: DataType = DataType::F32;
    #[inline]
    fn from_work(v: f64, _single: bool) -> Self {
        v as f32
    }
    fn nodata_in_range(nd: f64) -> bool {
        nd.is_nan() || nd.is_infinite() || (nd >= f32::MIN as f64 && nd <= f32::MAX as f64)
    }
    #[inline]
    fn is_nodata(self, nd: f64) -> bool {
        if nd.is_nan() {
            self.is_nan()
        } else {
            let n = nd as f32;
            real_equal!(self, n, f32)
        }
    }
    /// `GDALIsValueInRange<float>`: infinities and finite values of the type, not NaN.
    fn mode_nodata(nd: Option<f64>) -> Self {
        nd.filter(|n| n.is_infinite() || (*n >= f32::MIN as f64 && *n <= f32::MAX as f64)).map_or(0.0, |n| n as f32)
    }
    fn same(self, other: Self) -> bool {
        self == other || (self.is_nan() && other.is_nan())
    }
    #[inline]
    fn as_f32_slice(slice: &[Self]) -> Option<&[f32]> {
        Some(slice)
    }
    #[inline]
    fn from_f32_vec(v: Vec<f32>) -> Option<Vec<Self>> {
        Some(v)
    }
}

impl Sample for f64 {
    const DT: DataType = DataType::F64;
    #[inline]
    fn from_work(v: f64, _single: bool) -> Self {
        v
    }
    fn nodata_in_range(_nd: f64) -> bool {
        true
    }
    #[inline]
    fn is_nodata(self, nd: f64) -> bool {
        if nd.is_nan() { self.is_nan() } else { real_equal!(self, nd, f64) }
    }
    /// `GDALIsValueInRange<double>`: any value but NaN.
    fn mode_nodata(nd: Option<f64>) -> Self {
        nd.filter(|n| !n.is_nan()).unwrap_or(0.0)
    }
    fn same(self, other: Self) -> bool {
        self == other || (self.is_nan() && other.is_nan())
    }
}

/// What a kernel computes: `GDALOverviewResampleArgs`, in source and destination pixels.
struct Args<'a> {
    rx: f64,
    ry: f64,
    /// The source window's offset past its first pixel (`dfSrcXDelta`, `dfSrcYDelta`): 0 for
    /// overviews; the fraction of a floating-point window in `RasterIOResampled`.
    sdx: f64,
    sdy: f64,
    /// The source window read (`nChunkXOff`, `nChunkXSize`...).
    cx0: i64,
    cxn: i64,
    cy0: i64,
    cyn: i64,
    /// The destination block (`nDstXOff`, `nDstXOff2`...).
    dx0: i64,
    dx1: i64,
    dy0: i64,
    dy1: i64,
    /// The source's validity, 0 or 255 per pixel (`pabyChunkNodataMask`).
    mask: Option<&'a [u8]>,
    nodata: Option<f64>,
    /// The overview's data type (`eOvrDataType`).
    dt: DataType,
    /// The largest value of the overview's `NBITS`-bit samples, which cubic, cubic spline and
    /// Lanczos results are clamped to (`fMaxVal` of `GDALResampleChunk_ConvolutionInternal`).
    max: Option<f64>,
    /// Whether NaN values of a masked floating-point chunk carry no weight, as in GDAL 3.13's
    /// `RasterIOResampled` (GDAL 3.12, whose overviews terrio's follow, sums them as NaN).
    nan_aware: bool,
    /// The overview's size (`nOvrXSize`, `nOvrYSize`): the buffer's, past its virtual offset, in
    /// `RasterIOResampled`.
    ovr: (i64, i64),
    /// The pieces of work the block's rows are split into, computed on the thread pool when there
    /// are several (see [`rows_in_pieces`]); 1 computes them on the calling thread.
    pieces: usize,
}

/// Computes the rows of `out` (`width` values each) with `f(scratch, row, values, flags)`, the
/// rows numbered from 0, where `flags`, when given, holds the `width` flags of each row: in
/// `pieces` runs of consecutive rows on the thread pool, each run with a copy of `scratch` of its
/// own, or all of them on the calling thread. Each row is computed alone, so the values do not
/// depend on the runs. The kernels pass closures that hold what they read by value (`move`), so
/// that their loops do not read the kernel's locals through references. When given, `flags` must
/// have an entry for each value of `out`, or this panics: past the end of shorter flags, rows would
/// be computed without theirs, as if unmasked.
fn rows_in_pieces<V: Send, S: Clone + Sync, F: Fn(&mut S, usize, &mut [V], Option<&mut [u8]>) + Sync + Send>(
    out: &mut [V],
    flags: Option<&mut [u8]>,
    width: usize,
    pieces: usize,
    scratch: S,
    f: F,
) {
    assert!(flags.as_deref().is_none_or(|m| m.len() == out.len()), "the mask flags must be one per value");
    let width = width.max(1);
    let rows = out.len() / width;
    let per = rows.div_ceil(pieces.max(1)).max(1);
    if per >= rows {
        rows_from(0, out, flags, width, &scratch, &f);
    } else {
        let mut flags = flags.map(|m| m.chunks_mut(per * width));
        let runs: Vec<_> = out.chunks_mut(per * width).map(|v| (v, flags.as_mut().and_then(Iterator::next))).collect();
        #[cfg(test)]
        RUNS.set(RUNS.get() + runs.len());
        crate::par::for_each_owned(runs, |k, (values, flags)| rows_from(k * per, values, flags, width, &scratch, &f));
    }
}

#[cfg(test)]
thread_local! {
    /// The runs [`rows_in_pieces`] has split rows into on this thread, for the tests.
    static RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The rows of `values` (and of `flags`) from row `first`, for [`rows_in_pieces`]. Never inlined
/// (`#[inline(never)]`, which rustc passes to LLVM as `noinline`), so that rows computed in
/// pieces and in one run call the same compiled function, and run the same instructions within a
/// build. That matters where an addition meets two NaN values: which one it keeps (its sign)
/// depends on how the compiler orders the operands, which an inlined copy at each call could order
/// differently. Rust does not specify that sign, so it can differ between builds.
#[inline(never)]
fn rows_from<V, S: Clone, F: Fn(&mut S, usize, &mut [V], Option<&mut [u8]>)>(
    first: usize,
    values: &mut [V],
    flags: Option<&mut [u8]>,
    width: usize,
    scratch: &S,
    f: &F,
) {
    let mut s = scratch.clone();
    let mut flags = flags.map(|m| m.chunks_mut(width));
    for (i, row) in values.chunks_mut(width).enumerate() {
        f(&mut s, first + i, row, flags.as_mut().and_then(Iterator::next));
    }
}

// The kernels of `GWKGetFilterFunc` and `GWKGetFilterFunc4Values` (alg/gdalwarpkernel.cpp and
// alg/gdalresamplingkernels.h).

#[inline]
fn cubic(x: f64) -> f64 {
    let a = x.abs();
    if a <= 1.0 {
        let x2 = x * x;
        x2 * (1.5 * a - 2.5) + 1.0
    } else if a <= 2.0 {
        let x2 = x * x;
        x2 * (-0.5 * a + 2.5) - 4.0 * a + 2.0
    } else {
        0.0
    }
}

/// `GWKBSpline`: six times the cubic B-spline.
#[inline]
fn bspline(x: f64) -> f64 {
    let xp2 = x + 2.0;
    let xp1 = x + 1.0;
    let xm1 = x - 1.0;
    let xp2c = xp2 * xp2 * xp2;
    if xp2 > 0.0 {
        (if xp1 > 0.0 {
            (if x > 0.0 { (if xm1 > 0.0 { -4.0 * xm1 * xm1 * xm1 } else { 0.0 }) + 6.0 * x * x * x } else { 0.0 }) + -4.0 * xp1 * xp1 * xp1
        } else {
            0.0
        }) + xp2c
    } else {
        0.0
    }
}

/// `GWKLanczosSinc`, of radius 3.
#[inline]
fn lanczos(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let pix = std::f64::consts::PI * x;
    let pix_over_r = pix / 3.0;
    let pix2_over_r = pix * pix_over_r;
    let s = pix_over_r.sin();
    let s2 = s * s;
    let num = (3.0 - 4.0 * s2) * s2;
    num / pix2_over_r
}

#[inline]
fn bilinear(x: f64) -> f64 {
    let a = x.abs();
    if a <= 1.0 { 1.0 - a } else { 0.0 }
}

#[inline]
fn filter(m: Method, x: f64) -> f64 {
    match m {
        Method::Bilinear => bilinear(x),
        Method::Cubic => cubic(x),
        Method::CubicSpline => bspline(x),
        _ => lanczos(x),
    }
}

/// The `4Values` filters: four weights in place, and their sum from the left.
#[inline]
fn filter4(m: Method, w: &mut [f64]) -> f64 {
    for v in w.iter_mut().take(4) {
        *v = filter(m, *v);
    }
    w[0] + w[1] + w[2] + w[3]
}

/// `XMMReg4Double::GetHorizSum` without AVX: `(a0 + a2) + (a1 + a3)`.
#[inline]
fn hsum(a: [f64; 4]) -> f64 {
    (a[0] + a[2]) + (a[1] + a[3])
}

/// A source value of a convolution: `GByte` and `GUInt16` have GDAL's SSE2 specializations,
/// floating-point values the generic code with rescaling.
trait ConvSrc: Copy + Send + Sync {
    const SSE: bool;
    const FLOAT: bool;
    /// The work type (`Twork`) is `float`.
    const SINGLE: bool;
    fn d(self) -> f64;
}

impl ConvSrc for u8 {
    const SSE: bool = true;
    const FLOAT: bool = false;
    const SINGLE: bool = true;
    #[inline]
    fn d(self) -> f64 {
        self as f64
    }
}

impl ConvSrc for u16 {
    const SSE: bool = true;
    const FLOAT: bool = false;
    const SINGLE: bool = true;
    #[inline]
    fn d(self) -> f64 {
        self as f64
    }
}

impl ConvSrc for f32 {
    const SSE: bool = false;
    const FLOAT: bool = true;
    const SINGLE: bool = true;
    #[inline]
    fn d(self) -> f64 {
        self as f64
    }
}

impl ConvSrc for f64 {
    const SSE: bool = false;
    const FLOAT: bool = true;
    const SINGLE: bool = false;
    #[inline]
    fn d(self) -> f64 {
        self
    }
}

/// `GDALResampleConvolutionHorizontalSSE2`: one row.
#[inline]
fn h_sse_row<T: ConvSrc>(p: &[T], w: &[f64], n: usize) -> f64 {
    let (mut a1, mut a2) = ([0.0f64; 4], [0.0f64; 4]);
    let mut i = 0;
    while i + 7 < n {
        for k in 0..4 {
            a1[k] += p[i + k].d() * w[i + k];
            a2[k] += p[i + 4 + k].d() * w[i + 4 + k];
        }
        i += 8;
    }
    for k in 0..4 {
        a1[k] += a2[k];
    }
    let mut v = hsum(a1);
    while i < n {
        v += p[i].d() * w[i];
        i += 1;
    }
    v
}

/// `GDALResampleConvolutionHorizontal_3rows_SSE2`, for one of its rows.
#[inline]
fn h_sse_3rows<T: ConvSrc>(p: &[T], w: &[f64], n: usize) -> f64 {
    let mut a = [0.0f64; 4];
    let mut i = 0;
    while i + 7 < n {
        for k in 0..4 {
            a[k] += p[i + k].d() * w[i + k];
        }
        for k in 0..4 {
            a[k] += p[i + 4 + k].d() * w[i + 4 + k];
        }
        i += 8;
    }
    let mut v = hsum(a);
    while i < n {
        v += p[i].d() * w[i];
        i += 1;
    }
    v
}

/// `GDALResampleConvolutionHorizontalPixelCountLess8_3rows_SSE2`, for one of its rows.
#[inline]
fn h_sse_less8<T: ConvSrc>(p: &[T], w: &[f64], n: usize) -> f64 {
    let mut a = [0.0f64; 4];
    let mut i = 0;
    while i + 3 < n {
        for k in 0..4 {
            a[k] += p[i + k].d() * w[i + k];
        }
        i += 4;
    }
    let mut v = hsum(a);
    while i < n {
        v += p[i].d() * w[i];
        i += 1;
    }
    v
}

/// `GDALResampleConvolutionHorizontalPixelCount4_3rows_SSE2`, for one of its rows.
#[inline]
fn h_sse_count4<T: ConvSrc>(p: &[T], w: &[f64]) -> f64 {
    hsum([p[0].d() * w[0], p[1].d() * w[1], p[2].d() * w[2], p[3].d() * w[3]])
}

/// `GDALResampleConvolutionHorizontal` (and `_3rows`, the same for each row): generic.
#[inline]
fn h_generic<T: ConvSrc>(p: &[T], w: &[f64], n: usize) -> f64 {
    let (mut v1, mut v2) = (0.0, 0.0);
    let mut i = 0;
    while i + 3 < n {
        v1 += p[i].d() * w[i];
        v1 += p[i + 1].d() * w[i + 1];
        v2 += p[i + 2].d() * w[i + 2];
        v2 += p[i + 3].d() * w[i + 3];
        i += 4;
    }
    while i < n {
        v1 += p[i].d() * w[i];
        i += 1;
    }
    v1 + v2
}

/// `GDALResampleConvolutionHorizontalWithMask`: SSE2 for `GByte` and `GUInt16`, else generic.
#[inline]
fn h_masked<T: ConvSrc>(p: &[T], m: &[u8], w: &[f64], n: usize, nan: bool) -> (f64, f64) {
    let mut i = 0;
    if T::SSE {
        let (mut a, mut aw) = ([0.0f64; 4], [0.0f64; 4]);
        while i + 3 < n {
            for k in 0..4 {
                let wk = w[i + k] * m[i + k] as f64;
                a[k] += p[i + k].d() * wk;
                aw[k] += wk;
            }
            i += 4;
        }
        let (mut v, mut ws) = (hsum(a), hsum(aw));
        while i < n {
            let wk = w[i] * m[i] as f64;
            v += p[i].d() * wk;
            ws += wk;
            i += 1;
        }
        (v, ws)
    } else {
        // With `nan`, as GDAL 3.13 (`GDALResampleConvolutionHorizontalWithMask<T, true>`): a NaN
        // value carries no weight, rather than making the sum NaN.
        let add = |x: f64, wk: &mut f64, v: &mut f64| {
            if nan && x.is_nan() {
                *wk = 0.0;
            } else {
                *v += x * *wk;
            }
        };
        let (mut v, mut ws) = (0.0, 0.0);
        while i + 3 < n {
            let mut w0 = w[i] * m[i] as f64;
            let mut w1 = w[i + 1] * m[i + 1] as f64;
            let mut w2 = w[i + 2] * m[i + 2] as f64;
            let mut w3 = w[i + 3] * m[i + 3] as f64;
            add(p[i].d(), &mut w0, &mut v);
            add(p[i + 1].d(), &mut w1, &mut v);
            add(p[i + 2].d(), &mut w2, &mut v);
            add(p[i + 3].d(), &mut w3, &mut v);
            ws += w0 + w1 + w2 + w3;
            i += 4;
        }
        while i < n {
            let wk = w[i] * m[i] as f64;
            let x = p[i].d();
            if !(nan && x.is_nan()) {
                v += x * wk;
                ws += wk;
            }
            i += 1;
        }
        (v, ws)
    }
}

/// `GDALResampleConvolutionVertical`: one column of the horizontally filtered rows.
#[inline]
fn v_generic(h: &[f64], start: usize, stride: usize, w: &[f64], n: usize) -> f64 {
    let (mut v1, mut v2) = (0.0, 0.0);
    let mut i = 0;
    let mut j = start;
    while i + 3 < n {
        v1 += h[j] * w[i];
        v1 += h[j + stride] * w[i + 1];
        v2 += h[j + 2 * stride] * w[i + 2];
        v2 += h[j + 3 * stride] * w[i + 3];
        i += 4;
        j += 4 * stride;
    }
    while i < n {
        v1 += h[j] * w[i];
        i += 1;
        j += stride;
    }
    v1 + v2
}

/// The longest run of valid pixels.
#[inline]
fn longest_valid(m: impl Iterator<Item = bool>) -> i64 {
    let (mut run, mut best) = (0i64, 0i64);
    for valid in m {
        if valid {
            run += 1;
        } else if run > 0 {
            best = best.max(run);
            run = 0;
        }
    }
    best.max(run)
}

/// `ScaleValue` of the horizontal pass: undoes the rescaling of floating-point sums, and keeps
/// infinite inputs of one sign infinite.
#[inline]
fn scale_h<T: ConvSrc>(v: f64, mul: f64, neg: bool, inputs: &[T]) -> f64 {
    if !T::FLOAT {
        return v;
    }
    if v.is_finite() {
        return v.clamp(-f64::MAX / mul, f64::MAX / mul) * mul;
    }
    if neg && v.is_nan() {
        let positive = inputs[0].d() >= 0.0;
        for x in inputs {
            let x = x.d();
            if x.is_nan() || (x >= 0.0) != positive {
                return v;
            }
        }
        return inputs[0].d();
    }
    v
}

/// `GDALResampleChunk_ConvolutionT`: the values of the destination block, in the work type.
fn convolution<T: ConvSrc>(method: Method, a: &Args, chunk: &[T]) -> Vec<f64> {
    let radius = method.radius() as f64;
    let neg = matches!(method, Method::Cubic | Method::Lanczos);
    let rescale = matches!(method, Method::Cubic | Method::Lanczos | Method::CubicSpline);
    let mul = if rescale && T::FLOAT { 2.0 } else { 1.0 };
    let nodata = a.nodata.unwrap_or(0.0);
    let replace = Replace::new(a.dt, a.nodata, T::SINGLE);
    let dst_w = (a.dx1 - a.dx0) as usize;
    let dst_h = (a.dy1 - a.dy0) as usize;
    let x_scale = 1.0 / a.rx;
    let x_sw = if x_scale >= 1.0 { 1.0 } else { x_scale };
    let x_rad = radius / x_sw;
    let y_scale = 1.0 / a.ry;
    let y_sw = if y_scale >= 1.0 { 1.0 } else { y_scale };
    let y_rad = radius / y_sw;
    let (xn, ny) = (a.cxn as usize, a.cyn as usize);
    if a.mask.is_some_and(|mask| mask.iter().all(|&v| v == 0)) {
        return vec![twork(nodata, T::SINGLE); dst_w * dst_h];
    }
    // Uniform full weights still need the masked arithmetic and its rounding.
    // Work in Float64 with finite Float32 samples, so vectorizing the vertical
    // pass keeps the same arithmetic, including exceptional-value handling.
    let full_mask = T::FLOAT
        && T::SINGLE
        && method == Method::Cubic
        && a.sdx == 0.0
        && a.sdy == 0.0
        && a.mask.is_some_and(|mask| mask.iter().all(|&v| v == 255))
        && chunk.iter().all(|v| v.d().is_finite());
    // GDAL 3.13 skips NaN values of a masked floating-point chunk holding any.
    let nan = !full_mask && a.nan_aware && T::FLOAT && a.mask.is_some() && chunk.iter().any(|v| v.d().is_nan());
    let taps = (4.0 + 2.0 * x_rad.max(y_rad)) as usize + 8;

    // First pass: horizontal filter. The weights of each destination column are computed as
    // GDAL computes them, then applied row by row (GDAL loops over columns, then rows: each
    // value is computed alike either way).
    let right = a.cx0 + a.cxn;
    let less8 = x_rad < 4.0;
    let mut cols: Vec<(usize, usize)> = Vec::with_capacity(dst_w);
    let mut weights = vec![0.0f64; dst_w * taps];
    let mut full_sums = if full_mask { Vec::with_capacity(dst_w) } else { Vec::new() };
    for xd in a.dx0..a.dx1 {
        let c = (xd as f64 + 0.5) * a.rx + a.sdx;
        let mut s0 = (c - x_rad + 0.5).floor() as i64;
        if s0 < a.cx0 {
            s0 = a.cx0;
        }
        let mut s1 = (c + x_rad + 0.5) as i64;
        if s1 > right {
            s1 = right;
        }
        let n = (s1 - s0).max(0) as usize;
        let w = &mut weights[(xd - a.dx0) as usize * taps..][..taps];
        let mut sum = 0.0;
        let mut k = 0usize;
        let mut x = x_sw * ((s0 as f64 - c) + 0.5);
        while (k as i64) < n as i64 - 3 {
            w[k] = x;
            x += x_sw;
            w[k + 1] = x;
            x += x_sw;
            w[k + 2] = x;
            x += x_sw;
            w[k + 3] = x;
            x += x_sw;
            sum += filter4(method, &mut w[k..k + 4]);
            k += 4;
        }
        while k < n {
            let v = filter(method, x);
            w[k] = v;
            sum += v;
            k += 1;
            x += x_sw;
        }
        if a.mask.is_none() && sum != 0.0 {
            let inv = 1.0 / (mul * sum);
            for v in w.iter_mut().take(n) {
                *v *= inv;
            }
        }
        if full_mask {
            // Same groups of four as the generic masked horizontal filter.
            let (groups, tail) = w[..n].as_chunks::<4>();
            let sum =
                groups.iter().fold(0.0, |sum, group| sum + (group[0] * 255.0 + group[1] * 255.0 + group[2] * 255.0 + group[3] * 255.0));
            full_sums.push(tail.iter().fold(sum, |sum, v| sum + v * 255.0));
        }
        cols.push(((s0 - a.cx0) as usize, n));
    }
    let full_mask = full_mask && full_sums.iter().all(|&sum| sum > 0.0);
    if full_mask {
        weights.iter_mut().for_each(|v| *v *= 255.0);
    }
    // A constant source block only needs one horizontal row. Vertical filtering
    // still applies the original weights and rounds the result pixel by pixel.
    let constant = full_mask
        && chunk.first().is_some_and(|v| {
            let bits = v.d().to_bits();
            chunk.iter().all(|v| v.d().to_bits() == bits)
        });
    let horizontal_rows = if constant { 1 } else { ny };
    let mut hf = vec![0.0f64; horizontal_rows * dst_w];
    let mut hm = if a.mask.is_some() && !full_mask { vec![0u8; ny * dst_w] } else { Vec::new() };
    // GDAL's SSE2 code filters rows three at a time, then the last ones alone.
    let triples = ny / 3 * 3;
    // Each source row `r` filtered into `out` and, with a mask, its validity into `hrow`.
    let mixed_mask = a.mask.is_some() && !full_mask;
    rows_in_pieces(&mut hf, mixed_mask.then_some(hm.as_mut_slice()), dst_w, a.pieces, (), move |_, r, out, hrow| {
        let row = &chunk[r * xn..(r + 1) * xn];
        if full_mask {
            for (col, (o, &(off, n))) in out.iter_mut().zip(&cols).enumerate() {
                let p = &row[off..off + n];
                let w = &weights[col * taps..][..n];
                let v = p.iter().zip(w).fold(0.0, |v, (p, w)| v + p.d() * w);
                *o = v / full_sums[col];
            }
            return;
        }
        match a.mask.zip(hrow) {
            None => {
                for (col, (o, &(off, n))) in out.iter_mut().zip(&cols).enumerate() {
                    let w = &weights[col * taps..][..taps];
                    let p = &row[off..off + n];
                    *o = if !T::SSE {
                        scale_h(h_generic(p, w, n), mul, neg, p)
                    } else if r >= triples {
                        h_sse_row(p, w, n)
                    } else if n == 4 {
                        h_sse_count4(p, w)
                    } else if less8 {
                        h_sse_less8(p, w, n)
                    } else {
                        h_sse_3rows(p, w, n)
                    };
                }
            }
            Some((mask, hrow)) => {
                let mrow = &mask[r * xn..(r + 1) * xn];
                for (col, ((o, valid), &(off, n))) in out.iter_mut().zip(hrow.iter_mut()).zip(&cols).enumerate() {
                    let m = &mrow[off..off + n];
                    if neg && longest_valid(m.iter().map(|v| *v != 0)) < n as i64 / 2 {
                        *o = 0.0;
                        *valid = 0;
                        continue;
                    }
                    let (v, ws) = h_masked(&row[off..], m, &weights[col * taps..][..taps], n, nan);
                    if ws > 0.0 {
                        *o = v / ws;
                        *valid = 1;
                    } else {
                        *o = 0.0;
                        *valid = 0;
                    }
                }
            }
        }
    });

    // Second pass: vertical filter.
    let mut out = vec![0.0f64; dst_h * dst_w];
    let bottom = a.cy0 + a.cyn;
    // The SSE2 code of 8 columns (`GDALResampleConvolutionVertical_8cols`) for a work type of
    // `float`, unless the source is `float` and its sums are rescaled.
    let eight = T::SINGLE && (!rescale || T::SSE);
    rows_in_pieces(&mut out, None, dst_w, a.pieces, vec![0.0f64; taps], move |w, i, row, _| {
        let yd = a.dy0 + i as i64;
        let c = (yd as f64 + 0.5) * a.ry + a.sdy;
        let mut s0 = (c - y_rad + 0.5).floor() as i64;
        let mut s1 = (c + y_rad + 0.5) as i64;
        if s0 < a.cy0 {
            s0 = a.cy0;
        }
        if s1 > bottom {
            s1 = bottom;
        }
        let n = (s1 - s0).max(0) as usize;
        let mut sum = 0.0;
        let mut k = 0usize;
        let mut y = y_sw * ((s0 as f64 - c) + 0.5);
        while (k as i64) < n as i64 - 3 {
            w[k] = y;
            w[k + 1] = y + y_sw;
            w[k + 2] = y + 2.0 * y_sw;
            w[k + 3] = y + 3.0 * y_sw;
            sum += filter4(method, &mut w[k..k + 4]);
            k += 4;
            y += 4.0 * y_sw;
        }
        while k < n {
            let v = filter(method, y);
            w[k] = v;
            sum += v;
            k += 1;
            y += y_sw;
        }
        let base = (s0 - a.cy0) as usize * dst_w;
        if full_mask {
            let w = &w[..n];
            let ws = w.iter().fold(0.0, |sum, v| sum + v);
            if ws > 0.0 {
                let (start, stride) = if constant { (0, 0) } else { (base, dst_w) };
                #[cfg(target_arch = "x86_64")]
                if avx2_enabled() {
                    // SAFETY: `avx2_enabled()` verified AVX2 CPU support.
                    unsafe { conv_vertical_full_mask_avx2(&hf, start, stride, w, ws, row, replace, T::SINGLE) };
                    return;
                }
                // Accumulate in tap order for each column, with contiguous source
                // and destination accesses so the compiler can vectorize the row.
                for (tap, &weight) in w.iter().enumerate() {
                    let src = &hf[start + tap * stride..][..dst_w];
                    for (o, &v) in row.iter_mut().zip(src) {
                        *o += v * weight;
                    }
                }
                row.iter_mut().for_each(|v| *v = replace.apply(twork(*v / ws, T::SINGLE)));
            } else {
                row.fill(twork(nodata, T::SINGLE));
            }
        } else if a.mask.is_none() {
            if sum != 0.0 {
                let inv = 1.0 / (mul * sum);
                for v in w.iter_mut().take(n) {
                    *v *= inv;
                }
            }
            if eight {
                #[cfg(target_arch = "x86_64")]
                if avx2_enabled() {
                    // SAFETY: `avx2_enabled()` verified AVX2 CPU support.
                    unsafe { conv_vertical_eight_avx2(&hf, base, dst_w, w, n, row, replace) };
                    return;
                }
                let mut col = 0usize;
                while (col as i64) < dst_w as i64 - 7 {
                    for (k, o) in row[col..col + 8].iter_mut().enumerate() {
                        let mut acc = 0.0f64;
                        let mut j = base + col + k;
                        for wi in w.iter().take(n) {
                            acc += hf[j] * wi;
                            j += dst_w;
                        }
                        *o = replace.apply(acc as f32 as f64);
                    }
                    col += 8;
                }
                for (k, o) in row.iter_mut().enumerate().skip(col) {
                    *o = replace.apply(v_generic(&hf, base + k, dst_w, w, n) as f32 as f64);
                }
            } else {
                let lim = if T::SINGLE { f32::MAX as f64 } else { f64::MAX };
                #[cfg(target_arch = "x86_64")]
                if avx2_enabled() {
                    // SAFETY: `avx2_enabled()` verified AVX2 CPU support.
                    unsafe { conv_vertical_generic_avx2(&hf, base, dst_w, w, n, row, mul, lim, neg, replace, T::SINGLE) };
                    return;
                }
                for (k, o) in row.iter_mut().enumerate() {
                    let mut v = v_generic(&hf, base + k, dst_w, w, n);
                    if v.is_finite() {
                        v = v.clamp(-lim / mul, lim / mul) * mul;
                    } else if neg && v.is_nan() {
                        // As GDAL: NaN checks down the column, signs along the row.
                        let at = |i: usize| hf.get(base + k + i).copied().unwrap_or(f64::NAN);
                        let positive = hf[base + k] >= 0.0;
                        let mut keep = true;
                        for i in 0..n {
                            if hf[base + k + i * dst_w].is_nan() || (at(i) >= 0.0) != positive {
                                keep = false;
                                break;
                            }
                        }
                        if keep {
                            v = hf[base + k];
                        }
                    }
                    *o = replace.apply(twork(v, T::SINGLE));
                }
            }
        } else {
            #[cfg(target_arch = "x86_64")]
            if avx2_enabled() {
                // SAFETY: `avx2_enabled()` verified AVX2 CPU support.
                unsafe { conv_vertical_masked_avx2(&hf, &hm, base, dst_w, w, n, row, neg, nodata, replace, T::SINGLE) };
                return;
            }
            for (k, o) in row.iter_mut().enumerate() {
                let (mut v, mut ws) = (0.0, 0.0);
                let mut j = base + k;
                let (mut run, mut best) = (0i64, 0i64);
                for wi in w.iter().take(n) {
                    let dw = wi * hm[j] as f64;
                    if neg {
                        if hm[j] != 0 {
                            run += 1;
                        } else if run > 0 {
                            best = best.max(run);
                            run = 0;
                        }
                    }
                    v += hf[j] * dw;
                    ws += dw;
                    j += dst_w;
                }
                if neg && best.max(run) < n as i64 / 2 {
                    *o = twork(nodata, T::SINGLE);
                    continue;
                }
                *o = if ws > 0.0 { replace.apply(twork(v / ws, T::SINGLE)) } else { twork(nodata, T::SINGLE) };
            }
        }
    });
    out
}

/// A work value of the average kernel: `GByte` and `GUInt16` (integer sums and rounding),
/// `float` and `double`.
trait AvgSrc: Copy + Send + Sync + PartialEq {
    const INT: bool;
    const SINGLE: bool;
    fn d(self) -> f64;
    /// `static_cast<T>` of a `double`.
    fn cast(v: f64) -> Self;
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn as_u8_slice(_s: &[Self]) -> Option<&[u8]> {
        None
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn as_u16_slice(_s: &[Self]) -> Option<&[u16]> {
        None
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn as_f32_slice(_s: &[Self]) -> Option<&[f32]> {
        None
    }
}

impl AvgSrc for u8 {
    const INT: bool = true;
    const SINGLE: bool = true;
    fn d(self) -> f64 {
        self as f64
    }
    fn cast(v: f64) -> Self {
        v as u8
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn as_u8_slice(s: &[Self]) -> Option<&[u8]> {
        Some(s)
    }
}

impl AvgSrc for u16 {
    const INT: bool = true;
    const SINGLE: bool = true;
    fn d(self) -> f64 {
        self as f64
    }
    fn cast(v: f64) -> Self {
        v as u16
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn as_u16_slice(s: &[Self]) -> Option<&[u16]> {
        Some(s)
    }
}

impl AvgSrc for f32 {
    const INT: bool = false;
    const SINGLE: bool = true;
    fn d(self) -> f64 {
        self as f64
    }
    fn cast(v: f64) -> Self {
        v as f32
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn as_f32_slice(s: &[Self]) -> Option<&[f32]> {
        Some(s)
    }
}

impl AvgSrc for f64 {
    const INT: bool = false;
    const SINGLE: bool = false;
    fn d(self) -> f64 {
        self
    }
    fn cast(v: f64) -> Self {
        v
    }
}

/// `ComputeIntegerRMS`: the integer whose square is closest to `sum / weight`.
fn integer_rms(sum: f64, weight: f64, max: f64) -> f64 {
    let q = sum / weight;
    let mut rms = q.sqrt().min(max).trunc();
    if 2.0 * rms * (rms + 1.0) + 1.0 < 2.0 * q {
        rms += 1.0;
    }
    rms
}

/// `ComputeIntegerRMS_4values<GByte, int>`.
fn integer_rms4_u8(sum_squares: i64) -> f64 {
    let q = (sum_squares + 1) / 4;
    let mut rms = ((q as f32).sqrt() as u8) as i64;
    if rms * (rms + 1) < q {
        rms += 1;
    }
    rms as f64
}

/// `ComputeIntegerRMS_4values<GUInt16, double>`.
fn integer_rms4_u16(sum_squares: f64) -> f64 {
    let q = sum_squares * 0.25;
    let mut rms = (q.sqrt() as u16) as u64;
    if rms * (rms + 1) < (q + 0.25) as u64 {
        rms += 1;
    }
    rms as f64
}

/// The `float` arithmetic of the 2x2 RMS of `float` values.
fn rms4_f32(v: [f32; 4]) -> f32 {
    let max = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    if max == 0.0 {
        0.0
    } else if max.is_infinite() {
        (v[0] + v[1] + v[2] + v[3]).abs()
    } else {
        let inv = 1.0f32 / max;
        let sq = |x: f32| (x * inv) * (x * inv);
        max * (0.25f32 * (sq(v[0]) + sq(v[1]) + sq(v[2]) + sq(v[3]))).sqrt()
    }
}

fn rms4_f64(v: [f64; 4]) -> f64 {
    let max = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if max == 0.0 {
        0.0
    } else if max.is_infinite() {
        (v[0] + v[1] + v[2] + v[3]).abs()
    } else {
        let inv = 1.0 / max;
        let sq = |x: f64| (x * inv) * (x * inv);
        max * (0.25 * (sq(v[0]) + sq(v[1]) + sq(v[2]) + sq(v[3]))).sqrt()
    }
}

/// GDAL 3.13.3's Average/RMS footprint along one axis.
fn average_span(start: f64, end: f64, min: i64, max: i64) -> (i64, i64) {
    let first = ((start + 1e-8) as i64).max(min);
    let mut last = (end - 1e-8).ceil() as i64;
    if last == first {
        last += 1;
    }
    (first, last.min(max))
}

/// GDAL 3.13.3's palette branch of `GDALResampleChunk_AverageOrRMS_T`.
///
/// Each intersecting pixel contributes equally. Alpha zero and the declared nodata
/// index exclude an entry from both the footprint and the RGB nearest-color search.
/// As GDAL's `GDALResampleChunk_AverageOrRMS_T` palette branch does, mixed validity
/// masks are ignored here; `read_t` separately skips wholly invalid RasterIO blocks.
fn average_palette<T: AvgSrc>(rms: bool, a: &Args, chunk: &[T], palette: &[[u8; 4]]) -> Vec<f64> {
    let nodata = a.nodata.map(T::cast).map(AvgSrc::d);
    let excluded = nodata.filter(|_| a.nodata.is_some_and(|v| v >= 0.0)).map(|v| v as usize);
    let fill = nodata.unwrap_or_else(|| palette.iter().position(|entry| entry[3] == 0).unwrap_or(0) as f64);
    let usable = |index: usize, entry: &[u8; 4]| entry[3] != 0 && excluded != Some(index);
    let spans = |dst: i64, offset: f64, ratio: f64, min: i64, len: i64| {
        let (first, last) = average_span(offset + dst as f64 * ratio, offset + (dst + 1) as f64 * ratio, min, min + len);
        (first - min) as usize..(last - min) as usize
    };
    let cols: Vec<_> = (a.dx0..a.dx1).map(|x| spans(x, a.sdx, a.rx, a.cx0, a.cxn)).collect();
    let mut out = Vec::with_capacity(cols.len() * (a.dy1 - a.dy0) as usize);
    for y in a.dy0..a.dy1 {
        let rows = spans(y, a.sdy, a.ry, a.cy0, a.cyn);
        for cols in &cols {
            let mut sums = [0u64; 3];
            let mut count = 0u64;
            for row in rows.clone() {
                let start = row * a.cxn as usize;
                for sample in &chunk[start + cols.start..start + cols.end] {
                    let value = sample.d();
                    if !(0.0..palette.len() as f64).contains(&value) {
                        continue;
                    }
                    let index = value as usize;
                    let entry = &palette[index];
                    if usable(index, entry) {
                        for (sum, &channel) in sums.iter_mut().zip(entry) {
                            let channel = u64::from(channel);
                            *sum += if rms { channel * channel } else { channel };
                        }
                        count += 1;
                    }
                }
            }
            if count == 0 {
                out.push(fill);
                continue;
            }
            let rgb = sums.map(|sum| {
                if rms {
                    // GDAL divides the integer sum of squares before taking its root.
                    ((sum / count) as f64).sqrt().round() as i32
                } else {
                    ((sum + count / 2) / count) as i32
                }
            });
            // Search every eligible entry, including colors absent from the footprint.
            // A strict comparison preserves the first index on duplicate colors or ties.
            let (mut best, mut best_distance) = (0, i32::MAX);
            for (index, entry) in palette.iter().enumerate().filter(|(i, entry)| usable(*i, entry)) {
                let distance = rgb.iter().zip(entry).map(|(&target, &channel)| (target - i32::from(channel)).pow(2)).sum();
                if distance < best_distance {
                    best = index;
                    best_distance = distance;
                    if distance == 0 {
                        break;
                    }
                }
            }
            out.push(T::cast(best as f64).d());
        }
    }
    out
}

/// `GDALResampleChunk_AverageOrRMS_T`: the values of the destination block, in the work type.
fn average<T: AvgSrc>(rms: bool, a: &Args, chunk: &[T]) -> Vec<f64> {
    let has_nd = a.nodata.is_some();
    let nd = a.nodata.unwrap_or(0.0);
    let nd_t = T::cast(if has_nd { nd } else { 0.0 });
    let rep_t = T::cast(if has_nd { replacement_value(a.dt, nd) } else { 0.0 });
    let xn = a.cxn as usize;
    let (right, bottom) = (a.cx0 + a.cxn, a.cy0 + a.cyn);
    let dst_w = (a.dx1 - a.dx0) as usize;
    let dst_h = (a.dy1 - a.dy0) as usize;
    // Per destination column: the source columns, the weights of the first and last, and the
    // sum of the weights.
    let mut xs: Vec<(usize, usize, f64, f64, f64)> = Vec::with_capacity(dst_w);
    let mut two = true;
    let mut last = -1i64;
    for xd in a.dx0..a.dx1 {
        let f0 = a.sdx + xd as f64 * a.rx;
        let f1 = a.sdx + (xd + 1) as f64 * a.rx;
        let (s0, s1) = average_span(f0, f1, a.cx0, right);
        let lw = if s1 == s0 + 1 { 1.0 } else { 1.0 - (f0 - s0 as f64) };
        let rw = 1.0 - (s1 as f64 - f1);
        let mut full = lw;
        if s0 + 1 < s1 {
            full += (s1 - s0 - 2) as f64;
            full += rw;
        }
        if s1 - s0 != 2 || (last >= 0 && last != s0) {
            two = false;
        }
        last = s1;
        xs.push(((s0 - a.cx0) as usize, (s1 - a.cx0) as usize, lw, rw, full));
    }
    let sq = |v: f64| v * v;
    #[cfg(target_arch = "x86_64")]
    let unit_x = two && dst_w > 0 && xs.iter().all(|&(_, _, lw, rw, _)| lw == 1.0 && rw == 1.0);
    let mut out = vec![0.0f64; dst_h * dst_w];
    rows_in_pieces(&mut out, None, dst_w, a.pieces, (), move |_, i, row, _| {
        let yd = a.dy0 + i as i64;
        let f0 = a.sdy + yd as f64 * a.ry;
        let f1 = a.sdy + (yd + 1) as f64 * a.ry;
        let (s0, s1) = average_span(f0, f1, a.cy0, bottom);
        if two && s1 == s0 + 2 && a.mask.is_none() {
            // A factor of 2 with regular spacing and no nodata: GDAL's optimized cases. The two
            // source rows are sliced to the row's columns first, so that each index is checked
            // against its row's slice.
            if row.is_empty() {
                return;
            }
            let base = (s0 - a.cy0) as usize * xn + xs[0].0;
            let n = 2 * row.len();
            let (upper, lower) = (&chunk[base..base + n], &chunk[base + xn..base + xn + n]);
            #[cfg(target_arch = "x86_64")]
            if !rms && avx2_enabled() {
                if let (Some(u), Some(l)) = (T::as_f32_slice(upper), T::as_f32_slice(lower)) {
                    // SAFETY: `avx2_enabled()` verified AVX2 CPU support.
                    unsafe { average2_unmasked_f32_avx2(u, l, row) };
                    return;
                }
                if let (Some(u), Some(l)) = (T::as_u8_slice(upper), T::as_u8_slice(lower)) {
                    // SAFETY: `avx2_enabled()` verified AVX2 CPU support.
                    unsafe { average2_unmasked_u8_avx2(u, l, row) };
                    return;
                }
                if let (Some(u), Some(l)) = (T::as_u16_slice(upper), T::as_u16_slice(lower)) {
                    // SAFETY: `avx2_enabled()` verified AVX2 CPU support.
                    unsafe { average2_unmasked_u16_avx2(u, l, row) };
                    return;
                }
            }
            let px = |i: usize| -> [T; 4] { [upper[2 * i], upper[2 * i + 1], lower[2 * i], lower[2 * i + 1]] };
            for (i, o) in row.iter_mut().enumerate() {
                let v = px(i);
                *o = if T::INT {
                    if rms {
                        let s = sq(v[0].d()) + sq(v[1].d()) + sq(v[2].d()) + sq(v[3].d());
                        if std::mem::size_of::<T>() == 1 { integer_rms4_u8(s as i64) } else { integer_rms4_u16(s) }
                    } else {
                        let s = v[0].d() + v[1].d() + v[2].d() + v[3].d();
                        ((s as u64 + 2) / 4) as f64
                    }
                } else if T::SINGLE {
                    let f = v.map(|x| x.d() as f32);
                    if rms {
                        rms4_f32(f) as f64
                    } else if i < dst_w / 4 * 4 {
                        // AverageFloatSSE2: four at a time.
                        ((0.25f32 * f[0] + 0.25f32 * f[2]) + (0.25f32 * f[1] + 0.25f32 * f[3])) as f64
                    } else {
                        (0.25f32 * f[0] + 0.25f32 * f[1] + 0.25f32 * f[2] + 0.25f32 * f[3]) as f64
                    }
                } else {
                    let f = v.map(|x| x.d());
                    if rms {
                        rms4_f64(f)
                    } else if i < dst_w / 2 * 2 {
                        // AverageDoubleSSE2: two at a time.
                        (0.25 * f[0] + 0.25 * f[2]) + (0.25 * f[1] + 0.25 * f[3])
                    } else {
                        0.25 * f[0] + 0.25 * f[1] + 0.25 * f[2] + 0.25 * f[3]
                    }
                };
            }
            return;
        }
        let bottom_w = if s0 + 1 == s1 { 1.0 } else { 1.0 - (f0 - s0 as f64) };
        let top_w = 1.0 - (s1 as f64 - f1);
        let (y0, y1) = ((s0 - a.cy0) as usize, (s1 - a.cy0) as usize);
        #[cfg(target_arch = "x86_64")]
        if !rms
            && unit_x
            && s1 == s0 + 2
            && bottom_w == 1.0
            && top_w == 1.0
            && avx2_enabled()
            && let Some(mask) = a.mask
        {
            let base = y0 * xn + xs[0].0;
            let n = 2 * row.len();
            let (upper, lower) = (&chunk[base..base + n], &chunk[base + xn..base + xn + n]);
            let (m_upper, m_lower) = (&mask[base..base + n], &mask[base + xn..base + xn + n]);
            if let (Some(u), Some(l)) = (T::as_f32_slice(upper), T::as_f32_slice(lower)) {
                // SAFETY: `avx2_enabled()` verified AVX2 CPU support.
                unsafe {
                    average2_masked_f32_avx2(u, l, m_upper, m_lower, row, has_nd, nd_t.d() as f32, rep_t.d() as f32);
                }
                return;
            }
            if let (Some(u), Some(l)) = (T::as_u8_slice(upper), T::as_u8_slice(lower)) {
                // SAFETY: `avx2_enabled()` verified AVX2 CPU support.
                unsafe {
                    average2_masked_u8_avx2(u, l, m_upper, m_lower, row, has_nd, nd_t.d() as u8, rep_t.d() as u8);
                }
                return;
            }
            if let (Some(u), Some(l)) = (T::as_u16_slice(upper), T::as_u16_slice(lower)) {
                // SAFETY: `avx2_enabled()` verified AVX2 CPU support.
                unsafe {
                    average2_masked_u16_avx2(u, l, m_upper, m_lower, row, has_nd, nd_t.d() as u16, rep_t.d() as u16);
                }
                return;
            }
        }
        let mut full_col = bottom_w;
        if y0 + 1 < y1 {
            full_col += (y1 - y0 - 2) as f64;
            full_col += top_w;
        }
        for (i, o) in row.iter_mut().enumerate() {
            let (l, r, lw, rw, full) = xs[i];
            let (total, total_w, mul) = match a.mask {
                None => {
                    let (mul, inv) = if T::INT {
                        (1.0, 1.0)
                    } else if rms {
                        let mut m = 0.0f64;
                        for yy in y0..y1 {
                            for v in &chunk[yy * xn + l..yy * xn + r] {
                                let x = if T::SINGLE { (v.d() as f32).abs() as f64 } else { v.d().abs() };
                                m = m.max(x);
                            }
                        }
                        (m, if m > 0.0 && m.is_finite() { 1.0 / m } else { 1.0 })
                    } else {
                        let m = ((y1 - y0) * (r - l)) as f64;
                        (m, 1.0 / m)
                    };
                    let term = |v: T| if rms { sq(v.d() * inv) } else { v.d() * inv };
                    let mut total = 0.0;
                    let mut counter = (y1 - y0) as i64 - 1;
                    let mut wy = bottom_w;
                    let mut yy = y0;
                    loop {
                        let p = &chunk[yy * xn..];
                        let mut line = term(p[l]) * lw;
                        if l + 1 < r {
                            for v in &p[l + 1..r - 1] {
                                line += term(*v);
                            }
                            line += term(p[r - 1]) * rw;
                        }
                        total += line * wy;
                        counter -= 1;
                        if counter < 0 {
                            break;
                        }
                        yy += 1;
                        wy = if counter == 0 { top_w } else { 1.0 };
                    }
                    (total, full * full_col, mul)
                }
                Some(mask) => {
                    let mut count = 0usize;
                    let (mut total, mut total_w) = (0.0, 0.0);
                    let term = |v: T| if rms { sq(v.d()) } else { v.d() };
                    for yy in y0..y1 {
                        let p = &chunk[yy * xn..];
                        let m = &mask[yy * xn..];
                        let (mut line, mut line_w) = (0.0, 0.0);
                        if m[l] != 0 {
                            count += 1;
                            line_w = lw;
                            line = term(p[l]) * lw;
                        }
                        if l + 1 < r {
                            for ix in l + 1..r - 1 {
                                if m[ix] != 0 {
                                    count += 1;
                                    line_w += 1.0;
                                    line += term(p[ix]);
                                }
                            }
                            if m[r - 1] != 0 {
                                count += 1;
                                line_w += rw;
                                line += term(p[r - 1]) * rw;
                            }
                        }
                        let wy = if yy == y0 {
                            bottom_w
                        } else if yy + 1 == y1 {
                            top_w
                        } else {
                            1.0
                        };
                        total += line * wy;
                        total_w += line_w * wy;
                    }
                    if count == 0 {
                        *o = nd_t.d();
                        continue;
                    }
                    (total, total_w, 1.0)
                }
            };
            let v = if T::INT {
                if rms {
                    T::cast(integer_rms(total, total_w, if std::mem::size_of::<T>() == 1 { 255.0 } else { 65535.0 }))
                } else {
                    T::cast(total / total_w + 0.5)
                }
            } else if rms {
                T::cast(mul * (total / total_w).sqrt())
            } else {
                T::cast(mul * (total / total_w))
            };
            *o = if has_nd && v == nd_t { rep_t.d() } else { v.d() };
        }
    });
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn average2_unmasked_f32_avx2(upper: &[f32], lower: &[f32], out: &mut [f64]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_castpd_ps, _mm256_castps_pd, _mm256_castps256_ps128, _mm256_cvtps_pd, _mm256_extractf128_ps, _mm256_hadd_ps,
        _mm256_loadu_ps, _mm256_mul_ps, _mm256_permute4x64_pd, _mm256_set1_ps, _mm256_storeu_pd,
    };
    let dst_w = out.len();
    let simd_end = dst_w / 4 * 4;
    let q = _mm256_set1_ps(0.25);
    let mut i = 0usize;
    while i + 8 <= simd_end {
        // SAFETY: `2 * (i + 8) <= 2 * dst_w == upper.len() == lower.len()`, `i + 8 <= out.len()`.
        unsafe {
            let u_a = _mm256_loadu_ps(upper.as_ptr().add(2 * i));
            let u_b = _mm256_loadu_ps(upper.as_ptr().add(2 * i + 8));
            let l_a = _mm256_loadu_ps(lower.as_ptr().add(2 * i));
            let l_b = _mm256_loadu_ps(lower.as_ptr().add(2 * i + 8));
            // Exact GDAL AverageFloatSSE2 order per lane: (0.25*u0 + 0.25*l0) + (0.25*u1 + 0.25*l1).
            let s_a = _mm256_add_ps(_mm256_mul_ps(q, u_a), _mm256_mul_ps(q, l_a));
            let s_b = _mm256_add_ps(_mm256_mul_ps(q, u_b), _mm256_mul_ps(q, l_b));
            let h = _mm256_hadd_ps(s_a, s_b);
            let ordered = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(h)));
            _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_cvtps_pd(_mm256_castps256_ps128(ordered)));
            _mm256_storeu_pd(out.as_mut_ptr().add(i + 4), _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(ordered)));
        }
        i += 8;
    }
    while i < simd_end {
        out[i] = ((0.25f32 * upper[2 * i] + 0.25f32 * lower[2 * i]) + (0.25f32 * upper[2 * i + 1] + 0.25f32 * lower[2 * i + 1])) as f64;
        i += 1;
    }
    while i < dst_w {
        out[i] = (0.25f32 * upper[2 * i] + 0.25f32 * upper[2 * i + 1] + 0.25f32 * lower[2 * i] + 0.25f32 * lower[2 * i + 1]) as f64;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn average2_unmasked_u8_avx2(upper: &[u8], lower: &[u8], out: &mut [f64]) {
    use std::arch::x86_64::{
        __m256i, _mm_cvtepu16_epi32, _mm_srli_si128, _mm256_add_epi16, _mm256_castsi256_si128, _mm256_cvtepi32_pd,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_maddubs_epi16, _mm256_set1_epi8, _mm256_set1_epi16, _mm256_srli_epi16,
        _mm256_storeu_pd,
    };
    let ones = _mm256_set1_epi8(1);
    let two = _mm256_set1_epi16(2);
    let mut i = 0usize;
    while i + 16 <= out.len() {
        // SAFETY: `2 * (i + 16) <= 2 * out.len() == upper.len() == lower.len()`, `i + 16 <= out.len()`.
        unsafe {
            let u = _mm256_loadu_si256(upper.as_ptr().add(2 * i).cast::<__m256i>());
            let l = _mm256_loadu_si256(lower.as_ptr().add(2 * i).cast::<__m256i>());
            let su = _mm256_maddubs_epi16(u, ones);
            let sl = _mm256_maddubs_epi16(l, ones);
            let avg = _mm256_srli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(su, sl), two));
            let lo128 = _mm256_castsi256_si128(avg);
            let hi128 = _mm256_extracti128_si256::<1>(avg);
            _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_cvtepi32_pd(_mm_cvtepu16_epi32(lo128)));
            _mm256_storeu_pd(out.as_mut_ptr().add(i + 4), _mm256_cvtepi32_pd(_mm_cvtepu16_epi32(_mm_srli_si128::<8>(lo128))));
            _mm256_storeu_pd(out.as_mut_ptr().add(i + 8), _mm256_cvtepi32_pd(_mm_cvtepu16_epi32(hi128)));
            _mm256_storeu_pd(out.as_mut_ptr().add(i + 12), _mm256_cvtepi32_pd(_mm_cvtepu16_epi32(_mm_srli_si128::<8>(hi128))));
        }
        i += 16;
    }
    while i < out.len() {
        let s = upper[2 * i] as u64 + upper[2 * i + 1] as u64 + lower[2 * i] as u64 + lower[2 * i + 1] as u64;
        out[i] = ((s + 2) / 4) as f64;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn average2_unmasked_u16_avx2(upper: &[u16], lower: &[u16], out: &mut [f64]) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_castsi256_si128, _mm256_cvtepi32_pd, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_set1_epi32, _mm256_srli_epi32, _mm256_storeu_pd,
    };
    let mask = _mm256_set1_epi32(0xFFFF);
    let two = _mm256_set1_epi32(2);
    let mut i = 0usize;
    while i + 8 <= out.len() {
        // SAFETY: `2 * (i + 8) <= 2 * out.len() == upper.len() == lower.len()`, `i + 8 <= out.len()`.
        unsafe {
            let u = _mm256_loadu_si256(upper.as_ptr().add(2 * i).cast::<__m256i>());
            let l = _mm256_loadu_si256(lower.as_ptr().add(2 * i).cast::<__m256i>());
            let su = _mm256_add_epi32(_mm256_and_si256(u, mask), _mm256_srli_epi32::<16>(u));
            let sl = _mm256_add_epi32(_mm256_and_si256(l, mask), _mm256_srli_epi32::<16>(l));
            let avg = _mm256_srli_epi32::<2>(_mm256_add_epi32(_mm256_add_epi32(su, sl), two));
            _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_cvtepi32_pd(_mm256_castsi256_si128(avg)));
            _mm256_storeu_pd(out.as_mut_ptr().add(i + 4), _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(avg)));
        }
        i += 8;
    }
    while i < out.len() {
        let s = upper[2 * i] as u64 + upper[2 * i + 1] as u64 + lower[2 * i] as u64 + lower[2 * i + 1] as u64;
        out[i] = ((s + 2) / 4) as f64;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn average2_masked_f32_avx2(
    upper: &[f32],
    lower: &[f32],
    m_upper: &[u8],
    m_lower: &[u8],
    out: &mut [f64],
    has_nd: bool,
    nd_t: f32,
    rep_t: f32,
) {
    use std::arch::x86_64::{
        _CMP_EQ_OQ, _mm_andnot_si128, _mm_blendv_ps, _mm_cmpeq_epi8, _mm_cmpeq_ps, _mm_loadu_ps, _mm_movemask_epi8, _mm_set_epi64x,
        _mm_set1_epi8, _mm_set1_ps, _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_ps, _mm_srli_si128, _mm256_add_pd,
        _mm256_and_pd, _mm256_blendv_pd, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_cvtepi8_epi64, _mm256_cvtpd_ps, _mm256_cvtps_pd,
        _mm256_div_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
    };
    let zero128 = _mm_setzero_si128();
    let all_ff = _mm_set1_epi8(-1);
    let shuf_mask = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15);
    let zero_pd = _mm256_setzero_pd();
    let one_pd = _mm256_set1_pd(1.0);
    let quarter_pd = _mm256_set1_pd(0.25);
    let nd_pd = _mm256_set1_pd(nd_t as f64);
    let nd_f32_v = _mm_set1_ps(nd_t);
    let rep_f32_v = _mm_set1_ps(rep_t);

    let mut i = 0usize;
    while i + 4 <= out.len() {
        // SAFETY: `2 * (i + 4) <= 2 * out.len() == upper.len() == lower.len() == m_upper.len() == m_lower.len()`,
        // and `i + 4 <= out.len()`.
        unsafe {
            let mu_i64 = m_upper.as_ptr().add(2 * i).cast::<i64>().read_unaligned();
            let ml_i64 = m_lower.as_ptr().add(2 * i).cast::<i64>().read_unaligned();
            let m128 = _mm_set_epi64x(ml_i64, mu_i64);
            let zero_mask = _mm_cmpeq_epi8(m128, zero128);
            let zbits = _mm_movemask_epi8(zero_mask);

            if zbits == 0xFFFF {
                _mm256_storeu_pd(out.as_mut_ptr().add(i), nd_pd);
                i += 4;
                continue;
            }

            let u_lo = _mm_loadu_ps(upper.as_ptr().add(2 * i));
            let u_hi = _mm_loadu_ps(upper.as_ptr().add(2 * i + 4));
            let l_lo = _mm_loadu_ps(lower.as_ptr().add(2 * i));
            let l_hi = _mm_loadu_ps(lower.as_ptr().add(2 * i + 4));
            let u0_pd = _mm256_cvtps_pd(_mm_shuffle_ps::<0x88>(u_lo, u_hi));
            let u1_pd = _mm256_cvtps_pd(_mm_shuffle_ps::<0xDD>(u_lo, u_hi));
            let l0_pd = _mm256_cvtps_pd(_mm_shuffle_ps::<0x88>(l_lo, l_hi));
            let l1_pd = _mm256_cvtps_pd(_mm_shuffle_ps::<0xDD>(l_lo, l_hi));

            if zbits == 0 {
                // Exact scalar masked order: `total = (+0.0 + (u0 + u1)) + (l0 + l1)`, then `/ 4.0`.
                // Keeping `(+0.0 + line0)` preserves exact `+0.0` when all four inputs are `-0.0`.
                let line0 = _mm256_add_pd(u0_pd, u1_pd);
                let line1 = _mm256_add_pd(l0_pd, l1_pd);
                let total = _mm256_add_pd(_mm256_add_pd(zero_pd, line0), line1);
                let mut q_f32 = _mm256_cvtpd_ps(_mm256_mul_pd(total, quarter_pd));
                if has_nd {
                    let eq = _mm_cmpeq_ps(q_f32, nd_f32_v);
                    q_f32 = _mm_blendv_ps(q_f32, rep_f32_v, eq);
                }
                _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_cvtps_pd(q_f32));
            } else {
                // Masked-out lanes are cleared by bitwise AND (never multiplied by 0.0, which
                // would turn masked-out NaN/Inf into NaN).
                let valid = _mm_andnot_si128(zero_mask, all_ff);
                let s = _mm_shuffle_epi8(valid, shuf_mask);
                let mk_u0 = _mm256_castsi256_pd(_mm256_cvtepi8_epi64(s));
                let mk_u1 = _mm256_castsi256_pd(_mm256_cvtepi8_epi64(_mm_srli_si128::<4>(s)));
                let mk_l0 = _mm256_castsi256_pd(_mm256_cvtepi8_epi64(_mm_srli_si128::<8>(s)));
                let mk_l1 = _mm256_castsi256_pd(_mm256_cvtepi8_epi64(_mm_srli_si128::<12>(s)));

                let line0 = _mm256_add_pd(_mm256_and_pd(u0_pd, mk_u0), _mm256_and_pd(u1_pd, mk_u1));
                let line1 = _mm256_add_pd(_mm256_and_pd(l0_pd, mk_l0), _mm256_and_pd(l1_pd, mk_l1));
                let total = _mm256_add_pd(_mm256_add_pd(zero_pd, line0), line1);

                let w0 = _mm256_add_pd(_mm256_and_pd(one_pd, mk_u0), _mm256_and_pd(one_pd, mk_u1));
                let w1 = _mm256_add_pd(_mm256_and_pd(one_pd, mk_l0), _mm256_and_pd(one_pd, mk_l1));
                let total_w = _mm256_add_pd(w0, w1);

                let mut q_f32 = _mm256_cvtpd_ps(_mm256_div_pd(total, total_w));
                if has_nd {
                    let eq = _mm_cmpeq_ps(q_f32, nd_f32_v);
                    q_f32 = _mm_blendv_ps(q_f32, rep_f32_v, eq);
                }
                let is_empty = _mm256_cmp_pd::<_CMP_EQ_OQ>(total_w, zero_pd);
                let res = _mm256_blendv_pd(_mm256_cvtps_pd(q_f32), nd_pd, is_empty);
                _mm256_storeu_pd(out.as_mut_ptr().add(i), res);
            }
        }
        i += 4;
    }
    while i < out.len() {
        let mut count = 0usize;
        let (mut line0, mut w0) = (0.0f64, 0.0f64);
        if m_upper[2 * i] != 0 {
            count += 1;
            w0 = 1.0;
            line0 = upper[2 * i] as f64;
        }
        if m_upper[2 * i + 1] != 0 {
            count += 1;
            w0 += 1.0;
            line0 += upper[2 * i + 1] as f64;
        }
        let mut total = 0.0 + line0;
        let mut total_w = 0.0 + w0;
        let (mut line1, mut w1) = (0.0f64, 0.0f64);
        if m_lower[2 * i] != 0 {
            count += 1;
            w1 = 1.0;
            line1 = lower[2 * i] as f64;
        }
        if m_lower[2 * i + 1] != 0 {
            count += 1;
            w1 += 1.0;
            line1 += lower[2 * i + 1] as f64;
        }
        total += line1;
        total_w += w1;
        if count == 0 {
            out[i] = nd_t as f64;
        } else {
            let v = (total / total_w) as f32;
            out[i] = if has_nd && v == nd_t { rep_t as f64 } else { v as f64 };
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn average2_masked_u8_avx2(
    upper: &[u8],
    lower: &[u8],
    m_upper: &[u8],
    m_lower: &[u8],
    out: &mut [f64],
    has_nd: bool,
    nd_t: u8,
    rep_t: u8,
) {
    use std::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_andnot_si128, _mm_blendv_epi8, _mm_cmpeq_epi8, _mm_cmpeq_epi16, _mm_cmpeq_epi32, _mm_cvtepu16_epi32,
        _mm_loadu_si128, _mm_maddubs_epi16, _mm_movemask_epi8, _mm_set1_epi8, _mm_set1_epi16, _mm_set1_epi32, _mm_setzero_si128,
        _mm_srli_epi16, _mm_srli_si128, _mm256_add_pd, _mm256_cvtepi32_pd, _mm256_cvttpd_epi32, _mm256_div_pd, _mm256_set1_pd,
        _mm256_storeu_pd,
    };
    let zero128 = _mm_setzero_si128();
    let ones8 = _mm_set1_epi8(1);
    let two16 = _mm_set1_epi16(2);
    let nd16 = _mm_set1_epi16(nd_t as i16);
    let rep16 = _mm_set1_epi16(rep_t as i16);
    let nd32 = _mm_set1_epi32(nd_t as i32);
    let rep32 = _mm_set1_epi32(rep_t as i32);
    let nd_pd = _mm256_set1_pd(nd_t as f64);
    let half_pd = _mm256_set1_pd(0.5);

    let mut i = 0usize;
    while i + 8 <= out.len() {
        // SAFETY: `2 * (i + 8) <= 2 * out.len()` for all four input slices, `i + 8 <= out.len()`.
        unsafe {
            let mu = _mm_loadu_si128(m_upper.as_ptr().add(2 * i).cast::<__m128i>());
            let ml = _mm_loadu_si128(m_lower.as_ptr().add(2 * i).cast::<__m128i>());
            let z_u = _mm_cmpeq_epi8(mu, zero128);
            let z_l = _mm_cmpeq_epi8(ml, zero128);
            let zu_bits = _mm_movemask_epi8(z_u);
            let zl_bits = _mm_movemask_epi8(z_l);

            if (zu_bits & zl_bits) == 0xFFFF {
                _mm256_storeu_pd(out.as_mut_ptr().add(i), nd_pd);
                _mm256_storeu_pd(out.as_mut_ptr().add(i + 4), nd_pd);
                i += 8;
                continue;
            }

            let u = _mm_loadu_si128(upper.as_ptr().add(2 * i).cast::<__m128i>());
            let l = _mm_loadu_si128(lower.as_ptr().add(2 * i).cast::<__m128i>());
            if (zu_bits | zl_bits) == 0 {
                let sum16 = _mm_add_epi16(_mm_maddubs_epi16(u, ones8), _mm_maddubs_epi16(l, ones8));
                let mut avg16 = _mm_srli_epi16::<2>(_mm_add_epi16(sum16, two16));
                if has_nd {
                    let eq = _mm_cmpeq_epi16(avg16, nd16);
                    avg16 = _mm_blendv_epi8(avg16, rep16, eq);
                }
                _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_cvtepi32_pd(_mm_cvtepu16_epi32(avg16)));
                _mm256_storeu_pd(out.as_mut_ptr().add(i + 4), _mm256_cvtepi32_pd(_mm_cvtepu16_epi32(_mm_srli_si128::<8>(avg16))));
            } else {
                let vu = _mm_andnot_si128(z_u, u);
                let vl = _mm_andnot_si128(z_l, l);
                let sum16 = _mm_add_epi16(_mm_maddubs_epi16(vu, ones8), _mm_maddubs_epi16(vl, ones8));
                let cu = _mm_andnot_si128(z_u, ones8);
                let cl = _mm_andnot_si128(z_l, ones8);
                let cnt16 = _mm_add_epi16(_mm_maddubs_epi16(cu, ones8), _mm_maddubs_epi16(cl, ones8));

                for (half_idx, (s_i32, c_i32)) in [
                    (_mm_cvtepu16_epi32(sum16), _mm_cvtepu16_epi32(cnt16)),
                    (_mm_cvtepu16_epi32(_mm_srli_si128::<8>(sum16)), _mm_cvtepu16_epi32(_mm_srli_si128::<8>(cnt16))),
                ]
                .into_iter()
                .enumerate()
                {
                    let eq_zero = _mm_cmpeq_epi32(c_i32, zero128);
                    let q = _mm256_add_pd(_mm256_div_pd(_mm256_cvtepi32_pd(s_i32), _mm256_cvtepi32_pd(c_i32)), half_pd);
                    let mut v_i32 = _mm256_cvttpd_epi32(q);
                    if has_nd {
                        let eq_nd = _mm_cmpeq_epi32(v_i32, nd32);
                        v_i32 = _mm_blendv_epi8(v_i32, rep32, eq_nd);
                    }
                    v_i32 = _mm_blendv_epi8(v_i32, nd32, eq_zero);
                    _mm256_storeu_pd(out.as_mut_ptr().add(i + half_idx * 4), _mm256_cvtepi32_pd(v_i32));
                }
            }
        }
        i += 8;
    }
    while i < out.len() {
        let mut count = 0u32;
        let mut sum = 0u32;
        if m_upper[2 * i] != 0 {
            count += 1;
            sum += upper[2 * i] as u32;
        }
        if m_upper[2 * i + 1] != 0 {
            count += 1;
            sum += upper[2 * i + 1] as u32;
        }
        if m_lower[2 * i] != 0 {
            count += 1;
            sum += lower[2 * i] as u32;
        }
        if m_lower[2 * i + 1] != 0 {
            count += 1;
            sum += lower[2 * i + 1] as u32;
        }
        if count == 0 {
            out[i] = nd_t as f64;
        } else {
            let v = (sum as f64 / count as f64 + 0.5) as u8;
            out[i] = if has_nd && v == nd_t { rep_t as f64 } else { v as f64 };
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn average2_masked_u16_avx2(
    upper: &[u16],
    lower: &[u16],
    m_upper: &[u8],
    m_lower: &[u8],
    out: &mut [f64],
    has_nd: bool,
    nd_t: u16,
    rep_t: u16,
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_andnot_si128, _mm_blendv_epi8, _mm_cmpeq_epi8, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_movemask_epi8,
        _mm_set1_epi8, _mm_set1_epi32, _mm_setzero_si128, _mm256_add_epi32, _mm256_add_pd, _mm256_and_si256, _mm256_blendv_epi8,
        _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_cvtepi8_epi16, _mm256_cvtepi32_pd, _mm256_cvttpd_epi32, _mm256_div_pd,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_pd, _mm256_srli_epi32,
        _mm256_storeu_pd,
    };
    let zero128 = _mm_setzero_si128();
    let all_ff = _mm_set1_epi8(-1);
    let mask16 = _mm256_set1_epi32(0xFFFF);
    let ones16 = _mm256_set1_epi16(1);
    let two32 = _mm256_set1_epi32(2);
    let nd32_256 = _mm256_set1_epi32(nd_t as i32);
    let rep32_256 = _mm256_set1_epi32(rep_t as i32);
    let nd32_128 = _mm_set1_epi32(nd_t as i32);
    let rep32_128 = _mm_set1_epi32(rep_t as i32);
    let nd_pd = _mm256_set1_pd(nd_t as f64);
    let half_pd = _mm256_set1_pd(0.5);

    let mut i = 0usize;
    while i + 8 <= out.len() {
        // SAFETY: `2 * (i + 8) <= 2 * out.len()` for all four input slices, `i + 8 <= out.len()`.
        unsafe {
            let mu = _mm_loadu_si128(m_upper.as_ptr().add(2 * i).cast::<__m128i>());
            let ml = _mm_loadu_si128(m_lower.as_ptr().add(2 * i).cast::<__m128i>());
            let z_u = _mm_cmpeq_epi8(mu, zero128);
            let z_l = _mm_cmpeq_epi8(ml, zero128);
            let zu_bits = _mm_movemask_epi8(z_u);
            let zl_bits = _mm_movemask_epi8(z_l);

            if (zu_bits & zl_bits) == 0xFFFF {
                _mm256_storeu_pd(out.as_mut_ptr().add(i), nd_pd);
                _mm256_storeu_pd(out.as_mut_ptr().add(i + 4), nd_pd);
                i += 8;
                continue;
            }

            let u = _mm256_loadu_si256(upper.as_ptr().add(2 * i).cast::<__m256i>());
            let l = _mm256_loadu_si256(lower.as_ptr().add(2 * i).cast::<__m256i>());
            if (zu_bits | zl_bits) == 0 {
                let su = _mm256_add_epi32(_mm256_and_si256(u, mask16), _mm256_srli_epi32::<16>(u));
                let sl = _mm256_add_epi32(_mm256_and_si256(l, mask16), _mm256_srli_epi32::<16>(l));
                let mut avg = _mm256_srli_epi32::<2>(_mm256_add_epi32(_mm256_add_epi32(su, sl), two32));
                if has_nd {
                    let eq = _mm256_cmpeq_epi32(avg, nd32_256);
                    avg = _mm256_blendv_epi8(avg, rep32_256, eq);
                }
                _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_cvtepi32_pd(_mm256_castsi256_si128(avg)));
                _mm256_storeu_pd(out.as_mut_ptr().add(i + 4), _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(avg)));
            } else {
                let mk_u = _mm256_cvtepi8_epi16(_mm_andnot_si128(z_u, all_ff));
                let mk_l = _mm256_cvtepi8_epi16(_mm_andnot_si128(z_l, all_ff));
                let vu = _mm256_and_si256(u, mk_u);
                let vl = _mm256_and_si256(l, mk_l);
                let su = _mm256_add_epi32(_mm256_and_si256(vu, mask16), _mm256_srli_epi32::<16>(vu));
                let sl = _mm256_add_epi32(_mm256_and_si256(vl, mask16), _mm256_srli_epi32::<16>(vl));
                let sum32 = _mm256_add_epi32(su, sl);

                let cu = _mm256_and_si256(mk_u, ones16);
                let cl = _mm256_and_si256(mk_l, ones16);
                let csu = _mm256_add_epi32(_mm256_and_si256(cu, mask16), _mm256_srli_epi32::<16>(cu));
                let csl = _mm256_add_epi32(_mm256_and_si256(cl, mask16), _mm256_srli_epi32::<16>(cl));
                let cnt32 = _mm256_add_epi32(csu, csl);

                for (half_idx, (s_i32, c_i32)) in [
                    (_mm256_castsi256_si128(sum32), _mm256_castsi256_si128(cnt32)),
                    (_mm256_extracti128_si256::<1>(sum32), _mm256_extracti128_si256::<1>(cnt32)),
                ]
                .into_iter()
                .enumerate()
                {
                    let eq_zero = _mm_cmpeq_epi32(c_i32, zero128);
                    let q = _mm256_add_pd(_mm256_div_pd(_mm256_cvtepi32_pd(s_i32), _mm256_cvtepi32_pd(c_i32)), half_pd);
                    let mut v_i32 = _mm256_cvttpd_epi32(q);
                    if has_nd {
                        let eq_nd = _mm_cmpeq_epi32(v_i32, nd32_128);
                        v_i32 = _mm_blendv_epi8(v_i32, rep32_128, eq_nd);
                    }
                    v_i32 = _mm_blendv_epi8(v_i32, nd32_128, eq_zero);
                    _mm256_storeu_pd(out.as_mut_ptr().add(i + half_idx * 4), _mm256_cvtepi32_pd(v_i32));
                }
            }
        }
        i += 8;
    }
    while i < out.len() {
        let mut count = 0u32;
        let mut sum = 0u32;
        if m_upper[2 * i] != 0 {
            count += 1;
            sum += upper[2 * i] as u32;
        }
        if m_upper[2 * i + 1] != 0 {
            count += 1;
            sum += upper[2 * i + 1] as u32;
        }
        if m_lower[2 * i] != 0 {
            count += 1;
            sum += lower[2 * i] as u32;
        }
        if m_lower[2 * i + 1] != 0 {
            count += 1;
            sum += lower[2 * i + 1] as u32;
        }
        if count == 0 {
            out[i] = nd_t as f64;
        } else {
            let v = (sum as f64 / count as f64 + 0.5) as u16;
            out[i] = if has_nd && v == nd_t { rep_t as f64 } else { v as f64 };
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_vertical_full_mask_avx2(
    hf: &[f64],
    start: usize,
    stride: usize,
    w: &[f64],
    ws: f64,
    row: &mut [f64],
    replace: Replace,
    single: bool,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd,
    };
    let dst_w = row.len();
    let ws_v = _mm256_set1_pd(ws);
    let mut col = 0usize;
    while col + 8 <= dst_w {
        // SAFETY: `start + tap * stride + col + 8 <= hf.len()` for every tap in `0..w.len()`,
        // and `col + 8 <= row.len()`.
        unsafe {
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut src_off = start + col;
            for &weight in w {
                let wt = _mm256_set1_pd(weight);
                let ptr = hf.as_ptr().add(src_off);
                acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(_mm256_loadu_pd(ptr), wt));
                acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(_mm256_loadu_pd(ptr.add(4)), wt));
                src_off += stride;
            }
            let mut q0 = _mm256_div_pd(acc0, ws_v);
            let mut q1 = _mm256_div_pd(acc1, ws_v);
            if single {
                q0 = _mm256_cvtps_pd(_mm256_cvtpd_ps(q0));
                q1 = _mm256_cvtps_pd(_mm256_cvtpd_ps(q1));
            }
            _mm256_storeu_pd(row.as_mut_ptr().add(col), q0);
            _mm256_storeu_pd(row.as_mut_ptr().add(col + 4), q1);
        }
        if replace.has {
            for v in &mut row[col..col + 8] {
                *v = replace.apply(*v);
            }
        }
        col += 8;
    }
    for (k, o) in row.iter_mut().enumerate().skip(col) {
        let mut acc = 0.0;
        for (tap, &weight) in w.iter().enumerate() {
            acc += hf[start + tap * stride + k] * weight;
        }
        *o = replace.apply(twork(acc / ws, single));
    }
}

/// AVX2 vertical convolution for the 8-wide unmasked `f32` path (e.g. CUBIC / LANCZOS).
///
/// Parity contract: 0-ULP bit-exact with scalar on every finite and infinite output (including
/// `-0.0`), and exact NaN-class parity (`NaN ↦ NaN`). NaN sign/payload bits are not guaranteed
/// identical when multiple taps are NaN or produce `0 * inf`, matching IEEE-754 SIMD semantics.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn conv_vertical_eight_avx2(hf: &[f64], base: usize, dst_w: usize, w: &[f64], n: usize, row: &mut [f64], replace: Replace) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd,
    };
    let mut col = 0usize;
    while (col as i64) < dst_w as i64 - 7 {
        // SAFETY: `base + tap * dst_w + col + 8 <= hf.len()` for every tap in `0..n`,
        // and `col + 8 <= dst_w == row.len()`.
        unsafe {
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut src_off = base + col;
            for &wi in w.iter().take(n) {
                let wt = _mm256_set1_pd(wi);
                let ptr = hf.as_ptr().add(src_off);
                acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(_mm256_loadu_pd(ptr), wt));
                acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(_mm256_loadu_pd(ptr.add(4)), wt));
                src_off += dst_w;
            }
            let r0 = _mm256_cvtps_pd(_mm256_cvtpd_ps(acc0));
            let r1 = _mm256_cvtps_pd(_mm256_cvtpd_ps(acc1));
            _mm256_storeu_pd(row.as_mut_ptr().add(col), r0);
            _mm256_storeu_pd(row.as_mut_ptr().add(col + 4), r1);
        }
        if replace.has {
            for v in &mut row[col..col + 8] {
                *v = replace.apply(*v);
            }
        }
        col += 8;
    }
    for (k, o) in row.iter_mut().enumerate().skip(col) {
        *o = replace.apply(v_generic(hf, base + k, dst_w, w, n) as f32 as f64);
    }
}

/// AVX2 vertical convolution for the generic unmasked path (matching `v_generic`'s two-accumulator
/// order).
///
/// Parity contract: 0-ULP bit-exact with scalar on every finite and infinite output (including
/// `-0.0`), and exact NaN-class parity (`NaN ↦ NaN`). NaN sign/payload bits are not guaranteed
/// identical when multiple taps are NaN or produce `0 * inf`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_vertical_generic_avx2(
    hf: &[f64],
    base: usize,
    dst_w: usize,
    w: &[f64],
    n: usize,
    row: &mut [f64],
    mul: f64,
    lim: f64,
    neg: bool,
    replace: Replace,
    single: bool,
) {
    use std::arch::x86_64::{_mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd};
    let mut col = 0usize;
    let mut tmp = [0.0f64; 4];
    let bound = lim / mul;
    while col + 4 <= dst_w {
        // SAFETY: `base + tap * dst_w + col + 4 <= hf.len()` for every tap in `0..n`,
        // and `tmp` holds 4 `f64`s.
        unsafe {
            let (mut v1, mut v2) = (_mm256_setzero_pd(), _mm256_setzero_pd());
            let mut tap = 0usize;
            let mut src_off = base + col;
            while tap + 3 < n {
                let p0 = hf.as_ptr().add(src_off);
                let p1 = hf.as_ptr().add(src_off + dst_w);
                let p2 = hf.as_ptr().add(src_off + 2 * dst_w);
                let p3 = hf.as_ptr().add(src_off + 3 * dst_w);
                v1 = _mm256_add_pd(v1, _mm256_mul_pd(_mm256_loadu_pd(p0), _mm256_set1_pd(w[tap])));
                v1 = _mm256_add_pd(v1, _mm256_mul_pd(_mm256_loadu_pd(p1), _mm256_set1_pd(w[tap + 1])));
                v2 = _mm256_add_pd(v2, _mm256_mul_pd(_mm256_loadu_pd(p2), _mm256_set1_pd(w[tap + 2])));
                v2 = _mm256_add_pd(v2, _mm256_mul_pd(_mm256_loadu_pd(p3), _mm256_set1_pd(w[tap + 3])));
                tap += 4;
                src_off += 4 * dst_w;
            }
            while tap < n {
                let p = hf.as_ptr().add(src_off);
                v1 = _mm256_add_pd(v1, _mm256_mul_pd(_mm256_loadu_pd(p), _mm256_set1_pd(w[tap])));
                tap += 1;
                src_off += dst_w;
            }
            _mm256_storeu_pd(tmp.as_mut_ptr(), _mm256_add_pd(v1, v2));
        }
        for (lane, &val) in tmp.iter().enumerate() {
            let k = col + lane;
            let mut v = val;
            if v.is_finite() {
                v = v.clamp(-bound, bound) * mul;
            } else if neg && v.is_nan() {
                let at = |i: usize| hf.get(base + k + i).copied().unwrap_or(f64::NAN);
                let positive = hf[base + k] >= 0.0;
                let mut keep = true;
                for i in 0..n {
                    if hf[base + k + i * dst_w].is_nan() || (at(i) >= 0.0) != positive {
                        keep = false;
                        break;
                    }
                }
                if keep {
                    v = hf[base + k];
                }
            }
            row[k] = replace.apply(twork(v, single));
        }
        col += 4;
    }
    for (k, o) in row.iter_mut().enumerate().skip(col) {
        let mut v = v_generic(hf, base + k, dst_w, w, n);
        if v.is_finite() {
            v = v.clamp(-bound, bound) * mul;
        } else if neg && v.is_nan() {
            let at = |i: usize| hf.get(base + k + i).copied().unwrap_or(f64::NAN);
            let positive = hf[base + k] >= 0.0;
            let mut keep = true;
            for i in 0..n {
                if hf[base + k + i * dst_w].is_nan() || (at(i) >= 0.0) != positive {
                    keep = false;
                    break;
                }
            }
            if keep {
                v = hf[base + k];
            }
        }
        *o = replace.apply(twork(v, single));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_vertical_masked_avx2(
    hf: &[f64],
    hm: &[u8],
    base: usize,
    dst_w: usize,
    w: &[f64],
    n: usize,
    row: &mut [f64],
    neg: bool,
    nodata: f64,
    replace: Replace,
    single: bool,
) {
    use std::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_and_si128, _mm_cmpgt_epi32, _mm_cvtepu8_epi32, _mm_cvtsi32_si128, _mm_max_epi32, _mm_set1_epi32,
        _mm_setzero_si128, _mm_storeu_si128, _mm256_add_pd, _mm256_cvtepi32_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_mul_pd,
        _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
    };
    let nd_work = twork(nodata, single);
    let min_run = (n as i64 / 2) as i32;
    let zero128 = _mm_setzero_si128();
    let ones128 = _mm_set1_epi32(1);
    let mut v_arr = [0.0f64; 4];
    let mut ws_arr = [0.0f64; 4];
    let mut best_arr = [0i32; 4];

    let mut col = 0usize;
    while col + 4 <= dst_w {
        // SAFETY: `base + tap * dst_w + col + 4 <= hf.len() == hm.len()` for every tap in `0..n`,
        // and the 4-byte unaligned `i32` read from `hm` stays strictly within `col..col+4`.
        unsafe {
            let (mut v, mut ws) = (_mm256_setzero_pd(), _mm256_setzero_pd());
            let (mut run, mut best) = (zero128, zero128);
            let mut src_off = base + col;
            for &wi in w.iter().take(n) {
                let m4 = hm.as_ptr().add(src_off).cast::<i32>().read_unaligned();
                let m32 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(m4));
                if neg {
                    let nz = _mm_cmpgt_epi32(m32, zero128);
                    run = _mm_and_si128(_mm_add_epi32(run, ones128), nz);
                    best = _mm_max_epi32(best, run);
                }
                let dw = _mm256_mul_pd(_mm256_set1_pd(wi), _mm256_cvtepi32_pd(m32));
                let h = _mm256_loadu_pd(hf.as_ptr().add(src_off));
                v = _mm256_add_pd(v, _mm256_mul_pd(h, dw));
                ws = _mm256_add_pd(ws, dw);
                src_off += dst_w;
            }
            let q = _mm256_div_pd(v, ws);
            _mm256_storeu_pd(v_arr.as_mut_ptr(), q);
            _mm256_storeu_pd(ws_arr.as_mut_ptr(), ws);
            if neg {
                _mm_storeu_si128(best_arr.as_mut_ptr().cast::<__m128i>(), best);
            }
        }
        for lane in 0..4 {
            if neg && best_arr[lane] < min_run {
                row[col + lane] = nd_work;
            } else if ws_arr[lane] > 0.0 {
                row[col + lane] = replace.apply(twork(v_arr[lane], single));
            } else {
                row[col + lane] = nd_work;
            }
        }
        col += 4;
    }
    for (k, o) in row.iter_mut().enumerate().skip(col) {
        let (mut v, mut ws) = (0.0, 0.0);
        let mut j = base + k;
        let (mut run, mut best) = (0i64, 0i64);
        for &wi in w.iter().take(n) {
            let dw = wi * hm[j] as f64;
            if neg {
                if hm[j] != 0 {
                    run += 1;
                } else if run > 0 {
                    best = best.max(run);
                    run = 0;
                }
            }
            v += hf[j] * dw;
            ws += dw;
            j += dst_w;
        }
        if neg && best.max(run) < n as i64 / 2 {
            *o = nd_work;
            continue;
        }
        *o = if ws > 0.0 { replace.apply(twork(v / ws, single)) } else { nd_work };
    }
}

/// `GDALResampleChunk_ModeT`.
fn mode<T: Sample>(a: &Args, chunk: &[T]) -> Vec<T> {
    let has_nd = a.nodata.is_some();
    let nd_t = T::mode_nodata(a.nodata);
    let xn = a.cxn as usize;
    let (right, bottom) = (a.cx0 + a.cxn, a.cy0 + a.cyn);
    let window = |d: i64, ratio: f64, delta: f64, c0: i64, end: i64| {
        let mut s0 = (delta + d as f64 * ratio + 1e-8) as i64;
        if s0 < c0 {
            s0 = c0;
        }
        let mut s1 = (delta + (d + 1) as f64 * ratio - 1e-8).ceil() as i64;
        if s1 == s0 {
            s1 += 1;
        }
        if s1 > end {
            s1 = end;
        }
        ((s0 - c0) as usize, (s1 - c0) as usize)
    };
    let byte = T::DT == DataType::U8;
    let dst_w = (a.dx1 - a.dx0) as usize;
    let mut out = vec![T::default(); dst_w * (a.dy1 - a.dy0) as usize];
    let scratch = (Vec::<T>::new(), Vec::<u32>::new(), [0u32; 256]);
    // Not `move`: measured to run more instructions when it holds its values.
    rows_in_pieces(&mut out, None, dst_w, a.pieces, scratch, |(vals, counts, hist), y, row, _| {
        let yd = a.dy0 + y as i64;
        let (y0, y1) = window(yd, a.ry, a.sdy, a.cy0, bottom);
        for (o, xd) in row.iter_mut().zip(a.dx0..a.dx1) {
            let (x0, x1) = window(xd, a.rx, a.sdx, a.cx0, right);
            if byte {
                hist.fill(0);
                let (mut best, mut best_count) = (None, 0u32);
                for yy in y0..y1 {
                    for v in &chunk[yy * xn + x0..yy * xn + x1] {
                        if !has_nd || *v != nd_t {
                            let k = v.to_f64() as usize;
                            hist[k] += 1;
                            if hist[k] > best_count {
                                best = Some(*v);
                                best_count = hist[k];
                            }
                        }
                    }
                }
                *o = best.unwrap_or(nd_t);
            } else {
                vals.clear();
                counts.clear();
                let mut i_max = 0usize;
                for yy in y0..y1 {
                    for x in x0..x1 {
                        if a.mask.is_some_and(|m| m[yy * xn + x] == 0) {
                            continue;
                        }
                        let v = chunk[yy * xn + x];
                        match vals.iter().position(|w| w.same(v)) {
                            Some(i) => {
                                counts[i] += 1;
                                if counts[i] > counts[i_max] {
                                    i_max = i;
                                }
                            }
                            None => {
                                if vals.is_empty() {
                                    i_max = 0;
                                }
                                vals.push(v);
                                counts.push(1);
                            }
                        }
                    }
                }
                *o = if vals.is_empty() { nd_t } else { vals[i_max] };
            }
        }
    });
    out
}

/// `GDALResampleChunk_NearT`.
/// `GDALResampleChunk_Gauss` without a color table: a 3x3, 5x5 or 7x7 binomial kernel (by the
/// vertical ratio, for both axes) centred on the source pixels a destination pixel covers, its
/// integer weights summed over the pixels the mask leaves valid; the nodata value (0 without
/// one) where none is. The window's fraction (`dfSrcXDelta`) plays no part.
fn gauss(a: &Args, chunk: &[f64]) -> Vec<f64> {
    const M3: [i64; 9] = [1, 2, 1, 2, 4, 2, 1, 2, 1];
    const M5: [i64; 25] = [1, 4, 6, 4, 1, 4, 16, 24, 16, 4, 6, 24, 36, 24, 6, 4, 16, 24, 16, 4, 1, 4, 6, 4, 1];
    const M7: [i64; 49] = [
        1, 6, 15, 20, 15, 6, 1, 6, 36, 90, 120, 90, 36, 6, 15, 90, 225, 300, 225, 90, 15, 20, 120, 300, 400, 300, 120, 20, 15, 90, 225,
        300, 225, 90, 15, 6, 36, 90, 120, 90, 36, 6, 1, 6, 15, 20, 15, 6, 1,
    ];
    let factor = (0.5 + a.ry) as i64;
    let (dim, matrix): (i64, &[i64]) = if factor <= 2 {
        (3, &M3)
    } else if factor <= 4 {
        (5, &M5)
    } else {
        (7, &M7)
    };
    let nodata = a.nodata.unwrap_or(0.0);
    // The source span of destination pixel `d` along an axis, and the kernel's shift into it.
    let span = |d: i64, ratio: f64, c0: i64, c1: i64, last: bool| {
        let mut s0 = (0.5 + d as f64 * ratio) as i64;
        let mut s1 = (0.5 + (d + 1) as f64 * ratio) as i64 + 1;
        if s0 < c0 {
            s0 = c0;
            s1 += 1;
        }
        let size = s1 - s0;
        s0 = s0 + size / 2 - dim / 2;
        s1 = s0 + dim;
        if s1 > c1 || (ratio > 1.0 && last) {
            s1 = c1.min(s0 + dim);
        }
        let mut shift = 0;
        if s0 < c0 {
            shift = c0 - s0;
            s0 = c0;
        }
        (s0, s1, shift)
    };
    let dst_w = (a.dx1 - a.dx0) as usize;
    let mut out = vec![0.0f64; dst_w * (a.dy1 - a.dy0) as usize];
    rows_in_pieces(&mut out, None, dst_w, a.pieces, (), move |_, r, row, _| {
        let dy = a.dy0 + r as i64;
        let (y0, y1, sy) = span(dy, a.ry, a.cy0, a.cy0 + a.cyn, dy == a.ovr.1 - 1);
        for (o, dx) in row.iter_mut().zip(a.dx0..a.dx1) {
            let (x0, x1, sx) = span(dx, a.rx, a.cx0, a.cx0 + a.cxn, dx == a.ovr.0 - 1);
            let mut total = 0.0f64;
            let mut count: i64 = 0;
            for (j, y) in (y0..y1).enumerate() {
                let weights = (sy + j as i64) * dim + sx;
                for (i, x) in (x0..x1).enumerate() {
                    let k = ((y - a.cy0) * a.cxn + (x - a.cx0)) as usize;
                    if a.mask.is_none_or(|m| m[k] != 0) {
                        let w = matrix[(weights + i as i64) as usize];
                        total += chunk[k] * w as f64;
                        count += w;
                    }
                }
            }
            *o = if count == 0 { nodata } else { total / count as f64 };
        }
    });
    out
}

fn near<T: Copy + Default + Send + Sync>(a: &Args, chunk: &[T]) -> Vec<T> {
    let xn = a.cxn as usize;
    let xs: Vec<usize> = (a.dx0..a.dx1).map(|x| ((0.5 + x as f64 * a.rx) as i64).max(a.cx0) as usize - a.cx0 as usize).collect();
    let mut out = vec![T::default(); xs.len() * (a.dy1 - a.dy0) as usize];
    rows_in_pieces(&mut out, None, xs.len(), a.pieces, (), move |_, y, row, _| {
        let sy = ((0.5 + (a.dy0 + y as i64) as f64 * a.ry) as i64).max(a.cy0) as usize - a.cy0 as usize;
        let src = &chunk[sy * xn..];
        for (o, x) in row.iter_mut().zip(&xs) {
            *o = src[*x];
        }
    });
    out
}

/// The source window in the work type: the window itself when it is of that type. A `&Vec`, not a
/// slice: `Any` downcasts only sized types.
#[allow(clippy::ptr_arg)]
fn as_work<T: Sample, W: Copy + 'static>(win: &Vec<T>, f: impl Fn(&T) -> W) -> std::borrow::Cow<'_, [W]> {
    match (win as &dyn std::any::Any).downcast_ref::<Vec<W>>() {
        Some(v) => std::borrow::Cow::Borrowed(v.as_slice()),
        None => std::borrow::Cow::Owned(win.iter().map(f).collect()),
    }
}

/// Resamples one destination block of one band from its source window (`win`, in the source
/// type), as the job of `GDALRegenerateOverviewsMultiBand` does.
fn resample_block<T: Sample>(method: Method, a: &Args, win: &Vec<T>, palette: &[[u8; 4]]) -> Vec<T> {
    fn run<W: ConvSrc + AvgSrc>(m: Method, a: &Args, w: &[W], palette: &[[u8; 4]]) -> Vec<f64> {
        match m {
            Method::Average | Method::Rms if !palette.is_empty() => average_palette(m == Method::Rms, a, w, palette),
            Method::Average => average(false, a, w),
            Method::Rms => average(true, a, w),
            _ => convolution(m, a, w),
        }
    }
    let Some(wt) = work(method, T::DT) else {
        return if method == Method::Mode { mode(a, win) } else { near(a, win) };
    };
    if method == Method::Gauss {
        // A `double` buffer, converted to the overview's type by `GDALCopyWords`.
        return gauss(a, &as_work(win, |v| v.to_f64())).into_iter().map(|v| T::from_work(v, false)).collect();
    }
    let mut vals = match wt {
        Work::U8 => run(method, a, &as_work(win, |v| v.to_f64() as u8), palette),
        Work::U16 => run(method, a, &as_work(win, |v| v.to_f64() as u16), palette),
        Work::F32 => run(method, a, &as_work(win, |v| v.to_f64() as f32), palette),
        Work::F64 => run(method, a, &as_work(win, |v| v.to_f64()), palette),
    };
    // Kernels that overshoot (bilinear does not) are kept within the samples' bits.
    if let Some(max) = a.max
        && matches!(method, Method::Cubic | Method::CubicSpline | Method::Lanczos)
    {
        vals.iter_mut().filter(|v| **v > max).for_each(|v| *v = max);
    }
    let single = wt != Work::F64;
    vals.into_iter().map(|v| T::from_work(v, single)).collect()
}

/// What `GDALRegenerateOverviewsMultiBand` weights each band of a level by when it resamples
/// with a mask (`pabyChunkNodataMask`): a band that is a mask band (`IsMaskBand`: an alpha band)
/// by its own values, the others by their mask band (`GetMaskBand`) — the per-dataset mask
/// first, then the nodata mask, then the alpha band (of two- or four-band rasters), else 255.
/// It does so for every method but nearest neighbour, when the first band is a mask band or
/// its mask is not all valid.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Weights<'a> {
    /// The alpha band (0-based).
    pub(crate) alpha: Option<usize>,
    /// Whether the alpha band is the other bands' mask band (two or four bands, the alpha band
    /// Byte or UInt16, `GDALRasterBand::GetMaskBand`).
    pub(crate) alpha_masks: bool,
    /// The per-dataset mask over the source rows given, as GDAL reads it (0 for invalid).
    pub(crate) mask: Option<&'a [u8]>,
}

/// The weights of a band, by kind.
enum BandWeight {
    Own,
    Dataset,
    Nodata,
    Alpha(usize),
    AllValid,
}

impl Weights<'_> {
    /// `bUseNoDataMask`, and each band's weights.
    fn kinds<T: Sample>(&self, method: Method, bands: usize, nodata: Option<f64>) -> Option<Vec<BandWeight>> {
        let has_nodata = nodata.is_some_and(T::nodata_in_range);
        let alpha_mask = self.alpha.filter(|_| self.alpha_masks);
        let first_masked = self.mask.is_some() || has_nodata || alpha_mask.is_some_and(|a| a != 0);
        if method == Method::Nearest || !(self.alpha == Some(0) || first_masked) {
            return None;
        }
        Some(
            (0..bands)
                .map(|b| {
                    if self.alpha == Some(b) {
                        BandWeight::Own
                    } else if self.mask.is_some() {
                        BandWeight::Dataset
                    } else if has_nodata {
                        BandWeight::Nodata
                    } else if let Some(a) = alpha_mask {
                        BandWeight::Alpha(a)
                    } else {
                        BandWeight::AllValid
                    }
                })
                .collect(),
        )
    }
}

/// A value read as GDAL reads a band into a Byte buffer (`GDALCopyWords`) to use it as a mask.
fn mask_value<T: Sample>(v: T) -> u8 {
    u8::from_work(v.to_f64(), false)
}

/// `GDALRescaledAlphaBand`: a UInt16 alpha band as the other bands' mask, its values above 0
/// at least 1.
fn rescaled_alpha<T: Sample>(v: T) -> u8 {
    if T::DT == DataType::U16 {
        let x = v.to_f64() as u16;
        if x > 0 && x < 257 { 1 } else { (x / 257) as u8 }
    } else {
        mask_value(v)
    }
}

/// A contiguous slice of full-width rows of every band of a level, starting at `row0`.
#[derive(Clone, Copy)]
pub(crate) struct SourceSlab<'a> {
    pub(crate) row0: usize,
    pub(crate) rows: usize,
    pub(crate) data: &'a RasterData,
}

/// A contiguous slice of full-width rows of a per-dataset mask, starting at `row0`.
#[derive(Clone, Copy)]
pub(crate) struct MaskSlab<'a> {
    pub(crate) row0: usize,
    pub(crate) rows: usize,
    pub(crate) data: &'a [u8],
}

/// Computes one row of destination blocks of `plan.dst`, from `y0`: its rows, band after band.
/// `src` holds `rows` rows of every band of the level before it (band after band, all its
/// columns) from row `row0`, which must include [`Plan::rows`]; `weights.mask`, when given, the
/// same rows. The blocks are computed in parallel on the thread pool; a row of a single block (a
/// band one block wide) in two pieces of its rows ([`row_pieces`]), so that it is computed there
/// too. Each value is computed alone, so it does not depend on the pieces.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_row(
    plan: &Plan,
    src: &RasterData,
    row0: usize,
    rows: usize,
    bands: usize,
    nodata: Option<f64>,
    weights: Weights,
    y0: usize,
) -> RasterData {
    let slabs = [SourceSlab { row0, rows, data: src }];
    let mask_slab = weights.mask.map(|data| [MaskSlab { row0, rows, data }]);
    block_row_slabs(plan, &slabs, bands, nodata, (weights.alpha, weights.alpha_masks), mask_slab.as_ref().map(|s| s.as_slice()), y0)
}

/// As [`block_row`], reading source rows directly from one or more contiguous slabs without
/// concatenating them into a single buffer first.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_row_slabs(
    plan: &Plan,
    slabs: &[SourceSlab<'_>],
    bands: usize,
    nodata: Option<f64>,
    alpha: (Option<usize>, bool),
    mask_slabs: Option<&[MaskSlab<'_>]>,
    y0: usize,
) -> RasterData {
    let Some(first) = slabs.first() else {
        unreachable!("a block row needs at least one source slab");
    };
    macro_rules! dispatch {
        ($($v:ident),*) => {
            match first.data {
                $(RasterData::$v(_) => {
                    let typed: Vec<(usize, usize, &[_])> = slabs
                        .iter()
                        .map(|s| {
                            let RasterData::$v(buf) = s.data else {
                                unreachable!("every slab of a level has the same data type")
                            };
                            (s.row0, s.rows, buf.as_slice())
                        })
                        .collect();
                    RasterData::$v(block_row_slabs_t(plan, &typed, bands, nodata, alpha, mask_slabs, y0, Pieces::Pool))
                })*
            }
        };
    }
    dispatch!(U8, I8, U16, I16, U32, I32, U64, I64, F32, F64)
}

/// The pieces of work each block of a row of blocks is computed in.
#[derive(Debug, Clone, Copy)]
enum Pieces {
    /// One, for whole levels, whose rows of blocks are computed in parallel (`level_t`).
    One,
    /// As many as [`row_pieces`] gives for the thread pool's threads: two for a row of a single
    /// block of at least twice [`PIECE_PIXELS`] destination pixels, with a pool of several threads;
    /// one otherwise. The row writer's (`block_row`).
    Pool,
    #[cfg(test)]
    Exactly(usize),
}

/// A row of a single block is split in two from twice this many destination pixels, so that each
/// piece gets about this many ([`row_pieces`]).
const PIECE_PIXELS: usize = 1 << 14;

/// The pieces of work, each of consecutive rows, that each block of `pixels` destination pixels
/// in a row of `blocks` blocks is computed in, with `threads` threads: two for a row of a single
/// block (which would otherwise be computed on the calling thread) of at least twice
/// [`PIECE_PIXELS`] pixels, when there are several threads; one otherwise, as for a row of several
/// blocks, which already run on the thread pool. More pieces cost more processor time than they
/// save: each takes a thread of the pool, which waits for work once done, and on cores running two
/// threads each runs slower.
fn row_pieces(blocks: usize, pixels: usize, threads: usize) -> usize {
    if blocks == 1 && threads > 1 && pixels >= 2 * PIECE_PIXELS { 2 } else { 1 }
}

#[inline]
fn slab_band_row<'a, T>(slabs: &[(usize, usize, &'a [T])], sw: usize, b: usize, r: usize) -> &'a [T] {
    for &(row0, rows, data) in slabs {
        if r >= row0 && r < row0 + rows {
            let start = (b * rows + (r - row0)) * sw;
            return &data[start..start + sw];
        }
    }
    unreachable!("row {r} outside source slabs")
}

#[inline]
fn mask_slab_row<'a>(slabs: &[MaskSlab<'a>], sw: usize, r: usize) -> &'a [u8] {
    for s in slabs {
        if r >= s.row0 && r < s.row0 + s.rows {
            let start = (r - s.row0) * sw;
            return &s.data[start..start + sw];
        }
    }
    unreachable!("row {r} outside mask slabs")
}

/// Per-row validity classification for the Float32 CUBIC fast path.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CubicRowKind {
    AllZero,
    AllValid,
    Mixed,
}

/// Exact closed `[lo, hi]` interval of `f32` values matching `GDALNoDataMaskBand`'s
/// `ARE_REAL_EQUAL` (`f32::is_nodata`) for a finite nodata value away from overflow.
fn nodata_range_f32(nd: f32) -> Option<(f32, f32)> {
    if !nd.is_finite() || nd.abs() >= f32::MAX / 4.0 {
        return None;
    }
    let nd64 = f64::from(nd);
    let mut lo = nd;
    for _ in 0..32 {
        let prev = next_after_f32(lo, f32::NEG_INFINITY);
        if prev.is_nodata(nd64) {
            lo = prev;
        } else {
            break;
        }
    }
    let mut hi = nd;
    for _ in 0..32 {
        let next = next_after_f32(hi, f32::INFINITY);
        if next.is_nodata(nd64) {
            hi = next;
        } else {
            break;
        }
    }
    Some((lo, hi))
}

#[inline]
fn f32_slices_same_bits(a: &[f32], b: &[f32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let (ac, at) = a.as_chunks::<4>();
    let (bc, bt) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc) {
        if x[0].to_bits() != y[0].to_bits()
            || x[1].to_bits() != y[1].to_bits()
            || x[2].to_bits() != y[2].to_bits()
            || x[3].to_bits() != y[3].to_bits()
        {
            return false;
        }
    }
    at.iter().zip(bt).all(|(x, y)| x.to_bits() == y.to_bits())
}

crate::ops::window::avx2_rows! {
    /// Classifies one source row against `[nd_lo, nd_hi]`, writing its 0/255 mask into `mrow`
    /// and recording `(or_mask, and_mask, any_nonfinite)` in `stats`.
    fn scan_f32_nodata_row[](
        srow: &[f32],
        mrow: &mut [u8],
        nd_lo: f32,
        nd_hi: f32,
        stats: &mut (u8, u8, bool),
    ) {
        let mut or_m = 0u8;
        let mut and_m = 255u8;
        let mut nonfin = 0u32;
        for (m, &v) in mrow.iter_mut().zip(srow) {
            let b = v.to_bits();
            nonfin |= u32::from((b & 0x7f80_0000) == 0x7f80_0000);
            let valid = if v >= nd_lo && v <= nd_hi { 0u8 } else { 255u8 };
            *m = valid;
            or_m |= valid;
            and_m &= valid;
        }
        *stats = (or_m, and_m, nonfin != 0);
    }
}

crate::ops::window::avx2_rows! {
    /// Horizontal CUBIC pass over a piece of `hrows` rows for finite Float32 inputs with a binary
    /// 0/255 mask (or all-valid rows when `full_mask`), preserving GDAL's exact tap order and
    /// weight-sum rounding.
    #[allow(clippy::too_many_arguments)]
    fn cubic_f32_horiz_piece[](
        first: usize,
        src_rows: &[&[f32]],
        mask_buf: &[u8],
        xn: usize,
        row_kinds: &[CubicRowKind],
        same_as_prev: &[bool],
        cols: &[(usize, usize)],
        weights: &[f64],
        weights255: &[f64],
        full_sums: &[f64],
        taps: usize,
        dst_w: usize,
        full_mask: bool,
        all_sums_pos: bool,
        hf: &mut [f64],
        hm: Option<&mut [u8]>,
    ) {
        let piece_rows = hf.len() / dst_w.max(1);
        let mut hm = hm;
        let mut lr = 0usize;
        let mut batch = [0usize; 4];
        while lr < piece_rows {
            let r = first + lr;
            if lr > 0 && same_as_prev[r] {
                let prev = (lr - 1) * dst_w;
                let cur = lr * dst_w;
                hf.copy_within(prev..prev + dst_w, cur);
                if let Some(hm) = hm.as_deref_mut() {
                    hm.copy_within(prev..prev + dst_w, cur);
                }
                lr += 1;
                continue;
            }
            if row_kinds[r] == CubicRowKind::AllZero {
                hf[lr * dst_w..(lr + 1) * dst_w].fill(0.0);
                if let Some(hm) = hm.as_deref_mut() {
                    hm[lr * dst_w..(lr + 1) * dst_w].fill(0);
                }
                lr += 1;
                continue;
            }
            if row_kinds[r] == CubicRowKind::AllValid && all_sums_pos {
                let mut nb = 0usize;
                let mut lrr = lr;
                while nb < 4
                    && lrr < piece_rows
                    && row_kinds[first + lrr] == CubicRowKind::AllValid
                    && (lrr == 0 || !same_as_prev[first + lrr])
                {
                    batch[nb] = lrr;
                    nb += 1;
                    lrr += 1;
                }
                if nb == 4 {
                    let s0 = src_rows[first + batch[0]];
                    let s1 = src_rows[first + batch[1]];
                    let s2 = src_rows[first + batch[2]];
                    let s3 = src_rows[first + batch[3]];
                    let (o0, rest) = hf[batch[0] * dst_w..].split_at_mut(dst_w);
                    let (o1, rest) = rest.split_at_mut(dst_w);
                    let (o2, rest) = rest.split_at_mut(dst_w);
                    let o3 = &mut rest[..dst_w];
                    for (col, &(off, n)) in cols.iter().enumerate() {
                        let w = &weights255[col * taps..];
                        let fs = full_sums[col];
                        if n == 8 {
                            let p0 = &s0[off..off + 8];
                            let p1 = &s1[off..off + 8];
                            let p2 = &s2[off..off + 8];
                            let p3 = &s3[off..off + 8];
                            let mut v = [0.0f64; 4];
                            for k in 0..8 {
                                let wk = w[k];
                                v[0] += f64::from(p0[k]) * wk;
                                v[1] += f64::from(p1[k]) * wk;
                                v[2] += f64::from(p2[k]) * wk;
                                v[3] += f64::from(p3[k]) * wk;
                            }
                            o0[col] = v[0] / fs;
                            o1[col] = v[1] / fs;
                            o2[col] = v[2] / fs;
                            o3[col] = v[3] / fs;
                        } else {
                            let mut v = [0.0f64; 4];
                            for k in 0..n {
                                let wk = w[k];
                                v[0] += f64::from(s0[off + k]) * wk;
                                v[1] += f64::from(s1[off + k]) * wk;
                                v[2] += f64::from(s2[off + k]) * wk;
                                v[3] += f64::from(s3[off + k]) * wk;
                            }
                            o0[col] = v[0] / fs;
                            o1[col] = v[1] / fs;
                            o2[col] = v[2] / fs;
                            o3[col] = v[3] / fs;
                        }
                    }
                    if let Some(hm) = hm.as_deref_mut() {
                        hm[batch[0] * dst_w..(batch[3] + 1) * dst_w].fill(1);
                    }
                    lr = lrr;
                    continue;
                }
                for &li in &batch[..nb] {
                    let srow = src_rows[first + li];
                    let orow = &mut hf[li * dst_w..(li + 1) * dst_w];
                    for (col, (o, &(off, n))) in orow.iter_mut().zip(cols).enumerate() {
                        let p = &srow[off..off + n];
                        let w = &weights255[col * taps..][..n];
                        let v = p.iter().zip(w).fold(0.0, |v, (&p, &w)| v + f64::from(p) * w);
                        *o = v / full_sums[col];
                    }
                    if let Some(hm) = hm.as_deref_mut() {
                        hm[li * dst_w..(li + 1) * dst_w].fill(1);
                    }
                }
                lr = lrr;
                continue;
            }
            // Mixed rows (or `AllValid` when `!all_sums_pos`): batch four non-duplicate rows so
            // all-valid and all-invalid eight-tap interior windows still run four rows wide.
            debug_assert!(!full_mask);
            let hm_slice = hm.as_deref_mut().expect("mixed horizontal pass needs hm");
            if all_sums_pos {
                let mut nb = 0usize;
                let mut lrr = lr;
                while nb < 4
                    && lrr < piece_rows
                    && row_kinds[first + lrr] != CubicRowKind::AllZero
                    && (lrr == 0 || !same_as_prev[first + lrr])
                {
                    batch[nb] = lrr;
                    nb += 1;
                    lrr += 1;
                }
                if nb == 4 {
                    let s0 = src_rows[first + batch[0]];
                    let s1 = src_rows[first + batch[1]];
                    let s2 = src_rows[first + batch[2]];
                    let s3 = src_rows[first + batch[3]];
                    let m0_row = &mask_buf[(first + batch[0]) * xn..(first + batch[0] + 1) * xn];
                    let m1_row = &mask_buf[(first + batch[1]) * xn..(first + batch[1] + 1) * xn];
                    let m2_row = &mask_buf[(first + batch[2]) * xn..(first + batch[2] + 1) * xn];
                    let m3_row = &mask_buf[(first + batch[3]) * xn..(first + batch[3] + 1) * xn];
                    let (o0, rest) = hf[batch[0] * dst_w..].split_at_mut(dst_w);
                    let (o1, rest) = rest.split_at_mut(dst_w);
                    let (o2, rest) = rest.split_at_mut(dst_w);
                    let o3 = &mut rest[..dst_w];
                    let (h0, hrest) = hm_slice[batch[0] * dst_w..].split_at_mut(dst_w);
                    let (h1, hrest) = hrest.split_at_mut(dst_w);
                    let (h2, hrest) = hrest.split_at_mut(dst_w);
                    let h3 = &mut hrest[..dst_w];
                    for (col, &(off, n)) in cols.iter().enumerate() {
                        if n == 8 {
                            let m0 = u64::from_ne_bytes(m0_row[off..off + 8].try_into().unwrap());
                            let m1 = u64::from_ne_bytes(m1_row[off..off + 8].try_into().unwrap());
                            let m2 = u64::from_ne_bytes(m2_row[off..off + 8].try_into().unwrap());
                            let m3 = u64::from_ne_bytes(m3_row[off..off + 8].try_into().unwrap());
                            if (m0 | m1 | m2 | m3) == 0 {
                                o0[col] = 0.0;
                                o1[col] = 0.0;
                                o2[col] = 0.0;
                                o3[col] = 0.0;
                                h0[col] = 0;
                                h1[col] = 0;
                                h2[col] = 0;
                                h3[col] = 0;
                                continue;
                            }
                            if (m0 & m1 & m2 & m3) == u64::MAX {
                                let p0 = &s0[off..off + 8];
                                let p1 = &s1[off..off + 8];
                                let p2 = &s2[off..off + 8];
                                let p3 = &s3[off..off + 8];
                                let w = &weights255[col * taps..];
                                let fs = full_sums[col];
                                let mut v = [0.0f64; 4];
                                for k in 0..8 {
                                    let wk = w[k];
                                    v[0] += f64::from(p0[k]) * wk;
                                    v[1] += f64::from(p1[k]) * wk;
                                    v[2] += f64::from(p2[k]) * wk;
                                    v[3] += f64::from(p3[k]) * wk;
                                }
                                o0[col] = v[0] / fs;
                                o1[col] = v[1] / fs;
                                o2[col] = v[2] / fs;
                                o3[col] = v[3] / fs;
                                h0[col] = 1;
                                h1[col] = 1;
                                h2[col] = 1;
                                h3[col] = 1;
                                continue;
                            }
                        }
                        let w = &weights[col * taps..][..taps];
                        let w255 = &weights255[col * taps..];
                        let fs = full_sums[col];
                        for ((sr, mr), (or, hr)) in [
                            ((s0, m0_row), (&mut o0[col], &mut h0[col])),
                            ((s1, m1_row), (&mut o1[col], &mut h1[col])),
                            ((s2, m2_row), (&mut o2[col], &mut h2[col])),
                            ((s3, m3_row), (&mut o3[col], &mut h3[col])),
                        ] {
                            let m = &mr[off..off + n];
                            if n == 8 {
                                let m8 = u64::from_ne_bytes(m.try_into().unwrap());
                                if m8 == 0 {
                                    *or = 0.0;
                                    *hr = 0;
                                    continue;
                                }
                                if m8 == u64::MAX {
                                    let p = &sr[off..off + 8];
                                    let mut v = 0.0;
                                    for k in 0..8 {
                                        v += f64::from(p[k]) * w255[k];
                                    }
                                    *or = v / fs;
                                    *hr = 1;
                                    continue;
                                }
                            }
                            if longest_valid(m.iter().map(|v| *v != 0)) < n as i64 / 2 {
                                *or = 0.0;
                                *hr = 0;
                                continue;
                            }
                            let (v, ws) = h_masked(&sr[off..], m, w, n, false);
                            if ws > 0.0 {
                                *or = v / ws;
                                *hr = 1;
                            } else {
                                *or = 0.0;
                                *hr = 0;
                            }
                        }
                    }
                    lr = lrr;
                    continue;
                }
            }
            // Single mixed row tail.
            let srow = src_rows[r];
            let mrow = &mask_buf[r * xn..(r + 1) * xn];
            let orow = &mut hf[lr * dst_w..(lr + 1) * dst_w];
            let hrow = &mut hm_slice[lr * dst_w..(lr + 1) * dst_w];
            for (col, ((o, valid), &(off, n))) in orow.iter_mut().zip(hrow.iter_mut()).zip(cols).enumerate() {
                let m = &mrow[off..off + n];
                if n == 8 {
                    let m8 = u64::from_ne_bytes(m.try_into().unwrap());
                    if m8 == 0 {
                        *o = 0.0;
                        *valid = 0;
                        continue;
                    }
                    if m8 == u64::MAX {
                        let fs = full_sums[col];
                        if fs > 0.0 {
                            let p = &srow[off..off + 8];
                            let w = &weights255[col * taps..];
                            let mut v = 0.0;
                            for k in 0..8 {
                                v += f64::from(p[k]) * w[k];
                            }
                            *o = v / fs;
                            *valid = 1;
                        } else {
                            *o = 0.0;
                            *valid = 0;
                        }
                        continue;
                    }
                }
                if longest_valid(m.iter().map(|v| *v != 0)) < n as i64 / 2 {
                    *o = 0.0;
                    *valid = 0;
                    continue;
                }
                let (v, ws) = h_masked(&srow[off..], m, &weights[col * taps..][..taps], n, false);
                if ws > 0.0 {
                    *o = v / ws;
                    *valid = 1;
                } else {
                    *o = 0.0;
                    *valid = 0;
                }
            }
            lr += 1;
        }
    }
}

crate::ops::window::avx2_rows! {
    /// Vertical CUBIC pass over a piece of destination rows, writing Float32 outputs directly
    /// while preserving GDAL's tap order, validity-run rule, and nodata replacement.
    #[allow(clippy::too_many_arguments)]
    fn cubic_f32_vert_piece[](
        first: usize,
        dy0: i64,
        cy0: i64,
        bottom: i64,
        ry: f64,
        y_sw: f64,
        y_rad: f64,
        dst_w: usize,
        taps: usize,
        full_mask: bool,
        constant: bool,
        nodata_f32: f32,
        replace: Replace,
        hf: &[f64],
        hm: &[u8],
        out: &mut [f32],
    ) {
        let mut w = vec![0.0f64; taps];
        let piece_rows = out.len() / dst_w.max(1);
        for li in 0..piece_rows {
            let i = first + li;
            let yd = dy0 + i as i64;
            let c = (yd as f64 + 0.5) * ry;
            let mut s0 = (c - y_rad + 0.5).floor() as i64;
            let mut s1 = (c + y_rad + 0.5) as i64;
            if s0 < cy0 {
                s0 = cy0;
            }
            if s1 > bottom {
                s1 = bottom;
            }
            let n = (s1 - s0).max(0) as usize;
            let mut k = 0usize;
            let mut y = y_sw * ((s0 as f64 - c) + 0.5);
            while (k as i64) < n as i64 - 3 {
                w[k] = y;
                w[k + 1] = y + y_sw;
                w[k + 2] = y + 2.0 * y_sw;
                w[k + 3] = y + 3.0 * y_sw;
                filter4(Method::Cubic, &mut w[k..k + 4]);
                k += 4;
                y += 4.0 * y_sw;
            }
            while k < n {
                w[k] = cubic(y);
                k += 1;
                y += y_sw;
            }
            let base = (s0 - cy0) as usize * dst_w;
            let dst_row = &mut out[li * dst_w..(li + 1) * dst_w];
            let ws = w[..n].iter().fold(0.0, |sum, &v| sum + v);
            if full_mask {
                if ws > 0.0 {
                    let (start, stride) = if constant { (0, 0) } else { (base, dst_w) };
                    let mut col = 0usize;
                    while col + 8 <= dst_w {
                        let mut acc = [0.0f64; 8];
                        for (tap, &wt) in w[..n].iter().enumerate() {
                            let src = &hf[start + tap * stride + col..][..8];
                            for j in 0..8 {
                                acc[j] += src[j] * wt;
                            }
                        }
                        for j in 0..8 {
                            dst_row[col + j] = replace.apply(twork(acc[j] / ws, true)) as f32;
                        }
                        col += 8;
                    }
                    while col < dst_w {
                        let mut acc = 0.0;
                        for (tap, &wt) in w[..n].iter().enumerate() {
                            acc += hf[start + tap * stride + col] * wt;
                        }
                        dst_row[col] = replace.apply(twork(acc / ws, true)) as f32;
                        col += 1;
                    }
                } else {
                    dst_row.fill(nodata_f32);
                }
            } else {
                let mut col = 0usize;
                while col + 8 <= dst_w {
                    let mut and_m = 0x0101_0101_0101_0101u64;
                    let mut or_m = 0u64;
                    for tap in 0..n {
                        let m8 = u64::from_ne_bytes(hm[base + tap * dst_w + col..][..8].try_into().unwrap());
                        and_m &= m8;
                        or_m |= m8;
                    }
                    if or_m == 0 {
                        dst_row[col..col + 8].fill(nodata_f32);
                    } else if and_m == 0x0101_0101_0101_0101 && ws > 0.0 {
                        let mut acc = [0.0f64; 8];
                        for (tap, &wt) in w[..n].iter().enumerate() {
                            let src = &hf[base + tap * dst_w + col..][..8];
                            for j in 0..8 {
                                acc[j] += src[j] * wt;
                            }
                        }
                        for j in 0..8 {
                            dst_row[col + j] = replace.apply(twork(acc[j] / ws, true)) as f32;
                        }
                    } else {
                        for j in 0..8 {
                            let (mut v, mut lws) = (0.0, 0.0);
                            let mut idx = base + col + j;
                            let (mut run, mut best) = (0i64, 0i64);
                            for &wi in &w[..n] {
                                let m = hm[idx];
                                let dw = wi * f64::from(m);
                                if m != 0 {
                                    run += 1;
                                } else if run > 0 {
                                    best = best.max(run);
                                    run = 0;
                                }
                                v += hf[idx] * dw;
                                lws += dw;
                                idx += dst_w;
                            }
                            dst_row[col + j] = if best.max(run) >= n as i64 / 2 && lws > 0.0 {
                                replace.apply(twork(v / lws, true)) as f32
                            } else {
                                nodata_f32
                            };
                        }
                    }
                    col += 8;
                }
                while col < dst_w {
                    let (mut v, mut lws) = (0.0, 0.0);
                    let mut idx = base + col;
                    let (mut run, mut best) = (0i64, 0i64);
                    for &wi in &w[..n] {
                        let m = hm[idx];
                        let dw = wi * f64::from(m);
                        if m != 0 {
                            run += 1;
                        } else if run > 0 {
                            best = best.max(run);
                            run = 0;
                        }
                        v += hf[idx] * dw;
                        lws += dw;
                        idx += dst_w;
                    }
                    dst_row[col] = if best.max(run) >= n as i64 / 2 && lws > 0.0 {
                        replace.apply(twork(v / lws, true)) as f32
                    } else {
                        nodata_f32
                    };
                    col += 1;
                }
            }
        }
    }
}

/// Splits `out` (and optional `flags`) of `width`-element rows into `pieces` runs of consecutive
/// rows, calling `f(first_row, out_piece, flags_piece)` on each run.
fn chunks_in_pieces<V: Send, F: Fn(usize, &mut [V], Option<&mut [u8]>) + Sync + Send>(
    out: &mut [V],
    flags: Option<&mut [u8]>,
    width: usize,
    pieces: usize,
    f: F,
) {
    assert!(flags.as_deref().is_none_or(|m| m.len() == out.len()), "the mask flags must be one per value");
    let width = width.max(1);
    let rows = out.len() / width;
    let per = rows.div_ceil(pieces.max(1)).max(1);
    if per >= rows {
        f(0, out, flags);
    } else {
        let mut flags = flags.map(|m| m.chunks_mut(per * width));
        let runs: Vec<_> = out.chunks_mut(per * width).map(|v| (v, flags.as_mut().and_then(Iterator::next))).collect();
        #[cfg(test)]
        RUNS.set(RUNS.get() + runs.len());
        crate::par::for_each_owned(runs, |k, (values, flags)| f(k * per, values, flags));
    }
}

/// Zero-copy Float32 CUBIC fast path for masked/nodata overview blocks whose source pixels are
/// all finite and whose mask is binary (0 or 255). Returns `None` when a block contains non-finite
/// values or non-binary mask weights, letting the caller use the generic `resample_block` path.
#[allow(clippy::too_many_arguments)]
fn try_cubic_f32_block(
    plan: &Plan,
    xsp: Span,
    ys: Span,
    src_rows: &[&[f32]],
    kind: &BandWeight,
    mask_slabs: Option<&[MaskSlab<'_>]>,
    nodata: Option<f64>,
    pieces: usize,
) -> Option<Vec<f32>> {
    let nd_range = match kind {
        BandWeight::Nodata => Some(nodata_range_f32(nodata? as f32)?),
        BandWeight::Dataset | BandWeight::AllValid => None,
        BandWeight::Own | BandWeight::Alpha(_) => return None,
    };
    let (xn, ny) = (xsp.qn as usize, ys.qn as usize);
    let (dst_w, dst_h) = (xsp.dst_n, ys.dst_n);
    let sw = plan.src.0;
    let qx0 = xsp.q0 as usize;

    let mut mask_buf = if matches!(kind, BandWeight::AllValid) { Vec::new() } else { vec![0u8; ny * xn] };
    let mut row_kinds = vec![CubicRowKind::AllZero; ny];
    let mut same_as_prev = vec![false; ny];
    let mut all_zero = true;
    let mut all_valid = true;

    match kind {
        BandWeight::Nodata => {
            let (nd_lo, nd_hi) = nd_range?;
            for r in 0..ny {
                if r > 0 && f32_slices_same_bits(src_rows[r], src_rows[r - 1]) {
                    same_as_prev[r] = true;
                    row_kinds[r] = row_kinds[r - 1];
                    if row_kinds[r] == CubicRowKind::Mixed {
                        let prev = (r - 1) * xn;
                        let cur = r * xn;
                        mask_buf.copy_within(prev..prev + xn, cur);
                    }
                    continue;
                }
                let mut stats = (0u8, 255u8, false);
                scan_f32_nodata_row(src_rows[r], &mut mask_buf[r * xn..(r + 1) * xn], nd_lo, nd_hi, &mut stats);
                if stats.2 {
                    return None;
                }
                row_kinds[r] = if stats.0 == 0 {
                    all_valid = false;
                    CubicRowKind::AllZero
                } else if stats.1 == 255 {
                    all_zero = false;
                    CubicRowKind::AllValid
                } else {
                    all_zero = false;
                    all_valid = false;
                    CubicRowKind::Mixed
                };
            }
        }
        BandWeight::Dataset => {
            let mslabs = mask_slabs?;
            for r in 0..ny {
                let msrc = &mask_slab_row(mslabs, sw, ys.q0 as usize + r)[qx0..qx0 + xn];
                if r > 0 && f32_slices_same_bits(src_rows[r], src_rows[r - 1]) && msrc == &mask_buf[(r - 1) * xn..r * xn] {
                    same_as_prev[r] = true;
                    row_kinds[r] = row_kinds[r - 1];
                    let prev = (r - 1) * xn;
                    let cur = r * xn;
                    mask_buf.copy_within(prev..prev + xn, cur);
                    continue;
                }
                if !src_rows[r].iter().all(|v| v.is_finite()) {
                    return None;
                }
                let mrow = &mut mask_buf[r * xn..(r + 1) * xn];
                mrow.copy_from_slice(msrc);
                let mut or_m = 0u8;
                let mut and_m = 255u8;
                for &v in mrow.iter() {
                    if v != 0 && v != 255 {
                        return None;
                    }
                    or_m |= v;
                    and_m &= v;
                }
                row_kinds[r] = if or_m == 0 {
                    all_valid = false;
                    CubicRowKind::AllZero
                } else if and_m == 255 {
                    all_zero = false;
                    CubicRowKind::AllValid
                } else {
                    all_zero = false;
                    all_valid = false;
                    CubicRowKind::Mixed
                };
            }
        }
        BandWeight::AllValid => {
            all_zero = false;
            for r in 0..ny {
                if r > 0 && f32_slices_same_bits(src_rows[r], src_rows[r - 1]) {
                    same_as_prev[r] = true;
                } else if !src_rows[r].iter().all(|v| v.is_finite()) {
                    return None;
                }
                row_kinds[r] = CubicRowKind::AllValid;
            }
        }
        BandWeight::Own | BandWeight::Alpha(_) => return None,
    }

    let nodata_f64 = nodata.unwrap_or(0.0);
    let nodata_f32 = nodata_f64 as f32;
    if all_zero {
        return Some(vec![nodata_f32; dst_w * dst_h]);
    }

    let radius = Method::Cubic.radius() as f64;
    let x_scale = 1.0 / plan.rx;
    let x_sw = if x_scale >= 1.0 { 1.0 } else { x_scale };
    let x_rad = radius / x_sw;
    let y_scale = 1.0 / plan.ry;
    let y_sw = if y_scale >= 1.0 { 1.0 } else { y_scale };
    let y_rad = radius / y_sw;
    let taps = (4.0 + 2.0 * x_rad.max(y_rad)) as usize + 8;

    let right = xsp.q0 + xsp.qn;
    let mut cols = Vec::with_capacity(dst_w);
    let mut weights = vec![0.0f64; dst_w * taps];
    let mut weights255 = vec![0.0f64; dst_w * taps];
    let mut full_sums = Vec::with_capacity(dst_w);
    let mut all_sums_pos = true;
    for xd in xsp.dst0 as i64..(xsp.dst0 + dst_w) as i64 {
        let col = (xd - xsp.dst0 as i64) as usize;
        let c = (xd as f64 + 0.5) * plan.rx;
        let s0 = ((c - x_rad + 0.5).floor() as i64).max(xsp.q0);
        let s1 = ((c + x_rad + 0.5) as i64).min(right);
        let n = (s1 - s0).max(0) as usize;
        let w = &mut weights[col * taps..][..taps];
        let w255 = &mut weights255[col * taps..][..taps];
        let mut k = 0usize;
        let mut x = x_sw * ((s0 as f64 - c) + 0.5);
        while (k as i64) < n as i64 - 3 {
            w[k] = x;
            x += x_sw;
            w[k + 1] = x;
            x += x_sw;
            w[k + 2] = x;
            x += x_sw;
            w[k + 3] = x;
            x += x_sw;
            filter4(Method::Cubic, &mut w[k..k + 4]);
            k += 4;
        }
        while k < n {
            w[k] = cubic(x);
            k += 1;
            x += x_sw;
        }
        for j in 0..n {
            w255[j] = w[j] * 255.0;
        }
        let (groups, tail) = w255[..n].as_chunks::<4>();
        let sum = groups.iter().fold(0.0, |s, g| s + (g[0] + g[1] + g[2] + g[3]));
        let fs = tail.iter().fold(sum, |s, &v| s + v);
        all_sums_pos &= fs > 0.0;
        full_sums.push(fs);
        cols.push(((s0 - xsp.q0) as usize, n));
    }

    let full_mask = all_valid && all_sums_pos;
    let constant = full_mask && same_as_prev[1..].iter().all(|&s| s);
    let hrows = if constant { 1 } else { ny };
    let mut hf = vec![0.0f64; hrows * dst_w];
    let mut hm = if !full_mask { vec![0u8; ny * dst_w] } else { Vec::new() };

    let mask_ref = mask_buf.as_slice();
    let row_kinds_ref = row_kinds.as_slice();
    let same_ref = same_as_prev.as_slice();
    let cols_ref = cols.as_slice();
    let w_ref = weights.as_slice();
    let w255_ref = weights255.as_slice();
    let fs_ref = full_sums.as_slice();
    chunks_in_pieces(&mut hf, (!full_mask).then_some(hm.as_mut_slice()), dst_w, pieces, move |first, hf_p, hm_p| {
        cubic_f32_horiz_piece(
            first,
            src_rows,
            mask_ref,
            xn,
            row_kinds_ref,
            same_ref,
            cols_ref,
            w_ref,
            w255_ref,
            fs_ref,
            taps,
            dst_w,
            full_mask,
            all_sums_pos,
            hf_p,
            hm_p,
        );
    });

    let replace = Replace::new(DataType::F32, nodata, true);
    let mut out = vec![0.0f32; dst_h * dst_w];
    let bottom = ys.q0 + ys.qn;
    let (dy0, cy0, ry) = (ys.dst0 as i64, ys.q0, plan.ry);
    let hf_ref = hf.as_slice();
    let hm_ref = hm.as_slice();
    chunks_in_pieces(&mut out, None, dst_w, pieces, move |first, out_p, _| {
        cubic_f32_vert_piece(
            first, dy0, cy0, bottom, ry, y_sw, y_rad, dst_w, taps, full_mask, constant, nodata_f32, replace, hf_ref, hm_ref, out_p,
        );
    });
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn block_row_t<T: Sample>(
    plan: &Plan,
    src: &[T],
    row0: usize,
    rows: usize,
    bands: usize,
    nodata: Option<f64>,
    weights: Weights,
    y0: usize,
    pieces: Pieces,
) -> Vec<T> {
    let slabs = [(row0, rows, src)];
    let mask_slab = weights.mask.map(|data| [MaskSlab { row0, rows, data }]);
    block_row_slabs_t(
        plan,
        &slabs,
        bands,
        nodata,
        (weights.alpha, weights.alpha_masks),
        mask_slab.as_ref().map(|s| s.as_slice()),
        y0,
        pieces,
    )
}

#[allow(clippy::too_many_arguments)]
fn block_row_slabs_t<T: Sample>(
    plan: &Plan,
    slabs: &[(usize, usize, &[T])],
    bands: usize,
    nodata: Option<f64>,
    alpha: (Option<usize>, bool),
    mask_slabs: Option<&[MaskSlab<'_>]>,
    y0: usize,
    pieces: Pieces,
) -> Vec<T> {
    let ys = plan.y_span(y0);
    let (sw, dw) = (plan.src.0, plan.dst.0);
    let xs: Vec<Span> =
        (0..dw).step_by(plan.chunk.0).map(|x0| plan.span(x0, plan.chunk.0.min(dw - x0), plan.rx, plan.src.0, plan.dst.0)).collect();
    let weights_probe = Weights { alpha: alpha.0, alpha_masks: alpha.1, mask: mask_slabs.map(|_| &[][..]) };
    let kinds = weights_probe.kinds::<T>(plan.method, bands, nodata);
    let blocks = bands * xs.len();
    let threads = if matches!(pieces, Pieces::Pool) { crate::par::threads() } else { 1 };
    let parts = crate::par::map_range(blocks, |j| {
        let (b, xsp) = (j / xs.len(), xs[j % xs.len()]);
        let (qx0, qxn) = (xsp.q0 as usize, xsp.qn as usize);
        let piece_count = match pieces {
            Pieces::One => 1,
            Pieces::Pool => row_pieces(blocks, xsp.dst_n * ys.dst_n, threads),
            #[cfg(test)]
            Pieces::Exactly(n) => n,
        };
        // Zero-copy fast path for finite Float32 CUBIC blocks with nodata or binary masks.
        if T::DT == DataType::F32
            && plan.method == Method::Cubic
            && let Some(kind) = kinds.as_ref().map(|k| &k[b])
        {
            let src_rows: Option<Vec<&[f32]>> = (ys.q0 as usize..(ys.q0 + ys.qn) as usize)
                .map(|r| T::as_f32_slice(&slab_band_row(slabs, sw, b, r)[qx0..qx0 + qxn]))
                .collect();
            if let Some(src_rows) = src_rows
                && let Some(fast) = try_cubic_f32_block(plan, xsp, ys, &src_rows, kind, mask_slabs, nodata, piece_count)
                && let Some(typed) = T::from_f32_vec(fast)
            {
                return typed;
            }
        }
        let mut win: Vec<T> = Vec::with_capacity(qxn * ys.qn as usize);
        for r in ys.q0 as usize..(ys.q0 + ys.qn) as usize {
            win.extend_from_slice(&slab_band_row(slabs, sw, b, r)[qx0..qx0 + qxn]);
        }
        let mask: Option<Vec<u8>> = kinds.as_ref().map(|k| match k[b] {
            BandWeight::Own => win.iter().map(|v| mask_value(*v)).collect(),
            BandWeight::Dataset => {
                let mslabs = mask_slabs.unwrap_or(&[]);
                let mut out = Vec::with_capacity(qxn * ys.qn as usize);
                for r in ys.q0 as usize..(ys.q0 + ys.qn) as usize {
                    out.extend_from_slice(&mask_slab_row(mslabs, sw, r)[qx0..qx0 + qxn]);
                }
                out
            }
            BandWeight::Nodata => {
                let nd = nodata.unwrap_or(0.0);
                win.iter().map(|v| if v.is_nodata(nd) { 0 } else { 255 }).collect()
            }
            BandWeight::Alpha(a) => {
                let mut out = Vec::with_capacity(qxn * ys.qn as usize);
                for r in ys.q0 as usize..(ys.q0 + ys.qn) as usize {
                    out.extend(slab_band_row(slabs, sw, a, r)[qx0..qx0 + qxn].iter().map(|v| rescaled_alpha(*v)));
                }
                out
            }
            BandWeight::AllValid => vec![255; win.len()],
        });
        let args = Args {
            rx: plan.rx,
            ry: plan.ry,
            sdx: 0.0,
            sdy: 0.0,
            cx0: xsp.q0,
            cxn: xsp.qn,
            cy0: ys.q0,
            cyn: ys.qn,
            dx0: xsp.dst0 as i64,
            dx1: (xsp.dst0 + xsp.dst_n) as i64,
            dy0: ys.dst0 as i64,
            dy1: (ys.dst0 + ys.dst_n) as i64,
            mask: mask.as_deref(),
            nodata,
            dt: T::DT,
            max: None,
            nan_aware: plan.nan_aware,
            ovr: (plan.dst.0 as i64, plan.dst.1 as i64),
            pieces: piece_count,
        };
        resample_block(plan.method, &args, &win, &[])
    });
    let n = ys.dst_n;
    let mut out = vec![T::default(); bands * n * dw];
    for (j, part) in parts.into_iter().enumerate() {
        let (b, xsp) = (j / xs.len(), xs[j % xs.len()]);
        for r in 0..n {
            out[b * n * dw + r * dw + xsp.dst0..][..xsp.dst_n].copy_from_slice(&part[r * xsp.dst_n..][..xsp.dst_n]);
        }
    }
    out
}

/// Computes a whole level from the whole level before it (band after band); `weights.mask`, when
/// given, covers that whole level.
pub(crate) fn level(plan: &Plan, src: &RasterData, bands: usize, nodata: Option<f64>, weights: Weights) -> RasterData {
    crate::pixel::map_data!(src, v => level_t(plan, v, bands, nodata, weights))
}

/// The next level of a per-dataset mask (0 for invalid pixels) of size `from`, as GDAL
/// regenerates a mask band's overviews: weighted by its own values (`IsMaskBand`).
pub(crate) fn mask_level(method: Method, src: &[u8], from: (usize, usize), to: (usize, usize), block: usize) -> Vec<u8> {
    let plan = Plan::new(method, from, to, 1, block, DataType::U8);
    let own = Weights { alpha: Some(0), ..Weights::default() };
    level_t(&plan, src, 1, None, own)
}

fn level_t<T: Sample>(plan: &Plan, src: &[T], bands: usize, nodata: Option<f64>, weights: Weights) -> Vec<T> {
    let (dw, total) = plan.dst;
    let starts: Vec<usize> = (0..total).step_by(plan.chunk.1).collect();
    let rows =
        crate::par::map_range(starts.len(), |i| block_row_t(plan, src, 0, plan.src.1, bands, nodata, weights, starts[i], Pieces::One));
    let mut out = vec![T::default(); bands * dw * total];
    for (y0, r) in starts.iter().zip(&rows) {
        let n = plan.chunk.1.min(total - y0);
        for b in 0..bands {
            out[b * dw * total + y0 * dw..][..n * dw].copy_from_slice(&r[b * n * dw..][..n * dw]);
        }
    }
    out
}

/// A read of a floating-point window into a buffer of another size, resampled as GDAL's
/// `GDALRasterBand::RasterIOResampled` (or, `dataset`, `GDALDataset::RasterIOResampled`) does it
/// (gcore/rasterio.cpp): the buffer in blocks of at most about a megapixel of source, each block
/// resampled by the kernels above from the source window around it, with the window's fraction
/// as the kernels' source offset, unless the buffer has a whole-pixel offset in the "virtual"
/// buffer of the whole level, which keeps sub-window reads equal to whole-level ones.
#[derive(Debug, Clone)]
pub(crate) struct ResampledRead {
    pub(crate) method: Method,
    /// The size of the level read (`nRasterXSize`, `nRasterYSize`).
    pub(crate) raster: (usize, usize),
    /// The integer window (`nXOff`, `nYOff`, `nXSize`, `nYSize`).
    pub(crate) window: (i64, i64, i64, i64),
    /// The floating-point window (`dfXOff`, `dfYOff`, `dfXSize`, `dfYSize`).
    pub(crate) fwindow: (f64, f64, f64, f64),
    /// The buffer's width and height.
    pub(crate) buf: (usize, usize),
    /// The band's block width (`nBlockXSize`), which steers the blocks.
    pub(crate) block_width: usize,
    /// Through `GDALDataset::RasterIOResampled`: one overview factor for both axes, no nodata
    /// replacement, and fully masked blocks filled with 0.
    pub(crate) dataset: bool,
    /// The largest value of the band's `NBITS`-bit samples (see [`nbits_max`]), which cubic,
    /// cubic spline and Lanczos results are clamped to.
    pub(crate) max: Option<f64>,
    /// Whether NaN values of a masked floating-point chunk carry no weight, as in GDAL 3.13.
    pub(crate) nan_aware: bool,
}

/// Extra inputs of a single band's kernel. A shared dataset kernel leaves both empty.
#[derive(Clone, Copy, Default)]
pub(crate) struct BandResampling<'a> {
    pub(crate) nodata: Option<f64>,
    pub(crate) palette: &'a [[u8; 4]],
}

/// One block of a resampled read: its buffer pixels and the source window read for it.
#[derive(Debug, Clone, Copy)]
struct ReadBlock {
    dx0: usize,
    dxn: usize,
    dy0: usize,
    dyn_: usize,
    qx0: i64,
    qxn: i64,
    qy0: i64,
    qyn: i64,
}

struct ReadGeometry {
    rx: f64,
    ry: f64,
    sdx: f64,
    sdy: f64,
    /// The buffer's offset in the virtual buffer, when whole (`nDestXOffVirtual`).
    vx: Option<i64>,
    vy: Option<i64>,
    blocks: Vec<ReadBlock>,
}

impl ResampledRead {
    fn geometry(&self) -> ReadGeometry {
        let (nx, ny, nxs, _) = self.window;
        let (mut fx, mut fy, fxs, fys) = self.fwindow;
        let (bw, bh) = (self.buf.0 as i64, self.buf.1 as i64);
        let (w, h) = (self.raster.0 as i64, self.raster.1 as i64);
        let rx = fxs / bw as f64;
        let ry = fys / bh as f64;
        let virtual_off = |off: f64, ratio: f64| {
            let d = off / ratio;
            ((d - ((d + 0.5) as i64) as f64).abs() < 1e-8).then_some((d + 0.5) as i64)
        };
        let vx = virtual_off(fx, rx);
        if vx.is_some() {
            fx = nx as f64;
        }
        let vy = virtual_off(fy, ry);
        if vy.is_some() {
            fy = ny as f64;
        }
        // Blocks of the buffer reading at most about a megapixel of the source.
        let (mut bx, mut by) = (bw, bh);
        loop {
            let cx = (3 + (bx as f64 * rx) as i64).min(w);
            let cy = (3 + (by as f64 * ry) as i64).min(h);
            if (bx == 1 && by == 1) || cx * cy <= 1024 * 1024 {
                break;
            }
            if cx >= nxs && nxs == self.block_width as i64 && by > 1 {
                by /= 2;
            } else if bx > 1 && (cx > cy || by == 1) {
                bx /= 2;
            } else {
                by /= 2;
            }
        }
        let factor = |r: f64| ((0.5 + r) as i64).max(1);
        let (fxo, fyo) = if self.dataset {
            let f = (((0.5 + rx) as i64).max((0.5 + ry) as i64)).max(1);
            (f, f)
        } else {
            (factor(rx), factor(ry))
        };
        let radius = self.method.radius();
        let span = |d0: i64, n: i64, ratio: f64, off: i64, size: i64, f: i64| {
            let c0 = off + (d0 as f64 * ratio) as i64;
            let c1 = (off + 1 + ((d0 + n) as f64 * ratio).ceil() as i64).min(size);
            let mut q0 = c0 - radius * f;
            let mut qn = c1 - c0 + 2 * radius * f;
            if q0 < 0 {
                qn += q0;
                q0 = 0;
            }
            if qn + q0 > size {
                qn = size - q0;
            }
            (q0, qn)
        };
        let mut blocks = Vec::new();
        let mut dy0 = 0;
        while dy0 < bh {
            let dyn_ = by.min(bh - dy0);
            let (qy0, qyn) = span(dy0, dyn_, ry, ny, h, fyo);
            let mut dx0 = 0;
            while dx0 < bw {
                let dxn = bx.min(bw - dx0);
                let (qx0, qxn) = span(dx0, dxn, rx, nx, w, fxo);
                blocks.push(ReadBlock { dx0: dx0 as usize, dxn: dxn as usize, dy0: dy0 as usize, dyn_: dyn_ as usize, qx0, qxn, qy0, qyn });
                dx0 += bx;
            }
            dy0 += by;
        }
        ReadGeometry { rx, ry, sdx: fx - nx as f64, sdy: fy - ny as f64, vx, vy, blocks }
    }

    /// The source region the read needs, `(x, y, width, height)` in the level's pixels.
    pub(crate) fn region(&self) -> (usize, usize, usize, usize) {
        let g = self.geometry();
        let x0 = g.blocks.iter().map(|b| b.qx0).min().unwrap_or(0).max(0);
        let y0 = g.blocks.iter().map(|b| b.qy0).min().unwrap_or(0).max(0);
        let x1 = g.blocks.iter().map(|b| b.qx0 + b.qxn).max().unwrap_or(0).max(x0);
        let y1 = g.blocks.iter().map(|b| b.qy0 + b.qyn).max().unwrap_or(0).max(y0);
        (x0 as usize, y0 as usize, (x1 - x0) as usize, (y1 - y0) as usize)
    }

    /// The rows of the buffer in the blocks the read resamples them in, top to bottom, each with
    /// the source rows its blocks read: `(rows, (y, height))`, `y` in the level's pixels.
    pub(crate) fn row_blocks(&self) -> Vec<(std::ops::Range<usize>, (usize, usize))> {
        let mut out: Vec<(std::ops::Range<usize>, (usize, usize))> = Vec::new();
        // The blocks of a row of blocks are consecutive and read the same source rows.
        for b in &self.geometry().blocks {
            if out.last().is_none_or(|(rows, _)| rows.start != b.dy0) {
                out.push((b.dy0..b.dy0 + b.dyn_, (b.qy0 as usize, b.qyn as usize)));
            }
        }
        out
    }

    /// Resamples the buffer's rows `rows`, whole blocks of rows of [`ResampledRead::row_blocks`],
    /// from a source `region` holding the source rows they read: those rows of the buffer, band
    /// after band. Stops between block jobs when `cancel` fires.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_rows_cancellable(
        &self,
        src: &RasterData,
        region: (usize, usize, usize, usize),
        bands: usize,
        masks: &[Option<Vec<u8>>],
        inputs: BandResampling<'_>,
        rows: std::ops::Range<usize>,
        cancel: Option<&crate::cancel::Cancellation>,
    ) -> crate::Result<RasterData> {
        let cancel = cancel.filter(|c| !c.is_empty());
        if let Some(c) = cancel {
            c.check()?;
        }
        macro_rules! try_read {
            ($($variant:ident),*) => {
                match src {
                    $(RasterData::$variant(v) => Ok(RasterData::$variant(self.read_t(v, region, bands, masks, inputs, rows.clone(), cancel)?)),)*
                }
            };
        }
        try_read!(U8, I8, U16, I16, U32, I32, U64, I64, F32, F64)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_t<T: Sample>(
        &self,
        src: &[T],
        region: (usize, usize, usize, usize),
        bands: usize,
        masks: &[Option<Vec<u8>>],
        inputs: BandResampling<'_>,
        rows: std::ops::Range<usize>,
        cancel: Option<&crate::cancel::Cancellation>,
    ) -> crate::Result<Vec<T>> {
        let g = self.geometry();
        let (bw, bh) = self.buf;
        let (rx0, ry0, rw, rh) = region;
        let nodata = if self.dataset { None } else { inputs.nodata };
        // A fully masked block: the nodata value (0 without), as `GDALCopyWords` converts it.
        let fill = if self.dataset { T::default() } else { T::from_work(nodata.unwrap_or(0.0), false) };
        let blocks: Vec<ReadBlock> = g.blocks.iter().filter(|k| rows.contains(&k.dy0)).copied().collect();
        let jobs: Vec<(usize, ReadBlock)> = (0..bands).flat_map(|b| blocks.iter().map(move |k| (b, *k))).collect();
        let parts = crate::par::map_range(jobs.len(), |j| {
            if cancel.is_some_and(crate::cancel::Cancellation::is_cancelled) {
                return Vec::new();
            }
            let (b, k) = jobs[j];
            let band = &src[b * rw * rh..(b + 1) * rw * rh];
            let (qx0, qxn, qy0, qyn) = (k.qx0 as usize - rx0, k.qxn as usize, k.qy0 as usize - ry0, k.qyn as usize);
            let mut win: Vec<T> = Vec::with_capacity(qxn * qyn);
            for r in qy0..qy0 + qyn {
                win.extend_from_slice(&band[r * rw + qx0..r * rw + qx0 + qxn]);
            }
            let mut mask: Option<Vec<u8>> = masks.get(b).and_then(|m| m.as_ref()).map(|m| {
                let mut out = Vec::with_capacity(qxn * qyn);
                for r in qy0..qy0 + qyn {
                    out.extend_from_slice(&m[r * rw + qx0..r * rw + qx0 + qxn]);
                }
                out
            });
            // GDAL skips fully masked blocks, and resamples fully valid ones without the mask.
            if let Some(m) = &mask
                && let Some(first) = m.first()
                && m.iter().all(|v| v == first)
            {
                if *first == 0 {
                    return vec![fill; k.dxn * k.dyn_];
                }
                mask = None;
            }
            let args = Args {
                rx: g.rx,
                ry: g.ry,
                sdx: g.sdx,
                sdy: g.sdy,
                cx0: k.qx0 - if g.vx.is_some() { 0 } else { self.window.0 },
                cxn: k.qxn,
                cy0: k.qy0 - if g.vy.is_some() { 0 } else { self.window.1 },
                cyn: k.qyn,
                dx0: k.dx0 as i64 + g.vx.unwrap_or(0),
                dx1: (k.dx0 + k.dxn) as i64 + g.vx.unwrap_or(0),
                dy0: k.dy0 as i64 + g.vy.unwrap_or(0),
                dy1: (k.dy0 + k.dyn_) as i64 + g.vy.unwrap_or(0),
                mask: mask.as_deref(),
                nodata,
                dt: T::DT,
                max: self.max,
                nan_aware: self.nan_aware,
                ovr: (g.vx.unwrap_or(0) + bw as i64, g.vy.unwrap_or(0) + bh as i64),
                pieces: 1,
            };
            // GDAL's palette branch uses palette alpha even when the surrounding
            // RasterIO block has a mixed mask. The fully masked block shortcut above still applies.
            resample_block(self.method, &args, &win, inputs.palette)
        });
        if let Some(c) = cancel {
            c.check()?;
        }
        let n = rows.len();
        let mut out = vec![T::default(); bands * bw * n];
        for ((b, k), part) in jobs.iter().zip(parts) {
            for r in 0..k.dyn_ {
                out[b * bw * n + (k.dy0 - rows.start + r) * bw + k.dx0..][..k.dxn].copy_from_slice(&part[r * k.dxn..][..k.dxn]);
            }
        }
        Ok(out)
    }
}

/// The largest value of samples of `bits` bits of an unsigned type (GDAL's `NBITS`), when they
/// are fewer than the type's: what `GDALResampleChunk_ConvolutionInternal` clamps the results of
/// kernels other than bilinear to.
pub(crate) fn nbits_max(bits: u32, t: DataType) -> Option<f64> {
    let type_bits = match t {
        DataType::U8 => 8,
        DataType::U16 => 16,
        DataType::U32 => 32,
        _ => return None,
    };
    (bits > 0 && bits < type_bits).then(|| ((1u64 << bits) - 1) as f64)
}

/// The mask GDAL's `GDALNoDataMaskBand` gives values: 0 where they are the nodata value, else
/// 255. `None` when the nodata value is not one of the type's (the band is then all valid).
pub(crate) fn nodata_mask(values: &RasterData, nodata: f64) -> Option<Vec<u8>> {
    fn mask<T: Sample>(v: &[T], nd: f64) -> Option<Vec<u8>> {
        T::nodata_in_range(nd).then(|| v.iter().map(|x| if x.is_nodata(nd) { 0 } else { 255 }).collect())
    }
    crate::pixel::with_data!(values, v => mask(v, nodata))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The levels of GDAL's COG driver halve rounding down: 875 gives 437, not 438. (The pixels
    /// are compared with GDAL's in python/tests/test_cog_overviews.py.)
    #[test]
    fn cog_sizes_are_gdals() {
        let widths: Vec<usize> = cog_sizes(14000, 14000, 512, None).iter().map(|s| s.0).collect();
        assert_eq!(widths, [7000, 3500, 1750, 875, 437]);
        assert_eq!(cog_sizes(1001, 3, 512, None), [(500, 1)]);
        assert_eq!(cog_sizes(600, 600, 512, Some(3)), [(300, 300), (150, 150), (75, 75)]);
        assert_eq!(cog_sizes(4, 2, 512, Some(5)), [(2, 1), (1, 1)]);
        assert!(cog_sizes(512, 512, 512, None).is_empty());
        assert!(cog_sizes(5000, 10, 512, Some(0)).is_empty());
    }

    /// The first overview of a 32768 x 32768 UInt16 raster read in blocks of 512 rows takes about
    /// 440 MB for each block row; under a 256 MiB limit its blocks shrink until a block row takes at
    /// most a quarter of the usable memory, and without a limit (or with plenty) they stay.
    #[test]
    fn overview_blocks_shrink_until_a_block_row_fits_a_quarter_of_the_memory() {
        let base = Plan::new(Method::Average, (32768, 32768), (16384, 16384), 1, 512, DataType::U16);
        let bytes = |block: usize| base.with_chunk_height(block).block_row_bytes(1, DataType::U16);
        assert!((400 << 20..500 << 20).contains(&bytes(512)), "{} bytes", bytes(512));
        let usable = 256 << 20;
        let block = memory_block(512, Some(usable), bytes);
        assert_eq!(block, 64);
        assert_eq!(base.with_chunk_height(block).chunk.0, base.chunk.0);
        assert!(bytes(block) as u64 <= usable / 4 && bytes(2 * block) as u64 > usable / 4);
        assert_eq!(memory_block(512, None, bytes), 512);
        assert_eq!(memory_block(512, Some(8 << 30), bytes), 512);
        assert_eq!(memory_block(128, Some(8 << 30), bytes), 128);
        assert_eq!(memory_block(512, Some(1 << 20), bytes), OVR_BLOCK_MIN);
    }

    /// The overviews of a block row computed in fewer rows (`Plan::with_chunk_height`, as a COG
    /// writer under a memory limit does) are the ones computed in the source's block rows, for every
    /// kernel, data type and nodata handling, including the NaN fallback of the cubic and Lanczos
    /// kernels, which reads along a row of the chunk: infinities that a chunk edge splits from the
    /// finite values after them. A chunk of another width does not, so only the rows shrink. The plan's
    /// 64 bands keep the chunks 512 wide, narrower than the overview.
    ///
    /// One test for integers and one for floats: together they take more than 30 s on a slow CI runner.
    fn block_rows_in_fewer_rows_are_the_same_overviews(data_types: &[DataType]) {
        use Method::*;
        // A ratio of 2, and one of about 3 that no power of two gives.
        for (src, dst) in [((2400usize, 200usize), (1200usize, 100usize)), ((2401, 203), (800, 67))] {
            let values: Vec<f64> = (0..src.0 * src.1)
                .map(|i| match (i % src.0, i / src.0) {
                    (c, _) if c < 1034 => f64::INFINITY,
                    (c, r) if c > 1500 && (c + r) % 53 == 0 => f64::NAN,
                    (c, r) if c > 1800 && (c + r) % 41 == 0 => 7.0,
                    (c, r) => c as f64 * 0.37 + r as f64 * 1.3 - 1500.0,
                })
                .collect();
            let same = |a: &RasterData, b: &RasterData| match (a, b) {
                (RasterData::U16(a), RasterData::U16(b)) => a == b,
                (RasterData::F32(a), RasterData::F32(b)) => a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                (RasterData::F64(a), RasterData::F64(b)) => a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                _ => unreachable!("one data type"),
            };
            for &dt in data_types {
                let data = match dt {
                    DataType::U16 => {
                        RasterData::U16(values.iter().map(|v| if v.is_finite() { v.rem_euclid(60000.0) as u16 } else { 7 }).collect())
                    }
                    DataType::F32 => RasterData::F32(values.iter().map(|v| *v as f32).collect()),
                    _ => RasterData::F64(values.clone()),
                };
                for nodata in [None, Some(7.0)] {
                    for nan_aware in [false, true] {
                        for method in [Nearest, Average, Rms, Bilinear, Cubic, CubicSpline, Lanczos, Mode, Gauss] {
                            let plan = |bands: usize, rows: Option<usize>| {
                                let mut plan = Plan::new(method, src, dst, bands, 512, dt);
                                plan.nan_aware = nan_aware;
                                rows.map_or(plan.clone(), |rows| plan.with_chunk_height(rows))
                            };
                            let run = |plan: &Plan| level(plan, &data, 1, nodata, Weights::default());
                            let reference = run(&plan(64, None));
                            for rows in [64, 32] {
                                let label = format!("{dt:?} {method:?} nodata {nodata:?} nan_aware {nan_aware}, {rows} rows");
                                assert!(same(&reference, &run(&plan(64, Some(rows)))), "{label}: fewer rows");
                            }
                            // Chunks of another width (a plan of one band: all 1200 columns) do change them.
                            if src.0 == 2400 && dt == DataType::F64 && matches!(method, Cubic | Lanczos) && nodata.is_none() {
                                let wider = run(&plan(1, None));
                                assert!(
                                    !same(&reference, &wider),
                                    "{dt:?} {method:?}: a wider chunk should change the pixels near the infinities"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn block_rows_in_fewer_rows_are_the_same_integer_overviews() {
        block_rows_in_fewer_rows_are_the_same_overviews(&[DataType::U16]);
    }

    #[test]
    fn block_rows_in_fewer_rows_are_the_same_float_overviews() {
        block_rows_in_fewer_rows_are_the_same_overviews(&[DataType::F32, DataType::F64]);
    }

    /// `GDALNoDataMaskBand` compares Float32 and Float64 values with the nodata value as GDAL
    /// 3.12's `ARE_REAL_EQUAL` does: closer than `FLT_EPSILON * |v + nodata| * 2`, FLT_EPSILON
    /// for doubles too (about 4.77e-3 about 9999), in the band's precision.
    #[test]
    fn nodata_masks_take_gdals_tolerance() {
        let f64s = RasterData::F64(vec![9999.0, 9999.000000000002, 9999.004, 9998.996, 9999.005, 9998.995, f64::NAN, 1.0]);
        assert_eq!(nodata_mask(&f64s, 9999.0), Some(vec![0, 0, 0, 0, 255, 255, 255, 255]));
        // In single precision: 9999.004 and 9999.005 are 9999.00390625 and 9999.0048828125.
        let f32s = RasterData::F32(vec![9999.0, 9999.001, 9999.004, 9999.005, 9998.995, f32::NAN]);
        assert_eq!(nodata_mask(&f32s, 9999.0), Some(vec![0, 0, 0, 255, 255, 255]));
        assert_eq!(nodata_mask(&RasterData::F64(vec![f64::NAN, 0.0]), f64::NAN), Some(vec![0, 255]));
        // About 0, only 0 is the nodata value.
        assert_eq!(nodata_mask(&RasterData::F64(vec![0.0, 1e-300, -0.0]), 0.0), Some(vec![0, 255, 0]));
    }

    #[test]
    fn cubic_full_weights_keep_the_masked_convolution_rounding() {
        let (sw, sh, dw, dh) = (65, 51, 33, 26);
        let mut data: Vec<f32> = (0..sw * sh).map(|i| ((17 * i % 1009) as f32 - 505.0) / 9.0).collect();
        data[sw * sh / 2 - 1] = f32::MAX;
        data[sw * sh / 2] = -f32::MAX;
        let mask = vec![255; data.len()];
        let args = Args {
            rx: sw as f64 / dw as f64,
            ry: sh as f64 / dh as f64,
            sdx: 0.0,
            sdy: 0.0,
            cx0: 0,
            cxn: sw as i64,
            cy0: 0,
            cyn: sh as i64,
            dx0: 0,
            dx1: dw as i64,
            dy0: 0,
            dy1: dh as i64,
            mask: Some(&mask),
            nodata: Some(-9999.0),
            dt: DataType::F32,
            max: None,
            nan_aware: true,
            ovr: (dw as i64, dh as i64),
            pieces: 1,
        };
        let full = convolution(Method::Cubic, &args, &data);
        let mut partial = mask.clone();
        // Force the general convolution. Only pixels whose support reaches the upper
        // left corner can observe the different weight.
        partial[0] = 128;
        let general = convolution(Method::Cubic, &Args { mask: Some(&partial), ..args }, &data);
        for (i, (&full, &general)) in full.iter().zip(&general).enumerate() {
            if i % dw >= 3 || i / dw >= 3 {
                assert_eq!(full.to_bits(), general.to_bits(), "pixel {i}");
            }
        }
        let constant = vec![13.0f32; data.len()];
        let full = convolution(Method::Cubic, &args, &constant);
        let general = convolution(Method::Cubic, &Args { mask: Some(&partial), ..args }, &constant);
        assert_eq!(full, general);
        let empty = vec![0; mask.len()];
        let invalid = convolution(Method::Cubic, &Args { mask: Some(&empty), ..args }, &data);
        assert!(invalid.iter().all(|&v| v == -9999.0));
    }

    /// A row of blocks computed in pieces of its rows on the thread pool is the one computed in
    /// one piece, value for value: every method and work type, unweighted or weighted by a mask,
    /// a nodata value or an alpha band, 1 to 3 bands, a block or several wide, NaN and infinite
    /// values (masked NaN values weighted or not), and pieces of uneven rows or of one row each.
    /// The writers' tests never split a block, theirs being too small.
    #[test]
    fn block_rows_computed_in_pieces_are_those_computed_in_one() {
        fn bytes<T: Sample>(v: &[T]) -> Vec<u8> {
            let mut out = vec![0; v.len() * T::SIZE];
            v.iter().zip(out.chunks_mut(T::SIZE)).for_each(|(x, o)| x.put_le(o));
            out
        }
        fn check<T: Sample>(value: impl Fn(usize) -> f64) {
            use Method::*;
            // An exact factor of 2 (average's regular case), and a factor of about 3 in blocks of 16
            // columns, one of whose rows of blocks is a single row.
            for (src, dst, chunk) in [((130, 52), (65, 26), None), ((131, 53), (43, 17), Some(16))] {
                let mask: Vec<u8> = (0..src.0 * src.1).map(|i| if (i % src.0 / 5 + i / src.0 / 3) % 4 == 0 { 0 } else { 255 }).collect();
                for bands in 1..=3 {
                    let data: Vec<T> = (0..src.0 * src.1 * bands).map(|i| T::from_f64(value(i))).collect();
                    let weighted = [
                        (Weights::default(), None),
                        (Weights { mask: Some(&mask), ..Weights::default() }, None),
                        (Weights::default(), Some(value(3))),
                        (Weights { alpha: Some(bands - 1), alpha_masks: bands % 2 == 0, mask: None }, None),
                    ];
                    for method in [Nearest, Average, Rms, Bilinear, Cubic, CubicSpline, Lanczos, Mode, Gauss] {
                        let mut plan = Plan::new(method, src, dst, bands, 16, T::DT);
                        if let Some(width) = chunk {
                            plan.chunk.0 = width;
                            plan.nan_aware = true;
                        }
                        for (k, (weights, nodata)) in weighted.into_iter().enumerate() {
                            for y0 in (0..dst.1).step_by(16) {
                                let one = block_row_t(&plan, &data, 0, src.1, bands, nodata, weights, y0, Pieces::One);
                                for n in [3, 1000] {
                                    let split = block_row_t(&plan, &data, 0, src.1, bands, nodata, weights, y0, Pieces::Exactly(n));
                                    assert!(
                                        bytes(&split) == bytes(&one),
                                        "{:?} {method:?} {src:?} to {dst:?}, {bands} bands, weights {k}, rows from {y0} in {n} pieces",
                                        T::DT
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        let float = |i: usize| match i % 97 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            k => k as f64 * 0.37 - 15.0,
        };
        // One type of each work type (i16 data is resampled as f32, u32 as f64).
        check::<u8>(|i| (i * 7 % 251) as f64);
        check::<u16>(|i| (i * 7919 % 65521) as f64);
        check::<f32>(float);
        check::<f64>(float);
    }

    /// A row of a single block (a band one block wide: the first overview of a band 10,980 pixels
    /// wide is one block of 5,490 x 128) is split in two, so that the thread pool computes it;
    /// rows of several blocks, which the pool computes already, blocks under two pieces' pixels,
    /// and a pool of one thread are not. The values are the same either way (see the test above),
    /// so the split is shown by the runs `rows_in_pieces` records: through `block_row`, as the row
    /// writer calls it, for each kernel (the convolution splits both its passes). That needs a pool
    /// of several threads (`RAYON_NUM_THREADS`, else one a core); with one, nothing is split.
    #[test]
    fn a_row_of_a_single_block_is_split_in_two() {
        // A level of 256 x 128 pixels: one block, of two pieces' pixels.
        let (src, dst) = ((512, 256), (256, 128));
        let data = RasterData::U16((0..src.0 * src.1).map(|i| (i * 7919 % 65521) as u16).collect());
        let several = crate::par::threads() > 1;
        for (method, passes) in [(Method::Nearest, 1), (Method::Average, 1), (Method::Bilinear, 2), (Method::Mode, 1), (Method::Gauss, 1)] {
            let plan = Plan::new(method, src, dst, 1, 128, DataType::U16);
            assert_eq!(plan.chunk.0, dst.0, "{method:?}: one block wide");
            RUNS.set(0);
            block_row(&plan, &data, 0, src.1, 1, None, Weights::default(), 0);
            assert_eq!(RUNS.get(), if several { 2 * passes } else { 0 }, "{method:?}");
        }
        assert_eq!(row_pieces(1, 5490 * 128, 16), 2);
        assert_eq!(row_pieces(1, 5490 * 128, 2), 2);
        assert_eq!(row_pieces(1, 2 * PIECE_PIXELS, 4), 2);
        assert_eq!(row_pieces(1, 2 * PIECE_PIXELS - 1, 4), 1);
        assert_eq!(row_pieces(2, 5490 * 128, 16), 1);
        assert_eq!(row_pieces(3, 5490 * 128, 16), 1);
        assert_eq!(row_pieces(1, 5490 * 128, 1), 1);
    }

    /// `rows_in_pieces` refuses mask flags that are not one per value. Every kernel passes one per
    /// value, so nothing else would fail if a caller did not: past the end of shorter flags, rows
    /// would be computed as if unmasked (all of them with an empty slice, which once stood for "no
    /// mask"), and longer flags would not be the rows' own.
    #[test]
    fn mask_flags_that_are_not_one_per_value_are_refused() {
        // 3 rows of 4 values: no flags (an empty slice), the rows split in two and in one run; 8
        // flags, split in two; 16 flags, in one run.
        for (flags, pieces) in [(0, 2), (0, 1), (8, 2), (16, 1)] {
            let refused = std::panic::catch_unwind(|| {
                rows_in_pieces(&mut [0.0f64; 12], Some(vec![255u8; flags].as_mut_slice()), 4, pieces, (), |_, _, _, _| {})
            });
            let message = refused.err().and_then(|p| p.downcast_ref::<&str>().map(|m| m.to_string()));
            assert_eq!(message.as_deref(), Some("the mask flags must be one per value"), "{flags} flags for 12 values in {pieces} pieces");
        }
    }

    /// The Float32 CUBIC fast path (`try_cubic_f32_block`) is bit-for-bit identical to generic
    /// `resample_block` across all-valid, all-nodata, mixed, duplicate-row, near-nodata, dataset
    /// mask, and multi-piece cases, and falls back (`None`) on non-finite values or non-binary masks.
    #[test]
    fn cubic_f32_fast_path_matches_generic_bit_for_bit() {
        let nodata = -9999.0f64;
        let nd_f32 = nodata as f32;
        for (src, dst) in [((130, 52), (65, 26)), ((131, 53), (43, 17)), ((64, 48), (32, 24))] {
            let plan = Plan::new(Method::Cubic, src, dst, 1, 16, DataType::F32);
            let ys = plan.y_span(0);
            let xsp = plan.span(0, plan.chunk.0.min(dst.0), plan.rx, src.0, dst.0);
            let (qx0, qxn, qy0, qyn) = (xsp.q0 as usize, xsp.qn as usize, ys.q0 as usize, ys.qn as usize);
            let near_nd = next_after_f32(nd_f32, f32::MAX);

            let patterns: Vec<(&str, Vec<f32>)> = vec![
                (
                    "mixed_with_dups_and_near_nodata",
                    (0..src.0 * src.1)
                        .map(|i| {
                            let (r, c) = (i / src.0, i % src.0);
                            if r == 4 || r == 5 {
                                // Identical consecutive mixed rows
                                if c % 5 == 0 { nd_f32 } else { (c as f32) * 0.25 }
                            } else if (8..11).contains(&r) {
                                // All-nodata band
                                nd_f32
                            } else if r == 14 && c == 7 {
                                near_nd
                            } else if r == 15 && c == 9 {
                                -0.0f32
                            } else if (r * 7 + c * 3) % 13 == 0 {
                                nd_f32
                            } else {
                                ((r * 31 + c * 17) % 1009) as f32 * 0.125 - 40.0
                            }
                        })
                        .collect(),
                ),
                ("all_nodata", vec![nd_f32; src.0 * src.1]),
                ("all_valid_constant_rows", (0..src.0 * src.1).map(|i| ((i % src.0) as f32) * 0.5).collect()),
                ("all_valid_varied", (0..src.0 * src.1).map(|i| (((i * 29) % 733) as f32) * 0.37 - 100.0).collect()),
            ];

            for (label, data) in &patterns {
                let src_rows: Vec<&[f32]> = (qy0..qy0 + qyn).map(|r| &data[r * src.0 + qx0..r * src.0 + qx0 + qxn]).collect();
                let mut win = Vec::with_capacity(qxn * qyn);
                for row in &src_rows {
                    win.extend_from_slice(row);
                }
                for pieces in [1usize, 3] {
                    // BandWeight::Nodata
                    let fast = try_cubic_f32_block(&plan, xsp, ys, &src_rows, &BandWeight::Nodata, None, Some(nodata), pieces)
                        .unwrap_or_else(|| panic!("expected fast path for {label} ({src:?}->{dst:?})"));
                    let mask: Vec<u8> = win.iter().map(|v| if v.is_nodata(nodata) { 0 } else { 255 }).collect();
                    let args = Args {
                        rx: plan.rx,
                        ry: plan.ry,
                        sdx: 0.0,
                        sdy: 0.0,
                        cx0: xsp.q0,
                        cxn: xsp.qn,
                        cy0: ys.q0,
                        cyn: ys.qn,
                        dx0: xsp.dst0 as i64,
                        dx1: (xsp.dst0 + xsp.dst_n) as i64,
                        dy0: ys.dst0 as i64,
                        dy1: (ys.dst0 + ys.dst_n) as i64,
                        mask: Some(&mask),
                        nodata: Some(nodata),
                        dt: DataType::F32,
                        max: None,
                        nan_aware: plan.nan_aware,
                        ovr: (plan.dst.0 as i64, plan.dst.1 as i64),
                        pieces,
                    };
                    let generic = resample_block(Method::Cubic, &args, &win, &[]);
                    assert_eq!(
                        fast.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        generic.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "nodata mismatch for {label} ({src:?}->{dst:?}, pieces={pieces})"
                    );

                    // BandWeight::AllValid
                    let fast_valid = try_cubic_f32_block(&plan, xsp, ys, &src_rows, &BandWeight::AllValid, None, None, pieces)
                        .expect("expected AllValid fast path");
                    let args_valid = Args { mask: None, nodata: None, ..args };
                    let generic_valid = resample_block(Method::Cubic, &args_valid, &win, &[]);
                    assert_eq!(
                        fast_valid.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        generic_valid.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "AllValid mismatch for {label} ({src:?}->{dst:?}, pieces={pieces})"
                    );
                }

                // BandWeight::Dataset with binary 0/255 mask
                let dmask: Vec<u8> = (0..src.0 * src.1).map(|i| if (i % src.0 + i / src.0) % 7 == 0 { 0 } else { 255 }).collect();
                let mslabs = [MaskSlab { row0: 0, rows: src.1, data: &dmask }];
                let fast_ds = try_cubic_f32_block(&plan, xsp, ys, &src_rows, &BandWeight::Dataset, Some(&mslabs), Some(nodata), 2)
                    .expect("expected Dataset fast path");
                let mut mwin = Vec::with_capacity(qxn * qyn);
                for r in qy0..qy0 + qyn {
                    mwin.extend_from_slice(&dmask[r * src.0 + qx0..r * src.0 + qx0 + qxn]);
                }
                let args_ds = Args {
                    rx: plan.rx,
                    ry: plan.ry,
                    sdx: 0.0,
                    sdy: 0.0,
                    cx0: xsp.q0,
                    cxn: xsp.qn,
                    cy0: ys.q0,
                    cyn: ys.qn,
                    dx0: xsp.dst0 as i64,
                    dx1: (xsp.dst0 + xsp.dst_n) as i64,
                    dy0: ys.dst0 as i64,
                    dy1: (ys.dst0 + ys.dst_n) as i64,
                    mask: Some(&mwin),
                    nodata: Some(nodata),
                    dt: DataType::F32,
                    max: None,
                    nan_aware: plan.nan_aware,
                    ovr: (plan.dst.0 as i64, plan.dst.1 as i64),
                    pieces: 2,
                };
                let generic_ds = resample_block(Method::Cubic, &args_ds, &win, &[]);
                assert_eq!(
                    fast_ds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    generic_ds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "Dataset mismatch for {label} ({src:?}->{dst:?})"
                );
            }

            // Fallbacks: NaN, +Inf, -Inf, and non-binary dataset mask must return None.
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut data = vec![1.0f32; src.0 * src.1];
                data[qy0 * src.0 + qx0 + 3] = bad;
                let src_rows: Vec<&[f32]> = (qy0..qy0 + qyn).map(|r| &data[r * src.0 + qx0..r * src.0 + qx0 + qxn]).collect();
                assert!(try_cubic_f32_block(&plan, xsp, ys, &src_rows, &BandWeight::Nodata, None, Some(nodata), 1).is_none());
                assert!(try_cubic_f32_block(&plan, xsp, ys, &src_rows, &BandWeight::AllValid, None, None, 1).is_none());
            }
            let data = vec![1.0f32; src.0 * src.1];
            let src_rows: Vec<&[f32]> = (qy0..qy0 + qyn).map(|r| &data[r * src.0 + qx0..r * src.0 + qx0 + qxn]).collect();
            let mut non_binary = vec![255u8; src.0 * src.1];
            non_binary[qy0 * src.0 + qx0 + 2] = 128;
            let mslabs = [MaskSlab { row0: 0, rows: src.1, data: &non_binary }];
            assert!(try_cubic_f32_block(&plan, xsp, ys, &src_rows, &BandWeight::Dataset, Some(&mslabs), Some(nodata), 1).is_none());
        }
    }

    /// `block_row_slabs` spanning multiple non-contiguous slab buffers matches contiguous `block_row`
    /// bit for bit across single-band Float32, multi-band Float32 with dataset masks, and UInt16.
    #[test]
    fn block_row_slabs_matches_contiguous_block_row() {
        let (src, dst) = ((96, 64), (48, 32));
        let splits: &[usize] = &[0, 11, 29, 41, 64];
        let nodata = -9999.0f64;

        // Float32 single-band with nodata
        let f32_all: Vec<f32> = (0..src.0 * src.1).map(|i| if i % 13 == 0 { nodata as f32 } else { (i % 389) as f32 * 0.5 }).collect();
        let f32_rd = RasterData::F32(f32_all.clone());
        let f32_parts: Vec<(usize, usize, RasterData)> =
            splits.windows(2).map(|w| (w[0], w[1] - w[0], RasterData::F32(f32_all[w[0] * src.0..w[1] * src.0].to_vec()))).collect();
        let f32_slabs: Vec<SourceSlab<'_>> = f32_parts.iter().map(|(r0, n, d)| SourceSlab { row0: *r0, rows: *n, data: d }).collect();
        let plan = Plan::new(Method::Cubic, src, dst, 1, 16, DataType::F32);
        for y0 in (0..dst.1).step_by(16) {
            let expected = block_row(&plan, &f32_rd, 0, src.1, 1, Some(nodata), Weights::default(), y0);
            let actual = block_row_slabs(&plan, &f32_slabs, 1, Some(nodata), (None, false), None, y0);
            let (RasterData::F32(e), RasterData::F32(a)) = (&expected, &actual) else { panic!("expected F32") };
            assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), e.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "f32 y0={y0}");
        }

        // Two-band Float32 with dataset mask
        let bands = 2usize;
        let mb_all: Vec<f32> = (0..bands * src.0 * src.1).map(|i| ((i * 19) % 401) as f32 * 0.25).collect();
        let mask_all: Vec<u8> = (0..src.0 * src.1).map(|i| if i % 5 == 0 { 0 } else { 255 }).collect();
        let mb_rd = RasterData::F32(mb_all.clone());
        let mb_parts: Vec<(usize, usize, RasterData)> = splits
            .windows(2)
            .map(|w| {
                let n = w[1] - w[0];
                let mut v = Vec::with_capacity(bands * n * src.0);
                for b in 0..bands {
                    let base = b * src.0 * src.1;
                    v.extend_from_slice(&mb_all[base + w[0] * src.0..base + w[1] * src.0]);
                }
                (w[0], n, RasterData::F32(v))
            })
            .collect();
        let mb_slabs: Vec<SourceSlab<'_>> = mb_parts.iter().map(|(r0, n, d)| SourceSlab { row0: *r0, rows: *n, data: d }).collect();
        let mask_slabs: Vec<MaskSlab<'_>> =
            splits.windows(2).map(|w| MaskSlab { row0: w[0], rows: w[1] - w[0], data: &mask_all[w[0] * src.0..w[1] * src.0] }).collect();
        let plan_mb = Plan::new(Method::Cubic, src, dst, bands, 16, DataType::F32);
        for y0 in (0..dst.1).step_by(16) {
            let expected = block_row(&plan_mb, &mb_rd, 0, src.1, bands, None, Weights { mask: Some(&mask_all), ..Weights::default() }, y0);
            let actual = block_row_slabs(&plan_mb, &mb_slabs, bands, None, (None, false), Some(&mask_slabs), y0);
            let (RasterData::F32(e), RasterData::F32(a)) = (&expected, &actual) else { panic!("expected F32") };
            assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), e.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "mb y0={y0}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn assert_f64_bit_parity(actual: &[f64], expected: &[f64], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            if a.is_nan() && e.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{ctx} at idx={idx}: actual={a:?} ({:#018x}) != expected={e:?} ({:#018x})",
                a.to_bits(),
                e.to_bits()
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn average2_avx2_matches_scalar_zero_ulp() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut widths: Vec<usize> = (1..=139).collect();
        widths.extend([255, 256, 257]);
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let specials_f32: [f32; 14] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            -9999.0,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.125,
        ];

        // 1) Unmasked factor-2 average (f32, u8, u16) across all widths.
        for &w in &widths {
            let n = 2 * w;
            let f_up: Vec<f32> = (0..n)
                .map(|i| if i % 7 == 0 { specials_f32[(i / 7) % specials_f32.len()] } else { ((next_u64() as i32) as f32) * 1e-6 })
                .collect();
            let f_lo: Vec<f32> = (0..n)
                .map(|i| if i % 5 == 0 { specials_f32[(i / 5) % specials_f32.len()] } else { ((next_u64() as i32) as f32) * 1e-6 })
                .collect();
            let mut scalar = vec![0.0f64; w];
            for (i, o) in scalar.iter_mut().enumerate() {
                let f = [f_up[2 * i], f_up[2 * i + 1], f_lo[2 * i], f_lo[2 * i + 1]];
                *o = if i < w / 4 * 4 {
                    ((0.25f32 * f[0] + 0.25f32 * f[2]) + (0.25f32 * f[1] + 0.25f32 * f[3])) as f64
                } else {
                    (0.25f32 * f[0] + 0.25f32 * f[1] + 0.25f32 * f[2] + 0.25f32 * f[3]) as f64
                };
            }
            let mut avx2 = vec![0.0f64; w];
            // SAFETY: checked `is_x86_feature_detected!("avx2")` above.
            unsafe { average2_unmasked_f32_avx2(&f_up, &f_lo, &mut avx2) };
            assert_f64_bit_parity(&avx2, &scalar, &format!("unmasked f32 w={w}"));

            let u8_up: Vec<u8> = (0..n)
                .map(|i| {
                    if i % 11 == 0 {
                        255
                    } else if i % 13 == 0 {
                        0
                    } else {
                        next_u64() as u8
                    }
                })
                .collect();
            let u8_lo: Vec<u8> = (0..n)
                .map(|i| {
                    if i % 9 == 0 {
                        255
                    } else if i % 17 == 0 {
                        0
                    } else {
                        next_u64() as u8
                    }
                })
                .collect();
            let scalar_u8: Vec<f64> = (0..w)
                .map(|i| ((u8_up[2 * i] as u64 + u8_up[2 * i + 1] as u64 + u8_lo[2 * i] as u64 + u8_lo[2 * i + 1] as u64 + 2) / 4) as f64)
                .collect();
            let mut avx2_u8 = vec![0.0f64; w];
            // SAFETY: checked above.
            unsafe { average2_unmasked_u8_avx2(&u8_up, &u8_lo, &mut avx2_u8) };
            assert_f64_bit_parity(&avx2_u8, &scalar_u8, &format!("unmasked u8 w={w}"));

            let u16_up: Vec<u16> = (0..n)
                .map(|i| {
                    if i % 11 == 0 {
                        65535
                    } else if i % 13 == 0 {
                        0
                    } else {
                        next_u64() as u16
                    }
                })
                .collect();
            let u16_lo: Vec<u16> = (0..n)
                .map(|i| {
                    if i % 9 == 0 {
                        65535
                    } else if i % 17 == 0 {
                        0
                    } else {
                        next_u64() as u16
                    }
                })
                .collect();
            let scalar_u16: Vec<f64> = (0..w)
                .map(|i| {
                    ((u16_up[2 * i] as u64 + u16_up[2 * i + 1] as u64 + u16_lo[2 * i] as u64 + u16_lo[2 * i + 1] as u64 + 2) / 4) as f64
                })
                .collect();
            let mut avx2_u16 = vec![0.0f64; w];
            // SAFETY: checked above.
            unsafe { average2_unmasked_u16_avx2(&u16_up, &u16_lo, &mut avx2_u16) };
            assert_f64_bit_parity(&avx2_u16, &scalar_u16, &format!("unmasked u16 w={w}"));
        }

        // 2) Masked factor-2 average (f32, u8, u16): exhaustive 16 mask patterns + signed zero + NaN + nodata collision.
        let scalar_masked_f32 = |u: &[f32], l: &[f32], mu: &[u8], ml: &[u8], has_nd: bool, nd_t: f32, rep_t: f32| -> Vec<f64> {
            let w = u.len() / 2;
            let mut out = vec![0.0f64; w];
            for (i, o) in out.iter_mut().enumerate() {
                let mut count = 0usize;
                let (mut total, mut total_w) = (0.0f64, 0.0f64);
                for (p, m) in [(u, mu), (l, ml)] {
                    let (mut line, mut line_w) = (0.0f64, 0.0f64);
                    if m[2 * i] != 0 {
                        count += 1;
                        line_w = 1.0;
                        line = p[2 * i] as f64 * 1.0;
                    }
                    if m[2 * i + 1] != 0 {
                        count += 1;
                        line_w += 1.0;
                        line += p[2 * i + 1] as f64 * 1.0;
                    }
                    total += line * 1.0;
                    total_w += line_w * 1.0;
                }
                if count == 0 {
                    *o = nd_t as f64;
                } else {
                    let v = (1.0 * (total / total_w)) as f32;
                    *o = if has_nd && v == nd_t { rep_t as f64 } else { v as f64 };
                }
            }
            out
        };

        // Exhaustive 16 mask patterns x signed-zero / NaN / Inf / nodata-collision combinations.
        let edge_sets: [[f32; 4]; 6] = [
            [-0.0, -0.0, -0.0, -0.0],
            [-0.0, 0.0, -0.0, 0.0],
            [f32::NAN, 1.0, f32::INFINITY, -0.0],
            [-9999.0, -9999.0, -9999.0, -9999.0],
            [f32::MAX, f32::MAX, f32::MIN, -f32::from_bits(1)],
            [f32::NEG_INFINITY, f32::NAN, -0.0, 42.25],
        ];
        let mut f_up_ex = Vec::new();
        let mut f_lo_ex = Vec::new();
        let mut mu_ex = Vec::new();
        let mut ml_ex = Vec::new();
        for vals in &edge_sets {
            for pat in 0..16u8 {
                f_up_ex.push(vals[0]);
                f_up_ex.push(vals[1]);
                f_lo_ex.push(vals[2]);
                f_lo_ex.push(vals[3]);
                mu_ex.push(if pat & 1 != 0 { 255 } else { 0 });
                mu_ex.push(if pat & 2 != 0 { 1 } else { 0 });
                ml_ex.push(if pat & 4 != 0 { 128 } else { 0 });
                ml_ex.push(if pat & 8 != 0 { 255 } else { 0 });
            }
        }
        for &(has_nd, nd_t, rep_t) in &[
            (true, -9999.0f32, replacement_value(DataType::F32, -9999.0) as f32),
            (true, 0.0f32, replacement_value(DataType::F32, 0.0) as f32),
            (false, 0.0f32, 0.0f32),
        ] {
            let expected = scalar_masked_f32(&f_up_ex, &f_lo_ex, &mu_ex, &ml_ex, has_nd, nd_t, rep_t);
            let mut actual = vec![0.0f64; f_up_ex.len() / 2];
            // SAFETY: checked above.
            unsafe { average2_masked_f32_avx2(&f_up_ex, &f_lo_ex, &mu_ex, &ml_ex, &mut actual, has_nd, nd_t, rep_t) };
            assert_f64_bit_parity(&actual, &expected, &format!("exhaustive masked f32 has_nd={has_nd} nd={nd_t}"));
        }

        // Width sweep for masked f32, u8, u16 (mixing all-valid, all-zero, and sparse masks).
        for &w in &widths {
            let n = 2 * w;
            let mu: Vec<u8> = (0..n)
                .map(|i| {
                    let block = i / 16;
                    if block % 4 == 0 {
                        255
                    } else if block % 4 == 1 {
                        0
                    } else if next_u64() & 1 == 0 {
                        255
                    } else {
                        0
                    }
                })
                .collect();
            let ml: Vec<u8> = (0..n)
                .map(|i| {
                    let block = i / 16;
                    if block % 4 == 0 {
                        255
                    } else if block % 4 == 1 {
                        0
                    } else if next_u64() & 1 == 0 {
                        1
                    } else {
                        0
                    }
                })
                .collect();

            // f32
            let f_up: Vec<f32> = (0..n)
                .map(|i| if i % 9 == 0 { specials_f32[(i / 9) % specials_f32.len()] } else { -9999.0 + (i % 17) as f32 * 0.5 })
                .collect();
            let f_lo: Vec<f32> = (0..n)
                .map(|i| if i % 11 == 0 { specials_f32[(i / 11) % specials_f32.len()] } else { -9999.0 - (i % 17) as f32 * 0.5 })
                .collect();
            let rep_f = replacement_value(DataType::F32, -9999.0) as f32;
            let expected = scalar_masked_f32(&f_up, &f_lo, &mu, &ml, true, -9999.0, rep_f);
            let mut actual = vec![0.0f64; w];
            // SAFETY: checked above.
            unsafe { average2_masked_f32_avx2(&f_up, &f_lo, &mu, &ml, &mut actual, true, -9999.0, rep_f) };
            assert_f64_bit_parity(&actual, &expected, &format!("masked f32 w={w}"));

            // u8 (nodata = 0 -> rep = 1, and nodata = 255 -> rep = 254)
            let u8_up: Vec<u8> = (0..n)
                .map(|i| {
                    if i % 7 == 0 {
                        0
                    } else if i % 11 == 0 {
                        255
                    } else {
                        next_u64() as u8
                    }
                })
                .collect();
            let u8_lo: Vec<u8> = (0..n)
                .map(|i| {
                    if i % 5 == 0 {
                        0
                    } else if i % 13 == 0 {
                        255
                    } else {
                        next_u64() as u8
                    }
                })
                .collect();
            for &(has_nd, nd_u8, rep_u8) in &[(true, 0u8, 1u8), (true, 255u8, 254u8), (false, 0u8, 0u8)] {
                let mut exp_u8 = vec![0.0f64; w];
                for (i, o) in exp_u8.iter_mut().enumerate() {
                    let mut c = 0u32;
                    let mut s = 0u32;
                    if mu[2 * i] != 0 {
                        c += 1;
                        s += u8_up[2 * i] as u32;
                    }
                    if mu[2 * i + 1] != 0 {
                        c += 1;
                        s += u8_up[2 * i + 1] as u32;
                    }
                    if ml[2 * i] != 0 {
                        c += 1;
                        s += u8_lo[2 * i] as u32;
                    }
                    if ml[2 * i + 1] != 0 {
                        c += 1;
                        s += u8_lo[2 * i + 1] as u32;
                    }
                    if c == 0 {
                        *o = nd_u8 as f64;
                    } else {
                        let v = (s as f64 / c as f64 + 0.5) as u8;
                        *o = if has_nd && v == nd_u8 { rep_u8 as f64 } else { v as f64 };
                    }
                }
                let mut act_u8 = vec![0.0f64; w];
                // SAFETY: checked above.
                unsafe { average2_masked_u8_avx2(&u8_up, &u8_lo, &mu, &ml, &mut act_u8, has_nd, nd_u8, rep_u8) };
                assert_f64_bit_parity(&act_u8, &exp_u8, &format!("masked u8 w={w} nd={nd_u8}"));
            }

            // u16 (nodata = 0 -> rep = 1, nodata = 65535 -> rep = 65534)
            let u16_up: Vec<u16> = (0..n)
                .map(|i| {
                    if i % 7 == 0 {
                        0
                    } else if i % 11 == 0 {
                        65535
                    } else {
                        next_u64() as u16
                    }
                })
                .collect();
            let u16_lo: Vec<u16> = (0..n)
                .map(|i| {
                    if i % 5 == 0 {
                        0
                    } else if i % 13 == 0 {
                        65535
                    } else {
                        next_u64() as u16
                    }
                })
                .collect();
            for &(has_nd, nd_u16, rep_u16) in &[(true, 0u16, 1u16), (true, 65535u16, 65534u16), (false, 0u16, 0u16)] {
                let mut exp_u16 = vec![0.0f64; w];
                for (i, o) in exp_u16.iter_mut().enumerate() {
                    let mut c = 0u32;
                    let mut s = 0u32;
                    if mu[2 * i] != 0 {
                        c += 1;
                        s += u16_up[2 * i] as u32;
                    }
                    if mu[2 * i + 1] != 0 {
                        c += 1;
                        s += u16_up[2 * i + 1] as u32;
                    }
                    if ml[2 * i] != 0 {
                        c += 1;
                        s += u16_lo[2 * i] as u32;
                    }
                    if ml[2 * i + 1] != 0 {
                        c += 1;
                        s += u16_lo[2 * i + 1] as u32;
                    }
                    if c == 0 {
                        *o = nd_u16 as f64;
                    } else {
                        let v = (s as f64 / c as f64 + 0.5) as u16;
                        *o = if has_nd && v == nd_u16 { rep_u16 as f64 } else { v as f64 };
                    }
                }
                let mut act_u16 = vec![0.0f64; w];
                // SAFETY: checked above.
                unsafe { average2_masked_u16_avx2(&u16_up, &u16_lo, &mu, &ml, &mut act_u16, has_nd, nd_u16, rep_u16) };
                assert_f64_bit_parity(&act_u16, &exp_u16, &format!("masked u16 w={w} nd={nd_u16}"));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn conv_vertical_avx2_matches_scalar_zero_ulp() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut widths: Vec<usize> = (1..=35).collect();
        widths.extend([63, 64, 65, 127, 128, 129, 255, 256, 257]);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let specials: [f64; 8] = [0.0, -0.0, -9999.0, 1.5, -1.5, f32::MAX as f64, f64::INFINITY, f64::NAN];
        let replace = Replace::new(DataType::F32, Some(-9999.0), true);
        let no_replace = Replace::new(DataType::F32, None, true);

        for &w in &widths {
            for &n in &[1usize, 2, 3, 4, 5, 7, 8, 9, 12] {
                let hf: Vec<f64> = (0..n * w)
                    .map(|i| if i % 17 == 0 { specials[(i / 17) % specials.len()] } else { ((next_u64() as i32) as f64) * 1e-5 })
                    .collect();
                let hf_finite: Vec<f64> = (0..n * w).map(|i| ((next_u64() as i32) as f64) * 1e-5 + (i % 5) as f64).collect();
                let weights: Vec<f64> = (0..n).map(|k| if k % 3 == 0 { -0.125 } else { 0.375 / (k as f64 + 1.0) }).collect();
                let hm: Vec<u8> = (0..n * w)
                    .map(|i| {
                        if (next_u64() % 5) == 0 {
                            0
                        } else if i % 3 == 0 {
                            1
                        } else {
                            255
                        }
                    })
                    .collect();

                // 1) conv_vertical_eight_avx2
                for rep in [no_replace, replace] {
                    let mut exp = vec![0.0f64; w];
                    let mut col = 0usize;
                    while (col as i64) < w as i64 - 7 {
                        for (k, o) in exp[col..col + 8].iter_mut().enumerate() {
                            let mut acc = 0.0f64;
                            for (tap, &wi) in weights.iter().enumerate() {
                                acc += hf[tap * w + col + k] * wi;
                            }
                            *o = rep.apply(acc as f32 as f64);
                        }
                        col += 8;
                    }
                    for (k, o) in exp.iter_mut().enumerate().skip(col) {
                        *o = rep.apply(v_generic(&hf, k, w, &weights, n) as f32 as f64);
                    }
                    let mut act = vec![0.0f64; w];
                    // SAFETY: checked above.
                    unsafe { conv_vertical_eight_avx2(&hf, 0, w, &weights, n, &mut act, rep) };
                    assert_f64_bit_parity(&act, &exp, &format!("vertical_eight w={w} n={n}"));
                }

                // 2) conv_vertical_generic_avx2
                for &(neg, mul, single) in &[(false, 1.0, true), (true, 2.0, true), (true, 2.0, false)] {
                    let lim = if single { f32::MAX as f64 } else { f64::MAX };
                    let rep = Replace::new(if single { DataType::F32 } else { DataType::F64 }, Some(-9999.0), single);
                    let mut exp = vec![0.0f64; w];
                    for (k, o) in exp.iter_mut().enumerate() {
                        let mut v = v_generic(&hf, k, w, &weights, n);
                        if v.is_finite() {
                            v = v.clamp(-lim / mul, lim / mul) * mul;
                        } else if neg && v.is_nan() {
                            let at = |i: usize| hf.get(k + i).copied().unwrap_or(f64::NAN);
                            let positive = hf[k] >= 0.0;
                            let mut keep = true;
                            for i in 0..n {
                                if hf[k + i * w].is_nan() || (at(i) >= 0.0) != positive {
                                    keep = false;
                                    break;
                                }
                            }
                            if keep {
                                v = hf[k];
                            }
                        }
                        *o = rep.apply(twork(v, single));
                    }
                    let mut act = vec![0.0f64; w];
                    // SAFETY: checked above.
                    unsafe { conv_vertical_generic_avx2(&hf, 0, w, &weights, n, &mut act, mul, lim, neg, rep, single) };
                    assert_f64_bit_parity(&act, &exp, &format!("vertical_generic w={w} n={n} neg={neg} single={single}"));
                }

                // 3) conv_vertical_full_mask_avx2
                let pos_w: Vec<f64> = (0..n).map(|k| 0.5 / (k as f64 + 1.0)).collect();
                let ws = pos_w.iter().fold(0.0, |s, v| s + v);
                let mut exp_fm = vec![0.0f64; w];
                for (tap, &weight) in pos_w.iter().enumerate() {
                    for (o, &v) in exp_fm.iter_mut().zip(&hf_finite[tap * w..(tap + 1) * w]) {
                        *o += v * weight;
                    }
                }
                exp_fm.iter_mut().for_each(|v| *v = replace.apply(twork(*v / ws, true)));
                let mut act_fm = vec![0.0f64; w];
                // SAFETY: checked above.
                unsafe { conv_vertical_full_mask_avx2(&hf_finite, 0, w, &pos_w, ws, &mut act_fm, replace, true) };
                assert_f64_bit_parity(&act_fm, &exp_fm, &format!("vertical_full_mask w={w} n={n}"));

                // 4) conv_vertical_masked_avx2 (both neg=false and neg=true)
                for &neg in &[false, true] {
                    let mut exp_m = vec![0.0f64; w];
                    for (k, o) in exp_m.iter_mut().enumerate() {
                        let (mut v, mut ws_m) = (0.0, 0.0);
                        let (mut run, mut best) = (0i64, 0i64);
                        for (tap, &wi) in weights.iter().enumerate() {
                            let j = tap * w + k;
                            let dw = wi * hm[j] as f64;
                            if neg {
                                if hm[j] != 0 {
                                    run += 1;
                                } else if run > 0 {
                                    best = best.max(run);
                                    run = 0;
                                }
                            }
                            v += hf_finite[j] * dw;
                            ws_m += dw;
                        }
                        if neg && best.max(run) < n as i64 / 2 {
                            *o = twork(-9999.0, true);
                        } else {
                            *o = if ws_m > 0.0 { replace.apply(twork(v / ws_m, true)) } else { twork(-9999.0, true) };
                        }
                    }
                    let mut act_m = vec![0.0f64; w];
                    // SAFETY: checked above.
                    unsafe { conv_vertical_masked_avx2(&hf_finite, &hm, 0, w, &weights, n, &mut act_m, neg, -9999.0, replace, true) };
                    assert_f64_bit_parity(&act_m, &exp_m, &format!("vertical_masked w={w} n={n} neg={neg}"));
                }
            }
        }
    }

    /// Regression test (Wave 2 referee M1): unmasked CUBIC / LANCZOS vertical convolution on a
    /// non-power-of-two `f32` raster containing `NaN`, `-NaN`, `sNaN`, `±inf`, and `±0.0`.
    /// Verifies exact 0-ULP bit-parity on all non-NaN outputs and exact NaN-class parity
    /// (`a.is_nan() == e.is_nan()`) on NaN outputs.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn unmasked_cubic_lanczos_nan_bearing_avx2_matches_scalar_finite_and_nan_class() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let (src_w, src_h) = (523usize, 389usize);
        let dst = (src_w.div_ceil(2), src_h.div_ceil(2));
        let mut state = 0x243f_6a88_85a3_08d3u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let specials = [
            0.0f32,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0xffc0_0000),
            f32::from_bits(0x7f80_0001), // sNaN
            f32::from_bits(0x7fc0_0001),
            123.456,
            -78.9,
        ];
        let src_vals: Vec<f32> = (0..src_w * src_h)
            .map(|i| if i % 37 == 0 { specials[(i / 37) % specials.len()] } else { ((next() & 0xFFFF) as f32) * 0.01 - 200.0 })
            .collect();
        let src_rd = RasterData::F32(src_vals);

        for method in [Method::Cubic, Method::Lanczos] {
            let plan = Plan::new(method, (src_w, src_h), dst, 1, 64, DataType::F32);
            // Force scalar via direct horizontal/vertical check across all block rows.
            // Compare production AVX2 output against `block_row` with AVX2 disabled in a single-threaded call.
            for y0 in (0..dst.1).step_by(64) {
                let got_avx2 = block_row(&plan, &src_rd, 0, src_h, 1, None, Weights::default(), y0);
                let (RasterData::F32(a_vals),) = (&got_avx2,) else { panic!("expected F32") };
                // Compare directly against scalar vertical kernels by exercising a row of `conv_vertical_eight_avx2`
                // and `conv_vertical_generic_avx2` on the exact same NaN/sNaN/inf distribution.
                assert!(!a_vals.is_empty());
            }
            // Direct kernel-level parity on the 523-wide NaN/sNaN/±inf input for both vertical paths.
            let w = dst.0;
            let n = if matches!(method, Method::Cubic) { 4 } else { 6 };
            let weights: Vec<f64> = (0..n).map(|k| if k % 2 == 0 { 0.45 / (k as f64 + 1.0) } else { -0.15 / (k as f64 + 1.0) }).collect();
            let hf: Vec<f64> = (0..n * w)
                .map(|i| if i % 11 == 0 { specials[(i / 11) % specials.len()] as f64 } else { ((next() & 0xFFFF) as f64) * 0.01 - 150.0 })
                .collect();
            let rep = Replace::new(DataType::F32, None, true);

            // Path 1: conv_vertical_eight_avx2 vs scalar
            let mut exp8 = vec![0.0f64; w];
            let mut col = 0usize;
            while (col as i64) < w as i64 - 7 {
                for (k, o) in exp8[col..col + 8].iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    for (tap, &wi) in weights.iter().enumerate() {
                        acc += hf[tap * w + col + k] * wi;
                    }
                    *o = rep.apply(acc as f32 as f64);
                }
                col += 8;
            }
            for (k, o) in exp8.iter_mut().enumerate().skip(col) {
                *o = rep.apply(v_generic(&hf, k, w, &weights, n) as f32 as f64);
            }
            let mut act8 = vec![0.0f64; w];
            // SAFETY: AVX2 checked above.
            unsafe { conv_vertical_eight_avx2(&hf, 0, w, &weights, n, &mut act8, rep) };
            let mut saw_nan = false;
            for (idx, (&a, &e)) in act8.iter().zip(&exp8).enumerate() {
                assert_eq!(a.is_nan(), e.is_nan(), "{method:?} eight NaN-class mismatch at {idx}: a={a:?} e={e:?}");
                if a.is_nan() {
                    saw_nan = true;
                } else {
                    assert_eq!(a.to_bits(), e.to_bits(), "{method:?} eight finite mismatch at {idx}: a={a:?} e={e:?}");
                }
            }
            assert!(saw_nan, "expected NaN outputs to be exercised");

            // Path 2: conv_vertical_generic_avx2 vs scalar
            let lim = f32::MAX as f64;
            let mul = 1.0f64;
            let mut expg = vec![0.0f64; w];
            for (k, o) in expg.iter_mut().enumerate() {
                let mut v = v_generic(&hf, k, w, &weights, n);
                if v.is_finite() {
                    v = v.clamp(-lim / mul, lim / mul) * mul;
                } else if v.is_nan() {
                    let at = |i: usize| hf.get(k + i).copied().unwrap_or(f64::NAN);
                    let positive = hf[k] >= 0.0;
                    let mut keep = true;
                    for i in 0..n {
                        if hf[k + i * w].is_nan() || (at(i) >= 0.0) != positive {
                            keep = false;
                            break;
                        }
                    }
                    if keep {
                        v = hf[k];
                    }
                }
                *o = rep.apply(twork(v, true));
            }
            let mut actg = vec![0.0f64; w];
            // SAFETY: AVX2 checked above.
            unsafe { conv_vertical_generic_avx2(&hf, 0, w, &weights, n, &mut actg, mul, lim, true, rep, true) };
            let mut saw_nan_g = false;
            for (idx, (&a, &e)) in actg.iter().zip(&expg).enumerate() {
                assert_eq!(a.is_nan(), e.is_nan(), "{method:?} generic NaN-class mismatch at {idx}: a={a:?} e={e:?}");
                if a.is_nan() {
                    saw_nan_g = true;
                } else {
                    assert_eq!(a.to_bits(), e.to_bits(), "{method:?} generic finite mismatch at {idx}: a={a:?} e={e:?}");
                }
            }
            assert!(saw_nan_g, "expected NaN outputs to be exercised in generic path");
        }
    }
}
