//! Typed pixel access: code generic over the sample types of `RasterData`, instead of converting
//! every pixel to `f64` and back.

/// A sample type of `RasterData`.
// `pub` in this private module: a supertrait of the sealed `RasterElement`, unnameable outside the crate.
pub trait Pixel: bytemuck::Pod + Default + Send + Sync + PartialEq {
    /// The size of a sample in bytes.
    const SIZE: usize;
    /// Whether every value of this type is finite (integers, not floats).
    const ALWAYS_FINITE: bool;
    /// The sample as `f64` (`as` conversion).
    fn to_f64(self) -> f64;
    /// A value as this type: integers rounded half away from zero and saturated (NaN becomes 0),
    /// `f32` rounded to single precision. The conversion of the GeoTIFF writer.
    fn from_f64(v: f64) -> Self;
    /// Writes the sample's little-endian bytes into `out` (`SIZE` bytes).
    fn put_le(self, out: &mut [u8]);
    /// Writes a slice of samples' little-endian bytes into `out` (`src.len() * SIZE` bytes).
    // On little-endian targets the loop compiles to one `memcpy`, as fast as a raw byte copy.
    #[inline]
    #[allow(clippy::chunks_exact_to_as_chunks)]
    fn put_le_slice(src: &[Self], out: &mut [u8]) {
        assert_eq!(out.len(), src.len() * Self::SIZE);
        for (d, v) in out.chunks_exact_mut(Self::SIZE).zip(src) {
            v.put_le(d);
        }
    }
    /// Whether two samples have identical bit patterns (distinguishing `+0.0` from `-0.0`, and
    /// matching equal NaN payloads).
    fn same_bits(self, other: Self) -> bool;
}

/// Above or at 2^52 every IEEE-754 `f64` is already an integer.
pub(crate) const TWO_52: f64 = 4_503_599_627_370_496.0;

/// `v.round()`, which baseline x86-64 builds call libm for. Exact, the sign of zero included.
#[inline]
pub(crate) fn fast_round(v: f64) -> f64 {
    if v.is_nan() || v.abs() >= TWO_52 {
        return v;
    }
    let whole = v as i64 as f64;
    let rounded = if (v - whole).abs() >= 0.5 { whole + 1f64.copysign(v) } else { whole };
    rounded.copysign(v)
}

macro_rules! int_pixel {
    ($($t:ty),*) => {$(
        impl Pixel for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            const ALWAYS_FINITE: bool = true;
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline]
            fn from_f64(v: f64) -> Self {
                fast_round(v) as $t
            }
            #[inline]
            fn put_le(self, out: &mut [u8]) {
                out.copy_from_slice(&self.to_le_bytes());
            }
            #[inline]
            fn same_bits(self, other: Self) -> bool {
                self == other
            }
        }
    )*};
}
int_pixel!(u8, i8, u16, i16, u32, i32, u64, i64);

impl Pixel for f32 {
    const SIZE: usize = 4;
    const ALWAYS_FINITE: bool = false;
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn put_le(self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }
    #[inline]
    fn same_bits(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl Pixel for f64 {
    const SIZE: usize = 8;
    const ALWAYS_FINITE: bool = false;
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn put_le(self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }
    #[inline]
    fn same_bits(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

/// Evaluates `$body` with `$v` bound to the typed vector inside a `RasterData` (by reference, or
/// by mutable reference with `mut`).
macro_rules! with_data {
    ($data:expr, $v:ident => $body:expr) => {
        match $data {
            RasterData::U8($v) => $body,
            RasterData::I8($v) => $body,
            RasterData::U16($v) => $body,
            RasterData::I16($v) => $body,
            RasterData::U32($v) => $body,
            RasterData::I32($v) => $body,
            RasterData::U64($v) => $body,
            RasterData::I64($v) => $body,
            RasterData::F32($v) => $body,
            RasterData::F64($v) => $body,
        }
    };
}
pub(crate) use with_data;

/// Collect real/imaginary component planes directly in their storage type, without a temporary
/// floating-point buffer. Integer conversion is rounded and saturated as in GDAL 3.13.3.
///
/// # Errors
/// When the target is not a supported complex component type.
pub fn complex_components_from_iter(
    components: impl Iterator<Item = f64>,
    target: crate::raster::DataType,
) -> crate::Result<crate::raster::RasterData> {
    use crate::raster::{DataType, RasterData};
    macro_rules! cast {
        ($t:ty, $v:ident) => {
            RasterData::$v(components.map(<$t as Pixel>::from_f64).collect())
        };
    }
    Ok(match target {
        DataType::I16 => cast!(i16, I16),
        DataType::I32 => cast!(i32, I32),
        DataType::F32 => cast!(f32, F32),
        DataType::F64 => cast!(f64, F64),
        _ => return Err(crate::Error::InvalidArgument("complex components must be Int16, Int32, Float32 or Float64".into())),
    })
}

/// Builds a `RasterData` of the variant of `like` from a function generic over the sample type.
macro_rules! map_data {
    ($data:expr, $v:ident => $body:expr) => {
        match $data {
            RasterData::U8($v) => RasterData::U8($body),
            RasterData::I8($v) => RasterData::I8($body),
            RasterData::U16($v) => RasterData::U16($body),
            RasterData::I16($v) => RasterData::I16($body),
            RasterData::U32($v) => RasterData::U32($body),
            RasterData::I32($v) => RasterData::I32($body),
            RasterData::U64($v) => RasterData::U64($body),
            RasterData::I64($v) => RasterData::I64($body),
            RasterData::F32($v) => RasterData::F32($body),
            RasterData::F64($v) => RasterData::F64($body),
        }
    };
}
pub(crate) use map_data;

// The fields are mapped as `crate::raster::Raster::new` maps them (wbraster 0.2.1): keep the two in
// step, which `raster_from_data_matches_from_data_native` checks.
/// A raster of `data` (band-major, of `cfg.data_type`), as `Raster::from_data_native` builds it
/// but without first allocating and filling a buffer of nodata values that `data` replaces.
///
/// # Errors
///
/// When the length of `data` is not `cols × rows × bands` (at least one band), or overflows, or
/// its type is not `cfg.data_type`. Like `from_data_native`, nothing else is checked: zero
/// columns or rows and any cell size are accepted as given.
pub fn raster_from_data(cfg: crate::raster::RasterConfig, data: crate::raster::RasterData) -> crate::Result<crate::raster::Raster> {
    let bands = cfg.bands.max(1);
    let Some(len) = cfg.cols.checked_mul(cfg.rows).and_then(|n| n.checked_mul(bands)) else {
        return Err(crate::raster::RasterError::InvalidDimensions { cols: cfg.cols, rows: cfg.rows }.into());
    };
    if data.len() != len || cfg.data_type != data.data_type() {
        // Let wbraster report the error.
        return Ok(crate::raster::Raster::from_data_native(cfg, data)?);
    }
    Ok(crate::raster::Raster {
        cols: cfg.cols,
        rows: cfg.rows,
        bands,
        x_min: cfg.x_min,
        y_min: cfg.y_min,
        cell_size_x: cfg.cell_size,
        cell_size_y: cfg.cell_size_y.map(|v| v.abs()).unwrap_or(cfg.cell_size),
        nodata: cfg.nodata,
        data_type: cfg.data_type,
        crs: cfg.crs,
        metadata: cfg.metadata,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::{CrsInfo, DataType, Raster, RasterConfig, RasterData};

    fn cfg() -> RasterConfig {
        RasterConfig {
            cols: 3,
            rows: 2,
            bands: 2,
            x_min: 10.0,
            y_min: -5.0,
            cell_size: 2.0,
            cell_size_y: Some(-3.0),
            nodata: -9.0,
            data_type: DataType::I16,
            crs: CrsInfo::from_epsg(32611),
            metadata: vec![("k".into(), "v".into())],
        }
    }

    /// `put_le_slice` writes every sample's `to_le_bytes`, in order, for each sample type.
    #[test]
    fn put_le_slice_writes_little_endian_bytes() {
        fn check<T: Pixel, const N: usize>(src: &[T], le: fn(T) -> [u8; N]) {
            let mut out = vec![0xAA; src.len() * T::SIZE];
            T::put_le_slice(src, &mut out);
            let want: Vec<u8> = src.iter().flat_map(|&v| le(v)).collect();
            assert_eq!(out, want);
        }
        check(&[0u8, 1, 0x7F, 0xFF], u8::to_le_bytes);
        check(&[i8::MIN, -1, 0, i8::MAX], i8::to_le_bytes);
        check(&[0u16, 0x0102, u16::MAX], u16::to_le_bytes);
        check(&[i16::MIN, -2, 0x0102, i16::MAX], i16::to_le_bytes);
        check(&[0u32, 0x0102_0304, u32::MAX], u32::to_le_bytes);
        check(&[i32::MIN, -3, 0x0102_0304, i32::MAX], i32::to_le_bytes);
        check(&[0u64, 0x0102_0304_0506_0708, u64::MAX], u64::to_le_bytes);
        check(&[i64::MIN, -4, 0x0102_0304_0506_0708, i64::MAX], i64::to_le_bytes);
        check(&[0.0f32, -0.0, 1.5, f32::NAN, f32::INFINITY, -9999.0], f32::to_le_bytes);
        check(&[0.0f64, -0.0, 1.5, f64::NAN, f64::NEG_INFINITY, -9999.0], f64::to_le_bytes);
        check::<f64, 8>(&[], f64::to_le_bytes);
    }

    #[test]
    #[should_panic(expected = "assertion `left == right` failed")]
    fn put_le_slice_rejects_a_short_output() {
        f32::put_le_slice(&[1.0, 2.0], &mut [0u8; 7]);
    }

    #[test]
    fn fast_round_is_round_to_the_bit() {
        let mut values = vec![0.0, 0.49999999999999994, 0.5, 4503599627370495.5, TWO_52, f64::MAX, f64::MIN_POSITIVE, f64::INFINITY];
        let mut seed = 1u64;
        for _ in 0..100_000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            values.push(f64::from_bits(seed));
            values.push((seed >> 40) as f64 / 8.0);
        }
        for v in values.into_iter().filter(|v| !v.is_nan()).flat_map(|v| [v, -v]) {
            assert_eq!(fast_round(v).to_bits(), v.round().to_bits(), "{v}");
        }
        assert!(fast_round(f64::NAN).is_nan());
    }

    #[test]
    fn raster_from_data_matches_from_data_native() {
        let configs = [
            cfg(),
            RasterConfig { cell_size_y: None, ..cfg() },
            RasterConfig { bands: 0, cols: 6, ..cfg() },
            RasterConfig { crs: CrsInfo::default(), metadata: Vec::new(), nodata: f64::NAN, ..cfg() },
            RasterConfig { cell_size: f64::NAN, cell_size_y: Some(f64::INFINITY), ..cfg() },
            RasterConfig { cell_size: 0.0, cell_size_y: Some(-0.0), ..cfg() },
            RasterConfig { cols: 0, ..cfg() },
            RasterConfig { rows: 0, bands: 0, ..cfg() },
        ];
        for c in configs {
            let n = c.cols * c.rows * c.bands.max(1);
            let data = || RasterData::I16((0..n as i16).collect());
            let ours = raster_from_data(c.clone(), data()).unwrap();
            let theirs = Raster::from_data_native(c, data()).unwrap();
            assert_eq!(format!("{ours:?}"), format!("{theirs:?}"));
        }
        // Mismatches are refused as wbraster refuses them.
        assert!(raster_from_data(cfg(), RasterData::I16(vec![0; 11])).is_err());
        assert!(raster_from_data(cfg(), RasterData::U16(vec![0; 12])).is_err());
    }

    #[test]
    fn raster_from_data_rejects_overflowing_dimensions() {
        let big = RasterConfig { cols: usize::MAX, rows: 2, bands: 1, ..cfg() };
        assert!(raster_from_data(big, RasterData::I16(Vec::new())).is_err());
    }
}

pub(crate) mod sealed {
    use crate::raster::RasterData;

    /// The variant of `RasterData` holding a type.
    pub trait Sealed: super::Pixel + Sized {
        fn slice(data: &RasterData) -> Option<&[Self]>;
        fn slice_mut(data: &mut RasterData) -> Option<&mut [Self]>;
        /// The buffer, leaving an empty one (`Vec::new`, which allocates nothing) of the same type.
        #[cfg_attr(not(feature = "ndarray"), allow(dead_code))]
        fn take(data: &mut RasterData) -> Option<Vec<Self>>;
        #[cfg_attr(not(feature = "ndarray"), allow(dead_code))]
        fn wrap(values: Vec<Self>) -> RasterData;
    }
}

/// A type of raster pixels: `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`, `f32` or `f64`,
/// the types [`RasterData`](crate::raster::RasterData)'s variants hold. Typed slices of pixels
/// ([`GeoTiffWriter::write_rows_slice`](crate::GeoTiffWriter::write_rows_slice)) and, with the
/// `ndarray` feature, arrays viewing a raster's pixels are of these types.
///
/// Implemented for these types only.
pub trait RasterElement: sealed::Sealed + Copy + Send + Sync + 'static {
    /// The data type of rasters holding this type: [`DataType::F32`](crate::raster::DataType::F32) for
    /// `f32`.
    const DATA_TYPE: crate::raster::DataType;
}

macro_rules! element {
    ($($t:ty: $variant:ident, $slice:ident, $slice_mut:ident;)*) => {$(
        impl sealed::Sealed for $t {
            fn slice(data: &crate::raster::RasterData) -> Option<&[Self]> {
                data.$slice()
            }
            fn slice_mut(data: &mut crate::raster::RasterData) -> Option<&mut [Self]> {
                data.$slice_mut()
            }
            fn take(data: &mut crate::raster::RasterData) -> Option<Vec<Self>> {
                match data {
                    crate::raster::RasterData::$variant(values) => Some(std::mem::take(values)),
                    _ => None,
                }
            }
            fn wrap(values: Vec<Self>) -> crate::raster::RasterData {
                crate::raster::RasterData::$variant(values)
            }
        }

        impl RasterElement for $t {
            const DATA_TYPE: crate::raster::DataType = crate::raster::DataType::$variant;
        }
    )*};
}

element! {
    u8: U8, as_u8_slice, as_u8_slice_mut;
    i8: I8, as_i8_slice, as_i8_slice_mut;
    u16: U16, as_u16_slice, as_u16_slice_mut;
    i16: I16, as_i16_slice, as_i16_slice_mut;
    u32: U32, as_u32_slice, as_u32_slice_mut;
    i32: I32, as_i32_slice, as_i32_slice_mut;
    u64: U64, as_u64_slice, as_u64_slice_mut;
    i64: I64, as_i64_slice, as_i64_slice_mut;
    f32: F32, as_f32_slice, as_f32_slice_mut;
    f64: F64, as_f64_slice, as_f64_slice_mut;
}
