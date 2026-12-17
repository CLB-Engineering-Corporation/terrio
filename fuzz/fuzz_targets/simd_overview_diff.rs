//! Differential fuzz target for 2x2 overview generation (including SIMD AVX2/AVX-512F paths
//! in `ops::overview_kernel` via the public in-memory GeoTIFF overview API).
//!
//! Exercises `U8`, `U16`, and `F32` rasters with arbitrary dimensions (even and odd, covering
//! scalar, 4-wide AVX2, 8-wide AVX-512F, and tail lanes), optional nodata values (including
//! NaN and signed zero), and optional internal validity masks. Asserts exact dimension
//! invariants, exact scalar-oracle parity for unmasked factor-2 average paths, nodata-fill
//! invariants on all-invalid 2x2 windows, and refresh idempotency.
#![no_main]

use libfuzzer_sys::fuzz_target;
use terrio::ops::Resampling;
use terrio::ops::overview::{OverviewOptions, RefreshOptions, add_overviews_to_bytes, refresh_overviews_in_bytes};
use terrio::raster::RasterData;
use terrio::{DataType, LazyRaster, Raster, RasterConfig, RasterDataset, RasterWriteOptions, Window, WindowOptions};

struct ByteCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn next_u8(&mut self) -> u8 {
        if self.bytes.is_empty() {
            return 0;
        }
        let b = self.bytes[self.pos % self.bytes.len()];
        self.pos = self.pos.wrapping_add(1);
        b
    }

    fn next_u16(&mut self) -> u16 {
        u16::from_le_bytes([self.next_u8(), self.next_u8()])
    }

    fn next_f32(&mut self) -> f32 {
        let bits = u32::from_le_bytes([self.next_u8(), self.next_u8(), self.next_u8(), self.next_u8()]);
        f32::from_bits(bits)
    }
}

fn assert_raster_data_bits_eq(a: &RasterData, b: &RasterData) {
    match (a, b) {
        (RasterData::U8(x), RasterData::U8(y)) => assert_eq!(x, y),
        (RasterData::U16(x), RasterData::U16(y)) => assert_eq!(x, y),
        (RasterData::F32(x), RasterData::F32(y)) => {
            assert_eq!(x.len(), y.len());
            for (i, (lhs, rhs)) in x.iter().zip(y.iter()).enumerate() {
                // NaN-class parity only (NaN payload bits are exempted because Rust does not
                // specify NaN payload propagation across SIMD/scalar paths; tracked separately).
                if lhs.is_nan() && rhs.is_nan() {
                    continue;
                }
                assert_eq!(lhs.to_bits(), rhs.to_bits(), "F32 pixel {i} mismatch: {lhs:?} vs {rhs:?}");
            }
        }
        _ => panic!("mismatched overview RasterData variants"),
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let mut cur = ByteCursor::new(data);
    let flags = cur.next_u8();
    let dtype_sel = flags % 3;
    let use_nodata = (flags & 0x08) != 0;
    let use_mask = (flags & 0x10) != 0;
    let secondary_sel = (flags >> 5) & 0x03;

    // Widths 2..=36 cover scalar (<4), AVX2 (4..7), AVX-512F (8..18), and odd/even tails.
    let w = 2 + (cur.next_u8() as usize % 35);
    let h = 2 + (cur.next_u8() as usize % 33);
    let bands = 1 + (cur.next_u8() as usize % 2);
    let pixels = w * h;
    let total = pixels * bands;

    let (data_type, nodata, raster_data) = match dtype_sel {
        0 => {
            let vals: Vec<u8> = (0..total).map(|_| cur.next_u8()).collect();
            let nd = if use_nodata { f64::from(cur.next_u8()) } else { 0.0 };
            (DataType::U8, nd, RasterData::U8(vals))
        }
        1 => {
            let vals: Vec<u16> = (0..total).map(|_| cur.next_u16()).collect();
            let nd = if use_nodata { f64::from(cur.next_u16()) } else { 0.0 };
            (DataType::U16, nd, RasterData::U16(vals))
        }
        _ => {
            let vals: Vec<f32> = (0..total).map(|_| cur.next_f32()).collect();
            let nd = if use_nodata {
                match cur.next_u8() % 5 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f64::NAN,
                    3 => -9999.0,
                    _ => f64::from(vals[0]),
                }
            } else {
                0.0
            };
            (DataType::F32, nd, RasterData::F32(vals))
        }
    };

    let mask: Option<Vec<u8>> =
        if use_mask { Some((0..pixels).map(|_| if (cur.next_u8() & 1) != 0 { 255 } else { 0 }).collect()) } else { None };

    let config = RasterConfig { cols: w, rows: h, bands, data_type, nodata, ..Default::default() };
    let Ok(raster) = Raster::from_data_native(config, raster_data.clone()) else {
        return;
    };
    let ds = RasterDataset::new(raster, use_nodata);
    let write_opts = RasterWriteOptions { mask: mask.clone(), ..Default::default() };
    let Ok(tiff) = terrio::memory::write_raster_bytes(&ds, "ov.tif", &write_opts) else {
        return;
    };

    let levels = if w >= 4 && h >= 4 { vec![2, 4] } else { vec![2] };
    let avg_opts = OverviewOptions { levels: levels.clone(), resampling: Resampling::Average, ..Default::default() };
    let with_ovr = add_overviews_to_bytes(&tiff, &avg_opts).expect("add_overviews_to_bytes(Average) must succeed");

    let mut lazy = LazyRaster::from_tiff_bytes(with_ovr.clone()).expect("updated TIFF must parse").expect("updated TIFF must be valid");
    let expected_ow = w.div_ceil(2);
    let expected_oh = h.div_ceil(2);
    assert_eq!(lazy.overviews().len(), levels.len(), "overview level count mismatch");
    assert_eq!(lazy.overviews()[0], (expected_ow, expected_oh), "level 0 overview dimensions mismatch");
    if levels.len() == 2 {
        assert_eq!(lazy.overviews()[1], (w.div_ceil(4), h.div_ceil(4)), "level 1 overview dimensions mismatch");
    }

    let ov_ds = lazy
        .read_window(Window::new(0, 0, expected_ow, expected_oh), &WindowOptions { bands: Vec::new(), overview: Some(0) })
        .expect("reading overview level 0 must succeed");
    let ov_raster = &ov_ds.raster;
    assert_eq!((ov_raster.cols, ov_raster.rows, ov_raster.bands), (expected_ow, expected_oh, bands));

    // Exact scalar oracle for even-dimensioned unmasked 2x2 AVERAGE (the AVX2 / AVX-512F hot path).
    if !use_nodata && !use_mask && w % 2 == 0 && h % 2 == 0 {
        let ow = w / 2;
        let oh = h / 2;
        match (&raster_data, &ov_raster.data) {
            (RasterData::U8(src), RasterData::U8(got)) => {
                assert_eq!(got.len(), ow * oh * bands);
                for b in 0..bands {
                    let s = &src[b * pixels..(b + 1) * pixels];
                    let g = &got[b * ow * oh..(b + 1) * ow * oh];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let a = u32::from(s[(2 * oy) * w + 2 * ox]);
                            let b0 = u32::from(s[(2 * oy) * w + 2 * ox + 1]);
                            let c = u32::from(s[(2 * oy + 1) * w + 2 * ox]);
                            let d = u32::from(s[(2 * oy + 1) * w + 2 * ox + 1]);
                            let expected = ((a + b0 + c + d + 2) / 4) as u8;
                            assert_eq!(g[oy * ow + ox], expected, "U8 2x2 average mismatch at ({ox},{oy}) band {b}");
                        }
                    }
                }
            }
            (RasterData::U16(src), RasterData::U16(got)) => {
                assert_eq!(got.len(), ow * oh * bands);
                for b in 0..bands {
                    let s = &src[b * pixels..(b + 1) * pixels];
                    let g = &got[b * ow * oh..(b + 1) * ow * oh];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let a = u32::from(s[(2 * oy) * w + 2 * ox]);
                            let b0 = u32::from(s[(2 * oy) * w + 2 * ox + 1]);
                            let c = u32::from(s[(2 * oy + 1) * w + 2 * ox]);
                            let d = u32::from(s[(2 * oy + 1) * w + 2 * ox + 1]);
                            let expected = ((a + b0 + c + d + 2) / 4) as u16;
                            assert_eq!(g[oy * ow + ox], expected, "U16 2x2 average mismatch at ({ox},{oy}) band {b}");
                        }
                    }
                }
            }
            (RasterData::F32(src), RasterData::F32(got)) => {
                assert_eq!(got.len(), ow * oh * bands);
                // Coupled to `ops::overview_kernel`'s unmasked F32 2x2 path, which processes full
                // rows from `group_origin = 0` in 4-wide `(q*a + q*c) + (q*b + q*d)` groups before
                // falling back to left-to-right `q*a + q*b + q*c + q*d` for the `< 4` tail.
                let grouped_end = (ow / 4) * 4;
                for b in 0..bands {
                    let s = &src[b * pixels..(b + 1) * pixels];
                    let g = &got[b * ow * oh..(b + 1) * ow * oh];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let a = s[(2 * oy) * w + 2 * ox];
                            let b0 = s[(2 * oy) * w + 2 * ox + 1];
                            let c = s[(2 * oy + 1) * w + 2 * ox];
                            let d = s[(2 * oy + 1) * w + 2 * ox + 1];
                            let q = 0.25f32;
                            let expected =
                                if ox < grouped_end { (q * a + q * c) + (q * b0 + q * d) } else { q * a + q * b0 + q * c + q * d };
                            let actual = g[oy * ow + ox];
                            // NaN-class parity only (see `assert_raster_data_bits_eq` note above).
                            if actual.is_nan() && expected.is_nan() {
                                continue;
                            }
                            assert_eq!(
                                actual.to_bits(),
                                expected.to_bits(),
                                "F32 2x2 average mismatch at ({ox},{oy}) band {b}: actual={actual:?} expected={expected:?}"
                            );
                        }
                    }
                }
            }
            _ => panic!("unexpected RasterData type from overview read"),
        }
    }

    // All-invalid 2x2 window invariant when masked by nodata (and no separate mask).
    if use_nodata && !use_mask && w % 2 == 0 && h % 2 == 0 {
        let ow = w / 2;
        let oh = h / 2;
        let is_nd = |v: f64| v == nodata || (v.is_nan() && nodata.is_nan());
        match (&raster_data, &ov_raster.data) {
            (RasterData::U8(src), RasterData::U8(got)) => {
                let nd_u8 = nodata as u8;
                for oy in 0..oh {
                    for ox in 0..ow {
                        let block = [
                            src[(2 * oy) * w + 2 * ox],
                            src[(2 * oy) * w + 2 * ox + 1],
                            src[(2 * oy + 1) * w + 2 * ox],
                            src[(2 * oy + 1) * w + 2 * ox + 1],
                        ];
                        if block.iter().all(|&v| is_nd(f64::from(v))) {
                            assert_eq!(got[oy * ow + ox], nd_u8, "all-nodata U8 2x2 window must output nodata");
                        }
                    }
                }
            }
            (RasterData::U16(src), RasterData::U16(got)) => {
                let nd_u16 = nodata as u16;
                for oy in 0..oh {
                    for ox in 0..ow {
                        let block = [
                            src[(2 * oy) * w + 2 * ox],
                            src[(2 * oy) * w + 2 * ox + 1],
                            src[(2 * oy + 1) * w + 2 * ox],
                            src[(2 * oy + 1) * w + 2 * ox + 1],
                        ];
                        if block.iter().all(|&v| is_nd(f64::from(v))) {
                            assert_eq!(got[oy * ow + ox], nd_u16, "all-nodata U16 2x2 window must output nodata");
                        }
                    }
                }
            }
            (RasterData::F32(src), RasterData::F32(got)) => {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let block = [
                            src[(2 * oy) * w + 2 * ox],
                            src[(2 * oy) * w + 2 * ox + 1],
                            src[(2 * oy + 1) * w + 2 * ox],
                            src[(2 * oy + 1) * w + 2 * ox + 1],
                        ];
                        if block.iter().all(|&v| is_nd(f64::from(v))) {
                            let actual = got[oy * ow + ox];
                            if nodata.is_nan() {
                                assert!(actual.is_nan(), "all-NaN-nodata F32 2x2 window must output NaN");
                            } else {
                                assert_eq!(actual, nodata as f32, "all-nodata F32 2x2 window must output nodata");
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Refreshing existing overviews must reproduce identical level-0 pixels.
    let refreshed = refresh_overviews_in_bytes(&with_ovr, &RefreshOptions::default()).expect("refresh_overviews_in_bytes must succeed");
    let mut lazy_refreshed =
        LazyRaster::from_tiff_bytes(refreshed).expect("refreshed TIFF must parse").expect("refreshed TIFF must be valid");
    let refreshed_ov = lazy_refreshed
        .read_window(Window::new(0, 0, expected_ow, expected_oh), &WindowOptions { bands: Vec::new(), overview: Some(0) })
        .expect("reading refreshed overview level 0 must succeed");
    assert_raster_data_bits_eq(&ov_raster.data, &refreshed_ov.raster.data);

    // Also exercise a secondary resampling method (no panics, exact dimensions).
    let secondary = match secondary_sel {
        0 => Resampling::Nearest,
        1 => Resampling::Min,
        2 => Resampling::Max,
        _ => Resampling::Mode,
    };
    let sec_opts = OverviewOptions { levels: vec![2], resampling: secondary, ..Default::default() };
    let sec_bytes = add_overviews_to_bytes(&tiff, &sec_opts).expect("add_overviews_to_bytes(secondary) must succeed");
    let mut sec_lazy =
        LazyRaster::from_tiff_bytes(sec_bytes).expect("secondary overview TIFF must parse").expect("secondary overview TIFF must be valid");
    assert_eq!(sec_lazy.overviews().first().copied(), Some((expected_ow, expected_oh)));
    sec_lazy
        .read_window(Window::new(0, 0, expected_ow, expected_oh), &WindowOptions { bands: Vec::new(), overview: Some(0) })
        .expect("reading secondary overview level 0 must succeed");
});
