//! Differential round-trip fuzz target for GeoTIFF DEFLATE + TIFF Predictor codecs.
//!
//! Parses arbitrary bytes into small `U8`, `U16`, `F32`, and `F64` rasters (1-4 bands, striped
//! and tiled, pixel- and band-interleaved), encodes with `DEFLATE` (levels 1 and 6) and
//! `PREDICTOR=1/2/3` via the in-memory GeoTIFF writer, reads back through both the whole-raster
//! and lazy window readers, and asserts **bitwise decoded pixel equality** (P7: decoded pixels
//! are identical regardless of compressed stream or compression level).
#![no_main]

use libfuzzer_sys::fuzz_target;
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
        f32::from_bits(u32::from_le_bytes([self.next_u8(), self.next_u8(), self.next_u8(), self.next_u8()]))
    }

    fn next_f64(&mut self) -> f64 {
        f64::from_bits(u64::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ]))
    }
}

fn assert_bitwise_equal(expected: &RasterData, actual: &RasterData, context: &str) {
    match (expected, actual) {
        (RasterData::U8(a), RasterData::U8(b)) => assert_eq!(a, b, "{context}: U8 mismatch"),
        (RasterData::U16(a), RasterData::U16(b)) => assert_eq!(a, b, "{context}: U16 mismatch"),
        (RasterData::F32(a), RasterData::F32(b)) => {
            assert_eq!(a.len(), b.len(), "{context}: F32 length mismatch");
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{context}: F32 bit mismatch at {i}: {x:?} vs {y:?}");
            }
        }
        (RasterData::F64(a), RasterData::F64(b)) => {
            assert_eq!(a.len(), b.len(), "{context}: F64 length mismatch");
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{context}: F64 bit mismatch at {i}: {x:?} vs {y:?}");
            }
        }
        _ => panic!("{context}: RasterData type mismatch"),
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let mut cur = ByteCursor::new(data);
    let hdr = cur.next_u8();
    let dtype_sel = hdr & 0x03;
    let bands = 1 + ((hdr >> 2) & 0x03) as usize;
    let tiled = (hdr & 0x10) != 0;
    let band_interleave = (hdr & 0x20) != 0;
    let predictor = 1 + ((hdr >> 6) % 3) as u16; // 1, 2, or 3

    let w = 1 + (cur.next_u8() as usize % 64);
    let h = 1 + (cur.next_u8() as usize % 64);
    let total = w * h * bands;

    let (data_type, orig_data) = match dtype_sel {
        0 => (DataType::U8, RasterData::U8((0..total).map(|_| cur.next_u8()).collect())),
        1 => (DataType::U16, RasterData::U16((0..total).map(|_| cur.next_u16()).collect())),
        2 => (DataType::F32, RasterData::F32((0..total).map(|_| cur.next_f32()).collect())),
        _ => (DataType::F64, RasterData::F64((0..total).map(|_| cur.next_f64()).collect())),
    };

    let config = RasterConfig { cols: w, rows: h, bands, data_type, ..Default::default() };
    let Ok(raster) = Raster::from_data_native(config, orig_data.clone()) else {
        return;
    };
    let ds = RasterDataset::new(raster, false);

    // Must succeed for PREDICTOR=1, integer PREDICTOR=2, and float PREDICTOR=3.
    let must_succeed = predictor == 1
        || (predictor == 2 && matches!(data_type, DataType::U8 | DataType::U16))
        || (predictor == 3 && matches!(data_type, DataType::F32 | DataType::F64));

    let mut base_co = vec![
        ("PREDICTOR".to_string(), predictor.to_string()),
        ("INTERLEAVE".to_string(), if band_interleave { "BAND" } else { "PIXEL" }.to_string()),
    ];
    if tiled {
        base_co.push(("TILED".to_string(), "YES".to_string()));
        base_co.push(("BLOCKXSIZE".to_string(), "16".to_string()));
        base_co.push(("BLOCKYSIZE".to_string(), "16".to_string()));
    }

    // Differential check across DEFLATE levels 1 (Greedy) and 6 (Lazy + periodic-run probe).
    for zlevel in [1u32, 6u32] {
        let mut co = base_co.clone();
        co.push(("ZLEVEL".to_string(), zlevel.to_string()));
        let opts = RasterWriteOptions {
            compression: Some("DEFLATE".to_string()),
            creation_options: co,
            ..Default::default()
        };
        let encoded = match terrio::memory::write_raster_bytes(&ds, "codec.tif", &opts) {
            Ok(bytes) => bytes,
            Err(err) => {
                assert!(!must_succeed, "valid DEFLATE zlevel={zlevel} predictor={predictor} {data_type:?} write failed: {err}");
                return;
            }
        };

        let ctx = format!("DEFLATE zlevel={zlevel} predictor={predictor} {data_type:?} {w}x{h}x{bands} tiled={tiled}");

        // Whole-raster decode check.
        let decoded = terrio::memory::open_raster_bytes(encoded.clone(), "codec.tif")
            .unwrap_or_else(|e| panic!("{ctx}: open_raster_bytes failed: {e}"));
        assert_eq!((decoded.raster.cols, decoded.raster.rows, decoded.raster.bands), (w, h, bands));
        assert_bitwise_equal(&orig_data, &decoded.raster.data, &format!("{ctx} (whole)"));

        // Lazy-window decode check.
        let mut lazy = LazyRaster::from_tiff_bytes(encoded)
            .unwrap_or_else(|e| panic!("{ctx}: LazyRaster::from_tiff_bytes failed: {e}"))
            .unwrap_or_else(|| panic!("{ctx}: LazyRaster returned None"));
        let lazy_ds = lazy
            .read_window(Window::new(0, 0, w, h), &WindowOptions::default())
            .unwrap_or_else(|e| panic!("{ctx}: read_window failed: {e}"));
        assert_bitwise_equal(&orig_data, &lazy_ds.raster.data, &format!("{ctx} (lazy)"));
    }
});
