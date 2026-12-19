//! netCDF-4 variables read by window (`LazyRaster`) against the same variables read whole
//! (`open_raster`), bit for bit: north-up and south-up grids, 3-D and 4-D chunked cubes
//! compressed with shuffle and deflate, chunks never written (read as the fill value), a
//! `valid_range` and `_Unsigned` bytes. The files are written by
//! `scripts/make_netcdf_window_fixtures.py`; the whole read is the reference, GDAL-compared
//! elsewhere (`scripts/conformance.py`).
#![cfg(feature = "netcdf-hdf5")]

use std::path::PathBuf;
use terrio::{LazyRaster, Window, WindowOptions, open_raster};

fn name(file: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/netcdf_window").join(file);
    format!("NETCDF:\"{}\":v", path.to_string_lossy())
}

/// The values of every band of a raster, as bits (NaN compared as one value).
fn bits(ds: &terrio::RasterDataset) -> Vec<u64> {
    ds.raster.data.to_f64_vec().into_iter().map(|v| if v.is_nan() { u64::MAX } else { v.to_bits() }).collect()
}

fn check(file: &str) {
    let path = name(file);
    let whole = open_raster(&path).unwrap();
    let mut lazy = LazyRaster::open(&path).unwrap();
    assert!(lazy.reads_by_window(), "{file}: not read by window");
    let (w, h, b) = (lazy.width(), lazy.height(), lazy.band_count());
    assert_eq!((w, h, b), (whole.raster.cols, whole.raster.rows, whole.raster.bands), "{file}");
    assert_eq!(lazy.geo_transform(), whole.geo_transform(), "{file}: geotransform");
    assert_eq!(lazy.nodata().map(f64::to_bits), whole.has_nodata.then_some(whole.raster.nodata.to_bits()), "{file}: nodata");
    let all: Vec<u64> = bits(&whole);
    // Windows: the whole image, a row, a column, one pixel, the corners, and others crossing chunks.
    let windows = [
        Window::new(0, 0, w, h),
        Window::new(0, 0, w, 1),
        Window::new(0, h - 1, w, 1),
        Window::new(w - 1, 0, 1, h),
        Window::new(w / 2, h / 2, 1, 1),
        Window::new(0, 0, 7, 9),
        Window::new(w - 5, h - 11, 5, 11),
        Window::new(3, 5, w - 8, h - 17),
        Window::new(w / 3, 1, w / 3, h - 2),
    ];
    let band_sets: Vec<Vec<usize>> =
        vec![(1..=b).collect(), vec![1], vec![b], vec![b, 1], (1..=b).step_by(2).collect(), (1..=b).rev().collect()];
    for win in windows {
        for bands in &band_sets {
            let ds = lazy.read_window(win, &WindowOptions { bands: bands.clone(), overview: None }).unwrap();
            let got = bits(&ds);
            let mut want = Vec::new();
            for &band in bands {
                let plane = (band - 1) * w * h;
                for row in win.y..win.y + win.height {
                    let start = plane + row * w + win.x;
                    want.extend_from_slice(&all[start..start + win.width]);
                }
            }
            assert_eq!(got, want, "{file}: window {win:?} bands {bands:?}");
        }
    }
    // The whole read keeps the dataset's metadata.
    let read = lazy.read().unwrap();
    assert_eq!(bits(&read), all, "{file}: whole read");
    assert_eq!(read.raster.metadata, whole.raster.metadata, "{file}: metadata");
}

#[test]
fn float32_north_up_chunked_deflate_shuffle() {
    check("north_up.nc");
}

#[test]
fn int16_south_up_with_fill_and_valid_range() {
    check("south_up.nc");
}

#[test]
fn chunks_never_written_read_as_the_fill_value() {
    check("fill_chunks.nc");
}

#[test]
fn float64_four_dimensional_cube() {
    check("cube4d.nc");
}

#[test]
fn unsigned_bytes_keep_their_bits() {
    check("unsigned.nc");
}
