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
    // Upstream's windowed netCDF source (which the CLB fork's PR #76 duplicated, and which replaced
    // it) reads each window from the chunks it covers but reports `reads_by_window` false, as its
    // HDF5 source does, so that `LazyRaster::write` keeps writing it whole (`keeps_whole_write`).
    assert!(!lazy.reads_by_window(), "{file}: netCDF keeps its whole writes");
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
    let band_sets: Vec<Vec<usize>> = vec![
        (1..=b).collect(),
        vec![1],
        vec![b],
        vec![b, 1],
        vec![1, 1],
        vec![b, 1, b],
        (1..=b).step_by(2).collect(),
        (1..=b).rev().collect(),
    ];
    for win in windows {
        for bands in &band_sets {
            let ds = lazy.read_window(win, &WindowOptions { bands: bands.clone(), overview: None }).unwrap();
            let got = bits(&ds);
            // One thread gives the same values as the pool.
            let single = lazy.read_window_with_threads(win, &WindowOptions { bands: bands.clone(), overview: None }, 1).unwrap();
            assert_eq!(bits(&single), got, "{file}: window {win:?} bands {bands:?} on one thread");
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
    // A window or band outside the variable is refused, not read.
    for win in [Window::new(0, 0, 0, 3), Window::new(0, 0, 3, 0), Window::new(w - 1, 0, 2, 1), Window::new(0, h, 1, 1)] {
        assert!(lazy.read_window(win, &WindowOptions::default()).is_err(), "{file}: window {win:?}");
    }
    for band in [0, b + 1] {
        let options = WindowOptions { bands: vec![band], overview: None };
        assert!(lazy.read_window(Window::new(0, 0, 2, 2), &options).is_err(), "{file}: band {band}");
    }
    // The file it reads is listed.
    let path_only = path.split('"').nth(1).unwrap();
    assert_eq!(lazy.file_list().unwrap(), vec![path_only.to_string()], "{file}: file list");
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

#[test]
fn classic_files_are_read_by_window_too() {
    for file in ["classic_cdf1.nc", "classic_cdf2.nc", "classic_cdf5.nc"] {
        check(file);
    }
}

/// A netCDF-4 file under a netCDF extension that no raster driver names is found by its content,
/// and read only if the netCDF driver is allowed, by window as whole.
#[test]
fn the_driver_allow_list_applies_to_windowed_reads() {
    let dir = tempfile::tempdir().unwrap();
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/netcdf_window/north_up.nc");
    let copy = dir.path().join("x.nc3");
    std::fs::copy(source, &copy).unwrap();
    let path = copy.to_string_lossy().into_owned();
    let allowing = |drivers: &str, f: &dyn Fn() -> Result<(), String>| {
        let option = std::collections::HashMap::from([("TERRIO_ALLOWED_DRIVERS".to_string(), Some(drivers.to_string()))]);
        terrio::config::push_scope(option);
        let out = f();
        terrio::config::pop_scope();
        out
    };
    let lazy = || LazyRaster::open(&path).map(|_| ()).map_err(|e| e.to_string());
    let whole = || open_raster(&path).map(|_| ()).map_err(|e| e.to_string());
    for open in [&lazy as &dyn Fn() -> Result<(), String>, &whole] {
        let refused = allowing("HDF5", open).unwrap_err();
        assert!(refused.contains("the netCDF driver is not allowed"), "{refused}");
        assert_eq!(allowing("HDF5,netCDF", open), Ok(()));
    }
    // A subdataset name is checked as well.
    let named = format!("NETCDF:\"{path}\":v");
    let refused = allowing("GTiff", &|| LazyRaster::open(&named).map(|_| ()).map_err(|e| e.to_string())).unwrap_err();
    assert!(refused.contains("not allowed"), "{refused}");
}
