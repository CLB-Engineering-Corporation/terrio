//! HDF5 datasets read by window (`LazyRaster`) against the same datasets read whole
//! (`open_raster`), bit for bit: chunked cubes compressed with shuffle and deflate, big-endian
//! integers with a fill value, chunks never written (read as the fill value), a four-dimensional
//! cube, unchunked datasets, a file behind a user block, and subdataset names. The files are
//! written by `scripts/make_hdf5_window_fixtures.py`; the whole read is the reference.
#![cfg(feature = "netcdf-hdf5")]

use std::path::PathBuf;
use terrio::{LazyRaster, Window, WindowOptions, open_raster};

fn file(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/hdf5_window").join(name).to_string_lossy().into_owned()
}

fn subdataset(name: &str, dataset: &str) -> String {
    format!("HDF5:\"{}\":{dataset}", file(name))
}

/// The values of every band of a raster, as bits (NaN compared as one value).
fn bits(ds: &terrio::RasterDataset) -> Vec<u64> {
    ds.raster.data.to_f64_vec().into_iter().map(|v| if v.is_nan() { u64::MAX } else { v.to_bits() }).collect()
}

/// Reads `path` by window and whole and compares them; `chunk` is the dataset's chunk, if any.
fn check(path: &str, file_listed: &str, chunk: Option<(usize, usize)>) {
    let whole = open_raster(path).unwrap();
    let mut lazy = LazyRaster::open(path).unwrap();
    // Upstream's windowed HDF5 source (which replaced the CLB fork's PR #84 reader) reports
    // `reads_by_window` false so that `LazyRaster::write` keeps writing it whole
    // (`keeps_whole_write`); a source read on demand, rather than whole into memory, is lazy.
    // Upstream reads a dataset of more than three dimensions whole (`hdf5::Opened::Whole`), and
    // its windowed source reports no block size: `chunk` is the chunk the fork's reader reported,
    // kept to name the layout each case covers. Every window must still equal the whole read.
    let _ = chunk;
    let four_d = path.contains("cube4d");
    assert_eq!(lazy.is_lazy(), !four_d, "{path}: read by window");
    let (w, h, b) = (lazy.width(), lazy.height(), lazy.band_count());
    assert_eq!((w, h, b), (whole.raster.cols, whole.raster.rows, whole.raster.bands), "{path}");
    assert_eq!(lazy.data_type(), whole.raster.data_type, "{path}: data type");
    assert_eq!(lazy.geo_transform(), whole.geo_transform(), "{path}: geotransform");
    assert_eq!(lazy.nodata().map(f64::to_bits), whole.has_nodata.then_some(whole.raster.nodata.to_bits()), "{path}: nodata");
    let all = bits(&whole);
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
            let options = WindowOptions { bands: bands.clone(), overview: None };
            let ds = lazy.read_window(win, &options).unwrap();
            let got = bits(&ds);
            // One thread gives the same values as the pool.
            let single = lazy.read_window_with_threads(win, &options, 1).unwrap();
            assert_eq!(bits(&single), got, "{path}: window {win:?} bands {bands:?} on one thread");
            let mut want = Vec::new();
            for &band in bands {
                let plane = (band - 1) * w * h;
                for row in win.y..win.y + win.height {
                    let start = plane + row * w + win.x;
                    want.extend_from_slice(&all[start..start + win.width]);
                }
            }
            assert_eq!(got, want, "{path}: window {win:?} bands {bands:?}");
        }
    }
    // A window or band outside the dataset is refused, not read.
    for win in [Window::new(0, 0, 0, 3), Window::new(0, 0, 3, 0), Window::new(w - 1, 0, 2, 1), Window::new(0, h, 1, 1)] {
        assert!(lazy.read_window(win, &WindowOptions::default()).is_err(), "{path}: window {win:?}");
    }
    for band in [0, b + 1] {
        let options = WindowOptions { bands: vec![band], overview: None };
        assert!(lazy.read_window(Window::new(0, 0, 1, 1), &options).is_err(), "{path}: band {band}");
    }
    // HDF5 datasets have no overviews.
    assert!(lazy.read_window(Window::new(0, 0, 1, 1), &WindowOptions { bands: vec![1], overview: Some(0) }).is_err(), "{path}: overview");
    // The file it reads is listed (upstream also lists a PAM `.aux.xml` sidecar it applied); a
    // dataset read whole into memory lists none.
    let listed = lazy.file_list().unwrap();
    if four_d {
        assert!(listed.is_empty(), "{path}: file list {listed:?}");
    } else {
        assert_eq!(listed.first().map(String::as_str), Some(file_listed), "{path}: file list");
        assert!(listed[1..].iter().all(|f| f.ends_with(".aux.xml")), "{path}: file list {listed:?}");
    }
    // The whole read keeps the dataset's metadata.
    let read = lazy.read().unwrap();
    assert_eq!(bits(&read), all, "{path}: whole read");
    assert_eq!(read.raster.metadata, whole.raster.metadata, "{path}: metadata");
}

#[test]
fn float32_chunked_deflate_shuffle() {
    let path = file("north_up.h5");
    check(&path, &path, Some((20, 16)));
}

#[test]
fn a_subdataset_name_is_read_by_window() {
    check(&subdataset("north_up.h5", "//v"), &file("north_up.h5"), Some((20, 16)));
}

#[test]
fn big_endian_int16_with_a_fill_value() {
    let path = file("int16_fill.h5");
    check(&path, &path, Some((16, 10)));
    let lazy = LazyRaster::open(&path).unwrap();
    assert_eq!(lazy.nodata(), Some(-32768.0));
}

#[test]
fn chunks_never_written_read_as_the_fill_value() {
    let path = file("fill_chunks.h5");
    check(&path, &path, Some((16, 16)));
    let mut lazy = LazyRaster::open(&path).unwrap();
    let options = WindowOptions { bands: vec![2], overview: None };
    let ds = lazy.read_window(Window::new(0, 0, 4, 4), &options).unwrap();
    assert!(ds.raster.data.to_f64_vec().iter().all(|&v| v == -1.0));
}

/// A four-dimensional dataset is read as the whole read reads it: its first two-dimensional slice.
#[test]
fn four_dimensional_cube() {
    check(&subdataset("cube4d.h5", "//v"), &file("cube4d.h5"), Some((16, 8)));
}

#[test]
fn unchunked_and_grouped_datasets() {
    let path = file("contiguous.h5");
    // The file's first subdataset, with the container's metadata.
    check(&path, &path, None);
    check(&subdataset("contiguous.h5", "//a"), &path, None);
    check(&subdataset("contiguous.h5", "//grp/b"), &path, Some((10, 7)));
}

#[test]
fn a_file_behind_a_user_block() {
    let path = file("userblock.h5");
    check(&path, &path, Some((8, 8)));
}

/// A `.aux.xml` sidecar fills in what the file does not hold (CRS, geotransform, nodata), read by
/// window as whole.
#[test]
fn a_pam_sidecar_applies_to_windowed_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.h5");
    std::fs::copy(file("contiguous.h5"), &path).unwrap();
    let aux = r#"<PAMDataset>
  <SRS>EPSG:4326</SRS>
  <GeoTransform>10, 0.5, 0, 50, 0, -0.5</GeoTransform>
  <PAMRasterBand band="1"><NoDataValue>7</NoDataValue></PAMRasterBand>
</PAMDataset>
"#;
    std::fs::write(dir.path().join("p.h5.aux.xml"), aux).unwrap();
    let path = path.to_string_lossy().into_owned();
    for name in [path.clone(), format!("HDF5:\"{path}\"://a")] {
        check(&name, &path, None);
        let lazy = LazyRaster::open(&name).unwrap();
        assert_eq!(lazy.nodata(), Some(7.0), "{name}");
        assert_eq!(lazy.geo_transform(), [10.0, 0.5, 0.0, 50.0, 0.0, -0.5], "{name}");
        let whole = open_raster(&name).unwrap();
        assert_eq!(lazy.crs().authority(), whole.crs().authority(), "{name}");
        assert_eq!(whole.crs().authority(), Some(("EPSG", 4326)), "{name}");
    }
}

/// 16-bit floats are not read by window: the dataset is read whole, with the same values.
#[test]
fn half_floats_are_read_whole() {
    let path = file("half.h5");
    let whole = open_raster(&path).unwrap();
    let mut lazy = LazyRaster::open(&path).unwrap();
    assert!(!lazy.is_lazy());
    let w = lazy.read_window(Window::new(1, 2, 5, 6), &WindowOptions { bands: vec![2, 1], overview: None }).unwrap();
    let all = bits(&whole);
    let mut want = Vec::new();
    for band in [2, 1] {
        for row in 2..8 {
            let start = (band - 1) * 120 + row * 10 + 1;
            want.extend_from_slice(&all[start..start + 5]);
        }
    }
    assert_eq!(bits(&w), want);
}

/// An HDF5 file found by its content (named for no driver), or named by a subdataset, opens only
/// if the HDF5 driver is allowed.
#[test]
fn the_driver_allow_list_applies_to_windowed_reads() {
    let dir = tempfile::tempdir().unwrap();
    let copy = dir.path().join("x");
    std::fs::copy(file("north_up.h5"), &copy).unwrap();
    let path = copy.to_string_lossy().into_owned();
    let allowing = |drivers: &str, f: &dyn Fn() -> Result<bool, String>| {
        let option = std::collections::HashMap::from([("TERRIO_ALLOWED_DRIVERS".to_string(), Some(drivers.to_string()))]);
        terrio::config::push_scope(option);
        let out = f();
        terrio::config::pop_scope();
        out
    };
    for name in [path.clone(), format!("HDF5:\"{path}\"://v")] {
        let lazy = || LazyRaster::open(&name).map(|r| r.is_lazy()).map_err(|e| e.to_string());
        let refused = allowing("GTiff,netCDF", &lazy).unwrap_err();
        assert!(refused.contains("not allowed"), "{name}: {refused}");
        // Upstream reads by window an HDF5 file named `.h5` or by a subdataset; one found by its
        // content alone (as `x` is) is read whole.
        assert_eq!(allowing("GTiff,HDF5", &lazy), Ok(name.starts_with("HDF5:")), "{name}");
    }
}

/// The time of `f`, the median of five runs.
fn median(mut f: impl FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..5)
        .map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[2]
}

/// The window reads benchmarked on the cube `scripts/make_hdf5_window_fixtures.py --bench` writes,
/// named by `TERRIO_HDF5_BENCH`: by window (open included) against the whole read (open_raster)
/// and the same window cut from it.
#[test]
#[ignore = "benchmark: set TERRIO_HDF5_BENCH to the cube's path and run with --release"]
fn benchmark_window_reads() {
    let path = std::env::var("TERRIO_HDF5_BENCH").expect("TERRIO_HDF5_BENCH");
    let cases: [(&str, Window, Vec<usize>); 4] = [
        ("256x256, 1 band", Window::new(384, 384, 256, 256), vec![1]),
        ("1024x1024, 1 band", Window::new(0, 0, 1024, 1024), vec![25]),
        ("8x8, 50 bands", Window::new(500, 500, 8, 8), (1..=50).collect()),
        ("512x512, 10 bands", Window::new(256, 256, 512, 512), (11..=20).collect()),
    ];
    println!("| read | whole (ms) | window (ms) | speedup |");
    println!("|---|---:|---:|---:|");
    for (label, win, bands) in cases {
        let options = WindowOptions { bands: bands.clone(), overview: None };
        let mut lazy_bits = Vec::new();
        let lazy = median(|| {
            let mut r = LazyRaster::open(&path).unwrap();
            assert!(r.is_lazy());
            lazy_bits = bits(&r.read_window(win, &options).unwrap());
        });
        let mut whole_bits = Vec::new();
        let whole = median(|| {
            let ds = open_raster(&path).unwrap();
            let all = ds.raster.data.to_f64_vec();
            whole_bits.clear();
            for &band in &bands {
                for row in win.y..win.y + win.height {
                    let start = (band - 1) * 1024 * 1024 + row * 1024 + win.x;
                    whole_bits.extend(all[start..start + win.width].iter().map(|v| v.to_bits()));
                }
            }
        });
        assert_eq!(lazy_bits, whole_bits, "{label}");
        println!("| {label} | {whole:.1} | {lazy:.1} | {:.1}x |", whole / lazy);
    }
}
