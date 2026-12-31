// SPDX-FileCopyrightText: Copyright (c) 2026 William M. Katzenmeyer, P.E., C.F.M. / CLB Engineering
// SPDX-License-Identifier: MIT

//! CLB fork: COGs with area-matched overviews written from a GeoTIFF read in strips.

use terrio::RasterWriteOptions;
use terrio::formats::RasterDriver;

fn fixture(name: &str) -> String {
    format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn checksums(values: &[f64]) -> (u64, u64, u64) {
    let valid = values.iter().filter(|v| **v != 0.0).count() as u64;
    let sum = values.iter().map(|v| *v as u64).sum();
    let weighted = values.iter().enumerate().map(|(i, v)| *v as u64 * (i as u64 % 65521 + 1)).sum();
    (valid, sum, weighted)
}

/// The clb-fim-webmap hillshade intermediate, as GDAL writes it (sparse tiles, DEFLATE with
/// predictor 2, BigTIFF), reads as GDAL decodes it and is written as a COG with area-matched
/// overviews (`PREDICTOR=YES`, as the site's terrain COGs are), in strips, to the file the whole
/// write gives. Production's terrio 0.5.0 build refused such files ("corrupt deflate stream").
#[test]
fn sparse_predictor2_deflate_bigtiff_reads_and_writes_an_area_matched_cog() {
    let source = fixture("sparse_deflate_predictor2_u8_bigtiff.tif");
    let mut lazy = terrio::open_raster_lazy(&source).unwrap();
    let whole = lazy.read().unwrap();
    assert_eq!((whole.raster.cols, whole.raster.rows), (1100, 900));
    assert_eq!(checksums(&whole.raster.data.to_f64_vec()), (400_312, 51_087_133, 1_667_346_607_976));

    let dir = tempfile::tempdir().unwrap();
    let path = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
    let options = RasterWriteOptions {
        driver: Some(RasterDriver::Cog),
        compression: Some("DEFLATE".into()),
        tile_size: Some(256),
        overview_resampling: Some("area_matched".into()),
        creation_options: vec![("PREDICTOR".into(), "YES".into())],
        ..Default::default()
    };
    let report = lazy.write_area_matched_streamed(&path("streamed.tif"), &options).unwrap().expect("written in strips");
    assert_eq!(report.base_valid_pixels, vec![400_312]);
    let expected = terrio::write_raster_dataset_with_report(&whole, &path("whole.tif"), &options).unwrap();
    assert_eq!(Some(report), expected);
    assert!(std::fs::read(path("streamed.tif")).unwrap() == std::fs::read(path("whole.tif")).unwrap());

    let validation = terrio::validate_cog(&path("streamed.tif"), true).unwrap();
    assert!(validation.is_valid, "{:?} {:?}", validation.errors, validation.warnings);
    let mut cog = terrio::open_raster_lazy(&path("streamed.tif")).unwrap();
    assert_eq!(cog.overviews(), vec![(550, 450), (275, 225), (137, 112)]);
    assert_eq!(checksums(&cog.read().unwrap().raster.data.to_f64_vec()), (400_312, 51_087_133, 1_667_346_607_976));
}
