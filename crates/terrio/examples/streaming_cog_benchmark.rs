// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT
//! Streams a synthetic Float32 terrain to a COG in 512-row slabs.
//! Run in release mode with the same thread count and an empty output directory for each revision.

use terrio::formats::RasterDriver;
use terrio::{DataType, GeoTiffWriter, Raster, RasterConfig, RasterDataset, RasterWriteOptions};

fn main() -> terrio::Result<()> {
    let path = std::env::args().nth(1).expect("usage: streaming_cog_benchmark <output.tif>");
    let (cols, rows) = (35_999, 31_635);
    let mut raster =
        Raster::new(RasterConfig { cols: 1, rows: 1, bands: 1, data_type: DataType::F32, nodata: -9999.0, ..Default::default() });
    (raster.cols, raster.rows) = (cols, rows);
    let header = RasterDataset::new(raster, true);
    let options = RasterWriteOptions {
        driver: Some(RasterDriver::Cog),
        compression: Some("LZW".into()),
        tile_size: Some(512),
        creation_options: vec![("OVERVIEW_RESAMPLING".into(), "CUBIC".into())],
        ..Default::default()
    };
    let mut writer = GeoTiffWriter::create(&path, &header, &options)?;
    let mut slab = vec![0.0f32; 512 * cols];
    for y0 in (0..rows).step_by(512) {
        let height = (rows - y0).min(512);
        for (y, row) in slab[..height * cols].chunks_exact_mut(cols).enumerate() {
            let y = y + y0;
            for (x, value) in row.iter_mut().enumerate() {
                *value = if (x + y / 5) % 359 < 11 { -9999.0 } else { ((x * 13 + y * 7 + (x / 32) * (y / 32)) % 8192) as f32 / 16.0 };
            }
        }
        writer.write_rows_slice(&slab[..height * cols], height, None)?;
    }
    writer.finish()
}
