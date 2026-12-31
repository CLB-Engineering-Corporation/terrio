// SPDX-FileCopyrightText: Copyright (c) 2026 William M. Katzenmeyer, P.E., C.F.M. / CLB Engineering
// SPDX-License-Identifier: MIT

//! A COG with area-matched overviews (`OVERVIEW_RESAMPLING=AREA_MATCHED`, the default overview
//! policy) written from a GeoTIFF read in strips (CLB fork). The file is the one written from the
//! raster read whole, byte for byte; see [`crate::drivers::area_matched::stream`] for how the levels
//! are computed in passes over the strips.

use super::{Inner, LazyRaster, Window, WindowOptions};
use crate::drivers::area_matched::stream::{Cascade, Counts, Lag, Ranking, Selection, Values, report};
use crate::drivers::area_matched::{AreaMatched, BandReport};
use crate::drivers::gdal_overview;
use crate::drivers::gtiff_write::{OverviewReport, OverviewReportMetadata, TiffOptions};
use crate::formats::RasterDriver;
use crate::pixel::RasterElement;
use crate::pixel::sealed::Sealed;
use crate::raster::{DataType, RasterData};
use crate::{RasterDataset, RasterWriteOptions, Result};

/// Turns the streamed writer off (`NO`), for comparisons with the whole write.
const ENV: &str = "TERRIO_AREA_MATCHED_STREAM";

/// What a streamed write needs, once it is known to apply.
struct Plan {
    header: RasterDataset,
    sizes: Vec<(usize, usize)>,
    factors: Vec<u64>,
    nodata: f64,
    replacement: f64,
    integral: bool,
    /// Whether NaN samples are counted for the report: a float band under a numeric nodata.
    count_nan: bool,
    report_names: Option<OverviewReportMetadata>,
    resampling: String,
    tile: usize,
    strip_rows: usize,
    once: bool,
}

/// The metadata a streamed write gives the file: that of the write it replaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Metadata {
    /// [`LazyRaster::write`]'s: the TIFF's own tags.
    Tags,
    /// A write of the raster [`LazyRaster::read`] reads whole (Python's `Raster.write`).
    WholeRead,
}

/// What a pass gives: a row of a band, then, once each band's rows are given, the strip.
enum Pass<'a, T> {
    Row(usize, &'a [T]),
    Strip(RasterData, usize),
}

/// One band's state through the passes.
struct Band {
    cascade: Cascade,
    base: u64,
    nan: u64,
    selections: Vec<Selection>,
}

impl LazyRaster {
    /// Writes the raster as a COG with area-matched overviews (`overview_resampling` or
    /// `OVERVIEW_RESAMPLING` `area_matched`, under the default overview policy) read in strips, in
    /// memory bounded by its width, and returns what the overviews keep; `None`, writing nothing,
    /// when that write is not one this does (it is then written as before, from the raster read
    /// whole). The file is the one the whole write gives.
    ///
    /// It applies to a local GeoTIFF read by window, without a mask, alpha band, color table or
    /// complex samples, with a nodata value, written to a COG of another path with overviews, with
    /// no `STATISTICS`, `OVERVIEWS` or `area_matched_nan_valid`. It reads the raster two to four
    /// times (more only for levels of over four million cells tied at their threshold weight).
    /// `TERRIO_AREA_MATCHED_STREAM=NO` turns it off.
    ///
    /// # Errors
    /// Those of the whole write, such as a level needing more valid cells than it has nonempty
    /// footprints, and those of reading and writing the files.
    pub fn write_area_matched_streamed(&mut self, path: &str, options: &RasterWriteOptions) -> Result<Option<OverviewReport>> {
        self.write_area_matched_with(path, options, Metadata::WholeRead)
    }

    /// [`Self::write_area_matched_streamed`] with the metadata `metadata` gives the file.
    pub(crate) fn write_area_matched_with(
        &mut self,
        path: &str,
        options: &RasterWriteOptions,
        metadata: Metadata,
    ) -> Result<Option<OverviewReport>> {
        if std::env::var(ENV).is_ok_and(|v| matches!(v.trim().to_ascii_uppercase().as_str(), "NO" | "OFF" | "FALSE" | "0")) {
            return Ok(None);
        }
        let Some((plan, written)) = self.area_matched_plan(path, options, metadata)? else { return Ok(None) };
        crate::ops::strips::with_memory_threads(|| match plan.header.raster.data_type {
            DataType::U8 => self.stream_area_matched::<u8>(path, &plan, &written),
            DataType::I8 => self.stream_area_matched::<i8>(path, &plan, &written),
            DataType::U16 => self.stream_area_matched::<u16>(path, &plan, &written),
            DataType::I16 => self.stream_area_matched::<i16>(path, &plan, &written),
            DataType::U32 => self.stream_area_matched::<u32>(path, &plan, &written),
            DataType::I32 => self.stream_area_matched::<i32>(path, &plan, &written),
            DataType::U64 => self.stream_area_matched::<u64>(path, &plan, &written),
            DataType::I64 => self.stream_area_matched::<i64>(path, &plan, &written),
            DataType::F32 => self.stream_area_matched::<f32>(path, &plan, &written),
            DataType::F64 => self.stream_area_matched::<f64>(path, &plan, &written),
        })
    }

    /// The plan of a streamed write, with the options as given, or `None` when it does not apply.
    fn area_matched_plan(
        &mut self,
        path: &str,
        options: &RasterWriteOptions,
        metadata: Metadata,
    ) -> Result<Option<(Plan, RasterWriteOptions)>> {
        let driver = options.driver.or_else(|| RasterDriver::for_extension(path));
        let co = |key: &str| options.creation_options.iter().rev().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| v.as_str());
        if driver != Some(RasterDriver::Cog)
            || options.mask.is_some()
            || !options.overview_data.is_empty()
            || options.area_matched_nan_valid
            || co("OVERVIEWS").is_some()
            || co("STATISTICS").is_some_and(crate::config::is_yes)
            || self.has_mask()
            || self.is_complex()
            || !matches!(&self.inner, Inner::Tiff(t) if t.file.is_some())
            || crate::ops::strips::overwrites(path, &self.input_paths()?)
        {
            return Ok(None);
        }
        let mut header = self.header();
        match metadata {
            // What [`LazyRaster::write_to`] writes the rows it reads with.
            Metadata::Tags => {
                if let Inner::Tiff(t) = &self.inner {
                    header.raster.crs = t.tags.crs_info();
                    header.raster.metadata = t.tags.metadata.clone();
                    header.band_metadata = t.tags.band_properties.clone();
                    header.color_table = t.tags.color_table.clone();
                    header.gcps = t.tags.gcps.clone();
                }
            }
            // What [`LazyRaster::read`] gives, as a window of it does.
            Metadata::WholeRead => {
                let probe = self.read_window(Window::new(0, 0, 1, 1), &WindowOptions::default())?;
                header.raster.crs = probe.raster.crs;
                header.raster.metadata = probe.raster.metadata;
                header.metadata_domains = probe.metadata_domains;
                header.band_metadata = probe.band_metadata;
                header.color_table = probe.color_table;
                header.gcps = probe.gcps;
            }
        }
        let inherited = options.inherited_from(&header, driver);
        let alpha = inherited.band_metadata.iter().any(|b| b.color_interp.as_deref().is_some_and(|c| c.eq_ignore_ascii_case("alpha")));
        if !header.color_table.is_empty() || !inherited.color_table.is_empty() || alpha {
            return Ok(None);
        }
        let Some(opts) = TiffOptions::from_write_options(options, true, crate::dataset::tiff_nodata(&header))? else { return Ok(None) };
        let (Some(AreaMatched::Mean), None, true, None, false, false, Some(nodata)) = (
            opts.cog_area_matched,
            opts.area_matched,
            opts.gdal_overviews,
            opts.source_overviews.as_ref(),
            opts.alpha,
            opts.no_overviews,
            opts.nodata,
        ) else {
            return Ok(None);
        };
        let (cols, rows, bands) = (header.raster.cols, header.raster.rows, header.raster.bands);
        let tile = opts.tile_size.unwrap_or(512) as usize;
        let sizes = gdal_overview::cog_sizes(cols, rows, tile, opts.overview_count);
        if sizes.is_empty() || cols == 0 || rows == 0 || bands == 0 {
            return Ok(None);
        }
        let data_type = header.raster.data_type;
        let value_size = data_type.size_bytes();
        let block = crate::ops::strips::bounded_alignment(cols, bands, value_size, self.row_alignment());
        let strip_rows = crate::ops::strips::strip_rows_of_blocks(cols, bands, value_size, block, None);
        let float = matches!(data_type, DataType::F32 | DataType::F64);
        let plan = Plan {
            factors: (1..=sizes.len() as u32).map(|k| 1u64 << k.min(63)).collect(),
            sizes,
            nodata,
            replacement: gdal_overview::replacement_value(data_type, nodata),
            integral: !float,
            count_nan: float && !nodata.is_nan(),
            report_names: opts.report_metadata.clone(),
            resampling: opts.cog_resampling_name.clone().unwrap_or_else(|| "AREA_MATCHED".into()),
            tile,
            strip_rows,
            once: block.is_some(),
            header,
        };
        Ok(Some((plan, options.clone())))
    }

    /// Reads the raster in strips, giving `f` each row of each band, then the strip.
    fn area_matched_pass<T: RasterElement + PartialOrd>(
        &mut self,
        plan: &Plan,
        mut f: impl FnMut(Pass<'_, T>) -> Result<()>,
    ) -> Result<()> {
        let (cols, rows, bands) = (plan.header.raster.cols, plan.header.raster.rows, plan.header.raster.bands);
        let read = WindowOptions::default();
        for y in (0..rows).step_by(plan.strip_rows) {
            let h = plan.strip_rows.min(rows - y);
            let window = Window::new(0, y, cols, h);
            let mut pixels = || self.read_window(window, &read);
            let data = if plan.once { crate::block_cache::read_once(pixels) } else { pixels() }?.raster.data;
            let values =
                <T as Sealed>::slice(&data).ok_or_else(|| crate::Error::InvalidData("a strip is not of the raster's data type".into()))?;
            for b in 0..bands {
                for r in 0..h {
                    let start = (b * h + r) * cols;
                    f(Pass::Row(b, &values[start..start + cols]))?;
                }
            }
            f(Pass::Strip(data, h))?;
        }
        Ok(())
    }

    fn stream_area_matched<T: RasterElement + PartialOrd>(
        &mut self,
        path: &str,
        plan: &Plan,
        written: &RasterWriteOptions,
    ) -> Result<Option<OverviewReport>> {
        let (cols, rows, nbands) = (plan.header.raster.cols, plan.header.raster.rows, plan.header.raster.bands);
        let values = Values::<T>::new(plan.nodata, plan.replacement, plan.integral);
        let pixels = (cols * rows) as u128;
        let n_levels = plan.sizes.len();
        let new_bands = || -> Result<Vec<Band>> {
            (0..nbands)
                .map(|_| Ok(Band { cascade: Cascade::new((cols, rows), &plan.sizes)?, base: 0, nan: 0, selections: Vec::new() }))
                .collect()
        };

        // Pass 1: each level's weights, the valid and NaN samples.
        let mut bands = new_bands()?;
        let mut counts: Vec<Vec<Counts>> = (0..nbands).map(|_| (0..n_levels).map(|_| Counts::default()).collect()).collect();
        self.area_matched_pass::<T>(plan, |event| {
            let Pass::Row(b, samples) = event else { return Ok(()) };
            {
                let band = &mut bands[b];
                band.base += samples.iter().filter(|v| values.valid(**v)).count() as u64;
                if plan.count_nan {
                    band.nan += samples.iter().filter(|v| v.to_f64().is_nan()).count() as u64;
                }
                let c = &mut counts[b];
                band.cascade.feed(|x| values.valid(samples[x]).then(|| samples[x].to_f64()), &mut |k, _, cells| {
                    c[k].add(cells);
                    Ok(())
                })
            }
        })?;
        for (band, counts) in bands.iter_mut().zip(&counts) {
            for (k, &(w, h)) in plan.sizes.iter().enumerate() {
                if counts[k].nan_sum {
                    // An undefined sum (opposite infinities): the whole write refuses it when the
                    // cell is kept, before writing anything. Left to it.
                    return Ok(None);
                }
                band.selections.push(Selection::new(&counts[k], band.base, pixels, (w * h) as u128, plan.factors[k])?);
            }
        }
        drop(counts);

        // Ranking passes: the cutoff key of each level whose ties are only partly kept.
        let mut rankings: Vec<Vec<Option<Ranking>>> = bands
            .iter()
            .map(|band| band.selections.iter().zip(&plan.sizes).map(|(s, &(w, _))| s.ranks().then(|| Ranking::new(s.clone(), w))).collect())
            .collect();
        while rankings.iter().flatten().any(Option::is_some) {
            let mut cascades = new_bands()?;
            self.area_matched_pass::<T>(plan, |event| {
                let Pass::Row(b, samples) = event else { return Ok(()) };
                let r = &mut rankings[b];
                cascades[b].cascade.feed(|x| values.valid(samples[x]).then(|| samples[x].to_f64()), &mut |k, y, cells| {
                    r[k].as_mut().map_or(Ok(()), |rk| rk.push(y, cells))
                })
            })?;
            for (band, ranked) in bands.iter_mut().zip(&mut rankings) {
                for (k, slot) in ranked.iter_mut().enumerate() {
                    if let Some(rk) = slot
                        && rk.end_pass()?
                    {
                        band.selections[k] = rk.selection.clone();
                        *slot = None;
                    }
                }
            }
        }

        let reports: Vec<BandReport> = bands.iter().map(|b| report(&b.selections, b.base, (cols, rows), &plan.sizes)).collect();
        let measured = OverviewReport {
            method: "area_matched".into(),
            factors: plan.factors.iter().map(|f| *f as usize).collect(),
            area_ratios: reports.iter().map(|r| r.area_ratios.clone()).collect(),
            base_valid_pixels: reports.iter().map(|r| r.base_valid).collect(),
            nan_pixels: bands.iter().map(|b| b.nan).collect(),
        };

        // The options of the file: its levels copied in rows, with what the whole write records
        // of them (the resampling, each band's report, the report under the caller's names).
        let mut options = written.clone();
        options.overview_resampling = None;
        options.creation_options.retain(|(k, _)| !k.eq_ignore_ascii_case("OVERVIEW_RESAMPLING") && !k.eq_ignore_ascii_case("RESAMPLING"));
        options.overviews.clear();
        options.overview_report_metadata = None;
        if let Some(names) = &plan.report_names {
            options.metadata.extend(measured.default_domain_items(names));
        }
        let mut band_metadata =
            if written.band_metadata.is_empty() { plan.header.band_metadata.clone() } else { written.band_metadata.clone() };
        band_metadata.resize(nbands.max(band_metadata.len()), crate::BandMetadata::default());
        for (b, report) in band_metadata.iter_mut().zip(&reports) {
            let items = report.items();
            b.items.retain(|(k, _)| !items.iter().any(|(name, _)| k == name));
            b.items.extend(items);
        }
        options.band_metadata = band_metadata;
        let copy =
            crate::ops::strips::OverviewCopy { sizes: plan.sizes.clone(), resampling: Some(plan.resampling.clone()), whole_source: None };
        let options = copy.options(&options);

        // The last pass: the full resolution, and each level's rows as they are complete.
        let mut out = crate::ops::strips::StripWriter::create_copying(&plan.header, path, &options, false, Some(&copy), 1)?;
        let mut cascades = new_bands()?;
        let mut lags: Vec<Vec<Lag>> = (0..nbands).map(|_| (0..n_levels).map(|_| Lag::default()).collect()).collect();
        // Per level, per band, the rows not yet written, and how many.
        let mut pending: Vec<(Vec<Vec<T>>, usize)> = (0..n_levels).map(|_| ((0..nbands).map(|_| Vec::new()).collect(), 0)).collect();
        let selections: Vec<Vec<Selection>> = bands.iter().map(|b| b.selections.clone()).collect();
        // Writes each level's complete rows of tiles (all its rows left, `all`).
        let flush = |out: &mut crate::ops::strips::StripWriter, pending: &mut [(Vec<Vec<T>>, usize)], all: bool| -> Result<()> {
            for (k, (rows_of, n)) in pending.iter_mut().enumerate() {
                let w = plan.sizes[k].0;
                while *n >= plan.tile || (all && *n > 0) {
                    let take = (*n).min(plan.tile);
                    let mut data = Vec::with_capacity(take * w * rows_of.len());
                    for band_rows in rows_of.iter_mut() {
                        data.extend(band_rows.drain(..take * w));
                    }
                    out.write_level(k + 1, <T as Sealed>::wrap(data), take, None)?;
                    *n -= take;
                }
            }
            Ok(())
        };
        self.area_matched_pass::<T>(plan, |event| match event {
            Pass::Row(b, samples) => {
                let (lag, sel, pend) = (&mut lags[b], &selections[b], &mut pending);
                cascades[b].cascade.feed(|x| values.valid(samples[x]).then(|| samples[x].to_f64()), &mut |k, y, cells| {
                    lag[k].push(y, cells, &mut |y, up, row, down| {
                        pend[k].0[b].extend(values.row(&sel[k], y, (up, row, down))?);
                        if b == 0 {
                            pend[k].1 += 1;
                        }
                        Ok(())
                    })
                })
            }
            Pass::Strip(data, h) => {
                out.write(data, h)?;
                flush(&mut out, &mut pending, false)
            }
        })?;
        for b in 0..nbands {
            for k in 0..n_levels {
                let (sel, pend) = (&selections[b][k], &mut pending);
                lags[b][k].finish(&mut |y, up, row, down| {
                    pend[k].0[b].extend(values.row(sel, y, (up, row, down))?);
                    if b == 0 {
                        pend[k].1 += 1;
                    }
                    Ok(())
                })?;
            }
        }
        flush(&mut out, &mut pending, true)?;
        out.finish()?;
        Ok(Some(measured))
    }
}

#[cfg(test)]
mod tests {
    use crate::drivers::gtiff_write::OverviewReportMetadata;
    use crate::formats::RasterDriver;
    use crate::raster::{DataType, RasterData};
    use crate::{RasterDataset, RasterWriteOptions};

    fn dataset(cols: usize, rows: usize, bands: usize, data: RasterData, nodata: f64) -> RasterDataset {
        let cfg = crate::raster::RasterConfig {
            cols,
            rows,
            bands,
            nodata,
            data_type: data.data_type(),
            crs: crate::raster::CrsInfo::from_epsg(3857),
            metadata: vec![("SOURCE".into(), "test".into())],
            ..Default::default()
        };
        let raster = crate::pixel::raster_from_data(cfg, data).unwrap();
        let mut ds = RasterDataset::with_driver(raster, RasterDriver::GTiff, true);
        ds.set_geo_transform([-10_000_000.0, 4.77, 0.0, 3_500_000.0, 0.0, -4.77]);
        ds
    }

    /// A ragged wet extent with NaN, nodata and a few equal values (ties), per sample index.
    fn ragged(i: usize, cols: usize, seed: u64) -> f64 {
        let mut x = (i as u64 ^ seed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 31;
        let (c, r) = ((i % cols) as f64, (i / cols) as f64);
        let v = (c * 0.021).sin() + (r * 0.017).cos() + (x % 1000) as f64 / 3000.0;
        if v < 0.55 {
            f64::NAN
        } else if x.is_multiple_of(5) {
            2.5
        } else {
            v * 3.0
        }
    }

    fn options(tile: u32, extra: &[(&str, &str)]) -> RasterWriteOptions {
        RasterWriteOptions {
            driver: Some(RasterDriver::Cog),
            compression: Some("DEFLATE".into()),
            tile_size: Some(tile),
            overview_resampling: Some("area_matched".into()),
            overviews: vec![2, 4, 8, 16, 32, 64],
            creation_options: extra.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            ..Default::default()
        }
    }

    /// The streamed COG is the file the whole write gives, byte for byte, with the same report,
    /// from a GeoTIFF source in strips or tiles.
    fn same_as_whole(ds: &RasterDataset, options: &RasterWriteOptions, tiled_source: bool) {
        let dir = tempfile::tempdir().unwrap();
        let path = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
        let source = RasterWriteOptions {
            driver: Some(RasterDriver::GTiff),
            compression: Some("DEFLATE".into()),
            tile_size: tiled_source.then_some(256),
            ..Default::default()
        };
        crate::write_raster_dataset(ds, &path("source.tif"), &source).unwrap();
        let whole = crate::open_raster_lazy(&path("source.tif")).unwrap().read().unwrap();
        let expected = crate::write_raster_dataset_with_report(&whole, &path("whole.tif"), options).unwrap();
        let mut lazy = crate::open_raster_lazy(&path("source.tif")).unwrap();
        let report = lazy.write_area_matched_streamed(&path("streamed.tif"), options).unwrap().expect("written in strips");
        assert_eq!(Some(report), expected);
        let (a, b) = (std::fs::read(path("whole.tif")).unwrap(), std::fs::read(path("streamed.tif")).unwrap());
        if a != b
            && let Ok(keep) = std::env::var("TERRIO_TEST_KEEP_DIFF")
        {
            let n = std::sync::atomic::AtomicUsize::new(0);
            static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let i = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + n.into_inner();
            std::fs::create_dir_all(&keep).unwrap();
            std::fs::write(format!("{keep}/{i}-whole.tif"), &a).unwrap();
            std::fs::write(format!("{keep}/{i}-streamed.tif"), &b).unwrap();
        }
        assert!(a == b, "the streamed COG differs from the whole write ({} and {} bytes)", a.len(), b.len());
        // `LazyRaster::write` streams it too, to the file it wrote whole: the rows with the TIFF's tags.
        let mut lazy = crate::open_raster_lazy(&path("source.tif")).unwrap();
        let mut tagged = whole.clone();
        if let super::Inner::Tiff(t) = &lazy.inner {
            tagged.raster.crs = t.tags.crs_info();
            tagged.raster.metadata = t.tags.metadata.clone();
            tagged.band_metadata = t.tags.band_properties.clone();
            tagged.color_table = t.tags.color_table.clone();
            tagged.gcps = t.tags.gcps.clone();
        }
        crate::write_raster_dataset(&tagged, &path("tagged.tif"), options).unwrap();
        lazy.write(&path("written.tif"), options).unwrap();
        assert!(std::fs::read(path("written.tif")).unwrap() == std::fs::read(path("tagged.tif")).unwrap());
    }

    fn f32_band(cols: usize, rows: usize, bands: usize, nodata: f64) -> RasterDataset {
        let values = (0..cols * rows * bands)
            .map(|i| {
                let v = ragged(i % (cols * rows), cols, (i / (cols * rows)) as u64 + 1);
                if v.is_nan() && !nodata.is_nan() && i % 3 == 0 { nodata as f32 } else { v as f32 }
            })
            .collect();
        dataset(cols, rows, bands, RasterData::F32(values), nodata)
    }

    #[test]
    fn float_cogs_streamed_are_the_whole_writes() {
        for tiled in [false, true] {
            same_as_whole(&f32_band(1200, 900, 1, -9999.0), &options(256, &[]), tiled);
        }
        // Odd sizes: GDAL's COG levels rounded down, footprints of 2 or 3.
        same_as_whole(&f32_band(1033, 777, 1, -9999.0), &options(128, &[]), false);
        // A NaN nodata, two bands, a tile of 512 (one level).
        same_as_whole(&f32_band(700, 530, 2, f64::NAN), &options(512, &[]), false);
        // OVERVIEW_COUNT, BLOCKSIZE and the report under names of the default domain.
        let mut named = options(256, &[("OVERVIEW_COUNT", "2"), ("BLOCKSIZE", "128")]);
        named.overview_report_metadata =
            Some(OverviewReportMetadata { area_ratios: Some("AREA_RATIOS".into()), base_valid_pixels: Some("BASE_VALID".into()) });
        same_as_whole(&f32_band(1200, 900, 1, -9999.0), &named, false);
        let f64s = f32_band(640, 640, 1, -9999.0);
        let data = RasterData::F64(f64s.raster.data.to_f64_vec());
        same_as_whole(&dataset(640, 640, 1, data, -9999.0), &options(128, &[]), true);
    }

    #[test]
    fn integer_cogs_streamed_are_the_whole_writes() {
        let (cols, rows) = (900, 650);
        let u8s: Vec<u8> = (0..cols * rows * 3)
            .map(|i| {
                let v = ragged(i % (cols * rows), cols, (i / (cols * rows)) as u64);
                if v.is_nan() { 0 } else { (v * 40.0) as u8 }
            })
            .collect();
        same_as_whole(&dataset(cols, rows, 3, RasterData::U8(u8s), 0.0), &options(256, &[]), true);
        let i16s: Vec<i16> =
            (0..cols * rows).map(|i| ragged(i, cols, 9)).map(|v| if v.is_nan() { -32768 } else { (v * 900.0) as i16 - 2000 }).collect();
        same_as_whole(&dataset(cols, rows, 1, RasterData::I16(i16s), -32768.0), &options(128, &[]), false);
    }

    #[test]
    fn empty_and_uniform_bands_streamed_are_the_whole_writes() {
        let (cols, rows) = (600, 600);
        same_as_whole(&dataset(cols, rows, 1, RasterData::F32(vec![-9999.0; cols * rows]), -9999.0), &options(128, &[]), false);
        same_as_whole(&dataset(cols, rows, 1, RasterData::F32(vec![1.25; cols * rows]), -9999.0), &options(128, &[]), false);
    }

    /// Many cells tied at the threshold weight (more than tests collect at once): the cutoff is
    /// narrowed by histograms over more passes, to the same file.
    #[test]
    fn many_ties_streamed_are_the_whole_write() {
        let (cols, rows) = (1500, 1300);
        let values: Vec<f32> =
            (0..cols * rows).map(|i| if (i % cols) * 3 % 11 == 0 || (i / cols) % 13 == 0 { -9999.0 } else { 1.5 }).collect();
        same_as_whole(&dataset(cols, rows, 1, RasterData::F32(values), -9999.0), &options(512, &[]), false);
    }

    /// Writes it does not stream are left to the whole write.
    #[test]
    fn other_writes_are_not_streamed() {
        let dir = tempfile::tempdir().unwrap();
        let path = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
        crate::write_raster_dataset(&f32_band(600, 600, 1, -9999.0), &path("s.tif"), &Default::default()).unwrap();
        let mut lazy = crate::open_raster_lazy(&path("s.tif")).unwrap();
        let mut not = |o: RasterWriteOptions| assert!(lazy.write_area_matched_streamed(&path("o.tif"), &o).unwrap().is_none());
        not(RasterWriteOptions { overview_resampling: Some("average".into()), ..options(128, &[]) });
        not(options(128, &[("COG_OVERVIEW_POLICY", "SOURCE")]));
        not(options(128, &[("STATISTICS", "YES")]));
        not(RasterWriteOptions { driver: Some(RasterDriver::GTiff), ..options(128, &[]) });
        not(options(1024, &[]));
        assert!(!std::path::Path::new(&path("o.tif")).exists());
        let _ = DataType::F32;
    }
}
