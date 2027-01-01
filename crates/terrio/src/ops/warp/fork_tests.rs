// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 CLB Engineering Corporation
// SPDX-License-Identifier: MIT

//! CLB fork: tests of the fork's warp code (several sources streamed in chunks, the fast
//! bilinear and cubic paths, far sample points), kept apart from upstream's `tests.rs`.

use super::tests::{KEEP_PLANES_LOCK, keeping_planes, raster, typed_raster};
use super::*;

/// The chunks of later sources wait for the chunks of earlier sources they overlap; of the
/// chunks that may run, the topmost runs first.
#[test]
fn chunks_are_ordered_source_by_source_where_they_overlap() {
    let chunk = |dx, dy, dw, dh| Chunk { dx, dy, dw, dh, sx: 0, sy: 0, sw: 1, sh: 1, raw_w: 1.0, raw_h: 1.0, frame: None };
    // Source 0 in two tall halves, source 1 in four rows, source 2 one chunk over the bottom.
    let s0 = [chunk(0, 0, 5, 20), chunk(5, 0, 5, 20)];
    let s1 = [chunk(0, 0, 10, 5), chunk(0, 5, 10, 5), chunk(0, 10, 10, 5), chunk(0, 15, 10, 5)];
    let s2 = [chunk(2, 12, 3, 8)];
    let order = chunk_order(&[&s0, &s1, &s2]);
    assert_eq!(order, vec![(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (1, 3), (2, 0)]);
    // A later source's chunk above an earlier one's runs first when they don't overlap.
    let t0 = [chunk(0, 10, 10, 10)];
    let t1 = [chunk(0, 0, 10, 10), chunk(0, 10, 10, 10)];
    assert_eq!(chunk_order(&[&t0, &t1]), vec![(1, 0), (0, 0), (1, 1)]);
}

/// A sample point far outside the window (as `floor_i` saturates a huge or infinite
/// coordinate) reads no tap and overflows no index: the bilinear and cubic kernels find no
/// value there rather than panicking on the overflow (debug) or reading another row (release).
#[test]
fn far_sample_points_overflow_no_index() {
    let values: Vec<f32> = (0..23 * 17).map(|i| i as f32).collect();
    let bands = [values.as_slice()];
    let valid = vec![None];
    let src = SrcData { bands: &bands, valid: &valid, density: None, alpha_valid: None, shared_valid: None, width: 23, origin: (0, 0) };
    let c = Chunk { dx: 0, dy: 0, dw: 1, dh: 1, sx: 0, sy: 0, sw: 23, sh: 17, raw_w: 23.0, raw_h: 17.0, frame: None };
    let k = Kernel::new(&src, c, 1.0, 1.0, Resampling::Cubic);
    for v in [1e300, f64::MAX, f64::INFINITY, f64::NEG_INFINITY, -1e300, 1e19, -1e19] {
        for (x, y) in [(v, 5.5), (5.5, v), (v, v)] {
            assert_eq!(k.bilinear(0, x, y), None, "bilinear at ({x}, {y})");
            assert_eq!(k.cubic(0, x, y), None, "cubic at ({x}, {y})");
        }
    }
}

/// The fast paths (rows sharing one kernel, unmasked kernels, the lean loop) give the plain
/// path's values bit for bit (the CLB fork's footprint-elision parity cases, kept on
/// upstream's fast paths): UTM to Web Mercator and to geographic, finer, as fine and coarser
/// output grids (the last on the general kernel), both kernel versions, Float32 and Byte
/// sources with nodata holes (masked taps at their edges), NaN, signalling NaN, -0.0 and step
/// edges whose cubic overshoot a Byte output clamps, on one thread and on many.
#[test]
fn fast_bilinear_and_cubic_warps_keep_every_bit() {
    let snan = f32::from_bits(0x7f80_0001);
    let value = |c: usize, r: usize| -> f64 {
        match (c * 7 + r * 13) % 211 {
            0 => -9999.0,
            1 => f64::NAN,
            2 => snan as f64,
            3 => -0.0,
            _ if (c / 40 + r / 40).is_multiple_of(2) => 250.0,
            _ => ((c * 31 + r * 17) % 97) as f64 * 0.37,
        }
    };
    let gt = [447_090.0, 10.0, 0.0, 6_022_390.0, 0.0, -10.0];
    let mut f32_src = raster(1100, 260, gt, 32633, value);
    // `raster` stores values through f64: put the signalling NaNs' bits back.
    if let RasterData::F32(v) = &mut f32_src.raster.data {
        for (i, x) in v.iter_mut().enumerate() {
            if (i % 1100 * 7 + i / 1100 * 13) % 211 == 2 {
                *x = snan;
            }
        }
    }
    f32_src.has_nodata = true;
    let mut u8_src = typed_raster(DataType::U8, 1100, 260, gt, 32633, |c, r| {
        let v = value(c, r);
        if v == -9999.0 {
            0.0
        } else if v.is_nan() {
            7.0
        } else {
            v.clamp(0.0, 255.0).round()
        }
    });
    u8_src.raster.nodata = 0.0;
    u8_src.has_nodata = true;
    let mut checked = 0;
    for (src, out_type) in [(&f32_src, None), (&u8_src, None), (&f32_src, Some(DataType::U8))] {
        for epsg in [3857, 4326] {
            let dst = SpatialRef::from_epsg(epsg).unwrap();
            let native = suggested_grid(1100, 260, gt, &SpatialRef::from_epsg(32633).unwrap(), &dst).unwrap().0;
            for zoom in [0.5, 1.0, 3.0] {
                for (version, resampling) in [KernelVersion::Gdal312, KernelVersion::Gdal313]
                    .into_iter()
                    .flat_map(|v| [Resampling::Bilinear, Resampling::Cubic].map(|r| (v, r)))
                {
                    let o = WarpOptions {
                        dst_srs: Some(dst.clone()),
                        resolution: Some((native[1] * zoom, -native[5] * zoom)),
                        resampling,
                        kernel_version: version,
                        output_type: out_type,
                        grid_invariant: true,
                        ..Default::default()
                    };
                    let (plain, fast) = warp_plain_and_fast(src, &o);
                    let what = format!("{:?} to {epsg} x{zoom} {version:?} {resampling:?} {out_type:?}", src.raster.data_type);
                    assert_eq!(value_bits(&plain.raster.data), value_bits(&fast.raster.data), "{what}");
                    assert_eq!(plain.geo_transform(), fast.geo_transform(), "{what}");
                    if zoom == 1.0 && resampling == Resampling::Cubic {
                        let serial = crate::par::with_max_threads(Some(1), || warp(&[src], &o)).unwrap();
                        assert_eq!(value_bits(&serial.raster.data), value_bits(&fast.raster.data), "{what}, one thread");
                    }
                    checked += plain.raster.data.len();
                }
            }
        }
    }
    assert!(checked > 10_000_000, "{checked}");
}

/// Near the pole: the fast paths keep every bit of a polar stereographic source warped to
/// geographic and back, where footprints change fastest and lines of corners bend.
#[test]
fn fast_warps_keep_every_bit_near_the_pole() {
    let polar_gt = [-1_200_000.0, 4000.0, 0.0, 1_200_000.0, 0.0, -4000.0];
    let polar = raster(600, 600, polar_gt, 3413, |c, r| ((c * 3 + r * 5) % 251) as f64 - 0.5);
    let geographic = raster(720, 80, [-180.0, 0.5, 0.0, 90.0, 0.0, -0.5], 4326, |c, r| (c % 37 + r) as f64 * 0.75);
    for (src, epsg) in [(&polar, 4326), (&geographic, 3413)] {
        for resampling in [Resampling::Bilinear, Resampling::Cubic] {
            for version in [KernelVersion::Gdal312, KernelVersion::Gdal313] {
                let o = WarpOptions {
                    dst_srs: Some(SpatialRef::from_epsg(epsg).unwrap()),
                    resampling,
                    kernel_version: version,
                    grid_invariant: true,
                    ..Default::default()
                };
                let (plain, fast) = warp_plain_and_fast(src, &o);
                assert_eq!(value_bits(&plain.raster.data), value_bits(&fast.raster.data), "to {epsg} {resampling:?} {version:?}");
            }
        }
    }
}

/// Reference: GDAL 3.13 dataset masks apply to every source band before compositing.
#[test]
fn masked_multi_source_rows_match_whole_warp_off_grid_and_across_slabs() {
    let dir = tempfile::tempdir().unwrap();
    for band_count in [1, 2] {
        let mut sources = [
            raster(31, 27, [500000.0, 30.0, 0.0, 4000000.0, 0.0, -30.0], 32610, |c, r| (c + r * 31) as f64 + 1.0),
            raster(31, 27, [500015.0, 30.0, 0.0, 3999985.0, 0.0, -30.0], 32610, |c, r| 2000.0 + (c + r * 31) as f64),
        ];
        if band_count == 2 {
            for ds in &mut sources {
                let mut first = ds.raster.data.to_f64_vec();
                let second: Vec<f64> = first.iter().enumerate().map(|(i, v)| if i % 11 == 0 { -8888.0 } else { *v + 10000.0 }).collect();
                for (i, value) in first.iter_mut().enumerate() {
                    if i % 7 == 0 {
                        *value = -9999.0;
                    }
                }
                first.extend(second);
                ds.raster.bands = 2;
                ds.raster.data_type = DataType::F64;
                ds.raster.data = RasterData::F64(first);
            }
        }
        let paths: Vec<String> = sources
            .iter()
            .enumerate()
            .map(|(k, ds)| {
                let path = dir.path().join(format!("masked{k}.tif")).to_str().unwrap().to_string();
                let mask = (0..31 * 27).map(|i| if (i % 31 + i / 31 + k) % 5 < 2 { 0 } else { 255 }).collect();
                crate::write_raster_dataset(ds, &path, &crate::RasterWriteOptions { mask: Some(mask), ..Default::default() }).unwrap();
                path
            })
            .collect();
        for unified in [false, true] {
            for output_type in [DataType::F64, DataType::F32, DataType::U8, DataType::I16] {
                for count in [1, 2] {
                    for resampling in [Resampling::Nearest, Resampling::Bilinear, Resampling::Cubic, Resampling::Average] {
                        for memory_limit in [64.0 * 1024.0 * 1024.0, 2000.0, 500.0] {
                            let o = WarpOptions {
                                resampling,
                                memory_limit,
                                src_nodata: Nodata::Values(vec![-9999.0, -8888.0]),
                                unified_src_nodata: Some(unified),
                                output_type: Some(output_type),
                                dst_nodata: Nodata::Values(vec![128.0]),
                                ..Default::default()
                            };
                            let expected = warp_paths(&paths[..count], &o).unwrap();
                            for slab in [1, 7, 100] {
                                let mut lazy: Vec<_> = paths[..count].iter().map(|p| crate::open_raster_lazy(p).unwrap()).collect();
                                let mut refs: Vec<&mut (dyn WarpSource + Send)> =
                                    lazy.iter_mut().map(|s| s as &mut (dyn WarpSource + Send)).collect();
                                let actual = with_row_warp(&mut refs, &o, true, |rows| {
                                    let mut values = vec![Vec::new(); band_count];
                                    while rows.done_rows() < rows.height() {
                                        let before = rows.done_rows();
                                        let target = (before + slab).min(rows.height());
                                        rows.advance(target, &mut |data, n| {
                                            let pixels = data.to_f64_vec();
                                            let band_pixels = n * expected.raster.cols;
                                            for (band, out) in values.iter_mut().enumerate() {
                                                out.extend_from_slice(&pixels[band * band_pixels..(band + 1) * band_pixels]);
                                            }
                                            Ok(())
                                        })?;
                                        assert_eq!(rows.done_rows(), target, "advance must respect requested slab");
                                    }
                                    Ok(values.into_iter().flatten().collect::<Vec<_>>())
                                })
                                .unwrap();
                                assert_eq!(
                                    actual,
                                    expected.raster.data.to_f64_vec(),
                                    "bands={band_count} sources={count} unified={unified} type={output_type:?} {resampling:?} memory={memory_limit} slab={slab}"
                                );
                                assert!(actual.contains(&128.0));
                                assert!(actual.iter().any(|v| *v != 128.0));
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn row_warp_fills_untouched_rows_only_to_requested_limit() {
    let ds = raster(4, 4, [0.0, 1.0, 0.0, 4.0, 0.0, -1.0], 3857, |_, _| 7.0);
    let mut src = crate::LazyRaster::from(ds);
    let o = WarpOptions {
        extent: Some((100.0, 100.0, 104.0, 104.0)),
        size: Some((4, 4)),
        dst_nodata: Nodata::Values(vec![-9999.0]),
        ..Default::default()
    };
    with_row_warp(&mut [&mut src], &o, false, |rows| {
        assert!(rows.held_bytes() >= 2 * 4 * 4 * 4);
        for target in 1..=4 {
            let mut emitted = 0;
            rows.advance(target, &mut |data, n| {
                emitted += n;
                assert!(data.to_f64_vec().iter().all(|v| *v == -9999.0));
                Ok(())
            })?;
            assert_eq!(emitted, 1);
            assert_eq!(rows.done_rows(), target);
        }
        Ok(())
    })
    .unwrap();
}

/// Overlapping sources (one in another CRS, at another resolution, with nodata holes) warped
/// a chunk at a time, read by windows and written as their rows are done, are the warp of the
/// whole sources, bit for bit: each pixel takes its sources in order across chunk edges.
#[test]
fn several_sources_streamed_give_the_whole_warp() {
    let dir = tempfile::tempdir().unwrap();
    let mut a = raster(37, 29, [500000.0, 30.0, 0.0, 4000000.0, 0.0, -30.0], 32610, |c, r| ((c * 7 + r * 13) % 50) as f64 + 0.25);
    a.has_nodata = true;
    a.raster.set(0, 5, 6, -9999.0).unwrap();
    let mut b = raster(23, 31, [500371.0, 41.0, 0.0, 3999611.0, 0.0, -41.0], 32610, |c, r| 100.0 + ((c * 3 + r * 5) % 17) as f64);
    b.has_nodata = true;
    for (r, c) in [(0, 0), (4, 9), (4, 10), (20, 3)] {
        b.raster.set(0, r, c, -9999.0).unwrap();
    }
    // In geographic coordinates, over both.
    let mut seed = raster(19, 17, [500100.0, 50.0, 0.0, 3999900.0, 0.0, -50.0], 32610, |c, r| 300.0 + (c * r % 23) as f64);
    seed.has_nodata = true;
    seed.raster.set(0, 8, 8, -9999.0).unwrap();
    let geo = SpatialRef::parse("EPSG:4326").unwrap();
    let g = warp(&[&seed], &WarpOptions { dst_srs: Some(geo), ..Default::default() }).unwrap();
    let paths: Vec<String> = [&a, &b, &g]
        .iter()
        .enumerate()
        .map(|(i, ds)| {
            let p = dir.path().join(format!("s{i}.tif")).to_str().unwrap().to_string();
            crate::write_raster_dataset(ds, &p, &Default::default()).unwrap();
            p
        })
        .collect();
    let read: Vec<RasterDataset> = paths.iter().map(|p| crate::open_raster(p).unwrap()).collect();
    let refs: Vec<&RasterDataset> = read.iter().collect();
    let utm11 = SpatialRef::parse("EPSG:32611").unwrap();
    let mut checked = 0;
    for dst_srs in [None, Some(utm11)] {
        for resampling in [Resampling::Nearest, Resampling::Bilinear, Resampling::Cubic, Resampling::Average] {
            for memory_limit in [64.0 * 1024.0 * 1024.0, 3000.0, 700.0] {
                let o = WarpOptions { dst_srs: dst_srs.clone(), resampling, memory_limit, ..Default::default() };
                let whole = warp(&refs, &o).unwrap();
                let out = dir.path().join("out.tif");
                warp_to_path(&paths, &o, out.to_str().unwrap(), &Default::default()).unwrap();
                let back = crate::open_raster(out.to_str().unwrap()).unwrap();
                let bits = |ds: &RasterDataset| ds.raster.data.to_f64_vec().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let what = format!("{:?} {resampling:?} {memory_limit}", dst_srs.as_ref().map(|s| s.epsg));
                assert_eq!(
                    (back.raster.cols, back.raster.rows, back.geo_transform()),
                    (whole.raster.cols, whole.raster.rows, whole.geo_transform())
                );
                assert_eq!(bits(&back), bits(&whole), "{what}");
                assert_eq!((back.nodata(), back.raster.data_type), (whole.nodata(), whole.raster.data_type));
                // The path read whole before.
                assert_eq!(bits(&back), bits(&warp_paths(&paths, &o).unwrap()), "{what}, read whole");
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 24);
    // The order matters: the sources reversed give another output, also the whole warp's.
    let o = WarpOptions { memory_limit: 700.0, ..Default::default() };
    let reversed: Vec<String> = paths.iter().rev().cloned().collect();
    let out = dir.path().join("rev.tif");
    warp_to_path(&reversed, &o, out.to_str().unwrap(), &Default::default()).unwrap();
    let back = crate::open_raster(out.to_str().unwrap()).unwrap().raster.data.to_f64_vec();
    let rev_refs: Vec<&RasterDataset> = refs.iter().rev().copied().collect();
    assert_eq!(back, warp(&rev_refs, &o).unwrap().raster.data.to_f64_vec());
    assert_ne!(back, warp(&refs, &o).unwrap().raster.data.to_f64_vec());
}

/// The bits of every value of `data`, to compare two warps exactly.
fn value_bits(data: &RasterData) -> Vec<u64> {
    match data {
        RasterData::F32(v) => v.iter().map(|x| x.to_bits() as u64).collect(),
        RasterData::F64(v) => v.iter().map(|x| x.to_bits()).collect(),
        other => other.to_f64_vec().iter().map(|x| x.to_bits()).collect(),
    }
}

/// `warp` on its plain paths (every pixel through `warp_row_with`'s general loop, and the
/// masked kernels kept for windows without invalid pixels), then on its fast ones.
fn warp_plain_and_fast(src: &RasterDataset, o: &WarpOptions) -> (RasterDataset, RasterDataset) {
    let _rows = GENERAL_ROWS_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let _planes = KEEP_PLANES_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            GENERAL_ROWS.store(false, Ordering::Relaxed);
        }
    }
    let plain = {
        let _clear = Clear;
        GENERAL_ROWS.store(true, Ordering::Relaxed);
        keeping_planes(|| warp(&[src], o)).unwrap()
    };
    (plain, warp(&[src], o).unwrap())
}
