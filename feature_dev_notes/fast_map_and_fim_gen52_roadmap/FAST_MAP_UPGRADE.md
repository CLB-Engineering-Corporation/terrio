# `ras-commander-fast-map` Migration Guide: `terrio 0.4.2` → `terrio-clb 0.10.0+`

This checklist maps every `terrio` call site in `H:\CLB-Repos\ras-commander-fast-map\src` from pinned `terrio = "=0.4.2"` (`default-features = false, features = ["geotiff"]`) onto `terrio-clb` (`0.10.0` + P0–P2).

## Call-Site Inventory & Direct Upgrades

| `fast-map` File | Current `0.4.2` Usage & Friction | Target `terrio-clb 0.10.0+` API | Benefit |
|---|---|---|---|
| `src/terrain.rs` | `Mutex<Vec<LazyRaster>>` reader pool + `read_window` per single block; relies on undocumented `decode_in_threads` single-chunk guard; copies full chunk offset/byte-count tables (`16 B × chunks`) and ~4× block transient buffers per read | Hold **one** shared `LazyRaster` (`&self`) and call `read_geotiff_samples_into_with_threads(w, 1, None, 1, &mut buf)` (or `read_geotiff_samples_into`, which already stays on the calling Rayon worker!). Use `band_nodata_f32(1, None)` for band-typed Float32 NoData. | Eliminates reader pool mutex/reopens, eliminates per-read chunk-table copies (cached once in `Level::tables`), reuses `ChunkScratch`, and drops transient peak RAM per block. |
| `src/geotiff.rs` | `RowWriter::write_rows` calls `self.writer.write_rows(&RasterData::F32(chunk.to_vec()), ...)` — forces a heap copy per strip | `self.writer.write_rows_slice(chunk, rows, None)` (already on `origin/main` `0.10.0`) | Zero-copy borrowed-slice row writes. |
| `src/final_tiff.rs` | Custom TIFF/overview writer (`No GDAL, Python or terrio code is involved`) | Keep during initial `0.10.0` upgrade; evaluate consolidating onto `terrio::GeoTiffWriter` (`TileEncoder` + Step 2C `RasterWriteOptions::{compression_level, spool_dir, max_threads, cancel}` + AVX2/AVX-512 `overview_kernel`) once matched rerun passes. | Reduces duplicate TIFF/DEFLATE/overview maintenance while preserving DEFLATE-256 performance. |
| `src/ownership.rs`, `src/storage_area.rs`, `src/sloping.rs`, `src/sloping_session.rs`, `src/horizontal.rs`, `src/velocity.rs`, `src/boundary_session.rs` | Allocates `wbvector::Layer` + `Feature` + `Geometry` + WKB for every mesh cell, then runs single-threaded `terrio::ops::rasterize::rasterize` | Step 2D `terrio::ops::rasterize::burn_polygons_u32` (direct `&[[f64; 2]]` rings + deterministic row-band parallel scanline fill, 0-pixel diff vs GDAL) | Eliminates WKB/Layer allocation overhead and parallelizes large ownership burns. |
| `src/step05.rs` | `terrio::ops::warp::warp(Resampling::Nearest)` + 24-bit `f32` index-warp workaround for reusable lookup | Step 2B `terrio::ops::warp::NearestWarpPlan` (build once per reach/grid, `apply_f32` in parallel) | Retires 24-bit index-warp workaround; eliminates repeated CRS transforms across Gen 5.2 planes. |
| `src/depth_groups.rs` | Logs `"terrio": "0.4.2"` in completion record; uses `SpatialRef::from_epsg` | Log `terrio::VERSION`; `SpatialRef::from_epsg` unchanged (verify `wkt_fnv` compatibility against `crs_identity` fixtures on upgrade) | Accurate provenance and aligned CRS handling. |
| `src/effective_terrain.rs` | `terrio::write_raster_dataset` (`GTiff`) | Unchanged (`0.10.0` compatible) | Drop-in. |

## Verification Gates When Performing the `fast-map` Bump

1. Confirm `Cargo.toml` keeps `default-features = false, features = ["geotiff"]` (zero C deps, no GDAL).
2. Re-verify `wkt_fnv` pins on terrain fixtures (`terrio-crs` WKT export improvements between `0.4.2` and `0.10.0` may normalize WKT formatting — check `docs/other-map-qualification.md` and `src/terrain.rs:111`).
3. Verify `read_geotiff_samples_into` fallback (`Error::Unsupported` for non-positioned codecs) routes cleanly to `read_geotiff_samples_with_threads(..., 1)` so all GeoTIFF compressions stay supported.
4. Run full `fast-map` test suite (`cargo test --locked --all-targets`) + Bald Eagle / Davis / Spring River parity checks.
