# terrio CLB fork audit: what to upstream to opengeos/terrio (2026-12-08)

Refs: upstream/main fde41ce2 (Release 0.13.0), clb/main 47580aa1, merge-base 504e7107 (upstream #1328, 2026-11-25).
`git log --no-merges upstream/main..clb/main` = 137 commits. `git cherry upstream/main clb/main` marks **none**
as patch-equivalent, because the fork's earlier contributions landed upstream as rewritten or
maintainer-replacement PRs. The merge-base is an upstream commit, so `git diff 504e7107 clb/main`
(199 files, +32.5k/-3.5k) is the **exact net fork-only content**. Fork commits whose content is
already in the merge-base leave no net diff and are listed as aligned below.

## Method
- Grouped the 137 commits by feature. For each group I checked whether the net diff still holds
  its symbols, grepped upstream/main for equivalents, and read the upstream PR history.
- Upstream PRs from CLB: 29 by `gpt-cmdr`. Merged: #98, #331, #332, #336, #362, #363, #368, #369,
  #376, #503, #504, #581, #582, #586, #604, #605, #607, #608, #634, #1250, #1255, #1256.
- Closed without merging, and why:
  - #566: duplicate of giswqs #564 (the author agreed).
  - #1225 (LERC padding): replaced by maintainer #1248, merged as dac105aa. The org fork refused maintainer pushes (HTTP 403).
  - #1251 (area-matched): replaced by #1253, merged as b5e62a40.
  - #1252 (Douglas-Peucker): replaced by #1254, merged as 64d9f6fe.
  - #1285 (LZW): replaced by #1288, merged as 5da5cb8a.
  - #1257 (supplied overviews / FORCE_USE_EXISTING): closed unmerged after three review rounds. The same feature landed as giswqs #1268 (abc7fd4c).
- Open: #1580 (Windows resolve_href).
- Lesson: the maintainers rewrite CLB PRs on their own branches because they cannot push to the
  org fork. Open future PRs from a branch with "Allow edits by maintainers" that works (for
  example a personal fork), or expect replacement PRs.
- Upstream AGENTS.md rules that apply to every proposal:
  - Pure Rust by default.
  - Consistent Rust/CLI/MCP/Python/JS surfaces.
  - Measure bytes and files for I/O changes.
  - SPDX/NOTICE credit for ports.
  - A regression test for each behaviour change, and GDAL comparisons registered in `scripts/conformance.py`.
  - No CHANGELOG edits; the PR description opens with a changelog paragraph.
  - Regular (not draft) PRs.

## Already handled (status only)
| Item | Status |
|---|---|
| Windows `resolve_href` (stac.rs, part of 3d576275) | upstream PR #1580 OPEN |
| Band-typed nodata (3d576275) + Range::contains fix (121be8ba) | queued port. `nodata_for_data_type` exists only in the fork, so 121be8ba goes into that port |
| Per-call decode max_threads (3d576275) | queued. **ALIGN**: upstream #1451 (d05a6138, after merge-base) added `terrio::par::with_thread_limit(limit, f)` plus `set_max_threads`. Build the port on it, not on the fork's `par::with_max_threads`/`MaxThreadsGuard` |
| u32 direct-ring polygon burn (90147ba9) | queued. Upstream #1420 (e8347844, after merge-base) rewrote polygon scanlines with active edges, so expect a rasterize.rs conflict and rebase onto it |
| NearestWarpPlan (7b735d5f) | queued (new file warp/lookup.rs, low conflict) |
| AVX2/AVX-512 2x2 overview average (part of 17b6ae72) | queued |
| Zstandard zstd-rust vs zrip; libzstd split features (79d8ad26, e3776f03, 5b6b37ba, dc22761e, d0881849, d81e03c3, 8bd2b208, 5811bf12, 3bb601f5, d91d1e38, fc1b6406, zstandard.rs, geoparquet_zstd.rs) | assessed separately. Upstream uses zrip (#1247, 09c38978) |
| FileGDB reader/writer + OpenFileGDB driver (ba162ea6, 12279b0c, 90160a28, 7c6a0e87, 17f65b47; also formats.rs `written_through_gdal`, memory.rs, inspection.rs) | assessed separately |
| RasterWriteOptions typed controls (rest of 17b6ae72) | assessed separately |
| Streaming NetCDF-4 writer (a977f4f5, hdf5_write StreamLayout) | assessed separately. Note: upstream #1443 (6b06fb93) already has `multidim::NetcdfWriter::create_with_options` + `NetcdfOptions{deflate}` |

## Main table

| Group | Fork commits | Upstream status (cite) | Verdict | Notes (conflict surface / value / perf) |
|---|---|---|---|---|
| validate_cog / `terrio validate-cog` | b687e52f, 8ffb6ea0, ce5cdb2c, d162e927, ffca2dab, 09e75a3d, 7c00150b, 94c0c495, 4fe27d02, 45be4c08 | **Equivalent**: #362 (2022ec5c), #582 (55963cc3), #1250 (219321de). `cog_validate.rs` has zero net fork diff | ALIGN (done) | Nothing left. Take upstream's version on sync |
| Streaming raster PMTiles/MBTiles base | da0d0607 | **Equivalent**: #368 (225a237c) | ALIGN (done) | Only the extras below remain |
| Streaming dem / color relief path-to-path | e1634fc3 | **Equivalent**: #363 (cae3d994), #369 | ALIGN (done) | `dem_to_path`, `color_relief_to_path` are upstream |
| Supplied overviews (FORCE_USE_EXISTING) | part of ecca9437 | **Equivalent**: #1268 (abc7fd4c). Fork's own #1257 was closed | ALIGN | Use upstream `RasterWriteOptions::overview_data`. Drop any remaining fork-only supplied-overview code |
| PREDICTOR=YES by data type | part of ecca9437 | **Equivalent**: #1256 (8d119e18) | ALIGN | The fork's `parse_predictor(key, value, cog)` signature differs: take upstream's |
| LERC partial edge-tile padding | 7f2d93f7 | **Equivalent**: #1248 (dac105aa) | ALIGN (done) | |
| Area-matched overviews (generic) | ecca9437, 33cac978 (part) | **Equivalent core**: #1253 (b5e62a40) | ALIGN | Upstream's `area_matched.rs` is the base |
| COG_OVERVIEW_POLICY=SOURCE, ras2cng area-matched variant (`area_matched/ras2cng.rs`), NaN-valid, OVERVIEW_REPORT domain / area ratios / `write_raster_dataset_with_report` / `format_fixed6` | 70ef1910, 33cac978, 7a79cc85, 26021072, ddc82e8f, 7f1996f9 | Absent | **KEEP-FORK** (SOURCE policy, ras2cng parity). Optional UPSTREAM-low for the overview report alone | The policy exists only for byte parity with ras2cng's NumPy builder; it is consumer-specific. The generic "overview report" (factors, area ratios, base valid pixels in an `OVERVIEW_REPORT` metadata domain) could interest upstream as a follow-up to #1253, but it is not needed |
| COG honours integer overview factors | f84d5db6 | **Absent**: upstream sets `o.overviews` only on the GTiff branch, so the COG driver silently ignores `RasterWriteOptions::overviews` / Python `write(overviews=[2,4])` | **UPSTREAM med** | Small bug-class PR. Conflict: moderate (gtiff_write.rs option parsing changed upstream, +857 lines). Must refuse contradictions with `overview_data`/OVERVIEWS=NONE, as the fork does |
| LERC_ENCODER creation option (GDAL-identical LERC blobs) | 071f74fb, 62f22e41, 5811bf12 | Absent. **Blocker gone**: lerc-writer/core/reader 0.5.2 with `EncoderProfile` is on crates.io, and upstream's Cargo.lock already pins 0.5.2 | **UPSTREAM low-med** (re-classified from KEEP-FORK) | The fork no longer needs the gpt-cmdr git branch; its Cargo.toml uses crates.io 0.5.2 with no [patch]. Only the `lerc_encode(.., &CodecParams)` plumbing and option parsing are needed. Value: GDAL byte parity for LERC output |
| Shaded relief (one-pass color relief × hillshade, `shaded_relief`, `shaded_relief_to_path`, CLI `shaded-relief`, `--hillshade-strength`, Python) | 88c200f2 (+ d75926ee docs) | Absent | **UPSTREAM med** | Low conflict (upstream dem.rs changed by 6 lines). No GDAL equivalent: frame it as a gdaldem color-relief + hillshade composite with a NumPy reference |
| Tile pyramids: OVERVIEW_RESAMPLING option independent of RESAMPLING; GDAL fractional AVERAGE footprint; alpha-masked Byte warp precision | 16545003, 3c9c3c6f, 6aa3e659, 9c644f4a, 9ebd82fa (+ scripts/compare_tile_rgba_with_gdal.py) | Absent (upstream `TileWriteOptions` has only `resampling`) | **UPSTREAM med** | pyramid.rs has no upstream changes since the merge-base, so low conflict. GDAL 3.13 parity (`gdal raster tile --overview-resampling`). Register the RGBA comparison in conformance.py |
| Tiles: several sources and off-grid tiles warped a chunk at a time (`make_tiles_warped`, `WarpedRows`, `RowWarp`) | 348b13b2 (tiles part) | Absent | **UPSTREAM high** (with the warp/mosaic group) | Bounded memory for reprojected or multi-source tile builds; output bit-identical. Depends on the `RowWarp` in warp.rs, where conflict is **high** (upstream warp.rs +2.9k lines since the merge-base) |
| Path-to-path warp of several sources / mosaic of resampled+reprojected sources in strips (`warp_sources_to_path`, `RowWarp`, `mosaic::Strips`, `vrt::read_rows/source_rows`, `gdal_average_rows`) | d124941d, 30fd8b8e, 348b13b2 | Partial: upstream `mosaic_to_path` streams only pixel-aligned copies and reads resampled/reprojected sources **whole**. `warp_to_path` exists (single path list) | **UPSTREAM high** | Large-raster OOM avoidance (upstream measures this in `perf-matrix geotiff-large`). Split it: (1) resampled same-CRS mosaic strips (vrt.rs/mosaic.rs, low-moderate conflict); (2) chunked multi-source warp (warp.rs, high conflict) |
| Blend path-to-path in bounded memory (`blend_to_path`, CLI pixel) | 66795234 | Absent | **UPSTREAM med** | Low conflict (upstream blend.rs changed 2 lines). Small PR |
| Calc path-to-path in bounded memory (`calc_to_path`, `CalcPathInput`, `--max-memory`, gdal_calc.py extent/type rules) | cb9c05b7, b2526380 | Absent | **UPSTREAM med-high** | Conflict **moderate-high**: upstream #1359 (2257a0c1) rewrote calc chunking ("borrow arrays, write chunks into the output"), and eval.rs/expr.rs changed. Rebase onto that design. The JS needs `max_memory_mib: None` |
| Lazy point sampling with status fields and ordered columns (`sample_lazy`, `sample_lazy_owned`, `sample_points`, `SampleStatus`, `PointSampleOptions`, CLI `--lazy`) | c83fd1e1, b0f601ca (+ arrow.rs `for_layer`) | Absent (upstream only has in-memory `sample`/`sample_with_options`) | **UPSTREAM med** | sample.rs has no upstream changes since the merge-base, so low conflict. Reads only the blocks holding the points; good for remote COGs. Register a GDAL `gdallocationinfo` comparison |
| GeoTIFF reads into caller buffers (`read_geotiff_samples_into[_with_threads]`, `cog/into.rs`, Python `_read_geotiff_into`/rio `read(out=)`, JS `readBandInto`), `RasterElement`/`Pixel` public | 50f02b64, a341582f, 9cf6fe2e, 0a4b1f5e (part) | Absent | **UPSTREAM high** | Zero-copy into NumPy/JS typed arrays (rasterio `out=` parity). Conflict **high** (upstream cog.rs +2.5k, geotiff.rs +0.8k since the merge-base: #1368, #1392, #1419, #1324). Rebuild on upstream's current read path |
| Concurrent TIFF block range queries (`tiff_block_range(&self)`) + positioned block tables on first use | 40b7493d, 71ec6df9 | Absent | **UPSTREAM med-high** | Lets callers (TauDEM, tilers) query byte ranges in parallel. Python test_rio_block_tags. Conflict high (cog.rs) |
| Decode scratch reuse, no nested pools for positioned reads (`ChunkScratch`, `*_into` codecs, `resize_samples`) | ee5e255c, 39c9e5cd | Absent; partly overlaps upstream #1354 (b6b4eec7, nested pools) and #1368 | **UPSTREAM med**, after the read-into PR | Perf (fewer allocations per chunk). Re-measure against #1354/#1368 first: part of the win may already be upstream |
| BIGTIFF=YES/NO/IF_NEEDED/IF_SAFER as GDAL (`BigTiffPolicy`, streamed writers decide before rows) | ad8c3ebf (+ scripts/compare_bigtiff_with_gdal.py) | Absent (upstream: `BIGTIFF=YES` or a refusal past 4 GiB) | **UPSTREAM high** | GDAL creation-option parity. Small and self-contained. Moderate conflict in gtiff_write option parsing. Good first writer PR |
| GeoTIFF rows from borrowed typed slices (`write_rows_slice`, `Samples`, `ChunkEncoder`) | 5ca0127a | Absent | **UPSTREAM high** | Removes a full copy per write_rows call. Conflict high (gtiff_write.rs). Prerequisite for the next row |
| Tiled GeoTIFF tiles in any order, compressed on any thread (`TileEncoder`, `CompressedTile`, `write_tile`, `write_compressed_tile`, Python `write_tile`/`tile_grid`) | f712a6f0, 89ab25a1 (+ scripts/compare_tiled_writes_with_gdal.py) | Absent | **UPSTREAM high** | Enables parallel producers (TauDEM-style tiles) with byte-identical output to row writes. Depends on the borrowed-slices refactor |
| Streaming COG: owned-slab pipelining, Arc slab sharing, tile compression overlapped with overview builds, Float32 cubic fast path (gdal_overview.rs), `Pixel::put_le_slice`, copy_native_bytes length check | 00c61e45, 1d2ce3f1 (non-LZW parts), 4751e773, fbf19572 | Absent. Upstream #1565 (658ae403) only *uses* the streaming writer (terrio.convert) | **UPSTREAM med-high** | Real throughput gain for COG writes. Conflict high (gtiff_write.rs). Gdal_overview.rs changed upstream by +148, so moderate. fbf19572 fixes a bug in code that exists only in the fork (copy_native_bytes came in with 1d2ce3f1), so it ships inside this PR, not alone |
| TIFF LZW encoder: epoch-tagged pair/jump witness tables, 64-bit bit packing (bit-exact weezl 0.2.1) | 1d2ce3f1 (tiff_lzw.rs part) | Partial: upstream has #1288 (5da5cb8a), the earlier CLB adaptive encoder; this is the next iteration | **UPSTREAM high** | Upstream tiff_lzw.rs is unchanged since the merge-base, so **low conflict**, and the change is self-contained with existing oracle tests. Easiest perf PR. Needs a benchmark |
| Usable physical memory on Windows (GlobalMemoryStatusEx + Job Object limits) and macOS (`hw.memsize`, RLIMIT_AS) | 7503a48b, 67c364fc | Absent: upstream `usable_memory()` reads only /proc and cgroups and returns None elsewhere. #1484 even notes refusals "where usable memory is unknown" | **UPSTREAM high** | Small (~160 lines). Low-moderate conflict (localized in dataset.rs). Turns on every memory guard on Windows/macOS. Needs `scripts/unsafe_allowlist.toml` entries and windows-sys features `Win32_System_JobObjects/SystemInformation/Threading` |
| NetCDF snapshots with deflate (`Dataset::write_netcdf(.., &NetcdfWriteOptions)`, `to_netcdf_bytes_with_options`, Python/JS `deflate=`, `set_typed_attribute`) | 76e20d75 | Partial: upstream #1443 has deflate only for the incremental `NetcdfWriter`; `Dataset.write/to_bytes` are uncompressed | **UPSTREAM med** + ALIGN | Reuse upstream's `multidim::NetcdfOptions { deflate }` instead of a new `NetcdfWriteOptions`. Moderate conflict (multidim/mod.rs, write.rs changed by #1443) |
| WASM selective scientific packages, worker-ownership tests, owned multidim input | 526e9d08, d9379468, 83faa7bb, bff7bd91, 482ca506, 12f93c4a, 5ef6cbb0, c511f38c, 9169dd8d, ea721300, c6e89278, 7f09be44 | **Equivalent**: #503 (51b10230), #504 (1b7610cf), #605 (22db2f5b) | ALIGN (done) | The only fork leftover is the 7-line "excluded Zarr feature error" check in js/tests/scientific-conformance.mjs: DROP, or fold into any JS PR |
| GeoParquet from Arrow layers (`terrio::geoparquet`: `write_arrow_layers[_to_path]`, bbox covering, Hilbert order, dictionary/stats/row-order options, archive profile, `split_by_column`; Python `write_geoparquet_layers`) | 6b08bbe6, 5e5c4cd5, e7deb96c, fb8f9b58, 2019f8f1 (part), 17bd97aa | Partial: upstream writes GeoParquet from a `Layer` (`layer_from_arrow` + the vector driver) with a bbox covering, but has no direct Arrow-batch writer, no Hilbert sort, no layout options | **UPSTREAM med** | It is a new module, so file conflict is low. It needs Arrow **58** (upstream) instead of 59 and the `parquet-zstd` question settled (tied to the zstd decision). Hilbert order should be checked against DuckDB spatial (the fork has that test). Better to propose it as a design issue first |
| HEC-RAS driver base | 71fc1480, 93b5489a, f9abb7b4, 9d442641, 005eb43d, bd07318e | **Equivalent**: #376 (6394db92); upstream already depends on ras-commander-fast-hdf (0.5.0, `hecras` default feature) | ALIGN (done) | |
| HEC-RAS on fast-hdf's Arrow layer catalog (`engine_layers.rs`, families.rs slimmed) + direct HDF→archive GeoParquet (`hecras::archive`, Python `hecras_archive_layers`/`write_hecras_archive`) | eca6623b, 41a5d4c7 | Absent | **UPSTREAM low-med** (as part of the existing optional `hecras` feature) | It can go upstream: the dependency is already upstream, and fast-hdf 0.5.1's `arrow` feature accepts Arrow 58-60, so the Arrow 59 bump is not required. Upstream's hecras dir is unchanged since the merge-base (low conflict). Depends on the GeoParquet module. The archive's `ARCHIVE_CONSUMER = "ras2cng"` naming is CLB-flavoured: make it neutral |
| Arrow/Parquet 59, fast-hdf 0.5.1 | 17c14041, 420229b0, cb0b0a79 | Upstream on 58 / fast-hdf 0.5.0 | KEEP-FORK (until upstream bumps, then ALIGN) | Needed only for zero-copy interop with FIM-commander's fast-hdf exporters. Let upstream's dependabot bump it |
| hdf5-reader/netcdf-reader from crates.io (drop the git patch) | f700bae0, 1635d2e4 | **Equivalent**: #564 (0e4a6352); both sides are now on 0.13.0 | ALIGN (done) | |
| HTTP pool + fdeflate; decoded-chunk cache; prefetch batches | d23af4f1 (#577), bc33d143 (#596), b4f54f2e (#602) | **Equivalent**: upstream #577 (12dc7618), #596 (74262780), #602 (56efd3c3), all in the merge-base | ALIGN (done) | These were cherry-picks of upstream PRs |
| `drivers` vs `remote` feature split; CLI builds without remote (`print_stats` stub) | a3be6ca0, Cargo feature reshuffle (with e3776f03/751e55ac) | Absent | KEEP-FORK (optional UPSTREAM-low) | Exists to support the fork's TLS/zstd choices. `drivers` (every driver without remote, pure Rust) could interest upstream later |
| TLS: ring in every native build / ring-fallback default, no graviola | 751e55ac, 1c56c29b, 405aabc5 | Upstream keeps graviola. Fork's #1255 (e44e1126, merged) made unsupported CPUs error instead of panic | KEEP-FORK | CLB-only by nature |
| Test portability: remote Zarr fixture in memory | 50578ecc | **Equivalent**: upstream #1340 (70cc0eed), a different implementation | ALIGN | Take upstream's test on the next sync |
| Test-server send counting, clippy 1.100 fixes, two Linux CI fixes | 9238b415, 11f37791, 2564e1be | **Equivalent** (no net diff left) | ALIGN (done) | |
| CI: Slurm runners, no macOS, docs build only on fork | 97fb2906, 8ec1ee5b, a74dbc4c, 5f4bba66, b0ee4e5e, 405aabc5 (CI part) | n/a | KEEP-FORK | CLB policy |
| LICENSE-THIRD-PARTY regenerations | 6fb40424, 3c749359, 17fb8b3a, d0df8adb, fff8ed4b, d974ec15, 19850355 | n/a | KEEP-FORK | Regenerated per dependency set |
| Changelog policy / fork CHANGELOG entries | 5e4af528, 9d442641 | Upstream forbids changelog edits in feature PRs | KEEP-FORK | Drop the entries from any upstream PR. Use the description paragraph instead |
| Fork docs/notes: CONSOLIDATION-2026-11.md, feature_dev_notes/*, ROADMAP P0-P2, GPU notes | 7cb0c809, d75926ee, 2019f8f1 (report) | n/a | KEEP-FORK | |

## Proposed upstream PRs, after the queued ones (in order)
Ordered by value ÷ (effort × conflict). Each PR should come from a branch where maintainers can push.

1. **Usable physical memory on Windows/macOS** (7503a48b + 67c364fc). High value. Small, low conflict. Enables every memory guard off Linux.
2. **TIFF LZW encoder jump tables** (tiff_lzw.rs part of 1d2ce3f1). High value. Upstream file unchanged since the merge-base. Bit-exact with the weezl oracle. Add a benchmark.
3. **BIGTIFF=YES/NO/IF_NEEDED/IF_SAFER** (ad8c3ebf, gtiff_update.rs, rasterout.rs, compare_bigtiff_with_gdal.py). High value. GDAL parity, self-contained.
4. **COG honours integer overview factors** (f84d5db6). Medium. Fixes a silently ignored option.
5. **Streaming mosaic of resampled same-CRS sources** (30fd8b8e: vrt.rs `read_rows`/`source_rows`, mosaic `Strips`). High value, moderate conflict.
6. **Chunked multi-source warp to path + warped tile pyramids** (348b13b2, d124941d Python). High value, high conflict in warp.rs. Rebase onto upstream's RegionWarp changes (#1198, #1207).
7. **GeoTIFF writer: rows from borrowed slices, then tiles in any order** (5ca0127a, then f712a6f0). High value. Two PRs.
8. **GeoTIFF reads into caller buffers** (Rust/Python `out=`/JS `readBandInto`) **+ `tiff_block_range(&self)`** (50f02b64, 40b7493d, 71ec6df9). High value, high conflict in cog.rs.
9. **Streaming COG slab pipelining + Float32 cubic fast path** (00c61e45, rest of 1d2ce3f1, fbf19572 folded in). Medium-high. Bring before/after perf-matrix COG write numbers.
10. **Calc to path in bounded memory** (cb9c05b7). Rebase onto #1359.
11. **Blend to path** (66795234) and **shaded relief** (88c200f2). Medium, low conflict; can be one "terrain/pixel streaming" PR or two.
12. **Tile pyramid OVERVIEW_RESAMPLING + GDAL fractional AVERAGE + alpha Byte precision** (16545003, 3c9c3c6f, 9ebd82fa). Medium, low conflict.
13. **Lazy point sampling with status fields** (c83fd1e1, b0f601ca). Medium.
14. **Decode scratch reuse for positioned reads** (ee5e255c). Medium. Re-measure first against #1354/#1368.
15. **NetCDF snapshot deflate** using upstream `NetcdfOptions` (76e20d75). Medium-low.
16. **LERC_ENCODER creation option** (071f74fb). Low-medium. The crates are already on crates.io 0.5.2.
17. **GeoParquet from Arrow layers** (6b08bbe6…). Medium. Raise the design upstream first (Arrow 58, zstd question).
18. **HEC-RAS Arrow catalog + HDF→GeoParquet archive** (eca6623b, 41a5d4c7). Low-medium. After 17. Use neutral naming.
(Optional, low) the overview-report metadata domain; the `drivers` feature split.

## ALIGN items (the fork should drop its version for upstream's)
- **Per-call threads**: use `terrio::par::with_thread_limit` / `set_max_threads` (upstream #1451 d05a6138, #1417 2b8c3494) instead of the fork's `par::with_max_threads`/`MaxThreadsGuard`/`read_window_with_threads` plumbing. Applies to the queued port.
- **Rasterize**: rebase the u32 burn's `ScanlineSink`/`ScanlineScratch` onto upstream's active-edge scanlines (#1420 e8347844).
- **NetCDF**: snapshot deflate should take `multidim::NetcdfOptions` (upstream #1443). The separate streaming NetCDF assessment should start from `NetcdfWriter::create_with_options`.
- **Supplied overviews**: use upstream `RasterWriteOptions::overview_data` / OVERVIEWS handling (#1268 abc7fd4c).
- **PREDICTOR=YES**: use upstream's (#1256 8d119e18) `parse_predictor` signature.
- **Area-matched core**: use upstream's `drivers/area_matched.rs` (#1253 b5e62a40). Keep only the ras2cng SOURCE variant as a fork add-on.
- **validate_cog, LERC padding, streaming tiles/dem base, wasm scientific, owned multidim, HECRAS base, HTTP pool/cache/prefetch, hdf5/netcdf readers 0.13**: already identical in effect. Take upstream's code on each sync; no fork deltas remain.
- **Remote Zarr URL-delimiter test**: take upstream #1340's in-memory fixture (70cc0eed) over 50578ecc.
- **Streaming COG convert**: upstream #1565 (658ae403) `terrio.convert` is the public Python entry. Build the fork's slab pipeline on it rather than a parallel entry point.
- **Arrow 59 / fast-hdf 0.5.1**: return to upstream's versions once upstream bumps, or when the GeoParquet/HECRAS PRs land on Arrow 58 (fast-hdf 0.5.1 accepts 58-60).
- **LERC crates**: the fork comment "from gpt-cmdr/lerc-rust git branch" is stale. Both sides use crates.io lerc-* 0.5.2.

## Conflict-surface reference (upstream churn since the merge-base on files the fork touches)
| File | Upstream churn | Conflict |
|---|---|---|
| warp.rs | +2.9k | high |
| cog.rs | +2.5k | high |
| par.rs | +0.9k | high |
| gtiff_write.rs | +0.86k | high |
| geotiff.rs | +0.83k | high |
| dataset.rs | +0.7k | moderate |
| rasterize.rs | +0.47k | moderate |
| stac.rs | +0.47k | moderate |
| calc/* | +0.5k | moderate |
| multidim | +1.4k (new netcdf_writer.rs) | moderate |
| gdal_overview.rs | +148 | low-moderate |
| tiles/raster.rs | +63 | low |
| tiff_codecs.rs | +50 | low |
| vrt.rs | +16 | low |
| mosaic.rs | +6 | low |
| dem.rs | +6 | low |
| blend.rs | +2 | low |
| tiff_lzw.rs, tiles/pyramid.rs, ops/sample.rs, drivers/hecras/* | 0 | none |
