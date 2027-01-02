# Downstream users of the CLB terrio fork (refresh of 2026-12-19)

Replaces the consumer tables of `feature_dev_notes/FORK_MAINTAINED_FEATURES.md` (audit of
2026-12-09). The rules in that file still apply: before an upstream-sync merge, build each affected
consumer against the new fork commit (pin bump or `[patch]` in a scratch checkout, never committed)
and run its tests, then record the consumer, the pinned commit and the result in the PR body.

## How this was produced

- Read-only. Nothing was fetched, checked out, edited or cleaned in any repository. Remote refs are
  the ones already present in each local clone, so a ref can be older than GitHub.
- Roots searched: `H:\CLB-Repos` (`C:\GH` is a symbolic link to it), and the top-level folders of
  `D:\` (mostly scratch copies of the repositories below; `D:\RAS_Agent_Scratch` does not exist on
  this machine). Skipped: `D:\terrio-upstream-work`, `D:\terrio-sync`, `H:\CLB-Repos\terrio-clb`,
  `target/`, `node_modules/`, virtual environments and data folders.
- Every repository in `H:\CLB-Repos` was searched with `git grep` on `HEAD` and `origin/main` (or
  `origin/master`); manifests, lock files and code on `D:\` with a bounded file walk.
- "Fork-only" means: the public name is defined in fork `main` `ad163211` (2026-12-19, PR #79, from
  the `H:\CLB-Repos\terrio-clb` clone) and not anywhere in upstream `opengeos/terrio` `main`
  `de44da66` (2026-12-19). `D:\terrio-upstream-work`'s `clb/main` is `aeb092fc` (PR #75), four PRs
  behind. A name-level comparison misses cases where both sides have the name but a different
  signature or behaviour. The cases found by hand are marked below. Only a build settles the rest.
- The `D:\` hits are all clones or worktrees of the repositories below (fim-commander, fast-map,
  fast-preprocess including a `-private` mirror, ras2cng, flows2fim-rust, ras2fim-viewer-wasm) or
  copies of terrio itself. No additional consumer was found there.
- ras2cng also probes `terrio.gpu_info()` and `terrio.raster_tiles_from_source` (`accelerator.py`,
  `raster_tiles.py`). Neither exists in fork `main`, upstream `main` or terrio-clb `main`, so they
  are optional probes for a build that does not exist yet (not verified further).

## Consumers and their pins (2026-12-19)

### Direct consumers of the fork (Rust git or crate dependency, fork-built wheels or WASM)

| Consumer (GitHub) | Local checkout, branch | How it uses terrio | Pin |
|---|---|---|---|
| **TauDEM-fast** (gpt-cmdr/TauDEM-fast), crate `taudem-fast` | `H:\CLB-Repos\TauDEM-fast`, `main` at `71ba92e` (2026-12-03, behind `origin/main` `a5db4d0`, 2026-12-14) | Rust, `default-features = false, features = ["geotiff", "parquet"]` | `origin/main`: crates.io **`taudem-fast-terrio = 0.10.1`** (`terrio = { package = "taudem-fast-terrio", ... }`), a republish of fork **`a2bc9985`** (2026-12-02, PR #52) made by `scripts/release/prepare-terrio-crate.py` (`EXPECTED_REV`) and `.github/workflows/release.yml` (checks out `a2bc9985`). Local `main` and 11 other branches: git `rev = a2bc9985`. `origin/rust-port` (2026-11-25, stale) tracks `branch = "main"`. The fork's PR #49 `land/taudem-integration` merged the APIs it needs |
| **fim-commander** (CLB-Engineering-Corporation/fim-commander), Rust crates `fim-catalog`, `fim-mapping-terrain`, `fim-stage-axis` | `H:\CLB-Repos\fim-commander` (on old branch `research/nextgen-qaqc-station-selection-20261106`, no `rust/`); `origin/main` `e29abcde` (2026-12-17). Worktrees `fim-commander-prs`, `-parent-depth-display`, `-rc-slim`, `-hdf-slim` | Rust: `fim-catalog` and `fim-stage-axis` `["geotiff", "netcdf-hdf5"]`, `fim-mapping-terrain` `["geotiff"]`, `fim-stage-axis` also `terrio-crs` | git `rev = 76e20d75` (2026-11-01); each `Cargo.lock` resolves terrio 0.5.0 / terrio-crs 0.1.0 from that commit. The same pin is on all 54 most recent remote branches and on every local worktree |
| fim-commander, Python | same | terrio-clb wheels | `terrio @ .../terrio-clb/releases/download/gpt-cmdr-v0.5.0.2/...` (hash-pinned) in `pyproject.toml` and `containers/fim-geo`, `containers/hecras-wine` `requirements-linux.txt`. Built from the separate repository CLB-Engineering-Corporation/terrio-clb, tag `gpt-cmdr-v0.5.0.2` (`6e80b744`), **not** from the fork |
| **ras-commander-fast-map**, private (gpt-cmdr/ras-commander-fast-map-private) | `H:\CLB-Repos\ras-commander-fast-map`, branch `feat/private-mapping-parity-performance` (still crates.io `=0.4.2`) | Rust, `default-features = false, features = ["geotiff"]` | `origin/main` `e3626ba` (2026-12-09, PR #2 merged): git `rev = 8e4ad3d2` (2026-12-09, fork PR #54), terrio 0.10.0 / terrio-crs 0.3.0 |
| **ras-commander-fast-map**, public (gpt-cmdr/ras-commander-fast-map, remote `upstream` in the same clone) | same | Rust, `["geotiff"]`, root crate and `prepare/` (`fast-map-prepare`) | `upstream/main` `1c5763a` (2026-12-11): git `rev = 47580aa1` (2026-12-08, fork PR #53). Local branches `feat/line-profile-parity`, `feat/igpu-simd-acceleration`, `docs/rasmapper-*` use the same pin. Releases up to v0.22.0 used crates.io `=0.8.0` |
| **hcfcd_benefits_rust** (no GitHub remote; its only remote `upstream` is `H:\25-001 HCFCD Benefits\Standard_Benefits_Process\5 - Toolboxes`, whose `master` has no Rust code) | `H:\CLB-Repos\hcfcd_benefits_rust`, branch `d81-inund-red` (2026-11-15) | Rust workspace dependency `default-features = false`. Features: `hcfcd-benefits` `["geotiff", "sqlite", "filegdb"]`, `hcfcd-ras` `["filegdb", "geotiff", "sqlite"]`, `-cli` and `-gui` `["geotiff"]` | **`branch = "main"` (floating)**. `Cargo.lock` resolves `ebf2f201` (2026-11-13, terrio 0.6.1) on `d81-inund-red`, `audit-maint-2026-11`, `t78-cutten-1m`, and `90160a28` (2026-11-04) on `methodology-2026-11`, `rust-port`. The next `cargo update` takes whatever fork `main` is then. It also gets crates.io terrio 0.8.0 indirectly through `ras-commander-fast-map = 0.19.0` (not the fork) |
| **ras2cng** (gpt-cmdr/ras2cng) | `H:\CLB-Repos\ras2cng`, `master` at `c4a3a15` (2026-11-10, behind `origin/master` `57325172`, 2026-12-09) | Python, optional extras (`terrio`, tiles, server) | `terrio>=0.5.0.1`. The comments document the terrio-clb wheel **0.5.0.4** (`gpt-cmdr-v0.5.0.4`, terrio-clb `84d29298`). Every fork feature is detected at run time, so a PyPI terrio still works but takes the GDAL or Python paths |
| **ras2fim-viewer-wasm** (CLB-Engineering-Corporation/ras2fim-viewer-wasm) | `H:\CLB-Repos\ras2fim-viewer-wasm`, branch `feat/terrio-fork-c14a92e` `d8d2ef1` (2026-11-28) | JS/WASM: terrio-js built from the fork (`features: ["netcdf-hdf5"]`). Python: a fork-built wheel | Branch: WASM/JS from fork **`c14a92ed`** (2026-11-26, PR #48), SHA-256 locked in `pipeline/common/terrio-assets.lock.json`, plus Python `terrio==0.10.0+clbc14a92e.1`. `origin/main` `fd9cc33` (2026-11-22): Python `terrio==0.9.0+clb7f1996f.1` (fork `7f1996f9`) |
| **clb_lwi_webmap** (CLB-Engineering-Corporation/clb_lwi_webmap) | `H:\CLB-Repos\clb_lwi_webmap`, `main` (`origin/main` `a370ab7`, 2026-11-22) | Python, experimental `finish_cog(..., writer_backend="terrio")` in `pipeline/terrio_cog.py` (GDAL stays the default) | No pin: it uses whichever terrio is installed. `docs/terrio-cog-writer.md` records validation on fork **`9c644f4a`** |
| **floodlean** (gpt-cmdr/floodlean), evidence pack, not a build dependency | `H:\CLB-Repos\floodlean`, untracked `domains/terrio_codec_l1code/` | Verbatim extracts of fork code (Huffman from `deflate_compress.rs:172-298`; Predictor 2/3 from `drivers/gtiff_write.rs:2832-2869` and `tiff_codecs.rs:1297-1408`) with blob SHA-256s, plus `PROMOTION_MEMO.md` performance claims for fork PRs #63-#74 | Fork **`850aac58`** (extracts); claims cite fork `main` `20b10ee3` and Wave 3 branches `26d698d3`, `02b85b94` |

### Consumers that do not use the fork (no change needed for a fork sync)

| Consumer | How it uses terrio | Pin |
|---|---|---|
| flows2fim-rust (CLB-Engineering-Corporation/flows2fim-rust), crates `flows2fim-raster`, `-native`, `-review`, `-cli` | Rust `["geotiff"]` | crates.io `=0.10.0` on `origin/main` `4240212` (upstream tag v0.10.0, `docs/terrio-pin.md`). Local `main` still `=0.8.0` |
| ras-commander-fast-preprocess (gpt-cmdr/ras-commander-fast-preprocess) | Rust `["geotiff"]` | crates.io `0.11.0` on `origin/main` `2be1ccb` and on most branches. **But** 10 older local branches (`feat/1d-bridges`, `feat/1d-culverts`, `feat/1d-storage-connections`, `feat/1d-xs-htab`, `feat/2d-residuals`, `feat/2d-structures`, `feat/integration-1d-pipes`, `feat/pipe-networks`, `feat/rust-preprocessor-stages-1-4`, `feat/stage2-ring-containment`, 2026-11-28 to 12-03) use `path = "../terrio-clb/crates/terrio"` with `["geotiff", "netcdf-hdf5"]`. Built from `H:\CLB-Repos`, those branches compile against whatever the shared fork checkout `H:\CLB-Repos\terrio-clb` holds |
| rc-gis (local only, no remote) | Rust `["hecras", "sqlite", "geotiff"]` | crates.io `=0.8.0` |
| ras-commander (Python), hms-commander | No direct dependency. They reach terrio through the engines above (fast-map `native` writer and ownership; the taudem-fast terrain skill) | through fast-map and TauDEM-fast |
| ras-commander-fast-unsteady | Code copy only: `crates/fast-unsteady-h5` adapts the fork's `drivers/hdf5_write.rs` (via fast-preprocess) | none |
| clb-fim-webmap | Test fixtures `tests/fixtures/catalog-axis/<sha256>.nc` are NetCDF files written by fim-catalog through terrio; WASM design notes | none (static fixtures) |
| ras-commander-fast-hdf, -fast-mesh, ras-commander-rust, clb-slurm, clb-upstream-coordinator, clb_bca_dash, ras-commander-lean-private, ras-commander-docs | Documentation, CI and coordination mentions only | none |

## Fork-only APIs in use

| API (fork module) | Consumer (file) | Upstream status at `de44da66` |
|---|---|---|
| `filegdb` Cargo feature and module `terrio::filegdb` (`Geodatabase::open`, `Value`, `FieldDef`, `FieldType`, `GdbWriter`, `GeometryDef`, `TableDef`, `Shape`, `ShapeType`, `GeometryFieldInfo`, `CurveSegment`, `Coord`, `RowFilter`) | hcfcd_benefits_rust: `crates/hcfcd-benefits/src/{audit.rs, geom.rs, inputs.rs, store_gdb.rs, store_gdb_write.rs}`, `tests/filegdb_real_data.rs`, examples; `crates/hcfcd-ras/src/{catalog.rs, inputs.rs}` | **absent** (no feature, no module). Fork commit `90160a28` folded `terrio-filegdb` into terrio. The dependency floats on `branch = "main"` |
| `terrio::geoparquet::{ArrowLayer, BboxCovering, ColumnStatistics, GeoParquetWriteOptions {row_group_rows, bbox_covering, statistics}, write_arrow_layers_to_path}` | TauDEM-fast `rust/src/polygonize_cmd.rs` | **absent** (upstream's `geoparquet` is `drivers::vector::geoparquet`, not a root module, and has none of these) |
| `GeoTiffWriter::{tile_grid, tile_encoder, write_compressed_tile}`, `TileGrid`, `TileEncoder`, `CompressedTile` (`drivers/gtiff_write.rs`, writes tiles in any order) | TauDEM-fast `rust/src/tiling/writer.rs` (`AsyncTileWriter`), `rust/tests/async_writer.rs` | **absent** |
| `GeoTiffWriter::write_rows_slice`, `write_rows_owned` (`drivers/gtiff_write.rs`) | TauDEM-fast `rust/src/cog.rs`, `rust/src/io.rs`, tests `cog_outputs.rs`, `delineate.rs`, `external_georeferencing.rs`, `stream_outputs.rs` | **absent** (upstream has `write_rows(&RasterData, rows, mask)` only) |
| `LazyRaster::read_geotiff_samples_into` (`cog/into.rs`) with `TiffSample` (re-export of `RasterElement`) | TauDEM-fast `rust/src/io.rs`, `rust/examples/tile_codec_bench.rs`, tests | **absent** |
| `LazyRaster::read_geotiff_samples_into_with_threads` (`cog/into.rs`) | fast-map `src/terrain.rs` (public `47580aa1` and private `8e4ad3d2`) | **absent** |
| `ops::rasterize::burn_polygons_u32` with `PolygonRing` | fast-map `src/ownership.rs` | **absent** (fork-only by decision of 2026-12-09) |
| `multidim::NetcdfWriteOptions { deflate }`, `multidim::Dataset::write_netcdf(path, &NetcdfWriteOptions)` | fim-commander `rust/fim-catalog/src/lib.rs:11,749-753`; `rust/fim-stage-axis/src/raster/stack_write_tests.rs` | **absent**. Correction to the 2026-12-09 note: upstream's multidimensional writer is `Dataset::write(destination)` / `to_netcdf_bytes()` with no options. The only upstream `write_netcdf` is `hyperspectral`'s |
| `multidim::Dataset::to_netcdf_bytes_with_options` | fim-commander `rust/fim-stage-axis/src/raster/stack_write_tests.rs` | **absent** |
| `multidim::Array::set_typed_attribute(name, value, DataType)` (new in this audit) | fim-commander `rust/fim-catalog/src/lib.rs:729,745-746` (`scale_factor`, `add_offset` as F32); `stack_write_tests.rs` | **absent** |
| Python (fork wheels): `Raster.write(..., metadata=, report_metadata=, area_matched_nan_valid=)` returning an `OverviewReport`; `overview_resampling="area_matched"` with the fork's (ras2cng) semantics | ras2cng `ras2cng/cog.py` (`terrio_cog_writer`, detected by signature); fim-commander `src/fim_commander/step/parent_depth_display.py:533-549` (`overviews=[2..64]`, `overview_resampling="area_matched"`, uses the returned report) | `report_metadata`, `area_matched_nan_valid`, `OverviewReport`: **absent**. Upstream has its own `area_matched` with different semantics (ras2cng `cog.py`: floor-sized overviews on odd sizes, band-1 `OVERVIEW_*` tags, no `IMAGE_STRUCTURE.MAX_Z_ERROR` on LERC) |
| Python creation option `COG_OVERVIEW_POLICY=SOURCE` (supplied, ceil-sized overview arrays; the fork's default is `GDAL_3_13` since `7f1996f9`) | clb_lwi_webmap `pipeline/terrio_cog.py`; ras2fim-viewer-wasm `pipeline/fim1d/terrio_cog.py` (vendored copy); ras2cng | **absent** |
| Python `_terrio.write_hecras_archive`, `hecras_archive_layers` (`hecras::archive`) | ras2cng `ras2cng/archive_direct.py` (falls back when absent) | **absent** (fork-only by decision of 2026-12-09; fork test `crates/terrio/tests/hecras_archive.rs` pins ras2cng's layer names and order) |
| Python `write_geoparquet_layers` | ras2cng `ras2cng/geoparquet.py` | **absent** |

### Present upstream but with a different signature or behaviour

| API | Consumer | Difference |
|---|---|---|
| `LazyRaster::band_nodata_f32(band, overview)` | fast-map `src/terrain.rs` (refuses terrain whose band nodata is not the declared value cast to f32); private `main` also `src/step05.rs` | Fork: `band_nodata_for_type(..)` cast to f32 for **every** band type. Upstream: returns `None` unless the band is Float32. Integer DEMs would lose their nodata (or be refused) after a switch |
| `LazyRaster::read_window_with_threads(window, &opts, max_threads)` | fast-map `src/terrain.rs` (fallback reads, `max_threads = 1`) | Same signature. Upstream calls `check_max_threads` and runs under `with_thread_limit`; the fork has its own path. fast-map's thread-budget tests must pass |
| `WarpOptions { grid_invariant: false, .. }`, `ops::warp::suggested_grid` | fast-map `src/step05.rs` | Both present, default `error_threshold` 0.125 on both sides. Output bytes are pinned by fast-map's parity harness (see below) |
| `ops::warp::warp`, `WarpOptions::default().error_threshold` | fim-commander `rust/fim-catalog/src/lib.rs` (`TERRIO_DEFAULT_WARP_ERROR_THRESHOLD = 0.125` is recorded in catalogs packed before #581) | Same default today. A change to the default or to nearest-neighbour source-cell assignment changes old catalogs' cells |

Used and present upstream with the same signature (no action): `usable_memory`, `config::sidecars_disabled`, `TiffReadLimits`, `RasterElement`, `open_raster_lazy`, `Window`/`WindowOptions`, `GeoTiffWriter::create`/`write_rows`, `RasterDriver::Cog`, `warp_lazy`, `memory::open_raster_lazy_bytes`, `Transformer::operation_at`, `CoordinateOperation`, `terrio_crs::wkt_proj`, `rasterize`/`RasterizeOptions`, `OverviewSelection`, `block_cache::set_max_bytes`, `Raster::from_data_native`, `write_raster_dataset`, `write_vector`, `list_layers`, `vector::reproject_layer`, `SpatialRef::from_layer`, Python `validate_cog`, `simplify_wkb`, `raster_tiles`, `dem`, `warp`, `calc`, `polygonize`, `info`, JS `openMultidim`, `iselAxis`.

## Byte-stability contracts

| Contract | Where | What it pins |
|---|---|---|
| fast-map `parity_harness::terrio_upgrade_preserves_every_migrated_output` | `src/parity_harness.rs` (public `main`: 53 digests recorded against terrio `=0.8.0`; private `main`: digests recorded against `=0.4.2`; the 2026-12-09 note's "34" is out of date) | Decoded terrain (LZW/DEFLATE, predictors, tiles and strips, NoData variants), 1D terrain windows, ownership labels (`burn_polygons_u32`), **product GeoTIFF whole-file bytes** (LZW and none, `GeoTiffWriter` row streaming), effective-terrain GeoTIFFs, **step05 warps and lookups** (whole and chunked memory limits), CRS labels and GeoKeys |
| fim-stage-axis `streamed_file_is_terrios_file_byte_for_byte` | fim-commander `rust/fim-stage-axis/src/raster/stack_write_tests.rs:253` | Its own NetCDF-4 writer against the fork's `write_netcdf(deflate: Some(level))` / `to_netcdf_bytes_with_options`. Any change to `drivers/hdf5_write.rs` or `multidim/write.rs`, or to the DEFLATE backend (the crate comment says "the deflate terrio's writer uses, so streamed chunks have terrio's bytes"), breaks it at the next pin bump |
| fim-catalog `warp_lookup_matches_warp_on_every_plane_and_lattice_bit_for_bit` | fim-commander `rust/fim-catalog/src/lib.rs:1165` | fim-catalog's ported nearest lookup must equal `ops::warp::warp` bit for bit at thresholds 1e-9 and 0.125 |
| Fork Python test `test_nan_valid_area_matched_matches_ras2cng_bit_for_bit`, `test_cog_report_metadata.py`, `test_cog_source_policy.py` | fork `python/tests/` | Area-matched overviews and report tags equal ras2cng's NumPy builder; the `SOURCE` overview policy |
| ras2fim-viewer-wasm asset lock | `pipeline/common/terrio-assets.lock.json` (WASM SHA-256 `f98d9b85…`, source `c14a92ed`) | Package identity. Any rebuild from another commit needs a new reviewed lock; there is no automatic follow |
| floodlean L1-code extracts | `domains/terrio_codec_l1code/spec/extract_plan.md`, `README.md` | Blob SHA-256s of `deflate_compress.rs`, `gtiff_write.rs`, `tiff_codecs.rs` at `850aac58` |

## What breaks if the fork takes upstream's version of these modules

| Module | Fork-only public items there | Who breaks |
|---|---|---|
| `calc` (`ops/calc/`) | `calc_to_path`, `CalcPathInput`, `calc_unfused`; fused SSA evaluator (PR #64) | No Rust consumer calls them. fim-commander's Python `terrio.calc` comes from the 0.5.0.2 wheel, not the fork. floodlean's claims (bit-exact calc fusion, IDEA-0003) would no longer describe fork `main` |
| `fill_nodata` | `fill_nodata_serial_reference` | No consumer. floodlean benchmark claims only |
| `proximity` | none (the fork's `ProximityMethod` was removed on 2027-01-01; the module is upstream's) | No consumer. floodlean's exact-EDT claims (IDEA-0018) no longer describe fork `main` |
| `warp` (`ops/warp/`) | the fast bilinear/cubic warp path (`warp.rs`); the `BilinearWarpPlan`, `CubicWarpPlan`, `ResampleWarpOptions` plans (PR #79) were removed on 2027-01-01 and `ops/warp/lookup.rs` is upstream's | No consumer called the plans. fast-map (`47580aa1`/`8e4ad3d2`) and fim-catalog (`76e20d75`) depend on warp **output**: fast-map's step05 digests and fim-catalog's bit-for-bit lookup test fail at their next pin bump if upstream's warp samples differently |
| `gtiff_write` (`drivers/gtiff_write.rs`) | `TileEncoder`, `TileGrid`, `CompressedTile`, `tile_grid`, `tile_encoder`, `write_compressed_tile`, `write_tile`, `write_rows_slice`, `write_rows_owned`, `OverviewReport`/`OverviewReportMetadata`, report metadata in the default domain, `COG_OVERVIEW_POLICY` | **TauDEM-fast does not compile** (`tiling/writer.rs`, `cog.rs`, `io.rs`). ras2cng and fim-commander would lose the ras2cng-compatible area-matched COG and report if their wheels were ever built from the fork. LWI and viewer `SOURCE` policy writes are refused. fast-map's product GeoTIFF byte digests are at risk from any encoder change. floodlean predictor extract no longer matches |
| `cog` (`cog.rs`, `cog/into.rs`) | `read_geotiff_samples_into`, `read_geotiff_samples_into_with_threads`; fork semantics of `band_nodata_f32` | **TauDEM-fast and fast-map do not compile**. fast-map's NoData check changes for non-Float32 terrain |
| `translate` | none (AVX2 kernels only, performance) | No API break. floodlean translate benchmark claims only |
| (also) `multidim`, `drivers/hdf5_write.rs` | `NetcdfWriteOptions`, `Dataset::write_netcdf`, `to_netcdf_bytes_with_options`, `Array::set_typed_attribute` | **fim-commander does not compile** at a pin bump; the NetCDF byte contract above |
| (also) `geoparquet` root module | `ArrowLayer`, `write_arrow_layers_to_path`, ... | **TauDEM-fast does not compile** |
| (also) `filegdb` | whole module and feature | **hcfcd_benefits_rust does not resolve** (`feature filegdb not found`) at its next `cargo update`, since it floats on `main` |
| (also) `ops/rasterize.rs` | `burn_polygons_u32`, `PolygonRing` | **fast-map does not compile** at a pin bump |

## Pin-bump hazards and notes

- Only hcfcd_benefits_rust follows fork `main` automatically (on `cargo update` or a fresh lock).
  The pinned consumers (TauDEM-fast `a2bc9985` / crates.io `taudem-fast-terrio 0.10.1`, fast-map
  `47580aa1` / `8e4ad3d2`, fim-commander `76e20d75`, viewer `c14a92ed`) are unaffected until someone
  bumps them, but every fork-only item above must survive so that a bump stays possible.
- The 10 fast-preprocess branches with `path = "../terrio-clb/crates/terrio"` build against the
  working tree of `H:\CLB-Repos\terrio-clb`, so moving that checkout's branch changes them
  immediately.
- Known hazard (2026-12-09 note, not re-checked): moving fim-commander from `76e20d75` to current
  fork `main` fails in `fim-stage-axis/build.rs` (`Cargo.lock: "hdf5-reader" names 2 packages`).
- TauDEM-fast republishes `taudem-fast-terrio` from a hard-coded fork commit
  (`EXPECTED_REV = a2bc9985`); moving it means a new crate release, and the fork commit must keep
  `geotiff` + `parquet` building as a standalone crate.
- The terrio-clb wheels (ras2cng 0.5.0.4, fim-commander 0.5.0.2) come from the separate repository
  CLB-Engineering-Corporation/terrio-clb (`clbref/main` `94fe4cec`, 2026-11-09). A fork sync does not
  touch them. If wheels are ever built from the fork, the Python surface above must be there with the
  same semantics.
