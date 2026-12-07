# Targeted `terrio-clb` Acceleration Roadmap for `ras-commander-fast-map` & `fim-commander` (Gen 5.2)

**Status:** Active Execution Plan (2026-12-07)  
**Base Revision:** `origin/main` (`a2bc9985`, `terrio 0.10.0` CLB fork)  
**Primary Downstream Consumers:** `ras-commander-fast-map`, `fim-commander` (Gen 4 / Gen 5.1 / Gen 5.2), `flows2fim-rust` (Gen 5.2 `WP6r` / `WP10` stack reader & NOAA v0.5 GeoTIFF delivery)

## Why This Focused Plan Supersedes Broad `terrio::gpu` Shaders for P0–P2

An audit of every `terrio` call site across `ras-commander-fast-map`, `fim-commander`, and `flows2fim-rust` shows that none of these workflows invoke `ops::dem`, `ops::neighbors`, `ops::fill_nodata`, `ops::proximity`, `ops::calc`, or `pointcloud::*`. Both `fast-map` and `flows2fim-rust` compile `terrio` with `default-features = false, features = ["geotiff"]` and rely on five specific surfaces:

1. **Lazy GeoTIFF block decoding** (`fast-map/src/terrain.rs`, `flows2fim-rust/crates/flows2fim-raster`)
2. **Streamed GeoTIFF / COG writing** (`fast-map/src/geotiff.rs`, `flows2fim-rust` `fim` & Gen 5.2 `WP10` NOAA delivery of ~25,800 GeoTIFFs/model)
3. **Packed chunked NetCDF-4/HDF5 stack writing** (`fim-catalog` / Gen 5.2 `WP4` & `WP6`, where UPGU1 expands 6.9× from 3,743 → 25,797 planes at native resolution with bounded working memory)
4. **Nearest-neighbor CRS warp** (`fast-map/src/step05.rs`, `fim-catalog` → EPSG:3857 onto an identical per-reach grid across hundreds of planes)
5. **Exact GDAL pixel-center polygon rasterization** (`fast-map/src/ownership.rs`, `storage_area.rs`, `sloping_session.rs`, `velocity.rs` burning 3–8 vertex mesh cells to `Vec<u32>`)

Furthermore, `fim-commander` runs in **2-CPU / 12 GiB Slurm slots** on CLB Rocket Lake nodes (4 reach jobs sharing one 32-EU UHD 750/P750) and scales out to **TACC 48–56 core CPU-only nodes**. Pure-Rust CPU I/O, zero-copy, threading, and AVX2/AVX-512 improvements in `terrio` deliver unconditional speedups on **every** workstation, laptop, CLB Slurm node, and TACC node with zero driver risk and zero iGPU contention.

## Baseline Inventory: What `origin/main` (`v0.10.0`) Already Ships vs. Remaining Gaps

Updating from stale local `v0.6.1` (`90160a28`) to `origin/main` (`v0.10.0`, `a2bc9985`) already delivers major pieces from PRs #48, #49, #51, and #52:

| Capability | Status on `origin/main` (`v0.10.0`) | Remaining Gap (This Plan) |
|---|---|---|
| Concurrent zero-copy GeoTIFF reads into caller buffers (`&self`) | **Landed** (`LazyRaster::read_geotiff_samples_into`, `cog/into.rs`, cached block tables, reused decode scratch, no nested Rayon pools) | Add explicit per-call `max_threads` / serial decode control on `WindowOptions` and band-typed NoData helpers (`P0`) |
| Borrowed-slice & tile-order GeoTIFF writes + pipelined COG | **Landed** (`GeoTiffWriter::write_rows_slice`, `write_tile`, `tile_encoder`, `write_compressed_tile`, PR #51/#52 streaming COG) | Expose typed `RasterWriteOptions` (`compression_level`, `spool_dir`, `max_threads`, cooperative `cancel`) + AVX2/AVX-512 `AVERAGE` overview SIMD (`P1 / Step 2C`) |
| `ZLEVEL` / `ZSTD_LEVEL` & spool-beside-output | **Landed** via creation options + `TERRIO_TMPDIR`/`CPL_TMPDIR` | Expose directly on `RasterWriteOptions` so callers don't rely on env vars or string creation options (`Step 2C`) |
| Windows mixed-separator relative VRT path resolution | **Open bug** (`stac::resolve_href` splits `dir` on `'/'` only after `rfind(['/', '\\'])`) | Fix + regression test (`P0 / Step 1`) |
| Streaming chunked packed NetCDF-4 writer + physical chunk range index | **Missing** (`multidim::write` materializes full dataset snapshots) | Tile/plane-streaming packed NetCDF-4 writer + exact `(offset, length)` range emission (`P1 / Step 2A`) |
| Reusable nearest-neighbor warp lookup table | **Missing** (`fast-map/src/step05.rs` works around this via 24-bit `f32` index warp passes) | `NearestWarpPlan` built once per grid/CRS, applied to `&[T]` in parallel (`P2 / Step 2B`) |
| Direct-ring parallel polygon rasterization | **Missing** (`ops::rasterize` is single-threaded over `wbvector::Layer`) | Direct slice/ring `u32` burn API + deterministic row-band parallel scanline fill (`P2 / Step 2D`) |
| `wgpu` (`terrio::gpu`) | **Deferred (Phase 3+)** | Keep out of P0–P2; `terrio-clb` remains the single home for the opt-in `wgpu` `gpu` feature once Phase 0 kill-tests pass using the verified bench fleet (**`CLB02` CT101** `192.168.3.230` UHD 750, **`CLB13` CT100** `192.168.3.243` UHD P750, **`CLB07` CT100** `192.168.3.249` UHD 750 + GTX 1660 Ti A/B — all 4 vCPU/4 GiB `onboot=0`, stop when idle & before Slurm GPU / CLB07 bursts; plus bare-metal `CLB-08` & `CLB04` P2200 and Iris Xe laptops). `ras-commander-fast-mesh` confirmed it is a Phase 3+ (Milestone 4+) consumer and will consume `terrio-clb`'s `gpu` feature rather than building its own `wgpu` plumbing; its API wishes are recorded in [EVALUATION_AND_ARCHITECTURE.md](../gpu_and_simd_acceleration/EVALUATION_AND_ARCHITECTURE.md). |

## Documents

- [TASK_PLAN.md](TASK_PLAN.md) — Detailed P0–P2 work packages, API contracts, validation gates, and parallel execution tracks.
- [Optional GPU & SIMD Proposal](../gpu_and_simd_acceleration/README.md) — Broader `wgpu` architecture dossier (retained as Phase 3+ reference once P0–P2 and `fast-map` kill-tests complete).
