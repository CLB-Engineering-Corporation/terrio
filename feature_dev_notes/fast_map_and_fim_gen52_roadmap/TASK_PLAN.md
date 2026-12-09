# P0–P2 Execution Plan: `terrio-clb` Enablers for `fast-map` & `fim-commander` (Gen 5.2)

All tasks target `terrio-clb` on top of `origin/main` (`v0.10.0`, `a2bc9985`), preserving zero-C-dependency default builds, WebAssembly (`wasm32-unknown-unknown`) compatibility, Linux `fork()` safety (`crates/terrio/src/par.rs`), and GDAL pixel conformance.

---

## Step 1 (P0) — Branch Sync, Correctness Fixes & `fast-map` Upgrade Readiness

**Branch:** `feat/fast-map-gen52-p0` (off `origin/main` `a2bc9985`)

| ID | Task | Target Files | Acceptance Criteria |
|---|---|---|---|
| **P0.1** | Record focused roadmap & task plan; sync working branch to `origin/main` (`v0.10.0`) while preserving local stashed audit notes | `feature_dev_notes/fast_map_and_fim_gen52_roadmap/*`, `feature_dev_notes/README.md` | Clean branch off `origin/main`, roadmap committed |
| **P0.2** | Fix Windows mixed-separator (`/` + `\`) local path normalization in `stac::resolve_href` (closes `flows2fim-rust/docs/terrio-pin.md` upstream defect) | `crates/terrio/src/stac.rs`, `crates/terrio/src/ops/vrt/` tests | Regression tests for `C:/runs/unit\out\c.vrt` + `../library/a.tif` → `C:/runs/unit/library/a.tif` and VRT round-trip pass on Windows & Unix |
| **P0.3** | Expose band-typed NoData helpers on `LazyRaster` (`band_nodata_f32`, `level_band_nodata_f32`, and generic `nodata_as<T>`) matching GDAL's band-typed NoData semantics (`-9999.9` → `-9999.900390625f32`) | `crates/terrio/src/cog.rs` | Unit tests verify exact `f32`/`i16`/`u16` rounding parity with GDAL and reject out-of-range values cleanly |
| **P0.4** | Add explicit per-call `max_threads: Option<usize>` on `WindowOptions` (default `None` = existing behavior; `Some(1)` = guaranteed serial decode on calling thread; `Some(n)` = bounded parallelism without modifying global pool) | `crates/terrio/src/cog.rs`, `crates/terrio/src/cog/into.rs` | `WindowOptions::default()` stays backward-compatible; `max_threads: Some(1)` guarantees single-thread execution on both `read_window` and `read_geotiff_samples_into`; tested |
| **P0.5** | Document & verify `ras-commander-fast-map` (`0.4.2` → `terrio-clb 0.10.0`) API migration checklist (`read_geotiff_samples_into` replacing `Mutex<Vec<LazyRaster>>`, `write_rows_slice` replacing `chunk.to_vec()`) | `feature_dev_notes/fast_map_and_fim_gen52_roadmap/FAST_MAP_UPGRADE.md` | Exact call-site mapping verified against `ras-commander-fast-map/src/` |

*(Note: Full rebase/merge of upstream `opengeos/terrio v0.12.0` — 165 commits with conflicts across `Cargo.toml`, `cog.rs`, `dem.rs`, `NOTICE`, CI — is tracked as a dedicated follow-up sync PR so it does not block P0/Step 2 delivery.)*

---

## Step 2 (P1–P2) — Four Parallel Gen 5.2 & `fast-map` Enablers (Isolated Worktrees)

Each workstream executes in its own isolated git worktree off the `feat/fast-map-gen52-p0` base commit, with dedicated `CARGO_TARGET_DIR`, `CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_PROFILE_TEST_DEBUG=0`, and `CARGO_BUILD_JOBS=2`.

### Workstream 2A (P1) — Streaming Packed NetCDF-4 Writer & Chunk Range Index (`multidim`)
- **Status (2026-12-08): withdrawn.** The fork-only writer (a977f4f5) was removed unused; upstream's
  `NetcdfWriter` (opengeos/terrio#1443, which streams, packs and chunks) arrives with the next sync.
  If Gen 5.2 needs per-chunk byte ranges, the plan is a small upstream PR adding a chunk-index
  accessor to `NetcdfWriter`, not this writer.
- **Downstream target:** `fim-commander` Gen 5.2 `WP4` & `WP6` (25,797 planes on UPGU1 at native resolution, bounded to ≤2 planes in RAM, emitting `fim-packed-stack-ranges/v2` byte-range index + `fim-stage-axis-stack/v1` typed variables).
- **Files:** `crates/terrio/src/multidim/mod.rs`, `crates/terrio/src/multidim/write.rs`, new `crates/terrio/src/multidim/stream.rs` (or module inside `multidim/`), tests in `crates/terrio/tests/multidim.rs`.
- **Deliverables:**
  1. Streaming NetCDF-4/HDF5 writer (`StreamingNetcdfWriter` / `NetcdfStreamBuilder`) supporting:
     - Contiguous coordinate & scalar variables (`f64`, `i64`, `i32`, `u8`, `f32`, strings) + typed attributes (`scale_factor`, `add_offset`, `_FillValue`, global provenance).
     - Chunked 3D/ND array streaming where callers push one chunk/plane slab at a time (`write_chunk` / `write_plane`) without materializing all planes in memory.
     - Parallel tile/plane shuffle + DEFLATE compression (levels 0–9) reusing `par::` (fork-safe) and pure-Rust `flate2`/`zlib-rs`.
     - Deterministic emission of a `WrittenChunkIndex` (`Vec<WrittenChunk { coords, byte_offset, byte_len, filter_mask, sha256_or_raw_len }>`) recorded directly as chunks are written, eliminating post-write HDF5 re-scans.
  2. Round-trip tests verifying:
     - `terrio::multidim::open` and `hdf5-reader` read back every chunk, variable, and typed attribute identically.
     - Every reported `(byte_offset, byte_len)` matches the exact compressed chunk bytes in the file (independently verified by decompressing the raw file slice at `byte_offset..byte_offset+byte_len` + unshuffling!).
     - Bounded memory behavior (writing e.g. 64 planes sequentially matches snapshot output identically).

### Workstream 2B (P2) — Reusable `NearestWarpPlan` Lookup (`ops/warp.rs`)
- **Downstream target:** `fast-map/src/step05.rs` (eliminates 24-bit `f32` index-warp workaround) and `fim-catalog` (warping 500–1,000 Gen 5.2 planes per reach onto one identical EPSG:3857 destination grid).
- **Files:** `crates/terrio/src/ops/warp.rs` (and optional helper submodule `crates/terrio/src/ops/warp_lookup.rs`), unit & parity tests.
- **Deliverables:**
  1. Public `NearestWarpPlan` struct constructed once from source grid (`cols`, `rows`, `geo_transform`, `src_srs`), destination grid (`cols`, `rows`, `geo_transform`, `dst_srs`), and `error_threshold` (using the exact same `ApproxTransformer` / chunking logic as `ops::warp::warp` with `Resampling::Nearest`).
  2. Compact index storage (`Vec<u32>` where `u32::MAX` = out-of-bounds/nodata, checked against `src_cols * src_rows < u32::MAX`, with `u64` or row/col fallback if larger).
  3. Fast parallel apply methods:
     - `apply_f32(&self, src: &[f32], src_nodata: Option<f32>, dst_nodata: f32, dst: &mut [f32]) -> Result<()>`
     - Generic `apply<T: RasterElement>(&self, src: &[T], src_nodata: Option<T>, dst_nodata: T, dst: &mut [T]) -> Result<()>`
     - Uses `par::` (fork-safe) row-chunk parallelism; zero per-plane coordinate transforms.
  4. Strict parity tests: **0-bit / pixel-for-pixel identical** to `terrio::ops::warp::warp(&[&ds], &WarpOptions { resampling: Resampling::Nearest, .. })` across projected-to-EPSG:3857 (e.g., EPSG:2277 → EPSG:3857), NaN nodata, finite nodata (`-9999.0`), edge clipping, and odd dimensions.

### Workstream 2C (P1) — Typed `RasterWriteOptions` (`compression_level`, `spool_dir`, `max_threads`, `cancel`) & SIMD `overview_kernel`
- **Downstream target:** `flows2fim-rust/docs/terrio-pin.md` writer gaps (250k NOAA GeoTIFFs + COGs in Gen 5.2 `WP10`) and `fast-map` unified GeoTIFF/COG writing.
- **Files:** `crates/terrio/src/dataset.rs`, `crates/terrio/src/drivers/gtiff_write.rs`, `crates/terrio/src/ops/overview_kernel.rs`, tests.
- **Deliverables:**
  1. Additive, backward-compatible fields on `RasterWriteOptions` (all `Option` / `Default`-clean so existing struct literals with `..Default::default()` compile unchanged):
     - `pub compression_level: Option<i32>` (maps cleanly to `ZLEVEL` for Deflate/LercDeflate and `ZSTD_LEVEL` for Zstd/LercZstd; validated identically to creation options; explicit creation options take precedence or conflict cleanly as documented).
     - `pub spool_dir: Option<PathBuf>` (overrides default beside-output / `TERRIO_TMPDIR` per writer instance without mutating process-global state!).
     - `pub max_threads: Option<usize>` (bounds tile-row compression & overview parallelism per writer call; `Some(1)` runs serially on the calling thread).
     - `pub cancel: Option<Arc<AtomicBool>>` (checked between tile rows and spool copy phases; aborts cleanly with `Error::Cancelled` or documented error without leaving partial target files).
  2. Runtime-dispatched x86-64 AVX2 / AVX-512F SIMD fast path in `crates/terrio/src/ops/overview_kernel.rs` for 2×2 `AVERAGE` downsampling on `f32` (with and without nodata/NaN) and `u8`/`u16`, strictly preserving GDAL's exact addition order and nodata-replacement rule (**0 ULP** bitwise match against the scalar GDAL-conformance path, verified by randomized + edge-case tests including NaN, `-0.0`, exact nodata collisions, odd widths/heights!).
  3. Preserves `wasm32-unknown-unknown` compilation (`#[cfg(target_arch = "x86_64")]` gated SIMD, pure Rust).

### Workstream 2D (P2) — Direct-Ring Parallel `ops::rasterize`
- **Downstream target:** `fast-map/src/ownership.rs`, `storage_area.rs`, `sloping_session.rs`, `velocity.rs` (burning 50k–500k 3–8 vertex mesh cells into `Vec<u32>` ownership grids).
- **Files:** `crates/terrio/src/ops/rasterize.rs`, unit & parity tests.
- **Deliverables:**
  1. Direct slice/ring rasterization API (zero `wbvector::Layer` / WKB allocation):
     - `pub struct PolygonRing<'a> { pub exterior: &'a [[f64; 2]], pub interiors: &'a [&'a [[f64; 2]]], pub value: u32 }` (or ergonomic slice/iterator helper `burn_polygons_u32(polygons, grid, init, all_touched, out: &mut [u32]) -> Result<()>`).
  2. Deterministic **row-band parallel scanline fill** using `par::`:
     - Pre-computes each polygon's Y-row span in pixel coordinates, bins polygon indices into horizontal row bands, and burns each band in parallel in exact input feature order (guaranteeing **100% deterministic last-feature-wins overwrite order** identical to sequential `ops::rasterize::rasterize`!).
     - Preserves exact GDAL `llrasterize.cpp` pixel-center inclusion & edge tie-breaking (**0 pixel difference** against `ops::rasterize::rasterize`!).
  3. Parity & stress tests:
     - Exact pixel-for-pixel match vs `ops::rasterize::rasterize` on concave polygons, polygons with holes, shared-edge mesh grids (10k+ adjacent quads/hexagons), tie-breaking boundaries, overlapping polygons (last-wins order), `all_touched = true/false`, and multi-thread vs single-thread determinism.

---

## Step 3 (Follow-On Track in `ras-commander-fast-map`)

Once Step 1 and Step 2 land in `terrio-clb`:
1. Upgrade `ras-commander-fast-map` from `terrio = "=0.4.2"` → `terrio-clb` (`0.10.0+`):
   - `terrain.rs`: switch to `LazyRaster::read_geotiff_samples_into` (eliminating `Mutex<Vec<LazyRaster>>` pool and per-read block-table copies).
   - `geotiff.rs`: switch to `GeoTiffWriter::write_rows_slice` (eliminating `chunk.to_vec()` strip copies).
   - `ownership.rs` / `sloping_session.rs` / `storage_area.rs`: switch to `terrio::ops::rasterize::burn_polygons_u32`.
   - `step05.rs`: switch to `terrio::ops::warp::NearestWarpPlan` (retiring 24-bit `f32` index-warp workaround).
2. Promote AVX2/AVX-512 SIMD in `fast-map` hot loops (`depth_groups`, `sloping`, `whole_simulation`, `velocity`) and run the **empirical Phase 0 iGPU kill-test inside `fast-map`** targeting **`depth_groups` (Gen 5.2 multi-group sloping/maxima)** and **`whole_simulation`** on UHD 750/P750, Iris Xe, and Quadro P2200.

---

## Validation Contract (Every Workstream)

Before any branch merges:
- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings` (or crate-scoped during iteration, workspace before merge)
- `cargo test -p terrio ...` covering all new regressions and exact parity checks
- `cargo check -p terrio --no-default-features --features geotiff` (verifies `fast-map` & `flows2fim-rust` minimal feature set!)
- `cargo check -p terrio --target wasm32-unknown-unknown --no-default-features --features geotiff` (if `wasm32-unknown-unknown` target is installed; otherwise verify zero non-WASM leaks by inspection)
