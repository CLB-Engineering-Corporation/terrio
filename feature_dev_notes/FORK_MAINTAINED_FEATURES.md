# Fork-maintained features (keep regardless of upstream)

The features below are in this fork because CLB repositories call them. **Keep them working in the
fork whether or not upstream (opengeos/terrio) takes them.** Propose each upstream where it is useful
to upstream users; when upstream merges an equivalent, the fork may switch to upstream's version only
after the consumer builds and its parity tests pass against it.

Rules for any "align with upstream", sync or cleanup change in this fork:

1. Search this list first. Removing or changing the signature or output of anything here is a
   breaking change for a consumer, even if no test in this repository fails.
2. Before merging such a change, build each affected consumer against the new fork commit (pin bump
   or `[patch]` in a scratch checkout, not committed) and run its tests. For ras-commander-fast-map
   that includes `parity_harness::terrio_upgrade_preserves_every_migrated_output` (34 digests).
3. Record the consumer, the pinned fork commit and the check in the PR body.

Audit of 2026-12-09: all branches, open PRs, worktrees and plan docs of ras-commander-fast-map and
fim-commander were searched; fast-map was built and tested against `cdac8e4f` (all 34 digests unchanged).

## Consumers and their pins (2026-12-09)

| Consumer | How it uses terrio | Pin |
|---|---|---|
| ras-commander-fast-map (gpt-cmdr/ras-commander-fast-map-private) | Rust, `default-features = false, features = ["geotiff"]` | PR #2 branch `feat/terrio-clb-0.10-migration`: fork `47580aa1` (verified at `cdac8e4f`); `main` still crates.io 0.4.2 / 0.8.0 |
| fim-commander (CLB-Engineering-Corporation/fim-commander), Rust crates fim-catalog, fim-stage-axis, fim-mapping-terrain | Rust, `["geotiff", "netcdf-hdf5"]` or `["geotiff"]`, plus `terrio-crs` | fork `76e20d75` (2026-11-01) |
| fim-commander and ras2cng, Python | terrio-clb wheels 0.5.0.2 / 0.5.0.4 | Built from the separate repo CLB-Engineering-Corporation/terrio-clb (tag `gpt-cmdr-v0.5.0.*`), **not** from this fork |

## Fork-only APIs in use

| API | Consumer (file) | Upstream status | Upstream plan |
|---|---|---|---|
| `LazyRaster::band_nodata_f32` (and `band_nodata_for_type`, `level_band_nodata_for_type`) | fast-map | absent | upstream PR #1597 (approved) |
| `LazyRaster::read_window_with_threads`, `read_geotiff_samples_into_with_threads` | fast-map | absent (upstream has the global `with_thread_limit`) | queued: consolidated PR 1 (thread and memory limits), built on `with_thread_limit` |
| `ops::rasterize::burn_polygons_u32` with `PolygonRing` | fast-map | absent | **fork-only** (2026-12-09): upstream's rasterizer now has active-edge scanlines (#1420) and row stripes, so a second fill engine would not be accepted. Optional later: benchmark upstream's `rasterize` on fast-map's workload, then ask for a small ring-to-buffer entry point on upstream's engine |
| `WarpOptions { grid_invariant: false }` | fast-map | field exists upstream | check semantics match before switching |
| `multidim::NetcdfWriteOptions { deflate }`, `write_netcdf` with options, `to_netcdf_bytes_with_options` (compressed NetCDF snapshots, fork commit `76e20d75`) | fim-catalog `rust/fim-catalog/src/lib.rs` (`write_netcdf`), fim-stage-axis tests | `write_netcdf` exists upstream; the options type and `to_netcdf_bytes_with_options` do not (upstream compresses only its incremental `NetcdfWriter`, #1443, via `NetcdfOptions`) | queued: consolidated PR 8, compressed snapshots through `NetcdfOptions` |
| `hecras::archive` (`HecRasHdf::archive_layers`, `write_archive`); Python `write_hecras_archive`, `hecras_archive_layers` (fork commits `eca6623b`, `41a5d4c7`) | ras2cng `ras2cng/archive_direct.py` (falls back when absent) | absent | **fork-only** (2026-12-09): the layer names, order and fields are ras2cng's archive format, so keep them stable here. The driver's move onto fast-hdf's Arrow layer catalog (same commit) is deferred; upstream it only for a measured gain |
| `warp_lazy`, `memory::open_raster_lazy_bytes`, `Transformer::operation_at`, `SpatialRef::from_projjson`, `terrio_crs::wkt_proj` | fim-commander | present upstream | none needed |
| Python: `terrio.validate_cog`, `terrio.rio.*`, `calc`, `warp`, `polygonize` | fim-commander, ras2cng (via terrio-clb wheels) | `validate_cog` upstream (#362); others upstream | keep wheel parity if wheels move to this fork |

### Byte-stability contract: NetCDF snapshot writer

fim-stage-axis has its own streaming NetCDF-4 writer (`rust/fim-stage-axis/src/raster/nc4.rs`, format
`fim-packed-stack-ranges/v2` defined in `raster/packed.rs`). Its test
`streamed_file_is_terrios_file_byte_for_byte` compares its output with this fork's
`write_netcdf(deflate: Some(level))`. **Any change to `drivers/hdf5_write.rs` or `multidim/write.rs`
that changes the bytes of a snapshot file breaks fim-commander**, even if every terrio test passes.
The 2026-12-09 removal of the fork's own streaming writer (PR #56) restored these files exactly to
their earlier state, so the contract still holds.

## Behaviour choices that affect consumers

- **Zstandard is zrip only** (PR #55, 2026-12-09), as upstream, but levels above 4 (GDAL's default
  9 among them) are written at zrip level 3, not upstream's 4 (commit `430f7c39`: zrip's level 4 is
  1.8-3.5x slower and larger on continuous rasters), unless the `libzstd` feature is enabled; an
  explicit level 1 to 4 is honored. fast-map writes LZW and fim-commander's Rust code
  writes DEFLATE, so neither is affected. ras2cng's level-9 terrain COGs would be ~2-4% larger (and
  categorical rasters up to 2x larger) if its wheels were ever built from this fork; build those
  wheels with `libzstd` if size matters. (The fork's per-format `libzstd-geotiff`, `libzstd-ept`
  and `libzstd-geoparquet` features were removed on 2027-01-01 for upstream's single `libzstd`.)
- **Known pin-bump hazard for fim-commander:** moving from `76e20d75` to current fork main fails in
  fim-stage-axis `build.rs` (`Cargo.lock: "hdf5-reader" names 2 packages`), unrelated to the features
  above. Plan for it before bumping.

## Fork-only features without a current consumer

(`NearestWarpPlan` is now upstream's; `write_rows_slice` is used by TauDEM-fast.)

Removed on 2027-01-02 after measurement (gains of 3-16%, byte-identical, judged not worth their 63
`unsafe` sites): the AVX2/AVX-512F overview 2x2 AVERAGE kernels of `ops/overview_kernel.rs` and the
AVX2 conversion/scaling kernels of `translate` in `ops/mod.rs`. See the CHANGELOG.

Removed on 2027-01-01 after a nine-repository consumer search on 2026-12-31 found no user:
`proximity --method exact` / `ProximityMethod`; `BilinearWarpPlan`, `CubicWarpPlan`,
`ResampleWarpOptions`; the `RasterWriteOptions` fields `max_threads`, `spool_dir`,
`compression_level`, `cancel` (use creation options such as `ZLEVEL`/`ZSTD_LEVEL`, `TERRIO_TMPDIR`,
`par::with_thread_limit`); `sample --lazy` with `--status-suffix`, `--strict-transform-errors`,
`--sample-window-size` and the lazy sampling Rust API (`sample_lazy`, `sample_points`); the
`libzstd-geotiff`, `libzstd-ept` and `libzstd-geoparquet` features. See the CHANGELOG. The full classification of every
fork-only commit, with upstream PR numbers, is in [FORK_AUDIT_2026-12-08.md](FORK_AUDIT_2026-12-08.md);
the upstream submission order is in [UPSTREAM_PR_QUEUE.md](UPSTREAM_PR_QUEUE.md).
