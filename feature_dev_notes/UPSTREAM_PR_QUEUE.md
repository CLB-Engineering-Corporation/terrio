# Upstream PR queue (opengeos/terrio), one at a time, each after the previous merges

Approved by the user 2026-12-08. Consolidated 2026-12-09: the 23 remaining Wave 1 and Wave 2 items are
grouped by subsystem into 9 PRs. Two items stay fork-only, and the GPU/SIMD issue moves up.

Open each PR from gpt-cmdr/terrio-upstream with maintainer edits on, rebased on current upstream/main,
LF checked, fork CI green first. Keep one commit per item, and list the items in the PR body.
Before building each group, check it against current upstream main and drop whatever upstream
already has.

## Open
- #1580 Windows resolve_href: merged by giswqs 2026-12-09 (5e4697b6)
- #1597 band-typed nodata (feature 2): approved by giswqs, auto-merge on. Its "real data vs GDAL"
  check is red because of an upstream flake in `remote_zarr::caller_fetched_shard_reads_send_the_runs_of_a_native_read`
  (from #1595), which also fails on main. The fork can't re-run it.
- Issue #1590 FileGDB read-only driver proposal (giswqs 2026-12-09: "That would be a great addition. PR is welcome.")

## Next, right after #1597 merges
- **GPU/SIMD issue:** [GPU_SIMD_UPSTREAM_ISSUE.md](GPU_SIMD_UPSTREAM_ISSUE.md). It gives the measured results
  (reports A–D, on generic hardware with no CLB host names) and asks whether upstream wants a `wgpu`
  feature at all. The CLB15 P2200 Slurm jobs aren't needed for it; post their numbers as a comment later if useful.

## Consolidated PRs, in order
1. **Thread and memory limits:** per-call read threads (port/3-read-with-threads), the streaming CogWriter
   `par::spawn` thread-limit fix, usable memory on Windows and macOS
2. **Warp and mosaic:** NearestWarpPlan (port/5-nearest-warp-plan), resampled mosaic strips,
   several-source warp to path, warped tiles
3. **Faster decoding and overviews:** LZW encoder jump tables, decode scratch reuse (measure against
   #1354/#1368 first), overview avg2x2 SIMD (port/7-overview-avg2x2-simd), tile overview resampling and
   GDAL fractional AVERAGE
4. **COG writer:** BIGTIFF=YES/NO/IF_NEEDED/IF_SAFER, integer overview factors, borrowed-slice writes and
   tiles in any order, streaming COG slab pipeline (+ copy_native_bytes check), LERC_ENCODER
5. **Read API:** caller-buffer reads, concurrent block-range queries, lazy point sampling
6. **Writing results straight to a file:** calc to path (rebase onto #1359), blend to path, shaded relief
7. **Compiled calc evaluator** (from GPU/SIMD report B: 11–170×, bit-identical). Its scope depends on
   the answer to the GPU/SIMD issue.
8. **Compressed NetCDF snapshots** (via NetcdfOptions; fim-commander uses the fork version, so keep
   its bytes stable)
9. **GeoParquet from Arrow layers** (raise the design first)

- Optional small issue/PR: zrip level 4 vs 3 for DEM tiles (level 4 ~2× slower, no smaller)
- Follow-ups from the #1597 reviews, only if asked: Python/JS bindings for the typed nodata accessors,
  and an exact `Option<i128>` 64-bit accessor

## Fork-only (decided 2026-12-09; see FORK_MAINTAINED_FEATURES.md)
- **u32 polygon burn** (port/4-burn-polygons-u32). Upstream now has active-edge scanlines (#1420) and
  row-stripe parallelism. Our 860-line separate fill engine would duplicate them, and it is u32/fast-map
  shaped. If fast-map ever wants off the fork: benchmark upstream's `rasterize` on fast-map's workload,
  then ask in an issue for a small public ring-to-buffer entry point on upstream's own engine.
- **HEC-RAS archive** (`hecras::archive`, Python `write_hecras_archive`/`hecras_archive_layers`). It is
  ras2cng's archive format (names, order, fields), and ras2cng's `archive_direct.py` calls it. The
  driver's move onto fast-hdf's Arrow layer catalog (same commit, eca6623b) is deferred: upstream it
  only for a measured gain.

## Only if needed
- NetcdfWriter chunk byte-range accessor, if fim-commander Gen 5.2 needs packed-stack ranges

## Low priority, after all performance and feature PRs
- FileGDB reader, then writer: see [FILEGDB_UPSTREAM_PLAN.md](FILEGDB_UPSTREAM_PLAN.md)
