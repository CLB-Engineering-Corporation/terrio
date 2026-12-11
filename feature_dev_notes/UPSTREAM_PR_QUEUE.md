# Upstream PR queue (opengeos/terrio), one at a time, each after the previous merges

Approved by the user 2026-12-08. Consolidated 2026-12-09: the 23 remaining Wave 1 and Wave 2 items are
grouped by subsystem; the GPU/SIMD evidence becomes PRs 3, 7, 8 and 11. Two items stay fork-only.

Open each PR from gpt-cmdr/terrio-upstream with maintainer edits on, rebased on current upstream/main,
LF checked, fork CI green first. Keep one commit per item, and list the items in the PR body.
Before building each group, check it against current upstream main and drop whatever upstream
already has.

## Upstream status (2026-12-11)
- Merged: #1580 Windows resolve_href (5e4697b6), #1597 band-typed nodata.
- **#1698** (PR 1, thread and memory limits): approved by giswqs on 5f3ce514, all required checks
  green, in the merge queue since 17:46 UTC. CodeRabbit and claude-review findings answered.
- Issue #1590 FileGDB read-only driver proposal (giswqs 2026-12-09: "That would be a great addition. PR is welcome.")

## Ready, sent one at a time after #1698 merges (fork drafts in gpt-cmdr/terrio-upstream)
1. **PR 7, compiled calc** (perf/calc-compiled-evaluator, fork #8). Re-measured on top of upstream
   #1685 (typed interpreter): evaluation 2-24x on real rasters, whole `terrio calc` 2.4x, files
   identical; 320,000 fuzz cases equal. Fork CI: only the known fork-only Python test and a flaky
   `http::store` test fail.
2. **PR 3, LZW encoder tables + predictor-3 byte planes** (perf/lzw-encoder-tables, fork #9).
   Encoder 1.1-2.0x on real tiles, whole LZW writes 1.1-1.8x, byte-identical. Independent review
   done and addressed. The SIMD predictor half was dropped: upstream #1691 (merged) vectorised
   predictor 2/3 differencing; the remaining SIMD gain is ~0.3 ms/MiB against ~5 ms/MiB of LZW.
3. Overview avg2x2 SIMD (port/7-overview-avg2x2-simd): its own PR; rebase (unsafe allowlist conflict).

## Rule (user, 2026-12-09): PRs with evidence, not opportunity issues
- Don't post upstream issues that propose work. Send the work as a PR, and cite our measurements in the
  PR body: numbers, parity results, generic hardware (no CLB host names), and a benchmark or test in the
  PR itself that reproduces them. The source reports are in terrio-clb
  `feature_dev_notes/gpu_and_simd_acceleration/investigations/` (A-D).
- [GPU_SIMD_UPSTREAM_ISSUE.md](GPU_SIMD_UPSTREAM_ISSUE.md) is no longer posted. Use its tables as the
  evidence for PRs 3, 7, 8 and 11 below.

## Consolidated PRs, in order
1. **Thread and memory limits:** per-call read threads (port/3-read-with-threads), the streaming CogWriter
   `par::spawn` thread-limit fix, usable memory on Windows and macOS
2. **Warp and mosaic:** NearestWarpPlan (port/5-nearest-warp-plan), resampled mosaic strips,
   several-source warp to path, warped tiles
3. **Faster decoding and overviews:** ~~LZW encoder jump tables~~ (fork #9), decode scratch reuse (measure against
   #1354/#1368 first), overview avg2x2 SIMD (port/7-overview-avg2x2-simd), tile overview resampling and
   GDAL fractional AVERAGE. (SIMD TIFF predictors dropped 2026-12-11: see above.)
4. **COG writer:** BIGTIFF=YES/NO/IF_NEEDED/IF_SAFER, integer overview factors, borrowed-slice writes and
   tiles in any order, streaming COG slab pipeline (+ copy_native_bytes check), LERC_ENCODER
5. **Read API:** caller-buffer reads, concurrent block-range queries, lazy point sampling
6. **Writing results straight to a file:** calc to path (rebase onto #1359), blend to path, shaded relief
7. **Compiled calc evaluator**: fork #8, see above (the reports' 11x/~170x were hand-fused upper bounds).
8. **Parallel fill_nodata** on the CPU (report D: 1.25x on a host with slow RAM, bit-exact; also the
   CPU fallback for PR 11)
9. **Compressed NetCDF snapshots** (via NetcdfOptions; fim-commander uses the fork version, so keep
   its bytes stable)
10. **GeoParquet from Arrow layers** (raise the design in the PR body)
11. **Opt-in GPU (`gpu` Cargo feature, `wgpu`, off by default):** the transfer layer (mapped staging,
    double-buffered strips), a fork-safe lazy device context, GPU memory inside the working-memory
    admission, and `fill_nodata` (report D: 11x over terrio, f64 bit-exact). Warp (5-8x) follows as
    its own PR. It adds a heavy dependency, so the PR body has to make the case and offer to drop it
    if upstream wants to stay CPU-only.

- Optional small PR: zrip level 4 vs 3 for DEM tiles (level 4 ~2× slower, no smaller)
- Follow-ups from the #1597 reviews, only if asked: Python/JS bindings for the typed nodata accessors,
  and an exact `Option<i128>` 64-bit accessor

## Fork-only (decided 2026-12-09; see FORK_MAINTAINED_FEATURES.md)
- **u32 polygon burn** (port/4-burn-polygons-u32). Upstream now has active-edge scanlines (#1420) and
  row-stripe parallelism. Our 860-line separate fill engine would duplicate them, and it is u32/fast-map
  shaped. If fast-map ever wants off the fork: benchmark upstream's `rasterize` on fast-map's workload,
  then send a small PR adding a public ring-to-buffer entry point on upstream's own engine.
- **HEC-RAS archive** (`hecras::archive`, Python `write_hecras_archive`/`hecras_archive_layers`). It is
  ras2cng's archive format (names, order, fields), and ras2cng's `archive_direct.py` calls it. The
  driver's move onto fast-hdf's Arrow layer catalog (same commit, eca6623b) is deferred: upstream it
  only for a measured gain.

## Only if needed
- NetcdfWriter chunk byte-range accessor, if fim-commander Gen 5.2 needs packed-stack ranges

## Low priority, after all performance and feature PRs
- FileGDB reader, then writer: see [FILEGDB_UPSTREAM_PLAN.md](FILEGDB_UPSTREAM_PLAN.md)
