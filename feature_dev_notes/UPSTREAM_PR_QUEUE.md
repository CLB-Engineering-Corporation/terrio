# Upstream PR queue (opengeos/terrio), one at a time, each after the previous merges

Approved by the user 2026-12-08. Open each from gpt-cmdr/terrio-upstream with maintainer edits on,
rebased on current upstream/main, LF checked, fork CI green first.

## Open
- #1580 Windows resolve_href: merged by giswqs 2026-12-09 (5e4697b6)
- #1597 band-typed nodata (feature 2): approved by giswqs, auto-merge on
- Issue #1590 FileGDB read-only driver proposal (giswqs 2026-12-09: "That would be a great addition. PR is welcome.")

## Wave 1 (branches ready)
2. port/2-band-typed-nodata (include the Range::contains fix, 121be8ba)
3. port/3-read-with-threads
4. port/4-burn-polygons-u32 (check rebase onto #1420 active-edge scanlines)
5. port/5-nearest-warp-plan
7. port/7-overview-avg2x2-simd

## Wave 2 (from fork_audit.md, in order)
1. Streaming CogWriter: par::spawn jobs keep the caller's with_thread_limit (~5 lines + test)
2. Usable memory on Windows/macOS
3. LZW encoder jump tables
4. BIGTIFF=YES/NO/IF_NEEDED/IF_SAFER
5. COG driver honours integer overview factors
6. Resampled mosaic strips
7. Several-source warp to path + warped tiles
8. GeoTIFF writes from borrowed slices, then tiles in any order (two PRs)
9. Caller-buffer reads + concurrent block-range queries
10. Streaming COG slab pipeline (+ copy_native_bytes check)
11. Calc to path (rebase onto #1359)
12. Blend to path, shaded relief
13. Tile overview resampling + GDAL fractional AVERAGE
14. Lazy point sampling
15. Decode scratch reuse (measure vs #1354/#1368 first)
16. Compressed NetCDF snapshots (via NetcdfOptions)
17. LERC_ENCODER option
18. GeoParquet from Arrow layers (raise design first)
19. HEC-RAS archive (inside hecras feature)
- Optional small issue/PR: zrip level 4 vs 3 for DEM tiles (level 4 ~2x slower, no smaller)

## Only if needed
- NetcdfWriter chunk byte-range accessor, if fim-commander Gen 5.2 needs packed-stack ranges

## Low priority, after all performance and feature PRs
- FileGDB reader, then writer: see [FILEGDB_UPSTREAM_PLAN.md](FILEGDB_UPSTREAM_PLAN.md)

## Last
- GPU/SIMD opportunity issue (scratchpad upstream_issue_gpu_simd.md, rewrite with quiet numbers, CPU-first)
