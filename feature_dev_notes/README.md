# Feature Development Notes (`terrio-clb`)

This directory stores research dossiers, architectural evaluations, hardware roofline analyses, and gated implementation roadmaps for CLB-specific enhancements to our private fork of `terrio` (`CLB-Engineering-Corporation/terrio`, `origin/main` v0.10.0).

Notes here preserve design rationale, upstream compatibility boundaries, conformance contracts, and kill-test gates without committing large benchmark artifacts or binary outputs.

## Active Initiatives

- **[Targeted `fast-map` & `fim-commander` (Gen 5.2) Acceleration Roadmap (P0–P2)](fast_map_and_fim_gen52_roadmap/README.md)** ([TASK_PLAN.md](fast_map_and_fim_gen52_roadmap/TASK_PLAN.md)) — **Primary execution track**: `origin/main` (`v0.10.0`) reconciliation, Windows VRT `resolve_href` fix, band-typed NoData & per-call `max_threads`, streaming packed NetCDF-4 writer + chunk range index (`multidim`), reusable `NearestWarpPlan`, typed `RasterWriteOptions` + SIMD `overview_kernel`, and direct-ring parallel `ops::rasterize`.
- [Optional GPU (`wgpu`) & 11th Gen SIMD Acceleration](gpu_and_simd_acceleration/README.md) — Deferred Phase 3+ broader `wgpu` architecture dossier (general raster/terrain/pointcloud GPU shaders deferred until P0–P2 and `ras-commander-fast-map`'s `depth_groups`/`whole_simulation` Phase 0 kill-tests complete).
