# Optional GPU (`wgpu`) & 11th Gen SIMD Acceleration for `terrio-clb`

**Status:** Deferred Phase 3+ Research Proposal (2026-12-07) — see [Targeted `fast-map` & `fim-commander` (Gen 5.2) Roadmap](../fast_map_and_fim_gen52_roadmap/README.md) for the active P0–P2 execution plan aligned with actual downstream call sites.  
**Target Crate:** `terrio` (`crates/terrio`, fork `origin/main` v0.10.0, `CLB-Engineering-Corporation/terrio`)  
**Downstream Consumers:** `ras-commander-fast-preprocess`, `ras-commander-fast-map`, `ras-commander-fast-dss` (`dss-vortex`), `ras-commander-fast-mesh`, `ras-commander` (Python via `terrio.rio` / `terrio.xarray`), `terrio-js` (WASM/WebGPU), RustGIS

## Executive Summary

`terrio-clb` is the pure-Rust geospatial foundation of the CLB / `ras-commander` stack. Its core design invariants—**zero C dependencies by default**, **WebAssembly (`wasm32-unknown-unknown`) compatibility**, **Linux `fork()` safety (`src/par.rs`)**, and **GDAL/PDAL pixel-for-pixel conformance**—strongly constrain *how* GPU acceleration should be added.

Our evaluation concludes that **an opt-in `gpu` Cargo feature backed by pure-Rust `wgpu` (WGSL compute shaders), paired with runtime-dispatched x86-64 AVX2/AVX-512 SIMD on CPU**, is the right architecture for `terrio-clb`:

1. **Matches the CLB 11th Gen Intel Fleet + Broader Ecosystem**:
   - **Zero vendor SDK lock-in**: `wgpu` runs natively over **DirectX 12** (Windows workstations/laptops), **Vulkan** (Linux/Proxmox LXC via Mesa ANV `/dev/dri/renderD128` and Windows), **Metal** (macOS), and **WebGPU** (`terrio-js` in browsers).
   - **11th Gen Intel AVX-512 Double Win**: Every CLB desktop/server (`i7-11700K`, `i9-11900KF`, `Xeon W-1370P`) and 11th Gen laptop (`Tiger Lake`) has **hardware AVX-512** (disabled on 12th–14th Gen Intel consumer CPUs). Runtime-dispatched AVX2/AVX-512 accelerates *all* FP64, strict-GDAL-parity, and memory-bandwidth-bound paths where an integrated GPU cannot beat the shared DDR4 bus.
   - **Honest iGPU Roofline**: On Rocket Lake desktop/server nodes (`UHD 750` / `P750`: 32 EUs, 0.665 TFLOPS FP32, 0 FP64, shared ~51 GB/s DDR4), GPU offload wins **only** on high-arithmetic-intensity FP32 workloads (> 15 FLOPs/byte) or when **pipelined concurrently** with CPU tile decompression/compression. On 11th Gen Tiger Lake laptops (`Iris Xe` 80–96 EUs, 1.7–2.1 TFLOPS FP32) and discrete cards (`CLB04` Quadro P2200, `CLB07` GTX 1660 Ti), the same WGSL kernels deliver **5×–50×** standalone speedups.
2. **Respects All `terrio` Invariants**:
   - Default features remain 100% unchanged (`gpu` is opt-in, off by default).
   - No `wgpu` instance is ever created until explicitly requested, and a `pthread_atfork` epoch guard (mirroring `src/par.rs`) prevents Linux `multiprocessing` deadlocks.
   - Default GDAL-exact CPU paths stay untouched; GPU kernels run under explicit precision/conformance policies (`StrictFp32` vs `FastFp32`, with automatic CPU fallback for `Float64`, unsupported dtypes, or tiny rasters below dispatch thresholds).
3. **Unlocks Shared Primitives for Downstream `ras-commander` Repos**:
   - A small, well-engineered `terrio::gpu` runtime (adapter selection, UMA/iGPU zero-copy buffer policy, WGSL pipeline cache, tile-slab ring buffer for overlapping CPU codec I/O with GPU compute) becomes reusable infrastructure for `fast-map`, `fast-preprocess`, and `dss-vortex`, preventing four repos from reinventing `wgpu` plumbing.

## Documents in This Folder

- [EVALUATION_AND_ARCHITECTURE.md](EVALUATION_AND_ARCHITECTURE.md) — Hardware roofline for 11th Gen CLB fleet, complete module-by-module GPU/SIMD suitability audit of `crates/terrio/src/`, `terrio::gpu` architecture, fork-safety design, precision/conformance tiers, and upstream-vs-fork boundary.
- [ROADMAP.md](ROADMAP.md) — Phase 0 kill-tests (falsification gates on UHD 750/P750, Iris Xe, and P2200) through Phase 4 downstream integration (`fast-map`, `fast-preprocess`, `dss-vortex`, Python/WASM).
