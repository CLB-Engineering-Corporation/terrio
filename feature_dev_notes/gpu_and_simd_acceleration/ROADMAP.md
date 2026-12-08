# Implementation Roadmap: `terrio-clb` Optional GPU (`wgpu`) & SIMD Acceleration

All phases are **kill-test gated**: no multi-week kernel rewrite proceeds unless the Phase 0 empirical benchmark proves real wall-clock speedup on actual CLB 11th Gen hardware (`UHD 750 / P750`, `Iris Xe`, and `Quadro P2200`) against multi-core Rust CPU.

---

## Phase 0 — Hardware Calibration & Kill-Tests (1–2 Weeks)

**Goal:** Measure real break-even thresholds and UMA buffer behavior on CLB 11th Gen hardware before committing to full module integration.

1. **Prototype `crates/terrio/src/gpu/` scaffold (`--features gpu`)**:
   - Adapter discovery (`terrio gpu-info` diagnostic subcommand reporting vendor, DX12/Vulkan backend, `IntegratedGpu` vs `DiscreteGpu`, max buffer size, limits, and workgroup sizes).
   - Benchmark raw host↔device transfer vs host-visible mapped buffers on:
     - **Rocket Lake desktop/server (Linux Vulkan bench LXCs, all 4 vCPU / 4 GiB, `onboot=0`, stop when idle & before Slurm GPU / CLB07 Windows bursts)**:
       - `CLB02` CT101 `gpu-bench` (`ssh bench@192.168.3.230` — UHD 750 `0x8086:0x4c8a`, ANV Mesa 22.3.6)
       - `CLB13` CT100 `gpu-bench-clb13` (`ssh bench@192.168.3.243` — UHD P750 `0x8086:0x4c90`, ANV; quietest host)
       - `CLB07` CT100 `gpu-bench-clb07` (`ssh bench@192.168.3.249` — GPU0 UHD 750 `0x4c8a` ANV + GPU1 GTX 1660 Ti `0x10de:0x2182` driver `610.43.02` + GPU2 `llvmpipe`, single-CT Intel vs. NVIDIA A/B; `CT213` untouched)
       - Plus bare-metal `CLB09` `Xeon W-1370P` P750 Windows DX12 (*`CLB01` VM153 stays AVX-512 CPU-only*).
     - **11th Gen Tiger Lake laptop** (`Iris Xe` 80–96 EU, Windows DX12).
     - **CLB-08** (bare-metal Windows: `i9-11900KF` + `Quadro P2200`, DX12 & Vulkan) and **CLB04** (`Quadro P2200`).
2. **Two Falsification Micro-Benchmarks** (on a real 10,000 × 10,000 and 20,000 × 20,000 1-m USGS 3DEP Float32 GeoTIFF DEM):
   - **Kill-Test 0A (`dem` multidirectional hillshade + slope)**: Compare 1-thread CPU, 8-thread Rayon CPU, 8-thread AVX-512 CPU, standalone `wgpu`, and **pipelined CPU-decode + `wgpu`-compute + CPU-encode**.
   - **Kill-Test 0B (`warp` bilinear/cubic reprojection + `proximity` JFA)**: Compare against current `terrio` CPU on 2-core (Slurm slot), 4-core (laptop), and 8-core (workstation) budgets.
3. **Exit Gate**:
   - Confirm zero driver crashes/hangs across DX12 (Windows) and Mesa ANV Vulkan (Linux LXC).
   - Record empirically measured break-even pixel counts and speedup ratios per hardware tier.
   - Verify `cargo build --target wasm32-unknown-unknown` stays green with default features (and inspect WebGPU compilation with `--features gpu`).

---

## Phase 1 — Universal CPU SIMD Foundation (`11th Gen AVX2 / AVX-512`) & `terrio::gpu` Core (Weeks 2–4)

**Goal:** Deliver zero-driver-risk speedups on *every* machine (including headless/CI/FP64 paths) and land the production-grade `terrio::gpu` runtime.

1. **Runtime-Dispatched CPU SIMD (`crates/terrio/src/simd.rs`)**:
   - Add pure-Rust runtime SIMD dispatch (`AVX-512F` / `AVX2+FMA` on x86-64, `NEON` on aarch64) for:
     - `ops/dem.rs` (3×3 stencil inner loops, `Float32` & `Int16` paths)
     - `ops/warp.rs` (bilinear/cubic/Lanczos resampling kernels)
     - `ops/overview_kernel.rs` (GDAL `AVERAGE` 2×2 / general box reductions)
     - `ops/calc/eval.rs` (vectorized arithmetic/comparison/nodata elementwise ops)
     - `terrio-crs` batch coordinate transforms (vectorized Transverse Mercator / Albers / Lambert projection loops)
   - Qualification: Bit-for-bit or documented GDAL-conformance match on `scripts/conformance.py`.
2. **Production `terrio::gpu` Runtime (`--features gpu`)**:
   - `GpuContext`, `ComputeBackend`, `ExecutionPolicy`, and `fork_safe` epoch guard (with Linux `in_child` fork-safety test modeled on `src/par.rs`!).
   - WGSL shader build/test validation via `naga` (CI checks every `.wgsl` shader compiles cleanly even on GPU-less CI runners!).
   - `tile_stream.rs`: double-buffered bounded-memory CPU↔GPU tile-slab pipeline with explicit byte budget admission (compatible with `fast-map` and `fast-preprocess` memory guards).

---

## Phase 2 — High-ROI Raster & Terrain GPU Kernels (Weeks 5–8)

**Goal:** Accelerate the highest arithmetic-intensity raster operations in `terrio-clb` with full CLI/Python/Rust exposure.

1. **`ops/dem.rs` GPU backend**:
   - Hillshade (standard, combined, multidirectional, Igor), slope, aspect, TRI, TPI, roughness, color-relief on `Float32`/`Int16`/`UInt16` bands.
   - Tile-halo dispatch through `tile_stream.rs` (1-pixel overlap per tile slab).
2. **`ops/warp.rs` GPU backend**:
   - Pair `ApproxTransformer` tile-local coordinate grids with WGSL `nearest`, `bilinear`, `cubic`, `cubicspline`, `lanczos`, and `average` kernels.
   - Directly accelerates `terrio warp`, `terrio.rio.warp`, `terrio.xarray.reproject`, and `dss-vortex` meteorological grid reprojection!
3. **`ops/proximity.rs` & `ops/fill_nodata.rs` & `ops/neighbors.rs` GPU backends**:
   - Exact Euclidean Distance Transform via Jump Flooding / separable parabola envelope (`proximity`).
   - Multi-iteration 3×3 smoothing + IDW hole filling (`fill_nodata`).
   - Shared-memory tiled focal kernels (`neighbors`, huge win for 5×5–31×31 windows).
4. **Fused `ops/calc/` + `ops/pipeline/` WGSL Codegen**:
   - Compile multi-step `calc` / `reclassify` / `blend` / `color-relief` pipelines into a single WGSL compute pass so intermediate rasters never touch RAM.

---

## Phase 3 — Point Cloud (`LiDAR`) & Zonal GPU Kernels (Weeks 9–12)

**Goal:** Accelerate 3DEP LiDAR-to-DEM and raster-zone analytics used in HEC-RAS model building.

1. **`pointcloud/grid.rs` GPU gridding**:
   - Chunk-local `f32` binning (`min`, `max`, `mean`, `idw`, `count`, `stdev`) + GPU `window_size` gap-filling for 100M+ point LAS/LAZ/COPC/EPT clouds.
2. **`pointcloud/filters/csf.rs` GPU Cloth Simulation Filter**:
   - Iterative cloth particle physics + height collision grid maps directly to ping-pong WGSL compute passes (expected **10×–40×** on Iris Xe / dGPU).
3. **`ops/zonal.rs` & Mesh-Cell Tile-Binned Rasterizer**:
   - Expose a GPU small-polygon (3–8 vertex) tile-binned rasterization + per-cell histogram/reduction primitive designed for reuse by `ras-commander-fast-preprocess` and `ras-commander-fast-map`.

---

## Phase 4 — Bindings, Packaging & Ecosystem Integration (Weeks 13–16)

1. **Python (`python/`) & CLI (`terrio-cli`)**:
   - CLI flags: `--gpu` / `--compute-backend auto|cpu|gpu|gpu-strict`, plus `terrio gpu-info`.
   - Python API: `terrio.gpu_info()`, `terrio.set_compute_backend(...)`, per-call `gpu=True` on `warp`, `dem`, `calc`, `proximity`, `fill_nodata`, `neighbors`, `grid`, and `terrio.rio`.
   - Wheel size & CI check: measure binary size impact of `wgpu` on Windows/Linux wheels (typically ~3–6 MB stripped); decide whether to ship `gpu` enabled in CLB internal wheels or as a separate feature/extra.
2. **WASM / WebGPU (`js/`)**:
   - Optional `terrio-js/webgpu` async bridge reusing the exact same WGSL shaders for in-browser DEM hillshade/calc/reprojection in CLB webmaps (`clb-fim-webmap`, `clb-ebfe-webmap`, `ras2fim-viewer-wasm`).
3. **Downstream Adoption**:
   - Upgrade `ras-commander-fast-map` from `terrio 0.4.2` to `terrio-clb` (`>= 0.6.x`) and share `terrio::gpu::GpuContext` + `tile_stream`.
   - Wire `ras-commander-fast-preprocess` to share `terrio::gpu::GpuContext` + tile-slab allocator.
   - Wire `ras-commander-fast-dss` (`dss-vortex`) to optional `terrio` GPU warp/resampling for bulk radar/MRMS imports.
