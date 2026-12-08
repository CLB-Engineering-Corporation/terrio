# Technical Evaluation & Architecture: Optional GPU & SIMD Acceleration in `terrio-clb`

## 1. Hardware Ground Truth: CLB 11th Gen Fleet & Target Devices

Any acceleration design for `terrio-clb` must start from physical roofline limits rather than vendor marketing claims. The CLB engineering fleet spans four distinct hardware tiers:

| Hardware Class | Representative CLB Hardware | CPU Compute & SIMD | GPU / iGPU Spec | Memory Bus | Native GPU FP64 |
|---|---|---|---|---|---|
| **CLB Server / Desktop (Rocket Lake)** | `CLB02` (`CT101 gpu-bench`, verified `/dev/dri/renderD128` ANV Mesa 22.3.6), `CLB03/04` (`i7-11700K`), `CLB09/13/14/15` (`Xeon W-1370P`); *`CLB01` VM153 is `cpu: host` AVX-512 (`VEN_1234` VGA / no GPU; GVT-g/SR-IOV dead on Gen12 UHD 750)* | 8 cores @ 4.6–4.8 GHz, **AVX-512** (~1.18 TFLOPS FP32 / 0.59 FP64) | **Intel UHD 750 / P750** (Gen12 Xe-LP, `0x8086:0x4c8a`, 32 EUs / 256 ALUs @ 1.30 GHz, **0.665 TFLOPS FP32**) on bare-metal / `/dev/dri` LXCs | Shared DDR4-3200 (~44–51 GB/s) | **None** (`shaderFloat64` absent) |
| **CLB Engineer Laptops (11th Gen Tiger Lake)** | `i7-1165G7` / `i7-1185G7` | 4 cores @ 2.8–4.2 GHz, **AVX-512**, 15–28W TDP | **Intel Iris Xe** (Gen12 Xe-LP, **80–96 EUs / 640–768 ALUs**, **1.7–2.1 TFLOPS FP32**) | Shared LPDDR4x-4266 (~68 GB/s) | **None** |
| **CLB Discrete GPU Workstations / Nodes** | `CLB-08` (bare-metal Dell XPS 8940: `i9-11900KF` [no iGPU] + `Quadro P2200`), `CLB04` (`Quadro P2200`), `CLB07` (`GTX 1660 Ti`), `CLB03` (`RTX 3060`) | 8 cores, **AVX-512** (`-KF` has no iGPU) | **P2200**: 1280 cores, 3.8 TFLOPS FP32, 5 GB · **1660 Ti**: 1536 cores, 5.4 TFLOPS FP32, 6 GB | Dedicated **200–288 GB/s** (PCIe 3.0 x16 ~12 GB/s host link) | 1:32 (throttled) |
| **Future / External Fleet** | AMD Strix Halo, Apple M4 Pro/Max, Slurm A100/H100, Browser WebGPU | Modern ARM64 / x86-64 | 4–60+ TFLOPS FP32 | **256–1,555 GB/s** | None (Apple) / Throttled (AMD) / Fast (A100) |

### Three Non-Negotiable Roofline Laws

1. **Shared-Bus Law (Rocket Lake UHD 750 / P750)**:
   - On `i7-11700K` and `Xeon W-1370P`, 8 CPU cores already saturate ~45–50 GB/s of the shared DDR4-3200 bus.
   - A naive `CPU → staging copy → GPU 1-FLOP/px kernel → readback copy → CPU` triples DDR4 traffic and is **slower than 8-core Rayon CPU**.
   - **Therefore, on Rocket Lake iGPUs, GPU offload is a net win ONLY when:**
     1. **Arithmetic intensity is high** (> 15–50 FLOPs per byte moved: `warp` cubic/Lanczos + projection, `dem` multidirectional hillshade/slope, `fill-nodata`, `proximity`, `viewshed`, `neighbors` large kernels, `pointcloud` IDW/CSF/KNN, or multi-op `pipeline` fusion), **OR**
     2. **CPU and iGPU are pipelined concurrently** (CPU threads run DEFLATE/LZW/ZSTD codec I/O while the idle iGPU runs raster compute on decoded tile slabs — free extra compute!), **OR**
     3. **The job is core-constrained** (e.g., 2-core Slurm slots on `clb-slurm`, single-threaded Python callers, or 4-core Tiger Lake laptops where 96-EU Iris Xe has 3×–5× the FP32 throughput of the CPU).
2. **Zero-FP64 Law (Intel Gen12 Xe-LP & Apple Silicon)**:
   - WGSL on Intel UHD 750 / P750 / Iris Xe and Apple Metal supports **`f32`, `i32`, `u32`, `f16`** only — no hardware `f64`.
   - Projected geospatial coordinates ($x \sim 10^6\text{–}10^7$ ft/m) lose precision in `f32` (~7 decimal digits = ~0.5–1.0 ft error!).
   - **Rule**: All CRS coordinate math on GPU MUST either (a) shift origins to **tile-local `f32` offsets** on CPU before dispatch, (b) use **piecewise-linear/rational per-tile transforms** (exactly like GDAL's `ApproxTransformer` already in `ops/warp.rs`), or (c) use **double-single (`vec2<f32>`, hi-lo 48-bit mantissa)** arithmetic for sensitive accumulators. Operations genuinely requiring IEEE `f64` stay on AVX2/AVX-512 CPU.
3. **11th Gen AVX-512 Bonus**:
   - Standard Rust release wheels target baseline `x86_64` (SSE2 = 128-bit = 4 `f32` / 2 `f64` per cycle).
   - Using runtime feature dispatch (`#[target_feature(enable = "avx2,fma")]` and `#[target_feature(enable = "avx512f")]` via `pulp` or `multiversion` — pure Rust, zero C deps!) unlocks **4× SIMD width** on every CLB 11th Gen node for *both* `f32` and `f64`, with zero driver dependencies and zero PCIe/buffer overhead.

---

## 2. Module-by-Module Acceleration Audit of `terrio-clb`

Every compute-intensive module in `crates/terrio/src/` was inspected against arithmetic intensity, precision requirements, GDAL conformance constraints, and downstream `ras-commander` impact:

### Tier 1 — High-ROI GPU (`wgpu`) + SIMD Candidates (Build First)

| Module (`crates/terrio/src/`) | Workload & Bottleneck | Precision / Conformance | Rocket Lake UHD 750 Uplift | Tiger Lake Iris Xe (96 EU) Uplift | Discrete GPU (P2200/1660 Ti) Uplift | Downstream RAS Value |
|---|---|---|---|---|---|---|
| **`ops/warp.rs`** | Reprojection + resampling (`bilinear`, `cubic`, `cubicspline`, `lanczos`, `average`) over large DEMs/rasters. Uses GDAL's `ApproxTransformer` along scanlines — tile-local affine/polynomial sampling maps **directly** to GPU compute/texture units! | `f32` / `u8` / `u16` / `i16` rasters; local-origin transform keeps `< 1e-5` px error. Strict GDAL mode keeps CPU default; `--gpu` / `FastFp32` opt-in. | **2×–4×** (pipelined w/ tile decode/encode) | **6×–15×** | **15×–40×** | **Very High** (`dss-vortex` radar/precip grids, DEM reprojection, `terrio.rio.warp`) |
| **`ops/dem.rs` + `tiles/raster.rs` (Fused Shaded-Relief → Warp → PMTiles for `ras2cng`)** | 3×3 stencil (`hillshade`, `multidirectional`, `slope`, `aspect`, `TRI`, `TPI`, `roughness`, `color-relief`, `"shaded-relief"`). Note `dem.rs:112` already documents GDAL 3.13 SIMD rounding tolerance, and `ras2cng/raster_tiles.py` explicitly accepts display-layer hillshade differences! Fusing `shaded-relief + EPSG:3857 warp + NEAREST/AVERAGE pyramid` on GPU eliminates **2 full-raster intermediate temp TIFFs** per layer! | Native `f32`/RGBA8 arithmetic; tile-halo (1 px border) eliminates cross-tile sync. | **3×–10×** (fused + pipelined w/ CPU PNG/WebP encode) | **10×–25×** | **25×–60×** | **Very High** (`ras2cng` MapLibre PMTiles for terrains + all 10 stored maps/plan, `fast-mesh` sizing fields) |
| **`drivers/area_matched.rs`** | Area-preserving flood COG overviews used by `ras2cng/cog.py` (per-level wet-fraction coverage threshold + wet-contributor mean). | Pure `f32` wet-count + mean per 2×2/4×4 tile block (exact `u32` wet count + `vec2<f32>` sum). | **2×–5×** (pipelined w/ DEFLATE) | **6×–15×** | **15×–40×** | **Very High** (`ras2cng` single-pass validated flood COGs without GDAL VRT rewrite) |
| **`ops/calc/` & `ops/pipeline/`** | Multi-band raster algebra (`gdal_calc`) and chained raster pipelines (`calc → reclassify → blend → color-relief`). Single-op `calc` is memory-bound, but **fused multi-op WGSL shader generation** eliminates intermediate RAM writes completely! | Exact IEEE-754 `f32` for `Float32` bands; CPU fallback for `Float64` or unsupported ops. | **1.5×–4×** (fused multi-op) | **5×–15×** | **15×–50×** | **High** (depth/hazard classification, difference grids, Manning's n / CN algebra) |
| **`ops/neighbors.rs`** | Focal convolution / moving-window stats (3×3 up to 31×31 mean, Gaussian, min/max, median). High FLOPs/byte ($O(k^2)$ per pixel!) using WGSL `workgroup` shared-memory tile halos. | `f32` exact for separable/small kernels; huge win for $k \ge 5$. | **3×–10×** | **10×–35×** | **25×–100×** | **High** (DEM smoothing, breach conditioning, flood-depth filtering) |
| **`ops/fill_nodata.rs`** | Four-quadrant hole search + iterative 3×3 smoothing (`max_distance=100`). Currently CPU pixel-by-pixel search; massive parallelism on GPU via separable directional sweeps or Jump Flooding + ping-pong smoothing! | Note: GDAL's 4-quadrant search has specific tie rules; GPU implements exact 3×3 smoothing passes + opt-in fast JFA/IDW hole fill. | **4×–15×** | **12×–40×** | **30×–100×** | **High** (LiDAR DEM void filling, bathymetry stitching) |
| **`ops/proximity.rs`** | Euclidean distance transform (`gdal_proximity`). Currently 2-pass serial row sweep (`process_line`). On GPU, **Jump Flooding Algorithm (JFA)** or separable Felzenszwalb-Huttenlocher exact EDT runs in $O(\log N)$ parallel passes! | Exact Euclidean distance (`i32` nearest-seed coordinates in `vec2<i32>`, exact `f32` `sqrt`). | **5×–15×** | **15×–45×** | **30×–100×** | **High** (breakline distance / mesh sizing fields for `fast-mesh`, channel buffers) |
| **`pointcloud/grid.rs` & `filters/csf.rs`** | Gridding billions of 3DEP LiDAR points (`idw`, `mean`, `min`, `max`, `stdev`, `window_size` fill) and Cloth Simulation Filter (`csf.rs` — iterative spring-grid physics!). Both are textbook massively parallel FP32 workloads. | Point coords shifted to chunk-local `f32`; atomic min/max/sum (or fixed-point `u32`/`i32` accumulators) in WGSL. | **3×–8×** | **8×–25×** | **20×–80×** | **High** (LiDAR-to-DEM generation for HEC-RAS terrains) |

### Tier 2 — Selective / Secondary GPU Candidates (Evaluate After Tier 1)

| Module | Why Tier 2 (Nuances) | Recommendation |
|---|---|---|
| **`ops/overview_kernel.rs`** | Currently `f64` GDAL-exact weighted cascade (`GDALRegenerateOverviewsEx`). Standard 2×2 box average on aligned tiles is trivial on GPU (`vec2<f32>` double-single matches `f64` for 4 `f32` terms), *if* pipelined with DEFLATE encoding; standalone it is memory-bandwidth-bound on UHD 750. | **SIMD (AVX2/AVX-512) first** for exact GDAL parity; add GPU power-of-2 pyramid shader inside the `tile-slab` pipeline so overviews are computed on-GPU before readback! |
| **`ops/viewshed.rs`** | Wang (2000) recurrence is sequential radially, but **ray-marching / concentric-ring sweep** on GPU parallelizes all angles simultaneously. | Opt-in GPU path for large DEMs (`> 4096×4096`); keep Wang recurrence on CPU for GDAL-exact conformance. |
| **`ops/zonal.rs`** | Zonal stats (`count`, `min`, `max`, `mean`, `sum`, `stdev`) over huge rasters + polygon masks. Rasterizing zone IDs + GPU workgroup partial reductions shines on 100M+ pixel rasters when multiple rasters are sampled against the same zone grid. | Add after `terrio::gpu` raster slab infrastructure exists; high synergy with `fast-preprocess` Stage 4! |
| **`ops/rasterize.rs`** | Scanline polygon rasterization has irregular polygon sizes. Tile-binned GPU rasterization works well for dense meshes (`fast-map` / `fast-preprocess` ownership), less so for 50 huge complex multipolygons with 100k vertices. | Keep CPU scanline (`AVX2/AVX-512` span fill) for general OGR polygons; expose a GPU **convex/small-polygon tile-binned rasterizer** specifically for mesh cells (3–8 vertices) shared with `fast-map` and `fast-preprocess`. |
| **`ops/blend.rs` & `ops/pansharpen/`** | Pure per-pixel FP32/u8 arithmetic, but low arithmetic intensity (memory-bound standalone). | Only accelerate via **pipeline fusion** (zero extra memory round-trip when combined with `warp`/`dem`/`calc`). |
| **`pointcloud/filters/features.rs` & `neighbourhood.rs`** | KNN / radius covariance & eigenvalues (3×3 symmetric eigensolver). High compute per point, but requires a GPU uniform-grid or LBVH spatial index. | Phase 4 candidate once GPU spatial-grid primitive is built for `pointcloud::grid`. |

### Tier 3 — Do NOT Port to GPU (Use 11th Gen AVX2/AVX-512 + Rayon Instead)

| Module | Why GPU Is Wrong Here | Right Acceleration |
|---|---|---|
| **Codecs (`tiff_codecs.rs`, `flate2`, `weezl`, `ruzstd`, `openjp2`, `laz`, `lerc`)** | Huffman/LZ77/arithmetic bitstreams are inherently serial per block with heavy branching. GPU DEFLATE is brittle and slower than 8 CPU cores on small 256×256 tiles. | **CPU parallel tiles via `par.rs` + `flate2/zlib-rs` (AVX2/AVX-512) + `libzstd`**. Keep CPU cores dedicated to codecs while iGPU computes! |
| **Vector Topology (`ops/topology.rs`, `coverage_*.rs`, `jts_*.rs`, `polygonize.rs`, `contour.rs`)** | Exact `f64` predicates, DCEL/sweep-line pointer chasing, dynamic allocations, topological invariants. | **CPU only** (`rstar` + Rayon partition + SIMD bbox/clipping). |
| **Format Drivers (`gpkg`, `filegdb`, `parquet`, `hecras`, `hdf5`, `zarr`, `sqlite`, `vsi`)** | Disk/network/SQLite/Arrow I/O and schema parsing. | **CPU + async/parallel range I/O + zero-copy Arrow**. |
| **`terrio-crs` Coordinate Table & Single-Point Transforms** | Small point batches or metadata lookups. | **CPU AVX2/AVX-512 vectorized batch transform** (`transform_batch_simd`) for millions of coordinates; only offload to GPU when fused into `ops/warp.rs` tile shaders! |

---

## 3. Proposed `terrio::gpu` Architecture

### 3.1 Cargo Feature & Dependency Policy

Keep `terrio` 100% pure Rust, zero C dependencies, and zero overhead for callers who do not opt in:

```toml
# crates/terrio/Cargo.toml
[features]
# Opt-in pure-Rust GPU compute backend (DX12 on Windows, Vulkan on Linux/Windows,
# Metal on macOS, WebGPU on wasm32). Off by default.
gpu = ["dep:wgpu", "dep:bytemuck", "dep:pollster"]

# Runtime-dispatched x86-64 AVX2/AVX-512 / aarch64 NEON SIMD kernels (pure Rust).
simd = ["dep:pulp"] # or std::arch runtime dispatch with zero extra crates
```

- **Zero C dependencies**: `wgpu` (MIT/Apache-2.0) uses pure-Rust backends (`wgpu-hal` → DX12 / Vulkan / Metal / WebGPU) and `naga` for WGSL compilation—no CUDA Toolkit, no LLVM, no C++ compiler, no `libgdal`.
- **WASM compatibility preserved**: On `wasm32-unknown-unknown`, `pollster` is skipped and `terrio-js` exposes an `async fn initGpu()` hook backed by browser `navigator.gpu` (WebGPU), sharing the exact same WGSL shaders!

### 3.2 Fork Safety (`pthread_atfork` Integration with `src/par.rs`)

`terrio` has first-class Linux `fork()` safety (`crates/terrio/src/par.rs`) so Python `multiprocessing` never deadlocks. Vulkan/DX12 drivers spawn internal threads and hold driver locks that **break catastrophically across `fork()`**.

**Design rule for `crates/terrio/src/gpu/mod.rs`:**
1. **Strict Lazy Init**: Never probe or initialize `wgpu::Instance` at library load, CLI startup, or during `terrio::open()`. Initialize *only* on explicit GPU execution or `terrio::gpu::probe()`.
2. **Fork-Epoch Guard**: Mirror `par.rs`'s `FORKS: AtomicU64` counter. Store `(fork_epoch, Arc<GpuContext>)`. If a child process is forked after a parent initialized `GpuContext`, the child **never touches or drops the parent's GPU handles** (avoids Vulkan driver deadlock on drop!) and creates a fresh context lazily if requested.
3. **Explicit Handle Option**: Advanced Rust consumers (`fast-map`, `fast-preprocess`) can construct and hold a scoped `terrio::gpu::GpuContext` directly without touching process-global state at all.

### 3.3 Core Primitives in `crates/terrio/src/gpu/`

Rather than hardcoding `wgpu` calls inside each op, expose a clean, reusable internal/public compute runtime that downstream `ras-commander` crates can ALSO consume directly:

```text
crates/terrio/src/gpu/
├── mod.rs            # GpuContext, ComputeBackend (Auto | Cpu | Gpu | GpuStrict), AdapterInfo
├── probe.rs          # Adapter scoring: prefer DiscreteGpu > IntegratedGpu; detect UMA/iGPU
├── buffers.rs        # Ring-buffered staging + UMA zero-copy host-visible buffer allocator
├── pipeline.rs       # Cached compiled WGSL ComputePipelines & bind group layouts
├── tile_stream.rs    # Double-buffered CPU (codec/IO) <-> GPU (compute) tile-slab pipeline!
└── shaders/          # Embedded .wgsl compute kernels (validated at build/test via naga!)
    ├── dem_stencil.wgsl
    ├── warp_resample.wgsl
    ├── calc_fused.wgsl
    ├── neighbors.wgsl
    ├── proximity_jfa.wgsl
    ├── fill_smooth.wgsl
    ├── overview_avg.wgsl
    └── pointcloud_bin.wgsl
```

#### Key Innovation: `tile_stream.rs` (CPU Codec + iGPU Compute Overlap)

For Rocket Lake (`UHD 750 / P750`), **overlapping CPU tile decode/encode with iGPU compute** is the architectural secret that beats the shared DDR4 wall:

```text
Slot A: [CPU: Decode Tile Slab 0] ──► [iGPU: Compute Slab 0] ──► [CPU: DEFLATE Encode Slab 0]
Slot B:                               [CPU: Decode Tile Slab 1] ──► [iGPU: Compute Slab 1] ──► [CPU: DEFLATE Encode Slab 1]
```

- Each slab is bounded (e.g., 16–64 MiB, aligned to source GeoTIFF tile rows, respecting memory admission budgets).
- On **Integrated GPUs** (`adapter.get_info().device_type == DeviceType::IntegratedGpu`), `buffers.rs` checks whether `MAP_WRITE | STORAGE` / unified-memory buffer types are supported on DX12/Vulkan (Intel Gen12 supports `UPLOAD`/host-visible coherent memory directly!) to minimize redundant RAM copies.
- On **Discrete GPUs** (`P2200`, `1660 Ti`), double-buffered staging overlaps PCIe transfer with kernel execution.

### 3.4 Conformance & Precision Contract

`terrio` prides itself on pixel-for-pixel GDAL conformance. GPU execution MUST NEVER silently break that contract:

| Policy (`ExecutionPolicy`) | Behavior | Default? |
|---|---|---|
| `Cpu` | Existing GDAL/PDAL-conformance CPU path (upgraded with bit-exact AVX2/AVX-512 where proven) | **Yes (default)** |
| `GpuStrict` | Dispatches to GPU only when the kernel is qualified to match CPU within `0–1 ULP` (`f32` inputs, exact masks, no FMA contraction); falls back to CPU otherwise, or errors if `require_gpu = true` | Opt-in |
| `GpuFast` | Allows `f32` local-origin GPU paths (e.g., JFA proximity, fused WGSL `calc`, `f32` warp) with documented tolerance bounds (`<= 1e-4` relative / `<= 1 ULP` for `dem`) | Opt-in (`--gpu`, `gpu=True`, `TERRIO_GPU=1`) |
| `Auto` | Uses `GpuStrict`/`GpuFast` only when (a) a qualified adapter exists, (b) raster pixel count exceeds the adapter's break-even threshold (e.g. `>= 4M` pixels on UHD 750, `>= 1M` on Iris Xe / dGPU), and (c) arithmetic intensity exceeds the DDR4 break-even threshold | Opt-in via config/env |

---

## 4. Upstream (`opengeos/terrio`) vs. Private Fork (`terrio-clb`) Boundary

Because `terrio-clb` tracks upstream `opengeos/terrio`:
- **Keep GPU cleanly modularized**: Put all `wgpu` code inside `crates/terrio/src/gpu/` behind `#[cfg(feature = "gpu")]`, with minimal 3–5 line dispatch hooks at the top of `ops/dem.rs`, `ops/warp.rs`, `ops/proximity.rs`, `ops/neighbors.rs`, `ops/fill_nodata.rs`, `ops/calc/`, and `pointcloud/grid.rs`. This makes rebasing/merging upstream `opengeos/terrio` painless!
- **Upstream candidacy**: Once `gpu` feature + `dem`/`warp`/`proximity` pass conformance and benchmarks on Intel iGPU, NVIDIA, AMD, and Apple Metal, it is a strong candidate to propose upstream to `opengeos/terrio` (preserving MIT license and zero-C-dep ethos).
- **CLB-specific extensions**: Specialized hydraulic mesh-cell rasterization kernels and HEC-RAS `fast-map` / `fast-preprocess` shaders should live in those downstream crates, merely **reusing `terrio::gpu::GpuContext` and `tile_stream`** rather than polluting `terrio` with HEC-RAS-specific rules.
- **Downstream `ras-commander-fast-mesh` (Phase 3+ / Milestone 4+ consumer contract, synced 2026-12-07)**:
  - `fast-mesh` will consume `terrio-clb`'s opt-in `gpu` (`wgpu`) feature rather than growing separate `wgpu` plumbing, gated on Phase 0 kill-tests. DEM/proximity sizing is adaptive/greenfield-only (does not affect `legacy_701` HEC parity), so `fast-mesh` is explicitly a Phase 3+ consumer and does not pull GPU `dem`/`proximity` ahead of P0–P2.
  - Recorded API wishes for `terrio::gpu` when Phase 2/3 kernels are designed:
    1. **In-memory `f32` outputs (no file round-trip)** for `slope`, `TPI`, `TRI`, and `roughness` on a caller-supplied grid.
    2. **Distance-to-target (breakline SDF) in georeferenced units** (`ops::proximity`).
    3. **Composable smoothing / Lipschitz-limit pass in the same GPU residency** as the distance field (avoiding an intermediate host readback between SDF and sizing-field smoothing).
    4. **Per-call backend + thread selection** (`ComputeBackend` + `max_threads`, matching P0/Step 2C) and **byte-budgeted tiling** (`gpu_budget_bytes` accounted inside host memory limits on UMA).
    5. **Explicit per-kernel numerical contract** (`0 ULP` bitwise vs. documented bounded-ULP), because sizing fields directly drive mesh seed placement where silent FP32 drift alters generated meshes.

---

## 5. CLB Fleet Deployment Note: Proxmox LXC Intel iGPU Access

On bare-metal CLB Windows workstations (`CLB-08`, `CLB09`, engineer laptops), `wgpu` works immediately over **DirectX 12** and **Vulkan**. Per the 2026-12-07 Proxmox assessments (`H:\Backups\proxmox\working\clb01-igpu-assessment-20261207\ASSESSMENT.md`, `H:\Backups\proxmox\working\gpu-bench-node-pick-20261207\CLOSURE.md`, and `H:\Backups\proxmox\working\gpu-bench-clb13-clb07-20261207\CLOSURE.md`), **`CLB01` VM153 stays CPU-only** (`cpu: host` AVX-512, `VEN_1234` VGA; GVT-g/SR-IOV dead on Gen12 UHD 750; full passthrough not recommended), and three verified Linux Vulkan benchmark LXCs (all 4 vCPU / 4 GiB, `onboot=0`, stop when idle and always before Slurm GPU jobs or a `CLB07` Windows burst) are now live:
- **`CLB02` CT101 `gpu-bench`**: `ssh bench@192.168.3.230` — UHD 750 (`0x8086:0x4c8a`, ANV Mesa 22.3.6).
- **`CLB13` CT100 `gpu-bench-clb13`**: `ssh bench@192.168.3.243` — UHD P750 (`0x8086:0x4c90`, ANV; quietest host, load ~0.2–0.4).
- **`CLB07` CT100 `gpu-bench-clb07`**: `ssh bench@192.168.3.249` — GPU0 UHD 750 (`0x4c8a` ANV), GPU1 NVIDIA GTX 1660 Ti (`0x10de:0x2182`, driver `610.43.02`), GPU2 `llvmpipe` (single-CT Intel vs. NVIDIA A/B; sits outside `CLB07`'s admission hook under scoped dedication override, `CT213` untouched).
These sit alongside bare-metal `CLB-08` (`i9-11900KF` + `Quadro P2200`), `CLB04` (`Quadro P2200`), and bare-metal `CLB09`/Tiger Lake Iris Xe laptops.

On CLB Proxmox Slurm LXC nodes (`clb03`, `clb04`, `clb13`, `clb14`, `clb15` — Rocket Lake `i7-11700K` / `Xeon W-1370P`), `clb-slurm` currently marks `GPU not admitted`. To expose the host's Intel UHD 750 / P750 to Linux LXC jobs **without** exclusive PCIe passthrough:
1. Verify `/dev/dri/renderD128` exists on the Proxmox host (`i915` kernel module loaded).
2. Bind-mount `/dev/dri/renderD128` into the LXC container (`dev0: /dev/dri/renderD128,gid=render` in Proxmox 8/9) and install `mesa-vulkan-drivers` (Intel ANV Vulkan driver) inside the Apptainer image.
3. Multiple containers/jobs on the same host can share `/dev/dri/renderD128` concurrently via the kernel DRM scheduler; Slurm can optionally track `gres/igpu` to prevent oversubscription of the 32 EUs.
4. Keep CPU fallback seamless so CI nodes (`clb16`, `clb17`, `clb18`), `CLB01` VM153, and headless `-KF` hosts (`CLB08` without iGPU, or `CLB04` if P2200 is busy) continue working identically.
