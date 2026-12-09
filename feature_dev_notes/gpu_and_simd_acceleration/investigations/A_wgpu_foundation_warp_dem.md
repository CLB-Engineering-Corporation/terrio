# Investigation A: wgpu foundation, warp and DEM stencils

**Question.** Does an opt-in `wgpu` GPU path in terrio beat the current multithreaded CPU path
end to end, transfers included, for warp and the DEM stencils?

**Short answer.**

- **Warp: yes, clearly.** At 16k² and larger, bilinear and cubic reprojection run 7.7–10× faster
  end to end on Vulkan.
- **Fused hillshade → EPSG:3857 warp:** also yes, 7.3–8.7×.
- **Standalone DEM stencils: marginal on a discrete GPU.**
  - f32 hillshade and slope: 1.3–2.7× at 16k²+ (and up to 6× at 4k², where noise dominates).
  - Bit-exact f64 mode: 0.8–1.5×, which is break-even or slower.
- **Where the time goes:** host-side copies and transfers dominate, not the kernels. Device time is a
  minority of end-to-end time for every DEM op, so the dossier's 15–60× estimates describe kernel
  time only.
- **DX12 fails for the warp kernels.** They crash wgpu's DX12 pipeline creation on this machine, so
  Vulkan is the only working Windows backend for warp today.
- **Confidence:** every number was taken with the CPU saturated by other agents' builds. Treat the
  ratios as indicative until they are re-measured on a quiet machine (section 10).

| | |
|---|---|
| Upstream clone | `C:\Users\bill\src\terrio-gpu-a`, branch `main` at `f7f9221588f899a90f0545ef18bb11eb4e23fcb1` ("feat: remove wbraster dependency and clear RustSec audit ignores (#1567)") |
| Prototype | `C:\Users\bill\src\terrio-gpu-a\gpu-bench`: a standalone crate with its own `[workspace]` and feature `gpu` (off by default). Plus a research hook, `crates/terrio/src/ops/warp/gpu_proto.rs`, behind a new non-default terrio feature `gpu-proto` (+7 lines in `crates/terrio/Cargo.toml` and `ops/warp.rs`). All uncommitted on `main` of the clone; nothing pushed. |
| Machine | CLB-08: i9-11900KF (8 cores, no SMT, AVX-512, no iGPU), Quadro P2200 (5 GB, Pascal) on PCIe Gen3 x16, Windows 11, NVIDIA driver 582.67 |
| Toolchain | wgpu 31.0.1 / naga 31, pollster 1, bytemuck 1; release profile, `CARGO_BUILD_JOBS=4` |

## 0. Verdicts

| Op | Verdict | Key numbers (Vulkan, median end to end, CPU → GPU) | Main reason |
|---|---|---|---|
| Warp, bilinear | **GO** (opt-in, Vulkan first) | 16k²: 11.97 s → 1.20 s (10.0×); 24k²: 31.2 s → 3.34 s (9.3×) | The CPU spends its time in per-pixel transform and resampling; the GPU kernel is about 5% of that. Coordinates can be reproduced bit-identically. |
| Warp, cubic | **GO** (opt-in, Vulkan first) | 16k²: 17.3 s → 2.03 s (8.5×); 24k²: 50.8 s → 6.57 s (7.7×) | Same as bilinear; 4×4 taps make the CPU side even heavier. FXC cannot compile it (section 8). |
| Fused hillshade → 3857 warp | **GO** after warp lands | 16k²: 11.8 s → 1.62 s (7.3×); 24k²: 56.3 s → 6.46 s (8.7×) | Saves the intermediate raster and a whole CPU warp. Its kernel recomputes the hillshade per tap and could be about 3× cheaper. |
| Multidirectional hillshade (f32) | **NO-GO as a standalone default**; possible later as a `Fast` option | 16k²: 1.51 s → 0.56 s (2.7×); 24k²: 4.10 s → 1.96 s (2.1×) | Bound by memcpy and transfers. The kernel takes 15–31% of GPU end-to-end time. On a quiet machine an earlier 4k² run was break-even (CPU 43 ms vs GPU 25–60 ms). |
| Slope (f32) | **NO-GO** standalone | 16k²: 1.36 s → 0.63 s (2.1×); 24k²: 3.77 s → 2.99 s (1.3×) | The f32 output makes transfers 4× larger than hillshade's u8. |
| Hillshade / slope, bit-exact f64 mode | **NO-GO** | hs64 1.45–1.5×, slope64 0.81–0.94× at 16k²+ | The P2200 has 1/32-rate f64, so the kernel becomes the bottleneck. Only Vulkan exposes f64. |
| DX12 backend for warp and fused | **NO-GO today** | DEM kernels work (hs 1.6×, slope 1.2× at 16k²); the warp and fused pipelines crash the process | FXC rejects the cubic loop (X3511). Creating the pipeline dies with STATUS_ILLEGAL_INSTRUCTION, which an error scope cannot catch. |

## 1. Method and load conditions

- **Inputs.**
  - **Synthetic DEM.** A deterministic f32 DEM, generated in parallel:
    - EPSG:32615 UTM, 1 m pixels.
    - nodata −9999 in 24×24 holes on a 1531-px lattice, so the nodata paths are exercised.
    - Sizes: n = 4096, 16384 and 24576, giving 64 MiB, 1 GiB and 2.25 GiB inputs.
  - **Warp.** EPSG:32615 → EPSG:3857 using terrio's default options. That means the approximate
    transformer is on (error threshold 0.125) and `grid_invariant` spans are used.
- **CPU reference.** terrio's public API, in memory, with 8 rayon threads:
  - `ops::dem::dem(&ds, Hillshade{MultiDirectional} | Slope, ..)`
  - `ops::warp::warp(&[&ds], ..)`
  - Fused CPU: `dem` then `warp`.
- **GPU end-to-end timing.**
  - Starts from the same in-memory `f32` slice and ends with a host `Vec` of output pixels.
  - Includes the warp's coordinate plan (`gpu_proto::source_pieces`) and its encoding, every host
    copy into and out of the staging ring, all PCIe copies, the kernels and the waits.
  - Excludes device creation (reported separately, 0.24–1.3 s) and pipeline compilation (2–134 ms).
  - Each op's first GPU call is a cold run and is excluded. The CPU and GPU reps are interleaved.
- **Device time.** Measured with timestamp queries: upload, kernel and download for each strip,
  summed.
- **Statistics.** 5 reps per cell. The tables report the median, min–max, and spread =
  (max−min)/median.
- **Load noise (heavy).**
  - CPU load was sampled every 2 s during the campaign: mean 98–100%, median 100% at every size.
    Other agents' cargo builds (about 6 `rustc`) and about 41 Python processes were running.
  - Investigation B's GPU benchmark ran on the **same P2200** at the same time, with about 5 GB RSS.
    GPU utilisation samples ranged 0–100%, with 2.3–3.1 GB of VRAM in use.
  - Host `memcpy` on this machine measured only 3.7–6.4 GB/s single-threaded, and the parallel copy
    was sometimes slower (0.6 GB/s at 64 MiB).
  - Consequences:
    - Spreads of 35–140% are normal here.
    - The load hurts the CPU baseline more than the GPU path, which needs fewer CPU cycles, so the
      ratios likely **overstate** the GPU advantage on a quiet machine. For the DEM stencils this
      decides the verdict; for warp the margin is large enough to survive it.
    - CPU warp throughput (8–25 Mpx/s) is low for this CPU, which also suggests the CPU side is
      deflated by load.
- **Warp output sizes:** 4123×4143, 16491×16574 and 24737×24861. The 24k² CPU runs allocate about
  5 GB per op while investigation B held about 5 GB, so memory pressure may also have hurt that size.

## 2. Adapter probe (`gpu-bench/src/bin/probe.rs`)

wgpu enumerated four adapters:

1. Vulkan on the P2200.
2. DX12 on the P2200.
3. DX12 "Microsoft Basic Render Driver" (a CPU adapter).
4. GL on the P2200.

| | Vulkan / P2200 | DX12 / P2200 |
|---|---|---|
| Driver | NVIDIA 582.67 | 32.0.15.8267 |
| `SHADER_F64` | **yes** | no |
| `SHADER_INT64`, `SUBGROUP`, `MAPPABLE_PRIMARY_BUFFERS` | yes | yes |
| `SHADER_F16` | no | no |
| Timestamps (`TIMESTAMP_QUERY`, `…INSIDE_ENCODERS`, `…INSIDE_PASSES`) | yes, period 1 ns | yes, period 1 ns |
| `PIPELINE_CACHE` | yes | no |
| `max_buffer_size` | 4.00 GiB | 2.00 GiB |
| `max_storage_buffer_binding_size` | 2.00 GiB | 2.00 GiB |
| Workgroup: invocations / shared memory | 1536 / 48 KiB | 1024 / 32 KiB |
| `max_texture_dimension_2d` | 32768 | 16384 |
| Device creation (`request_device`) | 247 ms | 310 ms |
| Instance+adapter+device in the bench (single backend) | 0.24–0.47 s | 0.67–1.29 s |
| Naive 256 MiB transfer (`write_buffer`+submit+wait / copy+map+memcpy) | up 0.98 GB/s, down 0.63 GB/s | up 0.53 GB/s, down 0.48 GB/s |

- **Instance creation.** `Instance::new` with all backends took **1.9 s**. Most of that was the GL
  loader. Enumerating adapters took another 0.65 s.
- **No VRAM query.** wgpu exposes neither VRAM size nor free memory, only the buffer limits above.
- **Transfer rates.** The naive transfer numbers are far below PCIe Gen3. With the persistent staging
  ring (section 3), device-side copies reach about **4–8 GB/s** (16k² hillshade: 1 GiB uploaded in
  about 130 ms). The remaining cost is CPU `memcpy` into and out of mapped memory.

## 3. What was prototyped

All of this is in the clone, built only with `--features gpu`. Nothing GPU-related is in terrio's
default features.

| File | What it is |
|---|---|
| `crates/terrio/src/ops/warp/gpu_proto.rs` (283 lines, feature `gpu-proto`, `#[doc(hidden)]`) | Records the warp's source coordinates as **linear pieces** by replaying `Approx::transform_part` per output row (512-px `grid_invariant` spans, recursive split, exact fallback pixels). It also provides `reference_row` for a bitwise check against terrio's own `transform_row`. |
| `gpu-bench/src/gpu.rs` | Adapter selection (discrete first) and requested features (timestamps, f64 when present). Pipeline creation inside error scopes. A **persistent double-buffered staging ring** reused across calls. `run_strips`, which submits strip k and then drains strip k−1 and fills strip k+1 while the GPU works. Timestamp breakdown. |
| `gpu-bench/src/dem_gpu.rs` | Four WGSL kernels: multidirectional hillshade (u8) and slope (f32), each as an f32 "fast" variant and an f64 "exact" variant. Strips carry a one-row halo. |
| `gpu-bench/src/warp_gpu.rs` | Bilinear and cubic warp (GDAL `GWKBilinearResample4Sample` / `GWKCubicResample4Sample` semantics, including the bilinear fallback near edges and the centre-pixel validity skip). The fused hillshade → warp kernel. Greedy output-row strips whose source windows fit half the budget. |
| `gpu-bench/src/bin/{probe,bench,cpu_ref,hlsl_check}.rs` | Adapter probe; the benchmark; a CPU-only binary for the size comparison; an HLSL translation diagnostic for DX12. |
| `gpu-bench/results/*.log` | Raw campaign logs: `vulkan_{4096,16384,24576}.log`, `dx12_{4096,16384}.log`, `gpu_util.log`. |

### 3.1 Precision techniques that turned out to matter

- **Compilers reassociate f32 sums.** terrio's Horn numerators are f32 sums evaluated left to right,
  following GDAL 3.12. The Vulkan and DX12 shader compilers reorder them. That alone made 0.067% of
  hillshade pixels differ, and gave slope errors up to 65 536 ULP. WGSL has no `precise` qualifier.
  Two cures worked:
  - **Exact mode (f64).** Emulate every f32 add as `f32(f64(a) + f64(b))`. This is exact, cannot be
    reassociated, and gives **bit-identical** results. It needs `SHADER_F64`, so Vulkan only on
    NVIDIA/AMD; never DX12, Metal, Intel Xe or WebGPU.
  - **Fast mode (f32).** Route each partial sum through `bitcast<f32>(bitcast<u32>(v) ^ zero)`, where
    `zero` is a uniform the compiler cannot prove is 0. This pins the evaluation order on every
    backend at almost no cost. What remains is libm differences: GPU `atan`, `sqrt` and `cos` are
    not correctly rounded, and the Vulkan spec allows `atan` errors up to 4096 ULP. The prototype
    therefore ships its own Cephes-style `atan32` (fast mode) and a WGSL port of fdlibm `atan` in
    f64 (exact mode), matching terrio's `slope_tangent`.
- **Warp coordinates without f64.**
  - Each linear piece is sent as an integer plus an f32 fraction for its start point.
  - Its per-pixel step is split into a 12-bit "head", whose product `d × head` is exact for
    |d| ≤ 512, plus an f32 tail.
  - The source-coordinate fraction is then accurate to about 2e-7 px.
  - All interpolation accumulates in f32. The CPU accumulates in f64.

## 4. Parity against the CPU (Vulkan; DX12 identical where it ran)

**Coordinates.** The pieces were checked against `transform_row` on 40 evenly spaced rows. They are
**bit-identical**:

| Size | Points identical | Pieces | Pieces per row | Encoded size |
|---|---|---|---|---|
| 4k² | 169 043 / 169 043 | 37 287 | 9 | 1.7 MiB |
| 16k² | 676 131 / 676 131 | 546 942 | 33 | 25 MiB |
| 24k² | 1 014 217 / 1 014 217 | 1 218 189 | 49 | 56 MiB |

So the GPU needs about 2–3% extra bytes per output pixel for coordinates, not a coordinate grid.

**Pixel values.** ULP = distance in f32 representation. u8 outputs are compared as levels.

| Op | Pixels (24k²) | Differ | Max error | Distribution |
|---|---|---|---|---|
| Hillshade f32 (fast) | 603 979 776 | 5 798 (**0.00096%**) | 1 level | All differences are ±1 level |
| Hillshade f64 (exact) | 603 979 776 | **0** | 0 | Bit-identical |
| Slope f32 (fast) | 603 708 420 valid | 42.2% by ≥1 ULP | **≤4 ULP** (Vulkan), ≤16 ULP (DX12: 39 of 268M px at 16k²) | 0: 57.7%, 1: 38.5%, 2: 3.5%, 3–4: 0.21%; max_rel 3.4e-7, max_abs 9.5e-6° |
| Slope f64 (exact) | 603 708 420 valid | **0** | 0 | Bit-identical |
| Warp bilinear | 603 769 716 valid | 31.1% by ≥1 ULP | **≤4 ULP**; max_rel 3.1e-7, max_abs 1.2e-4 m | 46 nodata mismatches |
| Warp cubic | 603 769 716 valid | 56.0% by ≥1 ULP | **≤16 ULP**; max_rel 4.8e-7, max_abs 1.8e-4 m | 46 nodata mismatches |
| Fused hillshade → warp (u8) | 614 986 557 | 10 945 (**0.0018%**) | 1 level | All differences are ±1 level |

- **Stable across sizes.** The same fractions hold at 4k² and 16k². For example, fast hillshade
  differs on 0.00091% of pixels at 4k² and 0.00092% at 16k²; the warp has 15 nodata mismatches at
  4k² and 35 at 16k².
- **Warp nodata mismatches.** All come from pixels where terrio's CPU path retries a source-boundary
  pixel with an exact transform: about one per 10M pixels. Matching them needs the retry encoded as
  a one-pixel piece.
- **What remains in the warp.** The remaining warp differences are f32 against f64 accumulation.
  An f64 warp kernel would be bit-exact only on Vulkan, and would be far slower on consumer and
  workstation Pascal/Ampere cards.

## 5. Performance (Vulkan)

**End to end, median of 5 interleaved reps.** Entries are median ms with [min–max] and spread.

| Op | n | CPU (terrio) | GPU end to end | Speedup |
|---|---|---|---|---|
| Hillshade f32 | 4096 | 755 [438–4024] 475% | 125 [70–153] 67% | 6.0× |
| | 16384 | 1 510 [1 067–1 603] 35% | 562 [483–958] 84% | **2.7×** |
| | 24576 | 4 098 [2 557–4 821] 55% | 1 962 [1 486–2 754] 65% | **2.1×** |
| Hillshade f64 exact | 4096 | 465 [182–894] 153% | 154 [80–308] 149% | 3.0× |
| | 16384 | 1 383 [874–1 397] 38% | 932 [901–956] 6% | 1.5× |
| | 24576 | 3 228 [2 926–3 369] 14% | 2 229 [2 018–2 282] 12% | 1.45× |
| Slope f32 | 4096 | 218 [164–246] 38% | 162 [106–266] 98% | 1.3× |
| | 16384 | 1 359 [893–2 214] 97% | 633 [445–1 179] 116% | 2.1× |
| | 24576 | 3 768 [3 245–5 479] 59% | 2 989 [2 236–4 360] 71% | **1.3×** |
| Slope f64 exact | 4096 | 253 [205–292] 34% | 180 [156–305] 82% | 1.4× |
| | 16384 | 1 124 [978–1 556] 51% | 1 387 [1 289–1 816] 38% | **0.81×** |
| | 24576 | 3 799 [3 111–4 117] 26% | 4 047 [3 788–5 046] 31% | **0.94×** |
| Warp bilinear | 4096 | 2 038 [1 778–3 069] 63% | 748 [522–1 158] 85% | 2.7× |
| | 16384 | 11 975 [7 270–24 183] 141% | 1 200 [767–2 406] 137% | **10.0×** |
| | 24576 | 31 157 [22 330–32 834] 34% | 3 336 [3 025–6 890] 116% | **9.3×** |
| Warp cubic | 4096 | 1 283 [936–2 337] 109% | 275 [252–626] 136% | 4.7× |
| | 16384 | 17 320 [14 117–21 152] 41% | 2 026 [1 676–2 652] 48% | **8.5×** |
| | 24576 | 50 822 [40 427–52 787] 24% | 6 566 [3 633–6 963] 51% | **7.7×** |
| Fused hs → 3857 warp | 4096 | 604 [492–1 681] 197% | 127 [104–234] 102% | 4.8× |
| | 16384 | 11 828 [11 584–20 351] 74% | 1 619 [1 307–1 901] 37% | **7.3×** |
| | 24576 | 56 273 [52 759–59 716] 12% | 6 462 [5 369–9 367] 62% | **8.7×** |

For the fused CPU path, the hillshade takes about 10% and the warp about 90%. At 16k² the hillshade
took 1.0–1.9 s and the warp 9.8–18.4 s; at 24k² they took 5.4–7.7 s and 47–53 s.

### 5.1 Where the GPU time goes (the median rep of each cell)

- **Device columns** are summed GPU timestamps.
- **CPU fill / drain** is the host `memcpy` into and out of mapped staging memory, including waits.
- **Plan + encode** is the warp's coordinate pieces, built on the CPU with rayon.
- **Columns overlap**, because the ring pipelines them, so they do not add up to the end-to-end time.

| Op | n | e2e | Plan + encode | Device upload | **Device kernel** | Device download | CPU fill | CPU drain (of which waiting on GPU) |
|---|---|---|---|---|---|---|---|---|
| Hillshade f32 | 16384 | 562 | – | 130 | **174** | 68 | 326 | 226 (71) |
| Hillshade f32 | 24576 | 1 962 | – | 187 | **297** | 109 | 1 206 | 739 (30) |
| Hillshade f64 | 16384 | 932 | – | 141 | **716** | 60 | 190 | 734 (663) |
| Slope f32 | 16384 | 633 | – | 205 | **121** | 193 | 207 | 415 (110) |
| Slope f32 | 24576 | 2 989 | – | 563 | **377** | 581 | 908 | 2 048 (99) |
| Slope f64 | 24576 | 4 047 | – | 510 | **1 879** | 550 | 1 299 | 2 716 (666) |
| Warp bilinear | 16384 | 1 200 | 197 + 64 | 281 | **150** | 255 | 318 | 588 (214) |
| Warp bilinear | 24576 | 3 336 | 665 + 207 | 713 | **372** | 594 | 931 | 1 469 (226) |
| Warp cubic | 24576 | 6 566 | 928 + 421 | 498 | **740** | 425 | 2 019 | 3 117 (1) |
| Fused | 16384 | 1 619 | 245 + 119 | 225 | **853** | 95 | 398 | 828 (578) |
| Fused | 24576 | 6 462 | 1 140 + 412 | 472 | **1 465** | 169 | 2 898 | 1 924 (190) |

What the breakdown shows:

1. **The kernels are fast; the host copies are not.**
   - The f32 hillshade kernel processes 268 Mpx in 174 ms, about 1.5 Gpx/s.
   - Against the CPU baseline, kernel time alone is 8.7× faster for hillshade and **80× faster for
     warp**. That is where the dossier's numbers come from.
   - End to end, the CPU `memcpy` into and out of mapped memory (fill and drain) is the largest item
     for every f32 op. It runs at about 2–3 GB/s on this saturated machine.
2. **On a discrete GPU, a DEM stencil cannot win by much.** Hillshade reads 4 bytes and writes 1 per
   pixel; slope reads 4 and writes 4. Both copies cost as much as the CPU stencil itself, which
   terrio already vectorises and parallelises.
3. **Warp wins because the CPU's cost is computation, not bytes.** The CPU spends 45–120 ns per
   output pixel, under load, on the transform and the 4- or 16-tap resample. The GPU path's
   CPU-side cost is the plan (about 0.7 ns/px) plus the copies.
4. **The f64 exact mode is kernel-bound.** The P2200 runs f64 at 1/32 rate, so its kernels take
   4–5× the f32 kernels and the drain waits on the GPU.
5. **The fused kernel is compute-heavy.** It recomputes the 3×3 hillshade for each of the 4 bilinear
   taps. A version that writes the hillshade strip into a device-only buffer first (no PCIe
   transfer) would cut the kernel by about 3×.
6. **Strip budget matters.** From an earlier sweep (16k², same machine):
   - DEM ops prefer 64–128 MiB strips with a persistent ring. That was 2–4× faster than
     whole-raster buffers allocated per call.
   - Warp prefers larger strips. Rotated rows make row-strip source windows overlap: source
     re-upload was 3.4× at 48 MiB and 1.13× at 384 MiB. 2D output tiles would remove that.
7. **First-call costs.** Each op's cold first call, which pays for ring allocation, first-touch and
   driver warm-up, ranged from no slower than the median to 2.1 s slower (24k² warp: 5.4 s against
   a 3.3 s median). Pipeline compilation took 2–8 ms for the f32
   kernels and 125–134 ms for the f64 kernels, which have fdlibm inlined.

### 5.2 DX12 (same machine and card, f32 kernels only; warp and fused crashed, see section 8)

| Op | n | CPU | GPU end to end | Speedup |
|---|---|---|---|---|
| Hillshade f32 | 4096 | 453 [164–500] 74% | 112 [47–165] 105% | 4.0× |
| | 16384 | 2 515 [1 808–4 116] 92% | 1 612 [1 192–2 042] 53% | 1.6× |
| Slope f32 | 4096 | 352 [194–434] 68% | 211 [145–297] 72% | 1.7× |
| | 16384 | 2 115 [2 009–2 862] 40% | 1 715 [1 362–2 699] 78% | 1.2× |

- **Slower than Vulkan.** At 16k², DX12's GPU end-to-end time was 2.7–2.9× the Vulkan run's
  (hillshade 1 612 ms vs 562 ms; slope 1 715 ms vs 633 ms). The two runs were about 20 minutes apart
  under the same saturating load. The CPU column is also higher here, which shows the load drifted
  between runs.
- **Other costs.** DX12 device creation is 2–3× Vulkan's, and DX12 has no pipeline cache.

## 6. Design sketch: `terrio::gpu` (checked against the real code)

### 6.1 Shape

```text
crates/terrio/src/gpu/            (#[cfg(feature = "gpu")], never default)
├── mod.rs        GpuContext, ComputeBackend {Cpu, Auto, Gpu}, Precision {Exact, Fast}, probe()
├── fork.rs       lineage guard (mirrors par.rs)
├── ring.rs       persistent staging ring + strip/tile runner (the prototype's gpu::run_strips)
├── budget.rs     host/device byte accounting
└── kernels/      dem.wgsl, warp.wgsl, fused.wgsl (+ naga validation test per backend)
```

```rust
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    f64: bool,                               // SHADER_F64: Vulkan on NVIDIA/AMD; never DX12, Metal, Intel Xe, WebGPU
    ring: Mutex<StagingRing>,                // 2 slots x (in_stage, in_dev, out_dev, out_stage), grown on demand, reused
    pipelines: Mutex<HashMap<KernelKey, wgpu::ComputePipeline>>,
    budget: GpuBudget,
}
```

- **Public surface.** A `backend: ComputeBackend` field on `DemOptions` and `WarpOptions`, defaulting
  to `Cpu`.
- **Precision.** `Precision::Exact` is selectable only when `ctx.f64` is true. Otherwise it is a
  documented error, and `Auto` falls back to the CPU.
- **CLI.** `--gpu` and `--gpu-precision exact|fast`.

### 6.2 Lazy initialisation

- **Nothing touches wgpu early.** Not at library load, CLI start-up, `open()`, or in `Default` option
  values. Only an op called with `Gpu` or `Auto`, or `terrio::gpu::probe()`, initialises it.
- **Initialisation costs 0.24–1.3 s once per process** (section 2). Pipeline compilation adds
  2–134 ms per kernel, and `PIPELINE_CACHE` is available on Vulkan to persist it. Consequences:
  - `Auto` should engage only above a pixel threshold: warp ≥ ~4 Mpx of output, never for DEM by
    default.
  - The CLI should never pick the GPU without `--gpu`.
- **Request only the needed backends.** Ask for `VULKAN | DX12 | METAL` and build wgpu without GL.
  Enumerating the GL adapter is the slowest part of instance creation (1.9 s with all backends), and
  GL pulls in `glow`, `khronos-egl` and `glutin_wgl_sys`.
- **Prefer Vulkan over DX12 on Windows** (section 8).

### 6.3 Fork safety (mirrors `par.rs`, but stricter)

**How `par.rs` works today.** It keeps one pool per process, published once and tagged with the fork
generation `FORKS`, which the `pthread_atfork` child handler increments. A child that finds a pool
from an earlier generation leaves it alone, neither using nor dropping it, and starts its own.

The GPU context can copy the first half of that rule but not the second:

```rust
static CTX: AtomicPtr<Started> = AtomicPtr::new(null_mut());   // Started { forks: u64, ctx: GpuContext }, never freed
static TOUCHED: AtomicBool = AtomicBool::new(false);           // this process initialised a device
static INHERITED: AtomicBool = AtomicBool::new(false);         // an ancestor had, before forking

pub fn context() -> Result<&'static GpuContext> {
    let forks = crate::par::fork_generation();                 // today pub(super) in par::native: widen to pub(crate)
    match unsafe { CTX.load(Acquire).as_ref() } {
        Some(s) if s.forks == forks => Ok(&s.ctx),
        _ if INHERITED.load(Acquire) => Err(Error::Unsupported(
            "a GPU device was initialised before this process was forked: GPU work in a forked child is refused".into())),
        _ => start(forks),                                     // publishes, sets TOUCHED; never drops an older one
    }
}
// par.rs child(): add `gpu::INHERITED.fetch_or(gpu::TOUCHED.load(SeqCst), SeqCst)` (atomics only, async-signal-safe).
```

- **Never touch the parent's handles in the child.** The parent's `Device` and `Queue` are never used
  or dropped there. Dropping them would call into a driver whose threads do not exist in the child,
  which is the same failure `par.rs` avoids for rayon.
- **Unlike rayon, a child must not start a fresh device if its parent had one.**
  - Vulkan and DX12 user-mode drivers keep process-global state and internal threads. The NVIDIA
    driver, like CUDA, does not support use after fork.
  - A child of a parent that never touched the GPU may initialise normally.
  - `Auto` turns the refusal into a silent CPU fallback; an explicit `Gpu` gets the error.
  - Python `multiprocessing` users get `spawn`/`forkserver` advice in the error message.
- **No `prepare` work is needed.** There is nothing to drain, because the child never touches the
  inherited device.
- **Test.** Add a test like `par::in_child`: initialise the GPU, fork, then call `dem` in the child
  with `Auto` (expect the CPU result and no hang) and with `Gpu` (expect the error). CI without a GPU
  covers it with lavapipe.

### 6.4 Memory budget inside terrio's admission

**Where admission actually lives.** It is not in `memory.rs`, which opens and writes datasets from
bytes. It is spread over per-op budgets and one process-wide cap:

- `dataset::fallible::usable_memory()`: the process's physical/cgroup/rlimit cap (GDAL's rule).
- `DemOptions::max_memory_mib`: strip height of `dem_to_path`, about 3 input plus 3 output strips in
  flight.
- `WarpOptions::memory_limit` (`-wm`, chunking) and `TERRIO_WARP_SUM_MAX_BYTES`.
- zarr's rule in `drivers/zarr.rs::at_once`: decode while buffers take at most half of usable memory.

The GPU budget plugs into those, not beside them:

- **Host bytes.**
  - The staging ring is 2 × (input strip + output strip) of mapped memory. On a discrete GPU that is
    host RAM (pinned or BAR).
  - It counts against the same op budget as the CPU path's strips (`max_memory_mib` /
    `memory_limit`), and the ring is sized from that budget.
- **Device bytes.**
  - wgpu exposes no VRAM size or free-memory query, only the buffer limits (`max_buffer_size` 4 GiB
    on Vulkan and 2 GiB on DX12; binding size 2 GiB on both).
  - The context takes a device budget, as an option or `TERRIO_GPU_MEMORY_MIB`, defaulting to
    512 MiB. Every binding is capped at the binding limit.
  - If an allocation fails, an error scope catches it; the runner halves the strip, retries once,
    then falls back to the CPU.
  - The 16k² and 24k² runs here used 128 MiB (DEM) and 384 MiB (warp) of staging per slot. The
    device peaked at 2.3–3.1 GB in use, shared with investigation B.
- **UMA / iGPU.** Device bytes are host bytes there, so count them once, against the host budget.

### 6.5 Double-buffered `tile_stream` (prototyped as `gpu::run_strips`)

```text
CPU:  fill k+1 ─┐  drain k-1 ──┐  fill k+2 ...
GPU:   [up k | kernel k | down k] [up k+1 | kernel k+1 | down k+1] ...
```

- **Two reusable slots.** Each slot holds {upload staging, device input, device output, readback
  staging}, reused across calls. Strip k is submitted without waiting; the CPU then drains strip k−1
  and fills strip k+1.
- **What actually overlaps.** wgpu has one queue, so a slot's copies and kernel are serialised on the
  device. The overlap is CPU memcpy and planning against GPU work. That is the right overlap, since
  CPU copies dominate (section 5.1).
- **Feasibility against the real code.**
  - **DEM.** `ops/dem.rs::dem_in_strips` already runs `strips::pipelined(read, work)` with
    read-ahead. The GPU hook replaces `Terrain::compute` per strip and keeps the halo logic
    (`span()`).
  - **Warp.** `transform_row` is reachable per output row. `gpu_proto::source_pieces` records its
    linear pieces bit-identically (verified, section 4), so each strip needs about 0.2–5 MB of
    pieces instead of a coordinate grid. `warp_to_path` should move from row strips to 2D tiles for
    the GPU path, to stop re-uploading overlapping source windows.
- **One copy cannot be removed** through wgpu 31's safe API. Mapped upload memory is a `WriteOnly`
  view, so a decoder cannot write tiles straight into it, and the decoded strip is copied in. On a
  saturated CPU that copy is the bottleneck (section 5.1). Possible remedies:
  - Fill staging with several threads. The prototype already does this, but it gained little under
    100% load.
  - `MAPPABLE_PRIMARY_BUFFERS` on UMA devices.
  - Decoding straight into the mapped slice via `split_at` chunks, if terrio's decoders accept a
    `&mut [MaybeUninit<f32>]`-like sink.

## 7. Costs

| Item | Measured |
|---|---|
| New crates (`cargo tree`, beyond terrio's own) | **+50 on Windows, +39 on Linux, +29 on wasm32**. Examples: `naga`, `wgpu-core`, `wgpu-hal`, `ash`, `gpu-allocator`, `glow`, `khronos-egl`, `glutin_wgl_sys`, `renderdoc-sys`, `windows` 0.62 crates. No C compiler is needed. With `default-features = false` and no GL, `glow`, `khronos-egl` and `glutin_wgl_sys` go away. |
| Cold build, wgpu alone, release, `-j4` | **4 min 48 s** on the loaded machine. Turning on the feature also rebuilds terrio, because feature unification changes its fingerprint. |
| Binary size | **+11.8 MB**. A CPU-only binary was 87.9 MB; with `gpu` it was 99.7 MB. The size is the same whether or not the GPU path is called, so this is a fixed cost of the feature. |
| wasm32 | `cargo check --target wasm32-unknown-unknown --lib --features gpu` **passes** (5 min 00 s), but the path does not work as-is. `pollster::block_on` cannot block on the browser main thread, WebGPU has no f64, and the WebGPU backend needs `web-sys` plumbing. The kernels are portable WGSL (fast mode), but a wasm GPU path is a separate async API. Keep `gpu` out of terrio's wasm build. |
| Upstream CI | The `cargo hack check -p terrio --each-feature` job would build wgpu once more (estimated +5 min, from the local cold build). `cargo about --all-features` picks up the new crates' licences; they were not audited here, and the accepted-licence list may need entries. The wasm32 job is unaffected if `gpu` stays off there. ubuntu-latest has no GPU. |
| GPU testing in CI | Two layers. (1) **naga validation** of every kernel for SPIR-V, HLSL and MSL. This is cheap, needs no GPU, and would have caught the DX12 failure below at translation time if it also ran FXC/DXC. (2) **lavapipe** (Mesa's CPU Vulkan) on the self-hosted clb-slurm Linux runners for correctness and fork tests (its f64 support for the Exact kernels is to be confirmed). Real-GPU performance runs should be manual or nightly on a CLB GPU host, never a PR gate. No macOS runners: Metal stays untested in CI, as CLB policy requires. |
| Maintenance | WGSL kernels must mirror GDAL-derived CPU code: evaluation order, fallbacks and nodata rules. The prototype needed opaque-zero guards and its own `atan` to reach the parity in section 4. Each new op roughly doubles its parity-test surface. |

## 8. DX12 findings (blocking for warp on DX12)

- **The crash.**
  - Creating the warp and fused compute pipelines on DX12 kills the process with
    **`STATUS_ILLEGAL_INSTRUCTION` (0xC000001D)** inside `Device::create_compute_pipeline`.
  - It happens at n = 1024 too, with `WGPU_DX12_COMPILER=fxc` or `dxc`. `dxcompiler.dll` is not
    installed, so the DXC setting effectively falls back to FXC.
  - wgpu error scopes do not catch it, because it is a native fault, not a wgpu error.
  - The DEM kernels compile and run on DX12 with the same parity as Vulkan.
- **What `gpu-bench/src/bin/hlsl_check.rs` shows.**
  - naga translates all kernels to HLSL SM 5.1 and 6.0 without errors.
  - Compiling that HLSL with the system `D3DCompiler_47.dll` (FXC):
    - **Warp: fails cleanly with `X3511: forced to unroll loop, but unrolling failed`.** The cause is
      the cubic 4×4 tap loop, likely because naga's loop-bounding counters make it look unbounded to
      FXC. The bilinear op uses the same shader module, so it fails too.
    - **Fused: compiles standalone.** So the in-process crash is in the D3D12 runtime or driver path,
      or in wgpu's handling of the failed compile. It was not root-caused further (time-boxed).
- **Consequences.**
  - (a) Unroll the cubic taps by hand in WGSL. That is cheap and probably fixes the FXC error.
  - (b) Ship or require DXC (`dxcompiler.dll` + `dxil.dll`) if DX12 is supported at all.
  - (c) On Windows **prefer Vulkan**. It is faster (section 5.2), has f64 and a pipeline cache, and
    works.
  - (d) Validate every kernel per backend before an op can select it. A pipeline-creation crash takes
    the host process with it, including a Python interpreter, which is unacceptable for a library.
    The safe pattern is to compile all kernels at `GpuContext` creation, behind an allow-list of
    known-good backend and driver combinations, and fall back to the CPU otherwise.

## 9. Go / no-go per op, with reasons

- **Warp (bilinear, cubic): GO, opt-in, Vulkan first.**
  - 8–10× end to end at 16k²+ on a 2019-era workstation card, with ≤4 ULP (bilinear) and ≤16 ULP
    (cubic) parity and coordinates bit-identical to terrio.
  - The coordinate plan fits the existing `Approx`/`grid_invariant` machinery through a small hook,
    so no new transformer is needed.
  - Even if the CPU baseline is 2–3× faster on a quiet machine, the margin stays above about 3×,
    because the GPU path's own CPU work (plan + copies) is about 0.5–1.5 s at 16k².
  - Fast mode only: f64 accumulation would be bit-exact but impractical on cards with 1/32-rate f64.
- **Fused hillshade → 3857: GO, but after warp** (it reuses warp's plan, ring and kernels).
  - 7–9×, the largest absolute saving: 56 s → 6.5 s at 24k².
  - Use it where tile and web-map pipelines produce shaded web-mercator output.
  - Improve the kernel by computing the hillshade strip into a device buffer once.
- **Hillshade (f32): NO-GO as a default; revisit as `--gpu` + `Fast` with an iGPU/UMA measurement.**
  - On a discrete GPU the transfer and copy floor makes it 1.3–2.7× under load, and about break-even
    when quiet.
  - It becomes interesting only fused into a GPU pipeline (warp, tiling) or on UMA, where copies
    vanish.
- **Slope (f32): NO-GO.** Same reasons as hillshade, and 4-byte output: 1.3× at 24k² while the CPU
  was saturated.
- **Exact (f64) mode for DEM: NO-GO.** It is bit-exact and impressive as a proof, but slower than or
  equal to the CPU on this card, and unavailable on DX12, Metal, Intel and WebGPU.
  - If terrio needs a GPU parity guarantee, use the fast mode's documented ≤1-level hillshade and
    ≤4-ULP slope tolerance instead.
- **DX12: NO-GO for now.** It works for the DEM kernels but crashes the process for warp (section 8).
- **wasm32 / WebGPU: out of scope.** The feature compiles but needs a separate async API and has no
  f64.

## 10. Recommended next step

1. **Re-measure on a quiet machine before committing to an API.**
   - Run `gpu-bench` with no concurrent builds or GPU users, to firm up the CPU baselines,
     especially warp.
   - Run it on one host with an integrated or UMA GPU (Intel Xe or Apple-class) to settle the DEM
     question.
   - One command per size (section 11). About 30 minutes of machine time.
2. **Land the plumbing behind a non-default `gpu` feature (one PR).**
   - `gpu::context()` with the fork rule from 6.3 (`par::fork_generation` widened to `pub(crate)`,
     plus the `INHERITED` atomic in the atfork child).
   - The staging ring and strip runner from 6.5, the budget hooks from 6.4, and `ComputeBackend` on
     `WarpOptions`.
   - The `gpu_proto::source_pieces` recorder promoted to a real `ops/warp/pieces.rs`.
   - naga validation tests for all kernels on all backends.
   - A lavapipe job on the clb-slurm Linux runners.
3. **First op: bilinear and cubic warp through `warp_to_path`.**
   - Use 2D tiles, unroll the cubic loop by hand, and handle the boundary-retry pixel.
   - Vulkan only at first; DX12 behind an allow-list once DXC is available and the crash is understood.
4. **Second op: fused hillshade → warp**, as an option of the tiling and web-map path, not a new
   public op.
5. **Shelve standalone DEM GPU kernels.** Keep the WGSL, which has parity-proven Fast and Exact
   variants, in the repository's research notes. Invest the DEM effort in the SIMD/CPU track instead.

## 11. Reproduce

```bash
cd C:/Users/bill/src/terrio-gpu-a/gpu-bench
CARGO_BUILD_JOBS=4 cargo build --release --features gpu
./target/release/probe.exe                                     # adapters, limits, naive transfers
./run_bench.sh --n 16384 --reps 5 --backend vulkan \
    --ops memcpy,hs,hs64,slope,slope64,warp,cubic,fused        # prints TIME/parity/LOAD lines
./target/release/hlsl_check.exe                                # naga -> HLSL for every kernel
results/run_all.sh                                             # the full campaign used here (about 25 min)
```

`run_bench.sh` wraps `bench.exe` with a CPU-load sampler. `bench.exe --help`-style flags are
`--n --reps --budget-mib (DEM, 128) --warp-budget-mib (384) --ops --backend vulkan|dx12 --skip-cpu`.
