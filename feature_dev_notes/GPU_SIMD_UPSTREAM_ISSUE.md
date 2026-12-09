Title: Measured speedups from SIMD, a compiled calc, and an opt-in wgpu GPU path: which would you take?

We prototyped CPU and GPU acceleration for terrio's compute-heavy raster ops and measured each one against current terrio, with transfers included for every GPU number. Some of the gains are large and exact; some ideas lose. This issue lists the results and asks which you'd accept as PRs before we write any of them.

Hardware: an 8-core Rocket Lake desktop CPU (8 threads, AVX2 and AVX-512), a Quadro P2200 on PCIe 3.0 (Vulkan via wgpu), and an Intel UHD 750 integrated GPU. CPU and GPU sides ran in the same process on an otherwise idle host. Medians of 5–15 runs; 16k² rasters unless noted.

## 1. CPU only: no new dependencies

| Change | Speedup over terrio today | Exactness |
|---|---|---|
| **Compile `calc` expressions** into a typed, fused, parallel loop, in place of the per-pixel interpreter. `pipeline` calc steps gain too | A+B: 2.77 s → 0.25 s (**11×**). A 3-step chain: 22.6 s → 0.13 s fused (**~170×**) | Bit-identical |
| **Runtime-dispatched SIMD for TIFF predictors** (`is_x86_feature_detected!`, scalar fallback, wasm unaffected) | Kernel: floating-point predictor f32 **18×**, horizontal u8/u16 **11–16×**. End to end, single thread: 1.05–1.24× on predictor-heavy writes | Byte-identical output on 26 end-to-end workloads (scalar, AVX2, AVX-512) |
| **SIMD for the 2×2 AVERAGE overview and vertical resampling passes** | u8 4.6×, u16 4.0×, f32 1.3×; vertical 8-tap 2.9–3.2× | Same parity test |
| **Parallel `fill_nodata`** (the same GDAL algorithm, holes searched in parallel) | 1.25× on a host with slow RAM (13.0 s → 10.4 s); memory-bandwidth bound | Bit-exact |

Notes:
- AVX-512 beat AVX2 only on the 8-tap vertical pass (+10–20%), and was slower on f64 predictors. We'd ship AVX2 kernels and add AVX-512 only where a kernel measures faster.
- Compression codecs take 58–95% of COG write time, and their main loops gain little from SIMD. SIMD helps around the codecs, not in them.

## 2. Opt-in GPU (`wgpu`, a Cargo feature that is off by default)

End to end, transfers included, against terrio's multithreaded CPU path:

| Op | GPU vs CPU | Exactness | Verdict |
|---|---|---|---|
| `fill_nodata` | 13.0 s → 1.17 s (**11×** over terrio, 6–9× over the parallel CPU port); 4k² similar | f64, **bit-exact** | Best candidate |
| Warp, bilinear / cubic, to EPSG:3857 | 4.6 s → 0.59 s (**5–8×**); 24k² similar | f32, ≤ 4 ULP (bilinear); ≤ 16 ULP on 0.001% of pixels (cubic) | Opt-in; strict GDAL mode stays on CPU |
| Fused hillshade → warp to 3857 | 3.7–5.4× | ±1 on 0.002% of pixels | Opt-in |
| Focal median, k ≥ 5 | 1.8–3.4× | Bit-exact | Yes |
| Proximity (jump flooding + 2 passes) | 1.9–2.6× over an exact CPU distance transform | 0.003% of pixels differ from exact | Opt-in approximate mode only |
| Hillshade / slope alone | 1.8–2.5× | f32 | Only inside a GPU-resident pipeline |
| Focal min/max, mean, Gaussian | ≤ 1× up to 2× at k = 31 | — | No |
| `calc` | ~0.2× (slower than the compiled CPU loop) | — | No |
| Any op on the integrated GPU | — | — | No: it shares RAM bandwidth with the CPU |

Every GPU result was limited by moving data, not by compute: warp's kernel was 16% of its end-to-end time, and a 16k² focal op paid ~0.75 s of transfers. A GPU feature would therefore need a transfer layer first: persistent mapped staging buffers, with double-buffered strips that overlap upload, compute and download. It would also need:
- a lazily initialised device context, made fork-safe the same way as `par.rs`;
- GPU memory counted inside terrio's existing working-memory admission;
- CPU/GPU parity tests with documented tolerances.

## What we'd send, if you want it

1. Compiled `calc` evaluator.
2. SIMD predictors and overview resampling.
3. Parallel `fill_nodata`.
4. *(Only if you want a GPU feature at all)* the `gpu` feature with the transfer layer and `fill_nodata`, then warp.

Each would be a separate PR with parity tests against the current path. Questions for you:
- Would you accept a `wgpu` dependency behind an off-by-default feature, or would you rather terrio stay CPU-only?
- For SIMD, do you prefer `core::arch` intrinsics with runtime dispatch, or a crate such as `fearless_simd`, which `zrip` already uses?

🤖 Generated with [Claude Code](https://claude.com/claude-code)
