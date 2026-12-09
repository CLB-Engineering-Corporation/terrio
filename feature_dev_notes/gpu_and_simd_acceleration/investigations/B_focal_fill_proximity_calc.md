# Investigation B: GPU (`wgpu`) vs multithreaded CPU for focal stats, fill-nodata, proximity, and calc

**Status:** measured prototype results, 2026-12-08. These numbers replace the unverified speedup estimates in [`EVALUATION_AND_ARCHITECTURE.md`](../EVALUATION_AND_ARCHITECTURE.md) for these four ops.
**Question:** For terrio's high-arithmetic-intensity raster ops, does an opt-in `wgpu` path beat the multithreaded CPU path end to end, transfers included? At what kernel and raster sizes?

## TL;DR (verdicts)

| Op | GPU verdict | Crossover, end to end, this machine | GDAL-conformant exactness on GPU? |
|---|---|---|---|
| `fill_nodata` (4-quadrant + IDW + smoothing) | **GO (highest ROI)** | GPU wins at every size tested: 14–17× at 4k², 9–14× at 16k²/20k² (exact f64 variant) | **Yes, bit-exact.** Needs native f64 IDW (4 terms per pixel, cheap even at 1:32 FP64). Without FP64 (iGPU), double-single gives 1–4 ULP on ~0.0005% of pixels. |
| `neighbors`, **median** | **GO** | Wins from k=3 (1.4–2×); 5–5.5× at k=5–9 (16k²) | **Yes, bit-exact** (all k, all sizes) |
| `neighbors`, **min/max** | **GO for k ≥ 9** | Ties at k ≤ 9 at 16k²; 1.8× at k=15, 2.8–3.3× at k=31 | **Yes, bit-exact** |
| `neighbors`, **mean / Gaussian** | **CONDITIONAL GO, k ≥ 15** (GpuFast/double-single) | Ties or loses at k ≤ 9 (16k²); 1.1–1.6× at k=15; 1.7–3.8× at k=31 | Bit-exact only with native f64, which on this NVIDIA card is slower than CPU for k ≥ 9. Double-single: 1 ULP on 0.0004–0.018% of pixels. Plain f32: 1–139 ULP on 39–93% of pixels. |
| `proximity` | **NO-GO for conformant mode**; optional fast/exact-EDT mode only | JFA 3.6 s vs terrio 17.1 s at 16k² (4.7×). terrio's path is **serial**: a parallel exact CPU EDT already gets 1.6× (11 s, loaded CPU). | **Impossible**: GDAL's algorithm is an order-dependent serial propagation and is not itself an exact EDT (wrong on 0.12–0.32% of pixels). JFA+2 is the best GPU variant (0.0025–0.0055% wrong vs exact EDT, max 1.3–3.9 px). |
| `calc` / `pipeline` fused WGSL | **NO-GO on discrete GPU; GO for CPU-side fusion/compilation** | GPU single op 3.5 s vs terrio 4.8 s vs **native CPU loop 0.47 s** (16k²); fused chain GPU 2.5 s vs terrio 25–35 s vs **native fused CPU loop 0.24 s** | Yes, bit-exact (codegen from terrio's `Expr` AST) |

**The single most important finding: transfers dominate.** At 16k², GPU kernel time for focal k≤9, fill and calc is 0.03–0.7 s. Moving the raster over PCIe costs 1.2–2.5 s in this prototype; with best-case staging, wgpu manages 3–4 GB/s up and 2.8 GB/s down. A GPU path pays off only when (a) the kernel costs far more than the transfer (large k, median, fill), or (b) data stays resident on the GPU across several ops (a GPU-resident `pipeline`).

**Second finding: two of the four CPU baselines are not the multithreaded CPU path the question assumes.** terrio's `proximity` and `fill_nodata` are **single-threaded**, and terrio's `calc` is an interpreter about **10× below** memory bandwidth. Some of the reported "GPU speedup" for those ops can be had on the CPU, with zero driver risk (see Recommended order of work).

## Setup

| Item | Value |
|---|---|
| Upstream code | `opengeos/terrio` `main` @ `f7f9221588f899a90f0545ef18bb11eb4e23fcb1` (2026-12-08, "remove wbraster dependency…"), fresh native-git clone |
| Prototype | `C:\Users\bill\src\terrio-gpu-b\gpu-bench\` (standalone crate, own `[workspace]`, `gpu` feature → `wgpu` 30.0.2 + `pollster` + `bytemuck`; terrio as a path dependency, `default-features = false`) |
| Machine | CLB-08: i9-11900KF (8 cores / 16 threads, AVX-512, no iGPU), 64 GB RAM. Quadro P2200 5 GB, driver 582.67, PCIe 3.0 x16 |
| wgpu backend | **Vulkan** (wgpu's default pick). `max_storage_buffer_binding_size` = 2 GiB−4. `SHADER_F64` supported. DX12 exited silently at device creation (not investigated). |
| Build | `--release`, `CARGO_BUILD_JOBS=4`, debug info off |
| Sizes | 4096² (16.8 Mpx), 16384² (268 Mpx), 20480² (419 Mpx; "larger size"). Float32. GPU work is strip-tiled with halos, 256 MiB per strip buffer. |
| Repetitions | GPU: 1 warm-up (pipeline compile) + 5 timed. CPU: 5 timed at 4k², 3 at 16k²/20k² when a single run exceeded ~5 s (a deviation from "≥ 5"; spread reported). Table cells are **median** seconds, with [min–max] where useful. |
| CPU path timed | terrio's public functions (`ops::neighbors::neighbors`, `ops::fill_nodata::fill_nodata`, `ops::proximity::proximity`, `ops::calc::calc`) on in-memory `RasterDataset`s, default thread policy |
| GPU path timed | host `&[f32]` → `Vec<f32>`. Broken out: **prep** (host-side seed/table/buffer setup), **up** (`write_buffer` + submit + wait), **compute** (submit + wait), **down** (copy to MAP_READ staging + map + memcpy). Device init (~3.0 s on Vulkan, once per process) and pipeline compilation (warm-up) are excluded. |
| Synthetic data | DEM-like surface (sines + ridges + noise, 0–400 m). Fill: disks r=2–40 px + 0.2% single-pixel voids ≈ 7.4% holes, nodata −9999, `max_distance=100`, IDW, 2 smoothing passes. Proximity: random-walk channels + sparse points. Calc: A = DEM, B = DEM + U(−3, 3). |

> **Caveat: the CPU was saturated.** Other agents were compiling the whole time. Logged total CPU load was 96–100% for every run, so **all CPU timings are pessimistic**, likely by up to ~2× (terrio's threads competed with ~8 `rustc` processes). The GPU was otherwise idle (1–6% utilisation, ~2–3 GB VRAM used by other clients). Crossovers would move toward the CPU on an idle machine. Re-run `run_bench.sh` on a quiet machine before treating a crossover as final.

### Transfer ceiling (wgpu/Vulkan, P2200, PCIe 3.0 x16)

| Buffer | Upload, per-strip staging (prototype path) | Upload, reused mapped staging | Download, per-strip staging | Download, reused staging |
|---|---|---|---|---|
| 64 MiB | 4.46 GB/s | 3.98 GB/s | 2.58 GB/s | 2.82 GB/s |
| 256 MiB | 2.16 GB/s | 3.80 GB/s | 1.89 GB/s | 2.79 GB/s |
| 1 GiB | 2.35 GB/s | 3.02 GB/s | 1.69 GB/s | 2.77 GB/s |

In-op transfers were slower than this probe: about 1.2–2 GB/s up and 0.7–1.5 GB/s down at 16k², with each strip allocating its own staging buffer. A production `GpuContext` should therefore budget **~0.35 s per GiB up and ~0.4 s per GiB down** on this card, with double-buffered strips overlapping copy and compute. Even then, the PCIe round trip of a Float32 16k² raster (2 GiB total) is **≥ 0.75 s**. The measured CPU memory ceiling (parallel `a+b→c`, loaded machine) was **7.8 GB/s**.

## 1. `ops/neighbors.rs` focal statistics

### What terrio does (relevant to parity)
- Non-separable k×k window with edge clamping. Weighted taps are accumulated in **f64** (`f64::from(v) * coef`) in row-major tap order, then rounded to f32 once.
- Mean = Σ(v·c) / Σc. For `equal`, c = 1/(n + MIN_POSITIVE); the Gaussian here is an explicit matrix with 6-significant-digit coefficients, σ = k/6.
- Min/max are exact on f32 inputs. The median uses `select_nth` on f64 values (one pixel at a time above 24 taps).

### GPU kernel
- **Tiling:** 16×16 workgroup tile with a shared-memory halo of (16+2r)² floats (≤ 46² for k = 31). Each thread loops k² taps from shared memory.
- **Modes:**
  - `f32`: plain accumulation.
  - `ds`: double-single, i.e. an f32-pair sum with an error-free product and a corrected final division.
  - `f64`: native f64 via `SHADER_F64`.
  - `min`/`max`.
  - `median`: a 32-step radix select on total-order u32 keys, each step counting over the k² taps in shared memory.

### Parity (vs terrio, per pixel, 16k²; 4k² and 20k² agree)

| Method | Variant | k=3 | k=5 | k=9 | k=15 | k=31 |
|---|---|---|---|---|---|---|
| mean | f32 | 39.1% differ, ≤3 ULP | 58.9%, ≤6 | 75.2%, ≤13 | 84.9%, ≤26 | 92.7%, ≤92 (≤139 at 20k²; max abs 1.1e-3) |
| mean | ds | 0.0176%, 1 ULP | 0.0074%, 1 | 0.0040%, 1 | 0.0023%, 1 | 0.00044%, 1 |
| mean | f64 | **0** | **0** | **0** | **0** | **0** |
| gauss | f32 | 46.6%, ≤3 | 63.2%, ≤8 | 77.4%, ≤11 | 86.1%, ≤24 | 93.2%, ≤50 |
| gauss | ds | 2.6e-6%, 1 | 7.1e-6%, 1 | 9.7e-6%, 1 | 1.1e-5%, 1 | 2.2e-5%, 1 |
| gauss | f64 | **0** | 1.5e-6% (4 px), 1 | 1.9e-6% (5 px), 1 | **0** | 7e-7% (2 px), 1 |
| min, max, median | — | **0** | **0** | **0** | **0** | **0** |

The residual 1-ULP Gaussian f64 pixels (≤ 5 per 268 Mpx) are suspected, **not verified**, to come from NVIDIA's f64 division rounding. A residual-corrected division (`q + fma(-q, b, a)/b`) is the next thing to try.

### Timings, 16k² (median s; GPU = end to end; kernel-only in parentheses)

| Method | k | CPU terrio | GPU f32 | GPU ds | GPU f64 (exact) | GPU wins? |
|---|---|---|---|---|---|---|
| mean | 3 | 1.40 | 1.31 (0.07) | 1.37 (0.10) | 1.68 (0.38) | tie |
| mean | 5 | 2.11 | 2.03 (0.14) | 2.12 (0.26) | 2.61 (1.00) | tie |
| mean | 9 | 2.48 | 2.15 (0.42) | 2.33 (0.69) | 5.79 (3.05) | ~tie (1.1–1.2×) |
| mean | 15 | 4.55 | 2.86 (0.92) | 4.06 (1.74) | 11.63 (8.36) | f32 1.6×, ds 1.1× |
| mean | 31 | 25.27 | 6.57 (3.62) | 9.78 (7.14) | 38.04 (35.6) | f32 3.8×, ds 2.6×, f64 loses |
| gauss | 3 | 1.57 | 2.59 | 2.75 | 5.23 | CPU |
| gauss | 9 | 3.43 | 4.13 | 2.89 | 5.92 | ~tie |
| gauss | 15 | 7.41 | 4.52 (1.00) | 5.69 (1.83) | 11.59 | f32 1.6×, ds 1.3× |
| gauss | 31 | 17.82 | 5.05 (3.76) | 9.21 (7.49) | 38.68 | f32 3.5×, ds 1.9× |
| min | 3 / 9 / 15 / 31 | 1.60 / 3.14 / 5.74 / 20.09 | 2.02 / 2.64 / 3.16 / 6.00 | | | CPU / 1.2× / 1.8× / 3.3× |
| max | 3 / 9 / 15 / 31 | 1.33 / 2.79 / 5.46 / 22.00 | 1.88 / 2.76 / 3.05 / 7.97 | | | CPU / tie / 1.8× / 2.8× |
| median | 3 / 5 / 9 | 7.23 / 31.53 / 72.47 | 5.10 / 5.85 / 13.16 | | | 1.4× / 5.4× / 5.5× |
| median | 15 / 31 | ~180 / ~640 *(extrapolated: 4k² × 16)* | 24.15 / 93.65 | | | ~7.5× / ~6.8× |

**4k² (median s):**
- **Mean k = 3/9/15/31:** CPU 0.44/0.30/0.65/1.31; GPU f32 0.17/0.12/0.14/0.40.
- **Median k = 3/9/15/31:** CPU 0.40/4.24/11.28/40.03; GPU 0.18/0.65/1.42/5.37.

At 4k² the GPU wins at every k, because terrio's fixed per-call costs dominate there. The GPU spread was ±10–50% at 4k², where runs are only tens of ms.

**20k² (median s):**
- **Mean k = 3/9/31:** CPU 2.29/3.55/22.62; GPU f32 2.78/2.65/9.83; ds 2.45/3.21/13.32.
- **Max k = 3/9/31:** CPU 3.13/4.10/32.31; GPU 2.80/3.66/10.70.
- **Median k = 3:** CPU 6.50; GPU 3.95.
- **Median GPU only, k = 9/31:** 15.6 / 145.4 s.

**Crossover (16k²–20k², end to end, loaded CPU):**
- **median:** k = 3.
- **min/max:** k ≈ 9.
- **mean/Gaussian:** k ≈ 9–15 (f32) and k ≈ 15 (double-single).

With tuned, overlapped transfers (~0.75 s per 16k² round trip instead of ~1.2–1.8 s), the projected crossover for mean/min/max drops to k ≈ 5–9; this is a projection, not a measurement. On an idle CPU, expect it to move back up somewhat.

Native f64 on this card (1:32 rate) is never worth using past k = 5. Exact mean/Gaussian should therefore stay on the CPU, unless the card has fast f64.

## 2. `ops/fill_nodata.rs`

### GDAL four-quadrant search and tie rules, as terrio implements them
1. **Column pre-scans.**
   - `top[y][x]` is the nearest *original*-valid row at or above y, kept only if `y − row ≤ max`.
   - `below[x]` is the nearest valid row **strictly** below y, with **no** max check (the bottom-up pass). Interpolated pixels never become donors.
2. **Per-hole step loop.** For `step = 0..=search`, examine column `left = x−step` (saturating at 0) and `right = min(x+step, w−1)`.
   - Quadrants: q0 = left/top, q1 = left/below, q2 = right/top, q3 = right/below. At step 0 only q0 and q1 are examined.
   - Replacement rule: `sq < d[q]·d[q]` in f64, where `d[q] = sqrt(previous sq)` and starts at `max + 1`. Equal squared distances replace the earlier candidate **only when `fl(sqrt(s))² > s` in f64**: a rounding-dependent tie rule.
   - Every 4th step, `search = min(floor(max_q d[q]), max(w, h) + 1)`.
3. **Interpolation.**
   - IDW: weights `1/d` and sums in f64, over quadrants with `d ≤ max`, rounded to f32 once.
   - Nearest: the first quadrant with the strictly smallest distance. A winner in the one-pixel fringe beyond `max` writes 0.
4. **Smoothing.** Each 3×3 pass: f32 mean over valid neighbours, row-major order, rows 0 and h−1 untouched, columns clipped (not clamped). The validity mask is fixed after filling.

### GPU design (exact by construction)
- Use the **same algorithm** as terrio, not JFA or directional sweeps. The per-pixel search is independent between pixels, so it maps onto GPU threads directly.
- **`colscan`:** one thread per column writes packed u16 (top dy, below dy).
- **`search`:** one thread per hole pixel, using integer squared distances. The f64 tie rule becomes a host-computed bitset `ru[s] = fl(sqrt(s))² > s`. The initial and IDW thresholds become integer cut-offs.
- **IDW:** f64 using an exact host table of `1/fl(sqrt(s))` (passed as three f32 parts), or double-single, or f32.
- **`smooth3`:** ping-pong passes with a correctly rounded f32 division (fma residual + neighbour check).
- **Strips:** halo = ceil(max)+2 + iterations rows, so strips are exact.

A JFA- or sweep-based fill would change *which* donor wins in each quadrant, and therefore the values. It is not needed: the exact search already costs only 0.42 s at 16k².

### Parity (vs terrio, all 16.8 / 268 / 419 Mpx)

| Variant | 4k² | 16k² | 20k² |
|---|---|---|---|
| GPU f64 IDW + 2 smoothing | **0 differing** | **0** | **0** |
| GPU double-single | 0.00036% (≤2 ULP, max abs 6.1e-5) | 0.00050% (≤3 ULP) | 0.00047% (≤4 ULP) |
| GPU f32 | 1.83% (≤6 ULP, max abs 1.2e-4) | 1.84% | 1.83% |
| GPU nearest | **0** | — | — |
| CPU parallel port (same algorithm) | **0** | **0** | **0** |

### Timings (median s)

| Size | CPU terrio (serial) | CPU parallel port | GPU f64 (exact) | GPU ds | GPU f32 | GPU f64 breakdown: prep / up / compute / down |
|---|---|---|---|---|---|---|
| 4k² | 1.61 [1.48–1.96] | 1.43 | **0.093** | 0.119 | 0.097 | 0.001 / 0.015 / 0.025 / 0.051 |
| 16k² | 39.25 [38.9–59.5] | 36.43 | **2.77** | 3.16 | 2.62 | 0.07 / 0.93 / 0.44 / 1.34 |
| 20k² | 70.95 [67.2–101.7] | 44.73 | **8.08** [3.48–11.36] | 5.80 | 6.76 | 1.45 / 2.75 / 1.03 / 2.84 |

**Speedup:** 14–17× (4k²) and 9–14× (16k²–20k²) over terrio. The GPU compute is 0.44 s at 16k²; the rest is transfer.

The parallel CPU port only reached 1.1–1.6× over terrio's serial code because the CPU was saturated. On an idle 8-core machine, expect roughly 4–7×, i.e. about 6–10 s at 16k². The GPU should still win by about 3–4× end to end, and by more with tuned transfers.

The 20k² GPU spread (3.5–11.4 s) came from host-memory pressure: about 12 GB of CPU-side copies at that size on a loaded machine.

## 3. `ops/proximity.rs`

### What terrio does
terrio implements GDAL's `GDALComputeProximity`. Per row it sweeps left→right and right→left (downward pass), then the same bottom-up. Each pixel inherits the nearest seed among its own carried seed and its left/right neighbours' seeds. This is:
- **a heuristic**, not an exact EDT;
- **inherently serial**: each pixel depends on its left neighbour in the same sweep and on the previous row.

terrio's implementation is also single-threaded. **No parallel algorithm, GPU or CPU, can reproduce it pixel for pixel** except by running the same serial recurrence.

### Accuracy vs the exact EDT (Meijster, f64 → f32), fraction of pixels wrong

| Size | terrio/GDAL | GPU JFA | JFA+1 | **JFA+2** | 1+JFA |
|---|---|---|---|---|---|
| 4k² | 0.120% (max 0.21 px) | 0.0143% (**max 29.5 px**) | 0.0081% (max 28.6) | **0.0055%** (max 26.8) | 0.0093% (max 1.37) |
| 16k² | 0.297% (max 0.27) | 0.0337% (max 2.77) | 0.0087% (max 2.28) | **0.0030%** (max 1.27) | 0.0284% (max 2.28) |
| 20k², maxdist 1024 | 0.316% (max 0.28) | 0.0381% (max 6.84) | 0.0087% (max 5.77) | **0.0025%** (max 3.85) | 0.0281% (max 1.97) |

- **GPU vs terrio:** every JFA variant differs from terrio on 0.12–0.35% of pixels. This is dominated by GDAL's own error, so "GDAL-conformant GPU proximity" is not achievable.
- **JFA vs GDAL errors:** JFA is wrong far less often than GDAL, but its errors are large (up to tens of pixels near sparse seeds). GDAL's errors are frequent but small (≤ 0.3 px).
- **Distance rounding:** for correct seeds, the GPU distance `sqrt_rn` matched f32(sqrt64(d²)) exactly; all differences come from seed choice.

### Timings (median s)

| Size | CPU terrio (serial GDAL) | CPU exact EDT, parallel (Meijster) | GPU JFA | JFA+1 | JFA+2 | 1+JFA | JFA breakdown: prep / up / compute / down |
|---|---|---|---|---|---|---|---|
| 4k² | 3.56 | 2.51 | 0.38 | 0.37 | 0.31 | 0.19 | 0.21 / 0.01 / 0.09 / 0.03 |
| 16k² (resident) | 17.13 | 10.94 | **3.61** | 3.87 | 5.22 | 7.34 | 0.53 / 0.64 / 1.23 / 1.05 |
| 16k², maxdist 1024 (strips) | 25.16 | 15.00 | 4.14 | 7.07 | 7.45 | 7.02 | 0.61 / 0.95 / 2.11 / 0.53 |
| 20k², maxdist 1024 (strips) | 40.26 | 19.48 | 12.38 | 14.48 | 15.94 | 13.81 | 2.65 / 2.75 / 5.07 / 2.08 |

- **Strip halos:** with a distance cap, each 256 MiB strip carries 2 × 1025 halo rows, so 20k² recomputes about 2.7× the area. Larger strips (up to the 2 GiB binding limit) would cut that.
- **Noise:** the JFA variants' extra passes cost little in compute. The 16k² spread between variants is mostly transfer and host noise.

## 4. `ops/calc/` and `ops/pipeline/`: fused WGSL from the `Expr` AST

### Prototype
- `gpu_ops::calc_shader` walks `terrio::ops::calc::Expr` and emits WGSL. It covers Name, numeric literals, `+ − * /` (with a correctly rounded division helper), single comparisons, and `where`.
- **Type check:** it refuses (returns `None` → CPU fallback) any node whose NumPy typing would leave float32.
- **Output:** Byte output is packed 4 per u32 with GDAL rounding/clamping.

**Test chain (difference → threshold → reclass):**
- step 1: `D = A − B`
- step 2: `T = where(D > 0.5, D, 0)`
- step 3: `R = where(T > 2, 3, where(T > 1, 2, where(T > 0, 1, 0)))` → Byte

Three variants were run:
- **pipeline-style:** 3 separate `calc` calls;
- **one expression:** a single substituted `calc` expression;
- **native and GPU:** a hand-fused native loop, and generated WGSL of the same substituted AST.

**Parity:** all variants are bit-identical at every size.

### Timings (median s)

| Size | Case | CPU terrio | CPU native loop | GPU codegen | GPU breakdown: prep / up / compute / down |
|---|---|---|---|---|---|
| 4k² | A + B | 0.50 | 0.19 | 0.066 | 0.002 / 0.026 / 0.002 / 0.034 |
| 4k² | chain | 2.64 (3 steps) / 1.81 (1 expr) | 0.27 | 0.040 | 0.003 / 0.029 / 0.002 / 0.008 |
| 16k² | A + B | 4.76 | **0.47** | 3.53 | 0.12 / 1.87 / **0.04** / 1.70 |
| 16k² | chain | 34.78 / 25.42 | **0.24** | 2.53 | 0.21 / 1.94 / **0.03** / 0.31 |
| 20k² | A + B | 8.52 | **0.82** | 5.68 | 0.11 / 2.75 / 0.09 / 2.41 |
| 20k² | chain | 70.93 / 42.73 | **0.34** | 3.56 | 0.28 / 2.81 / 0.08 / 0.38 |

### Is single-op calc memory-bound? **Refuted for terrio as implemented; confirmed for a compiled loop.**
- **terrio:** `A + B` at 16k² moves 3 GiB in 4.76 s, i.e. 0.68 GB/s. That is about **11× below** the measured 7.8 GB/s CPU ceiling (loaded machine). terrio's `calc` is bound by its interpreter: per-node `Vec<f64>` arrays, NumPy-typed dispatch, nodata masking by multiply/add.
- **Native loop:** the same `A + B` runs at about 6.9 GB/s in 0.47 s, so it *is* memory-bound.
- **GPU:** kernel time is 0.04 s, but PCIe makes the end-to-end path **7.5× slower than the native CPU loop**.
- **Fused chain:** GPU kernel 0.03 s, end to end 2.5 s. terrio takes 25–35 s; a native fused CPU loop takes 0.24 s (100–145× faster than terrio, 10× faster than the GPU).

**Verdict:** the win is **fusion and compilation, not the GPU**. Generating code from the same `Expr` AST, as a Rust closure tree or a bytecode with typed f32 lanes, gives 10–100× with no driver or exactness risk. GPU calc codegen only makes sense as a **stage inside a GPU-resident pipeline**, where inputs are already on the device (warp → dem → calc → colour). There, the 0.03 s kernel matters and no transfer is paid. The codegen itself was simple: about 100 lines for this subset.

## Driver and toolchain pitfalls found (relevant to the shared `GpuContext` effort)
1. **NVIDIA Vulkan reassociates f32 arithmetic.** Error-free transforms (two-sum, two-product) were silently simplified away. "Double-single" initially gave exactly the f32 error. **Fix:** route intermediates through `bitcast<f32>(bitcast<u32>(x) ^ p.zero)` with `zero` a runtime uniform. A branch-local zero, such as `use_ds − 1` inside `if use_ds == 1`, was *not* enough: the compiler propagated it. Any compensated-arithmetic kernel needs such a barrier, plus a parity test that would catch its removal.
2. **f64 constants lose bits as (hi, lo) f32 pairs** (~48 bits). naga cannot `bitcast` to or from f64. Pass f64 as **three f32 parts** (hi + mid + lo is exact). This alone turned "1 ULP on ~1e-5 of pixels" into bit-exact for f64 mean and fill.
3. f64 fused multiply-add: keep the product rounded with `(a*b) * f64(opaque 1.0)`.
4. `smooth` is a reserved WGSL word; `gen` is a reserved Rust 2024 keyword.
5. With an explicit `layout: None`, each entry point's auto-layout contains only the bindings that entry point uses. Bind by explicit binding index.
6. P2200 FP64 is 1:32: k=31 mean in f64 costs 35.6 s of kernel time versus 3.6 s in f32. Do not rely on f64 for heavy loops; a fill-style 4-term f64 epilogue is fine.

## Recommended order of work
1. **CPU first (no GPU needed, biggest ROI, zero conformance risk):**
   - **`calc`:** compile the `Expr` AST to a typed, fused, parallel evaluator. Measured 10–145× over today's interpreter, bit-identical. This also speeds `pipeline` calc steps.
   - **`fill_nodata`:** parallelise the per-hole search. The ported algorithm is bit-exact; it was ~1.1–1.6× on the saturated machine, with roughly 4–7× expected on idle 8 cores (not measured).
   - **`proximity`:** keep the serial GDAL path as default. Add an opt-in **exact EDT** (parallel Meijster: 1.6–2× faster than terrio while loaded, and *more* correct).
2. **GPU transfer layer before any kernel ships** (for the shared `GpuContext` work): persistent mapped staging, double-buffered strips that overlap upload, compute and download, and large strips. Every GPU result here is transfer-dominated.
3. **GPU `fill_nodata`:** bit-exact with f64 IDW, about 10–15× over terrio; double-single fallback for iGPUs (≤ 4 ULP on ~0.0005% of pixels). Best GPU ROI.
4. **GPU focal median, then min/max** (bit-exact): median wins at every k; min/max for k ≥ 9. Faster median kernels (sorting networks for k ≤ 5, histogram or forgetful selection for large k) would add more.
5. **GPU focal mean/Gaussian for k ≥ 15 under `GpuFast`**, using double-single (≤ 1 ULP on ≤ 0.02% of pixels). Exact (`GpuStrict`) mean/Gaussian should stay on the CPU unless the device has fast f64.
6. **Proximity on GPU only as an opt-in exact-EDT or JFA+2 mode**, never as the GDAL-conformant default. Prefer an exact separable GPU EDT (column pass + parabola envelope per row) over JFA: it removes JFA's rare multi-pixel errors at similar cost (not prototyped).
7. **GPU calc codegen only inside a GPU-resident pipeline** (after item 2). Standalone GPU calc loses to a compiled CPU loop on a discrete GPU.

## Reproducing
```
cd C:\Users\bill\src\terrio-gpu-b\gpu-bench
set CARGO_BUILD_JOBS=4
cargo build --release --features gpu
target\release\terrio-gpu-bench.exe info
target\release\terrio-gpu-bench.exe focal --size 16384 --k 15 --method mean --reps 5 --cpu-reps 3
bash run_bench.sh focal4k|focal16k|focal20k|fill|prox|calc     # logs to results\*.log
target\release\terrio-gpu-bench.exe xfer --budget-mb 1024 --reps 5
python summarize.py "results/*.log"                            # markdown tables
```
- **Raw logs:** `results\*.log`, one `RESULT` line per measurement.
- **Kernels:** `shaders\focal.wgsl`, `shaders\fill.wgsl`, `shaders\jfa.wgsl`; calc WGSL is generated in `src\gpu_ops.rs`.
- **CPU references:** `src\cpu_ref.rs` (exact EDT, fill parallel port, fused loops).

## Limits of this investigation
- **One device (P2200 on Vulkan).** UHD 750/P750 and Iris Xe were not measured; those devices have no FP64, so the exact paths above fall back to double-single. Their shared-memory bandwidth changes the transfer picture entirely; that is out of scope here.
- **Saturated CPU throughout** (see the caveat above). Re-run on an idle machine for final crossovers.
- **No nodata in the focal inputs** (terrio's faster path). Nodata windows take terrio's per-pixel path, which favours the GPU further.
- **No transfer/compute overlap was implemented**; "tuned transfer" figures are projections from the `xfer` probe.
- **Median CPU at 16k² for k = 15/31 was extrapolated** (4k² × 16), not measured.
