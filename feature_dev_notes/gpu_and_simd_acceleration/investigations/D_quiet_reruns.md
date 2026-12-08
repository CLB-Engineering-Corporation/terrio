# Investigation D: quiet-host reruns of A (wgpu warp/DEM), B (focal/fill/proximity/calc), C (SIMD) and fast-map

**Date:** 2026-12-08 · **Why:** every CPU baseline in A, B and C, and in fast-map PR #3, was measured on
CLB-08 while it was saturated by concurrent builds. Spreads ran up to 100–1250% and the CPU side was
inflated by 2–7×. This rerun repeats the same code on hosts that were otherwise idle.
**Infra record:** `H:\Backups\proxmox\working\quiet-bench-reruns-20261208\CLOSURE.md`.

## 0. Headline and verdict changes

**The quiet CPU is 2.3–7× faster than the loaded CLB-08 CPU,** with the gap widest on the
heaviest jobs. Every GPU speedup in A and B therefore shrinks a lot. The GPU numbers below come
from the CLB-08 P2200 runs, which were taken while that host was also loaded. That load slowed
the host-side drain/memcpy, so the GPU numbers will improve somewhat too. **The pending P2200 jobs
(section 6) settle the final ratios.** The verdicts below are provisional until then.

| Op | Earlier verdict (loaded CLB-08) | Quiet evidence (16k² unless noted) | **Updated verdict** |
|---|---|---|---|
| A warp bilinear | GO, 10.0× / 9.3× | CPU 3.33 s / 7.32 s (24k²) vs CLB-08 GPU 1.20 / 3.34 s → **2.8× / 2.2×** | **GO, but a modest win** (opt-in). Confirm on the quiet P2200. |
| A warp cubic | GO, 8.5× / 7.7× | CPU 3.81 / 8.40 s vs 2.03 / 6.57 s → **1.9× / 1.3×** | **CONDITIONAL** (downgraded). Worth it only if the quiet P2200 run widens the gap. |
| A fused hs→3857 | GO after warp, 7.3× / 8.7× | CPU 3.49 / 8.03 s vs 1.62 / 6.46 s → **2.2× / 1.24×** | **CONDITIONAL** (downgraded). The kernel-cost fix (per-tap hillshade recompute) is now a prerequisite. |
| A hillshade / slope f32 | NO-GO standalone | CPU 0.39 / 0.58 s vs GPU 0.56 / 0.63 s: **the CPU wins** | **NO-GO, firmer** |
| A iGPU (UMA) DEM question | open | UHD 750, 8k²: warp 0.49 s, cubic 0.62 s, fused 0.88 s vs clb03 8-thread CPU 0.82 / 0.94 / 0.89 s. hs/slope lose. 16k² warp did not fit the 4 GiB container. | **iGPU: NO-GO** as a default (warp 1.5–1.7× at 8k² only, readback 0.26 GB/s) |
| B `fill_nodata` | GO (highest ROI), 9–14× | terrio 12.62 s, **parallel CPU port 7.02 s** (bit-exact) vs P2200 f64 2.77 s → 2.5× over the parallel port | **GO, reduced to ~2.5×.** Ship the parallel CPU port first (1.8× for free). |
| B fill, double-single on iGPU | "1–4 ULP on ~0.0005% of px" | Intel UHD 750: ds differs on **0.70% of px, ≤ 4–6 ULP** (f32: 1.8%, ≤ 5–6 ULP) | **NO-GO for conformant mode on Intel**; the ds fallback is not near-exact there |
| B focal median | GO from k=3 (1.4–5.5×) | CPU k=3/5/9/15/31 = 1.69/8.24/20.3/**44.97/163.2** s vs GPU 5.10/5.85/13.16/24.15/93.65 → 0.33×/1.4×/1.5×/1.9×/1.7× | **GO for k ≥ 5 only, ~1.4–1.9×** (was ~7× at k=15/31) |
| B focal min/max | GO for k ≥ 9 | k=15: CPU 2.14 vs GPU 3.16 (CPU wins); k=31: min 8.10 vs 6.00 (1.35×), max 8.03 vs 7.97 (tie) | **NO-GO** (downgraded) |
| B focal mean/Gaussian | CONDITIONAL, k ≥ 15 | k=15: CPU 1.68 vs f32 2.86 (CPU wins). k=31: CPU 6.23 vs f32 6.57 / ds 9.78; gauss 6.26 vs f32 5.05 / ds 9.21 | **NO-GO** (downgraded): the conformant ds path loses everywhere |
| B proximity | NO-GO conformant; opt-in fast/EDT | terrio 9.07 s, **exact parallel EDT 4.42 s** vs JFA 3.61 s | **Unchanged.** The CPU exact EDT is the better opt-in (1.2× from JFA is not worth a GPU path). |
| B calc | NO-GO on GPU; GO CPU fusion | terrio add 0.99 s vs native 0.099 s; chain 7.18 s vs native fused 0.069 s (104×) | **Unchanged, stronger** |
| fast-map GPU killtest | GPU NO-GO except kernel-resident | clb03 whole sim CPU **0.61 s** (8 threads) vs CLB-08 GPU incl. transfers 2.01–4.77 s. iGPU 0.28–0.38×. | **NO-GO, firmer** (P2200 rerun pending) |
| C predictor-encode SIMD | go (10–15% on pred3 writes) | cpu1 1.09–1.24× on predictor-3 workloads; byte-identical | **Unchanged** |
| C overview average / vertical | go (small e2e) | micro 1.3–4.6× quiet; e2e 0–10% | **Unchanged.** AVX2 is enough; AVX-512 adds ~10% only on the 8-tap vertical pass. |

## 1. Hosts, method and quiet evidence

- **clb03-slurm.** An LXC on CLB03 with 8 vCPUs of an i7-11700K (Rocket Lake, AVX-512
  F/BW/CD/DQ/VL/IFMA/VBMI) and 47 GiB. It is the same microarchitecture as CLB-08 (i9-11900KF,
  8C/16T), but clb03 jobs saw **8 threads** where CLB-08 had 16.
  - Every job ran with `-p clb -w clb03-slurm --exclusive` as `ras-commander`.
  - Load at job start was 0.03–0.8. The job-C start showed 6.95, which was decay from our own
    build; the node was exclusive.
  - The snapshot before each set (uptime, `free`, top) is in each job log.
- **CLB02 CT101.** 4 vCPUs and a 4 GiB cap, with an Intel UHD 750 (RKL GT1; Vulkan through Mesa
  22.3.6, `max_buffer` 1024 MiB, **no SHADER_F64**). The GPU is UMA, so memory comes out of the
  container's 4 GiB.
  - CLB02 host before and during the run: load 1.1–3.7, MemAvailable ≥ 52 GB. Only our process
    had the DRI device open, and RC6 residency was consistent with our use. Evidence is in
    `clb02-host-{baseline,before,during,after}.txt` in the closure folder.
  - Neither `intel_gpu_top` nor the PMU is available in the container. The host-side
    `gt_act_freq_mhz` and RC6 are snapshotted instead.
- **Builds.**
  - Built in a `manylinux_2_28` Apptainer image with a per-job rustup 1.99.1 (minimal), all
    crates vendored offline.
  - Release profiles **with no RUSTFLAGS**, which matches the CLB-08 builds. terrio picks AVX2 or
    AVX-512 only at runtime.
  - Sources were the working trees of `terrio-gpu-a`, `terrio-gpu-b`, `terrio-simd-c` (including
    uncommitted files), upstream `f7f92215`, and `fast-map-terrio`.
- **Repetitions.**
  - Every cell is the median of ≥ 5 runs after one excluded warm-up; spread is (max−min)/median.
  - C's micro set is 2 rounds × median of 15. C's e2e is median of 7.
  - GPU cells report end-to-end time (prep + upload + compute + download), plus kernel time where
    the harness separates it.
- **Staging-only additions.** None of these changed library code.
  - A `cpu_bench` binary for A: CPU side only, the same terrio calls as `bench.rs`.
  - A `killtest_cpu` binary for fast-map: the same fixture, CPU calls only.
  - In B's gpu-bench, a skip for f64 modes when the adapter lacks SHADER_F64.
  - A Linux port of C's e2e harness, with CPU time from `wait4` rusage.

## 2. A: warp / DEM (16k² and 24k², EPSG:32615 → 3857)

### 2.1 Quiet CPU (clb03) vs loaded CLB-08, median ms

| Op | 16k² 8 threads | 16k² 1 thread | CLB-08 loaded CPU 16k² | 24k² 8 threads | 24k² 1 thread | CLB-08 loaded CPU 24k² | quiet/loaded |
|---|---|---|---|---|---|---|---|
| hillshade | 389 | 1 425 | 1 510 | 871 | 3 153 | 4 098 | 3.9× / 4.7× |
| slope | 579 | 1 556 | 1 359 | 1 320 | 3 522 | 3 768 | 2.3× / 2.9× |
| warp bilinear | 3 328 | 18 030 | 11 975 | 7 321 | 40 318 | 31 157 | 3.6× / 4.3× |
| warp cubic | 3 811 | 21 423 | 17 320 | 8 402 | 46 872 | 50 822 | 4.5× / 6.0× |
| fused hs→3857 | 3 492 | 20 480 | 11 828 | 8 025 | 47 883 | 56 273 | 3.4× / 7.0× |

- Spreads at 8 threads were 1–5%. The one exception is hs at 4k², at 125%: that op runs in
  under 31 ms and is dominated by scheduling.
- The smaller sizes, at 8 threads:

  | Size | hs | slope | warp | cubic | fused |
  |---|---|---|---|---|---|
  | 4k² | 30.7 | 35.6 | 204 | 231 | 238 |
  | 8k² | 99.7 | 164 | 824 | 936 | 894 |

- Warp scales about 5.4× from 1 to 8 threads. The 1-thread quiet warp (18.0 s) is *slower* than
  the loaded 16-thread CLB-08 warp (12.0 s). The loaded figure was not a single-thread artifact.

### 2.2 Against the CLB-08 P2200 GPU (end to end, loaded host)

| Op | 16k² quiet CPU / GPU | ratio | 24k² quiet CPU / GPU | ratio | earlier ratio |
|---|---|---|---|---|---|
| hillshade | 389 / 562 | **0.69×** | 871 / 1 962 | **0.44×** | 2.7× / 2.1× |
| slope | 579 / 633 | **0.91×** | 1 320 / 2 989 | **0.44×** | 2.1× / 1.3× |
| warp | 3 328 / 1 200 | **2.8×** | 7 321 / 3 336 | **2.2×** | 10.0× / 9.3× |
| cubic | 3 811 / 2 026 | **1.9×** | 8 402 / 6 566 | **1.3×** | 8.5× / 7.7× |
| fused | 3 492 / 1 619 | **2.2×** | 8 025 / 6 462 | **1.24×** | 7.3× / 8.7× |

### 2.3 Intel UHD 750 iGPU (CT101): CPU (4 vCPU) vs GPU end to end, median ms

| Size | hs | slope | warp | cubic | fused |
|---|---|---|---|---|---|
| 4k² | 42.4 vs 55.4 | 42.6 vs 94.3 | 446 vs **168** | 384 vs **196** | 392 vs **235** |
| 8k² | 146.5 vs 145.1 | 206 vs 505 | 1 674 vs **490** | 2 343 vs **618** | 1 903 vs **877** |
| 16k² (budget 64 MiB) | 523 vs 833 | 1 814 vs 2 182 ⚠ | skipped | skipped | skipped |

- **Kernel time vs transfer.** Kernel times at 8k² were hs 76.9, warp 114.5, cubic 234.4 and
  fused 738.8 ms; the rest is readback.
  - B's transfer probe on the same device measured upload at 3.29–5.96 GB/s but **download at
    only 0.26 GB/s**.
  - The cause is probably the uncached mapped readback path in Mesa/i915. On UMA, a
    zero-copy/shared-mapping path could remove most of it; that is untested.
- **Skipped sizes, and why.**
  - 16k² warp, cubic and fused, and all of 24k²: source, destination and staging do not fit the
    4 GiB container cap. UMA allocations count against it.
  - ⚠ 16k² slope ran into that cap: 473 MiB went to swap at 18:56 UTC, with a GPU spread of
    111%. That cell is contaminated.
- **Against a real 8-core CPU.** Against clb03's 8 threads at 8k², the iGPU is 1.7× on warp,
  1.5× on cubic, and ties on fused. It loses on hs and slope.
- **Parity** matches the P2200 pattern.
  - Hillshade: ±1 on 0.0008–0.0009% of pixels.
  - Slope and warp: 31–43% of pixels differ, max relative error 3.4e-7.
  - Cubic: 56%. Fused: 0.0017%.
  - Warp coordinates are bit-identical.
- Device init takes 269 ms.

## 3. B: focal / fill / proximity / calc

### 3.1 Quiet CPU at 16k² (clb03, 8 threads), median s, vs loaded CLB-08 CPU and P2200 GPU

| Op | k=3 | k=5 | k=9 | k=15 | k=31 |
|---|---|---|---|---|---|
| mean, quiet | 0.454 | 0.552 | 0.865 | 1.682 | 6.229 |
| mean, CLB-08 CPU | 1.40 | 2.11 | 2.48 | 4.55 | 25.27 |
| mean, GPU f32 / ds | 1.31 / 1.37 | 2.03 / 2.12 | 2.15 / 2.33 | 2.86 / 4.06 | 6.57 / 9.78 |
| gauss, quiet | 0.459 | 0.549 | 0.867 | 1.709 | 6.259 |
| gauss, CLB-08 CPU | 1.57 | — | 3.43 | 7.41 | 17.82 |
| gauss, GPU f32 / ds | 2.59 / 2.75 | — | 4.13 / 2.89 | 4.52 / 5.69 | 5.05 / 9.21 |
| min, quiet | 0.455 | 0.578 | 0.987 | 2.135 | 8.095 |
| min, CLB-08 CPU / GPU | 1.60 / 2.02 | — | 3.14 / 2.64 | 5.74 / 3.16 | 20.09 / 6.00 |
| max, quiet | 0.461 | 0.579 | 0.997 | 2.147 | 8.028 |
| max, CLB-08 CPU / GPU | 1.33 / 1.88 | — | 2.79 / 2.76 | 5.46 / 3.05 | 22.00 / 7.97 |
| **median, quiet** | 1.692 | 8.238 | 20.32 | **44.97** | **163.24** |
| median, CLB-08 CPU | 7.23 | 31.53 | 72.47 | ~180 (extrap.) | ~640 (extrap.) |
| median, GPU | 5.10 | 5.85 | 13.16 | 24.15 | 93.65 |

- **The median at k=15/31 is now measured, not extrapolated.**
  - The 4k² × 16 rule still holds: the quiet 4k² k=15 median is 2.792 s, × 16 = 44.7 s against
    44.97 s measured.
  - The CLB-08 extrapolations (~180 and ~640 s) were 4× too high because their 4k² base was
    loaded.
- All spreads are under 5%.
- At 4k², the quiet times were:

  | Method | k=3 | k=5 | k=9 | k=15 | k=31 |
  |---|---|---|---|---|---|
  | mean | 0.029 | 0.035 | 0.053 | 0.102 | 0.372 |
  | median | 0.100 | 0.495 | 1.237 | 2.792 | 10.24 |

| Op (16k² unless noted) | quiet terrio | quiet best CPU | CLB-08 terrio | GPU (P2200, CLB-08) | GPU / quiet best CPU |
|---|---|---|---|---|---|
| fill_nodata (it2) | 12.62 | 7.02 (parallel port, bit-exact) | 39.25 | 2.77 (f64, bit-exact) | 2.5× |
| fill_nodata 4k² | 0.794 | 0.419 | — | — | — |
| proximity | 9.07 | 4.42 (exact EDT) | 17.13 | 3.61 (JFA) | 1.2× |
| proximity, maxdist 1024 | 9.12 | 4.46 | — | — | — |
| calc A+B | 0.991 | 0.0992 (native loop) | 4.76 | 3.53 | 0.03× |
| calc 3-step chain | 7.18 (1 expression: 5.19) | 0.069 (native fused) | 25–35 | 2.5 | 0.03× |

- Memory bandwidth on clb03 was 32.4 GB/s.
- Parity:
  - The fill parallel port is 0 diff.
  - GDAL-proximity vs exact EDT differs on 0.12% (4k²) and 0.30% (16k²) of pixels, as before.
  - The calc variants are all bit-identical.

### 3.2 Intel UHD 750 (CT101): CPU (4 vCPU) vs iGPU end to end, median s

| Op | 4k² CPU | 4k² iGPU | 8k² CPU | 8k² iGPU | 16k² iGPU (CPU skipped) |
|---|---|---|---|---|---|
| mean k=3 / 31 (f32; ds) | 0.035 / 0.616 | 0.368 / 1.94; 0.388 / 2.85 | 0.136 / 2.45 | 1.40 / 7.63; 1.44 / 11.28 | 5.36 / 30.31; 5.56 / 44.91 |
| min k=31 | 0.904 | 1.996 | 3.08 | 7.85 | 31.14 |
| median k=3 / 9 / 15 | 0.179 / 2.27 / 5.91 | 0.747 / 2.93 / 7.12 | 0.694 / 10.63 / 24.09 (retry 20.24) | 2.88 / 11.61 / **28.44** (retry) | 11.08 / 46.09 / 113.46 |
| median k=31 | 21.49 (retry 19.05) | **28.53** (retry) | 87.25 (retry 88.92) | **116.60** (retry) | retry still running at writing; appends to `ct101-retry.log` |
| fill it2 (ds; f32) | 0.816 (port 0.565) | **0.472; 0.477** | 3.24 (port 2.50) | **1.95; 1.89** | 7.18; 7.04 |
| proximity (JFA) | 0.572 (EDT 0.209) | 0.694 | 2.29 (EDT 1.28) | 2.94 | — |
| calc add | 0.061 (native 0.0088) | 0.346 | 0.275 (native 0.036) | 1.42 | — |
| calc chain fused | 0.480 (native 0.0053) | 0.139 | 1.76 (native 0.030) | 0.513 | — |

- **The iGPU loses on every focal op at every k.** At 16k², iGPU mean f32 at k=31 takes 30.3 s
  (kernel 25.3 s), against 6.23 s on the quiet clb03 CPU.
- **Readback dominates small kernels.** Download costs 0.28 s at 4k², 1.14 s at 8k² and 4.6 s at
  16k².
- **Fill.** The iGPU fill wins only 1.2–1.3× over the parallel CPU port on the same 4 vCPUs.
  At 16k², compute is 2.08 s and download 4.64 s.
- **Double-single fill on an iGPU without f64, as asked.** It works and runs at the same speed as
  f32.
  - **Parity is not near-exact on Intel.** The it2 fill (4k² and 8k²) differs on 0.70% of
    pixels: 0.47% at 1 ULP, 0.22% at 2–3 ULP, 0.005% at 4–6 ULP; max_abs 9.2e-5.
  - f32 differs on 1.8%, max 5–6 ULP. The it0 fill with ds is 1 ULP on 1.05% of pixels.
  - Compare the P2200's ds: about 0.0005% of pixels. Intel's f32 FMA/rounding in the
    two-float arithmetic does not reproduce the NVIDIA result. A `precise`/no-contraction
    qualifier in the WGSL is the first thing to try.
  - Focal mean/gauss ds on the iGPU shows the same: 1 ULP on 2.5–61% of pixels (P2200:
    0.0004–0.018%). f32 differs on 39–93% of pixels.
  - min, max, median and fill-nearest are bit-exact.
- **Proximity.** JFA vs exact is the same ballpark as on the P2200: JFA+2 is the best variant
  (0.002–0.006% of pixels).
- **calc** codegen is bit-exact on the iGPU.
- **i915 preemption timeouts.**
  - In the first pass, single dispatches longer than the i915 preemption timeout were reset by
    the kernel ("Resetting rcs0 for preemption time out", device lost). This hit median k=31 at
    4k² and k=15/31 at 8k² with 128 MiB strips, and k=31 at 16k².
  - The retry with **8–32 MiB strip budgets** completed with bit-exact output. Results:
    - 4k² k=31: 28.5 s against 19.1 s on the CPU.
    - 8k² k=15: 28.4 s against 20.2 s on the CPU.
    - 8k² k=31: 116.6 s against 88.9 s on the CPU.
    - 16k² k=31 (GPU only, about 45 min) was still running when this was written.
  - So the iGPU median is about 1.3–1.5× *slower* than 4 vCPUs at every k ≥ 9.
  - Any iGPU path needs per-dispatch work bounded to about ≤ 1 s, or it will crash on stock
    kernels.
  - The resets were per-context: the CLB02 host and its other guests were unaffected.

## 4. fast-map (clb03 vs CLB-08 PR #3 references)

| Bench (s) | quiet clb03 median [min–max] | CLB-08 (terrio 0.10, Windows) |
|---|---|---|
| terrain decode, 1 thread | 0.4374 [0.4275–0.4383] | 1.096 |
| terrain decode, 8 threads | 0.0713 [0.0687–0.0716] | 0.328 |
| ownership burn, 1 / 8 threads | 0.0404 / 0.0406 | 0.196 / 0.208 |
| burn_ring | 0.0272 | 0.048 |
| step05 | 0.0340 | 0.115 |
| horizontal evaluate | 1.0581 | 5.205 |
| finalize, SIMD vs scalar | 1.847 ms vs 1.846 ms | — |
| killtest horizontal per profile (8 threads; min/median) | 0.0567 / 0.0580 (1 thread: 0.1241) | CPU 0.071–0.123; GPU incl. transfers 0.198–0.502 |
| killtest whole simulation, 24 profiles | 0.6065 (1 thread: 2.740; prepare 0.221) | CPU 1.45–2.41; GPU incl. transfers 2.01–4.77 |
| **iGPU (CT101)** horizontal | CPU 0.063; GPU kernel 0.013, **0.874 with transfers** (0.07×) | — |
| **iGPU (CT101)** whole simulation | CPU 0.74–1.01; GPU 2.26–2.34 incl. transfers (kernels 0.78–0.83) → **0.28–0.38×** | — |

- The CLB-08 references ran on Windows; these runs are Linux. Allocator, thread pool and file I/O
  differences confound the comparison, so treat it as indicative.
- GPU outputs are bit-identical on the iGPU: depth/WSE differences 0, state differences 0, ties
  0, overflow 0.

## 5. C: SIMD hot loops (clb03, CPU only)

- **Parity.**
  - All **26 e2e workloads give byte-identical outputs** across upstream `f7f92215`, scalar,
    AVX2 and AVX-512 (`TERRIO_SIMD`).
  - The simdbench unit parity tests pass at all three levels.

### Micro-benchmarks, ms

Two rounds of median-of-15 each; "a, b" is round 1, round 2.

| Kernel | scalar | AVX2 | AVX-512 | quiet speedup (best SIMD) | CLB-08 scalar / AVX2 / AVX-512 |
|---|---|---|---|---|---|
| pred3 f32 (512² tile) | 1.097, 1.050 | 0.067, 0.058 | 0.059, 0.250¹ | 18× | 1.40 / 0.065–0.069 / 0.072–0.078 |
| pred3 f64 | 0.957 | 0.703, 0.531 | 0.989, 0.879 | 1.8× (AVX2); AVX-512 ≈ scalar | 1.41 / 0.78–0.80 / 0.78–0.86 |
| pred2 u16 | 0.397 | 0.035 | 0.071, 0.028 | 11–14× | 0.48–0.51 / 0.040–0.085 / 0.036–0.038 |
| pred2 u8 ×3 | 0.488 | 0.034 | 0.093, 0.030 | 14–16× | 0.69–0.71 / 0.049–0.097 / 0.042–0.043 |
| pred2 32-bit | 0.174 | 0.032 | 0.102, 0.028 | 5–6× | 0.27 / 0.039–0.078 / 0.039 |
| average2 f32 | 11.90 | 8.99, 8.87 | 8.98, 8.93 | 1.34× | 31.4 / 20.8–21.2 / 21.0–22.6 |
| average2 u8 | 23.81 | 5.60, 5.12 | 5.23, 5.21 | 4.6× | 33.4–37.1 / 12.6–13.0 / 11.5–13.4 |
| average2 u16 | 24.86 | 6.95, 6.29 | 6.14 | 4.0× | 33.7–34.4 / 14.3–16.2 / 16.0–16.8 |
| vertical 8 cols, 4 taps | 19.8 | 9.3 | 8.8, 9.3 | 2.1–2.3× | 29.5–38.5 / 18.3–23.6 / 20.3–23.7 |
| vertical 8 cols, 8 taps | 33.9 | 11.96, 11.72 | 10.57, 10.70 | 2.9× / **3.2×** | 48.8–56.9 / 21.2–26.0 / 22.3–29.3 |
| vertical generic, 4 taps | 18.4 | 9.19 | 8.77, 9.28 | 2.0× | 27.1–34.0 / 23.7–23.8 / 19.3–25.7 |
| vertical generic, 8 taps | 27.7 | 12.35 | 10.15, 10.46 | 2.2× / **2.7×** | 41.1–50.1 / 21.6–46.2 / 20.7–26.9 |

¹ AVX-512 round-1 outliers on the cache-resident tiles (pred3 0.250; pred2 0.07–0.10 in round 1)
are probably license/frequency transitions on Rocket Lake. They disappear in round 2.

- **Quiet results strengthen C's case.** The memory-bound overview kernels now gain 1.3–4.6×,
  against 1.5–2.9× on the loaded host.
- **AVX-512 is worth having only on the 8-tap vertical pass** (+10–20% over AVX2).
  - It is *slower* than AVX2 on pred3 f64.
  - Recommendation: ship AVX2 kernels; gate AVX-512 behind measurement per kernel.

### E2E, `--threads 1` CPU time, median of 7

Scalar / AVX2 / AVX-512 speedup over upstream.

| Workload | scalar→AVX2 | scalar→AVX-512 | CLB-08 (loaded) |
|---|---|---|---|
| zstd_pred3_f32 | 1.24× | 1.23× | 1.15× |
| deflate_pred3 | 1.105× | 1.115× | — |
| lzw_pred3 | 1.093× | 1.091× | 1.10 / 1.13× |
| cog_average_u8_zstd | 1.108× | 1.106× | — |
| cog_average_u8 | 1.05× | 1.05× | — |
| lzw_pred2_u8 | 1.04× | 1.04× | — |
| zstd_pred2_u16 | 1.05× | 1.10× (spread 23%) | — |
| others (DEFLATE/LZW-bound) | ≈ 1.00× | ≈ 1.00× | ≈ 1.00× |

- Spreads were 0–8%, except zstd_pred2_u16 at 23%.
- **Multithreaded wall time (8 threads):** 1–8% gains.
  - deflate_pred3 1.07×, lzw_pred3 1.05×, cog_average_u8_zstd 1.07/1.08×.
  - The CLB-08 wall runs were unusable (spreads of 100–1250%). These are the first valid
    multithreaded numbers.

## 6. Pending: P2200 on CLB15 (submitted, not run yet)

- The jobs are held until the Windows-CI burst reservation on clb15-slurm ends. That reservation
  ends 2026-12-09 ~13:12 EST, and CT220 is in the clb15-winci profile until then.

| Job | Name | Contents | Limit |
|---|---|---|---|
| **83369** | qb-p2200-a | `vulkaninfo`, then A gpu-bench (Vulkan; CPU and GPU sides, all threads) at 4k², 16k² and 24k², then `a-cpu_bench` at 1 thread at 16k², all on the same node | 8 h |
| **83370** | qb-p2200-fm | fast-map killtest (CPU + GPU) ×5, then killtest_cpu at 8 and 1 threads ×5 | 3 h |
| **83371** | qb-p2200-b | B info and transfer probe; focal mean/gauss/min/max/median at k=3…31 (4k² and 16k²); fill and proximity at 4k² and 16k² (plus maxdist 1024); bw; calc. CPU reps 5 on the same node. | 20 h |

- **Submission settings:** `-p clb-gpu --gres=gpu:1 --constraint=p2200 -A ras-commander
  --exclusive --mem=0 --begin=2026-12-09T13:30` (local; EligibleTime 18:30 UTC), with
  `afterok:83372` (the build).
  - State at writing: PENDING (BeginTime).
- **Sampling:** each job snapshots uptime and `nvidia-smi` before every set and runs a 1 s
  `nvidia-smi` sampler.
- **Outputs:** `/mnt/fim-nas/jobs/quiet-bench-20261208/logs/<name>-<jobid>.log` and
  `results/gpu-util-*.csv` (the FIM-Commander share, `jobs\quiet-bench-20261208`).
- **What they decide:**
  1. Whether warp's 2.2–2.8× holds or grows once the GPU host is also quiet.
  2. Whether cubic and fused clear about 2×.
  3. B's fill and median ratios against a CPU of the same era on the same node.

## 7. Failures and anomalies (recorded and worked around)

- **Build 83359 FAILED.** An unquoted `log A gpu-bench (gpu)` in the build script caused a bash
  syntax error. It was rebuilt as **83372**, and the dependents were repointed with
  `scontrol update dependency=afterok:83372`.
- **simdbench build.** Job 83383 failed twice over: the crate thought it was inside the parent
  workspace, and the `#[path]` reached one level too short. It was fixed with a staged
  `[workspace]` stanza and a `research/crates` symlink, then rerun as **83471** (OK).
- **A CPU jobs 83362/83366** called `cpu_bench` instead of `a-cpu_bench` (command not found).
  They were rerun as **83472** (all threads) and **83473** (1 thread).
- **CT101 i915 GPU resets** on long median dispatches (section 3.2). Small-strip retry results
  are as recorded there.
- **CT101 hit its 4 GiB cap** during A slope at 16k². That cell is marked contaminated; the 16k²
  warp/cubic/fused and all 24k² iGPU runs were skipped.
- **No 16k² CPU on CT101 for B.** Focal at 16k² on 4 vCPU would take hours, so the 16k² CPU
  reference is clb03.
- `nvidia-smi` and `intel_gpu_top` were not available for the iGPU. Host-side i915 sysfs
  counters were used instead.

## 8. Reproduce

- **Job folder:** the NAS job folder `jobs/quiet-bench-20261208/` on the FIM-Commander share.
  - `src.tar.gz` and `vendor.tar.gz` hold the sources and the vendored crates.
  - `jobs/` holds the scripts:
    - `00-build.sh`: the build.
    - CPU: `10-cpu-a.sh`, `20-cpu-b.sh`, `30-cpu-fm.sh`, `40-cpu-c.sh`, `41-cpu-c-micro.sh`.
    - GPU: `50-gpu-a.sh`, `51-gpu-b.sh`, `52-gpu-fm.sh`.
    - iGPU: `60-igpu-ct101.sh`.
  - `logs/` holds the job logs.
- **clb03 job IDs:** 83372 (build), 83472 / 83473 (A), 83363 (B), 83361 (fast-map), 83360 (C
  e2e), 83471 (C micro).
- **CT101 logs:** `~/qb/results/ct101-run.log` and `ct101-retry.log`.
