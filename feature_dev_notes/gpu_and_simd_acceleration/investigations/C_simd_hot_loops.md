# Investigation C: scalar hot loops worth runtime-dispatched AVX2/AVX-512 at 0 ULP

**Date:** 2026-12-08 · **Machine:** CLB-08 (i9-11900KF; AVX2, AVX-512 F/BW/DQ/VL), Windows 11,
`x86_64-pc-windows-gnu`, Rust 1.99.1 · **Upstream:** `opengeos/terrio` main at
`f7f9221588f899a90f0545ef18bb11eb4e23fcb1` (2026-12-08)
**Prototype branch:** `research/simd-hot-loops` in `C:\Users\bill\src\terrio-simd-c` (commits
`6809e3f5` kernels, `1de62d6a` harness). Nothing was pushed and no PR was opened.

## Summary

- **The codecs, not the resampling loops, dominate.** In every COG and DEFLATE workload,
  terrio's own DEFLATE encoder (`deflate_compress.rs`, a libdeflate port) took 58–95% of the
  in-process CPU samples; LZW took 75–82% of the LZW runs and `zrip` (ZSTD, already AVX2 through
  `fearless_simd`) 78–95% of the ZSTD runs. DEFLATE's hot loop is libdeflate's hash-chain
  matchfinder, which is latency-bound pointer chasing. It already compares 8 bytes at a time, so
  SIMD has little to offer it.
- **Exact (0-ULP) SIMD is cheap when each lane computes one output** and takes the scalar
  operations in the scalar order. Rust never contracts `a * b + c` into an FMA, and
  `_mm*_add_pd`/`_mm*_mul_pd`/`cvtpd_ps` round exactly as the scalar `+`, `*` and `as f32` do.
  Integer kernels (predictors, integer averages) are exact by construction. The one caveat
  applies to the scalar code too: Rust does not fix which NaN payload or sign an operation on two
  NaNs returns (LLVM may commute `fadd`'s operands). Two copies of the *scalar* loop already
  differed there in my tests, so the parity criterion is "bit-identical except NaN payload/sign".
- **Three prototypes are exact.** They are the TIFF predictor encoders, the COG factor-2
  AVERAGE, and the COG convolution vertical pass. Unit parity tests pass at scalar, AVX2 and
  AVX-512, and 17 CLI workloads give **byte-identical files** across upstream, scalar, AVX2 and
  AVX-512.
- **Measured gains.** The kernels run 9–20× faster on the predictors (cache-resident tile) and
  1.3–2.9× on the overview kernels (memory-bound). That is only **0–15% of process CPU time** end
  to end, because the codecs dominate. AVX-512 is no faster than AVX2 on the memory-bound kernels;
  it pays only where the kernel is compute-bound (8-tap generic vertical pass: 2.0× vs AVX2's
  1.1–1.9×).
- **The prototypes landed on the cheaper paths.** The unmasked factor-2 average is already cheap:
  1.3% of samples on a DEM without nodata. The expensive overview paths are the **masked** ones
  that every DEM with nodata takes: masked average 17%, masked convolution 21% + 9%. Those, and
  the per-pixel `round` call and `BandView::get` dispatch in `translate`, are the next targets.

## 1. Profiles

**Method.** ETW sampling (`samply`, WPR) needs administrator rights, which this session lacks, and
`cargo flamegraph` needs `perf`/DTrace. I therefore wrote a small non-admin sampler
(`research/simd-hot-loops/rsampler`). It gives each target thread a sampler thread that
suspends the target about every 3 ms, reads RIP, and resumes it. Symbols come from the COFF table
of a `CARGO_PROFILE_RELEASE_STRIP=none` release build (`nm`). Percentages are of the samples
inside `terrio.exe`; samples in `ntdll` (idle rayon workers, I/O waits) are excluded. The sampler
perturbs wall time heavily, but the in-process proportions are stable from run to run. Inlined
callees are attributed to their callers.

**Inputs** (synthetic, `mkdata.py`). The DEM is a 6000 × 6000 Float32 smooth surface with
Gaussian noise and a −9999 nodata hole. `dem_nan` is the same surface with a NaN hole, rows of
−0.0 and no nodata. The UInt16 band (×100, nodata 0) and the 3-band Byte image come from the same
surface. The noise makes the data harder to compress than real terrain, so the codec shares below
are probably upper bounds.

Profile of upstream code (the prototype binary at `TERRIO_SIMD=scalar`, which runs the upstream
loops):

| Workload | Dominant (in-exe share) | Next |
|---|---|---|
| COG + DEFLATE, AVERAGE, f32 with nodata | DEFLATE 81% | masked `average<f32>` 17% |
| COG + DEFLATE, AVERAGE, 3×Byte | DEFLATE 60% | `average<u8>` 14%, `chunk_bytes<u8>` (band→pixel interleave) 11%, f64→u8 collect 10% |
| COG + DEFLATE, BILINEAR, f32 with nodata | DEFLATE 67% | masked convolution horizontal 21%, vertical 9% |
| COG + DEFLATE, CUBIC, f32 with nodata | DEFLATE 66% | masked convolution horizontal 18%, vertical 10% |
| COG + DEFLATE, MODE, UInt16 | DEFLATE 82% | `mode<u16>` 10% |
| COG + DEFLATE, AVERAGE / BILINEAR / CUBIC, f32 **without** nodata | DEFLATE 90–95% | unmasked average 1.3%; convolution horizontal 5–9%, vertical 2–4% |
| warp bilinear f32 → EPSG:3857 | `warp_row` 35% + `Kernel::bilinear` 19% | `footprint_scales` 8%, projection ~5% |
| warp average (`--tr 4`) | `warp_area_row` 64% | validity `Vec<bool>` collect 15%, `transform_row` 12% |
| warp mode UInt16 | `area_value` 39%, `warp_area_row` 28% | heap alloc/grow ~17% (allocation, not SIMD) |
| dem hillshade / slope | too short to resolve (≈0.3 s of parallel compute) | already `avx2_rows!` (upstream `ops/window.rs:68`); remaining time is buffer fill and I/O |
| translate f32→UInt16 `--scale` with nodata | validity collect through `BandView::get` 35%, conversion closure 19% | out-of-line `round` call 17%, `BandView::get` 11% |
| translate f32→Int16 | conversion closure 52% | `read_with_retained` 19% |
| GTiff DEFLATE + PREDICTOR=3 f32 | DEFLATE 82% | predictor 12% |
| GTiff DEFLATE + PREDICTOR=2 u16 | DEFLATE 90% | predictor 8% |
| GTiff LZW + PREDICTOR=2 3×Byte | LZW 75% | `chunk_bytes<u8>` 14%, predictor 7% |
| GTiff LZW + PREDICTOR=3 f32 | LZW 82% | predictor 16% |
| GTiff ZSTD + PREDICTOR=3 / 2 | `zrip` 85–95% | predictor 3–7% |

**Notes.**

- Upstream already multiversions the DEM 3×3 rows and Zarr interleaving with AVX2 (`avx2_rows!`,
  `ops/window.rs:68`). That macro compiles the *same source* twice, so it is exact by
  construction and is upstream's own precedent for this work.
- The DEM kernels' `_mm_rsqrt_ps` path (`ops/dem.rs:547`, `:694`) matches GDAL's x86 output but
  can differ between Intel and AMD CPUs, as its comment says. It is a cross-CPU reproducibility
  issue, not a SIMD-parity one.
- COG overviews go through `drivers/gdal_overview.rs`; `terrio overviews` and in-place GeoTIFF
  overviews go through `ops/overview_kernel.rs`. The fork's AVX2/AVX-512 AVERAGE (17b6ae72)
  covers the second, and these prototypes cover the first.

## 2. Ranked candidates

The share column is the in-exe share in the workloads where the candidate appears. Gain is the
measured kernel speed-up or my estimate.

| # | Candidate (file) | Share | Expected kernel gain | Effort | 0-ULP risk | Notes |
|---|---|---|---|---|---|---|
| 1 | TIFF predictor 2/3 **encode** (`drivers/gtiff_write.rs:2097` `apply_predictor`) | 3–16% of predicted GTiff/COG writes | **9–20×** (measured) | S | none (integer) | Also removes a `to_vec()` per row. Prototyped. |
| 2 | **Masked** overview AVERAGE and convolution (`gdal_overview.rs:1471`, `:1046` mask branches; `ops/overview_kernel.rs` masked rows) | 17–30% of COG/overviews of any DEM with nodata | est. 1.5–3× | M | low–medium | The paths real DEMs take. Per-lane validity weights; a skipped tap must stay *skipped* (blend, not `+= 0.0`: `-0.0 + 0.0 = +0.0`). |
| 3 | Unmasked factor-2 AVERAGE f32/u8/u16 (`gdal_overview.rs:1509`) | 1–14% | **1.5–2.9×** (measured) | S | none | Prototyped. u8 is limited by its f64 intermediate (8 bytes per output): emitting the overview type directly would help more than wider vectors. |
| 4 | Convolution **vertical** pass (`gdal_overview.rs:1162–1290`) | 2–10% | **1.3–2.4×** (measured) | S | none | Prototyped: lanes = output columns, the two-accumulator `v_generic` order kept per lane. |
| 5 | Convolution **horizontal** pass (`h_generic`, `h_sse_*`) | 5–21% | est. 1.5–2× | M | low | Vectorize across 4/8 source rows (same weights and offsets per row), not across taps. GDAL's 4-lane SSE2 order must be kept per lane for u8/u16. |
| 6 | Type conversion `convert_value` / `warp_round` (`ops/mod.rs:356`) in translate | `round` 17% + closure 19–52% | est. 2–4× | M | none if done right | `f64::round` is an out-of-line call on the x86-64 baseline; under `target_feature(avx2)` LLVM lowers it exactly. The bigger cost is the per-pixel closure and the `BandView::get` enum dispatch: do slice-wise conversion first (a scalar refactor), then multiversion it. |
| 7 | Band→pixel interleave `chunk_bytes<u8>` (`gtiff_write.rs:2226`) | 11–14% of multi-band Byte writes | est. 3–6× | S–M | none (byte moves) | `pshufb` 3- and 4-band interleave. |
| 8 | Warp bilinear/cubic kernel (`ops/warp.rs:6668`) | 19% + 35% `warp_row` | est. 1.3–2× | L | medium | Per-pixel taps with branches: needs gathers and masked blends; the sum order is per pixel, so exact is possible, but the edge/periodic/mask cases are many. |
| 9 | Unpredict (decode, `tiff_codecs.rs:1271`) | not visible (reads too short) | prefix sums | S | none | Decode is already partly restructured (`float_planes`); low priority. |
| — | DEFLATE matchfinder (`deflate_compress.rs:852`) | 58–95% | small | — | — | Latency-bound hash chains; already 8-byte compares. The levers are level choice, chunk parallelism and ZSTD, not SIMD. |
| — | ZSTD (`zrip`), LZW hash encoder | 75–95% | — | — | — | External crate (already AVX2) / serial hash loop. |

**Summation-order and FMA hazards.**

- Any kernel that vectorizes *within* a sum changes the order of additions and breaks 0 ULP:
  bilinear and cubic taps, `h_generic`'s two-accumulator split, `v_generic`, warp area sums, and
  the `sum`/`mean` reductions of zonal and statistics code.
- GDAL's SSE2 functions fix a 4-lane order (`hsum = (a0 + a2) + (a1 + a3)`), which terrio
  reproduces in scalar code. A wider vector must keep that grouping, not widen it.
- Never use FMA intrinsics, and do not enable `fma` in a `target_feature` copy of an existing
  loop. Rust does not contract today, but explicit `mul_add` or `_mm256_fmadd_pd` would round
  once instead of twice.
- `f32` work types (`as f32 as f64` after each sum) must round at the same points.
- Signed zeros matter: a masked-out tap must be skipped, not added as `0.0`.

## 3. Prototype results

**Code** (`research/simd-hot-loops`, commit `6809e3f5`):

- `crates/terrio/src/simd_level.rs`: one detection (`is_x86_feature_detected!`, cached) of AVX2
  and AVX-512 F+BW+DQ+VL. `TERRIO_SIMD=scalar|avx2` caps it for A/B runs.
- `crates/terrio/src/tiff_predict_simd.rs`: predictor 2 (sub of 8/16/32/64-bit lanes in 32- or
  64-byte blocks from the row's end) and predictor 3 (`pshufb` + permutes for the byte-plane split
  of 4-byte samples, then the byte differences). `apply_predictor` calls it.
- `crates/terrio/src/drivers/gdal_overview_simd.rs`: `average2_f32` (even/odd deinterleave,
  `(q*a + q*c) + (q*b + q*d)` per lane, `cvtps_pd`), `average2_int` (`maddubs` / mask-and-shift
  pair sums, `(s + 2) >> 2`), and `vertical_8cols` / `vertical_generic`. Wired into
  `gdal_overview::average` and `convolution`.
- All `x86_64` code sits behind `#[cfg(target_arch = "x86_64")]` with a scalar fallback;
  `wasm32` and `aarch64` compile only the scalar loops.

**Parity.**

- **Unit tests** (in each new module, run through `simdbench` at all three levels): randomized
  data plus NaN, ±0.0, ±∞, subnormals, `f32::MAX`, −9999, 255/65535 extremes, random bit
  patterns. Widths 0–139 and around every block size (255/256/257, 1023–1025, 4097). Strides 1–5,
  tap counts 0–17. Predictors are byte-for-byte identical. Overview kernels are bit-identical
  except NaN payload/sign, which is also unstable between two scalar copies (see Summary).
- **In-crate tests:** the `gdal_overview` (8, including the new kernel tests), `gtiff_write`
  (75), `cog` (74) and `overview` (117) unit tests pass.
- **End to end:** 17 CLI workloads give SHA-256-identical files across the upstream binary and
  the prototype at scalar, AVX2 and AVX-512. They cover COG AVERAGE/BILINEAR/CUBIC/MODE (f32
  with and without nodata including NaN and −0.0, 3×Byte, UInt16), DEFLATE/ZSTD COGs, and
  GTiff DEFLATE/LZW/ZSTD with predictors 2 and 3. A profile confirmed that each new kernel ran
  (`average2_f32_avx512`, `average2_u8_avx512`, `vertical_8cols_avx512`,
  `vertical_generic_avx512`).
- **Builds:**
  - `cargo build -p terrio --target wasm32-unknown-unknown`: passes.
  - `... --no-default-features --features geotiff`: passes. The new files add no WASM warnings
    after the cfg cleanup; upstream has about 30 dead-code warnings of its own on WASM.
  - `cargo clippy -p terrio --lib -- -D warnings` (x86-64): passes.
  - `cargo fmt --check`: passes.
  - `cargo +1.90 check -p terrio --lib` (MSRV): passes.

**Micro-benchmarks** (`simdbench`, single thread; median of 15, two rounds; ms):

| Kernel | scalar | AVX2 | AVX-512 | best gain |
|---|---|---|---|---|
| pred3 f32, one 512² tile (1 MiB) | 1.40 | 0.065–0.069 | 0.072–0.078 | 20× |
| pred3 f64 (split scalar, diff SIMD) | 1.41 | 0.78–0.80 | 0.78–0.86 | 1.8× |
| pred2 u16 | 0.48–0.51 | 0.040–0.085 | 0.036–0.038 | 13× |
| pred2 u8 × 3 bands | 0.69–0.71 | 0.049–0.097 | 0.042–0.043 | 16× |
| pred2 32-bit | 0.27 | 0.039–0.078 | 0.039 | 7× |
| average2 f32, 6000² → 3000² | 31.4 | 20.8–21.2 | 21.0–22.6 | 1.5× |
| average2 u8 | 33.4–37.1 | 12.6–13.0 | 11.5–13.4 | 2.9× |
| average2 u16 | 33.7–34.4 | 14.3–16.2 | 16.0–16.8 | 2.4× |
| vertical 8cols, 4 taps (bilinear) | 29.5–38.5 | 18.3–23.6 | 20.3–23.7 | 1.6× |
| vertical 8cols, 8 taps | 48.8–56.9 | 21.2–26.0 | 22.3–29.3 | 2.3× |
| vertical generic, 4 taps | 27.1–34.0 | 23.7–23.8 | 19.3–25.7 | 1.4× |
| vertical generic, 8 taps (cubic f32) | 41.1–50.1 | 21.6–46.2 | 20.7–26.9 | 2.0× |

**End to end** (`bench_cpu.py`: `--threads 1`, process CPU time from `GetProcessTimes`, median
of 7, configurations interleaved; Windows CPU time has 15.6 ms granularity):

| Workload | upstream | scalar | AVX2 | AVX-512 | gain AVX2 / AVX-512 |
|---|---|---|---|---|---|
| COG DEFLATE AVERAGE f32 (no nodata) | 4.61 s | 4.61 | 4.53 | 4.42 | 1.02× / 1.04× |
| COG DEFLATE AVERAGE 3×Byte | 3.72 | 3.72 | 3.70 | 3.69 | 1.00× / 1.01× |
| COG DEFLATE BILINEAR f32 | 4.39 | 4.70 | 4.55 | 4.41 | 1.03× / 1.07× |
| COG DEFLATE CUBIC f32 | 4.86 | 4.97 | 4.72 | 4.92 | 1.05× / 1.01× |
| COG ZSTD AVERAGE f32 | 2.20 | 2.19 | 2.16 | 2.13 | 1.01× / 1.03× |
| COG ZSTD AVERAGE 3×Byte | 1.81 | 1.83 | 1.72 | 1.83 | 1.06× / 1.00× |
| GTiff DEFLATE pred3 f32 | 2.17 | 2.33 | 2.25 | 2.34 | 1.04× / 0.99× |
| GTiff DEFLATE pred2 u16 | 1.63 | 1.55 | 1.53 | 1.64 | 1.01× / 0.94× |
| GTiff LZW pred2 3×Byte | 1.63 | 1.67 | 1.55 | 1.64 | 1.08× / 1.02× |
| GTiff LZW pred3 f32 | 2.50 | 2.52 | 2.30 | 2.23 | 1.10× / 1.13× |
| GTiff ZSTD pred3 f32 | 1.78 | 1.70 | 1.48 | 1.48 | 1.15× / 1.15× |
| GTiff ZSTD pred2 u16 | 0.67 | 0.64 | 0.63 | 0.63 | 1.03× / 1.03× |

**Caveats.**

- Other agents kept CLB-08 at about 90% CPU throughout. The spread across 7 runs was 11–54% per
  configuration, so end-to-end differences under ~5% are within noise; only the LZW/ZSTD
  predictor-3 gains (10–15%) stand out.
- Multi-threaded wall-time runs (`bench_e2e.py`, `out/e2e.txt`) had spreads of 100–1250% and
  are not usable.
- The gains match the profile shares: a kernel worth 3–16% of a run, made 1.5–20× faster, saves
  at most that share.
- Re-run on a quiet machine before quoting numbers upstream.
- AVX-512 did not beat AVX2 on any memory-bound kernel, and Rocket Lake downclocks little but
  gains nothing from the extra width when bound by DDR4 bandwidth.

## 4. Dependency policy: `std::simd`, `pulp`/`wide`/`fearless_simd`, or `core::arch`

**Upstream policy** (`AGENTS.md`, `docs/contributing.md`, `.cargo/audit.toml`, `about.toml`):

- Stay pure Rust: no C toolchain, and the library must keep building for WebAssembly.
- MSRV 1.90 on **stable**.
- `cargo audit` fails on vulnerabilities only.
- `cargo about` limits licenses to a permissive allowlist (MIT, Apache-2.0, Zlib, BSD, …).
- There is no `deny.toml` (no cargo-deny bans list).
- Release-profile changes need their own validation.

| Option | Verdict |
|---|---|
| `std::simd` (portable SIMD) | **Not acceptable**: still nightly-only (`portable_simd`); it would break the stable MSRV and CI. It also has no run-time dispatch by itself. |
| `wide` (+`safe_arch`, `bytemuck`) | Already in `Cargo.lock` through `wbprojection`, and its licenses pass. However, it chooses the instruction set **at compile time** from `cfg(target_feature)`: a default x86-64 build gets SSE2 only, and there is no run-time AVX2/AVX-512 dispatch. You could wrap it in `#[target_feature]` copies, but then it saves little over `core::arch`. |
| `fearless_simd` | Already in the tree through `zrip` (ZSTD), Apache-2.0/MIT. It dispatches at run time (AVX2, NEON, WASM simd128). I did not find an AVX-512 level. It is the best candidate if upstream wants one portable abstraction across x86, NEON and wasm; it adds no new dependency to the lock file, but it would be a new direct dependency of `terrio`. |
| `pulp` | Not in the tree. MIT. It dispatches at run time, including an AVX-512 ("V4") level. I did not verify whether that level still needs a non-default feature on stable 1.90. It would be a new dependency for modest benefit. |
| `core::arch` + `#[target_feature]` + `is_x86_feature_detected!` | **Recommended.** No dependency; stable (AVX-512 intrinsics are stable since 1.89, so the 1.90 MSRV covers them, and the MSRV check passed). It matches upstream's existing `avx2_rows!` and `http/tls.rs` detection and the fork's 17b6ae72. Exactness is easiest to audit, because each intrinsic names its rounding. The cost is `unsafe` blocks with SAFETY comments, which upstream already uses. |
| `avx2_rows!`-style multiversioning (same source twice) | Best first step where LLVM vectorizes the scalar loop once it is laid out per lane (vertical passes, conversion loops). It is exact by construction. Add an `avx512` arm to the macro for compute-bound kernels. |

## 5. Recommended PR sequence (each independent, upstream-sized)

1. **TIFF predictor encode SIMD** (`tiff_predict_simd.rs` + `apply_predictor`).
   - About 300 lines: kernels and tests.
   - Integer-only, so the byte-identity argument is trivial; drop the per-row `to_vec`.
   - Evidence: the existing `predictors_match_libtiff` test plus the randomized test; 10–15%
     CPU on LZW/ZSTD predictor-3 writes.
   - Introduce the small shared `simd_level` detection here (or extend `ops/window.rs`), with
     `TERRIO_SIMD` as a documented test-only cap, or keep the cap `cfg(test)`-only if upstream
     prefers no environment knob.
2. **COG convolution passes** (`gdal_overview.rs`).
   - Ship the vertical pass now, written as per-lane loops under `avx2_rows!` if LLVM vectorizes
     them, otherwise as the intrinsics prototyped here.
   - Then the horizontal pass across rows.
   - Unmasked first, masked (validity weights, blend-not-add) as a follow-up in the same PR
     series.
3. **Masked and unmasked overview AVERAGE**, COG and `overviews` paths together:
   - `gdal_overview::average` (this prototype, plus the masked branch);
   - `ops/overview_kernel.rs` (port of the fork's 17b6ae72, which handles masked u8/u16/f32).
   - Consider writing the overview type directly instead of `Vec<f64>`, since the f64
     intermediate is the u8 path's real cost.
4. **Slice-wise type conversion in translate/warp output.**
   - First a scalar refactor: convert whole slices instead of a closure per pixel, and match the
     `BandView` variant once per slice.
   - Then multiversion it, so that `round`/`clamp`/`as` become `vroundpd`-based exact sequences.
   - Exact by LLVM's `llvm.round` lowering. Verify with ±0.5 ties, ±2⁵², NaN, ±∞, and
     out-of-range clamps.
5. **Multi-band Byte interleave** (`chunk_bytes`) with `pshufb` for 3 and 4 bands.
6. (Later, larger) **Warp bilinear/cubic per-pixel kernels** with gathers and masked blends, only
   after 1–5, and only with a GDAL comparison on real data per `docs/testing.md`.

Separately, and not SIMD: the DEFLATE encoder is the real COG cost. Measure the `LEVEL`/`ZLEVEL`
defaults against GDAL's, and the chunk-level parallelism, before spending more effort on
resampling kernels.

## Reproduce

- Clone: `C:\Users\bill\src\terrio-simd-c`, branch `research/simd-hot-loops`, harness in
  `research/simd-hot-loops/` (see its README).
- Kernel parity and micro-benchmarks:

  ```sh
  cd research/simd-hot-loops/simdbench
  for l in scalar avx2 avx512; do TERRIO_SIMD=$l cargo test --release; done
  cargo run --release -- 15
  ```

- End to end: build `terrio-cli` with `CARGO_PROFILE_RELEASE_STRIP=none`, then run `mkdata.py`,
  `parity.py`, and `bench_cpu.py 7 <workloads>`.
- Raw outputs from this run are in `C:\Users\bill\src\prof\out\`: `micro.txt`, `e2e_cpu.txt`,
  `e2e.txt` and `prof_*.txt`.
