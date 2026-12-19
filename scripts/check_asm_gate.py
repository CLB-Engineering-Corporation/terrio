#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
# SPDX-License-Identifier: MIT
"""Deterministic x86-64 assembly gate for Terrio parity-critical kernels.

Compiles `terrio` (`--no-default-features --features geotiff`) and `terrio-crs`
in `--release` with `--emit=asm` across one or more target ISA baselines
(`sse2`, `x86-64-v3`, `x86-64-v4`) using isolated target subdirectories, parses
the emitted `.s` assembly by function symbol block (Windows COFF and Linux ELF),
and executes FileCheck-style assertions on parity-critical numerical kernels:

  1. Hard FMA-zero gate: FAILS if ANY `vfmadd*`, `vfmsub*`, `vfnmadd*`,
     `vfnmsub*`, `vfmaddsub*`, `vfmsubadd*` instruction appears in any
     parity-critical kernel (ground-truth check on emitted assembly).
  2. Vector register usage (`xmm`, `ymm`, `zmm`) per kernel and ISA.
  3. Out-of-line math `call`/`jmp` audit (`round`, `floor`, `trunc`, `sqrt`,
     `atan`, `sin`, `cos`, etc.) vs inline rounding/sqrt instructions
     (`roundsd`/`vroundsd`/`vrndscalesd`, `sqrtsd`/`vsqrtsd`).
  4. Explicit audit of every `rsqrt*`/`vrsqrt*` instruction site in `ops::dem`
     (`dem.rs:543-555` `approx_inv_sqrt4`, `dem.rs:684-702` `divide_sqrt_f32`)
     as a vendor-dependent (Intel vs AMD) estimate hazard.

Usage:
    python scripts/check_asm_gate.py
    python scripts/check_asm_gate.py --targets sse2,x86-64-v3,x86-64-v4 --json report.json
    python scripts/check_asm_gate.py --skip-build --target-dir target/asm-gate
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parent.parent

ISA_TARGETS: dict[str, dict[str, str]] = {
    "sse2": {
        "label": "SSE2 baseline (default x86-64)",
        "rustflags": "",
        "subdir": "sse2",
    },
    "x86-64-v3": {
        "label": "x86-64-v3 (AVX2 + BMI2 + F16C + FMA ISA)",
        "rustflags": "-C target-cpu=x86-64-v3",
        "subdir": "x86-64-v3",
    },
    "x86-64-v4": {
        "label": "x86-64-v4 (AVX-512F/BW/CD/DQ/VL)",
        "rustflags": "-C target-cpu=x86-64-v4",
        "subdir": "x86-64-v4",
    },
}

CRATE_BUILDS: dict[str, dict[str, object]] = {
    "terrio": {
        "package": "terrio",
        "crate_ident": "terrio",
        "cargo_args": [
            "rustc",
            "-p",
            "terrio",
            "--no-default-features",
            "--features",
            "geotiff",
            "--release",
            "--lib",
            "--",
            "-C",
            "codegen-units=1",
            "--emit=asm",
        ],
    },
    "terrio-crs": {
        "package": "terrio-crs",
        "crate_ident": "terrio_crs",
        "cargo_args": [
            "rustc",
            "-p",
            "terrio-crs",
            "--release",
            "--lib",
            "--",
            "-C",
            "codegen-units=1",
            "--emit=asm",
        ],
    },
}

# Optional assembler encoding prefixes (`{vex}`, `{vex2}`, `{vex3}`, `{evex}`, `{rex}`, `{disp8}`, etc.).
ENCODING_PREFIX_RE = re.compile(r"^(?:\{[a-z0-9_]+\}\s+)+", re.IGNORECASE)

# CRT / libm FMA call targets lowered from `f32::mul_add` / `f64::mul_add` on non-FMA targets (e.g. SSE2).
FMA_CALL_NAMES = frozenset({"fma", "fmaf", "libm::fma", "libm::fmaf"})

# Exact x86-64 FMA instruction mnemonic pattern (FMA3 and FMA4, scalar & packed).
FMA_MNEMONIC_RE = re.compile(
    r"^v?fn?m(?:add|sub)(?:sub|add)?(?:\d{3})?(?:p|s)[sdhb]\b", re.IGNORECASE
)
# Broader catch-all for any FMA3/FMA4 mnemonic family named in the gate contract.
FMA_PREFIX_RE = re.compile(
    r"^(?:vfmadd|vfmsub|vfnmadd|vfnmsub|vfmaddsub|vfmsubadd)[a-z0-9]*$", re.IGNORECASE
)

RSQRT_MNEMONIC_RE = re.compile(r"^v?rsqrt(?:14|28)?[ps][sd]$", re.IGNORECASE)

INLINE_ROUND_RE = re.compile(
    r"^(?:v?round[ps][sd]|vrndscale[ps][sd])$", re.IGNORECASE
)
INLINE_SQRT_RE = re.compile(r"^v?sqrt[ps][sd]$", re.IGNORECASE)

XMM_REG_RE = re.compile(r"(?:%|\b)xmm\d+\b", re.IGNORECASE)
YMM_REG_RE = re.compile(r"(?:%|\b)ymm\d+\b", re.IGNORECASE)
ZMM_REG_RE = re.compile(r"(?:%|\b)zmm\d+\b", re.IGNORECASE)

CALL_JMP_RE = re.compile(r"^(?:callq?|jmpq?)\s+([^\s#;,]+)", re.IGNORECASE)

# CRT / libm math symbols (Windows MSVC, Linux glibc/libm, Rust libm).
MATH_CALL_NAMES = frozenset(
    {
        "round",
        "roundf",
        "floor",
        "floorf",
        "ceil",
        "ceilf",
        "trunc",
        "truncf",
        "rint",
        "rintf",
        "nearbyint",
        "nearbyintf",
        "sqrt",
        "sqrtf",
        "cbrt",
        "cbrtf",
        "sin",
        "sinf",
        "cos",
        "cosf",
        "tan",
        "tanf",
        "asin",
        "asinf",
        "acos",
        "acosf",
        "atan",
        "atanf",
        "atan2",
        "atan2f",
        "sinh",
        "sinhf",
        "cosh",
        "coshf",
        "tanh",
        "tanhf",
        "asinh",
        "asinhf",
        "acosh",
        "acoshf",
        "atanh",
        "atanhf",
        "exp",
        "expf",
        "exp2",
        "exp2f",
        "expm1",
        "expm1f",
        "log",
        "logf",
        "log2",
        "log2f",
        "log10",
        "log10f",
        "log1p",
        "log1pf",
        "pow",
        "powf",
        "hypot",
        "_hypot",
        "hypotf",
        "_hypotf",
        "fmod",
        "fmodf",
        "remainder",
        "fma",
        "fmaf",
        "sincos",
        "sincosf",
        "ldexp",
        "frexp",
    }
)


def _strip_call_target(raw: str) -> str:
    """Normalize AT&T/Intel CRT call targets (e.g. `*__imp_round(%rip)`, `round@PLT`)."""
    t = raw.strip()
    if t.startswith("*"):
        t = t[1:]
    t = re.sub(r"\(%rip\)$", "", t)
    t = re.sub(r"@(?:PLT|GOTPCREL|plt)$", "", t)
    if t.startswith("__imp_"):
        t = t[len("__imp_") :]
    if t.startswith("_") and t[1:] in MATH_CALL_NAMES and t not in MATH_CALL_NAMES:
        t = t[1:]
    return t


def is_math_call(target: str) -> str | None:
    """Return normalized math symbol name if target is an out-of-line math call."""
    norm = _strip_call_target(target)
    if norm in MATH_CALL_NAMES:
        return norm
    # Rust core/std/libm mangled calls for rounding/trig/sqrt.
    if norm.startswith(("_R", "_ZN")):
        tokens = extract_symbol_tokens(norm)
        if "libm" in tokens or "math" in tokens:
            for tok in reversed(tokens):
                if tok in MATH_CALL_NAMES:
                    return f"libm::{tok}"
    return None


def extract_symbol_tokens(sym: str) -> list[str]:
    """Extract ordered identifier tokens from Rust v0 (`_R...`) or legacy (`_ZN...`) symbols.

    This is deterministic, pure-Python, and handles backreferences/closures/impls
    without invoking external demanglers.
    """
    s = sym.strip().strip('"')
    if s.startswith("_ZN"):
        # Legacy Rust mangling: _ZN<len><ident>...17h<hash>E
        tokens: list[str] = []
        i = 3
        n = len(s)
        while i < n and s[i] != "E":
            m = re.match(r"(\d+)", s[i:])
            if not m:
                break
            length = int(m.group(1))
            i += len(m.group(1))
            tok = s[i : i + length]
            i += length
            if re.fullmatch(r"h[0-9a-f]{16}", tok):
                break
            tokens.append(tok)
        return tokens
    if s.startswith("_R"):
        # Rust v0 mangling (RFC 2603): identifiers appear as `<decimal-len>[_]<ident>`
        # after path/disambiguator/crate-root tags. Extract all valid length-prefixed
        # identifiers while skipping base62 disambiguators/backrefs (`s..._`, `B..._`, `Cs..._`).
        tokens = []
        i = 2
        n = len(s)
        while i < n:
            ch = s[i]
            # Skip base-62 sequences that start with a tag letter:
            # Cs<hash>_ (crate disambiguator), s<num>_ (disambiguator), B<num>_ (backref),
            # L<num>_ (lifetime), j<hex>_ / etc.
            if ch == "C" and i + 1 < n and s[i + 1] == "s":
                j = s.find("_", i + 2)
                if j != -1:
                    i = j + 1
                    continue
            if ch in ("B", "L", "s") and i + 1 < n:
                # Could be backref/disambiguator ending in '_'
                m_b = re.match(r"[0-9A-Za-z]*_", s[i + 1 :])
                if m_b and (ch != "s" or (i > 2 and s[i - 1] in "0123456789_BCMNXYI")):
                    # Check if preceded by a tag rather than inside an ident (we advance past idents directly)
                    i = i + 1 + m_b.end()
                    continue
            if ch.isdigit():
                # Length-prefixed identifier: optional leading 'u' (punycode) handled too
                m_len = re.match(r"([1-9]\d*)(_?)", s[i:])
                if m_len:
                    length = int(m_len.group(1))
                    start = i + len(m_len.group(1)) + len(m_len.group(2))
                    end = start + length
                    if end <= n:
                        cand = s[start:end]
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", cand):
                            tokens.append(cand)
                            i = end
                            continue
            i += 1
        return tokens
    return [s]


def format_short_name(sym: str, tokens: list[str]) -> str:
    """Create a concise readable label from extracted symbol tokens."""
    if not tokens:
        return sym[:80]
    # Keep last up to 6 meaningful tokens for readable reports.
    filtered = [t for t in tokens if t not in ("core", "alloc", "std")]
    use = filtered if filtered else tokens
    return "::".join(use[-6:])


@dataclass
class SymbolMetrics:
    mangled: str
    short_name: str
    tokens: list[str]
    start_line: int
    end_line: int
    insn_count: int = 0
    xmm_insns: int = 0
    ymm_insns: int = 0
    zmm_insns: int = 0
    fma_hits: list[tuple[int, str]] = field(default_factory=list)
    rsqrt_hits: list[tuple[int, str]] = field(default_factory=list)
    inline_round_hits: list[tuple[int, str]] = field(default_factory=list)
    inline_sqrt_hits: list[tuple[int, str]] = field(default_factory=list)
    math_calls: list[tuple[int, str, str]] = field(default_factory=list)
    all_call_count: int = 0


def parse_asm_functions(asm_path: Path) -> list[SymbolMetrics]:
    """Parse a `.s` file (Windows COFF or Linux ELF) into per-function SymbolMetrics."""
    lines = asm_path.read_text(encoding="utf-8", errors="replace").splitlines()
    n = len(lines)

    # Pass 1: discover declared function symbols (captures BOTH .seh_proc and leaf functions!).
    func_syms: set[str] = set()
    for i, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith(".def"):
            m = re.match(r"^\.def\s+([^;]+);", s)
            if m:
                sym = m.group(1).strip()
                # Look ahead up to 4 lines for `.type 32;` (COFF function type)
                for k in range(i + 1, min(i + 5, n)):
                    lk = lines[k].strip()
                    if re.match(r"^\.type\s+32\s*;?", lk):
                        if not sym.startswith('"?'):
                            func_syms.add(sym)
                        break
                    if lk == ".endef":
                        break
        elif s.startswith(".type"):
            # ELF: .type <sym>,@function  or  .type <sym>,%function
            m = re.match(r"^\.type\s+([^,\s]+)\s*,\s*[@%]function", s)
            if m:
                func_syms.add(m.group(1).strip())
        elif s.startswith(".seh_proc"):
            m = re.match(r"^\.seh_proc\s+(.+)$", s)
            if m:
                sym = m.group(1).strip()
                if not sym.startswith('"?'):
                    func_syms.add(sym)

    # Pass 2: collect function body spans and analyze instructions.
    results: list[SymbolMetrics] = []
    cur: SymbolMetrics | None = None

    def flush_cur(end_line: int) -> None:
        nonlocal cur
        if cur is not None:
            cur.end_line = end_line
            results.append(cur)
            cur = None

    for idx, raw in enumerate(lines):
        lineno = idx + 1
        s = raw.strip()
        if not s:
            continue

        # Check for end of current function block.
        # Do not terminate on `.section` alone, because COFF cold-path / EH section switches
        # can appear inside a single function before `.seh_endproc` / `.Lfunc_end`.
        if cur is not None:
            if (
                s == ".seh_endproc"
                or s.startswith(".size ")
                or s.startswith(".size\t")
                or s.startswith(".def ")
                or s.startswith(".def\t")
                or s.startswith(".Lfunc_end")
            ):
                flush_cur(lineno)
                continue

        # Check for start of a declared function label (`<sym>:`)
        if s.endswith(":") and not s.startswith("."):
            label = s[:-1].strip()
            if label in func_syms:
                if cur is not None:
                    flush_cur(lineno - 1)
                tokens = extract_symbol_tokens(label)
                cur = SymbolMetrics(
                    mangled=label,
                    short_name=format_short_name(label, tokens),
                    tokens=tokens,
                    start_line=lineno,
                    end_line=lineno,
                )
                continue
            # A non-funclet label inside another symbol? Usually data or secondary entry; ignore.

        if cur is None:
            continue

        # Skip comments, directives, and local labels.
        if s.startswith((".", "#", ";", "//")):
            continue
        if s.endswith(":"):
            continue

        # Strip inline comment and optional assembler encoding prefixes (`{vex}`, `{evex}`, etc.).
        code = re.split(r"\s(?:#|//|;)", s, maxsplit=1)[0].strip()
        if not code:
            continue
        code_norm = ENCODING_PREFIX_RE.sub("", code).strip()
        if not code_norm:
            continue

        parts = code_norm.split(None, 1)
        mnemonic = parts[0].lower()
        operands = parts[1] if len(parts) > 1 else ""

        cur.insn_count += 1

        if ZMM_REG_RE.search(operands):
            cur.zmm_insns += 1
        elif YMM_REG_RE.search(operands):
            cur.ymm_insns += 1
        elif XMM_REG_RE.search(operands):
            cur.xmm_insns += 1

        if FMA_MNEMONIC_RE.match(mnemonic) or FMA_PREFIX_RE.match(mnemonic):
            cur.fma_hits.append((lineno, code))

        if RSQRT_MNEMONIC_RE.match(mnemonic):
            cur.rsqrt_hits.append((lineno, code))

        if INLINE_ROUND_RE.match(mnemonic):
            cur.inline_round_hits.append((lineno, code))

        if INLINE_SQRT_RE.match(mnemonic):
            cur.inline_sqrt_hits.append((lineno, code))

        m_call = CALL_JMP_RE.match(code_norm)
        if m_call:
            target = m_call.group(1)
            if not target.startswith("."):
                cur.all_call_count += 1
                math_name = is_math_call(target)
                if math_name is not None:
                    cur.math_calls.append((lineno, code, math_name))
                    if math_name in FMA_CALL_NAMES:
                        cur.fma_hits.append((lineno, code))

    if cur is not None:
        flush_cur(n)

    return results


@dataclass
class KernelGroupSpec:
    name: str
    crate: str
    description: str
    require_nonzero: bool
    matcher: object  # Callable[[SymbolMetrics], bool]


def _is_own_crate_func(sym: SymbolMetrics, crate_ident: str) -> bool:
    """Exclude drop_glue/once_lock/fmt::Debug boilerplate when matching kernels."""
    toks = sym.tokens
    if crate_ident not in toks:
        return False
    if "drop_glue" in toks or "once_lock" in toks or "OnceLock" in toks:
        return False
    if "Debug" in toks and "fmt" in toks:
        return False
    return True


def _has_seq(tokens: list[str], *subseq: str) -> bool:
    """Return True if all tokens in subseq appear in order in tokens."""
    idx = 0
    for want in subseq:
        found = False
        while idx < len(tokens):
            if tokens[idx] == want:
                found = True
                idx += 1
                break
            idx += 1
        if not found:
            return False
    return True


def build_kernel_specs() -> list[KernelGroupSpec]:
    return [
        KernelGroupSpec(
            name="ops::warp::Kernel::bilinear",
            crate="terrio",
            description="Bilinear 2x2 resampling kernel (GWKBilinearResample4Sample parity)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "warp")
            and "bilinear" in s.tokens,
        ),
        KernelGroupSpec(
            name="ops::warp::Kernel::cubic",
            crate="terrio",
            description="Cubic 4x4 convolution kernel (typically inlined into `WarpContext::warp_row`, which is required non-empty)",
            require_nonzero=False,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "warp")
            and "cubic" in s.tokens,
        ),
        KernelGroupSpec(
            name="ops::warp::warp_row",
            crate="terrio",
            description="Warp row driver (`warp_row`, `warp_row_with`, `warp_rows_into`; includes inlined `Kernel::cubic` and `Kernel::general`)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "warp")
            and any(t in ("warp_row", "warp_row_with", "warp_rows_into") for t in s.tokens),
        ),
        KernelGroupSpec(
            name="ops::warp::four",
            crate="terrio",
            description="Runtime-dispatched AVX2 four-tap kernels (`four::bilinear_avx2`, `four::cubic_avx2`; `avx2` enabled, `fma` not)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "warp", "four")
            and any(t in ("bilinear_avx2", "cubic_avx2") for t in s.tokens),
        ),
        KernelGroupSpec(
            name="ops::warp::Sink::value",
            crate="terrio",
            description="Warp output sink (`Sink::value`, primary inline site of `ops::warp_round`)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "warp", "Sink", "value"),
        ),
        KernelGroupSpec(
            name="ops::warp::all",
            crate="terrio",
            description="All `ops::warp` symbols (comprehensive FMA guard)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "warp"),
        ),
        KernelGroupSpec(
            name="ops::dem::hillshade",
            crate="terrio",
            description="DEM hillshade kernels (`same_res_row`, `HillshadeParams`, `Float32Terrain`, `MultiDirectionalParams`, `approx_inv_sqrt4`, `divide_sqrt_f32`)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "dem")
            and any(
                t
                in (
                    "same_res_row",
                    "hillshade",
                    "HillshadeParams",
                    "Float32Terrain",
                    "MultiDirectionalParams",
                    "approx_inv_sqrt4",
                    "divide_sqrt_f32",
                    "combined_row",
                    "igor_row",
                )
                for t in s.tokens
            ),
        ),
        KernelGroupSpec(
            name="ops::dem::slope",
            crate="terrio",
            description="DEM slope kernels (`slope_degrees_row`, `slope_degrees_lanes`, `slope_f32`, `slope_tangent`, `slope`, `slope_map`)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "dem")
            and any(
                t
                in (
                    "slope_degrees_row",
                    "slope_degrees_lanes",
                    "slope_f32",
                    "slope_tangent",
                    "slope",
                    "slope_map",
                )
                for t in s.tokens
            ),
        ),
        KernelGroupSpec(
            name="ops::dem::all",
            crate="terrio",
            description="All `ops::dem` symbols (comprehensive FMA & rsqrt audit)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "dem"),
        ),
        KernelGroupSpec(
            name="ops::overview_kernel::row_scalar",
            crate="terrio",
            description="Overview scalar resampling path (`row_scalar`, `scalar_*`)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "overview_kernel")
            and any(
                t == "row_scalar" or t.startswith("scalar_") for t in s.tokens
            ),
        ),
        KernelGroupSpec(
            name="ops::overview_kernel::avx2_avg2x2",
            crate="terrio",
            description="Overview explicit AVX2 2x2 average kernels (`avx2_avg2x2_*`)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "overview_kernel")
            and any(t.startswith("avx2_avg2x2") for t in s.tokens),
        ),
        KernelGroupSpec(
            name="ops::overview_kernel::avx512f_avg2x2",
            crate="terrio",
            description="Overview explicit AVX-512F 2x2 average kernels (`avx512f_avg2x2_*`)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "overview_kernel")
            and any(t.startswith("avx512f_avg2x2") for t in s.tokens),
        ),
        KernelGroupSpec(
            name="ops::mod::convert_value_and_warp_round",
            crate="terrio",
            description="`ops::convert_value` & `ops::warp_round` (may inline into callers; callers audited below)",
            require_nonzero=False,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and "ops" in s.tokens
            and any(t in ("convert_value", "warp_round") for t in s.tokens),
        ),
        KernelGroupSpec(
            name="ops::translate::all",
            crate="terrio",
            description="All `ops::translate` symbols (primary caller of `convert_value`)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio")
            and _has_seq(s.tokens, "ops", "translate"),
        ),
        KernelGroupSpec(
            name="terrio_crs::Transformer::transform",
            crate="terrio-crs",
            description="CRS hot transform entrypoints (`transform`, `transform_2d`, `transform_slice*`)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio_crs")
            and "Transformer" in s.tokens
            and any(
                t
                in (
                    "transform",
                    "transform_2d",
                    "transform_at",
                    "transform_slice",
                    "transform_slice_or_nan",
                )
                for t in s.tokens
            ),
        ),
        KernelGroupSpec(
            name="terrio_crs::projections::Tmerc",
            crate="terrio-crs",
            description="Transverse Mercator (`Tmerc`, `Tmerczoned`, Clenshaw series)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio_crs")
            and "projections" in s.tokens
            and any(
                t in ("Tmerc", "Tmerczoned", "clen_s", "clenshaw", "auxlat_convert")
                for t in s.tokens
            ),
        ),
        KernelGroupSpec(
            name="terrio_crs::projections::Merc",
            crate="terrio-crs",
            description="Mercator (`Merc` fwd/inv)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio_crs")
            and "projections" in s.tokens
            and "Merc" in s.tokens,
        ),
        KernelGroupSpec(
            name="terrio_crs::projections::all",
            crate="terrio-crs",
            description="All `terrio_crs::projections` symbols (comprehensive FMA guard)",
            require_nonzero=True,
            matcher=lambda s: _is_own_crate_func(s, "terrio_crs")
            and "projections" in s.tokens,
        ),
    ]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_asm_files(target_subdir: Path, crate_ident: str) -> list[Path]:
    """Return ALL emitted `.s` files for `crate_ident` (covers both single-CGU and multi-CGU)."""
    deps_dir = target_subdir / "release" / "deps"
    if not deps_dir.is_dir():
        raise FileNotFoundError(f"Expected deps directory not found: {deps_dir}")
    # Match both single-file `<crate>-<hash>.s` and per-CGU `<crate>-<hash>.<cgu>.rcgu.s`.
    candidates = sorted(
        p for p in deps_dir.glob(f"{crate_ident}-*.s") if p.is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            f"No emitted `{crate_ident}-*.s` file found in {deps_dir}"
        )
    # If multiple crate hashes exist from prior builds, keep only the newest hash prefix.
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    hash_prefix = newest.name.split(".", 1)[0]
    selected = sorted(p for p in candidates if p.name.split(".", 1)[0] == hash_prefix)
    return selected


def run_build(
    crate_key: str,
    isa_key: str,
    base_target_dir: Path,
    repo_root: Path,
    jobs: str | None,
    retry_once: bool,
) -> tuple[list[Path], float]:
    spec = CRATE_BUILDS[crate_key]
    isa = ISA_TARGETS[isa_key]
    target_subdir = base_target_dir / isa["subdir"]
    deps_dir = target_subdir / "release" / "deps"

    env = os.environ.copy()
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    env["CARGO_TARGET_DIR"] = str(target_subdir)
    if jobs:
        env["CARGO_BUILD_JOBS"] = jobs
    env.setdefault("CARGO_PROFILE_DEV_DEBUG", "0")
    env.setdefault("CARGO_PROFILE_TEST_DEBUG", "0")
    if isa["rustflags"]:
        env["RUSTFLAGS"] = isa["rustflags"]
    else:
        env.pop("RUSTFLAGS", None)

    cmd = ["cargo", *spec["cargo_args"]]

    attempts = 2 if retry_once else 1
    t0 = time.monotonic()
    last_err = ""
    for attempt in range(1, attempts + 1):
        # Clear stale .s files and cached crate artifacts so cargo rustc always emits fresh asm.
        if deps_dir.is_dir():
            for pat in (
                f"{spec['crate_ident']}-*.s",
                f"lib{spec['crate_ident']}-*.rlib",
                f"{spec['crate_ident']}-*.rlib",
            ):
                for old_f in deps_dir.glob(pat):
                    try:
                        old_f.unlink()
                    except OSError:
                        pass
            fp_dir = target_subdir / "release" / ".fingerprint"
            if fp_dir.is_dir():
                import shutil
                for old_fp in fp_dir.glob(f"{crate_key}-*"):
                    shutil.rmtree(old_fp, ignore_errors=True)
        print(
            f"[build] crate={crate_key} isa={isa_key} target_dir={target_subdir} "
            f"RUSTFLAGS={isa['rustflags']!r} (attempt {attempt}/{attempts})",
            file=sys.stderr,
            flush=True,
        )
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=env,
            text=True,
            capture_output=True,
        )
        if proc.returncode == 0:
            elapsed = time.monotonic() - t0
            asm_paths = find_asm_files(target_subdir, str(spec["crate_ident"]))
            return asm_paths, elapsed
        last_err = proc.stderr[-4000:] if proc.stderr else proc.stdout[-4000:]
        if attempt < attempts:
            print(
                f"[build] failed (rc={proc.returncode}); retrying in 15s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(15)

    raise RuntimeError(
        f"cargo rustc failed for crate={crate_key} isa={isa_key}:\n{last_err}"
    )


def summarize_group(
    spec: KernelGroupSpec, matched: list[SymbolMetrics]
) -> dict[str, object]:
    fma_sites = []
    rsqrt_sites = []
    inline_round_counts: Counter[str] = Counter()
    inline_sqrt_counts: Counter[str] = Counter()
    math_call_counts: Counter[str] = Counter()
    math_call_details = []

    total_insns = 0
    total_xmm = 0
    total_ymm = 0
    total_zmm = 0
    total_calls = 0

    for s in matched:
        total_insns += s.insn_count
        total_xmm += s.xmm_insns
        total_ymm += s.ymm_insns
        total_zmm += s.zmm_insns
        total_calls += s.all_call_count
        for ln, code in s.fma_hits:
            fma_sites.append({"symbol": s.short_name, "line": ln, "insn": code})
        for ln, code in s.rsqrt_hits:
            rsqrt_sites.append(
                {
                    "symbol": s.short_name,
                    "mangled": s.mangled,
                    "line": ln,
                    "insn": code,
                    "source_hint": (
                        "dem.rs:543-555 (approx_inv_sqrt4 / _mm_rsqrt_ps)"
                        if "ps" in code.split()[0].lower()
                        else "dem.rs:684-702 (divide_sqrt_f32 / _mm_rsqrt_ss)"
                    ),
                }
            )
        for _ln, code in s.inline_round_hits:
            inline_round_counts[code.split()[0].lower()] += 1
        for _ln, code in s.inline_sqrt_hits:
            inline_sqrt_counts[code.split()[0].lower()] += 1
        for ln, code, mname in s.math_calls:
            math_call_counts[mname] += 1
            math_call_details.append(
                {"symbol": s.short_name, "line": ln, "callee": mname, "insn": code}
            )

    fma_pass = len(fma_sites) == 0
    nonempty_pass = (not spec.require_nonzero) or (len(matched) > 0)
    status = "PASS" if (fma_pass and nonempty_pass) else "FAIL"

    return {
        "group": spec.name,
        "crate": spec.crate,
        "description": spec.description,
        "status": status,
        "fma_pass": fma_pass,
        "nonempty_pass": nonempty_pass,
        "symbol_count": len(matched),
        "symbols": [s.short_name for s in matched[:25]],
        "total_insns": total_insns,
        "xmm_insns": total_xmm,
        "ymm_insns": total_ymm,
        "zmm_insns": total_zmm,
        "total_calls": total_calls,
        "fma_count": len(fma_sites),
        "fma_sites": fma_sites[:50],
        "rsqrt_count": len(rsqrt_sites),
        "rsqrt_sites": rsqrt_sites,
        "inline_round_insns": dict(sorted(inline_round_counts.items())),
        "inline_sqrt_insns": dict(sorted(inline_sqrt_counts.items())),
        "math_calls": dict(sorted(math_call_counts.items())),
        "math_call_sample": math_call_details[:20],
    }


def analyze_crate_asm(
    crate_key: str,
    isa_key: str,
    asm_paths: list[Path],
    specs: Iterable[KernelGroupSpec],
) -> dict[str, object]:
    syms: list[SymbolMetrics] = []
    combined_hash = hashlib.sha256()
    asm_file_meta: list[dict[str, object]] = []
    total_bytes = 0
    for asm_path in asm_paths:
        syms.extend(parse_asm_functions(asm_path))
        file_sha = sha256_file(asm_path)
        file_bytes = asm_path.stat().st_size
        total_bytes += file_bytes
        combined_hash.update(f"{asm_path.name}:{file_sha}\n".encode("utf-8"))
        asm_file_meta.append(
            {"path": str(asm_path), "bytes": file_bytes, "sha256": file_sha}
        )
    whole_crate_fma = []
    whole_crate_rsqrt = []
    for s in syms:
        for ln, code in s.fma_hits:
            whole_crate_fma.append(
                {"symbol": s.short_name, "mangled": s.mangled, "line": ln, "insn": code}
            )
        for ln, code in s.rsqrt_hits:
            whole_crate_rsqrt.append(
                {"symbol": s.short_name, "mangled": s.mangled, "line": ln, "insn": code}
            )

    group_reports = []
    for spec in specs:
        if spec.crate != crate_key:
            continue
        matched = [s for s in syms if spec.matcher(s)]
        group_reports.append(summarize_group(spec, matched))

    # Special audit for out-of-line `round`/`floor`/`trunc` across ALL `terrio::ops::*` symbols
    ops_round_calls: Counter[str] = Counter()
    ops_round_callers: dict[str, list[str]] = defaultdict(list)
    ops_inline_rounds: Counter[str] = Counter()
    if crate_key == "terrio":
        for s in syms:
            if _is_own_crate_func(s, "terrio") and "ops" in s.tokens:
                for _ln, code in s.inline_round_hits:
                    ops_inline_rounds[code.split()[0].lower()] += 1
                for _ln, _code, mname in s.math_calls:
                    if mname in ("round", "roundf", "floor", "floorf", "ceil", "ceilf", "trunc", "truncf"):
                        ops_round_calls[mname] += 1
                        if len(ops_round_callers[mname]) < 15 and s.short_name not in ops_round_callers[mname]:
                            ops_round_callers[mname].append(s.short_name)

    # Hard crate-wide FMA-zero enforcement: BOTH named kernel groups AND the entire crate must have 0 FMA hits.
    crate_pass = (len(whole_crate_fma) == 0) and all(g["status"] == "PASS" for g in group_reports)
    return {
        "crate": crate_key,
        "isa": isa_key,
        "asm_file": str(asm_paths[0]),
        "asm_file_count": len(asm_paths),
        "asm_files": asm_file_meta,
        "asm_bytes": total_bytes,
        "asm_sha256": asm_file_meta[0]["sha256"] if len(asm_file_meta) == 1 else combined_hash.hexdigest(),
        "total_functions": len(syms),
        "gate_pass": crate_pass,
        "whole_crate_fma_count": len(whole_crate_fma),
        "whole_crate_fma_sample": whole_crate_fma[:25],
        "whole_crate_rsqrt_count": len(whole_crate_rsqrt),
        "whole_crate_rsqrt_sites": whole_crate_rsqrt[:50],
        "ops_round_calls": dict(sorted(ops_round_calls.items())),
        "ops_round_callers": dict(sorted(ops_round_callers.items())),
        "ops_inline_round_insns": dict(sorted(ops_inline_rounds.items())),
        "groups": group_reports,
    }


def print_summary(report: dict[str, object]) -> None:
    print("\n=== Terrio Deterministic Assembly Gate Summary ===")
    print(f"Overall verdict: {'PASS' if report['overall_pass'] else 'FAIL'}")
    for isa_key, isa_data in report["targets"].items():
        print(f"\n--- ISA: {isa_key} ({ISA_TARGETS[isa_key]['label']}) ---")
        for crate_key, cdata in isa_data["crates"].items():
            print(
                f"  Crate: {crate_key} | funcs={cdata['total_functions']} "
                f"| bytes={cdata['asm_bytes']} | sha256={cdata['asm_sha256'][:16]}... "
                f"| whole_crate_fma={cdata['whole_crate_fma_count']} "
                f"| gate={'PASS' if cdata['gate_pass'] else 'FAIL'}"
            )
            for g in cdata["groups"]:
                math_str = ", ".join(f"{k}:{v}" for k, v in g["math_calls"].items()) or "-"
                rnd_str = ", ".join(f"{k}:{v}" for k, v in g["inline_round_insns"].items()) or "-"
                print(
                    f"    [{g['status']}] {g['group']:<40} syms={g['symbol_count']:>3} "
                    f"insns={g['total_insns']:>6} xmm={g['xmm_insns']:>5} "
                    f"ymm={g['ymm_insns']:>5} zmm={g['zmm_insns']:>4} "
                    f"fma={g['fma_count']:>2} rsqrt={g['rsqrt_count']:>2} "
                    f"inline_rnd=[{rnd_str}] math_calls=[{math_str}]"
                )
            if crate_key == "terrio":
                print(
                    f"    [ops::* rounding audit] out-of-line={cdata['ops_round_calls']} "
                    f"| inline={cdata['ops_inline_round_insns']}"
                )
            for g in cdata["groups"]:
                if g["group"] == "ops::dem::all" and g["rsqrt_sites"]:
                    print(f"    [VENDOR HAZARD] ops::dem rsqrt sites ({len(g['rsqrt_sites'])}):")
                    for site in g["rsqrt_sites"]:
                        print(
                            f"      L{site['line']} {site['symbol']}: `{site['insn']}` -> {site['source_hint']}"
                        )


def _capture_stdout(cmd: list[str], cwd: Path) -> str:
    try:
        out = subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic x86-64 assembly gate for Terrio parity-critical kernels."
    )
    parser.add_argument(
        "--targets",
        default="sse2,x86-64-v3,x86-64-v4",
        help="Comma-separated ISA targets from {sse2,x86-64-v3,x86-64-v4}.",
    )
    parser.add_argument(
        "--crates",
        default="terrio,terrio-crs",
        help="Comma-separated crates from {terrio,terrio-crs}.",
    )
    parser.add_argument(
        "--target-dir",
        default=os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "target" / "asm-gate")),
        help="Base CARGO_TARGET_DIR (each ISA uses a dedicated subdirectory).",
    )
    parser.add_argument(
        "--jobs",
        default=os.environ.get("CARGO_BUILD_JOBS"),
        help="Optional CARGO_BUILD_JOBS value.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Analyze already-emitted `.s` files under --target-dir without running cargo.",
    )
    parser.add_argument(
        "--retry-once",
        action="store_true",
        help="Wait 15s and retry cargo once if a transient compile error occurs.",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        help="Optional path to write full machine-readable JSON report.",
    )
    args = parser.parse_args(argv)

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    crates = [c.strip() for c in args.crates.split(",") if c.strip()]
    for t in targets:
        if t not in ISA_TARGETS:
            parser.error(f"Unknown target {t!r}; choose from {sorted(ISA_TARGETS)}")
    for c in crates:
        if c not in CRATE_BUILDS:
            parser.error(f"Unknown crate {c!r}; choose from {sorted(CRATE_BUILDS)}")

    base_target_dir = Path(args.target_dir)
    specs = build_kernel_specs()

    report: dict[str, object] = {
        "schema_version": 2,
        "repo_root": str(REPO_ROOT),
        "git_head": _capture_stdout(["git", "rev-parse", "HEAD"], REPO_ROOT),
        "rustc_version": _capture_stdout(["rustc", "-vV"], REPO_ROOT),
        "targets": {},
        "overall_pass": True,
    }

    for isa_key in targets:
        isa_entry: dict[str, object] = {
            "label": ISA_TARGETS[isa_key]["label"],
            "rustflags": ISA_TARGETS[isa_key]["rustflags"],
            "crates": {},
        }
        for crate_key in crates:
            if args.skip_build:
                asm_paths = find_asm_files(
                    base_target_dir / ISA_TARGETS[isa_key]["subdir"],
                    str(CRATE_BUILDS[crate_key]["crate_ident"]),
                )
                build_sec = 0.0
            else:
                asm_paths, build_sec = run_build(
                    crate_key=crate_key,
                    isa_key=isa_key,
                    base_target_dir=base_target_dir,
                    repo_root=REPO_ROOT,
                    jobs=args.jobs,
                    retry_once=args.retry_once,
                )
            cdata = analyze_crate_asm(crate_key, isa_key, asm_paths, specs)
            cdata["build_seconds"] = round(build_sec, 2)
            isa_entry["crates"][crate_key] = cdata
            if not cdata["gate_pass"]:
                report["overall_pass"] = False
        report["targets"][isa_key] = isa_entry

    print_summary(report)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {out_path}", file=sys.stderr)

    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
