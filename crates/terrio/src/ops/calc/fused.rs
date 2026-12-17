// SPDX-FileCopyrightText: Copyright (c) 2026 Qiusheng Wu and Terrio contributors
// SPDX-License-Identifier: MIT

//! Fused typed evaluator for [`super::calc`] expressions.
//!
//! Compiles an [`Expr`] plus input data types, nodata metadata, and output [`DataType`] into a
//! single-pass program that reads directly from borrowed input [`RasterData`] slices and writes
//! directly into the output [`RasterData`] slice:
//!
//! - zero per-node `Vec<f64>` / `Vec<i128>` / `Vec<bool>` heap allocations;
//! - zero intermediate `Vec<f64>` output staging;
//! - direct tight loops for dominant `f32` binary/unary patterns;
//! - L1-resident tile-vectorized (`TILE = 256`) typed SSA bytecode with common-subexpression
//!   elimination for arbitrary expressions (`f32`, `f64`, `i64`/`i128`, `bool`);
//! - exact 0-ULP parity with [`Evaluator`] (including NEP-50 weak scalars, intermediate precision,
//!   integer wrapping, Python `//`/`%`, `NaN`/`-0.0` propagation, `gdal_calc.py` nodata blending,
//!   and GDAL `to_output` rounding/clamping).
//!
//! Any unsupported or exotic expression (for example `DType::F16` intermediates, dynamic signed
//! integer negative exponents, or static compile-time errors) returns `None` from
//! [`CompiledPlan::compile`] so the caller falls back cleanly to [`Evaluator`].

use super::eval::{
    self, Arr, DType, Data, Evaluator, Fbin, Val, constant, fbin_t, float_to_int, function_type, int_pow, promote, result_type,
    round_float, type_name, wrap,
};
use super::expr::{BinOp, CmpOp, Expr, UnaryOp};
use wbraster::DataType;
use wbraster::raster::RasterData;

/// L1-resident tile length in pixels (`256 * 4 B = 1 KiB` per `f32` register).
const TILE: usize = 256;

/// Maximum number of SSA registers allowed in a single bank before falling back to [`Evaluator`].
const MAX_REGS_PER_BANK: usize = 128;

/// Borrowed slice of one band (or strip band) of an input raster.
#[derive(Clone, Copy)]
pub(super) enum InputSlice<'a> {
    U8(&'a [u8]),
    I8(&'a [i8]),
    U16(&'a [u16]),
    I16(&'a [i16]),
    U32(&'a [u32]),
    I32(&'a [i32]),
    U64(&'a [u64]),
    I64(&'a [i64]),
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> InputSlice<'a> {
    pub(super) fn from_raster_data(data: &'a RasterData, offset: usize, len: usize) -> Self {
        let end = offset + len;
        match data {
            RasterData::U8(v) => Self::U8(&v[offset..end]),
            RasterData::I8(v) => Self::I8(&v[offset..end]),
            RasterData::U16(v) => Self::U16(&v[offset..end]),
            RasterData::I16(v) => Self::I16(&v[offset..end]),
            RasterData::U32(v) => Self::U32(&v[offset..end]),
            RasterData::I32(v) => Self::I32(&v[offset..end]),
            RasterData::U64(v) => Self::U64(&v[offset..end]),
            RasterData::I64(v) => Self::I64(&v[offset..end]),
            RasterData::F32(v) => Self::F32(&v[offset..end]),
            RasterData::F64(v) => Self::F64(&v[offset..end]),
        }
    }

    #[inline]
    fn subslice(self, start: usize, end: usize) -> Self {
        match self {
            Self::U8(v) => Self::U8(&v[start..end]),
            Self::I8(v) => Self::I8(&v[start..end]),
            Self::U16(v) => Self::U16(&v[start..end]),
            Self::I16(v) => Self::I16(&v[start..end]),
            Self::U32(v) => Self::U32(&v[start..end]),
            Self::I32(v) => Self::I32(&v[start..end]),
            Self::U64(v) => Self::U64(&v[start..end]),
            Self::I64(v) => Self::I64(&v[start..end]),
            Self::F32(v) => Self::F32(&v[start..end]),
            Self::F64(v) => Self::F64(&v[start..end]),
        }
    }
}

/// Mutable view into one band (or chunk) of the output raster.
enum OutSlice<'a> {
    U8(&'a mut [u8]),
    I8(&'a mut [i8]),
    U16(&'a mut [u16]),
    I16(&'a mut [i16]),
    U32(&'a mut [u32]),
    I32(&'a mut [i32]),
    U64(&'a mut [u64]),
    I64(&'a mut [i64]),
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

impl OutSlice<'_> {
    #[inline]
    fn reborrow_sub(&mut self, start: usize, end: usize) -> OutSlice<'_> {
        match self {
            OutSlice::U8(v) => OutSlice::U8(&mut v[start..end]),
            OutSlice::I8(v) => OutSlice::I8(&mut v[start..end]),
            OutSlice::U16(v) => OutSlice::U16(&mut v[start..end]),
            OutSlice::I16(v) => OutSlice::I16(&mut v[start..end]),
            OutSlice::U32(v) => OutSlice::U32(&mut v[start..end]),
            OutSlice::I32(v) => OutSlice::I32(&mut v[start..end]),
            OutSlice::U64(v) => OutSlice::U64(&mut v[start..end]),
            OutSlice::I64(v) => OutSlice::I64(&mut v[start..end]),
            OutSlice::F32(v) => OutSlice::F32(&mut v[start..end]),
            OutSlice::F64(v) => OutSlice::F64(&mut v[start..end]),
        }
    }
}

/// Register bank storing a typed SSA value in [`TileScratch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bank {
    Bool,
    I64,
    I128,
    F32,
    F64,
}

impl Bank {
    fn of(dt: DType) -> Option<Self> {
        Some(match dt {
            DType::Bool => Self::Bool,
            DType::U8 | DType::I8 | DType::U16 | DType::I16 | DType::U32 | DType::I32 | DType::I64 => Self::I64,
            DType::U64 => Self::I128,
            DType::F32 => Self::F32,
            DType::F64 => Self::F64,
            DType::F16 => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RegRef {
    bank: Bank,
    reg: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FastBinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntBinOp {
    Add,
    Sub,
    Mul,
    FloorDiv,
    Mod,
    Fmod,
    Pow,
    And,
    Or,
    Xor,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoolBinOp {
    And,
    Or,
    Xor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnaryMathOp {
    Sqrt,
    Exp,
    Exp2,
    Expm1,
    Log,
    Log10,
    Log2,
    Log1p,
    Sin,
    Cos,
    Tan,
    Arcsin,
    Arccos,
    Arctan,
    Sinh,
    Cosh,
    Tanh,
    Arcsinh,
    Arccosh,
    Arctanh,
    Cbrt,
    Degrees,
    Radians,
    Rint,
    Fabs,
    Reciprocal,
    Floor,
    Ceil,
    Trunc,
    Sign,
}

impl UnaryMathOp {
    fn from_canonical(name: &str) -> Option<Self> {
        Some(match name {
            "sqrt" => Self::Sqrt,
            "exp" => Self::Exp,
            "exp2" => Self::Exp2,
            "expm1" => Self::Expm1,
            "log" => Self::Log,
            "log10" => Self::Log10,
            "log2" => Self::Log2,
            "log1p" => Self::Log1p,
            "sin" => Self::Sin,
            "cos" => Self::Cos,
            "tan" => Self::Tan,
            "arcsin" => Self::Arcsin,
            "arccos" => Self::Arccos,
            "arctan" => Self::Arctan,
            "sinh" => Self::Sinh,
            "cosh" => Self::Cosh,
            "tanh" => Self::Tanh,
            "arcsinh" => Self::Arcsinh,
            "arccosh" => Self::Arccosh,
            "arctanh" => Self::Arctanh,
            "cbrt" => Self::Cbrt,
            "degrees" => Self::Degrees,
            "radians" => Self::Radians,
            "rint" => Self::Rint,
            "fabs" => Self::Fabs,
            "reciprocal" => Self::Reciprocal,
            "floor" => Self::Floor,
            "ceil" => Self::Ceil,
            "trunc" | "fix" => Self::Trunc,
            "sign" => Self::Sign,
            _ => return None,
        })
    }

    #[inline]
    fn apply_f32(self, x: f32) -> f32 {
        match self {
            Self::Sqrt => x.sqrt(),
            Self::Exp => x.exp(),
            Self::Exp2 => x.exp2(),
            Self::Expm1 => x.exp_m1(),
            Self::Log => x.ln(),
            Self::Log10 => x.log10(),
            Self::Log2 => x.log2(),
            Self::Log1p => x.ln_1p(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Tan => x.tan(),
            Self::Arcsin => x.asin(),
            Self::Arccos => x.acos(),
            Self::Arctan => x.atan(),
            Self::Sinh => x.sinh(),
            Self::Cosh => x.cosh(),
            Self::Tanh => x.tanh(),
            Self::Arcsinh => x.asinh(),
            Self::Arccosh => x.acosh(),
            Self::Arctanh => x.atanh(),
            Self::Cbrt => x.cbrt(),
            Self::Degrees => x * (180.0 / std::f32::consts::PI),
            Self::Radians => x * (std::f32::consts::PI / 180.0),
            Self::Rint => x.round_ties_even(),
            Self::Fabs => x.abs(),
            Self::Reciprocal => 1.0 / x,
            Self::Floor => x.floor(),
            Self::Ceil => x.ceil(),
            Self::Trunc => x.trunc(),
            Self::Sign => {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else if x == 0.0 {
                    0.0
                } else {
                    x
                }
            }
        }
    }

    #[inline]
    fn apply_f64(self, x: f64) -> f64 {
        match self {
            Self::Sqrt => x.sqrt(),
            Self::Exp => x.exp(),
            Self::Exp2 => x.exp2(),
            Self::Expm1 => x.exp_m1(),
            Self::Log => x.ln(),
            Self::Log10 => x.log10(),
            Self::Log2 => x.log2(),
            Self::Log1p => x.ln_1p(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Tan => x.tan(),
            Self::Arcsin => x.asin(),
            Self::Arccos => x.acos(),
            Self::Arctan => x.atan(),
            Self::Sinh => x.sinh(),
            Self::Cosh => x.cosh(),
            Self::Tanh => x.tanh(),
            Self::Arcsinh => x.asinh(),
            Self::Arccosh => x.acosh(),
            Self::Arctanh => x.atanh(),
            Self::Cbrt => x.cbrt(),
            Self::Degrees => x * (180.0 / std::f64::consts::PI),
            Self::Radians => x * (std::f64::consts::PI / 180.0),
            Self::Rint => x.round_ties_even(),
            Self::Fabs => x.abs(),
            Self::Reciprocal => 1.0 / x,
            Self::Floor => x.floor(),
            Self::Ceil => x.ceil(),
            Self::Trunc => x.trunc(),
            Self::Sign => {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else if x == 0.0 {
                    0.0
                } else {
                    x
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatPred {
    IsNan,
    IsInf,
    IsFinite,
    Signbit,
}

#[derive(Debug, Clone, Copy)]
enum F32Src {
    Reg(usize),
    Const(f32),
}

impl PartialEq for F32Src {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Reg(a), Self::Reg(b)) => a == b,
            (Self::Const(a), Self::Const(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }
}
impl Eq for F32Src {}

#[derive(Debug, Clone, Copy)]
enum F64Src {
    Reg(usize),
    Const(f64),
}

impl PartialEq for F64Src {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Reg(a), Self::Reg(b)) => a == b,
            (Self::Const(a), Self::Const(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }
}
impl Eq for F64Src {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum I64Src {
    Reg(usize),
    Const(i64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum I128Src {
    Reg(usize),
    Const(i128),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoolSrc {
    Reg(usize),
    Const(bool),
}

/// Wrapper for bitwise-exact `f32` equality in CSE keys (`-0.0 != +0.0`).
#[derive(Debug, Clone, Copy)]
struct F32Bits(f32);

impl PartialEq for F32Bits {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for F32Bits {}

/// Wrapper for bitwise-exact `f64` equality in CSE keys (`-0.0 != +0.0`).
#[derive(Debug, Clone, Copy)]
struct F64Bits(f64);

impl PartialEq for F64Bits {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for F64Bits {}

/// One SSA instruction operating over a tile of `m <= TILE` pixels.
///
/// Every instruction writes to a monotonically allocated `dst` register strictly greater than any
/// source register in the same bank, so `split_at_mut(dst)` proves disjointness without `unsafe`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Op {
    // Loads
    LoadF32 { dst: usize, input: usize },
    LoadF64 { dst: usize, input: usize },
    LoadI64 { dst: usize, input: usize },
    LoadI128 { dst: usize, input: usize },

    // Casts
    CastToBool { dst: usize, src: RegRef },
    CastToF32 { dst: usize, src: RegRef },
    CastToF64 { dst: usize, src: RegRef },
    CastToI64 { dst: usize, src: RegRef, target_dt: DType },
    CastToI128 { dst: usize, src: RegRef },

    // f32 ops
    AddF32 { dst: usize, a: usize, b: usize },
    AddF32C { dst: usize, a: usize, c: F32Bits },
    SubF32 { dst: usize, a: usize, b: usize },
    SubF32C { dst: usize, a: usize, c: F32Bits },
    CSubF32 { dst: usize, c: F32Bits, b: usize },
    MulF32 { dst: usize, a: usize, b: usize },
    MulF32C { dst: usize, a: usize, c: F32Bits },
    DivF32 { dst: usize, a: usize, b: usize },
    DivF32C { dst: usize, a: usize, c: F32Bits },
    CDivF32 { dst: usize, c: F32Bits, b: usize },
    FbinF32 { dst: usize, op: Fbin, a: usize, b: usize },
    FbinF32C { dst: usize, op: Fbin, a: usize, c: F32Bits },
    CFbinF32 { dst: usize, op: Fbin, c: F32Bits, b: usize },
    PowHalfF32 { dst: usize, a: usize },
    NegF32 { dst: usize, a: usize },
    AbsF32 { dst: usize, a: usize },
    UnaryMathF32 { dst: usize, op: UnaryMathOp, a: usize },
    RoundF32 { dst: usize, a: usize, decimals: i32 },

    // f64 ops
    AddF64 { dst: usize, a: usize, b: usize },
    AddF64C { dst: usize, a: usize, c: F64Bits },
    SubF64 { dst: usize, a: usize, b: usize },
    SubF64C { dst: usize, a: usize, c: F64Bits },
    CSubF64 { dst: usize, c: F64Bits, b: usize },
    MulF64 { dst: usize, a: usize, b: usize },
    MulF64C { dst: usize, a: usize, c: F64Bits },
    DivF64 { dst: usize, a: usize, b: usize },
    DivF64C { dst: usize, a: usize, c: F64Bits },
    CDivF64 { dst: usize, c: F64Bits, b: usize },
    FbinF64 { dst: usize, op: Fbin, a: usize, b: usize },
    FbinF64C { dst: usize, op: Fbin, a: usize, c: F64Bits },
    CFbinF64 { dst: usize, op: Fbin, c: F64Bits, b: usize },
    PowHalfF64 { dst: usize, a: usize },
    NegF64 { dst: usize, a: usize },
    AbsF64 { dst: usize, a: usize },
    UnaryMathF64 { dst: usize, op: UnaryMathOp, a: usize },
    RoundF64 { dst: usize, a: usize, decimals: i32 },

    // i64 ops (U8, I8, U16, I16, U32, I32, I64)
    IbinI64 { dst: usize, op: IntBinOp, a: usize, b: usize, dt: DType },
    IbinI64C { dst: usize, op: IntBinOp, a: usize, c: i64, dt: DType },
    CIbinI64 { dst: usize, op: IntBinOp, c: i64, b: usize, dt: DType },
    NegI64 { dst: usize, a: usize, dt: DType },
    InvertI64 { dst: usize, a: usize, dt: DType },
    AbsI64 { dst: usize, a: usize, dt: DType },
    SignI64 { dst: usize, a: usize },

    // i128 ops (U64)
    IbinI128 { dst: usize, op: IntBinOp, a: usize, b: usize },
    IbinI128C { dst: usize, op: IntBinOp, a: usize, c: i128 },
    CIbinI128 { dst: usize, op: IntBinOp, c: i128, b: usize },
    NegI128 { dst: usize, a: usize },
    InvertI128 { dst: usize, a: usize },
    AbsI128 { dst: usize, a: usize },
    SignI128 { dst: usize, a: usize },

    // Bool ops
    BoolBin { dst: usize, op: BoolBinOp, a: usize, b: usize },
    NotBool { dst: usize, a: usize },

    // Comparisons -> Bool
    CmpF32 { dst: usize, op: CmpOp, a: usize, b: usize },
    CmpF32C { dst: usize, op: CmpOp, a: usize, c: F32Bits },
    CmpF64 { dst: usize, op: CmpOp, a: usize, b: usize },
    CmpF64C { dst: usize, op: CmpOp, a: usize, c: F64Bits },
    CmpI64 { dst: usize, op: CmpOp, a: usize, b: usize },
    CmpI64C { dst: usize, op: CmpOp, a: usize, c: i128 },
    CmpI128 { dst: usize, op: CmpOp, a: usize, b: usize },
    CmpI128C { dst: usize, op: CmpOp, a: usize, c: i128 },
    CmpBool { dst: usize, op: CmpOp, a: usize, b: usize },
    CmpBoolC { dst: usize, op: CmpOp, a: usize, c: bool },
    FloatPredF32 { dst: usize, pred: FloatPred, a: usize },
    FloatPredF64 { dst: usize, pred: FloatPred, a: usize },
    SignbitI64 { dst: usize, a: usize },
    SplatBool { dst: usize, val: bool },

    // Selections (`where`)
    WhereF32 { dst: usize, cond: usize, t: F32Src, f: F32Src },
    WhereF64 { dst: usize, cond: usize, t: F64Src, f: F64Src },
    WhereI64 { dst: usize, cond: usize, t: I64Src, f: I64Src },
    WhereI128 { dst: usize, cond: usize, t: I128Src, f: I128Src },
    WhereBool { dst: usize, cond: usize, t: BoolSrc, f: BoolSrc },
}

/// How an input raster's pixels are tested against its nodata value, matching
/// `eval::binary_compare_eq(&Val::Arr(arr), &Val::Float(nd))`.
#[derive(Debug, Clone, Copy)]
struct MaskCheck {
    input: usize,
    kind: MaskKind,
}

#[derive(Debug, Clone, Copy)]
enum MaskKind {
    Never,
    F32(f32),
    F64(f64),
    IntEq(i64),
    IntAsF64(f64),
}

impl MaskCheck {
    fn compile(input: usize, dt: DType, nd: f64) -> Self {
        let kind = if nd.is_nan() {
            MaskKind::Never
        } else {
            match dt {
                DType::F32 => MaskKind::F32(nd as f32),
                DType::F64 => MaskKind::F64(nd),
                DType::U8 | DType::I8 | DType::U16 | DType::I16 | DType::U32 | DType::I32 => {
                    let (lo, hi) = dt.range();
                    if nd.is_infinite() || nd.fract() != 0.0 || nd < lo as f64 || nd > hi as f64 {
                        MaskKind::Never
                    } else {
                        MaskKind::IntEq(nd as i64)
                    }
                }
                DType::U64 | DType::I64 => MaskKind::IntAsF64(nd),
                DType::Bool | DType::F16 => MaskKind::Never,
            }
        };
        Self { input, kind }
    }
}

/// How `gdal_calc.py`'s nodata blend (`keep * result + out_nd * masked`) combines with the
/// expression result.
#[derive(Debug, Clone, Copy)]
enum Blend {
    /// No nodata blending (`mask` is `None` or `out_nodata` is `None`).
    None,
    /// Integer `I64` blend (`keep * res_i64 + nd_i64 * masked`), exact `if masked { nd } else { res }`.
    I64 { nd_i64: i64 },
    /// `dt_kept == I64`, `dt_filled == F64` (`Val::Float(nd_f64)`).
    F64FromI64 { nd_f64: f64 },
    /// `dt_kept == F64`, `dt_filled` is either `I64` (`nd_int = Some(ni)`) or `F64` (`nd_int = None`).
    F64FromFloat { nd_f64: f64, nd_int: Option<i64> },
}

/// Output nodata encoding for [`DirectPlan`] `f32` fast paths.
#[derive(Debug, Clone, Copy)]
struct DirectBlend {
    nd_f64: f64,
    nd_int: Option<i64>,
}

/// Specialized zero-tile-copy kernels for the most common single-pass `f32` and constant plans.
#[derive(Debug, Clone)]
enum DirectPlan {
    /// Constant output across all pixels (no nodata mask).
    ConstFill { val_f64: f64 },
    /// Constant expression with a nodata mask (two precomputed output values).
    ConstMasked { unmasked_f64: f64, masked_f64: f64, checks: Vec<MaskCheck> },
    /// `A op B` (`F32`, `F32` -> `F32`), optionally with nodata mask on `A` and/or `B`.
    BinF32 { op: FastBinOp, a_input: usize, b_input: usize, mask_a: Option<f32>, mask_b: Option<f32>, blend: Option<DirectBlend> },
    /// `A op c` or `c op A` (`F32` -> `F32`), optionally with nodata mask on `A`.
    BinF32Const { op: FastBinOp, a_input: usize, c: f32, swap: bool, mask_a: Option<f32>, blend: Option<DirectBlend> },
}

/// Compiled single-pass plan for one output band of `calc` / `calc_to_path`.
#[derive(Debug, Clone)]
pub(super) struct CompiledPlan {
    out_type: DataType,
    body: PlanBody,
}

#[derive(Debug, Clone)]
enum PlanBody {
    Direct(DirectPlan),
    Tile(TileProgram),
}

#[derive(Debug, Clone)]
struct TileProgram {
    ops: Vec<Op>,
    num_f32: usize,
    num_f64: usize,
    num_i64: usize,
    num_i128: usize,
    num_bool: usize,
    result_reg: RegRef,
    result_dt: DType,
    mask_checks: Vec<MaskCheck>,
    blend: Blend,
}

struct TileScratch {
    f32_regs: Vec<[f32; TILE]>,
    f64_regs: Vec<[f64; TILE]>,
    i64_regs: Vec<[i64; TILE]>,
    i128_regs: Vec<[i128; TILE]>,
    b_regs: Vec<[bool; TILE]>,
    mask_buf: [bool; TILE],
    blend_f64: [f64; TILE],
    blend_i64: [i64; TILE],
}

impl TileScratch {
    fn for_program(prog: &TileProgram) -> Self {
        Self {
            f32_regs: vec![[0.0; TILE]; prog.num_f32],
            f64_regs: vec![[0.0; TILE]; prog.num_f64],
            i64_regs: vec![[0; TILE]; prog.num_i64],
            i128_regs: vec![[0; TILE]; prog.num_i128],
            b_regs: vec![[false; TILE]; prog.num_bool],
            mask_buf: [false; TILE],
            blend_f64: [0.0; TILE],
            blend_i64: [0; TILE],
        }
    }
}

/// Abstract compile-time value during AST lowering.
#[derive(Debug, Clone)]
enum CompileVal {
    Const(Val),
    Reg { dt: DType, bank: Bank, reg: usize },
}

impl CompileVal {
    fn as_type_val(&self) -> Val {
        match self {
            Self::Const(v) => v.clone(),
            Self::Reg { dt, .. } => Val::Arr(Arr { dt: *dt, data: Data::B(Vec::new()) }),
        }
    }

    fn is_weak(&self) -> bool {
        matches!(self, Self::Const(v) if v.is_weak())
    }
}

fn uses_any_input(e: &Expr, input_names: &[&str]) -> bool {
    match e {
        Expr::Name(n) => input_names.contains(&n.as_str()),
        Expr::Unary(_, x) | Expr::Not(x) => uses_any_input(x, input_names),
        Expr::Binary(_, a, b) => uses_any_input(a, input_names) || uses_any_input(b, input_names),
        Expr::Compare(a, rest) => uses_any_input(a, input_names) || rest.iter().any(|(_, r)| uses_any_input(r, input_names)),
        Expr::And(v) | Expr::Or(v) => v.iter().any(|x| uses_any_input(x, input_names)),
        Expr::Call(name, args, kwargs) => {
            if name == "astype" {
                args.first().is_some_and(|a| uses_any_input(a, input_names))
            } else {
                args.iter().any(|a| uses_any_input(a, input_names)) || kwargs.iter().any(|(_, v)| uses_any_input(v, input_names))
            }
        }
        Expr::Int(_) | Expr::Float(_) | Expr::Bool(_) => false,
    }
}

struct Compiler<'a> {
    input_names: &'a [&'a str],
    input_dtypes: &'a [DType],
    ops: Vec<Op>,
    op_reg_dt: Vec<DType>,
    num_f32: usize,
    num_f64: usize,
    num_i64: usize,
    num_i128: usize,
    num_bool: usize,
}

impl<'a> Compiler<'a> {
    fn new(input_names: &'a [&'a str], input_dtypes: &'a [DType]) -> Self {
        Self {
            input_names,
            input_dtypes,
            ops: Vec::new(),
            op_reg_dt: Vec::new(),
            num_f32: 0,
            num_f64: 0,
            num_i64: 0,
            num_i128: 0,
            num_bool: 0,
        }
    }

    fn alloc(&mut self, bank: Bank) -> Option<usize> {
        let slot = match bank {
            Bank::Bool => &mut self.num_bool,
            Bank::I64 => &mut self.num_i64,
            Bank::I128 => &mut self.num_i128,
            Bank::F32 => &mut self.num_f32,
            Bank::F64 => &mut self.num_f64,
        };
        if *slot >= MAX_REGS_PER_BANK {
            return None;
        }
        let id = *slot;
        *slot += 1;
        Some(id)
    }

    /// Emits `op` (built with its destination register), or reuses an existing identical op via
    /// value-numbering CSE.
    fn emit(&mut self, dt: DType, build: impl Fn(usize) -> Op) -> Option<CompileVal> {
        let bank = Bank::of(dt)?;
        let probe = build(0);
        for (existing, &existing_dt) in self.ops.iter().zip(&self.op_reg_dt) {
            if existing_dt == dt && same_op_ignoring_dst(existing, &probe) {
                return Some(CompileVal::Reg { dt, bank, reg: op_dst(existing) });
            }
        }
        let dst = self.alloc(bank)?;
        let op = build(dst);
        self.ops.push(op);
        self.op_reg_dt.push(dt);
        Some(CompileVal::Reg { dt, bank, reg: dst })
    }

    fn eval_const(&self, e: &Expr) -> Option<Val> {
        let lookup = |_: &str| None;
        Evaluator { lookup: &lookup }.eval(e).ok()
    }

    fn cast_val(&mut self, v: &CompileVal, dt: DType, strict: bool) -> Option<CompileVal> {
        let target_bank = Bank::of(dt)?;
        match v {
            CompileVal::Const(val) => {
                let arr = val.to(dt, strict).ok()?;
                Some(CompileVal::Const(Val::Arr(arr)))
            }
            CompileVal::Reg { dt: src_dt, bank: src_bank, reg } => {
                if *src_dt == dt {
                    return Some(CompileVal::Reg { dt, bank: *src_bank, reg: *reg });
                }
                let src = RegRef { bank: *src_bank, reg: *reg };
                match target_bank {
                    Bank::Bool => self.emit(DType::Bool, |dst| Op::CastToBool { dst, src }),
                    Bank::F32 => self.emit(DType::F32, |dst| Op::CastToF32 { dst, src }),
                    Bank::F64 => self.emit(DType::F64, |dst| Op::CastToF64 { dst, src }),
                    Bank::I64 => self.emit(dt, |dst| Op::CastToI64 { dst, src, target_dt: dt }),
                    Bank::I128 => self.emit(DType::U64, |dst| Op::CastToI128 { dst, src }),
                }
            }
        }
    }

    fn truth(&mut self, v: &CompileVal) -> Option<CompileVal> {
        match v {
            CompileVal::Const(val) => {
                let arr = val.strong().ok()?.cast(DType::Bool);
                Some(CompileVal::Const(Val::Arr(arr)))
            }
            CompileVal::Reg { dt: DType::Bool, bank, reg } => Some(CompileVal::Reg { dt: DType::Bool, bank: *bank, reg: *reg }),
            CompileVal::Reg { bank, reg, .. } => {
                let src = RegRef { bank: *bank, reg: *reg };
                self.emit(DType::Bool, |dst| Op::CastToBool { dst, src })
            }
        }
    }

    fn const_f32(v: &CompileVal) -> Option<f32> {
        match v {
            CompileVal::Const(Val::Arr(Arr { dt: DType::F32, data: Data::F(d) })) if d.len() == 1 => Some(d[0] as f32),
            _ => None,
        }
    }

    fn const_f64(v: &CompileVal) -> Option<f64> {
        match v {
            CompileVal::Const(Val::Arr(Arr { dt: DType::F64, data: Data::F(d) })) if d.len() == 1 => Some(d[0]),
            _ => None,
        }
    }

    fn const_i64(v: &CompileVal) -> Option<i64> {
        match v {
            CompileVal::Const(Val::Arr(Arr { data: Data::I(d), .. })) if d.len() == 1 => i64::try_from(d[0]).ok(),
            _ => None,
        }
    }

    fn const_i128(v: &CompileVal) -> Option<i128> {
        match v {
            CompileVal::Const(Val::Arr(Arr { data: Data::I(d), .. })) if d.len() == 1 => Some(d[0]),
            _ => None,
        }
    }

    fn const_bool(v: &CompileVal) -> Option<bool> {
        match v {
            CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(d) })) if d.len() == 1 => Some(d[0]),
            _ => None,
        }
    }

    fn compile_expr(&mut self, e: &Expr) -> Option<CompileVal> {
        if !uses_any_input(e, self.input_names) {
            return self.eval_const(e).map(CompileVal::Const);
        }
        match e {
            Expr::Int(i) => Some(CompileVal::Const(Val::Int(*i))),
            Expr::Float(f) => Some(CompileVal::Const(Val::Float(*f))),
            Expr::Bool(b) => Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![*b]) }))),
            Expr::Name(n) => {
                if let Some(idx) = self.input_names.iter().position(|name| *name == n) {
                    let dt = self.input_dtypes[idx];
                    let bank = Bank::of(dt)?;
                    match bank {
                        Bank::F32 => self.emit(dt, |dst| Op::LoadF32 { dst, input: idx }),
                        Bank::F64 => self.emit(dt, |dst| Op::LoadF64 { dst, input: idx }),
                        Bank::I64 => self.emit(dt, |dst| Op::LoadI64 { dst, input: idx }),
                        Bank::I128 => self.emit(dt, |dst| Op::LoadI128 { dst, input: idx }),
                        Bank::Bool => None,
                    }
                } else {
                    constant(n).map(CompileVal::Const)
                }
            }
            Expr::Unary(op, x) => {
                let xv = self.compile_expr(x)?;
                self.compile_unary(*op, &xv)
            }
            Expr::Binary(op, a, b) => {
                let av = self.compile_expr(a)?;
                let bv = self.compile_expr(b)?;
                self.compile_binary(*op, &av, &bv)
            }
            Expr::Compare(first, rest) => {
                let mut left = self.compile_expr(first)?;
                let mut acc: Option<CompileVal> = None;
                for (op, r) in rest {
                    let right = self.compile_expr(r)?;
                    let c = self.compile_compare(*op, &left, &right)?;
                    acc = Some(match acc {
                        None => c,
                        Some(prev) => self.compile_logical_bin(BoolBinOp::And, &prev, &c)?,
                    });
                    left = right;
                }
                acc
            }
            Expr::And(items) => {
                let first = self.compile_expr(items.first()?)?;
                let mut acc = self.truth(&first)?;
                for item in &items[1..] {
                    let v = self.compile_expr(item)?;
                    let rhs = self.truth(&v)?;
                    acc = self.compile_logical_bin(BoolBinOp::And, &acc, &rhs)?;
                }
                Some(acc)
            }
            Expr::Or(items) => {
                let first = self.compile_expr(items.first()?)?;
                let mut acc = self.truth(&first)?;
                for item in &items[1..] {
                    let v = self.compile_expr(item)?;
                    let rhs = self.truth(&v)?;
                    acc = self.compile_logical_bin(BoolBinOp::Or, &acc, &rhs)?;
                }
                Some(acc)
            }
            Expr::Not(x) => {
                let v = self.compile_expr(x)?;
                let xv = self.truth(&v)?;
                self.compile_not(&xv)
            }
            Expr::Call(name, args, kwargs) => self.compile_call(name, args, kwargs),
        }
    }

    fn compile_unary(&mut self, op: UnaryOp, v: &CompileVal) -> Option<CompileVal> {
        match (op, v) {
            (UnaryOp::Pos, v) => Some(v.clone()),
            (UnaryOp::Neg, CompileVal::Reg { dt, bank, reg }) => match bank {
                Bank::Bool => None,
                Bank::F32 => self.emit(*dt, |dst| Op::NegF32 { dst, a: *reg }),
                Bank::F64 => self.emit(*dt, |dst| Op::NegF64 { dst, a: *reg }),
                Bank::I64 => self.emit(*dt, |dst| Op::NegI64 { dst, a: *reg, dt: *dt }),
                Bank::I128 => self.emit(*dt, |dst| Op::NegI128 { dst, a: *reg }),
            },
            (UnaryOp::Invert, CompileVal::Reg { dt, bank, reg }) => match bank {
                Bank::Bool => self.emit(DType::Bool, |dst| Op::NotBool { dst, a: *reg }),
                Bank::I64 => self.emit(*dt, |dst| Op::InvertI64 { dst, a: *reg, dt: *dt }),
                Bank::I128 => self.emit(*dt, |dst| Op::InvertI128 { dst, a: *reg }),
                Bank::F32 | Bank::F64 => None,
            },
            _ => None,
        }
    }

    fn compile_not(&mut self, v: &CompileVal) -> Option<CompileVal> {
        match v {
            CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(d) })) if d.len() == 1 => {
                Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![!d[0]]) })))
            }
            CompileVal::Reg { dt: DType::Bool, reg, .. } => self.emit(DType::Bool, |dst| Op::NotBool { dst, a: *reg }),
            _ => None,
        }
    }

    fn compile_logical_bin(&mut self, op: BoolBinOp, a: &CompileVal, b: &CompileVal) -> Option<CompileVal> {
        let a = self.truth(a)?;
        let b = self.truth(b)?;
        match (&a, &b) {
            (CompileVal::Const(_), CompileVal::Const(_)) => {
                let x = Self::const_bool(&a)?;
                let y = Self::const_bool(&b)?;
                let r = match op {
                    BoolBinOp::And => x && y,
                    BoolBinOp::Or => x || y,
                    BoolBinOp::Xor => x ^ y,
                };
                Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![r]) })))
            }
            (CompileVal::Reg { reg: ra, .. }, CompileVal::Reg { reg: rb, .. }) => {
                self.emit(DType::Bool, |dst| Op::BoolBin { dst, op, a: *ra, b: *rb })
            }
            (CompileVal::Reg { reg: ra, .. }, CompileVal::Const(_)) => {
                let c = Self::const_bool(&b)?;
                self.compile_bool_reg_const(op, *ra, c)
            }
            (CompileVal::Const(_), CompileVal::Reg { reg: rb, .. }) => {
                let c = Self::const_bool(&a)?;
                self.compile_bool_reg_const(op, *rb, c)
            }
        }
    }

    fn compile_bool_reg_const(&mut self, op: BoolBinOp, r: usize, c: bool) -> Option<CompileVal> {
        match (op, c) {
            (BoolBinOp::And, true) | (BoolBinOp::Or, false) | (BoolBinOp::Xor, false) => {
                Some(CompileVal::Reg { dt: DType::Bool, bank: Bank::Bool, reg: r })
            }
            (BoolBinOp::And, false) => self.emit(DType::Bool, |dst| Op::SplatBool { dst, val: false }),
            (BoolBinOp::Or, true) => self.emit(DType::Bool, |dst| Op::SplatBool { dst, val: true }),
            (BoolBinOp::Xor, true) => self.emit(DType::Bool, |dst| Op::NotBool { dst, a: r }),
        }
    }

    fn compile_binary(&mut self, op: BinOp, a: &CompileVal, b: &CompileVal) -> Option<CompileVal> {
        if let (CompileVal::Const(va), CompileVal::Const(vb)) = (a, b) {
            return eval::binary(op, va, vb).ok().map(CompileVal::Const);
        }
        let (ta, tb) = (a.as_type_val(), b.as_type_val());
        let dt = result_type(&[&ta, &tb]).ok()?;
        let strict = !dt.is_float();
        let x = self.cast_val(a, dt, strict)?;
        let y = self.cast_val(b, dt, strict)?;
        if op == BinOp::Div {
            let ft = if dt.is_float() { dt } else { DType::F64 };
            return self.compile_float_binary(Fbin::Div, &x, &y, ft);
        }
        let iop = match op {
            BinOp::Add => IntBinOp::Add,
            BinOp::Sub => IntBinOp::Sub,
            BinOp::Mul => IntBinOp::Mul,
            BinOp::FloorDiv => IntBinOp::FloorDiv,
            BinOp::Mod => IntBinOp::Mod,
            BinOp::Pow => IntBinOp::Pow,
            BinOp::BitAnd => IntBinOp::And,
            BinOp::BitOr => IntBinOp::Or,
            BinOp::BitXor => IntBinOp::Xor,
            BinOp::Div => unreachable!(),
        };
        self.compile_arith(iop, &x, &y, dt)
    }

    fn compile_arith(&mut self, op: IntBinOp, x: &CompileVal, y: &CompileVal, dt: DType) -> Option<CompileVal> {
        if dt == DType::Bool {
            return match op {
                IntBinOp::Sub => None,
                IntBinOp::FloorDiv | IntBinOp::Mod | IntBinOp::Pow | IntBinOp::Fmod => self.compile_int_binary(op, x, y, DType::I8),
                IntBinOp::Add | IntBinOp::Or | IntBinOp::Max => self.compile_logical_bin(BoolBinOp::Or, x, y),
                IntBinOp::Mul | IntBinOp::And | IntBinOp::Min => self.compile_logical_bin(BoolBinOp::And, x, y),
                IntBinOp::Xor => self.compile_logical_bin(BoolBinOp::Xor, x, y),
            };
        }
        if dt.is_float() {
            let fop = match op {
                IntBinOp::Add => Fbin::Add,
                IntBinOp::Sub => Fbin::Sub,
                IntBinOp::Mul => Fbin::Mul,
                IntBinOp::FloorDiv => Fbin::FloorDiv,
                IntBinOp::Mod => Fbin::Mod,
                IntBinOp::Pow => Fbin::Pow,
                IntBinOp::Fmod => Fbin::Fmod,
                IntBinOp::Min => Fbin::Min,
                IntBinOp::Max => Fbin::Max,
                IntBinOp::And | IntBinOp::Or | IntBinOp::Xor => return None,
            };
            return self.compile_float_binary(fop, x, y, dt);
        }
        self.compile_int_binary(op, x, y, dt)
    }

    fn compile_float_binary(&mut self, op: Fbin, a: &CompileVal, b: &CompileVal, dt: DType) -> Option<CompileVal> {
        let bank = Bank::of(dt)?;
        let a = self.cast_val(a, dt, false)?;
        let b = self.cast_val(b, dt, false)?;
        // NumPy scalar power fast paths (`x**2`, `x**-1`, `x**0.5`, `x**1`).
        if op == Fbin::Pow
            && let CompileVal::Const(_) = &b
        {
            let e = match bank {
                Bank::F32 => Self::const_f32(&b)? as f64,
                Bank::F64 => Self::const_f64(&b)?,
                _ => return None,
            };
            if matches!(e, 2.0 | 0.5 | -1.0 | 1.0)
                && let CompileVal::Reg { reg: ra, .. } = &a
            {
                return match (bank, e) {
                    (Bank::F32, 2.0) => self.emit(DType::F32, |dst| Op::MulF32 { dst, a: *ra, b: *ra }),
                    (Bank::F64, 2.0) => self.emit(DType::F64, |dst| Op::MulF64 { dst, a: *ra, b: *ra }),
                    (Bank::F32, -1.0) => self.emit(DType::F32, |dst| Op::CDivF32 { dst, c: F32Bits(1.0), b: *ra }),
                    (Bank::F64, -1.0) => self.emit(DType::F64, |dst| Op::CDivF64 { dst, c: F64Bits(1.0), b: *ra }),
                    (Bank::F32, 0.5) => self.emit(DType::F32, |dst| Op::PowHalfF32 { dst, a: *ra }),
                    (Bank::F64, 0.5) => self.emit(DType::F64, |dst| Op::PowHalfF64 { dst, a: *ra }),
                    (_, 1.0) => Some(a),
                    _ => unreachable!(),
                };
            }
        }
        match bank {
            Bank::F32 => match (&a, &b) {
                (CompileVal::Reg { reg: ra, .. }, CompileVal::Reg { reg: rb, .. }) => self.emit(DType::F32, |dst| match op {
                    Fbin::Add => Op::AddF32 { dst, a: *ra, b: *rb },
                    Fbin::Sub => Op::SubF32 { dst, a: *ra, b: *rb },
                    Fbin::Mul => Op::MulF32 { dst, a: *ra, b: *rb },
                    Fbin::Div => Op::DivF32 { dst, a: *ra, b: *rb },
                    other => Op::FbinF32 { dst, op: other, a: *ra, b: *rb },
                }),
                (CompileVal::Reg { reg: ra, .. }, CompileVal::Const(_)) => {
                    let c = F32Bits(Self::const_f32(&b)?);
                    self.emit(DType::F32, |dst| match op {
                        Fbin::Add => Op::AddF32C { dst, a: *ra, c },
                        Fbin::Sub => Op::SubF32C { dst, a: *ra, c },
                        Fbin::Mul => Op::MulF32C { dst, a: *ra, c },
                        Fbin::Div => Op::DivF32C { dst, a: *ra, c },
                        other => Op::FbinF32C { dst, op: other, a: *ra, c },
                    })
                }
                (CompileVal::Const(_), CompileVal::Reg { reg: rb, .. }) => {
                    let c = F32Bits(Self::const_f32(&a)?);
                    self.emit(DType::F32, |dst| match op {
                        Fbin::Add => Op::AddF32C { dst, a: *rb, c },
                        Fbin::Sub => Op::CSubF32 { dst, c, b: *rb },
                        Fbin::Mul => Op::MulF32C { dst, a: *rb, c },
                        Fbin::Div => Op::CDivF32 { dst, c, b: *rb },
                        other => Op::CFbinF32 { dst, op: other, c, b: *rb },
                    })
                }
                (CompileVal::Const(_), CompileVal::Const(_)) => {
                    let r = fbin_t::<f32>(op, Self::const_f32(&a)?, Self::const_f32(&b)?);
                    Some(CompileVal::Const(Val::Arr(Arr { dt: DType::F32, data: Data::F(vec![r as f64]) })))
                }
            },
            Bank::F64 => match (&a, &b) {
                (CompileVal::Reg { reg: ra, .. }, CompileVal::Reg { reg: rb, .. }) => self.emit(DType::F64, |dst| match op {
                    Fbin::Add => Op::AddF64 { dst, a: *ra, b: *rb },
                    Fbin::Sub => Op::SubF64 { dst, a: *ra, b: *rb },
                    Fbin::Mul => Op::MulF64 { dst, a: *ra, b: *rb },
                    Fbin::Div => Op::DivF64 { dst, a: *ra, b: *rb },
                    other => Op::FbinF64 { dst, op: other, a: *ra, b: *rb },
                }),
                (CompileVal::Reg { reg: ra, .. }, CompileVal::Const(_)) => {
                    let c = F64Bits(Self::const_f64(&b)?);
                    self.emit(DType::F64, |dst| match op {
                        Fbin::Add => Op::AddF64C { dst, a: *ra, c },
                        Fbin::Sub => Op::SubF64C { dst, a: *ra, c },
                        Fbin::Mul => Op::MulF64C { dst, a: *ra, c },
                        Fbin::Div => Op::DivF64C { dst, a: *ra, c },
                        other => Op::FbinF64C { dst, op: other, a: *ra, c },
                    })
                }
                (CompileVal::Const(_), CompileVal::Reg { reg: rb, .. }) => {
                    let c = F64Bits(Self::const_f64(&a)?);
                    self.emit(DType::F64, |dst| match op {
                        Fbin::Add => Op::AddF64C { dst, a: *rb, c },
                        Fbin::Sub => Op::CSubF64 { dst, c, b: *rb },
                        Fbin::Mul => Op::MulF64C { dst, a: *rb, c },
                        Fbin::Div => Op::CDivF64 { dst, c, b: *rb },
                        other => Op::CFbinF64 { dst, op: other, c, b: *rb },
                    })
                }
                (CompileVal::Const(_), CompileVal::Const(_)) => {
                    let r = fbin_t::<f64>(op, Self::const_f64(&a)?, Self::const_f64(&b)?);
                    Some(CompileVal::Const(Val::Arr(Arr { dt: DType::F64, data: Data::F(vec![r]) })))
                }
            },
            _ => None,
        }
    }

    fn compile_int_binary(&mut self, op: IntBinOp, a: &CompileVal, b: &CompileVal, dt: DType) -> Option<CompileVal> {
        let bank = Bank::of(dt)?;
        let a = self.cast_val(a, dt, false)?;
        let b = self.cast_val(b, dt, false)?;
        if op == IntBinOp::Pow {
            match &b {
                CompileVal::Const(_) => {
                    if Self::const_i128(&b)? < 0 {
                        return None;
                    }
                }
                CompileVal::Reg { .. } if dt.is_signed() => {
                    // Signed varying exponent can fail per-pixel on negative values: fall back to Evaluator.
                    return None;
                }
                CompileVal::Reg { .. } => {}
            }
        }
        match bank {
            Bank::I64 => match (&a, &b) {
                (CompileVal::Reg { reg: ra, .. }, CompileVal::Reg { reg: rb, .. }) => {
                    self.emit(dt, |dst| Op::IbinI64 { dst, op, a: *ra, b: *rb, dt })
                }
                (CompileVal::Reg { reg: ra, .. }, CompileVal::Const(_)) => {
                    let c = Self::const_i64(&b)?;
                    self.emit(dt, |dst| Op::IbinI64C { dst, op, a: *ra, c, dt })
                }
                (CompileVal::Const(_), CompileVal::Reg { reg: rb, .. }) => {
                    let c = Self::const_i64(&a)?;
                    self.emit(dt, |dst| Op::CIbinI64 { dst, op, c, b: *rb, dt })
                }
                (CompileVal::Const(_), CompileVal::Const(_)) => {
                    let x = Self::const_i64(&a)?;
                    let y = Self::const_i64(&b)?;
                    let r = eval_ibin_i64(op, x, y, dt) as i128;
                    Some(CompileVal::Const(Val::Arr(Arr { dt, data: Data::I(vec![r]) })))
                }
            },
            Bank::I128 => match (&a, &b) {
                (CompileVal::Reg { reg: ra, .. }, CompileVal::Reg { reg: rb, .. }) => {
                    self.emit(dt, |dst| Op::IbinI128 { dst, op, a: *ra, b: *rb })
                }
                (CompileVal::Reg { reg: ra, .. }, CompileVal::Const(_)) => {
                    let c = Self::const_i128(&b)?;
                    self.emit(dt, |dst| Op::IbinI128C { dst, op, a: *ra, c })
                }
                (CompileVal::Const(_), CompileVal::Reg { reg: rb, .. }) => {
                    let c = Self::const_i128(&a)?;
                    self.emit(dt, |dst| Op::CIbinI128 { dst, op, c, b: *rb })
                }
                (CompileVal::Const(_), CompileVal::Const(_)) => {
                    let x = Self::const_i128(&a)?;
                    let y = Self::const_i128(&b)?;
                    let r = eval_ibin_i128(op, x, y);
                    Some(CompileVal::Const(Val::Arr(Arr { dt, data: Data::I(vec![r]) })))
                }
            },
            _ => None,
        }
    }

    fn compile_compare(&mut self, op: CmpOp, a: &CompileVal, b: &CompileVal) -> Option<CompileVal> {
        let (ta, tb) = (a.as_type_val(), b.as_type_val());
        let dt =
            if a.is_weak() && b.is_weak() { promote(ta.strong().ok()?.dt, tb.strong().ok()?.dt) } else { result_type(&[&ta, &tb]).ok()? };
        let bank = Bank::of(dt)?;
        if dt.is_float() {
            let x = self.cast_val(a, dt, false)?;
            let y = self.cast_val(b, dt, false)?;
            match bank {
                Bank::F32 => match (&x, &y) {
                    (CompileVal::Reg { reg: ra, .. }, CompileVal::Reg { reg: rb, .. }) => {
                        self.emit(DType::Bool, |dst| Op::CmpF32 { dst, op, a: *ra, b: *rb })
                    }
                    (CompileVal::Reg { reg: ra, .. }, CompileVal::Const(_)) => {
                        let c = F32Bits(Self::const_f32(&y)?);
                        self.emit(DType::Bool, |dst| Op::CmpF32C { dst, op, a: *ra, c })
                    }
                    (CompileVal::Const(_), CompileVal::Reg { reg: rb, .. }) => {
                        let c = F32Bits(Self::const_f32(&x)?);
                        self.emit(DType::Bool, |dst| Op::CmpF32C { dst, op: swap_cmp(op), a: *rb, c })
                    }
                    (CompileVal::Const(_), CompileVal::Const(_)) => {
                        let r = cmp_f32(op, Self::const_f32(&x)?, Self::const_f32(&y)?);
                        Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![r]) })))
                    }
                },
                Bank::F64 => match (&x, &y) {
                    (CompileVal::Reg { reg: ra, .. }, CompileVal::Reg { reg: rb, .. }) => {
                        self.emit(DType::Bool, |dst| Op::CmpF64 { dst, op, a: *ra, b: *rb })
                    }
                    (CompileVal::Reg { reg: ra, .. }, CompileVal::Const(_)) => {
                        let c = F64Bits(Self::const_f64(&y)?);
                        self.emit(DType::Bool, |dst| Op::CmpF64C { dst, op, a: *ra, c })
                    }
                    (CompileVal::Const(_), CompileVal::Reg { reg: rb, .. }) => {
                        let c = F64Bits(Self::const_f64(&x)?);
                        self.emit(DType::Bool, |dst| Op::CmpF64C { dst, op: swap_cmp(op), a: *rb, c })
                    }
                    (CompileVal::Const(_), CompileVal::Const(_)) => {
                        let r = cmp_f64(op, Self::const_f64(&x)?, Self::const_f64(&y)?);
                        Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![r]) })))
                    }
                },
                _ => None,
            }
        } else {
            // Integers & booleans compare exactly, including Python ints outside `dt`'s range.
            let weak_int = |v: &CompileVal| match v {
                CompileVal::Const(Val::Int(i)) => Some(*i),
                _ => None,
            };
            match (weak_int(a), weak_int(b)) {
                (Some(ci), Some(cj)) => {
                    let r = cmp_ord(op, ci.cmp(&cj));
                    Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![r]) })))
                }
                (None, Some(c)) => {
                    let x = self.cast_val(a, dt, false)?;
                    match (&x, bank) {
                        (CompileVal::Reg { reg: ra, .. }, Bank::I64) => self.emit(DType::Bool, |dst| Op::CmpI64C { dst, op, a: *ra, c }),
                        (CompileVal::Reg { reg: ra, .. }, Bank::I128) => self.emit(DType::Bool, |dst| Op::CmpI128C { dst, op, a: *ra, c }),
                        (CompileVal::Const(_), _) => {
                            let xi = Self::const_i128(&x)?;
                            Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![cmp_ord(op, xi.cmp(&c))]) })))
                        }
                        _ => None,
                    }
                }
                (Some(c), None) => {
                    let y = self.cast_val(b, dt, false)?;
                    let sop = swap_cmp(op);
                    match (&y, bank) {
                        (CompileVal::Reg { reg: rb, .. }, Bank::I64) => {
                            self.emit(DType::Bool, |dst| Op::CmpI64C { dst, op: sop, a: *rb, c })
                        }
                        (CompileVal::Reg { reg: rb, .. }, Bank::I128) => {
                            self.emit(DType::Bool, |dst| Op::CmpI128C { dst, op: sop, a: *rb, c })
                        }
                        (CompileVal::Const(_), _) => {
                            let yi = Self::const_i128(&y)?;
                            Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![cmp_ord(op, c.cmp(&yi))]) })))
                        }
                        _ => None,
                    }
                }
                (None, None) => {
                    let x = self.cast_val(a, dt, false)?;
                    let y = self.cast_val(b, dt, false)?;
                    match bank {
                        Bank::Bool => match (&x, &y) {
                            (CompileVal::Reg { reg: ra, .. }, CompileVal::Reg { reg: rb, .. }) => {
                                self.emit(DType::Bool, |dst| Op::CmpBool { dst, op, a: *ra, b: *rb })
                            }
                            (CompileVal::Reg { reg: ra, .. }, CompileVal::Const(_)) => {
                                let c = Self::const_bool(&y)?;
                                self.emit(DType::Bool, |dst| Op::CmpBoolC { dst, op, a: *ra, c })
                            }
                            (CompileVal::Const(_), CompileVal::Reg { reg: rb, .. }) => {
                                let c = Self::const_bool(&x)?;
                                self.emit(DType::Bool, |dst| Op::CmpBoolC { dst, op: swap_cmp(op), a: *rb, c })
                            }
                            (CompileVal::Const(_), CompileVal::Const(_)) => {
                                let r = cmp_ord(op, Self::const_bool(&x)?.cmp(&Self::const_bool(&y)?));
                                Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![r]) })))
                            }
                        },
                        Bank::I64 => match (&x, &y) {
                            (CompileVal::Reg { reg: ra, .. }, CompileVal::Reg { reg: rb, .. }) => {
                                self.emit(DType::Bool, |dst| Op::CmpI64 { dst, op, a: *ra, b: *rb })
                            }
                            (CompileVal::Reg { reg: ra, .. }, CompileVal::Const(_)) => {
                                let c = Self::const_i128(&y)?;
                                self.emit(DType::Bool, |dst| Op::CmpI64C { dst, op, a: *ra, c })
                            }
                            (CompileVal::Const(_), CompileVal::Reg { reg: rb, .. }) => {
                                let c = Self::const_i128(&x)?;
                                self.emit(DType::Bool, |dst| Op::CmpI64C { dst, op: swap_cmp(op), a: *rb, c })
                            }
                            (CompileVal::Const(_), CompileVal::Const(_)) => {
                                let r = cmp_ord(op, Self::const_i128(&x)?.cmp(&Self::const_i128(&y)?));
                                Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![r]) })))
                            }
                        },
                        Bank::I128 => match (&x, &y) {
                            (CompileVal::Reg { reg: ra, .. }, CompileVal::Reg { reg: rb, .. }) => {
                                self.emit(DType::Bool, |dst| Op::CmpI128 { dst, op, a: *ra, b: *rb })
                            }
                            (CompileVal::Reg { reg: ra, .. }, CompileVal::Const(_)) => {
                                let c = Self::const_i128(&y)?;
                                self.emit(DType::Bool, |dst| Op::CmpI128C { dst, op, a: *ra, c })
                            }
                            (CompileVal::Const(_), CompileVal::Reg { reg: rb, .. }) => {
                                let c = Self::const_i128(&x)?;
                                self.emit(DType::Bool, |dst| Op::CmpI128C { dst, op: swap_cmp(op), a: *rb, c })
                            }
                            (CompileVal::Const(_), CompileVal::Const(_)) => {
                                let r = cmp_ord(op, Self::const_i128(&x)?.cmp(&Self::const_i128(&y)?));
                                Some(CompileVal::Const(Val::Arr(Arr { dt: DType::Bool, data: Data::B(vec![r]) })))
                            }
                        },
                        _ => None,
                    }
                }
            }
        }
    }

    fn compile_call(&mut self, name: &str, args: &[Expr], kwargs: &[(String, Expr)]) -> Option<CompileVal> {
        if kwargs.iter().any(|(k, _)| !matches!((name, k.as_str()), ("round" | "around", "decimals") | ("astype", "dtype"))) {
            return None;
        }
        let kw = |key: &str| kwargs.iter().find(|(k, _)| k == key).map(|(_, e)| e);

        // Type conversions: `A.astype(float32)`, `float32(A)`.
        if name == "astype" || DType::parse(name).is_some() && !matches!(name, "float" | "int" | "bool") {
            let (value, ty) = if name == "astype" {
                let ty = kw("dtype").or(args.get(1))?;
                if !(1..=2).contains(&args.len()) {
                    return None;
                }
                (&args[0], type_name(ty).ok()?)
            } else {
                if args.len() != 1 {
                    return None;
                }
                (&args[0], DType::parse(name)?)
            };
            let v = self.compile_expr(value)?;
            let strong = match v {
                CompileVal::Const(val) => CompileVal::Const(Val::Arr(val.strong().ok()?)),
                reg => reg,
            };
            return self.cast_val(&strong, ty, false);
        }

        let canonical = match name {
            "asin" => "arcsin",
            "acos" => "arccos",
            "atan" => "arctan",
            "asinh" => "arcsinh",
            "acosh" => "arccosh",
            "atanh" => "arctanh",
            "ln" => "log",
            "deg2rad" => "radians",
            "rad2deg" => "degrees",
            "atan2" => "arctan2",
            "absolute" => "abs",
            "clamp" => "clip",
            "amin" => "min",
            "amax" => "max",
            "around" => "round",
            "true_divide" => "divide",
            "pow" => "power",
            n => n,
        };

        if canonical == "round" {
            if !(1..=2).contains(&args.len()) {
                return None;
            }
            let decimals = match kw("decimals").or(args.get(1)) {
                None => 0i128,
                Some(e) => match self.eval_const(e)? {
                    Val::Int(d) => d,
                    _ => return None,
                },
            };
            let v = self.compile_expr(&args[0])?;
            let CompileVal::Reg { dt, bank, reg } = v else { return None };
            return match bank {
                Bank::F32 => {
                    let d = i32::try_from(decimals).ok()?;
                    if d == 0 {
                        self.emit(DType::F32, |dst| Op::UnaryMathF32 { dst, op: UnaryMathOp::Rint, a: reg })
                    } else {
                        self.emit(DType::F32, |dst| Op::RoundF32 { dst, a: reg, decimals: d })
                    }
                }
                Bank::F64 => {
                    let d = i32::try_from(decimals).ok()?;
                    if d == 0 {
                        self.emit(DType::F64, |dst| Op::UnaryMathF64 { dst, op: UnaryMathOp::Rint, a: reg })
                    } else {
                        self.emit(DType::F64, |dst| Op::RoundF64 { dst, a: reg, decimals: d })
                    }
                }
                _ if decimals >= 0 => Some(CompileVal::Reg { dt, bank, reg }),
                _ => None,
            };
        }

        let vals: Vec<CompileVal> = args.iter().map(|a| self.compile_expr(a)).collect::<Option<_>>()?;
        match canonical {
            "sqrt" | "exp" | "exp2" | "expm1" | "log" | "log10" | "log2" | "log1p" | "sin" | "cos" | "tan" | "arcsin" | "arccos"
            | "arctan" | "sinh" | "cosh" | "tanh" | "arcsinh" | "arccosh" | "arctanh" | "cbrt" | "degrees" | "radians" | "rint"
            | "fabs" | "reciprocal" => {
                if vals.len() != 1 {
                    return None;
                }
                let src_dt = vals[0].as_type_val().strong().ok()?.dt;
                let dt = src_dt.float_of();
                let casted = self.cast_val(&vals[0], dt, false)?;
                let op = UnaryMathOp::from_canonical(canonical)?;
                match casted {
                    CompileVal::Reg { dt: DType::F32, reg, .. } => self.emit(DType::F32, |dst| Op::UnaryMathF32 { dst, op, a: reg }),
                    CompileVal::Reg { dt: DType::F64, reg, .. } => self.emit(DType::F64, |dst| Op::UnaryMathF64 { dst, op, a: reg }),
                    _ => None,
                }
            }
            "floor" | "ceil" | "trunc" | "fix" => {
                if vals.len() != 1 {
                    return None;
                }
                let op = UnaryMathOp::from_canonical(canonical)?;
                match &vals[0] {
                    CompileVal::Reg { dt: DType::F32, reg, .. } => self.emit(DType::F32, |dst| Op::UnaryMathF32 { dst, op, a: *reg }),
                    CompileVal::Reg { dt: DType::F64, reg, .. } => self.emit(DType::F64, |dst| Op::UnaryMathF64 { dst, op, a: *reg }),
                    CompileVal::Reg { dt, bank, reg } => Some(CompileVal::Reg { dt: *dt, bank: *bank, reg: *reg }),
                    _ => None,
                }
            }
            "abs" => {
                if vals.len() != 1 {
                    return None;
                }
                match &vals[0] {
                    CompileVal::Reg { dt: DType::Bool, bank, reg } => Some(CompileVal::Reg { dt: DType::Bool, bank: *bank, reg: *reg }),
                    CompileVal::Reg { dt: DType::F32, reg, .. } => self.emit(DType::F32, |dst| Op::AbsF32 { dst, a: *reg }),
                    CompileVal::Reg { dt: DType::F64, reg, .. } => self.emit(DType::F64, |dst| Op::AbsF64 { dst, a: *reg }),
                    CompileVal::Reg { dt, bank: Bank::I64, reg } => self.emit(*dt, |dst| Op::AbsI64 { dst, a: *reg, dt: *dt }),
                    CompileVal::Reg { dt, bank: Bank::I128, reg } => self.emit(*dt, |dst| Op::AbsI128 { dst, a: *reg }),
                    _ => None,
                }
            }
            "sign" => {
                if vals.len() != 1 {
                    return None;
                }
                match &vals[0] {
                    CompileVal::Reg { dt: DType::Bool, .. } => None,
                    CompileVal::Reg { dt: DType::F32, reg, .. } => {
                        self.emit(DType::F32, |dst| Op::UnaryMathF32 { dst, op: UnaryMathOp::Sign, a: *reg })
                    }
                    CompileVal::Reg { dt: DType::F64, reg, .. } => {
                        self.emit(DType::F64, |dst| Op::UnaryMathF64 { dst, op: UnaryMathOp::Sign, a: *reg })
                    }
                    CompileVal::Reg { dt, bank: Bank::I64, reg } => self.emit(*dt, |dst| Op::SignI64 { dst, a: *reg }),
                    CompileVal::Reg { dt, bank: Bank::I128, reg } => self.emit(*dt, |dst| Op::SignI128 { dst, a: *reg }),
                    _ => None,
                }
            }
            "square" => {
                if vals.len() != 1 {
                    return None;
                }
                let src_dt = vals[0].as_type_val().strong().ok()?.dt;
                let dt = if src_dt == DType::Bool { DType::I8 } else { src_dt };
                let a = self.cast_val(&vals[0], dt, false)?;
                self.compile_arith(IntBinOp::Mul, &a, &a, dt)
            }
            "negative" => {
                if vals.len() != 1 {
                    return None;
                }
                self.compile_unary(UnaryOp::Neg, &vals[0])
            }
            "positive" => {
                if vals.len() != 1 {
                    return None;
                }
                Some(vals[0].clone())
            }
            "invert" | "bitwise_not" => {
                if vals.len() != 1 {
                    return None;
                }
                self.compile_unary(UnaryOp::Invert, &vals[0])
            }
            "isnan" | "isinf" | "isfinite" | "signbit" => {
                if vals.len() != 1 {
                    return None;
                }
                let pred = match canonical {
                    "isnan" => FloatPred::IsNan,
                    "isinf" => FloatPred::IsInf,
                    "isfinite" => FloatPred::IsFinite,
                    _ => FloatPred::Signbit,
                };
                match &vals[0] {
                    CompileVal::Reg { dt: DType::F32, reg, .. } => self.emit(DType::Bool, |dst| Op::FloatPredF32 { dst, pred, a: *reg }),
                    CompileVal::Reg { dt: DType::F64, reg, .. } => self.emit(DType::Bool, |dst| Op::FloatPredF64 { dst, pred, a: *reg }),
                    CompileVal::Reg { bank: Bank::I64, reg, .. } => {
                        if pred == FloatPred::Signbit {
                            self.emit(DType::Bool, |dst| Op::SignbitI64 { dst, a: *reg })
                        } else {
                            self.emit(DType::Bool, |dst| Op::SplatBool { dst, val: pred == FloatPred::IsFinite })
                        }
                    }
                    CompileVal::Reg { bank: Bank::I128 | Bank::Bool, .. } => {
                        self.emit(DType::Bool, |dst| Op::SplatBool { dst, val: pred == FloatPred::IsFinite })
                    }
                    _ => None,
                }
            }
            "logical_not" => {
                if vals.len() != 1 {
                    return None;
                }
                let t = self.truth(&vals[0])?;
                self.compile_not(&t)
            }
            "logical_and" | "logical_or" | "logical_xor" => {
                if vals.len() != 2 {
                    return None;
                }
                let op = match canonical {
                    "logical_and" => BoolBinOp::And,
                    "logical_or" => BoolBinOp::Or,
                    _ => BoolBinOp::Xor,
                };
                self.compile_logical_bin(op, &vals[0], &vals[1])
            }
            "where" => {
                if vals.len() != 3 {
                    return None;
                }
                let cond = self.truth(&vals[0])?;
                let (t1, t2) = (vals[1].as_type_val(), vals[2].as_type_val());
                let dt = result_type(&[&t1, &t2]).ok()?;
                let bank = Bank::of(dt)?;
                let x = self.cast_val(&vals[1], dt, false)?;
                let y = self.cast_val(&vals[2], dt, false)?;
                match cond {
                    CompileVal::Const(_) => {
                        let c = Self::const_bool(&cond)?;
                        let chosen = if c { x } else { y };
                        // If either branch was an array (`Reg`) while the chosen branch is a
                        // scalar (`Const`), `eval.rs` still returns an array of length `total_len`
                        // with dtype `dt`. Fall back to `Evaluator` so we never fold an array
                        // expression down to a 1-element scalar that `compile_const` promotes to f64.
                        let any_reg = matches!(vals[1], CompileVal::Reg { .. }) || matches!(vals[2], CompileVal::Reg { .. });
                        if any_reg && matches!(chosen, CompileVal::Const(_)) {
                            return None;
                        }
                        Some(chosen)
                    }
                    CompileVal::Reg { reg: cr, .. } => match bank {
                        Bank::F32 => {
                            let ts = match &x {
                                CompileVal::Reg { reg, .. } => F32Src::Reg(*reg),
                                _ => F32Src::Const(Self::const_f32(&x)?),
                            };
                            let fs = match &y {
                                CompileVal::Reg { reg, .. } => F32Src::Reg(*reg),
                                _ => F32Src::Const(Self::const_f32(&y)?),
                            };
                            self.emit(DType::F32, |dst| Op::WhereF32 { dst, cond: cr, t: ts, f: fs })
                        }
                        Bank::F64 => {
                            let ts = match &x {
                                CompileVal::Reg { reg, .. } => F64Src::Reg(*reg),
                                _ => F64Src::Const(Self::const_f64(&x)?),
                            };
                            let fs = match &y {
                                CompileVal::Reg { reg, .. } => F64Src::Reg(*reg),
                                _ => F64Src::Const(Self::const_f64(&y)?),
                            };
                            self.emit(DType::F64, |dst| Op::WhereF64 { dst, cond: cr, t: ts, f: fs })
                        }
                        Bank::I64 => {
                            let ts = match &x {
                                CompileVal::Reg { reg, .. } => I64Src::Reg(*reg),
                                _ => I64Src::Const(Self::const_i64(&x)?),
                            };
                            let fs = match &y {
                                CompileVal::Reg { reg, .. } => I64Src::Reg(*reg),
                                _ => I64Src::Const(Self::const_i64(&y)?),
                            };
                            self.emit(dt, |dst| Op::WhereI64 { dst, cond: cr, t: ts, f: fs })
                        }
                        Bank::I128 => {
                            let ts = match &x {
                                CompileVal::Reg { reg, .. } => I128Src::Reg(*reg),
                                _ => I128Src::Const(Self::const_i128(&x)?),
                            };
                            let fs = match &y {
                                CompileVal::Reg { reg, .. } => I128Src::Reg(*reg),
                                _ => I128Src::Const(Self::const_i128(&y)?),
                            };
                            self.emit(dt, |dst| Op::WhereI128 { dst, cond: cr, t: ts, f: fs })
                        }
                        Bank::Bool => {
                            let ts = match &x {
                                CompileVal::Reg { reg, .. } => BoolSrc::Reg(*reg),
                                _ => BoolSrc::Const(Self::const_bool(&x)?),
                            };
                            let fs = match &y {
                                CompileVal::Reg { reg, .. } => BoolSrc::Reg(*reg),
                                _ => BoolSrc::Const(Self::const_bool(&y)?),
                            };
                            self.emit(DType::Bool, |dst| Op::WhereBool { dst, cond: cr, t: ts, f: fs })
                        }
                    },
                }
            }
            "clip" => {
                if vals.len() != 3 {
                    return None;
                }
                let (t0, t1, t2) = (vals[0].as_type_val(), vals[1].as_type_val(), vals[2].as_type_val());
                let dt = result_type(&[&t0, &t1, &t2]).ok()?;
                let clamp_bound = |v: &CompileVal| match v {
                    CompileVal::Const(Val::Int(i)) if dt.is_int() => {
                        let (lo, hi) = dt.range();
                        CompileVal::Const(Val::Int((*i).clamp(lo, hi)))
                    }
                    other => other.clone(),
                };
                let a = self.cast_val(&vals[0], dt, false)?;
                let lo = self.cast_val(&clamp_bound(&vals[1]), dt, false)?;
                let hi = self.cast_val(&clamp_bound(&vals[2]), dt, false)?;
                let m = self.compile_arith(IntBinOp::Max, &a, &lo, dt)?;
                self.compile_arith(IntBinOp::Min, &m, &hi, dt)
            }
            "minimum" | "maximum" | "fmin" | "fmax" | "min" | "max" => {
                if vals.len() < 2 || (!matches!(canonical, "min" | "max") && vals.len() != 2) {
                    return None;
                }
                let mut acc = vals[0].clone();
                for v in &vals[1..] {
                    let (ta, tv) = (acc.as_type_val(), v.as_type_val());
                    let dt = result_type(&[&ta, &tv]).ok()?;
                    let strict = !dt.is_float();
                    let x = self.cast_val(&acc, dt, strict)?;
                    let y = self.cast_val(v, dt, strict)?;
                    acc = if dt.is_float() {
                        let op = match canonical {
                            "fmin" => Fbin::Fmin,
                            "fmax" => Fbin::Fmax,
                            "minimum" | "min" => Fbin::Min,
                            _ => Fbin::Max,
                        };
                        self.compile_float_binary(op, &x, &y, dt)?
                    } else {
                        let op = if matches!(canonical, "minimum" | "min" | "fmin") { IntBinOp::Min } else { IntBinOp::Max };
                        self.compile_arith(op, &x, &y, dt)?
                    };
                }
                Some(acc)
            }
            "add" | "subtract" | "multiply" | "divide" | "floor_divide" | "remainder" | "mod" | "power" | "bitwise_and" | "bitwise_or"
            | "bitwise_xor" => {
                if vals.len() != 2 {
                    return None;
                }
                let op = match canonical {
                    "add" => BinOp::Add,
                    "subtract" => BinOp::Sub,
                    "multiply" => BinOp::Mul,
                    "divide" => BinOp::Div,
                    "floor_divide" => BinOp::FloorDiv,
                    "remainder" | "mod" => BinOp::Mod,
                    "power" => BinOp::Pow,
                    "bitwise_and" => BinOp::BitAnd,
                    "bitwise_or" => BinOp::BitOr,
                    _ => BinOp::BitXor,
                };
                let (a, b) = if vals[0].is_weak() && vals[1].is_weak() {
                    let va = CompileVal::Const(Val::Arr(vals[0].as_type_val().strong().ok()?));
                    let vb = CompileVal::Const(Val::Arr(vals[1].as_type_val().strong().ok()?));
                    (va, vb)
                } else {
                    (vals[0].clone(), vals[1].clone())
                };
                self.compile_binary(op, &a, &b)
            }
            "fmod" => {
                if vals.len() != 2 {
                    return None;
                }
                let (t0, t1) = (vals[0].as_type_val(), vals[1].as_type_val());
                let dt = function_type(&t0, &t1).ok()?;
                let strict = !dt.is_float();
                let x = self.cast_val(&vals[0], dt, strict)?;
                let y = self.cast_val(&vals[1], dt, strict)?;
                self.compile_arith(IntBinOp::Fmod, &x, &y, dt)
            }
            "arctan2" | "hypot" | "copysign" => {
                if vals.len() != 2 {
                    return None;
                }
                let (t0, t1) = (vals[0].as_type_val(), vals[1].as_type_val());
                let dt = function_type(&t0, &t1).ok()?.float_of();
                let x = self.cast_val(&vals[0], dt, false)?;
                let y = self.cast_val(&vals[1], dt, false)?;
                let op = match canonical {
                    "arctan2" => Fbin::Atan2,
                    "hypot" => Fbin::Hypot,
                    _ => Fbin::Copysign,
                };
                self.compile_float_binary(op, &x, &y, dt)
            }
            _ => None,
        }
    }
}

fn op_dst(op: &Op) -> usize {
    match *op {
        Op::LoadF32 { dst, .. }
        | Op::LoadF64 { dst, .. }
        | Op::LoadI64 { dst, .. }
        | Op::LoadI128 { dst, .. }
        | Op::CastToBool { dst, .. }
        | Op::CastToF32 { dst, .. }
        | Op::CastToF64 { dst, .. }
        | Op::CastToI64 { dst, .. }
        | Op::CastToI128 { dst, .. }
        | Op::AddF32 { dst, .. }
        | Op::AddF32C { dst, .. }
        | Op::SubF32 { dst, .. }
        | Op::SubF32C { dst, .. }
        | Op::CSubF32 { dst, .. }
        | Op::MulF32 { dst, .. }
        | Op::MulF32C { dst, .. }
        | Op::DivF32 { dst, .. }
        | Op::DivF32C { dst, .. }
        | Op::CDivF32 { dst, .. }
        | Op::FbinF32 { dst, .. }
        | Op::FbinF32C { dst, .. }
        | Op::CFbinF32 { dst, .. }
        | Op::PowHalfF32 { dst, .. }
        | Op::NegF32 { dst, .. }
        | Op::AbsF32 { dst, .. }
        | Op::UnaryMathF32 { dst, .. }
        | Op::RoundF32 { dst, .. }
        | Op::AddF64 { dst, .. }
        | Op::AddF64C { dst, .. }
        | Op::SubF64 { dst, .. }
        | Op::SubF64C { dst, .. }
        | Op::CSubF64 { dst, .. }
        | Op::MulF64 { dst, .. }
        | Op::MulF64C { dst, .. }
        | Op::DivF64 { dst, .. }
        | Op::DivF64C { dst, .. }
        | Op::CDivF64 { dst, .. }
        | Op::FbinF64 { dst, .. }
        | Op::FbinF64C { dst, .. }
        | Op::CFbinF64 { dst, .. }
        | Op::PowHalfF64 { dst, .. }
        | Op::NegF64 { dst, .. }
        | Op::AbsF64 { dst, .. }
        | Op::UnaryMathF64 { dst, .. }
        | Op::RoundF64 { dst, .. }
        | Op::IbinI64 { dst, .. }
        | Op::IbinI64C { dst, .. }
        | Op::CIbinI64 { dst, .. }
        | Op::NegI64 { dst, .. }
        | Op::InvertI64 { dst, .. }
        | Op::AbsI64 { dst, .. }
        | Op::SignI64 { dst, .. }
        | Op::IbinI128 { dst, .. }
        | Op::IbinI128C { dst, .. }
        | Op::CIbinI128 { dst, .. }
        | Op::NegI128 { dst, .. }
        | Op::InvertI128 { dst, .. }
        | Op::AbsI128 { dst, .. }
        | Op::SignI128 { dst, .. }
        | Op::BoolBin { dst, .. }
        | Op::NotBool { dst, .. }
        | Op::CmpF32 { dst, .. }
        | Op::CmpF32C { dst, .. }
        | Op::CmpF64 { dst, .. }
        | Op::CmpF64C { dst, .. }
        | Op::CmpI64 { dst, .. }
        | Op::CmpI64C { dst, .. }
        | Op::CmpI128 { dst, .. }
        | Op::CmpI128C { dst, .. }
        | Op::CmpBool { dst, .. }
        | Op::CmpBoolC { dst, .. }
        | Op::FloatPredF32 { dst, .. }
        | Op::FloatPredF64 { dst, .. }
        | Op::SignbitI64 { dst, .. }
        | Op::SplatBool { dst, .. }
        | Op::WhereF32 { dst, .. }
        | Op::WhereF64 { dst, .. }
        | Op::WhereI64 { dst, .. }
        | Op::WhereI128 { dst, .. }
        | Op::WhereBool { dst, .. } => dst,
    }
}

fn with_zero_dst(op: &Op) -> Op {
    let mut c = op.clone();
    match &mut c {
        Op::LoadF32 { dst, .. }
        | Op::LoadF64 { dst, .. }
        | Op::LoadI64 { dst, .. }
        | Op::LoadI128 { dst, .. }
        | Op::CastToBool { dst, .. }
        | Op::CastToF32 { dst, .. }
        | Op::CastToF64 { dst, .. }
        | Op::CastToI64 { dst, .. }
        | Op::CastToI128 { dst, .. }
        | Op::AddF32 { dst, .. }
        | Op::AddF32C { dst, .. }
        | Op::SubF32 { dst, .. }
        | Op::SubF32C { dst, .. }
        | Op::CSubF32 { dst, .. }
        | Op::MulF32 { dst, .. }
        | Op::MulF32C { dst, .. }
        | Op::DivF32 { dst, .. }
        | Op::DivF32C { dst, .. }
        | Op::CDivF32 { dst, .. }
        | Op::FbinF32 { dst, .. }
        | Op::FbinF32C { dst, .. }
        | Op::CFbinF32 { dst, .. }
        | Op::PowHalfF32 { dst, .. }
        | Op::NegF32 { dst, .. }
        | Op::AbsF32 { dst, .. }
        | Op::UnaryMathF32 { dst, .. }
        | Op::RoundF32 { dst, .. }
        | Op::AddF64 { dst, .. }
        | Op::AddF64C { dst, .. }
        | Op::SubF64 { dst, .. }
        | Op::SubF64C { dst, .. }
        | Op::CSubF64 { dst, .. }
        | Op::MulF64 { dst, .. }
        | Op::MulF64C { dst, .. }
        | Op::DivF64 { dst, .. }
        | Op::DivF64C { dst, .. }
        | Op::CDivF64 { dst, .. }
        | Op::FbinF64 { dst, .. }
        | Op::FbinF64C { dst, .. }
        | Op::CFbinF64 { dst, .. }
        | Op::PowHalfF64 { dst, .. }
        | Op::NegF64 { dst, .. }
        | Op::AbsF64 { dst, .. }
        | Op::UnaryMathF64 { dst, .. }
        | Op::RoundF64 { dst, .. }
        | Op::IbinI64 { dst, .. }
        | Op::IbinI64C { dst, .. }
        | Op::CIbinI64 { dst, .. }
        | Op::NegI64 { dst, .. }
        | Op::InvertI64 { dst, .. }
        | Op::AbsI64 { dst, .. }
        | Op::SignI64 { dst, .. }
        | Op::IbinI128 { dst, .. }
        | Op::IbinI128C { dst, .. }
        | Op::CIbinI128 { dst, .. }
        | Op::NegI128 { dst, .. }
        | Op::InvertI128 { dst, .. }
        | Op::AbsI128 { dst, .. }
        | Op::SignI128 { dst, .. }
        | Op::BoolBin { dst, .. }
        | Op::NotBool { dst, .. }
        | Op::CmpF32 { dst, .. }
        | Op::CmpF32C { dst, .. }
        | Op::CmpF64 { dst, .. }
        | Op::CmpF64C { dst, .. }
        | Op::CmpI64 { dst, .. }
        | Op::CmpI64C { dst, .. }
        | Op::CmpI128 { dst, .. }
        | Op::CmpI128C { dst, .. }
        | Op::CmpBool { dst, .. }
        | Op::CmpBoolC { dst, .. }
        | Op::FloatPredF32 { dst, .. }
        | Op::FloatPredF64 { dst, .. }
        | Op::SignbitI64 { dst, .. }
        | Op::SplatBool { dst, .. }
        | Op::WhereF32 { dst, .. }
        | Op::WhereF64 { dst, .. }
        | Op::WhereI64 { dst, .. }
        | Op::WhereI128 { dst, .. }
        | Op::WhereBool { dst, .. } => *dst = 0,
    }
    c
}

fn same_op_ignoring_dst(existing: &Op, probe_zero_dst: &Op) -> bool {
    with_zero_dst(existing) == *probe_zero_dst
}

impl CompiledPlan {
    /// Approximate per-worker scratch memory in bytes required to evaluate this plan.
    pub(super) fn scratch_bytes(&self) -> usize {
        match &self.body {
            PlanBody::Direct(_) => 0,
            PlanBody::Tile(prog) => {
                std::mem::size_of::<TileScratch>()
                    + TILE * (prog.num_f32 * 4 + prog.num_f64 * 8 + prog.num_i64 * 8 + prog.num_i128 * 16 + prog.num_bool)
            }
        }
    }

    /// Attempts to compile `expr` into a fused single-pass plan. Returns `None` for any
    /// unsupported or statically invalid expression so callers fall back to [`Evaluator`].
    pub(super) fn compile(
        expr: &Expr,
        input_names: &[&str],
        input_dtypes: &[DType],
        input_nodata: &[Option<f64>],
        out_type: DataType,
        out_nodata: Option<&Val>,
        total_len: usize,
    ) -> Option<Self> {
        // On 1-pixel rasters, `eval.rs::float_binary` sees `b.len() == 1` even for an array
        // exponent and takes the NumPy scalar power fast path; fall back so 1x1 rasters stay exact.
        if total_len <= 1 {
            return None;
        }
        let mut compiler = Compiler::new(input_names, input_dtypes);
        let compiled = compiler.compile_expr(expr)?;

        let has_mask = input_nodata.iter().any(|nd| nd.is_some());
        let mask_checks: Vec<MaskCheck> = if has_mask && out_nodata.is_some() {
            input_nodata.iter().enumerate().filter_map(|(i, nd)| nd.map(|v| MaskCheck::compile(i, input_dtypes[i], v))).collect()
        } else {
            Vec::new()
        };

        // Handle compile-time constant expressions (no varying inputs).
        // Defense-in-depth: if an expression referencing inputs folded back to a scalar `Const`,
        // fall back to `Evaluator` so array-broadcast dtype promotion rules stay exact.
        if let CompileVal::Const(val) = compiled {
            if uses_any_input(expr, input_names) {
                return None;
            }
            return Self::compile_const(&val, has_mask, mask_checks, out_type, out_nodata, total_len);
        }

        let CompileVal::Reg { dt: result_dt, bank: result_bank, reg: result_reg } = compiled else { unreachable!() };

        // Determine exact nodata blend matching `Plan::eval_chunk`.
        let blend = if has_mask && let Some(nd) = out_nodata {
            let keep_ty = Val::Arr(Arr { dt: DType::I64, data: Data::B(Vec::new()) });
            let res_ty = Val::Arr(Arr { dt: result_dt, data: Data::B(Vec::new()) });
            let dt_kept = result_type(&[&keep_ty, &res_ty]).ok()?;
            let dt_filled = result_type(&[nd, &keep_ty]).ok()?;
            let nd_int = match nd {
                Val::Int(i) => {
                    // Strict range check matching `eval::binary(Mul, nd, &masked)`.
                    let (lo, hi) = dt_filled.range();
                    if dt_filled.is_int() && (*i < lo || *i > hi) {
                        return None;
                    }
                    Some(i64::try_from(*i).ok()?)
                }
                Val::Float(_) => None,
                Val::Arr(_) => return None,
            };
            let nd_f64 = match nd {
                Val::Int(i) => *i as f64,
                Val::Float(f) => *f,
                Val::Arr(_) => return None,
            };
            let dt_final = promote(dt_kept, dt_filled);
            match (dt_kept, dt_final) {
                (DType::I64, DType::I64) => Blend::I64 { nd_i64: nd_int? },
                (DType::I64, DType::F64) => Blend::F64FromI64 { nd_f64 },
                (DType::F64, DType::F64) => Blend::F64FromFloat { nd_f64, nd_int },
                _ => return None,
            }
        } else {
            Blend::None
        };

        // Check if this program qualifies for a zero-tile-copy direct `f32` fast path.
        if let Some(direct) = try_direct_f32(&compiler.ops, result_dt, result_reg, out_type, input_dtypes, input_nodata, out_nodata, blend)
        {
            return Some(Self { out_type, body: PlanBody::Direct(direct) });
        }

        Some(Self {
            out_type,
            body: PlanBody::Tile(TileProgram {
                ops: compiler.ops,
                num_f32: compiler.num_f32,
                num_f64: compiler.num_f64,
                num_i64: compiler.num_i64,
                num_i128: compiler.num_i128,
                num_bool: compiler.num_bool,
                result_reg: RegRef { bank: result_bank, reg: result_reg },
                result_dt,
                mask_checks,
                blend,
            }),
        })
    }

    fn compile_const(
        val: &Val,
        has_mask: bool,
        mask_checks: Vec<MaskCheck>,
        out_type: DataType,
        out_nodata: Option<&Val>,
        total_len: usize,
    ) -> Option<Self> {
        let eval_single = |masked: bool| -> Option<f64> {
            let mut res = val.clone();
            let is_array = matches!(&res, Val::Arr(a) if a.len() == total_len);
            match (has_mask, out_nodata) {
                (true, Some(nd)) => {
                    let keep = Val::Arr(Arr { dt: DType::I64, data: Data::I(vec![(!masked) as i128]) });
                    let m = Val::Arr(Arr { dt: DType::I64, data: Data::I(vec![masked as i128]) });
                    let kept = eval::binary(BinOp::Mul, &keep, &res).ok()?;
                    let filled = eval::binary(BinOp::Mul, nd, &m).ok()?;
                    res = eval::binary(BinOp::Add, &kept, &filled).ok()?;
                }
                _ if !is_array => {
                    let ones = Val::Arr(Arr { dt: DType::F64, data: Data::F(vec![1.0]) });
                    res = eval::binary(BinOp::Mul, &ones, &res).ok()?;
                }
                _ => {}
            }
            let arr = match res {
                Val::Arr(a) if a.dt == DType::F16 => a.cast(DType::F32),
                Val::Arr(a) => a,
                weak => eval::binary(BinOp::Mul, &Val::Arr(Arr { dt: DType::F64, data: Data::F(vec![1.0]) }), &weak).ok()?.into_arr(),
            };
            Some(super::to_output(&arr, out_type, 1)[0])
        };

        let body = if has_mask && out_nodata.is_some() {
            PlanBody::Direct(DirectPlan::ConstMasked {
                unmasked_f64: eval_single(false)?,
                masked_f64: eval_single(true)?,
                checks: mask_checks,
            })
        } else {
            PlanBody::Direct(DirectPlan::ConstFill { val_f64: eval_single(false)? })
        };
        Some(Self { out_type, body })
    }

    /// Evaluates one band (or strip band) in parallel directly into `out_data[band_offset..band_offset + len]`.
    pub(super) fn eval_band_parallel(
        &self,
        inputs: &[InputSlice<'_>],
        out_data: &mut RasterData,
        band_offset: usize,
        len: usize,
        chunk_len: usize,
        max_threads: Option<usize>,
    ) {
        if len == 0 {
            return;
        }
        let step = chunk_len.max(TILE);
        macro_rules! run_typed {
            ($vec:expr, $variant:ident) => {{
                let band_slice = &mut $vec[band_offset..band_offset + len];
                crate::par::with_max_threads(max_threads, || {
                    crate::par::chunks_mut_coarse(band_slice, step, |c, out_chunk| {
                        let start = c * step;
                        let end = start + out_chunk.len();
                        let sub: Vec<InputSlice<'_>> = inputs.iter().map(|s| s.subslice(start, end)).collect();
                        self.eval_chunk(&sub, OutSlice::$variant(out_chunk));
                    });
                });
            }};
        }
        match out_data {
            RasterData::U8(v) => run_typed!(v, U8),
            RasterData::I8(v) => run_typed!(v, I8),
            RasterData::U16(v) => run_typed!(v, U16),
            RasterData::I16(v) => run_typed!(v, I16),
            RasterData::U32(v) => run_typed!(v, U32),
            RasterData::I32(v) => run_typed!(v, I32),
            RasterData::U64(v) => run_typed!(v, U64),
            RasterData::I64(v) => run_typed!(v, I64),
            RasterData::F32(v) => run_typed!(v, F32),
            RasterData::F64(v) => run_typed!(v, F64),
        }
    }

    fn eval_chunk(&self, inputs: &[InputSlice<'_>], mut out: OutSlice<'_>) {
        match &self.body {
            PlanBody::Direct(direct) => eval_direct(direct, inputs, out),
            PlanBody::Tile(prog) => {
                let len = match &out {
                    OutSlice::U8(v) => v.len(),
                    OutSlice::I8(v) => v.len(),
                    OutSlice::U16(v) => v.len(),
                    OutSlice::I16(v) => v.len(),
                    OutSlice::U32(v) => v.len(),
                    OutSlice::I32(v) => v.len(),
                    OutSlice::U64(v) => v.len(),
                    OutSlice::I64(v) => v.len(),
                    OutSlice::F32(v) => v.len(),
                    OutSlice::F64(v) => v.len(),
                };
                let mut scratch = TileScratch::for_program(prog);
                let mut pos = 0;
                while pos < len {
                    let m = (len - pos).min(TILE);
                    eval_tile(prog, inputs, pos, m, &mut scratch, out.reborrow_sub(pos, pos + m), self.out_type);
                    pos += m;
                }
            }
        }
    }
}

/// Detects dominant 1-op `f32 -> f32` expressions that can stream directly from input slices to
/// the output slice without copying into L1 tile registers.
#[allow(clippy::too_many_arguments)]
fn try_direct_f32(
    ops: &[Op],
    result_dt: DType,
    result_reg: usize,
    out_type: DataType,
    input_dtypes: &[DType],
    input_nodata: &[Option<f64>],
    out_nodata: Option<&Val>,
    blend: Blend,
) -> Option<DirectPlan> {
    if out_type != DataType::F32 || result_dt != DType::F32 {
        return None;
    }
    let direct_blend = match blend {
        Blend::None => None,
        Blend::F64FromFloat { nd_f64, nd_int } => Some(DirectBlend { nd_f64, nd_int }),
        _ => return None,
    };
    let mask_f32_for = |idx: usize| -> Option<f32> { input_nodata[idx].filter(|nd| !nd.is_nan()).map(|nd| nd as f32) };
    let only_masked_subset = |allowed: &[usize]| -> bool {
        if direct_blend.is_none() || out_nodata.is_none() {
            return true;
        }
        input_nodata.iter().enumerate().all(|(i, nd)| nd.is_none() || allowed.contains(&i))
    };

    // Pattern 1: LoadF32(a), LoadF32(b), Add/Sub/Mul/Div(0, 1) -> F32
    if ops.len() == 3
        && let Op::LoadF32 { dst: 0, input: ia } = ops[0]
        && let Op::LoadF32 { dst: 1, input: ib } = ops[1]
        && input_dtypes[ia] == DType::F32
        && input_dtypes[ib] == DType::F32
        && only_masked_subset(&[ia, ib])
    {
        let matched = match ops[2] {
            Op::AddF32 { dst, a, b } if dst == result_reg => Some((FastBinOp::Add, a, b)),
            Op::SubF32 { dst, a, b } if dst == result_reg => Some((FastBinOp::Sub, a, b)),
            Op::MulF32 { dst, a, b } if dst == result_reg => Some((FastBinOp::Mul, a, b)),
            Op::DivF32 { dst, a, b } if dst == result_reg => Some((FastBinOp::Div, a, b)),
            _ => None,
        };
        if let Some((op, ra, rb)) = matched {
            let a_input = if ra == 0 { ia } else { ib };
            let b_input = if rb == 0 { ia } else { ib };
            return Some(DirectPlan::BinF32 {
                op,
                a_input,
                b_input,
                mask_a: mask_f32_for(a_input),
                mask_b: mask_f32_for(b_input),
                blend: direct_blend,
            });
        }
    }

    // Pattern 2: LoadF32(a), Add/Sub/Mul/Div(0, 0) (same input twice, CSE'd to 1 load!)
    if ops.len() == 2
        && let Op::LoadF32 { dst: 0, input: ia } = ops[0]
        && input_dtypes[ia] == DType::F32
        && only_masked_subset(&[ia])
    {
        match ops[1] {
            Op::AddF32 { dst, a: 0, b: 0 } if dst == result_reg => {
                let ma = mask_f32_for(ia);
                return Some(DirectPlan::BinF32 {
                    op: FastBinOp::Add,
                    a_input: ia,
                    b_input: ia,
                    mask_a: ma,
                    mask_b: ma,
                    blend: direct_blend,
                });
            }
            Op::SubF32 { dst, a: 0, b: 0 } if dst == result_reg => {
                let ma = mask_f32_for(ia);
                return Some(DirectPlan::BinF32 {
                    op: FastBinOp::Sub,
                    a_input: ia,
                    b_input: ia,
                    mask_a: ma,
                    mask_b: ma,
                    blend: direct_blend,
                });
            }
            Op::MulF32 { dst, a: 0, b: 0 } if dst == result_reg => {
                let ma = mask_f32_for(ia);
                return Some(DirectPlan::BinF32 {
                    op: FastBinOp::Mul,
                    a_input: ia,
                    b_input: ia,
                    mask_a: ma,
                    mask_b: ma,
                    blend: direct_blend,
                });
            }
            Op::DivF32 { dst, a: 0, b: 0 } if dst == result_reg => {
                let ma = mask_f32_for(ia);
                return Some(DirectPlan::BinF32 {
                    op: FastBinOp::Div,
                    a_input: ia,
                    b_input: ia,
                    mask_a: ma,
                    mask_b: ma,
                    blend: direct_blend,
                });
            }
            Op::AddF32C { dst, a: 0, c } if dst == result_reg => {
                return Some(DirectPlan::BinF32Const {
                    op: FastBinOp::Add,
                    a_input: ia,
                    c: c.0,
                    swap: false,
                    mask_a: mask_f32_for(ia),
                    blend: direct_blend,
                });
            }
            Op::SubF32C { dst, a: 0, c } if dst == result_reg => {
                return Some(DirectPlan::BinF32Const {
                    op: FastBinOp::Sub,
                    a_input: ia,
                    c: c.0,
                    swap: false,
                    mask_a: mask_f32_for(ia),
                    blend: direct_blend,
                });
            }
            Op::CSubF32 { dst, c, b: 0 } if dst == result_reg => {
                return Some(DirectPlan::BinF32Const {
                    op: FastBinOp::Sub,
                    a_input: ia,
                    c: c.0,
                    swap: true,
                    mask_a: mask_f32_for(ia),
                    blend: direct_blend,
                });
            }
            Op::MulF32C { dst, a: 0, c } if dst == result_reg => {
                return Some(DirectPlan::BinF32Const {
                    op: FastBinOp::Mul,
                    a_input: ia,
                    c: c.0,
                    swap: false,
                    mask_a: mask_f32_for(ia),
                    blend: direct_blend,
                });
            }
            Op::DivF32C { dst, a: 0, c } if dst == result_reg => {
                return Some(DirectPlan::BinF32Const {
                    op: FastBinOp::Div,
                    a_input: ia,
                    c: c.0,
                    swap: false,
                    mask_a: mask_f32_for(ia),
                    blend: direct_blend,
                });
            }
            Op::CDivF32 { dst, c, b: 0 } if dst == result_reg => {
                return Some(DirectPlan::BinF32Const {
                    op: FastBinOp::Div,
                    a_input: ia,
                    c: c.0,
                    swap: true,
                    mask_a: mask_f32_for(ia),
                    blend: direct_blend,
                });
            }
            _ => {}
        }
    }
    None
}

#[inline]
fn apply_direct_blend_f32(res: f32, masked: bool, b: DirectBlend) -> f32 {
    let keep = if masked { 0.0f64 } else { 1.0f64 };
    let kept = keep * (res as f64);
    let filled = match b.nd_int {
        Some(ni) => (if masked { ni } else { 0 }) as f64,
        None => b.nd_f64 * (if masked { 1.0f64 } else { 0.0f64 }),
    };
    (kept + filled) as f32
}

fn eval_direct(plan: &DirectPlan, inputs: &[InputSlice<'_>], out: OutSlice<'_>) {
    match plan {
        DirectPlan::ConstFill { val_f64 } => {
            let v = *val_f64;
            match out {
                OutSlice::U8(o) => o.fill(v as u8),
                OutSlice::I8(o) => o.fill(v as i8),
                OutSlice::U16(o) => o.fill(v as u16),
                OutSlice::I16(o) => o.fill(v as i16),
                OutSlice::U32(o) => o.fill(v as u32),
                OutSlice::I32(o) => o.fill(v as i32),
                OutSlice::U64(o) => o.fill(v as u64),
                OutSlice::I64(o) => o.fill(v as i64),
                OutSlice::F32(o) => o.fill(v as f32),
                OutSlice::F64(o) => o.fill(v),
            }
        }
        DirectPlan::ConstMasked { unmasked_f64, masked_f64, checks } => {
            let mut mask_buf = [false; TILE];
            macro_rules! fill_masked {
                ($o:expr, $t:ty) => {{
                    let u = *unmasked_f64 as $t;
                    let mval = *masked_f64 as $t;
                    let mut pos = 0;
                    while pos < $o.len() {
                        let m = ($o.len() - pos).min(TILE);
                        compute_mask(checks, inputs, pos, m, &mut mask_buf);
                        for (dst, &flag) in $o[pos..pos + m].iter_mut().zip(&mask_buf[..m]) {
                            *dst = if flag { mval } else { u };
                        }
                        pos += m;
                    }
                }};
            }
            match out {
                OutSlice::U8(o) => fill_masked!(o, u8),
                OutSlice::I8(o) => fill_masked!(o, i8),
                OutSlice::U16(o) => fill_masked!(o, u16),
                OutSlice::I16(o) => fill_masked!(o, i16),
                OutSlice::U32(o) => fill_masked!(o, u32),
                OutSlice::I32(o) => fill_masked!(o, i32),
                OutSlice::U64(o) => fill_masked!(o, u64),
                OutSlice::I64(o) => fill_masked!(o, i64),
                OutSlice::F32(o) => fill_masked!(o, f32),
                OutSlice::F64(o) => fill_masked!(o, f64),
            }
        }
        DirectPlan::BinF32 { op, a_input, b_input, mask_a, mask_b, blend } => {
            let OutSlice::F32(out) = out else { unreachable!() };
            let InputSlice::F32(a) = inputs[*a_input] else { unreachable!() };
            let InputSlice::F32(b) = inputs[*b_input] else { unreachable!() };
            macro_rules! loop_bin {
                ($calc:expr) => {
                    match (*blend, *mask_a, *mask_b) {
                        (None, _, _) => {
                            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                                *o = $calc(x, y);
                            }
                        }
                        (Some(bl), Some(na), Some(nb)) => {
                            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                                *o = apply_direct_blend_f32($calc(x, y), (x == na) | (y == nb), bl);
                            }
                        }
                        (Some(bl), Some(na), None) => {
                            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                                *o = apply_direct_blend_f32($calc(x, y), x == na, bl);
                            }
                        }
                        (Some(bl), None, Some(nb)) => {
                            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                                *o = apply_direct_blend_f32($calc(x, y), y == nb, bl);
                            }
                        }
                        (Some(bl), None, None) => {
                            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                                *o = apply_direct_blend_f32($calc(x, y), false, bl);
                            }
                        }
                    }
                };
            }
            match op {
                FastBinOp::Add => loop_bin!(|x: f32, y: f32| x + y),
                FastBinOp::Sub => loop_bin!(|x: f32, y: f32| x - y),
                FastBinOp::Mul => loop_bin!(|x: f32, y: f32| x * y),
                FastBinOp::Div => loop_bin!(|x: f32, y: f32| x / y),
            }
        }
        DirectPlan::BinF32Const { op, a_input, c, swap, mask_a, blend } => {
            let OutSlice::F32(out) = out else { unreachable!() };
            let InputSlice::F32(a) = inputs[*a_input] else { unreachable!() };
            let c = *c;
            macro_rules! loop_c {
                ($calc:expr) => {
                    match (*blend, *mask_a) {
                        (None, _) => {
                            for (o, &x) in out.iter_mut().zip(a) {
                                *o = $calc(x);
                            }
                        }
                        (Some(bl), Some(na)) => {
                            for (o, &x) in out.iter_mut().zip(a) {
                                *o = apply_direct_blend_f32($calc(x), x == na, bl);
                            }
                        }
                        (Some(bl), None) => {
                            for (o, &x) in out.iter_mut().zip(a) {
                                *o = apply_direct_blend_f32($calc(x), false, bl);
                            }
                        }
                    }
                };
            }
            match (*op, *swap) {
                (FastBinOp::Add, _) => loop_c!(|x: f32| x + c),
                (FastBinOp::Sub, false) => loop_c!(|x: f32| x - c),
                (FastBinOp::Sub, true) => loop_c!(|x: f32| c - x),
                (FastBinOp::Mul, _) => loop_c!(|x: f32| x * c),
                (FastBinOp::Div, false) => loop_c!(|x: f32| x / c),
                (FastBinOp::Div, true) => loop_c!(|x: f32| c / x),
            }
        }
    }
}

fn compute_mask(checks: &[MaskCheck], inputs: &[InputSlice<'_>], pos: usize, m: usize, mask_buf: &mut [bool; TILE]) {
    mask_buf[..m].fill(false);
    for chk in checks {
        match (chk.kind, inputs[chk.input]) {
            (MaskKind::Never, _) => {}
            (MaskKind::F32(nd), InputSlice::F32(v)) => {
                for (dst, &x) in mask_buf[..m].iter_mut().zip(&v[pos..pos + m]) {
                    *dst |= x == nd;
                }
            }
            (MaskKind::F64(nd), InputSlice::F64(v)) => {
                for (dst, &x) in mask_buf[..m].iter_mut().zip(&v[pos..pos + m]) {
                    *dst |= x == nd;
                }
            }
            (MaskKind::IntEq(nd), InputSlice::U8(v)) => {
                let nd = nd as u8;
                for (dst, &x) in mask_buf[..m].iter_mut().zip(&v[pos..pos + m]) {
                    *dst |= x == nd;
                }
            }
            (MaskKind::IntEq(nd), InputSlice::I8(v)) => {
                let nd = nd as i8;
                for (dst, &x) in mask_buf[..m].iter_mut().zip(&v[pos..pos + m]) {
                    *dst |= x == nd;
                }
            }
            (MaskKind::IntEq(nd), InputSlice::U16(v)) => {
                let nd = nd as u16;
                for (dst, &x) in mask_buf[..m].iter_mut().zip(&v[pos..pos + m]) {
                    *dst |= x == nd;
                }
            }
            (MaskKind::IntEq(nd), InputSlice::I16(v)) => {
                let nd = nd as i16;
                for (dst, &x) in mask_buf[..m].iter_mut().zip(&v[pos..pos + m]) {
                    *dst |= x == nd;
                }
            }
            (MaskKind::IntEq(nd), InputSlice::U32(v)) => {
                let nd = nd as u32;
                for (dst, &x) in mask_buf[..m].iter_mut().zip(&v[pos..pos + m]) {
                    *dst |= x == nd;
                }
            }
            (MaskKind::IntEq(nd), InputSlice::I32(v)) => {
                let nd = nd as i32;
                for (dst, &x) in mask_buf[..m].iter_mut().zip(&v[pos..pos + m]) {
                    *dst |= x == nd;
                }
            }
            (MaskKind::IntAsF64(nd), InputSlice::U64(v)) => {
                for (dst, &x) in mask_buf[..m].iter_mut().zip(&v[pos..pos + m]) {
                    *dst |= (x as f64) == nd;
                }
            }
            (MaskKind::IntAsF64(nd), InputSlice::I64(v)) => {
                for (dst, &x) in mask_buf[..m].iter_mut().zip(&v[pos..pos + m]) {
                    *dst |= (x as f64) == nd;
                }
            }
            _ => unreachable!("mask kind matches input dtype"),
        }
    }
}

#[inline]
fn swap_cmp(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
        CmpOp::Eq => CmpOp::Eq,
        CmpOp::Ne => CmpOp::Ne,
    }
}

#[inline]
fn cmp_ord(op: CmpOp, o: std::cmp::Ordering) -> bool {
    match op {
        CmpOp::Lt => o.is_lt(),
        CmpOp::Le => o.is_le(),
        CmpOp::Gt => o.is_gt(),
        CmpOp::Ge => o.is_ge(),
        CmpOp::Eq => o.is_eq(),
        CmpOp::Ne => o.is_ne(),
    }
}

#[inline]
fn cmp_f32(op: CmpOp, a: f32, b: f32) -> bool {
    match op {
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
    }
}

#[inline]
fn cmp_f64(op: CmpOp, a: f64, b: f64) -> bool {
    match op {
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
    }
}

#[inline]
fn wrap_i64(v: i64, dt: DType) -> i64 {
    match dt {
        DType::Bool => (v != 0) as i64,
        DType::U8 => v as u8 as i64,
        DType::I8 => v as i8 as i64,
        DType::U16 => v as u16 as i64,
        DType::I16 => v as i16 as i64,
        DType::U32 => v as u32 as i64,
        DType::I32 => v as i32 as i64,
        _ => v,
    }
}

#[inline]
fn eval_ibin_i64(op: IntBinOp, x: i64, y: i64, dt: DType) -> i64 {
    let r = match op {
        IntBinOp::Add => x.wrapping_add(y),
        IntBinOp::Sub => x.wrapping_sub(y),
        IntBinOp::Mul => x.wrapping_mul(y),
        IntBinOp::FloorDiv => {
            if y == 0 {
                0
            } else if x == i64::MIN && y == -1 {
                i64::MIN
            } else {
                let q = x / y;
                if x % y != 0 && ((x < 0) != (y < 0)) { q - 1 } else { q }
            }
        }
        IntBinOp::Mod => {
            if y == 0 || (x == i64::MIN && y == -1) {
                0
            } else {
                let r = x % y;
                if r != 0 && ((r < 0) != (y < 0)) { r + y } else { r }
            }
        }
        IntBinOp::Fmod => {
            if y == 0 || (x == i64::MIN && y == -1) {
                0
            } else {
                x % y
            }
        }
        IntBinOp::Pow => int_pow(x as i128, y as i128) as i64,
        IntBinOp::And => x & y,
        IntBinOp::Or => x | y,
        IntBinOp::Xor => x ^ y,
        IntBinOp::Min => x.min(y),
        IntBinOp::Max => x.max(y),
    };
    wrap_i64(r, dt)
}

#[inline]
fn eval_ibin_i128(op: IntBinOp, x: i128, y: i128) -> i128 {
    let r = match op {
        IntBinOp::Add => x.wrapping_add(y),
        IntBinOp::Sub => x.wrapping_sub(y),
        IntBinOp::Mul => x.wrapping_mul(y),
        IntBinOp::FloorDiv => {
            if y == 0 {
                0
            } else {
                let q = x / y;
                if x % y != 0 && ((x < 0) != (y < 0)) { q - 1 } else { q }
            }
        }
        IntBinOp::Mod => {
            if y == 0 {
                0
            } else {
                let r = x % y;
                if r != 0 && ((r < 0) != (y < 0)) { r + y } else { r }
            }
        }
        IntBinOp::Fmod => {
            if y == 0 {
                0
            } else {
                x % y
            }
        }
        IntBinOp::Pow => int_pow(x, y),
        IntBinOp::And => x & y,
        IntBinOp::Or => x | y,
        IntBinOp::Xor => x ^ y,
        IntBinOp::Min => x.min(y),
        IntBinOp::Max => x.max(y),
    };
    wrap(r, DType::U64)
}

#[inline]
fn round_decimals_f64(x: f64, decimals: i32, dt: DType) -> f64 {
    let f = round_float(10f64.powi(decimals.unsigned_abs() as i32), dt);
    let y = if decimals > 0 { round_float(x * f, dt) } else { round_float(x / f, dt) };
    let y = y.round_ties_even();
    let res = if decimals > 0 { y / f } else { y * f };
    round_float(res, dt)
}

fn eval_tile(
    prog: &TileProgram,
    inputs: &[InputSlice<'_>],
    pos: usize,
    m: usize,
    s: &mut TileScratch,
    out: OutSlice<'_>,
    out_type: DataType,
) {
    for op in &prog.ops {
        match *op {
            Op::LoadF32 { dst, input } => {
                let InputSlice::F32(src) = inputs[input] else { unreachable!() };
                for (o, &x) in s.f32_regs[dst][..m].iter_mut().zip(&src[pos..pos + m]) {
                    // Match `Evaluator`'s `f32 -> f64` widening (`cvtss2sd`) which quiets
                    // signaling NaNs while preserving finite values, `-0.0`, infinities, and qNaNs.
                    *o = if x.is_nan() { f32::from_bits(x.to_bits() | 0x0040_0000) } else { x };
                }
            }
            Op::LoadF64 { dst, input } => {
                let InputSlice::F64(src) = inputs[input] else { unreachable!() };
                s.f64_regs[dst][..m].copy_from_slice(&src[pos..pos + m]);
            }
            Op::LoadI64 { dst, input } => {
                let d = &mut s.i64_regs[dst][..m];
                match inputs[input] {
                    InputSlice::U8(v) => {
                        for (o, &x) in d.iter_mut().zip(&v[pos..pos + m]) {
                            *o = x as i64;
                        }
                    }
                    InputSlice::I8(v) => {
                        for (o, &x) in d.iter_mut().zip(&v[pos..pos + m]) {
                            *o = x as i64;
                        }
                    }
                    InputSlice::U16(v) => {
                        for (o, &x) in d.iter_mut().zip(&v[pos..pos + m]) {
                            *o = x as i64;
                        }
                    }
                    InputSlice::I16(v) => {
                        for (o, &x) in d.iter_mut().zip(&v[pos..pos + m]) {
                            *o = x as i64;
                        }
                    }
                    InputSlice::U32(v) => {
                        for (o, &x) in d.iter_mut().zip(&v[pos..pos + m]) {
                            *o = x as i64;
                        }
                    }
                    InputSlice::I32(v) => {
                        for (o, &x) in d.iter_mut().zip(&v[pos..pos + m]) {
                            *o = x as i64;
                        }
                    }
                    InputSlice::I64(v) => d.copy_from_slice(&v[pos..pos + m]),
                    _ => unreachable!(),
                }
            }
            Op::LoadI128 { dst, input } => {
                let InputSlice::U64(v) = inputs[input] else { unreachable!() };
                for (o, &x) in s.i128_regs[dst][..m].iter_mut().zip(&v[pos..pos + m]) {
                    *o = x as i128;
                }
            }

            // Casts
            Op::CastToBool { dst, src } => match src.bank {
                Bank::Bool => {
                    let (prev, rest) = s.b_regs.split_at_mut(dst);
                    rest[0][..m].copy_from_slice(&prev[src.reg][..m]);
                }
                Bank::I64 => {
                    for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.i64_regs[src.reg][..m]) {
                        *o = x != 0;
                    }
                }
                Bank::I128 => {
                    for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.i128_regs[src.reg][..m]) {
                        *o = x != 0;
                    }
                }
                Bank::F32 => {
                    for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.f32_regs[src.reg][..m]) {
                        *o = x != 0.0;
                    }
                }
                Bank::F64 => {
                    for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.f64_regs[src.reg][..m]) {
                        *o = x != 0.0;
                    }
                }
            },
            Op::CastToF32 { dst, src } => match src.bank {
                Bank::F32 => {
                    let (prev, rest) = s.f32_regs.split_at_mut(dst);
                    rest[0][..m].copy_from_slice(&prev[src.reg][..m]);
                }
                Bank::F64 => {
                    for (o, &x) in s.f32_regs[dst][..m].iter_mut().zip(&s.f64_regs[src.reg][..m]) {
                        *o = x as f32;
                    }
                }
                Bank::I64 => {
                    for (o, &x) in s.f32_regs[dst][..m].iter_mut().zip(&s.i64_regs[src.reg][..m]) {
                        *o = (x as f64) as f32;
                    }
                }
                Bank::I128 => {
                    for (o, &x) in s.f32_regs[dst][..m].iter_mut().zip(&s.i128_regs[src.reg][..m]) {
                        *o = (x as f64) as f32;
                    }
                }
                Bank::Bool => {
                    for (o, &x) in s.f32_regs[dst][..m].iter_mut().zip(&s.b_regs[src.reg][..m]) {
                        *o = (x as u8) as f32;
                    }
                }
            },
            Op::CastToF64 { dst, src } => match src.bank {
                Bank::F64 => {
                    let (prev, rest) = s.f64_regs.split_at_mut(dst);
                    rest[0][..m].copy_from_slice(&prev[src.reg][..m]);
                }
                Bank::F32 => {
                    for (o, &x) in s.f64_regs[dst][..m].iter_mut().zip(&s.f32_regs[src.reg][..m]) {
                        *o = x as f64;
                    }
                }
                Bank::I64 => {
                    for (o, &x) in s.f64_regs[dst][..m].iter_mut().zip(&s.i64_regs[src.reg][..m]) {
                        *o = x as f64;
                    }
                }
                Bank::I128 => {
                    for (o, &x) in s.f64_regs[dst][..m].iter_mut().zip(&s.i128_regs[src.reg][..m]) {
                        *o = x as f64;
                    }
                }
                Bank::Bool => {
                    for (o, &x) in s.f64_regs[dst][..m].iter_mut().zip(&s.b_regs[src.reg][..m]) {
                        *o = (x as u8) as f64;
                    }
                }
            },
            Op::CastToI64 { dst, src, target_dt } => match src.bank {
                Bank::I64 => {
                    let (prev, rest) = s.i64_regs.split_at_mut(dst);
                    for (o, &x) in rest[0][..m].iter_mut().zip(&prev[src.reg][..m]) {
                        *o = wrap_i64(x, target_dt);
                    }
                }
                Bank::I128 => {
                    for (o, &x) in s.i64_regs[dst][..m].iter_mut().zip(&s.i128_regs[src.reg][..m]) {
                        *o = wrap(x, target_dt) as i64;
                    }
                }
                Bank::Bool => {
                    for (o, &x) in s.i64_regs[dst][..m].iter_mut().zip(&s.b_regs[src.reg][..m]) {
                        *o = x as i64;
                    }
                }
                Bank::F32 => {
                    for (o, &x) in s.i64_regs[dst][..m].iter_mut().zip(&s.f32_regs[src.reg][..m]) {
                        *o = wrap(float_to_int(x as f64, target_dt), target_dt) as i64;
                    }
                }
                Bank::F64 => {
                    for (o, &x) in s.i64_regs[dst][..m].iter_mut().zip(&s.f64_regs[src.reg][..m]) {
                        *o = wrap(float_to_int(x, target_dt), target_dt) as i64;
                    }
                }
            },
            Op::CastToI128 { dst, src } => match src.bank {
                Bank::I128 => {
                    let (prev, rest) = s.i128_regs.split_at_mut(dst);
                    rest[0][..m].copy_from_slice(&prev[src.reg][..m]);
                }
                Bank::I64 => {
                    for (o, &x) in s.i128_regs[dst][..m].iter_mut().zip(&s.i64_regs[src.reg][..m]) {
                        *o = wrap(x as i128, DType::U64);
                    }
                }
                Bank::Bool => {
                    for (o, &x) in s.i128_regs[dst][..m].iter_mut().zip(&s.b_regs[src.reg][..m]) {
                        *o = x as i128;
                    }
                }
                Bank::F32 => {
                    for (o, &x) in s.i128_regs[dst][..m].iter_mut().zip(&s.f32_regs[src.reg][..m]) {
                        *o = wrap(float_to_int(x as f64, DType::U64), DType::U64);
                    }
                }
                Bank::F64 => {
                    for (o, &x) in s.i128_regs[dst][..m].iter_mut().zip(&s.f64_regs[src.reg][..m]) {
                        *o = wrap(float_to_int(x, DType::U64), DType::U64);
                    }
                }
            },

            // f32 ops
            Op::AddF32 { dst, a, b } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = x + y;
                }
            }
            Op::AddF32C { dst, a, c } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x + c;
                }
            }
            Op::SubF32 { dst, a, b } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = x - y;
                }
            }
            Op::SubF32C { dst, a, c } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x - c;
                }
            }
            Op::CSubF32 { dst, c, b } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &y) in rest[0][..m].iter_mut().zip(&prev[b][..m]) {
                    *o = c - y;
                }
            }
            Op::MulF32 { dst, a, b } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = x * y;
                }
            }
            Op::MulF32C { dst, a, c } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x * c;
                }
            }
            Op::DivF32 { dst, a, b } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = x / y;
                }
            }
            Op::DivF32C { dst, a, c } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x / c;
                }
            }
            Op::CDivF32 { dst, c, b } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &y) in rest[0][..m].iter_mut().zip(&prev[b][..m]) {
                    *o = c / y;
                }
            }
            Op::FbinF32 { dst, op, a, b } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = fbin_t::<f32>(op, x, y);
                }
            }
            Op::FbinF32C { dst, op, a, c } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = fbin_t::<f32>(op, x, c);
                }
            }
            Op::CFbinF32 { dst, op, c, b } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &y) in rest[0][..m].iter_mut().zip(&prev[b][..m]) {
                    *o = fbin_t::<f32>(op, c, y);
                }
            }
            Op::PowHalfF32 { dst, a } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = (x as f64).sqrt() as f32;
                }
            }
            Op::NegF32 { dst, a } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = -x;
                }
            }
            Op::AbsF32 { dst, a } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x.abs();
                }
            }
            Op::UnaryMathF32 { dst, op, a } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = op.apply_f32(x);
                }
            }
            Op::RoundF32 { dst, a, decimals } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = round_decimals_f64(x as f64, decimals, DType::F32) as f32;
                }
            }

            // f64 ops
            Op::AddF64 { dst, a, b } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = x + y;
                }
            }
            Op::AddF64C { dst, a, c } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x + c;
                }
            }
            Op::SubF64 { dst, a, b } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = x - y;
                }
            }
            Op::SubF64C { dst, a, c } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x - c;
                }
            }
            Op::CSubF64 { dst, c, b } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &y) in rest[0][..m].iter_mut().zip(&prev[b][..m]) {
                    *o = c - y;
                }
            }
            Op::MulF64 { dst, a, b } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = x * y;
                }
            }
            Op::MulF64C { dst, a, c } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x * c;
                }
            }
            Op::DivF64 { dst, a, b } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = x / y;
                }
            }
            Op::DivF64C { dst, a, c } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x / c;
                }
            }
            Op::CDivF64 { dst, c, b } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &y) in rest[0][..m].iter_mut().zip(&prev[b][..m]) {
                    *o = c / y;
                }
            }
            Op::FbinF64 { dst, op, a, b } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = fbin_t::<f64>(op, x, y);
                }
            }
            Op::FbinF64C { dst, op, a, c } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = fbin_t::<f64>(op, x, c);
                }
            }
            Op::CFbinF64 { dst, op, c, b } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                let c = c.0;
                for (o, &y) in rest[0][..m].iter_mut().zip(&prev[b][..m]) {
                    *o = fbin_t::<f64>(op, c, y);
                }
            }
            Op::PowHalfF64 { dst, a } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x.sqrt();
                }
            }
            Op::NegF64 { dst, a } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = -x;
                }
            }
            Op::AbsF64 { dst, a } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x.abs();
                }
            }
            Op::UnaryMathF64 { dst, op, a } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = op.apply_f64(x);
                }
            }
            Op::RoundF64 { dst, a, decimals } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = round_decimals_f64(x, decimals, DType::F64);
                }
            }

            // i64 ops
            Op::IbinI64 { dst, op, a, b, dt } => {
                let (prev, rest) = s.i64_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = eval_ibin_i64(op, x, y, dt);
                }
            }
            Op::IbinI64C { dst, op, a, c, dt } => {
                let (prev, rest) = s.i64_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = eval_ibin_i64(op, x, c, dt);
                }
            }
            Op::CIbinI64 { dst, op, c, b, dt } => {
                let (prev, rest) = s.i64_regs.split_at_mut(dst);
                for (o, &y) in rest[0][..m].iter_mut().zip(&prev[b][..m]) {
                    *o = eval_ibin_i64(op, c, y, dt);
                }
            }
            Op::NegI64 { dst, a, dt } => {
                let (prev, rest) = s.i64_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = wrap_i64(x.wrapping_neg(), dt);
                }
            }
            Op::InvertI64 { dst, a, dt } => {
                let (prev, rest) = s.i64_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = wrap_i64(!x, dt);
                }
            }
            Op::AbsI64 { dst, a, dt } => {
                let (prev, rest) = s.i64_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = wrap_i64(x.wrapping_abs(), dt);
                }
            }
            Op::SignI64 { dst, a } => {
                let (prev, rest) = s.i64_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x.signum();
                }
            }

            // i128 ops (U64)
            Op::IbinI128 { dst, op, a, b } => {
                let (prev, rest) = s.i128_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = eval_ibin_i128(op, x, y);
                }
            }
            Op::IbinI128C { dst, op, a, c } => {
                let (prev, rest) = s.i128_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = eval_ibin_i128(op, x, c);
                }
            }
            Op::CIbinI128 { dst, op, c, b } => {
                let (prev, rest) = s.i128_regs.split_at_mut(dst);
                for (o, &y) in rest[0][..m].iter_mut().zip(&prev[b][..m]) {
                    *o = eval_ibin_i128(op, c, y);
                }
            }
            Op::NegI128 { dst, a } => {
                let (prev, rest) = s.i128_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = wrap(-x, DType::U64);
                }
            }
            Op::InvertI128 { dst, a } => {
                let (prev, rest) = s.i128_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = wrap(!x, DType::U64);
                }
            }
            Op::AbsI128 { dst, a } => {
                let (prev, rest) = s.i128_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = wrap(x.abs(), DType::U64);
                }
            }
            Op::SignI128 { dst, a } => {
                let (prev, rest) = s.i128_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = x.signum();
                }
            }

            // Bool ops
            Op::BoolBin { dst, op, a, b } => {
                let (prev, rest) = s.b_regs.split_at_mut(dst);
                match op {
                    BoolBinOp::And => {
                        for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                            *o = x & y;
                        }
                    }
                    BoolBinOp::Or => {
                        for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                            *o = x | y;
                        }
                    }
                    BoolBinOp::Xor => {
                        for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                            *o = x ^ y;
                        }
                    }
                }
            }
            Op::NotBool { dst, a } => {
                let (prev, rest) = s.b_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = !x;
                }
            }

            // Comparisons
            Op::CmpF32 { dst, op, a, b } => {
                for ((o, &x), &y) in s.b_regs[dst][..m].iter_mut().zip(&s.f32_regs[a][..m]).zip(&s.f32_regs[b][..m]) {
                    *o = cmp_f32(op, x, y);
                }
            }
            Op::CmpF32C { dst, op, a, c } => {
                let c = c.0;
                for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.f32_regs[a][..m]) {
                    *o = cmp_f32(op, x, c);
                }
            }
            Op::CmpF64 { dst, op, a, b } => {
                for ((o, &x), &y) in s.b_regs[dst][..m].iter_mut().zip(&s.f64_regs[a][..m]).zip(&s.f64_regs[b][..m]) {
                    *o = cmp_f64(op, x, y);
                }
            }
            Op::CmpF64C { dst, op, a, c } => {
                let c = c.0;
                for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.f64_regs[a][..m]) {
                    *o = cmp_f64(op, x, c);
                }
            }
            Op::CmpI64 { dst, op, a, b } => {
                for ((o, &x), &y) in s.b_regs[dst][..m].iter_mut().zip(&s.i64_regs[a][..m]).zip(&s.i64_regs[b][..m]) {
                    *o = cmp_ord(op, x.cmp(&y));
                }
            }
            Op::CmpI64C { dst, op, a, c } => {
                if let Ok(c64) = i64::try_from(c) {
                    for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.i64_regs[a][..m]) {
                        *o = cmp_ord(op, x.cmp(&c64));
                    }
                } else {
                    let ord = if c > i64::MAX as i128 { std::cmp::Ordering::Less } else { std::cmp::Ordering::Greater };
                    s.b_regs[dst][..m].fill(cmp_ord(op, ord));
                }
            }
            Op::CmpI128 { dst, op, a, b } => {
                for ((o, &x), &y) in s.b_regs[dst][..m].iter_mut().zip(&s.i128_regs[a][..m]).zip(&s.i128_regs[b][..m]) {
                    *o = cmp_ord(op, x.cmp(&y));
                }
            }
            Op::CmpI128C { dst, op, a, c } => {
                for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.i128_regs[a][..m]) {
                    *o = cmp_ord(op, x.cmp(&c));
                }
            }
            Op::CmpBool { dst, op, a, b } => {
                let (prev, rest) = s.b_regs.split_at_mut(dst);
                for ((o, &x), &y) in rest[0][..m].iter_mut().zip(&prev[a][..m]).zip(&prev[b][..m]) {
                    *o = cmp_ord(op, x.cmp(&y));
                }
            }
            Op::CmpBoolC { dst, op, a, c } => {
                let (prev, rest) = s.b_regs.split_at_mut(dst);
                for (o, &x) in rest[0][..m].iter_mut().zip(&prev[a][..m]) {
                    *o = cmp_ord(op, x.cmp(&c));
                }
            }
            Op::FloatPredF32 { dst, pred, a } => {
                for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.f32_regs[a][..m]) {
                    *o = match pred {
                        FloatPred::IsNan => x.is_nan(),
                        FloatPred::IsInf => x.is_infinite(),
                        FloatPred::IsFinite => x.is_finite(),
                        FloatPred::Signbit => x.is_sign_negative(),
                    };
                }
            }
            Op::FloatPredF64 { dst, pred, a } => {
                for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.f64_regs[a][..m]) {
                    *o = match pred {
                        FloatPred::IsNan => x.is_nan(),
                        FloatPred::IsInf => x.is_infinite(),
                        FloatPred::IsFinite => x.is_finite(),
                        FloatPred::Signbit => x.is_sign_negative(),
                    };
                }
            }
            Op::SignbitI64 { dst, a } => {
                for (o, &x) in s.b_regs[dst][..m].iter_mut().zip(&s.i64_regs[a][..m]) {
                    *o = x < 0;
                }
            }
            Op::SplatBool { dst, val } => {
                s.b_regs[dst][..m].fill(val);
            }

            // Selections
            Op::WhereF32 { dst, cond, t, f } => {
                let (prev, rest) = s.f32_regs.split_at_mut(dst);
                let out_r = &mut rest[0][..m];
                let c_r = &s.b_regs[cond][..m];
                match (t, f) {
                    (F32Src::Reg(tr), F32Src::Reg(fr)) => {
                        for (((o, &c), &tv), &fv) in out_r.iter_mut().zip(c_r).zip(&prev[tr][..m]).zip(&prev[fr][..m]) {
                            *o = if c { tv } else { fv };
                        }
                    }
                    (F32Src::Reg(tr), F32Src::Const(fc)) => {
                        for ((o, &c), &tv) in out_r.iter_mut().zip(c_r).zip(&prev[tr][..m]) {
                            *o = if c { tv } else { fc };
                        }
                    }
                    (F32Src::Const(tc), F32Src::Reg(fr)) => {
                        for ((o, &c), &fv) in out_r.iter_mut().zip(c_r).zip(&prev[fr][..m]) {
                            *o = if c { tc } else { fv };
                        }
                    }
                    (F32Src::Const(tc), F32Src::Const(fc)) => {
                        for (o, &c) in out_r.iter_mut().zip(c_r) {
                            *o = if c { tc } else { fc };
                        }
                    }
                }
            }
            Op::WhereF64 { dst, cond, t, f } => {
                let (prev, rest) = s.f64_regs.split_at_mut(dst);
                let out_r = &mut rest[0][..m];
                let c_r = &s.b_regs[cond][..m];
                match (t, f) {
                    (F64Src::Reg(tr), F64Src::Reg(fr)) => {
                        for (((o, &c), &tv), &fv) in out_r.iter_mut().zip(c_r).zip(&prev[tr][..m]).zip(&prev[fr][..m]) {
                            *o = if c { tv } else { fv };
                        }
                    }
                    (F64Src::Reg(tr), F64Src::Const(fc)) => {
                        for ((o, &c), &tv) in out_r.iter_mut().zip(c_r).zip(&prev[tr][..m]) {
                            *o = if c { tv } else { fc };
                        }
                    }
                    (F64Src::Const(tc), F64Src::Reg(fr)) => {
                        for ((o, &c), &fv) in out_r.iter_mut().zip(c_r).zip(&prev[fr][..m]) {
                            *o = if c { tc } else { fv };
                        }
                    }
                    (F64Src::Const(tc), F64Src::Const(fc)) => {
                        for (o, &c) in out_r.iter_mut().zip(c_r) {
                            *o = if c { tc } else { fc };
                        }
                    }
                }
            }
            Op::WhereI64 { dst, cond, t, f } => {
                let (prev, rest) = s.i64_regs.split_at_mut(dst);
                let out_r = &mut rest[0][..m];
                let c_r = &s.b_regs[cond][..m];
                match (t, f) {
                    (I64Src::Reg(tr), I64Src::Reg(fr)) => {
                        for (((o, &c), &tv), &fv) in out_r.iter_mut().zip(c_r).zip(&prev[tr][..m]).zip(&prev[fr][..m]) {
                            *o = if c { tv } else { fv };
                        }
                    }
                    (I64Src::Reg(tr), I64Src::Const(fc)) => {
                        for ((o, &c), &tv) in out_r.iter_mut().zip(c_r).zip(&prev[tr][..m]) {
                            *o = if c { tv } else { fc };
                        }
                    }
                    (I64Src::Const(tc), I64Src::Reg(fr)) => {
                        for ((o, &c), &fv) in out_r.iter_mut().zip(c_r).zip(&prev[fr][..m]) {
                            *o = if c { tc } else { fv };
                        }
                    }
                    (I64Src::Const(tc), I64Src::Const(fc)) => {
                        for (o, &c) in out_r.iter_mut().zip(c_r) {
                            *o = if c { tc } else { fc };
                        }
                    }
                }
            }
            Op::WhereI128 { dst, cond, t, f } => {
                let (prev, rest) = s.i128_regs.split_at_mut(dst);
                let out_r = &mut rest[0][..m];
                let c_r = &s.b_regs[cond][..m];
                match (t, f) {
                    (I128Src::Reg(tr), I128Src::Reg(fr)) => {
                        for (((o, &c), &tv), &fv) in out_r.iter_mut().zip(c_r).zip(&prev[tr][..m]).zip(&prev[fr][..m]) {
                            *o = if c { tv } else { fv };
                        }
                    }
                    (I128Src::Reg(tr), I128Src::Const(fc)) => {
                        for ((o, &c), &tv) in out_r.iter_mut().zip(c_r).zip(&prev[tr][..m]) {
                            *o = if c { tv } else { fc };
                        }
                    }
                    (I128Src::Const(tc), I128Src::Reg(fr)) => {
                        for ((o, &c), &fv) in out_r.iter_mut().zip(c_r).zip(&prev[fr][..m]) {
                            *o = if c { tc } else { fv };
                        }
                    }
                    (I128Src::Const(tc), I128Src::Const(fc)) => {
                        for (o, &c) in out_r.iter_mut().zip(c_r) {
                            *o = if c { tc } else { fc };
                        }
                    }
                }
            }
            Op::WhereBool { dst, cond, t, f } => {
                let (prev, rest) = s.b_regs.split_at_mut(dst);
                let out_r = &mut rest[0][..m];
                let c_r = &prev[cond][..m];
                match (t, f) {
                    (BoolSrc::Reg(tr), BoolSrc::Reg(fr)) => {
                        for (((o, &c), &tv), &fv) in out_r.iter_mut().zip(c_r).zip(&prev[tr][..m]).zip(&prev[fr][..m]) {
                            *o = if c { tv } else { fv };
                        }
                    }
                    (BoolSrc::Reg(tr), BoolSrc::Const(fc)) => {
                        for ((o, &c), &tv) in out_r.iter_mut().zip(c_r).zip(&prev[tr][..m]) {
                            *o = if c { tv } else { fc };
                        }
                    }
                    (BoolSrc::Const(tc), BoolSrc::Reg(fr)) => {
                        for ((o, &c), &fv) in out_r.iter_mut().zip(c_r).zip(&prev[fr][..m]) {
                            *o = if c { tc } else { fv };
                        }
                    }
                    (BoolSrc::Const(tc), BoolSrc::Const(fc)) => {
                        for (o, &c) in out_r.iter_mut().zip(c_r) {
                            *o = if c { tc } else { fc };
                        }
                    }
                }
            }
        }
    }

    // Apply nodata blend (if any) and store directly into the output slice.
    let res = prog.result_reg;
    match prog.blend {
        Blend::None => match res.bank {
            Bank::Bool => write_from_bool(&s.b_regs[res.reg][..m], out),
            Bank::I64 => write_from_i64(&s.i64_regs[res.reg][..m], out),
            Bank::I128 => write_from_i128(&s.i128_regs[res.reg][..m], out, out_type),
            Bank::F32 => write_from_f32(&s.f32_regs[res.reg][..m], out, out_type),
            Bank::F64 => write_from_f64(&s.f64_regs[res.reg][..m], out, out_type),
        },
        Blend::I64 { nd_i64 } => {
            compute_mask(&prog.mask_checks, inputs, pos, m, &mut s.mask_buf);
            match res.bank {
                Bank::I64 => {
                    for ((dst, &masked), &v) in s.blend_i64[..m].iter_mut().zip(&s.mask_buf[..m]).zip(&s.i64_regs[res.reg][..m]) {
                        *dst = if masked { nd_i64 } else { v };
                    }
                }
                Bank::Bool => {
                    for ((dst, &masked), &v) in s.blend_i64[..m].iter_mut().zip(&s.mask_buf[..m]).zip(&s.b_regs[res.reg][..m]) {
                        *dst = if masked { nd_i64 } else { v as i64 };
                    }
                }
                _ => unreachable!("I64 blend only from I64/Bool"),
            }
            write_from_i64(&s.blend_i64[..m], out);
        }
        Blend::F64FromI64 { nd_f64 } => {
            compute_mask(&prog.mask_checks, inputs, pos, m, &mut s.mask_buf);
            match res.bank {
                Bank::I64 => {
                    for ((dst, &masked), &v) in s.blend_f64[..m].iter_mut().zip(&s.mask_buf[..m]).zip(&s.i64_regs[res.reg][..m]) {
                        let kept = if masked { 0.0 } else { v as f64 };
                        let filled = nd_f64 * (if masked { 1.0 } else { 0.0 });
                        *dst = kept + filled;
                    }
                }
                Bank::Bool => {
                    for ((dst, &masked), &v) in s.blend_f64[..m].iter_mut().zip(&s.mask_buf[..m]).zip(&s.b_regs[res.reg][..m]) {
                        let kept = if masked { 0.0 } else { (v as u8) as f64 };
                        let filled = nd_f64 * (if masked { 1.0 } else { 0.0 });
                        *dst = kept + filled;
                    }
                }
                _ => unreachable!("F64FromI64 blend only from I64/Bool"),
            }
            write_from_f64(&s.blend_f64[..m], out, out_type);
        }
        Blend::F64FromFloat { nd_f64, nd_int } => {
            compute_mask(&prog.mask_checks, inputs, pos, m, &mut s.mask_buf);
            let _ = prog.result_dt;
            macro_rules! blend_loop {
                ($src:expr, $conv:expr) => {
                    match nd_int {
                        Some(ni) => {
                            for ((dst, &masked), &v) in s.blend_f64[..m].iter_mut().zip(&s.mask_buf[..m]).zip($src) {
                                let keep = if masked { 0.0f64 } else { 1.0f64 };
                                let kept = keep * $conv(v);
                                let filled = (if masked { ni } else { 0 }) as f64;
                                *dst = kept + filled;
                            }
                        }
                        None => {
                            for ((dst, &masked), &v) in s.blend_f64[..m].iter_mut().zip(&s.mask_buf[..m]).zip($src) {
                                let keep = if masked { 0.0f64 } else { 1.0f64 };
                                let kept = keep * $conv(v);
                                let filled = nd_f64 * (if masked { 1.0f64 } else { 0.0f64 });
                                *dst = kept + filled;
                            }
                        }
                    }
                };
            }
            match res.bank {
                Bank::F32 => blend_loop!(&s.f32_regs[res.reg][..m], |v: f32| v as f64),
                Bank::F64 => blend_loop!(&s.f64_regs[res.reg][..m], |v: f64| v),
                Bank::I128 => blend_loop!(&s.i128_regs[res.reg][..m], |v: i128| v as f64),
                _ => unreachable!("F64FromFloat blend only from F32/F64/U64"),
            }
            write_from_f64(&s.blend_f64[..m], out, out_type);
        }
    }
}

fn write_from_bool(src: &[bool], out: OutSlice<'_>) {
    macro_rules! w {
        ($o:expr, $t:ty) => {
            for (o, &b) in $o.iter_mut().zip(src) {
                *o = (b as u8) as $t;
            }
        };
    }
    match out {
        OutSlice::U8(o) => w!(o, u8),
        OutSlice::I8(o) => w!(o, i8),
        OutSlice::U16(o) => w!(o, u16),
        OutSlice::I16(o) => w!(o, i16),
        OutSlice::U32(o) => w!(o, u32),
        OutSlice::I32(o) => w!(o, i32),
        OutSlice::U64(o) => w!(o, u64),
        OutSlice::I64(o) => w!(o, i64),
        OutSlice::F32(o) => w!(o, f32),
        OutSlice::F64(o) => w!(o, f64),
    }
}

fn write_from_i64(src: &[i64], out: OutSlice<'_>) {
    match out {
        OutSlice::U8(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x.clamp(0, u8::MAX as i64) as u8;
            }
        }
        OutSlice::I8(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x.clamp(i8::MIN as i64, i8::MAX as i64) as i8;
            }
        }
        OutSlice::U16(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x.clamp(0, u16::MAX as i64) as u16;
            }
        }
        OutSlice::I16(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
            }
        }
        OutSlice::U32(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x.clamp(0, u32::MAX as i64) as u32;
            }
        }
        OutSlice::I32(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            }
        }
        OutSlice::U64(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = (x.max(0) as f64) as u64;
            }
        }
        OutSlice::I64(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = (x as f64) as i64;
            }
        }
        OutSlice::F32(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x as f32;
            }
        }
        OutSlice::F64(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x as f64;
            }
        }
    }
}

fn write_from_i128(src: &[i128], out: OutSlice<'_>, out_type: DataType) {
    let (lo, hi) = super::super::type_range(out_type);
    let (lo_i, hi_i) = (lo as i128, hi as i128);
    macro_rules! w_int {
        ($o:expr, $t:ty) => {
            for (o, &x) in $o.iter_mut().zip(src) {
                *o = (x.clamp(lo_i, hi_i) as f64) as $t;
            }
        };
    }
    match out {
        OutSlice::U8(o) => w_int!(o, u8),
        OutSlice::I8(o) => w_int!(o, i8),
        OutSlice::U16(o) => w_int!(o, u16),
        OutSlice::I16(o) => w_int!(o, i16),
        OutSlice::U32(o) => w_int!(o, u32),
        OutSlice::I32(o) => w_int!(o, i32),
        OutSlice::U64(o) => w_int!(o, u64),
        OutSlice::I64(o) => w_int!(o, i64),
        OutSlice::F32(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x as f32;
            }
        }
        OutSlice::F64(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x as f64;
            }
        }
    }
}

fn write_from_f32(src: &[f32], out: OutSlice<'_>, out_type: DataType) {
    let (lo, hi) = super::super::type_range(out_type);
    match out {
        OutSlice::F32(o) => o.copy_from_slice(src),
        OutSlice::F64(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x as f64;
            }
        }
        OutSlice::U8(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = if x.is_nan() { 0 } else { (x + 0.5f32).clamp(0.0, 255.0) as u8 };
            }
        }
        OutSlice::I8(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = if x.is_nan() { 0 } else { (if x > 0.0 { x + 0.5 } else { x - 0.5 }).clamp(-128.0, 127.0) as i8 };
            }
        }
        OutSlice::U16(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = if x.is_nan() { 0 } else { (x + 0.5f32).clamp(0.0, 65535.0) as u16 };
            }
        }
        OutSlice::I16(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = if x.is_nan() { 0 } else { (if x > 0.0 { x + 0.5 } else { x - 0.5 }).clamp(-32768.0, 32767.0) as i16 };
            }
        }
        OutSlice::U32(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = if x.is_nan() { 0 } else { ((x + 0.5f32) as f64).clamp(lo, hi).trunc() as u32 };
            }
        }
        OutSlice::I32(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = if x.is_nan() { 0 } else { ((if x > 0.0 { x + 0.5 } else { x - 0.5 }) as f64).clamp(lo, hi).trunc() as i32 };
            }
        }
        OutSlice::U64(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = if x.is_nan() { 0 } else { ((x + 0.5f32) as f64).clamp(lo, hi).trunc() as u64 };
            }
        }
        OutSlice::I64(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = if x.is_nan() { 0 } else { ((if x > 0.0 { x + 0.5 } else { x - 0.5 }) as f64).clamp(lo, hi).trunc() as i64 };
            }
        }
    }
}

fn write_from_f64(src: &[f64], out: OutSlice<'_>, out_type: DataType) {
    let (lo, hi) = super::super::type_range(out_type);
    macro_rules! w_unsigned {
        ($o:expr, $t:ty) => {
            for (o, &x) in $o.iter_mut().zip(src) {
                *o = if x.is_nan() { 0 } else { (x + 0.5).clamp(lo, hi).trunc() as $t };
            }
        };
    }
    macro_rules! w_signed {
        ($o:expr, $t:ty) => {
            for (o, &x) in $o.iter_mut().zip(src) {
                *o = if x.is_nan() { 0 } else { (if x > 0.0 { x + 0.5 } else { x - 0.5 }).clamp(lo, hi).trunc() as $t };
            }
        };
    }
    match out {
        OutSlice::F64(o) => o.copy_from_slice(src),
        OutSlice::F32(o) => {
            for (o, &x) in o.iter_mut().zip(src) {
                *o = x as f32;
            }
        }
        OutSlice::U8(o) => w_unsigned!(o, u8),
        OutSlice::I8(o) => w_signed!(o, i8),
        OutSlice::U16(o) => w_unsigned!(o, u16),
        OutSlice::I16(o) => w_signed!(o, i16),
        OutSlice::U32(o) => w_unsigned!(o, u32),
        OutSlice::I32(o) => w_signed!(o, i32),
        OutSlice::U64(o) => w_unsigned!(o, u64),
        OutSlice::I64(o) => w_signed!(o, i64),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CalcInput, CalcNodata, CalcOptions, calc, calc_unfused};
    use super::*;
    use crate::RasterDataset;
    use wbraster::{Raster, RasterConfig};

    fn make_ds(data: RasterData, w: usize, h: usize, nodata: Option<f64>) -> RasterDataset {
        let cfg = RasterConfig {
            cols: w,
            rows: h,
            bands: 1,
            data_type: data.data_type(),
            nodata: nodata.unwrap_or(-9999.0),
            ..Default::default()
        };
        let raster = Raster::from_data_native(cfg, data).unwrap();
        RasterDataset::new(raster, nodata.is_some())
    }

    /// Compares two `RasterData` buffers strictly bit-for-bit (`to_bits()`, including NaN
    /// payloads, sNaN quieting, and `-0.0` vs `+0.0` sign bits).
    fn assert_bitwise_equal(a: &RasterData, b: &RasterData, label: &str) {
        assert_eq!(a.data_type(), b.data_type(), "{label}: data type mismatch");
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        match (a, b) {
            (RasterData::F32(x), RasterData::F32(y)) => {
                for (i, (&u, &v)) in x.iter().zip(y).enumerate() {
                    assert_eq!(
                        u.to_bits(),
                        v.to_bits(),
                        "{label}: pixel {i} mismatch: fused={u:?} (0x{:08x}) vs ref={v:?} (0x{:08x})",
                        u.to_bits(),
                        v.to_bits()
                    );
                }
            }
            (RasterData::F64(x), RasterData::F64(y)) => {
                for (i, (&u, &v)) in x.iter().zip(y).enumerate() {
                    assert_eq!(
                        u.to_bits(),
                        v.to_bits(),
                        "{label}: pixel {i} mismatch: fused={u:?} (0x{:016x}) vs ref={v:?} (0x{:016x})",
                        u.to_bits(),
                        v.to_bits()
                    );
                }
            }
            (RasterData::U8(x), RasterData::U8(y)) => assert_eq!(x, y, "{label}"),
            (RasterData::I8(x), RasterData::I8(y)) => assert_eq!(x, y, "{label}"),
            (RasterData::U16(x), RasterData::U16(y)) => assert_eq!(x, y, "{label}"),
            (RasterData::I16(x), RasterData::I16(y)) => assert_eq!(x, y, "{label}"),
            (RasterData::U32(x), RasterData::U32(y)) => assert_eq!(x, y, "{label}"),
            (RasterData::I32(x), RasterData::I32(y)) => assert_eq!(x, y, "{label}"),
            (RasterData::U64(x), RasterData::U64(y)) => assert_eq!(x, y, "{label}"),
            (RasterData::I64(x), RasterData::I64(y)) => assert_eq!(x, y, "{label}"),
            _ => unreachable!(),
        }
    }

    fn check_fused_matches_unfused(inputs: &[CalcInput], o: &CalcOptions, expect_compiled: bool, label: &str) {
        assert!(std::env::var_os("TERRIO_CALC_UNFUSED").is_none(), "TERRIO_CALC_UNFUSED must be unset during differential parity tests");
        if expect_compiled {
            let names: Vec<&str> = inputs.iter().map(|i| i.name.as_str()).collect();
            let dtypes: Vec<DType> = inputs.iter().map(|i| super::super::dtype_of(i.ds.raster.data_type)).collect();
            let nds: Vec<Option<f64>> = inputs.iter().map(|i| if o.hide_nodata { None } else { i.ds.band_nodata(i.band) }).collect();
            let plan = super::super::plan(inputs, o).unwrap();
            let expr = &plan.exprs[0];
            assert!(
                CompiledPlan::compile(expr, &names, &dtypes, &nds, plan.out_type, plan.out_nodata.as_ref(), plan.width * plan.height)
                    .is_some(),
                "{label}: expected expression {:?} to compile on fused path",
                o.calc
            );
        }
        let fused = calc(inputs, o).unwrap();
        let unfused = calc_unfused(inputs, o).unwrap();
        assert_eq!(fused.nodata().map(f64::to_bits), unfused.nodata().map(f64::to_bits), "{label}: nodata mismatch");
        assert_bitwise_equal(&fused.raster.data, &unfused.raster.data, label);
    }

    #[test]
    fn adversarial_edge_values_f32_parity() {
        let edges: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            0.49999997,
            -0.49999997,
            2.5,
            -2.5,
            -9999.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
            f32::MIN_POSITIVE / 2.0,
            -f32::MIN_POSITIVE / 2.0,
            f32::MAX,
            f32::MIN,
            255.0,
            255.5,
            300.0,
            -32768.0,
            32767.0,
            1e-20,
            1e20,
        ];
        // Cartesian product of all edge values (26 * 26 = 676 pixels, exercises partial & full tiles).
        let n = edges.len() * edges.len();
        let mut a_vals = Vec::with_capacity(n);
        let mut b_vals = Vec::with_capacity(n);
        for &x in &edges {
            for &y in &edges {
                a_vals.push(x);
                b_vals.push(y);
            }
        }
        let exprs = [
            "A + B",
            "A - B",
            "A * B",
            "A / B",
            "A // B",
            "A % B",
            "A * 0.3048",
            "1.0 / A",
            "A ** 2",
            "A ** 0.5",
            "A ** -1",
            "A ** 1",
            "A > 0.5",
            "-1.0 < A <= 2.5",
            "where(A > 0.5, A, 0)",
            "where((A - B) > 2.0, 3, where((A - B) > 0.5, 2, where((A - B) > 0.0, 1, 0)))",
            "clip(A, -10.0, 10.0)",
            "minimum(A, B)",
            "maximum(A, B)",
            "fmin(A, B)",
            "fmax(A, B)",
            "abs(A)",
            "sqrt(abs(A))",
            "sign(A)",
            "floor(A)",
            "ceil(A)",
            "trunc(A)",
            "round(A)",
            "round(A, 1)",
            "isnan(A) | isinf(B)",
            "signbit(A) ^ isfinite(B)",
            "copysign(A, B)",
            "A.astype(int16) + 1",
            "A.astype(uint8)",
            "0.5 + 1.5",
        ];

        for (nd_a, nd_b) in
            [(None, None), (Some(-9999.0), None), (None, Some(-9999.0)), (Some(-9999.0), Some(-9999.0)), (Some(f64::NAN), None)]
        {
            let ds_a = make_ds(RasterData::F32(a_vals.clone()), edges.len(), edges.len(), nd_a);
            let ds_b = make_ds(RasterData::F32(b_vals.clone()), edges.len(), edges.len(), nd_b);
            let inputs = [CalcInput { name: "A".into(), ds: &ds_a, band: 1 }, CalcInput { name: "B".into(), ds: &ds_b, band: 1 }];
            for hide_nodata in [false, true] {
                for nodata in [CalcNodata::Default, CalcNodata::None, CalcNodata::Value(-9999.0), CalcNodata::Value(0.0)] {
                    for out_type in [None, Some(DataType::F32), Some(DataType::U8), Some(DataType::I16)] {
                        for expr in exprs {
                            let o =
                                CalcOptions { calc: vec![expr.into()], output_type: out_type, nodata, hide_nodata, ..Default::default() };
                            let label = format!("expr={expr} nd=({nd_a:?},{nd_b:?}) hide={hide_nodata} out_nd={nodata:?} out={out_type:?}");
                            check_fused_matches_unfused(&inputs, &o, true, &label);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_types_and_integer_semantics_parity() {
        let n = 600; // Spans 2 full tiles + partial tail.
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let u8_v: Vec<u8> = (0..n).map(|i| if i % 19 == 0 { 0 } else { (next() & 0xff) as u8 }).collect();
        let i16_v: Vec<i16> = (0..n).map(|i| if i % 23 == 0 { -32768 } else { (next() & 0xffff) as i16 }).collect();
        let i32_v: Vec<i32> = (0..n).map(|i| if i % 29 == 0 { 0 } else { (next() as i32) % 5000 }).collect();
        let u64_v: Vec<u64> = (0..n).map(|i| if i % 31 == 0 { 0 } else { next() % 1_000_000 }).collect();
        let f32_v: Vec<f32> = (0..n)
            .map(|i| match i % 37 {
                0 => -9999.0,
                1 => f32::NAN,
                2 => -0.0,
                3 => f32::INFINITY,
                _ => ((next() % 20000) as f32 - 10000.0) * 0.013,
            })
            .collect();

        let ds_u8 = make_ds(RasterData::U8(u8_v), 25, 24, Some(0.0));
        let ds_i16 = make_ds(RasterData::I16(i16_v), 25, 24, Some(-32768.0));
        let ds_i32 = make_ds(RasterData::I32(i32_v), 25, 24, None);
        let ds_u64 = make_ds(RasterData::U64(u64_v), 25, 24, Some(0.0));
        let ds_f32 = make_ds(RasterData::F32(f32_v), 25, 24, Some(-9999.0));

        let inputs = [
            CalcInput { name: "U".into(), ds: &ds_u8, band: 1 },
            CalcInput { name: "S".into(), ds: &ds_i16, band: 1 },
            CalcInput { name: "I".into(), ds: &ds_i32, band: 1 },
            CalcInput { name: "Q".into(), ds: &ds_u64, band: 1 },
            CalcInput { name: "F".into(), ds: &ds_f32, band: 1 },
        ];
        let cases: &[(&str, Option<DataType>)] = &[
            ("U + F", None),
            ("S * 0.5", Some(DataType::F32)),
            ("S * 0.5", Some(DataType::I16)),
            ("U + S", Some(DataType::I16)),
            ("U * 2", Some(DataType::U8)),
            ("U - 201", Some(DataType::U8)),
            ("U // I", Some(DataType::I32)),
            ("S % U", Some(DataType::I16)),
            ("fmod(S, U)", Some(DataType::I16)),
            ("U > 300", Some(DataType::U8)),
            ("-U", Some(DataType::U8)),
            ("~U", Some(DataType::U8)),
            ("where(U > 100, U, -1)", Some(DataType::U8)),
            ("clip(U, 10, 300)", Some(DataType::U8)),
            ("(U.astype(float32) - F) / (U.astype(float32) + F)", Some(DataType::F32)),
            ("logical_and(U > 100, F < 0) | (U == 3)", Some(DataType::U8)),
            ("U > 100 and F < 0 or U == 3", Some(DataType::U8)),
            ("1 < U < 100", Some(DataType::U8)),
            ("Q + 10", Some(DataType::U64)),
            ("Q // 7", Some(DataType::F64)),
            ("F", Some(DataType::U8)),
            ("U ** 2", Some(DataType::U8)),
        ];
        for &(expr, out_type) in cases {
            for hide_nodata in [false, true] {
                let o = CalcOptions { calc: vec![expr.into()], output_type: out_type, hide_nodata, ..Default::default() };
                check_fused_matches_unfused(&inputs, &o, true, &format!("mixed expr={expr} hide={hide_nodata} out={out_type:?}"));
            }
        }
    }

    #[test]
    fn randomized_100k_pixel_differential_fuzz() {
        // 320 * 320 = 102,400 pixels per expression across diverse inputs, outputs, and nodata.
        let w = 320;
        let h = 320;
        let n = w * h;
        let mut s: u64 = 0xd1b5_4a32_d192_ed03;
        let mut next_u32 = || -> u32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 32) as u32
        };
        let gen_f32 = |next: &mut dyn FnMut() -> u32, nd: f32| -> Vec<f32> {
            (0..n)
                .map(|i| match i % 503 {
                    0 => nd,
                    1 => f32::NAN,
                    2 => -0.0,
                    3 => 0.0,
                    4 => f32::INFINITY,
                    5 => f32::NEG_INFINITY,
                    6 => f32::MIN_POSITIVE / 2.0,
                    7 => f32::MAX,
                    _ => {
                        let r = next();
                        ((r % 100_000) as f32 - 50_000.0) * 0.0017
                    }
                })
                .collect()
        };
        let a_f32 = gen_f32(&mut next_u32, -9999.0);
        let b_f32 = gen_f32(&mut next_u32, -9999.0);
        let u8_v: Vec<u8> = (0..n).map(|_| (next_u32() & 0xff) as u8).collect();
        let i16_v: Vec<i16> = (0..n).map(|_| (next_u32() & 0xffff) as i16).collect();

        let ds_a = make_ds(RasterData::F32(a_f32), w, h, Some(-9999.0));
        let ds_b = make_ds(RasterData::F32(b_f32), w, h, Some(-9999.0));
        let ds_u = make_ds(RasterData::U8(u8_v), w, h, Some(255.0));
        let ds_s = make_ds(RasterData::I16(i16_v), w, h, Some(-32768.0));

        let f32_in = [CalcInput { name: "A".into(), ds: &ds_a, band: 1 }, CalcInput { name: "B".into(), ds: &ds_b, band: 1 }];
        for (expr, out_type, hide) in [
            ("A + B", Some(DataType::F32), false),
            ("A + B", Some(DataType::F32), true),
            ("A - B", Some(DataType::F32), false),
            ("where(A > 0.5, A, 0)", Some(DataType::F32), false),
            ("where((A - B) > 2.0, 3, where((A - B) > 0.5, 2, where((A - B) > 0.0, 1, 0)))", Some(DataType::U8), false),
            ("where((A - B) > 2.0, 3, where((A - B) > 0.5, 2, where((A - B) > 0.0, 1, 0)))", Some(DataType::U8), true),
            ("clip((A - B) * 1.5, -5.0, 5.0)", Some(DataType::I16), false),
            ("minimum(abs(A), sqrt(abs(B)))", Some(DataType::F32), false),
        ] {
            let o = CalcOptions { calc: vec![expr.into()], output_type: out_type, hide_nodata: hide, ..Default::default() };
            check_fused_matches_unfused(&f32_in, &o, true, &format!("fuzz100k {expr} {out_type:?} hide={hide}"));
        }

        let mixed_in = [
            CalcInput { name: "A".into(), ds: &ds_a, band: 1 },
            CalcInput { name: "U".into(), ds: &ds_u, band: 1 },
            CalcInput { name: "S".into(), ds: &ds_s, band: 1 },
        ];
        for (expr, out_type) in [
            ("U + A", Some(DataType::F32)),
            ("S * 0.5 + U", Some(DataType::F64)),
            ("where(S > 0, U.astype(float32), A)", Some(DataType::U8)),
        ] {
            let o = CalcOptions { calc: vec![expr.into()], output_type: out_type, ..Default::default() };
            check_fused_matches_unfused(&mixed_in, &o, true, &format!("fuzz100k mixed {expr}"));
        }
    }

    #[test]
    fn referee_regressions_where_const_snan_and_1x1_pow() {
        // C-M1: constant-condition `where` with an array branch must keep the branch's f32 rounding.
        let ds_a = make_ds(RasterData::F32(vec![1.0; 64]), 8, 8, None);
        let inputs_a = [CalcInput { name: "A".into(), ds: &ds_a, band: 1 }];
        for out_type in [Some(DataType::U8), Some(DataType::I16), Some(DataType::F32)] {
            for expr in ["where(1, 0.49999997, A)", "where(0, A, 0.49999997)"] {
                let o = CalcOptions { calc: vec![expr.into()], output_type: out_type, ..Default::default() };
                check_fused_matches_unfused(&inputs_a, &o, false, &format!("C-M1 {expr} {out_type:?}"));
            }
        }

        // C-M2: signaling NaNs (`0x7fa00001`, `0xffa00001`) must be quieted identically to `Evaluator`.
        let snan_vals = vec![
            f32::from_bits(0x7fa0_0001),
            f32::from_bits(0xffa0_0001),
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xffc0_5678),
            -0.0,
            0.0,
            1.5,
            -9999.0,
        ];
        let ds_s = make_ds(RasterData::F32(snan_vals), 4, 2, Some(-9999.0));
        let inputs_s = [CalcInput { name: "A".into(), ds: &ds_s, band: 1 }];
        for expr in ["A", "-A", "abs(A)", "minimum(A, A)", "maximum(A, A)", "A * 1.0", "A + 0.0", "where(A > 0.0, A, A)"] {
            let o = CalcOptions { calc: vec![expr.into()], output_type: Some(DataType::F32), ..Default::default() };
            check_fused_matches_unfused(&inputs_s, &o, true, &format!("C-M2 {expr}"));
        }

        // C-m4: 1x1 raster `A ** B` with B = 0.5 matches `eval.rs`'s `b.len() == 1` fast path.
        for a_val in [-0.0f32, f32::NEG_INFINITY, 4.0, -4.0] {
            let ds1_a = make_ds(RasterData::F32(vec![a_val]), 1, 1, None);
            let ds1_b = make_ds(RasterData::F32(vec![0.5]), 1, 1, None);
            let in1 = [CalcInput { name: "A".into(), ds: &ds1_a, band: 1 }, CalcInput { name: "B".into(), ds: &ds1_b, band: 1 }];
            let o = CalcOptions { calc: vec!["A ** B".into()], output_type: Some(DataType::F32), ..Default::default() };
            check_fused_matches_unfused(&in1, &o, false, &format!("C-m4 1x1 pow a={a_val:?}"));
        }
    }

    #[test]
    fn calc_to_path_strip_and_thread_count_parity() {
        use super::super::{CalcPathInput, calc_to_path};
        let (w, h) = (96, 80);
        let n = w * h;
        let a_v: Vec<f32> = (0..n).map(|i| if i % 17 == 0 { -9999.0 } else { (i as f32) * 0.01 - 15.0 }).collect();
        let b_v: Vec<f32> = (0..n).map(|i| if i % 23 == 0 { -9999.0 } else { ((i % 97) as f32) * 0.05 }).collect();
        let ds_a = make_ds(RasterData::F32(a_v), w, h, Some(-9999.0));
        let ds_b = make_ds(RasterData::F32(b_v), w, h, Some(-9999.0));

        let dir = std::env::temp_dir().join(format!("terrio_calc_strip_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pa = dir.join("a.tif");
        let pb = dir.join("b.tif");
        let po = dir.join("out.tif");
        crate::write_raster_dataset(&ds_a, pa.to_str().unwrap(), &Default::default()).unwrap();
        crate::write_raster_dataset(&ds_b, pb.to_str().unwrap(), &Default::default()).unwrap();

        let expr = "where((A - B) > 2.0, 3, where((A - B) > 0.5, 2, where((A - B) > 0.0, 1, 0)))";
        let o_strip = CalcOptions {
            calc: vec![expr.into()],
            output_type: Some(DataType::U8),
            max_memory_mib: Some(0.01), // Force multiple strips.
            ..Default::default()
        };
        calc_to_path(
            &[
                CalcPathInput { name: "A".into(), path: pa.to_str().unwrap().into(), band: 1 },
                CalcPathInput { name: "B".into(), path: pb.to_str().unwrap().into(), band: 1 },
            ],
            &o_strip,
            po.to_str().unwrap(),
            &Default::default(),
        )
        .unwrap();
        let got_strip = crate::open_raster(po.to_str().unwrap()).unwrap();
        let inputs = [CalcInput { name: "A".into(), ds: &ds_a, band: 1 }, CalcInput { name: "B".into(), ds: &ds_b, band: 1 }];
        let expected = calc_unfused(&inputs, &o_strip).unwrap();
        assert_bitwise_equal(&got_strip.raster.data, &expected.raster.data, "calc_to_path multi-strip vs unfused");

        // Thread-count invariance (P5): 1 thread vs 4 threads must match bit-for-bit.
        let r1 = crate::par::with_max_threads(Some(1), || calc(&inputs, &o_strip)).unwrap();
        let r4 = crate::par::with_max_threads(Some(4), || calc(&inputs, &o_strip)).unwrap();
        assert_bitwise_equal(&r1.raster.data, &r4.raster.data, "calc 1T vs 4T invariance");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
