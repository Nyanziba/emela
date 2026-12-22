//! Integer division, shifts and the float remainder.

use super::*;

pub(in crate::emit::runtime) const FUNCS: &[Sig] = &[
    ("idiv", &[ValType::I32, ValType::I32], &[ValType::I32]),
    ("irem", &[ValType::I32, ValType::I32], &[ValType::I32]),
    ("ineg", &[ValType::I32], &[ValType::I32]),
    ("ishl", &[ValType::I32, ValType::I32], &[ValType::I32]),
    ("ishr", &[ValType::I32, ValType::I32], &[ValType::I32]),
    ("iushr", &[ValType::I32, ValType::I32], &[ValType::I32]),
    ("ldiv", &[ValType::I64, ValType::I64], &[ValType::I64]),
    ("lrem", &[ValType::I64, ValType::I64], &[ValType::I64]),
    ("lneg", &[ValType::I64], &[ValType::I64]),
    ("lshl", &[ValType::I64, ValType::I32], &[ValType::I64]),
    ("lshr", &[ValType::I64, ValType::I32], &[ValType::I64]),
    ("lushr", &[ValType::I64, ValType::I32], &[ValType::I64]),
    ("fmod", &[ValType::F64, ValType::F64], &[ValType::F64]),
];

/// The remainder of Float32, a module of its own so that a program without Float32 keeps its bytes.
pub(in crate::emit::runtime) const SINGLE_FUNCS: &[Sig] =
    &[("fmodf", &[ValType::F32, ValType::F32], &[ValType::F32])];

pub(in crate::emit::runtime) fn locals(name: &str) -> Vec<(u32, ValType)> {
    match name {
        "ishl" | "ishr" | "iushr" | "lshl" | "lshr" | "lushr" => i32s(2),
        "fmod" => vec![(2, ValType::I64), (3, ValType::I32)],
        _ => Vec::new(),
    }
}

pub(in crate::emit::runtime) fn emit(
    b: &mut Builder,
    name: &str,
    ins: &mut InstructionSink,
) -> bool {
    match name {
        "idiv" | "irem" | "ineg" => int_binop(ins, name),
        "ishl" | "ishr" | "iushr" => ishift(b, ins, name),
        "ldiv" | "lrem" | "lneg" => l_int_binop(ins, name),
        "lshl" | "lshr" | "lushr" => lshift(b, ins, name),
        "fmod" => fmod(ins),
        "fmodf" => fmodf(b, ins),
        _ => return false,
    }
    true
}

// ---- numeric helpers ----

fn int_binop(ins: &mut InstructionSink, name: &str) {
    let neg = |ins: &mut InstructionSink| {
        ins.i32_const(0);
        ins.local_get(0);
        ins.i32_sub();
    };
    match name {
        "ineg" => neg(ins),
        "idiv" => {
            ins.local_get(1);
            ins.i32_const(-1);
            ins.i32_eq();
            ins.if_(BlockType::Result(ValType::I32));
            neg(ins);
            ins.else_();
            ins.local_get(0);
            ins.local_get(1);
            ins.i32_div_s();
            ins.end();
        }
        "irem" => {
            ins.local_get(1);
            ins.i32_const(-1);
            ins.i32_eq();
            ins.if_(BlockType::Result(ValType::I32));
            ins.i32_const(0);
            ins.else_();
            ins.local_get(0);
            ins.local_get(1);
            ins.i32_rem_s();
            ins.end();
        }
        _ => {}
    }
}

fn l_int_binop(ins: &mut InstructionSink, name: &str) {
    let neg = |ins: &mut InstructionSink| {
        ins.i64_const(0);
        ins.local_get(0);
        ins.i64_sub();
    };
    match name {
        "lneg" => neg(ins),
        "ldiv" => {
            ins.local_get(1);
            ins.i64_const(-1);
            ins.i64_eq();
            ins.if_(BlockType::Result(ValType::I64));
            neg(ins);
            ins.else_();
            ins.local_get(0);
            ins.local_get(1);
            ins.i64_div_s();
            ins.end();
        }
        "lrem" => {
            ins.local_get(1);
            ins.i64_const(-1);
            ins.i64_eq();
            ins.if_(BlockType::Result(ValType::I64));
            ins.i64_const(0);
            ins.else_();
            ins.local_get(0);
            ins.local_get(1);
            ins.i64_rem_s();
            ins.end();
        }
        _ => {}
    }
}

fn ishift(b: &mut Builder, ins: &mut InstructionSink, name: &str) {
    negative_shift(b, ins, Repr::I32);
    ins.local_get(1);
    ins.i32_const(32);
    ins.i32_ge_u();
    ins.if_(BlockType::Result(ValType::I32));
    match name {
        "ishr" => {
            ins.local_get(0);
            ins.i32_const(31);
            ins.i32_shr_s();
        }
        _ => {
            ins.i32_const(0);
        }
    }
    ins.else_();
    ins.local_get(0);
    ins.local_get(1);
    match name {
        "ishl" => {
            ins.i32_shl();
        }
        "ishr" => {
            ins.i32_shr_s();
        }
        _ => {
            ins.i32_shr_u();
        }
    }
    ins.end();
}

fn lshift(b: &mut Builder, ins: &mut InstructionSink, name: &str) {
    negative_shift(b, ins, Repr::I64);
    ins.local_get(1);
    ins.i32_const(64);
    ins.i32_ge_u();
    ins.if_(BlockType::Result(ValType::I64));
    match name {
        "lshr" => {
            ins.local_get(0);
            ins.i64_const(63);
            ins.i64_shr_s();
        }
        _ => {
            ins.i64_const(0);
        }
    }
    ins.else_();
    ins.local_get(0);
    ins.local_get(1);
    ins.i64_extend_i32_u();
    match name {
        "lshl" => {
            ins.i64_shl();
        }
        "lshr" => {
            ins.i64_shr_s();
        }
        _ => {
            ins.i64_shr_u();
        }
    }
    ins.end();
}

/// Raises `negative shift amount: <by>` when the shift amount is negative, then returns a dummy.
fn negative_shift(b: &mut Builder, ins: &mut InstructionSink, ret: Repr) {
    ins.local_get(1);
    ins.i32_const(0);
    ins.i32_lt_s();
    ins.if_(BlockType::Empty);
    const SHOWN: u32 = 2;
    const MSG: u32 = 3;
    let prefix = b.string_literal(b"negative shift amount: ");
    ins.local_get(1);
    ins.call(rt(b, "int_to_string"));
    ins.local_set(SHOWN);
    ins.i32_const(prefix as i32);
    ins.local_get(SHOWN);
    ins.call(rt(b, "str_append"));
    ins.local_set(MSG);
    // `raise` and `str_append` borrow their arguments.
    ins.local_get(MSG);
    ins.call(rt(b, "raise"));
    for l in [SHOWN, MSG] {
        ins.local_get(l);
        ins.call(rt(b, "drop"));
    }
    dummy_return(ins, ret);
    ins.end();
}

/// The exact remainder with the sign of `x` (`[fn.operator]`), as C's `fmod` and JS's `%` give it:
/// `x - trunc(x / y) * y` would round the quotient and the product. The mantissas are divided as
/// integers by shifting and subtracting, one step per unit of the difference of the exponents.
fn fmod(ins: &mut InstructionSink) {
    const UX: u32 = 2;
    const UY: u32 = 3;
    const EX: u32 = 4;
    const EY: u32 = 5;
    const SHIFT: u32 = 6;
    const INFINITY: i64 = 0x7ff0_0000_0000_0000;
    const HIDDEN: i64 = 1 << 52;
    for (x, u) in [(0, UX), (1, UY)] {
        ins.local_get(x);
        ins.f64_abs();
        ins.i64_reinterpret_f64();
        ins.local_set(u);
    }
    // NaN for a NaN, an infinite `x` or a zero `y`.
    ins.local_get(UX);
    ins.i64_const(INFINITY);
    ins.i64_ge_u();
    ins.local_get(UY);
    ins.i64_const(INFINITY);
    ins.i64_gt_u();
    ins.i32_or();
    ins.local_get(UY);
    ins.i64_eqz();
    ins.i32_or();
    ins.if_(BlockType::Empty);
    ins.f64_const(f64::NAN.into());
    ins.return_();
    ins.end();
    // The magnitudes order as their bits do.
    ins.local_get(UX);
    ins.local_get(UY);
    ins.i64_lt_u();
    ins.if_(BlockType::Empty);
    ins.local_get(0);
    ins.return_();
    ins.end();
    // Each magnitude as `u * 2^e` up to a common factor, with bit 52 the highest of `u`.
    for (u, e) in [(UX, EX), (UY, EY)] {
        ins.local_get(u);
        ins.i64_const(52);
        ins.i64_shr_u();
        ins.i32_wrap_i64();
        ins.local_tee(e);
        ins.if_(BlockType::Empty);
        ins.local_get(u);
        ins.i64_const(HIDDEN - 1);
        ins.i64_and();
        ins.i64_const(HIDDEN);
        ins.i64_or();
        ins.local_set(u);
        ins.else_();
        normalize(ins, u, SHIFT);
        ins.i32_const(1);
        ins.local_get(SHIFT);
        ins.i32_sub();
        ins.local_set(e);
        ins.end();
    }
    let subtract = |ins: &mut InstructionSink| {
        ins.local_get(UX);
        ins.local_get(UY);
        ins.i64_ge_u();
        ins.if_(BlockType::Empty);
        ins.local_get(UX);
        ins.local_get(UY);
        ins.i64_sub();
        ins.local_set(UX);
        ins.end();
    };
    ins.block(BlockType::Empty);
    ins.loop_(BlockType::Empty);
    ins.local_get(EX);
    ins.local_get(EY);
    ins.i32_le_s();
    ins.br_if(1);
    subtract(ins);
    ins.local_get(UX);
    ins.i64_const(1);
    ins.i64_shl();
    ins.local_set(UX);
    ins.local_get(EX);
    ins.i32_const(1);
    ins.i32_sub();
    ins.local_set(EX);
    ins.br(0);
    ins.end();
    ins.end();
    subtract(ins);
    // A zero keeps the sign of `x`.
    ins.local_get(UX);
    ins.i64_eqz();
    ins.if_(BlockType::Empty);
    ins.f64_const(0.0.into());
    ins.local_get(0);
    ins.f64_copysign();
    ins.return_();
    ins.end();
    normalize(ins, UX, SHIFT);
    ins.local_get(EX);
    ins.local_get(SHIFT);
    ins.i32_sub();
    ins.local_tee(EX);
    ins.i32_const(0);
    ins.i32_gt_s();
    ins.if_(BlockType::Result(ValType::I64));
    ins.local_get(UX);
    ins.i64_const(HIDDEN);
    ins.i64_sub();
    ins.local_get(EX);
    ins.i64_extend_i32_u();
    ins.i64_const(52);
    ins.i64_shl();
    ins.i64_or();
    ins.else_();
    // Subnormal. The bits shifted out are 0: the result is a multiple of the smallest subnormal.
    ins.local_get(UX);
    ins.i32_const(1);
    ins.local_get(EX);
    ins.i32_sub();
    ins.i64_extend_i32_u();
    ins.i64_shr_u();
    ins.end();
    ins.f64_reinterpret_i64();
    ins.local_get(0);
    ins.f64_copysign();
}

/// The remainder of two binary32 values is a binary32, so the one of the same binary64 values.
fn fmodf(b: &mut Builder, ins: &mut InstructionSink) {
    ins.local_get(0);
    ins.f64_promote_f32();
    ins.local_get(1);
    ins.f64_promote_f32();
    ins.call(rt(b, "fmod"));
    ins.f32_demote_f64();
}

/// Shifts the nonzero local `u` left until bit 52 is its highest, and leaves the amount in `shift`.
fn normalize(ins: &mut InstructionSink, u: u32, shift: u32) {
    ins.local_get(u);
    ins.local_get(u);
    ins.i64_clz();
    ins.i32_wrap_i64();
    ins.i32_const(11);
    ins.i32_sub();
    ins.local_tee(shift);
    ins.i64_extend_i32_u();
    ins.i64_shl();
    ins.local_set(u);
}
