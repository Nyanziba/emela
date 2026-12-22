//! The Float32 functions of the runtime: the display, `parse` and the conversions to Int. They are
//! those of Float with the neighbours of a binary32 ([`Width::Single`]).
//!
//! The module is part of the output only when the program uses one of them, so a program without
//! Float32 keeps its bytes. It comes before the Float runtime in `MODULES`, whose functions it
//! calls: a function of a trimmed module keeps its body for the callers before it.

use super::*;

pub(in crate::emit::runtime) const FUNCS: &[Sig] = &[
    ("float32_bounds", &[ValType::F64], &[ValType::I32]),
    (
        "float32_some",
        &[ValType::F64, ValType::I32, ValType::I32],
        &[ValType::I32],
    ),
    (
        "float32_to_int",
        &[ValType::F32, ValType::F64],
        &[ValType::I32],
    ),
    ("float32_floor", &[ValType::F32], &[ValType::I32]),
    ("float32_ceil", &[ValType::F32], &[ValType::I32]),
    ("float32_round", &[ValType::F32], &[ValType::I32]),
    ("float32_truncate", &[ValType::F32], &[ValType::I32]),
    ("float32_to_string", &[ValType::F32], &[ValType::I32]),
    (
        "float32_parse",
        &[ValType::I32, ValType::I32, ValType::I32],
        &[ValType::I32],
    ),
];

/// Those of the Float function that shares the body.
pub(in crate::emit::runtime) fn locals(name: &str) -> Vec<(u32, ValType)> {
    super::locals(match name {
        "float32_bounds" => "float_bounds",
        "float32_some" => "float_some",
        "float32_to_int" => "float_to_int",
        "float32_round" => "float_round",
        "float32_to_string" => "float_to_string",
        "float32_parse" => "float_parse",
        _ => return Vec::new(),
    })
}

pub(in crate::emit::runtime) fn emit(
    b: &mut Builder,
    name: &str,
    ins: &mut InstructionSink,
) -> bool {
    match name {
        "float32_bounds" => bounds(b, ins, Width::Single),
        "float32_some" => some(b, ins, Width::Single),
        "float32_to_int" => to_int(b, ins, Width::Single),
        "float32_floor" => round_to_int(b, ins, Width::Single, "floor"),
        "float32_ceil" => round_to_int(b, ins, Width::Single, "ceil"),
        "float32_round" => round_half_away(b, ins, Width::Single),
        "float32_truncate" => round_to_int(b, ins, Width::Single, "trunc"),
        "float32_to_string" => to_string(b, ins, Width::Single),
        "float32_parse" => parse(b, ins, Width::Single),
        _ => return false,
    }
    true
}

pub(in crate::emit::runtime) fn used(b: &Builder) -> bool {
    b.reaches_builtin(|op| {
        matches!(
            op,
            Builtin::Float32ToString
                | Builtin::Float32Parse
                | Builtin::Float32Floor
                | Builtin::Float32Ceil
                | Builtin::Float32Round
                | Builtin::Float32Truncate
        )
    })
}
