//! The functions of the fiber runtime that move a Float32: the resume function and the thunks that
//! call a closure returning one. They are a module of their own so that a program without Float32
//! keeps its bytes.

use super::run::{call0, call1};
use super::sched::resume_f32;
use super::*;

pub(in crate::emit::runtime) const FUNCS: &[Sig] = &[
    ("resume_f32", &[ValType::I32, ValType::F32], &[]),
    ("fb_call_f32", &[ValType::I32], &[ValType::I64]),
    (
        "fb_call1_f32",
        &[ValType::I32, ValType::I32],
        &[ValType::I64],
    ),
];

pub(in crate::emit::runtime) fn locals(_: &str) -> Vec<(u32, ValType)> {
    Vec::new()
}

pub(in crate::emit::runtime) fn emit(
    b: &mut Builder,
    name: &str,
    ins: &mut InstructionSink,
) -> bool {
    match name {
        "resume_f32" => resume_f32(b, ins),
        "fb_call_f32" => call0(b, ins, Repr::F32),
        "fb_call1_f32" => call1(b, ins, Repr::F32),
        _ => return false,
    }
    true
}

pub(in crate::emit::runtime) fn used(b: &Builder) -> bool {
    b.has_f32() && crate::emit::suspend::used(b)
}
