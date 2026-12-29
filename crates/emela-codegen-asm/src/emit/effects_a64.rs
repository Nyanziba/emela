//! M7 runtime and code generation: effects, handlers, `suspend fn`, typed `fail`, explicit defect
//! unwinding, and the cleanups of `with`/`release`.
//!
//! The runtime (the driver of suspended continuations) and the statement-level lowering are written
//! once, against the small [`M7Asm`] instruction set, and instantiated for both ISAs: this file
//! holds the shared part and the AArch64 instantiation, `effects_x64.rs` the x86_64 one.
//!
//! # Register rules of the shared code
//!
//! - [`R::A0`] is [`R::Ret`] on AArch64, so a result is moved out of `Ret` before `A0` is loaded.
//! - Every call (`call`, `call_closure`, `drop`, `alloc`) keeps only `S0..=S2` and the locals.
//! - `dup` clobbers `A2` and `A3`.
//!
//! # Runtime objects (16-byte RC header, layouts in words)
//!
//! - frame: `[resume_fn, state | ret_is_ref << 32, next, saved...]`; `next` is owned.
//! - code: `[run, chain]`. The scheduler owns the code object across stops.

use emela_core::{Builtin, CtorRef, EffectId, EnumId, Type};
use emela_lir::{
    Const, FnId, Function, Module, OnFail, Operand, Repr, RuntimeOp, SeqId, StmtId, Suspend, Term,
    Value, VarId,
};

use super::fiber;
use super::{
    AArch64Emitter, AUX_INTERRUPTED, AUX_SELF_REFERENCE, DESC_BIN_SHIFT, DESC_EXT,
    EffectRuntimeNeeds, FnCtx, RT_STATE_DEFECT_OFF, RT_STATE_EXIT_CODE_OFF, RT_STATE_FAILURE_OFF,
    RT_STATE_INIT_SKIP, RT_STATE_ROOT_MODE_OFF, RT_STATE_ROOT_OVER_OFF, RT_STATE_ROOT_VAL_OFF,
    RT_STATE_STDOUT_CLOSED_OFF, RT_STATE_SUSP_HEAD_OFF, RT_STATE_SUSP_TAIL_OFF,
    RT_STATE_SUSPENDING_OFF, Run, array_elem_is_ref, compute_ref_mask_bits,
};
use crate::isa::aarch64::{Cond, Label};
use crate::{AsmError, AsmErrorKind};

// ---- The shared instruction set ----

/// Virtual registers of the shared code (see the module documentation for the clobber rules).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum R {
    A0,
    A1,
    A2,
    A3,
    A4,
    Ret,
    T0,
    T1,
    S0,
    S1,
    S2,
    /// The `rt_state` register.
    St,
    Sp,
}

use R::{A0, A1, A2, A3, A4, Ret, S0, S1, S2, Sp, St, T0, T1};

/// The helpers the shared code calls or binds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum H {
    AllocRc,
    Free,
    ConcatN,
    IntToStr,
    /// Prints the message of a defect and exits, for a module without the M7 state.
    DefectStr,
    WriteErr,
    WriteOut,
    Exit,
    EnsureState,
    FrameFree,
    Raise,
    DefectTake,
    DefectResume,
    ShowError,
    EvNew,
    EvLookup,
    FramePush,
    Run,
}

/// A resume point `(state, saved variables, destination, label)` of a state machine.
pub(super) type Resume<L> = (u32, Vec<VarId>, Option<VarId>, L);

/// The instructions and emitter services the shared code is written against.
pub(super) trait M7Asm<'a> {
    type L: Copy;
    type Ctx;

    fn module(&self) -> &'a Module;
    fn needs(&self) -> EffectRuntimeNeeds;
    fn unsupported(&mut self, message: String);
    fn helper(&self, h: H) -> Self::L;
    fn fiber_label(&self, index: usize) -> Self::L;
    fn none(&mut self) -> Self::L;
    fn fn_label(&self, id: FnId) -> Self::L;
    fn resume_label(&self, id: FnId) -> Self::L;
    fn intern(&mut self, s: &str) -> Self::L;
    /// The static, immortal object that stands for an interruption in the defect slot.
    fn interrupted(&mut self) -> Self::L;

    fn label(&mut self) -> Self::L;
    fn bind(&mut self, l: Self::L);
    fn jmp(&mut self, l: Self::L);
    fn lea(&mut self, d: R, l: Self::L);
    fn call(&mut self, l: Self::L);
    fn call_r(&mut self, r: R);
    /// Calls the function whose address is in the first word of the object in `A0`.
    fn call_closure(&mut self);
    fn mov(&mut self, d: R, s: R);
    fn imm(&mut self, d: R, v: u64);
    fn ld(&mut self, d: R, base: R, off: i32);
    fn st(&mut self, base: R, off: i32, s: R);
    fn sti(&mut self, base: R, off: i32, v: u64);
    fn ld32(&mut self, d: R, base: R, off: i32);
    fn st32(&mut self, base: R, off: i32, s: R);
    fn ldb_idx(&mut self, d: R, base: R, idx: R);
    fn stb(&mut self, base: R, s: R);
    fn addi(&mut self, d: R, s: R, v: i32);
    fn add(&mut self, d: R, a: R, b: R);
    fn sub(&mut self, d: R, a: R, b: R);
    fn shli(&mut self, d: R, s: R, k: u32);
    fn shri(&mut self, d: R, s: R, k: u32);
    fn low32(&mut self, d: R, s: R);
    fn sext32(&mut self, d: R, s: R);
    fn brz(&mut self, r: R, l: Self::L);
    fn brnz(&mut self, r: R, l: Self::L);
    /// Branches if `r <= 0` (signed).
    fn br_lez(&mut self, r: R, l: Self::L);
    fn br_eq(&mut self, a: R, b: R, l: Self::L);
    fn br_ne(&mut self, a: R, b: R, l: Self::L);
    fn br_eq_imm(&mut self, r: R, v: u64, l: Self::L);
    fn br_ne_imm(&mut self, r: R, v: u64, l: Self::L);
    fn br_ltu_imm(&mut self, r: R, v: u64, l: Self::L);
    /// Enters a runtime helper with `n` local words at `[Sp + 8 * i]`, saving `S0..=S2`.
    fn enter(&mut self, n: usize);
    /// Undoes [`Self::enter`] and returns, keeping `Ret`.
    fn leave(&mut self, n: usize);
    fn ret(&mut self);
    fn dup(&mut self, r: R);
    fn drop(&mut self, r: R);
    /// Allocates an object with the payload size and the reference mask into `Ret`. The payload is
    /// not initialised.
    fn alloc(&mut self, bytes: usize, mask: u64);
    fn alloc_ext(&mut self, bytes: usize, blob: Vec<u8>);

    /// Maps the first slab and sets `rt_state`, `arena_cur` and `arena_end`.
    fn map_first_slab(&mut self);
    /// Checks for leaks (if enabled) and exits with the status in `S0`.
    fn finish_process(&mut self);

    fn fn_id(&self, ctx: &Self::Ctx) -> FnId;
    fn epilogue(&self, ctx: &Self::Ctx) -> Self::L;
    fn prologue(&mut self, ctx: &Self::Ctx);
    fn has_edges(&self, ctx: &Self::Ctx) -> bool;
    fn resume_slots(&self, ctx: &Self::Ctx) -> (i32, i32);
    fn resumes<'c>(&self, ctx: &'c mut Self::Ctx) -> &'c mut Vec<Resume<Self::L>>;
    fn ld_slot(&mut self, d: R, slot: i32);
    fn st_slot(&mut self, slot: i32, s: R);
    fn ld_var(&mut self, ctx: &Self::Ctx, d: R, v: VarId);
    fn st_var(&mut self, ctx: &Self::Ctx, v: VarId, s: R);
    fn ld_op(&mut self, ctx: &Self::Ctx, d: R, op: &Operand);
    /// Loads the argument register `i` (`0..=7`) of the calling convention.
    fn ld_arg(&mut self, ctx: &Self::Ctx, i: usize, op: &Operand);
    fn ld_arg_sp(&mut self, i: usize, off: i32);
    fn sp_sub(&mut self, bytes: u32);
    fn sp_add(&mut self, bytes: u32);
    fn plain_value(
        &mut self,
        f: &Function,
        ctx: &mut Self::Ctx,
        dst: Option<VarId>,
        value: &Value,
        reuse: Option<VarId>,
    );
    fn landing(&mut self, f: &Function, ctx: &mut Self::Ctx, seq: SeqId);
}

// ---- Runtime constants ----

pub(super) const DEFECT: i32 = RT_STATE_DEFECT_OFF as i32;
pub(super) const FAILURE: i32 = RT_STATE_FAILURE_OFF as i32;
pub(super) const SUSPENDING: i32 = RT_STATE_SUSPENDING_OFF as i32;
pub(super) const SUSP_HEAD: i32 = RT_STATE_SUSP_HEAD_OFF as i32;
pub(super) const SUSP_TAIL: i32 = RT_STATE_SUSP_TAIL_OFF as i32;
pub(super) const ROOT_OVER: i32 = RT_STATE_ROOT_OVER_OFF as i32;
pub(super) const ROOT_MODE: i32 = RT_STATE_ROOT_MODE_OFF as i32;
pub(super) const ROOT_VAL: i32 = RT_STATE_ROOT_VAL_OFF as i32;
const EXIT_CODE: i32 = RT_STATE_EXIT_CODE_OFF as i32;
pub(super) const M_VAL: u64 = 0;
pub(super) const M_FAIL: u64 = 1;
pub(super) const M_THROW: u64 = 2;
/// A value that is a counted reference.
pub(super) const M_REF: u64 = 3;

pub(super) const FR_STATE: i32 = 8;
pub(super) const FR_NEXT: i32 = 16;
pub(super) const FR_SAVED: i32 = 24;

pub(super) const AUX: i32 = -12;

fn fn_ret_is_ref(m: &Module, f: &Function) -> bool {
    emela_lir::repr_of(&m.core, f.ret) == Repr::Ref
}

// ---- Shared snippets ----

/// Splices the newly suspended frames before the rest of a resumed chain in S0.
pub(super) fn take_suspension<'a, E: M7Asm<'a>>(e: &mut E) {
    let empty = e.label();
    e.ld(T0, St, SUSP_TAIL);
    e.brz(T0, empty);
    e.st(T0, FR_NEXT, S0);
    e.ld(S0, St, SUSP_HEAD);
    e.bind(empty);
    e.sti(St, SUSPENDING, 0);
    e.sti(St, SUSP_HEAD, 0);
    e.sti(St, SUSP_TAIL, 0);
}

/// Makes the input the result of the current call: the value stays in `val`, a failure or defect
/// goes to its slot and leaves 0.
pub(super) fn input_put<'a, E: M7Asm<'a>>(e: &mut E, mode: R, val: R) {
    let (not_fail, zero, done) = (e.label(), e.label(), e.label());
    e.br_ne_imm(mode, M_FAIL, not_fail);
    e.st(St, FAILURE, val);
    e.jmp(zero);
    e.bind(not_fail);
    e.br_ne_imm(mode, M_THROW, done);
    e.st(St, DEFECT, val);
    e.bind(zero);
    e.imm(val, 0);
    e.bind(done);
}

/// The reverse of [`input_put`] after a frame returned `S2`: the outcome is in `(S1, S2)`.
pub(super) fn input_taken<'a, E: M7Asm<'a>>(e: &mut E, ref_slot: i32) {
    let (no_defect, no_failure, done) = (e.label(), e.label(), e.label());
    e.ld(T0, St, DEFECT);
    e.brz(T0, no_defect);
    e.mov(S2, T0);
    e.sti(St, DEFECT, 0);
    e.imm(S1, M_THROW);
    e.jmp(done);
    e.bind(no_defect);
    e.ld(T0, St, FAILURE);
    e.brz(T0, no_failure);
    e.mov(S2, T0);
    e.sti(St, FAILURE, 0);
    e.imm(S1, M_FAIL);
    e.jmp(done);
    e.bind(no_failure);
    e.ld(T0, Sp, ref_slot);
    e.imm(S1, M_VAL);
    e.brz(T0, done);
    e.imm(S1, M_REF);
    e.bind(done);
}

/// Concatenates the parts into `Ret`. The locals from 0 hold them for the call.
pub(super) fn concat_parts<'a, E: M7Asm<'a>>(e: &mut E, n: usize) {
    e.mov(A0, Sp);
    e.imm(A1, n as u64);
    let l = e.helper(H::ConcatN);
    e.call(l);
}

pub(super) fn call_h<'a, E: M7Asm<'a>>(e: &mut E, h: H) {
    let l = e.helper(h);
    e.call(l);
}

fn bind_h<'a, E: M7Asm<'a>>(e: &mut E, h: H) {
    let l = e.helper(h);
    e.bind(l);
}

/// Loads the string into `d` and stores it in the local `slot`.
pub(super) fn part<'a, E: M7Asm<'a>>(e: &mut E, slot: i32, s: &str) {
    let l = e.intern(s);
    e.lea(T0, l);
    e.st(Sp, slot, T0);
}

/// Branches unless the defect in `d` is an interruption.
pub(super) fn br_not_interrupted<'a, E: M7Asm<'a>>(e: &mut E, d: R, l: E::L) {
    e.ld32(T0, d, AUX);
    e.br_ne_imm(T0, u64::from(AUX_INTERRUPTED), l);
}

fn write_err<'a, E: M7Asm<'a>>(e: &mut E, s: &str) {
    let l = e.intern(s);
    e.lea(A0, l);
    call_h(e, H::WriteErr);
}

fn write_out<'a, E: M7Asm<'a>>(e: &mut E, s: &str) {
    let l = e.intern(s);
    e.lea(A0, l);
    call_h(e, H::WriteOut);
}

// ---- Runtime helpers ----

/// Emits the helpers the module needs.
pub(super) fn runtime_helpers<'a, E: M7Asm<'a>>(e: &mut E) {
    let needs = e.needs();
    if needs.needs_rt_state {
        ensure_state(e);
        defect_helpers(e, needs.needs_defect_resume);
        show_error(e);
    }
    if needs.needs_ev_helpers {
        evidence_helpers(e);
    }
    if needs.needs_effects_runtime {
        frame_helpers(e);
        if needs.needs_fiber_runtime {
            fiber::helpers(e);
        }
    }
}

/// `_em_ensure_rt_state()`: maps the first slab unless an allocation did.
fn ensure_state<'a, E: M7Asm<'a>>(e: &mut E) {
    bind_h(e, H::EnsureState);
    let missing = e.label();
    e.brz(St, missing);
    e.ret();
    e.bind(missing);
    e.enter(0);
    e.map_first_slab();
    e.leave(0);
}

fn defect_helpers<'a, E: M7Asm<'a>>(e: &mut E, needs_resume: bool) {
    // _em_raise(msg: borrowed): makes `msg` the pending defect. The first one is kept: a cleanup
    // takes the pending defect before it runs, so one that is still pending is unwinding.
    bind_h(e, H::Raise);
    let keep = e.label();
    let with_notes = e.needs().needs_fiber_runtime;
    let locals = usize::from(with_notes);
    e.enter(locals);
    e.mov(S0, A0);
    call_h(e, H::EnsureState);
    e.ld(T0, St, DEFECT);
    e.brnz(T0, keep);
    if with_notes {
        // The scheduler identifies defects by address. Two raises of the
        // same message must not share notes, marks or a source location.
        e.st(Sp, 0, S0);
        concat_parts(e, 1);
        e.ld32(T0, S0, AUX);
        e.st32(Ret, AUX, T0);
        e.st(St, DEFECT, Ret);
    } else {
        e.dup(S0);
        e.st(St, DEFECT, S0);
    }
    e.bind(keep);
    e.leave(locals);

    // _em_defect_take() -> owned defect, an empty String if none is pending
    bind_h(e, H::DefectTake);
    let some = e.label();
    let empty = e.intern("");
    e.ld(T0, St, DEFECT);
    e.sti(St, DEFECT, 0);
    e.brnz(T0, some);
    e.lea(T0, empty);
    e.bind(some);
    e.mov(Ret, T0);
    e.ret();

    if !needs_resume {
        return;
    }
    // ReleaseFailed without a scheduler. The first defect keeps its location.
    bind_h(e, H::DefectResume);
    let (done, not_int, both) = (e.label(), e.label(), e.label());
    e.enter(5);
    e.mov(S0, A0);
    e.st(Sp, 16, A1);
    e.ld(S1, St, DEFECT);
    e.st(St, DEFECT, S0);
    e.brz(S1, done);
    br_not_interrupted(e, S0, not_int);
    e.st(St, DEFECT, S1);
    e.drop(S0);
    e.jmp(done);
    e.bind(not_int);
    br_not_interrupted(e, S1, both);
    e.drop(S1);
    e.jmp(done);
    e.bind(both);
    e.st(Sp, 0, S0);
    part(e, 8, "\nnote: the release of handler ");
    part(e, 24, " also failed: ");
    e.st(Sp, 32, S1);
    concat_parts(e, 5);
    e.mov(S2, Ret);
    // The location of a failed assert (see `raise_at`) stays that of the first defect.
    e.ld32(T0, S0, AUX);
    e.st32(S2, AUX, T0);
    e.st(St, DEFECT, S2);
    e.drop(S0);
    e.drop(S1);
    e.bind(done);
    e.leave(5);
}

/// `_em_show_error(err: owned) -> String`: a chain of tail branches to the `show` of each error
/// enum, without code addresses in read-only data.
fn show_error<'a, E: M7Asm<'a>>(e: &mut E) {
    bind_h(e, H::ShowError);
    if e.needs().needs_fiber_runtime {
        fiber::show_with_notes(e);
    }
    e.ld32(T0, A0, AUX);
    // An evidence parameter, if a `show` takes one, is the empty table.
    e.imm(A1, 0);
    for &(enum_id, show) in &e.module().error_shows {
        let next = e.label();
        e.br_ne_imm(T0, error_aux(enum_id), next);
        let l = e.fn_label(show);
        e.jmp(l);
        e.bind(next);
    }
    e.enter(0);
    e.mov(S0, A0);
    e.drop(S0);
    let empty = e.intern("");
    e.lea(Ret, empty);
    e.leave(0);
}

fn evidence_helpers<'a, E: M7Asm<'a>>(e: &mut E) {
    // _em_ev_new(base: owned or 0, n) -> table of `len(base) + n` entries with those of `base`
    // copied to the front. The caller fills the last `n`.
    bind_h(e, H::EvNew);
    let (no_base, copy, copied) = (e.label(), e.label(), e.label());
    e.enter(1);
    e.mov(S0, A0);
    e.imm(S2, 0);
    e.brz(S0, no_base);
    e.ld(S2, S0, 0);
    e.bind(no_base);
    e.add(T0, S2, A1);
    e.st(Sp, 0, T0);
    e.shli(A0, T0, 4);
    e.addi(A0, A0, 8);
    // `DESC_EXT` without a mask marks a table: `_em_free` overwrites the tag word with its link
    // before it looks at the object, so the mark is in the descriptor.
    e.imm(A1, DESC_EXT);
    call_h(e, H::AllocRc);
    e.mov(S1, Ret);
    e.ld(T0, Sp, 0);
    e.st(S1, 0, T0);
    e.mov(T0, S0);
    e.mov(T1, S1);
    e.bind(copy);
    e.brz(S2, copied);
    e.ld(A4, T0, 8);
    e.st(T1, 8, A4);
    e.ld(A4, T0, 16);
    e.st(T1, 16, A4);
    e.dup(A4);
    e.addi(T0, T0, 16);
    e.addi(T1, T1, 16);
    e.addi(S2, S2, -1);
    e.jmp(copy);
    e.bind(copied);
    e.drop(S0);
    e.mov(Ret, S1);
    e.leave(1);

    // _em_ev_lookup(ev: borrowed, effect) -> borrowed handler; a later binding wins
    bind_h(e, H::EvLookup);
    let (scan, found, none) = (e.label(), e.label(), e.label());
    e.ld(T0, A0, 0);
    e.shli(T1, T0, 4);
    e.add(T1, T1, A0);
    e.bind(scan);
    e.brz(T0, none);
    e.ld(A2, T1, -8);
    e.br_eq(A2, A1, found);
    e.addi(T1, T1, -16);
    e.addi(T0, T0, -1);
    e.jmp(scan);
    e.bind(found);
    e.ld(T0, T1, 0);
    e.bind(none);
    e.mov(Ret, T0);
    e.ret();
}

fn frame_helpers<'a, E: M7Asm<'a>>(e: &mut E) {
    // _em_frame_push(fr: owned): appends the frame to the suspension that bubbles up
    bind_h(e, H::FramePush);
    let (first, set_tail) = (e.label(), e.label());
    e.ld(T0, St, SUSP_TAIL);
    e.brz(T0, first);
    e.st(T0, FR_NEXT, A0);
    e.jmp(set_tail);
    e.bind(first);
    e.st(St, SUSP_HEAD, A0);
    e.bind(set_tail);
    e.st(St, SUSP_TAIL, A0);
    e.ret();

    // _em_frame_free(fr): frees the block of a frame whose saved references were moved out. With
    // the reference mask cleared, `_em_free` returns the block and drops nothing.
    bind_h(e, H::FrameFree);
    e.ld(T0, A0, -8);
    e.shli(T0, T0, 2);
    e.shri(T0, T0, DESC_BIN_SHIFT + 2);
    e.shli(T0, T0, DESC_BIN_SHIFT);
    e.st(A0, -8, T0);
    let free = e.helper(H::Free);
    e.jmp(free);
}

// ---- The entry ----

/// Emits the entry of a module that needs the M7 state: runs `main` or the tests, reports how they
/// ended, and exits. Returns false if the plain entry does.
pub(super) fn entry<'a, E: M7Asm<'a>>(e: &mut E, run: &Run) -> bool {
    if !e.needs().needs_rt_state {
        return false;
    }
    match run {
        Run::Main(None) => return false,
        Run::Main(Some(id)) => {
            call_h(e, H::EnsureState);
            main_entry(e, *id);
        }
        Run::Tests(tests) => {
            call_h(e, H::EnsureState);
            tests_entry(e, tests);
        }
    }
    true
}

/// Runs the entry function; its value is in `S0`.
fn run_entry<'a, E: M7Asm<'a>>(e: &mut E, id: FnId) {
    let m = e.module();
    let is_ref = fn_ret_is_ref(m, &m.functions[id]);
    let l = e.fn_label(id);
    if m.functions[id].suspends && e.needs().scheduler.is_some() {
        e.lea(A0, l);
        e.imm(A1, u64::from(is_ref));
        call_h(e, H::Run);
    } else {
        e.imm(A0, 0);
        e.call(l);
    }
    e.mov(S0, Ret);
}

fn main_entry<'a, E: M7Asm<'a>>(e: &mut E, id: FnId) {
    let m = e.module();
    let ret = m.functions[id].ret;
    let is_ref = fn_ret_is_ref(m, &m.functions[id]);
    let is_exit_code = matches!(
        m.core.ty(ret),
        Type::Enum(id, _) if m.core.enums[*id].name.ends_with("ExitCode")
    );
    let (defect, plain, defect_done, failure, finish) =
        (e.label(), e.label(), e.label(), e.label(), e.label());
    run_entry(e, id);
    e.ld(T0, St, DEFECT);
    e.brnz(T0, defect);
    e.ld(T0, St, FAILURE);
    e.brnz(T0, failure);
    if is_exit_code && is_ref {
        let none = e.label();
        e.imm(S1, 0);
        // A run that ended without a value has the status 0.
        e.brz(S0, none);
        e.ld(S1, S0, 8);
        e.drop(S0);
        e.bind(none);
    } else if is_exit_code {
        e.mov(S1, S0);
    } else {
        if is_ref {
            e.drop(S0);
        }
        e.ld(S1, St, EXIT_CODE);
    }
    let not_closed = e.label();
    e.ld(T0, St, RT_STATE_STDOUT_CLOSED_OFF as i32);
    e.brz(T0, not_closed);
    e.imm(S1, 141);
    e.bind(not_closed);
    e.jmp(finish);

    e.bind(defect);
    e.ld(S0, St, DEFECT);
    e.sti(St, DEFECT, 0);
    let stdout_closed = e.label();
    e.ld(T0, St, RT_STATE_STDOUT_CLOSED_OFF as i32);
    e.brnz(T0, stdout_closed);
    br_not_interrupted(e, S0, plain);
    write_err(e, "interrupted\n");
    e.imm(S1, 130);
    e.jmp(defect_done);
    e.bind(plain);
    fiber::annotate_defect(e);
    write_err(e, "defect: ");
    e.mov(A0, S0);
    call_h(e, H::WriteErr);
    write_err(e, "\n");
    e.imm(S1, 101);
    e.jmp(defect_done);
    e.bind(stdout_closed);
    // Drop any pending failure before exiting 141 silently (matches C `em_exit`).
    e.ld(T0, St, FAILURE);
    e.sti(St, FAILURE, 0);
    e.drop(T0);
    e.imm(S1, 141);
    e.bind(defect_done);
    e.drop(S0);
    e.jmp(finish);

    e.bind(failure);
    e.ld(S0, St, FAILURE);
    e.sti(St, FAILURE, 0);
    let fail_closed = e.label();
    e.ld(T0, St, RT_STATE_STDOUT_CLOSED_OFF as i32);
    e.brnz(T0, fail_closed);
    e.mov(A0, S0);
    call_h(e, H::ShowError);
    e.mov(S0, Ret);
    let shown = e.label();
    e.ld(T0, St, DEFECT);
    e.brz(T0, shown);
    e.drop(S0);
    e.jmp(defect);
    e.bind(shown);
    e.ld(T0, St, RT_STATE_STDOUT_CLOSED_OFF as i32);
    e.brnz(T0, fail_closed);
    write_err(e, "error: ");
    e.mov(A0, S0);
    call_h(e, H::WriteErr);
    write_err(e, "\n");
    e.drop(S0);
    e.imm(S1, 1);
    e.jmp(finish);
    e.bind(fail_closed);
    e.drop(S0);
    e.imm(S1, 141);

    e.bind(finish);
    end_run(e);
    e.mov(S0, S1);
    e.finish_process();
}

fn end_run<'a, E: M7Asm<'a>>(e: &mut E) {
    if e.needs().needs_fiber_runtime {
        fiber::end_run(e);
    }
}

fn tests_entry<'a, E: M7Asm<'a>>(e: &mut E, tests: &[(String, FnId)]) {
    let message = e.label();
    for (name, id) in tests {
        let m = e.module();
        let is_ref = fn_ret_is_ref(m, &m.functions[*id]);
        let head = format!(
            "\u{1e}emela-test {{\"event\":\"result\",\"name\":\"{}\",\"outcome\":",
            json_escape(name)
        );
        let (defect, plain, failure, shown, next) =
            (e.label(), e.label(), e.label(), e.label(), e.label());
        run_entry(e, *id);
        e.ld(T0, St, DEFECT);
        e.brnz(T0, defect);
        e.ld(T0, St, FAILURE);
        e.brnz(T0, failure);
        if is_ref {
            e.drop(S0);
        }
        write_out(e, &format!("{head}\"ok\"}}\n"));
        e.jmp(next);

        e.bind(defect);
        e.ld(S0, St, DEFECT);
        e.sti(St, DEFECT, 0);
        br_not_interrupted(e, S0, plain);
        write_out(e, &format!("{head}\"interrupted\"}}\n"));
        e.jmp(next);
        e.bind(plain);
        fiber::annotate_defect(e);
        write_out(e, &format!("{head}\"defect\",\"message\":\""));
        e.mov(A0, S0);
        e.imm(A1, 1);
        e.call(message);
        e.jmp(next);

        e.bind(failure);
        e.ld(A0, St, FAILURE);
        e.sti(St, FAILURE, 0);
        call_h(e, H::ShowError);
        e.mov(S0, Ret);
        e.ld(S1, St, DEFECT);
        e.brz(S1, shown);
        // The `show` raised a defect, which is what the error reads as.
        e.sti(St, DEFECT, 0);
        e.drop(S0);
        e.mov(S0, S1);
        e.bind(shown);
        write_out(e, &format!("{head}\"error\",\"message\":\""));
        e.mov(A0, S0);
        e.imm(A1, 0);
        e.call(message);
        e.bind(next);
        end_run(e);
    }
    write_out(e, "\u{1e}emela-test {\"event\":\"done\"}\n");
    e.imm(S0, 0);
    e.finish_process();
    test_message(e, message);
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Emits `message(msg: owned, has_location)`, which ends a test's result line: the message as the
/// rest of a JSON string, the location of a failed assert, and the end of the line.
fn test_message<'a, E: M7Asm<'a>>(e: &mut E, l: E::L) {
    let escape = e.label();
    let no_location = e.label();
    e.bind(l);
    e.enter(0);
    e.mov(S0, A0);
    e.mov(S1, A1);
    e.call(escape);
    e.mov(S2, Ret);
    e.mov(A0, S2);
    call_h(e, H::WriteOut);
    e.drop(S2);
    e.brz(S1, no_location);
    e.ld32(T0, S0, AUX);
    e.brz(T0, no_location);
    e.br_eq_imm(T0, u64::from(AUX_SELF_REFERENCE), no_location);
    let base = e.interrupted();
    e.sext32(T0, T0);
    e.lea(T1, base);
    e.add(S1, T0, T1);
    write_out(e, "\",\"location\":\"");
    e.mov(A0, S1);
    e.call(escape);
    e.mov(S2, Ret);
    e.mov(A0, S2);
    call_h(e, H::WriteOut);
    e.drop(S2);
    e.bind(no_location);
    e.drop(S0);
    write_out(e, "\"}\n");
    e.leave(0);

    // escape(s: borrowed) -> the String with the escapes of a JSON string
    e.bind(escape);
    let (lp, plain, slash, newline, control, digit, end) = (
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
    );
    e.enter(0);
    e.mov(S0, A0);
    e.ld(T0, S0, 0);
    e.shli(T1, T0, 2);
    e.shli(T0, T0, 1);
    e.add(T0, T0, T1);
    e.addi(A0, T0, 16);
    e.imm(A1, 0);
    call_h(e, H::AllocRc);
    e.mov(S1, Ret);
    e.addi(A0, S1, 8);
    e.ld(A1, S0, 0);
    e.imm(A2, 8);
    let put = |e: &mut E, c: u8| {
        e.imm(T1, u64::from(c));
        e.stb(A0, T1);
        e.addi(A0, A0, 1);
    };
    e.bind(lp);
    e.brz(A1, end);
    e.ldb_idx(T0, S0, A2);
    e.addi(A2, A2, 1);
    e.addi(A1, A1, -1);
    e.br_eq_imm(T0, u64::from(b'"'), slash);
    e.br_eq_imm(T0, u64::from(b'\\'), slash);
    e.br_eq_imm(T0, u64::from(b'\n'), newline);
    e.br_ltu_imm(T0, 0x20, control);
    e.br_eq_imm(T0, 0x7f, control);
    e.bind(plain);
    e.stb(A0, T0);
    e.addi(A0, A0, 1);
    e.jmp(lp);
    e.bind(slash);
    put(e, b'\\');
    e.jmp(plain);
    e.bind(newline);
    put(e, b'\\');
    e.imm(T0, u64::from(b'n'));
    e.jmp(plain);
    e.bind(control);
    for c in *b"\\u00" {
        put(e, c);
    }
    // The high digit is 0, 1 or 7.
    e.shri(T1, T0, 4);
    e.addi(A3, T1, i32::from(b'0'));
    e.stb(A0, A3);
    e.addi(A0, A0, 1);
    e.shli(T1, T1, 4);
    e.sub(T0, T0, T1);
    e.br_ltu_imm(T0, 10, digit);
    e.addi(T0, T0, i32::from(b'a' - b'0' - 10));
    e.bind(digit);
    e.addi(T0, T0, i32::from(b'0'));
    e.jmp(plain);
    e.bind(end);
    e.imm(T1, 0);
    e.stb(A0, T1);
    e.sub(T0, A0, S1);
    e.addi(T0, T0, -8);
    e.st(S1, 0, T0);
    e.mov(Ret, S1);
    e.leave(0);
}

// ---- Statements ----

pub(super) fn error_aux(id: EnumId) -> u64 {
    u64::from(u32::from(id.into_raw())) + 1
}

/// Emits a `let`: the value, then the ways on in the order suspension, defect, failure.
#[allow(clippy::too_many_arguments)]
pub(super) fn stmt_let<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &mut E::Ctx,
    dst: Option<VarId>,
    value: &Value,
    on_defect: Option<SeqId>,
    on_suspend: Option<&Suspend>,
    reuse: Option<VarId>,
) {
    if let (Value::Coerce(src), Some(d)) = (value, dst)
        && e.needs().needs_fiber_runtime
        && (f.vars[*src].repr == Repr::Ref) != (f.vars[d].repr == Repr::Ref)
    {
        fiber::coerce(e, f, ctx, *src, d);
    } else if let Value::Builtin {
        op: Builtin::ArrayMapRange,
        args,
    } = value
        && e.needs().needs_rt_state
    {
        array_map_range(e, f, ctx, dst, args);
    } else {
        e.plain_value(f, ctx, dst, value, reuse);
    }
    if let Some(edge) = on_suspend {
        suspend_edge(e, f, ctx, dst, edge);
    }
    if let Some(landing) = on_defect {
        let skip = e.label();
        e.ld(T0, St, DEFECT);
        e.brz(T0, skip);
        e.landing(f, ctx, landing);
        e.bind(skip);
    }
    let (Value::Call { on_fail, .. } | Value::Fiber { on_fail, .. }) = value else {
        return;
    };
    match on_fail {
        Some(OnFail::Handle { error, body }) => {
            let skip = e.label();
            e.ld(T0, St, FAILURE);
            e.brz(T0, skip);
            e.sti(St, FAILURE, 0);
            e.st_var(ctx, *error, T0);
            e.landing(f, ctx, *body);
            e.bind(skip);
        }
        Some(OnFail::Break(_) | OnFail::Propagate) => {
            e.unsupported(format!("Flow IR failure edge in `{}`", f.name));
        }
        None => {}
    }
}

/// The way on when the value suspended: saves the live variables in a frame, adds it to the
/// suspension and returns to the caller, which does the same.
fn suspend_edge<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &mut E::Ctx,
    dst: Option<VarId>,
    edge: &Suspend,
) {
    let resume = e.label();
    e.ld(T0, St, SUSPENDING);
    e.brz(T0, resume);
    let words = 3 + edge.saved.len();
    let refs = edge
        .saved
        .iter()
        .enumerate()
        .filter(|&(_, &v)| f.vars[v].repr == Repr::Ref)
        .map(|(i, _)| 3 + i);
    if words <= 56 {
        let mask = refs.fold(0b100u64, |m, i| m | 1 << i);
        e.alloc(words * 8, mask);
    } else {
        let mut masks = vec![0u64; words.div_ceil(64)];
        masks[0] = 0b100;
        for i in refs {
            masks[i / 64] |= 1 << (i % 64);
        }
        e.alloc_ext(words * 8, ext_mask_blob(&masks));
    }
    e.mov(T0, Ret);
    let entry = e.resume_label(e.fn_id(ctx));
    e.lea(T1, entry);
    e.st(T0, 0, T1);
    let is_ref = fn_ret_is_ref(e.module(), f);
    e.imm(T1, u64::from(edge.state) | u64::from(is_ref) << 32);
    e.st(T0, FR_STATE, T1);
    e.sti(T0, FR_NEXT, 0);
    for (i, &v) in edge.saved.iter().enumerate() {
        e.ld_var(ctx, A4, v);
        e.st(T0, FR_SAVED + 8 * i as i32, A4);
    }
    e.mov(A0, T0);
    call_h(e, H::FramePush);
    e.imm(Ret, 0);
    let epilogue = e.epilogue(ctx);
    e.jmp(epilogue);
    e.bind(resume);
    e.resumes(ctx)
        .push((edge.state, edge.saved.clone(), dst, resume));
}

fn ext_mask_blob(masks: &[u64]) -> Vec<u8> {
    let mut blob = (masks.len() as u64).to_le_bytes().to_vec();
    for m in masks {
        blob.extend_from_slice(&m.to_le_bytes());
    }
    blob
}

/// Emits the resume entry of a state machine: `(frame, input) -> word`. It restores the variables
/// of the frame's state, frees the frame, and goes on after the value that suspended. A failure or
/// defect passed in is already in its slot, so the edges of the statement pick it up.
pub(super) fn resume_dispatch<'a, E: M7Asm<'a>>(e: &mut E, ctx: &mut E::Ctx, fn_id: FnId) {
    let entry = e.resume_label(fn_id);
    let (fr_slot, in_slot) = e.resume_slots(ctx);
    e.bind(entry);
    e.prologue(ctx);
    e.st_slot(fr_slot, A0);
    e.st_slot(in_slot, A1);
    e.ld(T0, A0, FR_STATE);
    e.low32(T0, T0);
    for (state, saved, dst, resume) in std::mem::take(e.resumes(ctx)) {
        let next = e.label();
        e.br_ne_imm(T0, u64::from(state), next);
        e.ld_slot(T1, fr_slot);
        for (i, &v) in saved.iter().enumerate() {
            e.ld(A4, T1, FR_SAVED + 8 * i as i32);
            e.st_var(ctx, v, A4);
        }
        e.mov(A0, T1);
        call_h(e, H::FrameFree);
        if let Some(d) = dst {
            e.ld_slot(A4, in_slot);
            e.st_var(ctx, d, A4);
        }
        e.jmp(resume);
        e.bind(next);
    }
    e.imm(A0, 101);
    call_h(e, H::Exit);
}

/// Whether the operands must be copied to the stack before a helper call: a function without
/// control edges may keep them in caller-saved registers.
fn stash<'a, E: M7Asm<'a>>(e: &mut E, ctx: &E::Ctx, ops: &[Operand]) -> u32 {
    if ops.is_empty() || e.has_edges(ctx) {
        return 0;
    }
    let bytes = stack_bytes(ops.len());
    e.sp_sub(bytes);
    for (i, op) in ops.iter().enumerate() {
        // Not a temporary: those hold variables here, while argument registers never do.
        e.ld_op(ctx, A0, op);
        e.st(Sp, 8 * i as i32, A0);
    }
    bytes
}

fn stack_bytes(words: usize) -> u32 {
    ((words * 8 + 15) & !15) as u32
}

/// Loads an operand that [`stash`] may have copied, `sp_off` above the stack pointer.
fn ld_stashed<'a, E: M7Asm<'a>>(
    e: &mut E,
    ctx: &E::Ctx,
    d: R,
    ops: &[Operand],
    i: usize,
    stashed: u32,
) {
    if stashed == 0 {
        e.ld_op(ctx, d, &ops[i]);
    } else {
        e.ld(d, Sp, 8 * i as i32);
    }
}

/// Handler methods are ordinary closures. A suspending method returns on the caller's fiber.
#[allow(clippy::too_many_arguments)]
pub(super) fn callee_op<'a, E: M7Asm<'a>>(
    e: &mut E,
    ctx: &E::Ctx,
    dst: Option<VarId>,
    handler: VarId,
    _effect: EffectId,
    op: usize,
    args: &[Operand],
) {
    let mut ops = vec![Operand::Var(handler)];
    ops.extend_from_slice(args);
    let stashed = stash(e, ctx, &ops);
    let total = ops.len();
    let pushed = stack_bytes(total.saturating_sub(8));
    if pushed > 0 {
        e.sp_sub(pushed);
        for (i, arg) in ops.iter().enumerate().skip(8) {
            if stashed == 0 {
                e.ld_op(ctx, T0, arg);
            } else {
                e.ld(T0, Sp, pushed as i32 + 8 * i as i32);
            }
            e.st(Sp, 8 * (i as i32 - 8), T0);
        }
    }
    for (i, arg) in ops.iter().enumerate().take(8) {
        if stashed == 0 {
            e.ld_arg(ctx, i, arg);
        } else {
            e.ld_arg_sp(i, pushed as i32 + 8 * i as i32);
        }
    }
    e.ld(A0, A0, 8 * (op as i32 + 1));
    e.call_closure();
    if pushed + stashed > 0 {
        e.sp_add(pushed + stashed);
    }
    if let Some(d) = dst {
        e.st_var(ctx, d, Ret);
    }
}

/// Emits handlers, evidence tables and fiber operations. The views of errors are
/// per ISA, since they must not touch the registers of leaf functions.
pub(super) fn effect_value<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &E::Ctx,
    dst: Option<VarId>,
    value: &Value,
) {
    match value {
        Value::Handler { name, ops, .. } => {
            let Some(d) = dst else { return };
            let ops: Vec<Operand> = ops.iter().map(|&v| Operand::Var(v)).collect();
            let stashed = stash(e, ctx, &ops);
            let bytes = 8 * (1 + ops.len());
            match compute_ref_mask_bits(f, 1, &ops) {
                Some(mask) => e.alloc(bytes, mask),
                None => e.alloc_ext(bytes, super::build_ext_mask_blob(f, 1, &ops)),
            }
            e.mov(T0, Ret);
            let name = e.intern(name);
            e.lea(T1, name);
            e.st(T0, 0, T1);
            for i in 0..ops.len() {
                ld_stashed(e, ctx, T1, &ops, i, stashed);
                e.st(T0, 8 * (i as i32 + 1), T1);
            }
            if stashed > 0 {
                e.sp_add(stashed);
            }
            e.st_var(ctx, d, T0);
        }
        Value::EvExtend { base, bindings } => {
            let Some(d) = dst else { return };
            let mut ops = vec![base.map_or(Operand::Const(Const::Unit), Operand::Var)];
            ops.extend(bindings.iter().map(|&(_, h)| Operand::Var(h)));
            let stashed = stash(e, ctx, &ops);
            ld_stashed(e, ctx, A0, &ops, 0, stashed);
            let n = bindings.len();
            e.imm(A1, n as u64);
            call_h(e, H::EvNew);
            e.mov(T0, Ret);
            // T1 is the end of the table; the new entries are the last `n`.
            e.ld(T1, T0, 0);
            e.shli(T1, T1, 4);
            e.add(T1, T1, T0);
            for (i, &(effect, _)) in bindings.iter().enumerate() {
                let at = 8 - 16 * (n - i) as i32;
                e.sti(T1, at, u64::from(u32::from(effect.into_raw())));
                ld_stashed(e, ctx, A4, &ops, i + 1, stashed);
                e.st(T1, at + 8, A4);
            }
            if stashed > 0 {
                e.sp_add(stashed);
            }
            e.st_var(ctx, d, T0);
        }
        Value::EvLookup { ev, effect } => {
            let Some(d) = dst else { return };
            e.ld_var(ctx, A0, *ev);
            e.imm(A1, u64::from(u32::from(effect.into_raw())));
            call_h(e, H::EvLookup);
            e.st_var(ctx, d, Ret);
        }
        Value::Fiber { op, args, .. } => fiber::value(e, f, ctx, dst, *op, args),
        Value::Const(_)
        | Value::Prim { .. }
        | Value::Call { .. }
        | Value::Builtin { .. }
        | Value::Runtime { .. }
        | Value::Make { .. }
        | Value::Field { .. }
        | Value::Tag(_)
        | Value::Tuple(_)
        | Value::TupleGet { .. }
        | Value::List { .. }
        | Value::ListIsEmpty(_)
        | Value::ListHead(_)
        | Value::ListTail(_)
        | Value::FnRef(_)
        | Value::Closure(_)
        | Value::MakeClosure { .. }
        | Value::EnvGet { .. }
        | Value::Coerce(_)
        | Value::IsError { .. }
        | Value::AsError { .. } => {
            e.unsupported(format!("unexpected value in `{}`", f.name));
        }
    }
}

pub(super) fn runtime_op<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &E::Ctx,
    dst: Option<VarId>,
    op: RuntimeOp,
    args: &[Operand],
) {
    match op {
        RuntimeOp::Defect => {
            e.ld_op(ctx, A0, &args[0]);
            call_h(e, H::Raise);
        }
        RuntimeOp::DefectAt => raise_at(e, ctx, &args[0], args.get(1)),
        RuntimeOp::DefectTake => {
            call_h(e, H::DefectTake);
            if let Some(d) = dst {
                e.st_var(ctx, d, Ret);
            }
        }
        RuntimeOp::DefectResume => {
            e.ld_op(ctx, A0, &args[0]);
            e.st(St, DEFECT, A0);
        }
        RuntimeOp::Release => unreachable!("release in Heap IR"),
        RuntimeOp::ReleaseFailed
        | RuntimeOp::ReleaseRaised
        | RuntimeOp::Released
        | RuntimeOp::Hold
        | RuntimeOp::Unhold
        | RuntimeOp::Point => fiber::runtime(e, ctx, op, args),
        RuntimeOp::ArrayOwn | RuntimeOp::ArrayNew => {
            array_alloc(
                e,
                f,
                ctx,
                dst,
                args,
                if op == RuntimeOp::ArrayOwn {
                    ArrayInit::Copy
                } else {
                    ArrayInit::Uninit
                },
            );
        }
        RuntimeOp::ShowString | RuntimeOp::Concat | RuntimeOp::DebugPrint => {
            unreachable!("non-M7 RuntimeOp")
        }
    }
}

/// Raises the message as a defect with the source location of a failed assert. The location (a
/// static String) travels in the `aux` word of a copy of the message, as its distance from the
/// interruption object, through every `defect_take` and note; only test results show it.
fn raise_at<'a, E: M7Asm<'a>>(e: &mut E, ctx: &E::Ctx, msg: &Operand, at: Option<&Operand>) {
    let Some(Operand::Const(Const::String(at))) = at else {
        e.ld_op(ctx, A0, msg);
        call_h(e, H::Raise);
        return;
    };
    e.sp_sub(16);
    e.ld_op(ctx, T0, msg);
    e.st(Sp, 0, T0);
    concat_parts(e, 1);
    e.st(Sp, 0, Ret);
    e.mov(A0, Ret);
    let (at, base) = (e.intern(at), e.interrupted());
    e.lea(T0, at);
    e.lea(T1, base);
    e.sub(T0, T0, T1);
    e.st32(A0, AUX, T0);
    call_h(e, H::Raise);
    e.ld(T0, Sp, 0);
    e.drop(T0);
    e.sp_add(16);
}

pub(super) fn builtin_defect<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &E::Ctx,
    op: Builtin,
    args: &[Operand],
) {
    if op == Builtin::Panic {
        e.ld_op(ctx, A0, &args[0]);
        call_h(e, H::Raise);
    } else if op == Builtin::AssertFail {
        raise_at(e, ctx, &args[0], args.get(1));
    } else if op == Builtin::Todo {
        let msg = e.intern("not yet implemented");
        e.lea(A0, msg);
        call_h(e, H::Raise);
    } else {
        e.unsupported(format!("unexpected builtin `{op:?}` in `{}`", f.name));
    }
}

/// Raises the defect of `Array.set` at the position in `S1` of an array of size `S0`. Clobbers both.
/// Returns whether the code goes on after it.
pub(super) fn array_set_oob<'a, E: M7Asm<'a>>(e: &mut E) -> bool {
    e.sp_sub(32);
    part(e, 0, "Array.set was given position ");
    e.mov(A0, S1);
    call_h(e, H::IntToStr);
    e.st(Sp, 8, Ret);
    part(e, 16, " in an array of size ");
    e.mov(A0, S0);
    call_h(e, H::IntToStr);
    e.st(Sp, 24, Ret);
    concat_parts(e, 4);
    e.mov(S0, Ret);
    for number in [8, 24] {
        e.ld(S1, Sp, number);
        e.drop(S1);
    }
    e.sp_add(32);
    e.mov(A0, S0);
    if !e.needs().needs_rt_state {
        let l = e.helper(H::DefectStr);
        e.jmp(l);
        return false;
    }
    call_h(e, H::Raise);
    e.drop(S0);
    true
}

pub(super) fn outcome_term<'a, E: M7Asm<'a>>(e: &mut E, ctx: &E::Ctx, term: &Term) {
    match term {
        Term::Fail(v) => {
            e.ld_op(ctx, T0, v);
            e.st(St, FAILURE, T0);
        }
        Term::Unwind => {}
        Term::Yield(_)
        | Term::Return(_)
        | Term::Break { .. }
        | Term::Recur(_)
        | Term::Unreachable
        | Term::Defect(..) => unreachable!("non-M7 Term"),
    }
    e.imm(Ret, 0);
    let epilogue = e.epilogue(ctx);
    e.jmp(epilogue);
}

pub(super) fn array_builtin<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &E::Ctx,
    dst: Option<VarId>,
    op: Builtin,
    args: &[Operand],
) {
    if op == Builtin::ArrayFill {
        array_alloc(e, f, ctx, dst, args, ArrayInit::Fill);
        return;
    }
    debug_assert_eq!(op, Builtin::ArrayStoreUnchecked);
    e.ld_op(ctx, A0, &args[0]);
    e.ld_op(ctx, A1, &args[1]);
    e.ld_op(ctx, A2, &args[2]);
    e.low32(A1, A1);
    e.shli(A1, A1, 3);
    e.add(T0, A0, A1);
    e.st(T0, 8, A2);
    if let Some(d) = dst {
        e.st_var(ctx, d, A0);
    }
}

#[derive(PartialEq)]
enum ArrayInit {
    Uninit,
    Copy,
    Fill,
}

/// S0 holds the fill value or consumed source, S1 the count and S2 the new array.
/// Count down from the length, since slot zero holds the length itself.
fn array_alloc<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &E::Ctx,
    dst: Option<VarId>,
    args: &[Operand],
    init: ArrayInit,
) {
    let refs = dst.is_some_and(|d| array_elem_is_ref(&e.module().core, f.vars[d].ty));
    let (body, over) = (e.label(), e.label());
    if init == ArrayInit::Fill && args.len() == 1 {
        // LIR erases unit arguments. Keep a zero word for each unit element.
        e.imm(A0, 0);
        e.ld_op(ctx, A1, &args[0]);
    } else {
        e.ld_op(ctx, A0, &args[0]);
        if init != ArrayInit::Copy {
            e.ld_op(ctx, A1, &args[1]);
        }
    }
    e.call(body);
    e.jmp(over);
    e.bind(body);
    if init == ArrayInit::Copy {
        let shared = e.label();
        e.ld32(T0, A0, -16);
        e.br_ne_imm(T0, 1, shared);
        e.mov(Ret, A0);
        e.ret();
        e.bind(shared);
    }
    e.enter(0);
    e.mov(S0, A0);
    if init == ArrayInit::Copy {
        e.ld(S1, S0, 0);
    } else {
        e.sext32(S1, A1);
        if init == ArrayInit::Uninit {
            e.sext32(S0, S0);
            e.sub(S1, S1, S0);
        }
        let (empty, ready) = (e.label(), e.label());
        e.br_lez(S1, empty);
        e.jmp(ready);
        e.bind(empty);
        e.imm(S1, 0);
        e.bind(ready);
    }
    e.shli(A0, S1, 3);
    e.addi(A0, A0, 8);
    e.imm(A1, if refs { super::DESC_REF_ARRAY } else { 0 });
    call_h(e, H::AllocRc);
    e.mov(S2, Ret);
    e.st(S2, 0, S1);
    if init != ArrayInit::Uninit {
        let (lp, done) = (e.label(), e.label());
        e.bind(lp);
        e.brz(S1, done);
        e.shli(T0, S1, 3);
        if init == ArrayInit::Copy {
            e.add(T1, S0, T0);
            e.ld(A0, T1, 0);
        } else {
            e.mov(A0, S0);
        }
        e.add(T1, S2, T0);
        e.st(T1, 0, A0);
        if refs {
            e.dup(A0);
        }
        e.addi(S1, S1, -1);
        e.jmp(lp);
        e.bind(done);
        if init == ArrayInit::Copy {
            e.drop(S0);
        }
    }
    e.mov(Ret, S2);
    e.leave(0);
    e.bind(over);
    if let Some(d) = dst {
        e.st_var(ctx, d, Ret);
    }
}

/// `Array.map_range` that stops at the first element whose function raises a defect. The loop is a
/// local subroutine, so that it can use callee-saved registers in any function.
fn array_map_range<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &E::Ctx,
    dst: Option<VarId>,
    args: &[Operand],
) {
    let is_ref = dst.is_some_and(|d| array_elem_is_ref(&e.module().core, f.vars[d].ty));
    let (body, over) = (e.label(), e.label());
    e.ld_op(ctx, A0, &args[0]);
    e.ld_op(ctx, A1, &args[1]);
    e.ld_op(ctx, A2, &args[2]);
    e.call(body);
    e.jmp(over);

    // locals: [0] = lo, [1] = the function
    e.bind(body);
    let (lp, done, count_ok, defect) = (e.label(), e.label(), e.label(), e.label());
    e.enter(2);
    e.sext32(A0, A0);
    e.sext32(A1, A1);
    e.st(Sp, 0, A0);
    e.st(Sp, 8, A2);
    e.sub(S1, A1, A0);
    let empty = e.label();
    e.br_lez(S1, empty);
    e.jmp(count_ok);
    e.bind(empty);
    e.imm(S1, 0);
    e.bind(count_ok);
    e.shli(A0, S1, 3);
    e.addi(A0, A0, 8);
    e.imm(A1, if is_ref { super::DESC_REF_ARRAY } else { 0 });
    call_h(e, H::AllocRc);
    e.mov(S0, Ret);
    // The length grows with the elements, so that a partial array can be dropped.
    e.sti(S0, 0, 0);
    e.imm(S2, 0);
    e.bind(lp);
    e.br_eq(S2, S1, done);
    e.ld(A0, Sp, 8);
    e.ld(T0, Sp, 0);
    e.add(A1, T0, S2);
    e.low32(A1, A1);
    e.imm(A2, 0);
    e.call_closure();
    e.mov(A4, Ret);
    e.ld(T0, St, DEFECT);
    e.brnz(T0, defect);
    e.addi(S2, S2, 1);
    e.shli(T1, S2, 3);
    e.add(T1, T1, S0);
    e.st(T1, 0, A4);
    e.st(S0, 0, S2);
    e.jmp(lp);
    e.bind(defect);
    e.drop(S0);
    e.imm(S0, 0);
    e.bind(done);
    e.mov(Ret, S0);
    e.leave(2);

    e.bind(over);
    if let Some(d) = dst {
        e.st_var(ctx, d, Ret);
    }
}

// ---- AArch64 ----

/// Scratch registers the shared code never names.
const X9: u32 = 9;
const X10: u32 = 10;
const XZR: u32 = 31;

fn x(r: R) -> u32 {
    match r {
        A0 | Ret => 0,
        A1 => 1,
        A2 => 2,
        A3 => 3,
        A4 => 4,
        T0 => 12,
        T1 => 13,
        S0 => 19,
        S1 => 20,
        S2 => 21,
        St => 28,
        Sp => 31,
    }
}

impl AArch64Emitter<'_> {
    /// Loads or stores (`store`) a word at any offset. Clobbers `x17` for a far negative one.
    fn m7_mem(&mut self, store: bool, r: u32, base: u32, off: i32) {
        let (base, off) = if off < -256 {
            debug_assert!(base != XZR);
            self.buf.load_imm64(17, u64::from(off.unsigned_abs()));
            self.buf.sub_reg(true, 17, base, 17);
            (17, 0)
        } else {
            (base, off)
        };
        match (off < 0, store) {
            (true, true) => self.buf.stur64(r, base, off),
            (true, false) => self.buf.ldur64(r, base, off),
            (false, true) => self.buf.str_uoff64(r, base, off as u32),
            (false, false) => self.buf.ldr_uoff64(r, base, off as u32),
        }
    }
}

impl<'a> M7Asm<'a> for AArch64Emitter<'a> {
    type L = Label;
    type Ctx = FnCtx;

    fn module(&self) -> &'a Module {
        self.m
    }
    fn needs(&self) -> EffectRuntimeNeeds {
        self.effect_needs
    }
    fn unsupported(&mut self, message: String) {
        self.errors
            .push(AsmError::new(AsmErrorKind::Unsupported, message));
    }
    fn fiber_label(&self, index: usize) -> Label {
        self.fiber_labels[index]
    }
    fn none(&mut self) -> Label {
        self.intern_static_ctor(1)
    }
    fn helper(&self, h: H) -> Label {
        match h {
            H::AllocRc => self.alloc_rc_helper,
            H::Free => self.free_helper,
            H::ConcatN => self.concat_n_helper,
            H::IntToStr => self.int_to_str_helper,
            H::DefectStr => self.defect_str_helper,
            H::WriteErr => self.write_stderr_helper,
            H::WriteOut => self.write_stdout_helper,
            H::Exit => self.exit_helper,
            H::EnsureState => self.ensure_rt_state_helper,
            H::FrameFree => self.frame_free_helper,
            H::Raise => self.raise_helper,
            H::DefectTake => self.defect_take_helper,
            H::DefectResume => self.defect_resume_helper,
            H::ShowError => self.show_error_helper,
            H::EvNew => self.ev_new_helper,
            H::EvLookup => self.ev_lookup_helper,
            H::FramePush => self.frame_push_helper,
            H::Run => self.run_helper,
        }
    }
    fn fn_label(&self, id: FnId) -> Label {
        self.fn_labels[&id]
    }
    fn resume_label(&self, id: FnId) -> Label {
        self.fn_resume_labels[&id]
    }
    fn intern(&mut self, s: &str) -> Label {
        self.intern_string(s)
    }
    fn interrupted(&mut self) -> Label {
        if let Some(l) = self.interrupted_obj {
            return l;
        }
        let l = self
            .buf
            .add_static_obj_with_aux(AUX_INTERRUPTED, vec![0u8; 16]);
        self.interrupted_obj = Some(l);
        l
    }

    fn label(&mut self) -> Label {
        self.buf.new_label()
    }
    fn bind(&mut self, l: Label) {
        self.buf.bind(l);
    }
    fn jmp(&mut self, l: Label) {
        self.buf.b(l);
    }
    fn lea(&mut self, d: R, l: Label) {
        self.buf.adr(x(d), l);
    }
    fn call(&mut self, l: Label) {
        self.buf.bl(l);
    }
    fn call_r(&mut self, r: R) {
        self.buf.blr(x(r));
    }
    fn call_closure(&mut self) {
        self.buf.ldr_uoff64(16, 0, 0);
        self.buf.blr(16);
    }
    fn mov(&mut self, d: R, s: R) {
        if s == Sp {
            self.buf.mov_sp_to_reg(x(d));
        } else if x(d) != x(s) {
            self.buf.mov_reg(x(d), x(s));
        }
    }
    fn imm(&mut self, d: R, v: u64) {
        self.buf.load_imm64(x(d), v);
    }
    fn ld(&mut self, d: R, base: R, off: i32) {
        self.m7_mem(false, x(d), x(base), off);
    }
    fn st(&mut self, base: R, off: i32, s: R) {
        self.m7_mem(true, x(s), x(base), off);
    }
    fn sti(&mut self, base: R, off: i32, v: u64) {
        let r = if v == 0 {
            XZR
        } else {
            self.buf.load_imm64(X9, v);
            X9
        };
        self.m7_mem(true, r, x(base), off);
    }
    fn ld32(&mut self, d: R, base: R, off: i32) {
        self.buf.ldur32(x(d), x(base), off);
    }
    fn st32(&mut self, base: R, off: i32, s: R) {
        self.buf.stur32(x(s), x(base), off);
    }
    fn ldb_idx(&mut self, d: R, base: R, idx: R) {
        self.buf.ldrb_reg(x(d), x(base), x(idx));
    }
    fn stb(&mut self, base: R, s: R) {
        self.buf.strb_uoff(x(s), x(base), 0);
    }
    fn addi(&mut self, d: R, s: R, v: i32) {
        if v < 0 {
            self.buf.sub_imm64(x(d), x(s), v.unsigned_abs());
        } else {
            self.buf.add_imm64(x(d), x(s), v as u32);
        }
    }
    fn add(&mut self, d: R, a: R, b: R) {
        self.buf.add_reg(true, x(d), x(a), x(b));
    }
    fn sub(&mut self, d: R, a: R, b: R) {
        self.buf.sub_reg(true, x(d), x(a), x(b));
    }
    fn shli(&mut self, d: R, s: R, k: u32) {
        self.buf.lsl_imm64(x(d), x(s), k);
    }
    fn shri(&mut self, d: R, s: R, k: u32) {
        self.buf.lsr_imm64(x(d), x(s), k);
    }
    fn low32(&mut self, d: R, s: R) {
        self.buf.uxtw(x(d), x(s));
    }
    fn sext32(&mut self, d: R, s: R) {
        self.buf.sxtw(x(d), x(s));
    }
    fn brz(&mut self, r: R, l: Label) {
        self.buf.cbz(true, x(r), l);
    }
    fn brnz(&mut self, r: R, l: Label) {
        self.buf.cbnz(true, x(r), l);
    }
    fn br_lez(&mut self, r: R, l: Label) {
        self.buf.cmp_imm(true, x(r), 0);
        self.buf.b_cond(Cond::Le, l);
    }
    fn br_eq(&mut self, a: R, b: R, l: Label) {
        self.buf.cmp_reg(true, x(a), x(b));
        self.buf.b_cond(Cond::Eq, l);
    }
    fn br_ne(&mut self, a: R, b: R, l: Label) {
        self.buf.cmp_reg(true, x(a), x(b));
        self.buf.b_cond(Cond::Ne, l);
    }
    fn br_eq_imm(&mut self, r: R, v: u64, l: Label) {
        self.buf.load_imm64(X9, v);
        self.buf.cmp_reg(true, x(r), X9);
        self.buf.b_cond(Cond::Eq, l);
    }
    fn br_ne_imm(&mut self, r: R, v: u64, l: Label) {
        self.buf.load_imm64(X9, v);
        self.buf.cmp_reg(true, x(r), X9);
        self.buf.b_cond(Cond::Ne, l);
    }
    fn br_ltu_imm(&mut self, r: R, v: u64, l: Label) {
        self.buf.load_imm64(X9, v);
        self.buf.cmp_reg(true, x(r), X9);
        self.buf.b_cond(Cond::Cc, l);
    }
    fn enter(&mut self, n: usize) {
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.mov_sp_to_reg(29);
        self.buf.stp_pre(19, 20, 31, -16);
        // x22 only pairs x21.
        self.buf.stp_pre(21, 22, 31, -16);
        if n > 0 {
            self.sp_sub(stack_bytes(n));
        }
    }
    fn leave(&mut self, n: usize) {
        if n > 0 {
            self.sp_add(stack_bytes(n));
        }
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();
    }
    fn ret(&mut self) {
        self.buf.ret();
    }
    fn dup(&mut self, r: R) {
        self.emit_inline_dup(x(r));
    }
    fn drop(&mut self, r: R) {
        self.emit_inline_drop(x(r));
    }
    fn alloc(&mut self, bytes: usize, mask: u64) {
        self.emit_inline_alloc_rc(bytes as u32, mask, 0);
    }
    fn alloc_ext(&mut self, bytes: usize, blob: Vec<u8>) {
        let l = self.intern_ext_desc_blob(blob);
        self.buf.load_imm64(0, bytes as u64);
        self.buf.adr(1, l);
        self.buf.load_imm64(X9, DESC_EXT);
        self.buf.orr_reg(true, 1, 1, X9);
        self.buf.bl(self.alloc_rc_helper);
    }

    fn map_first_slab(&mut self) {
        let slab_bytes = self.slab_chunk_bytes();
        if slab_bytes == 0 {
            let msg = self.intern_string("out of memory: runtime allocator is none");
            self.buf.adr(0, msg);
            self.buf.b(self.defect_str_helper);
            return;
        }
        self.emit_os_mmap_imm(slab_bytes);
        self.buf.mov_reg(28, 0);
        self.buf.load_imm64(X9, u64::from(RT_STATE_INIT_SKIP));
        self.buf.add_reg(true, 27, 0, X9);
        self.buf.load_imm64(X9, u64::from(slab_bytes));
        self.buf.add_reg(true, X9, 0, X9);
        self.buf.str_uoff64(X9, 28, 0);
    }
    fn finish_process(&mut self) {
        self.emit_const_cleanup();
        self.emit_leak_check_and_exit(x(S0));
    }

    fn fn_id(&self, ctx: &FnCtx) -> FnId {
        ctx.fn_id
    }
    fn epilogue(&self, ctx: &FnCtx) -> Label {
        ctx.epilogue
    }
    fn prologue(&mut self, ctx: &FnCtx) {
        self.emit_fn_prologue(ctx);
    }
    fn has_edges(&self, ctx: &FnCtx) -> bool {
        ctx.has_control_edges
    }
    fn resume_slots(&self, ctx: &FnCtx) -> (i32, i32) {
        ctx.resume_fr_slot
            .zip(ctx.resume_in_slot)
            .expect("a state machine has resume slots")
    }
    fn resumes<'c>(&self, ctx: &'c mut FnCtx) -> &'c mut Vec<Resume<Label>> {
        &mut ctx.resumes
    }
    fn ld_slot(&mut self, d: R, slot: i32) {
        self.m7_mem(false, x(d), 29, -slot);
    }
    fn st_slot(&mut self, slot: i32, s: R) {
        self.m7_mem(true, x(s), 29, -slot);
    }
    fn ld_var(&mut self, ctx: &FnCtx, d: R, v: VarId) {
        self.load_var(ctx, v, x(d));
    }
    fn st_var(&mut self, ctx: &FnCtx, v: VarId, s: R) {
        self.store_var(ctx, v, x(s));
    }
    fn ld_op(&mut self, ctx: &FnCtx, d: R, op: &Operand) {
        self.load_operand(ctx, op, x(d));
    }
    fn ld_arg(&mut self, ctx: &FnCtx, i: usize, op: &Operand) {
        self.load_operand(ctx, op, i as u32);
    }
    fn ld_arg_sp(&mut self, i: usize, off: i32) {
        self.m7_mem(false, i as u32, 31, off);
    }
    fn sp_sub(&mut self, bytes: u32) {
        self.sub_sp(bytes);
    }
    fn sp_add(&mut self, mut bytes: u32) {
        while bytes > 0 {
            let step = bytes.min(4080);
            self.buf.add_imm64(31, 31, step);
            bytes -= step;
        }
    }
    fn plain_value(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        dst: Option<VarId>,
        value: &Value,
        reuse: Option<VarId>,
    ) {
        self.emit_value(f, ctx, dst, value, reuse);
    }
    fn landing(&mut self, f: &Function, ctx: &mut FnCtx, seq: SeqId) {
        self.emit_seq(f, ctx, seq, None);
    }
}

impl AArch64Emitter<'_> {
    /// Emits the M7 runtime helpers the module needs (`self.effect_needs`).
    pub(super) fn emit_m7_runtime_helpers(&mut self) {
        runtime_helpers(self);
    }

    /// Emits the entry of a module that needs the M7 state. Returns `false` otherwise, so that pure
    /// programs keep the minimal entry point.
    pub(super) fn emit_m7_entry(&mut self, run: &Run) -> bool {
        entry(self, run)
    }

    /// Hook inside `_em_free` (after `cur_reg` was popped and `live_count` decremented) that walks
    /// the handlers of an evidence table, whose descriptor cannot tell them from the effect ids.
    pub(super) fn emit_m7_free_evidence_check(
        &mut self,
        cur_reg: u32,
        worklist_reg: u32,
        fr_reclaim: Label,
    ) {
        if !self.effect_needs.needs_ev_helpers {
            return;
        }
        let other = self.buf.new_label();
        let lp = self.buf.new_label();
        self.buf.ldur64(X9, cur_reg, -8);
        self.buf.lsl_imm64(X10, X9, 64 - DESC_BIN_SHIFT);
        self.buf.cbnz(true, X10, other);
        self.buf.lsr_imm64(X9, X9, DESC_EXT.trailing_zeros());
        self.buf.cmp_imm(true, X9, 1);
        self.buf.b_cond(Cond::Ne, other);
        self.buf.ldr_uoff64(X9, cur_reg, 0);
        self.buf.mov_reg(12, cur_reg);
        self.buf.bind(lp);
        self.buf.cbz(true, X9, fr_reclaim);
        self.buf.add_imm64(12, 12, 16);
        self.buf.ldr_uoff64(X10, 12, 0);
        self.emit_free_push_child(X10, worklist_reg);
        self.buf.sub_imm64(X9, X9, 1);
        self.buf.b(lp);
        self.buf.bind(other);
    }

    /// Emits a `Stmt::Let` with its edges: `sync_enter -> value -> sync_leave -> on_suspend ->
    /// on_defect -> on_fail`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_m7_stmt_let(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        _sid: StmtId,
        dst: Option<VarId>,
        value: &Value,
        on_defect: Option<SeqId>,
        on_suspend: Option<&Suspend>,
        reuse_var: Option<VarId>,
    ) {
        stmt_let(self, f, ctx, dst, value, on_defect, on_suspend, reuse_var);
    }

    /// Emits `Callee::Op { handler, effect, op }` (both `fn` and `suspend fn` operations).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_m7_callee_op(
        &mut self,
        _f: &Function,
        ctx: &mut FnCtx,
        dst: Option<VarId>,
        handler: VarId,
        effect: EffectId,
        op: usize,
        args: &[Operand],
    ) {
        callee_op(self, ctx, dst, handler, effect, op, args);
    }

    /// Emits the M7 `Value` variants: `Handler`, non-empty `EvExtend`, `EvLookup`, `IsError`,
    /// `AsError`, and `Fiber`.
    pub(super) fn emit_m7_value(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        dst: Option<VarId>,
        value: &Value,
    ) {
        // The views of errors use only the emitter's scratch registers: a leaf function may hold
        // variables in every other one.
        if let (Value::IsError { error, enum_id }, Some(d)) = (value, dst) {
            let r = self.gpr_operand(ctx, &Operand::Var(*error), X9);
            self.buf.ldur32(X9, r, AUX);
            self.buf.load_imm64(X10, error_aux(*enum_id));
            self.buf.cmp_reg(false, X9, X10);
            self.buf.cset(X9, Cond::Eq);
            self.store_var(ctx, d, X9);
        } else if let (Value::AsError { error, .. }, Some(d)) = (value, dst) {
            self.load_var(ctx, *error, X9);
            self.store_var(ctx, d, X9);
        } else if !matches!(value, Value::IsError { .. } | Value::AsError { .. }) {
            effect_value(self, f, ctx, dst, value);
        }
    }

    /// Emits the M7 `RuntimeOp`s.
    pub(super) fn emit_m7_runtime_op(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        dst: Option<VarId>,
        op: RuntimeOp,
        args: &[Operand],
    ) {
        runtime_op(self, f, ctx, dst, op, args);
    }

    /// Emits `Term::Fail` and `Term::Unwind`: both return a dummy value with the outcome in its
    /// slot.
    pub(super) fn emit_m7_term(&mut self, _f: &Function, ctx: &mut FnCtx, term: &Term) {
        outcome_term(self, ctx, term);
    }

    /// Returns the static nullary constructor of an error enum. Its `aux` identifies the enum, so
    /// it is not shared with the constructors of other enums.
    pub(super) fn emit_m7_static_error_ctor(&mut self, ctor: CtorRef) -> Label {
        let key = (
            u32::from(ctor.enum_id.into_raw()),
            u32::try_from(ctor.variant).expect("a variant index fits in 32 bits"),
        );
        if let Some(&l) = self.static_error_ctors.get(&key) {
            return l;
        }
        let l = self.buf.add_static_obj_with_aux(
            error_aux(ctor.enum_id) as u32,
            (ctor.variant as u64).to_le_bytes().to_vec(),
        );
        self.static_error_ctors.insert(key, l);
        l
    }

    /// Writes the enum into the `aux` word of a heap-allocated error.
    pub(super) fn emit_m7_tag_error_obj(&mut self, enum_id: EnumId, obj_reg: u32) {
        let tmp = if obj_reg == X9 { X10 } else { X9 };
        self.buf.load_imm64(tmp, error_aux(enum_id));
        self.buf.stur32(tmp, obj_reg, AUX);
    }

    /// Emits `Builtin::{Panic, Todo, AssertFail}`. The conversion from Core turns them into
    /// `RuntimeOp`s, so this only covers modules built otherwise.
    pub(super) fn emit_m7_builtin_defect(
        &mut self,
        f: &Function,
        ctx: &FnCtx,
        op: Builtin,
        args: &[Operand],
    ) {
        builtin_defect(self, f, ctx, op, args);
    }

    /// Emits the out-of-range exit inside `array_set_helper` (the array is dropped, the frame still
    /// live, the position in `x20` and the size in `x22`): raises the defect and returns 0.
    pub(super) fn emit_m7_array_set_oob(&mut self) {
        self.buf.mov_reg(19, 22);
        if !array_set_oob(self) {
            return;
        }
        self.buf.movz(0, 0, 0);
        self.buf.ldp_post(23, 24, 31, 16);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();
    }

    /// Emits the resume entry point (`fn_resume_labels[&fn_id]`) of a state machine.
    pub(super) fn emit_m7_resume_dispatch(&mut self, _f: &Function, ctx: &mut FnCtx, fn_id: FnId) {
        resume_dispatch(self, ctx, fn_id);
    }
}
