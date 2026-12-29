//! Rootstock.Kernel for both 64-bit targets. The scheduler owns the fibers, waits,
//! and interruption policy. A Code owns a closure until its first run, then the
//! chain of frames at which it stopped. The innermost frame resumes first.

use super::effects_a64::{
    AUX, DEFECT, FAILURE, FR_NEXT, FR_SAVED, FR_STATE, H, M_REF, M_THROW, M_VAL, M7Asm, R,
    ROOT_MODE, ROOT_OVER, ROOT_VAL, SUSP_HEAD, SUSP_TAIL, SUSPENDING, br_not_interrupted, call_h,
    concat_parts, input_put, input_taken, part, take_suspension,
};
use R::{A0, A1, A2, A3, Ret, S0, S1, S2, Sp, St, T0, T1};
use emela_core::{FiberOp, KernelOp, Scheduler, Type};
use emela_lir::{Function, Operand, Repr, RuntimeOp, VarId};

const CURRENT: i32 = 512;
const NOTES: i32 = 520;
const ENTRY: i32 = 528;
const ENTRY_REF: i32 = 536;
const HEAD: i32 = 544;
const TAIL: i32 = 552;

#[derive(Clone, Copy)]
enum FiberHelper {
    Code,
    RunCode,
    Launch,
    Enter,
    Later,
    Capture,
    CaptureResume,
    Interruption,
    Cause,
    RaiseCause,
    ShowCause,
    Note,
    Marks,
    Metadata,
    ShowDefect,
    RunMain,
    MainResume,
    Done,
    Released,
    ReleaseFailed,
    WhenDone,
    Cancel,
    HostWait,
    Abandon,
}
use FiberHelper as F;
fn call<'a, E: M7Asm<'a>>(e: &mut E, h: FiberHelper) {
    let l = e.fiber_label(h as usize);
    e.call(l);
}
fn bind<'a, E: M7Asm<'a>>(e: &mut E, h: FiberHelper) {
    let l = e.fiber_label(h as usize);
    e.bind(l);
}
pub(super) fn coerce<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &E::Ctx,
    src: VarId,
    dst: VarId,
) {
    // Kernel.recast uses a one-word box for scalar values stored in Any.
    e.ld_var(ctx, A0, src);
    if f.vars[dst].repr == Repr::Ref {
        e.sp_sub(16);
        e.st(Sp, 0, A0);
        e.alloc(8, 0);
        e.ld(T0, Sp, 0);
        e.sp_add(16);
        e.st(Ret, 0, T0);
        e.st_var(ctx, dst, Ret);
    } else {
        e.ld(A0, A0, 0);
        e.st_var(ctx, dst, A0);
    }
}

pub(super) fn value<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &E::Ctx,
    dst: Option<VarId>,
    op: FiberOp,
    args: &[Operand],
) {
    for (reg, arg) in [A0, A1].into_iter().zip(args) {
        e.ld_op(ctx, reg, arg);
    }
    match op {
        FiberOp::CauseKind { .. } => e.ld(Ret, A0, 0),
        FiberOp::CauseToString => call(e, F::ShowCause),
        FiberOp::CauseRaise { .. } => call(e, F::RaiseCause),
        FiberOp::Kernel(k) => match k {
            KernelOp::Code => call(e, F::Code),
            KernelOp::RunCode => call(e, F::RunCode),
            KernelOp::Stop => {
                e.sti(St, SUSP_HEAD, 0);
                e.sti(St, SUSP_TAIL, 0);
                e.sti(St, SUSPENDING, 1);
            }
            KernelOp::Launch => call(e, F::Launch),
            KernelOp::Enter => call(e, F::Enter),
            KernelOp::Capture { .. } => {
                let Operand::Var(v) = args[0] else {
                    unreachable!("capture closure")
                };
                let Type::Fn(ft) = e.module().core.ty(f.vars[v].ty) else {
                    unreachable!("capture type")
                };
                let refs = emela_lir::repr_of(&e.module().core, ft.ret) == Repr::Ref;
                e.imm(A1, u64::from(refs));
                call(e, F::Capture);
            }
            KernelOp::Interruption { .. } => call(e, F::Interruption),
            KernelOp::IsInterruption => {
                let done = e.label();
                e.ld(T0, A0, 0);
                e.imm(Ret, 0);
                e.br_ne_imm(T0, 2, done);
                e.imm(Ret, 1);
                e.bind(done);
            }
            KernelOp::AddNote => call(e, F::Note),
            KernelOp::Marks => call(e, F::Marks),
            KernelOp::WhenDone => call(e, F::WhenDone),
            KernelOp::Cancel => call(e, F::Cancel),
            KernelOp::Later => call(e, F::Later),
            KernelOp::Recast { .. } => unreachable!("recast is lowered to Coerce"),
        },
    }
    if let Some(d) = dst {
        e.st_var(ctx, d, Ret);
    }
}

// Arguments are owned, in saved registers. Evidence, when present, is empty.
fn scheduled<'a, E: M7Asm<'a>>(e: &mut E, name: &str, args: &[R]) {
    let index = Scheduler::NAMES
        .iter()
        .position(|n| *n == name)
        .expect("scheduler callback");
    let id = e.needs().scheduler.expect("scheduler")[index];
    let m = e.module();
    let f = &m.functions[id];
    let mut values = args.iter();
    for (i, &p) in f.params.iter().enumerate() {
        let r = [A0, A1, A2, A3][i];
        if matches!(m.core.ty(f.vars[p].ty), Type::Evidence) {
            e.imm(r, 0);
        } else {
            e.mov(r, *values.next().expect("scheduler argument"));
        }
    }
    assert!(values.next().is_none());
    let l = e.fn_label(id);
    e.call(l);
}

pub(super) fn runtime<'a, E: M7Asm<'a>>(e: &mut E, ctx: &E::Ctx, op: RuntimeOp, args: &[Operand]) {
    if e.needs().scheduler.is_none() {
        if op == RuntimeOp::ReleaseFailed {
            e.ld_op(ctx, A0, &args[0]);
            e.ld_op(ctx, A1, &args[1]);
            call_h(e, H::DefectResume);
        }
        return;
    }
    match op {
        RuntimeOp::Point => {
            let done = e.label();
            scheduled(e, "is_interrupting", &[]);
            e.brz(Ret, done);
            scheduled(e, "checkpoint", &[]);
            e.bind(done);
        }
        RuntimeOp::Hold => scheduled(e, "hold", &[]),
        RuntimeOp::Unhold
        | RuntimeOp::Released
        | RuntimeOp::ReleaseFailed
        | RuntimeOp::ReleaseRaised => {
            if args.len() == 2 {
                e.ld_op(ctx, A0, &args[0]);
            } else {
                e.imm(A0, 0);
            }
            if let Some(arg) = args.last() {
                e.ld_op(ctx, A1, arg);
            } else {
                let empty = e.intern("");
                e.lea(A1, empty);
            }
            call(
                e,
                if matches!(op, RuntimeOp::Unhold | RuntimeOp::Released) {
                    F::Released
                } else {
                    F::ReleaseFailed
                },
            );
        }
        RuntimeOp::ShowString
        | RuntimeOp::Concat
        | RuntimeOp::DebugPrint
        | RuntimeOp::Release
        | RuntimeOp::Defect
        | RuntimeOp::DefectAt
        | RuntimeOp::DefectTake
        | RuntimeOp::DefectResume
        | RuntimeOp::ArrayOwn
        | RuntimeOp::ArrayNew => unreachable!("scheduler operation"),
    }
}

pub(super) fn interrupt_launch<'a, E: M7Asm<'a>>(e: &mut E) {
    if e.needs().scheduler.is_some() {
        let skip = e.label();
        e.ld(S0, St, CURRENT);
        e.brz(S0, skip);
        e.dup(S0);
        scheduled(e, "interrupt_launch", &[S0]);
        e.bind(skip);
    }
}

pub(super) fn helpers<'a, E: M7Asm<'a>>(e: &mut E) {
    code(e);
    causes(e);
    notes(e);
    if e.needs().scheduler.is_some() {
        launch(e);
        releases(e);
    }
}

fn code<'a, E: M7Asm<'a>>(e: &mut E) {
    bind(e, F::Code);
    e.enter(0);
    e.mov(S0, A0);
    e.alloc(16, 3);
    e.dup(S0);
    e.st(Ret, 0, S0);
    e.sti(Ret, 8, 0);
    e.leave(0);

    bind(e, F::RunCode);
    let (resume, lp, stopped, done) = (e.label(), e.label(), e.label(), e.label());
    e.enter(0);
    e.mov(S1, A0);
    e.ld(S0, S1, 8);
    e.ld(S2, S1, 0);
    e.sti(S1, 0, 0);
    e.sti(S1, 8, 0);
    e.brz(S2, resume);
    e.mov(A0, S2);
    e.call_closure();
    e.drop(S2);
    e.ld(T0, St, SUSPENDING);
    e.brnz(T0, stopped);
    e.jmp(done);
    e.bind(resume);
    e.imm(S2, 0);
    e.bind(lp);
    e.brz(S0, done);
    e.mov(A0, S0);
    e.ld(S0, A0, FR_NEXT);
    e.sti(A0, FR_NEXT, 0);
    // Pending failure and defect slots pass directly from frame to frame.
    e.mov(A1, S2);
    e.call_closure();
    e.mov(S2, Ret);
    e.ld(T0, St, SUSPENDING);
    e.brz(T0, lp);
    e.bind(stopped);
    take_suspension(e);
    e.st(S1, 8, S0);
    e.bind(done);
    e.leave(0);

    bind(e, F::Launch);
    let have = e.label();
    e.enter(0);
    e.ld(S0, St, CURRENT);
    e.brnz(S0, have);
    e.call_closure();
    e.mov(S0, Ret);
    e.st(St, CURRENT, S0);
    e.bind(have);
    e.dup(S0);
    e.mov(Ret, S0);
    e.leave(0);

    bind(e, F::Enter);
    e.enter(0);
    e.ld(S0, St, CURRENT);
    e.dup(A0);
    e.st(St, CURRENT, A0);
    e.drop(S0);
    e.leave(0);

    bind(e, F::Later);
    let (first, tail) = (e.label(), e.label());
    e.enter(0);
    e.mov(S0, A0);
    e.alloc(16, 3);
    e.dup(S0);
    e.st(Ret, 0, S0);
    e.sti(Ret, 8, 0);
    e.ld(T0, St, TAIL);
    e.brz(T0, first);
    e.st(T0, 8, Ret);
    e.jmp(tail);
    e.bind(first);
    e.st(St, HEAD, Ret);
    e.bind(tail);
    e.st(St, TAIL, Ret);
    e.leave(0);

    // HostCall owns its completion closure until completion or cancellation.
    for h in [F::WhenDone, F::Cancel] {
        bind(e, h);
        e.enter(0);
        e.ld(S0, A0, 0);
        if matches!(h, F::WhenDone) {
            e.dup(A1);
            e.st(A0, 0, A1);
        } else {
            e.sti(A0, 0, 0);
        }
        e.drop(S0);
        e.leave(0);
    }
}

// Both main and capture preserve the result representation across a stop.
// S0 is the reference flag and S2 the result on either path to finish.
fn finish_or_suspend<'a, E: M7Asm<'a>>(e: &mut E, resume: F) {
    let finish = e.label();
    e.mov(S2, Ret);
    e.ld(T0, St, SUSPENDING);
    e.brz(T0, finish);
    e.alloc(32, 4);
    let l = e.fiber_label(resume as usize);
    e.lea(T0, l);
    e.st(Ret, 0, T0);
    e.sti(Ret, FR_STATE, 0);
    e.sti(Ret, FR_NEXT, 0);
    e.st(Ret, FR_SAVED, S0);
    e.mov(A0, Ret);
    call_h(e, H::FramePush);
    e.imm(Ret, 0);
    e.leave(1);
    bind(e, resume);
    e.enter(1);
    e.ld(S0, A0, FR_SAVED);
    e.mov(S2, A1);
    call_h(e, H::FrameFree);
    e.bind(finish);
    e.st(Sp, 0, S0);
    input_taken(e, 0);
}

fn causes<'a, E: M7Asm<'a>>(e: &mut E) {
    bind(e, F::Capture);
    e.enter(1);
    e.mov(S0, A1);
    e.call_closure();
    finish_or_suspend(e, F::CaptureResume);
    let (success, scalar, store) = (e.label(), e.label(), e.label());
    e.brz(S1, scalar);
    e.br_eq_imm(S1, M_REF, success);
    e.mov(A0, S2);
    e.mov(A1, S1);
    call(e, F::Cause);
    e.mov(S2, Ret);
    e.alloc(16, 2);
    e.sti(Ret, 0, 1);
    e.jmp(store);
    e.bind(scalar);
    e.alloc(16, 0);
    e.sti(Ret, 0, 0);
    e.jmp(store);
    e.bind(success);
    e.alloc(16, 2);
    e.sti(Ret, 0, 0);
    e.bind(store);
    e.st(Ret, 8, S2);
    e.leave(1);

    bind(e, F::Interruption);
    e.enter(0);
    e.alloc(8, 0);
    e.sti(Ret, 0, 0);
    e.imm(T0, u64::from(super::AUX_INTERRUPTED));
    e.st32(Ret, AUX, T0);
    e.mov(A0, Ret);
    e.imm(A1, M_THROW);
    call(e, F::Cause);
    e.leave(0);

    // Takes the error or defect in A0. Tags are Fail, Die, interruption.
    bind(e, F::Cause);
    let ready = e.label();
    e.enter(0);
    e.mov(S0, A0);
    e.addi(S1, A1, -1);
    e.brz(S1, ready);
    br_not_interrupted(e, S0, ready);
    e.imm(S1, 2);
    e.bind(ready);
    e.alloc(16, 2);
    e.st(Ret, 0, S1);
    e.st(Ret, 8, S0);
    e.leave(0);

    bind(e, F::RaiseCause);
    let die = e.label();
    e.ld(T0, A0, 0);
    e.ld(T1, A0, 8);
    e.dup(T1);
    e.brnz(T0, die);
    e.st(St, FAILURE, T1);
    e.ret();
    e.bind(die);
    e.st(St, DEFECT, T1);
    e.ret();
}

fn releases<'a, E: M7Asm<'a>>(e: &mut E) {
    for helper in [F::Released, F::ReleaseFailed] {
        bind(e, helper);
        e.enter(1);
        e.mov(S0, A0);
        e.mov(S2, A1);
        e.dup(S2);
        let (none, ready) = (e.label(), e.label());
        e.brz(S0, none);
        e.dup(S0);
        e.imm(A1, M_THROW);
        call(e, F::Cause);
        e.mov(S1, Ret);
        e.alloc(16, 2);
        e.sti(Ret, 0, 0);
        e.st(Ret, 8, S1);
        e.mov(S1, Ret);
        e.jmp(ready);
        e.bind(none);
        let l = e.none();
        e.lea(S1, l);
        e.bind(ready);
        if matches!(helper, F::Released) {
            scheduled(e, "released", &[S1, S2]);
        } else {
            e.st(Sp, 0, S0);
            e.ld(A0, St, DEFECT);
            e.sti(St, DEFECT, 0);
            e.imm(A1, M_THROW);
            call(e, F::Cause);
            e.mov(S0, Ret);
            scheduled(e, "release_failed", &[S1, S0, S2]);
            e.mov(S0, Ret);
            e.mov(A0, S0);
            call(e, F::RaiseCause);
            e.drop(S0);
            e.ld(S0, Sp, 0);
            e.drop(S0);
        }
        e.leave(1);
    }
}

fn launch<'a, E: M7Asm<'a>>(e: &mut E) {
    bind(e, F::RunMain);
    e.enter(1);
    e.drop(A1);
    e.ld(S0, St, ENTRY_REF);
    e.ld(T0, St, ENTRY);
    e.imm(A0, 0);
    e.call_r(T0);
    finish_or_suspend(e, F::MainResume);
    e.st(St, ROOT_MODE, S1);
    e.st(St, ROOT_VAL, S2);
    e.imm(Ret, 0);
    e.leave(1);

    bind(e, F::Done);
    e.enter(0);
    e.drop(A1);
    e.sti(St, ROOT_OVER, 1);
    e.leave(0);

    // Entry points for hosts with deferred calls. The host owns its call
    // until delivery or cancellation. The scheduler takes the wait arguments.
    bind(e, F::HostWait);
    e.enter(0);
    e.mov(S0, A0);
    e.mov(S1, A1);
    scheduled(e, "host_wait", &[S0, S1]);
    e.leave(0);
    bind(e, F::Abandon);
    e.enter(0);
    e.mov(S0, A0);
    scheduled(e, "abandon", &[S0]);
    e.leave(0);

    let run = e.helper(H::Run);
    e.bind(run);
    e.enter(0);
    e.st(St, ENTRY, A0);
    e.st(St, ENTRY_REF, A1);
    e.sti(St, ROOT_OVER, 0);
    e.sti(St, ROOT_MODE, M_VAL);
    e.sti(St, ROOT_VAL, 0);
    for (r, h) in [(S0, F::RunMain), (S1, F::Done)] {
        e.alloc(8, 0);
        let l = e.fiber_label(h as usize);
        e.lea(T0, l);
        e.st(Ret, 0, T0);
        e.mov(r, Ret);
    }
    scheduled(e, "start", &[S0, S1]);
    e.mov(S0, Ret);
    let (turn, stall, done, drain, skip, finish) = (
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
    );
    e.bind(turn);
    e.ld(T0, St, ROOT_OVER);
    e.brnz(T0, done);
    e.ld(S1, St, HEAD);
    e.brz(S1, stall);
    e.ld(T0, S1, 8);
    e.st(St, HEAD, T0);
    e.sti(S1, 8, 0);
    e.brnz(T0, skip);
    e.sti(St, TAIL, 0);
    e.bind(skip);
    e.ld(A0, S1, 0);
    e.call_closure();
    e.drop(S1);
    e.jmp(turn);

    e.bind(stall);
    e.dup(S0);
    scheduled(e, "stalled", &[S0]);
    e.ld(T0, St, HEAD);
    e.brnz(T0, turn);
    e.ld(T0, St, ROOT_OVER);
    e.brnz(T0, done);
    e.dup(S0);
    e.mov(A0, S0);
    call(e, F::Abandon);

    e.bind(done);
    e.ld(S1, St, HEAD);
    e.sti(St, HEAD, 0);
    e.sti(St, TAIL, 0);
    e.bind(drain);
    e.brz(S1, finish);
    e.ld(S2, S1, 8);
    e.sti(S1, 8, 0);
    e.drop(S1);
    e.mov(S1, S2);
    e.jmp(drain);
    e.bind(finish);
    e.drop(S0);
    e.ld(S1, St, ROOT_MODE);
    e.ld(S2, St, ROOT_VAL);
    e.sti(St, ROOT_VAL, 0);
    input_put(e, S1, S2);
    e.mov(Ret, S2);
    e.leave(0);
}

pub(super) fn end_run<'a, E: M7Asm<'a>>(e: &mut E) {
    for offset in [CURRENT, NOTES] {
        e.ld(S0, St, offset);
        e.sti(St, offset, 0);
        e.drop(S0);
    }
}

pub(super) fn annotate_defect<'a, E: M7Asm<'a>>(e: &mut E) {
    if e.needs().needs_fiber_runtime {
        e.mov(A0, S0);
        call(e, F::ShowDefect);
        e.mov(S0, Ret);
    }
}
// The address of an error identifies its notes through escape and re-raise.
// Only annotated errors are retained until the entry's outcome is printed.
pub(super) fn show_with_notes<'a, E: M7Asm<'a>>(e: &mut E) {
    let (plain, scan, found) = (e.label(), e.label(), e.label());
    e.ld(T0, St, NOTES);
    e.bind(scan);
    e.brz(T0, plain);
    e.ld(T1, T0, 0);
    e.br_eq(T1, A0, found);
    e.ld(T0, T0, 16);
    e.jmp(scan);
    e.bind(found);
    e.enter(2);
    e.ld(S0, T0, 8);
    e.dup(S0);
    e.call(plain);
    e.mov(S1, Ret);
    e.st(Sp, 0, S1);
    e.st(Sp, 8, S0);
    let failed = e.label();
    e.imm(S2, 0);
    e.ld(T0, St, DEFECT);
    e.brnz(T0, failed);
    concat_parts(e, 2);
    e.mov(S2, Ret);
    e.bind(failed);
    e.drop(S1);
    e.drop(S0);
    e.mov(Ret, S2);
    e.leave(2);
    e.bind(plain);
}

// Side table keyed by the failure value. A re-raised defect keeps both its notes
// and the marks the scheduler uses to identify an exhaustion.
fn notes<'a, E: M7Asm<'a>>(e: &mut E) {
    bind(e, F::ShowDefect);
    let (lp, plain, found) = (e.label(), e.label(), e.label());
    e.ld(T0, St, NOTES);
    e.bind(lp);
    e.brz(T0, plain);
    e.ld(T1, T0, 0);
    e.br_eq(T1, A0, found);
    e.ld(T0, T0, 16);
    e.jmp(lp);
    e.bind(plain);
    e.mov(Ret, A0);
    e.ret();
    e.bind(found);
    e.enter(2);
    e.mov(S0, A0);
    e.ld(T1, T0, 8);
    e.st(Sp, 0, S0);
    e.st(Sp, 8, T1);
    concat_parts(e, 2);
    e.mov(S1, Ret);
    e.ld32(T0, S0, AUX);
    e.st32(S1, AUX, T0);
    e.drop(S0);
    e.mov(Ret, S1);
    e.leave(2);

    bind(e, F::ShowCause);
    let (defect, concat) = (e.label(), e.label());
    e.enter(2);
    e.ld(T0, A0, 0);
    e.ld(S0, A0, 8);
    e.dup(S0);
    e.brnz(T0, defect);
    part(e, 0, "error: ");
    e.mov(A0, S0);
    call_h(e, H::ShowError);
    e.mov(S0, Ret);
    e.ld(T0, St, DEFECT);
    e.brz(T0, concat);
    e.drop(S0);
    let empty = e.intern("");
    e.lea(S0, empty);
    e.jmp(concat);
    e.bind(defect);
    part(e, 0, "defect: ");
    e.mov(A0, S0);
    call(e, F::ShowDefect);
    e.mov(S0, Ret);
    e.bind(concat);
    e.st(Sp, 8, S0);
    concat_parts(e, 2);
    e.mov(S1, Ret);
    e.drop(S0);
    e.mov(Ret, S1);
    e.leave(2);

    bind(e, F::Metadata);
    let (unique, scan, insert, ready) = (e.label(), e.label(), e.label(), e.label());
    e.enter(0);
    e.mov(S0, A0);
    e.ld(S1, S0, 8);
    // A nullary error constructor may be immortal. Give this occurrence an identity.
    e.ld(T0, S0, 0);
    e.brnz(T0, unique);
    e.ld32(T0, S1, -16);
    e.brnz(T0, unique);
    e.alloc(8, 0);
    e.ld(T0, S1, 0);
    e.st(Ret, 0, T0);
    e.ld32(T0, S1, AUX);
    e.st32(Ret, AUX, T0);
    e.mov(S1, Ret);
    e.st(S0, 8, S1);
    e.bind(unique);
    e.ld(S0, St, NOTES);
    e.bind(scan);
    e.brz(S0, insert);
    e.ld(T0, S0, 0);
    e.br_eq(T0, S1, ready);
    e.ld(S0, S0, 16);
    e.jmp(scan);
    e.bind(insert);
    e.alloc(32, 15);
    e.mov(S0, Ret);
    e.dup(S1);
    e.st(S0, 0, S1);
    let empty = e.intern("");
    e.lea(T0, empty);
    e.st(S0, 8, T0);
    e.ld(T0, St, NOTES);
    e.st(S0, 16, T0);
    e.sti(S0, 24, 0);
    e.st(St, NOTES, S0);
    e.bind(ready);
    e.mov(Ret, S0);
    e.leave(0);

    bind(e, F::Marks);
    let have = e.label();
    e.enter(0);
    e.mov(S1, A1);
    call(e, F::Metadata);
    e.mov(S0, Ret);
    e.ld(S2, S0, 24);
    e.brnz(S2, have);
    e.mov(A0, S1);
    e.call_closure();
    e.mov(S2, Ret);
    e.st(S0, 24, S2);
    e.bind(have);
    e.dup(S2);
    e.mov(Ret, S2);
    e.leave(0);

    bind(e, F::Note);
    e.enter(3);
    e.st(Sp, 16, A1);
    call(e, F::Metadata);
    e.mov(S0, Ret);
    e.ld(S1, S0, 8);
    e.st(Sp, 0, S1);
    part(e, 8, "\n");
    concat_parts(e, 3);
    e.st(S0, 8, Ret);
    e.drop(S1);
    e.leave(3);
}
