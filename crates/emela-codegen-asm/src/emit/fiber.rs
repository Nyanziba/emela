//! Cooperative fibers for both 64-bit emitters. A job is an M7 wait with a fiber
//! and an optional input. The run list (or the job after unlink) owns the wait.
//! Each wait owns its fiber and its target. The links back from a fiber, scope,
//! or cell are weak and are removed before a wait can be freed. Child lists are
//! weak too: running, queued, and suspended fibers already have an owner.
//!
//! The only additional globals are the running fiber and the per-run error notes.
//! The M7 budget and release depth are cached while a fiber runs. Calls within
//! that fiber, including in-place resumes, share both counters.

use emela_core::{FiberOp, Type};
use emela_lir::{Function, Operand, Repr, VarId};

use super::effects_a64::{
    AUX, BUDGET, BUDGET_FULL, DEFECT, FAILURE, FR_NEXT, FR_SAVED, FR_STATE, H, HOLDS, M_FAIL,
    M_REF, M_THROW, M_VAL, M7Asm, QUEUE, R, ROOT_OVER, SUSPENDING, SYNC_DEPTH, W_CHAIN, W_FLAGS,
    W_NEXT, WAIT_BYTES, WAIT_HEAD, WAIT_MASK, WF_IMPL, br_not_interrupted, call_h, concat_parts,
    input_put, input_taken, part, suspend_on,
};
use R::{A0, A1, A2, A3, Ret, S0, S1, S2, Sp, St, T0, T1};

const CURRENT: i32 = 512;
const NOTES: i32 = 520;

// A pair of weak head/tail links starts each wait target. Fibers and Deferred
// share the same outcome layout. A task result is Any (scalars are boxed).
const LINE: i32 = 0;
const STATUS: i32 = 16; // 0 pending, 1 success, 2 interrupted or failed
const RESULT: i32 = 24;
const RESULT_REF: i32 = 32;
const F_SCOPE: i32 = 40;
const F_PREV: i32 = 48;
const F_NEXT: i32 = 56;
const F_WAIT: i32 = 64;
const F_BUDGET: i32 = 72;
const F_HOLDS: i32 = 80;
const F_DEPTH: i32 = 88;
const F_CANCEL: i32 = 96;
const F_UNWIND: i32 = 104;
const F_CLOSING: i32 = 112;

// Scope. Keep the body outcome across the wait for children.
const G_FIBER: i32 = 16;
const G_DEPTH: i32 = 24;
const G_BG: i32 = 32;
const G_CLOSED: i32 = 40;
const G_DONE: i32 = 48;
const G_FIRST: i32 = 56;
const G_LAST: i32 = 64;
const G_MODE: i32 = 72;
const G_ERROR: i32 = 80;
const G_BODY_MODE: i32 = 88;
const G_BODY: i32 = 96;
const G_BODY_REF: i32 = 104;
const G_REF: i32 = 112;

// Extended wait. A queued input owns either W_REF or a scalar. W_ARG
// contains the requested number of permits or the representation for join.
const W_FIBER: i32 = 48;
const W_OWNER: i32 = 56;
const W_LINE: i32 = 64;
const W_LEFT: i32 = 72;
const W_RIGHT: i32 = 80;
const W_ARG: i32 = 88;
const W_MODE: i32 = 96;
const W_VALUE: i32 = 104;
const W_REF: i32 = 112;
const W_ITEM: i32 = 120;
pub(super) const WF_BLOCKED: u32 = 1;
pub(super) const WF_CLOSING: u32 = 2;
const WF_PERMITS: u32 = 3;
const WF_SERVED: u32 = 6;
const JOB_RESUME: u64 = 2;

// Queue and Semaphore.
const CAPACITY: i32 = 16;
const COUNT: i32 = 24;
const CLOSED: i32 = 32;
const OFFERS: i32 = 40;
const ITEMS: i32 = 56;
const LAST_ITEM: i32 = 64;
const ITEM_NEXT: i32 = 16;

#[derive(Copy, Clone)]
enum FiberHelper {
    Scope,
    BodyResume,
    CloseResume,
    Fork,
    Start,
    Finish,
    Cancel,
    CancelChildren,
    Failed,
    Attempt,
    AttemptResume,
    ShowCause,
    RaiseCause,
    Note,
    Deferred,
    Complete,
    Read,
    Poll,
    Wake,
    Park,
    Serve,
    Semaphore,
    Queue,
    Acquire,
    Release,
    Offer,
    Take,
    Close,
    Check,
}

fn call<'a, E: M7Asm<'a>>(e: &mut E, h: FiberHelper) {
    let l = e.fiber_label(h as usize);
    e.call(l);
}
fn bind<'a, E: M7Asm<'a>>(e: &mut E, h: FiberHelper) {
    let l = e.fiber_label(h as usize);
    e.bind(l);
}

fn zeroed<'a, E: M7Asm<'a>>(e: &mut E, bytes: usize, refs: &[i32]) {
    let mask = refs.iter().fold(0u64, |m, off| m | (1 << (off / 8)));
    e.alloc(bytes, mask);
    for off in (0..bytes as i32).step_by(8) {
        e.sti(Ret, off, 0);
    }
}

fn new_fiber<'a, E: M7Asm<'a>>(e: &mut E) {
    zeroed(e, 120, &[RESULT_REF, F_SCOPE]);
    e.sti(Ret, F_BUDGET, BUDGET_FULL);
    // 0 means no interruption, 1 targets the entire fiber.
    e.sti(Ret, F_DEPTH, 1);
}

pub(super) fn begin_run<'a, E: M7Asm<'a>>(e: &mut E) {
    new_fiber(e);
    e.st(St, CURRENT, Ret);
}
pub(super) fn end_run<'a, E: M7Asm<'a>>(e: &mut E) {
    e.ld(T0, St, CURRENT);
    e.sti(St, CURRENT, 0);
    e.drop(T0);

    e.ld(T0, St, NOTES);
    e.sti(St, NOTES, 0);
    e.drop(T0);
}

pub(super) fn alloc_wait<'a, E: M7Asm<'a>>(e: &mut E) {
    if !e.needs().needs_fiber_runtime {
        e.alloc(WAIT_BYTES, WAIT_MASK);
        return;
    }
    let mut mask = WAIT_MASK;
    for off in [W_FIBER, W_OWNER, W_REF, W_ITEM] {
        mask |= 1 << (off / 8);
    }
    e.alloc(128, mask);
    for off in (WAIT_BYTES as i32..128).step_by(8) {
        e.sti(Ret, off, 0);
    }
}

// Link only when the suspension reaches the scheduler. A synchronous
// suspension cut short by SyncLeave never enters a target's wait line.
pub(super) fn link<'a, E: M7Asm<'a>>(e: &mut E) {
    let (implementation, first, tail, done) = (e.label(), e.label(), e.label(), e.label());
    e.ld(T0, St, CURRENT);
    e.dup(T0);
    e.st(A0, W_FIBER, T0);
    e.br_bit(A0, W_FLAGS, WF_IMPL, true, implementation);
    e.st(T0, F_WAIT, A0);
    e.bind(implementation);
    e.ld(T0, A0, W_LINE);
    e.brz(T0, done);
    e.ld(T1, T0, 8);
    e.st(A0, W_LEFT, T1);
    e.brz(T1, first);
    e.st(T1, W_RIGHT, A0);
    e.jmp(tail);
    e.bind(first);
    e.st(T0, 0, A0);
    e.bind(tail);
    e.st(T0, 8, A0);
    e.bind(done);
}

pub(super) fn unlink<'a, E: M7Asm<'a>>(e: &mut E) {
    let (other, done) = (e.label(), e.label());
    e.ld(T0, S0, W_FIBER);
    e.ld(T1, T0, F_WAIT);
    e.br_ne(T1, S0, other);
    e.sti(T0, F_WAIT, 0);
    e.bind(other);
    e.ld(A1, S0, W_LINE);
    e.brz(A1, done);
    detach(e, S0, A1, 0, 8, W_LEFT, W_RIGHT);
    e.sti(S0, W_LINE, 0);
    // Removing an unserved request may let a smaller request proceed.
    e.br_bit(S0, W_FLAGS, WF_PERMITS, false, done);
    e.br_bit(S0, W_FLAGS, WF_SERVED, true, done);
    e.ld(T0, St, ROOT_OVER);
    e.brnz(T0, done);
    e.ld(A0, S0, W_OWNER);
    call(e, FiberHelper::Serve);
    e.bind(done);
}

fn detach<'a, E: M7Asm<'a>>(
    e: &mut E,
    node: R,
    owner: R,
    head: i32,
    tail: i32,
    left: i32,
    right: i32,
) {
    let (first, last, next, done) = (e.label(), e.label(), e.label(), e.label());
    e.ld(T0, node, left);
    e.ld(T1, node, right);
    e.brz(T0, first);
    e.st(T0, right, T1);
    e.jmp(next);
    e.bind(first);
    e.st(owner, head, T1);
    e.bind(next);
    e.brz(T1, last);
    e.st(T1, left, T0);
    e.jmp(done);
    e.bind(last);
    e.st(owner, tail, T0);
    e.bind(done);
    e.sti(node, left, 0);
    e.sti(node, right, 0);
}

// Cont has taken the list's reference to S0. A cross-fiber resume queues it
// instead of entering its continuation on the caller's stack.
pub(super) fn queue_other<'a, E: M7Asm<'a>>(e: &mut E, queued: E::L) {
    let (local, scalar, queue) = (e.label(), e.label(), e.label());
    e.ld(T0, S0, W_FIBER);
    e.ld(T1, St, CURRENT);
    e.br_eq(T0, T1, local);
    e.st(S0, W_MODE, S1);
    e.brz(S1, scalar);
    e.st(S0, W_REF, S2);
    e.jmp(queue);
    e.bind(scalar);
    e.st(S0, W_VALUE, S2);
    e.bind(queue);
    enqueue(e, S0);
    e.jmp(queued);
    e.bind(local);
}

fn enqueue<'a, E: M7Asm<'a>>(e: &mut E, wait: R) {
    e.mov(A1, wait);
    e.imm(A0, JOB_RESUME);
    e.addi(A2, St, QUEUE);
    call_h(e, H::QueuePush);
}

// S0 owns the job's wait. The previous fiber can lose its last reference
// here, so save its cached counters before transferring control.
pub(super) fn resume<'a, E: M7Asm<'a>>(e: &mut E, ready: E::L) {
    let (same, check, served) = (e.label(), e.label(), e.label());
    e.ld(T0, St, CURRENT);
    e.ld(T1, S0, W_FIBER);
    e.br_eq(T0, T1, same);
    for (slot, off) in [(BUDGET, F_BUDGET), (HOLDS, F_HOLDS)] {
        e.ld(A1, St, slot);
        e.st(T0, off, A1);
        e.ld(A1, T1, off);
        e.st(St, slot, A1);
    }
    e.dup(T1);
    e.st(St, CURRENT, T1);
    e.drop(T0);
    e.bind(same);
    e.br_ne_imm(S1, JOB_RESUME, check);
    e.br_bit(S0, W_FLAGS, WF_SERVED, true, served);
    e.ld(T0, S0, W_MODE);
    e.br_ne_imm(T0, M_THROW, check);
    e.bind(served);
    take_input(e, ready);
    e.bind(check);
}

pub(super) fn take_input<'a, E: M7Asm<'a>>(e: &mut E, ready: E::L) {
    let (skip, scalar) = (e.label(), e.label());
    e.br_ne_imm(S1, JOB_RESUME, skip);
    e.ld(S1, S0, W_MODE);
    e.ld(S2, S0, W_VALUE);
    e.brz(S1, scalar);
    e.ld(S2, S0, W_REF);
    e.sti(S0, W_REF, 0);
    e.bind(scalar);
    e.jmp(ready);
    e.bind(skip);
}

pub(super) fn pending<'a, E: M7Asm<'a>>(e: &mut E, throw: E::L) {
    e.ld(T0, St, CURRENT);
    e.ld(T0, T0, F_CANCEL);
    e.brnz(T0, throw);
}
pub(super) fn delivered<'a, E: M7Asm<'a>>(e: &mut E) {
    e.ld(T0, St, CURRENT);
    e.ld(T1, T0, F_CANCEL);
    e.st(T0, F_UNWIND, T1);
}

pub(super) fn stall<'a, E: M7Asm<'a>>(e: &mut E) {
    let (scan, done) = (e.label(), e.label());
    e.ld(T0, St, WAIT_HEAD);
    e.bind(scan);
    e.brz(T0, done);
    e.ld(T1, T0, W_FIBER);
    e.sti(T1, F_CANCEL, 1);
    e.ld(T0, T0, W_NEXT);
    e.jmp(scan);
    e.bind(done);
}

pub(super) fn strand_end<'a, E: M7Asm<'a>>(e: &mut E, out: E::L) {
    let root = e.label();
    e.ld(T0, St, CURRENT);
    e.ld(T0, T0, F_SCOPE);
    e.brz(T0, root);
    call(e, FiberHelper::Finish);
    e.jmp(out);
    e.bind(root);
    call_h(e, H::RootFinish);
}

pub(super) fn coerce<'a, E: M7Asm<'a>>(
    e: &mut E,
    f: &Function,
    ctx: &E::Ctx,
    src: VarId,
    dst: VarId,
) {
    // The wrapper produced by box_result returns Any to TaskGroup.start.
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
    let inner_ref = || {
        if let Some(Operand::Var(v)) = args.first()
            && let Type::Fn(ft) = e.module().core.ty(f.vars[*v].ty)
        {
            return emela_lir::repr_of(&e.module().core, ft.ret) == Repr::Ref;
        }
        false
    };
    let mode = |is_ref: bool| if is_ref { M_REF } else { M_VAL };
    let second_ref = args.get(1).is_some_and(|op| match op {
        Operand::Var(v) => f.vars[*v].repr == Repr::Ref,
        Operand::Const(c) => c.repr() == Repr::Ref,
    });
    let result_ref = dst.is_some_and(|d| f.vars[d].repr == Repr::Ref);
    let (helper, extra) = match op {
        FiberOp::Scope { background, .. } => (
            FiberHelper::Scope,
            Some((mode(inner_ref()), u64::from(background))),
        ),
        FiberOp::Attempt { .. } => (FiberHelper::Attempt, Some((mode(inner_ref()), 0))),
        FiberOp::Fork => (FiberHelper::Fork, None),
        FiberOp::Deferred => (FiberHelper::Deferred, None),
        FiberOp::Join => (FiberHelper::Read, Some((mode(result_ref), 1))),
        FiberOp::DeferredAwait => (FiberHelper::Read, Some((mode(result_ref), 0))),
        FiberOp::Complete => (FiberHelper::Complete, Some((mode(second_ref), 0))),
        FiberOp::Poll => (FiberHelper::Poll, None),
        FiberOp::CauseToString => (FiberHelper::ShowCause, None),
        FiberOp::CauseRaise { .. } => (FiberHelper::RaiseCause, None),
        FiberOp::Semaphore => (FiberHelper::Semaphore, None),
        FiberOp::Queue => (FiberHelper::Queue, None),
        FiberOp::Acquire | FiberOp::TryAcquire => (
            FiberHelper::Acquire,
            Some((u64::from(op == FiberOp::TryAcquire), 0)),
        ),
        FiberOp::Release => (FiberHelper::Release, None),
        FiberOp::Offer | FiberOp::TryOffer => (
            FiberHelper::Offer,
            Some((mode(second_ref), u64::from(op == FiberOp::TryOffer))),
        ),
        FiberOp::Take | FiberOp::QueuePoll => (
            FiberHelper::Take,
            Some((u64::from(op == FiberOp::QueuePoll), 0)),
        ),
        FiberOp::Close => (FiberHelper::Close, None),
        FiberOp::Available | FiberOp::Size | FiberOp::CauseKind { .. } => {
            if let Some(d) = dst {
                e.ld_op(ctx, A0, &args[0]);
                e.ld(
                    A0,
                    A0,
                    if matches!(op, FiberOp::CauseKind { .. }) {
                        0
                    } else {
                        COUNT
                    },
                );
                e.st_var(ctx, d, A0);
            }
            return;
        }
    };
    for (reg, arg) in [A0, A1].into_iter().zip(args) {
        e.ld_op(ctx, reg, arg);
    }
    if let Some((a, b)) = extra {
        if args.len() == 1 {
            e.imm(A1, a);
            e.imm(A2, b);
        } else {
            e.imm(A2, a);
            e.imm(A3, b);
        }
    }
    call(e, helper);
    if let Some(d) = dst {
        e.st_var(ctx, d, Ret);
    }
}

pub(super) fn helpers<'a, E: M7Asm<'a>>(e: &mut E, drop_wait: E::L, interrupt_here: E::L) {
    bind(e, FiberHelper::Check);
    let sync = e.label();
    e.ld(T0, St, SYNC_DEPTH);
    e.brnz(T0, sync);
    e.jmp(interrupt_here);
    e.bind(sync);
    e.imm(Ret, 0);
    e.ret();
    schedule(e, drop_wait);
    scopes(e);
    attempts(e);
    notes(e);
    cells(e);
    semaphores(e);
    queues(e);
}

// A runtime frame owns S0, and its high state word tells M7 how to drop
// a successful result. Its resume entry moves the saved word back out.
fn frame<'a, E: M7Asm<'a>>(e: &mut E, entry: FiberHelper, owned: bool) {
    e.alloc(32, if owned { 0b1100 } else { 0b100 });
    let l = e.fiber_label(entry as usize);
    e.lea(T0, l);
    e.st(Ret, 0, T0);
    e.shli(T0, S1, 32);
    e.st(Ret, FR_STATE, T0);
    e.sti(Ret, FR_NEXT, 0);
    e.st(Ret, FR_SAVED, S0);
}
fn push<'a, E: M7Asm<'a>>(e: &mut E, entry: FiberHelper, owned: bool) {
    frame(e, entry, owned);
    e.mov(A0, Ret);
    call_h(e, H::FramePush);
    e.imm(Ret, 0);
}
fn pop<'a, E: M7Asm<'a>>(e: &mut E) {
    e.ld(S0, A0, FR_SAVED);
    e.mov(S2, A1);
    call_h(e, H::FrameFree);
}

fn schedule<'a, E: M7Asm<'a>>(e: &mut E, drop_wait: E::L) {
    // Cancel(fiber, depth). The outermost pending interruption wins. Nested
    // scopes retire in reverse order, so no inner target needs to be retained.
    bind(e, FiberHelper::Cancel);
    e.enter(0);
    let (set, waiting, done) = (e.label(), e.label(), e.label());
    e.mov(S0, A0);
    e.ld(T0, S0, F_CANCEL);
    e.brz(T0, set);
    e.sub(T0, T0, A1);
    e.br_lez(T0, done);
    e.bind(set);
    e.st(S0, F_CANCEL, A1);
    e.ld(T0, S0, F_CLOSING);
    e.brz(T0, waiting);
    e.mov(A0, T0);
    call(e, FiberHelper::CancelChildren);
    e.bind(waiting);
    e.ld(T0, S0, F_HOLDS);
    e.brnz(T0, done);
    e.ld(A0, S0, F_WAIT);
    e.brz(A0, done);
    e.call(drop_wait);
    e.bind(done);
    e.leave(0);

    bind(e, FiberHelper::CancelChildren);
    e.enter(0);
    let (lp, out) = (e.label(), e.label());
    e.sti(A0, G_CLOSED, 1);
    e.ld(S0, A0, G_FIRST);
    e.bind(lp);
    e.brz(S0, out);
    e.mov(A0, S0);
    e.imm(A1, 1);
    call(e, FiberHelper::Cancel);
    e.ld(S0, S0, F_NEXT);
    e.jmp(lp);
    e.bind(out);
    e.leave(0);

    bind(e, FiberHelper::Fork);
    e.enter(1);
    let (open, first, append, run, cancel) =
        (e.label(), e.label(), e.label(), e.label(), e.label());
    e.mov(S2, A0);
    e.mov(S0, A1);
    e.ld(T0, S2, G_BG);
    e.brnz(T0, open);
    e.ld(T0, S2, G_CLOSED);
    e.brz(T0, open);
    let msg = e.intern("task group was used after it closed");
    e.lea(A0, msg);
    call_h(e, H::Raise);
    e.imm(Ret, 0);
    e.leave(1);
    e.bind(open);
    new_fiber(e);
    e.mov(S1, Ret);
    e.dup(S2);
    e.st(S1, F_SCOPE, S2);
    e.ld(T0, S2, G_LAST);
    e.st(S1, F_PREV, T0);
    e.brz(T0, first);
    e.st(T0, F_NEXT, S1);
    e.jmp(append);
    e.bind(first);
    e.st(S2, G_FIRST, S1);
    e.bind(append);
    e.st(S2, G_LAST, S1);
    e.ld(T0, S2, G_BG);
    e.brz(T0, run);
    e.ld(T0, S2, G_CLOSED);
    e.brnz(T0, cancel);
    e.ld(T0, S2, G_DONE);
    e.brnz(T0, run);
    e.ld(T0, S2, G_FIBER);
    e.ld(T0, T0, F_CANCEL);
    e.brz(T0, run);
    e.ld(T1, S2, G_DEPTH);
    e.sub(T0, T1, T0);
    e.br_lez(T0, run);
    e.bind(cancel);
    e.sti(S1, F_CANCEL, 1);
    e.bind(run);
    e.st(Sp, 0, S1);
    e.ld(T0, S2, G_BG);
    e.imm(S1, 1);
    e.sub(S1, S1, T0);
    e.dup(S0);
    frame(e, FiberHelper::Start, true);
    e.mov(S0, Ret);
    alloc_wait(e);
    e.mov(S2, Ret);
    for off in (0..WAIT_BYTES as i32).step_by(8) {
        e.sti(S2, off, 0);
    }
    e.st(S2, W_CHAIN, S0);
    e.ld(S1, Sp, 0);
    e.dup(S1);
    e.st(S2, W_FIBER, S1);
    enqueue(e, S2);
    e.mov(Ret, S1);
    e.leave(1);

    bind(e, FiberHelper::Start);
    e.enter(0);
    pop(e);
    let cancelled = e.label();
    e.ld(T0, St, DEFECT);
    e.brnz(T0, cancelled);
    e.mov(A0, S0);
    e.call_closure();
    e.mov(S2, Ret);
    e.bind(cancelled);
    e.drop(S0);
    e.mov(Ret, S2);
    e.leave(0);

    // Finish(mode, value). Unlink before reporting failure: cancellation
    // must only visit live siblings. Notify the scope before joiners.
    bind(e, FiberHelper::Finish);
    e.enter(0);
    e.mov(S1, A0);
    e.mov(S2, A1);
    e.ld(S0, St, CURRENT);
    e.ld(A1, S0, F_SCOPE);
    detach(e, S0, A1, G_FIRST, G_LAST, F_PREV, F_NEXT);
    let (success, failed, notify, watchers) = (e.label(), e.label(), e.label(), e.label());
    e.sti(S0, STATUS, 2);
    e.br_eq_imm(S1, M_VAL, success);
    e.br_eq_imm(S1, M_REF, success);
    e.br_eq_imm(S1, M_FAIL, failed);
    br_not_interrupted(e, S2, failed);
    e.drop(S2);
    e.jmp(notify);
    e.bind(failed);
    e.ld(A0, S0, F_SCOPE);
    e.mov(A1, S1);
    e.mov(A2, S2);
    call(e, FiberHelper::Failed);
    e.jmp(notify);
    e.bind(success);
    e.sti(S0, STATUS, 1);
    e.brz(S1, notify);
    e.st(S0, RESULT, S2);
    e.st(S0, RESULT_REF, S2);
    e.bind(notify);
    e.ld(S1, S0, F_SCOPE);
    e.sti(S0, F_SCOPE, 0);
    e.ld(T0, S1, G_FIRST);
    e.brnz(T0, watchers);
    e.ld(A0, S1, LINE);
    e.brz(A0, watchers);
    e.imm(A1, M_VAL);
    e.imm(A2, 0);
    call_h(e, H::Cont);
    e.bind(watchers);
    e.drop(S1);
    e.mov(A0, S0);
    call(e, FiberHelper::Wake);
    e.leave(0);
}

fn scopes<'a, E: M7Asm<'a>>(e: &mut E) {
    // Failed(scope, mode, owned value).
    bind(e, FiberHelper::Failed);
    e.enter(0);
    let (first, done) = (e.label(), e.label());
    e.mov(S0, A0);
    e.ld(T0, S0, G_MODE);
    e.brz(T0, first);
    call(e, FiberHelper::Note);
    e.leave(0);
    e.bind(first);
    e.st(S0, G_MODE, A1);
    e.st(S0, G_ERROR, A2);
    e.ld(T0, S0, G_BG);
    e.brnz(T0, done);
    call(e, FiberHelper::CancelChildren);
    e.ld(T0, S0, G_DONE);
    e.brnz(T0, done);
    e.ld(A0, S0, G_FIBER);
    e.ld(A1, S0, G_DEPTH);
    call(e, FiberHelper::Cancel);
    e.bind(done);
    e.leave(0);

    // Scope(body, result mode, background).
    bind(e, FiberHelper::Scope);
    e.enter(1);
    e.mov(S0, A0);
    e.mov(S1, A1);
    e.mov(S2, A2);
    zeroed(e, 120, &[G_ERROR, G_BODY_REF]);
    e.st(Ret, G_REF, S1);
    e.st(Ret, G_BG, S2);
    e.ld(T0, St, CURRENT);
    e.st(Ret, G_FIBER, T0);
    e.ld(T1, T0, F_DEPTH);
    e.addi(T1, T1, 1);
    e.st(T0, F_DEPTH, T1);
    e.st(Ret, G_DEPTH, T1);
    e.mov(A1, Ret);
    e.dup(A1);
    e.mov(A0, S0);
    e.mov(S0, A1);
    e.call_closure();
    e.mov(S2, Ret);
    let (body, finish) = (e.label(), e.label());
    e.ld(T0, St, SUSPENDING);
    e.brz(T0, body);
    push(e, FiberHelper::BodyResume, true);
    e.leave(1);

    bind(e, FiberHelper::BodyResume);
    e.enter(1);
    pop(e);
    e.bind(body);
    e.ld(T0, S0, G_REF);
    e.st(Sp, 0, T0);
    input_taken(e, 0);
    e.st(S0, G_BODY_MODE, S1);
    e.st(S0, G_BODY, S2);
    let scalar = e.label();
    e.brz(S1, scalar);
    e.st(S0, G_BODY_REF, S2);
    e.bind(scalar);
    e.sti(S0, G_DONE, 1);
    e.ld(A1, S0, G_FIBER);
    e.ld(T1, S0, G_DEPTH);
    e.addi(T0, T1, -1);
    e.st(A1, F_DEPTH, T0);
    for off in [F_CANCEL, F_UNWIND] {
        let next = e.label();
        e.ld(T0, A1, off);
        e.br_ne(T0, T1, next);
        e.sti(A1, off, 0);
        e.bind(next);
    }
    let (background, report, cancel, wait) = (e.label(), e.label(), e.label(), e.label());
    e.ld(T0, S0, G_BG);
    e.brnz(T0, background);
    e.br_eq_imm(S1, M_FAIL, report);
    e.br_ne_imm(S1, M_THROW, cancel);
    br_not_interrupted(e, S2, report);
    e.jmp(cancel);
    e.bind(report);
    e.dup(S2);
    e.mov(A0, S0);
    e.mov(A1, S1);
    e.mov(A2, S2);
    call(e, FiberHelper::Failed);
    e.jmp(cancel);
    e.bind(background);
    e.ld(T0, A1, F_CANCEL);
    e.brnz(T0, cancel);
    e.br_ne_imm(S1, M_THROW, wait);
    br_not_interrupted(e, S2, wait);
    e.bind(cancel);
    e.mov(A0, S0);
    call(e, FiberHelper::CancelChildren);
    e.bind(wait);
    e.ld(T0, S0, G_FIRST);
    e.brz(T0, finish);
    e.bump(HOLDS, 1);
    let group = e.label();
    e.ld(T0, S0, G_BG);
    e.brz(T0, group);
    e.ld(T0, St, CURRENT);
    e.st(T0, F_CLOSING, S0);
    e.bind(group);
    park(e, LINE, 1 << WF_CLOSING, None, None);
    e.ld(S1, S0, G_REF);
    push(e, FiberHelper::CloseResume, true);
    e.leave(1);

    bind(e, FiberHelper::CloseResume);
    e.enter(1);
    pop(e);
    e.bump(HOLDS, -1);
    e.ld(T0, St, CURRENT);
    e.sti(T0, F_CLOSING, 0);
    e.bind(finish);
    let (first, replace, out) = (e.label(), e.label(), e.label());
    e.ld(S1, S0, G_MODE);
    e.brnz(S1, first);
    e.ld(S1, S0, G_BODY_MODE);
    e.ld(S2, S0, G_BODY);
    e.sti(S0, G_BODY_REF, 0);
    e.jmp(out);
    e.bind(first);
    e.ld(S2, S0, G_ERROR);
    e.ld(T0, S0, G_BG);
    e.brz(T0, replace);
    e.ld(T0, S0, G_BODY_MODE);
    e.br_ne_imm(T0, M_THROW, replace);
    e.ld(T1, S0, G_BODY);
    let both = e.label();
    br_not_interrupted(e, T1, both);
    e.jmp(replace);
    e.bind(both);
    e.sp_sub(32);
    e.st(Sp, 0, T1);
    part(
        e,
        8,
        "\nnote: the release of handler Task.Background also failed: ",
    );
    e.st(Sp, 16, S2);
    concat_parts(e, 3);
    e.mov(S2, Ret);
    e.ld(T1, Sp, 0);
    e.ld32(T0, T1, AUX);
    e.st32(S2, AUX, T0);
    e.sp_add(32);
    e.jmp(out);
    e.bind(replace);
    e.sti(S0, G_ERROR, 0);
    e.bind(out);
    e.drop(S0);
    input_put(e, S1, S2);
    e.mov(Ret, S2);
    e.leave(1);
}

// Construct Success, Failure or Some from an owned value in S2. S1 is
// the result mode. A queue item is already a Some, with a private next link.
fn variant<'a, E: M7Asm<'a>>(e: &mut E, tag: u64, item: bool) {
    let (scalar, store) = (e.label(), e.label());
    let (bytes, mask) = if item { (24, 4) } else { (16, 0) };
    e.brz(S1, scalar);
    e.alloc(bytes, mask | 2);
    e.jmp(store);
    e.bind(scalar);
    e.alloc(bytes, mask);
    e.bind(store);
    e.sti(Ret, 0, tag);
    e.st(Ret, 8, S2);
    if item {
        e.sti(Ret, ITEM_NEXT, 0);
    }
}

fn attempts<'a, E: M7Asm<'a>>(e: &mut E) {
    bind(e, FiberHelper::Attempt);
    e.enter(0);
    e.mov(S0, A1);
    e.call_closure();
    e.mov(S2, Ret);
    let (finish, success, die, fail, cause, unwind) = (
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
    );
    e.ld(T0, St, SUSPENDING);
    e.brz(T0, finish);
    e.imm(S1, 1);
    push(e, FiberHelper::AttemptResume, false);
    e.leave(0);
    bind(e, FiberHelper::AttemptResume);
    e.enter(0);
    pop(e);
    e.bind(finish);
    e.ld(T1, St, DEFECT);
    e.brz(T1, fail);
    br_not_interrupted(e, T1, die);
    e.jmp(unwind);
    e.bind(die);
    e.ld(T0, St, CURRENT);
    e.ld(T0, T0, F_UNWIND);
    e.brnz(T0, unwind);
    e.sti(St, DEFECT, 0);
    e.imm(S0, 1);
    e.jmp(cause);
    e.bind(unwind);
    e.imm(Ret, 0);
    e.leave(0);
    e.bind(fail);
    e.ld(T1, St, FAILURE);
    e.brz(T1, success);
    e.sti(St, FAILURE, 0);
    e.imm(S0, 0);
    e.bind(cause);
    e.mov(S2, T1);
    e.alloc(16, 2);
    e.st(Ret, 0, S0);
    e.st(Ret, 8, S2);
    e.mov(S2, Ret);
    e.imm(S1, M_REF);
    variant(e, 1, false);
    e.leave(0);
    e.bind(success);
    e.mov(S1, S0);
    variant(e, 0, false);
    e.leave(0);

    bind(e, FiberHelper::RaiseCause);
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

fn notes<'a, E: M7Asm<'a>>(e: &mut E) {
    bind(e, FiberHelper::ShowCause);
    let (format, defect, concat) = (e.label(), e.label(), e.label());
    e.ld(T0, A0, 0);
    e.ld(A1, A0, 8);
    e.addi(A0, T0, 1);
    e.bind(format);
    e.enter(2);
    e.mov(S0, A1);
    e.dup(S0);
    e.br_eq_imm(A0, M_THROW, defect);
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
    e.bind(concat);
    e.st(Sp, 8, S0);
    concat_parts(e, 2);
    e.mov(S1, Ret);
    e.drop(S0);
    e.mov(Ret, S1);
    e.leave(2);

    bind(e, FiberHelper::Note);
    e.enter(3);
    e.mov(S0, A0);
    e.mov(S1, A2);
    e.mov(A0, A1);
    e.mov(A1, S1);
    e.call(format);
    e.mov(S2, Ret);
    e.drop(S1);
    e.ld(S1, S0, G_ERROR);
    part(e, 8, "\nnote: another task also failed: ");
    e.st(Sp, 16, S2);
    let (error, unique, scan, append, insert, done) = (
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
    );
    e.ld(T0, S0, G_MODE);
    e.br_eq_imm(T0, M_FAIL, error);
    e.st(Sp, 0, S1);
    concat_parts(e, 3);
    e.ld32(T0, S1, AUX);
    e.st32(Ret, AUX, T0);
    e.st(S0, G_ERROR, Ret);
    e.drop(S1);
    e.jmp(done);

    e.bind(error);
    // Nullary constructors are immortal. Give this occurrence an identity.
    e.ld32(T0, S1, -16);
    e.brnz(T0, unique);
    e.alloc(8, 0);
    e.ld(T0, S1, 0);
    e.st(Ret, 0, T0);
    e.ld32(T0, S1, AUX);
    e.st32(Ret, AUX, T0);
    e.mov(S1, Ret);
    e.st(S0, G_ERROR, S1);
    e.bind(unique);
    e.ld(S0, St, NOTES);
    e.bind(scan);
    e.brz(S0, insert);
    e.ld(T0, S0, 0);
    e.br_eq(T0, S1, append);
    e.ld(S0, S0, 16);
    e.jmp(scan);
    e.bind(append);
    e.ld(S1, S0, 8);
    e.st(Sp, 0, S1);
    concat_parts(e, 3);
    e.st(S0, 8, Ret);
    e.drop(S1);
    e.jmp(done);
    e.bind(insert);
    e.alloc(24, 7);
    e.mov(S0, Ret);
    e.dup(S1);
    e.st(S0, 0, S1);
    e.ld(T0, St, NOTES);
    e.st(S0, 16, T0);
    e.st(St, NOTES, S0);
    part(e, 0, "");
    concat_parts(e, 3);
    e.st(S0, 8, Ret);
    e.bind(done);
    e.drop(S2);
    e.leave(3);
}

// Park on a line of S0. The request and optional queued item are transferred
// into the wait. An interrupted offer loses its item when the wait is dropped.
fn park<'a, E: M7Asm<'a>>(e: &mut E, line: i32, flags: u64, arg: Option<R>, item: Option<R>) {
    e.mov(A0, S0);
    e.addi(A1, S0, line);
    e.imm(A2, flags | (1 << WF_BLOCKED));
    if let Some(r) = arg {
        e.mov(A3, r);
    } else {
        e.imm(A3, 0);
    }
    if let Some(r) = item {
        e.mov(R::A4, r);
    } else {
        e.imm(R::A4, 0);
    }
    call(e, FiberHelper::Park);
}

fn cells<'a, E: M7Asm<'a>>(e: &mut E) {
    bind(e, FiberHelper::Park);
    e.enter(2);
    e.mov(S0, A0);
    e.mov(S1, A1);
    e.mov(S2, A2);
    e.st(Sp, 0, A3);
    e.st(Sp, 8, R::A4);
    alloc_wait(e);
    e.mov(T0, Ret);
    for off in (0..WAIT_BYTES as i32).step_by(8) {
        e.sti(T0, off, 0);
    }
    e.st(T0, W_FLAGS, S2);
    e.dup(S0);
    e.st(T0, W_OWNER, S0);
    e.st(T0, W_LINE, S1);
    e.ld(T1, Sp, 0);
    e.st(T0, W_ARG, T1);
    e.ld(T1, Sp, 8);
    e.st(T0, W_ITEM, T1);
    suspend_on(e, T0);
    e.imm(Ret, 0);
    e.leave(2);

    bind(e, FiberHelper::Deferred);
    e.enter(0);
    zeroed(e, 40, &[RESULT_REF]);
    e.leave(0);

    bind(e, FiberHelper::Complete);
    e.enter(0);
    let (full, wake) = (e.label(), e.label());
    e.ld(T0, A0, STATUS);
    e.brnz(T0, full);
    e.sti(A0, STATUS, 1);
    e.st(A0, RESULT, A1);
    e.brz(A2, wake);
    e.dup(A1);
    e.st(A0, RESULT_REF, A1);
    e.bind(wake);
    call(e, FiberHelper::Wake);
    e.imm(Ret, 1);
    e.leave(0);
    e.bind(full);
    e.imm(Ret, 0);
    e.leave(0);

    bind(e, FiberHelper::Poll);
    e.enter(0);
    let (none, make) = (e.label(), e.label());
    e.ld(T0, A0, STATUS);
    e.brz(T0, none);
    e.ld(S2, A0, RESULT);
    e.ld(S1, A0, RESULT_REF);
    e.brz(S1, make);
    e.dup(S2);
    e.bind(make);
    variant(e, 0, false);
    e.leave(0);
    e.bind(none);
    let nil = e.none();
    e.lea(Ret, nil);
    e.leave(0);

    // A join unwraps a scalar Any. Deferred already stores the native word.
    bind(e, FiberHelper::Read);
    e.enter(0);
    e.mov(S0, A0);
    e.mov(S1, A1);
    e.mov(S2, A2);
    call(e, FiberHelper::Check);
    let (blocked, error, scalar, ready, wait, plain) = (
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
    );
    e.brnz(Ret, error);
    e.ld(T0, S0, STATUS);
    e.brz(T0, blocked);
    e.br_ne_imm(T0, 1, wait);
    e.ld(T0, S0, RESULT);
    e.brz(S1, scalar);
    e.dup(T0);
    e.jmp(ready);
    e.bind(scalar);
    e.brz(S2, ready);
    e.ld(T0, T0, 0);
    e.bind(ready);
    e.mov(Ret, T0);
    e.leave(0);
    e.bind(blocked);
    // 1 denotes a boxed scalar; 0 a native scalar; 3 a reference.
    e.brnz(S1, plain);
    e.mov(S1, S2);
    e.bind(plain);
    park(e, LINE, 0, Some(S1), None);
    e.leave(0);
    e.bind(wait);
    let interrupted = e.interrupted();
    e.lea(T0, interrupted);
    e.st(St, DEFECT, T0);
    e.bind(error);
    e.imm(Ret, 0);
    e.leave(0);

    bind(e, FiberHelper::Wake);
    e.enter(0);
    e.mov(S0, A0);
    let (lp, out, failed, reference, send) =
        (e.label(), e.label(), e.label(), e.label(), e.label());
    e.bind(lp);
    e.ld(S1, S0, LINE);
    e.brz(S1, out);
    e.ld(T0, S0, STATUS);
    e.br_ne_imm(T0, 1, failed);
    e.ld(S2, S0, RESULT);
    e.ld(A1, S1, W_ARG);
    e.br_eq_imm(A1, M_REF, reference);
    e.brz(A1, send);
    e.ld(S2, S2, 0);
    e.imm(A1, M_VAL);
    e.jmp(send);
    e.bind(reference);
    e.dup(S2);
    e.jmp(send);
    e.bind(failed);
    e.imm(A1, M_THROW);
    e.lea(S2, interrupted);
    e.bind(send);
    e.mov(A0, S1);
    e.mov(A2, S2);
    call_h(e, H::Cont);
    e.jmp(lp);
    e.bind(out);
    e.leave(0);
}

// Build a defect with the signed request in S1, and optionally the
// semaphore's capacity. The caller returns zero along the defect edge.
fn bad_count<'a, E: M7Asm<'a>>(e: &mut E, prefix: &str, capacity: bool) {
    e.sp_sub(32);
    part(e, 0, prefix);
    e.mov(A0, S1);
    call_h(e, H::IntToStr);
    e.st(Sp, 8, Ret);
    if capacity {
        part(e, 16, " permits of a semaphore with ");
        e.ld(A0, S0, CAPACITY);
        call_h(e, H::IntToStr);
        e.st(Sp, 24, Ret);
    }
    concat_parts(e, if capacity { 4 } else { 2 });
    e.st(St, DEFECT, Ret);
    e.ld(T0, Sp, 8);
    e.drop(T0);
    if capacity {
        e.ld(T0, Sp, 24);
        e.drop(T0);
    }
    e.sp_add(32);
    e.imm(Ret, 0);
    e.leave(0);
}

fn semaphores<'a, E: M7Asm<'a>>(e: &mut E) {
    for (h, queue) in [(FiberHelper::Queue, true), (FiberHelper::Semaphore, false)] {
        bind(e, h);
        e.enter(0);
        let bad = e.label();
        e.sext32(S1, A0);
        e.br_lez(S1, bad);
        if queue {
            zeroed(e, 72, &[ITEMS]);
        } else {
            zeroed(e, 32, &[]);
            e.st(Ret, COUNT, S1);
        }
        e.st(Ret, CAPACITY, S1);
        e.leave(0);
        e.bind(bad);
        bad_count(
            e,
            if queue {
                "queue needs a capacity of at least 1, but got "
            } else {
                "semaphore needs at least 1 permit, but got "
            },
            false,
        );
    }

    bind(e, FiberHelper::Acquire);
    e.enter(0);
    e.mov(S0, A0);
    e.sext32(S1, A1);
    e.mov(S2, A2);
    let (check, small, large, valid, block, no) = (
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
    );
    e.brnz(S2, check);
    call(e, FiberHelper::Check);
    e.brnz(Ret, no);
    e.bind(check);
    e.br_lez(S1, small);
    e.ld(T0, S0, CAPACITY);
    e.sub(T0, S1, T0);
    e.br_lez(T0, valid);
    e.jmp(large);
    e.bind(valid);
    e.ld(T0, S0, LINE);
    e.brnz(T0, block);
    e.ld(T1, S0, COUNT);
    e.sub(T0, T1, S1);
    e.addi(T1, T0, 1);
    e.br_lez(T1, block);
    e.st(S0, COUNT, T0);
    e.imm(Ret, 1);
    e.leave(0);
    e.bind(block);
    e.brnz(S2, no);
    park(e, LINE, 1 << WF_PERMITS, Some(S1), None);
    e.bind(no);
    e.imm(Ret, 0);
    e.leave(0);
    for (label, capacity, reason) in [
        (small, false, " needs at least 1 permit, but got "),
        (large, true, " asked for "),
    ] {
        e.bind(label);
        let try_ = e.label();
        e.brnz(S2, try_);
        bad_count(e, &format!("`Permits`{reason}"), capacity);
        e.bind(try_);
        bad_count(e, &format!("`TryPermits`{reason}"), capacity);
    }

    bind(e, FiberHelper::Release);
    e.ld(T0, A0, COUNT);
    e.add(T0, T0, A1);
    e.st(A0, COUNT, T0);
    bind(e, FiberHelper::Serve);
    e.enter(0);
    e.mov(S0, A0);
    let (lp, done) = (e.label(), e.label());
    e.bind(lp);
    e.ld(S1, S0, LINE);
    e.brz(S1, done);
    e.ld(T0, S0, COUNT);
    e.ld(T1, S1, W_ARG);
    e.sub(T0, T0, T1);
    e.addi(T1, T0, 1);
    e.br_lez(T1, done);
    e.st(S0, COUNT, T0);
    serve(e, S1, None, false);
    e.jmp(lp);
    e.bind(done);
    e.leave(0);
}

// A transfer of a queue value or a permit has already happened when the
// corresponding continuation is queued. Do not interrupt it before it runs.
fn serve<'a, E: M7Asm<'a>>(e: &mut E, wait: R, value: Option<R>, success: bool) {
    e.set_bit(wait, W_FLAGS, WF_SERVED);
    e.mov(A0, wait);
    if let Some(r) = value {
        e.imm(A1, M_REF);
        e.mov(A2, r);
    } else {
        e.imm(A1, M_VAL);
        e.imm(A2, u64::from(success));
    }
    call_h(e, H::Cont);
}

fn append<'a, E: M7Asm<'a>>(e: &mut E, item: R) {
    let (first, done) = (e.label(), e.label());
    e.ld(T0, S0, LAST_ITEM);
    e.brz(T0, first);
    e.st(T0, ITEM_NEXT, item);
    e.jmp(done);
    e.bind(first);
    e.st(S0, ITEMS, item);
    e.bind(done);
    e.st(S0, LAST_ITEM, item);
    e.ld(T0, S0, COUNT);
    e.addi(T0, T0, 1);
    e.st(S0, COUNT, T0);
}

fn queues<'a, E: M7Asm<'a>>(e: &mut E) {
    bind(e, FiberHelper::Offer);
    e.enter(1);
    e.mov(S0, A0);
    e.mov(S1, A2);
    e.mov(S2, A1);
    e.st(Sp, 0, A3);
    let (check, no, make, full, store, yes) = (
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
    );
    e.brnz(A3, check);
    call(e, FiberHelper::Check);
    e.brnz(Ret, no);
    e.bind(check);
    e.ld(T0, S0, CLOSED);
    e.brnz(T0, no);
    e.brz(S1, make);
    e.dup(S2);
    e.bind(make);
    variant(e, 0, true);
    e.mov(S2, Ret);
    e.ld(T0, S0, COUNT);
    e.ld(T1, S0, CAPACITY);
    e.br_eq(T0, T1, full);
    e.ld(S1, S0, LINE);
    e.brz(S1, store);
    serve(e, S1, Some(S2), false);
    e.jmp(yes);
    e.bind(store);
    append(e, S2);
    e.bind(yes);
    e.imm(Ret, 1);
    e.leave(1);
    e.bind(full);
    let block = e.label();
    e.ld(T0, Sp, 0);
    e.brz(T0, block);
    e.drop(S2);
    e.jmp(no);
    e.bind(block);
    park(e, OFFERS, 0, None, Some(S2));
    e.bind(no);
    e.imm(Ret, 0);
    e.leave(1);

    bind(e, FiberHelper::Take);
    e.enter(0);
    e.mov(S0, A0);
    e.mov(S1, A1);
    let (check, empty, more, done, none, failed) = (
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
        e.label(),
    );
    e.brnz(S1, check);
    call(e, FiberHelper::Check);
    e.brnz(Ret, failed);
    e.bind(check);
    e.ld(S2, S0, ITEMS);
    e.brz(S2, empty);
    e.ld(T0, S2, ITEM_NEXT);
    e.sti(S2, ITEM_NEXT, 0);
    e.st(S0, ITEMS, T0);
    e.brnz(T0, more);
    e.sti(S0, LAST_ITEM, 0);
    e.bind(more);
    e.ld(T0, S0, COUNT);
    e.addi(T0, T0, -1);
    e.st(S0, COUNT, T0);
    e.ld(S1, S0, OFFERS);
    e.brz(S1, done);
    e.ld(A1, S1, W_ITEM);
    e.sti(S1, W_ITEM, 0);
    append(e, A1);
    serve(e, S1, None, true);
    e.bind(done);
    e.mov(Ret, S2);
    e.leave(0);
    e.bind(empty);
    e.brnz(S1, none);
    e.ld(T0, S0, CLOSED);
    e.brnz(T0, none);
    park(e, LINE, 0, None, None);
    e.bind(failed);
    e.imm(Ret, 0);
    e.leave(0);
    e.bind(none);
    let nil = e.none();
    e.lea(Ret, nil);
    e.leave(0);

    bind(e, FiberHelper::Close);
    e.enter(0);
    e.mov(S0, A0);
    e.sti(S0, CLOSED, 1);
    for line in [LINE, OFFERS] {
        let (lp, done) = (e.label(), e.label());
        e.bind(lp);
        e.ld(S1, S0, line);
        e.brz(S1, done);
        if line == LINE {
            e.lea(S2, nil);
            serve(e, S1, Some(S2), false);
        } else {
            serve(e, S1, None, false);
        }
        e.jmp(lp);
        e.bind(done);
    }
    e.leave(0);
}
