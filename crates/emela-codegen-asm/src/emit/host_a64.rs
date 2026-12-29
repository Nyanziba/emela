//! The host boundary (`Std.Process`, `Std.Console`, closed pipes), the memoization of module
//! `const`s with their cycle guard, and the defects whose message holds a value.
//!
//! The code is written once against [`M7Asm`] (see `effects_a64.rs` for its register rules) and
//! the few platform operations of [`HostAsm`]. This file holds the shared part and the AArch64
//! instantiation, `host_x64.rs` the x86_64 one.
//!
//! # Ownership
//!
//! The arguments of external functions are borrowed (`emela_lir::heap::rc`): the functions here
//! never drop them. A result is a new reference.
//!
//! # Constants
//!
//! `rt_state[RT_STATE_CONSTS_OFF]` holds a table, allocated at the first use of any const, with
//! one entry of three words per const: its state, its value or defect, and whether the value is a
//! reference. The states are [`UNEVALUATED`], [`EVALUATING`], [`EVALUATED`] and [`FAILED`].

use emela_lir::{FnId, Function, Operand, Repr};

use super::effects_a64::{H, M7Asm, R};
use super::{
    AArch64Emitter, AUX_INTERRUPTED, AUX_SELF_REFERENCE, FnCtx, RT_STATE_ARGC_OFF,
    RT_STATE_ARGV_OFF, RT_STATE_CONSTS_OFF, RT_STATE_DEFECT_OFF, RT_STATE_EXIT_CODE_OFF,
    RT_STATE_STDERR_CLOSED_OFF, RT_STATE_STDOUT_CLOSED_OFF,
};
use crate::isa::aarch64::{Cond, Label};
use crate::platform::Platform;

use R::{A0, A1, A2, A3, A4, Ret, S0, S1, S2, Sp, St, T0, T1};

const ARGC: i32 = RT_STATE_ARGC_OFF as i32;
const ARGV: i32 = RT_STATE_ARGV_OFF as i32;
const CONSTS: i32 = RT_STATE_CONSTS_OFF as i32;
const DEFECT: i32 = RT_STATE_DEFECT_OFF as i32;
const STDOUT_CLOSED: i32 = RT_STATE_STDOUT_CLOSED_OFF as i32;
const STDERR_CLOSED: i32 = RT_STATE_STDERR_CLOSED_OFF as i32;
/// The `aux` word of an object's header.
const AUX: i32 = -12;

// The entry of a const.
const C_STATE: i32 = 0;
/// The value, or the remembered defect in the state [`FAILED`].
const C_VALUE: i32 = 8;
const C_IS_REF: i32 = 16;
const C_BYTES: usize = 24;
const UNEVALUATED: u64 = 0;
const EVALUATING: u64 = 1;
const EVALUATED: u64 = 2;
const FAILED: u64 = 3;

/// The most bytes one write asks for: hosts refuse a count that does not fit in 31 bits.
const WRITE_MAX: u64 = 1 << 30;

/// `EINTR` and `EPIPE` have these numbers on every Unix host.
pub(super) const EINTR: u64 = 4;
pub(super) const EPIPE: u64 = 32;
pub(super) const SIGPIPE: u64 = 13;
/// `POLLOUT`, in the `events` half of a `struct pollfd` read as one word.
pub(super) const POLLOUT_WORD: u64 = 4 << 32;

/// The helpers of this file.
#[derive(Clone, Copy)]
pub(super) struct HostLabels<L> {
    pub(super) const_enter: L,
    pub(super) const_leave: L,
    pub(super) const_cleanup: L,
    pub(super) neg_shift: L,
    pub(super) float_range: L,
    pub(super) write_stdout: L,
    pub(super) write_stderr: L,
    pub(super) float_to_str: L,
}

/// Which parts of the host runtime the module needs.
#[derive(Clone, Copy)]
pub(super) struct HostUse {
    pub(super) args: bool,
    pub(super) stdout: bool,
    pub(super) stderr: bool,
    pub(super) shift_defect: bool,
    pub(super) float_defect: bool,
    pub(super) consts: usize,
}

/// Where a write that did not complete goes on.
pub(super) struct WriteExits<L> {
    /// It was interrupted: try again.
    pub(super) again: L,
    /// The descriptor would block: wait, then try again.
    pub(super) blocked: L,
    /// The reader has closed the pipe.
    pub(super) gone: L,
    /// Another error, which discards the write.
    pub(super) failed: L,
}

/// The platform operations of the host boundary.
pub(super) trait HostAsm<'a>: M7Asm<'a> {
    fn host_labels(&self) -> HostLabels<Self::L>;
    fn host_use(&self) -> HostUse;
    /// A static String of its own with the `aux` word.
    fn static_string(&mut self, aux: u32, s: &str) -> Self::L;
    /// Branches if `a < b` (unsigned).
    fn br_ltu(&mut self, a: R, b: R, l: Self::L);
    /// Stores the arguments of the process in `rt_state`. The entry has captured them.
    fn store_args(&mut self);
    /// Makes a write to a closed pipe fail instead of ending the process.
    fn ignore_sigpipe(&mut self);
    /// Writes the `A2` bytes at `A1` to the descriptor. `Ret` is the number of bytes written.
    fn write_some(&mut self, fd: u32, exits: &WriteExits<Self::L>);
    /// Waits until the descriptor takes a write. May use the local 0.
    fn wait_writable(&mut self, fd: u32);
    /// Calls `body` with the value of the scratch register that the call sites of the value
    /// defects load, keeping every other register, and returns.
    fn call_keeping_registers(&mut self, body: Self::L);
}

fn call_h<'a, E: HostAsm<'a>>(e: &mut E, h: H) {
    let l = e.helper(h);
    e.call(l);
}

/// The name a defect message gives a const: without its module and the suffixes of generated
/// functions (`$closure0`) and monomorphized copies (`[Int]`).
fn short_name(name: &str) -> &str {
    let name = name.split(['$', '[']).next().unwrap_or(name);
    name.rsplit('.').next().unwrap_or(name)
}

// ---- The entry ----

pub(super) fn entry_init<'a, E: HostAsm<'a>>(e: &mut E) {
    let needs = e.host_use();
    if needs.args {
        // Nothing has been allocated yet, so this is the first slab, whatever the module needs.
        e.map_first_slab();
        e.store_args();
    }
    if needs.stdout || needs.stderr {
        e.ignore_sigpipe();
    }
}

pub(super) fn host_helpers<'a, E: HostAsm<'a>>(e: &mut E) {
    let (needs, l) = (e.host_use(), e.host_labels());
    if needs.stdout {
        write_checked(e, 1, l.write_stdout);
    }
    if needs.stderr {
        write_checked(e, 2, l.write_stderr);
    }
    if needs.consts > 0 {
        const_enter(e, l.const_enter, needs.consts);
        const_leave(e, l.const_leave);
        const_cleanup(e, l.const_cleanup, needs.consts);
    }
    if needs.shift_defect {
        value_defect(e, l.neg_shift, "negative shift amount: ", "", |e| {
            e.sext32(A0, A0);
            call_h(e, H::IntToStr);
        });
    }
    if needs.float_defect {
        value_defect(e, l.float_range, "cannot convert ", " to Int", |e| {
            e.call(l.float_to_str);
        });
    }
}

// ---- Standard output and standard error ----

/// `write(s: borrowed)`: writes the bytes of `s`. Once the reader has closed the stream, writes to
/// it are discarded; the first such write to standard output also raises the interruption, so that
/// the releases of the active handlers run before the program exits with 141.
fn write_checked<'a, E: HostAsm<'a>>(e: &mut E, fd: u32, label: E::L) {
    let is_stdout = fd == 1;
    let closed = if is_stdout {
        STDOUT_CLOSED
    } else {
        STDERR_CLOSED
    };
    let (open, next, small, done) = (e.label(), e.label(), e.label(), e.label());
    let exits = WriteExits {
        again: next,
        blocked: e.label(),
        gone: e.label(),
        failed: done,
    };
    e.bind(label);
    e.enter(1);
    e.mov(S0, A0);
    e.brz(St, open);
    e.ld(T0, St, closed);
    e.brnz(T0, done);
    e.bind(open);
    e.addi(S1, S0, 8);
    e.ld(S2, S0, 0);

    e.bind(next);
    e.brz(S2, done);
    e.mov(A1, S1);
    e.mov(A2, S2);
    e.br_ltu_imm(A2, WRITE_MAX, small);
    e.imm(A2, WRITE_MAX);
    e.bind(small);
    e.write_some(fd, &exits);
    // A host that takes no byte and reports no error would take none the next time either.
    e.brz(Ret, done);
    e.add(S1, S1, Ret);
    e.sub(S2, S2, Ret);
    e.jmp(next);

    e.bind(exits.blocked);
    e.wait_writable(fd);
    e.jmp(next);

    e.bind(exits.gone);
    if is_stdout {
        call_h(e, H::EnsureState);
        e.sti(St, closed, 1);
        super::fiber::interrupt_launch(e);
        let interrupted = e.interrupted();
        e.lea(A0, interrupted);
        // Keeps a defect that is already pending.
        call_h(e, H::Raise);
    } else {
        // Without the state nothing remembers the closed stream, and the next write finds out again.
        e.brz(St, done);
        e.sti(St, closed, 1);
    }
    e.bind(done);
    e.imm(Ret, 0);
    e.leave(1);
}

/// Writes the String in `A0` and a line ending. A closed stream discards the line ending too.
fn write_line<'a, E: HostAsm<'a>>(e: &mut E, write: E::L) {
    e.enter(0);
    e.call(write);
    let nl = e.intern("\n");
    e.lea(A0, nl);
    e.call(write);
    e.leave(0);
}

// ---- The external functions ----

/// Emits the body of an external function.
pub(super) fn external_fn<'a, E: HostAsm<'a>>(e: &mut E, name: &str) {
    let l = e.host_labels();
    match name {
        "Std.Process.arg_count" => {
            arg_count(e);
            e.ret();
        }
        "Std.Process.arg_at" => arg_at(e),
        "Std.Process.write_stdout" => e.jmp(l.write_stdout),
        "Std.Process.write_stderr" => e.jmp(l.write_stderr),
        "Std.Console.console_log" => write_line(e, l.write_stdout),
        "Std.Console.console_error" => write_line(e, l.write_stderr),
        // The layer `Process` opens the registry of SystemTcp even in a program without
        // connections. The operations that would put one in it are not available on `asm`.
        "Std.Tcp.host_open_registry" | "Std.Tcp.host_release_registry" => {
            e.imm(Ret, 0);
            e.ret();
        }
        _ => unbound(e, name),
    }
}

/// The body of an external function without an implementation here. The frontend reports the ones
/// that a program can call, so only an operation that nothing performs refers to this one.
fn unbound<'a, E: HostAsm<'a>>(e: &mut E, name: &str) {
    let name = name.split(['$', '[']).next().unwrap_or(name);
    let message = e.intern(&format!(
        "external function {name} has no binding for target asm"
    ));
    if e.needs().needs_rt_state {
        e.enter(0);
        e.lea(A0, message);
        call_h(e, H::Raise);
        e.imm(Ret, 0);
        e.leave(0);
    } else {
        e.lea(A0, message);
        let l = e.helper(H::DefectStr);
        e.jmp(l);
    }
}

/// Loads the number of arguments after the name of the program into `Ret`. `argc` is a C `int`, so
/// the result is in the range of Int. Clobbers `T0`.
fn arg_count<'a, E: HostAsm<'a>>(e: &mut E) {
    let (none, done) = (e.label(), e.label());
    e.ld(T0, St, ARGC);
    e.br_lez(T0, none);
    e.addi(Ret, T0, -1);
    e.jmp(done);
    e.bind(none);
    e.imm(Ret, 0);
    e.bind(done);
}

/// `arg_at(index) -> String`: a new String with the argument, each maximal ill-formed subsequence
/// of its UTF-8 replaced by U+FFFD, or `""` if the index is out of range.
fn arg_at<'a, E: HostAsm<'a>>(e: &mut E) {
    let (missing, length, measured) = (e.label(), e.label(), e.label());
    e.enter(0);
    e.sext32(S1, A0);
    arg_count(e);
    e.mov(T0, Ret);
    // A negative index is a large unsigned one.
    let found = e.label();
    e.br_ltu(S1, T0, found);
    e.jmp(missing);
    e.bind(found);
    e.ld(T0, St, ARGV);
    e.shli(T1, S1, 3);
    e.add(T0, T0, T1);
    e.ld(S0, T0, 8);
    e.imm(S2, 0);
    e.bind(length);
    e.ldb_idx(T0, S0, S2);
    e.brz(T0, measured);
    e.addi(S2, S2, 1);
    e.jmp(length);
    e.bind(measured);
    // At worst every byte becomes the three of U+FFFD; then the length and the final NUL.
    e.shli(T0, S2, 1);
    e.add(A0, T0, S2);
    e.addi(A0, A0, 16);
    e.imm(A1, 0);
    call_h(e, H::AllocRc);
    e.mov(S1, Ret);
    e.addi(A0, S1, 8);
    copy_utf8(e);
    e.imm(T0, 0);
    e.stb(A0, T0);
    e.sub(T0, A0, S1);
    e.addi(T0, T0, -8);
    e.st(S1, 0, T0);
    e.mov(Ret, S1);
    e.leave(0);

    e.bind(missing);
    let empty = e.intern("");
    e.lea(Ret, empty);
    e.leave(0);
}

/// Copies the NUL-terminated bytes at `S0` to `A0` as well-formed UTF-8. Leaves `A0` behind the
/// last byte written. The final NUL is no continuation byte, so it ends a truncated sequence.
fn copy_utf8<'a, E: HostAsm<'a>>(e: &mut E) {
    // A1 = continuation bytes left, [A2, A3) = the range of the next one, T1 = bytes accepted.
    let (next, done, bad) = (e.label(), e.label(), e.label());
    let (two, three, four, check) = (e.label(), e.label(), e.label(), e.label());
    let (copy, copy_byte) = (e.label(), e.label());
    e.bind(next);
    e.imm(T1, 0);
    e.ldb_idx(T0, S0, T1);
    e.brz(T0, done);
    e.imm(T1, 1);
    e.br_ltu_imm(T0, 0x80, copy);
    e.imm(A2, 0x80);
    e.imm(A3, 0xC0);
    e.br_ltu_imm(T0, 0xC2, bad);
    e.br_ltu_imm(T0, 0xE0, two);
    e.br_ltu_imm(T0, 0xF0, three);
    e.br_ltu_imm(T0, 0xF5, four);
    e.jmp(bad);

    e.bind(two);
    e.imm(A1, 1);
    e.jmp(check);

    // No overlong forms (E0) and no surrogates (ED).
    e.bind(three);
    e.imm(A1, 2);
    narrow(e, 0xE0, A2, 0xA0);
    narrow(e, 0xED, A3, 0xA0);
    e.jmp(check);

    // No overlong forms (F0) and nothing above U+10FFFF (F4).
    e.bind(four);
    e.imm(A1, 3);
    narrow(e, 0xF0, A2, 0x90);
    narrow(e, 0xF4, A3, 0x90);

    e.bind(check);
    e.ldb_idx(T0, S0, T1);
    e.br_ltu(T0, A2, bad);
    let in_range = e.label();
    e.br_ltu(T0, A3, in_range);
    e.jmp(bad);
    e.bind(in_range);
    e.imm(A2, 0x80);
    e.imm(A3, 0xC0);
    e.addi(T1, T1, 1);
    e.addi(A1, A1, -1);
    e.brnz(A1, check);

    e.bind(copy);
    e.imm(A4, 0);
    e.bind(copy_byte);
    e.ldb_idx(T0, S0, A4);
    e.stb(A0, T0);
    e.addi(A0, A0, 1);
    e.addi(A4, A4, 1);
    e.br_ne(A4, T1, copy_byte);
    e.add(S0, S0, T1);
    e.jmp(next);

    e.bind(bad);
    for byte in "\u{FFFD}".bytes() {
        e.imm(T0, u64::from(byte));
        e.stb(A0, T0);
        e.addi(A0, A0, 1);
    }
    e.add(S0, S0, T1);
    e.jmp(next);
    e.bind(done);
}

/// Sets `bound` to `v` if the lead byte in `T0` is `lead`.
fn narrow<'a, E: HostAsm<'a>>(e: &mut E, lead: u64, bound: R, v: u64) {
    let other = e.label();
    e.br_ne_imm(T0, lead, other);
    e.imm(bound, v);
    e.bind(other);
}

// ---- Constants ----

/// Emits what the callers of a const call. The code of its initializer follows at `body`.
pub(super) fn const_wrapper<'a, E: HostAsm<'a>>(e: &mut E, f: &Function, index: usize, body: E::L) {
    let l = e.host_labels();
    let is_ref = emela_lir::repr_of(&e.module().core, f.ret) == Repr::Ref;
    let name = short_name(&f.name);
    let prefix = e.intern(&format!("while evaluating const {name}: "));
    // Static and unique to this const, so the mark cannot affect another String with these bytes.
    let self_reference = e.static_string(
        AUX_SELF_REFERENCE,
        &format!("const {name} refers to itself while being evaluated"),
    );
    let entry = (index * C_BYTES) as u64;

    let (slow, out) = (e.label(), e.label());
    e.brz(St, slow);
    e.ld(T0, St, CONSTS);
    e.brz(T0, slow);
    e.imm(T1, entry);
    e.add(T0, T0, T1);
    e.ld(T1, T0, C_STATE);
    e.br_ne_imm(T1, EVALUATED, slow);
    e.ld(Ret, T0, C_VALUE);
    if is_ref {
        e.dup(Ret);
    }
    e.ret();

    e.bind(slow);
    e.enter(0);
    e.imm(A0, entry);
    e.lea(A1, self_reference);
    e.call(l.const_enter);
    e.brz(Ret, out);
    e.call(body);
    e.mov(A1, Ret);
    e.imm(A0, entry);
    e.imm(A2, u64::from(is_ref));
    e.lea(A3, prefix);
    e.call(l.const_leave);
    e.bind(out);
    e.leave(0);
}

/// `const_enter(entry offset, self-reference defect) -> whether to evaluate the initializer`, for a
/// const without a value. Otherwise raises the remembered defect or the self-reference.
fn const_enter<'a, E: HostAsm<'a>>(e: &mut E, label: E::L, count: usize) {
    let (have, clear, raise, evaluate) = (e.label(), e.label(), e.label(), e.label());
    e.bind(label);
    e.enter(0);
    e.mov(S0, A0);
    e.mov(S1, A1);
    call_h(e, H::EnsureState);
    e.ld(T0, St, CONSTS);
    e.brnz(T0, have);
    let bytes = (count * C_BYTES) as u64;
    e.imm(A0, bytes);
    e.imm(A1, 0);
    call_h(e, H::AllocRc);
    e.mov(T0, Ret);
    e.st(St, CONSTS, T0);
    // A recycled block is not zeroed.
    e.imm(T1, bytes);
    e.add(T1, T1, T0);
    e.bind(clear);
    e.addi(T1, T1, -8);
    e.sti(T1, 0, 0);
    e.br_ne(T1, T0, clear);
    e.bind(have);
    e.add(S0, S0, T0);
    e.ld(T0, S0, C_STATE);
    e.brz(T0, evaluate);
    e.br_eq_imm(T0, EVALUATING, raise);
    e.ld(S1, S0, C_VALUE);
    e.bind(raise);
    e.mov(A0, S1);
    call_h(e, H::Raise);
    e.imm(Ret, 0);
    e.leave(0);
    e.bind(evaluate);
    e.sti(S0, C_STATE, EVALUATING);
    e.imm(Ret, 1);
    e.leave(0);
}

/// `const_leave(entry offset, value: owned, is_ref, message prefix) -> value`: remembers how the
/// evaluation ended.
///
/// A defect is remembered with the name of the const in front. An interruption and a
/// self-reference pass through: the const can be evaluated again.
fn const_leave<'a, E: HostAsm<'a>>(e: &mut E, label: E::L) {
    let (failed, scalar, forget, nothing) = (e.label(), e.label(), e.label(), e.label());
    e.bind(label);
    e.enter(2);
    e.ld(S0, St, CONSTS);
    e.add(S0, S0, A0);
    e.mov(S1, A1);
    e.mov(S2, A3);
    e.st(S0, C_IS_REF, A2);
    e.ld(T0, St, DEFECT);
    e.brnz(T0, failed);
    e.st(S0, C_VALUE, S1);
    e.brz(A2, scalar);
    e.dup(S1);
    e.bind(scalar);
    e.sti(S0, C_STATE, EVALUATED);
    e.mov(Ret, S1);
    e.leave(2);

    e.bind(failed);
    e.ld32(T1, T0, AUX);
    e.br_eq_imm(T1, u64::from(AUX_INTERRUPTED), forget);
    e.br_eq_imm(T1, u64::from(AUX_SELF_REFERENCE), forget);
    e.st(Sp, 0, S2);
    e.st(Sp, 8, T0);
    e.mov(A0, Sp);
    e.imm(A1, 2);
    call_h(e, H::ConcatN);
    e.mov(S1, Ret);
    e.ld(S2, St, DEFECT);
    // The remembered defect keeps the location of a failed assert.
    e.ld32(T0, S2, AUX);
    e.st32(S1, AUX, T0);
    e.st(St, DEFECT, S1);
    e.drop(S2);
    e.dup(S1);
    e.st(S0, C_VALUE, S1);
    e.sti(S0, C_STATE, FAILED);
    e.jmp(nothing);
    e.bind(forget);
    e.sti(S0, C_STATE, UNEVALUATED);
    e.bind(nothing);
    e.imm(Ret, 0);
    e.leave(2);
}

/// `const_cleanup()`: drops the values, the defects and the table.
fn const_cleanup<'a, E: HostAsm<'a>>(e: &mut E, label: E::L, count: usize) {
    let (next, release, skip, freed, done) =
        (e.label(), e.label(), e.label(), e.label(), e.label());
    e.bind(label);
    e.enter(0);
    e.brz(St, done);
    e.ld(S0, St, CONSTS);
    e.brz(S0, done);
    e.sti(St, CONSTS, 0);
    e.mov(S1, S0);
    e.imm(S2, count as u64);
    e.bind(next);
    e.brz(S2, freed);
    e.ld(T0, S1, C_STATE);
    e.sti(S1, C_STATE, UNEVALUATED);
    e.br_eq_imm(T0, FAILED, release);
    e.br_ne_imm(T0, EVALUATED, skip);
    e.ld(T0, S1, C_IS_REF);
    e.brz(T0, skip);
    e.bind(release);
    e.ld(T0, S1, C_VALUE);
    e.drop(T0);
    e.bind(skip);
    e.addi(S1, S1, C_BYTES as i32);
    e.addi(S2, S2, -1);
    e.jmp(next);
    e.bind(freed);
    e.drop(S0);
    e.bind(done);
    e.leave(0);
}

pub(super) fn call_const_cleanup<'a, E: HostAsm<'a>>(e: &mut E) {
    if e.host_use().consts > 0 {
        let l = e.host_labels();
        e.call(l.const_cleanup);
    }
}

// ---- Defects with a value ----

/// A helper that raises `<prefix><value><suffix>`. `show` turns the value in `A0` into a String in
/// `Ret`. The call sites are the slow paths of operations that count as free of calls, so the
/// helper keeps every register.
fn value_defect<'a, E: HostAsm<'a>>(
    e: &mut E,
    label: E::L,
    prefix: &str,
    suffix: &str,
    show: impl FnOnce(&mut E),
) {
    let body = e.label();
    e.bind(label);
    e.call_keeping_registers(body);

    e.bind(body);
    e.enter(3);
    show(e);
    e.mov(S0, Ret);
    e.st(Sp, 8, S0);
    for (slot, s) in [(0, prefix), (16, suffix)] {
        let s = e.intern(s);
        e.lea(T0, s);
        e.st(Sp, slot, T0);
    }
    e.mov(A0, Sp);
    e.imm(A1, 3);
    call_h(e, H::ConcatN);
    e.mov(S1, Ret);
    e.drop(S0);
    e.mov(A0, S1);
    if e.needs().needs_rt_state {
        call_h(e, H::Raise);
        e.drop(S1);
        e.leave(3);
    } else {
        let l = e.helper(H::DefectStr);
        e.jmp(l);
    }
}

/// The payload of a String: its length, its bytes and a NUL.
pub(super) fn string_payload(s: &str) -> Vec<u8> {
    let mut payload = (s.len() as u64).to_le_bytes().to_vec();
    payload.extend_from_slice(s.as_bytes());
    payload.push(0);
    payload
}

// ---- AArch64 ----

/// The scratch register that holds the value of a value defect.
const X9: u32 = 9;
const XZR: u32 = 31;
const SP: u32 = 31;

/// The registers this file passes to the instruction encoder.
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

/// The caller-saved registers besides `x9`, in pairs. `x18` is reserved on Darwin and never used.
const SCRATCH_GPRS: [(u32, u32); 9] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 10),
    (11, 12),
    (13, 14),
    (15, 16),
    (17, XZR),
];
const SCRATCH_FPRS: [(u32, u32); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (16, 17),
    (18, 19),
    (20, 21),
    (22, 23),
    (24, 25),
    (26, 27),
    (28, 29),
    (30, 31),
];

impl<'a> AArch64Emitter<'a> {
    fn host_svc(&mut self, darwin: u16, linux: u16) {
        match self.platform {
            Platform::MacOsArm64 => {
                self.buf.movz(16, darwin, 0);
                self.buf.svc(0x80);
            }
            Platform::LinuxAarch64 => {
                self.buf.movz(8, linux, 0);
                self.buf.svc(0);
            }
            Platform::LinuxX86_64
            | Platform::WindowsX86_64
            | Platform::Stm32G473Rc
            | Platform::CortexM4Qemu
            | Platform::Stm32G473RcObj => {
                unreachable!("AArch64 emitter only handles AArch64 platforms")
            }
        }
    }

    pub(super) fn emit_host_entry_init(&mut self) {
        entry_init(self);
    }

    pub(super) fn emit_host_runtime_helpers(&mut self) {
        host_helpers(self);
    }

    pub(super) fn emit_host_external_fn(&mut self, _id: FnId, f: &Function) {
        if f.name == "Std.Process.set_exit_code" {
            let has_state = self.buf.new_label();
            self.buf.cbnz(true, 28, has_state);
            self.buf.b(self.exit_helper);
            self.buf.bind(has_state);
            self.buf.str_uoff64(0, 28, RT_STATE_EXIT_CODE_OFF);
            self.buf.ret();
        } else {
            external_fn(self, &f.name);
        }
    }

    pub(super) fn emit_const_wrapper(&mut self, id: FnId, f: &Function, body_lbl: Label) {
        let index = self.host_needs.const_indices[&id];
        const_wrapper(self, f, index, body_lbl);
    }

    /// Keeps the callee-saved registers.
    pub(super) fn emit_const_cleanup(&mut self) {
        call_const_cleanup(self);
    }

    /// Raises the defect of a negative shift amount. Clobbers only `x9` and `x30`.
    pub(super) fn emit_neg_shift_defect(&mut self, ctx: &FnCtx, amount: &Operand) {
        self.load_operand(ctx, amount, X9);
        self.buf.bl(self.defect_neg_shift_val_helper);
    }

    /// Raises the defect of a Float outside the range of Int. Clobbers only `x9` and `x30`.
    pub(super) fn emit_float_range_defect(&mut self, ctx: &FnCtx, value: &Operand) {
        self.load_operand(ctx, value, X9);
        self.buf.bl(self.defect_float_range_val_helper);
    }
}

impl<'a> HostAsm<'a> for AArch64Emitter<'a> {
    fn host_labels(&self) -> HostLabels<Label> {
        HostLabels {
            const_enter: self.const_enter_helper,
            const_leave: self.const_leave_helper,
            const_cleanup: self.const_cleanup_helper,
            neg_shift: self.defect_neg_shift_val_helper,
            float_range: self.defect_float_range_val_helper,
            write_stdout: self.write_stdout_checked_helper,
            write_stderr: self.write_stderr_checked_helper,
            float_to_str: self.float_to_str_helper,
        }
    }
    fn host_use(&self) -> HostUse {
        let n = &self.host_needs;
        HostUse {
            args: n.uses_args,
            stdout: n.uses_stdout,
            stderr: n.uses_stderr,
            shift_defect: n.uses_shift_defect,
            float_defect: n.uses_float_int_defect,
            consts: n.const_count,
        }
    }
    fn static_string(&mut self, aux: u32, s: &str) -> Label {
        self.buf.add_static_obj_with_aux(aux, string_payload(s))
    }
    fn br_ltu(&mut self, a: R, b: R, l: Label) {
        self.buf.cmp_reg(true, x(a), x(b));
        self.buf.b_cond(Cond::Cc, l);
    }
    fn store_args(&mut self) {
        // `emit_entry` captured `argc` (a C `int`) in `x19` and `argv` in `x20`.
        self.sext32(S0, S0);
        self.st(St, ARGC, S0);
        self.st(St, ARGV, S1);
    }
    fn ignore_sigpipe(&mut self) {
        if self.platform == Platform::MacOsArm64 {
            // `F_SETNOSIGPIPE`, which applies to the open file and not to the whole process.
            for fd in [1, 2] {
                self.imm(A0, fd);
                self.imm(A1, 73);
                self.imm(A2, 1);
                self.host_svc(92, 0);
            }
            return;
        }
        // `rt_sigaction(SIGPIPE, {SIG_IGN}, NULL, 8)`.
        self.sp_sub(32);
        self.sti(Sp, 0, 1);
        for off in [8, 16, 24] {
            self.sti(Sp, off, 0);
        }
        self.imm(A0, SIGPIPE);
        self.mov(A1, Sp);
        self.imm(A2, 0);
        self.imm(A3, 8);
        self.host_svc(0, 134);
        self.sp_add(32);
    }
    fn write_some(&mut self, fd: u32, exits: &WriteExits<Label>) {
        let written = self.buf.new_label();
        self.imm(A0, u64::from(fd));
        self.host_svc(4, 64);
        let would_block = if self.platform == Platform::MacOsArm64 {
            // The carry flag tells an error number from a result.
            self.buf.b_cond(Cond::Cc, written);
            35
        } else {
            self.buf.cmp_imm(true, 0, 0);
            self.buf.b_cond(Cond::Ge, written);
            self.buf.neg_reg(true, 0, 0);
            11
        };
        self.br_eq_imm(Ret, EINTR, exits.again);
        self.br_eq_imm(Ret, would_block, exits.blocked);
        self.br_eq_imm(Ret, EPIPE, exits.gone);
        self.buf.b(exits.failed);
        self.buf.bind(written);
    }
    fn wait_writable(&mut self, fd: u32) {
        self.imm(T0, u64::from(fd) | POLLOUT_WORD);
        self.st(Sp, 0, T0);
        self.mov(A0, Sp);
        self.imm(A1, 1);
        if self.platform == Platform::MacOsArm64 {
            // `poll(fds, 1, -1)`.
            self.imm(A2, u64::MAX);
        } else {
            // `ppoll(fds, 1, NULL, NULL, 0)`.
            self.imm(A2, 0);
            self.imm(A3, 0);
            self.imm(A4, 0);
        }
        self.host_svc(230, 73);
    }
    fn call_keeping_registers(&mut self, body: Label) {
        self.buf.stp_pre(29, 30, SP, -16);
        self.buf.mov_sp_to_reg(29);
        for (a, b) in SCRATCH_GPRS {
            self.buf.stp_pre(a, b, SP, -16);
        }
        for (a, b) in SCRATCH_FPRS {
            self.buf.stp_d_pre(a, b, SP, -16);
        }
        self.buf.mov_reg(0, X9);
        self.buf.bl(body);
        for (a, b) in SCRATCH_FPRS.into_iter().rev() {
            self.buf.ldp_d_post(a, b, SP, 16);
        }
        for (a, b) in SCRATCH_GPRS.into_iter().rev() {
            self.buf.ldp_post(a, b, SP, 16);
        }
        self.buf.ldp_post(29, 30, SP, 16);
        self.buf.ret();
    }
}
