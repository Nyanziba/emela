//! The x86_64 instantiation of the host boundary, the memoization of module `const`s and the
//! defects whose message holds a value. The shared part is in `host_a64.rs`.
//!
//! Windows starts a program without `argc` and `argv`: the entry splits the command line itself
//! ([`split_command_line`]).

use emela_lir::{FnId, Function, Operand};

use super::RT_STATE_EXIT_CODE_OFF;
use super::effects_a64::{M7Asm, R};
use super::host_a64::{
    EINTR, EPIPE, HostAsm, HostLabels, HostUse, POLLOUT_WORD, SIGPIPE, WriteExits,
    call_const_cleanup, const_wrapper, entry_init, external_fn, host_helpers, string_payload,
};
use super::x86_64::{
    FnCtx, IAT_GET_COMMAND_LINE_W, IAT_GET_LAST_ERROR, IAT_GET_STD_HANDLE, IAT_WRITE_FILE,
    X86Emitter,
};
use super::{RT_STATE_ARGC_OFF, RT_STATE_ARGV_OFF};
use crate::isa::x86_64::{Cond, Label, Reg, X86_64Buf};
use crate::platform::Platform;

/// The caller-saved registers besides `rax`, which holds the value of a value defect.
const SCRATCH_GPRS: [Reg; 8] = [
    Reg::Rcx,
    Reg::Rdx,
    Reg::Rsi,
    Reg::Rdi,
    Reg::R8,
    Reg::R9,
    Reg::R10,
    Reg::R11,
];
const SCRATCH_FPRS: u8 = 16;

// The errors of `WriteFile` for a pipe whose reader is gone.
const ERROR_BROKEN_PIPE: u64 = 109;
const ERROR_NO_DATA: u64 = 232;

impl<'a> X86Emitter<'a> {
    fn host_syscall(&mut self, number: u32) {
        self.buf.mov_imm32(Reg::Rax, number);
        self.buf.syscall();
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
            self.buf.test_rr(true, Reg::R15, Reg::R15);
            self.buf.jcc(Cond::Ne, has_state);
            self.buf.jmp(self.exit_helper);
            self.buf.bind(has_state);
            self.buf
                .mov_mr_disp32(Reg::R15, RT_STATE_EXIT_CODE_OFF as i32, Reg::Rdi);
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

    /// Raises the defect of a negative shift amount. Clobbers only `rax`.
    pub(super) fn emit_neg_shift_defect(&mut self, ctx: &FnCtx, amount: &Operand) {
        self.load_operand(ctx, amount, Reg::Rax);
        self.buf.call(self.defect_neg_shift_val_helper);
    }

    /// Raises the defect of a Float outside the range of Int. Clobbers only `rax`.
    pub(super) fn emit_float_range_defect(&mut self, ctx: &FnCtx, value: &Operand) {
        self.load_operand(ctx, value, Reg::Rax);
        self.buf.call(self.defect_float_range_val_helper);
    }

    /// Leaves `argc` in `rbx` and `argv` in `r12`, made from the command line of the process.
    fn windows_args(&mut self) {
        self.buf.sub_rsp_imm32(32);
        self.emit_win_iat_call(IAT_GET_COMMAND_LINE_W);
        self.buf.add_rsp_imm32(32);
        // Windows functions keep rbx and r12.
        self.buf.mov_rr(Reg::R12, Reg::Rax);
        self.buf.mov_rr(Reg::Rsi, Reg::Rax);
        let measure = self.buf.new_label();
        self.buf.bind(measure);
        load_unit(&mut self.buf, Reg::Rax);
        self.buf.add_r_imm32(Reg::Rsi, 2);
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::Ne, measure);
        // rbx = 2 * (n + 1) for n units. There are at most n / 2 + 2 arguments, and a unit becomes
        // at most three bytes, so 8 * (n + 2) bytes of pointers and 8 * (n + 1) of text suffice.
        self.buf.mov_rr(Reg::Rbx, Reg::Rsi);
        self.buf.sub_rr(Reg::Rbx, Reg::R12);
        self.buf.mov_rr(Reg::Rdx, Reg::Rbx);
        self.buf.shl_imm(true, Reg::Rdx, 3);
        self.buf.add_r_imm32(Reg::Rdx, 64);
        self.emit_os_mmap_reg(Reg::Rdx);
        self.buf.mov_rr(Reg::Rsi, Reg::R12);
        self.buf.mov_rr(Reg::R12, Reg::Rax);
        self.buf.shl_imm(true, Reg::Rbx, 2);
        self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rax, 8);
        self.buf.add_rr(Reg::Rdi, Reg::Rbx);
        split_command_line(&mut self.buf);
    }
}

impl<'a> HostAsm<'a> for X86Emitter<'a> {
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
        self.buf.cmp_rr(x(a), x(b));
        self.buf.jcc(Cond::B, l);
    }
    fn store_args(&mut self) {
        if self.platform == Platform::WindowsX86_64 {
            self.windows_args();
        }
        // On Linux `emit_entry` captured both from the initial stack.
        self.st(R::St, RT_STATE_ARGC_OFF as i32, R::S0);
        self.st(R::St, RT_STATE_ARGV_OFF as i32, R::S1);
    }
    fn ignore_sigpipe(&mut self) {
        if self.platform == Platform::WindowsX86_64 {
            return;
        }
        // `rt_sigaction(SIGPIPE, {SIG_IGN}, NULL, 8)`.
        self.sp_sub(32);
        self.sti(R::Sp, 0, 1);
        for off in [8, 16, 24] {
            self.sti(R::Sp, off, 0);
        }
        self.imm(R::A0, SIGPIPE);
        self.mov(R::A1, R::Sp);
        self.imm(R::A2, 0);
        self.buf.mov_imm32(Reg::R10, 8);
        self.host_syscall(13);
        self.sp_add(32);
    }
    fn write_some(&mut self, fd: u32, exits: &WriteExits<Label>) {
        let written = self.buf.new_label();
        if self.platform == Platform::WindowsX86_64 {
            // [rsp, rsp + 32) = shadow space, [rsp + 32] = lpOverlapped, [rsp + 40] = the length,
            // then the number of bytes written (a DWORD; the length is below 2^32).
            self.buf.sub_rsp_imm32(48);
            self.buf.mov_mr_disp32(Reg::Rsp, 40, Reg::Rdx);
            // STD_OUTPUT_HANDLE = -11, STD_ERROR_HANDLE = -12.
            self.buf
                .mov_imm32(Reg::Rcx, 10u32.wrapping_add(fd).wrapping_neg());
            self.emit_win_iat_call(IAT_GET_STD_HANDLE);
            self.buf.mov_rr(Reg::Rcx, Reg::Rax);
            self.buf.mov_rr(Reg::Rdx, Reg::Rsi);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rsp, 40);
            self.buf.lea_rm_disp32(Reg::R9, Reg::Rsp, 40);
            self.sti(R::Sp, 32, 0);
            self.emit_win_iat_call(IAT_WRITE_FILE);
            let failed = self.buf.new_label();
            self.buf.test_rr(false, Reg::Rax, Reg::Rax);
            self.buf.jcc(Cond::E, failed);
            self.buf.mov_rm32_disp32(Reg::Rax, Reg::Rsp, 40);
            self.buf.add_rsp_imm32(48);
            self.buf.jmp(written);
            self.buf.bind(failed);
            self.emit_win_iat_call(IAT_GET_LAST_ERROR);
            self.buf.add_rsp_imm32(48);
            self.buf.mov_rr32(Reg::Rax, Reg::Rax);
            self.br_eq_imm(R::Ret, ERROR_BROKEN_PIPE, exits.gone);
            self.br_eq_imm(R::Ret, ERROR_NO_DATA, exits.gone);
        } else {
            self.imm(R::A0, u64::from(fd));
            self.host_syscall(1);
            self.buf.test_rr(true, Reg::Rax, Reg::Rax);
            self.buf.jcc(Cond::Ge, written);
            self.buf.neg_r(true, Reg::Rax);
            self.br_eq_imm(R::Ret, EINTR, exits.again);
            self.br_eq_imm(R::Ret, 11, exits.blocked);
            self.br_eq_imm(R::Ret, EPIPE, exits.gone);
        }
        self.buf.jmp(exits.failed);
        self.buf.bind(written);
    }
    fn wait_writable(&mut self, fd: u32) {
        if self.platform == Platform::WindowsX86_64 {
            // `WriteFile` waits itself.
            return;
        }
        // `poll(fds, 1, -1)`.
        self.imm(R::T0, u64::from(fd) | POLLOUT_WORD);
        self.st(R::Sp, 0, R::T0);
        self.mov(R::A0, R::Sp);
        self.imm(R::A1, 1);
        self.imm(R::A2, u64::MAX);
        self.host_syscall(7);
    }
    fn call_keeping_registers(&mut self, body: Label) {
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        for r in SCRATCH_GPRS {
            self.buf.push(r);
        }
        // The call sites include leaf functions, which do not align `rsp`.
        self.buf.sub_rsp_imm32(u32::from(SCRATCH_FPRS) * 8);
        self.buf.and_r_imm8(true, Reg::Rsp, -16);
        for i in 0..SCRATCH_FPRS {
            self.buf.movsd_mr_disp32(Reg::Rsp, i32::from(i) * 8, i);
        }
        self.buf.mov_rr(Reg::Rdi, Reg::Rax);
        self.buf.call(body);
        for i in 0..SCRATCH_FPRS {
            self.buf.movsd_rm_disp32(i, Reg::Rsp, i32::from(i) * 8);
        }
        self.buf
            .lea_rm_disp32(Reg::Rsp, Reg::Rbp, -(SCRATCH_GPRS.len() as i32 * 8));
        for r in SCRATCH_GPRS.into_iter().rev() {
            self.buf.pop(r);
        }
        self.buf.pop(Reg::Rbp);
        self.buf.ret();
    }
}

// ---- The Windows command line ----

const QUOTE: i32 = '"' as i32;
const BACKSLASH: i32 = '\\' as i32;

/// Loads the UTF-16 unit at `rsi` into `d`. Clobbers `r11`.
fn load_unit(buf: &mut X86_64Buf, d: Reg) {
    buf.mov_imm32(Reg::R11, 0);
    buf.movzx_rm8_indexed(d, Reg::Rsi, Reg::R11);
    buf.mov_imm32(Reg::R11, 1);
    buf.movzx_rm8_indexed(Reg::R11, Reg::Rsi, Reg::R11);
    buf.shl_imm(true, Reg::R11, 8);
    buf.or_rr(true, d, Reg::R11);
}

fn br_unit(buf: &mut X86_64Buf, r: Reg, unit: i32, l: Label) {
    buf.cmp_r_imm32(true, r, unit);
    buf.jcc(Cond::E, l);
}

/// Appends the low byte of `r`.
fn put(buf: &mut X86_64Buf, r: Reg) {
    buf.mov_mr8_disp0(Reg::Rdi, r);
    buf.add_r_imm32(Reg::Rdi, 1);
}

fn put_ascii(buf: &mut X86_64Buf, byte: i32) {
    buf.mov_imm32(Reg::R10, byte as u32);
    put(buf, Reg::R10);
}

/// Appends the `r9` backslashes seen last.
fn put_backslashes(buf: &mut X86_64Buf) {
    let (next, done) = (buf.new_label(), buf.new_label());
    buf.bind(next);
    buf.test_rr(true, Reg::R9, Reg::R9);
    buf.jcc(Cond::E, done);
    put_ascii(buf, BACKSLASH);
    buf.sub_r_imm32(Reg::R9, 1);
    buf.jmp(next);
    buf.bind(done);
}

/// Starts a new argument at `rdi`.
fn start_arg(buf: &mut X86_64Buf) {
    buf.mov_mr_indexed8(Reg::R12, Reg::Rbx, Reg::Rdi);
    buf.add_r_imm32(Reg::Rbx, 1);
}

/// Splits the NUL-terminated UTF-16 command line at `rsi` into NUL-terminated UTF-8 arguments at
/// `rdi`, whose addresses go to `r12`. Leaves their number in `rbx`. Clobbers the caller-saved
/// registers, and calls nothing.
///
/// Spaces and tabs separate arguments outside quotes. `2n` backslashes before a quote stand for
/// `n`, and the quote opens or closes a quoted part; `2n + 1` stand for `n` and a literal quote;
/// other backslashes stand for themselves. Two quotes inside a quoted part are a literal quote.
/// The name of the program knows no escapes; nothing reads it, so it becomes `""`. A lone
/// surrogate becomes U+FFFD.
fn split_command_line(buf: &mut X86_64Buf) {
    // rax = the unit, r8 = inside quotes, r9 = backslashes seen last, rdx and r10 = temporaries.
    let end = buf.new_label();
    buf.mov_imm32(Reg::Rbx, 0);
    start_arg(buf);
    put_ascii(buf, 0);

    let (name, name_quote, gap, gap_skip) = (
        buf.new_label(),
        buf.new_label(),
        buf.new_label(),
        buf.new_label(),
    );
    buf.mov_imm32(Reg::R8, 0);
    buf.bind(name);
    load_unit(buf, Reg::Rax);
    br_unit(buf, Reg::Rax, 0, end);
    br_unit(buf, Reg::Rax, QUOTE, name_quote);
    buf.add_r_imm32(Reg::Rsi, 2);
    buf.test_rr(true, Reg::R8, Reg::R8);
    buf.jcc(Cond::Ne, name);
    br_unit(buf, Reg::Rax, ' ' as i32, gap);
    br_unit(buf, Reg::Rax, '\t' as i32, gap);
    buf.jmp(name);
    buf.bind(name_quote);
    buf.add_r_imm32(Reg::Rsi, 2);
    toggle_quotes(buf);
    buf.jmp(name);

    buf.bind(gap_skip);
    buf.add_r_imm32(Reg::Rsi, 2);
    buf.bind(gap);
    load_unit(buf, Reg::Rax);
    br_unit(buf, Reg::Rax, ' ' as i32, gap_skip);
    br_unit(buf, Reg::Rax, '\t' as i32, gap_skip);
    br_unit(buf, Reg::Rax, 0, end);
    start_arg(buf);
    buf.mov_imm32(Reg::R8, 0);

    let (part, slashes, not_slash, quote, plain) = (
        buf.new_label(),
        buf.new_label(),
        buf.new_label(),
        buf.new_label(),
        buf.new_label(),
    );
    buf.bind(part);
    buf.mov_imm32(Reg::R9, 0);
    buf.bind(slashes);
    load_unit(buf, Reg::Rax);
    buf.cmp_r_imm32(true, Reg::Rax, BACKSLASH);
    buf.jcc(Cond::Ne, not_slash);
    buf.add_r_imm32(Reg::R9, 1);
    buf.add_r_imm32(Reg::Rsi, 2);
    buf.jmp(slashes);
    buf.bind(not_slash);
    br_unit(buf, Reg::Rax, QUOTE, quote);

    put_backslashes(buf);
    let (arg_end, last_end) = (buf.new_label(), buf.new_label());
    br_unit(buf, Reg::Rax, 0, last_end);
    buf.test_rr(true, Reg::R8, Reg::R8);
    buf.jcc(Cond::Ne, plain);
    br_unit(buf, Reg::Rax, ' ' as i32, arg_end);
    br_unit(buf, Reg::Rax, '\t' as i32, arg_end);
    buf.bind(plain);
    buf.add_r_imm32(Reg::Rsi, 2);
    put_scalar(buf);
    buf.jmp(part);
    buf.bind(arg_end);
    put_ascii(buf, 0);
    buf.jmp(gap);
    buf.bind(last_end);
    put_ascii(buf, 0);
    buf.jmp(end);

    let (literal, toggle) = (buf.new_label(), buf.new_label());
    buf.bind(quote);
    buf.add_r_imm32(Reg::Rsi, 2);
    buf.mov_rr(Reg::Rdx, Reg::R9);
    buf.and_r_imm8(true, Reg::Rdx, 1);
    buf.shr_imm(true, Reg::R9, 1);
    put_backslashes(buf);
    buf.test_rr(true, Reg::Rdx, Reg::Rdx);
    buf.jcc(Cond::Ne, literal);
    buf.test_rr(true, Reg::R8, Reg::R8);
    buf.jcc(Cond::E, toggle);
    load_unit(buf, Reg::Rax);
    buf.cmp_r_imm32(true, Reg::Rax, QUOTE);
    buf.jcc(Cond::Ne, toggle);
    buf.add_r_imm32(Reg::Rsi, 2);
    buf.bind(literal);
    put_ascii(buf, QUOTE);
    buf.jmp(part);
    buf.bind(toggle);
    toggle_quotes(buf);
    buf.jmp(part);

    buf.bind(end);
}

fn toggle_quotes(buf: &mut X86_64Buf) {
    buf.mov_imm32(Reg::R11, 1);
    buf.xor_rr(true, Reg::R8, Reg::R11);
}

/// Appends the UTF-8 of the scalar value that starts with the unit in `rax`, which `rsi` is
/// already behind. Takes the low surrogate of a pair from there.
fn put_scalar(buf: &mut X86_64Buf) {
    let (lone, encode, one, two, three, four, done) = (
        buf.new_label(),
        buf.new_label(),
        buf.new_label(),
        buf.new_label(),
        buf.new_label(),
        buf.new_label(),
        buf.new_label(),
    );
    // The upper six bits are 0x36 in a high surrogate and 0x37 in a low one.
    buf.mov_rr(Reg::R10, Reg::Rax);
    buf.shr_imm(true, Reg::R10, 10);
    br_unit(buf, Reg::R10, 0x37, lone);
    buf.cmp_r_imm32(true, Reg::R10, 0x36);
    buf.jcc(Cond::Ne, encode);
    load_unit(buf, Reg::Rdx);
    buf.mov_rr(Reg::R10, Reg::Rdx);
    buf.shr_imm(true, Reg::R10, 10);
    buf.cmp_r_imm32(true, Reg::R10, 0x37);
    buf.jcc(Cond::Ne, lone);
    buf.add_r_imm32(Reg::Rsi, 2);
    buf.shl_imm(true, Reg::Rax, 10);
    buf.add_rr(Reg::Rax, Reg::Rdx);
    buf.sub_r_imm32(Reg::Rax, (0xD800 << 10) + 0xDC00 - 0x1_0000);
    buf.jmp(encode);
    buf.bind(lone);
    buf.mov_imm32(Reg::Rax, 0xFFFD);

    buf.bind(encode);
    for (limit, l) in [(0x80, one), (0x800, two), (0x1_0000, three)] {
        buf.cmp_r_imm32(true, Reg::Rax, limit);
        buf.jcc(Cond::B, l);
    }
    for (l, lead, tail) in [
        (four, 0xF0, 3u8),
        (three, 0xE0, 2),
        (two, 0xC0, 1),
        (one, 0, 0),
    ] {
        buf.bind(l);
        buf.mov_rr(Reg::R10, Reg::Rax);
        if tail > 0 {
            buf.shr_imm(true, Reg::R10, tail * 6);
            buf.add_r_imm32(Reg::R10, lead);
        }
        put(buf, Reg::R10);
        for i in (0..tail).rev() {
            buf.mov_rr(Reg::R10, Reg::Rax);
            if i > 0 {
                buf.shr_imm(true, Reg::R10, i * 6);
            }
            buf.and_r_imm8(true, Reg::R10, 0x3F);
            buf.add_r_imm32(Reg::R10, 0x80);
            put(buf, Reg::R10);
        }
        buf.jmp(done);
    }
    buf.bind(done);
}

/// The registers this file passes to the instruction encoder.
fn x(r: R) -> Reg {
    match r {
        R::A0 => Reg::Rdi,
        R::A1 => Reg::Rsi,
        R::A2 => Reg::Rdx,
        R::A3 => Reg::Rcx,
        R::A4 => Reg::R8,
        R::Ret => Reg::Rax,
        R::T0 => Reg::R9,
        R::T1 => Reg::R10,
        R::S0 => Reg::Rbx,
        R::S1 => Reg::R12,
        R::S2 => Reg::R13,
        R::St => Reg::R15,
        R::Sp => Reg::Rsp,
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::process::{Command, Stdio};

    use super::*;
    use crate::container::elf64;

    /// A Linux program that splits `line` and writes the arguments, each with its NUL.
    fn splitter(line: &str) -> Vec<u8> {
        let units: Vec<u8> = line
            .encode_utf16()
            // Stands for a lone high surrogate, which a `str` cannot hold.
            .map(|u| if u == 0xE000 { 0xD83D } else { u })
            .chain([0])
            .flat_map(u16::to_le_bytes)
            .collect();
        let mut buf = X86_64Buf::new();
        let source = buf.add_rodata(units);
        buf.sub_rsp_imm32(0x4000);
        buf.lea_rip_label(Reg::Rsi, source);
        buf.mov_rr(Reg::R12, Reg::Rsp);
        buf.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0x2000);
        split_command_line(&mut buf);
        // Goes through the pointers, so that each of them is checked.
        let (next, measure, done) = (buf.new_label(), buf.new_label(), buf.new_label());
        buf.mov_imm32(Reg::R13, 0);
        buf.bind(next);
        buf.cmp_rr(Reg::R13, Reg::Rbx);
        buf.jcc(Cond::E, done);
        buf.mov_rm_indexed8(Reg::Rsi, Reg::R12, Reg::R13);
        buf.mov_imm32(Reg::Rdx, 0);
        buf.bind(measure);
        buf.movzx_rm8_indexed(Reg::Rax, Reg::Rsi, Reg::Rdx);
        buf.add_r_imm32(Reg::Rdx, 1);
        buf.test_rr(true, Reg::Rax, Reg::Rax);
        buf.jcc(Cond::Ne, measure);
        buf.mov_imm32(Reg::Rdi, 1);
        buf.mov_imm32(Reg::Rax, 1);
        buf.syscall();
        buf.add_r_imm32(Reg::R13, 1);
        buf.jmp(next);
        buf.bind(done);
        buf.mov_rr(Reg::Rdi, Reg::Rbx);
        buf.mov_imm32(Reg::Rax, 231);
        buf.syscall();
        let code = buf.finish().expect("every label is bound");
        elf64::emit_static_executable(elf64::EM_X86_64, &code, 0)
    }

    /// The splitter uses no Windows function, so a Linux container can run it.
    #[test]
    #[ignore = "needs Docker with linux/amd64"]
    fn splits_a_windows_command_line() {
        let cases: &[(&str, &[&str])] = &[
            ("", &[]),
            ("main.exe", &[]),
            ("main.exe   ", &[]),
            ("main.exe a \t b", &["a", "b"]),
            (r#""C:\a b\main.exe" x"#, &["x"]),
            (r#""C:\a b\" x"#, &["x"]),
            (r#"m "a b" c"#, &["a b", "c"]),
            (r#"m a"b c"d"#, &["ab cd"]),
            (r#"m "" x"#, &["", "x"]),
            (r#"m """#, &[""]),
            (r#"m "a""b" c"#, &[r#"a"b"#, "c"]),
            (r#"m """" x"#, &[r#"""#, "x"]),
            (r#"m \"a\" b"#, &[r#""a""#, "b"]),
            (r#"m a\\\b "c\\d""#, &[r"a\\\b", r"c\\d"]),
            (r#"m a\\\"b c"#, &[r#"a\"b"#, "c"]),
            (r#"m a\\\\"b c" d"#, &[r"a\\b c", "d"]),
            (r#"m "a\\" b"#, &[r"a\", "b"]),
            (r#"m "open end"#, &["open end"]),
            (r"m end\\", &[r"end\\"]),
            (
                "m é 日本語 😀 \u{7FF}\u{800}\u{FFFF}",
                &["é", "日本語", "😀", "\u{7FF}\u{800}\u{FFFF}"],
            ),
            (
                "m a\u{E000} \u{E000}b \u{E000}",
                &["a\u{FFFD}", "\u{FFFD}b", "\u{FFFD}"],
            ),
        ];
        // The programs go through standard input as octal escapes, so nothing is mounted.
        let mut script = String::new();
        for (line, _) in cases {
            let program: String = splitter(line)
                .iter()
                .map(|b| format!("\\0{b:03o}"))
                .collect();
            script.push_str(&format!(
                "printf '%b' '{program}' >/p; chmod +x /p; /p | od -An -v -tx1 | tr -d ' \\n'; /p >/dev/null; echo \" $?\"\n"
            ));
        }
        let mut child = Command::new("docker")
            .args(["run", "--rm", "-i", "--platform", "linux/amd64"])
            .args(["alpine:latest", "sh"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("run docker");
        let mut stdin = child.stdin.take().expect("a pipe");
        stdin.write_all(script.as_bytes()).expect("send the script");
        drop(stdin);
        let output = child.wait_with_output().expect("wait for docker");
        assert!(output.status.success());
        let text = String::from_utf8(output.stdout).expect("UTF-8");
        let got: Vec<&str> = text.lines().collect();
        assert_eq!(got.len(), cases.len(), "{text}");
        for ((line, args), got) in cases.iter().zip(got) {
            // The name of the program becomes "".
            let mut bytes = vec![0];
            for arg in *args {
                bytes.extend_from_slice(arg.as_bytes());
                bytes.push(0);
            }
            let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(got, format!("{hex} {}", args.len() + 1), "{line:?}");
        }
    }
}
