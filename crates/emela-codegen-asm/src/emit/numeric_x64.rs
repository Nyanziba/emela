//! x86-64-v1 numeric builtins. The parser and checked arithmetic share their control flow
//! with AArch64, with each operation lowered directly into the existing instruction buffer.

use emela_core::Builtin;
use emela_lir::{Function, Operand, VarId};

use super::numeric_a64::{FLOAT_FRAME, NumericAsm, Test, unsigned_limit};
use super::x86_64::{FnCtx, X86Emitter};
use crate::isa::x86_64::Reg::{R8, R9, R10, R11, R12, R13, Rax, Rbx, Rcx, Rdi, Rdx, Rsi, Rsp};
use crate::isa::x86_64::{Cond, Label, Reg, X86_64Buf};

impl X86Emitter<'_> {
    pub(super) fn emit_numeric_runtime_helpers(&mut self, option_none: Label) {
        if !self.numeric_needs.any() {
            return;
        }
        let some = self.buf.new_label();
        let none = self.buf.new_label();
        if self.numeric_needs.int_parse {
            self.buf.bind(self.int_parse_helper);
            self.buf.integer(true, none);
            self.buf.jmp(some);
        }
        if self.numeric_needs.uint_parse {
            self.buf.bind(self.uint_parse_helper);
            self.buf.integer(false, none);
            self.buf.jmp(some);
        }
        if self.numeric_needs.float_parse {
            self.buf.bind(self.float_parse_helper);
            self.buf.push(Rbx);
            self.buf.push(R12);
            self.buf.push(R13);
            self.buf.sub_rsp_imm32(FLOAT_FRAME);
            self.buf.mov_rr(R8, Rsp);
            let invalid = self.buf.new_label();
            self.buf.float(invalid);
            self.leave_float_parser();
            self.buf.jmp(some);
            self.buf.bind(invalid);
            self.leave_float_parser();
        }
        self.buf.bind(none);
        self.buf.lea_rip_label(Rax, option_none);
        self.buf.ret();
        self.buf.bind(some);
        self.buf.push(Rdi);
        self.numeric_some();
        self.buf.pop(Rcx);
        self.buf.ret();
    }

    fn leave_float_parser(&mut self) {
        self.buf.add_rsp_imm32(FLOAT_FRAME);
        self.buf.pop(R13);
        self.buf.pop(R12);
        self.buf.pop(Rbx);
    }

    /// The caller saves the payload at [rsp] and aligns the stack before allocation.
    fn numeric_some(&mut self) {
        self.buf.mov_imm32(Rdi, 16);
        self.buf.mov_imm32(Rsi, 0);
        self.buf.call(self.alloc_rc_helper);
        self.buf.mov_imm32(Rcx, 0);
        self.buf.mov_mr_disp32(Rax, 0, Rcx);
        self.buf.mov_rm_disp32(Rcx, Rsp, 0);
        self.buf.mov_mr_disp32(Rax, 8, Rcx);
    }

    pub(super) fn emit_numeric_builtin(
        &mut self,
        _f: &Function,
        ctx: &FnCtx,
        dst: Option<VarId>,
        op: Builtin,
        args: &[Operand],
    ) {
        let Some(d) = dst else { return };
        self.load_operand(ctx, &args[0], Rdi);
        if op == Builtin::FloatParse {
            self.buf.call(self.float_parse_helper);
        } else if op == Builtin::IntParse {
            self.buf.call(self.int_parse_helper);
        } else if let Some(max) = unsigned_limit(op) {
            self.buf.mov_imm64(Rsi, max);
            self.buf.call(self.uint_parse_helper);
        } else {
            if let Some(rhs) = args.get(1) {
                self.load_operand(ctx, rhs, Rsi);
            }
            let none = self.buf.new_label();
            let done = self.buf.new_label();
            self.buf.checked(op, none);
            self.buf.sub_rsp_imm32(16);
            self.buf.mov_mr_disp32(Rsp, 0, Rdi);
            self.numeric_some();
            self.buf.add_rsp_imm32(16);
            self.buf.jmp(done);
            self.buf.bind(none);
            let label = self.intern_static_ctor(1);
            self.buf.lea_rip_label(Rax, label);
            self.buf.bind(done);
        }
        self.store_var(ctx, d, Rax);
    }
}

impl From<Test> for Cond {
    fn from(value: Test) -> Self {
        match value {
            Test::Equal => Self::E,
            Test::NotEqual => Self::Ne,
            Test::Below => Self::B,
            Test::Above => Self::A,
            Test::Less => Self::L,
        }
    }
}

impl NumericAsm for X86_64Buf {
    type R = Reg;
    type L = Label;
    const REGS: [Reg; 12] = [Rdi, Rsi, Rdx, Rcx, R8, R9, R10, R11, Rax, Rbx, R12, R13];
    fn label(&mut self) -> Label {
        self.new_label()
    }
    fn mark(&mut self, l: Label) {
        self.bind(l);
    }
    fn jump(&mut self, l: Label) {
        self.jmp(l);
    }
    fn branch(&mut self, a: Reg, b: Reg, t: Test, l: Label) {
        self.cmp_rr(a, b);
        self.jcc(t.into(), l);
    }
    fn branch_i(&mut self, a: Reg, b: u32, t: Test, l: Label) {
        self.cmp_r_imm32(true, a, b as i32);
        self.jcc(t.into(), l);
    }
    fn imm(&mut self, r: Reg, v: u64) {
        if let Ok(v) = u32::try_from(v) {
            self.mov_imm32(r, v);
        } else {
            self.mov_imm64(r, v);
        }
    }
    fn copy(&mut self, d: Reg, s: Reg) {
        self.mov_rr(d, s);
    }
    fn extend(&mut self, r: Reg) {
        self.movsxd(r, r);
    }
    fn low(&mut self, r: Reg) {
        self.mov_rr32(r, r);
    }
    fn add(&mut self, d: Reg, r: Reg) {
        self.add_rr(d, r);
    }
    fn sub(&mut self, d: Reg, r: Reg) {
        self.sub_rr(d, r);
    }
    fn negate(&mut self, r: Reg) {
        self.neg_r(true, r);
    }
    fn delta(&mut self, r: Reg, k: i32) {
        self.add_r_imm32(r, k);
    }
    fn shl(&mut self, r: Reg, n: u8) {
        self.shl_imm(true, r, n);
    }
    fn shr(&mut self, r: Reg, n: u8) {
        self.shr_imm(true, r, n);
    }
    fn and(&mut self, d: Reg, r: Reg) {
        self.and_rr(true, d, r);
    }
    fn xor(&mut self, d: Reg, r: Reg) {
        self.xor_rr(true, d, r);
    }
    fn or(&mut self, d: Reg, r: Reg) {
        self.or_rr(true, d, r);
    }
    fn length(&mut self, d: Reg, p: Reg) {
        self.mov_rm_disp32(d, p, 0);
    }
    fn byte(&mut self, d: Reg, p: Reg, i: Reg) {
        self.movzx_rm8_indexed(d, p, i);
    }
    fn load(&mut self, d: Reg, p: Reg, i: Reg) {
        self.mov_rm_indexed8(d, p, i);
    }
    fn store(&mut self, p: Reg, i: Reg, r: Reg) {
        self.mov_mr_indexed8(p, i, r);
    }
}
