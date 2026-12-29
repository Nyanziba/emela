//! x86_64 Std.Bytes and mutable cells. Cells take ownership of stored values.

use emela_core::Builtin;
use emela_lir::{Function, Operand, Repr, VarId};

use super::operand_repr;
use super::x86_64::{FnCtx, X86Emitter};
use crate::isa::x86_64::Reg::{R8, R12, R13, Rax, Rbx, Rcx, Rdi, Rdx, Rsi};
use crate::isa::x86_64::{Cond, Label};

impl X86Emitter<'_> {
    pub(super) fn emit_bytes_runtime_helpers(&mut self) {
        if self.bytes_needs.from_list {
            self.emit_bytes_from_list();
        }
        if self.bytes_needs.to_list {
            self.emit_bytes_to_list();
        }
        if self.bytes_needs.get {
            self.emit_bytes_get();
        }
        if self.bytes_needs.slice {
            self.emit_bytes_slice();
        }
        if self.bytes_needs.concat {
            self.emit_bytes_concat();
        }
    }

    pub(super) fn emit_bytes_builtin(
        &mut self,
        _f: &Function,
        ctx: &FnCtx,
        dst: Option<VarId>,
        op: Builtin,
        args: &[Operand],
    ) {
        let Some(d) = dst else { return };
        if op == Builtin::BytesSize {
            self.load_operand(ctx, &args[0], Rax);
            self.buf.mov_rm_disp32(Rax, Rax, 0);
        } else if matches!(op, Builtin::BytesEncodeUtf8 | Builtin::BytesDecodeValidUtf8) {
            self.load_operand(ctx, &args[0], Rax);
            self.emit_inline_dup(Rax);
        } else {
            self.load_operand(ctx, &args[0], Rdi);
            if op == Builtin::BytesFromList {
                self.buf.call(self.bytes_from_list_helper);
            } else if op == Builtin::BytesToList {
                self.buf.call(self.bytes_to_list_helper);
            } else if op == Builtin::BytesGetOr {
                let done = self.buf.new_label();
                self.load_operand(ctx, &args[1], Rsi);
                self.load_operand(ctx, &args[2], Rax);
                self.buf.movsxd(Rsi, Rsi);
                self.buf.mov_rm_disp32(Rcx, Rdi, 0);
                self.buf.cmp_rr(Rsi, Rcx);
                self.buf.jcc(Cond::Ae, done);
                self.buf.add_r_imm32_sized(true, Rdi, 8);
                self.buf.movzx_rm8_indexed(Rax, Rdi, Rsi);
                self.buf.bind(done);
            } else if op == Builtin::BytesGet {
                self.load_operand(ctx, &args[1], Rsi);
                self.buf.call(self.bytes_get_helper);
            } else if op == Builtin::BytesSlice {
                self.load_operand(ctx, &args[1], Rsi);
                self.load_operand(ctx, &args[2], Rdx);
                self.buf.call(self.bytes_slice_helper);
            } else {
                debug_assert_eq!(op, Builtin::BytesConcat);
                self.buf.call(self.bytes_concat_helper);
            }
        }
        self.store_var(ctx, d, Rax);
    }

    pub(super) fn emit_cell_builtin(
        &mut self,
        f: &Function,
        ctx: &FnCtx,
        dst: Option<VarId>,
        op: Builtin,
        args: &[Operand],
    ) {
        if op == Builtin::CellSet {
            let Some(val) = args.get(1) else { return };
            self.load_operand(ctx, &args[0], Rax);
            self.load_operand(ctx, val, Rsi);
            if operand_repr(f, val) == Repr::Ref {
                // CellSet consumes the new reference, including self-assignment.
                self.buf.mov_rm_disp32(Rdi, Rax, 0);
                self.buf.mov_mr_disp32(Rax, 0, Rsi);
                self.emit_inline_drop(Rdi);
            } else {
                self.buf.mov_mr_disp32(Rax, 0, Rsi);
            }
            return;
        }
        let Some(d) = dst else { return };
        if op == Builtin::CellNew {
            let is_ref = args
                .first()
                .is_some_and(|v| operand_repr(f, v) == Repr::Ref);
            self.buf.mov_imm32(Rdi, 16);
            self.buf.mov_imm32(Rsi, u32::from(is_ref));
            self.buf.call(self.alloc_rc_helper);
            if let Some(val) = args.first() {
                self.load_operand(ctx, val, Rsi);
            } else {
                self.buf.mov_imm32(Rsi, 0);
            }
            self.buf.mov_mr_disp32(Rax, 0, Rsi);
        } else {
            debug_assert_eq!(op, Builtin::CellGet);
            self.load_operand(ctx, &args[0], Rax);
            self.buf.mov_rm_disp32(Rax, Rax, 0);
            if f.vars[d].repr == Repr::Ref {
                self.emit_inline_dup(Rax);
            }
        }
        self.store_var(ctx, d, Rax);
    }

    fn bytes_prologue(&mut self, label: Label) {
        self.buf.bind(label);
        self.buf.push(Rbx);
        self.buf.push(R12);
        self.buf.push(R13); // Three pushes align rsp to 16 before allocator calls.
    }

    fn bytes_epilogue(&mut self) {
        self.buf.pop(R13);
        self.buf.pop(R12);
        self.buf.pop(Rbx);
        self.buf.ret();
    }

    /// Allocate a leaf of length r12, leaving rax = object and rdi = write cursor.
    fn bytes_alloc(&mut self) {
        self.buf.lea_rm_disp32(Rdi, R12, 16);
        self.buf.call(self.alloc_helper);
        self.buf.mov_mr_disp32(Rax, 0, R12);
        self.buf.lea_rm_disp32(Rdi, Rax, 8);
    }

    /// Transfer rbx into Some's payload. Only Some(Bytes) owns a reference.
    fn bytes_some(&mut self, is_ref: bool) {
        self.buf.mov_imm32(Rdi, 16);
        self.buf.mov_imm32(Rsi, if is_ref { 0b10 } else { 0 });
        self.buf.call(self.alloc_rc_helper);
        self.buf.mov_imm32(Rcx, 0);
        self.buf.mov_mr_disp32(Rax, 0, Rcx);
        self.buf.mov_mr_disp32(Rax, 8, Rbx);
    }

    fn emit_bytes_from_list(&mut self) {
        let none = self.intern_static_ctor(1);
        let invalid = self.buf.new_label();
        let count = self.buf.new_label();
        let alloc = self.buf.new_label();
        let copy = self.buf.new_label();
        let wrap = self.buf.new_label();
        let done = self.buf.new_label();
        self.bytes_prologue(self.bytes_from_list_helper);
        self.buf.mov_rr(Rbx, Rdi);
        self.buf.mov_imm32(R12, 0);
        self.buf.bind(count);
        self.buf.test_rr(true, Rdi, Rdi);
        self.buf.jcc(Cond::E, alloc);
        self.buf.mov_rm32_disp32(Rcx, Rdi, 0);
        self.buf.cmp_r_imm32(false, Rcx, 255);
        self.buf.jcc(Cond::A, invalid);
        self.buf.add_r_imm32_sized(true, R12, 1);
        self.buf.mov_rm_disp32(Rdi, Rdi, 8);
        self.buf.jmp(count);

        self.buf.bind(alloc);
        self.bytes_alloc();
        self.buf.bind(copy);
        self.buf.test_rr(true, Rbx, Rbx);
        self.buf.jcc(Cond::E, wrap);
        self.buf.mov_rm32_disp32(Rcx, Rbx, 0);
        self.buf.mov_mr8_disp0(Rdi, Rcx);
        self.buf.add_r_imm32_sized(true, Rdi, 1);
        self.buf.mov_rm_disp32(Rbx, Rbx, 8);
        self.buf.jmp(copy);
        self.buf.bind(wrap);
        self.buf.mov_mr8_disp0(Rdi, Rbx); // End of list: rbx is zero.
        self.buf.mov_rr(Rbx, Rax);
        self.bytes_some(true);
        self.buf.jmp(done);
        self.buf.bind(invalid);
        self.buf.lea_rip_label(Rax, none);
        self.buf.bind(done);
        self.bytes_epilogue();
    }

    fn emit_bytes_to_list(&mut self) {
        let next = self.buf.new_label();
        let done = self.buf.new_label();
        self.bytes_prologue(self.bytes_to_list_helper);
        self.buf.lea_rm_disp32(Rbx, Rdi, 8);
        self.buf.mov_rm_disp32(R12, Rdi, 0);
        self.buf.mov_imm32(R13, 0); // owned tail
        self.buf.bind(next);
        self.buf.test_rr(true, R12, R12);
        self.buf.jcc(Cond::E, done);
        self.buf.sub_r_imm32_sized(true, R12, 1);
        self.buf.mov_imm32(Rdi, 16);
        self.buf.mov_imm32(Rsi, 0b10);
        self.buf.call(self.alloc_rc_helper);
        self.buf.movzx_rm8_indexed(Rcx, Rbx, R12);
        self.buf.mov_mr_disp32(Rax, 0, Rcx);
        self.buf.mov_mr_disp32(Rax, 8, R13);
        self.buf.mov_rr(R13, Rax);
        self.buf.jmp(next);
        self.buf.bind(done);
        self.buf.mov_rr(Rax, R13);
        self.bytes_epilogue();
    }

    fn emit_bytes_get(&mut self) {
        let none = self.intern_static_ctor(1);
        let invalid = self.buf.new_label();
        let done = self.buf.new_label();
        self.bytes_prologue(self.bytes_get_helper);
        self.buf.movsxd(Rsi, Rsi);
        self.buf.mov_rm_disp32(Rcx, Rdi, 0);
        self.buf.cmp_rr(Rsi, Rcx);
        self.buf.jcc(Cond::Ae, invalid);
        self.buf.add_r_imm32_sized(true, Rdi, 8);
        self.buf.movzx_rm8_indexed(Rbx, Rdi, Rsi);
        self.bytes_some(false);
        self.buf.jmp(done);
        self.buf.bind(invalid);
        self.buf.lea_rip_label(Rax, none);
        self.buf.bind(done);
        self.bytes_epilogue();
    }

    /// Copy rcx bytes from rsi into the advancing rdi cursor, including embedded NULs.
    fn bytes_copy(&mut self) {
        let next = self.buf.new_label();
        let done = self.buf.new_label();
        self.buf.mov_imm32(R8, 0);
        self.buf.bind(next);
        self.buf.cmp_rr(R8, Rcx);
        self.buf.jcc(Cond::Ae, done);
        self.buf.movzx_rm8_indexed(Rdx, Rsi, R8);
        self.buf.mov_mr8_indexed(Rdi, R8, Rdx);
        self.buf.add_r_imm32_sized(true, R8, 1);
        self.buf.jmp(next);
        self.buf.bind(done);
        self.buf.add_rr(Rdi, Rcx);
    }

    fn emit_bytes_slice(&mut self) {
        let copy = self.buf.new_label();
        let done = self.buf.new_label();
        self.bytes_prologue(self.bytes_slice_helper);
        self.buf.mov_rm_disp32(Rcx, Rdi, 0);
        self.buf.mov_imm32(R8, 0);
        for reg in [Rsi, Rdx] {
            self.buf.movsxd(reg, reg);
            self.buf.test_rr(true, reg, reg);
            self.buf.cmov_rr(true, Cond::L, reg, R8);
            self.buf.cmp_rr(reg, Rcx);
            self.buf.cmov_rr(true, Cond::A, reg, Rcx);
        }
        self.buf.test_rr(true, Rsi, Rsi);
        self.buf.jcc(Cond::Ne, copy);
        self.buf.cmp_rr(Rdx, Rcx);
        self.buf.jcc(Cond::Ne, copy);
        self.buf.mov_rr(Rax, Rdi);
        self.emit_inline_dup(Rax);
        self.buf.jmp(done);

        self.buf.bind(copy);
        self.buf.lea_rm_disp32(Rbx, Rdi, 8);
        self.buf.add_rr(Rbx, Rsi);
        self.buf.mov_rr(R12, Rdx);
        self.buf.sub_rr(R12, Rsi);
        self.buf.cmov_rr(true, Cond::B, R12, R8);
        self.bytes_alloc();
        self.buf.mov_rr(Rsi, Rbx);
        self.buf.mov_rr(Rcx, R12);
        self.bytes_copy();
        self.buf.mov_imm32(Rdx, 0);
        self.buf.mov_mr8_disp0(Rdi, Rdx);
        self.buf.bind(done);
        self.bytes_epilogue();
    }

    fn emit_bytes_concat(&mut self) {
        let count = self.buf.new_label();
        let alloc = self.buf.new_label();
        let part = self.buf.new_label();
        let done = self.buf.new_label();
        self.bytes_prologue(self.bytes_concat_helper);
        self.buf.mov_rr(Rbx, Rdi);
        self.buf.mov_imm32(R12, 0);
        self.buf.bind(count);
        self.buf.test_rr(true, Rdi, Rdi);
        self.buf.jcc(Cond::E, alloc);
        self.buf.mov_rm_disp32(Rcx, Rdi, 0);
        self.buf.mov_rm_disp32(Rcx, Rcx, 0);
        self.buf.add_rr(R12, Rcx);
        self.buf.mov_rm_disp32(Rdi, Rdi, 8);
        self.buf.jmp(count);

        self.buf.bind(alloc);
        self.bytes_alloc();
        self.buf.bind(part);
        self.buf.test_rr(true, Rbx, Rbx);
        self.buf.jcc(Cond::E, done);
        self.buf.mov_rm_disp32(Rsi, Rbx, 0);
        self.buf.mov_rm_disp32(Rcx, Rsi, 0);
        self.buf.add_r_imm32_sized(true, Rsi, 8);
        self.bytes_copy();
        self.buf.mov_rm_disp32(Rbx, Rbx, 8);
        self.buf.jmp(part);
        self.buf.bind(done);
        self.buf.mov_mr8_disp0(Rdi, Rbx); // End of list: rbx is zero.
        self.bytes_epilogue();
    }
}
