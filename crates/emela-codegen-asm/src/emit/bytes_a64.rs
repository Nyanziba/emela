//! AArch64 Std.Bytes and mutable cells. Cells take ownership of stored values.

use emela_core::Builtin;
use emela_lir::{Function, Operand, Repr, VarId};

use super::{AArch64Emitter, FnCtx, operand_repr};
use crate::isa::aarch64::{Cond, Label};

impl AArch64Emitter<'_> {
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
        // Leaf functions may pin live variables in x0..=x8.
        if matches!(
            op,
            Builtin::BytesSize | Builtin::BytesEncodeUtf8 | Builtin::BytesDecodeValidUtf8
        ) {
            self.load_operand(ctx, &args[0], 9);
            if op == Builtin::BytesSize {
                self.buf.ldr_uoff64(9, 9, 0);
            } else {
                self.emit_inline_dup(9);
            }
            self.store_var(ctx, d, 9);
            return;
        }
        self.load_operand(ctx, &args[0], 0);
        if op == Builtin::BytesFromList {
            self.buf.bl(self.bytes_from_list_helper);
        } else if op == Builtin::BytesToList {
            self.buf.bl(self.bytes_to_list_helper);
        } else if op == Builtin::BytesGetOr {
            let done = self.buf.new_label();
            self.load_operand(ctx, &args[1], 1);
            self.load_operand(ctx, &args[2], 2);
            self.buf.sxtw(1, 1);
            self.buf.ldr_uoff64(9, 0, 0);
            self.buf.cmp_reg(true, 1, 9);
            self.buf.b_cond(Cond::Cs, done);
            self.buf.add_imm64(0, 0, 8);
            self.buf.ldrb_reg(2, 0, 1);
            self.buf.bind(done);
            self.buf.mov_reg(0, 2);
        } else if op == Builtin::BytesGet {
            self.load_operand(ctx, &args[1], 1);
            self.buf.bl(self.bytes_get_helper);
        } else if op == Builtin::BytesSlice {
            self.load_operand(ctx, &args[1], 1);
            self.load_operand(ctx, &args[2], 2);
            self.buf.bl(self.bytes_slice_helper);
        } else {
            debug_assert_eq!(op, Builtin::BytesConcat);
            self.buf.bl(self.bytes_concat_helper);
        }
        self.store_var(ctx, d, 0);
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
            self.load_operand(ctx, &args[0], 0);
            self.load_operand(ctx, val, 1);
            if operand_repr(f, val) == Repr::Ref {
                // CellSet consumes the new reference, including self-assignment.
                self.buf.ldr_uoff64(2, 0, 0);
                self.buf.str_uoff64(1, 0, 0);
                self.emit_inline_drop(2);
            } else {
                self.buf.str_uoff64(1, 0, 0);
            }
            return;
        }
        let Some(d) = dst else { return };
        if op == Builtin::CellNew {
            let is_ref = args
                .first()
                .is_some_and(|v| operand_repr(f, v) == Repr::Ref);
            self.buf.movz(0, 16, 0);
            self.buf.movz(1, u16::from(is_ref), 0);
            self.buf.bl(self.alloc_rc_helper);
            if let Some(val) = args.first() {
                self.load_operand(ctx, val, 1);
                self.buf.str_uoff64(1, 0, 0);
            } else {
                self.buf.str_uoff64(31, 0, 0);
            }
            self.store_var(ctx, d, 0);
        } else {
            debug_assert_eq!(op, Builtin::CellGet);
            self.load_operand(ctx, &args[0], 9);
            self.buf.ldr_uoff64(9, 9, 0);
            if f.vars[d].repr == Repr::Ref {
                self.emit_inline_dup(9);
            }
            self.store_var(ctx, d, 9);
        }
    }

    fn bytes_prologue(&mut self, label: Label) {
        self.buf.bind(label);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.mov_sp_to_reg(29);
        self.buf.stp_pre(19, 20, 31, -16);
    }

    fn bytes_epilogue(&mut self) {
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();
    }

    /// Allocate a leaf of length x20, leaving x0 = object and x10 = write cursor.
    fn bytes_alloc(&mut self) {
        self.buf.add_imm64(0, 20, 16);
        self.buf.bl(self.alloc_helper);
        self.buf.str_uoff64(20, 0, 0);
        self.buf.add_imm64(10, 0, 8);
    }

    /// Transfer x19 into Some's payload. Only Some(Bytes) owns a reference.
    fn bytes_some(&mut self, is_ref: bool) {
        self.buf.movz(0, 16, 0);
        self.buf.movz(1, if is_ref { 0b10 } else { 0 }, 0);
        self.buf.bl(self.alloc_rc_helper);
        self.buf.str_uoff64(31, 0, 0);
        self.buf.str_uoff64(19, 0, 8);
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
        self.buf.mov_reg(19, 0);
        self.buf.movz(20, 0, 0);
        self.buf.bind(count);
        self.buf.cbz(true, 0, alloc);
        self.buf.ldr_uoff64(9, 0, 0);
        self.buf.cmp_imm(false, 9, 255);
        self.buf.b_cond(Cond::Hi, invalid);
        self.buf.add_imm64(20, 20, 1);
        self.buf.ldr_uoff64(0, 0, 8);
        self.buf.b(count);

        self.buf.bind(alloc);
        self.bytes_alloc();
        self.buf.bind(copy);
        self.buf.cbz(true, 19, wrap);
        self.buf.ldr_uoff64(9, 19, 0);
        self.buf.strb_uoff(9, 10, 0);
        self.buf.add_imm64(10, 10, 1);
        self.buf.ldr_uoff64(19, 19, 8);
        self.buf.b(copy);
        self.buf.bind(wrap);
        self.buf.strb_uoff(31, 10, 0);
        self.buf.mov_reg(19, 0);
        self.bytes_some(true);
        self.buf.b(done);
        self.buf.bind(invalid);
        self.buf.adr(0, none);
        self.buf.bind(done);
        self.bytes_epilogue();
    }

    fn emit_bytes_to_list(&mut self) {
        let next = self.buf.new_label();
        let done = self.buf.new_label();
        self.bytes_prologue(self.bytes_to_list_helper);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.add_imm64(19, 0, 8);
        self.buf.ldr_uoff64(20, 0, 0);
        self.buf.movz(21, 0, 0); // owned tail
        self.buf.bind(next);
        self.buf.cbz(true, 20, done);
        self.buf.sub_imm64(20, 20, 1);
        self.buf.ldrb_reg(22, 19, 20);
        self.buf.movz(0, 16, 0);
        self.buf.movz(1, 0b10, 0);
        self.buf.bl(self.alloc_rc_helper);
        self.buf.str_uoff64(22, 0, 0);
        self.buf.str_uoff64(21, 0, 8);
        self.buf.mov_reg(21, 0);
        self.buf.b(next);
        self.buf.bind(done);
        self.buf.mov_reg(0, 21);
        self.buf.ldp_post(21, 22, 31, 16);
        self.bytes_epilogue();
    }

    fn emit_bytes_get(&mut self) {
        let none = self.intern_static_ctor(1);
        let invalid = self.buf.new_label();
        let done = self.buf.new_label();
        self.bytes_prologue(self.bytes_get_helper);
        self.buf.sxtw(1, 1);
        self.buf.ldr_uoff64(9, 0, 0);
        self.buf.cmp_reg(true, 1, 9);
        self.buf.b_cond(Cond::Cs, invalid);
        self.buf.add_imm64(0, 0, 8);
        self.buf.ldrb_reg(19, 0, 1);
        self.bytes_some(false);
        self.buf.b(done);
        self.buf.bind(invalid);
        self.buf.adr(0, none);
        self.buf.bind(done);
        self.bytes_epilogue();
    }

    /// Copy x12 bytes from x11 into the advancing x10 cursor, including embedded NULs.
    fn bytes_copy(&mut self) {
        let next = self.buf.new_label();
        let done = self.buf.new_label();
        self.buf.cbz(true, 12, done);
        self.buf.bind(next);
        self.buf.ldrb_reg(13, 11, 31);
        self.buf.strb_uoff(13, 10, 0);
        self.buf.add_imm64(11, 11, 1);
        self.buf.add_imm64(10, 10, 1);
        self.buf.sub_imm64(12, 12, 1);
        self.buf.cbnz(true, 12, next);
        self.buf.bind(done);
    }

    fn emit_bytes_slice(&mut self) {
        let copy = self.buf.new_label();
        let done = self.buf.new_label();
        self.bytes_prologue(self.bytes_slice_helper);
        self.buf.ldr_uoff64(9, 0, 0);
        for reg in [1, 2] {
            self.buf.sxtw(reg, reg);
            self.buf.cmp_imm(true, reg, 0);
            self.buf.csel(true, reg, reg, 31, Cond::Ge);
            self.buf.cmp_reg(true, reg, 9);
            self.buf.csel(true, reg, reg, 9, Cond::Ls);
        }
        self.buf.cbnz(true, 1, copy);
        self.buf.cmp_reg(true, 2, 9);
        self.buf.b_cond(Cond::Ne, copy);
        self.emit_inline_dup(0);
        self.buf.b(done);

        self.buf.bind(copy);
        self.buf.add_reg(true, 19, 0, 1);
        self.buf.add_imm64(19, 19, 8);
        self.buf.sub_reg(true, 20, 2, 1);
        self.buf.cmp_reg(true, 2, 1);
        self.buf.csel(true, 20, 20, 31, Cond::Cs);
        self.bytes_alloc();
        self.buf.mov_reg(11, 19);
        self.buf.mov_reg(12, 20);
        self.bytes_copy();
        self.buf.strb_uoff(31, 10, 0);
        self.buf.bind(done);
        self.bytes_epilogue();
    }

    fn emit_bytes_concat(&mut self) {
        let count = self.buf.new_label();
        let alloc = self.buf.new_label();
        let part = self.buf.new_label();
        let done = self.buf.new_label();
        self.bytes_prologue(self.bytes_concat_helper);
        self.buf.mov_reg(19, 0);
        self.buf.movz(20, 0, 0);
        self.buf.bind(count);
        self.buf.cbz(true, 0, alloc);
        self.buf.ldr_uoff64(9, 0, 0);
        self.buf.ldr_uoff64(9, 9, 0);
        self.buf.add_reg(true, 20, 20, 9);
        self.buf.ldr_uoff64(0, 0, 8);
        self.buf.b(count);

        self.buf.bind(alloc);
        self.bytes_alloc();
        self.buf.bind(part);
        self.buf.cbz(true, 19, done);
        self.buf.ldr_uoff64(11, 19, 0);
        self.buf.ldr_uoff64(12, 11, 0);
        self.buf.add_imm64(11, 11, 8);
        self.bytes_copy();
        self.buf.ldr_uoff64(19, 19, 8);
        self.buf.b(part);
        self.buf.bind(done);
        self.buf.strb_uoff(31, 10, 0);
        self.bytes_epilogue();
    }
}
