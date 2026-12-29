//! The x86_64 instantiation of the M7 runtime and code generation (effects, handlers, `suspend fn`,
//! typed `fail`, explicit defect unwinding, and `with`/`release` cleanups).
//!
//! The shared part, its register rules and the layouts of the runtime objects are in
//! `effects_a64.rs`. Here `r11` is the scratch register the shared code never names (it is only an
//! argument register), and `rax` ([`R::Ret`]) is a second one for `set_bit` and `clr_bit`.

use emela_core::{Builtin, CtorRef, EffectId, EnumId};
use emela_lir::{
    FnId, Function, Module, Operand, RuntimeOp, SeqId, StmtId, Suspend, Term, Value, VarId,
};

use super::effects_a64::{
    H, M7Asm, R, Resume, array_set_oob, builtin_defect, callee_op, effect_value, entry, error_aux,
    outcome_term, resume_dispatch, runtime_helpers, runtime_op, stmt_let,
};
use super::x86_64::{FnCtx, X86Emitter};
use super::{
    AUX_INTERRUPTED, DESC_BIN_SHIFT, DESC_EXT, EffectRuntimeNeeds, RT_STATE_INIT_SKIP, Run,
};
use crate::isa::x86_64::{Cond, Label, Reg};
use crate::{AsmError, AsmErrorKind};

const AUX: i32 = -12;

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

/// The bytes of `n` locals that keep `rsp` 16-byte aligned below `rbp` and three saved registers.
fn local_bytes(n: usize) -> u32 {
    ((n * 8 + 24).next_multiple_of(16) - 24) as u32
}

impl<'a> M7Asm<'a> for X86Emitter<'a> {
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
            H::Retire => self.retire_helper,
            H::ShowError => self.show_error_helper,
            H::EvNew => self.ev_new_helper,
            H::EvLookup => self.ev_lookup_helper,
            H::FramePush => self.frame_push_helper,
            H::Yield => self.suspend_on_helper,
            H::WaitLink => self.wait_link_helper,
            H::WaitUnlink => self.wait_unlink_helper,
            H::QueuePush => self.queue_push_helper,
            H::QueuePop => self.queue_pop_helper,
            H::ResumeNew => self.resume_new_helper,
            H::ResumeEntry => self.resume_entry_helper,
            H::Pass => self.pass_helper,
            H::Cont => self.cont_helper,
            H::Settled => self.settled_helper,
            H::RunFails => self.run_fails_helper,
            H::PerformEnd => self.perform_end_helper,
            H::SyncLeave => self.sync_leave_helper,
            H::Step => self.step_helper,
            H::Run => self.run_helper,
            H::RootFinish => self.root_finish_helper,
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
        self.buf.jmp(l);
    }
    fn lea(&mut self, d: R, l: Label) {
        self.buf.lea_rip_label(x(d), l);
    }
    fn call(&mut self, l: Label) {
        self.buf.call(l);
    }
    fn call_r(&mut self, r: R) {
        self.buf.call_r(x(r));
    }
    fn call_closure(&mut self) {
        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rdi, 0);
        self.buf.call_r(Reg::Rax);
    }
    fn mov(&mut self, d: R, s: R) {
        if d != s {
            self.buf.mov_rr(x(d), x(s));
        }
    }
    fn imm(&mut self, d: R, v: u64) {
        match u32::try_from(v) {
            Ok(v) => self.buf.mov_imm32(x(d), v),
            Err(_) => self.buf.mov_imm64(x(d), v),
        }
    }
    fn ld(&mut self, d: R, base: R, off: i32) {
        self.buf.mov_rm_disp32(x(d), x(base), off);
    }
    fn st(&mut self, base: R, off: i32, s: R) {
        self.buf.mov_mr_disp32(x(base), off, x(s));
    }
    fn sti(&mut self, base: R, off: i32, v: u64) {
        self.imm_r11(v);
        self.buf.mov_mr_disp32(x(base), off, Reg::R11);
    }
    fn ld32(&mut self, d: R, base: R, off: i32) {
        self.buf.mov_rm32_disp32(x(d), x(base), off);
    }
    fn st32(&mut self, base: R, off: i32, s: R) {
        self.buf.mov_mr32_disp32(x(base), off, x(s));
    }
    fn ldb_idx(&mut self, d: R, base: R, idx: R) {
        self.buf.movzx_rm8_indexed(x(d), x(base), x(idx));
    }
    fn stb(&mut self, base: R, s: R) {
        self.buf.mov_mr8_disp0(x(base), x(s));
    }
    fn addi(&mut self, d: R, s: R, v: i32) {
        self.buf.lea_rm_disp32(x(d), x(s), v);
    }
    fn add(&mut self, d: R, a: R, b: R) {
        self.buf.mov_rr(Reg::R11, x(a));
        self.buf.add_rr(Reg::R11, x(b));
        self.buf.mov_rr(x(d), Reg::R11);
    }
    fn sub(&mut self, d: R, a: R, b: R) {
        self.buf.mov_rr(Reg::R11, x(a));
        self.buf.sub_rr(Reg::R11, x(b));
        self.buf.mov_rr(x(d), Reg::R11);
    }
    fn shli(&mut self, d: R, s: R, k: u32) {
        self.mov(d, s);
        self.buf.shl_imm(true, x(d), k as u8);
    }
    fn shri(&mut self, d: R, s: R, k: u32) {
        self.mov(d, s);
        self.buf.shr_imm(true, x(d), k as u8);
    }
    fn low32(&mut self, d: R, s: R) {
        self.buf.mov_rr32(x(d), x(s));
    }
    fn sext32(&mut self, d: R, s: R) {
        self.buf.movsxd(x(d), x(s));
    }
    fn brz(&mut self, r: R, l: Label) {
        self.buf.test_rr(true, x(r), x(r));
        self.buf.jcc(Cond::E, l);
    }
    fn brnz(&mut self, r: R, l: Label) {
        self.buf.test_rr(true, x(r), x(r));
        self.buf.jcc(Cond::Ne, l);
    }
    fn br_lez(&mut self, r: R, l: Label) {
        self.buf.test_rr(true, x(r), x(r));
        self.buf.jcc(Cond::Le, l);
    }
    fn br_eq(&mut self, a: R, b: R, l: Label) {
        self.buf.cmp_rr(x(a), x(b));
        self.buf.jcc(Cond::E, l);
    }
    fn br_ne(&mut self, a: R, b: R, l: Label) {
        self.buf.cmp_rr(x(a), x(b));
        self.buf.jcc(Cond::Ne, l);
    }
    fn br_eq_imm(&mut self, r: R, v: u64, l: Label) {
        self.imm_r11(v);
        self.buf.cmp_rr(x(r), Reg::R11);
        self.buf.jcc(Cond::E, l);
    }
    fn br_ne_imm(&mut self, r: R, v: u64, l: Label) {
        self.imm_r11(v);
        self.buf.cmp_rr(x(r), Reg::R11);
        self.buf.jcc(Cond::Ne, l);
    }
    fn br_ltu_imm(&mut self, r: R, v: u64, l: Label) {
        self.imm_r11(v);
        self.buf.cmp_rr(x(r), Reg::R11);
        self.buf.jcc(Cond::B, l);
    }
    fn set_bit(&mut self, base: R, off: i32, bit: u32) {
        self.imm_r11(1 << bit);
        self.buf.mov_rm_disp32(Reg::Rax, x(base), off);
        self.buf.or_rr(true, Reg::Rax, Reg::R11);
        self.buf.mov_mr_disp32(x(base), off, Reg::Rax);
    }
    fn clr_bit(&mut self, base: R, off: i32, bit: u32) {
        self.imm_r11(!(1 << bit));
        self.buf.mov_rm_disp32(Reg::Rax, x(base), off);
        self.buf.and_rr(true, Reg::Rax, Reg::R11);
        self.buf.mov_mr_disp32(x(base), off, Reg::Rax);
    }
    fn br_bit(&mut self, base: R, off: i32, bit: u32, set: bool, l: Label) {
        self.buf.mov_rm_disp32(Reg::R11, x(base), off);
        if bit > 0 {
            self.buf.shr_imm(true, Reg::R11, bit as u8);
        }
        self.buf.and_r_imm8(true, Reg::R11, 1);
        self.buf.test_rr(true, Reg::R11, Reg::R11);
        self.buf.jcc(if set { Cond::Ne } else { Cond::E }, l);
    }
    fn enter(&mut self, n: usize) {
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(local_bytes(n));
    }
    fn leave(&mut self, n: usize) {
        self.buf.add_rsp_imm32(local_bytes(n));
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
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
        self.emit_inline_alloc_rc(bytes as u32, mask);
    }
    fn alloc_ext(&mut self, bytes: usize, blob: Vec<u8>) {
        let l = self.intern_ext_desc_blob(blob);
        self.buf.mov_imm64(Reg::Rdi, bytes as u64);
        self.buf.lea_rip_label(Reg::Rsi, l);
        self.buf.mov_imm64(Reg::Rax, DESC_EXT);
        self.buf.or_rr(true, Reg::Rsi, Reg::Rax);
        self.buf.call(self.alloc_rc_helper);
    }

    fn map_first_slab(&mut self) {
        let slab_bytes = self.slab_chunk_bytes();
        if slab_bytes == 0 {
            let msg = self.intern_string("out of memory: runtime allocator is none");
            self.buf.lea_rip_label(Reg::Rdi, msg);
            self.buf.jmp(self.defect_str_helper);
            return;
        }
        self.emit_os_mmap_imm(slab_bytes);
        self.buf.mov_rr(Reg::R15, Reg::Rax);
        self.buf
            .lea_rm_disp32(Reg::R14, Reg::Rax, RT_STATE_INIT_SKIP as i32);
        self.buf
            .lea_rm_disp32(Reg::Rcx, Reg::Rax, slab_bytes as i32);
        self.buf.mov_mr_disp32(Reg::R15, 0, Reg::Rcx);
    }
    fn finish_process(&mut self) {
        self.emit_const_cleanup();
        self.emit_leak_check_and_exit(x(R::S0));
    }
    fn bump(&mut self, off: i32, delta: i32) {
        self.buf.mov_rm_disp32(Reg::R11, Reg::R15, off);
        self.buf.lea_rm_disp32(Reg::R11, Reg::R11, delta);
        self.buf.mov_mr_disp32(Reg::R15, off, Reg::R11);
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
    fn rs_slot(&self, ctx: &FnCtx) -> i32 {
        ctx.temp_rs_slot.expect("a suspending call has a slot")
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
        self.buf.mov_rm_disp32(x(d), Reg::Rbp, -slot);
    }
    fn st_slot(&mut self, slot: i32, s: R) {
        self.buf.mov_mr_disp32(Reg::Rbp, -slot, x(s));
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
        self.load_operand(ctx, op, Reg::from_arg_idx(i));
    }
    fn ld_arg_sp(&mut self, i: usize, off: i32) {
        self.buf.mov_rm_disp32(Reg::from_arg_idx(i), Reg::Rsp, off);
    }
    fn ld_arg_slot(&mut self, i: usize, slot: i32) {
        self.buf
            .mov_rm_disp32(Reg::from_arg_idx(i), Reg::Rbp, -slot);
    }
    fn sp_sub(&mut self, bytes: u32) {
        self.buf.sub_rsp_imm32(bytes);
    }
    fn sp_add(&mut self, bytes: u32) {
        self.buf.add_rsp_imm32(bytes);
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

impl X86Emitter<'_> {
    fn imm_r11(&mut self, v: u64) {
        match u32::try_from(v) {
            Ok(v) => self.buf.mov_imm32(Reg::R11, v),
            Err(_) => self.buf.mov_imm64(Reg::R11, v),
        }
    }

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
        cur_reg: Reg,
        worklist_reg: Reg,
        fr_reclaim: Label,
    ) {
        if !self.effect_needs.needs_ev_helpers {
            return;
        }
        let other = self.buf.new_label();
        let lp = self.buf.new_label();
        self.buf.mov_rm_disp32(Reg::Rax, cur_reg, -8);
        self.buf.mov_rr(Reg::Rcx, Reg::Rax);
        self.buf.shl_imm(true, Reg::Rcx, 64 - DESC_BIN_SHIFT as u8);
        self.buf.jcc(Cond::Ne, other);
        self.buf
            .shr_imm(true, Reg::Rax, DESC_EXT.trailing_zeros() as u8);
        self.buf.cmp_r_imm32(true, Reg::Rax, 1);
        self.buf.jcc(Cond::Ne, other);
        self.buf.mov_rm_disp32(Reg::Rax, cur_reg, 0);
        self.buf.mov_rr(Reg::Rcx, cur_reg);
        self.buf.bind(lp);
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::E, fr_reclaim);
        self.buf.add_r_imm32(Reg::Rcx, 16);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rcx, 0);
        self.emit_free_push_child(Reg::Rdx, worklist_reg);
        self.buf.sub_r_imm32(Reg::Rax, 1);
        self.buf.jmp(lp);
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
            let r = self.gpr_operand(ctx, &Operand::Var(*error), Reg::Rax);
            self.buf.mov_rm32_disp32(Reg::Rax, r, AUX);
            self.buf.mov_imm64(Reg::Rcx, error_aux(*enum_id));
            self.buf.cmp_rr(Reg::Rax, Reg::Rcx);
            self.buf.setcc_bool(Cond::E, Reg::Rax);
            self.store_var(ctx, d, Reg::Rax);
        } else if let (Value::AsError { error, .. }, Some(d)) = (value, dst) {
            self.load_var(ctx, *error, Reg::Rax);
            self.store_var(ctx, d, Reg::Rax);
        } else if !matches!(value, Value::IsError { .. } | Value::AsError { .. }) {
            effect_value(self, f, ctx, dst, value);
        }
    }

    /// Emits the M7 `RuntimeOp`s.
    pub(super) fn emit_m7_runtime_op(
        &mut self,
        _f: &Function,
        ctx: &mut FnCtx,
        dst: Option<VarId>,
        op: RuntimeOp,
        args: &[Operand],
    ) {
        runtime_op(self, ctx, dst, op, args);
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
    pub(super) fn emit_m7_tag_error_obj(&mut self, enum_id: EnumId, obj_reg: Reg) {
        let tmp = if obj_reg == Reg::Rcx {
            Reg::Rdx
        } else {
            Reg::Rcx
        };
        self.buf.mov_imm64(tmp, error_aux(enum_id));
        self.buf.mov_mr32_disp32(obj_reg, AUX, tmp);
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
    /// live, the position in `r12` and the size in `rcx`): raises the defect and returns 0.
    pub(super) fn emit_m7_array_set_oob(&mut self) {
        self.buf.mov_rr(Reg::Rbx, Reg::Rcx);
        if !array_set_oob(self) {
            return;
        }
        self.buf.mov_imm32(Reg::Rax, 0);
        self.buf.add_rsp_imm32(24);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();
    }

    /// Emits the resume entry point (`fn_resume_labels[&fn_id]`) of a state machine.
    pub(super) fn emit_m7_resume_dispatch(&mut self, _f: &Function, ctx: &mut FnCtx, fn_id: FnId) {
        resume_dispatch(self, ctx, fn_id);
    }
}
