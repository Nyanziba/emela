//! Heap IR (`emela_lir`) -> x86_64 (x86-64-v1 SSE2 baseline) direct machine-code emitter.
//!
//! Targets BOTH:
//! - `Platform::LinuxX86_64` (static ELF64 + direct Linux `syscall`: `write=1`, `mmap=9`, `exit_group=231`)
//! - `Platform::WindowsX86_64` (PE32+ importing `kernel32.dll` via RIP-relative IAT calls:
//!   `ExitProcess`, `GetStdHandle`, `WriteFile`, `VirtualAlloc`, `SetConsoleOutputCP`)
//!
//! Enforces every Emela normative rule on x86_64:
//! - Guards BOTH `divisor == 0` (defect, exit 101) AND `INT_MIN / -1` (wraps without `SIGFPE`).
//! - Guards `shift_by < 0` (defect) and `shift_by >= width` (0 or sign-fill).
//! - Uses NaN-safe `ucomisd` checks (`ZF/PF/CF`) and SSE2-only `Float -> Int` range checks +
//!   round-ties-away-from-zero (no SSE4.1 `roundsd` required!).

use emela_core::Builtin;
use emela_lir::{
    Callee, CaseKey, Const, FnId, Function, LabelId, Module, Operand, PrimOp, PrimTy, Repr,
    RuntimeOp, SeqId, Stmt, SwitchOn, Term, Value, VarId,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::container::{elf64, pe32};
use crate::emit::Run;
use crate::isa::x86_64::{Cond, Label, Reg, X86_64Buf};
use crate::platform::Platform;
use crate::unicode::{
    EXT_PICT_COUNT, GCB_COUNT, INCB_COUNT, ext_pict_table_bytes, gcb_table_bytes, incb_table_bytes,
};
use crate::unicode_tables::{
    GCB_CONTROL, GCB_CR, GCB_EXTEND, GCB_L, GCB_LF, GCB_LV, GCB_LVT, GCB_PREPEND,
    GCB_REGIONAL_INDICATOR, GCB_SPACING_MARK, GCB_T, GCB_V, GCB_ZWJ, INCB_CONSONANT, INCB_EXTEND,
    INCB_LINKER,
};
use crate::{
    AllocatorPolicy, AsmError, AsmErrorKind, AsmOutput, FIXED_POOL_MIN_BYTES, PlatformSubstrate,
    RuntimeConfig, RuntimeFootprint,
};

const WIN_IMPORTS: &[&str] = &[
    "ExitProcess",        // slot 0
    "GetStdHandle",       // slot 1
    "WriteFile",          // slot 2
    "VirtualAlloc",       // slot 3
    "SetConsoleOutputCP", // slot 4
    "VirtualFree",        // slot 5
    "GetCommandLineW",    // slot 6
    "GetLastError",       // slot 7
];
pub(super) const IAT_EXIT_PROCESS: usize = 0;
pub(super) const IAT_GET_STD_HANDLE: usize = 1;
pub(super) const IAT_WRITE_FILE: usize = 2;
pub(super) const IAT_VIRTUAL_ALLOC: usize = 3;
pub(super) const IAT_SET_CONSOLE_OUTPUT_CP: usize = 4;
pub(super) const IAT_VIRTUAL_FREE: usize = 5;
pub(super) const IAT_GET_COMMAND_LINE_W: usize = 6;
pub(super) const IAT_GET_LAST_ERROR: usize = 7;

const WIN_WS2_IMPORTS: &[&str] = &[
    "WSAStartup",  // slot 8
    "socket",      // slot 9
    "setsockopt",  // slot 10
    "bind",        // slot 11
    "listen",      // slot 12
    "accept",      // slot 13
    "connect",     // slot 14
    "recv",        // slot 15
    "send",        // slot 16
    "closesocket", // slot 17
];
pub(super) const IAT_WSA_STARTUP: usize = 8;
pub(super) const IAT_SOCKET: usize = 9;
pub(super) const IAT_SETSOCKOPT: usize = 10;
pub(super) const IAT_BIND: usize = 11;
pub(super) const IAT_LISTEN: usize = 12;
pub(super) const IAT_ACCEPT: usize = 13;
pub(super) const IAT_CONNECT: usize = 14;
pub(super) const IAT_RECV: usize = 15;
pub(super) const IAT_SEND: usize = 16;
pub(super) const IAT_CLOSESOCKET: usize = 17;

pub(super) struct X86Emitter<'a> {
    pub(super) m: &'a Module,
    pub(super) platform: Platform,
    pub(super) runtime: RuntimeConfig,
    pub(super) buf: X86_64Buf,
    /// `(patch_offset_of_rel32, next_ip_offset, iat_slot_index)` patched once `.text` size fixes `.rdata` RVA.
    win_iat_fixups: Vec<(usize, usize, usize)>,
    win_uses_ws2: bool,
    pub(super) fn_labels: FxHashMap<FnId, Label>,
    pub(super) fn_resume_labels: FxHashMap<FnId, Label>,
    fused_array_labels: FxHashMap<FnId, (Label, super::ConsListBuilder)>,
    strings: FxHashMap<String, Label>,
    static_ctors: FxHashMap<u32, Label>,
    pub(super) static_error_ctors: FxHashMap<(u32, u32), Label>,
    pub(super) interrupted_obj: Option<Label>,
    pub(super) leak_check: bool,
    f64_lits: FxHashMap<u64, Label>,
    pub(super) defect_div0: Label,
    pub(super) defect_shift: Label,
    pub(super) defect_float_range: Label,
    pub(super) defect_array_bounds: Label,
    pub(super) defect_str_helper: Label,
    pub(super) write_stderr_helper: Label,
    pub(super) write_stdout_helper: Label,
    pub(super) exit_helper: Label,
    pub(super) alloc_helper: Label,
    pub(super) alloc_rc_helper: Label,
    pub(super) free_helper: Label,
    pub(super) int_to_str_helper: Label,
    pub(super) uint_to_str_helper: Label,
    pub(super) concat2_helper: Label,
    pub(super) concat_n_helper: Label,
    string_join_helper: Label,
    string_length_helper: Label,
    string_chars_helper: Label,
    string_split_helper: Label,
    string_contains_helper: Label,
    string_starts_with_helper: Label,
    string_ends_with_helper: Label,
    string_trim_helper: Label,
    ascii_case_helper: Label,
    string_code_points_helper: Label,
    string_from_code_point_helper: Label,
    str_eq_helper: Label,
    str_cmp_helper: Label,
    pub(super) float_to_str_helper: Label,
    show_string_helper: Label,
    string_needs: super::StringRuntimeNeeds,
    pub(super) numeric_needs: super::NumericRuntimeNeeds,
    pub(super) host_needs: super::HostRuntimeNeeds,
    pub(super) bytes_needs: super::BytesRuntimeNeeds,
    pub(super) effect_needs: super::EffectRuntimeNeeds,
    uses_fmod: bool,
    fmod_helper: Label,
    pub(super) int_parse_helper: Label,
    pub(super) uint_parse_helper: Label,
    pub(super) float_parse_helper: Label,
    pub(super) const_enter_helper: Label,
    pub(super) const_leave_helper: Label,
    pub(super) const_cleanup_helper: Label,
    pub(super) defect_neg_shift_val_helper: Label,
    pub(super) defect_float_range_val_helper: Label,
    pub(super) write_stdout_checked_helper: Label,
    pub(super) write_stderr_checked_helper: Label,
    pub(super) bytes_from_list_helper: Label,
    pub(super) bytes_to_list_helper: Label,
    pub(super) bytes_get_helper: Label,
    pub(super) bytes_slice_helper: Label,
    pub(super) bytes_concat_helper: Label,
    pub(super) ensure_rt_state_helper: Label,
    pub(super) frame_free_helper: Label,
    pub(super) raise_helper: Label,
    pub(super) defect_take_helper: Label,
    pub(super) defect_resume_helper: Label,
    pub(super) retire_helper: Label,
    pub(super) show_error_helper: Label,
    pub(super) ev_new_helper: Label,
    pub(super) ev_lookup_helper: Label,
    pub(super) frame_push_helper: Label,
    pub(super) suspend_on_helper: Label,
    pub(super) wait_link_helper: Label,
    pub(super) wait_unlink_helper: Label,
    pub(super) queue_push_helper: Label,
    pub(super) queue_pop_helper: Label,
    pub(super) resume_new_helper: Label,
    pub(super) resume_entry_helper: Label,
    pub(super) pass_helper: Label,
    pub(super) cont_helper: Label,
    pub(super) settled_helper: Label,
    pub(super) run_fails_helper: Label,
    pub(super) perform_end_helper: Label,
    pub(super) sync_leave_helper: Label,
    pub(super) step_helper: Label,
    pub(super) run_helper: Label,
    pub(super) root_finish_helper: Label,
    #[allow(dead_code)]
    pub(super) fiber_labels: [Label; 32],
    array_from_list_helper: Label,
    array_to_list_helper: Label,
    array_get_helper: Label,
    array_set_helper: Label,
    array_slice_helper: Label,
    array_concat_helper: Label,
    array_map_range_helper: Label,
    pub(super) errors: Vec<AsmError>,
}

pub(super) struct FnCtx {
    pub(super) fn_id: FnId,
    pub(super) slots: FxHashMap<VarId, i32>,
    /// Hot non-F64 `VarId`s pinned to callee-saved `rbx, r12, r13` (+ leaf-only `r8, r9, r10, rsi, rdi`).
    pub(super) gprs: FxHashMap<VarId, Reg>,
    /// Hot `Repr::F64` `VarId`s pinned to leaf-only `xmm3..=xmm15` (never overlaps `xmm0..=xmm2` scratch!).
    pub(super) fprs: FxHashMap<VarId, u8>,
    /// Leaf-function loop-invariant F64 constants (`f64::to_bits()`) hoisted into unused `xmm` regs.
    f64_consts: FxHashMap<u64, u8>,
    pub(super) saved_gprs: Vec<Reg>,
    pub(super) frame_size: u32,
    blocks: FxHashMap<LabelId, (Label, Option<VarId>)>,
    loops: Vec<(Label, Vec<VarId>)>,
    pub(super) epilogue: Label,
    use_counts: FxHashMap<VarId, u32>,
    uses_caller_saved_pins: bool,
    in_bounds_iv: Option<VarId>,
    in_bounds_arrays: Vec<VarId>,
    fused_builder: Option<super::ConsListBuilder>,
    pub(super) has_control_edges: bool,
    pub(super) resumes: Vec<(u32, Vec<VarId>, Option<VarId>, Label)>,
    pub(super) temp_rs_slot: Option<i32>,
    pub(super) resume_fr_slot: Option<i32>,
    pub(super) resume_in_slot: Option<i32>,
}

fn imm32_const(op: &Operand) -> Option<i32> {
    match op {
        Operand::Const(Const::Int(i)) => Some(*i),
        Operand::Const(Const::Int64(i)) => i32::try_from(*i).ok(),
        Operand::Var(_)
        | Operand::Const(Const::Float(_) | Const::Bool(_) | Const::String(_) | Const::Unit) => None,
    }
}

pub(crate) fn emit_x86_64(
    m: &Module,
    run: &Run,
    platform: Platform,
    leak_check: bool,
    runtime: RuntimeConfig,
) -> Result<AsmOutput, Vec<AsmError>> {
    let mut e = X86Emitter::new(m, platform, leak_check, runtime);
    let entry_label = e.buf.new_label();

    for (id, f) in m.functions.iter() {
        let lbl = e.buf.new_label();
        e.fn_labels.insert(id, lbl);
        if super::is_machine(f) {
            let rlbl = e.buf.new_label();
            e.fn_resume_labels.insert(id, rlbl);
        }
    }

    let fused_builders = super::collect_fused_array_builders(m);
    for (cid, fb) in &fused_builders {
        let lbl = e.buf.new_label();
        e.fused_array_labels.insert(*cid, (lbl, fb.clone()));
    }

    let entry_offset = e.buf.len();
    e.buf.bind(entry_label);
    e.emit_entry(run);
    let rt_start = e.buf.len();
    e.emit_runtime_helpers();
    let runtime_bytes = e.buf.len() - rt_start;
    let footprint_needs_heap = e.runtime.core.allocator != AllocatorPolicy::NoHeap;
    let footprint_needs_strings = e.string_needs.any();
    let footprint_uses_effects = e.effect_needs.needs_effects_runtime;

    for (id, f) in m.functions.iter() {
        let lbl = e.fn_labels[&id];
        e.buf.bind(lbl);
        if let Some(sym) = f.name.strip_prefix(crate::ASM_RT_PREFIX) {
            e.emit_asm_rt_intrinsic(sym);
            continue;
        }
        if f.external.is_some() {
            e.emit_host_external_fn(id, f);
            continue;
        }
        if f.constant {
            let body_lbl = e.buf.new_label();
            e.emit_const_wrapper(id, f, body_lbl);
            e.buf.bind(body_lbl);
            e.emit_function(id, f, None);
            continue;
        }
        e.emit_function(id, f, None);
        if let Some(fb) = fused_builders.get(&id) {
            let flbl = e.fused_array_labels[&id].0;
            e.buf.bind(flbl);
            e.emit_function(id, f, Some(fb.clone()));
        }
    }

    if !e.errors.is_empty() {
        return Err(e.errors);
    }

    let mut code = e
        .buf
        .finish()
        .map_err(|msg| vec![AsmError::new(AsmErrorKind::Internal, msg)])?;

    let executable = match platform {
        Platform::LinuxX86_64 => {
            elf64::emit_static_executable(elf64::EM_X86_64, &code, entry_offset)
        }
        Platform::WindowsX86_64 => {
            let rdata_rva = pe32::rdata_rva_for_code_len(code.len());
            let imports = if e.win_uses_ws2 {
                pe32::build_multi_dll_imports_at(
                    rdata_rva,
                    &[
                        ("KERNEL32.DLL", WIN_IMPORTS),
                        ("WS2_32.DLL", WIN_WS2_IMPORTS),
                    ],
                )
            } else {
                pe32::build_kernel32_imports_at(rdata_rva, WIN_IMPORTS)
            };
            for (patch_off, next_ip, slot) in e.win_iat_fixups {
                let target_rva = imports.slot_rvas[slot];
                let next_rva = pe32::TEXT_RVA + next_ip as u32;
                let disp = (target_rva as i64 - next_rva as i64) as i32;
                code[patch_off..patch_off + 4].copy_from_slice(&disp.to_le_bytes());
            }
            pe32::emit_pe32_executable(&code, entry_offset as u32, &imports)
        }
        Platform::MacOsArm64
        | Platform::LinuxAarch64
        | Platform::Stm32G473Rc
        | Platform::CortexM4Qemu
        | Platform::Stm32G473RcObj => {
            return Err(vec![AsmError::new(
                AsmErrorKind::Unsupported,
                format!("x86_64 emitter cannot target {}", platform.name()),
            )]);
        }
    };

    Ok(AsmOutput {
        executable,
        executable_name: platform.abi().executable_name,
        platform,
        footprint: RuntimeFootprint {
            needs_heap: footprint_needs_heap,
            needs_defects: true,
            needs_strings: footprint_needs_strings,
            needs_arrays: true,
            needs_semihosting_io: false,
            uses_dynamic_effects: footprint_uses_effects,
            uses_suspension: footprint_uses_effects,
            runtime_bytes,
            code_bytes: code.len(),
        },
    })
}

impl<'a> X86Emitter<'a> {
    fn new(m: &'a Module, platform: Platform, leak_check: bool, runtime: RuntimeConfig) -> Self {
        let mut buf = X86_64Buf::new();
        let defect_div0 = buf.new_label();
        let defect_shift = buf.new_label();
        let defect_float_range = buf.new_label();
        let defect_array_bounds = buf.new_label();
        let defect_str_helper = buf.new_label();
        let write_stderr_helper = buf.new_label();
        let write_stdout_helper = buf.new_label();
        let exit_helper = buf.new_label();
        let alloc_helper = buf.new_label();
        let alloc_rc_helper = buf.new_label();
        let free_helper = buf.new_label();
        let int_to_str_helper = buf.new_label();
        let uint_to_str_helper = buf.new_label();
        let concat2_helper = buf.new_label();
        let concat_n_helper = buf.new_label();
        let string_join_helper = buf.new_label();
        let string_length_helper = buf.new_label();
        let string_chars_helper = buf.new_label();
        let string_split_helper = buf.new_label();
        let string_contains_helper = buf.new_label();
        let string_starts_with_helper = buf.new_label();
        let string_ends_with_helper = buf.new_label();
        let string_trim_helper = buf.new_label();
        let ascii_case_helper = buf.new_label();
        let string_code_points_helper = buf.new_label();
        let string_from_code_point_helper = buf.new_label();
        let str_eq_helper = buf.new_label();
        let str_cmp_helper = buf.new_label();
        let float_to_str_helper = buf.new_label();
        let show_string_helper = buf.new_label();
        let string_needs = super::collect_string_runtime_needs(m);
        let numeric_needs = super::collect_numeric_runtime_needs(m);
        let host_needs = super::collect_host_runtime_needs(m);
        let bytes_needs = super::collect_bytes_runtime_needs(m);
        let effect_needs = super::collect_effect_runtime_needs(m);
        let uses_fmod = super::module_uses_fmod(m);
        let fmod_helper = buf.new_label();
        let int_parse_helper = buf.new_label();
        let uint_parse_helper = buf.new_label();
        let float_parse_helper = buf.new_label();
        let const_enter_helper = buf.new_label();
        let const_leave_helper = buf.new_label();
        let const_cleanup_helper = buf.new_label();
        let defect_neg_shift_val_helper = buf.new_label();
        let defect_float_range_val_helper = buf.new_label();
        let write_stdout_checked_helper = buf.new_label();
        let write_stderr_checked_helper = buf.new_label();
        let bytes_from_list_helper = buf.new_label();
        let bytes_to_list_helper = buf.new_label();
        let bytes_get_helper = buf.new_label();
        let bytes_slice_helper = buf.new_label();
        let bytes_concat_helper = buf.new_label();
        let ensure_rt_state_helper = buf.new_label();
        let frame_free_helper = buf.new_label();
        let raise_helper = buf.new_label();
        let defect_take_helper = buf.new_label();
        let defect_resume_helper = buf.new_label();
        let retire_helper = buf.new_label();
        let show_error_helper = buf.new_label();
        let ev_new_helper = buf.new_label();
        let ev_lookup_helper = buf.new_label();
        let frame_push_helper = buf.new_label();
        let suspend_on_helper = buf.new_label();
        let wait_link_helper = buf.new_label();
        let wait_unlink_helper = buf.new_label();
        let queue_push_helper = buf.new_label();
        let queue_pop_helper = buf.new_label();
        let resume_new_helper = buf.new_label();
        let resume_entry_helper = buf.new_label();
        let pass_helper = buf.new_label();
        let cont_helper = buf.new_label();
        let settled_helper = buf.new_label();
        let run_fails_helper = buf.new_label();
        let perform_end_helper = buf.new_label();
        let sync_leave_helper = buf.new_label();
        let step_helper = buf.new_label();
        let run_helper = buf.new_label();
        let root_finish_helper = buf.new_label();
        let fiber_labels = std::array::from_fn(|_| buf.new_label());
        let array_from_list_helper = buf.new_label();
        let array_to_list_helper = buf.new_label();
        let array_get_helper = buf.new_label();
        let array_set_helper = buf.new_label();
        let array_slice_helper = buf.new_label();
        let array_concat_helper = buf.new_label();
        let array_map_range_helper = buf.new_label();
        Self {
            m,
            platform,
            runtime,
            buf,
            win_iat_fixups: Vec::new(),
            win_uses_ws2: false,
            fn_labels: FxHashMap::default(),
            fn_resume_labels: FxHashMap::default(),
            fused_array_labels: FxHashMap::default(),
            strings: FxHashMap::default(),
            static_ctors: FxHashMap::default(),
            static_error_ctors: FxHashMap::default(),
            interrupted_obj: None,
            leak_check,
            f64_lits: FxHashMap::default(),
            defect_div0,
            defect_shift,
            defect_float_range,
            defect_array_bounds,
            defect_str_helper,
            write_stderr_helper,
            write_stdout_helper,
            exit_helper,
            alloc_helper,
            alloc_rc_helper,
            free_helper,
            int_to_str_helper,
            uint_to_str_helper,
            concat2_helper,
            concat_n_helper,
            string_join_helper,
            string_length_helper,
            string_chars_helper,
            string_split_helper,
            string_contains_helper,
            string_starts_with_helper,
            string_ends_with_helper,
            string_trim_helper,
            ascii_case_helper,
            string_code_points_helper,
            string_from_code_point_helper,
            str_eq_helper,
            str_cmp_helper,
            float_to_str_helper,
            show_string_helper,
            string_needs,
            numeric_needs,
            host_needs,
            bytes_needs,
            effect_needs,
            uses_fmod,
            fmod_helper,
            int_parse_helper,
            uint_parse_helper,
            float_parse_helper,
            const_enter_helper,
            const_leave_helper,
            const_cleanup_helper,
            defect_neg_shift_val_helper,
            defect_float_range_val_helper,
            write_stdout_checked_helper,
            write_stderr_checked_helper,
            bytes_from_list_helper,
            bytes_to_list_helper,
            bytes_get_helper,
            bytes_slice_helper,
            bytes_concat_helper,
            ensure_rt_state_helper,
            frame_free_helper,
            raise_helper,
            defect_take_helper,
            defect_resume_helper,
            retire_helper,
            show_error_helper,
            ev_new_helper,
            ev_lookup_helper,
            frame_push_helper,
            suspend_on_helper,
            wait_link_helper,
            wait_unlink_helper,
            queue_push_helper,
            queue_pop_helper,
            resume_new_helper,
            resume_entry_helper,
            pass_helper,
            cont_helper,
            settled_helper,
            run_fails_helper,
            perform_end_helper,
            sync_leave_helper,
            step_helper,
            run_helper,
            root_finish_helper,
            fiber_labels,
            array_from_list_helper,
            array_to_list_helper,
            array_get_helper,
            array_set_helper,
            array_slice_helper,
            array_concat_helper,
            array_map_range_helper,
            errors: Vec::new(),
        }
    }

    pub(super) fn intern_string(&mut self, s: &str) -> Label {
        if let Some(&lbl) = self.strings.get(s) {
            return lbl;
        }
        let mut blob = Vec::with_capacity(8 + s.len() + 1);
        blob.extend_from_slice(&(s.len() as u64).to_le_bytes());
        blob.extend_from_slice(s.as_bytes());
        blob.push(0);
        let lbl = self.buf.add_static_obj(blob);
        self.strings.insert(s.to_owned(), lbl);
        lbl
    }

    pub(super) fn intern_static_ctor(&mut self, variant: u32) -> Label {
        if let Some(&lbl) = self.static_ctors.get(&variant) {
            return lbl;
        }
        let lbl = self
            .buf
            .add_static_obj((variant as u64).to_le_bytes().to_vec());
        self.static_ctors.insert(variant, lbl);
        lbl
    }

    pub(super) fn intern_ext_desc_blob(&mut self, blob: Vec<u8>) -> Label {
        self.buf.add_rodata(blob)
    }

    /// Emits `rc += 1` inline for a non-null, non-static pointer in `reg`.
    pub(super) fn emit_inline_dup(&mut self, reg: Reg) {
        let tmp = if reg == Reg::Rcx { Reg::Rdx } else { Reg::Rcx };
        let done = self.buf.new_label();
        self.buf.test_rr(true, reg, reg);
        self.buf.jcc(Cond::E, done);
        self.buf.mov_rm32_disp32(tmp, reg, -16);
        self.buf.test_rr(false, tmp, tmp);
        self.buf.jcc(Cond::E, done);
        self.buf.add_r_imm32_sized(false, tmp, 1);
        self.buf.mov_mr32_disp32(reg, -16, tmp);
        self.buf.bind(done);
    }

    /// Emits `rc -= 1; if rc == 0 { _em_free(reg) }` inline for a non-null, non-static pointer.
    pub(super) fn emit_inline_drop(&mut self, reg: Reg) {
        let tmp = if reg == Reg::Rcx { Reg::Rdx } else { Reg::Rcx };
        let done = self.buf.new_label();
        self.buf.test_rr(true, reg, reg);
        self.buf.jcc(Cond::E, done);
        self.buf.mov_rm32_disp32(tmp, reg, -16);
        self.buf.test_rr(false, tmp, tmp);
        self.buf.jcc(Cond::E, done);
        self.buf.sub_r_imm32_sized(false, tmp, 1);
        self.buf.mov_mr32_disp32(reg, -16, tmp);
        self.buf.jcc(Cond::Ne, done);
        if reg != Reg::Rdi {
            self.buf.mov_rr(Reg::Rdi, reg);
        }
        self.buf.call(self.free_helper);
        self.buf.bind(done);
    }

    pub(super) fn slab_chunk_bytes(&self) -> u32 {
        match self.runtime.core.allocator {
            AllocatorPolicy::NoHeap => 0,
            AllocatorPolicy::FixedPoolRc { max_bytes } => {
                (max_bytes.max(FIXED_POOL_MIN_BYTES) + 4095) & !4095
            }
            AllocatorPolicy::PerceusRc => match self.runtime.platform {
                PlatformSubstrate::ServiceHost => super::SERVER_SLAB_CHUNK_BYTES,
                PlatformSubstrate::Minimal | PlatformSubstrate::StandardHost => {
                    super::SLAB_CHUNK_BYTES
                }
            },
        }
    }

    pub(super) fn emit_leak_check_and_exit(&mut self, status_reg: Reg) {
        if self.leak_check && self.runtime.core.allocator != AllocatorPolicy::NoHeap {
            let clean = self.buf.new_label();
            self.buf.test_rr(true, Reg::R15, Reg::R15);
            self.buf.jcc(Cond::E, clean);
            self.buf
                .mov_rm_disp32(Reg::R12, Reg::R15, super::RT_STATE_LIVE_OFF as i32);
            self.buf.test_rr(true, Reg::R12, Reg::R12);
            self.buf.jcc(Cond::E, clean);
            let pfx = self.intern_string("emela-asm: memory leak detected (");
            let sfx = self.intern_string(" live objects)\n");
            self.buf.lea_rip_label(Reg::Rdi, pfx);
            self.buf.call(self.write_stderr_helper);
            self.buf.mov_rr(Reg::Rdi, Reg::R12);
            self.buf.call(self.uint_to_str_helper);
            self.buf.mov_rr(Reg::Rdi, Reg::Rax);
            self.buf.call(self.write_stderr_helper);
            self.buf.lea_rip_label(Reg::Rdi, sfx);
            self.buf.call(self.write_stderr_helper);
            self.buf.mov_imm32(Reg::Rdi, 99);
            self.buf.call(self.exit_helper);
            self.buf.bind(clean);
        }
        if status_reg != Reg::Rdi {
            self.buf.mov_rr(Reg::Rdi, status_reg);
        }
        self.buf.call(self.exit_helper);
    }

    pub(super) fn emit_os_mmap_imm(&mut self, len_bytes: u32) {
        self.buf.mov_imm32(Reg::Rsi, len_bytes);
        self.emit_os_mmap_reg(Reg::Rsi);
    }

    pub(super) fn emit_os_mmap_reg(&mut self, len_reg: Reg) {
        match self.platform {
            Platform::LinuxX86_64 => {
                if len_reg != Reg::Rsi {
                    self.buf.mov_rr(Reg::Rsi, len_reg);
                }
                self.buf.mov_imm32(Reg::Rdi, 0);
                self.buf.mov_imm32(Reg::Rdx, 3);
                self.buf.mov_imm32(Reg::R10, 0x22);
                self.buf.mov_imm64(Reg::R8, u64::MAX);
                self.buf.mov_imm32(Reg::R9, 0);
                self.buf.mov_imm32(Reg::Rax, 9);
                self.buf.syscall();
            }
            Platform::WindowsX86_64 => {
                if len_reg != Reg::Rdx {
                    self.buf.mov_rr(Reg::Rdx, len_reg);
                }
                self.buf.sub_rsp_imm32(32);
                self.buf.mov_imm32(Reg::Rcx, 0);
                self.buf.mov_imm32(Reg::R8, 0x3000);
                self.buf.mov_imm32(Reg::R9, 0x04);
                self.emit_win_iat_call(IAT_VIRTUAL_ALLOC);
                self.buf.add_rsp_imm32(32);
            }
            Platform::MacOsArm64
            | Platform::LinuxAarch64
            | Platform::Stm32G473Rc
            | Platform::CortexM4Qemu
            | Platform::Stm32G473RcObj => {
                unreachable!("x86_64 emitter only handles x86_64 platforms")
            }
        }
    }

    /// Decrements `child_reg`'s RC inside `_em_free`; if 0, pushes onto `worklist_reg` via `[child - 16]`.
    pub(super) fn emit_free_push_child(&mut self, child_reg: Reg, worklist_reg: Reg) {
        let skip = self.buf.new_label();
        self.buf.test_rr(true, child_reg, child_reg);
        self.buf.jcc(Cond::E, skip);
        self.buf.mov_rm32_disp32(Reg::R11, child_reg, -16);
        self.buf.test_rr(false, Reg::R11, Reg::R11);
        self.buf.jcc(Cond::E, skip);
        self.buf.sub_r_imm32_sized(false, Reg::R11, 1);
        self.buf.mov_mr32_disp32(child_reg, -16, Reg::R11);
        self.buf.jcc(Cond::Ne, skip);
        self.buf.mov_mr_disp32(child_reg, -16, worklist_reg);
        self.buf.mov_rr(worklist_reg, child_reg);
        self.buf.bind(skip);
    }

    /// Interns an 8-byte IEEE-754 f64 constant in `.rodata` for 1-instruction `movsd xmm, [rip + rel32]`.
    fn intern_f64(&mut self, bits: u64) -> Label {
        if let Some(&lbl) = self.f64_lits.get(&bits) {
            return lbl;
        }
        let lbl = self.buf.add_rodata(bits.to_le_bytes().to_vec());
        self.f64_lits.insert(bits, lbl);
        lbl
    }

    pub(super) fn emit_win_iat_call(&mut self, slot: usize) {
        if slot >= WIN_IMPORTS.len() {
            self.win_uses_ws2 = true;
        }
        let patch_off = self.buf.len() + 2;
        self.buf.call_rip_rel32(0);
        let next_ip = self.buf.len();
        self.win_iat_fixups.push((patch_off, next_ip, slot));
    }

    fn emit_entry(&mut self, run: &Run) {
        if self.host_needs.uses_args && self.platform == Platform::LinuxX86_64 {
            // Capture raw `(argc, argv)` from initial Linux `_start` stack before modifying `rsp`.
            self.buf.mov_rm_disp32(Reg::Rbx, Reg::Rsp, 0);
            self.buf.lea_rm_disp32(Reg::R12, Reg::Rsp, 8);
        }
        // Align stack to 16 bytes for both Linux `_start` (rsp%16==0) and Win64 entry (rsp%16==8):
        // push rbp; mov rbp, rsp; and rsp, -16 -> guaranteed 16-byte aligned!
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.mov_imm64(Reg::Rax, !15u64);
        self.buf.and_rr(true, Reg::Rsp, Reg::Rax);
        // Initialize global allocator registers (r14 = arena_cur, r15 = rt_state; 0 until first alloc).
        self.buf.mov_imm32(Reg::R14, 0);
        self.buf.mov_imm32(Reg::R15, 0);
        if self.runtime.core.allocator == AllocatorPolicy::NoHeap
            && (self.effect_needs.needs_rt_state
                || self.host_needs.uses_args
                || self.host_needs.const_count > 0)
        {
            // Reserve a zeroed 512-byte stack-backed `rt_state` so `NoHeap` programs with
            // `panic`/`assert` or test runners never invoke `mmap` or `VirtualAlloc`.
            self.buf.sub_rsp_imm32(512);
            self.buf.mov_rr(Reg::R15, Reg::Rsp);
            self.buf.xor_rr(false, Reg::Rax, Reg::Rax);
            self.buf.mov_imm32(Reg::Rcx, 0);
            let zero_loop = self.buf.new_label();
            self.buf.bind(zero_loop);
            self.buf.mov_mr_indexed8(Reg::R15, Reg::Rcx, Reg::Rax);
            self.buf.add_r_imm32(Reg::Rcx, 1);
            self.buf.cmp_r_imm32(true, Reg::Rcx, 64);
            self.buf.jcc(Cond::L, zero_loop);
        }

        // On Windows, enable UTF-8 console output (`SetConsoleOutputCP(65001)`).
        if self.platform == Platform::WindowsX86_64 {
            self.buf.sub_rsp_imm32(32); // Win64 shadow space
            self.buf.mov_imm32(Reg::Rcx, 65001);
            self.emit_win_iat_call(IAT_SET_CONSOLE_OUTPUT_CP);
            self.buf.add_rsp_imm32(32);
        }
        self.emit_host_entry_init();
        if self.emit_m7_entry(run) {
            return;
        }

        match run {
            Run::Main(None) => {
                self.buf.mov_imm32(Reg::Rdi, 0);
                self.buf.call(self.exit_helper);
            }
            Run::Main(Some(main_id)) => {
                let main_lbl = self.fn_labels[main_id];
                let ret_ty = self.m.functions[*main_id].ret;
                let ret_is_ref = emela_lir::repr_of(&self.m.core, ret_ty) == Repr::Ref;
                self.buf.call(main_lbl);
                let is_exit_code = matches!(
                    self.m.core.ty(ret_ty),
                    emela_core::Type::Enum(id, _) if self.m.core.enums[*id].name.ends_with("ExitCode")
                );
                if is_exit_code {
                    if ret_is_ref {
                        self.buf.mov_rm_disp32(Reg::Rbx, Reg::Rax, 8);
                        self.emit_inline_drop(Reg::Rax);
                    } else {
                        self.buf.mov_rr(Reg::Rbx, Reg::Rax);
                    }
                } else {
                    if ret_is_ref {
                        self.emit_inline_drop(Reg::Rax);
                    }
                    let no_state = self.buf.new_label();
                    self.buf.mov_imm32(Reg::Rbx, 0);
                    self.buf.test_rr(true, Reg::R15, Reg::R15);
                    self.buf.jcc(Cond::E, no_state);
                    self.buf.mov_rm_disp32(
                        Reg::Rbx,
                        Reg::R15,
                        super::RT_STATE_EXIT_CODE_OFF as i32,
                    );
                    self.buf.bind(no_state);
                }
                self.emit_const_cleanup();
                self.emit_leak_check_and_exit(Reg::Rbx);
            }
            Run::Tests(tests) => {
                for (name, fn_id) in tests {
                    let fn_lbl = self.fn_labels[fn_id];
                    let ret_is_ref =
                        emela_lir::repr_of(&self.m.core, self.m.functions[*fn_id].ret) == Repr::Ref;
                    self.buf.call(fn_lbl);
                    if ret_is_ref {
                        self.emit_inline_drop(Reg::Rax);
                    }
                    let escaped = name.replace('\\', "\\\\").replace('"', "\\\"");
                    let line = format!(
                        "\u{1e}emela-test {{\"event\":\"result\",\"name\":\"{escaped}\",\"outcome\":\"ok\"}}\n"
                    );
                    let lbl = self.intern_string(&line);
                    self.buf.lea_rip_label(Reg::Rdi, lbl);
                    self.buf.call(self.write_stdout_helper);
                }
                let done = self.intern_string("\u{1e}emela-test {\"event\":\"done\"}\n");
                self.buf.lea_rip_label(Reg::Rdi, done);
                self.buf.call(self.write_stdout_helper);
                self.buf.mov_imm32(Reg::Rbx, 0);
                self.emit_const_cleanup();
                self.emit_leak_check_and_exit(Reg::Rbx);
            }
        }
    }

    fn emit_write_helper(&mut self, label: Label, fd: u32) {
        // Input: rdi = string_obj_ptr { u64 len; u8 bytes[]; }
        self.buf.bind(label);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        match self.platform {
            Platform::LinuxX86_64 => {
                // write(fd, ptr + 8, len): rax=1, rdi=fd, rsi=buf, rdx=len
                self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rdi, 0); // len
                self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rdi, 8); // buf
                self.buf.mov_imm32(Reg::Rdi, fd);
                self.buf.mov_imm32(Reg::Rax, 1); // SYS_write
                self.buf.syscall();
            }
            Platform::WindowsX86_64 => {
                // Save string ptr in rbx (callee-saved on Win64 too), allocate 64B (16B aligned):
                // [rbp - 16] = saved rbx, [rbp - 24] = DWORD written, [rsp + 32] = lpOverlapped=0,
                // [rsp + 0..32] = shadow space.
                self.buf.push(Reg::Rbx);
                self.buf.sub_rsp_imm32(56); // 8(rbp)+8(rbx)+56 -> rsp%16==0!
                self.buf.mov_rr(Reg::Rbx, Reg::Rdi);
                // GetStdHandle(STD_OUTPUT_HANDLE = -11 / STD_ERROR_HANDLE = -12)
                let std_handle: u32 = if fd == 1 {
                    (-11i32) as u32
                } else {
                    (-12i32) as u32
                };
                self.buf.mov_imm32(Reg::Rcx, std_handle);
                self.emit_win_iat_call(IAT_GET_STD_HANDLE);
                // WriteFile(rcx=handle, rdx=buf, r8=len, r9=&written, [rsp+32]=NULL)
                self.buf.mov_rr(Reg::Rcx, Reg::Rax);
                self.buf.lea_rm_disp32(Reg::Rdx, Reg::Rbx, 8);
                self.buf.mov_rm_disp32(Reg::R8, Reg::Rbx, 0);
                self.buf.lea_rm_disp32(Reg::R9, Reg::Rbp, -24);
                self.buf.mov_imm32(Reg::Rax, 0);
                self.buf.mov_mr_disp32(Reg::Rsp, 32, Reg::Rax);
                self.emit_win_iat_call(IAT_WRITE_FILE);
                self.buf.add_rsp_imm32(56);
                self.buf.pop(Reg::Rbx);
            }
            Platform::MacOsArm64
            | Platform::LinuxAarch64
            | Platform::Stm32G473Rc
            | Platform::CortexM4Qemu
            | Platform::Stm32G473RcObj => {
                unreachable!("x86_64 emitter only handles x86_64 platforms")
            }
        }
        self.buf.pop(Reg::Rbp);
        self.buf.ret();
    }

    fn emit_runtime_helpers(&mut self) {
        self.emit_write_helper(self.write_stdout_helper, 1);
        self.emit_write_helper(self.write_stderr_helper, 2);

        // _em_exit(rdi = status)
        self.buf.bind(self.exit_helper);
        match self.platform {
            Platform::LinuxX86_64 => {
                self.buf.mov_imm32(Reg::Rax, 231); // SYS_exit_group
                self.buf.syscall();
            }
            Platform::WindowsX86_64 => {
                // Force 16-byte stack alignment regardless of whether `_em_exit` was reached
                // via `call` (rsp%16==8) or tail `jmp` (rsp%16==0 or 8), then reserve 32B shadow.
                self.buf.push(Reg::Rbp);
                self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                self.buf.mov_imm64(Reg::Rax, !15u64);
                self.buf.and_rr(true, Reg::Rsp, Reg::Rax);
                self.buf.sub_rsp_imm32(32);
                self.buf.mov_rr32(Reg::Rcx, Reg::Rdi);
                self.emit_win_iat_call(IAT_EXIT_PROCESS);
            }
            Platform::MacOsArm64
            | Platform::LinuxAarch64
            | Platform::Stm32G473Rc
            | Platform::CortexM4Qemu
            | Platform::Stm32G473RcObj => {
                unreachable!("x86_64 emitter only handles x86_64 platforms")
            }
        }

        // _em_defect_str(rdi = msg string_obj_ptr)
        // Always entered via `jmp`/`jcc` (never returns): force 16-byte alignment before calls!
        let prefix = self.intern_string("defect: ");
        let nl = self.intern_string("\n");
        self.buf.bind(self.defect_str_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.mov_imm64(Reg::Rax, !15u64);
        self.buf.and_rr(true, Reg::Rsp, Reg::Rax);
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi);
        self.buf.lea_rip_label(Reg::Rdi, prefix);
        self.buf.call(self.write_stderr_helper);
        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
        self.buf.call(self.write_stderr_helper);
        self.buf.lea_rip_label(Reg::Rdi, nl);
        self.buf.call(self.write_stderr_helper);
        self.buf.mov_imm32(Reg::Rdi, 101);
        self.buf.call(self.exit_helper);

        let div0_msg = self.intern_string("division by zero");
        self.buf.bind(self.defect_div0);
        self.buf.lea_rip_label(Reg::Rdi, div0_msg);
        self.buf.jmp(self.defect_str_helper);

        let shift_msg = self.intern_string("negative shift amount");
        self.buf.bind(self.defect_shift);
        self.buf.lea_rip_label(Reg::Rdi, shift_msg);
        self.buf.jmp(self.defect_str_helper);

        let float_msg = self.intern_string("float out of range for Int");
        self.buf.bind(self.defect_float_range);
        self.buf.lea_rip_label(Reg::Rdi, float_msg);
        self.buf.jmp(self.defect_str_helper);

        let arr_msg = self.intern_string("array index out of range");
        self.buf.bind(self.defect_array_bounds);
        self.buf.lea_rip_label(Reg::Rdi, arr_msg);
        self.buf.jmp(self.defect_str_helper);

        // _em_alloc(rdi = byte_size) -> rax = 16-byte aligned RW memory (desc_flags = 0).
        // Falls straight through into `_em_alloc_rc(rdi = byte_size, rsi = desc_flags)`.
        self.buf.bind(self.alloc_helper);
        self.buf.mov_imm32(Reg::Rsi, 0);

        match self.runtime.core.allocator {
            AllocatorPolicy::NoHeap => {
                let no_heap_msg = self.intern_string("out of memory: runtime allocator is none");
                self.buf.bind(self.alloc_rc_helper);
                self.buf.lea_rip_label(Reg::Rdi, no_heap_msg);
                self.buf.jmp(self.defect_str_helper);
                self.buf.bind(self.free_helper);
                self.buf.ret();
            }
            AllocatorPolicy::FixedPoolRc { .. } | AllocatorPolicy::PerceusRc => {
                let is_fixed_pool = matches!(
                    self.runtime.core.allocator,
                    AllocatorPolicy::FixedPoolRc { .. }
                );
                let slab_bytes = self.slab_chunk_bytes();
                let oom_fixed_pool = self.buf.new_label();

                // _em_alloc_rc(rdi = byte_size, rsi = desc_flags) -> rax = 16-byte aligned payload ptr
                // with initialized negative-offset header `[rax - 16] = { rc: u32 = 1, aux: u32 = 0, desc: u64 }`.
                // Preserves rbx, rbp, r12, r13; updates r14 (arena_cur) and r15 (rt_state).
                self.buf.bind(self.alloc_rc_helper);
                let alloc_min_ok = self.buf.new_label();
                self.buf.cmp_r_imm32(true, Reg::Rdi, 16);
                self.buf.jcc(Cond::Ae, alloc_min_ok);
                self.buf.mov_imm32(Reg::Rdi, 16);
                self.buf.bind(alloc_min_ok);
                self.buf.mov_rr(Reg::R9, Reg::Rdi);
                self.buf.add_r_imm32_sized(true, Reg::R9, 31);
                self.buf.and_r_imm8(true, Reg::R9, -16); // r9 = total = align16(16 + max(size, 16))

                let alloc_huge = self.buf.new_label();
                let alloc_large_bin = self.buf.new_label();
                let alloc_have_bin = self.buf.new_label();
                let alloc_bump = self.buf.new_label();
                let alloc_refill = self.buf.new_label();
                let alloc_init = self.buf.new_label();

                self.buf.mov_imm32(Reg::Rax, 0x10_0000); // 1 MiB
                self.buf.cmp_rr(Reg::R9, Reg::Rax);
                self.buf.jcc(Cond::A, alloc_huge);

                self.buf.cmp_r_imm32(true, Reg::R9, 272);
                self.buf.jcc(Cond::A, alloc_large_bin);
                // Small bin 0..=15: exact 16-byte increments 32..=272.
                self.buf.mov_rr(Reg::R10, Reg::R9);
                self.buf.shr_imm(true, Reg::R10, 4);
                self.buf.sub_r_imm32_sized(true, Reg::R10, 2); // r10 = bin_idx
                self.buf.mov_rr(Reg::R11, Reg::R9); // r11 = block_size
                self.buf.jmp(alloc_have_bin);

                // Power-of-2 bin 16..=27: 512 B .. 1 MiB.
                self.buf.bind(alloc_large_bin);
                self.buf.mov_rr(Reg::Rcx, Reg::R9);
                self.buf.sub_r_imm32_sized(true, Reg::Rcx, 1);
                self.buf.bsr_rr(Reg::Rcx, Reg::Rcx);
                self.buf.add_r_imm32_sized(true, Reg::Rcx, 1); // pow = bsr(total - 1) + 1 in 9..=20
                self.buf.mov_rr(Reg::R10, Reg::Rcx);
                self.buf.add_r_imm32_sized(true, Reg::R10, 7); // bin_idx = pow + 7
                self.buf.mov_imm32(Reg::R11, 1);
                self.buf.shl_cl(true, Reg::R11); // block_size = 1 << pow

                self.buf.bind(alloc_have_bin);
                self.buf.test_rr(true, Reg::R15, Reg::R15);
                self.buf.jcc(Cond::E, alloc_refill);
                // Try LIFO free-list bin pop first.
                self.buf
                    .lea_rm_disp32(Reg::Rcx, Reg::R15, super::RT_STATE_BINS_OFF as i32);
                self.buf.mov_rm_indexed8(Reg::Rdx, Reg::Rcx, Reg::R10); // head
                self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
                self.buf.jcc(Cond::E, alloc_bump);
                self.buf.mov_rm_disp32(Reg::R8, Reg::Rdx, 0); // next
                self.buf.mov_mr_indexed8(Reg::Rcx, Reg::R10, Reg::R8);
                self.buf.mov_rr(Reg::Rcx, Reg::Rdx); // raw = head
                self.buf.jmp(alloc_init);

                // Try bump from current slab.
                self.buf.bind(alloc_bump);
                self.buf.mov_rr(Reg::Rcx, Reg::R14); // raw = arena_cur
                self.buf.mov_rr(Reg::Rdx, Reg::R14);
                self.buf.add_rr(Reg::Rdx, Reg::R11); // next_cur
                self.buf.mov_rm_disp32(Reg::R8, Reg::R15, 0); // arena_end
                self.buf.cmp_rr(Reg::Rdx, Reg::R8);
                self.buf.jcc(Cond::A, alloc_refill);
                self.buf.mov_rr(Reg::R14, Reg::Rdx);

                self.buf.bind(alloc_init);
                self.buf.mov_imm32(Reg::Rdx, 1);
                self.buf.mov_mr_disp32(Reg::Rcx, 0, Reg::Rdx); // rc = 1, aux = 0
                self.buf
                    .shl_imm(true, Reg::R10, super::DESC_BIN_SHIFT as u8);
                self.buf.or_rr(true, Reg::R10, Reg::Rsi);
                self.buf.mov_mr_disp32(Reg::Rcx, 8, Reg::R10);
                self.buf
                    .mov_rm_disp32(Reg::R8, Reg::R15, super::RT_STATE_LIVE_OFF as i32);
                self.buf.add_r_imm32_sized(true, Reg::R8, 1);
                self.buf
                    .mov_mr_disp32(Reg::R15, super::RT_STATE_LIVE_OFF as i32, Reg::R8);
                self.buf.lea_rm_disp32(Reg::Rax, Reg::Rcx, 16);
                self.buf.ret();

                // Slow path: refill OS slab (first chunk reserves initial 4 KiB as zeroed rt_state).
                self.buf.bind(alloc_refill);
                if is_fixed_pool {
                    self.buf.test_rr(true, Reg::R15, Reg::R15);
                    self.buf.jcc(Cond::Ne, oom_fixed_pool);
                }
                self.buf.push(Reg::Rbp);
                self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                self.buf.push(Reg::Rbx);
                self.buf.push(Reg::R12);
                self.buf.push(Reg::R13);
                self.buf.sub_rsp_imm32(8); // 3 regs(24) + 8 = 32 -> rsp%16==0
                self.buf.mov_rr(Reg::Rbx, Reg::R10); // bin_idx
                self.buf.mov_rr(Reg::R12, Reg::R11); // block_size
                self.buf.mov_rr(Reg::R13, Reg::Rsi); // desc_flags
                self.emit_os_mmap_imm(slab_bytes);
                let refill_has_state = self.buf.new_label();
                let refill_done_raw = self.buf.new_label();
                let refill_oom = self.buf.new_label();
                self.buf.test_rr(true, Reg::R15, Reg::R15);
                self.buf.jcc(Cond::Ne, refill_has_state);
                self.buf.mov_rr(Reg::R15, Reg::Rax); // rt_state = base
                self.buf
                    .lea_rm_disp32(Reg::Rcx, Reg::Rax, super::RT_STATE_INIT_SKIP as i32);
                self.buf.jmp(refill_done_raw);
                self.buf.bind(refill_has_state);
                self.buf.mov_rr(Reg::Rcx, Reg::Rax);
                self.buf.bind(refill_done_raw);
                self.buf.mov_rr(Reg::R14, Reg::Rcx);
                self.buf.add_rr(Reg::R14, Reg::R12); // arena_cur = raw + block_size
                self.buf
                    .lea_rm_disp32(Reg::Rdx, Reg::Rax, slab_bytes as i32);
                self.buf.mov_mr_disp32(Reg::R15, 0, Reg::Rdx); // arena_end = base + slab_bytes
                if is_fixed_pool {
                    self.buf.cmp_rr(Reg::R14, Reg::Rdx);
                    self.buf.jcc(Cond::A, refill_oom);
                }
                self.buf.mov_imm32(Reg::Rdx, 1);
                self.buf.mov_mr_disp32(Reg::Rcx, 0, Reg::Rdx);
                self.buf
                    .shl_imm(true, Reg::Rbx, super::DESC_BIN_SHIFT as u8);
                self.buf.or_rr(true, Reg::Rbx, Reg::R13);
                self.buf.mov_mr_disp32(Reg::Rcx, 8, Reg::Rbx);
                self.buf
                    .mov_rm_disp32(Reg::R8, Reg::R15, super::RT_STATE_LIVE_OFF as i32);
                self.buf.add_r_imm32_sized(true, Reg::R8, 1);
                self.buf
                    .mov_mr_disp32(Reg::R15, super::RT_STATE_LIVE_OFF as i32, Reg::R8);
                self.buf.lea_rm_disp32(Reg::Rax, Reg::Rcx, 16);
                self.buf.add_rsp_imm32(8);
                self.buf.pop(Reg::R13);
                self.buf.pop(Reg::R12);
                self.buf.pop(Reg::Rbx);
                self.buf.pop(Reg::Rbp);
                self.buf.ret();
                if is_fixed_pool {
                    self.buf.bind(refill_oom);
                    self.buf.add_rsp_imm32(8);
                    self.buf.pop(Reg::R13);
                    self.buf.pop(Reg::R12);
                    self.buf.pop(Reg::Rbx);
                    self.buf.pop(Reg::Rbp);
                    self.buf.jmp(oom_fixed_pool);
                }

                // Huge OS-mapped path (`total > 1 MiB`, `bin_idx = 63`).
                self.buf.bind(alloc_huge);
                if is_fixed_pool {
                    let fixed_oom_msg =
                        self.intern_string("out of memory: fixed pool limit exceeded");
                    self.buf.bind(oom_fixed_pool);
                    self.buf.lea_rip_label(Reg::Rdi, fixed_oom_msg);
                    self.buf.jmp(self.defect_str_helper);
                } else {
                    self.buf.push(Reg::Rbp);
                    self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                    self.buf.push(Reg::Rbx);
                    self.buf.push(Reg::R12);
                    self.buf.push(Reg::R13);
                    self.buf.sub_rsp_imm32(8); // 3 regs(24) + 8 = 32 -> rsp%16==0
                    self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // payload_bytes
                    self.buf.mov_rr(Reg::R12, Reg::Rsi); // desc_flags
                    let huge_has_state = self.buf.new_label();
                    self.buf.test_rr(true, Reg::R15, Reg::R15);
                    self.buf.jcc(Cond::Ne, huge_has_state);
                    self.emit_os_mmap_imm(slab_bytes);
                    self.buf.mov_rr(Reg::R15, Reg::Rax);
                    self.buf
                        .lea_rm_disp32(Reg::R14, Reg::Rax, super::RT_STATE_INIT_SKIP as i32);
                    self.buf
                        .lea_rm_disp32(Reg::Rdx, Reg::Rax, slab_bytes as i32);
                    self.buf.mov_mr_disp32(Reg::R15, 0, Reg::Rdx);
                    self.buf.bind(huge_has_state);
                    // chunk_size = align_up(32 + payload_bytes, 65536)
                    self.buf.lea_rm_disp32(Reg::R13, Reg::Rbx, 32);
                    self.buf.mov_imm64(Reg::Rax, 65535);
                    self.buf.add_rr(Reg::R13, Reg::Rax);
                    self.buf.mov_imm64(Reg::Rax, !0xFFFFu64);
                    self.buf.and_rr(true, Reg::R13, Reg::Rax);
                    self.emit_os_mmap_reg(Reg::R13);
                    self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R13); // chunk_size
                    self.buf.mov_imm32(Reg::Rdx, 0);
                    self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::Rdx);
                    self.buf.mov_imm32(Reg::Rdx, 1);
                    self.buf.mov_mr_disp32(Reg::Rax, 16, Reg::Rdx); // rc = 1, aux = 0
                    self.buf
                        .mov_imm64(Reg::Rcx, super::DESC_BIN_HUGE << super::DESC_BIN_SHIFT);
                    self.buf.or_rr(true, Reg::Rcx, Reg::R12);
                    self.buf.mov_mr_disp32(Reg::Rax, 24, Reg::Rcx); // desc
                    self.buf
                        .mov_rm_disp32(Reg::R8, Reg::R15, super::RT_STATE_LIVE_OFF as i32);
                    self.buf.add_r_imm32_sized(true, Reg::R8, 1);
                    self.buf
                        .mov_mr_disp32(Reg::R15, super::RT_STATE_LIVE_OFF as i32, Reg::R8);
                    self.buf.lea_rm_disp32(Reg::Rax, Reg::Rax, 32);
                    self.buf.add_rsp_imm32(8);
                    self.buf.pop(Reg::R13);
                    self.buf.pop(Reg::R12);
                    self.buf.pop(Reg::Rbx);
                    self.buf.pop(Reg::Rbp);
                    self.buf.ret();
                }

                // _em_free(rdi = obj_ptr whose rc just reached 0).
                // Strictly iterative intrusive worklist using `[cur - 16]` as next pointer.
                // Preserves rbx, rbp, r12, r13, r14, r15.
                // Slots: [rbp-32]=ext_desc_ptr, [rbp-40]=n_words, [rbp-48]=word_idx, [rbp-56]=mask, [rbp-64]=base_slot.
                self.buf.bind(self.free_helper);
                self.buf.push(Reg::Rbp);
                self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                self.buf.push(Reg::Rbx);
                self.buf.push(Reg::R12);
                self.buf.push(Reg::R13);
                self.buf.sub_rsp_imm32(40); // 3 regs(24) + 40 = 64 -> rsp%16==0
                self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // worklist = obj
                self.buf.mov_imm32(Reg::Rax, 0);
                self.buf.mov_mr_disp32(Reg::Rbx, -16, Reg::Rax); // next = NULL

                let fr_outer = self.buf.new_label();
                let fr_done = self.buf.new_label();
                let fr_not_arr = self.buf.new_label();
                let fr_arr_lp = self.buf.new_label();
                let fr_reclaim = self.buf.new_label();
                let fr_inline = self.buf.new_label();
                let fr_ext_outer = self.buf.new_label();
                let fr_ext_inner = self.buf.new_label();
                let fr_ext_next = self.buf.new_label();
                let fr_inl_lp = self.buf.new_label();
                let fr_huge = self.buf.new_label();

                self.buf.bind(fr_outer);
                self.buf.test_rr(true, Reg::Rbx, Reg::Rbx);
                self.buf.jcc(Cond::E, fr_done);
                self.buf.mov_rr(Reg::R12, Reg::Rbx); // cur
                self.buf.mov_rm_disp32(Reg::Rbx, Reg::R12, -16); // worklist = cur->next
                // live_count--
                self.buf
                    .mov_rm_disp32(Reg::Rax, Reg::R15, super::RT_STATE_LIVE_OFF as i32);
                self.buf.sub_r_imm32_sized(true, Reg::Rax, 1);
                self.buf
                    .mov_mr_disp32(Reg::R15, super::RT_STATE_LIVE_OFF as i32, Reg::Rax);
                self.buf.mov_rm_disp32(Reg::R13, Reg::R12, -8); // desc
                self.emit_m7_free_evidence_check(Reg::R12, Reg::Rbx, fr_reclaim);

                // Check bit 63 (is_ref_array).
                self.buf.mov_rr(Reg::Rax, Reg::R13);
                self.buf.shr_imm(true, Reg::Rax, 63);
                self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                self.buf.jcc(Cond::E, fr_not_arr);
                self.buf.mov_rm_disp32(Reg::R8, Reg::R12, 0); // len
                self.buf.mov_imm32(Reg::Rcx, 1);
                self.buf.bind(fr_arr_lp);
                self.buf.cmp_rr(Reg::Rcx, Reg::R8);
                self.buf.jcc(Cond::G, fr_reclaim);
                self.buf.mov_rr(Reg::Rsi, Reg::R12);
                self.buf.mov_rm_indexed8(Reg::Rdi, Reg::Rsi, Reg::Rcx); // child
                self.emit_free_push_child(Reg::Rdi, Reg::Rbx);
                self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
                self.buf.jmp(fr_arr_lp);

                // Check bit 62 (is_ext_desc).
                self.buf.bind(fr_not_arr);
                self.buf.mov_rr(Reg::Rax, Reg::R13);
                self.buf.shr_imm(true, Reg::Rax, 62);
                self.buf.and_r_imm8(true, Reg::Rax, 1);
                self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                self.buf.jcc(Cond::E, fr_inline);
                self.buf.mov_imm64(Reg::Rax, super::DESC_MASK_BITS);
                self.buf.and_rr(true, Reg::Rax, Reg::R13);
                self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax); // ext_desc_ptr
                self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, 0);
                self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rcx); // n_words
                self.buf.mov_imm32(Reg::Rcx, 0);
                self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rcx); // word_idx = 0
                self.buf.bind(fr_ext_outer);
                self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -48);
                self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -40);
                self.buf.cmp_rr(Reg::Rcx, Reg::Rdx);
                self.buf.jcc(Cond::Ae, fr_reclaim);
                self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rbp, -32);
                self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rsi, 8);
                self.buf.mov_rm_indexed8(Reg::Rax, Reg::Rsi, Reg::Rcx); // mask
                self.buf.mov_mr_disp32(Reg::Rbp, -56, Reg::Rax);
                self.buf.shl_imm(true, Reg::Rcx, 6);
                self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rcx); // base_slot
                self.buf.bind(fr_ext_inner);
                self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -56);
                self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                self.buf.jcc(Cond::E, fr_ext_next);
                self.buf.bsf_rr(Reg::Rcx, Reg::Rax); // bit
                self.buf.mov_rr(Reg::Rdx, Reg::Rax);
                self.buf.sub_r_imm32_sized(true, Reg::Rdx, 1);
                self.buf.and_rr(true, Reg::Rax, Reg::Rdx);
                self.buf.mov_mr_disp32(Reg::Rbp, -56, Reg::Rax);
                self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -64);
                self.buf.add_rr(Reg::Rcx, Reg::Rdx); // slot
                self.buf.mov_rr(Reg::Rsi, Reg::R12);
                self.buf.mov_rm_indexed8(Reg::Rdi, Reg::Rsi, Reg::Rcx);
                self.emit_free_push_child(Reg::Rdi, Reg::Rbx);
                self.buf.jmp(fr_ext_inner);
                self.buf.bind(fr_ext_next);
                self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -48);
                self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
                self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rcx);
                self.buf.jmp(fr_ext_outer);

                // Inline 56-bit ref-mask.
                self.buf.bind(fr_inline);
                self.buf.mov_imm64(Reg::Rax, super::DESC_MASK_BITS);
                self.buf.and_rr(true, Reg::Rax, Reg::R13);
                self.buf.bind(fr_inl_lp);
                self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                self.buf.jcc(Cond::E, fr_reclaim);
                self.buf.bsf_rr(Reg::Rcx, Reg::Rax); // slot
                self.buf.mov_rr(Reg::Rdx, Reg::Rax);
                self.buf.sub_r_imm32_sized(true, Reg::Rdx, 1);
                self.buf.and_rr(true, Reg::Rax, Reg::Rdx);
                self.buf.mov_rr(Reg::Rsi, Reg::R12);
                self.buf.mov_rm_indexed8(Reg::Rdi, Reg::Rsi, Reg::Rcx);
                self.emit_free_push_child(Reg::Rdi, Reg::Rbx);
                self.buf.jmp(fr_inl_lp);

                // Reclaim block (`bin = (desc >> 56) & 0x3F`).
                self.buf.bind(fr_reclaim);
                self.buf.mov_rr(Reg::Rcx, Reg::R13);
                self.buf
                    .shr_imm(true, Reg::Rcx, super::DESC_BIN_SHIFT as u8);
                self.buf.and_r_imm8(true, Reg::Rcx, 0x3F);
                self.buf
                    .cmp_r_imm32(true, Reg::Rcx, super::DESC_BIN_HUGE as i32);
                self.buf.jcc(Cond::E, fr_huge);
                self.buf.lea_rm_disp32(Reg::Rdx, Reg::R12, -16); // raw
                self.buf
                    .lea_rm_disp32(Reg::Rsi, Reg::R15, super::RT_STATE_BINS_OFF as i32);
                self.buf.mov_rm_indexed8(Reg::R8, Reg::Rsi, Reg::Rcx); // old head
                self.buf.mov_mr_disp32(Reg::Rdx, 0, Reg::R8);
                self.buf.mov_mr_indexed8(Reg::Rsi, Reg::Rcx, Reg::Rdx);
                self.buf.jmp(fr_outer);

                // Huge allocation: munmap(cur - 32, [cur - 32]) / VirtualFree(cur - 32, 0, MEM_RELEASE).
                self.buf.bind(fr_huge);
                self.buf.lea_rm_disp32(Reg::Rdi, Reg::R12, -32);
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rdi, 0);
                        self.buf.mov_imm32(Reg::Rax, 11); // SYS_munmap
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        self.buf.sub_rsp_imm32(32);
                        self.buf.mov_rr(Reg::Rcx, Reg::Rdi); // lpAddress
                        self.buf.mov_imm32(Reg::Rdx, 0); // dwSize = 0
                        self.buf.mov_imm32(Reg::R8, 0x8000); // MEM_RELEASE
                        self.emit_win_iat_call(IAT_VIRTUAL_FREE);
                        self.buf.add_rsp_imm32(32);
                    }
                    Platform::MacOsArm64
                    | Platform::LinuxAarch64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => {
                        unreachable!("x86_64 emitter only handles x86_64 platforms")
                    }
                }
                self.buf.jmp(fr_outer);

                self.buf.bind(fr_done);
                self.buf.add_rsp_imm32(40);
                self.buf.pop(Reg::R13);
                self.buf.pop(Reg::R12);
                self.buf.pop(Reg::Rbx);
                self.buf.pop(Reg::Rbp);
                self.buf.ret();
            }
        }

        // _em_uint_to_str(rdi = unsigned u64) / _em_int_to_str(rdi = signed i64) -> rax = string_obj_ptr
        let fmt_int_common = self.buf.new_label();
        self.buf.bind(self.uint_to_str_helper);
        self.buf.mov_imm32(Reg::Rsi, 0); // is_signed = 0
        self.buf.jmp(fmt_int_common);

        self.buf.bind(self.int_to_str_helper);
        self.buf.mov_imm32(Reg::Rsi, 1); // is_signed = 1
        self.buf.bind(fmt_int_common);
        // Fast frameless int/uint formatter: ZERO callee-saved pushes, magic-multiply `/10` for
        // all `n <= u32::MAX` (10x faster than 64-bit hardware `div`), inline 32B bump alloc,
        // and unrolled 3-qword copy! Stack [rsp+0..48] = scratch, [rsp+48..64] = slow-alloc save.
        self.buf.sub_rsp_imm32(72); // after `call` (rsp%16==8), -72 -> rsp%16==0!
        self.buf.lea_rm_disp32(Reg::R9, Reg::Rsp, 24);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.mov_mr8_disp0(Reg::R9, Reg::Rdx); // NUL terminator at [rsp+24]
        self.buf.mov_imm32(Reg::R11, 0); // len = 0
        self.buf.mov_rr(Reg::Rax, Reg::Rdi); // n
        self.buf.mov_imm32(Reg::R10, 0); // is_neg = 0
        let non_neg = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rsi, Reg::Rsi);
        self.buf.jcc(Cond::E, non_neg);
        self.buf.cmp_r_imm32(true, Reg::Rax, 0);
        self.buf.jcc(Cond::Ge, non_neg);
        self.buf.mov_imm32(Reg::R10, 1);
        self.buf.neg_r(true, Reg::Rax);
        self.buf.bind(non_neg);

        // If `n > u32::MAX` (large Int64/UInt64), peel upper digits with 64-bit `div` until <= u32::MAX.
        let fast_u32_init = self.buf.new_label();
        self.buf.mov_rr(Reg::Rcx, Reg::Rax);
        self.buf.shr_imm(true, Reg::Rcx, 32);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::E, fast_u32_init);
        self.buf.mov_imm32(Reg::Rcx, 10);
        let big_loop = self.buf.new_label();
        self.buf.bind(big_loop);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::Rcx);
        self.buf.add_r_imm32_sized(false, Reg::Rdx, b'0' as i32);
        self.buf.sub_r_imm32_sized(true, Reg::R9, 1);
        self.buf.mov_mr8_disp0(Reg::R9, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R11, 1);
        self.buf.mov_rr(Reg::Rdx, Reg::Rax);
        self.buf.shr_imm(true, Reg::Rdx, 32);
        self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
        self.buf.jcc(Cond::Ne, big_loop);

        // Exact unsigned magic `/ 10` for all `0 <= n <= u32::MAX`: `q = (n * 0xCCCCCCCD) >> 35`.
        self.buf.bind(fast_u32_init);
        self.buf.mov_imm64(Reg::R8, 0x0000_0000_CCCC_CCCD);
        let fast_dig = self.buf.new_label();
        self.buf.bind(fast_dig);
        self.buf.mov_rr(Reg::Rdx, Reg::Rax); // save n
        self.buf.imul_rr(Reg::Rax, Reg::R8);
        self.buf.shr_imm(true, Reg::Rax, 35); // rax = q = n / 10
        self.buf.mov_rr(Reg::Rcx, Reg::Rax);
        self.buf.shl_imm(true, Reg::Rcx, 2);
        self.buf.add_rr(Reg::Rcx, Reg::Rax);
        self.buf.add_rr(Reg::Rcx, Reg::Rcx); // rcx = q * 10
        self.buf.sub_rr(Reg::Rdx, Reg::Rcx); // rdx = rem (0..9)
        self.buf.add_r_imm32_sized(false, Reg::Rdx, b'0' as i32);
        self.buf.sub_r_imm32_sized(true, Reg::R9, 1);
        self.buf.mov_mr8_disp0(Reg::R9, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R11, 1);
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::Ne, fast_dig);

        let no_minus = self.buf.new_label();
        self.buf.test_rr(true, Reg::R10, Reg::R10);
        self.buf.jcc(Cond::E, no_minus);
        self.buf.mov_imm32(Reg::Rdx, b'-' as u32);
        self.buf.sub_r_imm32_sized(true, Reg::R9, 1);
        self.buf.mov_mr8_disp0(Reg::R9, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R11, 1);
        self.buf.bind(no_minus);

        // Allocate 32-byte RC string object via `_em_alloc` (uses LIFO bin 1 / slab).
        self.buf.mov_mr_disp32(Reg::Rsp, 48, Reg::R9);
        self.buf.mov_mr_disp32(Reg::Rsp, 56, Reg::R11);
        self.buf.mov_imm32(Reg::Rdi, 32);
        self.buf.call(self.alloc_helper);
        self.buf.mov_rm_disp32(Reg::R9, Reg::Rsp, 48);
        self.buf.mov_rm_disp32(Reg::R11, Reg::Rsp, 56);

        // Store len and unrolled 24-byte copy (zero loop, includes trailing NUL!).
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R11);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R9, 0);
        self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::Rcx);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R9, 8);
        self.buf.mov_mr_disp32(Reg::Rax, 16, Reg::Rcx);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R9, 16);
        self.buf.mov_mr_disp32(Reg::Rax, 24, Reg::Rcx);
        self.buf.add_rsp_imm32(72);
        self.buf.ret();

        // _em_concat2(rdi = str_a, rsi = str_b) -> rax = new string_obj_ptr
        // Note: R14/R15 are reserved globally for the bump-pointer arena; use stack slot [rbp-32].
        self.buf.bind(self.concat2_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp%16==0!
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // a
        self.buf.mov_rr(Reg::R12, Reg::Rsi); // b
        self.buf.mov_rm_disp32(Reg::R13, Reg::Rbx, 0); // len_a
        self.buf.mov_rm_disp32(Reg::Rax, Reg::R12, 0); // len_b
        self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax);
        self.buf.mov_rr(Reg::Rdi, Reg::R13);
        self.buf.add_rr(Reg::Rdi, Reg::Rax);
        self.buf.add_r_imm32(Reg::Rdi, 16);
        self.buf.call(self.alloc_helper);
        // rax = out
        self.buf.mov_rm_disp32(Reg::R8, Reg::Rbp, -32); // len_b
        self.buf.mov_rr(Reg::Rcx, Reg::R13);
        self.buf.add_rr(Reg::Rcx, Reg::R8);
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
        // Copy a -> out + 8 (8-byte word loop + byte tail)
        self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rax, 8);
        self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rbx, 8);
        self.buf.mov_rr(Reg::Rcx, Reg::R13);
        let c1_w8 = self.buf.new_label();
        let c1_b1 = self.buf.new_label();
        let c1_end = self.buf.new_label();
        self.buf.bind(c1_w8);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 8);
        self.buf.jcc(Cond::L, c1_b1);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rsi, 0);
        self.buf.mov_mr_disp32(Reg::Rdi, 0, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rsi, 8);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 8);
        self.buf.sub_r_imm32_sized(true, Reg::Rcx, 8);
        self.buf.jmp(c1_w8);
        self.buf.bind(c1_b1);
        self.buf.mov_imm32(Reg::R11, 0);
        let c1_blp = self.buf.new_label();
        self.buf.bind(c1_blp);
        self.buf.cmp_rr(Reg::R11, Reg::Rcx);
        self.buf.jcc(Cond::Ge, c1_end);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::R11);
        self.buf.mov_mr8_indexed(Reg::Rdi, Reg::R11, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R11, 1);
        self.buf.jmp(c1_blp);
        self.buf.bind(c1_end);
        self.buf.add_rr(Reg::Rdi, Reg::Rcx);
        // Copy b -> out + 8 + len_a (8-byte word loop + byte tail)
        self.buf.lea_rm_disp32(Reg::Rsi, Reg::R12, 8);
        self.buf.mov_rr(Reg::Rcx, Reg::R8);
        let c2_w8 = self.buf.new_label();
        let c2_b1 = self.buf.new_label();
        let c2_end = self.buf.new_label();
        self.buf.bind(c2_w8);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 8);
        self.buf.jcc(Cond::L, c2_b1);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rsi, 0);
        self.buf.mov_mr_disp32(Reg::Rdi, 0, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rsi, 8);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 8);
        self.buf.sub_r_imm32_sized(true, Reg::Rcx, 8);
        self.buf.jmp(c2_w8);
        self.buf.bind(c2_b1);
        self.buf.mov_imm32(Reg::R11, 0);
        let c2_blp = self.buf.new_label();
        self.buf.bind(c2_blp);
        self.buf.cmp_rr(Reg::R11, Reg::Rcx);
        self.buf.jcc(Cond::Ge, c2_end);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::R11);
        self.buf.mov_mr8_indexed(Reg::Rdi, Reg::R11, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R11, 1);
        self.buf.jmp(c2_blp);
        self.buf.bind(c2_end);
        self.buf.add_rsp_imm32(24);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        // _em_concat_n(rdi = *const *const String, rsi = count) -> rax = new string_obj_ptr
        // One-shot allocation + single-pass copy for N-part string interpolation (O(N), not O(N^2)!).
        self.buf.bind(self.concat_n_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(8); // 3 regs(24) + 8 = 32 -> rsp%16==0!
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // parts array ptr
        self.buf.mov_rr(Reg::R12, Reg::Rsi); // count
        self.buf.mov_imm32(Reg::R13, 0); // total_bytes
        self.buf.mov_imm32(Reg::Rcx, 0);
        let cn_p1 = self.buf.new_label();
        let cn_p1_done = self.buf.new_label();
        self.buf.bind(cn_p1);
        self.buf.cmp_rr(Reg::Rcx, Reg::R12);
        self.buf.jcc(Cond::Ge, cn_p1_done);
        self.buf.mov_rm_indexed8(Reg::Rdx, Reg::Rbx, Reg::Rcx);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rdx, 0);
        self.buf.add_rr(Reg::R13, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(cn_p1);
        self.buf.bind(cn_p1_done);
        self.buf.mov_rr(Reg::Rdi, Reg::R13);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 16);
        self.buf.call(self.alloc_helper); // rax = out
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R13);
        self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rax, 8); // dst byte cursor
        self.buf.mov_imm32(Reg::R9, 0); // part idx
        let cn_p2 = self.buf.new_label();
        let cn_p2_done = self.buf.new_label();
        self.buf.bind(cn_p2);
        self.buf.cmp_rr(Reg::R9, Reg::R12);
        self.buf.jcc(Cond::Ge, cn_p2_done);
        self.buf.mov_rm_indexed8(Reg::R10, Reg::Rbx, Reg::R9);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R10, 0); // part.len
        self.buf.lea_rm_disp32(Reg::Rsi, Reg::R10, 8); // part.bytes
        let cn_w8 = self.buf.new_label();
        let cn_b1 = self.buf.new_label();
        let cn_pdone = self.buf.new_label();
        self.buf.bind(cn_w8);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 8);
        self.buf.jcc(Cond::L, cn_b1);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rsi, 0);
        self.buf.mov_mr_disp32(Reg::Rdi, 0, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rsi, 8);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 8);
        self.buf.sub_r_imm32_sized(true, Reg::Rcx, 8);
        self.buf.jmp(cn_w8);
        self.buf.bind(cn_b1);
        self.buf.mov_imm32(Reg::R11, 0);
        let cn_blp = self.buf.new_label();
        self.buf.bind(cn_blp);
        self.buf.cmp_rr(Reg::R11, Reg::Rcx);
        self.buf.jcc(Cond::Ge, cn_pdone);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::R11);
        self.buf.mov_mr8_indexed(Reg::Rdi, Reg::R11, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R11, 1);
        self.buf.jmp(cn_blp);
        self.buf.bind(cn_pdone);
        self.buf.add_rr(Reg::Rdi, Reg::Rcx);
        self.buf.add_r_imm32_sized(true, Reg::R9, 1);
        self.buf.jmp(cn_p2);
        self.buf.bind(cn_p2_done);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_rsp_imm32(8);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        // Static rodata Option::None object (16-byte zeroed RC header, payload [tag = 1u64])
        let option_none = self.intern_static_ctor(1);

        // _em_string_join(rdi = List[String], rsi = sep_str) -> rax = String
        self.buf.bind(self.string_join_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(8); // 3 regs(24) + 8 = 32 -> rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // parts
        self.buf.mov_rr(Reg::R12, Reg::Rsi); // sep
        self.buf.mov_imm32(Reg::R13, 0); // total_bytes
        self.buf.mov_imm32(Reg::R8, 0); // count (live only before alloc_helper)
        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
        let sj_p1 = self.buf.new_label();
        let sj_p1_done = self.buf.new_label();
        self.buf.bind(sj_p1);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::E, sj_p1_done);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rcx, 0); // part str
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rdx, 0); // part len
        self.buf.add_rr(Reg::R13, Reg::Rdx);
        self.buf.add_r_imm32(Reg::R8, 1);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rcx, 8);
        self.buf.jmp(sj_p1);
        self.buf.bind(sj_p1_done);
        let sj_no_sep = self.buf.new_label();
        self.buf.cmp_r_imm32(true, Reg::R8, 1);
        self.buf.jcc(Cond::Le, sj_no_sep);
        self.buf.mov_rr(Reg::Rax, Reg::R8);
        self.buf.sub_r_imm32(Reg::Rax, 1);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::R12, 0); // sep.len
        self.buf.imul_rr(Reg::Rax, Reg::Rdx);
        self.buf.add_rr(Reg::R13, Reg::Rax);
        self.buf.bind(sj_no_sep);
        self.buf.mov_rr(Reg::Rdi, Reg::R13);
        self.buf.add_r_imm32(Reg::Rdi, 16);
        self.buf.call(self.alloc_helper); // rax = out
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R13);
        // Copy pass: r8 = parts cursor, rdi = dst byte ptr, r9 = index
        self.buf.mov_rr(Reg::R8, Reg::Rbx);
        self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rax, 8);
        self.buf.mov_imm32(Reg::R9, 0);
        let sj_p2 = self.buf.new_label();
        let sj_p2_done = self.buf.new_label();
        self.buf.bind(sj_p2);
        self.buf.test_rr(true, Reg::R8, Reg::R8);
        self.buf.jcc(Cond::E, sj_p2_done);
        let sj_skip_sep = self.buf.new_label();
        self.buf.test_rr(true, Reg::R9, Reg::R9);
        self.buf.jcc(Cond::E, sj_skip_sep);
        self.buf.mov_rm_disp32(Reg::R10, Reg::R12, 0); // sep.len
        self.buf.lea_rm_disp32(Reg::Rsi, Reg::R12, 8); // sep.bytes
        let sj_sep_multi = self.buf.new_label();
        self.buf.cmp_r_imm32(true, Reg::R10, 1);
        self.buf.jcc(Cond::Ne, sj_sep_multi);
        // Fast path for 1-byte separator (e.g. `"\n"`, `","`): 3 insns, zero loop!
        self.buf.mov_imm32(Reg::Rcx, 0);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.jmp(sj_skip_sep);
        self.buf.bind(sj_sep_multi);
        self.buf.mov_imm32(Reg::Rcx, 0);
        let sj_sep_cp = self.buf.new_label();
        let sj_sep_done = self.buf.new_label();
        self.buf.bind(sj_sep_cp);
        self.buf.cmp_rr(Reg::Rcx, Reg::R10);
        self.buf.jcc(Cond::Ge, sj_sep_done);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
        self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(sj_sep_cp);
        self.buf.bind(sj_sep_done);
        self.buf.add_rr(Reg::Rdi, Reg::R10);
        self.buf.bind(sj_skip_sep);
        // Copy part bytes (8-byte word loop + byte tail)
        self.buf.mov_rm_disp32(Reg::R11, Reg::R8, 0); // part str
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R11, 0); // part.len
        self.buf.lea_rm_disp32(Reg::Rsi, Reg::R11, 8); // part.bytes
        let sj_part_w8 = self.buf.new_label();
        let sj_part_b1 = self.buf.new_label();
        let sj_part_done = self.buf.new_label();
        self.buf.bind(sj_part_w8);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 8);
        self.buf.jcc(Cond::L, sj_part_b1);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rsi, 0);
        self.buf.mov_mr_disp32(Reg::Rdi, 0, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rsi, 8);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 8);
        self.buf.sub_r_imm32_sized(true, Reg::Rcx, 8);
        self.buf.jmp(sj_part_w8);
        self.buf.bind(sj_part_b1);
        self.buf.mov_imm32(Reg::R11, 0);
        let sj_part_cp = self.buf.new_label();
        self.buf.bind(sj_part_cp);
        self.buf.cmp_rr(Reg::R11, Reg::Rcx);
        self.buf.jcc(Cond::Ge, sj_part_done);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::R11);
        self.buf.mov_mr8_indexed(Reg::Rdi, Reg::R11, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R11, 1);
        self.buf.jmp(sj_part_cp);
        self.buf.bind(sj_part_done);
        self.buf.add_rr(Reg::Rdi, Reg::Rcx);
        self.buf.add_r_imm32(Reg::R9, 1);
        self.buf.mov_rm_disp32(Reg::R8, Reg::R8, 8);
        self.buf.jmp(sj_p2);
        self.buf.bind(sj_p2_done);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_rsp_imm32(8);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        if self.runtime.core.allocator != AllocatorPolicy::NoHeap {
            // _em_array_from_list(rdi = List[A], rsi = is_ref_elem) -> rax = Array[A] ([u64 len, elem_0..])
            self.buf.bind(self.array_from_list_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(8); // 3 regs(24) + 8 = 32 -> rsp%16==0
            self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // list
            self.buf.mov_rr(Reg::R13, Reg::Rsi); // is_ref
            self.buf.mov_imm32(Reg::R12, 0); // len
            self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
            let afl_cnt = self.buf.new_label();
            let afl_cnt_done = self.buf.new_label();
            self.buf.bind(afl_cnt);
            self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
            self.buf.jcc(Cond::E, afl_cnt_done);
            self.buf.add_r_imm32(Reg::R12, 1);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rcx, 8);
            self.buf.jmp(afl_cnt);
            self.buf.bind(afl_cnt_done);
            self.buf.mov_rr(Reg::Rdi, Reg::R12);
            self.buf.add_r_imm32(Reg::Rdi, 1);
            self.buf.shl_imm(true, Reg::Rdi, 3);
            self.buf.mov_rr(Reg::Rsi, Reg::R13);
            self.buf.shl_imm(true, Reg::Rsi, 63); // DESC_REF_ARRAY if is_ref != 0
            self.buf.call(self.alloc_rc_helper); // rax = arr
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R12);
            self.buf.mov_rr(Reg::Rsi, Reg::Rbx);
            self.buf.mov_imm32(Reg::Rdx, 1);
            let afl_cp = self.buf.new_label();
            let afl_no_dup = self.buf.new_label();
            let afl_cp_done = self.buf.new_label();
            self.buf.bind(afl_cp);
            self.buf.test_rr(true, Reg::Rsi, Reg::Rsi);
            self.buf.jcc(Cond::E, afl_cp_done);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rsi, 0);
            self.buf.test_rr(true, Reg::R13, Reg::R13);
            self.buf.jcc(Cond::E, afl_no_dup);
            self.emit_inline_dup(Reg::R8);
            self.buf.bind(afl_no_dup);
            self.buf.mov_mr_indexed8(Reg::Rax, Reg::Rdx, Reg::R8);
            self.buf.add_r_imm32(Reg::Rdx, 1);
            self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rsi, 8);
            self.buf.jmp(afl_cp);
            self.buf.bind(afl_cp_done);
            self.buf.add_rsp_imm32(8);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();

            // _em_array_to_list(rdi = Array[A]) -> rax = List[A]
            self.buf.bind(self.array_to_list_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp%16==0
            self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // arr
            self.buf.mov_rm_disp32(Reg::R12, Reg::Rbx, 0); // idx = len
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbx, -8);
            self.buf.shr_imm(true, Reg::Rax, 63);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax); // is_ref
            self.buf.mov_imm32(Reg::R13, 0); // list = NULL
            let atl_lp = self.buf.new_label();
            let atl_no_dup = self.buf.new_label();
            let atl_done = self.buf.new_label();
            self.buf.bind(atl_lp);
            self.buf.test_rr(true, Reg::R12, Reg::R12);
            self.buf.jcc(Cond::E, atl_done);
            self.buf.mov_imm32(Reg::Rdi, 16);
            self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rbp, -32);
            self.buf.mov_imm32(Reg::Rcx, 2);
            self.buf.or_rr(true, Reg::Rsi, Reg::Rcx); // ref_mask = 0b10 | is_ref
            self.buf.call(self.alloc_rc_helper);
            self.buf.mov_rm_indexed8(Reg::Rdx, Reg::Rbx, Reg::R12);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rbp, -32);
            self.buf.test_rr(true, Reg::R8, Reg::R8);
            self.buf.jcc(Cond::E, atl_no_dup);
            self.emit_inline_dup(Reg::Rdx);
            self.buf.bind(atl_no_dup);
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rdx);
            self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::R13);
            self.buf.mov_rr(Reg::R13, Reg::Rax);
            self.buf.sub_r_imm32(Reg::R12, 1);
            self.buf.jmp(atl_lp);
            self.buf.bind(atl_done);
            self.buf.mov_rr(Reg::Rax, Reg::R13);
            self.buf.add_rsp_imm32(24);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();

            // _em_array_get(rdi = Array[A], rsi = i32 index) -> rax = Option[A]
            self.buf.bind(self.array_get_helper);
            self.buf.movsxd(Reg::Rsi, Reg::Rsi);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rdi, 0); // len
            let ag_oob = self.buf.new_label();
            let ag_no_dup = self.buf.new_label();
            self.buf.cmp_rr(Reg::Rsi, Reg::Rcx);
            self.buf.jcc(Cond::Ae, ag_oob); // unsigned >= catches < 0 and >= len
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12); // 2 regs -> rsp%16==0
            self.buf.mov_rm_disp32(Reg::R12, Reg::Rdi, -8);
            self.buf.shr_imm(true, Reg::R12, 63); // is_ref
            self.buf.add_r_imm32(Reg::Rsi, 1);
            self.buf.mov_rm_indexed8(Reg::Rbx, Reg::Rdi, Reg::Rsi); // elem
            self.buf.test_rr(true, Reg::R12, Reg::R12);
            self.buf.jcc(Cond::E, ag_no_dup);
            self.emit_inline_dup(Reg::Rbx);
            self.buf.bind(ag_no_dup);
            self.buf.mov_imm32(Reg::Rdi, 16);
            self.buf.mov_rr(Reg::Rsi, Reg::R12);
            self.buf.shl_imm(true, Reg::Rsi, 1); // ref_mask = is_ref << 1
            self.buf.call(self.alloc_rc_helper);
            self.buf.mov_imm32(Reg::Rcx, 0); // Some tag = 0
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
            self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::Rbx);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
            self.buf.bind(ag_oob);
            self.buf.lea_rip_label(Reg::Rax, option_none);
            self.buf.ret();

            // _em_array_set(rdi = owned Array[A], rsi = i32 index, rdx = borrowed value) -> rax = Array[A]
            // Unique fast path (`rc == 1`): writes in place in O(1) without allocating!
            // Slots: [rbp-32]=is_ref, [rbp-40]=len, [rbp-48]=slot/new_arr.
            self.buf.bind(self.array_set_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp%16==0
            self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // old arr (owned!)
            self.buf.movsxd(Reg::R12, Reg::Rsi); // index
            self.buf.mov_rr(Reg::R13, Reg::Rdx); // value (borrowed)
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbx, 0); // len
            let aset_in_bounds = self.buf.new_label();
            self.buf.cmp_rr(Reg::R12, Reg::Rcx);
            self.buf.jcc(Cond::B, aset_in_bounds);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rcx);
            self.emit_inline_drop(Reg::Rbx);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -40);
            self.emit_m7_array_set_oob();

            self.buf.bind(aset_in_bounds);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rcx); // len
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbx, -8);
            self.buf.shr_imm(true, Reg::Rax, 63);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax); // is_ref
            self.buf.mov_rm32_disp32(Reg::Rdx, Reg::Rbx, -16); // rc
            let aset_copy = self.buf.new_label();
            let aset_inplace_val = self.buf.new_label();
            let aset_done = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::Rdx, 1);
            self.buf.jcc(Cond::Ne, aset_copy);

            // Unique in-place mutation (`rc == 1`).
            self.buf.lea_rm_disp32(Reg::R8, Reg::R12, 1); // slot = idx + 1
            self.buf.test_rr(true, Reg::Rax, Reg::Rax);
            self.buf.jcc(Cond::E, aset_inplace_val);
            // Dup new value BEFORE dropping old slot so self-aliasing (`a[i] = a[i]`) stays live.
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::R8);
            self.emit_inline_dup(Reg::R13);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rbp, -48);
            self.buf.mov_rm_indexed8(Reg::Rdi, Reg::Rbx, Reg::R8); // old elem
            self.buf.mov_mr_indexed8(Reg::Rbx, Reg::R8, Reg::R13);
            self.emit_inline_drop(Reg::Rdi);
            self.buf.mov_rr(Reg::Rax, Reg::Rbx);
            self.buf.jmp(aset_done);

            self.buf.bind(aset_inplace_val);
            self.buf.mov_mr_indexed8(Reg::Rbx, Reg::R8, Reg::R13);
            self.buf.mov_rr(Reg::Rax, Reg::Rbx);
            self.buf.jmp(aset_done);

            // Shared COW copy (`rc != 1`).
            self.buf.bind(aset_copy);
            self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -40);
            self.buf.add_r_imm32(Reg::Rdi, 1);
            self.buf.shl_imm(true, Reg::Rdi, 3);
            self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rbp, -32);
            self.buf.shl_imm(true, Reg::Rsi, 63);
            self.buf.call(self.alloc_rc_helper); // rax = new arr
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rbp, -40); // len
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R8);
            self.buf.lea_rm_disp32(Reg::R9, Reg::R12, 1); // target slot = idx + 1
            self.buf.mov_rm_disp32(Reg::R10, Reg::Rbp, -32); // is_ref
            self.buf.mov_imm32(Reg::R11, 1); // slot = 1
            let aset_cp = self.buf.new_label();
            let aset_cp_no_dup = self.buf.new_label();
            let aset_cp_next = self.buf.new_label();
            let aset_cp_done = self.buf.new_label();
            let aset_val_store = self.buf.new_label();
            self.buf.bind(aset_cp);
            self.buf.cmp_rr(Reg::R11, Reg::R8);
            self.buf.jcc(Cond::G, aset_cp_done);
            self.buf.cmp_rr(Reg::R11, Reg::R9);
            self.buf.jcc(Cond::E, aset_cp_next);
            self.buf.mov_rm_indexed8(Reg::Rsi, Reg::Rbx, Reg::R11);
            self.buf.test_rr(true, Reg::R10, Reg::R10);
            self.buf.jcc(Cond::E, aset_cp_no_dup);
            self.emit_inline_dup(Reg::Rsi);
            self.buf.bind(aset_cp_no_dup);
            self.buf.mov_mr_indexed8(Reg::Rax, Reg::R11, Reg::Rsi);
            self.buf.bind(aset_cp_next);
            self.buf.add_r_imm32_sized(true, Reg::R11, 1);
            self.buf.jmp(aset_cp);
            self.buf.bind(aset_cp_done);
            self.buf.test_rr(true, Reg::R10, Reg::R10);
            self.buf.jcc(Cond::E, aset_val_store);
            self.emit_inline_dup(Reg::R13);
            self.buf.bind(aset_val_store);
            self.buf.mov_mr_indexed8(Reg::Rax, Reg::R9, Reg::R13);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rax);
            self.emit_inline_drop(Reg::Rbx);
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -48);
            self.buf.bind(aset_done);
            self.buf.add_rsp_imm32(24);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();

            // _em_array_slice(rdi = Array[A], rsi = i32 from, rdx = i32 to) -> rax = Array[A]
            // Slots: [rbp-32]=is_ref.
            self.buf.bind(self.array_slice_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp%16==0
            self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // arr
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbx, -8);
            self.buf.shr_imm(true, Reg::Rax, 63);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax); // is_ref
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbx, 0); // n
            self.buf.movsxd(Reg::R12, Reg::Rsi); // from
            self.buf.movsxd(Reg::R13, Reg::Rdx); // to
            let f_ge0 = self.buf.new_label();
            self.buf.cmp_r_imm32(true, Reg::R12, 0);
            self.buf.jcc(Cond::Ge, f_ge0);
            self.buf.mov_imm32(Reg::R12, 0);
            self.buf.bind(f_ge0);
            let f_len = self.buf.new_label();
            self.buf.cmp_rr(Reg::R12, Reg::Rcx);
            self.buf.jcc(Cond::Le, f_len);
            self.buf.mov_rr(Reg::R12, Reg::Rcx);
            self.buf.bind(f_len);
            let t_ge0 = self.buf.new_label();
            self.buf.cmp_r_imm32(true, Reg::R13, 0);
            self.buf.jcc(Cond::Ge, t_ge0);
            self.buf.mov_imm32(Reg::R13, 0);
            self.buf.bind(t_ge0);
            let t_len = self.buf.new_label();
            self.buf.cmp_rr(Reg::R13, Reg::Rcx);
            self.buf.jcc(Cond::Le, t_len);
            self.buf.mov_rr(Reg::R13, Reg::Rcx);
            self.buf.bind(t_len);
            self.buf.sub_rr(Reg::R13, Reg::R12); // r13 = count
            let cnt_ok = self.buf.new_label();
            self.buf.cmp_r_imm32(true, Reg::R13, 0);
            self.buf.jcc(Cond::Ge, cnt_ok);
            self.buf.mov_imm32(Reg::R13, 0);
            self.buf.bind(cnt_ok);
            self.buf.mov_rr(Reg::Rdi, Reg::R13);
            self.buf.add_r_imm32(Reg::Rdi, 1);
            self.buf.shl_imm(true, Reg::Rdi, 3);
            self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rbp, -32);
            self.buf.shl_imm(true, Reg::Rsi, 63);
            self.buf.call(self.alloc_rc_helper); // rax = out
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R13);
            self.buf.mov_rm_disp32(Reg::R10, Reg::Rbp, -32); // is_ref
            self.buf.mov_imm32(Reg::R11, 0); // i = 0
            let sl_cp = self.buf.new_label();
            let sl_no_dup = self.buf.new_label();
            let sl_done = self.buf.new_label();
            self.buf.bind(sl_cp);
            self.buf.cmp_rr(Reg::R11, Reg::R13);
            self.buf.jcc(Cond::Ge, sl_done);
            self.buf.mov_rr(Reg::R8, Reg::R12);
            self.buf.add_rr(Reg::R8, Reg::R11);
            self.buf.add_r_imm32(Reg::R8, 1);
            self.buf.mov_rm_indexed8(Reg::Rdx, Reg::Rbx, Reg::R8);
            self.buf.test_rr(true, Reg::R10, Reg::R10);
            self.buf.jcc(Cond::E, sl_no_dup);
            self.emit_inline_dup(Reg::Rdx);
            self.buf.bind(sl_no_dup);
            self.buf.mov_rr(Reg::R9, Reg::R11);
            self.buf.add_r_imm32(Reg::R9, 1);
            self.buf.mov_mr_indexed8(Reg::Rax, Reg::R9, Reg::Rdx);
            self.buf.add_r_imm32(Reg::R11, 1);
            self.buf.jmp(sl_cp);
            self.buf.bind(sl_done);
            self.buf.add_rsp_imm32(24);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();

            // _em_array_concat(rdi = List[Array[A]], rsi = is_ref_elem) -> rax = Array[A]
            self.buf.bind(self.array_concat_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(8); // 3 regs(24) + 8 = 32 -> rsp%16==0
            self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // parts
            self.buf.mov_rr(Reg::R13, Reg::Rsi); // is_ref
            self.buf.mov_imm32(Reg::R12, 0); // total
            self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
            let ac_p1 = self.buf.new_label();
            let ac_p1_done = self.buf.new_label();
            self.buf.bind(ac_p1);
            self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
            self.buf.jcc(Cond::E, ac_p1_done);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rcx, 0);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rdx, 0);
            self.buf.add_rr(Reg::R12, Reg::Rdx);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rcx, 8);
            self.buf.jmp(ac_p1);
            self.buf.bind(ac_p1_done);
            self.buf.mov_rr(Reg::Rdi, Reg::R12);
            self.buf.add_r_imm32(Reg::Rdi, 1);
            self.buf.shl_imm(true, Reg::Rdi, 3);
            self.buf.mov_rr(Reg::Rsi, Reg::R13);
            self.buf.shl_imm(true, Reg::Rsi, 63);
            self.buf.call(self.alloc_rc_helper); // rax = out
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R12);
            self.buf.mov_rr(Reg::R8, Reg::Rbx); // parts cursor
            self.buf.mov_imm32(Reg::R9, 1); // dst word idx
            let ac_outer = self.buf.new_label();
            let ac_done = self.buf.new_label();
            self.buf.bind(ac_outer);
            self.buf.test_rr(true, Reg::R8, Reg::R8);
            self.buf.jcc(Cond::E, ac_done);
            self.buf.mov_rm_disp32(Reg::R10, Reg::R8, 0); // part arr
            self.buf.mov_rm_disp32(Reg::R11, Reg::R10, 0); // part len
            self.buf.mov_imm32(Reg::Rsi, 1);
            let ac_inner = self.buf.new_label();
            let ac_no_dup = self.buf.new_label();
            let ac_inner_done = self.buf.new_label();
            self.buf.bind(ac_inner);
            self.buf.cmp_rr(Reg::Rsi, Reg::R11);
            self.buf.jcc(Cond::G, ac_inner_done);
            self.buf.mov_rm_indexed8(Reg::Rdx, Reg::R10, Reg::Rsi);
            self.buf.test_rr(true, Reg::R13, Reg::R13);
            self.buf.jcc(Cond::E, ac_no_dup);
            self.emit_inline_dup(Reg::Rdx);
            self.buf.bind(ac_no_dup);
            self.buf.mov_mr_indexed8(Reg::Rax, Reg::R9, Reg::Rdx);
            self.buf.add_r_imm32(Reg::R9, 1);
            self.buf.add_r_imm32(Reg::Rsi, 1);
            self.buf.jmp(ac_inner);
            self.buf.bind(ac_inner_done);
            self.buf.mov_rm_disp32(Reg::R8, Reg::R8, 8);
            self.buf.jmp(ac_outer);
            self.buf.bind(ac_done);
            self.buf.add_rsp_imm32(8);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();

            // _em_array_map_range(rdi = i32 lo, rsi = i32 hi, rdx = closure_f, rcx = is_ref_elem) -> rax = Array[A]
            // Slots: [rbp-32]=out_arr, [rbp-40]=i, [rbp-48]=is_ref.
            self.buf.bind(self.array_map_range_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp%16==0
            self.buf.movsxd(Reg::Rbx, Reg::Rdi); // lo
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rcx); // is_ref
            self.buf.movsxd(Reg::Rcx, Reg::Rsi); // hi
            self.buf.mov_rr(Reg::R12, Reg::Rdx); // closure_f
            self.buf.mov_rr(Reg::R13, Reg::Rcx);
            self.buf.sub_rr(Reg::R13, Reg::Rbx); // count
            let mr_ok = self.buf.new_label();
            self.buf.cmp_r_imm32(true, Reg::R13, 0);
            self.buf.jcc(Cond::Ge, mr_ok);
            self.buf.mov_imm32(Reg::R13, 0);
            self.buf.bind(mr_ok);
            self.buf.mov_rr(Reg::Rdi, Reg::R13);
            self.buf.add_r_imm32(Reg::Rdi, 1);
            self.buf.shl_imm(true, Reg::Rdi, 3);
            self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rbp, -48);
            self.buf.shl_imm(true, Reg::Rsi, 63);
            self.buf.call(self.alloc_rc_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax); // out_arr
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R13);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rax); // i = 0
            let mr_lp = self.buf.new_label();
            let mr_done = self.buf.new_label();
            self.buf.bind(mr_lp);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -40); // i
            self.buf.cmp_rr(Reg::Rcx, Reg::R13);
            self.buf.jcc(Cond::Ge, mr_done);
            self.buf.mov_rr(Reg::Rdi, Reg::R12); // arg0 = closure env
            self.buf.mov_rr(Reg::Rsi, Reg::Rbx);
            self.buf.add_rr_sized(false, Reg::Rsi, Reg::Rcx); // wrapping i32: lo + i
            self.buf.mov_imm32(Reg::Rdx, 0); // null ev if closure expects one
            self.buf.mov_rm_disp32(Reg::Rax, Reg::R12, 0);
            self.buf.call_r(Reg::Rax);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rbp, -32); // out_arr
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -40); // i
            self.buf.mov_rr(Reg::Rdx, Reg::Rcx);
            self.buf.add_r_imm32(Reg::Rdx, 1);
            self.buf.mov_mr_indexed8(Reg::R8, Reg::Rdx, Reg::Rax);
            self.buf.add_r_imm32(Reg::Rcx, 1);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rcx);
            self.buf.jmp(mr_lp);
            self.buf.bind(mr_done);
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -32);
            self.buf.add_rsp_imm32(24);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }

        if self.string_needs.float_to_string {
            self.emit_float_to_str_helper();
        }
        if self.string_needs.any() {
            self.emit_string_helpers(option_none);
        }
        self.emit_bytes_runtime_helpers();
        self.emit_m7_runtime_helpers();
        self.emit_numeric_runtime_helpers(option_none);
        self.emit_host_runtime_helpers();
        if self.uses_fmod {
            self.emit_fmod_helper();
        }
    }

    /// Emits demand-driven exact bit-level IEEE-754 binary64 `fmod` helper.
    ///
    /// Contract: `_em_fmod(xmm0 = x, xmm1 = y) -> xmm0 = fmod(x, y)`.
    /// Uses only caller-saved scratch registers (`rax, rcx, rdx, rsi, rdi, r8..=r11, xmm0`);
    /// no stack frame.
    fn emit_fmod_helper(&mut self) {
        let ret_nan = self.buf.new_label();
        let ret_x = self.buf.new_label();
        let ret_zero = self.buf.new_label();
        let x_norm = self.buf.new_label();
        let x_unpacked = self.buf.new_label();
        let y_norm = self.buf.new_label();
        let y_unpacked = self.buf.new_label();
        let loop_lbl = self.buf.new_label();
        let skip_sub = self.buf.new_label();
        let loop_done = self.buf.new_label();
        let pack_sub = self.buf.new_label();

        self.buf.bind(self.fmod_helper);
        self.buf.movq_r64_xmm(Reg::Rax, 0);
        self.buf.movq_r64_xmm(Reg::Rdx, 1);
        self.buf.mov_imm64(Reg::R8, 0x8000_0000_0000_0000);
        self.buf.and_rr(true, Reg::R8, Reg::Rax); // r8 = sx
        self.buf.mov_imm64(Reg::Rcx, 0x7fff_ffff_ffff_ffff);
        self.buf.mov_rr(Reg::Rdi, Reg::Rax);
        self.buf.and_rr(true, Reg::Rdi, Reg::Rcx); // rdi = ax
        self.buf.mov_rr(Reg::Rsi, Reg::Rdx);
        self.buf.and_rr(true, Reg::Rsi, Reg::Rcx); // rsi = ay

        self.buf.test_rr(true, Reg::Rsi, Reg::Rsi);
        self.buf.jcc(Cond::E, ret_nan);
        self.buf.mov_imm64(Reg::Rcx, 0x7ff0_0000_0000_0000);
        self.buf.cmp_rr(Reg::Rdi, Reg::Rcx);
        self.buf.jcc(Cond::Ae, ret_nan); // ax >= Inf
        self.buf.cmp_rr(Reg::Rsi, Reg::Rcx);
        self.buf.jcc(Cond::A, ret_nan); // ay > Inf (NaN)

        self.buf.cmp_rr(Reg::Rdi, Reg::Rsi);
        self.buf.jcc(Cond::B, ret_x); // ax < ay
        self.buf.jcc(Cond::E, ret_zero); // ax == ay

        self.buf.mov_imm64(Reg::Rax, 0x000f_ffff_ffff_ffff);
        self.buf.mov_imm64(Reg::Rdx, 1u64 << 52);

        // Unpack x -> (rdi = ex, r9 = mx).
        self.buf.mov_rr(Reg::R9, Reg::Rdi);
        self.buf.and_rr(true, Reg::R9, Reg::Rax);
        self.buf.shr_imm(true, Reg::Rdi, 52);
        self.buf.test_rr(true, Reg::Rdi, Reg::Rdi);
        self.buf.jcc(Cond::Ne, x_norm);
        self.buf.bsr_rr(Reg::R11, Reg::R9);
        self.buf.mov_imm32(Reg::Rcx, 52);
        self.buf.sub_rr(Reg::Rcx, Reg::R11);
        self.buf.shl_cl(true, Reg::R9);
        self.buf.mov_imm32(Reg::Rdi, 1);
        self.buf.sub_rr(Reg::Rdi, Reg::Rcx);
        self.buf.jmp(x_unpacked);
        self.buf.bind(x_norm);
        self.buf.or_rr(true, Reg::R9, Reg::Rdx);
        self.buf.bind(x_unpacked);

        // Unpack y -> (rsi = ey, r10 = my).
        self.buf.mov_rr(Reg::R10, Reg::Rsi);
        self.buf.and_rr(true, Reg::R10, Reg::Rax);
        self.buf.shr_imm(true, Reg::Rsi, 52);
        self.buf.test_rr(true, Reg::Rsi, Reg::Rsi);
        self.buf.jcc(Cond::Ne, y_norm);
        self.buf.bsr_rr(Reg::R11, Reg::R10);
        self.buf.mov_imm32(Reg::Rcx, 52);
        self.buf.sub_rr(Reg::Rcx, Reg::R11);
        self.buf.shl_cl(true, Reg::R10);
        self.buf.mov_imm32(Reg::Rsi, 1);
        self.buf.sub_rr(Reg::Rsi, Reg::Rcx);
        self.buf.jmp(y_unpacked);
        self.buf.bind(y_norm);
        self.buf.or_rr(true, Reg::R10, Reg::Rdx);
        self.buf.bind(y_unpacked);

        // Reduction loop: r11 = n = ex - ey >= 0.
        self.buf.mov_rr(Reg::R11, Reg::Rdi);
        self.buf.sub_rr(Reg::R11, Reg::Rsi);
        self.buf.bind(loop_lbl);
        self.buf.cmp_rr(Reg::R9, Reg::R10);
        self.buf.jcc(Cond::B, skip_sub);
        self.buf.sub_rr(Reg::R9, Reg::R10);
        self.buf.test_rr(true, Reg::R9, Reg::R9);
        self.buf.jcc(Cond::E, ret_zero);
        self.buf.bind(skip_sub);
        self.buf.test_rr(true, Reg::R11, Reg::R11);
        self.buf.jcc(Cond::E, loop_done);
        self.buf.shl_imm(true, Reg::R9, 1);
        self.buf.sub_r_imm32_sized(true, Reg::R11, 1);
        self.buf.jmp(loop_lbl);
        self.buf.bind(loop_done);

        // Re-pack (r8 = sx, rsi = ey, r9 = mx).
        self.buf.test_rr(true, Reg::R9, Reg::R9);
        self.buf.jcc(Cond::E, ret_zero);
        self.buf.bsr_rr(Reg::R11, Reg::R9);
        self.buf.mov_imm32(Reg::Rcx, 52);
        self.buf.sub_rr(Reg::Rcx, Reg::R11);
        self.buf.shl_cl(true, Reg::R9);
        self.buf.sub_rr(Reg::Rsi, Reg::Rcx);
        self.buf.cmp_r_imm32(true, Reg::Rsi, 0);
        self.buf.jcc(Cond::Le, pack_sub);

        self.buf.and_rr(true, Reg::R9, Reg::Rax);
        self.buf.shl_imm(true, Reg::Rsi, 52);
        self.buf.or_rr(true, Reg::R9, Reg::Rsi);
        self.buf.or_rr(true, Reg::R9, Reg::R8);
        self.buf.movq_xmm_r64(0, Reg::R9);
        self.buf.ret();

        self.buf.bind(pack_sub);
        self.buf.mov_imm32(Reg::Rcx, 1);
        self.buf.sub_rr(Reg::Rcx, Reg::Rsi);
        self.buf.shr_cl(true, Reg::R9);
        self.buf.or_rr(true, Reg::R9, Reg::R8);
        self.buf.movq_xmm_r64(0, Reg::R9);
        self.buf.ret();

        self.buf.bind(ret_x);
        self.buf.ret();

        self.buf.bind(ret_zero);
        self.buf.movq_xmm_r64(0, Reg::R8);
        self.buf.ret();

        self.buf.bind(ret_nan);
        self.buf.mov_imm64(Reg::Rax, 0x7ff8_0000_0000_0000);
        self.buf.movq_xmm_r64(0, Reg::Rax);
        self.buf.ret();
    }

    /// Emits demand-driven Ryu `d2s` shortest round-trip `Float.to_string` helper (`[float_fmt]`).
    /// Only emitted when `Builtin::FloatToString` is reachable, keeping non-float binaries free
    /// of the ~9.9 KiB `pow5` lookup tables.
    ///
    /// Contract: `_em_float_to_str(rdi = f64_bits) -> rax = String`.
    /// Preserves `rbx, rbp, r12, r13, r14, r15`; maintains 16-byte stack alignment before calls.
    fn emit_float_to_str_helper(&mut self) {
        let nan_str = self.intern_string("NaN");
        let inf_str = self.intern_string("Infinity");
        let ninf_str = self.intern_string("-Infinity");
        let zero_str = self.intern_string("0.0");
        let inv_tbl = self
            .buf
            .add_rodata(crate::float_fmt::pow5_inv_split_bytes());
        let fwd_tbl = self.buf.add_rodata(crate::float_fmt::pow5_split_bytes());

        // Leaf sub-helper: `_em_ryu_mul_shift(rdi = m, rsi = entry_ptr, rdx = j) -> rax`.
        let mul_shift_lbl = self.buf.new_label();
        self.buf.bind(mul_shift_lbl);
        self.buf.mov_rr(Reg::Rcx, Reg::Rdx); // j
        self.buf.mov_rr(Reg::Rax, Reg::Rdi);
        self.buf.mov_rm_disp32(Reg::R9, Reg::Rsi, 0); // lo
        self.buf.mul_r64(Reg::R9); // rdx:rax = m * lo
        self.buf.mov_rr(Reg::R8, Reg::Rdx); // b0_hi
        self.buf.mov_rr(Reg::Rax, Reg::Rdi);
        self.buf.mov_rm_disp32(Reg::R9, Reg::Rsi, 8); // hi
        self.buf.mul_r64(Reg::R9); // rdx:rax = m * hi
        self.buf.add_rr(Reg::Rax, Reg::R8); // sum_lo (sets CF)
        self.buf.mov_imm32(Reg::R10, 0);
        self.buf.adc_rr(Reg::Rdx, Reg::R10); // sum_hi
        self.buf.sub_r_imm32_sized(true, Reg::Rcx, 64); // shift = j - 64
        let ms_ge64 = self.buf.new_label();
        self.buf.cmp_r_imm32(true, Reg::Rcx, 64);
        self.buf.jcc(Cond::Ae, ms_ge64);
        self.buf.shrd_cl(Reg::Rax, Reg::Rdx);
        self.buf.ret();
        self.buf.bind(ms_ge64);
        self.buf.sub_r_imm32_sized(true, Reg::Rcx, 64);
        self.buf.mov_rr(Reg::Rax, Reg::Rdx);
        self.buf.shr_cl(true, Reg::Rax);
        self.buf.ret();

        // Leaf sub-helper: `_em_ryu_mult5(rdi = val, rsi = q) -> rax = 0|1`.
        let mult5_lbl = self.buf.new_label();
        self.buf.bind(mult5_lbl);
        self.buf.mov_rr(Reg::Rax, Reg::Rdi);
        self.buf.mov_rr(Reg::Rcx, Reg::Rsi);
        self.buf.mov_imm32(Reg::R8, 5);
        let m5_lp = self.buf.new_label();
        let m5_yes = self.buf.new_label();
        let m5_no = self.buf.new_label();
        self.buf.bind(m5_lp);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::E, m5_yes);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R8);
        self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
        self.buf.jcc(Cond::Ne, m5_no);
        self.buf.sub_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(m5_lp);
        self.buf.bind(m5_yes);
        self.buf.mov_imm32(Reg::Rax, 1);
        self.buf.ret();
        self.buf.bind(m5_no);
        self.buf.mov_imm32(Reg::Rax, 0);
        self.buf.ret();

        self.buf.bind(self.float_to_str_helper);
        // Fast frameless special-value checks (NaN, +/-Infinity, +/-0.0).
        self.buf.mov_rr(Reg::R8, Reg::Rdi);
        self.buf.shr_imm(true, Reg::R8, 63); // sign
        self.buf.mov_rr(Reg::R9, Reg::Rdi);
        self.buf.shr_imm(true, Reg::R9, 52);
        self.buf.mov_imm32(Reg::R10, 0x7FF);
        self.buf.and_rr(true, Reg::R9, Reg::R10); // ieee_exp
        self.buf.mov_imm64(Reg::R10, (1u64 << 52) - 1);
        self.buf.and_rr(true, Reg::R10, Reg::Rdi); // ieee_mant

        let fts_not_spec = self.buf.new_label();
        let fts_nan = self.buf.new_label();
        let fts_ninf = self.buf.new_label();
        let fts_zero = self.buf.new_label();
        self.buf.cmp_r_imm32(true, Reg::R9, 0x7FF);
        self.buf.jcc(Cond::Ne, fts_not_spec);
        self.buf.test_rr(true, Reg::R10, Reg::R10);
        self.buf.jcc(Cond::Ne, fts_nan);
        self.buf.test_rr(true, Reg::R8, Reg::R8);
        self.buf.jcc(Cond::Ne, fts_ninf);
        self.buf.lea_rip_label(Reg::Rax, inf_str);
        self.buf.ret();
        self.buf.bind(fts_ninf);
        self.buf.lea_rip_label(Reg::Rax, ninf_str);
        self.buf.ret();
        self.buf.bind(fts_nan);
        self.buf.lea_rip_label(Reg::Rax, nan_str);
        self.buf.ret();

        self.buf.bind(fts_not_spec);
        self.buf.mov_rr(Reg::R11, Reg::R9);
        self.buf.or_rr(true, Reg::R11, Reg::R10);
        self.buf.test_rr(true, Reg::R11, Reg::R11);
        self.buf.jcc(Cond::E, fts_zero);

        // Stack frame (3 callee-saved = 24B + 168B = 192B, 16-byte aligned before calls):
        // [rbp-192..-160]: rev[32]
        // [rbp-160..-128]: digits[32]
        // [rbp-128..-80]:  out[48]
        // [rbp-80]: sign, [rbp-72]: e10, [rbp-64]: flags (bit0=accept_bounds, bit1=vr_tz, bit2=vm_tz)
        // [rbp-56]: mv, [rbp-48]: mp, [rbp-40]: mm, [rbp-32]: mm_shift
        // rbx = vr, r12 = vp, r13 = vm
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(168);

        self.buf.mov_mr_disp32(Reg::Rbp, -80, Reg::R8); // sign
        let fts_normal = self.buf.new_label();
        let fts_decoded = self.buf.new_label();
        self.buf.test_rr(true, Reg::R9, Reg::R9);
        self.buf.jcc(Cond::Ne, fts_normal);
        self.buf.mov_imm64(Reg::R11, (-1076i64) as u64); // e2
        self.buf.mov_rr(Reg::Rcx, Reg::R10); // m2 = ieee_mant
        self.buf.jmp(fts_decoded);
        self.buf.bind(fts_normal);
        self.buf.mov_rr(Reg::R11, Reg::R9);
        self.buf.sub_r_imm32_sized(true, Reg::R11, 1077); // e2
        self.buf.mov_imm64(Reg::Rcx, 1u64 << 52);
        self.buf.or_rr(true, Reg::Rcx, Reg::R10); // m2
        self.buf.bind(fts_decoded);

        // accept_bounds = (m2 & 1) == 0 -> flags
        self.buf.mov_rr(Reg::Rdx, Reg::Rcx);
        self.buf.and_r_imm8(true, Reg::Rdx, 1);
        self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
        self.buf.setcc_bool(Cond::E, Reg::Rdx);
        self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rdx);

        // mv = 4 * m2, mp = mv + 2, mm_shift = (ieee_mant != 0 || ieee_exp <= 1), mm = mv - 1 - mm_shift.
        self.buf.mov_rr(Reg::Rax, Reg::Rcx);
        self.buf.shl_imm(true, Reg::Rax, 2); // mv
        self.buf.mov_mr_disp32(Reg::Rbp, -56, Reg::Rax);
        self.buf.mov_rr(Reg::Rdx, Reg::Rax);
        self.buf.add_r_imm32_sized(true, Reg::Rdx, 2); // mp
        self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rdx);
        let fts_mms1 = self.buf.new_label();
        let fts_mms_done = self.buf.new_label();
        self.buf.test_rr(true, Reg::R10, Reg::R10);
        self.buf.jcc(Cond::Ne, fts_mms1);
        self.buf.cmp_r_imm32(true, Reg::R9, 1);
        self.buf.jcc(Cond::Be, fts_mms1);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.jmp(fts_mms_done);
        self.buf.bind(fts_mms1);
        self.buf.mov_imm32(Reg::Rdx, 1);
        self.buf.bind(fts_mms_done);
        self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rdx); // mm_shift
        self.buf.sub_r_imm32_sized(true, Reg::Rax, 1);
        self.buf.sub_rr(Reg::Rax, Reg::Rdx); // mm
        self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rax);

        let fts_neg_e2 = self.buf.new_label();
        let fts_scaled = self.buf.new_label();
        self.buf.cmp_r_imm32(true, Reg::R11, 0);
        self.buf.jcc(Cond::L, fts_neg_e2);

        // ---- Branch e2 >= 0 ----
        self.buf.mov_imm64(Reg::Rax, 78_913);
        self.buf.imul_rr(Reg::Rax, Reg::R11);
        self.buf.shr_imm(true, Reg::Rax, 18); // log10_pow2(e2)
        self.buf.cmp_r_imm32(true, Reg::R11, 3);
        self.buf.setcc_bool(Cond::G, Reg::Rdx);
        self.buf.sub_rr(Reg::Rax, Reg::Rdx); // q
        self.buf.mov_rr(Reg::Rbx, Reg::Rax); // rbx = q (temp)
        self.buf.mov_mr_disp32(Reg::Rbp, -72, Reg::Rbx); // e10 = q
        // pow5bits(q)
        let p5b_pos_done = self.buf.new_label();
        self.buf.mov_imm32(Reg::Rcx, 1);
        self.buf.test_rr(true, Reg::Rbx, Reg::Rbx);
        self.buf.jcc(Cond::E, p5b_pos_done);
        self.buf.mov_imm64(Reg::Rcx, 1_217_359);
        self.buf.imul_rr(Reg::Rcx, Reg::Rbx);
        self.buf.shr_imm(true, Reg::Rcx, 19);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.bind(p5b_pos_done);
        // i = -e2 + q + 124 + pow5bits(q) -> r13
        self.buf.mov_rr(Reg::R13, Reg::Rcx);
        self.buf.add_r_imm32_sized(true, Reg::R13, 124);
        self.buf.add_rr(Reg::R13, Reg::Rbx);
        self.buf.sub_rr(Reg::R13, Reg::R11);
        // entry_ptr = inv_tbl + (q << 4) -> r12
        self.buf.lea_rip_label(Reg::R12, inv_tbl);
        self.buf.mov_rr(Reg::Rdx, Reg::Rbx);
        self.buf.shl_imm(true, Reg::Rdx, 4);
        self.buf.add_rr(Reg::R12, Reg::Rdx);

        // Save q in [rbp-120] and spill vp in [rbp-128] (out buffer is unused until Step 5).
        self.buf.mov_mr_disp32(Reg::Rbp, -120, Reg::Rbx); // q
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -56); // mv
        self.buf.mov_rr(Reg::Rsi, Reg::R12);
        self.buf.mov_rr(Reg::Rdx, Reg::R13);
        self.buf.call(mul_shift_lbl);
        self.buf.mov_rr(Reg::Rbx, Reg::Rax); // vr
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -48); // mp
        self.buf.mov_rr(Reg::Rsi, Reg::R12);
        self.buf.mov_rr(Reg::Rdx, Reg::R13);
        self.buf.call(mul_shift_lbl);
        self.buf.mov_mr_disp32(Reg::Rbp, -128, Reg::Rax); // vp
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -40); // mm
        self.buf.mov_rr(Reg::Rsi, Reg::R12);
        self.buf.mov_rr(Reg::Rdx, Reg::R13);
        self.buf.call(mul_shift_lbl);
        self.buf.mov_rr(Reg::R13, Reg::Rax); // vm
        self.buf.mov_rm_disp32(Reg::R12, Reg::Rbp, -128); // vp

        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -120); // q
        self.buf.cmp_r_imm32(true, Reg::Rcx, 21);
        self.buf.jcc(Cond::G, fts_scaled);
        // if mv % 5 == 0
        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -56); // mv
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.mov_imm32(Reg::R8, 5);
        self.buf.div_r(true, Reg::R8);
        let pos_not_div5 = self.buf.new_label();
        let pos_not_acc = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
        self.buf.jcc(Cond::Ne, pos_not_div5);
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -56); // mv
        self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rbp, -120); // q
        self.buf.call(mult5_lbl);
        self.buf.shl_imm(true, Reg::Rax, 1);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
        self.buf.or_rr(true, Reg::Rcx, Reg::Rax);
        self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rcx); // vr_tz = mult5(mv, q)
        self.buf.jmp(fts_scaled);
        self.buf.bind(pos_not_div5);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
        self.buf.and_r_imm8(true, Reg::Rcx, 1);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::E, pos_not_acc);
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -40); // mm
        self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rbp, -120); // q
        self.buf.call(mult5_lbl);
        self.buf.shl_imm(true, Reg::Rax, 2);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
        self.buf.or_rr(true, Reg::Rcx, Reg::Rax);
        self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rcx); // vm_tz = mult5(mm, q)
        self.buf.jmp(fts_scaled);
        self.buf.bind(pos_not_acc);
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -48); // mp
        self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rbp, -120); // q
        self.buf.call(mult5_lbl);
        self.buf.sub_rr(Reg::R12, Reg::Rax); // vp -= mult5(mp, q)
        self.buf.jmp(fts_scaled);

        // ---- Branch e2 < 0 ----
        self.buf.bind(fts_neg_e2);
        self.buf.neg_r(true, Reg::R11); // -e2 > 0
        self.buf.mov_imm64(Reg::Rax, 732_923);
        self.buf.imul_rr(Reg::Rax, Reg::R11);
        self.buf.shr_imm(true, Reg::Rax, 20); // log10_pow5(-e2)
        self.buf.cmp_r_imm32(true, Reg::R11, 1);
        self.buf.setcc_bool(Cond::G, Reg::Rdx);
        self.buf.sub_rr(Reg::Rax, Reg::Rdx); // q
        self.buf.mov_mr_disp32(Reg::Rbp, -120, Reg::Rax); // save q
        self.buf.mov_rr(Reg::Rcx, Reg::Rax);
        self.buf.sub_rr(Reg::Rcx, Reg::R11);
        self.buf.mov_mr_disp32(Reg::Rbp, -72, Reg::Rcx); // e10 = q - (-e2)
        self.buf.mov_rr(Reg::Rbx, Reg::R11);
        self.buf.sub_rr(Reg::Rbx, Reg::Rax); // i = -e2 - q
        // pow5bits(i) -> rcx
        let p5b_neg_done = self.buf.new_label();
        self.buf.mov_imm32(Reg::Rcx, 1);
        self.buf.test_rr(true, Reg::Rbx, Reg::Rbx);
        self.buf.jcc(Cond::E, p5b_neg_done);
        self.buf.mov_imm64(Reg::Rcx, 1_217_359);
        self.buf.imul_rr(Reg::Rcx, Reg::Rbx);
        self.buf.shr_imm(true, Reg::Rcx, 19);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.bind(p5b_neg_done);
        // j = q + 125 - pow5bits(i) -> r13
        self.buf.mov_rm_disp32(Reg::R13, Reg::Rbp, -120); // q
        self.buf.add_r_imm32_sized(true, Reg::R13, 125);
        self.buf.sub_rr(Reg::R13, Reg::Rcx);
        // entry_ptr = fwd_tbl + (i << 4) -> r12
        self.buf.lea_rip_label(Reg::R12, fwd_tbl);
        self.buf.shl_imm(true, Reg::Rbx, 4);
        self.buf.add_rr(Reg::R12, Reg::Rbx);

        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -56); // mv
        self.buf.mov_rr(Reg::Rsi, Reg::R12);
        self.buf.mov_rr(Reg::Rdx, Reg::R13);
        self.buf.call(mul_shift_lbl);
        self.buf.mov_rr(Reg::Rbx, Reg::Rax); // vr
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -48); // mp
        self.buf.mov_rr(Reg::Rsi, Reg::R12);
        self.buf.mov_rr(Reg::Rdx, Reg::R13);
        self.buf.call(mul_shift_lbl);
        self.buf.mov_mr_disp32(Reg::Rbp, -128, Reg::Rax); // vp
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -40); // mm
        self.buf.mov_rr(Reg::Rsi, Reg::R12);
        self.buf.mov_rr(Reg::Rdx, Reg::R13);
        self.buf.call(mul_shift_lbl);
        self.buf.mov_rr(Reg::R13, Reg::Rax); // vm
        self.buf.mov_rm_disp32(Reg::R12, Reg::Rbp, -128); // vp

        let neg_q_gt1 = self.buf.new_label();
        let neg_not_acc = self.buf.new_label();
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -120); // q
        self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
        self.buf.jcc(Cond::G, neg_q_gt1);
        // q <= 1: vr_tz = true
        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -64);
        self.buf.mov_imm32(Reg::Rdx, 2);
        self.buf.or_rr(true, Reg::Rax, Reg::Rdx);
        self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rax);
        self.buf.and_r_imm8(true, Reg::Rax, 1);
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::E, neg_not_acc);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -32); // mm_shift
        self.buf.shl_imm(true, Reg::Rdx, 2);
        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -64);
        self.buf.or_rr(true, Reg::Rax, Reg::Rdx);
        self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rax);
        self.buf.jmp(fts_scaled);
        self.buf.bind(neg_not_acc);
        self.buf.sub_r_imm32_sized(true, Reg::R12, 1); // vp -= 1
        self.buf.jmp(fts_scaled);

        self.buf.bind(neg_q_gt1);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 63);
        self.buf.jcc(Cond::Ae, fts_scaled);
        // vr_tz = ((mv & ((1 << (q - 1)) - 1)) == 0)
        self.buf.sub_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.mov_imm32(Reg::Rax, 1);
        self.buf.shl_cl(true, Reg::Rax);
        self.buf.sub_r_imm32_sized(true, Reg::Rax, 1);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -56); // mv
        self.buf.and_rr(true, Reg::Rdx, Reg::Rax);
        self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
        self.buf.jcc(Cond::Ne, fts_scaled);
        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -64);
        self.buf.mov_imm32(Reg::Rdx, 2);
        self.buf.or_rr(true, Reg::Rax, Reg::Rdx);
        self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rax);

        // ---- Step 4: Shortest decimal selection ----
        // rbx = vr, r12 = vp, r13 = vm, r8 = last_removed_digit, r9 = removed, r10 = 10
        self.buf.bind(fts_scaled);
        self.buf.mov_imm32(Reg::R8, 0);
        self.buf.mov_imm32(Reg::R9, 0);
        self.buf.mov_imm32(Reg::R10, 10);
        let fts_fast = self.buf.new_label();
        let fts_gen_lp = self.buf.new_label();
        let fts_gen_after = self.buf.new_label();
        let fts_vm_lp = self.buf.new_label();
        let fts_vm_after = self.buf.new_label();
        let fts_gen_even_done = self.buf.new_label();
        let fts_round_up = self.buf.new_label();
        let fts_have_out = self.buf.new_label();

        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
        self.buf.and_r_imm8(true, Reg::Rcx, 6);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::E, fts_fast);

        // General trailing-zeros loop.
        self.buf.bind(fts_gen_lp);
        self.buf.mov_rr(Reg::Rax, Reg::R12); // vp
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R10);
        self.buf.mov_rr(Reg::Rsi, Reg::Rax); // vp / 10
        self.buf.mov_rr(Reg::Rax, Reg::R13); // vm
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R10); // rax = vm / 10, rdx = vm % 10
        self.buf.cmp_rr(Reg::Rsi, Reg::Rax);
        self.buf.jcc(Cond::Be, fts_gen_after);
        self.buf.mov_rr(Reg::Rdi, Reg::Rax); // save vm / 10
        let g_keep_vmtz = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
        self.buf.jcc(Cond::E, g_keep_vmtz);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
        self.buf.and_r_imm8(true, Reg::Rcx, 3);
        self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rcx);
        self.buf.bind(g_keep_vmtz);
        let g_keep_vrtz = self.buf.new_label();
        self.buf.test_rr(true, Reg::R8, Reg::R8);
        self.buf.jcc(Cond::E, g_keep_vrtz);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
        self.buf.and_r_imm8(true, Reg::Rcx, 5);
        self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rcx);
        self.buf.bind(g_keep_vrtz);
        self.buf.mov_rr(Reg::Rax, Reg::Rbx); // vr
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R10);
        self.buf.mov_rr(Reg::Rbx, Reg::Rax); // vr /= 10
        self.buf.mov_rr(Reg::R8, Reg::Rdx); // last_removed_digit = vr % 10
        self.buf.mov_rr(Reg::R12, Reg::Rsi); // vp /= 10
        self.buf.mov_rr(Reg::R13, Reg::Rdi); // vm /= 10
        self.buf.add_r_imm32_sized(true, Reg::R9, 1);
        self.buf.jmp(fts_gen_lp);

        self.buf.bind(fts_gen_after);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
        self.buf.and_r_imm8(true, Reg::Rcx, 4);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::E, fts_vm_after);
        self.buf.bind(fts_vm_lp);
        self.buf.mov_rr(Reg::Rax, Reg::R13);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R10);
        self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
        self.buf.jcc(Cond::Ne, fts_vm_after);
        self.buf.mov_rr(Reg::R13, Reg::Rax); // vm /= 10
        let v_keep_vrtz = self.buf.new_label();
        self.buf.test_rr(true, Reg::R8, Reg::R8);
        self.buf.jcc(Cond::E, v_keep_vrtz);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
        self.buf.and_r_imm8(true, Reg::Rcx, 5);
        self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rcx);
        self.buf.bind(v_keep_vrtz);
        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R10);
        self.buf.mov_rr(Reg::Rbx, Reg::Rax);
        self.buf.mov_rr(Reg::R8, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R9, 1);
        self.buf.jmp(fts_vm_lp);

        self.buf.bind(fts_vm_after);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
        self.buf.and_r_imm8(true, Reg::Rcx, 2);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::E, fts_gen_even_done);
        self.buf.cmp_r_imm32(true, Reg::R8, 5);
        self.buf.jcc(Cond::Ne, fts_gen_even_done);
        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
        self.buf.and_r_imm8(true, Reg::Rcx, 1);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::Ne, fts_gen_even_done);
        self.buf.mov_imm32(Reg::R8, 4);
        self.buf.bind(fts_gen_even_done);
        self.buf.cmp_r_imm32(true, Reg::R8, 5);
        self.buf.jcc(Cond::Ae, fts_round_up);
        self.buf.cmp_rr(Reg::Rbx, Reg::R13);
        self.buf.jcc(Cond::Ne, fts_have_out);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
        self.buf.and_r_imm8(true, Reg::Rcx, 5);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 5);
        self.buf.jcc(Cond::Ne, fts_round_up);
        self.buf.jmp(fts_have_out);

        // Fast non-trailing-zeros loop.
        self.buf.bind(fts_fast);
        let fts_fast_lp = self.buf.new_label();
        let fts_fast_after = self.buf.new_label();
        self.buf.bind(fts_fast_lp);
        self.buf.mov_rr(Reg::Rax, Reg::R12);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R10);
        self.buf.mov_rr(Reg::Rsi, Reg::Rax);
        self.buf.mov_rr(Reg::Rax, Reg::R13);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R10);
        self.buf.cmp_rr(Reg::Rsi, Reg::Rax);
        self.buf.jcc(Cond::Be, fts_fast_after);
        self.buf.mov_rr(Reg::R13, Reg::Rax);
        self.buf.mov_rr(Reg::R12, Reg::Rsi);
        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R10);
        self.buf.mov_rr(Reg::Rbx, Reg::Rax);
        self.buf.mov_rr(Reg::R8, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R9, 1);
        self.buf.jmp(fts_fast_lp);
        self.buf.bind(fts_fast_after);
        self.buf.cmp_r_imm32(true, Reg::R8, 5);
        self.buf.jcc(Cond::Ae, fts_round_up);
        self.buf.cmp_rr(Reg::Rbx, Reg::R13);
        self.buf.jcc(Cond::Ne, fts_have_out);

        self.buf.bind(fts_round_up);
        self.buf.add_r_imm32_sized(true, Reg::Rbx, 1);
        self.buf.bind(fts_have_out);
        self.buf.mov_rm_disp32(Reg::R11, Reg::Rbp, -72); // e10
        self.buf.add_rr(Reg::R11, Reg::R9); // exp = e10 + removed (r11)

        // ---- Step 5: Convert output (rbx) -> rev[0..k_orig] at [rbp-192] ----
        self.buf.lea_rm_disp32(Reg::R8, Reg::Rbp, -192); // rev base
        self.buf.mov_imm32(Reg::R9, 0); // k_orig
        let d_nz = self.buf.new_label();
        let d_rev_done = self.buf.new_label();
        let d_rev_lp = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rbx, Reg::Rbx);
        self.buf.jcc(Cond::Ne, d_nz);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'0'));
        self.buf.mov_mr8_disp0(Reg::R8, Reg::Rdx);
        self.buf.mov_imm32(Reg::R9, 1);
        self.buf.jmp(d_rev_done);
        self.buf.bind(d_nz);
        self.buf.bind(d_rev_lp);
        self.buf.test_rr(true, Reg::Rbx, Reg::Rbx);
        self.buf.jcc(Cond::E, d_rev_done);
        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R10);
        self.buf.mov_rr(Reg::Rbx, Reg::Rax);
        self.buf.add_r_imm32_sized(false, Reg::Rdx, i32::from(b'0'));
        self.buf.mov_mr8_indexed(Reg::R8, Reg::R9, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R9, 1);
        self.buf.jmp(d_rev_lp);
        self.buf.bind(d_rev_done);

        // Reverse into digits[0..k_orig] at [rbp-160] (rsi = digits base).
        self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rbp, -160);
        self.buf.mov_imm32(Reg::Rcx, 0);
        let d_cp_lp = self.buf.new_label();
        let d_cp_done = self.buf.new_label();
        self.buf.bind(d_cp_lp);
        self.buf.cmp_rr(Reg::Rcx, Reg::R9);
        self.buf.jcc(Cond::Ae, d_cp_done);
        self.buf.mov_rr(Reg::Rdi, Reg::R9);
        self.buf.sub_rr(Reg::Rdi, Reg::Rcx);
        self.buf.sub_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::R8, Reg::Rdi);
        self.buf.mov_mr8_indexed(Reg::Rsi, Reg::Rcx, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(d_cp_lp);
        self.buf.bind(d_cp_done);

        // n = exp + k_orig (r11); trim trailing zeros -> r12 = k.
        self.buf.add_rr(Reg::R11, Reg::R9);
        self.buf.mov_rr(Reg::R12, Reg::R9);
        let d_trim_lp = self.buf.new_label();
        let d_trim_done = self.buf.new_label();
        self.buf.bind(d_trim_lp);
        self.buf.cmp_r_imm32(true, Reg::R12, 1);
        self.buf.jcc(Cond::Be, d_trim_done);
        self.buf.mov_rr(Reg::Rdi, Reg::R12);
        self.buf.sub_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rdi);
        self.buf.cmp_r_imm32(false, Reg::Rdx, i32::from(b'0'));
        self.buf.jcc(Cond::Ne, d_trim_done);
        self.buf.sub_r_imm32_sized(true, Reg::R12, 1);
        self.buf.jmp(d_trim_lp);
        self.buf.bind(d_trim_done);

        // Format into out buffer [rbp-128..-80]; rdi = cursor, rbx = out_base.
        self.buf.lea_rm_disp32(Reg::Rbx, Reg::Rbp, -128);
        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
        let fmt_no_sign = self.buf.new_label();
        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -80);
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::E, fmt_no_sign);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'-'));
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.bind(fmt_no_sign);

        let fmt_check_frac = self.buf.new_label();
        let fmt_check_lead = self.buf.new_label();
        let fmt_sci = self.buf.new_label();
        let fmt_done = self.buf.new_label();

        // Case 1: k <= n && n <= 21
        self.buf.cmp_rr(Reg::R12, Reg::R11);
        self.buf.jcc(Cond::G, fmt_check_frac);
        self.buf.cmp_r_imm32(true, Reg::R11, 21);
        self.buf.jcc(Cond::G, fmt_check_frac);
        self.buf.mov_imm32(Reg::Rcx, 0);
        let c1_d = self.buf.new_label();
        let c1_z = self.buf.new_label();
        let c1_zd = self.buf.new_label();
        self.buf.bind(c1_d);
        self.buf.cmp_rr(Reg::Rcx, Reg::R12);
        self.buf.jcc(Cond::Ae, c1_z);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(c1_d);
        self.buf.bind(c1_z);
        self.buf.cmp_rr(Reg::Rcx, Reg::R11);
        self.buf.jcc(Cond::Ge, c1_zd);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'0'));
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(c1_z);
        self.buf.bind(c1_zd);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'.'));
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'0'));
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.jmp(fmt_done);

        // Case 2: 0 < n && n <= 21
        self.buf.bind(fmt_check_frac);
        self.buf.cmp_r_imm32(true, Reg::R11, 0);
        self.buf.jcc(Cond::Le, fmt_check_lead);
        self.buf.cmp_r_imm32(true, Reg::R11, 21);
        self.buf.jcc(Cond::G, fmt_sci);
        self.buf.mov_imm32(Reg::Rcx, 0);
        let c2_p1 = self.buf.new_label();
        let c2_dot = self.buf.new_label();
        let c2_p2 = self.buf.new_label();
        self.buf.bind(c2_p1);
        self.buf.cmp_rr(Reg::Rcx, Reg::R11);
        self.buf.jcc(Cond::Ae, c2_dot);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(c2_p1);
        self.buf.bind(c2_dot);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'.'));
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.bind(c2_p2);
        self.buf.cmp_rr(Reg::Rcx, Reg::R12);
        self.buf.jcc(Cond::Ae, fmt_done);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(c2_p2);

        // Case 3: -6 < n && n <= 0
        self.buf.bind(fmt_check_lead);
        self.buf.cmp_r_imm32(true, Reg::R11, -6);
        self.buf.jcc(Cond::Le, fmt_sci);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'0'));
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'.'));
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.mov_rr(Reg::Rcx, Reg::R11);
        let c3_z = self.buf.new_label();
        let c3_d = self.buf.new_label();
        self.buf.bind(c3_z);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 0);
        self.buf.jcc(Cond::Ge, c3_d);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'0'));
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(c3_z);
        self.buf.bind(c3_d);
        self.buf.mov_imm32(Reg::Rcx, 0);
        let c3_dlp = self.buf.new_label();
        self.buf.bind(c3_dlp);
        self.buf.cmp_rr(Reg::Rcx, Reg::R12);
        self.buf.jcc(Cond::Ae, fmt_done);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(c3_dlp);

        // Case 4: scientific `d[.ddd]e(+|-)exp`
        self.buf.bind(fmt_sci);
        self.buf.mov_imm32(Reg::Rcx, 0);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        let sc_exp = self.buf.new_label();
        self.buf.cmp_r_imm32(true, Reg::R12, 1);
        self.buf.jcc(Cond::Be, sc_exp);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'.'));
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.mov_imm32(Reg::Rcx, 1);
        let sc_dlp = self.buf.new_label();
        self.buf.bind(sc_dlp);
        self.buf.cmp_rr(Reg::Rcx, Reg::R12);
        self.buf.jcc(Cond::Ae, sc_exp);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(sc_dlp);
        self.buf.bind(sc_exp);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'e'));
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.sub_r_imm32_sized(true, Reg::R11, 1); // e = n - 1
        let sc_pos = self.buf.new_label();
        let sc_sign_done = self.buf.new_label();
        self.buf.cmp_r_imm32(true, Reg::R11, 0);
        self.buf.jcc(Cond::Ge, sc_pos);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'-'));
        self.buf.neg_r(true, Reg::R11);
        self.buf.jmp(sc_sign_done);
        self.buf.bind(sc_pos);
        self.buf.mov_imm32(Reg::Rdx, u32::from(b'+'));
        self.buf.bind(sc_sign_done);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        // Format unsigned `e` into rev [rbp-192] (r8), reverse into cursor (rdi).
        self.buf.mov_rr(Reg::Rax, Reg::R11);
        self.buf.mov_imm32(Reg::R9, 0);
        let sc_e_lp = self.buf.new_label();
        let sc_e_cp = self.buf.new_label();
        self.buf.bind(sc_e_lp);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::R10);
        self.buf.add_r_imm32_sized(false, Reg::Rdx, i32::from(b'0'));
        self.buf.mov_mr8_indexed(Reg::R8, Reg::R9, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::R9, 1);
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::Ne, sc_e_lp);
        self.buf.bind(sc_e_cp);
        self.buf.test_rr(true, Reg::R9, Reg::R9);
        self.buf.jcc(Cond::E, fmt_done);
        self.buf.sub_r_imm32_sized(true, Reg::R9, 1);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::R8, Reg::R9);
        self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
        self.buf.jmp(sc_e_cp);

        // Allocate final String `[u64 len, bytes..., 0]`.
        self.buf.bind(fmt_done);
        self.buf.sub_rr(Reg::Rdi, Reg::Rbx); // len
        self.buf.mov_rr(Reg::R12, Reg::Rdi); // save len in r12
        self.buf.add_r_imm32_sized(true, Reg::Rdi, 16);
        self.buf.call(self.alloc_helper); // rax = string obj
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R12);
        self.buf.lea_rm_disp32(Reg::R8, Reg::Rax, 8);
        self.buf.mov_imm32(Reg::Rcx, 0);
        let fc_lp = self.buf.new_label();
        let fc_done = self.buf.new_label();
        self.buf.bind(fc_lp);
        self.buf.cmp_rr(Reg::Rcx, Reg::R12);
        self.buf.jcc(Cond::Ae, fc_done);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rbx, Reg::Rcx);
        self.buf.mov_mr8_indexed(Reg::R8, Reg::Rcx, Reg::Rdx);
        self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
        self.buf.jmp(fc_lp);
        self.buf.bind(fc_done);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.mov_mr8_indexed(Reg::R8, Reg::R12, Reg::Rdx);

        self.buf.add_rsp_imm32(168);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        self.buf.bind(fts_zero);
        self.buf.lea_rip_label(Reg::Rax, zero_str);
        self.buf.ret();
    }

    /// Emits demand-driven string runtime helpers for M2-M4 operations.
    /// Only reachable helpers are emitted, and the ~9.8 KiB Unicode 17.0.0 UAX #29 range tables
    /// are emitted only when `String.length`, `String.chars`, or `String.split` is reachable.
    ///
    /// Contract (SysV-style internal ABI, preserves `rbp, rbx, r12, r13, r14, r15`, 16-byte aligned
    /// before every `call`, never uses `rbp` or `r13` as indexed-load base, never uses `rsp`, `r12`,
    /// `rbp`, or `r13` as `mov_mr8_disp0` base):
    fn emit_string_helpers(&mut self, option_none: Label) {
        let needs = self.string_needs;
        let utf8_next_helper = self.buf.new_label();
        let ucd_class_helper = self.buf.new_label();
        let gcb_helper = self.buf.new_label();
        let grapheme_end_helper = self.buf.new_label();
        let str_from_slice_helper = self.buf.new_label();
        let str_find_helper = self.buf.new_label();
        let is_ws_helper = self.buf.new_label();

        if needs.utf8_next() {
            // _em_utf8_next(rdi = bytes_ptr, rsi = offset) -> (rax = cp, rdx = byte_len)
            self.buf.bind(utf8_next_helper);
            self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rdi, Reg::Rsi);
            let u8_multi = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::Rax, 0x80);
            self.buf.jcc(Cond::Ae, u8_multi);
            self.buf.mov_imm32(Reg::Rdx, 1);
            self.buf.ret();

            self.buf.bind(u8_multi);
            let u8_3or4 = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::Rax, 0xE0);
            self.buf.jcc(Cond::Ae, u8_3or4);
            self.buf.mov_rr(Reg::Rcx, Reg::Rsi);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.movzx_rm8_indexed(Reg::R8, Reg::Rdi, Reg::Rcx);
            self.buf.and_r_imm8(false, Reg::Rax, 0x1F);
            self.buf.shl_imm(false, Reg::Rax, 6);
            self.buf.and_r_imm8(false, Reg::R8, 0x3F);
            self.buf.or_rr(false, Reg::Rax, Reg::R8);
            self.buf.mov_imm32(Reg::Rdx, 2);
            self.buf.ret();

            self.buf.bind(u8_3or4);
            let u8_4 = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::Rax, 0xF0);
            self.buf.jcc(Cond::Ae, u8_4);
            self.buf.and_r_imm8(false, Reg::Rax, 0x0F);
            self.buf.shl_imm(false, Reg::Rax, 12);
            self.buf.mov_rr(Reg::Rcx, Reg::Rsi);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.movzx_rm8_indexed(Reg::R8, Reg::Rdi, Reg::Rcx);
            self.buf.and_r_imm8(false, Reg::R8, 0x3F);
            self.buf.shl_imm(false, Reg::R8, 6);
            self.buf.or_rr(false, Reg::Rax, Reg::R8);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.movzx_rm8_indexed(Reg::R8, Reg::Rdi, Reg::Rcx);
            self.buf.and_r_imm8(false, Reg::R8, 0x3F);
            self.buf.or_rr(false, Reg::Rax, Reg::R8);
            self.buf.mov_imm32(Reg::Rdx, 3);
            self.buf.ret();

            self.buf.bind(u8_4);
            self.buf.and_r_imm8(false, Reg::Rax, 0x07);
            self.buf.shl_imm(false, Reg::Rax, 18);
            self.buf.mov_rr(Reg::Rcx, Reg::Rsi);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.movzx_rm8_indexed(Reg::R8, Reg::Rdi, Reg::Rcx);
            self.buf.and_r_imm8(false, Reg::R8, 0x3F);
            self.buf.shl_imm(false, Reg::R8, 12);
            self.buf.or_rr(false, Reg::Rax, Reg::R8);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.movzx_rm8_indexed(Reg::R8, Reg::Rdi, Reg::Rcx);
            self.buf.and_r_imm8(false, Reg::R8, 0x3F);
            self.buf.shl_imm(false, Reg::R8, 6);
            self.buf.or_rr(false, Reg::Rax, Reg::R8);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.movzx_rm8_indexed(Reg::R8, Reg::Rdi, Reg::Rcx);
            self.buf.and_r_imm8(false, Reg::R8, 0x3F);
            self.buf.or_rr(false, Reg::Rax, Reg::R8);
            self.buf.mov_imm32(Reg::Rdx, 4);
            self.buf.ret();
        }

        if needs.str_from_slice() {
            // _em_str_from_slice(rdi = bytes_ptr, rsi = byte_len) -> rax = new_str_ptr
            self.buf.bind(str_from_slice_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12); // 2 regs -> rsp % 16 == 0
            self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // src
            self.buf.mov_rr(Reg::R12, Reg::Rsi); // len
            self.buf.mov_rr(Reg::Rdi, Reg::R12);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 16);
            self.buf.call(self.alloc_helper);
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R12);
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rax, 8); // dst cursor
            self.buf.mov_rr(Reg::Rsi, Reg::Rbx); // src cursor
            self.buf.mov_rr(Reg::Rcx, Reg::R12); // remaining
            let sfs_w8 = self.buf.new_label();
            let sfs_b1 = self.buf.new_label();
            let sfs_done = self.buf.new_label();
            self.buf.bind(sfs_w8);
            self.buf.cmp_r_imm32(true, Reg::Rcx, 8);
            self.buf.jcc(Cond::L, sfs_b1);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rsi, 0);
            self.buf.mov_mr_disp32(Reg::Rdi, 0, Reg::Rdx);
            self.buf.add_r_imm32_sized(true, Reg::Rsi, 8);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 8);
            self.buf.sub_r_imm32_sized(true, Reg::Rcx, 8);
            self.buf.jmp(sfs_w8);
            self.buf.bind(sfs_b1);
            self.buf.mov_imm32(Reg::R8, 0);
            let sfs_blp = self.buf.new_label();
            self.buf.bind(sfs_blp);
            self.buf.cmp_rr(Reg::R8, Reg::Rcx);
            self.buf.jcc(Cond::Ge, sfs_done);
            self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::R8);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::R8, Reg::Rdx);
            self.buf.add_r_imm32_sized(true, Reg::R8, 1);
            self.buf.jmp(sfs_blp);
            self.buf.bind(sfs_done);
            self.buf.mov_imm32(Reg::Rdx, 0);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }

        if needs.grapheme_tables() {
            let gcb_table = self.buf.add_rodata(gcb_table_bytes());
            let ext_pict_table = self.buf.add_rodata(ext_pict_table_bytes());
            let incb_table = self.buf.add_rodata(incb_table_bytes());

            // _em_ucd_class(rdi = table_ptr, rsi = count, rdx = cp) -> rax = cls
            self.buf.bind(ucd_class_helper);
            let ucd_zero = self.buf.new_label();
            let ucd_loop = self.buf.new_label();
            let ucd_done = self.buf.new_label();
            self.buf.test_rr(true, Reg::Rsi, Reg::Rsi);
            self.buf.jcc(Cond::E, ucd_zero);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rdi, 0);
            self.buf.mov_rr32(Reg::R8, Reg::R8);
            self.buf.cmp_rr_sized(false, Reg::Rdx, Reg::R8);
            self.buf.jcc(Cond::B, ucd_zero);
            self.buf.mov_imm32(Reg::R8, 0);
            self.buf.mov_rr(Reg::R9, Reg::Rsi);
            self.buf.bind(ucd_loop);
            self.buf.mov_rr(Reg::R10, Reg::R9);
            self.buf.sub_rr(Reg::R10, Reg::R8);
            self.buf.cmp_r_imm32(true, Reg::R10, 1);
            self.buf.jcc(Cond::Be, ucd_done);
            self.buf.shr_imm(true, Reg::R10, 1);
            self.buf.add_rr(Reg::R10, Reg::R8);
            self.buf.mov_rm_indexed8(Reg::R11, Reg::Rdi, Reg::R10);
            self.buf.mov_rr32(Reg::Rcx, Reg::R11);
            self.buf.cmp_rr_sized(false, Reg::Rcx, Reg::Rdx);
            self.buf.cmov_rr(true, Cond::Be, Reg::R8, Reg::R10);
            self.buf.cmov_rr(true, Cond::A, Reg::R9, Reg::R10);
            self.buf.jmp(ucd_loop);
            self.buf.bind(ucd_done);
            self.buf.mov_rm_indexed8(Reg::Rax, Reg::Rdi, Reg::R8);
            self.buf.mov_rr(Reg::Rcx, Reg::Rax);
            self.buf.shl_imm(true, Reg::Rcx, 8);
            self.buf.shr_imm(true, Reg::Rcx, 40);
            self.buf.cmp_rr_sized(false, Reg::Rdx, Reg::Rcx);
            self.buf.jcc(Cond::A, ucd_zero);
            self.buf.shr_imm(true, Reg::Rax, 56);
            self.buf.ret();
            self.buf.bind(ucd_zero);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.ret();

            // _em_gcb(rdi = cp) -> rax = gcb_cls
            self.buf.bind(gcb_helper);
            let gcb_not_ascii = self.buf.new_label();
            let gcb_ret_ctl = self.buf.new_label();
            let gcb_lookup = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x80);
            self.buf.jcc(Cond::Ae, gcb_not_ascii);
            let gcb_not_cr = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x0D);
            self.buf.jcc(Cond::Ne, gcb_not_cr);
            self.buf.mov_imm32(Reg::Rax, u32::from(GCB_CR));
            self.buf.ret();
            self.buf.bind(gcb_not_cr);
            let gcb_not_lf = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x0A);
            self.buf.jcc(Cond::Ne, gcb_not_lf);
            self.buf.mov_imm32(Reg::Rax, u32::from(GCB_LF));
            self.buf.ret();
            self.buf.bind(gcb_not_lf);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x20);
            self.buf.jcc(Cond::B, gcb_ret_ctl);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x7F);
            self.buf.jcc(Cond::E, gcb_ret_ctl);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.ret();
            self.buf.bind(gcb_ret_ctl);
            self.buf.mov_imm32(Reg::Rax, u32::from(GCB_CONTROL));
            self.buf.ret();
            self.buf.bind(gcb_not_ascii);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0xAC00);
            self.buf.jcc(Cond::B, gcb_lookup);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0xD7A3);
            self.buf.jcc(Cond::A, gcb_lookup);
            self.buf.mov_rr32(Reg::Rax, Reg::Rdi);
            self.buf.sub_r_imm32_sized(false, Reg::Rax, 0xAC00);
            self.buf.mov_imm32(Reg::Rdx, 0);
            self.buf.mov_imm32(Reg::Rcx, 28);
            self.buf.div_r(false, Reg::Rcx);
            self.buf.mov_imm32(Reg::Rax, u32::from(GCB_LV));
            self.buf.mov_imm32(Reg::Rcx, u32::from(GCB_LVT));
            self.buf.test_rr(false, Reg::Rdx, Reg::Rdx);
            self.buf.cmov_rr(false, Cond::Ne, Reg::Rax, Reg::Rcx);
            self.buf.ret();
            self.buf.bind(gcb_lookup);
            self.buf.mov_rr32(Reg::Rdx, Reg::Rdi);
            self.buf.lea_rip_label(Reg::Rdi, gcb_table);
            self.buf.mov_imm32(Reg::Rsi, GCB_COUNT as u32);
            self.buf.jmp(ucd_class_helper);

            // _em_grapheme_end(rdi = bytes_ptr, rsi = byte_len, rdx = start_off) -> rax = end_off
            self.buf.bind(grapheme_end_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(72); // 3 regs(24) + 72 = 96 -> rsp % 16 == 0

            self.buf.mov_rr(Reg::Rbx, Reg::Rdi);
            self.buf.mov_rr(Reg::R12, Reg::Rsi);
            self.buf.mov_rr(Reg::R13, Reg::Rdx);
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            self.buf.mov_rr(Reg::Rsi, Reg::R13);
            self.buf.call(utf8_next_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rax);
            self.buf.add_rr(Reg::R13, Reg::Rdx);

            let ge_init = self.buf.new_label();
            let ge_ret_i = self.buf.new_label();
            let ge_ret_n = self.buf.new_label();
            let ge_epilogue = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::Rax, 0x80);
            self.buf.jcc(Cond::Ae, ge_init);
            self.buf.cmp_r_imm32(false, Reg::Rax, 0x0D);
            self.buf.jcc(Cond::E, ge_init);
            self.buf.cmp_rr(Reg::R13, Reg::R12);
            self.buf.jcc(Cond::Ae, ge_ret_i);
            self.buf.movzx_rm8_indexed(Reg::Rcx, Reg::Rbx, Reg::R13);
            self.buf.cmp_r_imm32(false, Reg::Rcx, 0x80);
            self.buf.jcc(Cond::B, ge_ret_i);

            self.buf.bind(ge_init);
            self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbp, -64);
            self.buf.call(gcb_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax);
            self.buf
                .cmp_r_imm32(false, Reg::Rax, i32::from(GCB_REGIONAL_INDICATOR));
            self.buf.setcc_bool(Cond::E, Reg::Rcx);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rcx);
            self.buf.lea_rip_label(Reg::Rdi, ext_pict_table);
            self.buf.mov_imm32(Reg::Rsi, EXT_PICT_COUNT as u32);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -64);
            self.buf.call(ucd_class_helper);
            self.buf.test_rr(false, Reg::Rax, Reg::Rax);
            self.buf.setcc_bool(Cond::Ne, Reg::Rcx);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rcx);
            self.buf.lea_rip_label(Reg::Rdi, incb_table);
            self.buf.mov_imm32(Reg::Rsi, INCB_COUNT as u32);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -64);
            self.buf.call(ucd_class_helper);
            self.buf
                .cmp_r_imm32(false, Reg::Rax, i32::from(INCB_CONSONANT));
            self.buf.setcc_bool(Cond::E, Reg::Rcx);
            self.buf.mov_mr_disp32(Reg::Rbp, -56, Reg::Rcx);

            let ge_loop = self.buf.new_label();
            let ge_keep = self.buf.new_label();
            let ge_check_non_ctl = self.buf.new_label();
            let ge_check_gb7 = self.buf.new_label();
            let ge_check_gb8 = self.buf.new_label();
            let ge_check_gb9 = self.buf.new_label();

            self.buf.bind(ge_loop);
            self.buf.cmp_rr(Reg::R13, Reg::R12);
            self.buf.jcc(Cond::Ae, ge_ret_n);
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            self.buf.mov_rr(Reg::Rsi, Reg::R13);
            self.buf.call(utf8_next_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rax);
            self.buf.mov_mr_disp32(Reg::Rbp, -72, Reg::Rdx);
            self.buf.mov_rr(Reg::Rdi, Reg::Rax);
            self.buf.call(gcb_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -80, Reg::Rax);
            self.buf.lea_rip_label(Reg::Rdi, incb_table);
            self.buf.mov_imm32(Reg::Rsi, INCB_COUNT as u32);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -64);
            self.buf.call(ucd_class_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -88, Reg::Rax);
            self.buf.lea_rip_label(Reg::Rdi, ext_pict_table);
            self.buf.mov_imm32(Reg::Rsi, EXT_PICT_COUNT as u32);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -64);
            self.buf.call(ucd_class_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -96, Reg::Rax);

            self.buf.mov_rm_disp32(Reg::R8, Reg::Rbp, -32);
            self.buf.mov_rm_disp32(Reg::R9, Reg::Rbp, -80);
            self.buf.mov_rm_disp32(Reg::R10, Reg::Rbp, -88);

            self.buf.cmp_r_imm32(false, Reg::R8, i32::from(GCB_CR));
            self.buf.jcc(Cond::Ne, ge_check_non_ctl);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_LF));
            self.buf.jcc(Cond::E, ge_keep);
            self.buf.jmp(ge_ret_i);

            self.buf.bind(ge_check_non_ctl);
            self.buf.cmp_r_imm32(false, Reg::R8, i32::from(GCB_CONTROL));
            self.buf.jcc(Cond::E, ge_ret_i);
            self.buf.cmp_r_imm32(false, Reg::R8, i32::from(GCB_LF));
            self.buf.jcc(Cond::E, ge_ret_i);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_CONTROL));
            self.buf.jcc(Cond::E, ge_ret_i);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_CR));
            self.buf.jcc(Cond::E, ge_ret_i);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_LF));
            self.buf.jcc(Cond::E, ge_ret_i);

            self.buf.cmp_r_imm32(false, Reg::R8, i32::from(GCB_L));
            self.buf.jcc(Cond::Ne, ge_check_gb7);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_L));
            self.buf.jcc(Cond::E, ge_keep);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_V));
            self.buf.jcc(Cond::E, ge_keep);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_LV));
            self.buf.jcc(Cond::E, ge_keep);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_LVT));
            self.buf.jcc(Cond::E, ge_keep);

            self.buf.bind(ge_check_gb7);
            let ge_gb7_match = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::R8, i32::from(GCB_LV));
            self.buf.jcc(Cond::E, ge_gb7_match);
            self.buf.cmp_r_imm32(false, Reg::R8, i32::from(GCB_V));
            self.buf.jcc(Cond::Ne, ge_check_gb8);
            self.buf.bind(ge_gb7_match);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_V));
            self.buf.jcc(Cond::E, ge_keep);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_T));
            self.buf.jcc(Cond::E, ge_keep);

            self.buf.bind(ge_check_gb8);
            let ge_gb8_match = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::R8, i32::from(GCB_LVT));
            self.buf.jcc(Cond::E, ge_gb8_match);
            self.buf.cmp_r_imm32(false, Reg::R8, i32::from(GCB_T));
            self.buf.jcc(Cond::Ne, ge_check_gb9);
            self.buf.bind(ge_gb8_match);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_T));
            self.buf.jcc(Cond::E, ge_keep);

            self.buf.bind(ge_check_gb9);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_EXTEND));
            self.buf.jcc(Cond::E, ge_keep);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_ZWJ));
            self.buf.jcc(Cond::E, ge_keep);
            self.buf
                .cmp_r_imm32(false, Reg::R9, i32::from(GCB_SPACING_MARK));
            self.buf.jcc(Cond::E, ge_keep);
            self.buf.cmp_r_imm32(false, Reg::R8, i32::from(GCB_PREPEND));
            self.buf.jcc(Cond::E, ge_keep);

            let ge_check_gb11 = self.buf.new_label();
            self.buf
                .cmp_r_imm32(false, Reg::R10, i32::from(INCB_CONSONANT));
            self.buf.jcc(Cond::Ne, ge_check_gb11);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -56);
            self.buf.cmp_r_imm32(false, Reg::Rcx, 2);
            self.buf.jcc(Cond::E, ge_keep);

            self.buf.bind(ge_check_gb11);
            let ge_check_gb12 = self.buf.new_label();
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -40);
            self.buf.cmp_r_imm32(false, Reg::Rcx, 2);
            self.buf.jcc(Cond::Ne, ge_check_gb12);
            self.buf.test_rr(false, Reg::Rax, Reg::Rax);
            self.buf.jcc(Cond::Ne, ge_keep);

            self.buf.bind(ge_check_gb12);
            self.buf
                .cmp_r_imm32(false, Reg::R8, i32::from(GCB_REGIONAL_INDICATOR));
            self.buf.jcc(Cond::Ne, ge_ret_i);
            self.buf
                .cmp_r_imm32(false, Reg::R9, i32::from(GCB_REGIONAL_INDICATOR));
            self.buf.jcc(Cond::Ne, ge_ret_i);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -48);
            self.buf.and_r_imm8(false, Reg::Rcx, 1);
            self.buf.test_rr(false, Reg::Rcx, Reg::Rcx);
            self.buf.jcc(Cond::Ne, ge_keep);
            self.buf.jmp(ge_ret_i);

            self.buf.bind(ge_keep);
            let ge_ep_1 = self.buf.new_label();
            let ge_ep_zero = self.buf.new_label();
            let ge_ep_done = self.buf.new_label();
            self.buf.test_rr(false, Reg::Rax, Reg::Rax);
            self.buf.jcc(Cond::Ne, ge_ep_1);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -40);
            self.buf.cmp_r_imm32(false, Reg::Rcx, 1);
            self.buf.jcc(Cond::Ne, ge_ep_zero);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_EXTEND));
            self.buf.jcc(Cond::E, ge_ep_1);
            self.buf.cmp_r_imm32(false, Reg::R9, i32::from(GCB_ZWJ));
            self.buf.jcc(Cond::Ne, ge_ep_zero);
            self.buf.mov_imm32(Reg::Rcx, 2);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rcx);
            self.buf.jmp(ge_ep_done);
            self.buf.bind(ge_ep_1);
            self.buf.mov_imm32(Reg::Rcx, 1);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rcx);
            self.buf.jmp(ge_ep_done);
            self.buf.bind(ge_ep_zero);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rcx);
            self.buf.bind(ge_ep_done);

            let ge_ri_zero = self.buf.new_label();
            let ge_ri_done = self.buf.new_label();
            self.buf
                .cmp_r_imm32(false, Reg::R9, i32::from(GCB_REGIONAL_INDICATOR));
            self.buf.jcc(Cond::Ne, ge_ri_zero);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -48);
            self.buf.add_r_imm32_sized(false, Reg::Rcx, 1);
            self.buf.and_u8_mask(Reg::Rcx);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rcx);
            self.buf.jmp(ge_ri_done);
            self.buf.bind(ge_ri_zero);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rcx);
            self.buf.bind(ge_ri_done);

            let ge_ch_check_link = self.buf.new_label();
            let ge_ch_check_ext = self.buf.new_label();
            let ge_ch_zero = self.buf.new_label();
            let ge_ch_done = self.buf.new_label();
            self.buf
                .cmp_r_imm32(false, Reg::R10, i32::from(INCB_CONSONANT));
            self.buf.jcc(Cond::Ne, ge_ch_check_link);
            self.buf.mov_imm32(Reg::Rcx, 1);
            self.buf.mov_mr_disp32(Reg::Rbp, -56, Reg::Rcx);
            self.buf.jmp(ge_ch_done);
            self.buf.bind(ge_ch_check_link);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -56);
            self.buf.cmp_r_imm32(false, Reg::Rcx, 1);
            self.buf.jcc(Cond::B, ge_ch_zero);
            self.buf
                .cmp_r_imm32(false, Reg::R10, i32::from(INCB_LINKER));
            self.buf.jcc(Cond::Ne, ge_ch_check_ext);
            self.buf.mov_imm32(Reg::Rcx, 2);
            self.buf.mov_mr_disp32(Reg::Rbp, -56, Reg::Rcx);
            self.buf.jmp(ge_ch_done);
            self.buf.bind(ge_ch_check_ext);
            self.buf
                .cmp_r_imm32(false, Reg::R10, i32::from(INCB_EXTEND));
            self.buf.jcc(Cond::E, ge_ch_done);
            self.buf.bind(ge_ch_zero);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -56, Reg::Rcx);
            self.buf.bind(ge_ch_done);

            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::R9);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -72);
            self.buf.add_rr(Reg::R13, Reg::Rdx);
            self.buf.jmp(ge_loop);

            self.buf.bind(ge_ret_n);
            self.buf.mov_rr(Reg::Rax, Reg::R12);
            self.buf.jmp(ge_epilogue);
            self.buf.bind(ge_ret_i);
            self.buf.mov_rr(Reg::Rax, Reg::R13);
            self.buf.bind(ge_epilogue);
            self.buf.add_rsp_imm32(72);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }

        if needs.string_length {
            // _em_string_length(rdi = borrowed_str_ptr) -> rax = grapheme_count
            self.buf.bind(self.string_length_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(24);
            self.buf.lea_rm_disp32(Reg::Rbx, Reg::Rdi, 8);
            self.buf.mov_rm_disp32(Reg::R12, Reg::Rdi, 0);
            self.buf.mov_imm32(Reg::R13, 0);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax);
            let sl_loop = self.buf.new_label();
            let sl_done = self.buf.new_label();
            self.buf.bind(sl_loop);
            self.buf.cmp_rr(Reg::R13, Reg::R12);
            self.buf.jcc(Cond::Ae, sl_done);
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            self.buf.mov_rr(Reg::Rsi, Reg::R12);
            self.buf.mov_rr(Reg::Rdx, Reg::R13);
            self.buf.call(grapheme_end_helper);
            self.buf.mov_rr(Reg::R13, Reg::Rax);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -32);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rcx);
            self.buf.jmp(sl_loop);
            self.buf.bind(sl_done);
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -32);
            self.buf.add_rsp_imm32(24);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }

        if needs.string_chars {
            // _em_string_chars(rdi = borrowed_str_ptr) -> rax = List[String]
            // Slots: [rbp-32]=head, [rbp-40]=tail, [rbp-48]=end/seg.
            self.buf.bind(self.string_chars_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp % 16 == 0
            self.buf.lea_rm_disp32(Reg::Rbx, Reg::Rdi, 8);
            self.buf.mov_rm_disp32(Reg::R12, Reg::Rdi, 0);
            self.buf.mov_imm32(Reg::R13, 0);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rax);
            let sc_loop = self.buf.new_label();
            let sc_done = self.buf.new_label();
            let sc_first = self.buf.new_label();
            let sc_linked = self.buf.new_label();
            self.buf.bind(sc_loop);
            self.buf.cmp_rr(Reg::R13, Reg::R12);
            self.buf.jcc(Cond::Ae, sc_done);
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            self.buf.mov_rr(Reg::Rsi, Reg::R12);
            self.buf.mov_rr(Reg::Rdx, Reg::R13);
            self.buf.call(grapheme_end_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rax); // end
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            self.buf.add_rr(Reg::Rdi, Reg::R13);
            self.buf.mov_rr(Reg::Rsi, Reg::Rax);
            self.buf.sub_rr(Reg::Rsi, Reg::R13);
            self.buf.mov_rr(Reg::R13, Reg::Rax); // advance i = end
            self.buf.call(str_from_slice_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rax); // seg
            self.buf.mov_imm32(Reg::Rdi, 16);
            self.buf.mov_imm32(Reg::Rsi, 3); // List[String] cons: head + tail refs
            self.buf.call(self.alloc_rc_helper);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -48);
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::Rcx);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -40);
            self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
            self.buf.jcc(Cond::E, sc_first);
            self.buf.mov_mr_disp32(Reg::Rdx, 8, Reg::Rax);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rax);
            self.buf.jmp(sc_linked);
            self.buf.bind(sc_first);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rax);
            self.buf.bind(sc_linked);
            self.buf.jmp(sc_loop);
            self.buf.bind(sc_done);
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -32);
            self.buf.add_rsp_imm32(24);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }

        if needs.str_find() {
            // _em_str_find(rdi = s, rsi = sub, rdx = from) -> rax = i64 offset or -1 (leaf)
            self.buf.bind(str_find_helper);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rdi, 0); // n
            self.buf.mov_rm_disp32(Reg::R9, Reg::Rsi, 0); // m
            let sf_nonempty = self.buf.new_label();
            let sf_not_found = self.buf.new_label();
            self.buf.test_rr(true, Reg::R9, Reg::R9);
            self.buf.jcc(Cond::Ne, sf_nonempty);
            self.buf.mov_rr(Reg::Rax, Reg::Rdx);
            self.buf.ret();
            self.buf.bind(sf_nonempty);
            self.buf.cmp_rr(Reg::R9, Reg::R8);
            self.buf.jcc(Cond::A, sf_not_found);
            self.buf.sub_rr(Reg::R8, Reg::R9); // limit = n - m
            self.buf.cmp_rr(Reg::Rdx, Reg::R8);
            self.buf.jcc(Cond::A, sf_not_found);
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rdi, 8); // hay
            self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rsi, 8); // needle
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.movzx_rm8_indexed(Reg::R10, Reg::Rsi, Reg::Rcx); // needle[0]
            let sf_outer = self.buf.new_label();
            let sf_inner = self.buf.new_label();
            let sf_next = self.buf.new_label();
            let sf_found = self.buf.new_label();
            self.buf.bind(sf_outer);
            self.buf.cmp_rr(Reg::Rdx, Reg::R8);
            self.buf.jcc(Cond::A, sf_not_found);
            self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rdi, Reg::Rdx);
            self.buf.cmp_rr_sized(false, Reg::Rax, Reg::R10);
            self.buf.jcc(Cond::Ne, sf_next);
            self.buf.mov_imm32(Reg::Rcx, 1); // j = 1
            self.buf.bind(sf_inner);
            self.buf.cmp_rr(Reg::Rcx, Reg::R9);
            self.buf.jcc(Cond::Ae, sf_found);
            self.buf.mov_rr(Reg::R11, Reg::Rdx);
            self.buf.add_rr(Reg::R11, Reg::Rcx);
            self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rdi, Reg::R11);
            self.buf.movzx_rm8_indexed(Reg::R11, Reg::Rsi, Reg::Rcx);
            self.buf.cmp_rr_sized(false, Reg::Rax, Reg::R11);
            self.buf.jcc(Cond::Ne, sf_next);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.jmp(sf_inner);
            self.buf.bind(sf_next);
            self.buf.add_r_imm32_sized(true, Reg::Rdx, 1);
            self.buf.jmp(sf_outer);
            self.buf.bind(sf_found);
            self.buf.mov_rr(Reg::Rax, Reg::Rdx);
            self.buf.ret();
            self.buf.bind(sf_not_found);
            self.buf.mov_imm64(Reg::Rax, u64::MAX);
            self.buf.ret();
        }

        if needs.contains {
            // _em_string_contains(rdi = s, rsi = sub) -> rax = 0|1
            self.buf.bind(self.string_contains_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.mov_imm32(Reg::Rdx, 0);
            self.buf.call(str_find_helper);
            self.buf.cmp_r_imm32(true, Reg::Rax, 0);
            self.buf.setcc_bool(Cond::Ge, Reg::Rax);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }

        if needs.starts_with {
            // _em_string_starts_with(rdi = s, rsi = prefix) -> rax = 0|1 (leaf)
            self.buf.bind(self.string_starts_with_helper);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rdi, 0);
            self.buf.mov_rm_disp32(Reg::R9, Reg::Rsi, 0);
            let sw_no = self.buf.new_label();
            let sw_yes = self.buf.new_label();
            let sw_loop = self.buf.new_label();
            self.buf.cmp_rr(Reg::R9, Reg::R8);
            self.buf.jcc(Cond::A, sw_no);
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rdi, 8);
            self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rsi, 8);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.bind(sw_loop);
            self.buf.cmp_rr(Reg::Rcx, Reg::R9);
            self.buf.jcc(Cond::Ae, sw_yes);
            self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rdi, Reg::Rcx);
            self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
            self.buf.cmp_rr_sized(false, Reg::Rax, Reg::Rdx);
            self.buf.jcc(Cond::Ne, sw_no);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.jmp(sw_loop);
            self.buf.bind(sw_yes);
            self.buf.mov_imm32(Reg::Rax, 1);
            self.buf.ret();
            self.buf.bind(sw_no);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.ret();
        }

        if needs.ends_with {
            // _em_string_ends_with(rdi = s, rsi = suffix) -> rax = 0|1 (leaf)
            self.buf.bind(self.string_ends_with_helper);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rdi, 0);
            self.buf.mov_rm_disp32(Reg::R9, Reg::Rsi, 0);
            let ew_no = self.buf.new_label();
            let ew_yes = self.buf.new_label();
            let ew_loop = self.buf.new_label();
            self.buf.cmp_rr(Reg::R9, Reg::R8);
            self.buf.jcc(Cond::A, ew_no);
            self.buf.sub_rr(Reg::R8, Reg::R9);
            self.buf.add_rr(Reg::Rdi, Reg::R8);
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rdi, 8);
            self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rsi, 8);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.bind(ew_loop);
            self.buf.cmp_rr(Reg::Rcx, Reg::R9);
            self.buf.jcc(Cond::Ae, ew_yes);
            self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rdi, Reg::Rcx);
            self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
            self.buf.cmp_rr_sized(false, Reg::Rax, Reg::Rdx);
            self.buf.jcc(Cond::Ne, ew_no);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.jmp(ew_loop);
            self.buf.bind(ew_yes);
            self.buf.mov_imm32(Reg::Rax, 1);
            self.buf.ret();
            self.buf.bind(ew_no);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.ret();
        }

        if needs.string_split {
            // _em_string_split(rdi = s, rsi = sep) -> rax = List[String]
            // Slots: [rbp-32]=n, [rbp-40]=m, [rbp-48]=head, [rbp-56]=tail, [rbp-64]=at/seg.
            self.buf.bind(self.string_split_helper);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rsi, 0);
            let sp_nonempty = self.buf.new_label();
            self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
            self.buf.jcc(Cond::Ne, sp_nonempty);
            self.buf.jmp(self.string_chars_helper);

            self.buf.bind(sp_nonempty);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(40); // 3 regs(24) + 40 = 64 -> rsp % 16 == 0
            self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // s
            self.buf.mov_rr(Reg::R12, Reg::Rsi); // sep
            self.buf.mov_imm32(Reg::R13, 0); // start
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbx, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax); // n
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rcx); // m
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rax); // head
            self.buf.mov_mr_disp32(Reg::Rbp, -56, Reg::Rax); // tail

            let sp_loop = self.buf.new_label();
            let sp_last = self.buf.new_label();
            let sp_first = self.buf.new_label();
            let sp_linked = self.buf.new_label();
            let sp_last_first = self.buf.new_label();
            let sp_done = self.buf.new_label();

            self.buf.bind(sp_loop);
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            self.buf.mov_rr(Reg::Rsi, Reg::R12);
            self.buf.mov_rr(Reg::Rdx, Reg::R13);
            self.buf.call(str_find_helper);
            self.buf.cmp_r_imm32(true, Reg::Rax, 0);
            self.buf.jcc(Cond::L, sp_last);
            self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rax); // at
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rbx, 8);
            self.buf.add_rr(Reg::Rdi, Reg::R13);
            self.buf.mov_rr(Reg::Rsi, Reg::Rax);
            self.buf.sub_rr(Reg::Rsi, Reg::R13);
            self.buf.mov_rr(Reg::R13, Reg::Rax);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -40);
            self.buf.add_rr(Reg::R13, Reg::Rcx); // start = at + m
            self.buf.call(str_from_slice_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rax);
            self.buf.mov_imm32(Reg::Rdi, 16);
            self.buf.mov_imm32(Reg::Rsi, 3); // List[String] cons: head + tail refs
            self.buf.call(self.alloc_rc_helper);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::Rcx);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -56);
            self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
            self.buf.jcc(Cond::E, sp_first);
            self.buf.mov_mr_disp32(Reg::Rdx, 8, Reg::Rax);
            self.buf.mov_mr_disp32(Reg::Rbp, -56, Reg::Rax);
            self.buf.jmp(sp_linked);
            self.buf.bind(sp_first);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rax);
            self.buf.mov_mr_disp32(Reg::Rbp, -56, Reg::Rax);
            self.buf.bind(sp_linked);
            self.buf.jmp(sp_loop);

            self.buf.bind(sp_last);
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rbx, 8);
            self.buf.add_rr(Reg::Rdi, Reg::R13);
            self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rbp, -32);
            self.buf.sub_rr(Reg::Rsi, Reg::R13);
            self.buf.call(str_from_slice_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -64, Reg::Rax);
            self.buf.mov_imm32(Reg::Rdi, 16);
            self.buf.mov_imm32(Reg::Rsi, 3); // List[String] cons: head + tail refs
            self.buf.call(self.alloc_rc_helper);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -64);
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::Rcx);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -56);
            self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
            self.buf.jcc(Cond::E, sp_last_first);
            self.buf.mov_mr_disp32(Reg::Rdx, 8, Reg::Rax);
            self.buf.jmp(sp_done);
            self.buf.bind(sp_last_first);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rax);
            self.buf.bind(sp_done);
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -48);
            self.buf.add_rsp_imm32(40);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }

        if needs.string_trim {
            // _em_is_white_space(rdi = cp) -> rax = 0|1 (leaf; exact 25 Unicode White_Space scalars)
            self.buf.bind(is_ws_helper);
            let ws_yes = self.buf.new_label();
            let ws_no = self.buf.new_label();
            let ws_not_ascii = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x20);
            self.buf.jcc(Cond::E, ws_yes);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x09);
            self.buf.jcc(Cond::B, ws_no);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x0D);
            self.buf.jcc(Cond::Be, ws_yes);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x80);
            self.buf.jcc(Cond::Ae, ws_not_ascii);
            self.buf.jmp(ws_no);
            self.buf.bind(ws_not_ascii);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x85);
            self.buf.jcc(Cond::E, ws_yes);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0xA0);
            self.buf.jcc(Cond::E, ws_yes);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x1680);
            self.buf.jcc(Cond::E, ws_yes);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x2000);
            self.buf.jcc(Cond::B, ws_no);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x200A);
            self.buf.jcc(Cond::Be, ws_yes);
            for ws_cp in [0x2028i32, 0x2029, 0x202F, 0x205F, 0x3000] {
                self.buf.cmp_r_imm32(false, Reg::Rdi, ws_cp);
                self.buf.jcc(Cond::E, ws_yes);
            }
            self.buf.bind(ws_no);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.ret();
            self.buf.bind(ws_yes);
            self.buf.mov_imm32(Reg::Rax, 1);
            self.buf.ret();

            // _em_string_trim(rdi = borrowed_str_ptr) -> rax = String
            // Saved: rbx = bytes_ptr, r12 = start, r13 = end.
            // Slots: [rbp-32]=s, [rbp-40]=n, [rbp-48]=len/at.
            self.buf.bind(self.string_trim_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp % 16 == 0
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rdi);
            self.buf.lea_rm_disp32(Reg::Rbx, Reg::Rdi, 8);
            self.buf.mov_rm_disp32(Reg::R13, Reg::Rdi, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::R13);
            self.buf.mov_imm32(Reg::R12, 0);

            let tr_fwd = self.buf.new_label();
            let tr_bwd = self.buf.new_label();
            let tr_bwd_seek = self.buf.new_label();
            let tr_bwd_dec = self.buf.new_label();
            let tr_slice = self.buf.new_label();
            let tr_alloc = self.buf.new_label();
            let tr_done = self.buf.new_label();

            self.buf.bind(tr_fwd);
            self.buf.cmp_rr(Reg::R12, Reg::R13);
            self.buf.jcc(Cond::Ae, tr_bwd);
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            self.buf.mov_rr(Reg::Rsi, Reg::R12);
            self.buf.call(utf8_next_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rdx);
            self.buf.mov_rr(Reg::Rdi, Reg::Rax);
            self.buf.call(is_ws_helper);
            self.buf.test_rr(false, Reg::Rax, Reg::Rax);
            self.buf.jcc(Cond::E, tr_bwd);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -48);
            self.buf.add_rr(Reg::R12, Reg::Rdx);
            self.buf.jmp(tr_fwd);

            self.buf.bind(tr_bwd);
            self.buf.cmp_rr(Reg::R13, Reg::R12);
            self.buf.jcc(Cond::Be, tr_slice);
            self.buf.mov_rr(Reg::Rcx, Reg::R13);
            self.buf.sub_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.mov_imm32(Reg::R8, 0xC0);
            self.buf.bind(tr_bwd_seek);
            self.buf.cmp_rr(Reg::Rcx, Reg::R12);
            self.buf.jcc(Cond::Be, tr_bwd_dec);
            self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rbx, Reg::Rcx);
            self.buf.and_rr(false, Reg::Rax, Reg::R8);
            self.buf.cmp_r_imm32(false, Reg::Rax, 0x80);
            self.buf.jcc(Cond::Ne, tr_bwd_dec);
            self.buf.sub_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.jmp(tr_bwd_seek);
            self.buf.bind(tr_bwd_dec);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rcx);
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            self.buf.mov_rr(Reg::Rsi, Reg::Rcx);
            self.buf.call(utf8_next_helper);
            self.buf.mov_rr(Reg::Rdi, Reg::Rax);
            self.buf.call(is_ws_helper);
            self.buf.test_rr(false, Reg::Rax, Reg::Rax);
            self.buf.jcc(Cond::E, tr_slice);
            self.buf.mov_rm_disp32(Reg::R13, Reg::Rbp, -48);
            self.buf.jmp(tr_bwd);

            self.buf.bind(tr_slice);
            self.buf.test_rr(true, Reg::R12, Reg::R12);
            self.buf.jcc(Cond::Ne, tr_alloc);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -40);
            self.buf.cmp_rr(Reg::R13, Reg::Rcx);
            self.buf.jcc(Cond::Ne, tr_alloc);
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -32);
            self.emit_inline_dup(Reg::Rax);
            self.buf.jmp(tr_done);
            self.buf.bind(tr_alloc);
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            self.buf.add_rr(Reg::Rdi, Reg::R12);
            self.buf.mov_rr(Reg::Rsi, Reg::R13);
            self.buf.sub_rr(Reg::Rsi, Reg::R12);
            self.buf.call(str_from_slice_helper);
            self.buf.bind(tr_done);
            self.buf.add_rsp_imm32(24);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }

        if needs.ascii_case {
            // _em_ascii_case(rdi = s, rsi = lo, rdx = hi) -> rax = String
            // Slots: [rbp-32]=lo, [rbp-40]=hi.
            self.buf.bind(self.ascii_case_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp % 16 == 0
            self.buf.mov_rr(Reg::Rbx, Reg::Rdi);
            self.buf.mov_rm_disp32(Reg::R12, Reg::Rbx, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rsi);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rdx);
            self.buf.mov_rr(Reg::Rdi, Reg::R12);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 16);
            self.buf.call(self.alloc_helper);
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::R12);
            self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rbx, 8);
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rax, 8);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rbp, -32);
            self.buf.mov_rm_disp32(Reg::R9, Reg::Rbp, -40);
            self.buf.mov_imm32(Reg::R10, 0x20);
            self.buf.mov_imm32(Reg::Rcx, 0);
            let ac_loop = self.buf.new_label();
            let ac_store = self.buf.new_label();
            let ac_done = self.buf.new_label();
            self.buf.bind(ac_loop);
            self.buf.cmp_rr(Reg::Rcx, Reg::R12);
            self.buf.jcc(Cond::Ae, ac_done);
            self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
            self.buf.cmp_rr_sized(false, Reg::Rdx, Reg::R8);
            self.buf.jcc(Cond::B, ac_store);
            self.buf.cmp_rr_sized(false, Reg::Rdx, Reg::R9);
            self.buf.jcc(Cond::A, ac_store);
            self.buf.xor_rr(false, Reg::Rdx, Reg::R10);
            self.buf.bind(ac_store);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.jmp(ac_loop);
            self.buf.bind(ac_done);
            self.buf.mov_imm32(Reg::Rdx, 0);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::R12, Reg::Rdx);
            self.buf.add_rsp_imm32(24);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }

        if needs.code_points {
            // _em_string_code_points(rdi = borrowed_str_ptr) -> rax = List[Int]
            // Slots: [rbp-32]=head, [rbp-40]=tail, [rbp-48]=cp.
            self.buf.bind(self.string_code_points_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(24);
            self.buf.lea_rm_disp32(Reg::Rbx, Reg::Rdi, 8);
            self.buf.mov_rm_disp32(Reg::R12, Reg::Rdi, 0);
            self.buf.mov_imm32(Reg::R13, 0);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rax);
            let cp_loop = self.buf.new_label();
            let cp_first = self.buf.new_label();
            let cp_linked = self.buf.new_label();
            let cp_done = self.buf.new_label();
            self.buf.bind(cp_loop);
            self.buf.cmp_rr(Reg::R13, Reg::R12);
            self.buf.jcc(Cond::Ae, cp_done);
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            self.buf.mov_rr(Reg::Rsi, Reg::R13);
            self.buf.call(utf8_next_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -48, Reg::Rax);
            self.buf.add_rr(Reg::R13, Reg::Rdx);
            self.buf.mov_imm32(Reg::Rdi, 16);
            self.buf.mov_imm32(Reg::Rsi, 2); // List[Int] cons: tail ref
            self.buf.call(self.alloc_rc_helper);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -48);
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::Rcx);
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rbp, -40);
            self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
            self.buf.jcc(Cond::E, cp_first);
            self.buf.mov_mr_disp32(Reg::Rdx, 8, Reg::Rax);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rax);
            self.buf.jmp(cp_linked);
            self.buf.bind(cp_first);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax);
            self.buf.mov_mr_disp32(Reg::Rbp, -40, Reg::Rax);
            self.buf.bind(cp_linked);
            self.buf.jmp(cp_loop);
            self.buf.bind(cp_done);
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -32);
            self.buf.add_rsp_imm32(24);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }

        if needs.from_code_point {
            // _em_string_from_code_point(rdi = cp_i32) -> rax = Option[String]
            self.buf.bind(self.string_from_code_point_helper);
            self.buf.mov_rr32(Reg::Rdi, Reg::Rdi);
            let fcp_none = self.buf.new_label();
            let fcp_ok = self.buf.new_label();
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0x10_FFFF);
            self.buf.jcc(Cond::A, fcp_none);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0xD800);
            self.buf.jcc(Cond::B, fcp_ok);
            self.buf.cmp_r_imm32(false, Reg::Rdi, 0xDFFF);
            self.buf.jcc(Cond::Be, fcp_none);

            self.buf.bind(fcp_ok);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12); // 2 regs -> rsp % 16 == 0
            self.buf.mov_rr32(Reg::Rbx, Reg::Rdi);
            self.buf.mov_imm32(Reg::Rdi, 16);
            self.buf.call(self.alloc_helper);
            self.buf.mov_rr(Reg::R12, Reg::Rax); // str_obj
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::R12, 8); // bytes ptr (safe base!)

            let fcp_2 = self.buf.new_label();
            let fcp_3 = self.buf.new_label();
            let fcp_4 = self.buf.new_label();
            let fcp_wrap = self.buf.new_label();

            self.buf.cmp_r_imm32(false, Reg::Rbx, 0x80);
            self.buf.jcc(Cond::Ae, fcp_2);
            self.buf.mov_imm32(Reg::Rcx, 1);
            self.buf.mov_mr_disp32(Reg::R12, 0, Reg::Rcx);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rbx);
            self.buf.mov_imm32(Reg::Rcx, 1);
            self.buf.mov_imm32(Reg::Rdx, 0);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.jmp(fcp_wrap);

            self.buf.bind(fcp_2);
            self.buf.cmp_r_imm32(false, Reg::Rbx, 0x800);
            self.buf.jcc(Cond::Ae, fcp_3);
            self.buf.mov_imm32(Reg::Rcx, 2);
            self.buf.mov_mr_disp32(Reg::R12, 0, Reg::Rcx);
            self.buf.mov_rr32(Reg::Rdx, Reg::Rbx);
            self.buf.shr_imm(false, Reg::Rdx, 6);
            self.buf.mov_imm32(Reg::R8, 0xC0);
            self.buf.or_rr(false, Reg::Rdx, Reg::R8);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.mov_rr32(Reg::Rdx, Reg::Rbx);
            self.buf.and_r_imm8(false, Reg::Rdx, 0x3F);
            self.buf.mov_imm32(Reg::R8, 0x80);
            self.buf.or_rr(false, Reg::Rdx, Reg::R8);
            self.buf.mov_imm32(Reg::Rcx, 1);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.mov_imm32(Reg::Rcx, 2);
            self.buf.mov_imm32(Reg::Rdx, 0);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.jmp(fcp_wrap);

            self.buf.bind(fcp_3);
            self.buf.cmp_r_imm32(false, Reg::Rbx, 0xFFFF);
            self.buf.jcc(Cond::A, fcp_4);
            self.buf.mov_imm32(Reg::Rcx, 3);
            self.buf.mov_mr_disp32(Reg::R12, 0, Reg::Rcx);
            self.buf.mov_imm32(Reg::R8, 0x80);
            self.buf.mov_rr32(Reg::Rdx, Reg::Rbx);
            self.buf.shr_imm(false, Reg::Rdx, 12);
            self.buf.mov_imm32(Reg::R9, 0xE0);
            self.buf.or_rr(false, Reg::Rdx, Reg::R9);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.mov_rr32(Reg::Rdx, Reg::Rbx);
            self.buf.shr_imm(false, Reg::Rdx, 6);
            self.buf.and_r_imm8(false, Reg::Rdx, 0x3F);
            self.buf.or_rr(false, Reg::Rdx, Reg::R8);
            self.buf.mov_imm32(Reg::Rcx, 1);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.mov_rr32(Reg::Rdx, Reg::Rbx);
            self.buf.and_r_imm8(false, Reg::Rdx, 0x3F);
            self.buf.or_rr(false, Reg::Rdx, Reg::R8);
            self.buf.mov_imm32(Reg::Rcx, 2);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.mov_imm32(Reg::Rcx, 3);
            self.buf.mov_imm32(Reg::Rdx, 0);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.jmp(fcp_wrap);

            self.buf.bind(fcp_4);
            self.buf.mov_imm32(Reg::Rcx, 4);
            self.buf.mov_mr_disp32(Reg::R12, 0, Reg::Rcx);
            self.buf.mov_imm32(Reg::R8, 0x80);
            self.buf.mov_rr32(Reg::Rdx, Reg::Rbx);
            self.buf.shr_imm(false, Reg::Rdx, 18);
            self.buf.mov_imm32(Reg::R9, 0xF0);
            self.buf.or_rr(false, Reg::Rdx, Reg::R9);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.mov_rr32(Reg::Rdx, Reg::Rbx);
            self.buf.shr_imm(false, Reg::Rdx, 12);
            self.buf.and_r_imm8(false, Reg::Rdx, 0x3F);
            self.buf.or_rr(false, Reg::Rdx, Reg::R8);
            self.buf.mov_imm32(Reg::Rcx, 1);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.mov_rr32(Reg::Rdx, Reg::Rbx);
            self.buf.shr_imm(false, Reg::Rdx, 6);
            self.buf.and_r_imm8(false, Reg::Rdx, 0x3F);
            self.buf.or_rr(false, Reg::Rdx, Reg::R8);
            self.buf.mov_imm32(Reg::Rcx, 2);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.mov_rr32(Reg::Rdx, Reg::Rbx);
            self.buf.and_r_imm8(false, Reg::Rdx, 0x3F);
            self.buf.or_rr(false, Reg::Rdx, Reg::R8);
            self.buf.mov_imm32(Reg::Rcx, 3);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
            self.buf.mov_imm32(Reg::Rcx, 4);
            self.buf.mov_imm32(Reg::Rdx, 0);
            self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);

            self.buf.bind(fcp_wrap);
            self.buf.mov_imm32(Reg::Rdi, 16);
            self.buf.mov_imm32(Reg::Rsi, 2); // Some(String): field 0 at slot 1 is ref
            self.buf.call(self.alloc_rc_helper);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
            self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::R12);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();

            self.buf.bind(fcp_none);
            self.buf.lea_rip_label(Reg::Rax, option_none);
            self.buf.ret();
        }

        if needs.str_cmp {
            // _em_str_eq(rdi = a, rsi = b) -> rax = 0|1 (leaf)
            self.buf.bind(self.str_eq_helper);
            let eq_yes = self.buf.new_label();
            let eq_no = self.buf.new_label();
            let eq_loop = self.buf.new_label();
            self.buf.cmp_rr(Reg::Rdi, Reg::Rsi);
            self.buf.jcc(Cond::E, eq_yes);
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rdi, 0);
            self.buf.mov_rm_disp32(Reg::R9, Reg::Rsi, 0);
            self.buf.cmp_rr(Reg::R8, Reg::R9);
            self.buf.jcc(Cond::Ne, eq_no);
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rdi, 8);
            self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rsi, 8);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.bind(eq_loop);
            self.buf.cmp_rr(Reg::Rcx, Reg::R8);
            self.buf.jcc(Cond::Ae, eq_yes);
            self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rdi, Reg::Rcx);
            self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
            self.buf.cmp_rr_sized(false, Reg::Rax, Reg::Rdx);
            self.buf.jcc(Cond::Ne, eq_no);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.jmp(eq_loop);
            self.buf.bind(eq_yes);
            self.buf.mov_imm32(Reg::Rax, 1);
            self.buf.ret();
            self.buf.bind(eq_no);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.ret();

            // _em_str_cmp(rdi = a, rsi = b) -> rax = i64 (-1|0|1) (leaf; unsigned UTF-8 byte order)
            self.buf.bind(self.str_cmp_helper);
            let cmp_loop = self.buf.new_label();
            let cmp_tail = self.buf.new_label();
            let cmp_lt = self.buf.new_label();
            let cmp_gt = self.buf.new_label();
            self.buf.mov_rm_disp32(Reg::R8, Reg::Rdi, 0);
            self.buf.mov_rm_disp32(Reg::R9, Reg::Rsi, 0);
            self.buf.mov_rr(Reg::R10, Reg::R8);
            self.buf.cmp_rr(Reg::R8, Reg::R9);
            self.buf.cmov_rr(true, Cond::A, Reg::R10, Reg::R9); // min(na, nb)
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rdi, 8);
            self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rsi, 8);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.bind(cmp_loop);
            self.buf.cmp_rr(Reg::Rcx, Reg::R10);
            self.buf.jcc(Cond::Ae, cmp_tail);
            self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rdi, Reg::Rcx);
            self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
            self.buf.cmp_rr_sized(false, Reg::Rax, Reg::Rdx);
            self.buf.jcc(Cond::B, cmp_lt);
            self.buf.jcc(Cond::A, cmp_gt);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.jmp(cmp_loop);
            self.buf.bind(cmp_tail);
            self.buf.cmp_rr(Reg::R8, Reg::R9);
            self.buf.jcc(Cond::B, cmp_lt);
            self.buf.jcc(Cond::A, cmp_gt);
            self.buf.mov_imm32(Reg::Rax, 0);
            self.buf.ret();
            self.buf.bind(cmp_lt);
            self.buf.mov_imm64(Reg::Rax, u64::MAX);
            self.buf.ret();
            self.buf.bind(cmp_gt);
            self.buf.mov_imm32(Reg::Rax, 1);
            self.buf.ret();
        }

        if needs.show_string {
            // _em_show_string(rdi = borrowed_str_ptr) -> rax = quoted/escaped String
            // Saved: rbx = src_bytes, r12 = n, r13 = i.
            // Slots: [rbp-32] = out. Cursor stays in rdi (safe base for `mov_mr8_disp0`).
            self.buf.bind(self.show_string_helper);
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.push(Reg::R12);
            self.buf.push(Reg::R13);
            self.buf.sub_rsp_imm32(8); // 3 regs(24) + 8 = 32 -> rsp % 16 == 0
            self.buf.lea_rm_disp32(Reg::Rbx, Reg::Rdi, 8);
            self.buf.mov_rm_disp32(Reg::R12, Reg::Rdi, 0);
            self.buf.mov_rr(Reg::Rdi, Reg::R12);
            self.buf.shl_imm(true, Reg::Rdi, 1);
            self.buf.mov_rr(Reg::Rcx, Reg::R12);
            self.buf.shl_imm(true, Reg::Rcx, 2);
            self.buf.add_rr(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 19);
            self.buf.call(self.alloc_helper);
            self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax);
            self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rax, 8);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'"'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_imm32(Reg::R13, 0);

            let ss_loop = self.buf.new_label();
            let ss_done = self.buf.new_label();
            let ss_next = self.buf.new_label();
            let ss_not_quote = self.buf.new_label();
            let ss_not_bs = self.buf.new_label();
            let ss_not_hash = self.buf.new_label();
            let ss_not_nl = self.buf.new_label();
            let ss_not_tab = self.buf.new_label();
            let ss_not_cr = self.buf.new_label();
            let ss_ctrl = self.buf.new_label();
            let ss_raw = self.buf.new_label();
            let ss_low_hex = self.buf.new_label();
            let ss_hi_alpha = self.buf.new_label();
            let ss_hi_emit = self.buf.new_label();
            let ss_lo_alpha = self.buf.new_label();
            let ss_lo_emit = self.buf.new_label();

            self.buf.bind(ss_loop);
            self.buf.cmp_rr(Reg::R13, Reg::R12);
            self.buf.jcc(Cond::Ae, ss_done);
            self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rbx, Reg::R13);

            self.buf.cmp_r_imm32(false, Reg::Rax, i32::from(b'"'));
            self.buf.jcc(Cond::Ne, ss_not_quote);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'\\'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'"'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.jmp(ss_next);

            self.buf.bind(ss_not_quote);
            self.buf.cmp_r_imm32(false, Reg::Rax, i32::from(b'\\'));
            self.buf.jcc(Cond::Ne, ss_not_bs);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'\\'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.jmp(ss_next);

            self.buf.bind(ss_not_bs);
            self.buf.cmp_r_imm32(false, Reg::Rax, i32::from(b'#'));
            self.buf.jcc(Cond::Ne, ss_not_hash);
            self.buf.mov_rr(Reg::Rcx, Reg::R13);
            self.buf.add_r_imm32_sized(true, Reg::Rcx, 1);
            self.buf.cmp_rr(Reg::Rcx, Reg::R12);
            self.buf.jcc(Cond::Ae, ss_raw);
            self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rbx, Reg::Rcx);
            self.buf.cmp_r_imm32(false, Reg::Rdx, i32::from(b'{'));
            self.buf.jcc(Cond::Ne, ss_raw);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'\\'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'#'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.jmp(ss_next);

            self.buf.bind(ss_not_hash);
            self.buf.cmp_r_imm32(false, Reg::Rax, i32::from(b'\n'));
            self.buf.jcc(Cond::Ne, ss_not_nl);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'\\'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'n'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.jmp(ss_next);

            self.buf.bind(ss_not_nl);
            self.buf.cmp_r_imm32(false, Reg::Rax, i32::from(b'\t'));
            self.buf.jcc(Cond::Ne, ss_not_tab);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'\\'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b't'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.jmp(ss_next);

            self.buf.bind(ss_not_tab);
            self.buf.cmp_r_imm32(false, Reg::Rax, i32::from(b'\r'));
            self.buf.jcc(Cond::Ne, ss_not_cr);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'\\'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'r'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.jmp(ss_next);

            self.buf.bind(ss_not_cr);
            self.buf.cmp_r_imm32(false, Reg::Rax, 0x20);
            self.buf.jcc(Cond::B, ss_ctrl);
            self.buf.cmp_r_imm32(false, Reg::Rax, 0x7F);
            self.buf.jcc(Cond::Ne, ss_raw);

            self.buf.bind(ss_ctrl);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'\\'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'u'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'{'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.cmp_r_imm32(false, Reg::Rax, 0x10);
            self.buf.jcc(Cond::B, ss_low_hex);
            self.buf.mov_rr32(Reg::Rcx, Reg::Rax);
            self.buf.shr_imm(false, Reg::Rcx, 4);
            self.buf.cmp_r_imm32(false, Reg::Rcx, 10);
            self.buf.jcc(Cond::Ae, ss_hi_alpha);
            self.buf.add_r_imm32_sized(false, Reg::Rcx, i32::from(b'0'));
            self.buf.jmp(ss_hi_emit);
            self.buf.bind(ss_hi_alpha);
            self.buf.add_r_imm32_sized(false, Reg::Rcx, 0x57);
            self.buf.bind(ss_hi_emit);
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.bind(ss_low_hex);
            self.buf.mov_rr32(Reg::Rcx, Reg::Rax);
            self.buf.and_r_imm8(false, Reg::Rcx, 0x0F);
            self.buf.cmp_r_imm32(false, Reg::Rcx, 10);
            self.buf.jcc(Cond::Ae, ss_lo_alpha);
            self.buf.add_r_imm32_sized(false, Reg::Rcx, i32::from(b'0'));
            self.buf.jmp(ss_lo_emit);
            self.buf.bind(ss_lo_alpha);
            self.buf.add_r_imm32_sized(false, Reg::Rcx, 0x57);
            self.buf.bind(ss_lo_emit);
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'}'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.jmp(ss_next);

            self.buf.bind(ss_raw);
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rax);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);

            self.buf.bind(ss_next);
            self.buf.add_r_imm32_sized(true, Reg::R13, 1);
            self.buf.jmp(ss_loop);

            self.buf.bind(ss_done);
            self.buf.mov_imm32(Reg::Rcx, u32::from(b'"'));
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.add_r_imm32_sized(true, Reg::Rdi, 1);
            self.buf.mov_imm32(Reg::Rcx, 0);
            self.buf.mov_mr8_disp0(Reg::Rdi, Reg::Rcx);
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -32);
            self.buf.sub_rr(Reg::Rdi, Reg::Rax);
            self.buf.sub_r_imm32_sized(true, Reg::Rdi, 8);
            self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rdi);
            self.buf.add_rsp_imm32(8);
            self.buf.pop(Reg::R13);
            self.buf.pop(Reg::R12);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();
        }
    }

    /// Fast inline RC allocation for compile-time fixed payload size and inline 56-bit `desc_flags`
    /// (zero call overhead on LIFO bin-pop and slab bump!). Returns payload pointer in `rax`;
    /// clobbers `rcx, rdx, r8` (and `rdi, rsi` on slow-path call).
    pub(super) fn emit_inline_alloc_rc(&mut self, bytes: u32, desc_flags: u64) {
        let Some((bin_idx, block_size)) = super::rc_size_class(bytes as usize) else {
            self.buf.mov_imm32(Reg::Rdi, bytes);
            self.buf.mov_imm64(Reg::Rsi, desc_flags);
            self.buf.call(self.alloc_rc_helper);
            return;
        };
        let bin_off = (super::RT_STATE_BINS_OFF + (bin_idx as u32) * 8) as i32;
        let slow_lbl = self.buf.new_label();
        let bump_lbl = self.buf.new_label();
        let init_lbl = self.buf.new_label();
        let done_lbl = self.buf.new_label();

        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, slow_lbl);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R15, bin_off); // head
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::E, bump_lbl);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rcx, 0); // next
        self.buf.mov_mr_disp32(Reg::R15, bin_off, Reg::Rdx);
        self.buf.jmp(init_lbl);

        self.buf.bind(bump_lbl);
        self.buf.mov_rr(Reg::Rcx, Reg::R14); // raw = arena_cur
        self.buf
            .lea_rm_disp32(Reg::Rdx, Reg::R14, block_size as i32);
        self.buf.mov_rm_disp32(Reg::R8, Reg::R15, 0); // arena_end
        self.buf.cmp_rr(Reg::Rdx, Reg::R8);
        self.buf.jcc(Cond::A, slow_lbl);
        self.buf.mov_rr(Reg::R14, Reg::Rdx);

        self.buf.bind(init_lbl);
        self.buf.mov_imm32(Reg::Rdx, 1);
        self.buf.mov_mr_disp32(Reg::Rcx, 0, Reg::Rdx); // rc = 1, aux = 0
        self.buf
            .mov_imm64(Reg::R8, (bin_idx << super::DESC_BIN_SHIFT) | desc_flags);
        self.buf.mov_mr_disp32(Reg::Rcx, 8, Reg::R8);
        self.buf
            .mov_rm_disp32(Reg::Rdx, Reg::R15, super::RT_STATE_LIVE_OFF as i32);
        self.buf.add_r_imm32_sized(true, Reg::Rdx, 1);
        self.buf
            .mov_mr_disp32(Reg::R15, super::RT_STATE_LIVE_OFF as i32, Reg::Rdx);
        self.buf.lea_rm_disp32(Reg::Rax, Reg::Rcx, 16);
        self.buf.jmp(done_lbl);

        self.buf.bind(slow_lbl);
        self.buf.mov_imm32(Reg::Rdi, bytes);
        self.buf.mov_imm64(Reg::Rsi, desc_flags);
        self.buf.call(self.alloc_rc_helper);
        self.buf.bind(done_lbl);
    }

    fn emit_base_expr_into_rax(
        &mut self,
        f: &Function,
        ctx: Option<&FnCtx>,
        base: &super::BaseExpr,
    ) {
        match base {
            super::BaseExpr::Param(idx) => {
                if let Some(c) = ctx {
                    self.load_var(c, f.params[*idx], Reg::Rax);
                } else {
                    self.buf.mov_rr(Reg::Rax, Reg::from_arg_idx(*idx));
                }
            }
            super::BaseExpr::Const(c) => match c {
                Const::Int(i) => self.buf.mov_imm64(Reg::Rax, (*i as i64) as u64),
                Const::Int64(i) => self.buf.mov_imm64(Reg::Rax, *i as u64),
                Const::Bool(b) => self.buf.mov_imm32(Reg::Rax, u32::from(*b)),
                Const::Float(fv) => self.buf.mov_imm64(Reg::Rax, fv.to_bits()),
                Const::String(s) => {
                    let lbl = self.intern_string(s);
                    self.buf.lea_rip_label(Reg::Rax, lbl);
                }
                Const::Unit => self.buf.mov_imm32(Reg::Rax, 0),
            },
            super::BaseExpr::ParamField {
                param_idx,
                field_idx,
            } => {
                let base_r = if let Some(c) = ctx {
                    self.gpr_operand(c, &Operand::Var(f.params[*param_idx]), Reg::Rcx)
                } else {
                    Reg::from_arg_idx(*param_idx)
                };
                self.buf
                    .mov_rm_disp32(Reg::Rax, base_r, ((*field_idx + 1) * 8) as i32);
            }
        }
    }

    fn emit_tco_guard_branch_if_rec(
        &mut self,
        f: &Function,
        ctx: Option<&FnCtx>,
        guard: &super::TailRecGuard,
        rec_lbl: Label,
    ) {
        match guard {
            super::TailRecGuard::IfCmp {
                op,
                ty,
                args,
                base_on_true,
            } => {
                let is64 = matches!(ty, PrimTy::I64 | PrimTy::U64);
                let is_unsigned = matches!(ty, PrimTy::U8 | PrimTy::U32 | PrimTy::U64);
                let load_arg = |this: &mut Self, opnd: &Operand, scratch: Reg| -> Reg {
                    if let Some(c) = ctx {
                        this.gpr_operand(c, opnd, scratch)
                    } else if let Operand::Var(v) = opnd
                        && let Some(idx) = f.params.iter().position(|&p| p == *v)
                    {
                        Reg::from_arg_idx(idx)
                    } else {
                        match opnd {
                            Operand::Const(Const::Int(i)) => {
                                this.buf.mov_imm64(scratch, (*i as i64) as u64)
                            }
                            Operand::Const(Const::Int64(i)) => {
                                this.buf.mov_imm64(scratch, *i as u64)
                            }
                            Operand::Const(Const::Bool(b)) => {
                                this.buf.mov_imm32(scratch, u32::from(*b))
                            }
                            Operand::Var(_)
                            | Operand::Const(Const::Float(_) | Const::String(_) | Const::Unit) => {
                                unreachable!()
                            }
                        }
                        scratch
                    }
                };
                let lhs = load_arg(self, &args[0], Reg::Rax);
                if let Some(k) = imm32_const(&args[1]) {
                    self.buf.cmp_r_imm32(is64, lhs, k);
                } else {
                    let rhs = load_arg(self, &args[1], Reg::Rcx);
                    self.buf.cmp_rr_sized(is64, lhs, rhs);
                }
                let base_cond = match (op, is_unsigned) {
                    (PrimOp::Eq, _) => Cond::E,
                    (PrimOp::Ne, _) => Cond::Ne,
                    (PrimOp::Lt, false) => Cond::L,
                    (PrimOp::Le, false) => Cond::Le,
                    (PrimOp::Gt, false) => Cond::G,
                    (PrimOp::Ge, false) => Cond::Ge,
                    (PrimOp::Lt, true) => Cond::B,
                    (PrimOp::Le, true) => Cond::Be,
                    (PrimOp::Gt, true) => Cond::A,
                    (PrimOp::Ge, true) => Cond::Ae,
                    (
                        PrimOp::Add
                        | PrimOp::Sub
                        | PrimOp::Mul
                        | PrimOp::Div
                        | PrimOp::Rem
                        | PrimOp::Neg
                        | PrimOp::Not,
                        _,
                    ) => unreachable!(),
                };
                let rec_cond = if *base_on_true {
                    base_cond.invert()
                } else {
                    base_cond
                };
                self.buf.jcc(rec_cond, rec_lbl);
            }
            super::TailRecGuard::SwitchTag {
                param_idx,
                rec_variant,
            } => {
                let base_r = if let Some(c) = ctx {
                    self.gpr_operand(c, &Operand::Var(f.params[*param_idx]), Reg::Rcx)
                } else {
                    Reg::from_arg_idx(*param_idx)
                };
                self.buf.mov_rm_disp32(Reg::Rax, base_r, 0);
                self.buf.cmp_r_imm32(false, Reg::Rax, *rec_variant as i32);
                self.buf.jcc(Cond::E, rec_lbl);
            }
        }
    }

    fn emit_pure_param_expr_x64(&mut self, expr: super::PureParamExpr, dst: Reg, src: Reg) {
        match expr {
            super::PureParamExpr::SubImm { is64, imm } => {
                if dst != src {
                    self.buf.mov_rr(dst, src);
                }
                self.buf.sub_r_imm32_sized(is64, dst, imm);
            }
            super::PureParamExpr::AddImm { is64, imm } => {
                if dst != src {
                    self.buf.mov_rr(dst, src);
                }
                self.buf.add_r_imm32_sized(is64, dst, imm);
            }
            super::PureParamExpr::Field(idx) => {
                self.buf.mov_rm_disp32(dst, src, ((idx + 1) * 8) as i32);
            }
        }
    }

    fn emit_base_expr_from_reg_x64(&mut self, base: &super::BaseExpr, dst: Reg, param_reg: Reg) {
        match base {
            super::BaseExpr::Param(0) => {
                if dst != param_reg {
                    self.buf.mov_rr(dst, param_reg);
                }
            }
            super::BaseExpr::ParamField {
                param_idx: 0,
                field_idx,
            } => {
                self.buf
                    .mov_rm_disp32(dst, param_reg, ((*field_idx + 1) * 8) as i32);
            }
            super::BaseExpr::Const(c) => match c {
                Const::Int(i) => self.buf.mov_imm64(dst, (*i as i64) as u64),
                Const::Int64(i) => self.buf.mov_imm64(dst, *i as u64),
                Const::Bool(b) => self.buf.mov_imm32(dst, u32::from(*b)),
                Const::Float(fv) => self.buf.mov_imm64(dst, fv.to_bits()),
                Const::String(s) => {
                    let lbl = self.intern_string(s);
                    self.buf.lea_rip_label(dst, lbl);
                }
                Const::Unit => self.buf.mov_imm32(dst, 0),
            },
            super::BaseExpr::Param(_) | super::BaseExpr::ParamField { .. } => {
                unreachable!("double TCO only handles 1-param functions")
            }
        }
    }

    fn emit_tco_guard_on_reg_x64(
        &mut self,
        param: VarId,
        param_reg: Reg,
        guard: &super::TailRecGuard,
        target_lbl: Label,
        branch_on_rec: bool,
    ) {
        match guard {
            super::TailRecGuard::IfCmp {
                op,
                ty,
                args,
                base_on_true,
            } => {
                let is64 = matches!(ty, PrimTy::I64 | PrimTy::U64);
                let is_unsigned = matches!(ty, PrimTy::U8 | PrimTy::U32 | PrimTy::U64);
                let load_op = |this: &mut Self, opnd: &Operand, scratch: Reg| -> Reg {
                    if *opnd == Operand::Var(param) {
                        param_reg
                    } else {
                        match opnd {
                            Operand::Const(Const::Int(i)) => {
                                this.buf.mov_imm64(scratch, (*i as i64) as u64)
                            }
                            Operand::Const(Const::Int64(i)) => {
                                this.buf.mov_imm64(scratch, *i as u64)
                            }
                            Operand::Const(Const::Bool(b)) => {
                                this.buf.mov_imm32(scratch, u32::from(*b))
                            }
                            Operand::Var(_)
                            | Operand::Const(Const::Float(_) | Const::String(_) | Const::Unit) => {
                                unreachable!()
                            }
                        }
                        scratch
                    }
                };
                let lhs = load_op(self, &args[0], Reg::Rax);
                if let Some(k) = imm32_const(&args[1]) {
                    self.buf.cmp_r_imm32(is64, lhs, k);
                } else {
                    let rhs = load_op(self, &args[1], Reg::Rcx);
                    self.buf.cmp_rr_sized(is64, lhs, rhs);
                }
                let base_cond = match (op, is_unsigned) {
                    (PrimOp::Eq, _) => Cond::E,
                    (PrimOp::Ne, _) => Cond::Ne,
                    (PrimOp::Lt, false) => Cond::L,
                    (PrimOp::Le, false) => Cond::Le,
                    (PrimOp::Gt, false) => Cond::G,
                    (PrimOp::Ge, false) => Cond::Ge,
                    (PrimOp::Lt, true) => Cond::B,
                    (PrimOp::Le, true) => Cond::Be,
                    (PrimOp::Gt, true) => Cond::A,
                    (PrimOp::Ge, true) => Cond::Ae,
                    (
                        PrimOp::Add
                        | PrimOp::Sub
                        | PrimOp::Mul
                        | PrimOp::Div
                        | PrimOp::Rem
                        | PrimOp::Neg
                        | PrimOp::Not,
                        _,
                    ) => unreachable!(),
                };
                let rec_cond = if *base_on_true {
                    base_cond.invert()
                } else {
                    base_cond
                };
                let cond = if branch_on_rec {
                    rec_cond
                } else {
                    rec_cond.invert()
                };
                self.buf.jcc(cond, target_lbl);
            }
            super::TailRecGuard::SwitchTag { rec_variant, .. } => {
                self.buf.mov_rm_disp32(Reg::Rax, param_reg, 0);
                self.buf.cmp_r_imm32(false, Reg::Rax, *rec_variant as i32);
                let cond = if branch_on_rec { Cond::E } else { Cond::Ne };
                self.buf.jcc(cond, target_lbl);
            }
        }
    }

    /// 2-level nested associative TCO with **lazy frameless shrink-wrapping** for binary additive
    /// recursion (`fib`, `sum_tree`):
    /// 1. Base case (`is_base(p)`): returns immediately with zero stack ops.
    /// 2. Frameless 2-spine fast loop in caller-saved regs (`r10 = acc`, `rsi = outer p`,
    ///    `rdx = inner a`): handles ALL height-0/1/2 calls (e.g. `fib(0..=5)` — 62% of remaining
    ///    `fib(36)` calls — and all height-2 `sum_tree` subtrees!) with **ZERO `push`/`pop`**!
    /// 3. `.promote`: pushes callee-saved `(rbx, r12, r13)` ONCE on the first deep recursive call
    ///    and finishes in the callee-saved 2-spine loop (3 odd pushes = 16B aligned, zero spills!).
    fn emit_double_additive_tail_rec(
        &mut self,
        fn_id: FnId,
        f: &Function,
        tco: &super::AdditiveTailRec,
        drec: super::DoubleAdditiveRec,
    ) {
        let param = f.params[0];
        let is64 = matches!(tco.acc_ty, PrimTy::I64 | PrimTy::U64);
        let self_lbl = self.fn_labels[&fn_id];

        // 1. Shrink-wrapped ZERO-FRAME fast base case!
        let fl_entry = self.buf.new_label();
        self.emit_tco_guard_on_reg_x64(param, Reg::Rdi, &tco.guard, fl_entry, true);
        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::Rdi);
        self.buf.ret();

        // 2. Frameless 2-spine fast loop (`r10 = acc`, `rsi = outer p`, `rdx = inner a`):
        // ZERO `push`/`pop` for every call whose inner checks never need a deep recursive `call`!
        let promote_lbl = self.buf.new_label();
        let fl_outer = self.buf.new_label();
        let fl_inner = self.buf.new_label();
        let fl_inner_base = self.buf.new_label();
        self.buf.bind(fl_entry);
        self.buf.mov_rr(Reg::Rsi, Reg::Rdi); // rsi = p
        self.buf.mov_imm32(Reg::R10, 0); // r10 = acc = 0

        self.buf.bind(fl_outer);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_x64(padd, Reg::Rax, Reg::Rsi);
            self.buf.add_rr_sized(is64, Reg::R10, Reg::Rax);
        }
        self.emit_pure_param_expr_x64(drec.sub_arg, Reg::Rdx, Reg::Rsi); // a = sub(p)
        self.emit_pure_param_expr_x64(drec.tail_arg, Reg::Rsi, Reg::Rsi); // p = tail(p)
        self.emit_tco_guard_on_reg_x64(param, Reg::Rdx, &tco.guard, fl_inner_base, false);

        self.buf.bind(fl_inner);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_x64(padd, Reg::Rax, Reg::Rdx);
            self.buf.add_rr_sized(is64, Reg::R10, Reg::Rax);
        }
        self.emit_pure_param_expr_x64(drec.sub_arg, Reg::Rdi, Reg::Rdx); // rdi = a1 = sub(a)
        self.emit_pure_param_expr_x64(drec.tail_arg, Reg::Rdx, Reg::Rdx); // a = tail(a)
        let fl_not_h0 = self.buf.new_label();
        let fl_next_a = self.buf.new_label();
        self.emit_tco_guard_on_reg_x64(param, Reg::Rdi, &tco.guard, fl_not_h0, true);
        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::Rdi);
        self.buf.add_rr_sized(is64, Reg::R10, Reg::Rax);
        self.buf.jmp(fl_next_a);

        self.buf.bind(fl_not_h0);
        self.emit_pure_param_expr_x64(drec.sub_arg, Reg::R8, Reg::Rdi); // r8 = b1
        self.emit_tco_guard_on_reg_x64(param, Reg::R8, &tco.guard, promote_lbl, true);
        self.emit_pure_param_expr_x64(drec.tail_arg, Reg::R9, Reg::Rdi); // r9 = b2
        self.emit_tco_guard_on_reg_x64(param, Reg::R9, &tco.guard, promote_lbl, true);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_x64(padd, Reg::Rax, Reg::Rdi);
            self.buf.add_rr_sized(is64, Reg::R10, Reg::Rax);
        }
        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::R8);
        self.buf.add_rr_sized(is64, Reg::R10, Reg::Rax);
        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::R9);
        self.buf.add_rr_sized(is64, Reg::R10, Reg::Rax);

        self.buf.bind(fl_next_a);
        self.emit_tco_guard_on_reg_x64(param, Reg::Rdx, &tco.guard, fl_inner, true);

        self.buf.bind(fl_inner_base);
        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::Rdx);
        self.buf.add_rr_sized(is64, Reg::R10, Reg::Rax);
        self.emit_tco_guard_on_reg_x64(param, Reg::Rsi, &tco.guard, fl_outer, true);

        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::Rsi);
        self.buf.add_rr_sized(is64, Reg::Rax, Reg::R10);
        self.buf.ret();

        // 3. Lazy promotion: only reached when a deep recursive `call self(rdi)` is actually needed!
        let outer_lbl = self.buf.new_label();
        let inner_lbl = self.buf.new_label();
        let inner_base = self.buf.new_label();
        self.buf.bind(promote_lbl);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13); // 3 odd pushes -> rsp % 16 == 0!
        self.buf.mov_rr(Reg::Rbx, Reg::R10); // acc
        self.buf.mov_rr(Reg::R12, Reg::Rsi); // outer p
        self.buf.mov_rr(Reg::R13, Reg::Rdx); // inner a
        self.buf.call(self_lbl); // rdi already holds `a1`!
        self.buf.add_rr_sized(is64, Reg::Rbx, Reg::Rax);
        self.emit_tco_guard_on_reg_x64(param, Reg::R13, &tco.guard, inner_lbl, true);
        self.buf.jmp(inner_base);

        self.buf.bind(outer_lbl);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_x64(padd, Reg::Rax, Reg::R12);
            self.buf.add_rr_sized(is64, Reg::Rbx, Reg::Rax);
        }
        self.emit_pure_param_expr_x64(drec.sub_arg, Reg::R13, Reg::R12); // a = sub(p)
        self.emit_pure_param_expr_x64(drec.tail_arg, Reg::R12, Reg::R12); // p = tail(p)
        self.emit_tco_guard_on_reg_x64(param, Reg::R13, &tco.guard, inner_base, false);

        self.buf.bind(inner_lbl);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_x64(padd, Reg::Rax, Reg::R13);
            self.buf.add_rr_sized(is64, Reg::Rbx, Reg::Rax);
        }
        let call_done = self.buf.new_label();
        let do_call = self.buf.new_label();
        let h1_done = self.buf.new_label();
        self.emit_pure_param_expr_x64(drec.sub_arg, Reg::Rdi, Reg::R13); // rdi = a1 = sub(a)
        self.emit_pure_param_expr_x64(drec.tail_arg, Reg::R13, Reg::R13); // a = tail(a)
        let not_base0 = self.buf.new_label();
        self.emit_tco_guard_on_reg_x64(param, Reg::Rdi, &tco.guard, not_base0, true);
        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::Rdi);
        self.buf.jmp(call_done);

        self.buf.bind(not_base0);
        self.emit_pure_param_expr_x64(drec.sub_arg, Reg::R8, Reg::Rdi); // r8 = b1
        self.emit_tco_guard_on_reg_x64(param, Reg::R8, &tco.guard, do_call, true);
        self.emit_pure_param_expr_x64(drec.tail_arg, Reg::R9, Reg::Rdi); // r9 = b2
        self.emit_tco_guard_on_reg_x64(param, Reg::R9, &tco.guard, do_call, true);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_x64(padd, Reg::Rax, Reg::Rdi);
            self.buf.add_rr_sized(is64, Reg::Rbx, Reg::Rax);
        }
        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::R8);
        self.buf.add_rr_sized(is64, Reg::Rbx, Reg::Rax);
        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::R9);
        self.buf.add_rr_sized(is64, Reg::Rbx, Reg::Rax);
        self.buf.jmp(h1_done);

        self.buf.bind(do_call);
        self.buf.call(self_lbl);
        self.buf.bind(call_done);
        self.buf.add_rr_sized(is64, Reg::Rbx, Reg::Rax);
        self.buf.bind(h1_done);
        self.emit_tco_guard_on_reg_x64(param, Reg::R13, &tco.guard, inner_lbl, true);

        self.buf.bind(inner_base);
        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::R13);
        self.buf.add_rr_sized(is64, Reg::Rbx, Reg::Rax);
        self.emit_tco_guard_on_reg_x64(param, Reg::R12, &tco.guard, outer_lbl, true);

        self.emit_base_expr_from_reg_x64(&tco.base_expr, Reg::Rax, Reg::R12);
        self.buf.add_rr_sized(is64, Reg::Rax, Reg::Rbx);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.ret();
    }

    fn emit_additive_tail_rec(
        &mut self,
        fn_id: FnId,
        f: &Function,
        tco: &super::AdditiveTailRec,
        use_counts: FxHashMap<VarId, u32>,
    ) {
        if let Some(drec) = super::match_double_additive_rec(f, fn_id, tco) {
            self.emit_double_additive_tail_rec(fn_id, f, tco, drec);
            return;
        }
        // 1. Shrink-wrapped ZERO-FRAME fast base case BEFORE prologue!
        let rec_entry = self.buf.new_label();
        self.emit_tco_guard_branch_if_rec(f, None, &tco.guard, rec_entry);
        self.emit_base_expr_into_rax(f, None, &tco.base_expr);
        self.buf.ret();

        // 2. Recursive path: minimal callee-saved footprint + accumulator in `rbx`!
        self.buf.bind(rec_entry);
        // Coalesce tail-arg temporaries directly onto `f.params` (e.g. `n - 2` -> `n`, `r` -> `t`)
        // when `lv` is not read by `tco.add_other`!
        let mut tail_coalesced = FxHashMap::default();
        super::coalesce_recur_stmts(
            f,
            &f.params,
            &tco.rec_prefix_stmts,
            &tco.tail_args,
            &use_counts,
            &mut tail_coalesced,
        );
        tail_coalesced.retain(|_, &mut lv| tco.add_other != Operand::Var(lv));

        // Assign call-free straight-line temporaries in `rec_prefix_stmts` to caller-saved
        // `r8, r9, r10` (safe since `f.params.len() <= 4`, so calls only use `rdi..rcx`!).
        let mut temp_locals: FxHashMap<VarId, Reg> = FxHashMap::default();
        let pool = [Reg::R8, Reg::R9, Reg::R10];
        let mut intervals: Vec<(usize, usize, VarId)> = Vec::new();
        for (def_idx, &sid) in tco.rec_prefix_stmts.iter().enumerate() {
            if let Stmt::Let {
                dst: Some(v),
                on_suspend: None,
                ..
            } = &f.stmts[sid]
            {
                if f.params.contains(v)
                    || tail_coalesced.contains_key(v)
                    || matches!(f.vars[*v].repr, Repr::Void | Repr::F64)
                {
                    continue;
                }
                let mut crossed_barrier = false;
                let mut last_use = def_idx;
                let mut uses_found = 0u32;
                let total_uses = use_counts.get(v).copied().unwrap_or(0);
                for (u_idx, &u_sid) in tco.rec_prefix_stmts.iter().enumerate().skip(def_idx + 1) {
                    let is_multi_call = matches!(
                        &f.stmts[u_sid],
                        Stmt::Let {
                            value: Value::Make { .. }
                                | Value::List { .. }
                                | Value::Tuple(_)
                                | Value::MakeClosure { .. }
                                | Value::Runtime { .. },
                            ..
                        }
                    );
                    if is_multi_call {
                        crossed_barrier = true;
                        break;
                    }
                    let c = super::count_stmt_var_reads(&f.stmts[u_sid], *v);
                    if c > 0 {
                        uses_found += c;
                        last_use = u_idx;
                    }
                    if uses_found < total_uses
                        && super::stmt_is_barrier_for_caller_saved(f, &f.stmts[u_sid])
                    {
                        crossed_barrier = true;
                        break;
                    }
                }
                if !crossed_barrier {
                    let tail_c = u32::from(tco.add_other == Operand::Var(*v))
                        + tco
                            .tail_args
                            .iter()
                            .map(|a| u32::from(*a == Operand::Var(*v)))
                            .sum::<u32>();
                    if tail_c > 0 {
                        uses_found += tail_c;
                        last_use = tco.rec_prefix_stmts.len();
                    }
                }
                if !crossed_barrier && uses_found == total_uses && total_uses > 0 {
                    intervals.push((def_idx, last_use, *v));
                }
            }
        }
        let mut active: Vec<(usize, Reg)> = Vec::new();
        for (start, end, v) in intervals {
            active.retain(|&(a_end, _)| a_end >= start);
            if let Some(&reg) = pool.iter().find(|r| !active.iter().any(|(_, ar)| ar == *r)) {
                temp_locals.insert(v, reg);
                active.push((end, reg));
            }
        }

        let acc_reg = Reg::Rbx;
        let mut needed: Vec<VarId> = Vec::new();
        for &p in &f.params {
            needed.push(p);
        }
        for &sid in &tco.rec_prefix_stmts {
            if let Stmt::Let { dst: Some(d), .. } = &f.stmts[sid]
                && !temp_locals.contains_key(d)
                && !tail_coalesced.contains_key(d)
                && !needed.contains(d)
            {
                needed.push(*d);
            }
        }
        let mut gprs = FxHashMap::default();
        let mut saved_gprs = vec![acc_reg];
        let extra_callee = [Reg::R12, Reg::R13];
        for (i, &vid) in needed.iter().take(extra_callee.len()).enumerate() {
            gprs.insert(vid, extra_callee[i]);
            saved_gprs.push(extra_callee[i]);
        }
        for (vid, reg) in temp_locals {
            gprs.entry(vid).or_insert(reg);
        }
        for (&tmp, &param) in &tail_coalesced {
            if let Some(&r) = gprs.get(&param) {
                gprs.insert(tmp, r);
            }
        }
        let mut slots = FxHashMap::default();
        let mut next_off: i32 = 8;
        for &vid in &needed {
            if !gprs.contains_key(&vid) {
                slots.insert(vid, next_off);
                next_off += 8;
            }
        }
        for (&tmp, &param) in &tail_coalesced {
            if let Some(&off) = slots.get(&param) {
                slots.insert(tmp, off);
            }
        }
        let spill_bytes = (next_off - 8) as usize;
        let saved_bytes = saved_gprs.len() * 8;
        let total_below_rbp = (spill_bytes + saved_bytes + 15) & !15;
        let frame_size = (total_below_rbp - saved_bytes) as u32;
        let epilogue = self.buf.new_label();
        let mut ctx = FnCtx {
            fn_id,
            slots,
            gprs,
            fprs: FxHashMap::default(),
            f64_consts: FxHashMap::default(),
            saved_gprs,
            frame_size,
            blocks: FxHashMap::default(),
            loops: Vec::new(),
            epilogue,
            use_counts,
            uses_caller_saved_pins: true,
            in_bounds_iv: None,
            in_bounds_arrays: Vec::new(),
            fused_builder: None,
            has_control_edges: false,
            resumes: Vec::new(),
            temp_rs_slot: None,
            resume_fr_slot: None,
            resume_in_slot: None,
        };

        // Keep `rsp % 16 == 0` before nested `call`s!
        // - If `spill_bytes > 0`, set up `rbp` frame.
        // - If `spill_bytes == 0` and `saved_gprs.len()` is even (e.g. `[rbx, r12]` for `fib`),
        //   align with `sub rsp, 8` / `add rsp, 8` (1 ALU op, 0 memory traffic vs `push/pop rbp`!).
        let use_frame = spill_bytes > 0;
        let pad_rsp8 = spill_bytes == 0 && ctx.saved_gprs.len().is_multiple_of(2);
        if use_frame {
            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            if ctx.frame_size > 0 {
                self.buf.sub_rsp_imm32(ctx.frame_size);
            }
        }
        for &reg in &ctx.saved_gprs {
            self.buf.push(reg);
        }
        if pad_rsp8 {
            self.buf.sub_r_imm32_sized(true, Reg::Rsp, 8);
        }
        for (idx, &param_id) in f.params.iter().enumerate() {
            self.store_var(&ctx, param_id, Reg::from_arg_idx(idx));
        }
        self.buf.mov_imm32(acc_reg, 0);

        let is64 = matches!(tco.acc_ty, PrimTy::I64 | PrimTy::U64);
        let loop_lbl = self.buf.new_label();
        self.buf.bind(loop_lbl);
        // Emit `rec_prefix_stmts`, short-circuiting direct self-calls with an inline base-case
        // check (eliminates ~50-62% of all recursive `call`/`ret` pairs in `fib` and `sum_tree`!).
        let mut chunk_start = 0usize;
        for (idx, &sid) in tco.rec_prefix_stmts.iter().enumerate() {
            if let Stmt::Let {
                dst,
                value:
                    Value::Call {
                        callee: Callee::Direct(target),
                        args,
                        on_fail: None,
                        ..
                    },
                on_suspend: None,
                ..
            } = &f.stmts[sid]
                && *target == fn_id
                && args.len() == f.params.len()
            {
                if chunk_start < idx {
                    self.emit_stmt_slice(f, &mut ctx, &tco.rec_prefix_stmts[chunk_start..idx]);
                }
                for (i, arg) in args.iter().enumerate() {
                    self.load_operand(&ctx, arg, Reg::from_arg_idx(i));
                }
                let do_call = self.buf.new_label();
                let call_done = self.buf.new_label();
                self.emit_tco_guard_branch_if_rec(f, None, &tco.guard, do_call);
                self.emit_base_expr_into_rax(f, None, &tco.base_expr);
                self.buf.jmp(call_done);
                self.buf.bind(do_call);
                let self_lbl = self.fn_labels[&fn_id];
                self.buf.call(self_lbl);
                self.buf.bind(call_done);
                if let Some(d) = dst {
                    self.store_var(&ctx, *d, Reg::Rax);
                }
                chunk_start = idx + 1;
            }
        }
        if chunk_start < tco.rec_prefix_stmts.len() {
            self.emit_stmt_slice(f, &mut ctx, &tco.rec_prefix_stmts[chunk_start..]);
        }
        let add_r = self.gpr_operand(&ctx, &tco.add_other, Reg::Rax);
        self.buf.add_rr_sized(is64, acc_reg, add_r);
        self.emit_recur_assigns(&ctx, &f.params, &tco.tail_args);
        self.emit_tco_guard_branch_if_rec(f, Some(&ctx), &tco.guard, loop_lbl);

        self.emit_base_expr_into_rax(f, Some(&ctx), &tco.base_expr);
        self.buf.add_rr_sized(is64, Reg::Rax, acc_reg);

        self.buf.bind(ctx.epilogue);
        if pad_rsp8 {
            self.buf.add_r_imm32_sized(true, Reg::Rsp, 8);
        }
        for &reg in ctx.saved_gprs.iter().rev() {
            self.buf.pop(reg);
        }
        if use_frame {
            if ctx.frame_size > 0 {
                self.buf.add_rsp_imm32(ctx.frame_size);
            }
            self.buf.pop(Reg::Rbp);
        }
        self.buf.ret();
    }

    fn emit_function(
        &mut self,
        fn_id: FnId,
        f: &Function,
        fused_builder: Option<super::ConsListBuilder>,
    ) {
        let Some(body) = f.body else {
            return;
        };
        let is_mach = super::is_machine(f);
        let needs_rs_slot = super::fn_has_suspending_op(self.m, f);
        let has_control_edges = f.suspends || f.fails || super::seq_has_control_edges(f, body);

        // Score variables with loop-invariant boost and coalesce loop-recur temporaries.
        let mut def_depth = FxHashMap::default();
        let mut scores = FxHashMap::default();
        let mut use_counts = FxHashMap::default();
        for &p in &f.params {
            def_depth.insert(p, 0);
            *scores.entry(p).or_insert(0) += 4;
        }
        super::analyze_seq(f, body, 0, &mut def_depth, &mut scores, &mut use_counts);

        if !has_control_edges
            && let Some(tco) = super::match_additive_tail_rec(f, fn_id, &use_counts)
        {
            self.emit_additive_tail_rec(fn_id, f, &tco, use_counts);
            return;
        }

        let if_conv_prot = if has_control_edges {
            super::IfConvProtection {
                no_coalesce_seqs: FxHashSet::default(),
                protected_vars: FxHashSet::default(),
                skipped_vars: FxHashSet::default(),
                recur_leaf_seqs: FxHashSet::default(),
                recur_leaf_output_groups: Vec::new(),
            }
        } else {
            super::collect_if_conv_protection(f, body, &use_counts)
        };
        let mut coalesced = FxHashMap::default();
        if !has_control_edges {
            super::collect_loop_coalescing(
                f,
                body,
                &use_counts,
                &if_conv_prot.no_coalesce_seqs,
                &mut coalesced,
            );
        }
        if let Some(fb) = &fused_builder {
            coalesced.retain(|_, &mut lv| lv != fb.iv);
        }
        let is_leaf = !has_control_edges && !super::fn_has_calls(f, body);

        // Assign straight-line call-free local integer temporaries to caller-saved scratch regs:
        // - Non-leaf functions use `[R8, R9, R10]` (reused across disjoint `If`/`Switch` arms).
        // - Leaf functions with high GPR pressure (>8 live integer vars, e.g. deforested loops)
        //   reserve `[R9, R10]` for straight-line temps so 40+ branch temps don't spill to stack!
        const CALLEE_REGS: [Reg; 3] = [Reg::Rbx, Reg::R12, Reg::R13];
        const LEAF_EXTRA_REGS: [Reg; 5] = [Reg::R8, Reg::R9, Reg::R10, Reg::Rsi, Reg::Rdi];
        const LEAF_EXTRA_WITH_SCRATCH: [Reg; 3] = [Reg::R8, Reg::Rsi, Reg::Rdi];

        let total_int_vars = f
            .vars
            .iter()
            .filter(|&(vid, vdata)| {
                !coalesced.contains_key(&vid)
                    && scores.get(&vid).copied().unwrap_or(0) > 0
                    && !matches!(vdata.repr, Repr::Void | Repr::F64)
            })
            .count();
        let leaf_uses_int_scratch =
            is_leaf && total_int_vars > CALLEE_REGS.len() + LEAF_EXTRA_REGS.len();

        let mut local_scratch_gprs = FxHashMap::default();
        if !has_control_edges && !is_leaf {
            super::assign_call_free_seq_locals(
                f,
                body,
                &use_counts,
                &coalesced,
                &if_conv_prot.protected_vars,
                &if_conv_prot.skipped_vars,
                false,
                &[Reg::R8, Reg::R9, Reg::R10],
                &mut local_scratch_gprs,
            );
        } else if leaf_uses_int_scratch {
            super::assign_call_free_seq_locals(
                f,
                body,
                &use_counts,
                &coalesced,
                &if_conv_prot.protected_vars,
                &if_conv_prot.skipped_vars,
                false,
                &[Reg::R9, Reg::R10],
                &mut local_scratch_gprs,
            );
        }

        // In leaf functions, reuse straight-line `Repr::F64` temporaries via linear scan from the
        // top of `xmm3..=xmm15`, leaving the bottom for cross-block F64 vars and any surplus for
        // hoisted loop-invariant F64 constants!
        const LEAF_XMMS: [u8; 13] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mut local_scratch_fprs = FxHashMap::default();
        let mut f64_scratch_used = 0usize;
        if is_leaf {
            let mut virtual_f64 = FxHashMap::default();
            f64_scratch_used = super::assign_call_free_seq_f64_locals(
                f,
                body,
                &use_counts,
                &coalesced,
                &if_conv_prot.protected_vars,
                &[0u8, 1, 2, 3, 4, 5],
                &mut virtual_f64,
            );
            for (vid, vslot) in virtual_f64 {
                let xmm = LEAF_XMMS[LEAF_XMMS.len() - 1 - vslot as usize];
                local_scratch_fprs.insert(vid, xmm);
            }
        }

        let mut int_candidates: Vec<(u32, VarId)> = Vec::new();
        let mut f64_candidates: Vec<(u32, VarId)> = Vec::new();
        for (vid, vdata) in f.vars.iter() {
            if coalesced.contains_key(&vid)
                || local_scratch_gprs.contains_key(&vid)
                || local_scratch_fprs.contains_key(&vid)
            {
                continue;
            }
            let sc = scores.get(&vid).copied().unwrap_or(0);
            if sc == 0 || vdata.repr == Repr::Void {
                continue;
            }
            if is_leaf && vdata.repr == Repr::F64 {
                f64_candidates.push((sc, vid));
            } else {
                int_candidates.push((sc, vid));
            }
        }
        int_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        f64_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let leaf_extra: &[Reg] = if leaf_uses_int_scratch {
            &LEAF_EXTRA_WITH_SCRATCH
        } else {
            &LEAF_EXTRA_REGS
        };

        let mut gprs = FxHashMap::default();
        let mut saved_gprs = Vec::new();
        let mut uses_caller_saved_pins = !local_scratch_gprs.is_empty();
        let gpr_limit = if is_leaf {
            CALLEE_REGS.len() + leaf_extra.len()
        } else {
            CALLEE_REGS.len()
        };
        for (idx, &(_, vid)) in int_candidates.iter().take(gpr_limit).enumerate() {
            if idx < CALLEE_REGS.len() {
                let reg = CALLEE_REGS[idx];
                gprs.insert(vid, reg);
                saved_gprs.push(reg);
            } else {
                let reg = leaf_extra[idx - CALLEE_REGS.len()];
                gprs.insert(vid, reg);
                uses_caller_saved_pins = true;
            }
        }
        for (vid, reg) in local_scratch_gprs {
            gprs.insert(vid, reg);
        }
        let mut fprs = FxHashMap::default();
        let mut f64_consts = FxHashMap::default();
        let mut hoisted_f64_list: Vec<(u64, u8)> = Vec::new();
        if is_leaf {
            let avail_front = LEAF_XMMS.len().saturating_sub(f64_scratch_used);
            let pinned_f64 = f64_candidates.len().min(avail_front);
            for (idx, &(_, vid)) in f64_candidates.iter().take(pinned_f64).enumerate() {
                fprs.insert(vid, LEAF_XMMS[idx]);
                uses_caller_saved_pins = true;
            }
            for (vid, xmm) in local_scratch_fprs {
                fprs.insert(vid, xmm);
                uses_caller_saved_pins = true;
            }
            let free_xmms = &LEAF_XMMS[pinned_f64..avail_front];
            if !free_xmms.is_empty() {
                let mut f64_counts = FxHashMap::default();
                super::collect_loop_f64_consts(f, body, false, &mut f64_counts);
                let mut pairs: Vec<(u32, u64)> =
                    f64_counts.into_iter().map(|(bits, c)| (c, bits)).collect();
                pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for (&xmm, &(_, bits)) in free_xmms.iter().zip(pairs.iter()) {
                    f64_consts.insert(bits, xmm);
                    hoisted_f64_list.push((bits, xmm));
                }
            }
        }
        for (&tmp, &lv) in &coalesced {
            if let Some(&r) = gprs.get(&lv) {
                gprs.insert(tmp, r);
            } else if let Some(&x) = fprs.get(&lv) {
                fprs.insert(tmp, x);
            }
        }

        let mut slots = FxHashMap::default();
        let mut next_off: i32 = 8;
        for (vid, _) in f.vars.iter() {
            if scores.get(&vid).copied().unwrap_or(0) > 0
                && !gprs.contains_key(&vid)
                && !fprs.contains_key(&vid)
                && !coalesced.contains_key(&vid)
            {
                slots.insert(vid, next_off);
                next_off += 8;
            }
        }
        for (&tmp, &lv) in &coalesced {
            if let Some(&off) = slots.get(&lv) {
                slots.insert(tmp, off);
            }
        }
        let temp_rs_slot = if needs_rs_slot {
            let s = next_off;
            next_off += 8;
            Some(s)
        } else {
            None
        };
        let (resume_fr_slot, resume_in_slot) = if is_mach {
            let fr_s = next_off;
            next_off += 8;
            let in_s = next_off;
            next_off += 8;
            (Some(fr_s), Some(in_s))
        } else {
            (None, None)
        };
        // Keep `rsp` 16-byte aligned after `push rbp` + `sub rsp, frame_size` + `saved_gprs`:
        // After `push rbp`, `rsp % 16 == 0`. Total bytes below `rbp` = `frame_size + saved_gprs.len()*8`
        // must be a multiple of 16!
        let spill_bytes = (next_off - 8) as usize;
        let saved_bytes = saved_gprs.len() * 8;
        let total_below_rbp = (spill_bytes + saved_bytes + 15) & !15;
        let frame_size = (total_below_rbp - saved_bytes) as u32;
        let epilogue = self.buf.new_label();
        let mut ctx = FnCtx {
            fn_id,
            slots,
            gprs,
            fprs,
            f64_consts,
            saved_gprs,
            frame_size,
            blocks: FxHashMap::default(),
            loops: Vec::new(),
            epilogue,
            use_counts,
            uses_caller_saved_pins,
            in_bounds_iv: None,
            in_bounds_arrays: Vec::new(),
            fused_builder,
            has_control_edges,
            resumes: Vec::new(),
            temp_rs_slot,
            resume_fr_slot,
            resume_in_slot,
        };

        // Prologue: push rbp; mov rbp, rsp; sub rsp, frame_size; push saved_gprs (keeps rsp%16==0!)
        self.emit_fn_prologue(&ctx);
        for (bits, xmm) in hoisted_f64_list {
            let lbl = self.intern_f64(bits);
            self.buf.movsd_rip_label(xmm, lbl);
        }

        // Safely move incoming register arguments (0..8) into their target registers/slots
        // (avoiding clobbering unread arg registers when leaf functions pin caller-saved regs!),
        // then load any stack-passed arguments (8..) from `[rbp + 16 + (idx - 8)*8]`.
        let reg_count = f.params.len().min(8);
        let has_param_alias = ctx.uses_caller_saved_pins
            && f.params[..reg_count].iter().enumerate().any(|(i, &pid)| {
                ctx.gprs.get(&pid).is_some_and(|&dst_r| {
                    ((i + 1)..reg_count).any(|j| Reg::from_arg_idx(j) == dst_r)
                })
            });
        if has_param_alias {
            let tmp_bytes = (((reg_count * 8) + 15) & !15) as u32;
            self.buf.sub_rsp_imm32(tmp_bytes);
            for i in 0..reg_count {
                self.buf
                    .mov_mr_disp32(Reg::Rsp, (i * 8) as i32, Reg::from_arg_idx(i));
            }
            for (i, &param_id) in f.params[..reg_count].iter().enumerate() {
                self.buf.mov_rm_disp32(Reg::Rax, Reg::Rsp, (i * 8) as i32);
                self.store_var(&ctx, param_id, Reg::Rax);
            }
            self.buf.add_rsp_imm32(tmp_bytes);
        } else {
            for (idx, &param_id) in f.params[..reg_count].iter().enumerate() {
                self.store_var(&ctx, param_id, Reg::from_arg_idx(idx));
            }
        }
        for (k, &param_id) in f.params[reg_count..].iter().enumerate() {
            self.buf
                .mov_rm_disp32(Reg::Rax, Reg::Rbp, (16 + k * 8) as i32);
            self.store_var(&ctx, param_id, Reg::Rax);
        }

        self.emit_seq(f, &mut ctx, body, None);
        if is_mach {
            self.emit_m7_resume_dispatch(f, &mut ctx, fn_id);
        }

        self.buf.bind(ctx.epilogue);
        self.emit_fn_epilogue(&ctx);
    }

    pub(super) fn emit_fn_prologue(&mut self, ctx: &FnCtx) {
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        if ctx.frame_size > 0 {
            self.buf.sub_rsp_imm32(ctx.frame_size);
        }
        for &reg in &ctx.saved_gprs {
            self.buf.push(reg);
        }
    }

    pub(super) fn emit_fn_epilogue(&mut self, ctx: &FnCtx) {
        for &reg in ctx.saved_gprs.iter().rev() {
            self.buf.pop(reg);
        }
        self.buf.mov_rr(Reg::Rsp, Reg::Rbp);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();
    }

    pub(super) fn store_var(&mut self, ctx: &FnCtx, var: VarId, reg: Reg) {
        if let Some(&r) = ctx.gprs.get(&var) {
            if r != reg {
                self.buf.mov_rr(r, reg);
            }
            return;
        }
        if let Some(&x) = ctx.fprs.get(&var) {
            self.buf.movq_xmm_r64(x, reg);
            return;
        }
        let off = ctx.slots[&var];
        self.buf.mov_mr_disp32(Reg::Rbp, -off, reg);
    }

    pub(super) fn load_var(&mut self, ctx: &FnCtx, var: VarId, reg: Reg) {
        if let Some(&r) = ctx.gprs.get(&var) {
            if r != reg {
                self.buf.mov_rr(reg, r);
            }
            return;
        }
        if let Some(&x) = ctx.fprs.get(&var) {
            self.buf.movq_r64_xmm(reg, x);
            return;
        }
        let off = ctx.slots[&var];
        self.buf.mov_rm_disp32(reg, Reg::Rbp, -off);
    }

    fn f64_operand(&mut self, ctx: &FnCtx, op: &Operand, fallback_xmm: u8) -> u8 {
        if let Operand::Var(v) = op {
            if let Some(&x) = ctx.fprs.get(v) {
                return x;
            }
            if let Some(&off) = ctx.slots.get(v) {
                self.buf.movsd_rm_disp32(fallback_xmm, Reg::Rbp, -off);
                return fallback_xmm;
            }
        }
        if let Operand::Const(Const::Float(fv)) = op {
            let bits = fv.to_bits();
            if let Some(&xmm) = ctx.f64_consts.get(&bits) {
                return xmm;
            }
            let lbl = self.intern_f64(bits);
            self.buf.movsd_rip_label(fallback_xmm, lbl);
            return fallback_xmm;
        }
        self.load_operand(ctx, op, Reg::Rax);
        self.buf.movq_xmm_r64(fallback_xmm, Reg::Rax);
        fallback_xmm
    }

    fn finish_f64_dst(&mut self, ctx: &FnCtx, dst: Option<VarId>, src_xmm: u8) {
        let Some(d) = dst else {
            return;
        };
        if let Some(&dx) = ctx.fprs.get(&d) {
            if dx != src_xmm {
                self.buf.movapd_rr(dx, src_xmm);
            }
        } else if let Some(&off) = ctx.slots.get(&d) {
            self.buf.movsd_mr_disp32(Reg::Rbp, -off, src_xmm);
        } else {
            self.buf.movq_r64_xmm(Reg::Rax, src_xmm);
            self.store_var(ctx, d, Reg::Rax);
        }
    }

    fn gpr_dst(ctx: &FnCtx, dst: Option<VarId>, fallback: Reg) -> Reg {
        dst.and_then(|d| ctx.gprs.get(&d).copied())
            .unwrap_or(fallback)
    }

    fn finish_gpr_dst(&mut self, ctx: &FnCtx, dst: Option<VarId>, reg: Reg) {
        if let Some(d) = dst
            && ctx.gprs.get(&d).copied() != Some(reg)
        {
            self.store_var(ctx, d, reg);
        }
    }

    pub(super) fn gpr_operand(&mut self, ctx: &FnCtx, op: &Operand, fallback: Reg) -> Reg {
        if let Operand::Var(v) = op
            && let Some(&r) = ctx.gprs.get(v)
        {
            return r;
        }
        self.load_operand(ctx, op, fallback);
        fallback
    }

    pub(super) fn load_operand(&mut self, ctx: &FnCtx, op: &Operand, reg: Reg) {
        match op {
            Operand::Var(v) => self.load_var(ctx, *v, reg),
            Operand::Const(c) => match c {
                Const::Int(i) => self.buf.mov_imm64(reg, (*i as i64) as u64),
                Const::Int64(i) => self.buf.mov_imm64(reg, *i as u64),
                Const::Float(fv) => self.buf.mov_imm64(reg, fv.to_bits()),
                Const::Bool(b) => self.buf.mov_imm32(reg, u32::from(*b)),
                Const::String(s) => {
                    let lbl = self.intern_string(s);
                    self.buf.lea_rip_label(reg, lbl);
                }
                Const::Unit => self.buf.mov_imm32(reg, 0),
            },
        }
    }

    fn emit_cmp_flags(&mut self, ctx: &FnCtx, op: PrimOp, ty: PrimTy, args: &[Operand]) -> Cond {
        let is64 = matches!(ty, PrimTy::I64 | PrimTy::U64);
        let is_unsigned = matches!(ty, PrimTy::U8 | PrimTy::U32 | PrimTy::U64);
        let lhs = self.gpr_operand(ctx, &args[0], Reg::Rax);
        if let Some(k) = imm32_const(&args[1]) {
            self.buf.cmp_r_imm32(is64, lhs, k);
        } else {
            let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
            self.buf.cmp_rr_sized(is64, lhs, rhs);
        }
        match (op, is_unsigned) {
            (PrimOp::Eq, _) => Cond::E,
            (PrimOp::Ne, _) => Cond::Ne,
            (PrimOp::Lt, false) => Cond::L,
            (PrimOp::Le, false) => Cond::Le,
            (PrimOp::Gt, false) => Cond::G,
            (PrimOp::Ge, false) => Cond::Ge,
            (PrimOp::Lt, true) => Cond::B,
            (PrimOp::Le, true) => Cond::Be,
            (PrimOp::Gt, true) => Cond::A,
            (PrimOp::Ge, true) => Cond::Ae,
            (
                PrimOp::Add
                | PrimOp::Sub
                | PrimOp::Mul
                | PrimOp::Div
                | PrimOp::Rem
                | PrimOp::Neg
                | PrimOp::Not,
                _,
            ) => unreachable!(),
        }
    }

    fn emit_seq_stmts(&mut self, f: &Function, ctx: &mut FnCtx, seq_id: SeqId) {
        let stmts = &f.seqs[seq_id].stmts;
        self.emit_stmt_slice(f, ctx, stmts);
    }

    fn emit_stmt_slice(&mut self, f: &Function, ctx: &mut FnCtx, stmts: &[emela_lir::StmtId]) {
        let mut idx = 0;
        while idx < stmts.len() {
            // 0. Zero-list `Array.from_list(cons_builder(...))` stream fusion:
            if !super::stmt_has_control_edges(&f.stmts[stmts[idx]])
                && let Some((cid, call_args, arr_dst, consumed)) =
                    super::match_array_from_list_call_fusion(f, stmts, idx, &ctx.use_counts)
                && let Some((flbl, fb)) = self.fused_array_labels.get(&cid).cloned()
                && super::call_args_match_fused_builder(f, &stmts[..idx], &call_args, &fb)
            {
                for (i, arg) in call_args.iter().take(8).enumerate() {
                    self.load_operand(ctx, arg, Reg::from_arg_idx(i));
                }
                self.buf.call(flbl);
                if let Some(d) = arr_dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
                if let Stmt::Let {
                    dst: Some(list_v), ..
                } = &f.stmts[stmts[idx]]
                {
                    // Zero out skipped list binding so any later `Stmt::Drop(list_v)` is a no-op.
                    self.buf.mov_imm32(Reg::Rax, 0);
                    self.store_var(ctx, *list_v, Reg::Rax);
                    for &mid_sid in &stmts[idx + 1..idx + consumed - 1] {
                        match &f.stmts[mid_sid] {
                            Stmt::Drop(v) if v == list_v => {}
                            Stmt::Dup(_) | Stmt::Drop(_) => {
                                self.emit_stmt(f, ctx, mid_sid);
                            }
                            Stmt::Let { .. }
                            | Stmt::If { .. }
                            | Stmt::Switch { .. }
                            | Stmt::Loop { .. }
                            | Stmt::Block { .. }
                            | Stmt::Protect { .. } => {
                                unreachable!("fusion window contains only Dup/Drop")
                            }
                        }
                    }
                }
                idx += consumed;
                continue;
            }
            // 1a. Perceus dynamic FBIP reuse on the universal 16-byte RC header:
            if !ctx.has_control_edges
                && let Some(plan) = super::match_dynamic_perceus_reuse(&self.m.core, f, stmts, idx)
            {
                for &mid_sid in &stmts[idx + 1..plan.make_idx] {
                    self.emit_stmt(f, ctx, mid_sid);
                }
                let slow_drop = self.buf.new_label();
                let slow_alloc = self.buf.new_label();
                let init_fields = self.buf.new_label();
                self.load_var(ctx, plan.old_v, Reg::R11);
                self.buf.test_rr(true, Reg::R11, Reg::R11);
                self.buf.jcc(Cond::E, slow_alloc);
                self.buf.mov_rm32_disp32(Reg::Rcx, Reg::R11, -16);
                self.buf.cmp_r_imm32(false, Reg::Rcx, 1);
                self.buf.jcc(Cond::Ne, slow_drop);
                self.buf.mov_rm_disp32(Reg::Rcx, Reg::R11, -8);
                self.buf
                    .shr_imm(true, Reg::Rcx, super::DESC_BIN_SHIFT as u8);
                self.buf.cmp_r_imm32(true, Reg::Rcx, plan.new_bin as i32);
                self.buf.jcc(Cond::E, init_fields);
                self.buf.bind(slow_drop);
                self.emit_inline_drop(Reg::R11);
                self.buf.bind(slow_alloc);
                self.emit_inline_alloc_rc(plan.bytes, 0);
                self.buf.mov_rr(Reg::R11, Reg::Rax);

                self.buf.bind(init_fields);
                self.buf.mov_imm32(Reg::Rax, plan.variant);
                self.buf.mov_mr_disp32(Reg::R11, 0, Reg::Rax);
                for (i, arg) in plan.args.iter().enumerate() {
                    let ar = self.gpr_operand(ctx, arg, Reg::Rax);
                    self.buf.mov_mr_disp32(Reg::R11, ((i + 1) * 8) as i32, ar);
                }
                self.store_var(ctx, plan.dst, Reg::R11);
                idx = plan.make_idx + 1;
                continue;
            }
            // 1b. Branchless Diamond `Recur` if-conversion (x86_64 `CMOV` + SSE2 `cmpsd` blend):
            if !ctx.has_control_edges
                && let Some((hdr_lbl, loop_vars)) = ctx.loops.last().cloned()
                && let Some(plan) =
                    super::match_if_conv_recur(f, stmts, idx, &ctx.use_counts, &loop_vars)
                && self.can_emit_if_conv_recur_x64(f, &plan, &loop_vars)
            {
                self.emit_if_conv_recur(f, ctx, &plan, &loop_vars, hdr_lbl);
                return;
            }
            // 1c. Branchless Value-producing `If` if-conversion (x86_64 `CMOV` + SSE2 blend):
            if !ctx.has_control_edges
                && let Some(val_if) = super::match_if_conv_value(f, stmts, idx, &ctx.use_counts)
            {
                self.emit_if_conv_value(f, ctx, &val_if);
                idx += 2;
                continue;
            }
            // Fused integer or IEEE-754 F64 compare-and-branch:
            // `let c = a <cmp> b; if c { then } else { else_ }`
            if idx + 1 < stmts.len()
                && !super::stmt_has_control_edges(&f.stmts[stmts[idx]])
                && let Stmt::Let {
                    dst: Some(cond_var),
                    value: Value::Prim { op, ty, args },
                    on_suspend: None,
                    ..
                } = &f.stmts[stmts[idx]]
                && matches!(
                    op,
                    PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge
                )
                && *ty != PrimTy::String
                && ctx.use_counts.get(cond_var).copied().unwrap_or(0) == 1
                && let Stmt::If {
                    dst: if_dst,
                    cond: Operand::Var(if_var),
                    then,
                    else_,
                } = &f.stmts[stmts[idx + 1]]
                && if_var == cond_var
            {
                let else_lbl = self.buf.new_label();
                let end_lbl = self.buf.new_label();
                if *ty == PrimTy::F64 {
                    // NaN-exact fused SSE2 `ucomisd` branch (zero `setcc`/`movzx`/`test`/spill!).
                    let x0 = self.f64_operand(ctx, &args[0], 0);
                    let x1 = self.f64_operand(ctx, &args[1], 1);
                    match op {
                        PrimOp::Lt => {
                            // a < b <=> b > a; false (jump else) on Be (CF=1 || ZF=1, incl. NaN!)
                            self.buf.ucomisd(x1, x0);
                            self.buf.jcc(Cond::Be, else_lbl);
                        }
                        PrimOp::Le => {
                            // a <= b <=> b >= a; false (jump else) on B (CF=1, incl. NaN!)
                            self.buf.ucomisd(x1, x0);
                            self.buf.jcc(Cond::B, else_lbl);
                        }
                        PrimOp::Gt => {
                            self.buf.ucomisd(x0, x1);
                            self.buf.jcc(Cond::Be, else_lbl);
                        }
                        PrimOp::Ge => {
                            self.buf.ucomisd(x0, x1);
                            self.buf.jcc(Cond::B, else_lbl);
                        }
                        PrimOp::Eq => {
                            self.buf.ucomisd(x0, x1);
                            self.buf.jcc(Cond::Ne, else_lbl);
                            self.buf.jcc(Cond::P, else_lbl);
                        }
                        PrimOp::Ne => {
                            let then_lbl = self.buf.new_label();
                            self.buf.ucomisd(x0, x1);
                            self.buf.jcc(Cond::P, then_lbl);
                            self.buf.jcc(Cond::E, else_lbl);
                            self.buf.bind(then_lbl);
                        }
                        PrimOp::Add
                        | PrimOp::Sub
                        | PrimOp::Mul
                        | PrimOp::Div
                        | PrimOp::Rem
                        | PrimOp::Neg
                        | PrimOp::Not => unreachable!(),
                    }
                } else {
                    let cond = self.emit_cmp_flags(ctx, *op, *ty, args);
                    self.buf.jcc(cond.invert(), else_lbl);
                }
                self.emit_seq(f, ctx, *then, *if_dst);
                self.buf.jmp(end_lbl);
                self.buf.bind(else_lbl);
                self.emit_seq(f, ctx, *else_, *if_dst);
                self.buf.bind(end_lbl);
                idx += 2;
                continue;
            }
            self.emit_stmt(f, ctx, stmts[idx]);
            idx += 1;
        }
    }

    /// Emits a NaN-exact 64-bit SSE2 mask (`0xFFFF..` if true, `0x0000..` if false) into `xmm2`
    /// (clobbers `xmm0`, `xmm1`, `rax`, `rcx`).
    fn emit_cmp_mask_xmm2(&mut self, ctx: &FnCtx, op: PrimOp, ty: PrimTy, args: &[Operand]) {
        if ty == PrimTy::F64 {
            let (lhs_op, rhs_op, pred) = match op {
                PrimOp::Eq => (&args[0], &args[1], 0u8),
                PrimOp::Lt => (&args[0], &args[1], 1u8),
                PrimOp::Le => (&args[0], &args[1], 2u8),
                PrimOp::Ne => (&args[0], &args[1], 4u8),
                PrimOp::Gt => (&args[1], &args[0], 1u8),
                PrimOp::Ge => (&args[1], &args[0], 2u8),
                PrimOp::Add
                | PrimOp::Sub
                | PrimOp::Mul
                | PrimOp::Div
                | PrimOp::Rem
                | PrimOp::Neg
                | PrimOp::Not => unreachable!(),
            };
            let lx = self.f64_operand(ctx, lhs_op, 0);
            let rx = self.f64_operand(ctx, rhs_op, 1);
            self.buf.movapd_rr(2, lx);
            self.buf.cmpsd(2, rx, pred);
        } else {
            let cond = self.emit_cmp_flags(ctx, op, ty, args);
            self.buf.setcc_bool(cond, Reg::Rax);
            self.buf.neg_r(true, Reg::Rax);
            self.buf.movq_xmm_r64(2, Reg::Rax);
        }
    }

    /// Blends `t_op` (when `xmm2 == all-1s`) vs `e_op` (when `xmm2 == all-0s`) into `xmm0`,
    /// preserving `xmm2` via `rdx` if `preserve_mask` is true.
    fn emit_f64_blend_from_xmm2(
        &mut self,
        ctx: &FnCtx,
        t_op: &Operand,
        e_op: &Operand,
        preserve_mask: bool,
    ) {
        if preserve_mask {
            self.buf.movq_r64_xmm(Reg::Rdx, 2);
        }
        let tx = self.f64_operand(ctx, t_op, 0);
        if tx != 0 {
            self.buf.movapd_rr(0, tx);
        }
        let ex = self.f64_operand(ctx, e_op, 1);
        self.buf.andpd(0, 2);
        self.buf.andnpd(2, ex);
        self.buf.orpd(0, 2);
        if preserve_mask {
            self.buf.movq_xmm_r64(2, Reg::Rdx);
        }
    }

    fn emit_if_conv_value(&mut self, f: &Function, ctx: &mut FnCtx, val_if: &super::IfConvValue) {
        self.emit_seq(f, ctx, val_if.then, Some(val_if.dst));
        self.emit_seq_stmts(f, ctx, val_if.else_);
        let dst_is_f64 = f.vars[val_if.dst].repr == Repr::F64;
        if !dst_is_f64 && val_if.cmp_ty != PrimTy::F64 {
            // Fast path: pure integer `cmp + cmov` (zero XMM moves!).
            self.load_operand(ctx, &val_if.else_yield, Reg::R11);
            let cond = self.emit_cmp_flags(ctx, val_if.cmp_op, val_if.cmp_ty, &val_if.cmp_args);
            let d_reg = Self::gpr_dst(ctx, Some(val_if.dst), Reg::Rax);
            if d_reg == Reg::Rax {
                self.load_var(ctx, val_if.dst, Reg::Rax);
            }
            self.buf.cmov_rr(true, cond.invert(), d_reg, Reg::R11);
            self.finish_gpr_dst(ctx, Some(val_if.dst), d_reg);
        } else if dst_is_f64 {
            self.emit_cmp_mask_xmm2(ctx, val_if.cmp_op, val_if.cmp_ty, &val_if.cmp_args);
            self.emit_f64_blend_from_xmm2(
                ctx,
                &Operand::Var(val_if.dst),
                &val_if.else_yield,
                false,
            );
            self.finish_f64_dst(ctx, Some(val_if.dst), 0);
        } else {
            // F64 condition selecting an integer value: `cmpsd` mask -> `movq rax, xmm2; test; cmov`.
            self.load_operand(ctx, &val_if.else_yield, Reg::R11);
            self.emit_cmp_mask_xmm2(ctx, val_if.cmp_op, val_if.cmp_ty, &val_if.cmp_args);
            self.buf.movq_r64_xmm(Reg::Rdx, 2);
            self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
            let d_reg = Self::gpr_dst(ctx, Some(val_if.dst), Reg::Rax);
            if d_reg == Reg::Rax {
                self.load_var(ctx, val_if.dst, Reg::Rax);
            }
            self.buf.cmov_rr(true, Cond::E, d_reg, Reg::R11);
            self.finish_gpr_dst(ctx, Some(val_if.dst), d_reg);
        }
    }

    fn can_emit_if_conv_recur_x64(
        &self,
        f: &Function,
        plan: &super::IfConvRecurPlan,
        loop_vars: &[VarId],
    ) -> bool {
        // Without AVX `vblendvpd`, SSE2-v1 F64 blending (`cmpsd` + `andpd`/`andnpd`/`orpd` +
        // `movq` mask reloads) costs ~6 ops per F64 accumulator and increases XMM spill pressure,
        // whereas integer `CMOV` is 1 single-cycle instruction. Keep `IfConvRecur` integer-focused
        // on x86_64 (AArch64 uses single-cycle `FCSEL` for F64 accumulators!).
        if loop_vars.iter().any(|&lv| f.vars[lv].repr == Repr::F64) {
            return false;
        }
        if let super::IfConvRecur::Branch { then, else_, .. } = &plan.tree
            && matches!(then.as_ref(), super::IfConvRecur::Leaf { .. })
            && matches!(else_.as_ref(), super::IfConvRecur::Leaf { .. })
        {
            return true;
        }
        // Depth-2+ on x86_64: supported cleanly for all integer/ref loops with integer comparisons.
        fn all_int_cmps(node: &super::IfConvRecur) -> bool {
            match node {
                super::IfConvRecur::Leaf { .. } => true,
                super::IfConvRecur::Branch {
                    cmp_ty,
                    then,
                    else_,
                    ..
                } => *cmp_ty != PrimTy::F64 && all_int_cmps(then) && all_int_cmps(else_),
            }
        }
        all_int_cmps(&plan.tree)
    }

    fn emit_if_conv_recur_eval_stmts(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        node: &super::IfConvRecur,
        skipped: &FxHashSet<emela_lir::StmtId>,
    ) {
        match node {
            super::IfConvRecur::Leaf { stmts, .. } => {
                if skipped.is_empty() {
                    self.emit_stmt_slice(f, ctx, stmts);
                } else {
                    let filtered: Vec<emela_lir::StmtId> = stmts
                        .iter()
                        .copied()
                        .filter(|s| !skipped.contains(s))
                        .collect();
                    self.emit_stmt_slice(f, ctx, &filtered);
                }
            }
            super::IfConvRecur::Branch {
                prefix_stmts,
                then,
                else_,
                ..
            } => {
                if !prefix_stmts.is_empty() {
                    self.emit_stmt_slice(f, ctx, prefix_stmts);
                }
                self.emit_if_conv_recur_eval_stmts(f, ctx, then, skipped);
                self.emit_if_conv_recur_eval_stmts(f, ctx, else_, skipped);
            }
        }
    }

    /// Evaluates a depth-1 or depth-2 integer-only `IfConvRecur` subtree for `lv[k]` into `dst`.
    /// Note: `dst` must be `Reg::Rdx` or `Reg::R11` (never clobbered by `emit_cmp_flags`).
    fn eval_int_recur_node_x64(
        &mut self,
        ctx: &FnCtx,
        node: &super::IfConvRecur,
        k: usize,
        dst: Reg,
    ) {
        match node {
            super::IfConvRecur::Leaf { args, .. } => {
                self.load_operand(ctx, &args[k], dst);
            }
            super::IfConvRecur::Branch {
                cmp_op,
                cmp_ty,
                cmp_args,
                then,
                else_,
                ..
            } => {
                if let (
                    super::IfConvRecur::Leaf { args: ta, .. },
                    super::IfConvRecur::Leaf { args: ea, .. },
                ) = (then.as_ref(), else_.as_ref())
                    && ta[k] == ea[k]
                {
                    self.load_operand(ctx, &ta[k], dst);
                    return;
                }
                let other = if dst == Reg::Rdx { Reg::R11 } else { Reg::Rdx };
                // Evaluate the deeper child first into `dst`, then the leaf sibling into `other`.
                let then_is_leaf = matches!(then.as_ref(), super::IfConvRecur::Leaf { .. });
                if then_is_leaf {
                    self.eval_int_recur_node_x64(ctx, else_, k, dst);
                    self.eval_int_recur_node_x64(ctx, then, k, other);
                    let cond = self.emit_cmp_flags(ctx, *cmp_op, *cmp_ty, cmp_args);
                    self.buf.cmov_rr(true, cond, dst, other);
                } else {
                    self.eval_int_recur_node_x64(ctx, then, k, dst);
                    self.eval_int_recur_node_x64(ctx, else_, k, other);
                    let cond = self.emit_cmp_flags(ctx, *cmp_op, *cmp_ty, cmp_args);
                    self.buf.cmov_rr(true, cond.invert(), dst, other);
                }
            }
        }
    }

    fn emit_if_conv_recur(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        plan: &super::IfConvRecurPlan,
        loop_vars: &[VarId],
        hdr_lbl: Label,
    ) {
        // On x86_64, only skip `common_inc_vars` (not `deferred_ops`, since x86_64 `add`/`sub`
        // clobber EFLAGS while Depth-1 `cmov` reuses EFLAGS!).
        let skipped_common: FxHashSet<emela_lir::StmtId> = plan
            .skipped_inc_stmts
            .iter()
            .copied()
            .filter(|&sid| {
                f.stmts[sid]
                    .dst()
                    .is_none_or(|d| !plan.deferred_ops.contains_key(&d))
            })
            .collect();
        self.emit_if_conv_recur_eval_stmts(f, ctx, &plan.tree, &skipped_common);

        if let super::IfConvRecur::Branch {
            cmp_op,
            cmp_ty,
            cmp_args,
            then,
            else_,
            ..
        } = &plan.tree
            && let (
                super::IfConvRecur::Leaf { args: ta, .. },
                super::IfConvRecur::Leaf { args: ea, .. },
            ) = (then.as_ref(), else_.as_ref())
        {
            let needs_f64_mask = *cmp_ty == PrimTy::F64
                || loop_vars.iter().enumerate().any(|(k, &lv)| {
                    !plan.common_inc_vars.contains(&k)
                        && ta[k] != ea[k]
                        && f.vars[lv].repr == Repr::F64
                });
            if needs_f64_mask {
                // Compute 64-bit SSE2 mask ONCE into `xmm2` (handles F64 & Int vars with 0 branches!).
                self.emit_cmp_mask_xmm2(ctx, *cmp_op, *cmp_ty, cmp_args);
                for (k, &lv) in loop_vars.iter().enumerate() {
                    if plan.common_inc_vars.contains(&k) {
                        continue;
                    }
                    if ta[k] == ea[k] {
                        if ta[k] != Operand::Var(lv) {
                            if f.vars[lv].repr == Repr::F64 {
                                let x = self.f64_operand(ctx, &ta[k], 0);
                                self.finish_f64_dst(ctx, Some(lv), x);
                            } else {
                                let r = self.gpr_operand(ctx, &ta[k], Reg::Rax);
                                self.store_var(ctx, lv, r);
                            }
                        }
                        continue;
                    }
                    if f.vars[lv].repr == Repr::F64 {
                        self.emit_f64_blend_from_xmm2(ctx, &ta[k], &ea[k], true);
                        self.finish_f64_dst(ctx, Some(lv), 0);
                    } else {
                        self.buf.movq_r64_xmm(Reg::Rdx, 2);
                        self.load_operand(ctx, &ea[k], Reg::R11);
                        let t_r = self.gpr_operand(ctx, &ta[k], Reg::Rax);
                        let out_r = Self::gpr_dst(ctx, Some(lv), Reg::Rax);
                        if out_r != t_r {
                            self.buf.mov_rr(out_r, t_r);
                        }
                        self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
                        self.buf.cmov_rr(true, Cond::E, out_r, Reg::R11);
                        self.finish_gpr_dst(ctx, Some(lv), out_r);
                    }
                }
            } else {
                // Pure integer Depth-1 diamond: emit `cmp` ONCE and reuse EFLAGS across all `cmov`s!
                let cond = self.emit_cmp_flags(ctx, *cmp_op, *cmp_ty, cmp_args);
                for (k, &lv) in loop_vars.iter().enumerate() {
                    if plan.common_inc_vars.contains(&k) {
                        continue;
                    }
                    if ta[k] == ea[k] {
                        if ta[k] != Operand::Var(lv) {
                            let r = self.gpr_operand(ctx, &ta[k], Reg::Rax);
                            self.store_var(ctx, lv, r);
                        }
                        continue;
                    }
                    self.load_operand(ctx, &ea[k], Reg::R11);
                    let t_r = self.gpr_operand(ctx, &ta[k], Reg::Rax);
                    let out_r = Self::gpr_dst(ctx, Some(lv), Reg::Rax);
                    if out_r != t_r {
                        self.buf.mov_rr(out_r, t_r);
                    }
                    self.buf.cmov_rr(true, cond.invert(), out_r, Reg::R11);
                    self.finish_gpr_dst(ctx, Some(lv), out_r);
                }
            }
        } else {
            // Depth-2 integer diamond (e.g. `process_batch` 3-way commit/reject dispatch).
            for (k, &lv) in loop_vars.iter().enumerate() {
                if plan.common_inc_vars.contains(&k) {
                    continue;
                }
                self.eval_int_recur_node_x64(ctx, &plan.tree, k, Reg::Rdx);
                self.store_var(ctx, lv, Reg::Rdx);
            }
        }

        for &k in &plan.common_inc_vars {
            let lv = loop_vars[k];
            let out = Self::gpr_dst(ctx, Some(lv), Reg::Rax);
            if out == Reg::Rax {
                self.load_var(ctx, lv, Reg::Rax);
            }
            self.buf.add_r_imm32_sized(false, out, 1);
            self.finish_gpr_dst(ctx, Some(lv), out);
        }

        self.buf.jmp(hdr_lbl);
    }

    fn emit_recur_assigns(&mut self, ctx: &FnCtx, loop_vars: &[VarId], args: &[Operand]) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum MoveLoc {
            Gpr(Reg),
            Fpr(u8),
            Slot(i32),
        }
        #[derive(Clone, Copy)]
        enum MoveSrc<'a> {
            Loc(MoveLoc),
            Const(&'a Operand),
            CycleGpr, // held in Reg::Rcx (never allocated in ctx.gprs, never clobbered by Rax)
            CycleFpr, // held in xmm1 (never allocated in ctx.fprs, never clobbered by xmm0)
        }
        let var_loc = |v: VarId| -> MoveLoc {
            if let Some(&r) = ctx.gprs.get(&v) {
                MoveLoc::Gpr(r)
            } else if let Some(&x) = ctx.fprs.get(&v) {
                MoveLoc::Fpr(x)
            } else {
                MoveLoc::Slot(ctx.slots[&v])
            }
        };

        let mut pending: Vec<(MoveSrc<'_>, MoveLoc)> = Vec::with_capacity(args.len());
        for (op, &lv) in args.iter().zip(loop_vars.iter()) {
            let dst = var_loc(lv);
            let src = match op {
                Operand::Var(v) => {
                    let sl = var_loc(*v);
                    if sl == dst {
                        continue;
                    }
                    MoveSrc::Loc(sl)
                }
                Operand::Const(_) => MoveSrc::Const(op),
            };
            pending.push((src, dst));
        }

        while !pending.is_empty() {
            let ready = pending.iter().enumerate().position(|(i, (_, dst))| {
                !pending
                    .iter()
                    .enumerate()
                    .any(|(j, (src, _))| j != i && matches!(src, MoveSrc::Loc(sl) if sl == dst))
            });
            if let Some(idx) = ready {
                let (src, dst) = pending.remove(idx);
                match (src, dst) {
                    (MoveSrc::Loc(MoveLoc::Gpr(_)) | MoveSrc::CycleGpr, dst_loc) => {
                        let sr = if matches!(src, MoveSrc::CycleGpr) {
                            Reg::Rcx
                        } else if let MoveSrc::Loc(MoveLoc::Gpr(r)) = src {
                            r
                        } else {
                            unreachable!()
                        };
                        match dst_loc {
                            MoveLoc::Gpr(dr) => {
                                if dr != sr {
                                    self.buf.mov_rr(dr, sr);
                                }
                            }
                            MoveLoc::Fpr(dx) => self.buf.movq_xmm_r64(dx, sr),
                            MoveLoc::Slot(off) => self.buf.mov_mr_disp32(Reg::Rbp, -off, sr),
                        }
                    }
                    (MoveSrc::Loc(MoveLoc::Fpr(_)) | MoveSrc::CycleFpr, dst_loc) => {
                        let sx = if matches!(src, MoveSrc::CycleFpr) {
                            1
                        } else if let MoveSrc::Loc(MoveLoc::Fpr(x)) = src {
                            x
                        } else {
                            unreachable!()
                        };
                        match dst_loc {
                            MoveLoc::Fpr(dx) => {
                                if dx != sx {
                                    self.buf.movapd_rr(dx, sx);
                                }
                            }
                            MoveLoc::Gpr(dr) => self.buf.movq_r64_xmm(dr, sx),
                            MoveLoc::Slot(off) => {
                                self.buf.movsd_mr_disp32(Reg::Rbp, -off, sx);
                            }
                        }
                    }
                    (MoveSrc::Loc(MoveLoc::Slot(soff)), dst_loc) => match dst_loc {
                        MoveLoc::Gpr(dr) => self.buf.mov_rm_disp32(dr, Reg::Rbp, -soff),
                        MoveLoc::Fpr(dx) => self.buf.movsd_rm_disp32(dx, Reg::Rbp, -soff),
                        MoveLoc::Slot(doff) => {
                            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -soff);
                            self.buf.mov_mr_disp32(Reg::Rbp, -doff, Reg::Rax);
                        }
                    },
                    (MoveSrc::Const(op), dst_loc) => match dst_loc {
                        MoveLoc::Fpr(dx) => {
                            let x = self.f64_operand(ctx, op, dx);
                            if x != dx {
                                self.buf.movapd_rr(dx, x);
                            }
                        }
                        MoveLoc::Gpr(dr) => self.load_operand(ctx, op, dr),
                        MoveLoc::Slot(doff) => {
                            self.load_operand(ctx, op, Reg::Rax);
                            self.buf.mov_mr_disp32(Reg::Rbp, -doff, Reg::Rax);
                        }
                    },
                }
            } else {
                let (_, cycle_dst) = pending[0];
                let is_fpr_cycle = match cycle_dst {
                    MoveLoc::Fpr(sx) => {
                        self.buf.movapd_rr(1, sx);
                        true
                    }
                    MoveLoc::Gpr(sr) => {
                        self.buf.mov_rr(Reg::Rcx, sr);
                        false
                    }
                    MoveLoc::Slot(soff) => {
                        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -soff);
                        false
                    }
                };
                for (src, _) in &mut pending {
                    if matches!(src, MoveSrc::Loc(sl) if *sl == cycle_dst) {
                        *src = if is_fpr_cycle {
                            MoveSrc::CycleFpr
                        } else {
                            MoveSrc::CycleGpr
                        };
                    }
                }
            }
        }
    }

    fn emit_term(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        seq_id: SeqId,
        yield_dst: Option<VarId>,
    ) {
        let seq = &f.seqs[seq_id];
        match &seq.term {
            Term::Yield(val) => {
                if let (Some(dst), Some(op)) = (yield_dst, val) {
                    if ctx.fprs.contains_key(&dst) {
                        let x = self.f64_operand(ctx, op, 0);
                        self.finish_f64_dst(ctx, Some(dst), x);
                    } else {
                        let r = self.gpr_operand(ctx, op, Reg::Rax);
                        self.store_var(ctx, dst, r);
                    }
                }
            }
            Term::Return(val) => {
                if let Some(op) = val {
                    self.load_operand(ctx, op, Reg::Rax);
                } else {
                    self.buf.mov_imm32(Reg::Rax, 0);
                }
                self.buf.jmp(ctx.epilogue);
            }
            Term::Break { label, value } => {
                if let Some(&(exit_lbl, dst_opt)) = ctx.blocks.get(label) {
                    if let (Some(dst), Some(op)) = (dst_opt, value) {
                        if ctx.fprs.contains_key(&dst) {
                            let x = self.f64_operand(ctx, op, 0);
                            self.finish_f64_dst(ctx, Some(dst), x);
                        } else {
                            let r = self.gpr_operand(ctx, op, Reg::Rax);
                            self.store_var(ctx, dst, r);
                        }
                    }
                    self.buf.jmp(exit_lbl);
                } else {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Internal,
                        format!("unknown break label in `{}`", f.name),
                    ));
                }
            }
            Term::Recur(args) => {
                if let Some((hdr_lbl, loop_vars)) = ctx.loops.last().cloned() {
                    self.emit_recur_assigns(ctx, &loop_vars, args);
                    self.buf.jmp(hdr_lbl);
                } else {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Internal,
                        format!("`recur` outside loop in `{}`", f.name),
                    ));
                }
            }
            Term::Unwind | Term::Fail(_) => self.emit_m7_term(f, ctx, &seq.term),
            Term::Unreachable => {
                self.buf.mov_imm32(Reg::Rdi, 101);
                self.buf.call(self.exit_helper);
            }
            Term::Defect(op, _) => {
                self.load_operand(ctx, op, Reg::Rdi);
                self.buf.jmp(self.defect_str_helper);
            }
        }
    }

    pub(super) fn emit_seq(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        seq_id: SeqId,
        yield_dst: Option<VarId>,
    ) {
        self.emit_seq_stmts(f, ctx, seq_id);
        self.emit_term(f, ctx, seq_id, yield_dst);
    }

    fn emit_stmt(&mut self, f: &Function, ctx: &mut FnCtx, sid: emela_lir::StmtId) {
        let stmt = &f.stmts[sid];
        match stmt {
            Stmt::Let {
                dst,
                value,
                on_defect,
                on_suspend,
            } => {
                let reuse_var = f.reuse.get(&sid).copied();
                self.emit_m7_stmt_let(
                    f,
                    ctx,
                    sid,
                    *dst,
                    value,
                    *on_defect,
                    on_suspend.as_ref(),
                    reuse_var,
                );
            }
            Stmt::If {
                dst,
                cond,
                then,
                else_,
            } => {
                let else_lbl = self.buf.new_label();
                let end_lbl = self.buf.new_label();
                self.load_operand(ctx, cond, Reg::Rax);
                self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                self.buf.jcc(Cond::E, else_lbl);
                self.emit_seq(f, ctx, *then, *dst);
                self.buf.jmp(end_lbl);
                self.buf.bind(else_lbl);
                self.emit_seq(f, ctx, *else_, *dst);
                self.buf.bind(end_lbl);
            }
            Stmt::Switch {
                dst,
                on,
                cases,
                default,
            } => {
                let (scrut_var, is64) = match *on {
                    SwitchOn::Tag(v) => (v, false),
                    SwitchOn::Lit(v) => (v, f.vars[v].repr == Repr::I64),
                };
                let end_lbl = self.buf.new_label();
                let mut case_labels = Vec::with_capacity(cases.len());
                for _ in cases {
                    case_labels.push(self.buf.new_label());
                }
                let default_lbl = self.buf.new_label();

                self.load_var(ctx, scrut_var, Reg::Rax);
                if matches!(*on, SwitchOn::Tag(_)) && f.vars[scrut_var].repr == Repr::Ref {
                    // Heap enum object: word 0 stores the variant tag.
                    self.buf.mov_rm_disp32(Reg::Rax, Reg::Rax, 0);
                }
                for (case, &lbl) in cases.iter().zip(&case_labels) {
                    for key in &case.keys {
                        let key_val: u64 = match key {
                            CaseKey::Variant(idx) => *idx as u64,
                            CaseKey::Lit(Const::Int(i)) => (*i as i64) as u64,
                            CaseKey::Lit(Const::Int64(i)) => *i as u64,
                            CaseKey::Lit(Const::Bool(b)) => u64::from(*b),
                            CaseKey::Lit(Const::Float(_) | Const::String(_) | Const::Unit) => {
                                self.errors.push(AsmError::new(
                                    AsmErrorKind::Unsupported,
                                    format!("unsupported switch key in `{}`", f.name),
                                ));
                                return;
                            }
                        };
                        self.buf.mov_imm64(Reg::Rcx, key_val);
                        self.buf.cmp_rr_sized(is64, Reg::Rax, Reg::Rcx);
                        self.buf.jcc(Cond::E, lbl);
                    }
                }
                self.buf.jmp(default_lbl);

                for (case, &lbl) in cases.iter().zip(&case_labels) {
                    self.buf.bind(lbl);
                    self.emit_seq(f, ctx, case.body, *dst);
                    self.buf.jmp(end_lbl);
                }
                self.buf.bind(default_lbl);
                if let Some(def_seq) = default {
                    self.emit_seq(f, ctx, *def_seq, *dst);
                }
                self.buf.bind(end_lbl);
            }
            Stmt::Loop {
                dst,
                vars,
                inits,
                body,
            } => {
                for (&v, init) in vars.iter().zip(inits) {
                    if ctx.fprs.contains_key(&v) {
                        let x = self.f64_operand(ctx, init, 0);
                        self.finish_f64_dst(ctx, Some(v), x);
                    } else if let Some(&dst_r) = ctx.gprs.get(&v) {
                        self.load_operand(ctx, init, dst_r);
                    } else {
                        let r = self.gpr_operand(ctx, init, Reg::Rax);
                        self.store_var(ctx, v, r);
                    }
                }
                if let Some(fb) = ctx.fused_builder.clone()
                    && fb.loop_body == *body
                {
                    // Allocate `(max(0, limit) + 1) * 8` array once and write `[len = n]` into `acc`!
                    self.load_operand(ctx, &fb.limit, Reg::Rax);
                    self.buf.movsxd(Reg::Rax, Reg::Rax);
                    self.buf.mov_imm32(Reg::Rcx, 0);
                    self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                    self.buf.cmov_rr(true, Cond::L, Reg::Rax, Reg::Rcx);
                    self.buf.mov_rr(Reg::Rdi, Reg::Rax);
                    self.buf.add_r_imm32(Reg::Rdi, 1);
                    self.buf.shl_imm(true, Reg::Rdi, 3);
                    self.buf.mov_imm64(
                        Reg::Rsi,
                        if fb.elem_is_ref {
                            super::DESC_REF_ARRAY
                        } else {
                            0
                        },
                    );
                    self.buf.call(self.alloc_rc_helper);
                    self.load_operand(ctx, &fb.limit, Reg::Rcx);
                    self.buf.movsxd(Reg::Rcx, Reg::Rcx);
                    self.buf.mov_imm32(Reg::Rdx, 0);
                    self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
                    self.buf.cmov_rr(true, Cond::L, Reg::Rcx, Reg::Rdx);
                    self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
                    self.store_var(ctx, fb.acc, Reg::Rax);
                }
                if !super::seq_has_control_edges(f, *body)
                    && let Some(gl) =
                        super::match_guarded_array_loop(f, vars, *body, &ctx.use_counts)
                {
                    let exit_lbl = self.buf.new_label();
                    let slow_lbl = self.buf.new_label();
                    let fast4_lbl = self.buf.new_label();
                    let fast1_lbl = self.buf.new_label();
                    let done_lbl = self.buf.new_label();

                    let entry_cond = self.emit_cmp_flags(ctx, gl.cmp_op, gl.cmp_ty, &gl.cmp_args);
                    let continue_cond = if gl.continue_on_true {
                        entry_cond
                    } else {
                        entry_cond.invert()
                    };
                    self.buf.jcc(continue_cond.invert(), exit_lbl);

                    // Hoisted bounds check: `iv >= 0` and `limit <= arr.len` for all guarded arrays.
                    let iv_r = self.gpr_operand(ctx, &Operand::Var(gl.iv), Reg::Rax);
                    self.buf.cmp_r_imm32(false, iv_r, 0);
                    self.buf.jcc(Cond::L, slow_lbl);
                    self.load_operand(ctx, &gl.limit, Reg::Rcx);
                    self.buf.movsxd(Reg::Rcx, Reg::Rcx);
                    for &arr in &gl.hoisted_arrays {
                        let arr_r = self.gpr_operand(ctx, &Operand::Var(arr), Reg::Rax);
                        self.buf.mov_rm_disp32(Reg::Rdx, arr_r, 0);
                        self.buf.cmp_rr(Reg::Rcx, Reg::Rdx);
                        self.buf.jcc(Cond::G, slow_lbl);
                    }

                    // Normalize pinned `iv` to clean 64-bit unsigned once (`add r32, 1` keeps upper 32 bits 0!).
                    if let Some(&piv) = ctx.gprs.get(&gl.iv) {
                        self.buf.movsxd(piv, piv);
                    }
                    // Precompute `r11d = limit - 3` once before the 4x-unrolled call-free loop!
                    self.load_operand(ctx, &gl.limit, Reg::R11);
                    self.buf.sub_r_imm32_sized(false, Reg::R11, 3);

                    let prev_iv = ctx.in_bounds_iv.replace(gl.iv);
                    let prev_arrays =
                        std::mem::replace(&mut ctx.in_bounds_arrays, gl.hoisted_arrays);

                    let iv_r = self.gpr_operand(ctx, &Operand::Var(gl.iv), Reg::Rax);
                    self.buf.cmp_rr_sized(false, iv_r, Reg::R11);
                    self.buf.jcc(Cond::Ge, fast1_lbl);

                    // Fast 4x-unrolled bounds-check-free loop (strict left-to-right IEEE-754 order!).
                    self.buf.bind(fast4_lbl);
                    for _ in 0..4 {
                        self.emit_stmt_slice(f, ctx, &gl.fast_stmts);
                        self.emit_recur_assigns(ctx, vars, &gl.recur_args);
                    }
                    let iv_r = self.gpr_operand(ctx, &Operand::Var(gl.iv), Reg::Rax);
                    self.buf.cmp_rr_sized(false, iv_r, Reg::R11);
                    self.buf.jcc(Cond::L, fast4_lbl);

                    // Scalar cleanup for 0..3 remaining elements.
                    self.buf.bind(fast1_lbl);
                    let iv_r = self.gpr_operand(ctx, &Operand::Var(gl.iv), Reg::Rax);
                    if let Some(k) = imm32_const(&gl.limit) {
                        self.buf.cmp_r_imm32(false, iv_r, k);
                    } else {
                        let lim_r = self.gpr_operand(ctx, &gl.limit, Reg::Rcx);
                        self.buf.cmp_rr_sized(false, iv_r, lim_r);
                    }
                    self.buf.jcc(Cond::Ge, exit_lbl);
                    let fast1_body = self.buf.new_label();
                    self.buf.bind(fast1_body);
                    self.emit_stmt_slice(f, ctx, &gl.fast_stmts);
                    self.emit_recur_assigns(ctx, vars, &gl.recur_args);
                    let iv_r = self.gpr_operand(ctx, &Operand::Var(gl.iv), Reg::Rax);
                    if let Some(k) = imm32_const(&gl.limit) {
                        self.buf.cmp_r_imm32(false, iv_r, k);
                    } else {
                        let lim_r = self.gpr_operand(ctx, &gl.limit, Reg::Rcx);
                        self.buf.cmp_rr_sized(false, iv_r, lim_r);
                    }
                    self.buf.jcc(Cond::L, fast1_body);
                    self.buf.jmp(exit_lbl);

                    ctx.in_bounds_iv = prev_iv;
                    ctx.in_bounds_arrays = prev_arrays;

                    // General fallback loop when `iv < 0` or `limit > arr.len`.
                    self.buf.bind(slow_lbl);
                    if gl.has_nested_guards {
                        ctx.loops.push((slow_lbl, vars.clone()));
                        self.emit_seq(f, ctx, *body, *dst);
                        ctx.loops.pop();
                        self.buf.jmp(done_lbl);
                    } else {
                        self.emit_stmt_slice(f, ctx, &gl.fast_stmts);
                        self.emit_recur_assigns(ctx, vars, &gl.recur_args);
                        let slow_cond =
                            self.emit_cmp_flags(ctx, gl.cmp_op, gl.cmp_ty, &gl.cmp_args);
                        let slow_cont = if gl.continue_on_true {
                            slow_cond
                        } else {
                            slow_cond.invert()
                        };
                        self.buf.jcc(slow_cont, slow_lbl);
                    }

                    self.buf.bind(exit_lbl);
                    self.emit_seq(f, ctx, gl.exit_seq, gl.if_dst);
                    self.emit_term(f, ctx, *body, *dst);
                    self.buf.bind(done_lbl);
                } else if !super::seq_has_control_edges(f, *body)
                    && let Some(cl) = super::match_canonical_loop(f, *body, &ctx.use_counts)
                {
                    if cl.cmp_ty == PrimTy::F64 {
                        let hdr_lbl = self.buf.new_label();
                        self.buf.bind(hdr_lbl);
                        ctx.loops.push((hdr_lbl, vars.clone()));
                        self.emit_seq(f, ctx, *body, *dst);
                        ctx.loops.pop();
                        return;
                    }
                    let exit_lbl = self.buf.new_label();
                    let entry_cond = self.emit_cmp_flags(ctx, cl.cmp_op, cl.cmp_ty, &cl.cmp_args);
                    let continue_cond = if cl.continue_on_true {
                        entry_cond
                    } else {
                        entry_cond.invert()
                    };
                    self.buf.jcc(continue_cond.invert(), exit_lbl);

                    if let Some(ul) = super::match_unrollable_counted_loop(f, vars, &cl) {
                        let unroll4_lbl = self.buf.new_label();
                        let tail_lbl = self.buf.new_label();
                        match ul.dir {
                            super::UnrollDir::UpLt(limit) => {
                                let iv_r = self.gpr_operand(ctx, &Operand::Var(ul.iv), Reg::Rax);
                                self.buf.cmp_r_imm32(false, iv_r, 0);
                                self.buf.jcc(Cond::L, tail_lbl);
                                self.load_operand(ctx, &limit, Reg::R11);
                                self.buf.sub_r_imm32_sized(false, Reg::R11, 3);
                                let iv_r = self.gpr_operand(ctx, &Operand::Var(ul.iv), Reg::Rax);
                                self.buf.cmp_rr_sized(false, iv_r, Reg::R11);
                                self.buf.jcc(Cond::Ge, tail_lbl);

                                self.buf.bind(unroll4_lbl);
                                for _ in 0..4 {
                                    self.emit_seq_stmts(f, ctx, cl.recur_seq);
                                    self.emit_recur_assigns(ctx, vars, &cl.recur_args);
                                }
                                let iv_r = self.gpr_operand(ctx, &Operand::Var(ul.iv), Reg::Rax);
                                self.buf.cmp_rr_sized(false, iv_r, Reg::R11);
                                self.buf.jcc(Cond::L, unroll4_lbl);
                            }
                            super::UnrollDir::DownGt(limit_gt) => {
                                let thresh = limit_gt + 3;
                                let iv_r = self.gpr_operand(ctx, &Operand::Var(ul.iv), Reg::Rax);
                                self.buf.cmp_r_imm32(false, iv_r, thresh);
                                self.buf.jcc(Cond::Le, tail_lbl);

                                self.buf.bind(unroll4_lbl);
                                for _ in 0..4 {
                                    self.emit_seq_stmts(f, ctx, cl.recur_seq);
                                    self.emit_recur_assigns(ctx, vars, &cl.recur_args);
                                }
                                let iv_r = self.gpr_operand(ctx, &Operand::Var(ul.iv), Reg::Rax);
                                self.buf.cmp_r_imm32(false, iv_r, thresh);
                                self.buf.jcc(Cond::G, unroll4_lbl);
                            }
                        }

                        self.buf.bind(tail_lbl);
                        let tail_cond =
                            self.emit_cmp_flags(ctx, cl.cmp_op, cl.cmp_ty, &cl.cmp_args);
                        let tail_cont = if cl.continue_on_true {
                            tail_cond
                        } else {
                            tail_cond.invert()
                        };
                        self.buf.jcc(tail_cont.invert(), exit_lbl);
                        let tail_body = self.buf.new_label();
                        self.buf.bind(tail_body);
                        self.emit_seq_stmts(f, ctx, cl.recur_seq);
                        self.emit_recur_assigns(ctx, vars, &cl.recur_args);
                        let bot_cond = self.emit_cmp_flags(ctx, cl.cmp_op, cl.cmp_ty, &cl.cmp_args);
                        let bot_cont = if cl.continue_on_true {
                            bot_cond
                        } else {
                            bot_cond.invert()
                        };
                        self.buf.jcc(bot_cont, tail_body);
                    } else {
                        let body_lbl = self.buf.new_label();
                        self.buf.bind(body_lbl);
                        self.emit_seq_stmts(f, ctx, cl.recur_seq);
                        self.emit_recur_assigns(ctx, vars, &cl.recur_args);
                        let bot_cond = self.emit_cmp_flags(ctx, cl.cmp_op, cl.cmp_ty, &cl.cmp_args);
                        let bot_cont = if cl.continue_on_true {
                            bot_cond
                        } else {
                            bot_cond.invert()
                        };
                        self.buf.jcc(bot_cont, body_lbl);
                    }

                    self.buf.bind(exit_lbl);
                    self.emit_seq(f, ctx, cl.exit_seq, cl.if_dst);
                    self.emit_term(f, ctx, *body, *dst);
                } else if !super::seq_has_control_edges(f, *body)
                    && let Some(bl) =
                        super::match_branching_array_loop(f, vars, *body, &ctx.use_counts)
                {
                    let exit_lbl = self.buf.new_label();
                    let slow_lbl = self.buf.new_label();
                    let fast_hdr = self.buf.new_label();
                    let done_lbl = self.buf.new_label();

                    let entry_cond = self.emit_cmp_flags(ctx, bl.cmp_op, bl.cmp_ty, &bl.cmp_args);
                    let continue_cond = if bl.continue_on_true {
                        entry_cond
                    } else {
                        entry_cond.invert()
                    };
                    self.buf.jcc(continue_cond.invert(), exit_lbl);

                    let iv_r = self.gpr_operand(ctx, &Operand::Var(bl.iv), Reg::Rax);
                    self.buf.cmp_r_imm32(false, iv_r, 0);
                    self.buf.jcc(Cond::L, slow_lbl);
                    self.load_operand(ctx, &bl.limit, Reg::Rcx);
                    self.buf.movsxd(Reg::Rcx, Reg::Rcx);
                    for &arr in &bl.hoisted_arrays {
                        let arr_r = self.gpr_operand(ctx, &Operand::Var(arr), Reg::Rax);
                        self.buf.mov_rm_disp32(Reg::Rdx, arr_r, 0);
                        self.buf.cmp_rr(Reg::Rcx, Reg::Rdx);
                        self.buf.jcc(Cond::G, slow_lbl);
                    }

                    if let Some(&piv) = ctx.gprs.get(&bl.iv) {
                        self.buf.movsxd(piv, piv);
                    }
                    let prev_iv = ctx.in_bounds_iv.replace(bl.iv);
                    let prev_arrays =
                        std::mem::replace(&mut ctx.in_bounds_arrays, bl.hoisted_arrays);

                    self.buf.bind(fast_hdr);
                    let loop_check = self.buf.new_label();
                    ctx.loops.push((loop_check, vars.clone()));
                    self.emit_seq(f, ctx, bl.cont_seq, bl.if_dst);
                    ctx.loops.pop();
                    self.buf.jmp(done_lbl);
                    self.buf.bind(loop_check);
                    let bot_cond = self.emit_cmp_flags(ctx, bl.cmp_op, bl.cmp_ty, &bl.cmp_args);
                    let bot_cont = if bl.continue_on_true {
                        bot_cond
                    } else {
                        bot_cond.invert()
                    };
                    self.buf.jcc(bot_cont, fast_hdr);
                    self.buf.jmp(exit_lbl);

                    ctx.in_bounds_iv = prev_iv;
                    ctx.in_bounds_arrays = prev_arrays;

                    self.buf.bind(slow_lbl);
                    ctx.loops.push((slow_lbl, vars.clone()));
                    self.emit_seq(f, ctx, *body, *dst);
                    ctx.loops.pop();
                    self.buf.jmp(done_lbl);

                    self.buf.bind(exit_lbl);
                    self.emit_seq(f, ctx, bl.exit_seq, bl.if_dst);
                    self.emit_term(f, ctx, *body, *dst);
                    self.buf.bind(done_lbl);
                } else if !super::seq_has_control_edges(f, *body)
                    && let Some(bt) = super::match_branching_tail_loop(f, *body, &ctx.use_counts)
                {
                    let exit_lbl = self.buf.new_label();
                    let body_hdr = self.buf.new_label();
                    let loop_check = self.buf.new_label();
                    let entry_cond = self.emit_cmp_flags(ctx, bt.cmp_op, bt.cmp_ty, &bt.cmp_args);
                    let continue_cond = if bt.continue_on_true {
                        entry_cond
                    } else {
                        entry_cond.invert()
                    };
                    self.buf.jcc(continue_cond.invert(), exit_lbl);

                    self.buf.bind(body_hdr);
                    ctx.loops.push((loop_check, vars.clone()));
                    self.emit_seq_stmts(f, ctx, bt.cont_seq);
                    ctx.loops.pop();

                    self.buf.bind(loop_check);
                    let bot_cond = self.emit_cmp_flags(ctx, bt.cmp_op, bt.cmp_ty, &bt.cmp_args);
                    let bot_cont = if bt.continue_on_true {
                        bot_cond
                    } else {
                        bot_cond.invert()
                    };
                    self.buf.jcc(bot_cont, body_hdr);

                    self.buf.bind(exit_lbl);
                    self.emit_seq(f, ctx, bt.exit_seq, bt.if_dst);
                    self.emit_term(f, ctx, *body, *dst);
                } else {
                    let hdr_lbl = self.buf.new_label();
                    self.buf.bind(hdr_lbl);
                    ctx.loops.push((hdr_lbl, vars.clone()));
                    self.emit_seq(f, ctx, *body, *dst);
                    ctx.loops.pop();
                }
            }
            Stmt::Block { dst, label, body } => {
                let exit_lbl = self.buf.new_label();
                ctx.blocks.insert(*label, (exit_lbl, *dst));
                self.emit_seq(f, ctx, *body, *dst);
                self.buf.bind(exit_lbl);
                ctx.blocks.remove(label);
            }
            Stmt::Dup(v) => {
                if f.vars[*v].repr == Repr::Ref {
                    let r = self.gpr_operand(ctx, &Operand::Var(*v), Reg::Rax);
                    self.emit_inline_dup(r);
                }
            }
            Stmt::Drop(v) => {
                if f.vars[*v].repr == Repr::Ref {
                    let r = self.gpr_operand(ctx, &Operand::Var(*v), Reg::Rax);
                    self.emit_inline_drop(r);
                }
            }
            Stmt::Protect { .. } => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Internal,
                    format!(
                        "unexpected Flow IR `Protect` in Heap IR function `{}`",
                        f.name
                    ),
                ));
            }
        }
    }

    pub(super) fn emit_value(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        dst: Option<VarId>,
        value: &Value,
        reuse_var: Option<VarId>,
    ) {
        match value {
            Value::Const(c) => {
                if let Some(d) = dst {
                    self.load_operand(ctx, &Operand::Const(c.clone()), Reg::Rax);
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Value::Prim { op, ty, args } => self.emit_prim(ctx, dst, *op, *ty, args),
            Value::Call { callee, args, .. } => match callee {
                Callee::Direct(target_id) => {
                    let extra = args.len().saturating_sub(8);
                    let stack_bytes = (((extra * 8) + 15) & !15) as u32;
                    if stack_bytes > 0 {
                        self.buf.sub_rsp_imm32(stack_bytes);
                        for (k, arg) in args[8..].iter().enumerate() {
                            self.load_operand(ctx, arg, Reg::Rax);
                            self.buf.mov_mr_disp32(Reg::Rsp, (k * 8) as i32, Reg::Rax);
                        }
                    }
                    for (i, arg) in args.iter().take(8).enumerate() {
                        self.load_operand(ctx, arg, Reg::from_arg_idx(i));
                    }
                    let lbl = self.fn_labels[target_id];
                    self.buf.call(lbl);
                    if stack_bytes > 0 {
                        self.buf.add_rsp_imm32(stack_bytes);
                    }
                    if let Some(d) = dst {
                        self.store_var(ctx, d, Reg::Rax);
                    }
                }
                Callee::Indirect(cls_var) => {
                    let extra = args.len().saturating_sub(7);
                    let stack_bytes = (((extra * 8) + 15) & !15) as u32;
                    if stack_bytes > 0 {
                        self.buf.sub_rsp_imm32(stack_bytes);
                        for (k, arg) in args[7..].iter().enumerate() {
                            self.load_operand(ctx, arg, Reg::Rax);
                            self.buf.mov_mr_disp32(Reg::Rsp, (k * 8) as i32, Reg::Rax);
                        }
                    }
                    self.load_var(ctx, *cls_var, Reg::from_arg_idx(0));
                    for (i, arg) in args.iter().take(7).enumerate() {
                        self.load_operand(ctx, arg, Reg::from_arg_idx(i + 1));
                    }
                    // Closure object layout: [fn_ptr, capture_0, capture_1, ...]
                    self.buf.mov_rm_disp32(Reg::Rax, Reg::Rdi, 0);
                    self.buf.call_r(Reg::Rax);
                    if stack_bytes > 0 {
                        self.buf.add_rsp_imm32(stack_bytes);
                    }
                    if let Some(d) = dst {
                        self.store_var(ctx, d, Reg::Rax);
                    }
                }
                Callee::Op {
                    handler,
                    effect,
                    op,
                } => {
                    self.emit_m7_callee_op(f, ctx, dst, *handler, *effect, *op, args);
                }
            },
            Value::Runtime { op, args } => match op {
                RuntimeOp::DebugPrint => {
                    if let Some(arg) = args.first() {
                        let nl = self.intern_string("\n");
                        self.load_operand(ctx, arg, Reg::Rdi);
                        self.buf.call(self.write_stderr_helper);
                        self.buf.lea_rip_label(Reg::Rdi, nl);
                        self.buf.call(self.write_stderr_helper);
                    }
                }
                RuntimeOp::ShowString => {
                    if let (Some(d), Some(arg)) = (dst, args.first()) {
                        self.load_operand(ctx, arg, Reg::Rdi);
                        self.buf.call(self.show_string_helper);
                        self.store_var(ctx, d, Reg::Rax);
                    }
                }
                RuntimeOp::Concat => {
                    if let Some(d) = dst {
                        if args.len() == 2 {
                            self.load_operand(ctx, &args[0], Reg::Rdi);
                            self.load_operand(ctx, &args[1], Reg::Rsi);
                            self.buf.call(self.concat2_helper);
                            self.store_var(ctx, d, Reg::Rax);
                        } else if args.len() > 2 {
                            let stack_bytes = (((args.len() * 8) + 15) & !15) as u32;
                            self.buf.sub_rsp_imm32(stack_bytes);
                            for (k, arg) in args.iter().enumerate() {
                                self.load_operand(ctx, arg, Reg::Rax);
                                self.buf.mov_mr_disp32(Reg::Rsp, (k * 8) as i32, Reg::Rax);
                            }
                            self.buf.mov_rr(Reg::Rdi, Reg::Rsp);
                            self.buf.mov_imm32(Reg::Rsi, args.len() as u32);
                            self.buf.call(self.concat_n_helper);
                            self.buf.add_rsp_imm32(stack_bytes);
                            self.store_var(ctx, d, Reg::Rax);
                        } else if let Some(first) = args.first() {
                            self.load_operand(ctx, first, Reg::Rax);
                            self.emit_inline_dup(Reg::Rax);
                            self.store_var(ctx, d, Reg::Rax);
                        }
                    }
                }
                RuntimeOp::Defect
                | RuntimeOp::DefectAt
                | RuntimeOp::Retire
                | RuntimeOp::DefectTake
                | RuntimeOp::DefectResume
                | RuntimeOp::Hold
                | RuntimeOp::Unhold
                | RuntimeOp::Yield
                | RuntimeOp::YieldPerform => {
                    self.emit_m7_runtime_op(f, ctx, dst, *op, args);
                }
            },
            Value::Builtin { op, args } => self.emit_builtin(f, ctx, dst, *op, args),
            Value::Make { ctor, args } => {
                if let Some(d) = dst {
                    let is_error = self.m.core.enums[ctor.enum_id].error;
                    if f.vars[d].repr != Repr::Ref {
                        // Unit-only enum: immediate integer tag.
                        self.buf.mov_imm64(Reg::Rax, ctor.variant as u64);
                        self.store_var(ctx, d, Reg::Rax);
                    } else if args.is_empty() {
                        // Nullary boxed constructor: static immortal rodata object (`rc = 0`).
                        let lbl = if is_error {
                            self.emit_m7_static_error_ctor(*ctor)
                        } else {
                            self.intern_static_ctor(ctor.variant as u32)
                        };
                        self.buf.lea_rip_label(Reg::Rax, lbl);
                        self.store_var(ctx, d, Reg::Rax);
                    } else {
                        // Heap enum/record object: [u64 tag, field_0, field_1, ...]
                        if let Some(old_v) = reuse_var {
                            // Perceus static constructor reuse: drop every old `Repr::Ref` field
                            // in slot order BEFORE overwriting the slots, keeping `old_v` in a
                            // 16-byte aligned stack temp so `d` never clobbers coalesced operands.
                            self.buf.sub_rsp_imm32(16);
                            self.load_var(ctx, old_v, Reg::Rax);
                            self.buf.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax);
                            for (i, arg) in args.iter().enumerate() {
                                if super::operand_repr(f, arg) == Repr::Ref {
                                    self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0);
                                    self.buf.mov_rm_disp32(
                                        Reg::Rax,
                                        Reg::Rcx,
                                        ((i + 1) * 8) as i32,
                                    );
                                    self.emit_inline_drop(Reg::Rax);
                                }
                            }
                            self.buf.mov_rm_disp32(Reg::R11, Reg::Rsp, 0);
                            self.buf.add_rsp_imm32(16);
                            self.buf.mov_imm64(Reg::Rax, ctor.variant as u64);
                            self.buf.mov_mr_disp32(Reg::R11, 0, Reg::Rax);
                            for (i, arg) in args.iter().enumerate() {
                                self.load_operand(ctx, arg, Reg::Rax);
                                self.buf
                                    .mov_mr_disp32(Reg::R11, ((i + 1) * 8) as i32, Reg::Rax);
                            }
                            self.store_var(ctx, d, Reg::R11);
                        } else {
                            let bytes = ((1 + args.len()) * 8) as u32;
                            if let Some(mask) = super::compute_ref_mask_bits(f, 1, args) {
                                self.emit_inline_alloc_rc(bytes, mask);
                            } else {
                                let ext_lbl = self
                                    .intern_ext_desc_blob(super::build_ext_mask_blob(f, 1, args));
                                self.buf.mov_imm32(Reg::Rdi, bytes);
                                self.buf.lea_rip_label(Reg::Rsi, ext_lbl);
                                self.buf.mov_imm64(Reg::Rcx, super::DESC_EXT);
                                self.buf.or_rr(true, Reg::Rsi, Reg::Rcx);
                                self.buf.call(self.alloc_rc_helper);
                            }
                            if is_error {
                                self.emit_m7_tag_error_obj(ctor.enum_id, Reg::Rax);
                            }
                            self.buf.mov_rr(Reg::R11, Reg::Rax);
                            self.buf.mov_imm64(Reg::Rcx, ctor.variant as u64);
                            self.buf.mov_mr_disp32(Reg::R11, 0, Reg::Rcx);
                            for (i, arg) in args.iter().enumerate() {
                                self.load_operand(ctx, arg, Reg::Rax);
                                self.buf
                                    .mov_mr_disp32(Reg::R11, ((i + 1) * 8) as i32, Reg::Rax);
                            }
                            self.store_var(ctx, d, Reg::R11);
                        }
                    }
                }
            }
            Value::Field { base, index, .. } => {
                if let Some(d) = dst {
                    let base_r = self.gpr_operand(ctx, &Operand::Var(*base), Reg::Rcx);
                    if let Some(&dx) = ctx.fprs.get(&d) {
                        self.buf
                            .movsd_rm_disp32(dx, base_r, ((*index + 1) * 8) as i32);
                    } else {
                        let d_reg = Self::gpr_dst(ctx, Some(d), Reg::Rax);
                        self.buf
                            .mov_rm_disp32(d_reg, base_r, ((*index + 1) * 8) as i32);
                        self.finish_gpr_dst(ctx, Some(d), d_reg);
                    }
                }
            }
            Value::Tag(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, Reg::Rax);
                    if f.vars[*v].repr == Repr::Ref {
                        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rax, 0);
                    }
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Value::Coerce(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, Reg::Rax);
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Value::Tuple(elems) => {
                if let Some(d) = dst {
                    if elems.is_empty() {
                        self.buf.mov_imm32(Reg::Rax, 0);
                        self.store_var(ctx, d, Reg::Rax);
                    } else {
                        let bytes = (elems.len() * 8) as u32;
                        if let Some(mask) = super::compute_ref_mask_bits(f, 0, elems) {
                            self.emit_inline_alloc_rc(bytes, mask);
                        } else {
                            let ext_lbl =
                                self.intern_ext_desc_blob(super::build_ext_mask_blob(f, 0, elems));
                            self.buf.mov_imm32(Reg::Rdi, bytes);
                            self.buf.lea_rip_label(Reg::Rsi, ext_lbl);
                            self.buf.mov_imm64(Reg::Rcx, super::DESC_EXT);
                            self.buf.or_rr(true, Reg::Rsi, Reg::Rcx);
                            self.buf.call(self.alloc_rc_helper);
                        }
                        self.buf.mov_rr(Reg::R11, Reg::Rax);
                        for (i, elem) in elems.iter().enumerate() {
                            self.load_operand(ctx, elem, Reg::Rax);
                            self.buf.mov_mr_disp32(Reg::R11, (i * 8) as i32, Reg::Rax);
                        }
                        self.store_var(ctx, d, Reg::R11);
                    }
                }
            }
            Value::TupleGet { base, index } => {
                if let Some(d) = dst {
                    self.load_var(ctx, *base, Reg::Rcx);
                    self.buf
                        .mov_rm_disp32(Reg::Rax, Reg::Rcx, (*index * 8) as i32);
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Value::List { elems, tail } => {
                if let Some(d) = dst {
                    if let Some(fb) = &ctx.fused_builder
                        && fb.cons_dst == d
                        && elems.len() == 1
                    {
                        // Fused `Array.from_list` stream store: `arr[limit - iv] = elem`!
                        let lim_r = self.gpr_operand(ctx, &fb.limit, Reg::Rcx);
                        if lim_r != Reg::Rcx {
                            self.buf.mov_rr(Reg::Rcx, lim_r);
                        }
                        let iv_r = self.gpr_operand(ctx, &Operand::Var(fb.iv), Reg::Rdx);
                        self.buf.sub_rr_sized(false, Reg::Rcx, iv_r);
                        let arr_r = self.gpr_operand(ctx, &Operand::Var(fb.acc), Reg::R11);
                        self.load_operand(ctx, &elems[0], Reg::Rax);
                        self.buf.mov_mr_indexed8(arr_r, Reg::Rcx, Reg::Rax);
                        self.store_var(ctx, d, arr_r);
                        return;
                    }
                    // Cons cell layout: [head: u64, tail_ptr: u64]; empty list = 0 (NULL).
                    if let Some(t) = tail {
                        self.load_operand(ctx, t, Reg::Rax);
                    } else {
                        self.buf.mov_imm32(Reg::Rax, 0);
                    }
                    if elems.is_empty() {
                        self.store_var(ctx, d, Reg::Rax);
                    } else {
                        self.buf.sub_rsp_imm32(16);
                        self.buf.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax);
                        for elem in elems.iter().rev() {
                            let mask =
                                0b10u64 | u64::from(super::operand_repr(f, elem) == Repr::Ref);
                            self.emit_inline_alloc_rc(16, mask);
                            self.buf.mov_rr(Reg::R11, Reg::Rax);
                            self.load_operand(ctx, elem, Reg::Rax);
                            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0);
                            self.buf.mov_mr_disp32(Reg::R11, 0, Reg::Rax);
                            self.buf.mov_mr_disp32(Reg::R11, 8, Reg::Rcx);
                            self.buf.mov_mr_disp32(Reg::Rsp, 0, Reg::R11);
                        }
                        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0);
                        self.buf.add_rsp_imm32(16);
                        self.store_var(ctx, d, Reg::Rax);
                    }
                }
            }
            Value::ListIsEmpty(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, Reg::Rax);
                    self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                    self.buf.setcc_bool(Cond::E, Reg::Rax);
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Value::ListHead(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, Reg::Rcx);
                    self.buf.mov_rm_disp32(Reg::Rax, Reg::Rcx, 0);
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Value::ListTail(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, Reg::Rcx);
                    self.buf.mov_rm_disp32(Reg::Rax, Reg::Rcx, 8);
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Value::MakeClosure { function, captures } => {
                if let Some(d) = dst {
                    // Closure layout: [fn_ptr: u64, capture_0, capture_1, ...]
                    let bytes = ((1 + captures.len()) * 8) as u32;
                    self.buf.mov_imm32(Reg::Rdi, bytes);
                    if let Some(mask) = super::compute_capture_mask_bits(f, 1, captures) {
                        self.buf.mov_imm64(Reg::Rsi, mask);
                    } else {
                        let ext_lbl = self.intern_ext_desc_blob(
                            super::build_ext_capture_mask_blob(f, 1, captures),
                        );
                        self.buf.lea_rip_label(Reg::Rsi, ext_lbl);
                        self.buf.mov_imm64(Reg::Rcx, super::DESC_EXT);
                        self.buf.or_rr(true, Reg::Rsi, Reg::Rcx);
                    }
                    self.buf.call(self.alloc_rc_helper);
                    self.buf.mov_rr(Reg::R11, Reg::Rax);
                    let fn_lbl = self.fn_labels[function];
                    self.buf.lea_rip_label(Reg::Rcx, fn_lbl);
                    self.buf.mov_mr_disp32(Reg::R11, 0, Reg::Rcx);
                    for (i, &cap) in captures.iter().enumerate() {
                        self.load_var(ctx, cap, Reg::Rax);
                        self.buf
                            .mov_mr_disp32(Reg::R11, ((i + 1) * 8) as i32, Reg::Rax);
                    }
                    self.store_var(ctx, d, Reg::R11);
                }
            }
            Value::EnvGet { env, index } => {
                if let Some(d) = dst {
                    self.load_var(ctx, *env, Reg::Rcx);
                    self.buf
                        .mov_rm_disp32(Reg::Rax, Reg::Rcx, ((*index + 1) * 8) as i32);
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Value::EvExtend { base, bindings } if base.is_none() && bindings.is_empty() => {
                // Empty evidence table is NULL (0), passed to pure function values.
                if let Some(d) = dst {
                    self.buf.mov_imm32(Reg::Rax, 0);
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Value::EvLookup { .. }
            | Value::EvExtend { .. }
            | Value::Handler { .. }
            | Value::Fiber { .. }
            | Value::IsError { .. }
            | Value::AsError { .. } => {
                self.emit_m7_value(f, ctx, dst, value);
            }
            Value::FnRef(_) | Value::Closure(_) => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    format!(
                        "unconverted closure construct in `{}` is not supported on target `asm`",
                        f.name
                    ),
                ));
            }
        }
    }

    fn emit_prim(
        &mut self,
        ctx: &FnCtx,
        dst: Option<VarId>,
        op: PrimOp,
        ty: PrimTy,
        args: &[Operand],
    ) {
        if ty == PrimTy::F64 {
            self.emit_prim_f64(ctx, dst, op, args);
            return;
        }
        if ty == PrimTy::String {
            match op {
                PrimOp::Eq => {
                    self.load_operand(ctx, &args[0], Reg::Rdi);
                    self.load_operand(ctx, &args[1], Reg::Rsi);
                    self.buf.call(self.str_eq_helper);
                    if let Some(d) = dst {
                        self.store_var(ctx, d, Reg::Rax);
                    }
                }
                PrimOp::Ne => {
                    self.load_operand(ctx, &args[0], Reg::Rdi);
                    self.load_operand(ctx, &args[1], Reg::Rsi);
                    self.buf.call(self.str_eq_helper);
                    self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                    self.buf.setcc_bool(Cond::E, Reg::Rax);
                    if let Some(d) = dst {
                        self.store_var(ctx, d, Reg::Rax);
                    }
                }
                PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                    self.load_operand(ctx, &args[0], Reg::Rdi);
                    self.load_operand(ctx, &args[1], Reg::Rsi);
                    self.buf.call(self.str_cmp_helper);
                    self.buf.cmp_r_imm32(true, Reg::Rax, 0);
                    let cond = match op {
                        PrimOp::Lt => Cond::L,
                        PrimOp::Le => Cond::Le,
                        PrimOp::Gt => Cond::G,
                        PrimOp::Ge => Cond::Ge,
                        PrimOp::Add
                        | PrimOp::Sub
                        | PrimOp::Mul
                        | PrimOp::Div
                        | PrimOp::Rem
                        | PrimOp::Neg
                        | PrimOp::Not
                        | PrimOp::Eq
                        | PrimOp::Ne => unreachable!(),
                    };
                    self.buf.setcc_bool(cond, Reg::Rax);
                    if let Some(d) = dst {
                        self.store_var(ctx, d, Reg::Rax);
                    }
                }
                PrimOp::Add
                | PrimOp::Sub
                | PrimOp::Mul
                | PrimOp::Div
                | PrimOp::Rem
                | PrimOp::Neg
                | PrimOp::Not => {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Unsupported,
                        format!("string primitive `{op:?}` is not supported on target `asm`"),
                    ));
                }
            }
            return;
        }
        let is64 = matches!(ty, PrimTy::I64 | PrimTy::U64);
        let is_unsigned = matches!(ty, PrimTy::U8 | PrimTy::U32 | PrimTy::U64);
        let is_u8 = ty == PrimTy::U8;

        match op {
            PrimOp::Neg => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.neg_r(is64, Reg::Rax);
                if is_u8 {
                    self.buf.and_u8_mask(Reg::Rax);
                }
            }
            PrimOp::Not => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                self.buf.setcc_bool(Cond::E, Reg::Rax);
            }
            PrimOp::Add => {
                if !is_u8 && let Some(d_reg) = dst.and_then(|d| ctx.gprs.get(&d).copied()) {
                    let lhs_is_d = matches!(args[0], Operand::Var(v) if ctx.gprs.get(&v).copied() == Some(d_reg));
                    let rhs_is_d = matches!(args[1], Operand::Var(v) if ctx.gprs.get(&v).copied() == Some(d_reg));
                    if lhs_is_d {
                        if let Some(k) = imm32_const(&args[1]) {
                            self.buf.add_r_imm32_sized(is64, d_reg, k);
                        } else {
                            let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
                            self.buf.add_rr_sized(is64, d_reg, rhs);
                        }
                        return;
                    }
                    if rhs_is_d {
                        if let Some(k) = imm32_const(&args[0]) {
                            self.buf.add_r_imm32_sized(is64, d_reg, k);
                        } else {
                            let lhs = self.gpr_operand(ctx, &args[0], Reg::Rcx);
                            self.buf.add_rr_sized(is64, d_reg, lhs);
                        }
                        return;
                    }
                    self.load_operand(ctx, &args[0], d_reg);
                    if let Some(k) = imm32_const(&args[1]) {
                        self.buf.add_r_imm32_sized(is64, d_reg, k);
                    } else {
                        let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
                        self.buf.add_rr_sized(is64, d_reg, rhs);
                    }
                    return;
                }
                if !is_u8 && let Some(k) = imm32_const(&args[1]) {
                    self.load_operand(ctx, &args[0], Reg::Rax);
                    self.buf.add_r_imm32_sized(is64, Reg::Rax, k);
                } else {
                    self.load_operand(ctx, &args[0], Reg::Rax);
                    let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
                    self.buf.add_rr_sized(is64, Reg::Rax, rhs);
                    if is_u8 {
                        self.buf.and_u8_mask(Reg::Rax);
                    }
                }
            }
            PrimOp::Sub => {
                if !is_u8 && let Some(d_reg) = dst.and_then(|d| ctx.gprs.get(&d).copied()) {
                    let rhs_is_d = matches!(args[1], Operand::Var(v) if ctx.gprs.get(&v).copied() == Some(d_reg));
                    if !rhs_is_d {
                        let lhs_is_d = matches!(args[0], Operand::Var(v) if ctx.gprs.get(&v).copied() == Some(d_reg));
                        if !lhs_is_d {
                            self.load_operand(ctx, &args[0], d_reg);
                        }
                        if let Some(k) = imm32_const(&args[1]) {
                            self.buf.sub_r_imm32_sized(is64, d_reg, k);
                        } else {
                            let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
                            self.buf.sub_rr_sized(is64, d_reg, rhs);
                        }
                        return;
                    }
                }
                if !is_u8 && let Some(k) = imm32_const(&args[1]) {
                    self.load_operand(ctx, &args[0], Reg::Rax);
                    self.buf.sub_r_imm32_sized(is64, Reg::Rax, k);
                } else {
                    self.load_operand(ctx, &args[0], Reg::Rax);
                    let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
                    self.buf.sub_rr_sized(is64, Reg::Rax, rhs);
                    if is_u8 {
                        self.buf.and_u8_mask(Reg::Rax);
                    }
                }
            }
            PrimOp::Mul => {
                // Strength-reduce power-of-2 constant multiplies to 1-cycle `shl`.
                let pow2 = if !is_u8 {
                    let width = if is64 { 64u32 } else { 32u32 };
                    let extract = |op: &Operand| -> Option<u8> {
                        let c = match op {
                            Operand::Const(Const::Int(v)) if !is64 && *v > 1 => *v as u64,
                            Operand::Const(Const::Int64(v)) if is64 && *v > 1 => *v as u64,
                            Operand::Var(_) | Operand::Const(_) => return None,
                        };
                        if c.is_power_of_two() && c.trailing_zeros() < width {
                            Some(c.trailing_zeros() as u8)
                        } else {
                            None
                        }
                    };
                    if let Some(s) = extract(&args[1]) {
                        Some((&args[0], s))
                    } else {
                        extract(&args[0]).map(|s| (&args[1], s))
                    }
                } else {
                    None
                };
                if let Some((var_op, shift)) = pow2 {
                    let d_reg = Self::gpr_dst(ctx, dst, Reg::Rax);
                    let rv = self.gpr_operand(ctx, var_op, d_reg);
                    if rv != d_reg {
                        self.buf.mov_rr(d_reg, rv);
                    }
                    self.buf.shl_imm(is64, d_reg, shift);
                    self.finish_gpr_dst(ctx, dst, d_reg);
                    return;
                }
                if !is_u8 && let Some(d_reg) = dst.and_then(|d| ctx.gprs.get(&d).copied()) {
                    let lhs_is_d = matches!(args[0], Operand::Var(v) if ctx.gprs.get(&v).copied() == Some(d_reg));
                    let rhs_is_d = matches!(args[1], Operand::Var(v) if ctx.gprs.get(&v).copied() == Some(d_reg));
                    if lhs_is_d {
                        let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
                        self.buf.imul_rr_sized(is64, d_reg, rhs);
                        return;
                    }
                    if rhs_is_d {
                        let lhs = self.gpr_operand(ctx, &args[0], Reg::Rcx);
                        self.buf.imul_rr_sized(is64, d_reg, lhs);
                        return;
                    }
                    self.load_operand(ctx, &args[0], d_reg);
                    let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
                    self.buf.imul_rr_sized(is64, d_reg, rhs);
                    return;
                }
                self.load_operand(ctx, &args[0], Reg::Rax);
                let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
                self.buf.imul_rr_sized(is64, Reg::Rax, rhs);
                if is_u8 {
                    self.buf.and_u8_mask(Reg::Rax);
                }
            }
            PrimOp::Div | PrimOp::Rem => {
                if ty == PrimTy::I32
                    && let Operand::Const(Const::Int(d)) = args[1]
                    && d >= 2
                {
                    let (m_u32, shift) = super::magic_u32_for_signed_div32(d);
                    let lhs = self.gpr_operand(ctx, &args[0], Reg::Rax);
                    self.buf.movsxd(Reg::Rax, lhs);
                    self.buf.mov_imm32(Reg::Rcx, m_u32);
                    self.buf.imul_rr(Reg::Rax, Reg::Rcx);
                    self.buf.sar_imm(true, Reg::Rax, (32 + shift) as u8);
                    self.buf.mov_rr(Reg::Rdx, Reg::Rax);
                    self.buf.shr_imm(true, Reg::Rdx, 63);
                    self.buf.add_rr_sized(false, Reg::Rax, Reg::Rdx);
                    if op == PrimOp::Rem {
                        self.buf.mov_imm32(Reg::Rcx, d as u32);
                        self.buf.imul_rr_sized(false, Reg::Rcx, Reg::Rax);
                        self.load_operand(ctx, &args[0], Reg::Rax);
                        self.buf.sub_rr_sized(false, Reg::Rax, Reg::Rcx);
                    }
                    if let Some(dv) = dst {
                        self.store_var(ctx, dv, Reg::Rax);
                    }
                    return;
                }
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                // Guard division by zero -> defect (exit 101)
                self.buf.test_rr(is64, Reg::Rcx, Reg::Rcx);
                self.buf.jcc(Cond::E, self.defect_div0);

                if is_unsigned {
                    self.buf.mov_imm32(Reg::Rdx, 0);
                    self.buf.div_r(is64, Reg::Rcx);
                    if op == PrimOp::Rem {
                        self.buf.mov_rr(Reg::Rax, Reg::Rdx);
                    }
                } else {
                    // Guard INT_MIN / -1 so x86_64 idiv never traps with SIGFPE!
                    let do_div = self.buf.new_label();
                    let done = self.buf.new_label();
                    self.buf.cmp_r_imm32(is64, Reg::Rcx, -1);
                    self.buf.jcc(Cond::Ne, do_div);
                    let int_min: u64 = if is64 {
                        i64::MIN as u64
                    } else {
                        (i32::MIN as i64) as u64
                    };
                    self.buf.mov_imm64(Reg::Rdx, int_min);
                    self.buf.cmp_rr_sized(is64, Reg::Rax, Reg::Rdx);
                    self.buf.jcc(Cond::Ne, do_div);
                    // INT_MIN / -1 == INT_MIN (already in rax), INT_MIN % -1 == 0
                    if op == PrimOp::Rem {
                        self.buf.mov_imm32(Reg::Rax, 0);
                    }
                    self.buf.jmp(done);

                    self.buf.bind(do_div);
                    if is64 {
                        self.buf.cqo();
                    } else {
                        self.buf.cdq();
                    }
                    self.buf.idiv_r(is64, Reg::Rcx);
                    if op == PrimOp::Rem {
                        self.buf.mov_rr(Reg::Rax, Reg::Rdx);
                    }
                    self.buf.bind(done);
                }
            }
            PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.cmp_rr_sized(is64, Reg::Rax, Reg::Rcx);
                let cond = match (op, is_unsigned) {
                    (PrimOp::Eq, _) => Cond::E,
                    (PrimOp::Ne, _) => Cond::Ne,
                    (PrimOp::Lt, false) => Cond::L,
                    (PrimOp::Le, false) => Cond::Le,
                    (PrimOp::Gt, false) => Cond::G,
                    (PrimOp::Ge, false) => Cond::Ge,
                    (PrimOp::Lt, true) => Cond::B,
                    (PrimOp::Le, true) => Cond::Be,
                    (PrimOp::Gt, true) => Cond::A,
                    (PrimOp::Ge, true) => Cond::Ae,
                    (
                        PrimOp::Add
                        | PrimOp::Sub
                        | PrimOp::Mul
                        | PrimOp::Div
                        | PrimOp::Rem
                        | PrimOp::Neg
                        | PrimOp::Not,
                        _,
                    ) => unreachable!(),
                };
                self.buf.setcc_bool(cond, Reg::Rax);
            }
        }
        if let Some(d) = dst {
            self.store_var(ctx, d, Reg::Rax);
        }
    }

    fn emit_prim_f64(&mut self, ctx: &FnCtx, dst: Option<VarId>, op: PrimOp, args: &[Operand]) {
        match op {
            PrimOp::Neg => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.mov_imm64(Reg::Rcx, 0x8000_0000_0000_0000);
                self.buf.xor_rr(true, Reg::Rax, Reg::Rcx);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
                return;
            }
            PrimOp::Add | PrimOp::Mul => {
                let x0 = self.f64_operand(ctx, &args[0], 0);
                let x1 = self.f64_operand(ctx, &args[1], 1);
                let dst_x = dst.and_then(|d| ctx.fprs.get(&d).copied()).unwrap_or(0);
                let (acc_x, other_x) = if dst_x == x0 {
                    (dst_x, x1)
                } else if dst_x == x1 {
                    (dst_x, x0)
                } else {
                    self.buf.movapd_rr(dst_x, x0);
                    (dst_x, x1)
                };
                if op == PrimOp::Add {
                    self.buf.addsd(acc_x, other_x);
                } else {
                    self.buf.mulsd(acc_x, other_x);
                }
                self.finish_f64_dst(ctx, dst, acc_x);
                return;
            }
            PrimOp::Sub | PrimOp::Div => {
                let x0 = self.f64_operand(ctx, &args[0], 0);
                let x1 = self.f64_operand(ctx, &args[1], 1);
                let dst_x = dst.and_then(|d| ctx.fprs.get(&d).copied()).unwrap_or(0);
                let out_x = if dst_x == x0 {
                    dst_x
                } else if dst_x != x1 {
                    self.buf.movapd_rr(dst_x, x0);
                    dst_x
                } else {
                    if x0 != 0 {
                        self.buf.movapd_rr(0, x0);
                    }
                    0
                };
                if op == PrimOp::Sub {
                    self.buf.subsd(out_x, x1);
                } else {
                    self.buf.divsd(out_x, x1);
                }
                self.finish_f64_dst(ctx, dst, out_x);
                return;
            }
            PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                let x0 = self.f64_operand(ctx, &args[0], 0);
                let x1 = self.f64_operand(ctx, &args[1], 1);
                // NaN-exact IEEE-754 comparisons using SSE2 `ucomisd`:
                match op {
                    PrimOp::Eq => {
                        self.buf.ucomisd(x0, x1);
                        self.buf.setcc_bool(Cond::E, Reg::Rax);
                        self.buf.setcc_bool(Cond::Np, Reg::Rcx);
                        self.buf.and_rr(true, Reg::Rax, Reg::Rcx);
                    }
                    PrimOp::Ne => {
                        self.buf.ucomisd(x0, x1);
                        self.buf.setcc_bool(Cond::Ne, Reg::Rax);
                        self.buf.setcc_bool(Cond::P, Reg::Rcx);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                    }
                    PrimOp::Gt => {
                        self.buf.ucomisd(x0, x1);
                        self.buf.setcc_bool(Cond::A, Reg::Rax);
                    }
                    PrimOp::Ge => {
                        self.buf.ucomisd(x0, x1);
                        self.buf.setcc_bool(Cond::Ae, Reg::Rax);
                    }
                    PrimOp::Lt => {
                        // a < b  <=>  b > a (false if either is NaN!)
                        self.buf.ucomisd(x1, x0);
                        self.buf.setcc_bool(Cond::A, Reg::Rax);
                    }
                    PrimOp::Le => {
                        // a <= b <=>  b >= a (false if either is NaN!)
                        self.buf.ucomisd(x1, x0);
                        self.buf.setcc_bool(Cond::Ae, Reg::Rax);
                    }
                    PrimOp::Add
                    | PrimOp::Sub
                    | PrimOp::Mul
                    | PrimOp::Div
                    | PrimOp::Rem
                    | PrimOp::Neg
                    | PrimOp::Not => unreachable!(),
                }
            }
            PrimOp::Rem => {
                let x0 = self.f64_operand(ctx, &args[0], 0);
                if x0 != 0 {
                    self.buf.movapd_rr(0, x0);
                }
                let x1 = self.f64_operand(ctx, &args[1], 1);
                if x1 != 1 {
                    self.buf.movapd_rr(1, x1);
                }
                self.buf.call(self.fmod_helper);
                self.finish_f64_dst(ctx, dst, 0);
                return;
            }
            PrimOp::Not => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    format!(
                        "float primitive `{}` is not supported on target `asm` yet",
                        op.symbol()
                    ),
                ));
                return;
            }
        }
        if let Some(d) = dst {
            self.store_var(ctx, d, Reg::Rax);
        }
    }

    fn emit_builtin(
        &mut self,
        f: &Function,
        ctx: &FnCtx,
        dst: Option<VarId>,
        op: Builtin,
        args: &[Operand],
    ) {
        match op {
            Builtin::Int64FromInt
            | Builtin::Int64ToInt
            | Builtin::UIntFromIntBits
            | Builtin::UIntToIntBits => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.movsxd(Reg::Rax, Reg::Rax);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::UInt8ToInt | Builtin::UInt8FromIntBits => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.and_u8_mask(Reg::Rax);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::UIntToInt64 | Builtin::UInt64FromUInt => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.mov_rr32(Reg::Rax, Reg::Rax);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::UInt64FromInt64Bits | Builtin::UInt64ToInt64Bits => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::IntBitAnd | Builtin::UIntBitAnd | Builtin::UInt8BitAnd => {
                let d_reg = Self::gpr_dst(ctx, dst, Reg::Rax);
                if let Operand::Const(Const::Int(m)) = args[1]
                    && (0..=127).contains(&m)
                {
                    self.load_operand(ctx, &args[0], d_reg);
                    self.buf.and_r_imm8(false, d_reg, m as i8);
                } else if let Operand::Const(Const::Int(m)) = args[0]
                    && (0..=127).contains(&m)
                {
                    self.load_operand(ctx, &args[1], d_reg);
                    self.buf.and_r_imm8(false, d_reg, m as i8);
                } else {
                    let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
                    let work = if rhs == d_reg { Reg::Rax } else { d_reg };
                    self.load_operand(ctx, &args[0], work);
                    self.buf.and_rr(false, work, rhs);
                    self.finish_gpr_dst(ctx, dst, work);
                    return;
                }
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::IntBitOr | Builtin::UIntBitOr | Builtin::UInt8BitOr => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.or_rr(false, Reg::Rax, Reg::Rcx);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::IntBitXor | Builtin::UIntBitXor | Builtin::UInt8BitXor => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.xor_rr(false, Reg::Rax, Reg::Rcx);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::IntBitNot | Builtin::UIntBitNot => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.not_r(false, Reg::Rax);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::UInt8BitNot => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.not_r(false, Reg::Rax);
                self.buf.and_u8_mask(Reg::Rax);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::Int64BitAnd | Builtin::UInt64BitAnd => {
                let d_reg = Self::gpr_dst(ctx, dst, Reg::Rax);
                if let Operand::Const(Const::Int64(m)) = args[1]
                    && (0..=127).contains(&m)
                {
                    self.load_operand(ctx, &args[0], d_reg);
                    self.buf.and_r_imm8(true, d_reg, m as i8);
                } else if let Operand::Const(Const::Int64(m)) = args[0]
                    && (0..=127).contains(&m)
                {
                    self.load_operand(ctx, &args[1], d_reg);
                    self.buf.and_r_imm8(true, d_reg, m as i8);
                } else {
                    let rhs = self.gpr_operand(ctx, &args[1], Reg::Rcx);
                    let work = if rhs == d_reg { Reg::Rax } else { d_reg };
                    self.load_operand(ctx, &args[0], work);
                    self.buf.and_rr(true, work, rhs);
                    self.finish_gpr_dst(ctx, dst, work);
                    return;
                }
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::Int64BitOr | Builtin::UInt64BitOr => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::Int64BitXor | Builtin::UInt64BitXor => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.xor_rr(true, Reg::Rax, Reg::Rcx);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::Int64BitNot | Builtin::UInt64BitNot => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.not_r(true, Reg::Rax);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::IntShiftLeft
            | Builtin::IntShiftRight
            | Builtin::IntShiftRightUnsigned
            | Builtin::Int64ShiftLeft
            | Builtin::Int64ShiftRight
            | Builtin::Int64ShiftRightUnsigned
            | Builtin::UInt8ShiftLeft
            | Builtin::UInt8ShiftRight
            | Builtin::UIntShiftLeft
            | Builtin::UIntShiftRight
            | Builtin::UInt64ShiftLeft
            | Builtin::UInt64ShiftRight => {
                let (is64, width, is_u8, is_left, is_signed_right) = if op == Builtin::IntShiftLeft
                    || op == Builtin::UIntShiftLeft
                {
                    (false, 32i32, false, true, false)
                } else if op == Builtin::IntShiftRight {
                    (false, 32i32, false, false, true)
                } else if op == Builtin::IntShiftRightUnsigned || op == Builtin::UIntShiftRight {
                    (false, 32i32, false, false, false)
                } else if op == Builtin::UInt8ShiftLeft {
                    (false, 8i32, true, true, false)
                } else if op == Builtin::UInt8ShiftRight {
                    (false, 8i32, true, false, false)
                } else if op == Builtin::Int64ShiftLeft || op == Builtin::UInt64ShiftLeft {
                    (true, 64i32, false, true, false)
                } else if op == Builtin::Int64ShiftRight {
                    (true, 64i32, false, false, true)
                } else {
                    (true, 64i32, false, false, false)
                };
                self.load_operand(ctx, &args[0], Reg::Rax);
                if is_u8 {
                    self.buf.and_u8_mask(Reg::Rax);
                }
                self.load_operand(ctx, &args[1], Reg::Rcx);
                let raise_shift = self.buf.new_label();
                let clamped = self.buf.new_label();
                let done = self.buf.new_label();
                self.buf.cmp_r_imm32(false, Reg::Rcx, 0);
                self.buf.jcc(Cond::L, raise_shift);
                self.buf.cmp_r_imm32(false, Reg::Rcx, width);
                self.buf.jcc(Cond::Ge, clamped);
                if is_left {
                    self.buf.shl_cl(is64, Reg::Rax);
                    if is_u8 {
                        self.buf.and_u8_mask(Reg::Rax);
                    }
                } else if is_signed_right {
                    self.buf.sar_cl(is64, Reg::Rax);
                } else {
                    self.buf.shr_cl(is64, Reg::Rax);
                }
                self.buf.jmp(done);
                self.buf.bind(clamped);
                if is_signed_right {
                    self.buf.sar_imm(is64, Reg::Rax, (width - 1) as u8);
                } else {
                    self.buf.mov_imm32(Reg::Rax, 0);
                }
                self.buf.jmp(done);
                self.buf.bind(raise_shift);
                self.emit_neg_shift_defect(ctx, &args[1]);
                if self.effect_needs.needs_rt_state {
                    self.buf.mov_imm32(Reg::Rax, 0);
                }
                self.buf.bind(done);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::FloatFromInt => {
                let src = self.gpr_operand(ctx, &args[0], Reg::Rax);
                let dx = dst.and_then(|d| ctx.fprs.get(&d).copied()).unwrap_or(0);
                self.buf.cvtsi2sd(false, dx, src);
                self.finish_f64_dst(ctx, dst, dx);
            }
            Builtin::FloatFloor
            | Builtin::FloatCeil
            | Builtin::FloatRound
            | Builtin::FloatTruncate => {
                // Pure x86-64-v1 SSE2 (no SSE4.1 `roundsd`!) in 4..7 insns with zero `.rodata`
                // range loads: `cvttsd2si rax, x` returns `i64::MIN` on NaN / ±Inf / |x| >= 2^63,
                // which (even after ±1 adjustment) always fails `movsxd rcx, eax; cmp rax, rcx`!
                let x_in = self.f64_operand(ctx, &args[0], 0);
                self.buf.cvttsd2si(true, Reg::Rax, x_in);
                if op == Builtin::FloatFloor {
                    // Branchless SSE2 floor (zero branch mispredictions on random +/- floats!):
                    // `Cond::A` (`CF=0 && ZF=0`) is 1 iff `xmm1 > x_in` (ordered) and 0 on NaN!
                    self.buf.cvtsi2sd(true, 1, Reg::Rax);
                    self.buf.ucomisd(1, x_in);
                    self.buf.setcc_bool(Cond::A, Reg::Rcx);
                    self.buf.sub_rr(Reg::Rax, Reg::Rcx);
                } else if op == Builtin::FloatCeil {
                    // Branchless SSE2 ceil: `Cond::A` is 1 iff `x_in > xmm1` (ordered) and 0 on NaN!
                    self.buf.cvtsi2sd(true, 1, Reg::Rax);
                    self.buf.ucomisd(x_in, 1);
                    self.buf.setcc_bool(Cond::A, Reg::Rcx);
                    self.buf.add_rr(Reg::Rax, Reg::Rcx);
                } else if op == Builtin::FloatRound {
                    if x_in != 0 {
                        self.buf.movapd_rr(0, x_in);
                    }
                    self.buf.cvtsi2sd(true, 1, Reg::Rax);
                    self.buf.subsd(0, 1);
                    let check_neg = self.buf.new_label();
                    let done = self.buf.new_label();
                    let half_lbl = self.intern_f64(0.5_f64.to_bits());
                    self.buf.movsd_rip_label(2, half_lbl);
                    self.buf.ucomisd(0, 2);
                    self.buf.jcc(Cond::B, check_neg);
                    self.buf.add_r_imm32_sized(true, Reg::Rax, 1);
                    self.buf.jmp(done);
                    self.buf.bind(check_neg);
                    let nhalf_lbl = self.intern_f64((-0.5_f64).to_bits());
                    self.buf.movsd_rip_label(2, nhalf_lbl);
                    self.buf.ucomisd(2, 0);
                    self.buf.jcc(Cond::B, done);
                    self.buf.sub_r_imm32_sized(true, Reg::Rax, 1);
                    self.buf.bind(done);
                }
                // `movsxd rcx, eax; cmp rax, rcx; jne defect` holds iff `rax in [i32::MIN, i32::MAX]`!
                self.buf.movsxd(Reg::Rcx, Reg::Rax);
                self.buf.cmp_rr(Reg::Rax, Reg::Rcx);
                let raise_float = self.buf.new_label();
                let done_float = self.buf.new_label();
                self.buf.jcc(Cond::Ne, raise_float);
                self.buf.jmp(done_float);
                self.buf.bind(raise_float);
                self.emit_float_range_defect(ctx, &args[0]);
                if self.effect_needs.needs_rt_state {
                    self.buf.mov_imm32(Reg::Rax, 0);
                }
                self.buf.bind(done_float);

                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringByteSize => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.mov_rm_disp32(Reg::Rax, Reg::Rax, 0);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringLength => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.string_length_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringChars => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.string_chars_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringSplit => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.buf.call(self.string_split_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringContains => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.buf.call(self.string_contains_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringStartsWith => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.buf.call(self.string_starts_with_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringEndsWith => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.buf.call(self.string_ends_with_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringTrim => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.string_trim_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringCodePoints => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.string_code_points_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringFromCodePoint => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.string_from_code_point_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringAsciiLower => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.mov_imm32(Reg::Rsi, u32::from(b'A'));
                self.buf.mov_imm32(Reg::Rdx, u32::from(b'Z'));
                self.buf.call(self.ascii_case_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringAsciiUpper => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.mov_imm32(Reg::Rsi, u32::from(b'a'));
                self.buf.mov_imm32(Reg::Rdx, u32::from(b'z'));
                self.buf.call(self.ascii_case_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringAppend => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.buf.call(self.concat2_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::StringJoin => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.buf.call(self.string_join_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArrayFromList => {
                let is_ref =
                    dst.is_some_and(|d| super::array_elem_is_ref(&self.m.core, f.vars[d].ty));
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.mov_imm32(Reg::Rsi, u32::from(is_ref));
                self.buf.call(self.array_from_list_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArrayToList => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.array_to_list_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArraySize => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.mov_rm_disp32(Reg::Rax, Reg::Rax, 0);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArrayGet => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.buf.call(self.array_get_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArrayGetOr => {
                // Inside a hoisted-bounds fast loop, `0 <= idx < arr.len` is already proven!
                if let (Operand::Var(arr_v), Operand::Var(idx_v)) = (&args[0], &args[1])
                    && ctx.in_bounds_iv == Some(*idx_v)
                    && ctx.in_bounds_arrays.contains(arr_v)
                {
                    let arr = self.gpr_operand(ctx, &args[0], Reg::Rax);
                    let idx = if let Some(&piv) = ctx.gprs.get(idx_v) {
                        // Pinned `iv` is already 64-bit zero-extended before `fast4_lbl`!
                        piv
                    } else {
                        self.load_operand(ctx, &args[1], Reg::Rcx);
                        self.buf.movsxd(Reg::Rcx, Reg::Rcx);
                        Reg::Rcx
                    };
                    if let Some(d) = dst
                        && let Some(&dx) = ctx.fprs.get(&d)
                    {
                        self.buf.movsd_rm_indexed8_disp8(dx, arr, idx, 8);
                    } else {
                        let out = Self::gpr_dst(ctx, dst, Reg::Rax);
                        self.buf.mov_rm_indexed8_disp8(out, arr, idx, 8);
                        self.finish_gpr_dst(ctx, dst, out);
                    }
                    return;
                }
                let arr = self.gpr_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.movsxd(Reg::Rcx, Reg::Rcx);
                self.buf.mov_rm_disp32(Reg::Rdx, arr, 0); // len
                let oob = self.buf.new_label();
                let done = self.buf.new_label();
                self.buf.cmp_rr(Reg::Rcx, Reg::Rdx);
                self.buf.jcc(Cond::Ae, oob);
                if let Some(d) = dst
                    && let Some(&dx) = ctx.fprs.get(&d)
                {
                    self.buf.movsd_rm_indexed8_disp8(dx, arr, Reg::Rcx, 8);
                    self.buf.jmp(done);
                    self.buf.bind(oob);
                    let def_x = self.f64_operand(ctx, &args[2], dx);
                    if def_x != dx {
                        self.buf.movapd_rr(dx, def_x);
                    }
                    self.buf.bind(done);
                } else {
                    let out = Self::gpr_dst(ctx, dst, Reg::Rax);
                    self.buf.mov_rm_indexed8_disp8(out, arr, Reg::Rcx, 8);
                    self.buf.jmp(done);
                    self.buf.bind(oob);
                    self.load_operand(ctx, &args[2], out);
                    self.buf.bind(done);
                    if dst.is_some_and(|d| f.vars[d].repr == Repr::Ref) {
                        self.emit_inline_dup(out);
                    }
                    self.finish_gpr_dst(ctx, dst, out);
                }
            }
            Builtin::ArrayLoadUnchecked => {
                let arr = self.gpr_operand(ctx, &args[0], Reg::Rax);
                let idx = if let Operand::Var(idx_v) = &args[1]
                    && ctx.in_bounds_iv == Some(*idx_v)
                    && let Some(&piv) = ctx.gprs.get(idx_v)
                {
                    piv
                } else {
                    self.load_operand(ctx, &args[1], Reg::Rcx);
                    self.buf.movsxd(Reg::Rcx, Reg::Rcx);
                    Reg::Rcx
                };
                if let Some(d) = dst
                    && let Some(&dx) = ctx.fprs.get(&d)
                {
                    self.buf.movsd_rm_indexed8_disp8(dx, arr, idx, 8);
                } else {
                    let out = Self::gpr_dst(ctx, dst, Reg::Rax);
                    self.buf.mov_rm_indexed8_disp8(out, arr, idx, 8);
                    if dst.is_some_and(|d| f.vars[d].repr == Repr::Ref) {
                        self.emit_inline_dup(out);
                    }
                    self.finish_gpr_dst(ctx, dst, out);
                }
            }
            Builtin::ArraySet => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.load_operand(ctx, &args[2], Reg::Rdx);
                self.buf.call(self.array_set_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArraySlice => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.load_operand(ctx, &args[2], Reg::Rdx);
                self.buf.call(self.array_slice_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArrayConcat => {
                let is_ref =
                    dst.is_some_and(|d| super::array_elem_is_ref(&self.m.core, f.vars[d].ty));
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.mov_imm32(Reg::Rsi, u32::from(is_ref));
                self.buf.call(self.array_concat_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArrayMapRange => {
                let is_ref =
                    dst.is_some_and(|d| super::array_elem_is_ref(&self.m.core, f.vars[d].ty));
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.load_operand(ctx, &args[2], Reg::Rdx);
                self.buf.mov_imm32(Reg::Rcx, u32::from(is_ref));
                self.buf.call(self.array_map_range_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::IntToString => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                self.buf.call(self.int_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::Int64ToString => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.int_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::UInt8ToString => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.and_u8_mask(Reg::Rdi);
                self.buf.call(self.uint_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::UIntToString => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.mov_rr32(Reg::Rdi, Reg::Rdi);
                self.buf.call(self.uint_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::FloatToString => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.float_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::UInt64ToString => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.uint_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::BytesFromList
            | Builtin::BytesToList
            | Builtin::BytesSize
            | Builtin::BytesGet
            | Builtin::BytesSlice
            | Builtin::BytesConcat
            | Builtin::BytesEncodeUtf8
            | Builtin::BytesDecodeValidUtf8 => {
                self.emit_bytes_builtin(f, ctx, dst, op, args);
            }
            Builtin::CellNew | Builtin::CellGet | Builtin::CellSet => {
                self.emit_cell_builtin(f, ctx, dst, op, args);
            }
            Builtin::Panic | Builtin::Todo | Builtin::AssertFail => {
                self.emit_m7_builtin_defect(f, ctx, op, args);
            }
            Builtin::IntParse
            | Builtin::IntCheckedAdd
            | Builtin::IntCheckedSub
            | Builtin::Int64CheckedAdd
            | Builtin::Int64CheckedSub
            | Builtin::UInt8FromInt
            | Builtin::UInt8Parse
            | Builtin::UInt8CheckedAdd
            | Builtin::UInt8CheckedSub
            | Builtin::UIntFromInt64
            | Builtin::UIntParse
            | Builtin::UIntCheckedAdd
            | Builtin::UIntCheckedSub
            | Builtin::UInt64ToUInt
            | Builtin::UInt64FromInt64
            | Builtin::UInt64ToInt64
            | Builtin::UInt64Parse
            | Builtin::UInt64CheckedAdd
            | Builtin::UInt64CheckedSub
            | Builtin::FloatParse => {
                self.emit_numeric_builtin(f, ctx, dst, op, args);
            }
            // Explicit burndown list of not-yet-implemented builtins (no `_` wildcard allowed!).
            Builtin::ShowNested
            | Builtin::Dbg
            | Builtin::Inspect
            | Builtin::ShowString
            | Builtin::DebugPrint => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    format!(
                        "builtin `{op:?}` in `{}` is not supported on target `asm` yet",
                        f.name
                    ),
                ));
            }
        }
    }
}
