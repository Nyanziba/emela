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
use crate::{AsmError, AsmErrorKind, AsmOutput};

const WIN_IMPORTS: &[&str] = &[
    "ExitProcess",        // slot 0
    "GetStdHandle",       // slot 1
    "WriteFile",          // slot 2
    "VirtualAlloc",       // slot 3
    "SetConsoleOutputCP", // slot 4
];
const WIN_WS2_IMPORTS: &[&str] = &[
    "WSAStartup",  // slot 5
    "socket",      // slot 6
    "setsockopt",  // slot 7
    "bind",        // slot 8
    "listen",      // slot 9
    "accept",      // slot 10
    "connect",     // slot 11
    "recv",        // slot 12
    "send",        // slot 13
    "closesocket", // slot 14
];
const IAT_EXIT_PROCESS: usize = 0;
const IAT_GET_STD_HANDLE: usize = 1;
const IAT_WRITE_FILE: usize = 2;
const IAT_VIRTUAL_ALLOC: usize = 3;
const IAT_SET_CONSOLE_OUTPUT_CP: usize = 4;
const IAT_WSA_STARTUP: usize = 5;
const IAT_SOCKET: usize = 6;
const IAT_SETSOCKOPT: usize = 7;
const IAT_BIND: usize = 8;
const IAT_LISTEN: usize = 9;
const IAT_ACCEPT: usize = 10;
const IAT_CONNECT: usize = 11;
const IAT_RECV: usize = 12;
const IAT_SEND: usize = 13;
const IAT_CLOSESOCKET: usize = 14;

struct X86Emitter<'a> {
    m: &'a Module,
    platform: Platform,
    buf: X86_64Buf,
    /// `(patch_offset_of_rel32, next_ip_offset, iat_slot_index)` patched once `.text` size fixes `.rdata` RVA.
    win_iat_fixups: Vec<(usize, usize, usize)>,
    /// True iff any `WS2_32.DLL` IAT slot was emitted on `Platform::WindowsX86_64`.
    win_uses_ws2: bool,
    fn_labels: FxHashMap<FnId, Label>,
    fused_array_labels: FxHashMap<FnId, (Label, super::ConsListBuilder)>,
    strings: FxHashMap<String, Label>,
    ucd_tables: Option<[Label; 3]>,
    f64_lits: FxHashMap<u64, Label>,
    defect_div0: Label,
    defect_shift: Label,
    defect_float_range: Label,
    defect_array_bounds: Label,
    defect_str_helper: Label,
    write_stderr_helper: Label,
    write_stdout_helper: Label,
    exit_helper: Label,
    alloc_helper: Label,
    alloc_array_helper: Label,
    recycle_array_helper: Label,
    drop_list_helper: Label,
    drop_list_block_helper: Label,
    drop_list_of_list_helper: Label,
    drop_list_fn_helper: Label,
    drop_array_fn_helper: Label,
    array_set_rc_helper: Label,
    deep_drop_plans: FxHashMap<emela_core::TypeId, super::DeepDropPlan>,
    deep_drop_labels: FxHashMap<emela_core::TypeId, Label>,
    int_to_str_helper: Label,
    uint_to_str_helper: Label,
    concat2_helper: Label,
    concat_n_helper: Label,
    string_join_helper: Label,
    array_from_list_helper: Label,
    array_to_list_helper: Label,
    array_get_helper: Label,
    array_set_helper: Label,
    array_slice_helper: Label,
    array_concat_helper: Label,
    array_map_range_helper: Label,
    errors: Vec<AsmError>,
}

struct FnCtx {
    slots: FxHashMap<VarId, i32>,
    /// Hot non-F64 `VarId`s pinned to callee-saved `rbx, r12, r13` (+ leaf-only `r8, r9, r10, rsi, rdi`).
    gprs: FxHashMap<VarId, Reg>,
    /// Hot `Repr::F64` `VarId`s pinned to leaf-only `xmm3..=xmm15` (never overlaps `xmm0..=xmm2` scratch!).
    fprs: FxHashMap<VarId, u8>,
    /// Leaf-function loop-invariant F64 constants (`f64::to_bits()`) hoisted into unused `xmm` regs.
    f64_consts: FxHashMap<u64, u8>,
    saved_gprs: Vec<Reg>,
    frame_size: u32,
    blocks: FxHashMap<LabelId, (Label, Option<VarId>)>,
    loops: Vec<(Label, Vec<VarId>)>,
    epilogue: Label,
    use_counts: FxHashMap<VarId, u32>,
    uses_caller_saved_pins: bool,
    in_bounds_iv: Option<VarId>,
    in_bounds_arrays: Vec<VarId>,
    fused_builder: Option<super::ConsListBuilder>,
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
) -> Result<AsmOutput, Vec<AsmError>> {
    let mut e = X86Emitter::new(m, platform);
    let entry_label = e.buf.new_label();

    for (id, f) in m.functions.iter() {
        if f.external.is_some() {
            if f.name == "Std.Process.set_exit_code" || f.name.starts_with(crate::ASM_RT_PREFIX) {
                let lbl = e.buf.new_label();
                e.fn_labels.insert(id, lbl);
                continue;
            }
            let name = f.name.split(['$', '[']).next().unwrap_or(&f.name);
            e.errors.push(AsmError::new(
                AsmErrorKind::ExternalUnsupported,
                format!(
                    "external function `{name}` has no binding for target `asm` (user `@external` is not supported on `asm` yet)"
                ),
            ));
            continue;
        }
        let lbl = e.buf.new_label();
        e.fn_labels.insert(id, lbl);
    }
    if !e.errors.is_empty() {
        return Err(e.errors);
    }

    let fused_builders = super::collect_fused_array_builders(m);
    for (cid, fb) in &fused_builders {
        let lbl = e.buf.new_label();
        e.fused_array_labels.insert(*cid, (lbl, fb.clone()));
    }

    let deep_drop_plans = super::build_deep_drop_plans(m);
    let needed_deep_types = super::collect_needed_deep_drop_types(m, &deep_drop_plans);
    for &ty in &needed_deep_types {
        let lbl = e.buf.new_label();
        e.deep_drop_labels.insert(ty, lbl);
    }
    e.deep_drop_plans = deep_drop_plans;

    let entry_offset = e.buf.len();
    e.buf.bind(entry_label);
    e.emit_entry(run);
    e.emit_runtime_helpers();
    e.emit_deep_drop_helpers(&needed_deep_types);

    for (id, f) in m.functions.iter() {
        let lbl = e.fn_labels[&id];
        e.buf.bind(lbl);
        if f.external.is_some() {
            if f.name == "Std.Process.set_exit_code" {
                // Arg 0 is in `rdi`; jump directly to `_em_exit`.
                e.buf.jmp(e.exit_helper);
                continue;
            }
            if let Some(rt_name) = f.name.strip_prefix(crate::ASM_RT_PREFIX) {
                e.emit_asm_rt_intrinsic(rt_name);
                continue;
            }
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
        Platform::MacOsArm64 | Platform::LinuxAarch64 => {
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
    })
}

impl<'a> X86Emitter<'a> {
    fn new(m: &'a Module, platform: Platform) -> Self {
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
        let alloc_array_helper = buf.new_label();
        let recycle_array_helper = buf.new_label();
        let drop_list_helper = buf.new_label();
        let drop_list_block_helper = buf.new_label();
        let drop_list_of_list_helper = buf.new_label();
        let drop_list_fn_helper = buf.new_label();
        let drop_array_fn_helper = buf.new_label();
        let array_set_rc_helper = buf.new_label();
        let int_to_str_helper = buf.new_label();
        let uint_to_str_helper = buf.new_label();
        let concat2_helper = buf.new_label();
        let concat_n_helper = buf.new_label();
        let string_join_helper = buf.new_label();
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
            buf,
            win_iat_fixups: Vec::new(),
            win_uses_ws2: false,
            fn_labels: FxHashMap::default(),
            fused_array_labels: FxHashMap::default(),
            strings: FxHashMap::default(),
            ucd_tables: None,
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
            alloc_array_helper,
            recycle_array_helper,
            drop_list_helper,
            drop_list_block_helper,
            drop_list_of_list_helper,
            drop_list_fn_helper,
            drop_array_fn_helper,
            array_set_rc_helper,
            deep_drop_plans: FxHashMap::default(),
            deep_drop_labels: FxHashMap::default(),
            int_to_str_helper,
            uint_to_str_helper,
            concat2_helper,
            concat_n_helper,
            string_join_helper,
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

    fn intern_string(&mut self, s: &str) -> Label {
        if let Some(&lbl) = self.strings.get(s) {
            return lbl;
        }
        let mut blob = Vec::with_capacity(8 + s.len() + 1);
        blob.extend_from_slice(&(s.len() as u64).to_le_bytes());
        blob.extend_from_slice(s.as_bytes());
        blob.push(0);
        let lbl = self.buf.add_rodata(blob);
        self.strings.insert(s.to_owned(), lbl);
        lbl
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

    fn emit_asm_rt_intrinsic(&mut self, name: &str) {
        match name {
            "__asm_rt_float_to_bits" | "__asm_rt_ptr_to_string" | "__asm_rt_string_to_ptr" => {
                self.buf.mov_rr(Reg::Rax, Reg::Rdi);
                self.buf.ret();
            }
            "__asm_rt_ucd_table" => {
                let tables = *self.ucd_tables.get_or_insert_with(|| {
                    let gcb = self.buf.add_rodata(crate::unicode_tables::pack_ucd_table(
                        crate::unicode_tables::GCB,
                    ));
                    let ep = self.buf.add_rodata(crate::unicode_tables::pack_ucd_table(
                        crate::unicode_tables::EXTENDED_PICTOGRAPHIC,
                    ));
                    let incb = self.buf.add_rodata(crate::unicode_tables::pack_ucd_table(
                        crate::unicode_tables::INCB,
                    ));
                    [gcb, ep, incb]
                });
                let l_ep = self.buf.new_label();
                let l_incb = self.buf.new_label();
                self.buf.cmp_r_imm32(false, Reg::Rdi, 1);
                self.buf.jcc(Cond::E, l_ep);
                self.buf.cmp_r_imm32(false, Reg::Rdi, 2);
                self.buf.jcc(Cond::E, l_incb);
                self.buf.lea_rip_label(Reg::Rax, tables[0]);
                self.buf.ret();
                self.buf.bind(l_ep);
                self.buf.lea_rip_label(Reg::Rax, tables[1]);
                self.buf.ret();
                self.buf.bind(l_incb);
                self.buf.lea_rip_label(Reg::Rax, tables[2]);
                self.buf.ret();
            }
            "__asm_rt_os_read" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.movsxd(Reg::Rdx, Reg::Rdx);
                        self.buf.mov_imm32(Reg::Rax, 0); // SYS_read
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        self.buf.mov_imm64(Reg::Rax, (-1i64) as u64);
                    }
                    Platform::MacOsArm64 | Platform::LinuxAarch64 => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_os_write" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.movsxd(Reg::Rdx, Reg::Rdx);
                        self.buf.mov_imm32(Reg::Rax, 1); // SYS_write
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        // Write to stdout (fd=1 -> -11) or stderr (fd=2 -> -12) via WriteFile.
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.push(Reg::Rbx);
                        self.buf.push(Reg::R12);
                        self.buf.push(Reg::R13);
                        self.buf.sub_rsp_imm32(56); // 32 shadow + 8 arg5 + 8 written + 8 pad (rsp%16==0)
                        self.buf.mov_rr32(Reg::Rbx, Reg::Rdi);
                        self.buf.mov_rr(Reg::R12, Reg::Rsi);
                        self.buf.mov_rr32(Reg::R13, Reg::Rdx);
                        let is_stderr = self.buf.new_label();
                        let have_std = self.buf.new_label();
                        let write_ok = self.buf.new_label();
                        self.buf.cmp_r_imm32(false, Reg::Rbx, 2);
                        self.buf.jcc(Cond::E, is_stderr);
                        self.buf.mov_imm32(Reg::Rcx, (-11i32) as u32); // STD_OUTPUT_HANDLE
                        self.buf.jmp(have_std);
                        self.buf.bind(is_stderr);
                        self.buf.mov_imm32(Reg::Rcx, (-12i32) as u32); // STD_ERROR_HANDLE
                        self.buf.bind(have_std);
                        self.emit_win_iat_call(IAT_GET_STD_HANDLE);
                        // Zero 8-byte `written` slot at [rsp+40] so 64-bit load yields u32 count.
                        self.buf.mov_imm32(Reg::Rcx, 0);
                        self.buf.mov_mr_disp32(Reg::Rsp, 40, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::Rsp, 32, Reg::Rcx); // lpOverlapped = NULL
                        self.buf.mov_rr(Reg::Rcx, Reg::Rax); // hFile
                        self.buf.mov_rr(Reg::Rdx, Reg::R12); // lpBuffer
                        self.buf.mov_rr32(Reg::R8, Reg::R13); // nNumberOfBytesToWrite
                        self.buf.lea_rm_disp32(Reg::R9, Reg::Rsp, 40); // lpNumberOfBytesWritten
                        self.emit_win_iat_call(IAT_WRITE_FILE);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, write_ok);
                        self.buf.mov_imm64(Reg::Rax, (-1i64) as u64);
                        let done = self.buf.new_label();
                        self.buf.jmp(done);
                        self.buf.bind(write_ok);
                        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rsp, 40);
                        self.buf.bind(done);
                        self.buf.add_rsp_imm32(56);
                        self.buf.pop(Reg::R13);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                    }
                    Platform::MacOsArm64 | Platform::LinuxAarch64 => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_tcp_read" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.movsxd(Reg::Rdx, Reg::Rdx);
                        self.buf.mov_imm32(Reg::Rax, 0); // SYS_read
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        // recv(rcx=sock, rdx=buf, r8d=len, r9d=0)
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.sub_rsp_imm32(32);
                        self.buf.mov_rr32(Reg::R8, Reg::Rdx);
                        self.buf.mov_rr(Reg::Rdx, Reg::Rsi);
                        self.buf.mov_rr32(Reg::Rcx, Reg::Rdi);
                        self.buf.mov_imm32(Reg::R9, 0);
                        self.emit_win_iat_call(IAT_RECV);
                        self.buf.movsxd(Reg::Rax, Reg::Rax);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::Rbp);
                    }
                    Platform::MacOsArm64 | Platform::LinuxAarch64 => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_tcp_write" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        // sendto(fd, buf, len, MSG_NOSIGNAL=0x4000, NULL, 0) -> SYS_sendto(44)
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.movsxd(Reg::Rdx, Reg::Rdx);
                        self.buf.mov_imm32(Reg::R10, 0x4000);
                        self.buf.mov_imm32(Reg::R8, 0);
                        self.buf.mov_imm32(Reg::R9, 0);
                        self.buf.mov_imm32(Reg::Rax, 44);
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        // send(rcx=sock, rdx=buf, r8d=len, r9d=0) — Winsock never raises SIGPIPE.
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.sub_rsp_imm32(32);
                        self.buf.mov_rr32(Reg::R8, Reg::Rdx);
                        self.buf.mov_rr(Reg::Rdx, Reg::Rsi);
                        self.buf.mov_rr32(Reg::Rcx, Reg::Rdi);
                        self.buf.mov_imm32(Reg::R9, 0);
                        self.emit_win_iat_call(IAT_SEND);
                        self.buf.movsxd(Reg::Rax, Reg::Rax);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::Rbp);
                    }
                    Platform::MacOsArm64 | Platform::LinuxAarch64 => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_os_close" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.mov_imm32(Reg::Rax, 3); // SYS_close
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        self.buf.mov_imm32(Reg::Rax, 0);
                    }
                    Platform::MacOsArm64 | Platform::LinuxAarch64 => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_tcp_close" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.mov_imm32(Reg::Rax, 3); // SYS_close
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.sub_rsp_imm32(32);
                        self.buf.mov_rr32(Reg::Rcx, Reg::Rdi);
                        self.emit_win_iat_call(IAT_CLOSESOCKET);
                        self.buf.movsxd(Reg::Rax, Reg::Rax);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::Rbp);
                    }
                    Platform::MacOsArm64 | Platform::LinuxAarch64 => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_tcp_accept" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.mov_imm32(Reg::Rsi, 0);
                        self.buf.mov_imm32(Reg::Rdx, 0);
                        self.buf.mov_imm32(Reg::Rax, 43); // SYS_accept
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.sub_rsp_imm32(32);
                        self.buf.mov_rr32(Reg::Rcx, Reg::Rdi);
                        self.buf.mov_imm32(Reg::Rdx, 0);
                        self.buf.mov_imm32(Reg::R8, 0);
                        self.emit_win_iat_call(IAT_ACCEPT);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::Rbp);
                    }
                    Platform::MacOsArm64 | Platform::LinuxAarch64 => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_tcp_listen" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.push(Reg::Rbx);
                        self.buf.push(Reg::R12);
                        self.buf.sub_rsp_imm32(32); // [rsp+0..16]=sockaddr_in, [rsp+16..24]=one
                        self.buf.movsxd(Reg::R12, Reg::Rdi); // port
                        let fail_no_close = self.buf.new_label();
                        let fail_close = self.buf.new_label();
                        let bad_port = self.buf.new_label();
                        // Validate 0 <= port <= 65535; return -EINVAL (-22) if out of range.
                        self.buf.test_rr(true, Reg::R12, Reg::R12);
                        self.buf.jcc(Cond::L, bad_port);
                        self.buf.cmp_r_imm32(true, Reg::R12, 65535);
                        self.buf.jcc(Cond::G, bad_port);
                        // 1. socket(AF_INET=2, SOCK_STREAM=1, 0)
                        self.buf.mov_imm32(Reg::Rdi, 2);
                        self.buf.mov_imm32(Reg::Rsi, 1);
                        self.buf.mov_imm32(Reg::Rdx, 0);
                        self.buf.mov_imm32(Reg::Rax, 41); // SYS_socket
                        self.buf.syscall();
                        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::L, fail_no_close);
                        self.buf.mov_rr(Reg::Rbx, Reg::Rax); // fd
                        // 2. setsockopt(fd, SOL_SOCKET=1, SO_REUSEADDR=2, &one, 4)
                        self.buf.mov_imm32(Reg::Rax, 1);
                        self.buf.mov_mr_disp32(Reg::Rsp, 16, Reg::Rax);
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rsi, 1);
                        self.buf.mov_imm32(Reg::Rdx, 2);
                        self.buf.lea_rm_disp32(Reg::R10, Reg::Rsp, 16);
                        self.buf.mov_imm32(Reg::R8, 4);
                        self.buf.mov_imm32(Reg::Rax, 54); // SYS_setsockopt
                        self.buf.syscall();
                        // 3. Build sockaddr_in at [rsp+0..16]: AF_INET(2) | htons(port)<<16 | 127.0.0.1<<32
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.and_u8_mask(Reg::Rax);
                        self.buf.shl_imm(true, Reg::Rax, 8);
                        self.buf.mov_rr(Reg::Rcx, Reg::R12);
                        self.buf.shr_imm(true, Reg::Rcx, 8);
                        self.buf.and_u8_mask(Reg::Rcx);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx); // htons(port)
                        self.buf.shl_imm(true, Reg::Rax, 16);
                        self.buf.mov_imm32(Reg::Rcx, 2); // AF_INET
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_imm64(Reg::Rcx, 0x0100_007Fu64 << 32); // 127.0.0.1
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax);
                        self.buf.mov_imm32(Reg::Rcx, 0);
                        self.buf.mov_mr_disp32(Reg::Rsp, 8, Reg::Rcx);
                        // 4. bind(fd, rsp, 16)
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_rr(Reg::Rsi, Reg::Rsp);
                        self.buf.mov_imm32(Reg::Rdx, 16);
                        self.buf.mov_imm32(Reg::Rax, 49); // SYS_bind
                        self.buf.syscall();
                        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::L, fail_close);
                        // 5. listen(fd, 128)
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rsi, 128);
                        self.buf.mov_imm32(Reg::Rax, 50); // SYS_listen
                        self.buf.syscall();
                        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::L, fail_close);
                        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();

                        self.buf.bind(bad_port);
                        self.buf.mov_imm64(Reg::Rax, (-22i64) as u64); // -EINVAL
                        self.buf.jmp(fail_no_close);

                        self.buf.bind(fail_close);
                        self.buf.mov_rr(Reg::R12, Reg::Rax);
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rax, 3); // SYS_close
                        self.buf.syscall();
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.bind(fail_no_close);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();
                    }
                    Platform::WindowsX86_64 => {
                        // Winsock2: WSAStartup(0x0202) -> socket -> setsockopt(SO_REUSEADDR) -> bind(127.0.0.1:port) -> listen
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.push(Reg::Rbx);
                        self.buf.push(Reg::R12);
                        // 496B (%16==0): [0..32]=shadow, [32..40]=arg5, [48..64]=sockaddr_in, [64..72]=one, [80..496]=WSADATA(416B)
                        self.buf.sub_rsp_imm32(496);
                        self.buf.movsxd(Reg::R12, Reg::Rdi); // port
                        let fail_no_close = self.buf.new_label();
                        let fail_close = self.buf.new_label();
                        let bad_port = self.buf.new_label();
                        self.buf.test_rr(true, Reg::R12, Reg::R12);
                        self.buf.jcc(Cond::L, bad_port);
                        self.buf.cmp_r_imm32(true, Reg::R12, 65535);
                        self.buf.jcc(Cond::G, bad_port);
                        // 1. WSAStartup(0x0202, &wsaData)
                        self.buf.mov_imm32(Reg::Rcx, 0x0202);
                        self.buf.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 80);
                        self.emit_win_iat_call(IAT_WSA_STARTUP);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, fail_no_close);
                        // 2. socket(AF_INET=2, SOCK_STREAM=1, IPPROTO_TCP=6)
                        self.buf.mov_imm32(Reg::Rcx, 2);
                        self.buf.mov_imm32(Reg::Rdx, 1);
                        self.buf.mov_imm32(Reg::R8, 6);
                        self.emit_win_iat_call(IAT_SOCKET);
                        self.buf.cmp_r_imm32(true, Reg::Rax, -1); // INVALID_SOCKET
                        self.buf.jcc(Cond::E, fail_no_close);
                        self.buf.mov_rr(Reg::Rbx, Reg::Rax); // sock
                        // 3. setsockopt(sock, SOL_SOCKET=0xFFFF, SO_REUSEADDR=4, &one, 4)
                        self.buf.mov_imm32(Reg::Rax, 1);
                        self.buf.mov_mr_disp32(Reg::Rsp, 64, Reg::Rax);
                        self.buf.mov_imm32(Reg::Rax, 4);
                        self.buf.mov_mr_disp32(Reg::Rsp, 32, Reg::Rax); // arg5: optlen = 4
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rdx, 0xFFFF);
                        self.buf.mov_imm32(Reg::R8, 0x0004);
                        self.buf.lea_rm_disp32(Reg::R9, Reg::Rsp, 64);
                        self.emit_win_iat_call(IAT_SETSOCKOPT);
                        // 4. Build sockaddr_in at [rsp+48..64]: AF_INET(2) | htons(port)<<16 | 127.0.0.1<<32
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.and_u8_mask(Reg::Rax);
                        self.buf.shl_imm(true, Reg::Rax, 8);
                        self.buf.mov_rr(Reg::Rcx, Reg::R12);
                        self.buf.shr_imm(true, Reg::Rcx, 8);
                        self.buf.and_u8_mask(Reg::Rcx);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.shl_imm(true, Reg::Rax, 16);
                        self.buf.mov_imm32(Reg::Rcx, 2);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_imm64(Reg::Rcx, 0x0100_007Fu64 << 32);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::Rsp, 48, Reg::Rax);
                        self.buf.mov_imm32(Reg::Rcx, 0);
                        self.buf.mov_mr_disp32(Reg::Rsp, 56, Reg::Rcx);
                        // 5. bind(sock, &addr, 16)
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.buf.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 48);
                        self.buf.mov_imm32(Reg::R8, 16);
                        self.emit_win_iat_call(IAT_BIND);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, fail_close);
                        // 6. listen(sock, 128)
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rdx, 128);
                        self.emit_win_iat_call(IAT_LISTEN);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, fail_close);
                        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
                        let done = self.buf.new_label();
                        self.buf.jmp(done);

                        self.buf.bind(bad_port);
                        self.buf.mov_imm64(Reg::Rax, (-22i64) as u64);
                        self.buf.jmp(done);

                        self.buf.bind(fail_close);
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.emit_win_iat_call(IAT_CLOSESOCKET);
                        self.buf.bind(fail_no_close);
                        self.buf.mov_imm64(Reg::Rax, (-1i64) as u64);
                        self.buf.bind(done);
                        self.buf.add_rsp_imm32(496);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();
                    }
                    Platform::MacOsArm64 | Platform::LinuxAarch64 => unreachable!(),
                }
            }
            "__asm_rt_tcp_connect" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.push(Reg::Rbx);
                        self.buf.push(Reg::R12);
                        self.buf.push(Reg::R13);
                        self.buf.sub_rsp_imm32(24); // [rsp+0..16]=sockaddr_in, rsp%16==0
                        self.buf.mov_rr32(Reg::R13, Reg::Rdi); // ipv4_be zero-extended
                        self.buf.mov_rr(Reg::R12, Reg::Rsi); // port
                        let fail_no_close = self.buf.new_label();
                        let fail_close = self.buf.new_label();
                        self.buf.mov_imm32(Reg::Rdi, 2);
                        self.buf.mov_imm32(Reg::Rsi, 1);
                        self.buf.mov_imm32(Reg::Rdx, 0);
                        self.buf.mov_imm32(Reg::Rax, 41); // SYS_socket
                        self.buf.syscall();
                        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::L, fail_no_close);
                        self.buf.mov_rr(Reg::Rbx, Reg::Rax);
                        // sockaddr_in: AF_INET(2) | (htons(port) << 16) | (ipv4_be << 32)
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.and_u8_mask(Reg::Rax);
                        self.buf.shl_imm(true, Reg::Rax, 8);
                        self.buf.mov_rr(Reg::Rcx, Reg::R12);
                        self.buf.shr_imm(true, Reg::Rcx, 8);
                        self.buf.and_u8_mask(Reg::Rcx);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.shl_imm(true, Reg::Rax, 16);
                        self.buf.mov_imm32(Reg::Rcx, 2);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_rr(Reg::Rcx, Reg::R13);
                        self.buf.shl_imm(true, Reg::Rcx, 32);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax);
                        self.buf.mov_imm32(Reg::Rcx, 0);
                        self.buf.mov_mr_disp32(Reg::Rsp, 8, Reg::Rcx);
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_rr(Reg::Rsi, Reg::Rsp);
                        self.buf.mov_imm32(Reg::Rdx, 16);
                        self.buf.mov_imm32(Reg::Rax, 42); // SYS_connect
                        self.buf.syscall();
                        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::L, fail_close);
                        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
                        self.buf.add_rsp_imm32(24);
                        self.buf.pop(Reg::R13);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();

                        self.buf.bind(fail_close);
                        self.buf.mov_rr(Reg::R12, Reg::Rax);
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rax, 3);
                        self.buf.syscall();
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.bind(fail_no_close);
                        self.buf.add_rsp_imm32(24);
                        self.buf.pop(Reg::R13);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();
                    }
                    Platform::WindowsX86_64 => {
                        // Winsock2: WSAStartup -> socket -> connect(ipv4_be, port)
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.push(Reg::Rbx);
                        self.buf.push(Reg::R12);
                        self.buf.push(Reg::R13);
                        // 3 pushes (rsp%16==8) + 488B (%16==8) => rsp%16==0! [48..64]=sockaddr_in, [72..488]=WSADATA
                        self.buf.sub_rsp_imm32(488);
                        self.buf.mov_rr32(Reg::R13, Reg::Rdi); // ipv4_be
                        self.buf.movsxd(Reg::R12, Reg::Rsi); // port
                        let fail_no_close = self.buf.new_label();
                        let fail_close = self.buf.new_label();
                        self.buf.mov_imm32(Reg::Rcx, 0x0202);
                        self.buf.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 72);
                        self.emit_win_iat_call(IAT_WSA_STARTUP);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, fail_no_close);
                        self.buf.mov_imm32(Reg::Rcx, 2);
                        self.buf.mov_imm32(Reg::Rdx, 1);
                        self.buf.mov_imm32(Reg::R8, 6);
                        self.emit_win_iat_call(IAT_SOCKET);
                        self.buf.cmp_r_imm32(true, Reg::Rax, -1);
                        self.buf.jcc(Cond::E, fail_no_close);
                        self.buf.mov_rr(Reg::Rbx, Reg::Rax);
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.and_u8_mask(Reg::Rax);
                        self.buf.shl_imm(true, Reg::Rax, 8);
                        self.buf.mov_rr(Reg::Rcx, Reg::R12);
                        self.buf.shr_imm(true, Reg::Rcx, 8);
                        self.buf.and_u8_mask(Reg::Rcx);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.shl_imm(true, Reg::Rax, 16);
                        self.buf.mov_imm32(Reg::Rcx, 2);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_rr(Reg::Rcx, Reg::R13);
                        self.buf.shl_imm(true, Reg::Rcx, 32);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::Rsp, 48, Reg::Rax);
                        self.buf.mov_imm32(Reg::Rcx, 0);
                        self.buf.mov_mr_disp32(Reg::Rsp, 56, Reg::Rcx);
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.buf.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 48);
                        self.buf.mov_imm32(Reg::R8, 16);
                        self.emit_win_iat_call(IAT_CONNECT);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, fail_close);
                        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
                        let done = self.buf.new_label();
                        self.buf.jmp(done);

                        self.buf.bind(fail_close);
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.emit_win_iat_call(IAT_CLOSESOCKET);
                        self.buf.bind(fail_no_close);
                        self.buf.mov_imm64(Reg::Rax, (-1i64) as u64);
                        self.buf.bind(done);
                        self.buf.add_rsp_imm32(488);
                        self.buf.pop(Reg::R13);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();
                    }
                    Platform::MacOsArm64 | Platform::LinuxAarch64 => unreachable!(),
                }
            }
            "__asm_rt_mem_load64" => {
                self.buf.movsxd(Reg::Rsi, Reg::Rsi);
                self.buf.add_rr(Reg::Rdi, Reg::Rsi);
                self.buf.mov_rm_disp32(Reg::Rax, Reg::Rdi, 0);
                self.buf.ret();
            }
            "__asm_rt_mem_store64" => {
                self.buf.movsxd(Reg::Rsi, Reg::Rsi);
                self.buf.add_rr(Reg::Rdi, Reg::Rsi);
                self.buf.mov_mr_disp32(Reg::Rdi, 0, Reg::Rdx);
                self.buf.ret();
            }
            "__asm_rt_mem_load8" => {
                self.buf.movsxd(Reg::Rsi, Reg::Rsi);
                self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rdi, Reg::Rsi);
                self.buf.ret();
            }
            "__asm_rt_mem_store8" => {
                self.buf.movsxd(Reg::Rsi, Reg::Rsi);
                self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rsi, Reg::Rdx);
                self.buf.ret();
            }
            "__asm_rt_alloc_string" => {
                self.buf.push(Reg::Rbp);
                self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                self.buf.push(Reg::Rbx);
                self.buf.sub_rsp_imm32(8); // rsp%16==0
                self.buf.movsxd(Reg::Rbx, Reg::Rdi);
                self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rbx, 16);
                self.buf.call(self.alloc_helper);
                self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rbx);
                self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                self.buf.add_r_imm32(Reg::Rcx, 8);
                self.buf.mov_imm32(Reg::Rdx, 0);
                self.buf.mov_mr8_indexed(Reg::Rax, Reg::Rcx, Reg::Rdx);
                self.buf.add_rsp_imm32(8);
                self.buf.pop(Reg::Rbx);
                self.buf.pop(Reg::Rbp);
                self.buf.ret();
            }
            "__asm_rt_alloc_scratch" => {
                let bump = self.buf.new_label();
                self.buf.test_rr(true, Reg::R15, Reg::R15);
                self.buf.jcc(Cond::E, bump);
                self.buf.mov_rm_disp32(Reg::Rax, Reg::R15, 19 * 8);
                self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                self.buf.jcc(Cond::E, bump);
                self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, 0);
                self.buf.mov_mr_disp32(Reg::R15, 19 * 8, Reg::Rcx);
                self.buf.ret();
                self.buf.bind(bump);
                self.buf.push(Reg::Rbp);
                self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                self.buf.mov_imm32(Reg::Rdi, 2056);
                self.buf.call(self.alloc_helper);
                self.buf.mov_imm32(Reg::Rcx, 1);
                self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
                self.buf.add_r_imm32(Reg::Rax, 8);
                self.buf.pop(Reg::Rbp);
                self.buf.ret();
            }
            "__asm_rt_free_scratch" => {
                let done = self.buf.new_label();
                self.buf.test_rr(true, Reg::R15, Reg::R15);
                self.buf.jcc(Cond::E, done);
                self.buf.mov_rm_disp32(Reg::Rcx, Reg::R15, 19 * 8);
                self.buf.mov_mr_disp32(Reg::Rdi, 0, Reg::Rcx);
                self.buf.mov_mr_disp32(Reg::R15, 19 * 8, Reg::Rdi);
                self.buf.bind(done);
                self.buf.ret();
            }
            _ => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Internal,
                    format!("unknown internal asm runtime intrinsic `{name}`"),
                ));
            }
        }
    }

    fn emit_win_iat_call(&mut self, slot: usize) {
        if slot >= WIN_IMPORTS.len() {
            self.win_uses_ws2 = true;
        }
        let patch_off = self.buf.len() + 2;
        self.buf.call_rip_rel32(0);
        let next_ip = self.buf.len();
        self.win_iat_fixups.push((patch_off, next_ip, slot));
    }

    fn emit_entry(&mut self, run: &Run) {
        // Align stack to 16 bytes for both Linux `_start` (rsp%16==0) and Win64 entry (rsp%16==8):
        // push rbp; mov rbp, rsp; and rsp, -16 -> guaranteed 16-byte aligned!
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.mov_imm64(Reg::Rax, !15u64);
        self.buf.and_rr(true, Reg::Rsp, Reg::Rax);
        // Initialize global bump-pointer arena registers (r14 = cur, r15 = end; 0 = refill on first alloc).
        self.buf.mov_imm32(Reg::R14, 0);
        self.buf.mov_imm32(Reg::R15, 0);

        // On Windows, enable UTF-8 console output (`SetConsoleOutputCP(65001)`).
        if self.platform == Platform::WindowsX86_64 {
            self.buf.sub_rsp_imm32(32); // Win64 shadow space
            self.buf.mov_imm32(Reg::Rcx, 65001);
            self.emit_win_iat_call(IAT_SET_CONSOLE_OUTPUT_CP);
            self.buf.add_rsp_imm32(32);
        }

        match run {
            Run::Main(None) => {
                self.buf.mov_imm32(Reg::Rdi, 0);
                self.buf.call(self.exit_helper);
            }
            Run::Main(Some(main_id)) => {
                let main_lbl = self.fn_labels[main_id];
                let ret_ty = self.m.functions[*main_id].ret;
                self.buf.call(main_lbl);
                let ok_lbl = self.buf.new_label();
                self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
                self.buf.jcc(Cond::E, ok_lbl);
                self.emit_uncaught_error_exit();
                self.buf.bind(ok_lbl);
                let is_exit_code = matches!(
                    self.m.core.ty(ret_ty),
                    emela_core::Type::Enum(id, _) if self.m.core.enums[*id].name.ends_with("ExitCode")
                );
                if is_exit_code {
                    self.buf.mov_rr(Reg::Rdi, Reg::Rax);
                } else {
                    self.buf.mov_imm32(Reg::Rdi, 0);
                }
                self.buf.call(self.exit_helper);
            }
            Run::Tests(tests) => {
                for (name, fn_id) in tests {
                    let fn_lbl = self.fn_labels[fn_id];
                    self.buf.call(fn_lbl);
                    let ok_lbl = self.buf.new_label();
                    self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
                    self.buf.jcc(Cond::E, ok_lbl);
                    self.emit_uncaught_error_exit();
                    self.buf.bind(ok_lbl);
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
                self.buf.mov_imm32(Reg::Rdi, 0);
                self.buf.call(self.exit_helper);
            }
        }
    }

    /// Formats an uncaught checked error in `rdx` via `m.error_shows` ("error: <shown>\n") and exits 1.
    fn emit_uncaught_error_exit(&mut self) {
        let prefix = self.intern_string("error: ");
        let nl = self.intern_string("\n");
        let fallback = self.intern_string("error");
        self.buf.mov_rr(Reg::Rbx, Reg::Rdx); // save error ref in rbx
        self.buf.mov_rm_disp32(Reg::R12, Reg::Rbx, 0);
        self.buf.shr_imm(true, Reg::R12, 32); // r12 = enum_id
        let print_msg = self.buf.new_label();
        for &(enum_id, show_fn) in &self.m.error_shows {
            let next = self.buf.new_label();
            let raw_id = u32::from(enum_id.into_raw()) as i32;
            self.buf.cmp_r_imm32(false, Reg::R12, raw_id);
            self.buf.jcc(Cond::Ne, next);
            self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
            let show_lbl = self.fn_labels[&show_fn];
            self.buf.call(show_lbl);
            self.buf.jmp(print_msg);
            self.buf.bind(next);
        }
        self.buf.lea_rip_label(Reg::Rax, fallback);
        self.buf.bind(print_msg);
        self.buf.mov_rr(Reg::Rbx, Reg::Rax); // save formatted string ptr
        self.buf.lea_rip_label(Reg::Rdi, prefix);
        self.buf.call(self.write_stderr_helper);
        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
        self.buf.call(self.write_stderr_helper);
        self.buf.lea_rip_label(Reg::Rdi, nl);
        self.buf.call(self.write_stderr_helper);
        self.buf.mov_imm32(Reg::Rdi, 1);
        self.buf.call(self.exit_helper);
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
            Platform::MacOsArm64 | Platform::LinuxAarch64 => {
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
            Platform::MacOsArm64 | Platform::LinuxAarch64 => {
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

        // _em_alloc(rdi = byte_size) -> rax = 8-byte aligned RW memory
        // Fast path: 8-instruction zero-syscall bump-pointer allocation from 2 MiB OS chunks
        // held in global callee-saved registers (r14 = cur, r15 = end; preserved by SysV & Win64 ABIs).
        self.buf.bind(self.alloc_helper);
        self.buf.add_r_imm32(Reg::Rdi, 7);
        self.buf.and_r_imm8(true, Reg::Rdi, -8);
        let alloc_non_zero = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rdi, Reg::Rdi);
        self.buf.jcc(Cond::Ne, alloc_non_zero);
        self.buf.mov_imm32(Reg::Rdi, 8);
        self.buf.bind(alloc_non_zero);
        self.buf.mov_rr(Reg::Rax, Reg::R14); // result = cur
        self.buf.mov_rr(Reg::Rcx, Reg::R14);
        self.buf.add_rr(Reg::Rcx, Reg::Rdi); // next = cur + aligned_size
        let alloc_slow = self.buf.new_label();
        self.buf.cmp_rr(Reg::Rcx, Reg::R15);
        self.buf.jcc(Cond::A, alloc_slow); // unsigned > -> refill chunk
        self.buf.mov_rr(Reg::R14, Reg::Rcx);
        self.buf.ret();

        // Slow path: allocate max(aligned_size + 256, 2 MiB) chunk via OS mmap / VirtualAlloc.
        // Final 256 bytes at `[r15 + 0..248]` hold the 32-slot LIFO free-list table:
        // slots 0..12 = 1..=12-word objects & List cons (slot 1),
        // slots 12..32 = 20 power-of-2 Array slab classes (cap = 2^1..2^20 words).
        self.buf.bind(alloc_slow);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12); // 2 callee-saved -> rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // rbx = aligned_size
        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
        self.buf.add_r_imm32(Reg::Rcx, 256); // room for 256-byte free-list table at chunk tail
        self.buf.mov_imm32(Reg::R12, 0x20_0000); // 2 MiB default chunk
        let alloc_chunk_ok = self.buf.new_label();
        self.buf.cmp_rr(Reg::Rcx, Reg::R12);
        self.buf.jcc(Cond::Be, alloc_chunk_ok);
        self.buf.mov_rr(Reg::R12, Reg::Rcx);
        self.buf.bind(alloc_chunk_ok);
        match self.platform {
            Platform::LinuxX86_64 => {
                // mmap(0, chunk_size, PROT_READ|PROT_WRITE=3, MAP_PRIVATE|MAP_ANON=0x22, -1, 0)
                self.buf.mov_rr(Reg::Rsi, Reg::R12); // len
                self.buf.mov_imm32(Reg::Rdi, 0); // addr = NULL
                self.buf.mov_imm32(Reg::Rdx, 3); // PROT_READ | PROT_WRITE
                self.buf.mov_imm32(Reg::R10, 0x22); // MAP_PRIVATE | MAP_ANONYMOUS
                self.buf.mov_imm64(Reg::R8, u64::MAX); // fd = -1
                self.buf.mov_imm32(Reg::R9, 0); // offset = 0
                self.buf.mov_imm32(Reg::Rax, 9); // SYS_mmap
                self.buf.syscall();
            }
            Platform::WindowsX86_64 => {
                self.buf.sub_rsp_imm32(32);
                self.buf.mov_rr(Reg::Rdx, Reg::R12); // dwSize
                self.buf.mov_imm32(Reg::Rcx, 0); // lpAddress = NULL
                self.buf.mov_imm32(Reg::R8, 0x3000); // MEM_COMMIT | MEM_RESERVE
                self.buf.mov_imm32(Reg::R9, 0x04); // PAGE_READWRITE
                self.emit_win_iat_call(IAT_VIRTUAL_ALLOC);
                self.buf.add_rsp_imm32(32);
            }
            Platform::MacOsArm64 | Platform::LinuxAarch64 => {
                unreachable!("x86_64 emitter only handles x86_64 platforms")
            }
        }
        // rax = chunk base; update arena_cur (r14) and arena_end (r15 = raw_end - 256)
        self.buf.mov_rr(Reg::R14, Reg::Rax);
        self.buf.add_rr(Reg::R14, Reg::Rbx);
        self.buf.mov_rr(Reg::Rcx, Reg::Rax);
        self.buf.add_rr(Reg::Rcx, Reg::R12);
        self.buf.sub_r_imm32(Reg::Rcx, 256); // new_end (OS-zeroed free-list table!)
        let fl_copy_done = self.buf.new_label();
        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, fl_copy_done);
        for slot in 0..32i32 {
            self.buf.mov_rm_disp32(Reg::Rdx, Reg::R15, slot * 8);
            self.buf.mov_mr_disp32(Reg::Rcx, slot * 8, Reg::Rdx);
        }
        self.buf.bind(fl_copy_done);
        self.buf.mov_rr(Reg::R15, Reg::Rcx);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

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

        // Inline 32-byte bump allocation (max 64-bit int string = 20 bytes + 8B len + 1B NUL <= 32B).
        self.buf.mov_rr(Reg::Rax, Reg::R14);
        self.buf.lea_rm_disp32(Reg::Rcx, Reg::R14, 32);
        let fmt_alloc_slow = self.buf.new_label();
        let fmt_alloc_ok = self.buf.new_label();
        self.buf.cmp_rr(Reg::Rcx, Reg::R15);
        self.buf.jcc(Cond::A, fmt_alloc_slow);
        self.buf.mov_rr(Reg::R14, Reg::Rcx);
        self.buf.jmp(fmt_alloc_ok);
        self.buf.bind(fmt_alloc_slow);
        self.buf.mov_mr_disp32(Reg::Rsp, 48, Reg::R9);
        self.buf.mov_mr_disp32(Reg::Rsp, 56, Reg::R11);
        self.buf.mov_imm32(Reg::Rdi, 32);
        self.buf.call(self.alloc_helper);
        self.buf.mov_rm_disp32(Reg::R9, Reg::Rsp, 48);
        self.buf.mov_rm_disp32(Reg::R11, Reg::Rsp, 56);
        self.buf.bind(fmt_alloc_ok);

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

        // Static rodata Option::None object ([rc = 0u64 (immortal), tag = 1u64])
        let mut none_blob = Vec::with_capacity(16);
        none_blob.extend_from_slice(&0u64.to_le_bytes());
        none_blob.extend_from_slice(&1u64.to_le_bytes());
        let option_none = self.buf.add_rodata(none_blob);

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

        // _em_alloc_array(rdi = u64 len) -> rax = Array[A] ([rc=1@-8, u64 len@0, elem_0@8..])
        // Pops from power-of-2 slab free-list `[r15 + (12 + k)*8]` when available; else bumps!
        self.buf.bind(self.alloc_array_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12); // 2 regs -> rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // rbx = len
        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
        self.buf.add_r_imm32(Reg::Rcx, 1); // rcx = need = len + 1
        self.buf.mov_imm32(Reg::Rdx, 2); // rdx = cap = 2 words
        self.buf.mov_imm32(Reg::R11, 12); // r11 = slot (12..32)
        let aa_lp = self.buf.new_label();
        let aa_found = self.buf.new_label();
        let aa_bump = self.buf.new_label();
        self.buf.bind(aa_lp);
        self.buf.cmp_rr(Reg::Rdx, Reg::Rcx);
        self.buf.jcc(Cond::Ae, aa_found);
        self.buf.shl_imm(true, Reg::Rdx, 1);
        self.buf.add_r_imm32(Reg::R11, 1);
        self.buf.cmp_r_imm32(true, Reg::R11, 32);
        self.buf.jcc(Cond::L, aa_lp);
        // Huge array (> 2^20 words): not pooled, allocate exact `(need + 1) * 8`.
        self.buf.mov_rr(Reg::Rdx, Reg::Rcx);
        self.buf.jmp(aa_bump);

        self.buf.bind(aa_found);
        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, aa_bump);
        self.buf.mov_rm_indexed8(Reg::Rax, Reg::R15, Reg::R11);
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::E, aa_bump);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, 0);
        self.buf.mov_mr_indexed8(Reg::R15, Reg::R11, Reg::Rcx);
        self.buf.mov_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rax, -8, Reg::Rcx);
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rbx);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        self.buf.bind(aa_bump);
        self.buf.mov_rr(Reg::Rdi, Reg::Rdx);
        self.buf.add_r_imm32(Reg::Rdi, 1); // [rc, cap words...]
        self.buf.shl_imm(true, Reg::Rdi, 3);
        self.buf.call(self.alloc_helper);
        self.buf.mov_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
        self.buf.add_r_imm32(Reg::Rax, 8);
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rbx);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        // _em_recycle_array(rax = arr_ptr with rc == 1) — SCRATCH-ONLY (rax, rcx, rdx, r11), leaf-safe!
        self.buf.bind(self.recycle_array_helper);
        let ra_done = self.buf.new_label();
        let ra_lp = self.buf.new_label();
        let ra_found = self.buf.new_label();
        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, ra_done);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, 0); // len
        self.buf.add_r_imm32(Reg::Rcx, 1); // need = len + 1
        self.buf.mov_imm32(Reg::Rdx, 2); // cap
        self.buf.mov_imm32(Reg::R11, 12); // slot
        self.buf.bind(ra_lp);
        self.buf.cmp_rr(Reg::Rdx, Reg::Rcx);
        self.buf.jcc(Cond::Ae, ra_found);
        self.buf.shl_imm(true, Reg::Rdx, 1);
        self.buf.add_r_imm32(Reg::R11, 1);
        self.buf.cmp_r_imm32(true, Reg::R11, 32);
        self.buf.jcc(Cond::L, ra_lp);
        self.buf.ret();
        self.buf.bind(ra_found);
        self.buf.mov_rm_indexed8(Reg::Rcx, Reg::R15, Reg::R11);
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
        self.buf.mov_mr_indexed8(Reg::R15, Reg::R11, Reg::Rax);
        self.buf.bind(ra_done);
        self.buf.ret();

        // _em_drop_list(rax = list_ptr) — SCRATCH-ONLY (rax, rcx, rdx), iterative O(1) stack, leaf-safe!
        self.buf.bind(self.drop_list_helper);
        let dl_done = self.buf.new_label();
        let dl_dec = self.buf.new_label();
        let dl_next_only = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::E, dl_done);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, -8); // rc
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::Le, dl_done); // rc == 0 (immortal) or rc < 0 (sticky-pinned)
        self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
        self.buf.jcc(Cond::Ne, dl_dec);
        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rax, 8); // tail
        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, dl_next_only);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R15, 8); // slot 1 (2-word cons cell)
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
        self.buf.mov_mr_disp32(Reg::R15, 8, Reg::Rax);
        self.buf.bind(dl_next_only);
        self.buf.mov_rr(Reg::Rax, Reg::Rdx);
        self.buf.jmp(self.drop_list_helper);
        self.buf.bind(dl_dec);
        self.buf.sub_r_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rax, -8, Reg::Rcx);
        self.buf.bind(dl_done);
        self.buf.ret();

        // _em_drop_list_block(rax = list_ptr, r11 = elem_slot_idx) — leaf-safe (preserves r8/r9)!
        self.buf.bind(self.drop_list_block_helper);
        let dlb_done = self.buf.new_label();
        let dlb_lp = self.buf.new_label();
        let dlb_dec = self.buf.new_label();
        let dlb_ret = self.buf.new_label();
        let dlb_elem_done = self.buf.new_label();
        let dlb_elem_dec = self.buf.new_label();
        let dlb_next_only = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::E, dlb_done);
        self.buf.push(Reg::R8);
        self.buf.push(Reg::R9);
        self.buf.mov_rr(Reg::R8, Reg::Rax);
        self.buf.bind(dlb_lp);
        self.buf.test_rr(true, Reg::R8, Reg::R8);
        self.buf.jcc(Cond::E, dlb_ret);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R8, -8);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::Le, dlb_ret);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
        self.buf.jcc(Cond::Ne, dlb_dec);
        self.buf.mov_rm_disp32(Reg::Rax, Reg::R8, 0); // head = Block elem
        self.buf.mov_rm_disp32(Reg::R9, Reg::R8, 8); // tail
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::E, dlb_elem_done);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, -8);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::Le, dlb_elem_done);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
        self.buf.jcc(Cond::Ne, dlb_elem_dec);
        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, dlb_elem_done);
        self.buf.mov_rm_indexed8(Reg::Rdx, Reg::R15, Reg::R11);
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rdx);
        self.buf.mov_mr_indexed8(Reg::R15, Reg::R11, Reg::Rax);
        self.buf.jmp(dlb_elem_done);
        self.buf.bind(dlb_elem_dec);
        self.buf.sub_r_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rax, -8, Reg::Rcx);
        self.buf.bind(dlb_elem_done);
        // Recycle cons cell r8 onto slot 1
        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, dlb_next_only);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R15, 8);
        self.buf.mov_mr_disp32(Reg::R8, 0, Reg::Rcx);
        self.buf.mov_mr_disp32(Reg::R15, 8, Reg::R8);
        self.buf.bind(dlb_next_only);
        self.buf.mov_rr(Reg::R8, Reg::R9);
        self.buf.jmp(dlb_lp);
        self.buf.bind(dlb_dec);
        self.buf.sub_r_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::R8, -8, Reg::Rcx);
        self.buf.bind(dlb_ret);
        self.buf.pop(Reg::R9);
        self.buf.pop(Reg::R8);
        self.buf.bind(dlb_done);
        self.buf.ret();

        // _em_drop_list_of_list(rax = outer_list, r11 = inner_block_slot or u64::MAX) — leaf-safe!
        self.buf.bind(self.drop_list_of_list_helper);
        let dll_done = self.buf.new_label();
        let dll_lp = self.buf.new_label();
        let dll_dec = self.buf.new_label();
        let dll_ret = self.buf.new_label();
        let dll_plain = self.buf.new_label();
        let dll_after_inner = self.buf.new_label();
        let dll_next_only = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::E, dll_done);
        self.buf.push(Reg::R8);
        self.buf.push(Reg::R9);
        self.buf.mov_rr(Reg::R8, Reg::Rax);
        self.buf.bind(dll_lp);
        self.buf.test_rr(true, Reg::R8, Reg::R8);
        self.buf.jcc(Cond::E, dll_ret);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R8, -8);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::Le, dll_ret);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
        self.buf.jcc(Cond::Ne, dll_dec);
        self.buf.mov_rm_disp32(Reg::Rax, Reg::R8, 0); // head = inner list
        self.buf.mov_rm_disp32(Reg::R9, Reg::R8, 8); // tail
        self.buf.cmp_r_imm32(true, Reg::R11, 32);
        self.buf.jcc(Cond::Ae, dll_plain);
        self.buf.call(self.drop_list_block_helper);
        self.buf.jmp(dll_after_inner);
        self.buf.bind(dll_plain);
        self.buf.call(self.drop_list_helper);
        self.buf.bind(dll_after_inner);
        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, dll_next_only);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R15, 8);
        self.buf.mov_mr_disp32(Reg::R8, 0, Reg::Rcx);
        self.buf.mov_mr_disp32(Reg::R15, 8, Reg::R8);
        self.buf.bind(dll_next_only);
        self.buf.mov_rr(Reg::R8, Reg::R9);
        self.buf.jmp(dll_lp);
        self.buf.bind(dll_dec);
        self.buf.sub_r_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::R8, -8, Reg::Rcx);
        self.buf.bind(dll_ret);
        self.buf.pop(Reg::R9);
        self.buf.pop(Reg::R8);
        self.buf.bind(dll_done);
        self.buf.ret();

        // _em_drop_list_fn(rdi = list_ptr, rsi = elem_drop_fn_ptr) — iterative O(1) stack!
        self.buf.bind(self.drop_list_fn_helper);
        let dlf_done = self.buf.new_label();
        let dlf_lp = self.buf.new_label();
        let dlf_dec = self.buf.new_label();
        let dlf_ret = self.buf.new_label();
        let dlf_next_only = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rdi, Reg::Rdi);
        self.buf.jcc(Cond::E, dlf_done);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(8); // 3 regs(24) + 8 = 32 -> rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // cur
        self.buf.mov_rr(Reg::R12, Reg::Rsi); // elem_drop_fn_ptr
        self.buf.bind(dlf_lp);
        self.buf.test_rr(true, Reg::Rbx, Reg::Rbx);
        self.buf.jcc(Cond::E, dlf_ret);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbx, -8); // rc
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::Le, dlf_ret);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
        self.buf.jcc(Cond::Ne, dlf_dec);
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbx, 0); // head
        self.buf.mov_rm_disp32(Reg::R13, Reg::Rbx, 8); // tail
        self.buf.call_r(Reg::R12);
        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, dlf_next_only);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::R15, 8);
        self.buf.mov_mr_disp32(Reg::Rbx, 0, Reg::Rcx);
        self.buf.mov_mr_disp32(Reg::R15, 8, Reg::Rbx);
        self.buf.bind(dlf_next_only);
        self.buf.mov_rr(Reg::Rbx, Reg::R13);
        self.buf.jmp(dlf_lp);
        self.buf.bind(dlf_dec);
        self.buf.sub_r_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rbx, -8, Reg::Rcx);
        self.buf.bind(dlf_ret);
        self.buf.add_rsp_imm32(8);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.bind(dlf_done);
        self.buf.ret();

        // _em_drop_array_fn(rdi = arr_ptr, rsi = elem_drop_fn_ptr)
        self.buf.bind(self.drop_array_fn_helper);
        let daf_done = self.buf.new_label();
        let daf_dec = self.buf.new_label();
        let daf_lp = self.buf.new_label();
        let daf_lp_done = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rdi, Reg::Rdi);
        self.buf.jcc(Cond::E, daf_done);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rdi, -8);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::Le, daf_done);
        self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
        self.buf.jcc(Cond::Ne, daf_dec);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(24); // [rbp-32] = idx, rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // arr
        self.buf.mov_rr(Reg::R12, Reg::Rsi); // elem_drop_fn
        self.buf.mov_rm_disp32(Reg::R13, Reg::Rbx, 0); // len
        self.buf.mov_imm32(Reg::Rax, 1);
        self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax); // idx = 1
        self.buf.bind(daf_lp);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -32);
        self.buf.cmp_rr(Reg::Rcx, Reg::R13);
        self.buf.jcc(Cond::G, daf_lp_done);
        self.buf.mov_rm_indexed8(Reg::Rdi, Reg::Rbx, Reg::Rcx);
        self.buf.call_r(Reg::R12);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbp, -32);
        self.buf.add_r_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rcx);
        self.buf.jmp(daf_lp);
        self.buf.bind(daf_lp_done);
        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
        self.buf.call(self.recycle_array_helper);
        self.buf.add_rsp_imm32(24);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();
        self.buf.bind(daf_dec);
        self.buf.sub_r_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rdi, -8, Reg::Rcx);
        self.buf.bind(daf_done);
        self.buf.ret();

        // _em_array_set_rc(rdi = arr, rsi = i32 idx, rdx = val, rcx = elem_drop_fn) -> rax = Array[T]
        self.buf.bind(self.array_set_rc_helper);
        self.buf.movsxd(Reg::Rsi, Reg::Rsi);
        self.buf.mov_rm_disp32(Reg::R8, Reg::Rdi, 0); // len
        self.buf.cmp_rr(Reg::Rsi, Reg::R8);
        self.buf.jcc(Cond::Ae, self.defect_array_bounds);
        // Dup `val` (rdx) first (preserves rdi, rsi, rdx, rcx!).
        self.emit_rc_dup_reg_preserve_rcx(Reg::Rdx);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(24); // [rbp-32] = elem_drop_fn / len, rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // arr
        self.buf.mov_rr(Reg::R12, Reg::Rsi);
        self.buf.add_r_imm32(Reg::R12, 1); // word_idx = idx + 1
        self.buf.mov_rr(Reg::R13, Reg::Rdx); // val
        self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rcx); // elem_drop_fn
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rbx, -8); // arr.rc
        let asr_cow = self.buf.new_label();
        self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
        self.buf.jcc(Cond::Ne, asr_cow);
        // Unique (rc == 1): in-place update + drop old element!
        self.buf.mov_rm_indexed8(Reg::Rdi, Reg::Rbx, Reg::R12); // old elem
        self.buf.mov_mr_indexed8(Reg::Rbx, Reg::R12, Reg::R13); // arr[idx+1] = val
        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbp, -32);
        self.buf.call_r(Reg::Rax);
        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
        self.buf.add_rsp_imm32(24);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();
        // Shared (rc != 1): dec arr.rc (if > 0), allocate copy, dup all elements except word_idx!
        self.buf.bind(asr_cow);
        let asr_dec_skip = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::Le, asr_dec_skip);
        self.buf.sub_r_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rbx, -8, Reg::Rcx);
        self.buf.bind(asr_dec_skip);
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbx, 0); // len
        self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rdi);
        self.buf.call(self.alloc_array_helper); // rax = new_arr
        self.buf.mov_rm_disp32(Reg::R8, Reg::Rbp, -32); // len
        self.buf.mov_imm32(Reg::R9, 1); // j = 1
        let asr_cp = self.buf.new_label();
        let asr_cp_done = self.buf.new_label();
        let asr_store_new = self.buf.new_label();
        let asr_next = self.buf.new_label();
        self.buf.bind(asr_cp);
        self.buf.cmp_rr(Reg::R9, Reg::R8);
        self.buf.jcc(Cond::G, asr_cp_done);
        self.buf.cmp_rr(Reg::R9, Reg::R12);
        self.buf.jcc(Cond::E, asr_store_new);
        self.buf.mov_rm_indexed8(Reg::Rdx, Reg::Rbx, Reg::R9);
        self.emit_rc_dup_reg(Reg::Rdx);
        self.buf.mov_mr_indexed8(Reg::Rax, Reg::R9, Reg::Rdx);
        self.buf.jmp(asr_next);
        self.buf.bind(asr_store_new);
        self.buf.mov_mr_indexed8(Reg::Rax, Reg::R9, Reg::R13);
        self.buf.bind(asr_next);
        self.buf.add_r_imm32(Reg::R9, 1);
        self.buf.jmp(asr_cp);
        self.buf.bind(asr_cp_done);
        self.buf.add_rsp_imm32(24);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        // _em_array_from_list(rdi = List[A]) -> rax = Array[A] ([u64 len, elem_0..])
        self.buf.bind(self.array_from_list_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12); // 2 regs -> rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // list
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
        self.buf.call(self.alloc_array_helper);
        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
        self.buf.mov_imm32(Reg::Rdx, 1);
        let afl_cp = self.buf.new_label();
        let afl_cp_done = self.buf.new_label();
        self.buf.bind(afl_cp);
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::E, afl_cp_done);
        self.buf.mov_rm_disp32(Reg::R8, Reg::Rcx, 0);
        self.buf.mov_mr_indexed8(Reg::Rax, Reg::Rdx, Reg::R8);
        self.buf.add_r_imm32(Reg::Rdx, 1);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rcx, 8);
        self.buf.jmp(afl_cp);
        self.buf.bind(afl_cp_done);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        // _em_array_to_list(rdi = Array[A]) -> rax = List[A] (RC-tracked class-1 cons cells!)
        self.buf.bind(self.array_to_list_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(8); // 3 regs(24) + 8 = 32 -> rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // arr (not r13!)
        self.buf.mov_rm_disp32(Reg::R12, Reg::Rbx, 0); // idx = len
        self.buf.mov_imm32(Reg::R13, 0); // list = NULL
        let atl_lp = self.buf.new_label();
        let atl_done = self.buf.new_label();
        self.buf.bind(atl_lp);
        self.buf.test_rr(true, Reg::R12, Reg::R12);
        self.buf.jcc(Cond::E, atl_done);
        self.emit_inline_alloc_block_rc(1);
        self.buf.mov_rm_indexed8(Reg::Rdx, Reg::Rbx, Reg::R12);
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rdx);
        self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::R13);
        self.buf.mov_rr(Reg::R13, Reg::Rax);
        self.buf.sub_r_imm32(Reg::R12, 1);
        self.buf.jmp(atl_lp);
        self.buf.bind(atl_done);
        self.buf.mov_rr(Reg::Rax, Reg::R13);
        self.buf.add_rsp_imm32(8);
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
        self.buf.cmp_rr(Reg::Rsi, Reg::Rcx);
        self.buf.jcc(Cond::Ae, ag_oob); // unsigned >= catches < 0 and >= len
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12); // 2 regs -> rsp%16==0
        self.buf.add_r_imm32(Reg::Rsi, 1);
        self.buf.mov_rm_indexed8(Reg::Rbx, Reg::Rdi, Reg::Rsi); // elem
        self.emit_inline_alloc_block_rc(1); // [rc=1, tag=0, elem] (recycled via slot 1!)
        self.buf.mov_imm32(Reg::Rcx, 0); // Some tag = 0
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
        self.buf.mov_mr_disp32(Reg::Rax, 8, Reg::Rbx);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();
        self.buf.bind(ag_oob);
        self.buf.lea_rip_label(Reg::Rax, option_none);
        self.buf.add_r_imm32(Reg::Rax, 8); // skip immortal rc=0 header
        self.buf.ret();

        // _em_array_set(rdi = Array[A], rsi = i32 index, rdx = value) -> rax = Array[A]
        // O(1) zero-frame in-place update when rc == 1; copy-on-write when shared (rc != 1).
        self.buf.bind(self.array_set_helper);
        self.buf.movsxd(Reg::Rsi, Reg::Rsi);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rdi, 0);
        self.buf.cmp_rr(Reg::Rsi, Reg::Rcx);
        self.buf.jcc(Cond::Ae, self.defect_array_bounds);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rdi, -8); // rc
        let aset_slow = self.buf.new_label();
        self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
        self.buf.jcc(Cond::Ne, aset_slow);
        self.buf.add_r_imm32(Reg::Rsi, 1);
        self.buf.mov_mr_indexed8(Reg::Rdi, Reg::Rsi, Reg::Rdx);
        self.buf.mov_rr(Reg::Rax, Reg::Rdi);
        self.buf.ret();

        self.buf.bind(aset_slow);
        let aset_dec_skip = self.buf.new_label();
        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
        self.buf.jcc(Cond::Le, aset_dec_skip);
        self.buf.sub_r_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rdi, -8, Reg::Rcx);
        self.buf.bind(aset_dec_skip);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // old arr (not r13!)
        self.buf.mov_rr(Reg::R12, Reg::Rsi); // index
        self.buf.mov_rr(Reg::R13, Reg::Rdx); // value
        self.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbx, 0); // len
        self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rdi);
        self.buf.call(self.alloc_array_helper);
        self.buf.mov_rm_disp32(Reg::R8, Reg::Rbp, -32); // len
        self.buf.mov_imm32(Reg::Rcx, 1);
        let aset_cp = self.buf.new_label();
        let aset_cp_done = self.buf.new_label();
        self.buf.bind(aset_cp);
        self.buf.cmp_rr(Reg::Rcx, Reg::R8);
        self.buf.jcc(Cond::G, aset_cp_done);
        self.buf.mov_rm_indexed8(Reg::Rdx, Reg::Rbx, Reg::Rcx);
        self.buf.mov_mr_indexed8(Reg::Rax, Reg::Rcx, Reg::Rdx);
        self.buf.add_r_imm32(Reg::Rcx, 1);
        self.buf.jmp(aset_cp);
        self.buf.bind(aset_cp_done);
        self.buf.mov_rr(Reg::Rcx, Reg::R12);
        self.buf.add_r_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_indexed8(Reg::Rax, Reg::Rcx, Reg::R13);
        self.buf.add_rsp_imm32(24);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        // _em_array_slice(rdi = Array[A], rsi = i32 from, rdx = i32 to) -> rax = Array[A]
        self.buf.bind(self.array_slice_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // arr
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
        self.buf.call(self.alloc_array_helper);
        self.buf.mov_imm32(Reg::Rcx, 0);
        let sl_cp = self.buf.new_label();
        let sl_done = self.buf.new_label();
        self.buf.bind(sl_cp);
        self.buf.cmp_rr(Reg::Rcx, Reg::R13);
        self.buf.jcc(Cond::Ge, sl_done);
        self.buf.mov_rr(Reg::R8, Reg::R12);
        self.buf.add_rr(Reg::R8, Reg::Rcx);
        self.buf.add_r_imm32(Reg::R8, 1);
        self.buf.mov_rm_indexed8(Reg::Rdx, Reg::Rbx, Reg::R8);
        self.buf.mov_rr(Reg::R9, Reg::Rcx);
        self.buf.add_r_imm32(Reg::R9, 1);
        self.buf.mov_mr_indexed8(Reg::Rax, Reg::R9, Reg::Rdx);
        self.buf.add_r_imm32(Reg::Rcx, 1);
        self.buf.jmp(sl_cp);
        self.buf.bind(sl_done);
        self.buf.add_rsp_imm32(24);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        // _em_array_concat(rdi = List[Array[A]]) -> rax = Array[A]
        self.buf.bind(self.array_concat_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12); // 2 regs -> rsp%16==0
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // parts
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
        self.buf.call(self.alloc_array_helper);
        self.buf.mov_rr(Reg::R8, Reg::Rbx); // parts cursor
        self.buf.mov_imm32(Reg::R9, 1); // dst word idx
        let ac_outer = self.buf.new_label();
        let ac_done = self.buf.new_label();
        self.buf.bind(ac_outer);
        self.buf.test_rr(true, Reg::R8, Reg::R8);
        self.buf.jcc(Cond::E, ac_done);
        self.buf.mov_rm_disp32(Reg::R10, Reg::R8, 0); // part arr (not r13!)
        self.buf.mov_rm_disp32(Reg::R11, Reg::R10, 0); // part len
        self.buf.mov_imm32(Reg::Rcx, 1);
        let ac_inner = self.buf.new_label();
        let ac_inner_done = self.buf.new_label();
        self.buf.bind(ac_inner);
        self.buf.cmp_rr(Reg::Rcx, Reg::R11);
        self.buf.jcc(Cond::G, ac_inner_done);
        self.buf.mov_rm_indexed8(Reg::Rdx, Reg::R10, Reg::Rcx);
        self.buf.mov_mr_indexed8(Reg::Rax, Reg::R9, Reg::Rdx);
        self.buf.add_r_imm32(Reg::R9, 1);
        self.buf.add_r_imm32(Reg::Rcx, 1);
        self.buf.jmp(ac_inner);
        self.buf.bind(ac_inner_done);
        self.buf.mov_rm_disp32(Reg::R8, Reg::R8, 8);
        self.buf.jmp(ac_outer);
        self.buf.bind(ac_done);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        // _em_array_map_range(rdi = i32 lo, rsi = i32 hi, rdx = closure_f) -> rax = Array[A]
        // Uses stack slots [rbp-32] (out_arr) and [rbp-40] (i) to preserve global arena R14/R15.
        self.buf.bind(self.array_map_range_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.sub_rsp_imm32(24); // 3 regs(24) + 24 = 48 -> rsp%16==0
        self.buf.movsxd(Reg::Rbx, Reg::Rdi); // lo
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
        self.buf.call(self.alloc_array_helper);
        self.buf.mov_mr_disp32(Reg::Rbp, -32, Reg::Rax); // out_arr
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
        self.buf.mov_rm_disp32(Reg::R8, Reg::Rbp, -32); // out_arr (not r13!)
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

    fn emit_drop_field_action_from_reg(
        &mut self,
        base_reg: Reg,
        off: u32,
        action: super::DropFieldAction,
    ) {
        match action {
            super::DropFieldAction::List(super::ListDropMode::Plain) => {
                self.buf.mov_rm_disp32(Reg::Rax, base_reg, off as i32);
                self.buf.call(self.drop_list_helper);
            }
            super::DropFieldAction::List(super::ListDropMode::BlockElem(c)) => {
                self.buf.mov_rm_disp32(Reg::Rax, base_reg, off as i32);
                self.buf.mov_imm32(Reg::R11, c as u32);
                self.buf.call(self.drop_list_block_helper);
            }
            super::DropFieldAction::List(super::ListDropMode::ListOfList(None)) => {
                self.buf.mov_rm_disp32(Reg::Rax, base_reg, off as i32);
                self.buf.mov_imm64(Reg::R11, u64::MAX);
                self.buf.call(self.drop_list_of_list_helper);
            }
            super::DropFieldAction::List(super::ListDropMode::ListOfList(Some(c))) => {
                self.buf.mov_rm_disp32(Reg::Rax, base_reg, off as i32);
                self.buf.mov_imm32(Reg::R11, c as u32);
                self.buf.call(self.drop_list_of_list_helper);
            }
            super::DropFieldAction::List(super::ListDropMode::DeepElem(elem_ty)) => {
                let drop_lbl = self.deep_drop_labels[&elem_ty];
                self.buf.mov_rm_disp32(Reg::Rdi, base_reg, off as i32);
                self.buf.lea_rip_label(Reg::Rsi, drop_lbl);
                self.buf.call(self.drop_list_fn_helper);
            }
            super::DropFieldAction::DeepType(child_ty) => {
                let drop_lbl = self.deep_drop_labels[&child_ty];
                self.buf.mov_rm_disp32(Reg::Rdi, base_reg, off as i32);
                self.buf.call(drop_lbl);
            }
            super::DropFieldAction::Array(Some(elem_ty)) => {
                let drop_lbl = self.deep_drop_labels[&elem_ty];
                self.buf.mov_rm_disp32(Reg::Rdi, base_reg, off as i32);
                self.buf.lea_rip_label(Reg::Rsi, drop_lbl);
                self.buf.call(self.drop_array_fn_helper);
            }
            super::DropFieldAction::Array(None) => {
                let f_skip = self.buf.new_label();
                let f_dec = self.buf.new_label();
                self.buf.mov_rm_disp32(Reg::Rax, base_reg, off as i32);
                self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                self.buf.jcc(Cond::E, f_skip);
                self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, -8);
                self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
                self.buf.jcc(Cond::Le, f_skip);
                self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
                self.buf.jcc(Cond::Ne, f_dec);
                self.buf.call(self.recycle_array_helper);
                self.buf.jmp(f_skip);
                self.buf.bind(f_dec);
                self.buf.sub_r_imm32(Reg::Rcx, 1);
                self.buf.mov_mr_disp32(Reg::Rax, -8, Reg::Rcx);
                self.buf.bind(f_skip);
            }
            super::DropFieldAction::Block(c) => {
                let f_skip = self.buf.new_label();
                let f_dec = self.buf.new_label();
                self.buf.mov_rm_disp32(Reg::Rax, base_reg, off as i32);
                self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                self.buf.jcc(Cond::E, f_skip);
                self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, -8);
                self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
                self.buf.jcc(Cond::Le, f_skip);
                self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
                self.buf.jcc(Cond::Ne, f_dec);
                self.buf.test_rr(true, Reg::R15, Reg::R15);
                self.buf.jcc(Cond::E, f_skip);
                self.buf.mov_rm_disp32(Reg::Rcx, Reg::R15, (c * 8) as i32);
                self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
                self.buf.mov_mr_disp32(Reg::R15, (c * 8) as i32, Reg::Rax);
                self.buf.jmp(f_skip);
                self.buf.bind(f_dec);
                self.buf.sub_r_imm32(Reg::Rcx, 1);
                self.buf.mov_mr_disp32(Reg::Rax, -8, Reg::Rcx);
                self.buf.bind(f_skip);
            }
        }
    }

    fn emit_deep_drop_helpers(&mut self, needed: &[emela_core::TypeId]) {
        for &ty in needed {
            let lbl = self.deep_drop_labels[&ty];
            let plan = self.deep_drop_plans[&ty].clone();
            self.buf.bind(lbl);
            let fast_ret = self.buf.new_label();
            let dec_only = self.buf.new_label();
            let recycle = self.buf.new_label();
            let pop_ret = self.buf.new_label();
            self.buf.test_rr(true, Reg::Rdi, Reg::Rdi);
            self.buf.jcc(Cond::E, fast_ret);
            self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rdi, -8);
            self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
            self.buf.jcc(Cond::Le, fast_ret);
            self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
            self.buf.jcc(Cond::Ne, dec_only);

            self.buf.push(Reg::Rbp);
            self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
            self.buf.push(Reg::Rbx);
            self.buf.sub_rsp_imm32(8); // 1 reg(8) + 8 = 16 -> rsp%16==0
            self.buf.mov_rr(Reg::Rbx, Reg::Rdi);

            let non_empty: Vec<(usize, Vec<(u32, super::DropFieldAction)>)> = plan
                .variants
                .iter()
                .enumerate()
                .filter(|(_, fs)| !fs.is_empty())
                .map(|(i, fs)| (i, fs.clone()))
                .collect();

            // Emit variant fields with O(1)-stack tail-jump when last RC field is self-recursive.
            let emit_variant_fields = |this: &mut Self,
                                       fs: &[(u32, super::DropFieldAction)],
                                       recycle_lbl: Label,
                                       tail_lbl: Label| {
                if let Some(&(tail_off, super::DropFieldAction::DeepType(t))) = fs.last()
                    && t == ty
                {
                    for &(off, act) in &fs[..fs.len() - 1] {
                        this.emit_drop_field_action_from_reg(Reg::Rbx, off, act);
                    }
                    this.buf.mov_rm_disp32(Reg::Rdi, Reg::Rbx, tail_off as i32);
                    let skip_push = this.buf.new_label();
                    this.buf.test_rr(true, Reg::R15, Reg::R15);
                    this.buf.jcc(Cond::E, skip_push);
                    this.buf
                        .mov_rm_disp32(Reg::Rcx, Reg::R15, (plan.class * 8) as i32);
                    this.buf.mov_mr_disp32(Reg::Rbx, 0, Reg::Rcx);
                    this.buf
                        .mov_mr_disp32(Reg::R15, (plan.class * 8) as i32, Reg::Rbx);
                    this.buf.bind(skip_push);
                    this.buf.add_rsp_imm32(8);
                    this.buf.pop(Reg::Rbx);
                    this.buf.pop(Reg::Rbp);
                    this.buf.jmp(tail_lbl);
                } else {
                    for &(off, act) in fs {
                        this.emit_drop_field_action_from_reg(Reg::Rbx, off, act);
                    }
                    this.buf.jmp(recycle_lbl);
                }
            };

            if plan.is_enum && plan.variants.len() > 1 {
                if !non_empty.is_empty() {
                    self.buf.mov_rm_disp32(Reg::Rax, Reg::Rbx, 0); // tag
                    let var_lbls: Vec<(Label, Vec<(u32, super::DropFieldAction)>)> = non_empty
                        .into_iter()
                        .map(|(v_idx, fs)| {
                            let vl = self.buf.new_label();
                            self.buf.cmp_r_imm32(true, Reg::Rax, v_idx as i32);
                            self.buf.jcc(Cond::E, vl);
                            (vl, fs)
                        })
                        .collect();
                    self.buf.jmp(recycle);
                    for (vl, fs) in var_lbls {
                        self.buf.bind(vl);
                        emit_variant_fields(self, &fs, recycle, lbl);
                    }
                }
            } else if let Some((_, fs)) = non_empty.first() {
                emit_variant_fields(self, fs, recycle, lbl);
            }

            self.buf.bind(recycle);
            self.buf.test_rr(true, Reg::R15, Reg::R15);
            self.buf.jcc(Cond::E, pop_ret);
            self.buf
                .mov_rm_disp32(Reg::Rcx, Reg::R15, (plan.class * 8) as i32);
            self.buf.mov_mr_disp32(Reg::Rbx, 0, Reg::Rcx);
            self.buf
                .mov_mr_disp32(Reg::R15, (plan.class * 8) as i32, Reg::Rbx);
            self.buf.bind(pop_ret);
            self.buf.add_rsp_imm32(8);
            self.buf.pop(Reg::Rbx);
            self.buf.pop(Reg::Rbp);
            self.buf.ret();

            self.buf.bind(dec_only);
            self.buf.sub_r_imm32(Reg::Rcx, 1);
            self.buf.mov_mr_disp32(Reg::Rdi, -8, Reg::Rcx);
            self.buf.bind(fast_ret);
            self.buf.ret();
        }
    }

    fn is_array_var(&self, f: &Function, v: VarId) -> bool {
        matches!(self.m.core.ty(f.vars[v].ty), emela_core::Type::Array(_))
    }

    fn is_list_var(&self, f: &Function, v: VarId) -> bool {
        matches!(self.m.core.ty(f.vars[v].ty), emela_core::Type::List(_))
    }

    fn is_rc_tracked_type(&self, ty: emela_core::TypeId) -> bool {
        matches!(
            self.m.core.ty(ty),
            emela_core::Type::Array(_) | emela_core::Type::List(_)
        ) || super::rc_block_size_class(&self.m.core, ty).is_some()
    }

    fn is_rc_tracked_var(&self, f: &Function, v: VarId) -> bool {
        self.is_rc_tracked_type(f.vars[v].ty)
    }

    fn is_rc_tracked_operand(&self, f: &Function, op: &Operand) -> bool {
        matches!(op, Operand::Var(v) if self.is_rc_tracked_var(f, *v))
    }

    fn emit_rc_dup_reg(&mut self, r: Reg) {
        let tmp = if r == Reg::Rcx { Reg::Rdx } else { Reg::Rcx };
        let skip = self.buf.new_label();
        self.buf.test_rr(true, r, r);
        self.buf.jcc(Cond::E, skip);
        self.buf.mov_rm_disp32(tmp, r, -8);
        self.buf.test_rr(true, tmp, tmp);
        self.buf.jcc(Cond::Le, skip); // rc == 0 (static .rodata) or rc < 0 (sticky-pinned)
        self.buf.add_r_imm32(tmp, 1);
        self.buf.mov_mr_disp32(r, -8, tmp);
        self.buf.bind(skip);
    }

    fn emit_rc_dup_reg_preserve_rcx(&mut self, r: Reg) {
        let tmp = if r == Reg::R11 { Reg::R10 } else { Reg::R11 };
        let skip = self.buf.new_label();
        self.buf.test_rr(true, r, r);
        self.buf.jcc(Cond::E, skip);
        self.buf.mov_rm_disp32(tmp, r, -8);
        self.buf.test_rr(true, tmp, tmp);
        self.buf.jcc(Cond::Le, skip);
        self.buf.add_r_imm32(tmp, 1);
        self.buf.mov_mr_disp32(r, -8, tmp);
        self.buf.bind(skip);
    }

    fn emit_rc_dup(&mut self, f: &Function, ctx: &FnCtx, v: VarId) {
        if !self.is_rc_tracked_var(f, v) {
            return;
        }
        let r = self.gpr_operand(ctx, &Operand::Var(v), Reg::Rax);
        self.emit_rc_dup_reg(r);
    }

    fn emit_rc_drop(&mut self, f: &Function, ctx: &FnCtx, v: VarId) {
        if self.is_list_var(f, v) {
            match super::list_drop_mode(&self.m.core, &self.deep_drop_plans, f.vars[v].ty) {
                super::ListDropMode::Plain => {
                    self.load_var(ctx, v, Reg::Rax);
                    self.buf.call(self.drop_list_helper);
                }
                super::ListDropMode::BlockElem(class) => {
                    self.load_var(ctx, v, Reg::Rax);
                    self.buf.mov_imm32(Reg::R11, class as u32);
                    self.buf.call(self.drop_list_block_helper);
                }
                super::ListDropMode::ListOfList(None) => {
                    self.load_var(ctx, v, Reg::Rax);
                    self.buf.mov_imm64(Reg::R11, u64::MAX);
                    self.buf.call(self.drop_list_of_list_helper);
                }
                super::ListDropMode::ListOfList(Some(class)) => {
                    self.load_var(ctx, v, Reg::Rax);
                    self.buf.mov_imm32(Reg::R11, class as u32);
                    self.buf.call(self.drop_list_of_list_helper);
                }
                super::ListDropMode::DeepElem(elem_ty) => {
                    let drop_lbl = self.deep_drop_labels[&elem_ty];
                    self.load_var(ctx, v, Reg::Rdi);
                    self.buf.lea_rip_label(Reg::Rsi, drop_lbl);
                    self.buf.call(self.drop_list_fn_helper);
                }
            }
            return;
        }
        if self.is_array_var(f, v) {
            if let Some(elem_ty) =
                super::array_deep_elem(&self.m.core, &self.deep_drop_plans, f.vars[v].ty)
            {
                let drop_lbl = self.deep_drop_labels[&elem_ty];
                self.load_var(ctx, v, Reg::Rdi);
                self.buf.lea_rip_label(Reg::Rsi, drop_lbl);
                self.buf.call(self.drop_array_fn_helper);
                return;
            }
            let r = self.gpr_operand(ctx, &Operand::Var(v), Reg::Rax);
            let tmp = if r == Reg::Rcx { Reg::Rdx } else { Reg::Rcx };
            let skip = self.buf.new_label();
            let dec_only = self.buf.new_label();
            self.buf.test_rr(true, r, r);
            self.buf.jcc(Cond::E, skip);
            self.buf.mov_rm_disp32(tmp, r, -8);
            self.buf.test_rr(true, tmp, tmp);
            self.buf.jcc(Cond::Le, skip);
            self.buf.cmp_r_imm32(true, tmp, 1);
            self.buf.jcc(Cond::Ne, dec_only);
            if r != Reg::Rax {
                self.buf.mov_rr(Reg::Rax, r);
            }
            self.buf.call(self.recycle_array_helper);
            self.buf.jmp(skip);
            self.buf.bind(dec_only);
            self.buf.sub_r_imm32(tmp, 1);
            self.buf.mov_mr_disp32(r, -8, tmp);
            self.buf.bind(skip);
            return;
        }
        let Some(class) = super::rc_block_size_class(&self.m.core, f.vars[v].ty) else {
            return;
        };
        let shallow_fields =
            super::shallow_rc_fields(&self.m.core, &self.deep_drop_plans, f.vars[v].ty);
        if shallow_fields.is_none()
            && let Some(&drop_lbl) = self.deep_drop_labels.get(&f.vars[v].ty)
        {
            self.load_var(ctx, v, Reg::Rdi);
            self.buf.call(drop_lbl);
            return;
        }
        let r = self.gpr_operand(ctx, &Operand::Var(v), Reg::Rax);
        let tmp = if r == Reg::Rcx { Reg::Rdx } else { Reg::Rcx };
        let skip = self.buf.new_label();
        let dec_only = self.buf.new_label();
        self.buf.test_rr(true, r, r);
        self.buf.jcc(Cond::E, skip);
        self.buf.mov_rm_disp32(tmp, r, -8);
        self.buf.test_rr(true, tmp, tmp);
        self.buf.jcc(Cond::Le, skip); // rc == 0 (static .rodata) or rc < 0 (sticky-pinned)
        self.buf.cmp_r_imm32(true, tmp, 1);
        self.buf.jcc(Cond::Ne, dec_only);
        // Last reference (rc == 1): drop any shallow RC fields first, then recycle block!
        let mut obj_r = r;
        if let Some(fields) = &shallow_fields
            && !fields.is_empty()
        {
            self.buf.push(r);
            self.emit_drop_shallow_fields_on_stack(fields);
            self.buf.pop(Reg::Rax);
            obj_r = Reg::Rax;
        }
        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, skip);
        let fl_tmp = if obj_r == Reg::Rcx {
            Reg::Rdx
        } else {
            Reg::Rcx
        };
        self.buf.mov_rm_disp32(fl_tmp, Reg::R15, (class * 8) as i32);
        self.buf.mov_mr_disp32(obj_r, 0, fl_tmp);
        self.buf.mov_mr_disp32(Reg::R15, (class * 8) as i32, obj_r);
        self.buf.jmp(skip);
        self.buf.bind(dec_only);
        self.buf.sub_r_imm32(tmp, 1);
        self.buf.mov_mr_disp32(r, -8, tmp);
        self.buf.bind(skip);
    }

    /// Drops 1-level RC fields of the object saved at `[rsp]` (leaf-safe; only clobbers rax/rcx/rdx/r11).
    fn emit_drop_shallow_fields_on_stack(&mut self, fields: &[(u32, super::ShallowDropField)]) {
        for &(off, kind) in fields {
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0);
            self.buf.mov_rm_disp32(Reg::Rax, Reg::Rax, off as i32);
            match kind {
                super::ShallowDropField::List(super::ListDropMode::Plain) => {
                    self.buf.call(self.drop_list_helper);
                }
                super::ShallowDropField::List(super::ListDropMode::BlockElem(c)) => {
                    self.buf.mov_imm32(Reg::R11, c as u32);
                    self.buf.call(self.drop_list_block_helper);
                }
                super::ShallowDropField::List(super::ListDropMode::ListOfList(None)) => {
                    self.buf.mov_imm64(Reg::R11, u64::MAX);
                    self.buf.call(self.drop_list_of_list_helper);
                }
                super::ShallowDropField::List(super::ListDropMode::ListOfList(Some(c))) => {
                    self.buf.mov_imm32(Reg::R11, c as u32);
                    self.buf.call(self.drop_list_of_list_helper);
                }
                super::ShallowDropField::List(super::ListDropMode::DeepElem(_)) => {
                    unreachable!("DeepElem lists are handled via deep_drop_plans, never shallow")
                }
                super::ShallowDropField::Array => {
                    let f_skip = self.buf.new_label();
                    let f_dec = self.buf.new_label();
                    self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                    self.buf.jcc(Cond::E, f_skip);
                    self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, -8);
                    self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
                    self.buf.jcc(Cond::Le, f_skip);
                    self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
                    self.buf.jcc(Cond::Ne, f_dec);
                    self.buf.call(self.recycle_array_helper);
                    self.buf.jmp(f_skip);
                    self.buf.bind(f_dec);
                    self.buf.sub_r_imm32(Reg::Rcx, 1);
                    self.buf.mov_mr_disp32(Reg::Rax, -8, Reg::Rcx);
                    self.buf.bind(f_skip);
                }
                super::ShallowDropField::Block(c) => {
                    let f_skip = self.buf.new_label();
                    let f_dec = self.buf.new_label();
                    self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                    self.buf.jcc(Cond::E, f_skip);
                    self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, -8);
                    self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
                    self.buf.jcc(Cond::Le, f_skip);
                    self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
                    self.buf.jcc(Cond::Ne, f_dec);
                    self.buf.test_rr(true, Reg::R15, Reg::R15);
                    self.buf.jcc(Cond::E, f_skip);
                    self.buf.mov_rm_disp32(Reg::Rcx, Reg::R15, (c * 8) as i32);
                    self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
                    self.buf.mov_mr_disp32(Reg::R15, (c * 8) as i32, Reg::Rax);
                    self.buf.jmp(f_skip);
                    self.buf.bind(f_dec);
                    self.buf.sub_r_imm32(Reg::Rcx, 1);
                    self.buf.mov_mr_disp32(Reg::Rax, -8, Reg::Rcx);
                    self.buf.bind(f_skip);
                }
            }
        }
    }

    fn emit_pin_rc_shared_reg(&mut self, reg: Reg) {
        let tmp = if reg == Reg::Rcx { Reg::R11 } else { Reg::Rcx };
        let skip = self.buf.new_label();
        self.buf.test_rr(true, reg, reg);
        self.buf.jcc(Cond::E, skip);
        self.buf.mov_rm_disp32(tmp, reg, -8);
        self.buf.test_rr(true, tmp, tmp);
        self.buf.jcc(Cond::Le, skip); // rc == 0 (.rodata) or already sticky-pinned (< 0)
        self.buf.mov_imm64(tmp, 0x8000_0000_0000_0000u64); // i64::MIN: never erodes!
        self.buf.mov_mr_disp32(reg, -8, tmp);
        self.buf.bind(skip);
    }

    /// Allocates a `DropKind::Block` object of `size_class` into `rax` with `[rax - 8] = 1`:
    /// pops the L1-hot LIFO free-list `[r15 + class*8]` first, falling back to inline bump alloc!
    fn emit_inline_alloc_block_rc(&mut self, class: usize) {
        let bump_lbl = self.buf.new_label();
        let done_lbl = self.buf.new_label();
        let total_bytes = ((class + 2) * 8) as u32; // +8B for rc header at [ptr - 8]
        self.buf.test_rr(true, Reg::R15, Reg::R15);
        self.buf.jcc(Cond::E, bump_lbl);
        self.buf
            .mov_rm_disp32(Reg::Rax, Reg::R15, (class * 8) as i32);
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::E, bump_lbl);
        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, 0);
        self.buf
            .mov_mr_disp32(Reg::R15, (class * 8) as i32, Reg::Rcx);
        self.buf.mov_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rax, -8, Reg::Rcx);
        self.buf.jmp(done_lbl);

        self.buf.bind(bump_lbl);
        self.emit_inline_alloc(total_bytes);
        self.buf.mov_imm32(Reg::Rcx, 1);
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
        self.buf.add_r_imm32(Reg::Rax, 8);
        self.buf.bind(done_lbl);
    }

    fn emit_inline_alloc(&mut self, bytes: u32) {
        // Fast path (4 executed insns, zero `call`/`ret`): bump `r14` against `r15`, result in `rax`!
        let aligned = (bytes + 7) & !7;
        let slow_lbl = self.buf.new_label();
        let done_lbl = self.buf.new_label();
        self.buf.lea_rm_disp32(Reg::Rcx, Reg::R14, aligned as i32);
        self.buf.cmp_rr(Reg::Rcx, Reg::R15);
        self.buf.jcc(Cond::A, slow_lbl);
        self.buf.mov_rr(Reg::Rax, Reg::R14);
        self.buf.mov_rr(Reg::R14, Reg::Rcx);
        self.buf.jmp(done_lbl);
        self.buf.bind(slow_lbl);
        self.buf.mov_imm32(Reg::Rdi, aligned);
        self.buf.call(self.alloc_helper);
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
        self.buf.mov_imm32(Reg::Rdx, 0);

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
        if f.suspends {
            self.errors.push(AsmError::new(
                AsmErrorKind::Unsupported,
                format!(
                    "function `{}` suspends, which target `asm` does not support yet",
                    f.name
                ),
            ));
            return;
        }

        // Score variables with loop-invariant boost and coalesce loop-recur temporaries.
        let mut def_depth = FxHashMap::default();
        let mut scores = FxHashMap::default();
        let mut use_counts = FxHashMap::default();
        for &p in &f.params {
            def_depth.insert(p, 0);
            *scores.entry(p).or_insert(0) += 4;
        }
        super::analyze_seq(f, body, 0, &mut def_depth, &mut scores, &mut use_counts);

        if let Some(tco) = super::match_additive_tail_rec(f, fn_id, &use_counts) {
            self.emit_additive_tail_rec(fn_id, f, &tco, use_counts);
            return;
        }

        let if_conv_prot = super::collect_if_conv_protection(f, body, &use_counts);
        let mut coalesced = FxHashMap::default();
        super::collect_loop_coalescing(
            f,
            body,
            &use_counts,
            &if_conv_prot.no_coalesce_seqs,
            &mut coalesced,
        );
        if let Some(fb) = &fused_builder {
            coalesced.retain(|_, &mut lv| lv != fb.iv);
        }
        let is_leaf = !super::fn_has_calls(&self.m.core, &self.deep_drop_plans, f, body);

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
        if !is_leaf {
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
        // Keep `rsp` 16-byte aligned after `push rbp` + `sub rsp, frame_size` + `saved_gprs`:
        // After `push rbp`, `rsp % 16 == 0`. Total bytes below `rbp` = `frame_size + saved_gprs.len()*8`
        // must be a multiple of 16!
        let spill_bytes = (next_off - 8) as usize;
        let saved_bytes = saved_gprs.len() * 8;
        let total_below_rbp = (spill_bytes + saved_bytes + 15) & !15;
        let frame_size = (total_below_rbp - saved_bytes) as u32;
        let epilogue = self.buf.new_label();
        let mut ctx = FnCtx {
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
        };

        // Prologue: push rbp; mov rbp, rsp; sub rsp, frame_size; push saved_gprs (keeps rsp%16==0!)
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        if ctx.frame_size > 0 {
            self.buf.sub_rsp_imm32(ctx.frame_size);
        }
        for &reg in &ctx.saved_gprs {
            self.buf.push(reg);
        }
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

        self.buf.bind(ctx.epilogue);
        for &reg in ctx.saved_gprs.iter().rev() {
            self.buf.pop(reg);
        }
        self.buf.mov_rr(Reg::Rsp, Reg::Rbp);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();
    }

    fn store_var(&mut self, ctx: &FnCtx, var: VarId, reg: Reg) {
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

    fn load_var(&mut self, ctx: &FnCtx, var: VarId, reg: Reg) {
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

    fn gpr_operand(&mut self, ctx: &FnCtx, op: &Operand, fallback: Reg) -> Reg {
        if let Operand::Var(v) = op
            && let Some(&r) = ctx.gprs.get(v)
        {
            return r;
        }
        self.load_operand(ctx, op, fallback);
        fallback
    }

    fn load_operand(&mut self, ctx: &FnCtx, op: &Operand, reg: Reg) {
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
            if let Some((cid, call_args, arr_dst, consumed)) =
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
                idx += consumed;
                continue;
            }
            // 1a. Branchless Diamond `Recur` if-conversion (x86_64 `CMOV` + SSE2 `cmpsd` blend):
            if let Some((hdr_lbl, loop_vars)) = ctx.loops.last().cloned()
                && let Some(plan) =
                    super::match_if_conv_recur(f, stmts, idx, &ctx.use_counts, &loop_vars)
                && self.can_emit_if_conv_recur_x64(f, &plan, &loop_vars)
            {
                self.emit_if_conv_recur(f, ctx, &plan, &loop_vars, hdr_lbl);
                return;
            }
            // 1a. Perceus dynamic FBIP reuse: `Drop(old_v) ... pure scalar/field stmts ... Make(d)`
            // of the same `block_rc_size_class` -> reuse `old_v` directly in-place when `rc == 1`!
            if let Some(plan) = super::match_dynamic_perceus_reuse(&self.m.core, f, stmts, idx) {
                for &mid_sid in &stmts[idx + 1..plan.make_idx] {
                    self.emit_stmt(f, ctx, mid_sid);
                }
                let slow_alloc = self.buf.new_label();
                let init_fields = self.buf.new_label();
                self.load_var(ctx, plan.old_v, Reg::R11);
                self.buf.test_rr(true, Reg::R11, Reg::R11);
                self.buf.jcc(Cond::E, slow_alloc);
                self.buf.mov_rm_disp32(Reg::Rcx, Reg::R11, -8);
                self.buf.cmp_r_imm32(true, Reg::Rcx, 1);
                self.buf.jcc(Cond::E, init_fields);
                self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
                self.buf.jcc(Cond::Le, slow_alloc);
                self.buf.sub_r_imm32(Reg::Rcx, 1);
                self.buf.mov_mr_disp32(Reg::R11, -8, Reg::Rcx);
                self.buf.bind(slow_alloc);
                self.emit_inline_alloc_block_rc(plan.class);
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
            // 1b. Branchless Value-producing `If` if-conversion (x86_64 `CMOV` + SSE2 blend):
            if let Some(val_if) = super::match_if_conv_value(f, stmts, idx, &ctx.use_counts) {
                self.emit_if_conv_value(f, ctx, &val_if);
                idx += 2;
                continue;
            }
            // Fused integer or IEEE-754 F64 compare-and-branch:
            // `let c = a <cmp> b; if c { then } else { else_ }`
            if idx + 1 < stmts.len()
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
                self.buf.mov_imm32(Reg::Rdx, 0);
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
            Term::Unwind | Term::Unreachable => {
                self.buf.mov_imm32(Reg::Rdi, 101);
                self.buf.call(self.exit_helper);
            }
            Term::Fail(op) => {
                self.load_operand(ctx, op, Reg::Rdx);
                self.buf.mov_imm32(Reg::Rax, 0);
                self.buf.jmp(ctx.epilogue);
            }
            Term::Defect(op, _) => {
                self.load_operand(ctx, op, Reg::Rdi);
                self.buf.jmp(self.defect_str_helper);
            }
        }
    }

    fn emit_seq(&mut self, f: &Function, ctx: &mut FnCtx, seq_id: SeqId, yield_dst: Option<VarId>) {
        self.emit_seq_stmts(f, ctx, seq_id);
        self.emit_term(f, ctx, seq_id, yield_dst);
    }

    fn emit_stmt(&mut self, f: &Function, ctx: &mut FnCtx, sid: emela_lir::StmtId) {
        let stmt = &f.stmts[sid];
        match stmt {
            Stmt::Let {
                dst,
                value,
                on_suspend,
                ..
            } => {
                if on_suspend.is_some() {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Unsupported,
                        format!(
                            "suspension in `{}` is not supported on target `asm` yet",
                            f.name
                        ),
                    ));
                    return;
                }
                let reuse_var = f.reuse.get(&sid).copied();
                self.emit_value(f, ctx, *dst, value, reuse_var);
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
                    // Allocate power-of-2 pooled array once (`[rc=1, len=n, elems...]`)!
                    self.load_operand(ctx, &fb.limit, Reg::Rdi);
                    self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                    self.buf.mov_imm32(Reg::Rcx, 0);
                    self.buf.test_rr(true, Reg::Rdi, Reg::Rdi);
                    self.buf.cmov_rr(true, Cond::L, Reg::Rdi, Reg::Rcx);
                    self.buf.call(self.alloc_array_helper);
                    self.store_var(ctx, fb.acc, Reg::Rax);
                }
                if let Some(gl) = super::match_guarded_array_loop(f, vars, *body, &ctx.use_counts) {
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
                } else if let Some(cl) = super::match_canonical_loop(f, *body, &ctx.use_counts) {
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
                } else if let Some(bl) =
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
                } else if let Some(bt) = super::match_branching_tail_loop(f, *body, &ctx.use_counts)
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
            Stmt::Dup(v) => self.emit_rc_dup(f, ctx, *v),
            Stmt::Drop(v) => self.emit_rc_drop(f, ctx, *v),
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

    fn emit_value(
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
            Value::Call {
                callee,
                args,
                on_fail,
                ..
            } => {
                let mut did_call = false;
                match callee {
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
                        did_call = true;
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
                        did_call = true;
                    }
                    Callee::Op { .. } => {
                        self.errors.push(AsmError::new(
                            AsmErrorKind::Unsupported,
                            format!(
                                "effect call in `{}` is not supported on target `asm` yet",
                                f.name
                            ),
                        ));
                    }
                }
                if did_call {
                    if let Some(fail_edge) = on_fail {
                        match fail_edge {
                            emela_lir::OnFail::Handle { error, body } => {
                                let ok_lbl = self.buf.new_label();
                                self.buf.test_rr(true, Reg::Rdx, Reg::Rdx);
                                self.buf.jcc(Cond::E, ok_lbl);
                                self.store_var(ctx, *error, Reg::Rdx);
                                self.emit_seq(f, ctx, *body, None);
                                self.buf.bind(ok_lbl);
                            }
                            emela_lir::OnFail::Break(_) | emela_lir::OnFail::Propagate => {
                                self.errors.push(AsmError::new(
                                    AsmErrorKind::Internal,
                                    format!("unlowered Flow IR failure edge in `{}`", f.name),
                                ));
                            }
                        }
                    }
                    if let Some(d) = dst {
                        self.store_var(ctx, d, Reg::Rax);
                    }
                }
            }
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
                RuntimeOp::Defect | RuntimeOp::DefectAt => {
                    if let Some(arg) = args.first() {
                        self.load_operand(ctx, arg, Reg::Rdi);
                        self.buf.jmp(self.defect_str_helper);
                    }
                }
                RuntimeOp::ShowString => {
                    if let (Some(d), Some(arg)) = (dst, args.first()) {
                        let q = self.intern_string("\"");
                        self.buf.lea_rip_label(Reg::Rdi, q);
                        self.load_operand(ctx, arg, Reg::Rsi);
                        self.buf.call(self.concat2_helper);
                        self.buf.mov_rr(Reg::Rdi, Reg::Rax);
                        self.buf.lea_rip_label(Reg::Rsi, q);
                        self.buf.call(self.concat2_helper);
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
                            // One-shot N-part concatenation: single allocation + single copy pass!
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
                            self.store_var(ctx, d, Reg::Rax);
                        }
                    }
                }
                RuntimeOp::Retire
                | RuntimeOp::DefectTake
                | RuntimeOp::DefectResume
                | RuntimeOp::Hold
                | RuntimeOp::Unhold
                | RuntimeOp::Yield
                | RuntimeOp::YieldPerform => {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Unsupported,
                        format!(
                            "runtime operation `{}` in `{}` is not supported on target `asm` yet",
                            op.name(),
                            f.name
                        ),
                    ));
                }
            },
            Value::Builtin { op, args } => self.emit_builtin(f, ctx, dst, *op, args),
            Value::Make { ctor, args } => {
                if let Some(d) = dst {
                    if f.vars[d].repr != Repr::Ref {
                        // Unit-only enum: immediate integer tag.
                        self.buf.mov_imm64(Reg::Rax, ctor.variant as u64);
                        self.store_var(ctx, d, Reg::Rax);
                    } else {
                        // Heap enum/record object: [u64 tag, field_0, field_1, ...]
                        let shallow = super::shallow_rc_fields(
                            &self.m.core,
                            &self.deep_drop_plans,
                            f.vars[d].ty,
                        );
                        let has_deep = self.deep_drop_plans.contains_key(&f.vars[d].ty);
                        if let Some(old_v) = reuse_var {
                            // Perceus static constructor reuse (`LirRules::reuse`)!
                            debug_assert_eq!(f.vars[old_v].ty, f.vars[d].ty);
                            self.load_var(ctx, old_v, Reg::Rax);
                            if let Some(old_fields) = super::shallow_rc_fields(
                                &self.m.core,
                                &self.deep_drop_plans,
                                f.vars[old_v].ty,
                            ) && !old_fields.is_empty()
                            {
                                self.buf.push(Reg::Rax);
                                self.emit_drop_shallow_fields_on_stack(&old_fields);
                                self.buf.pop(Reg::Rax);
                            } else if let Some(plan) = self.deep_drop_plans.get(&f.vars[old_v].ty)
                                && let Some(v_fields) = plan.variants.get(ctor.variant)
                                && !v_fields.is_empty()
                            {
                                let v_fields = v_fields.clone();
                                self.buf.push(Reg::Rax);
                                self.buf.sub_rsp_imm32(8); // keep rsp%16==0 for deep drop calls
                                for (off, act) in v_fields {
                                    self.buf.mov_rm_disp32(Reg::Rax, Reg::Rsp, 8);
                                    self.emit_drop_field_action_from_reg(Reg::Rax, off, act);
                                }
                                self.buf.add_rsp_imm32(8);
                                self.buf.pop(Reg::Rax);
                            }
                        } else if let Some(class) =
                            super::rc_block_size_class(&self.m.core, f.vars[d].ty)
                        {
                            self.emit_inline_alloc_block_rc(class);
                        } else {
                            let bytes = ((1 + args.len()) * 8) as u32;
                            self.emit_inline_alloc(bytes);
                        }
                        self.store_var(ctx, d, Reg::Rax);
                        let tag_word = if self.m.core.enums[ctor.enum_id].error {
                            ((u32::from(ctor.enum_id.into_raw()) as u64) << 32)
                                | (ctor.variant as u64)
                        } else {
                            ctor.variant as u64
                        };
                        self.buf.mov_imm64(Reg::Rcx, tag_word);
                        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
                        let pin_fields = shallow.is_none() && !has_deep;
                        for (i, arg) in args.iter().enumerate() {
                            if pin_fields && self.is_rc_tracked_operand(f, arg) {
                                self.load_operand(ctx, arg, Reg::Rax);
                                self.emit_pin_rc_shared_reg(Reg::Rax);
                                let obj_r = self.gpr_operand(ctx, &Operand::Var(d), Reg::Rcx);
                                self.buf
                                    .mov_mr_disp32(obj_r, ((i + 1) * 8) as i32, Reg::Rax);
                            } else {
                                let ar = self.gpr_operand(ctx, arg, Reg::Rax);
                                let obj_r = self.gpr_operand(ctx, &Operand::Var(d), Reg::Rcx);
                                self.buf.mov_mr_disp32(obj_r, ((i + 1) * 8) as i32, ar);
                            }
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
                        self.buf.mov_rr32(Reg::Rax, Reg::Rax);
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
                        if let Some(class) = super::rc_block_size_class(&self.m.core, f.vars[d].ty)
                        {
                            self.emit_inline_alloc_block_rc(class);
                        } else {
                            let bytes = (elems.len() * 8) as u32;
                            self.emit_inline_alloc(bytes);
                        }
                        self.store_var(ctx, d, Reg::Rax);
                        let pin_fields = super::shallow_rc_fields(
                            &self.m.core,
                            &self.deep_drop_plans,
                            f.vars[d].ty,
                        )
                        .is_none()
                            && !self.deep_drop_plans.contains_key(&f.vars[d].ty);
                        for (i, elem) in elems.iter().enumerate() {
                            self.load_operand(ctx, elem, Reg::Rax);
                            if pin_fields && self.is_rc_tracked_operand(f, elem) {
                                self.emit_pin_rc_shared_reg(Reg::Rax);
                            }
                            let obj_r = self.gpr_operand(ctx, &Operand::Var(d), Reg::Rcx);
                            self.buf.mov_mr_disp32(obj_r, (i * 8) as i32, Reg::Rax);
                        }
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
                        if !matches!(
                            super::list_drop_mode(
                                &self.m.core,
                                &self.deep_drop_plans,
                                f.vars[d].ty
                            ),
                            super::ListDropMode::DeepElem(_)
                        ) && self.is_rc_tracked_operand(f, &elems[0])
                        {
                            self.emit_pin_rc_shared_reg(Reg::Rax);
                        }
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
                    self.store_var(ctx, d, Reg::Rax);
                    let pin_elems = matches!(
                        super::list_drop_mode(&self.m.core, &self.deep_drop_plans, f.vars[d].ty),
                        super::ListDropMode::Plain
                    );
                    for elem in elems.iter().rev() {
                        self.emit_inline_alloc_block_rc(1);
                        self.buf.mov_rr(Reg::R11, Reg::Rax);
                        self.load_operand(ctx, elem, Reg::Rax);
                        if pin_elems && self.is_rc_tracked_operand(f, elem) {
                            self.emit_pin_rc_shared_reg(Reg::Rax);
                        }
                        self.load_var(ctx, d, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::R11, 0, Reg::Rax);
                        self.buf.mov_mr_disp32(Reg::R11, 8, Reg::Rcx);
                        self.store_var(ctx, d, Reg::R11);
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
                    self.buf.call(self.alloc_helper);
                    self.store_var(ctx, d, Reg::Rax);
                    let fn_lbl = self.fn_labels[function];
                    self.buf.lea_rip_label(Reg::Rcx, fn_lbl);
                    self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
                    for (i, &cap) in captures.iter().enumerate() {
                        self.load_var(ctx, cap, Reg::Rax);
                        if self.is_rc_tracked_var(f, cap) {
                            self.emit_pin_rc_shared_reg(Reg::Rax);
                        }
                        self.load_var(ctx, d, Reg::Rcx);
                        self.buf
                            .mov_mr_disp32(Reg::Rcx, ((i + 1) * 8) as i32, Reg::Rax);
                    }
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
            Value::IsError { error, enum_id } => {
                if let Some(d) = dst {
                    self.load_var(ctx, *error, Reg::Rax);
                    self.buf.mov_rm_disp32(Reg::Rax, Reg::Rax, 0);
                    self.buf.shr_imm(true, Reg::Rax, 32);
                    self.buf
                        .cmp_r_imm32(false, Reg::Rax, u32::from(enum_id.into_raw()) as i32);
                    let d_reg = Self::gpr_dst(ctx, Some(d), Reg::Rax);
                    self.buf.setcc_bool(Cond::E, d_reg);
                    self.finish_gpr_dst(ctx, Some(d), d_reg);
                }
            }
            Value::AsError { error, .. } => {
                if let Some(d) = dst {
                    let r = self.gpr_operand(ctx, &Operand::Var(*error), Reg::Rax);
                    self.finish_gpr_dst(ctx, Some(d), r);
                }
            }
            Value::FnRef(_)
            | Value::Closure(_)
            | Value::EvLookup { .. }
            | Value::EvExtend { .. }
            | Value::Handler { .. }
            | Value::Fiber { .. } => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    format!(
                        "effect construct in `{}` is not supported on target `asm` yet",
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
            self.errors.push(AsmError::new(
                AsmErrorKind::Unsupported,
                "string primitive comparison is not supported on target `asm` yet",
            ));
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
            PrimOp::Rem | PrimOp::Not => {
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
                self.buf.cmp_r_imm32(false, Reg::Rcx, 0);
                self.buf.jcc(Cond::L, self.defect_shift);
                let clamped = self.buf.new_label();
                let done = self.buf.new_label();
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
                self.buf.jcc(Cond::Ne, self.defect_float_range);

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
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.array_from_list_helper);
                if let Some(d) = dst {
                    if super::array_deep_elem(&self.m.core, &self.deep_drop_plans, f.vars[d].ty)
                        .is_some()
                    {
                        self.buf.mov_rm_disp32(Reg::R11, Reg::Rax, 0); // len
                        self.buf.mov_imm32(Reg::Rdx, 1);
                        let dup_lp = self.buf.new_label();
                        let dup_done = self.buf.new_label();
                        self.buf.bind(dup_lp);
                        self.buf.cmp_rr(Reg::Rdx, Reg::R11);
                        self.buf.jcc(Cond::G, dup_done);
                        self.buf.mov_rm_indexed8(Reg::Rsi, Reg::Rax, Reg::Rdx);
                        self.emit_rc_dup_reg(Reg::Rsi);
                        self.buf.add_r_imm32(Reg::Rdx, 1);
                        self.buf.jmp(dup_lp);
                        self.buf.bind(dup_done);
                    } else if let emela_core::Type::Array(inner) = self.m.core.ty(f.vars[d].ty)
                        && self.is_rc_tracked_type(*inner)
                    {
                        // Uses R11 (len), Rdx (idx), Rsi (elem), Rcx (scratch) — never touches R8..R10!
                        self.buf.mov_rm_disp32(Reg::R11, Reg::Rax, 0); // len
                        self.buf.mov_imm32(Reg::Rdx, 1);
                        let pin_lp = self.buf.new_label();
                        let pin_done = self.buf.new_label();
                        self.buf.bind(pin_lp);
                        self.buf.cmp_rr(Reg::Rdx, Reg::R11);
                        self.buf.jcc(Cond::G, pin_done);
                        self.buf.mov_rm_indexed8(Reg::Rsi, Reg::Rax, Reg::Rdx);
                        self.emit_pin_rc_shared_reg(Reg::Rsi);
                        self.buf.add_r_imm32(Reg::Rdx, 1);
                        self.buf.jmp(pin_lp);
                        self.buf.bind(pin_done);
                    }
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArrayToList => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.array_to_list_helper);
                if let Some(d) = dst {
                    if matches!(
                        super::list_drop_mode(&self.m.core, &self.deep_drop_plans, f.vars[d].ty),
                        super::ListDropMode::DeepElem(_)
                    ) {
                        self.buf.mov_rr(Reg::R11, Reg::Rax);
                        let dl_lp = self.buf.new_label();
                        let dl_done = self.buf.new_label();
                        self.buf.bind(dl_lp);
                        self.buf.test_rr(true, Reg::R11, Reg::R11);
                        self.buf.jcc(Cond::E, dl_done);
                        self.buf.mov_rm_disp32(Reg::Rsi, Reg::R11, 0);
                        self.emit_rc_dup_reg(Reg::Rsi);
                        self.buf.mov_rm_disp32(Reg::R11, Reg::R11, 8);
                        self.buf.jmp(dl_lp);
                        self.buf.bind(dl_done);
                    }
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
                    if let Operand::Var(arr_v) = &args[0]
                        && super::array_deep_elem(
                            &self.m.core,
                            &self.deep_drop_plans,
                            f.vars[*arr_v].ty,
                        )
                        .is_some()
                    {
                        let ag_none = self.buf.new_label();
                        self.buf.mov_rm_disp32(Reg::Rcx, Reg::Rax, 0);
                        self.buf.test_rr(true, Reg::Rcx, Reg::Rcx);
                        self.buf.jcc(Cond::Ne, ag_none);
                        self.buf.mov_rm_disp32(Reg::Rsi, Reg::Rax, 8);
                        self.emit_rc_dup_reg(Reg::Rsi);
                        self.buf.bind(ag_none);
                    }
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
                        if super::array_deep_elem(
                            &self.m.core,
                            &self.deep_drop_plans,
                            f.vars[*arr_v].ty,
                        )
                        .is_some()
                        {
                            self.emit_rc_dup_reg(out);
                        }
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
                    if let Operand::Var(arr_v) = &args[0]
                        && super::array_deep_elem(
                            &self.m.core,
                            &self.deep_drop_plans,
                            f.vars[*arr_v].ty,
                        )
                        .is_some()
                    {
                        self.emit_rc_dup_reg(out);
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
                    if let Operand::Var(arr_v) = &args[0]
                        && super::array_deep_elem(
                            &self.m.core,
                            &self.deep_drop_plans,
                            f.vars[*arr_v].ty,
                        )
                        .is_some()
                    {
                        self.emit_rc_dup_reg(out);
                    }
                    self.finish_gpr_dst(ctx, dst, out);
                }
            }
            Builtin::ArraySet => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.load_operand(ctx, &args[2], Reg::Rdx);
                if let Operand::Var(arr_v) = &args[0]
                    && let Some(elem_ty) = super::array_deep_elem(
                        &self.m.core,
                        &self.deep_drop_plans,
                        f.vars[*arr_v].ty,
                    )
                {
                    let drop_lbl = self.deep_drop_labels[&elem_ty];
                    self.buf.lea_rip_label(Reg::Rcx, drop_lbl);
                    self.buf.call(self.array_set_rc_helper);
                } else {
                    if self.is_rc_tracked_operand(f, &args[2]) {
                        self.emit_pin_rc_shared_reg(Reg::Rdx);
                    }
                    self.buf.call(self.array_set_helper);
                }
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
                    if super::array_deep_elem(&self.m.core, &self.deep_drop_plans, f.vars[d].ty)
                        .is_some()
                    {
                        self.buf.mov_rm_disp32(Reg::R11, Reg::Rax, 0);
                        self.buf.mov_imm32(Reg::Rdx, 1);
                        let dup_lp = self.buf.new_label();
                        let dup_done = self.buf.new_label();
                        self.buf.bind(dup_lp);
                        self.buf.cmp_rr(Reg::Rdx, Reg::R11);
                        self.buf.jcc(Cond::G, dup_done);
                        self.buf.mov_rm_indexed8(Reg::Rsi, Reg::Rax, Reg::Rdx);
                        self.emit_rc_dup_reg(Reg::Rsi);
                        self.buf.add_r_imm32(Reg::Rdx, 1);
                        self.buf.jmp(dup_lp);
                        self.buf.bind(dup_done);
                    }
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArrayConcat => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.array_concat_helper);
                if let Some(d) = dst {
                    if super::array_deep_elem(&self.m.core, &self.deep_drop_plans, f.vars[d].ty)
                        .is_some()
                    {
                        self.buf.mov_rm_disp32(Reg::R11, Reg::Rax, 0);
                        self.buf.mov_imm32(Reg::Rdx, 1);
                        let dup_lp = self.buf.new_label();
                        let dup_done = self.buf.new_label();
                        self.buf.bind(dup_lp);
                        self.buf.cmp_rr(Reg::Rdx, Reg::R11);
                        self.buf.jcc(Cond::G, dup_done);
                        self.buf.mov_rm_indexed8(Reg::Rsi, Reg::Rax, Reg::Rdx);
                        self.emit_rc_dup_reg(Reg::Rsi);
                        self.buf.add_r_imm32(Reg::Rdx, 1);
                        self.buf.jmp(dup_lp);
                        self.buf.bind(dup_done);
                    }
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::ArrayMapRange => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.load_operand(ctx, &args[1], Reg::Rsi);
                self.load_operand(ctx, &args[2], Reg::Rdx);
                self.buf.call(self.array_map_range_helper);
                if let Some(d) = dst {
                    if super::array_deep_elem(&self.m.core, &self.deep_drop_plans, f.vars[d].ty)
                        .is_none()
                        && let emela_core::Type::Array(inner) = self.m.core.ty(f.vars[d].ty)
                        && self.is_rc_tracked_type(*inner)
                    {
                        self.buf.mov_rm_disp32(Reg::Rdx, Reg::Rax, 0); // len
                        self.buf.mov_imm32(Reg::Rsi, 1);
                        let pin_lp = self.buf.new_label();
                        let pin_done = self.buf.new_label();
                        self.buf.bind(pin_lp);
                        self.buf.cmp_rr(Reg::Rsi, Reg::Rdx);
                        self.buf.jcc(Cond::G, pin_done);
                        self.buf.mov_rm_indexed8(Reg::Rdi, Reg::Rax, Reg::Rsi);
                        self.emit_pin_rc_shared_reg(Reg::Rdi);
                        self.buf.add_r_imm32(Reg::Rsi, 1);
                        self.buf.jmp(pin_lp);
                        self.buf.bind(pin_done);
                    }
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
            Builtin::UInt64ToString => {
                self.load_operand(ctx, &args[0], Reg::Rdi);
                self.buf.call(self.uint_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            // Explicit burndown list of not-yet-implemented builtins (no `_` wildcard allowed!).
            Builtin::StringLength
            | Builtin::StringContains
            | Builtin::StringStartsWith
            | Builtin::StringEndsWith
            | Builtin::StringSplit
            | Builtin::StringChars
            | Builtin::StringTrim
            | Builtin::StringCodePoints
            | Builtin::StringFromCodePoint
            | Builtin::StringAsciiLower
            | Builtin::StringAsciiUpper
            | Builtin::ShowNested
            | Builtin::IntParse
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
            | Builtin::FloatToString
            | Builtin::FloatParse
            | Builtin::BytesFromList
            | Builtin::BytesToList
            | Builtin::BytesSize
            | Builtin::BytesGet
            | Builtin::BytesSlice
            | Builtin::BytesConcat
            | Builtin::BytesEncodeUtf8
            | Builtin::BytesDecodeValidUtf8
            | Builtin::Panic
            | Builtin::Todo
            | Builtin::Dbg
            | Builtin::Inspect
            | Builtin::CellNew
            | Builtin::CellGet
            | Builtin::CellSet
            | Builtin::ShowString
            | Builtin::DebugPrint
            | Builtin::AssertFail => {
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
