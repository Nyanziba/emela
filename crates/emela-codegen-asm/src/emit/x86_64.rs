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
use rustc_hash::FxHashMap;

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
const IAT_EXIT_PROCESS: usize = 0;
const IAT_GET_STD_HANDLE: usize = 1;
const IAT_WRITE_FILE: usize = 2;
const IAT_VIRTUAL_ALLOC: usize = 3;
const IAT_SET_CONSOLE_OUTPUT_CP: usize = 4;

struct X86Emitter<'a> {
    m: &'a Module,
    platform: Platform,
    buf: X86_64Buf,
    /// `(patch_offset_of_rel32, next_ip_offset, iat_slot_index)` patched once `.text` size fixes `.rdata` RVA.
    win_iat_fixups: Vec<(usize, usize, usize)>,
    fn_labels: FxHashMap<FnId, Label>,
    strings: FxHashMap<String, Label>,
    defect_div0: Label,
    defect_shift: Label,
    defect_float_range: Label,
    defect_str_helper: Label,
    write_stderr_helper: Label,
    write_stdout_helper: Label,
    exit_helper: Label,
    alloc_helper: Label,
    int_to_str_helper: Label,
    concat2_helper: Label,
    errors: Vec<AsmError>,
}

struct FnCtx {
    slots: FxHashMap<VarId, i32>,
    frame_size: u32,
    blocks: FxHashMap<LabelId, (Label, Option<VarId>)>,
    loops: Vec<(Label, Vec<VarId>)>,
    epilogue: Label,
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
            if f.name == "Std.Process.set_exit_code" {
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

    let entry_offset = e.buf.len();
    e.buf.bind(entry_label);
    e.emit_entry(run);
    e.emit_runtime_helpers();

    for (id, f) in m.functions.iter() {
        let lbl = e.fn_labels[&id];
        e.buf.bind(lbl);
        if f.external.is_some() && f.name == "Std.Process.set_exit_code" {
            // Arg 0 is in `rdi`; jump directly to `_em_exit`.
            e.buf.jmp(e.exit_helper);
            continue;
        }
        e.emit_function(f);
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
            let imports = pe32::build_kernel32_imports_at(rdata_rva, WIN_IMPORTS);
            for (patch_off, next_ip, slot) in e.win_iat_fixups {
                let target_rva = imports.iat_rva + (slot as u32) * 8;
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
        let defect_str_helper = buf.new_label();
        let write_stderr_helper = buf.new_label();
        let write_stdout_helper = buf.new_label();
        let exit_helper = buf.new_label();
        let alloc_helper = buf.new_label();
        let int_to_str_helper = buf.new_label();
        let concat2_helper = buf.new_label();
        Self {
            m,
            platform,
            buf,
            win_iat_fixups: Vec::new(),
            fn_labels: FxHashMap::default(),
            strings: FxHashMap::default(),
            defect_div0,
            defect_shift,
            defect_float_range,
            defect_str_helper,
            write_stderr_helper,
            write_stdout_helper,
            exit_helper,
            alloc_helper,
            int_to_str_helper,
            concat2_helper,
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

    fn emit_win_iat_call(&mut self, slot: usize) {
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
            _ => {}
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
            _ => {}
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

        // _em_alloc(rdi = byte_size) -> rax = RW memory
        self.buf.bind(self.alloc_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        match self.platform {
            Platform::LinuxX86_64 => {
                // mmap(0, len, PROT_READ|PROT_WRITE=3, MAP_PRIVATE|MAP_ANON=0x22, -1, 0)
                self.buf.mov_rr(Reg::Rsi, Reg::Rdi); // len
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
                self.buf.mov_rr(Reg::Rdx, Reg::Rdi); // dwSize
                self.buf.mov_imm32(Reg::Rcx, 0); // lpAddress = NULL
                self.buf.mov_imm32(Reg::R8, 0x3000); // MEM_COMMIT | MEM_RESERVE
                self.buf.mov_imm32(Reg::R9, 0x04); // PAGE_READWRITE
                self.emit_win_iat_call(IAT_VIRTUAL_ALLOC);
                self.buf.add_rsp_imm32(32);
            }
            _ => {}
        }
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        // _em_int_to_str(rdi = signed i64) -> rax = string_obj_ptr
        self.buf.bind(self.int_to_str_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.sub_rsp_imm32(48); // 48B scratch (rsp%16==0 because rbp+rbx+r12=24, +8ret=32, +48=80)
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // input i64
        self.buf.mov_imm32(Reg::Rdi, 64);
        self.buf.call(self.alloc_helper);
        self.buf.mov_rr(Reg::R12, Reg::Rax); // string object ptr
        // Write digits backwards starting from r9 = rbp - 24 (end of 32B scratch [rbp-56..rbp-24])
        self.buf.lea_rm_disp32(Reg::R9, Reg::Rbp, -24);
        self.buf.mov_imm32(Reg::R11, 0); // len = 0
        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
        self.buf.mov_imm32(Reg::R10, 0); // is_neg = 0
        let non_neg = self.buf.new_label();
        self.buf.cmp_r_imm32(true, Reg::Rax, 0);
        self.buf.jcc(Cond::Ge, non_neg);
        self.buf.mov_imm32(Reg::R10, 1);
        self.buf.neg_r(true, Reg::Rax);
        self.buf.bind(non_neg);
        self.buf.mov_imm32(Reg::Rcx, 10);
        let dig_loop = self.buf.new_label();
        self.buf.bind(dig_loop);
        self.buf.mov_imm32(Reg::Rdx, 0);
        self.buf.div_r(true, Reg::Rcx); // rax = q, rdx = r
        self.buf.add_r_imm32(Reg::Rdx, b'0' as i32);
        self.buf.sub_r_imm32(Reg::R9, 1);
        self.buf.mov_mr8_disp0(Reg::R9, Reg::Rdx);
        self.buf.add_r_imm32(Reg::R11, 1);
        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
        self.buf.jcc(Cond::Ne, dig_loop);
        let no_minus = self.buf.new_label();
        self.buf.test_rr(true, Reg::R10, Reg::R10);
        self.buf.jcc(Cond::E, no_minus);
        self.buf.mov_imm32(Reg::Rdx, b'-' as u32);
        self.buf.sub_r_imm32(Reg::R9, 1);
        self.buf.mov_mr8_disp0(Reg::R9, Reg::Rdx);
        self.buf.add_r_imm32(Reg::R11, 1);
        self.buf.bind(no_minus);
        // Store len at [r12 + 0] and copy r11 bytes from r9 -> r12 + 8
        self.buf.mov_mr_disp32(Reg::R12, 0, Reg::R11);
        self.buf.lea_rm_disp32(Reg::Rdi, Reg::R12, 8);
        self.buf.mov_imm32(Reg::Rcx, 0);
        let cp = self.buf.new_label();
        let cp_end = self.buf.new_label();
        self.buf.bind(cp);
        self.buf.cmp_rr(Reg::Rcx, Reg::R11);
        self.buf.jcc(Cond::Ge, cp_end);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::R9, Reg::Rcx);
        self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
        self.buf.add_r_imm32(Reg::Rcx, 1);
        self.buf.jmp(cp);
        self.buf.bind(cp_end);
        self.buf.mov_rr(Reg::Rax, Reg::R12);
        self.buf.add_rsp_imm32(48);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();

        // _em_concat2(rdi = str_a, rsi = str_b) -> rax = new string_obj_ptr
        self.buf.bind(self.concat2_helper);
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        self.buf.push(Reg::Rbx);
        self.buf.push(Reg::R12);
        self.buf.push(Reg::R13);
        self.buf.push(Reg::R14);
        // 8(ret)+8(rbp)+32(4 regs) = 48 -> rsp%16==0!
        self.buf.mov_rr(Reg::Rbx, Reg::Rdi); // a
        self.buf.mov_rr(Reg::R12, Reg::Rsi); // b
        self.buf.mov_rm_disp32(Reg::R13, Reg::Rbx, 0); // len_a
        self.buf.mov_rm_disp32(Reg::R14, Reg::R12, 0); // len_b
        self.buf.mov_rr(Reg::Rdi, Reg::R13);
        self.buf.add_rr(Reg::Rdi, Reg::R14);
        self.buf.add_r_imm32(Reg::Rdi, 16);
        self.buf.call(self.alloc_helper);
        // rax = out
        self.buf.mov_rr(Reg::Rcx, Reg::R13);
        self.buf.add_rr(Reg::Rcx, Reg::R14);
        self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rcx);
        // Copy a -> out + 8
        self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rax, 8);
        self.buf.lea_rm_disp32(Reg::Rsi, Reg::Rbx, 8);
        self.buf.mov_imm32(Reg::Rcx, 0);
        let c1 = self.buf.new_label();
        let c1_end = self.buf.new_label();
        self.buf.bind(c1);
        self.buf.cmp_rr(Reg::Rcx, Reg::R13);
        self.buf.jcc(Cond::Ge, c1_end);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
        self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
        self.buf.add_r_imm32(Reg::Rcx, 1);
        self.buf.jmp(c1);
        self.buf.bind(c1_end);
        // Copy b -> out + 8 + len_a
        self.buf.add_rr(Reg::Rdi, Reg::R13);
        self.buf.lea_rm_disp32(Reg::Rsi, Reg::R12, 8);
        self.buf.mov_imm32(Reg::Rcx, 0);
        let c2 = self.buf.new_label();
        let c2_end = self.buf.new_label();
        self.buf.bind(c2);
        self.buf.cmp_rr(Reg::Rcx, Reg::R14);
        self.buf.jcc(Cond::Ge, c2_end);
        self.buf.movzx_rm8_indexed(Reg::Rdx, Reg::Rsi, Reg::Rcx);
        self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::Rdx);
        self.buf.add_r_imm32(Reg::Rcx, 1);
        self.buf.jmp(c2);
        self.buf.bind(c2_end);
        self.buf.pop(Reg::R14);
        self.buf.pop(Reg::R13);
        self.buf.pop(Reg::R12);
        self.buf.pop(Reg::Rbx);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();
    }

    fn emit_function(&mut self, f: &Function) {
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
        if f.params.len() > 8 {
            self.errors.push(AsmError::new(
                AsmErrorKind::Unsupported,
                format!(
                    "function `{}` takes {} parameters (> 8), which target `asm` does not support yet",
                    f.name,
                    f.params.len()
                ),
            ));
            return;
        }

        let mut slots = FxHashMap::default();
        let mut next_off: i32 = 8;
        for (vid, _) in f.vars.iter() {
            slots.insert(vid, next_off);
            next_off += 8;
        }
        let raw_bytes = (next_off - 8) as usize;
        let frame_size = ((raw_bytes + 15) & !15) as u32;
        let epilogue = self.buf.new_label();
        let mut ctx = FnCtx {
            slots,
            frame_size,
            blocks: FxHashMap::default(),
            loops: Vec::new(),
            epilogue,
        };

        // Prologue: push rbp; mov rbp, rsp; sub rsp, frame_size (keeps rsp%16==0!)
        self.buf.push(Reg::Rbp);
        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
        if ctx.frame_size > 0 {
            self.buf.sub_rsp_imm32(ctx.frame_size);
        }

        for (idx, &param_id) in f.params.iter().enumerate() {
            self.store_var(&ctx, param_id, Reg::from_arg_idx(idx));
        }

        self.emit_seq(f, &mut ctx, body, None);

        self.buf.bind(ctx.epilogue);
        self.buf.mov_rr(Reg::Rsp, Reg::Rbp);
        self.buf.pop(Reg::Rbp);
        self.buf.ret();
    }

    fn store_var(&mut self, ctx: &FnCtx, var: VarId, reg: Reg) {
        let off = ctx.slots[&var];
        self.buf.mov_mr_disp32(Reg::Rbp, -off, reg);
    }

    fn load_var(&mut self, ctx: &FnCtx, var: VarId, reg: Reg) {
        let off = ctx.slots[&var];
        self.buf.mov_rm_disp32(reg, Reg::Rbp, -off);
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

    fn emit_seq(&mut self, f: &Function, ctx: &mut FnCtx, seq_id: SeqId, yield_dst: Option<VarId>) {
        let seq = &f.seqs[seq_id];
        for &stmt_id in &seq.stmts {
            self.emit_stmt(f, ctx, &f.stmts[stmt_id]);
        }
        match &seq.term {
            Term::Yield(val) => {
                if let (Some(dst), Some(op)) = (yield_dst, val) {
                    self.load_operand(ctx, op, Reg::Rax);
                    self.store_var(ctx, dst, Reg::Rax);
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
                        self.load_operand(ctx, op, Reg::Rax);
                        self.store_var(ctx, dst, Reg::Rax);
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
                    let n = args.len();
                    let tmp_bytes = (((n * 8) + 15) & !15) as u32;
                    if tmp_bytes > 0 {
                        self.buf.sub_rsp_imm32(tmp_bytes);
                    }
                    for (i, op) in args.iter().enumerate() {
                        self.load_operand(ctx, op, Reg::Rax);
                        self.buf.mov_mr_disp32(Reg::Rsp, (i * 8) as i32, Reg::Rax);
                    }
                    for (i, &lv) in loop_vars.iter().enumerate() {
                        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rsp, (i * 8) as i32);
                        self.store_var(ctx, lv, Reg::Rax);
                    }
                    if tmp_bytes > 0 {
                        self.buf.add_rsp_imm32(tmp_bytes);
                    }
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
            Term::Fail(_) => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    format!(
                        "error propagation (`fail`) in `{}` is not supported on target `asm` yet",
                        f.name
                    ),
                ));
            }
            Term::Defect(op, _) => {
                self.load_operand(ctx, op, Reg::Rdi);
                self.buf.jmp(self.defect_str_helper);
            }
        }
    }

    fn emit_stmt(&mut self, f: &Function, ctx: &mut FnCtx, stmt: &Stmt) {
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
                self.emit_value(f, ctx, *dst, value);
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
                for (case, &lbl) in cases.iter().zip(&case_labels) {
                    for key in &case.keys {
                        let key_val: u64 = match key {
                            CaseKey::Variant(idx) => *idx as u64,
                            CaseKey::Lit(Const::Int(i)) => (*i as i64) as u64,
                            CaseKey::Lit(Const::Int64(i)) => *i as u64,
                            CaseKey::Lit(Const::Bool(b)) => u64::from(*b),
                            _ => {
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
                    self.load_operand(ctx, init, Reg::Rax);
                    self.store_var(ctx, v, Reg::Rax);
                }
                let hdr_lbl = self.buf.new_label();
                self.buf.bind(hdr_lbl);
                ctx.loops.push((hdr_lbl, vars.clone()));
                self.emit_seq(f, ctx, *body, *dst);
                ctx.loops.pop();
            }
            Stmt::Block { dst, label, body } => {
                let exit_lbl = self.buf.new_label();
                ctx.blocks.insert(*label, (exit_lbl, *dst));
                self.emit_seq(f, ctx, *body, *dst);
                self.buf.bind(exit_lbl);
                ctx.blocks.remove(label);
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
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

    fn emit_value(&mut self, f: &Function, ctx: &mut FnCtx, dst: Option<VarId>, value: &Value) {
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
                if on_fail.is_some() {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Unsupported,
                        format!(
                            "failing call in `{}` is not supported on target `asm` yet",
                            f.name
                        ),
                    ));
                    return;
                }
                match callee {
                    Callee::Direct(target_id) => {
                        if args.len() > 8 {
                            self.errors.push(AsmError::new(
                                AsmErrorKind::Unsupported,
                                format!("call with {} args (> 8) in `{}`", args.len(), f.name),
                            ));
                            return;
                        }
                        for (i, arg) in args.iter().enumerate() {
                            self.load_operand(ctx, arg, Reg::from_arg_idx(i));
                        }
                        let lbl = self.fn_labels[target_id];
                        self.buf.call(lbl);
                        if let Some(d) = dst {
                            self.store_var(ctx, d, Reg::Rax);
                        }
                    }
                    Callee::Indirect(_) | Callee::Op { .. } => {
                        self.errors.push(AsmError::new(
                            AsmErrorKind::Unsupported,
                            format!(
                                "indirect/effect call in `{}` is not supported on target `asm` yet",
                                f.name
                            ),
                        ));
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
                    if let (Some(d), Some((first, rest))) = (dst, args.split_first()) {
                        self.load_operand(ctx, first, Reg::Rax);
                        self.store_var(ctx, d, Reg::Rax);
                        for part in rest {
                            self.load_var(ctx, d, Reg::Rdi);
                            self.load_operand(ctx, part, Reg::Rsi);
                            self.buf.call(self.concat2_helper);
                            self.store_var(ctx, d, Reg::Rax);
                        }
                    }
                }
                _ => {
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
                    if args.is_empty() {
                        self.buf.mov_imm64(Reg::Rax, ctor.variant as u64);
                        self.store_var(ctx, d, Reg::Rax);
                    } else if args.len() == 1
                        && self.m.core.enums[ctor.enum_id].name.ends_with("ExitCode")
                    {
                        self.load_operand(ctx, &args[0], Reg::Rax);
                        self.store_var(ctx, d, Reg::Rax);
                    } else {
                        self.errors.push(AsmError::new(
                            AsmErrorKind::Unsupported,
                            format!(
                                "heap constructor `{}` in `{}` is not supported on target `asm` yet",
                                self.m.core.enums[ctor.enum_id].name, f.name
                            ),
                        ));
                    }
                }
            }
            Value::Field { base, ctor, index } => {
                if let Some(d) = dst {
                    if *index == 0 && self.m.core.enums[ctor.enum_id].name.ends_with("ExitCode") {
                        self.load_var(ctx, *base, Reg::Rax);
                        self.store_var(ctx, d, Reg::Rax);
                    } else {
                        self.errors.push(AsmError::new(
                            AsmErrorKind::Unsupported,
                            format!(
                                "heap field access `{}` in `{}` is not supported on target `asm` yet",
                                self.m.core.enums[ctor.enum_id].name, f.name
                            ),
                        ));
                    }
                }
            }
            Value::Tag(v) | Value::Coerce(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, Reg::Rax);
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            _ => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    format!(
                        "heap/closure construct in `{}` is not supported on target `asm` yet",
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
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.add_rr_sized(is64, Reg::Rax, Reg::Rcx);
                if is_u8 {
                    self.buf.and_u8_mask(Reg::Rax);
                }
            }
            PrimOp::Sub => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.sub_rr_sized(is64, Reg::Rax, Reg::Rcx);
                if is_u8 {
                    self.buf.and_u8_mask(Reg::Rax);
                }
            }
            PrimOp::Mul => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.imul_rr_sized(is64, Reg::Rax, Reg::Rcx);
                if is_u8 {
                    self.buf.and_u8_mask(Reg::Rax);
                }
            }
            PrimOp::Div | PrimOp::Rem => {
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
                    _ => unreachable!(),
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
            }
            PrimOp::Add | PrimOp::Sub | PrimOp::Mul | PrimOp::Div => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.movq_xmm_r64(0, Reg::Rax);
                self.buf.movq_xmm_r64(1, Reg::Rcx);
                match op {
                    PrimOp::Add => self.buf.addsd(0, 1),
                    PrimOp::Sub => self.buf.subsd(0, 1),
                    PrimOp::Mul => self.buf.mulsd(0, 1),
                    PrimOp::Div => self.buf.divsd(0, 1),
                    _ => unreachable!(),
                }
                self.buf.movq_r64_xmm(Reg::Rax, 0);
            }
            PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.movq_xmm_r64(0, Reg::Rax);
                self.buf.movq_xmm_r64(1, Reg::Rcx);
                // NaN-exact IEEE-754 comparisons using SSE2 `ucomisd`:
                match op {
                    PrimOp::Eq => {
                        self.buf.ucomisd(0, 1);
                        self.buf.setcc_bool(Cond::E, Reg::Rax);
                        self.buf.setcc_bool(Cond::Np, Reg::Rcx);
                        self.buf.and_rr(true, Reg::Rax, Reg::Rcx);
                    }
                    PrimOp::Ne => {
                        self.buf.ucomisd(0, 1);
                        self.buf.setcc_bool(Cond::Ne, Reg::Rax);
                        self.buf.setcc_bool(Cond::P, Reg::Rcx);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                    }
                    PrimOp::Gt => {
                        self.buf.ucomisd(0, 1);
                        self.buf.setcc_bool(Cond::A, Reg::Rax);
                    }
                    PrimOp::Ge => {
                        self.buf.ucomisd(0, 1);
                        self.buf.setcc_bool(Cond::Ae, Reg::Rax);
                    }
                    PrimOp::Lt => {
                        // a < b  <=>  b > a (false if either is NaN!)
                        self.buf.ucomisd(1, 0);
                        self.buf.setcc_bool(Cond::A, Reg::Rax);
                    }
                    PrimOp::Le => {
                        // a <= b <=>  b >= a (false if either is NaN!)
                        self.buf.ucomisd(1, 0);
                        self.buf.setcc_bool(Cond::Ae, Reg::Rax);
                    }
                    _ => unreachable!(),
                }
            }
            _ => {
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
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.and_rr(false, Reg::Rax, Reg::Rcx);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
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
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.and_rr(true, Reg::Rax, Reg::Rcx);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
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
            | Builtin::Int64ShiftRightUnsigned => {
                let is64 = matches!(
                    op,
                    Builtin::Int64ShiftLeft
                        | Builtin::Int64ShiftRight
                        | Builtin::Int64ShiftRightUnsigned
                );
                let width: i32 = if is64 { 64 } else { 32 };
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.load_operand(ctx, &args[1], Reg::Rcx);
                self.buf.cmp_r_imm32(false, Reg::Rcx, 0);
                self.buf.jcc(Cond::L, self.defect_shift);
                let clamped = self.buf.new_label();
                let done = self.buf.new_label();
                self.buf.cmp_r_imm32(false, Reg::Rcx, width);
                self.buf.jcc(Cond::Ge, clamped);
                match op {
                    Builtin::IntShiftLeft | Builtin::Int64ShiftLeft => {
                        self.buf.shl_cl(is64, Reg::Rax)
                    }
                    Builtin::IntShiftRight | Builtin::Int64ShiftRight => {
                        self.buf.sar_cl(is64, Reg::Rax)
                    }
                    Builtin::IntShiftRightUnsigned | Builtin::Int64ShiftRightUnsigned => {
                        self.buf.shr_cl(is64, Reg::Rax)
                    }
                    _ => unreachable!(),
                }
                self.buf.jmp(done);
                self.buf.bind(clamped);
                if matches!(op, Builtin::IntShiftRight | Builtin::Int64ShiftRight) {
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
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.cvtsi2sd(false, 0, Reg::Rax);
                self.buf.movq_r64_xmm(Reg::Rax, 0);
                if let Some(d) = dst {
                    self.store_var(ctx, d, Reg::Rax);
                }
            }
            Builtin::FloatFloor
            | Builtin::FloatCeil
            | Builtin::FloatRound
            | Builtin::FloatTruncate => {
                // Pure x86-64-v1 SSE2 implementation (no SSE4.1 `roundsd`!):
                // 1. Reject NaN and coarse out-of-range (outside [-2^31 - 1, 2^31 + 1]).
                // 2. Truncate to i64 (`t`), convert back (`tf`), apply exact floor/ceil/round-ties-away.
                // 3. Final exact Int32 range check `[-2147483648, 2147483647]` -> defect if outside!
                self.load_operand(ctx, &args[0], Reg::Rax);
                self.buf.movq_xmm_r64(0, Reg::Rax);
                // NaN check: ucomisd xmm0, xmm0 -> PF=1 if NaN
                self.buf.ucomisd(0, 0);
                self.buf.jcc(Cond::P, self.defect_float_range);
                // Coarse bounds so cvttsd2si (64-bit) never overflows
                self.buf
                    .mov_imm64(Reg::Rcx, (-2_147_483_649.0_f64).to_bits());
                self.buf.movq_xmm_r64(1, Reg::Rcx);
                self.buf.ucomisd(0, 1);
                self.buf.jcc(Cond::B, self.defect_float_range);
                self.buf
                    .mov_imm64(Reg::Rcx, (2_147_483_649.0_f64).to_bits());
                self.buf.movq_xmm_r64(1, Reg::Rcx);
                self.buf.ucomisd(0, 1);
                self.buf.jcc(Cond::A, self.defect_float_range);

                // rax = trunc64(xmm0), xmm1 = (f64)rax
                self.buf.cvttsd2si(true, Reg::Rax, 0);
                match op {
                    Builtin::FloatTruncate => {}
                    Builtin::FloatFloor => {
                        self.buf.cvtsi2sd(true, 1, Reg::Rax);
                        let done = self.buf.new_label();
                        // if xmm0 < xmm1 (i.e. xmm1 > xmm0) -> rax -= 1
                        self.buf.ucomisd(1, 0);
                        self.buf.jcc(Cond::Be, done);
                        self.buf.sub_r_imm32(Reg::Rax, 1);
                        self.buf.bind(done);
                    }
                    Builtin::FloatCeil => {
                        self.buf.cvtsi2sd(true, 1, Reg::Rax);
                        let done = self.buf.new_label();
                        // if xmm0 > xmm1 -> rax += 1
                        self.buf.ucomisd(0, 1);
                        self.buf.jcc(Cond::Be, done);
                        self.buf.add_r_imm32(Reg::Rax, 1);
                        self.buf.bind(done);
                    }
                    Builtin::FloatRound => {
                        // Ties away from zero:
                        // diff = xmm0 - (f64)t
                        // if diff >= 0.5 -> t += 1
                        // else if diff <= -0.5 -> t -= 1
                        self.buf.cvtsi2sd(true, 1, Reg::Rax);
                        self.buf.subsd(0, 1); // xmm0 = frac = x - trunc(x)
                        let check_neg = self.buf.new_label();
                        let done = self.buf.new_label();
                        self.buf.mov_imm64(Reg::Rcx, 0.5_f64.to_bits());
                        self.buf.movq_xmm_r64(2, Reg::Rcx);
                        self.buf.ucomisd(0, 2);
                        self.buf.jcc(Cond::B, check_neg);
                        self.buf.add_r_imm32(Reg::Rax, 1);
                        self.buf.jmp(done);
                        self.buf.bind(check_neg);
                        self.buf.mov_imm64(Reg::Rcx, (-0.5_f64).to_bits());
                        self.buf.movq_xmm_r64(2, Reg::Rcx);
                        // diff <= -0.5 <=> -0.5 >= diff
                        self.buf.ucomisd(2, 0);
                        self.buf.jcc(Cond::B, done);
                        self.buf.sub_r_imm32(Reg::Rax, 1);
                        self.buf.bind(done);
                    }
                    _ => unreachable!(),
                }
                // Exact Int32 range check on rounded i64 result!
                self.buf.mov_imm64(Reg::Rcx, (i32::MIN as i64) as u64);
                self.buf.cmp_rr(Reg::Rax, Reg::Rcx);
                self.buf.jcc(Cond::L, self.defect_float_range);
                self.buf.mov_imm64(Reg::Rcx, (i32::MAX as i64) as u64);
                self.buf.cmp_rr(Reg::Rax, Reg::Rcx);
                self.buf.jcc(Cond::G, self.defect_float_range);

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
            _ => {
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
