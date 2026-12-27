//! Heap IR (`emela_lir`) -> AArch64 direct machine-code emitter.
//!
//! Targets both `Platform::MacOsArm64` (Darwin Mach-O + BSD `svc #0x80`) and
//! `Platform::LinuxAarch64` (Linux ELF64 + `svc #0`), preserving Emela's normative semantics:
//! - Division / remainder by zero raises a defect (`defect: division by zero\n`, exit 101).
//! - `INT_MIN / -1` wraps (`sdiv` + `msub`).
//! - `UInt8` masks low 8 bits; `UInt`/`UInt64` use unsigned division and unsigned comparisons.
//! - Shift counts `< 0` raise a defect; `>= width` clamp to `0` (or sign-fill for signed `>>`).
//! - IEEE 754 `Float` comparisons handle `NaN` accurately; `Float -> Int` checks `NaN` and range.
//! - `Stmt::Loop` + `Term::Recur` executes in constant stack space (guaranteed self-tail loops).

pub(crate) mod x86_64;

use emela_core::Builtin;
use emela_lir::{
    Callee, CaseKey, Const, FnId, Function, LabelId, Module, Operand, PrimOp, PrimTy, Repr,
    RuntimeOp, SeqId, Stmt, SwitchOn, Term, Value, VarId,
};
use rustc_hash::FxHashMap;

use crate::container::{elf64, macho};
use crate::isa::aarch64::{AArch64Buf, Cond, Label};
use crate::platform::Platform;
use crate::{AsmError, AsmErrorKind, AsmOutput};

/// Entry point to emit.
pub(crate) enum Run {
    Main(Option<FnId>),
    Tests(Vec<(String, FnId)>),
}

struct AArch64Emitter<'a> {
    m: &'a Module,
    platform: Platform,
    buf: AArch64Buf,
    fn_labels: FxHashMap<FnId, Label>,
    strings: FxHashMap<String, Label>,
    defect_div0: Label,
    defect_shift: Label,
    defect_float_range: Label,
    defect_array_bounds: Label,
    defect_str_helper: Label,
    write_stderr_helper: Label,
    write_stdout_helper: Label,
    exit_helper: Label,
    alloc_helper: Label,
    int_to_str_helper: Label,
    uint_to_str_helper: Label,
    concat2_helper: Label,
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
    /// Positive byte offset below `x29` (frame pointer) for each `VarId`.
    /// Stored at `[x29, #-off]`.
    slots: FxHashMap<VarId, i32>,
    /// Total stack frame size (16-byte aligned) reserved below `x29`.
    frame_size: u32,
    /// Active `Stmt::Block` exit labels and optional destination slots.
    blocks: FxHashMap<LabelId, (Label, Option<VarId>)>,
    /// Stack of enclosing `Stmt::Loop` `(header_label, loop_vars)`.
    loops: Vec<(Label, Vec<VarId>)>,
    /// Epilogue label for `Term::Return`.
    epilogue: Label,
}

pub(crate) fn emit_aarch64(
    m: &Module,
    run: &Run,
    platform: Platform,
) -> Result<AsmOutput, Vec<AsmError>> {
    let mut e = AArch64Emitter::new(m, platform);
    let entry_label = e.buf.new_label();

    // Assign a label to every reachable function (intercepting bundled asm runtime hooks;
    // any user `@external` or unimplemented host external is E5001).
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

    // 1. Entrypoint `_start` / `LC_MAIN` at offset 0.
    let entry_offset = e.buf.cur_offset();
    e.buf.bind(entry_label);
    e.emit_entry(run);

    // 2. Runtime helpers (write_stdout, write_stderr, exit, defects, int_to_string).
    e.emit_runtime_helpers();

    // 3. Emit every function body (and bundled runtime shims).
    for (id, f) in m.functions.iter() {
        let lbl = e.fn_labels[&id];
        e.buf.bind(lbl);
        if f.external.is_some() && f.name == "Std.Process.set_exit_code" {
            // x0 holds the exit code (0..255); exit immediately via OS syscall.
            e.buf.b(e.exit_helper);
            continue;
        }
        e.emit_function(f);
    }

    if !e.errors.is_empty() {
        return Err(e.errors);
    }

    let code_len = e.buf.code_len();
    let code = e
        .buf
        .finish()
        .map_err(|msg| vec![AsmError::new(AsmErrorKind::Internal, msg)])?;

    let executable = match platform {
        Platform::MacOsArm64 => {
            macho::emit_arm64_executable_split(&code, code_len, entry_offset, "emela-asm")
        }
        Platform::LinuxAarch64 => {
            elf64::emit_static_executable(elf64::EM_AARCH64, &code, entry_offset)
        }
        Platform::LinuxX86_64 | Platform::WindowsX86_64 => {
            return Err(vec![AsmError::new(
                AsmErrorKind::Unsupported,
                format!("AArch64 emitter cannot target {}", platform.name()),
            )]);
        }
    };

    Ok(AsmOutput {
        executable,
        executable_name: platform.abi().executable_name,
        platform,
    })
}

impl<'a> AArch64Emitter<'a> {
    fn new(m: &'a Module, platform: Platform) -> Self {
        let mut buf = AArch64Buf::new();
        let defect_div0 = buf.new_label();
        let defect_shift = buf.new_label();
        let defect_float_range = buf.new_label();
        let defect_array_bounds = buf.new_label();
        let defect_str_helper = buf.new_label();
        let write_stderr_helper = buf.new_label();
        let write_stdout_helper = buf.new_label();
        let exit_helper = buf.new_label();
        let alloc_helper = buf.new_label();
        let int_to_str_helper = buf.new_label();
        let uint_to_str_helper = buf.new_label();
        let concat2_helper = buf.new_label();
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
            fn_labels: FxHashMap::default(),
            strings: FxHashMap::default(),
            defect_div0,
            defect_shift,
            defect_float_range,
            defect_array_bounds,
            defect_str_helper,
            write_stderr_helper,
            write_stdout_helper,
            exit_helper,
            alloc_helper,
            int_to_str_helper,
            uint_to_str_helper,
            concat2_helper,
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

    /// Interns a UTF-8 string as `[u64 byte_len, bytes..., 0]` in `.rodata`.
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

    fn emit_os_write(&mut self, fd: u16) {
        // Expects: x1 = buf_ptr, x2 = len. Clobbers x0, x1, x2, x8/x16.
        self.buf.movz(0, fd, 0);
        match self.platform {
            Platform::MacOsArm64 => {
                self.buf.movz(16, 4, 0); // SYS_write = 4
                self.buf.svc(0x80);
            }
            Platform::LinuxAarch64 => {
                self.buf.movz(8, 64, 0); // __NR_write = 64
                self.buf.svc(0);
            }
            Platform::LinuxX86_64 | Platform::WindowsX86_64 => {
                unreachable!("AArch64 emitter only handles AArch64 platforms")
            }
        }
    }

    fn emit_os_exit(&mut self) {
        // Expects: x0 = exit status.
        match self.platform {
            Platform::MacOsArm64 => {
                self.buf.movz(16, 1, 0); // SYS_exit = 1
                self.buf.svc(0x80);
            }
            Platform::LinuxAarch64 => {
                self.buf.movz(8, 94, 0); // __NR_exit_group = 94
                self.buf.svc(0);
            }
            Platform::LinuxX86_64 | Platform::WindowsX86_64 => {
                unreachable!("AArch64 emitter only handles AArch64 platforms")
            }
        }
    }

    fn emit_entry(&mut self, run: &Run) {
        // Save FP/LR in case LC_MAIN expects a normal frame, though we exit via syscall.
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.mov_sp_to_reg(29);
        match run {
            Run::Main(None) => {
                self.buf.movz(0, 0, 0);
                self.buf.bl(self.exit_helper);
            }
            Run::Main(Some(main_id)) => {
                let main_lbl = self.fn_labels[main_id];
                let ret_ty = self.m.functions[*main_id].ret;
                self.buf.bl(main_lbl);
                // If main returns Int/ExitCode-scalar (for standalone experiments), keep 0 unless
                // ExitCode; per Emela spec non-ExitCode return values exit 0.
                let is_exit_code = matches!(
                    self.m.core.ty(ret_ty),
                    emela_core::Type::Enum(id, _) if self.m.core.enums[*id].name.ends_with("ExitCode")
                );
                if !is_exit_code {
                    self.buf.movz(0, 0, 0);
                }
                self.buf.bl(self.exit_helper);
            }
            Run::Tests(tests) => {
                for (name, fn_id) in tests {
                    let fn_lbl = self.fn_labels[fn_id];
                    self.buf.bl(fn_lbl);
                    // Emit standard test protocol line to stdout.
                    let escaped = name.replace('\\', "\\\\").replace('"', "\\\"");
                    let line = format!(
                        "\u{1e}emela-test {{\"event\":\"result\",\"name\":\"{escaped}\",\"outcome\":\"ok\"}}\n"
                    );
                    let lbl = self.intern_string(&line);
                    self.buf.adr(0, lbl);
                    self.buf.bl(self.write_stdout_helper);
                }
                let done = self.intern_string("\u{1e}emela-test {\"event\":\"done\"}\n");
                self.buf.adr(0, done);
                self.buf.bl(self.write_stdout_helper);
                self.buf.movz(0, 0, 0);
                self.buf.bl(self.exit_helper);
            }
        }
    }

    fn emit_runtime_helpers(&mut self) {
        // _em_write_stdout(x0 = string_obj_ptr { u64 len; u8 bytes[]; })
        self.buf.bind(self.write_stdout_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.ldr_uoff64(2, 0, 0); // x2 = len
        self.buf.add_imm64(1, 0, 8); // x1 = ptr + 8
        self.emit_os_write(1);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_write_stderr(x0 = string_obj_ptr)
        self.buf.bind(self.write_stderr_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.ldr_uoff64(2, 0, 0);
        self.buf.add_imm64(1, 0, 8);
        self.emit_os_write(2);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_exit(x0 = status)
        self.buf.bind(self.exit_helper);
        self.emit_os_exit();

        // _em_defect_str(x0 = msg string_obj_ptr) -> prints "defect: <msg>\n" to stderr, exits 101
        let prefix = self.intern_string("defect: ");
        let nl = self.intern_string("\n");
        self.buf.bind(self.defect_str_helper);
        self.buf.stp_pre(19, 30, 31, -16);
        self.buf.mov_reg(19, 0); // save msg ptr in x19
        self.buf.adr(0, prefix);
        self.buf.bl(self.write_stderr_helper);
        self.buf.mov_reg(0, 19);
        self.buf.bl(self.write_stderr_helper);
        self.buf.adr(0, nl);
        self.buf.bl(self.write_stderr_helper);
        self.buf.movz(0, 101, 0);
        self.buf.bl(self.exit_helper);

        // Fixed defect thunks
        let div0_msg = self.intern_string("division by zero");
        self.buf.bind(self.defect_div0);
        self.buf.adr(0, div0_msg);
        self.buf.b(self.defect_str_helper);

        let shift_msg = self.intern_string("negative shift amount");
        self.buf.bind(self.defect_shift);
        self.buf.adr(0, shift_msg);
        self.buf.b(self.defect_str_helper);

        let float_msg = self.intern_string("float out of range for Int");
        self.buf.bind(self.defect_float_range);
        self.buf.adr(0, float_msg);
        self.buf.b(self.defect_str_helper);

        let arr_msg = self.intern_string("array index out of range");
        self.buf.bind(self.defect_array_bounds);
        self.buf.adr(0, arr_msg);
        self.buf.b(self.defect_str_helper);

        // _em_alloc(x0 = byte_size) -> x0 = anonymous RW mmap region
        self.buf.bind(self.alloc_helper);
        // mmap(addr=0, len=x0, prot=3 (R|W), flags=MAP_PRIVATE|MAP_ANON, fd=-1, offset=0)
        self.buf.mov_reg(1, 0); // x1 = len
        self.buf.movz(0, 0, 0); // x0 = NULL
        self.buf.movz(2, 3, 0); // x2 = PROT_READ | PROT_WRITE
        match self.platform {
            Platform::MacOsArm64 => {
                self.buf.movz(3, 0x1002, 0); // MAP_PRIVATE (0x02) | MAP_ANON (0x1000)
                self.buf.movn(4, 0, 0); // x4 = -1
                self.buf.movz(5, 0, 0); // x5 = 0
                self.buf.movz(16, 197, 0); // SYS_mmap = 197
                self.buf.svc(0x80);
            }
            Platform::LinuxAarch64 => {
                self.buf.movz(3, 0x22, 0); // MAP_PRIVATE (0x02) | MAP_ANONYMOUS (0x20)
                self.buf.movn(4, 0, 0); // x4 = -1
                self.buf.movz(5, 0, 0); // x5 = 0
                self.buf.movz(8, 222, 0); // __NR_mmap = 222
                self.buf.svc(0);
            }
            Platform::LinuxX86_64 | Platform::WindowsX86_64 => {
                unreachable!("AArch64 emitter only handles AArch64 platforms")
            }
        }
        self.buf.ret();

        // _em_uint_to_str(x0 = unsigned u64) / _em_int_to_str(x0 = signed i64) -> x0 = string_obj_ptr
        let fmt_int_common = self.buf.new_label();
        self.buf.bind(self.uint_to_str_helper);
        self.buf.movz(1, 0, 0); // is_signed = 0
        self.buf.b(fmt_int_common);

        self.buf.bind(self.int_to_str_helper);
        self.buf.movz(1, 1, 0); // is_signed = 1
        self.buf.bind(fmt_int_common);
        self.buf.stp_pre(29, 30, 31, -64);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.mov_reg(19, 0); // save input i64/u64 in x19
        self.buf.mov_reg(21, 1); // save is_signed in x21
        self.buf.movz(0, 64, 0);
        self.buf.bl(self.alloc_helper);
        self.buf.mov_reg(20, 0); // x20 = newly allocated string object
        // Format digits backwards into stack scratch [sp, #48..#80]
        self.buf.add_imm64(9, 31, 80); // x9 = end of scratch
        self.buf.movz(11, 0, 0); // x11 = len
        self.buf.mov_reg(0, 19);
        self.buf.movz(12, 0, 0); // x12 = is_neg
        let non_neg = self.buf.new_label();
        self.buf.cbz(true, 21, non_neg);
        self.buf.cmp_imm(true, 0, 0);
        self.buf.b_cond(Cond::Ge, non_neg);
        self.buf.movz(12, 1, 0);
        self.buf.neg_reg(true, 0, 0);
        self.buf.bind(non_neg);
        self.buf.movz(13, 10, 0);
        let dig_loop = self.buf.new_label();
        self.buf.bind(dig_loop);
        self.buf.udiv_reg(true, 14, 0, 13);
        self.buf.msub_reg(true, 15, 14, 13, 0);
        self.buf.add_imm64(15, 15, b'0' as u32);
        self.buf.sub_imm64(9, 9, 1);
        self.buf.strb_uoff(15, 9, 0);
        self.buf.add_imm64(11, 11, 1);
        self.buf.mov_reg(0, 14);
        self.buf.cbnz(true, 0, dig_loop);
        let no_minus = self.buf.new_label();
        self.buf.cbz(true, 12, no_minus);
        self.buf.movz(15, b'-' as u16, 0);
        self.buf.sub_imm64(9, 9, 1);
        self.buf.strb_uoff(15, 9, 0);
        self.buf.add_imm64(11, 11, 1);
        self.buf.bind(no_minus);
        // Store len at [x20, #0] and copy x11 bytes from x9 to x20 + 8
        self.buf.str_uoff64(11, 20, 0);
        self.buf.add_imm64(10, 20, 8);
        self.buf.movz(12, 0, 0);
        let copy_loop = self.buf.new_label();
        let copy_done = self.buf.new_label();
        self.buf.bind(copy_loop);
        self.buf.cmp_reg(true, 12, 11);
        self.buf.b_cond(Cond::Ge, copy_done);
        self.buf.ldrb_reg(15, 9, 12);
        self.buf.strb_reg(15, 10, 12);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(copy_loop);
        self.buf.bind(copy_done);
        self.buf.mov_reg(0, 20);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 64);
        self.buf.ret();

        // _em_concat2(x0 = str_a, x1 = str_b) -> x0 = new string_obj_ptr
        self.buf.bind(self.concat2_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.mov_reg(19, 0); // a
        self.buf.mov_reg(20, 1); // b
        self.buf.ldr_uoff64(21, 19, 0); // len_a
        self.buf.ldr_uoff64(22, 20, 0); // len_b
        self.buf.add_reg(true, 0, 21, 22);
        self.buf.add_imm64(0, 0, 16); // header + nul pad
        self.buf.bl(self.alloc_helper);
        // x0 = out; store total len
        self.buf.add_reg(true, 9, 21, 22);
        self.buf.str_uoff64(9, 0, 0);
        // Copy a bytes -> out + 8
        self.buf.add_imm64(10, 0, 8);
        self.buf.add_imm64(11, 19, 8);
        self.buf.movz(12, 0, 0);
        let c1 = self.buf.new_label();
        let c1_end = self.buf.new_label();
        self.buf.bind(c1);
        self.buf.cmp_reg(true, 12, 21);
        self.buf.b_cond(Cond::Ge, c1_end);
        self.buf.ldrb_reg(15, 11, 12);
        self.buf.strb_reg(15, 10, 12);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(c1);
        self.buf.bind(c1_end);
        // Copy b bytes -> out + 8 + len_a
        self.buf.add_reg(true, 10, 10, 21);
        self.buf.add_imm64(11, 20, 8);
        self.buf.movz(12, 0, 0);
        let c2 = self.buf.new_label();
        let c2_end = self.buf.new_label();
        self.buf.bind(c2);
        self.buf.cmp_reg(true, 12, 22);
        self.buf.b_cond(Cond::Ge, c2_end);
        self.buf.ldrb_reg(15, 11, 12);
        self.buf.strb_reg(15, 10, 12);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(c2);
        self.buf.bind(c2_end);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // Static rodata Option::None object ([tag = 1u64])
        let option_none = self.buf.add_rodata(1u64.to_le_bytes().to_vec());

        // _em_string_join(x0 = List[String], x1 = sep_str) -> x0 = String
        self.buf.bind(self.string_join_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.mov_reg(19, 0); // parts
        self.buf.mov_reg(20, 1); // sep
        self.buf.movz(21, 0, 0); // total_bytes
        self.buf.movz(22, 0, 0); // count
        self.buf.mov_reg(9, 19);
        let sj_p1 = self.buf.new_label();
        let sj_p1_done = self.buf.new_label();
        self.buf.bind(sj_p1);
        self.buf.cbz(true, 9, sj_p1_done);
        self.buf.ldr_uoff64(10, 9, 0); // part str
        self.buf.ldr_uoff64(11, 10, 0); // part len
        self.buf.add_reg(true, 21, 21, 11);
        self.buf.add_imm64(22, 22, 1);
        self.buf.ldr_uoff64(9, 9, 8);
        self.buf.b(sj_p1);
        self.buf.bind(sj_p1_done);
        let sj_no_sep = self.buf.new_label();
        self.buf.cmp_imm(true, 22, 1);
        self.buf.b_cond(Cond::Le, sj_no_sep);
        self.buf.sub_imm64(9, 22, 1);
        self.buf.ldr_uoff64(10, 20, 0); // sep.len
        self.buf.mul_reg(true, 9, 9, 10);
        self.buf.add_reg(true, 21, 21, 9);
        self.buf.bind(sj_no_sep);
        self.buf.add_imm64(0, 21, 16);
        self.buf.bl(self.alloc_helper);
        self.buf.str_uoff64(21, 0, 0);
        // Copy pass: x9 = cursor in parts, x10 = dst byte ptr, x11 = index
        self.buf.mov_reg(9, 19);
        self.buf.add_imm64(10, 0, 8);
        self.buf.movz(11, 0, 0);
        let sj_p2 = self.buf.new_label();
        let sj_p2_done = self.buf.new_label();
        self.buf.bind(sj_p2);
        self.buf.cbz(true, 9, sj_p2_done);
        // If x11 != 0, copy sep bytes
        let sj_skip_sep = self.buf.new_label();
        self.buf.cbz(true, 11, sj_skip_sep);
        self.buf.ldr_uoff64(12, 20, 0); // sep.len
        self.buf.add_imm64(13, 20, 8); // sep.bytes
        self.buf.movz(14, 0, 0);
        let sj_sep_cp = self.buf.new_label();
        let sj_sep_done = self.buf.new_label();
        self.buf.bind(sj_sep_cp);
        self.buf.cmp_reg(true, 14, 12);
        self.buf.b_cond(Cond::Ge, sj_sep_done);
        self.buf.ldrb_reg(15, 13, 14);
        self.buf.strb_reg(15, 10, 14);
        self.buf.add_imm64(14, 14, 1);
        self.buf.b(sj_sep_cp);
        self.buf.bind(sj_sep_done);
        self.buf.add_reg(true, 10, 10, 12);
        self.buf.bind(sj_skip_sep);
        // Copy part bytes
        self.buf.ldr_uoff64(13, 9, 0); // part str
        self.buf.ldr_uoff64(12, 13, 0); // part.len
        self.buf.add_imm64(13, 13, 8); // part.bytes
        self.buf.movz(14, 0, 0);
        let sj_part_cp = self.buf.new_label();
        let sj_part_done = self.buf.new_label();
        self.buf.bind(sj_part_cp);
        self.buf.cmp_reg(true, 14, 12);
        self.buf.b_cond(Cond::Ge, sj_part_done);
        self.buf.ldrb_reg(15, 13, 14);
        self.buf.strb_reg(15, 10, 14);
        self.buf.add_imm64(14, 14, 1);
        self.buf.b(sj_part_cp);
        self.buf.bind(sj_part_done);
        self.buf.add_reg(true, 10, 10, 12);
        self.buf.add_imm64(11, 11, 1);
        self.buf.ldr_uoff64(9, 9, 8);
        self.buf.b(sj_p2);
        self.buf.bind(sj_p2_done);
        self.buf.movz(15, 0, 0);
        self.buf.strb_uoff(15, 10, 0);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_array_from_list(x0 = List[A]) -> x0 = Array[A] ([u64 len, elem_0..])
        self.buf.bind(self.array_from_list_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.mov_reg(19, 0);
        self.buf.movz(20, 0, 0); // len
        self.buf.mov_reg(9, 19);
        let afl_cnt = self.buf.new_label();
        let afl_cnt_done = self.buf.new_label();
        self.buf.bind(afl_cnt);
        self.buf.cbz(true, 9, afl_cnt_done);
        self.buf.add_imm64(20, 20, 1);
        self.buf.ldr_uoff64(9, 9, 8);
        self.buf.b(afl_cnt);
        self.buf.bind(afl_cnt_done);
        self.buf.add_imm64(0, 20, 1);
        self.buf.lsl_imm64(0, 0, 3);
        self.buf.bl(self.alloc_helper);
        self.buf.str_uoff64(20, 0, 0);
        self.buf.mov_reg(9, 19);
        self.buf.movz(10, 1, 0);
        let afl_cp = self.buf.new_label();
        let afl_cp_done = self.buf.new_label();
        self.buf.bind(afl_cp);
        self.buf.cbz(true, 9, afl_cp_done);
        self.buf.ldr_uoff64(11, 9, 0);
        self.buf.str_reg_lsl3(11, 0, 10);
        self.buf.add_imm64(10, 10, 1);
        self.buf.ldr_uoff64(9, 9, 8);
        self.buf.b(afl_cp);
        self.buf.bind(afl_cp_done);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_array_to_list(x0 = Array[A]) -> x0 = List[A]
        self.buf.bind(self.array_to_list_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.mov_reg(19, 0); // arr
        self.buf.ldr_uoff64(20, 19, 0); // idx = len
        self.buf.movz(21, 0, 0); // list = NULL
        let atl_lp = self.buf.new_label();
        let atl_done = self.buf.new_label();
        self.buf.bind(atl_lp);
        self.buf.cbz(true, 20, atl_done);
        self.buf.movz(0, 16, 0);
        self.buf.bl(self.alloc_helper);
        self.buf.ldr_reg_lsl3(9, 19, 20);
        self.buf.str_uoff64(9, 0, 0);
        self.buf.str_uoff64(21, 0, 8);
        self.buf.mov_reg(21, 0);
        self.buf.sub_imm64(20, 20, 1);
        self.buf.b(atl_lp);
        self.buf.bind(atl_done);
        self.buf.mov_reg(0, 21);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_array_get(x0 = Array[A], x1 = i32 index) -> x0 = Option[A]
        self.buf.bind(self.array_get_helper);
        self.buf.sxtw(1, 1);
        self.buf.ldr_uoff64(9, 0, 0); // len
        let ag_oob = self.buf.new_label();
        self.buf.cmp_reg(true, 1, 9);
        self.buf.b_cond(Cond::Cs, ag_oob); // unsigned >= covers < 0 and >= len
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.add_imm64(10, 1, 1);
        self.buf.ldr_reg_lsl3(19, 0, 10);
        self.buf.movz(0, 16, 0);
        self.buf.bl(self.alloc_helper);
        self.buf.movz(9, 0, 0); // Some tag = 0
        self.buf.str_uoff64(9, 0, 0);
        self.buf.str_uoff64(19, 0, 8);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();
        self.buf.bind(ag_oob);
        self.buf.adr(0, option_none);
        self.buf.ret();

        // _em_array_set(x0 = Array[A], x1 = i32 index, x2 = value) -> x0 = Array[A]
        self.buf.bind(self.array_set_helper);
        self.buf.sxtw(1, 1);
        self.buf.ldr_uoff64(9, 0, 0);
        self.buf.cmp_reg(true, 1, 9);
        self.buf.b_cond(Cond::Cs, self.defect_array_bounds);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.mov_reg(19, 0); // old arr
        self.buf.mov_reg(20, 1); // index
        self.buf.mov_reg(21, 2); // value
        self.buf.ldr_uoff64(22, 19, 0); // len
        self.buf.add_imm64(0, 22, 1);
        self.buf.lsl_imm64(0, 0, 3);
        self.buf.bl(self.alloc_helper);
        self.buf.movz(10, 0, 0);
        let aset_cp = self.buf.new_label();
        let aset_cp_done = self.buf.new_label();
        self.buf.bind(aset_cp);
        self.buf.cmp_reg(true, 10, 22);
        self.buf.b_cond(Cond::Gt, aset_cp_done);
        self.buf.ldr_reg_lsl3(11, 19, 10);
        self.buf.str_reg_lsl3(11, 0, 10);
        self.buf.add_imm64(10, 10, 1);
        self.buf.b(aset_cp);
        self.buf.bind(aset_cp_done);
        self.buf.add_imm64(10, 20, 1);
        self.buf.str_reg_lsl3(21, 0, 10);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_array_slice(x0 = Array[A], x1 = i32 from, x2 = i32 to) -> x0 = Array[A]
        self.buf.bind(self.array_slice_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.mov_reg(19, 0); // arr
        self.buf.ldr_uoff64(9, 19, 0); // n
        self.buf.sxtw(20, 1); // from
        self.buf.sxtw(21, 2); // to
        let f_ge0 = self.buf.new_label();
        self.buf.cmp_imm(true, 20, 0);
        self.buf.b_cond(Cond::Ge, f_ge0);
        self.buf.movz(20, 0, 0);
        self.buf.bind(f_ge0);
        let f_len = self.buf.new_label();
        self.buf.cmp_reg(true, 20, 9);
        self.buf.b_cond(Cond::Le, f_len);
        self.buf.mov_reg(20, 9);
        self.buf.bind(f_len);
        let t_ge0 = self.buf.new_label();
        self.buf.cmp_imm(true, 21, 0);
        self.buf.b_cond(Cond::Ge, t_ge0);
        self.buf.movz(21, 0, 0);
        self.buf.bind(t_ge0);
        let t_len = self.buf.new_label();
        self.buf.cmp_reg(true, 21, 9);
        self.buf.b_cond(Cond::Le, t_len);
        self.buf.mov_reg(21, 9);
        self.buf.bind(t_len);
        self.buf.sub_reg(true, 22, 21, 20);
        let cnt_ok = self.buf.new_label();
        self.buf.cmp_imm(true, 22, 0);
        self.buf.b_cond(Cond::Ge, cnt_ok);
        self.buf.movz(22, 0, 0);
        self.buf.bind(cnt_ok);
        self.buf.add_imm64(0, 22, 1);
        self.buf.lsl_imm64(0, 0, 3);
        self.buf.bl(self.alloc_helper);
        self.buf.str_uoff64(22, 0, 0);
        self.buf.movz(10, 0, 0);
        let sl_cp = self.buf.new_label();
        let sl_done = self.buf.new_label();
        self.buf.bind(sl_cp);
        self.buf.cmp_reg(true, 10, 22);
        self.buf.b_cond(Cond::Ge, sl_done);
        self.buf.add_reg(true, 11, 20, 10);
        self.buf.add_imm64(11, 11, 1);
        self.buf.ldr_reg_lsl3(12, 19, 11);
        self.buf.add_imm64(13, 10, 1);
        self.buf.str_reg_lsl3(12, 0, 13);
        self.buf.add_imm64(10, 10, 1);
        self.buf.b(sl_cp);
        self.buf.bind(sl_done);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_array_concat(x0 = List[Array[A]]) -> x0 = Array[A]
        self.buf.bind(self.array_concat_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.mov_reg(19, 0); // parts
        self.buf.movz(20, 0, 0); // total
        self.buf.mov_reg(9, 19);
        let ac_p1 = self.buf.new_label();
        let ac_p1_done = self.buf.new_label();
        self.buf.bind(ac_p1);
        self.buf.cbz(true, 9, ac_p1_done);
        self.buf.ldr_uoff64(10, 9, 0); // part arr
        self.buf.ldr_uoff64(11, 10, 0); // part len
        self.buf.add_reg(true, 20, 20, 11);
        self.buf.ldr_uoff64(9, 9, 8);
        self.buf.b(ac_p1);
        self.buf.bind(ac_p1_done);
        self.buf.add_imm64(0, 20, 1);
        self.buf.lsl_imm64(0, 0, 3);
        self.buf.bl(self.alloc_helper);
        self.buf.str_uoff64(20, 0, 0);
        self.buf.mov_reg(9, 19);
        self.buf.movz(10, 1, 0); // dst word idx
        let ac_outer = self.buf.new_label();
        let ac_done = self.buf.new_label();
        self.buf.bind(ac_outer);
        self.buf.cbz(true, 9, ac_done);
        self.buf.ldr_uoff64(11, 9, 0); // part arr
        self.buf.ldr_uoff64(12, 11, 0); // part len
        self.buf.movz(13, 1, 0);
        let ac_inner = self.buf.new_label();
        let ac_inner_done = self.buf.new_label();
        self.buf.bind(ac_inner);
        self.buf.cmp_reg(true, 13, 12);
        self.buf.b_cond(Cond::Gt, ac_inner_done);
        self.buf.ldr_reg_lsl3(14, 11, 13);
        self.buf.str_reg_lsl3(14, 0, 10);
        self.buf.add_imm64(10, 10, 1);
        self.buf.add_imm64(13, 13, 1);
        self.buf.b(ac_inner);
        self.buf.bind(ac_inner_done);
        self.buf.ldr_uoff64(9, 9, 8);
        self.buf.b(ac_outer);
        self.buf.bind(ac_done);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_array_map_range(x0 = i32 lo, x1 = i32 hi, x2 = closure_f) -> x0 = Array[A]
        self.buf.bind(self.array_map_range_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.stp_pre(23, 24, 31, -16);
        self.buf.sxtw(19, 0); // lo
        self.buf.sxtw(9, 1); // hi
        self.buf.mov_reg(20, 2); // closure_f
        self.buf.sub_reg(true, 21, 9, 19); // count = hi - lo
        let mr_ok = self.buf.new_label();
        self.buf.cmp_imm(true, 21, 0);
        self.buf.b_cond(Cond::Ge, mr_ok);
        self.buf.movz(21, 0, 0);
        self.buf.bind(mr_ok);
        self.buf.add_imm64(0, 21, 1);
        self.buf.lsl_imm64(0, 0, 3);
        self.buf.bl(self.alloc_helper);
        self.buf.mov_reg(22, 0); // out arr
        self.buf.str_uoff64(21, 22, 0);
        self.buf.movz(23, 0, 0); // i = 0
        let mr_lp = self.buf.new_label();
        let mr_done = self.buf.new_label();
        self.buf.bind(mr_lp);
        self.buf.cmp_reg(true, 23, 21);
        self.buf.b_cond(Cond::Ge, mr_done);
        self.buf.mov_reg(0, 20); // env = closure_f
        self.buf.add_reg(false, 1, 19, 23); // wrapping i32: lo + i
        self.buf.movz(2, 0, 0); // null ev if closure expects one
        self.buf.ldr_uoff64(16, 20, 0);
        self.buf.blr(16);
        self.buf.add_imm64(10, 23, 1);
        self.buf.str_reg_lsl3(0, 22, 10);
        self.buf.add_imm64(23, 23, 1);
        self.buf.b(mr_lp);
        self.buf.bind(mr_done);
        self.buf.mov_reg(0, 22);
        self.buf.ldp_post(23, 24, 31, 16);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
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

        // Assign an 8-byte stack slot below x29 for every VarId in `f.vars`.
        let mut slots = FxHashMap::default();
        let mut next_off: i32 = 8;
        for (vid, _) in f.vars.iter() {
            slots.insert(vid, next_off);
            next_off += 8;
        }
        let raw_bytes = (next_off - 8) as usize;
        // Reserve 16-byte aligned local space below x29 (plus 16 bytes for saved x29/x30).
        let frame_size = ((raw_bytes + 15) & !15) as u32;
        let epilogue = self.buf.new_label();
        let mut ctx = FnCtx {
            slots,
            frame_size,
            blocks: FxHashMap::default(),
            loops: Vec::new(),
            epilogue,
        };

        // Prologue: push x29, x30; x29 = sp; sp -= frame_size
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.mov_sp_to_reg(29);
        self.sub_sp(ctx.frame_size);

        // Spill incoming register params x0..x7 into their frame slots.
        for (idx, &param_id) in f.params.iter().enumerate() {
            self.store_var(&ctx, param_id, idx as u32);
        }

        self.emit_seq(f, &mut ctx, body, None);

        // Epilogue: sp = x29; pop x29, x30; ret
        self.buf.bind(ctx.epilogue);
        self.buf.mov_reg_to_sp(29);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();
    }

    fn sub_sp(&mut self, mut bytes: u32) {
        while bytes > 0 {
            let step = bytes.min(4080);
            self.buf.sub_imm64(31, 31, step);
            bytes -= step;
        }
    }

    fn store_var(&mut self, ctx: &FnCtx, var: VarId, reg: u32) {
        let off = ctx.slots[&var];
        if off <= 256 {
            self.buf.stur64(reg, 29, -off);
        } else {
            // x17 = x29 - off (x17 is intra-procedural scratch; never touches x18!)
            self.buf.load_imm64(17, off as u64);
            self.buf.sub_reg(true, 17, 29, 17);
            self.buf.str_uoff64(reg, 17, 0);
        }
    }

    fn load_var(&mut self, ctx: &FnCtx, var: VarId, reg: u32) {
        let off = ctx.slots[&var];
        if off <= 256 {
            self.buf.ldur64(reg, 29, -off);
        } else {
            self.buf.load_imm64(17, off as u64);
            self.buf.sub_reg(true, 17, 29, 17);
            self.buf.ldr_uoff64(reg, 17, 0);
        }
    }

    fn load_operand(&mut self, ctx: &FnCtx, op: &Operand, reg: u32) {
        match op {
            Operand::Var(v) => self.load_var(ctx, *v, reg),
            Operand::Const(c) => match c {
                Const::Int(i) => self.buf.load_imm64(reg, (*i as i64) as u64),
                Const::Int64(i) => self.buf.load_imm64(reg, *i as u64),
                Const::Float(fv) => self.buf.load_imm64(reg, fv.to_bits()),
                Const::Bool(b) => self.buf.movz(reg, u16::from(*b), 0),
                Const::String(s) => {
                    let lbl = self.intern_string(s);
                    self.buf.adr(reg, lbl);
                }
                Const::Unit => self.buf.movz(reg, 0, 0),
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
                    self.load_operand(ctx, op, 9);
                    self.store_var(ctx, dst, 9);
                }
            }
            Term::Return(val) => {
                if let Some(op) = val {
                    self.load_operand(ctx, op, 0);
                } else {
                    self.buf.movz(0, 0, 0);
                }
                self.buf.b(ctx.epilogue);
            }
            Term::Break { label, value } => {
                if let Some(&(exit_lbl, dst_opt)) = ctx.blocks.get(label) {
                    if let (Some(dst), Some(op)) = (dst_opt, value) {
                        self.load_operand(ctx, op, 9);
                        self.store_var(ctx, dst, 9);
                    }
                    self.buf.b(exit_lbl);
                } else {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Internal,
                        format!("unknown break label in `{}`", f.name),
                    ));
                }
            }
            Term::Recur(args) => {
                if let Some((hdr_lbl, loop_vars)) = ctx.loops.last().cloned() {
                    // Evaluate all new loop args first into temp stack slots so parallel rebinding
                    // never clobbers a loop var read by a later argument!
                    let n = args.len();
                    let tmp_bytes = (((n * 8) + 15) & !15) as u32;
                    self.sub_sp(tmp_bytes);
                    for (i, op) in args.iter().enumerate() {
                        self.load_operand(ctx, op, 9);
                        self.buf.str_uoff64(9, 31, (i * 8) as u32);
                    }
                    for (i, &lv) in loop_vars.iter().enumerate() {
                        self.buf.ldr_uoff64(9, 31, (i * 8) as u32);
                        self.store_var(ctx, lv, 9);
                    }
                    // Restore sp to frame bottom before jumping back (constant stack!).
                    let mut rem = tmp_bytes;
                    while rem > 0 {
                        let step = rem.min(4080);
                        self.buf.add_imm64(31, 31, step);
                        rem -= step;
                    }
                    self.buf.b(hdr_lbl);
                } else {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Internal,
                        format!("`recur` outside loop in `{}`", f.name),
                    ));
                }
            }
            Term::Unwind => {
                // Pending defect already reported by `RuntimeOp::Defect`; exit 101 if reached.
                self.buf.movz(0, 101, 0);
                self.buf.bl(self.exit_helper);
            }
            Term::Unreachable => {
                self.buf.movz(0, 101, 0);
                self.buf.bl(self.exit_helper);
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
                self.load_operand(ctx, op, 0);
                self.buf.b(self.defect_str_helper);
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
                self.load_operand(ctx, cond, 9);
                self.buf.cbz(false, 9, else_lbl);
                self.emit_seq(f, ctx, *then, *dst);
                self.buf.b(end_lbl);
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

                self.load_var(ctx, scrut_var, 9);
                if matches!(*on, SwitchOn::Tag(_)) && f.vars[scrut_var].repr == Repr::Ref {
                    // Heap enum object: word 0 stores the variant tag.
                    self.buf.ldr_uoff64(9, 9, 0);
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
                        self.buf.load_imm64(10, key_val);
                        self.buf.cmp_reg(is64, 9, 10);
                        self.buf.b_cond(Cond::Eq, lbl);
                    }
                }
                self.buf.b(default_lbl);

                for (case, &lbl) in cases.iter().zip(&case_labels) {
                    self.buf.bind(lbl);
                    self.emit_seq(f, ctx, case.body, *dst);
                    self.buf.b(end_lbl);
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
                    self.load_operand(ctx, init, 9);
                    self.store_var(ctx, v, 9);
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
            Stmt::Dup(_) | Stmt::Drop(_) => {
                // Static rodata strings and scalar values need no RC; heap RC arrives with allocator.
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

    fn emit_value(&mut self, f: &Function, ctx: &mut FnCtx, dst: Option<VarId>, value: &Value) {
        match value {
            Value::Const(c) => {
                if let Some(d) = dst {
                    self.load_operand(ctx, &Operand::Const(c.clone()), 9);
                    self.store_var(ctx, d, 9);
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
                            self.load_operand(ctx, arg, i as u32);
                        }
                        let lbl = self.fn_labels[target_id];
                        self.buf.bl(lbl);
                        if let Some(d) = dst {
                            self.store_var(ctx, d, 0);
                        }
                    }
                    Callee::Indirect(cls_var) => {
                        if args.len() > 7 {
                            self.errors.push(AsmError::new(
                                AsmErrorKind::Unsupported,
                                format!(
                                    "closure call with {} args (> 7) in `{}`",
                                    args.len(),
                                    f.name
                                ),
                            ));
                            return;
                        }
                        self.load_var(ctx, *cls_var, 0);
                        for (i, arg) in args.iter().enumerate() {
                            self.load_operand(ctx, arg, (i + 1) as u32);
                        }
                        // Closure object layout: [fn_ptr, capture_0, capture_1, ...]
                        self.buf.ldr_uoff64(16, 0, 0);
                        self.buf.blr(16);
                        if let Some(d) = dst {
                            self.store_var(ctx, d, 0);
                        }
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
            }
            Value::Runtime { op, args } => match op {
                RuntimeOp::DebugPrint => {
                    if let Some(arg) = args.first() {
                        let nl = self.intern_string("\n");
                        self.load_operand(ctx, arg, 0);
                        self.buf.bl(self.write_stderr_helper);
                        self.buf.adr(0, nl);
                        self.buf.bl(self.write_stderr_helper);
                    }
                }
                RuntimeOp::Defect | RuntimeOp::DefectAt => {
                    if let Some(arg) = args.first() {
                        self.load_operand(ctx, arg, 0);
                        self.buf.b(self.defect_str_helper);
                    }
                }
                RuntimeOp::ShowString => {
                    if let (Some(d), Some(arg)) = (dst, args.first()) {
                        let q = self.intern_string("\"");
                        self.buf.adr(0, q);
                        self.load_operand(ctx, arg, 1);
                        self.buf.bl(self.concat2_helper);
                        self.buf.adr(1, q);
                        self.buf.bl(self.concat2_helper);
                        self.store_var(ctx, d, 0);
                    }
                }
                RuntimeOp::Concat => {
                    if let (Some(d), Some((first, rest))) = (dst, args.split_first()) {
                        self.load_operand(ctx, first, 0);
                        self.store_var(ctx, d, 0);
                        for part in rest {
                            self.load_var(ctx, d, 0);
                            self.load_operand(ctx, part, 1);
                            self.buf.bl(self.concat2_helper);
                            self.store_var(ctx, d, 0);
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
                        // Unit-only enum (all variants have 0 fields): immediate integer tag.
                        self.buf.load_imm64(9, ctor.variant as u64);
                        self.store_var(ctx, d, 9);
                    } else {
                        // Heap enum/record object: [u64 tag, field_0, field_1, ...]
                        let bytes = ((1 + args.len()) * 8) as u64;
                        self.buf.load_imm64(0, bytes);
                        self.buf.bl(self.alloc_helper);
                        self.store_var(ctx, d, 0);
                        self.buf.load_imm64(9, ctor.variant as u64);
                        self.buf.str_uoff64(9, 0, 0);
                        for (i, arg) in args.iter().enumerate() {
                            self.load_operand(ctx, arg, 9);
                            self.load_var(ctx, d, 10);
                            self.buf.str_uoff64(9, 10, ((i + 1) * 8) as u32);
                        }
                    }
                }
            }
            Value::Field { base, index, .. } => {
                if let Some(d) = dst {
                    self.load_var(ctx, *base, 10);
                    self.buf.ldr_uoff64(9, 10, ((*index + 1) * 8) as u32);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::Tag(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, 9);
                    if f.vars[*v].repr == Repr::Ref {
                        self.buf.ldr_uoff64(9, 9, 0);
                    }
                    self.store_var(ctx, d, 9);
                }
            }
            Value::Coerce(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, 9);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::Tuple(elems) => {
                if let Some(d) = dst {
                    if elems.is_empty() {
                        self.buf.movz(9, 0, 0);
                        self.store_var(ctx, d, 9);
                    } else {
                        let bytes = (elems.len() * 8) as u64;
                        self.buf.load_imm64(0, bytes);
                        self.buf.bl(self.alloc_helper);
                        self.store_var(ctx, d, 0);
                        for (i, elem) in elems.iter().enumerate() {
                            self.load_operand(ctx, elem, 9);
                            self.load_var(ctx, d, 10);
                            self.buf.str_uoff64(9, 10, (i * 8) as u32);
                        }
                    }
                }
            }
            Value::TupleGet { base, index } => {
                if let Some(d) = dst {
                    self.load_var(ctx, *base, 10);
                    self.buf.ldr_uoff64(9, 10, (*index * 8) as u32);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::List { elems, tail } => {
                if let Some(d) = dst {
                    // Cons cell layout: [head: u64, tail_ptr: u64]; empty list = 0 (NULL).
                    if let Some(t) = tail {
                        self.load_operand(ctx, t, 9);
                    } else {
                        self.buf.movz(9, 0, 0);
                    }
                    self.store_var(ctx, d, 9);
                    for elem in elems.iter().rev() {
                        self.buf.movz(0, 16, 0);
                        self.buf.bl(self.alloc_helper);
                        self.buf.mov_reg(11, 0);
                        self.load_operand(ctx, elem, 9);
                        self.load_var(ctx, d, 10);
                        self.buf.str_uoff64(9, 11, 0);
                        self.buf.str_uoff64(10, 11, 8);
                        self.store_var(ctx, d, 11);
                    }
                }
            }
            Value::ListIsEmpty(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, 9);
                    self.buf.cmp_imm(true, 9, 0);
                    self.buf.cset(9, Cond::Eq);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::ListHead(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, 10);
                    self.buf.ldr_uoff64(9, 10, 0);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::ListTail(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, 10);
                    self.buf.ldr_uoff64(9, 10, 8);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::MakeClosure { function, captures } => {
                if let Some(d) = dst {
                    // Closure layout: [fn_ptr: u64, capture_0, capture_1, ...]
                    let bytes = ((1 + captures.len()) * 8) as u64;
                    self.buf.load_imm64(0, bytes);
                    self.buf.bl(self.alloc_helper);
                    self.store_var(ctx, d, 0);
                    let fn_lbl = self.fn_labels[function];
                    self.buf.adr(9, fn_lbl);
                    self.buf.str_uoff64(9, 0, 0);
                    for (i, &cap) in captures.iter().enumerate() {
                        self.load_var(ctx, cap, 9);
                        self.load_var(ctx, d, 10);
                        self.buf.str_uoff64(9, 10, ((i + 1) * 8) as u32);
                    }
                }
            }
            Value::EnvGet { env, index } => {
                if let Some(d) = dst {
                    self.load_var(ctx, *env, 10);
                    self.buf.ldr_uoff64(9, 10, ((*index + 1) * 8) as u32);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::EvExtend { base, bindings } if base.is_none() && bindings.is_empty() => {
                // Empty evidence table is NULL (0), passed to pure function values.
                if let Some(d) = dst {
                    self.buf.movz(9, 0, 0);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::FnRef(_)
            | Value::Closure(_)
            | Value::EvLookup { .. }
            | Value::EvExtend { .. }
            | Value::Handler { .. }
            | Value::Fiber { .. }
            | Value::IsError { .. }
            | Value::AsError { .. } => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    format!(
                        "effect/error construct in `{}` is not supported on target `asm` yet",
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
                self.load_operand(ctx, &args[0], 9);
                self.buf.neg_reg(is64, 9, 9);
                if is_u8 {
                    self.buf.and_u8_mask(9, 9);
                }
            }
            PrimOp::Not => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.cmp_imm(false, 9, 0);
                self.buf.cset(9, Cond::Eq);
            }
            PrimOp::Add => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.add_reg(is64, 9, 9, 10);
                if is_u8 {
                    self.buf.and_u8_mask(9, 9);
                }
            }
            PrimOp::Sub => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.sub_reg(is64, 9, 9, 10);
                if is_u8 {
                    self.buf.and_u8_mask(9, 9);
                }
            }
            PrimOp::Mul => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.mul_reg(is64, 9, 9, 10);
                if is_u8 {
                    self.buf.and_u8_mask(9, 9);
                }
            }
            PrimOp::Div => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                // Spec [target.number]: division by zero is a defect!
                self.buf.cbz(is64, 10, self.defect_div0);
                if is_unsigned {
                    self.buf.udiv_reg(is64, 9, 9, 10);
                } else {
                    self.buf.sdiv_reg(is64, 9, 9, 10);
                }
            }
            PrimOp::Rem => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.cbz(is64, 10, self.defect_div0);
                if is_unsigned {
                    self.buf.udiv_reg(is64, 11, 9, 10);
                } else {
                    self.buf.sdiv_reg(is64, 11, 9, 10);
                }
                self.buf.msub_reg(is64, 9, 11, 10, 9);
            }
            PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.cmp_reg(is64, 9, 10);
                let cond = match (op, is_unsigned) {
                    (PrimOp::Eq, _) => Cond::Eq,
                    (PrimOp::Ne, _) => Cond::Ne,
                    (PrimOp::Lt, false) => Cond::Lt,
                    (PrimOp::Le, false) => Cond::Le,
                    (PrimOp::Gt, false) => Cond::Gt,
                    (PrimOp::Ge, false) => Cond::Ge,
                    (PrimOp::Lt, true) => Cond::Cc,
                    (PrimOp::Le, true) => Cond::Ls,
                    (PrimOp::Gt, true) => Cond::Hi,
                    (PrimOp::Ge, true) => Cond::Cs,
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
                self.buf.cset(9, cond);
            }
        }
        if let Some(d) = dst {
            self.store_var(ctx, d, 9);
        }
    }

    fn emit_prim_f64(&mut self, ctx: &FnCtx, dst: Option<VarId>, op: PrimOp, args: &[Operand]) {
        self.load_operand(ctx, &args[0], 9);
        self.buf.fmov_d_from_x(0, 9);
        match op {
            PrimOp::Neg => {
                self.buf.fneg_d(0, 0);
                self.buf.fmov_x_from_d(9, 0);
            }
            PrimOp::Add => {
                self.load_operand(ctx, &args[1], 10);
                self.buf.fmov_d_from_x(1, 10);
                self.buf.fadd_d(0, 0, 1);
                self.buf.fmov_x_from_d(9, 0);
            }
            PrimOp::Sub => {
                self.load_operand(ctx, &args[1], 10);
                self.buf.fmov_d_from_x(1, 10);
                self.buf.fsub_d(0, 0, 1);
                self.buf.fmov_x_from_d(9, 0);
            }
            PrimOp::Mul => {
                self.load_operand(ctx, &args[1], 10);
                self.buf.fmov_d_from_x(1, 10);
                self.buf.fmul_d(0, 0, 1);
                self.buf.fmov_x_from_d(9, 0);
            }
            PrimOp::Div => {
                self.load_operand(ctx, &args[1], 10);
                self.buf.fmov_d_from_x(1, 10);
                self.buf.fdiv_d(0, 0, 1);
                self.buf.fmov_x_from_d(9, 0);
            }
            PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                self.load_operand(ctx, &args[1], 10);
                self.buf.fmov_d_from_x(1, 10);
                self.buf.fcmp_d(0, 1);
                // IEEE-754 NaN-exact AArch64 FP condition codes:
                // NaN yields NZCV=0011 -> Eq/Mi/Ls/Gt/Ge all False, Ne True!
                let cond = match op {
                    PrimOp::Eq => Cond::Eq,
                    PrimOp::Ne => Cond::Ne,
                    PrimOp::Lt => Cond::Mi,
                    PrimOp::Le => Cond::Ls,
                    PrimOp::Gt => Cond::Gt,
                    PrimOp::Ge => Cond::Ge,
                    PrimOp::Add
                    | PrimOp::Sub
                    | PrimOp::Mul
                    | PrimOp::Div
                    | PrimOp::Rem
                    | PrimOp::Neg
                    | PrimOp::Not => unreachable!(),
                };
                self.buf.cset(9, cond);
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
            self.store_var(ctx, d, 9);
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
            Builtin::Int64FromInt => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.sxtw(9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::Int64ToInt | Builtin::UIntFromIntBits | Builtin::UIntToIntBits => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.sxtw(9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::UInt8ToInt | Builtin::UInt8FromIntBits => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.and_u8_mask(9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::UIntToInt64 | Builtin::UInt64FromUInt => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.uxtw(9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::UInt64FromInt64Bits | Builtin::UInt64ToInt64Bits => {
                self.load_operand(ctx, &args[0], 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::IntBitAnd | Builtin::UIntBitAnd | Builtin::UInt8BitAnd => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.and_reg(false, 9, 9, 10);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::IntBitOr | Builtin::UIntBitOr | Builtin::UInt8BitOr => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.orr_reg(false, 9, 9, 10);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::IntBitXor | Builtin::UIntBitXor | Builtin::UInt8BitXor => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.eor_reg(false, 9, 9, 10);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::IntBitNot | Builtin::UIntBitNot => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.mvn_reg(false, 9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::UInt8BitNot => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.mvn_reg(false, 9, 9);
                self.buf.and_u8_mask(9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::Int64BitAnd | Builtin::UInt64BitAnd => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.and_reg(true, 9, 9, 10);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::Int64BitOr | Builtin::UInt64BitOr => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.orr_reg(true, 9, 9, 10);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::Int64BitXor | Builtin::UInt64BitXor => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.eor_reg(true, 9, 9, 10);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::Int64BitNot | Builtin::UInt64BitNot => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.mvn_reg(true, 9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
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
                let (is64, width, is_u8, is_left, is_signed_right) =
                    if matches!(op, Builtin::IntShiftLeft | Builtin::UIntShiftLeft) {
                        (false, 32u32, false, true, false)
                    } else if matches!(op, Builtin::IntShiftRight) {
                        (false, 32u32, false, false, true)
                    } else if matches!(op, Builtin::IntShiftRightUnsigned | Builtin::UIntShiftRight)
                    {
                        (false, 32u32, false, false, false)
                    } else if matches!(op, Builtin::UInt8ShiftLeft) {
                        (false, 8u32, true, true, false)
                    } else if matches!(op, Builtin::UInt8ShiftRight) {
                        (false, 8u32, true, false, false)
                    } else if matches!(op, Builtin::Int64ShiftLeft | Builtin::UInt64ShiftLeft) {
                        (true, 64u32, false, true, false)
                    } else if matches!(op, Builtin::Int64ShiftRight) {
                        (true, 64u32, false, false, true)
                    } else {
                        (true, 64u32, false, false, false)
                    };
                self.load_operand(ctx, &args[0], 9);
                if is_u8 {
                    self.buf.and_u8_mask(9, 9);
                }
                self.load_operand(ctx, &args[1], 10);
                // Spec [target.number]: negative shift count -> defect!
                self.buf.cmp_imm(false, 10, 0);
                self.buf.b_cond(Cond::Lt, self.defect_shift);
                let clamped = self.buf.new_label();
                let done = self.buf.new_label();
                self.buf.cmp_imm(false, 10, width);
                self.buf.b_cond(Cond::Ge, clamped);
                if is_left {
                    self.buf.lslv_reg(is64, 9, 9, 10);
                    if is_u8 {
                        self.buf.and_u8_mask(9, 9);
                    }
                } else if is_signed_right {
                    self.buf.asrv_reg(is64, 9, 9, 10);
                } else {
                    self.buf.lsrv_reg(is64, 9, 9, 10);
                }
                self.buf.b(done);
                self.buf.bind(clamped);
                if is_signed_right {
                    self.buf.movz(11, (width - 1) as u16, 0);
                    self.buf.asrv_reg(is64, 9, 9, 11);
                } else {
                    self.buf.movz(9, 0, 0);
                }
                self.buf.bind(done);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::FloatFromInt => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.scvtf_d_from_w(0, 9);
                self.buf.fmov_x_from_d(9, 0);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::FloatFloor
            | Builtin::FloatCeil
            | Builtin::FloatRound
            | Builtin::FloatTruncate => {
                // Exact spec [target.number]: check NaN & coarse bounds, convert to i64 using
                // exact rounding mode, then check the rounded result fits in [INT32_MIN, INT32_MAX].
                self.load_operand(ctx, &args[0], 9);
                self.buf.fmov_d_from_x(0, 9);
                self.buf.fcmp_d(0, 0);
                self.buf.b_cond(Cond::Vs, self.defect_float_range);
                self.buf.load_imm64(10, (-2_147_483_649.0_f64).to_bits());
                self.buf.fmov_d_from_x(1, 10);
                self.buf.fcmp_d(0, 1);
                self.buf.b_cond(Cond::Mi, self.defect_float_range);
                self.buf.load_imm64(10, (2_147_483_649.0_f64).to_bits());
                self.buf.fmov_d_from_x(1, 10);
                self.buf.fcmp_d(0, 1);
                self.buf.b_cond(Cond::Gt, self.defect_float_range);
                if op == Builtin::FloatFloor {
                    self.buf.fcvtms_from_d(true, 9, 0);
                } else if op == Builtin::FloatCeil {
                    self.buf.fcvtps_from_d(true, 9, 0);
                } else if op == Builtin::FloatRound {
                    self.buf.fcvtas_from_d(true, 9, 0);
                } else {
                    self.buf.fcvtzs_from_d(true, 9, 0);
                }
                self.buf.load_imm64(10, (i32::MIN as i64) as u64);
                self.buf.cmp_reg(true, 9, 10);
                self.buf.b_cond(Cond::Lt, self.defect_float_range);
                self.buf.load_imm64(10, (i32::MAX as i64) as u64);
                self.buf.cmp_reg(true, 9, 10);
                self.buf.b_cond(Cond::Gt, self.defect_float_range);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::StringByteSize => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.ldr_uoff64(9, 9, 0);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::StringAppend => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.buf.bl(self.concat2_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringJoin => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.buf.bl(self.string_join_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArrayFromList => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.array_from_list_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArrayToList => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.array_to_list_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArraySize => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.ldr_uoff64(9, 9, 0);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::ArrayGet => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.buf.bl(self.array_get_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArrayGetOr => {
                self.load_operand(ctx, &args[0], 9); // arr
                self.load_operand(ctx, &args[1], 10); // idx
                self.buf.sxtw(10, 10);
                self.buf.ldr_uoff64(11, 9, 0); // len
                let oob = self.buf.new_label();
                let done = self.buf.new_label();
                self.buf.cmp_reg(true, 10, 11);
                self.buf.b_cond(Cond::Cs, oob);
                self.buf.add_imm64(10, 10, 1);
                self.buf.ldr_reg_lsl3(9, 9, 10);
                self.buf.b(done);
                self.buf.bind(oob);
                self.load_operand(ctx, &args[2], 9);
                self.buf.bind(done);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::ArrayLoadUnchecked => {
                self.load_operand(ctx, &args[0], 9);
                self.load_operand(ctx, &args[1], 10);
                self.buf.sxtw(10, 10);
                self.buf.add_imm64(10, 10, 1);
                self.buf.ldr_reg_lsl3(9, 9, 10);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::ArraySet => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.load_operand(ctx, &args[2], 2);
                self.buf.bl(self.array_set_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArraySlice => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.load_operand(ctx, &args[2], 2);
                self.buf.bl(self.array_slice_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArrayConcat => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.array_concat_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArrayMapRange => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.load_operand(ctx, &args[2], 2);
                self.buf.bl(self.array_map_range_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::IntToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.sxtw(0, 0);
                self.buf.bl(self.int_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::Int64ToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.int_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::UInt8ToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.and_u8_mask(0, 0);
                self.buf.bl(self.uint_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::UIntToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.uxtw(0, 0);
                self.buf.bl(self.uint_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::UInt64ToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.uint_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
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
