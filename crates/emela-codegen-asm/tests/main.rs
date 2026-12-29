use emela_codegen_asm::container::{elf64, macho, pe32};
use emela_codegen_asm::isa::{aarch64, x86_64};
use emela_codegen_asm::platform::Platform;

#[test]
fn encodes_aarch64_core_instructions_and_branches_bit_accurately() {
    let mut buf = aarch64::AArch64Buf::new();
    let skip = buf.new_label();
    buf.movz(0, 42, 0); // 0xD2800540
    buf.add_imm64(0, 0, 1); // 0x91000400
    buf.b(skip); // offset +2 words -> 0x14000002
    buf.movz(0, 99, 0);
    buf.bind(skip);
    buf.ret(); // 0xD65F03C0

    let bytes = buf.finish().expect("encode");
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    assert_eq!(
        words,
        vec![
            0xD280_0540,
            0x9100_0400,
            0x1400_0002,
            0xD280_0C60,
            0xD65F_03C0
        ]
    );
}

#[test]
fn encodes_x86_64_instructions_and_rel32_branches() {
    let mut buf = x86_64::X86_64Buf::new();
    let target = buf.new_label();
    buf.mov_imm32(x86_64::Reg::Rax, 60); // B8 3C 00 00 00
    buf.jmp(target); // E9 01 00 00 00
    buf.ret(); // C3 (1 byte skipped)
    buf.bind(target);
    buf.syscall(); // 0F 05
    let bytes = buf.finish().expect("encode x86_64");
    assert_eq!(
        bytes,
        vec![
            0xB8, 0x3C, 0x00, 0x00, 0x00, 0xE9, 0x01, 0x00, 0x00, 0x00, 0xC3, 0x0F, 0x05
        ]
    );
}

#[test]
fn emits_valid_elf64_headers_for_x86_64_and_64k_aligned_aarch64() {
    let dummy_code = [0xC3u8; 4];
    let elf_x64 = elf64::emit_static_executable(elf64::EM_X86_64, &dummy_code, 0);
    assert_eq!(&elf_x64[0..4], b"\x7FELF");
    assert_eq!(
        u16::from_le_bytes([elf_x64[18], elf_x64[19]]),
        elf64::EM_X86_64
    );
    // p_align at phdr offset 64 + 48 = 112
    let align_x64 = u64::from_le_bytes(elf_x64[112..120].try_into().unwrap());
    assert_eq!(align_x64, 0x1000);

    let elf_arm = elf64::emit_static_executable(elf64::EM_AARCH64, &dummy_code, 0);
    assert_eq!(
        u16::from_le_bytes([elf_arm[18], elf_arm[19]]),
        elf64::EM_AARCH64
    );
    let align_arm = u64::from_le_bytes(elf_arm[112..120].try_into().unwrap());
    assert_eq!(align_arm, 0x1_0000);
}

#[test]
fn emits_valid_pe32_plus_with_kernel32_imports_and_reloc() {
    let imports = pe32::build_kernel32_imports(&["ExitProcess", "GetStdHandle", "WriteFile"]);
    let code = [0xC3u8; 4];
    let exe = pe32::emit_pe32_executable(&code, 0, &imports);
    assert_eq!(&exe[0..2], b"MZ");
    assert_eq!(&exe[0x40..0x44], b"PE\0\0");
    // Machine = AMD64 (0x8664), Optional Header Magic = PE32+ (0x020B)
    assert_eq!(u16::from_le_bytes([exe[0x44], exe[0x45]]), 0x8664);
    assert_eq!(u16::from_le_bytes([exe[0x58], exe[0x59]]), 0x020B);
}

#[test]
fn emits_self_signed_macos_arm64_macho_and_runs_directly_when_on_macos_arm64() {
    let mut buf = aarch64::AArch64Buf::new();
    // _start: exit(42) via Darwin BSD SYS_exit = 1
    buf.movz(0, 42, 0);
    buf.movz(16, 1, 0);
    buf.svc(0x80);
    let code = buf.finish().expect("encode");
    let exe = macho::emit_arm64_executable(&code, 0, "emela-asm-test");

    assert_eq!(
        u32::from_le_bytes(exe[0..4].try_into().unwrap()),
        0xFEED_FACF
    );
    assert!(exe.len() > 0x4000);

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use std::os::unix::fs::PermissionsExt;
        let path = std::env::temp_dir().join(format!(
            "emela_codegen_asm_exec_test_{}",
            std::process::id()
        ));
        std::fs::write(&path, &exe).expect("write binary");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod +x");
        let status = std::process::Command::new(&path)
            .status()
            .expect("run signed Mach-O");
        let _ = std::fs::remove_file(&path);
        assert_eq!(status.code(), Some(42));
    }
}

#[test]
fn platform_abi_matches_spec_requirements() {
    assert!(Platform::MacOsArm64.abi().reserve_x18);
    assert_eq!(Platform::MacOsArm64.abi().segment_align, 0x4000);
    assert_eq!(Platform::LinuxAarch64.abi().segment_align, 0x1_0000);
    assert_eq!(Platform::WindowsX86_64.abi().shadow_space, 32);
    assert_eq!(Platform::WindowsX86_64.abi().executable_name, "main.exe");
}

#[test]
fn compiles_core_ir_module_to_all_four_platforms() {
    use emela_codegen_asm::{Entry, compile_for_platform};

    // Build a minimal Core IR module (`main` returning unit) and emit executables for all 4 platforms.
    let mut core = emela_core::Module::default();
    let main_fn = emela_core::Function {
        origin: None,
        name: "main".to_owned(),
        exported: true,
        host_exports: Vec::new(),
        type_params: 0,
        set_params: Vec::new(),
        params: Vec::new(),
        ret: emela_core::TypeId::UNIT,
        fails: false,
        suspends: false,
        constant: false,
        external: None,
        sets: None,
        body: emela_core::Expr::Lit(emela_core::Lit::Unit),
    };
    core.functions.alloc(main_fn);

    let opts = emela_lir::opt::Options::default();

    let mac = compile_for_platform(&core, &Entry::Main, Platform::MacOsArm64, true, opts)
        .expect("macos-arm64");
    assert_eq!(mac.executable_name, "main");
    assert_eq!(
        u32::from_le_bytes(mac.executable[0..4].try_into().unwrap()),
        0xFEED_FACF
    );

    let l_arm = compile_for_platform(&core, &Entry::Main, Platform::LinuxAarch64, true, opts)
        .expect("linux-aarch64");
    assert_eq!(&l_arm.executable[0..4], b"\x7FELF");
    assert_eq!(
        u16::from_le_bytes([l_arm.executable[18], l_arm.executable[19]]),
        elf64::EM_AARCH64
    );

    let l_x64 = compile_for_platform(&core, &Entry::Main, Platform::LinuxX86_64, true, opts)
        .expect("linux-x86_64");
    assert_eq!(&l_x64.executable[0..4], b"\x7FELF");
    assert_eq!(
        u16::from_le_bytes([l_x64.executable[18], l_x64.executable[19]]),
        elf64::EM_X86_64
    );

    let win = compile_for_platform(&core, &Entry::Main, Platform::WindowsX86_64, true, opts)
        .expect("windows-x86_64");
    assert_eq!(win.executable_name, "main.exe");
    assert_eq!(&win.executable[0..2], b"MZ");
    assert_eq!(&win.executable[0x40..0x44], b"PE\0\0");
}

#[test]
fn aarch64_bit_exact_alu_div_shift_fp_and_syscall_encodings() {
    let mut buf = aarch64::AArch64Buf::new();
    // Integer ALU / div / rem / shifts / bitops / sign-zero extensions
    buf.add_reg(true, 0, 1, 2); // ADD X0, X1, X2       = 0x8B020020
    buf.sub_reg(false, 3, 4, 5); // SUB W3, W4, W5      = 0x4B050083
    buf.mul_reg(true, 6, 7, 8); // MUL X6, X7, X8       = 0x9B087CE6
    buf.sdiv_reg(true, 9, 10, 11); // SDIV X9, X10, X11 = 0x9ACB0D49
    buf.udiv_reg(false, 12, 13, 14); // UDIV W12,W13,W14= 0x1ACE09AC
    buf.msub_reg(true, 15, 9, 11, 10); // MSUB X15,X9,X11,X10 = 0x9B0BA92F
    buf.lslv_reg(true, 0, 1, 2); // LSLV X0, X1, X2     = 0x9AC22020
    buf.lsrv_reg(false, 0, 1, 2); // LSRV W0, W1, W2    = 0x1AC22420
    buf.asrv_reg(true, 0, 1, 2); // ASRV X0, X1, X2     = 0x9AC22820
    buf.sxtw(0, 1); // SXTW X0, W1                      = 0x93407C20
    buf.and_u8_mask(0, 1); // AND W0, W1, #0xFF         = 0x12001C20
    buf.cset(0, aarch64::Cond::Lt); // CSET W0, LT      = 0x1A9FA7E0
    // Scalar FP64 & IEEE-754 conversions
    buf.fadd_d(0, 1, 2); // FADD D0, D1, D2             = 0x1E622820
    buf.fsub_d(0, 1, 2); // FSUB D0, D1, D2             = 0x1E623820
    buf.fmul_d(0, 1, 2); // FMUL D0, D1, D2             = 0x1E620820
    buf.fdiv_d(0, 1, 2); // FDIV D0, D1, D2             = 0x1E621820
    buf.fcmp_d(0, 1); // FCMP D0, D1                    = 0x1E612000
    buf.fcvtas_w_from_d(0, 1); // FCVTAS W0, D1         = 0x1E640020
    buf.fcvtms_w_from_d(0, 1); // FCVTMS W0, D1         = 0x1E700020
    buf.fcvtps_w_from_d(0, 1); // FCVTPS W0, D1         = 0x1E680020
    buf.fcvtzs_w_from_d(0, 1); // FCVTZS W0, D1         = 0x1E780020
    // Syscalls (Linux aarch64 & Darwin arm64)
    buf.svc(0); // SVC #0                               = 0xD4000001
    buf.svc(0x80); // SVC #0x80                         = 0xD4001001

    let bytes = buf.finish().expect("encode aarch64");
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    assert_eq!(
        words,
        vec![
            0x8B02_0020,
            0x4B05_0083,
            0x9B08_7CE6,
            0x9ACB_0D49,
            0x1ACE_09AC,
            0x9B0B_A92F,
            0x9AC2_2020,
            0x1AC2_2420,
            0x9AC2_2820,
            0x9340_7C20,
            0x1200_1C20,
            0x1A9F_A7E0,
            0x1E62_2820,
            0x1E62_3820,
            0x1E62_0820,
            0x1E62_1820,
            0x1E61_2000,
            0x1E64_0020,
            0x1E70_0020,
            0x1E68_0020,
            0x1E78_0020,
            0xD400_0001,
            0xD400_1001,
        ]
    );
}

#[test]
fn x86_64_bit_exact_alu_div_shift_sse2_and_iat_encodings() {
    use x86_64::Reg;
    let mut buf = x86_64::X86_64Buf::new();
    buf.push(Reg::Rbp); // 55
    buf.mov_rr(Reg::Rbp, Reg::Rsp); // 48 89 E5
    buf.add_rr(Reg::Rax, Reg::Rcx); // 48 01 C8
    buf.sub_rr_sized(false, Reg::Rax, Reg::Rcx); // 29 C8
    buf.imul_rr(Reg::Rax, Reg::Rcx); // 48 0F AF C1
    buf.cqo(); // 48 99
    buf.idiv_r(true, Reg::Rcx); // 48 F7 F9
    buf.shl_cl(true, Reg::Rax); // 48 D3 E0
    buf.sar_cl(false, Reg::Rax); // D3 F8
    buf.movq_xmm_r64(0, Reg::Rax); // 66 48 0F 6E C0
    buf.addsd(0, 1); // F2 0F 58 C1
    buf.ucomisd(0, 1); // 66 0F 2E C1
    buf.cvttsd2si(true, Reg::Rax, 0); // F2 48 0F 2C C0
    buf.call_rip_rel32(0x1234); // FF 15 34 12 00 00
    buf.pop(Reg::Rbp); // 5D
    buf.ret(); // C3

    let bytes = buf.finish().expect("encode x86_64");
    assert_eq!(
        bytes,
        vec![
            0x55, // push rbp
            0x48, 0x89, 0xE5, // mov rbp, rsp
            0x48, 0x01, 0xC8, // add rax, rcx
            0x29, 0xC8, // sub eax, ecx
            0x48, 0x0F, 0xAF, 0xC1, // imul rax, rcx
            0x48, 0x99, // cqo
            0x48, 0xF7, 0xF9, // idiv rcx
            0x48, 0xD3, 0xE0, // shl rax, cl
            0xD3, 0xF8, // sar eax, cl
            0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
            0xF2, 0x0F, 0x58, 0xC1, // addsd xmm0, xmm1
            0x66, 0x0F, 0x2E, 0xC1, // ucomisd xmm0, xmm1
            0xF2, 0x48, 0x0F, 0x2C, 0xC0, // cvttsd2si rax, xmm0
            0xFF, 0x15, 0x34, 0x12, 0x00, 0x00, // call [rip + 0x1234]
            0x5D, // pop rbp
            0xC3, // ret
        ]
    );
}

fn verify_macho_no_x18_and_sig(tag: &str, exe: &[u8]) {
    use sha2::{Digest, Sha256};

    // 1. Verify __TEXT,__text size and check every 32-bit instruction word in __text:
    //    - Mach-O header (32B) + LC_PAGEZERO (72B) + LC_TEXT header (72B) -> __text section at 176
    let text_size = u64::from_le_bytes(exe[176 + 40..176 + 48].try_into().unwrap()) as usize;
    let text_off = u32::from_le_bytes(exe[176 + 48..176 + 52].try_into().unwrap()) as usize;
    assert_eq!(text_off, 0x1000);
    assert!(text_size > 0 && text_size.is_multiple_of(4));

    for &chunk in exe[text_off..text_off + text_size].as_chunks::<4>().0 {
        let word = u32::from_le_bytes(chunk);
        assert_ne!(word, 0, "illegal 0x00000000 UDF instruction in __text");
        // Check instructions that encode a destination register in bits 0..5 never target Darwin x18.
        let op_top = (word >> 24) & 0xFF;
        if matches!(
            op_top,
            0x91 | 0xD1 | 0x8B | 0xCB | 0x0B | 0x4B | 0xAA | 0xD2 | 0xF2 | 0x92 | 0x10
        ) {
            assert_ne!(
                word & 0x1F,
                18,
                "Darwin-reserved register x18 written by word {word:#010x}"
            );
        }
    }

    // 2. Verify every 4 KiB page hash inside embedded LC_CODE_SIGNATURE matches SHA-256!
    //    LC_SEGMENT_64 __TEXT starts at 32+72=104; vmsize is at +32 (cmd 4 + cmdsize 4 + segname 16 + vmaddr 8)
    let text_seg_size = u64::from_le_bytes(exe[104 + 32..104 + 40].try_into().unwrap()) as usize;
    let sig = &exe[text_seg_size..];
    assert_eq!(
        u32::from_be_bytes(sig[0..4].try_into().unwrap()),
        0xFADE_0CC0
    );
    let cd = &sig[20..];
    assert_eq!(
        u32::from_be_bytes(cd[0..4].try_into().unwrap()),
        0xFADE_0C02
    );
    let hash_off = u32::from_be_bytes(cd[16..20].try_into().unwrap()) as usize;
    let n_code_slots = u32::from_be_bytes(cd[28..32].try_into().unwrap()) as usize;
    assert_eq!(n_code_slots, text_seg_size / 4096);
    for slot in 0..n_code_slots {
        let expected = Sha256::digest(&exe[slot * 4096..(slot + 1) * 4096]);
        let stored = &cd[hash_off + slot * 32..hash_off + (slot + 1) * 32];
        assert_eq!(
            stored,
            expected.as_slice(),
            "SHA-256 mismatch at page {slot}"
        );
    }

    // 3. On macOS, cross-verify with Apple's `codesign` and `otool -tV` (ZERO udf/.long in __text!).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use std::os::unix::fs::PermissionsExt;
        let path = std::env::temp_dir().join(format!(
            "emela_codegen_asm_disasm_{tag}_{}",
            std::process::id()
        ));
        std::fs::write(&path, exe).expect("write macho");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");

        let cs = std::process::Command::new("codesign")
            .args(["--verify", "--verbose=4"])
            .arg(&path)
            .output()
            .expect("run codesign");
        assert!(
            cs.status.success(),
            "codesign verify failed: {}",
            String::from_utf8_lossy(&cs.stderr)
        );

        let dis = std::process::Command::new("otool")
            .args(["-tV"])
            .arg(&path)
            .output()
            .expect("run otool");
        let _ = std::fs::remove_file(&path);
        assert!(dis.status.success(), "otool failed");
        let dis_text = String::from_utf8_lossy(&dis.stdout);
        assert!(
            !dis_text.contains("\tudf\t") && !dis_text.contains("\t.long\t"),
            "invalid instruction found in __text disassembly:\n{dis_text}"
        );
        assert!(
            dis_text.contains("svc\t#0x80"),
            "expected Darwin svc #0x80 in disassembly:\n{dis_text}"
        );
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let _ = tag;
}

#[test]
fn emitted_macho_splits_pure_instructions_and_verifies_sha256_signature_and_no_x18() {
    use emela_codegen_asm::{Entry, compile_for_platform};

    let mut core = emela_core::Module::default();
    core.functions.alloc(emela_core::Function {
        origin: None,
        name: "main".to_owned(),
        exported: true,
        host_exports: Vec::new(),
        type_params: 0,
        set_params: Vec::new(),
        params: Vec::new(),
        ret: emela_core::TypeId::UNIT,
        fails: false,
        suspends: false,
        constant: false,
        external: None,
        sets: None,
        body: emela_core::Expr::Lit(emela_core::Lit::Unit),
    });

    let mac = compile_for_platform(
        &core,
        &Entry::Main,
        Platform::MacOsArm64,
        true,
        emela_lir::opt::Options::default(),
    )
    .expect("compile macos-arm64");
    verify_macho_no_x18_and_sig("unit", &mac.executable);
}

#[test]
fn string_length_macho_verifies_no_x18_signature_and_disasm() {
    use emela_codegen_asm::{Entry, compile_for_platform};

    let mut core = emela_core::Module::default();
    let s_param = core.local("s", emela_core::TypeId::STRING);
    let helper_id = core.functions.alloc(emela_core::Function {
        origin: None,
        name: "str_len".to_owned(),
        exported: false,
        host_exports: Vec::new(),
        type_params: 0,
        set_params: Vec::new(),
        params: vec![s_param],
        ret: emela_core::TypeId::INT,
        fails: false,
        suspends: false,
        constant: false,
        external: None,
        sets: None,
        body: emela_core::Expr::Builtin {
            op: emela_core::Builtin::StringLength,
            ty_args: Vec::new(),
            args: vec![emela_core::Expr::Var(s_param)],
        },
    });
    let ignored = core.local("_", emela_core::TypeId::INT);
    core.functions.alloc(emela_core::Function {
        origin: None,
        name: "main".to_owned(),
        exported: true,
        host_exports: Vec::new(),
        type_params: 0,
        set_params: Vec::new(),
        params: Vec::new(),
        ret: emela_core::TypeId::UNIT,
        fails: false,
        suspends: false,
        constant: false,
        external: None,
        sets: None,
        body: emela_core::Expr::Let {
            var: ignored,
            value: Box::new(emela_core::Expr::Call {
                callee: emela_core::Callee::Direct {
                    f: helper_id,
                    ty_args: Vec::new(),
                },
                args: vec![emela_core::Expr::Lit(emela_core::Lit::String(
                    "e\u{301}\u{1f469}\u{200d}\u{1f527}".to_owned(),
                ))],
                fails: false,
                suspends: false,
            }),
            body: Box::new(emela_core::Expr::Lit(emela_core::Lit::Unit)),
        },
    });

    let mac = compile_for_platform(
        &core,
        &Entry::Main,
        Platform::MacOsArm64,
        false,
        emela_lir::opt::Options::default(),
    )
    .expect("compile macos-arm64 string_length");
    verify_macho_no_x18_and_sig("string_length", &mac.executable);
}

#[test]
fn string_m3_m4_macho_verifies_no_x18_signature_and_disasm() {
    use emela_codegen_asm::{Entry, compile_for_platform};
    use emela_core::{BinOp, Builtin, Callee, Expr, Function, Lit, Module, OpTy, Type, TypeId};

    let mut core = Module::default();
    let str_list = core.types.intern(Type::List(TypeId::STRING));
    let int_list = core.types.intern(Type::List(TypeId::INT));
    let opt_enum = core.option_enum();
    let opt_str = core
        .types
        .intern(Type::Enum(opt_enum, vec![TypeId::STRING]));

    let a = core.local("a", TypeId::STRING);
    let b = core.local("b", TypeId::STRING);
    let cp = core.local("cp", TypeId::INT);
    let mut seq = Expr::Lit(Lit::Unit);

    let mut wrap = |core: &mut Module, val: Expr, ty: TypeId| {
        let tmp = core.local("_", ty);
        seq = Expr::Let {
            var: tmp,
            value: Box::new(val),
            body: Box::new(std::mem::replace(&mut seq, Expr::Lit(Lit::Unit))),
        };
    };

    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringLength,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a)],
        },
        TypeId::INT,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringChars,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a)],
        },
        str_list,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringSplit,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a), Expr::Var(b)],
        },
        str_list,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringContains,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a), Expr::Var(b)],
        },
        TypeId::BOOL,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringStartsWith,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a), Expr::Var(b)],
        },
        TypeId::BOOL,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringEndsWith,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a), Expr::Var(b)],
        },
        TypeId::BOOL,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringTrim,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a)],
        },
        TypeId::STRING,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringAsciiLower,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a)],
        },
        TypeId::STRING,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringAsciiUpper,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a)],
        },
        TypeId::STRING,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringCodePoints,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a)],
        },
        int_list,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::StringFromCodePoint,
            ty_args: Vec::new(),
            args: vec![Expr::Var(cp)],
        },
        opt_str,
    );
    wrap(
        &mut core,
        Expr::Builtin {
            op: Builtin::ShowString,
            ty_args: Vec::new(),
            args: vec![Expr::Var(a)],
        },
        TypeId::STRING,
    );
    wrap(
        &mut core,
        Expr::Binary {
            op: BinOp::Lt,
            ty: OpTy::String,
            lhs: Box::new(Expr::Var(a)),
            rhs: Box::new(Expr::Var(b)),
        },
        TypeId::BOOL,
    );

    let helper_id = core.functions.alloc(Function {
        origin: None,
        name: "exercise_str".to_owned(),
        exported: false,
        host_exports: Vec::new(),
        type_params: 0,
        set_params: Vec::new(),
        params: vec![a, b, cp],
        ret: TypeId::UNIT,
        fails: false,
        suspends: false,
        constant: false,
        external: None,
        sets: None,
        body: seq,
    });
    let ign = core.local("_", TypeId::UNIT);
    core.functions.alloc(Function {
        origin: None,
        name: "main".to_owned(),
        exported: true,
        host_exports: Vec::new(),
        type_params: 0,
        set_params: Vec::new(),
        params: Vec::new(),
        ret: TypeId::UNIT,
        fails: false,
        suspends: false,
        constant: false,
        external: None,
        sets: None,
        body: Expr::Let {
            var: ign,
            value: Box::new(Expr::Call {
                callee: Callee::Direct {
                    f: helper_id,
                    ty_args: Vec::new(),
                },
                args: vec![
                    Expr::Lit(Lit::String(" a\u{301}\n".to_owned())),
                    Expr::Lit(Lit::String("\u{301}".to_owned())),
                    Expr::Lit(Lit::Int(0x1F600)),
                ],
                fails: false,
                suspends: false,
            }),
            body: Box::new(Expr::Lit(Lit::Unit)),
        },
    });

    let mac = compile_for_platform(
        &core,
        &Entry::Main,
        Platform::MacOsArm64,
        false,
        emela_lir::opt::Options::default(),
    )
    .expect("compile macos-arm64 string_m3_m4");
    verify_macho_no_x18_and_sig("string_m3_m4", &mac.executable);
}

#[test]
fn emitted_pe32_iat_calls_all_resolve_to_valid_kernel32_slots() {
    use emela_codegen_asm::{Entry, compile_for_platform};

    let mut core = emela_core::Module::default();
    core.functions.alloc(emela_core::Function {
        origin: None,
        name: "main".to_owned(),
        exported: true,
        host_exports: Vec::new(),
        type_params: 0,
        set_params: Vec::new(),
        params: Vec::new(),
        ret: emela_core::TypeId::UNIT,
        fails: false,
        suspends: false,
        constant: false,
        external: None,
        sets: None,
        body: emela_core::Expr::Lit(emela_core::Lit::Unit),
    });

    let win = compile_for_platform(
        &core,
        &Entry::Main,
        Platform::WindowsX86_64,
        true,
        emela_lir::opt::Options::default(),
    )
    .expect("compile windows-x86_64");
    let exe = &win.executable;

    // Read DataDirectory[12] (IAT RVA & Size) at PE optional header (0x58 + 112 + 96 = 0x128)
    let iat_rva = u32::from_le_bytes(exe[0x128..0x12C].try_into().unwrap());
    let iat_size = u32::from_le_bytes(exe[0x12C..0x130].try_into().unwrap());
    // 6+2 imported functions (ExitProcess, GetStdHandle, WriteFile, VirtualAlloc, SetConsoleOutputCP, VirtualFree, GetCommandLineW, GetLastError) + 1 null terminator = 72 bytes
    assert_eq!(iat_size, 72);

    // Verify `.text` section header at 0x148: raw_off = 0x200, vsize
    let text_vsize = u32::from_le_bytes(exe[0x148 + 8..0x148 + 12].try_into().unwrap()) as usize;
    let text_vaddr = u32::from_le_bytes(exe[0x148 + 12..0x148 + 16].try_into().unwrap());
    let text_raw_off = u32::from_le_bytes(exe[0x148 + 20..0x148 + 24].try_into().unwrap()) as usize;
    assert_eq!(text_vaddr, pe32::TEXT_RVA);
    assert_eq!(text_raw_off, 0x200);

    // Scan `.text` for RIP-relative IAT calls (`FF 15 disp32`) and confirm every target hits an IAT slot!
    let text = &exe[text_raw_off..text_raw_off + text_vsize];
    let mut iat_calls = 0usize;
    for i in 0..text.len().saturating_sub(6) {
        if text[i] == 0xFF && text[i + 1] == 0x15 {
            let disp = i32::from_le_bytes(text[i + 2..i + 6].try_into().unwrap());
            let target_rva = (text_vaddr as i64 + (i as i64 + 6) + disp as i64) as u32;
            if target_rva >= iat_rva
                && target_rva < iat_rva + iat_size - 8
                && (target_rva - iat_rva).is_multiple_of(8)
            {
                iat_calls += 1;
            }
        }
    }
    // Entry calls SetConsoleOutputCP + ExitProcess + WriteFile + GetStdHandle + VirtualAlloc
    assert!(
        iat_calls >= 5,
        "expected >= 5 valid KERNEL32.DLL IAT calls, found {iat_calls}"
    );
}

// ============================================================================
// Pillar 3: Official `clang` Integrated-Assembler Bit-for-Bit Cross-Check
// ============================================================================

/// Extracts raw `.text` / `__TEXT,__text` machine-code bytes from a Mach-O 64-bit or ELF64 `.o` file.
fn extract_object_text(obj: &[u8]) -> Vec<u8> {
    if obj.len() >= 32 && u32::from_le_bytes(obj[0..4].try_into().unwrap()) == 0xFEED_FACF {
        // Mach-O 64-bit relocatable object
        let ncmds = u32::from_le_bytes(obj[16..20].try_into().unwrap()) as usize;
        let mut off = 32usize;
        for _ in 0..ncmds {
            let cmd = u32::from_le_bytes(obj[off..off + 4].try_into().unwrap());
            let cmdsize = u32::from_le_bytes(obj[off + 4..off + 8].try_into().unwrap()) as usize;
            if cmd == 0x19 {
                // LC_SEGMENT_64
                let nsects =
                    u32::from_le_bytes(obj[off + 64..off + 68].try_into().unwrap()) as usize;
                for s in 0..nsects {
                    let soff = off + 72 + s * 80;
                    if obj[soff..soff + 7] == *b"__text\0" {
                        let size = u64::from_le_bytes(obj[soff + 40..soff + 48].try_into().unwrap())
                            as usize;
                        let foff = u32::from_le_bytes(obj[soff + 48..soff + 52].try_into().unwrap())
                            as usize;
                        return obj[foff..foff + size].to_vec();
                    }
                }
            }
            off += cmdsize;
        }
        panic!("__TEXT,__text section not found in Mach-O object");
    } else if obj.len() >= 64 && &obj[0..4] == b"\x7FELF" {
        // ELF64 relocatable object
        let shoff = u64::from_le_bytes(obj[40..48].try_into().unwrap()) as usize;
        let shentsize = u16::from_le_bytes(obj[58..60].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(obj[60..62].try_into().unwrap()) as usize;
        let shstrndx = u16::from_le_bytes(obj[62..64].try_into().unwrap()) as usize;
        let strtab_hdr = shoff + shstrndx * shentsize;
        let strtab_off =
            u64::from_le_bytes(obj[strtab_hdr + 24..strtab_hdr + 32].try_into().unwrap()) as usize;
        let strtab_sz =
            u64::from_le_bytes(obj[strtab_hdr + 32..strtab_hdr + 40].try_into().unwrap()) as usize;
        let strtab = &obj[strtab_off..strtab_off + strtab_sz];
        for i in 0..shnum {
            let hdr = shoff + i * shentsize;
            let name_idx = u32::from_le_bytes(obj[hdr..hdr + 4].try_into().unwrap()) as usize;
            let end = strtab[name_idx..].iter().position(|&b| b == 0).unwrap_or(0);
            if &strtab[name_idx..name_idx + end] == b".text" {
                let foff = u64::from_le_bytes(obj[hdr + 24..hdr + 32].try_into().unwrap()) as usize;
                let size = u64::from_le_bytes(obj[hdr + 32..hdr + 40].try_into().unwrap()) as usize;
                return obj[foff..foff + size].to_vec();
            }
        }
        panic!(".text section not found in ELF64 object");
    } else {
        panic!(
            "unsupported object format (first 4 bytes: {:02X?})",
            &obj[..obj.len().min(4)]
        );
    }
}

/// Assembles `asm_src` using the host's `clang` integrated assembler for `arch` (`"arm64"` or
/// `"x86_64"`), returning the raw `.text` bytes, or `None` if `clang` cannot assemble for `arch`.
fn assemble_with_clang(tag: &str, arch: &str, asm_src: &str) -> Option<Vec<u8>> {
    let dir = std::env::temp_dir().join(format!("emela_clang_xcheck_{}_{tag}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let s_path = dir.join("test.s");
    let o_path = dir.join("test.o");
    std::fs::write(&s_path, asm_src).expect("write .s");

    let mut cmd = std::process::Command::new("clang");
    if cfg!(target_os = "macos") {
        cmd.args(["-arch", arch]);
    } else {
        let triple = match arch {
            "arm64" => "aarch64-linux-gnu",
            "x86_64" => "x86_64-linux-gnu",
            other => panic!("unknown arch {other}"),
        };
        cmd.arg(format!("--target={triple}"));
    }
    let out = cmd
        .args(["-c", "-x", "assembler"])
        .arg(&s_path)
        .arg("-o")
        .arg(&o_path)
        .output()
        .ok()?;
    let bytes = if out.status.success() {
        std::fs::read(&o_path)
            .ok()
            .map(|obj| extract_object_text(&obj))
    } else {
        None
    };
    let _ = std::fs::remove_dir_all(&dir);
    bytes
}

#[test]
fn clang_assembler_bit_exact_cross_check_aarch64_and_x86_64() {
    // 1. AArch64 cross-check against official LLVM/clang integrated assembler.
    let mut a64 = aarch64::AArch64Buf::new();
    let a64_end = a64.new_label();
    a64.mov_reg(0, 1);
    a64.mov_sp_to_reg(29);
    a64.mov_reg_to_sp(29);
    a64.add_imm64(0, 1, 16);
    a64.sub_imm64(2, 3, 32);
    a64.add_imm(false, 4, 5, 1);
    a64.sub_imm(false, 6, 7, 2);
    a64.add_reg(true, 0, 1, 2);
    a64.add_reg_lsl(false, 3, 4, 5, 5);
    a64.sub_reg_lsl(true, 6, 7, 8, 1);
    a64.sub_reg(false, 3, 4, 5);
    a64.neg_reg(true, 6, 7);
    a64.mul_reg(true, 6, 7, 8);
    a64.smull_reg(9, 10, 11);
    a64.asr_imm64(9, 9, 37);
    a64.lsr_imm64(10, 9, 63);
    a64.madd_reg(true, 0, 1, 2, 3);
    a64.madd_reg(false, 4, 5, 6, 7);
    a64.msub_reg(true, 15, 9, 11, 10);
    a64.sdiv_reg(true, 9, 10, 11);
    a64.udiv_reg(false, 12, 13, 14);
    a64.and_reg(true, 0, 1, 2);
    a64.orr_reg(true, 3, 4, 5);
    a64.eor_reg(false, 6, 7, 8);
    a64.mvn_reg(true, 9, 10);
    a64.lslv_reg(true, 0, 1, 2);
    a64.lsrv_reg(false, 0, 1, 2);
    a64.asrv_reg(true, 0, 1, 2);
    a64.lsl_imm64(3, 4, 3);
    a64.lsl_imm32(7, 8, 5);
    a64.sxtw(0, 1);
    a64.uxtw(2, 3);
    a64.and_u8_mask(0, 1);
    a64.and_low_bits_mask(false, 12, 19, 2);
    a64.and_low_bits_mask(true, 12, 19, 7);
    a64.and_align8(9, 10);
    a64.and_align16(11, 12);
    a64.umulh(0, 1, 2);
    a64.adds_reg(true, 3, 4, 5);
    a64.adc_reg(true, 6, 7, 8);
    a64.subs_imm(false, 9, 10, 1);
    a64.rbit(true, 11, 12);
    a64.clz(true, 13, 14);
    a64.cmp_reg(true, 0, 1);
    a64.cmp_imm(false, 2, 42);
    a64.cset(0, aarch64::Cond::Lt);
    a64.csel(true, 0, 1, 2, aarch64::Cond::Ge);
    a64.movz(0, 0x1234, 0);
    a64.movk(0, 0x5678, 1);
    a64.movn(1, 0, 0);
    a64.stp_pre(29, 30, 31, -16);
    a64.ldp_post(29, 30, 31, 16);
    a64.stp_d_pre(8, 9, 31, -16);
    a64.ldp_d_post(8, 9, 31, 16);
    a64.str_uoff64(0, 1, 24);
    a64.ldr_uoff64(2, 3, 32);
    a64.stur64(4, 29, -16);
    a64.ldur64(5, 29, -24);
    a64.stur32(6, 10, -16);
    a64.ldur32(7, 11, -16);
    a64.strb_uoff(0, 1, 3);
    a64.strb_reg(2, 3, 4);
    a64.ldrb_reg(5, 6, 7);
    a64.ldr_reg_lsl3(0, 1, 2);
    a64.str_reg_lsl3(3, 4, 5);
    a64.ldr_d_reg_lsl3(8, 1, 2);
    a64.ldrh_reg_lsl1(15, 16, 14);
    a64.strh_uoff(15, 9, 0);
    a64.fmov_d(8, 9);
    a64.fmadd_d(8, 0, 1, 8);
    a64.fmov_d_from_x(0, 1);
    a64.fmov_x_from_d(2, 3);
    a64.fadd_d(0, 1, 2);
    a64.fsub_d(0, 1, 2);
    a64.fmul_d(0, 1, 2);
    a64.fdiv_d(0, 1, 2);
    a64.fneg_d(0, 1);
    a64.fcmp_d(0, 1);
    a64.fcsel_d(2, 3, 4, aarch64::Cond::Mi);
    a64.ldp_q_off(0, 1, 22, 0);
    a64.ldp_q_off(2, 3, 22, 32);
    a64.fmul_2d(0, 0, 4);
    a64.dup_d_from_v1(16, 0);
    a64.scvtf_d_from_w(0, 1);
    a64.fcvtzs_from_d(false, 0, 1);
    a64.fcvtzs_from_d(true, 0, 1);
    a64.fcvtms_from_d(false, 0, 1);
    a64.fcvtms_from_d(true, 0, 1);
    a64.fcvtps_from_d(false, 0, 1);
    a64.fcvtps_from_d(true, 0, 1);
    a64.fcvtas_from_d(false, 0, 1);
    a64.fcvtas_from_d(true, 0, 1);
    a64.b(a64_end);
    a64.bl(a64_end);
    a64.b_cond(aarch64::Cond::Lt, a64_end);
    a64.cbz(true, 0, a64_end);
    a64.cbnz(false, 1, a64_end);
    a64.bind(a64_end);
    a64.blr(16);
    a64.ret();
    a64.svc(0);
    a64.svc(0x80);
    let our_a64 = a64.finish().expect("encode a64");

    let a64_asm = r#"
.text
  mov x0, x1
  mov x29, sp
  mov sp, x29
  add x0, x1, #16
  sub x2, x3, #32
  add w4, w5, #1
  sub w6, w7, #2
  add x0, x1, x2
  add w3, w4, w5, lsl #5
  sub x6, x7, x8, lsl #1
  sub w3, w4, w5
  neg x6, x7
  mul x6, x7, x8
  smull x9, w10, w11
  asr x9, x9, #37
  lsr x10, x9, #63
  madd x0, x1, x2, x3
  madd w4, w5, w6, w7
  msub x15, x9, x11, x10
  sdiv x9, x10, x11
  udiv w12, w13, w14
  and x0, x1, x2
  orr x3, x4, x5
  eor w6, w7, w8
  mvn x9, x10
  lsl x0, x1, x2
  lsr w0, w1, w2
  asr x0, x1, x2
  lsl x3, x4, #3
  lsl w7, w8, #5
  sxtw x0, w1
  mov w2, w3
  and w0, w1, #0xff
  and w12, w19, #0x3
  and x12, x19, #0x7f
  and x9, x10, #-8
  and x11, x12, #-16
  umulh x0, x1, x2
  adds x3, x4, x5
  adc x6, x7, x8
  subs w9, w10, #1
  rbit x11, x12
  clz x13, x14
  cmp x0, x1
  cmp w2, #42
  cset w0, lt
  csel x0, x1, x2, ge
  movz x0, #0x1234
  movk x0, #0x5678, lsl #16
  movn x1, #0
  stp x29, x30, [sp, #-16]!
  ldp x29, x30, [sp], #16
  stp d8, d9, [sp, #-16]!
  ldp d8, d9, [sp], #16
  str x0, [x1, #24]
  ldr x2, [x3, #32]
  stur x4, [x29, #-16]
  ldur x5, [x29, #-24]
  stur w6, [x10, #-16]
  ldur w7, [x11, #-16]
  strb w0, [x1, #3]
  strb w2, [x3, x4]
  ldrb w5, [x6, x7]
  ldr x0, [x1, x2, lsl #3]
  str x3, [x4, x5, lsl #3]
  ldr d8, [x1, x2, lsl #3]
  ldrh w15, [x16, x14, lsl #1]
  strh w15, [x9]
  fmov d8, d9
  fmadd d8, d0, d1, d8
  fmov d0, x1
  fmov x2, d3
  fadd d0, d1, d2
  fsub d0, d1, d2
  fmul d0, d1, d2
  fdiv d0, d1, d2
  fneg d0, d1
  fcmp d0, d1
  fcsel d2, d3, d4, mi
  ldp q0, q1, [x22]
  ldp q2, q3, [x22, #32]
  fmul v0.2d, v0.2d, v4.2d
  dup d16, v0.d[1]
  scvtf d0, w1
  fcvtzs w0, d1
  fcvtzs x0, d1
  fcvtms w0, d1
  fcvtms x0, d1
  fcvtps w0, d1
  fcvtps x0, d1
  fcvtas w0, d1
  fcvtas x0, d1
  b 1f
  bl 1f
  b.lt 1f
  cbz x0, 1f
  cbnz w1, 1f
1:
  blr x16
  ret
  svc #0
  svc #0x80
"#;

    let clang_a64 = assemble_with_clang("a64", "arm64", a64_asm);
    if cfg!(target_os = "macos") {
        assert!(
            clang_a64.is_some(),
            "clang -arch arm64 must succeed on macOS"
        );
    }
    if let Some(clang_a64) = clang_a64 {
        let our_words: Vec<u32> = our_a64
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        let ref_words: Vec<u32> = clang_a64
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        assert_eq!(
            our_words.len(),
            ref_words.len(),
            "AArch64 instruction count mismatch (ours={}, clang={})",
            our_words.len(),
            ref_words.len()
        );
        for (i, (ours, clang)) in our_words.iter().zip(ref_words.iter()).enumerate() {
            assert_eq!(
                ours, clang,
                "AArch64 word #{i} encoding mismatch: ours={ours:#010X}, clang={clang:#010X}"
            );
        }
    }

    // 2. x86_64 cross-check against official LLVM/clang integrated assembler.
    use x86_64::Reg;
    let mut x64 = x86_64::X86_64Buf::new();
    let x64_target = x64.new_label();
    // Forward rel32 jump/jcc across >128 bytes of body so clang also emits 5/6-byte rel32 forms.
    x64.jmp(x64_target);
    x64.jcc(x86_64::Cond::L, x64_target);
    x64.call(x64_target);
    x64.push(Reg::Rbp);
    x64.push(Reg::R12);
    x64.mov_rr(Reg::Rbp, Reg::Rsp);
    x64.mov_rr32(Reg::Rdi, Reg::Rsi);
    x64.movsxd(Reg::Rax, Reg::Rcx);
    x64.mov_imm32(Reg::Rax, 0x1234_5678);
    x64.mov_imm32(Reg::R9, 42);
    x64.mov_imm64(Reg::Rdx, 0x0123_4567_89AB_CDEF);
    x64.mov_mr_disp32(Reg::Rbp, -0x120, Reg::R10);
    x64.mov_rm_disp32(Reg::R11, Reg::Rbp, -0x120);
    x64.mov_mr32_disp32(Reg::Rax, -0x120, Reg::R9);
    x64.mov_rm32_disp32(Reg::R10, Reg::R12, -0x120);
    x64.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x100);
    x64.mov_mr8_disp0(Reg::R9, Reg::R10);
    x64.mov_mr8_indexed(Reg::Rdi, Reg::Rcx, Reg::R11);
    x64.movzx_rm8_indexed(Reg::Rdx, Reg::R9, Reg::Rcx);
    x64.mov_rm_indexed8(Reg::Rax, Reg::R9, Reg::R10);
    x64.mov_rm_indexed8_disp8(Reg::Rax, Reg::R13, Reg::Rbx, 8);
    x64.mov_mr_indexed8(Reg::Rdi, Reg::Rcx, Reg::R8);
    x64.add_rr(Reg::Rax, Reg::Rcx);
    x64.add_rr_sized(false, Reg::R8, Reg::R9);
    x64.sub_rr(Reg::Rdx, Reg::Rsi);
    x64.sub_rr_sized(false, Reg::Rax, Reg::Rcx);
    x64.add_r_imm32(Reg::Rcx, 0x1234);
    x64.add_r_imm32_sized(false, Reg::Rbx, 1);
    x64.sub_r_imm32_sized(false, Reg::R11, 3);
    x64.sub_r_imm32(Reg::Rsp, 0x100);
    x64.imul_rr(Reg::Rax, Reg::Rcx);
    x64.imul_rr_sized(false, Reg::R8, Reg::R9);
    x64.neg_r(true, Reg::Rax);
    x64.not_r(false, Reg::R8);
    x64.and_rr(true, Reg::Rax, Reg::Rcx);
    x64.or_rr(false, Reg::Rdx, Reg::Rsi);
    x64.xor_rr(true, Reg::R8, Reg::R9);
    x64.and_u8_mask(Reg::Rcx);
    x64.and_r_imm8(true, Reg::Rdi, -8);
    x64.cdq();
    x64.cqo();
    x64.idiv_r(true, Reg::Rcx);
    x64.idiv_r(false, Reg::R9);
    x64.div_r(true, Reg::R8);
    x64.mul_r64(Reg::R9);
    x64.adc_rr(Reg::R10, Reg::R11);
    x64.bsf_rr(Reg::Rcx, Reg::R12);
    x64.bsr_rr(Reg::Rdx, Reg::R13);
    x64.shrd_cl(Reg::Rax, Reg::Rdx);
    x64.shl_cl(true, Reg::Rax);
    x64.shr_cl(false, Reg::Rdx);
    x64.sar_cl(true, Reg::R8);
    x64.sar_imm(true, Reg::Rax, 63);
    x64.shr_imm(true, Reg::Rdx, 63);
    x64.shl_imm(true, Reg::Rcx, 3);
    x64.cmp_rr(Reg::Rax, Reg::Rcx);
    x64.cmp_rr_sized(false, Reg::R8, Reg::R9);
    x64.cmp_r_imm32(true, Reg::Rcx, 0x1234);
    x64.test_rr(true, Reg::R10, Reg::R10);
    x64.setcc_bool(x86_64::Cond::L, Reg::Rdi);
    x64.setcc_bool(x86_64::Cond::Ae, Reg::R8);
    x64.cmov_rr(true, x86_64::Cond::L, Reg::Rax, Reg::Rcx);
    x64.cmov_rr(false, x86_64::Cond::Le, Reg::R12, Reg::R8);
    x64.movq_xmm_r64(0, Reg::Rax);
    x64.movq_r64_xmm(Reg::R8, 1);
    x64.movapd_rr(3, 4);
    x64.movapd_rr(12, 9);
    x64.movsd_rip_label(5, x64_target);
    x64.movsd_rip_label(11, x64_target);
    x64.movsd_rm_disp32(5, Reg::Rbp, -0x120);
    x64.movsd_mr_disp32(Reg::Rbp, -0x120, 6);
    x64.movsd_rm_indexed8_disp8(3, Reg::R13, Reg::Rbx, 8);
    x64.movsd_rm_indexed8_disp8(14, Reg::R13, Reg::Rbx, 8);
    x64.addsd(0, 1);
    x64.addsd(10, 15);
    x64.subsd(0, 1);
    x64.subsd(11, 13);
    x64.mulsd(0, 1);
    x64.mulsd(14, 8);
    x64.divsd(0, 1);
    x64.divsd(9, 12);
    x64.ucomisd(0, 1);
    x64.ucomisd(15, 8);
    x64.cmpsd(0, 12, 1);
    x64.andpd(1, 13);
    x64.andnpd(2, 14);
    x64.orpd(1, 2);
    x64.cvtsi2sd(false, 0, Reg::Rax);
    x64.cvtsi2sd(true, 1, Reg::R8);
    x64.cvttsd2si(false, Reg::Rax, 0);
    x64.cvttsd2si(true, Reg::R9, 1);
    x64.cvttsd2si(true, Reg::Rax, 12);
    x64.bind(x64_target);
    x64.call_r(Reg::Rax);
    x64.call_r(Reg::R12);
    x64.pop(Reg::R12);
    x64.pop(Reg::Rbp);
    x64.syscall();
    x64.ret();
    let our_x64 = x64.finish().expect("encode x64");
    assert!(our_x64.len() > 140, "body must exceed rel8 range");

    let x64_asm = r#"
.intel_syntax noprefix
.text
  jmp 1f
  jl 1f
  call 1f
  push rbp
  push r12
  mov rbp, rsp
  mov edi, esi
  movsxd rax, ecx
  mov eax, 0x12345678
  mov r9d, 42
  movabs rdx, 0x0123456789abcdef
  mov qword ptr [rbp - 0x120], r10
  mov r11, qword ptr [rbp - 0x120]
  mov dword ptr [rax - 0x120], r9d
  mov r10d, dword ptr [r12 - 0x120]
  lea r8, [rsp + 0x100]
  mov byte ptr [r9], r10b
  mov byte ptr [rdi + rcx], r11b
  movzx rdx, byte ptr [r9 + rcx]
  mov rax, qword ptr [r9 + r10*8]
  mov rax, qword ptr [r13 + rbx*8 + 8]
  mov qword ptr [rdi + rcx*8], r8
  add rax, rcx
  add r8d, r9d
  sub rdx, rsi
  sub eax, ecx
  add rcx, 0x1234
  add ebx, 1
  sub r11d, 3
  sub rsp, 0x100
  imul rax, rcx
  imul r8d, r9d
  neg rax
  not r8d
  and rax, rcx
  or edx, esi
  xor r8, r9
  and ecx, 0xff
  and rdi, -8
  cdq
  cqo
  idiv rcx
  idiv r9d
  div r8
  mul r9
  adc r10, r11
  bsf rcx, r12
  bsr rdx, r13
  shrd rax, rdx, cl
  shl rax, cl
  shr edx, cl
  sar r8, cl
  sar rax, 63
  shr rdx, 63
  shl rcx, 3
  cmp rax, rcx
  cmp r8d, r9d
  cmp rcx, 0x1234
  test r10, r10
  setl dil
  movzx rdi, dil
  setae r8b
  movzx r8, r8b
  cmovl rax, rcx
  cmovle r12d, r8d
  movq xmm0, rax
  movq r8, xmm1
  movapd xmm3, xmm4
  movapd xmm12, xmm9
  movsd xmm5, qword ptr [rip + 1f]
  movsd xmm11, qword ptr [rip + 1f]
  movsd xmm5, qword ptr [rbp - 0x120]
  movsd qword ptr [rbp - 0x120], xmm6
  movsd xmm3, qword ptr [r13 + rbx*8 + 8]
  movsd xmm14, qword ptr [r13 + rbx*8 + 8]
  addsd xmm0, xmm1
  addsd xmm10, xmm15
  subsd xmm0, xmm1
  subsd xmm11, xmm13
  mulsd xmm0, xmm1
  mulsd xmm14, xmm8
  divsd xmm0, xmm1
  divsd xmm9, xmm12
  ucomisd xmm0, xmm1
  ucomisd xmm15, xmm8
  cmpltsd xmm0, xmm12
  andpd xmm1, xmm13
  andnpd xmm2, xmm14
  orpd xmm1, xmm2
  cvtsi2sd xmm0, eax
  cvtsi2sd xmm1, r8
  cvttsd2si eax, xmm0
  cvttsd2si r9, xmm1
  cvttsd2si rax, xmm12
1:
  call rax
  call r12
  pop r12
  pop rbp
  syscall
  ret
"#;

    let clang_x64 = assemble_with_clang("x64", "x86_64", x64_asm);
    if cfg!(target_os = "macos") {
        assert!(
            clang_x64.is_some(),
            "clang -arch x86_64 must succeed on macOS"
        );
    }
    if let Some(clang_x64) = clang_x64 {
        assert_eq!(
            our_x64, clang_x64,
            "x86_64 machine-code mismatch against clang integrated assembler!\nours : {:02X?}\nclang: {:02X?}",
            our_x64, clang_x64
        );
    }
}

#[test]
fn aarch64_adr_uses_adrp_add_beyond_1mib() {
    let mut buf = aarch64::AArch64Buf::new();
    let target = buf.new_label();
    let data = buf.add_rodata(b"far-rodata".to_vec());
    buf.adr(0, target);
    buf.adr(1, data);
    // Emit 300,000 filler instructions (1.2 MiB > 1 MiB single-instruction ADR limit).
    for _ in 0..300_000 {
        buf.orr_reg(true, 31, 31, 31);
    }
    buf.bind(target);
    buf.ret();

    let image = buf.finish().expect("ADRP+ADD encodes targets past 1 MiB");
    let base: i64 = 0x1_0000_1000;
    let decode_adrp_add = |pc: usize| -> i64 {
        let w0 = u32::from_le_bytes(image[pc..pc + 4].try_into().unwrap());
        let w1 = u32::from_le_bytes(image[pc + 4..pc + 8].try_into().unwrap());
        assert_eq!(w0 & 0x9F00_0000, 0x9000_0000, "expected ADRP");
        assert_eq!(w1 & 0xFFC0_0000, 0x9100_0000, "expected ADD imm");
        let immlo = (w0 >> 29) & 0x3;
        let immhi = (w0 >> 5) & 0x7_FFFF;
        let raw21 = ((immhi << 2) | immlo) as i32;
        let delta_pages = ((raw21 << 11) >> 11) as i64;
        let page_off = ((w1 >> 10) & 0xFFF) as i64;
        ((base + pc as i64) & !0xFFF) + (delta_pages << 12) + page_off
    };

    let target_off: usize = (4 + 300_000) * 4;
    assert_eq!(decode_adrp_add(0), base + target_off as i64);
    let data_off = (target_off + 4).next_multiple_of(16);
    assert_eq!(decode_adrp_add(8), base + data_off as i64);
}

fn find_arm_tool(name: &str) -> Option<std::path::PathBuf> {
    if let Ok(out) = std::process::Command::new("which").arg(name).output()
        && out.status.success()
    {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !p.is_empty() {
            return Some(std::path::PathBuf::from(p));
        }
    }
    let st =
        std::path::PathBuf::from("/opt/ST/STM32CubeCLT_1.19.0/GNU-tools-for-STM32/bin").join(name);
    st.exists().then_some(st)
}

#[test]
fn thumb2_assembler_bit_exact_cross_check() {
    use emela_codegen_asm::isa::thumb2::{Cond, Reg, Thumb2Buf};

    let Some(arm_as) = find_arm_tool("arm-none-eabi-as") else {
        eprintln!("arm-none-eabi-as not installed; skipping Thumb-2 cross-check");
        return;
    };
    let arm_objcopy = find_arm_tool("arm-none-eabi-objcopy").expect("arm-none-eabi-objcopy");

    let mut b = Thumb2Buf::new();
    let fwd = b.new_label();
    let back = b.new_label();

    b.bind(back);
    b.mov_reg(Reg::R0, Reg::R1);
    b.mov_reg(Reg::R9, Reg::R12);
    b.movw(Reg::R0, 0x1234);
    b.movt(Reg::R0, 0xABCD);
    b.mov_imm32(Reg::R2, 0x0002_0026);
    b.add_reg(Reg::R0, Reg::R1, Reg::R2);
    b.adds_reg(Reg::R0, Reg::R1, Reg::R2);
    b.adc_reg(Reg::R3, Reg::R4, Reg::R5);
    b.sub_reg(Reg::R0, Reg::R1, Reg::R2);
    b.subs_reg(Reg::R0, Reg::R1, Reg::R2);
    b.sbc_reg(Reg::R3, Reg::R4, Reg::R5);
    b.rsb_imm0(Reg::R5, Reg::R0);
    b.rsbs_imm0(Reg::R0, Reg::R0);
    b.addw(Reg::R0, Reg::R1, 0x345);
    b.subw(Reg::Sp, Reg::Sp, 16);
    b.addw(Reg::Sp, Reg::Sp, 16);
    b.add_reg(Reg::Sp, Reg::Sp, Reg::R12);
    b.mul(Reg::R0, Reg::R1, Reg::R2);
    b.mla(Reg::R5, Reg::R0, Reg::R3, Reg::R5);
    b.mls(Reg::R2, Reg::R1, Reg::R7, Reg::R5);
    b.smull(Reg::R4, Reg::R5, Reg::R0, Reg::R2);
    b.umull(Reg::R4, Reg::R5, Reg::R0, Reg::R2);
    b.sdiv(Reg::R0, Reg::R0, Reg::R1);
    b.udiv(Reg::R1, Reg::R5, Reg::R7);
    b.and_reg(Reg::R0, Reg::R0, Reg::R1);
    b.orr_reg(Reg::R0, Reg::R0, Reg::R1);
    b.eor_reg(Reg::R0, Reg::R0, Reg::R1);
    b.mvn_reg(Reg::R0, Reg::R0);
    b.lsl_reg(Reg::R0, Reg::R0, Reg::R1);
    b.lsr_reg(Reg::R0, Reg::R0, Reg::R1);
    b.asr_reg(Reg::R0, Reg::R0, Reg::R1);
    b.lsl_imm(Reg::R0, Reg::R5, 2);
    b.lsr_imm(Reg::R0, Reg::R5, 7);
    b.asr_imm(Reg::R1, Reg::R0, 31);
    b.uxtb(Reg::R0, Reg::R0);
    b.sxtb(Reg::R1, Reg::R2);
    b.uxth(Reg::R3, Reg::R4);
    b.sxth(Reg::R5, Reg::R6);
    b.cmp_reg(Reg::R0, Reg::R1);
    b.cmp_imm8(Reg::R1, 32);
    b.tst_reg(Reg::R0, Reg::R1);
    b.it(Cond::Eq);
    b.movw(Reg::R0, 1);
    b.ldr_imm12(Reg::R4, Reg::Sp, 12);
    b.str_imm12(Reg::R4, Reg::Sp, 12);
    b.ldr_imm8_neg(Reg::R0, Reg::R4, 8);
    b.str_imm8_neg(Reg::R0, Reg::R4, 8);
    b.ldrb_imm12(Reg::R2, Reg::R4, 4);
    b.strb_imm12(Reg::R2, Reg::R3, 4);
    b.ldr_reg_lsl(Reg::R1, Reg::R4, Reg::R2, 2);
    b.str_reg_lsl(Reg::R1, Reg::R0, Reg::R6, 2);
    b.push(Reg::R4.bit() | Reg::R5.bit() | Reg::Lr.bit());
    b.pop(Reg::R4.bit() | Reg::R5.bit() | Reg::Pc.bit());
    b.push(Reg::R4.bit());
    b.pop(Reg::R4.bit());
    b.b_cond(Cond::Eq, fwd);
    b.b_cond(Cond::Lt, back);
    b.b_cond(Cond::Ge, fwd);
    b.b(back);
    b.bl(fwd);
    b.bx(Reg::Lr);
    b.blx(Reg::R12);
    b.nop();
    b.wfi();
    b.bkpt(0xAB);
    b.bind(fwd);
    b.nop();

    let (ours, relocs) = b.finish().expect("finish thumb2");
    assert!(relocs.is_empty());

    let asm_src = r#".syntax unified
.cpu cortex-m4
.thumb
.text
back:
  mov r0, r1
  mov r9, r12
  movw r0, #0x1234
  movt r0, #0xABCD
  movw r2, #0x0026
  movt r2, #0x0002
  add.w r0, r1, r2
  adds.w r0, r1, r2
  adc.w r3, r4, r5
  sub.w r0, r1, r2
  subs.w r0, r1, r2
  sbc.w r3, r4, r5
  rsb.w r5, r0, #0
  rsbs.w r0, r0, #0
  addw r0, r1, #0x345
  subw sp, sp, #16
  addw sp, sp, #16
  add sp, r12
  mul r0, r1, r2
  mla r5, r0, r3, r5
  mls r2, r1, r7, r5
  smull r4, r5, r0, r2
  umull r4, r5, r0, r2
  sdiv r0, r0, r1
  udiv r1, r5, r7
  and.w r0, r0, r1
  orr.w r0, r0, r1
  eor.w r0, r0, r1
  mvn.w r0, r0
  lsl.w r0, r0, r1
  lsr.w r0, r0, r1
  asr.w r0, r0, r1
  lsl.w r0, r5, #2
  lsr.w r0, r5, #7
  asr.w r1, r0, #31
  uxtb.w r0, r0
  sxtb.w r1, r2
  uxth.w r3, r4
  sxth.w r5, r6
  cmp.w r0, r1
  cmp.w r1, #32
  tst.w r0, r1
  it eq
  movweq r0, #1
  ldr.w r4, [sp, #12]
  str.w r4, [sp, #12]
  ldr.w r0, [r4, #-8]
  str.w r0, [r4, #-8]
  ldrb.w r2, [r4, #4]
  strb.w r2, [r3, #4]
  ldr.w r1, [r4, r2, lsl #2]
  str.w r1, [r0, r6, lsl #2]
  push.w {r4, r5, lr}
  pop.w {r4, r5, pc}
  str.w r4, [sp, #-4]!
  ldr.w r4, [sp], #4
  beq.w fwd
  blt.w back
  bge.w fwd
  b.w back
  bl fwd
  bx lr
  blx r12
  nop
  wfi
  bkpt #0xAB
fwd:
  nop
"#;

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("emela_thumb2_xcheck_{stamp}"));
    std::fs::create_dir_all(&dir).unwrap();
    let s_path = dir.join("t.s");
    let o_path = dir.join("t.o");
    let bin_path = dir.join("t.bin");
    std::fs::write(&s_path, asm_src).unwrap();

    let st = std::process::Command::new(&arm_as)
        .args(["-mcpu=cortex-m4", "-mthumb", "-o"])
        .arg(&o_path)
        .arg(&s_path)
        .status()
        .expect("run arm-none-eabi-as");
    assert!(st.success(), "arm-none-eabi-as failed");

    let st2 = std::process::Command::new(&arm_objcopy)
        .args(["-O", "binary", "-j", ".text"])
        .arg(&o_path)
        .arg(&bin_path)
        .status()
        .expect("run arm-none-eabi-objcopy");
    assert!(st2.success(), "arm-none-eabi-objcopy failed");

    let expected = std::fs::read(&bin_path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(
        ours,
        expected,
        "Thumb-2 machine-code mismatch against arm-none-eabi-as!\nours ({}B): {:02X?}\nas   ({}B): {:02X?}",
        ours.len(),
        ours,
        expected.len(),
        expected
    );
}
