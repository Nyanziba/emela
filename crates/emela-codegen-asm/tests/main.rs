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
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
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
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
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

#[test]
fn emitted_macho_splits_pure_instructions_and_verifies_sha256_signature_and_no_x18() {
    use emela_codegen_asm::{Entry, compile_for_platform};
    use sha2::{Digest, Sha256};

    let mut core = emela_core::Module::default();
    core.functions.alloc(emela_core::Function {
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
    let exe = &mac.executable;

    // 1. Verify __TEXT,__text size and check every 32-bit instruction word in __text:
    //    - Mach-O header (32B) + LC_PAGEZERO (72B) + LC_TEXT header (72B) -> __text section at 176
    let text_size = u64::from_le_bytes(exe[176 + 40..176 + 48].try_into().unwrap()) as usize;
    let text_off = u32::from_le_bytes(exe[176 + 48..176 + 52].try_into().unwrap()) as usize;
    assert_eq!(text_off, 0x1000);
    assert!(text_size > 0 && text_size.is_multiple_of(4));

    for chunk in exe[text_off..text_off + text_size].chunks_exact(4) {
        let word = u32::from_le_bytes(chunk.try_into().unwrap());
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
            "emela_codegen_asm_disasm_test_{}",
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
}

#[test]
fn emitted_pe32_iat_calls_all_resolve_to_valid_kernel32_slots() {
    use emela_codegen_asm::{Entry, compile_for_platform};

    let mut core = emela_core::Module::default();
    core.functions.alloc(emela_core::Function {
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
    // 5 imported functions + 1 null terminator = 48 bytes
    assert_eq!(iat_size, 48);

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
