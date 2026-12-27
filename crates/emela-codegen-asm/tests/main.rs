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
