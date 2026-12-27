//! Orthogonal target description: ISA × OS/container × calling convention.
//!
//! Separating the CPU instruction set ([`Isa`]), executable container ([`ContainerFormat`]), and
//! OS ABI ([`TargetAbi`]) lets all four `[target.asm]` platforms share the Heap IR lowering and
//! per-ISA encoders without duplicating compiler passes.

/// Supported target platforms of `[target.asm]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Platform {
    /// Apple Silicon macOS (AArch64, Mach-O 64-bit, embedded SHA-256 `LC_CODE_SIGNATURE`).
    MacOsArm64,
    /// Linux on 64-bit ARM (ARMv8.0-A baseline: Raspberry Pi 4/5, Orange Pi; ELF64 with 64 KiB `PT_LOAD`).
    LinuxAarch64,
    /// Linux on x86_64 (x86-64-v1 SSE2 baseline; ELF64 with direct Linux syscalls).
    LinuxX86_64,
    /// Windows on x86_64 (x86-64-v1 SSE2 baseline; PE32+ importing `kernel32.dll`).
    WindowsX86_64,
}

/// CPU instruction set architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Isa {
    AArch64,
    X86_64,
}

/// Executable container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContainerFormat {
    MachO,
    Elf64,
    Pe32Plus,
}

/// Target calling-convention and OS layout parameters used by lowering and container writers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetAbi {
    pub isa: Isa,
    pub container: ContainerFormat,
    /// Required stack alignment (in bytes) at call boundaries.
    pub stack_align: u32,
    /// Mandatory caller-allocated shadow space before a call (32 on Win64, 0 elsewhere).
    pub shadow_space: u32,
    /// Executable segment / page alignment in bytes (`0x4000` on macOS arm64, `0x10000` on Linux
    /// aarch64 for 4K/16K/64K kernels, `0x1000` on x86_64).
    pub segment_align: u64,
    /// Whether `x18` is reserved by the OS (true on Darwin/macOS arm64).
    pub reserve_x18: bool,
    /// Output executable filename (`main` on Unix, `main.exe` on Windows).
    pub executable_name: &'static str,
}

impl Platform {
    /// Detects the host platform at compile time.
    pub const fn host() -> Option<Platform> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            Some(Platform::MacOsArm64)
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            Some(Platform::LinuxAarch64)
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            Some(Platform::LinuxX86_64)
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            Some(Platform::WindowsX86_64)
        }
        #[cfg(not(any(
            all(target_os = "macos", target_arch = "aarch64"),
            all(target_os = "linux", target_arch = "aarch64"),
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
        )))]
        {
            None
        }
    }

    pub const fn isa(self) -> Isa {
        match self {
            Platform::MacOsArm64 | Platform::LinuxAarch64 => Isa::AArch64,
            Platform::LinuxX86_64 | Platform::WindowsX86_64 => Isa::X86_64,
        }
    }

    pub const fn container(self) -> ContainerFormat {
        match self {
            Platform::MacOsArm64 => ContainerFormat::MachO,
            Platform::LinuxAarch64 | Platform::LinuxX86_64 => ContainerFormat::Elf64,
            Platform::WindowsX86_64 => ContainerFormat::Pe32Plus,
        }
    }

    pub const fn abi(self) -> TargetAbi {
        match self {
            Platform::MacOsArm64 => TargetAbi {
                isa: Isa::AArch64,
                container: ContainerFormat::MachO,
                stack_align: 16,
                shadow_space: 0,
                segment_align: 0x4000,
                reserve_x18: true,
                executable_name: "main",
            },
            Platform::LinuxAarch64 => TargetAbi {
                isa: Isa::AArch64,
                container: ContainerFormat::Elf64,
                stack_align: 16,
                shadow_space: 0,
                segment_align: 0x10000,
                reserve_x18: false,
                executable_name: "main",
            },
            Platform::LinuxX86_64 => TargetAbi {
                isa: Isa::X86_64,
                container: ContainerFormat::Elf64,
                stack_align: 16,
                shadow_space: 0,
                segment_align: 0x1000,
                reserve_x18: false,
                executable_name: "main",
            },
            Platform::WindowsX86_64 => TargetAbi {
                isa: Isa::X86_64,
                container: ContainerFormat::Pe32Plus,
                stack_align: 16,
                shadow_space: 32,
                segment_align: 0x1000,
                reserve_x18: false,
                executable_name: "main.exe",
            },
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Platform::MacOsArm64 => "macos-arm64",
            Platform::LinuxAarch64 => "linux-aarch64",
            Platform::LinuxX86_64 => "linux-x86_64",
            Platform::WindowsX86_64 => "windows-x86_64",
        }
    }
}
