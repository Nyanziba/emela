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
    /// STMicroelectronics STM32G473RC (Cortex-M4F Thumb-2, standalone Flash ELF32 at `0x0800_0000`).
    Stm32G473Rc,
    /// QEMU Cortex-M4 (`mps2-an386`, Thumb-2, standalone Flash ELF32 at `0x0000_0000` with semihosting).
    CortexM4Qemu,
    /// STMicroelectronics STM32G473RC relocatable object (`ET_REL` `.o` for linking with C firmware).
    Stm32G473RcObj,
}

/// CPU instruction set architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Isa {
    AArch64,
    X86_64,
    Thumb2,
}

/// Executable container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContainerFormat {
    MachO,
    Elf64,
    Pe32Plus,
    Elf32Arm,
    Elf32ArmRel,
}

/// Bare-metal Flash and SRAM layout for microcontroller targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryMap {
    pub flash_origin: u32,
    pub flash_size: u32,
    pub sram_origin: u32,
    pub sram_size: u32,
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
            Platform::Stm32G473Rc | Platform::CortexM4Qemu | Platform::Stm32G473RcObj => {
                Isa::Thumb2
            }
        }
    }

    pub const fn container(self) -> ContainerFormat {
        match self {
            Platform::MacOsArm64 => ContainerFormat::MachO,
            Platform::LinuxAarch64 | Platform::LinuxX86_64 => ContainerFormat::Elf64,
            Platform::WindowsX86_64 => ContainerFormat::Pe32Plus,
            Platform::Stm32G473Rc | Platform::CortexM4Qemu => ContainerFormat::Elf32Arm,
            Platform::Stm32G473RcObj => ContainerFormat::Elf32ArmRel,
        }
    }

    pub const fn memory_map(self) -> Option<MemoryMap> {
        match self {
            Platform::Stm32G473Rc => Some(MemoryMap {
                flash_origin: 0x0800_0000,
                flash_size: 256 * 1024,
                sram_origin: 0x2000_0000,
                sram_size: 128 * 1024,
            }),
            Platform::CortexM4Qemu => Some(MemoryMap {
                flash_origin: 0x0000_0000,
                flash_size: 4 * 1024 * 1024,
                sram_origin: 0x2000_0000,
                sram_size: 128 * 1024,
            }),
            Platform::MacOsArm64
            | Platform::LinuxAarch64
            | Platform::LinuxX86_64
            | Platform::WindowsX86_64
            | Platform::Stm32G473RcObj => None,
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
            Platform::Stm32G473Rc => TargetAbi {
                isa: Isa::Thumb2,
                container: ContainerFormat::Elf32Arm,
                stack_align: 8,
                shadow_space: 0,
                segment_align: 0x100,
                reserve_x18: false,
                executable_name: "main.elf",
            },
            Platform::CortexM4Qemu => TargetAbi {
                isa: Isa::Thumb2,
                container: ContainerFormat::Elf32Arm,
                stack_align: 8,
                shadow_space: 0,
                segment_align: 0x100,
                reserve_x18: false,
                executable_name: "main.elf",
            },
            Platform::Stm32G473RcObj => TargetAbi {
                isa: Isa::Thumb2,
                container: ContainerFormat::Elf32ArmRel,
                stack_align: 8,
                shadow_space: 0,
                segment_align: 4,
                reserve_x18: false,
                executable_name: "main.o",
            },
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Platform::MacOsArm64 => "macos-arm64",
            Platform::LinuxAarch64 => "linux-aarch64",
            Platform::LinuxX86_64 => "linux-x86_64",
            Platform::WindowsX86_64 => "windows-x86_64",
            Platform::Stm32G473Rc => "stm32g473rc",
            Platform::CortexM4Qemu => "cortex-m4-qemu",
            Platform::Stm32G473RcObj => "stm32g473rc-obj",
        }
    }
}
