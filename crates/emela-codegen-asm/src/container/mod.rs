//! Platform executable container writers (zero external linker or codesign).
//!
//! - [`macho`]: Darwin arm64 `MH_EXECUTE` with embedded SHA-256 `LC_CODE_SIGNATURE` (and `MH_OBJECT`).
//! - [`elf64`]: Static Linux `ELF64` (`EM_X86_64` and `EM_AARCH64` with 64 KiB `PT_LOAD` alignment).
//! - [`elf32_arm`]: ARMv7E-M `ELF32` bare-metal Flash image (`ET_EXEC`) and relocatable `.o` (`ET_REL`).
//! - [`pe32`]: Windows x86_64 `PE32+` with `kernel32.dll` IAT and minimal `.reloc` for ASLR.

pub mod elf32_arm;
pub mod elf64;
pub mod macho;
pub mod pe32;

#[inline]
pub(crate) fn align_up(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}
