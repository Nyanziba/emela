//! Static Linux ELF64 executable writer (`EM_X86_64` and `EM_AARCH64`).
//!
//! Aligns `PT_LOAD` to 64 KiB (`0x10000`) for `EM_AARCH64` so binaries run on 4 KiB, 16 KiB
//! (Raspberry Pi 5), and 64 KiB Linux kernels alike, and to 4 KiB (`0x1000`) for `EM_X86_64`.

use crate::container::align_up;

pub const EM_X86_64: u16 = 0x3E;
pub const EM_AARCH64: u16 = 0xB7;

/// Emits a self-contained static ELF64 executable (`ET_EXEC`) with one `R|X` `PT_LOAD` segment.
///
/// `entry_offset` is the byte offset of `_start` inside `code`.
pub fn emit_static_executable(e_machine: u16, code: &[u8], entry_offset: usize) -> Vec<u8> {
    let base_vaddr: u64 = 0x0040_0000;
    let p_align: u64 = if e_machine == EM_AARCH64 {
        0x1_0000 // 64 KiB: works on 4K, 16K (Pi 5), and 64K page kernels
    } else {
        0x1000
    };
    let ehdr_size: usize = 64;
    let phdr_size: usize = 56;
    let code_off: usize = align_up(ehdr_size + phdr_size, 16);
    let total_size = code_off + code.len();
    let entry_vaddr = base_vaddr + (code_off + entry_offset) as u64;

    let mut out = Vec::with_capacity(total_size);

    // ---- Elf64_Ehdr (64 bytes) ----
    out.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // EI_MAG
        2,    // ELFCLASS64
        1,    // ELFDATA2LSB
        1,    // EV_CURRENT
        0,    // ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0, // padding
    ]);
    out.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC
    out.extend_from_slice(&e_machine.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // e_version
    out.extend_from_slice(&entry_vaddr.to_le_bytes()); // e_entry
    out.extend_from_slice(&(ehdr_size as u64).to_le_bytes()); // e_phoff
    out.extend_from_slice(&0u64.to_le_bytes()); // e_shoff
    out.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    out.extend_from_slice(&(ehdr_size as u16).to_le_bytes()); // e_ehsize
    out.extend_from_slice(&(phdr_size as u16).to_le_bytes()); // e_phentsize
    out.extend_from_slice(&1u16.to_le_bytes()); // e_phnum
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shnum
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx
    debug_assert_eq!(out.len(), ehdr_size);

    // ---- Elf64_Phdr (56 bytes): PT_LOAD (R|X) ----
    out.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD
    out.extend_from_slice(&5u32.to_le_bytes()); // p_flags = PF_R | PF_X
    out.extend_from_slice(&0u64.to_le_bytes()); // p_offset
    out.extend_from_slice(&base_vaddr.to_le_bytes()); // p_vaddr
    out.extend_from_slice(&base_vaddr.to_le_bytes()); // p_paddr
    out.extend_from_slice(&(total_size as u64).to_le_bytes()); // p_filesz
    out.extend_from_slice(&(total_size as u64).to_le_bytes()); // p_memsz
    out.extend_from_slice(&p_align.to_le_bytes()); // p_align
    debug_assert_eq!(out.len(), ehdr_size + phdr_size);

    // Pad to code_off and emit code + rodata.
    out.resize(code_off, 0);
    out.extend_from_slice(code);
    out
}
