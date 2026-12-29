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
    let code_off: usize = if e_machine == EM_AARCH64 {
        // Keep AArch64 code 4 KiB-aligned so `ADRP` page deltas match runtime virtual addresses.
        0x1000
    } else {
        align_up(ehdr_size + phdr_size, 16)
    };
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

/// Configuration and fault-injection hooks for [`emit_dynamic_executable`].
#[derive(Debug, Clone, Copy)]
pub struct DynamicElfOptions<'a> {
    pub interp: &'a str,
    pub needed: &'a [&'a str],
    pub symbols: &'a [&'a str],
    pub runpath: Option<&'a str>,
    /// Fault injection: omit `DT_HASH` from `.dynamic` to test dynamic loader behavior.
    pub omit_dt_hash: bool,
}

/// Emits a dynamically linked Linux ELF64 executable (`ET_EXEC`) with `PT_PHDR`, `PT_INTERP`,
/// `PT_LOAD` (R|X), `PT_LOAD` (R|W for `.dynamic` + `.got`), and `PT_DYNAMIC` (zero external `ld`).
///
/// `image` is laid out as `[0..text_len]` (`.text`), `[text_len..text_len + stubs_len]` (`.stubs`,
/// 6 bytes per import on `EM_X86_64`, 12 bytes per import on `EM_AARCH64`), and trailing `.rodata`.
pub fn emit_dynamic_executable(
    e_machine: u16,
    image: &[u8],
    text_len: usize,
    stubs_len: usize,
    entry_offset: usize,
    opts: DynamicElfOptions<'_>,
) -> Vec<u8> {
    let stub_stride = match e_machine {
        EM_X86_64 => 6,
        EM_AARCH64 => 12,
        other => panic!("unsupported ELF64 machine {other:#x}"),
    };
    let n_syms = opts.symbols.len();
    assert_eq!(
        stubs_len,
        n_syms * stub_stride,
        "stubs_len ({stubs_len}) != n_syms * stub_stride ({})",
        n_syms * stub_stride
    );
    assert!(text_len + stubs_len <= image.len());

    let base_vaddr: u64 = 0x0040_0000;
    let p_align: usize = if e_machine == EM_AARCH64 {
        0x1_0000
    } else {
        0x1000
    };
    let ehdr_size: usize = 64;
    let phdr_size: usize = 56;
    let phnum: usize = 5;
    let meta_start = ehdr_size + phdr_size * phnum;

    // .interp
    let mut interp_bytes = opts.interp.as_bytes().to_vec();
    interp_bytes.push(0);
    let interp_off = meta_start;
    let interp_len = interp_bytes.len();

    // .dynstr
    let mut dynstr = vec![0u8];
    let mut needed_offs = Vec::with_capacity(opts.needed.len());
    for s in opts.needed {
        needed_offs.push(dynstr.len() as u64);
        dynstr.extend_from_slice(s.as_bytes());
        dynstr.push(0);
    }
    let runpath_off = opts.runpath.map(|rp| {
        let o = dynstr.len() as u64;
        dynstr.extend_from_slice(rp.as_bytes());
        dynstr.push(0);
        o
    });
    let mut sym_name_offs = Vec::with_capacity(n_syms);
    for s in opts.symbols {
        sym_name_offs.push(dynstr.len() as u32);
        dynstr.extend_from_slice(s.as_bytes());
        dynstr.push(0);
    }

    // .hash (SysV: nbucket=1, nchain=n_syms+1, bucket=[0], chain=[0; n_syms+1])
    let hash_off = align_up(interp_off + interp_len, 4);
    let hash_words = 2 + 1 + (n_syms + 1);
    let hash_len = hash_words * 4;

    // .dynsym (24 bytes per Elf64_Sym; index 0 is STN_UNDEF)
    let dynsym_off = align_up(hash_off + hash_len, 8);
    let dynsym_len = (n_syms + 1) * 24;

    // .dynstr right after .dynsym
    let dynstr_off = dynsym_off + dynsym_len;
    let dynstr_len = dynstr.len();

    // .rela.dyn (24 bytes per Elf64_Rela; filled after got_vaddr is known)
    let rela_off = align_up(dynstr_off + dynstr_len, 8);
    let rela_len = n_syms * 24;

    // .text starts on a 4 KiB boundary so ADRP and RIP-relative offsets stay exact.
    let code_off = align_up(rela_off + rela_len, 0x1000);
    let rx_size = code_off + image.len();

    // R|W segment: .dynamic + .got (aligned to p_align).
    let rw_fileoff = align_up(rx_size, p_align);
    let rw_vaddr = base_vaddr + rw_fileoff as u64;

    let mut dyn_entries: Vec<(i64, u64)> = Vec::new();
    for &no in &needed_offs {
        dyn_entries.push((1, no)); // DT_NEEDED
    }
    if let Some(ro) = runpath_off {
        dyn_entries.push((29, ro)); // DT_RUNPATH
    }
    if !opts.omit_dt_hash {
        dyn_entries.push((4, base_vaddr + hash_off as u64)); // DT_HASH
    }
    dyn_entries.push((5, base_vaddr + dynstr_off as u64)); // DT_STRTAB
    dyn_entries.push((6, base_vaddr + dynsym_off as u64)); // DT_SYMTAB
    dyn_entries.push((10, dynstr_len as u64)); // DT_STRSZ
    dyn_entries.push((11, 24)); // DT_SYMENT
    dyn_entries.push((7, base_vaddr + rela_off as u64)); // DT_RELA
    dyn_entries.push((8, rela_len as u64)); // DT_RELASZ
    dyn_entries.push((9, 24)); // DT_RELAENT
    dyn_entries.push((0, 0)); // DT_NULL

    let dyn_size = dyn_entries.len() * 16;
    let got_off_in_rw = align_up(dyn_size, 8);
    let got_vaddr = rw_vaddr + got_off_in_rw as u64;
    let got_size = (n_syms * 8).max(8);
    let rw_size = got_off_in_rw + got_size;

    // Patch stubs to jump through .got[i]
    let mut patched_image = image.to_vec();
    for i in 0..n_syms {
        let stub_off_in_img = text_len + i * stub_stride;
        let stub_vaddr = base_vaddr + (code_off + stub_off_in_img) as u64;
        let slot_vaddr = got_vaddr + (i * 8) as u64;
        match e_machine {
            EM_X86_64 => {
                let disp = (slot_vaddr as i64 - (stub_vaddr + 6) as i64) as i32;
                patched_image[stub_off_in_img] = 0xFF;
                patched_image[stub_off_in_img + 1] = 0x25;
                patched_image[stub_off_in_img + 2..stub_off_in_img + 6]
                    .copy_from_slice(&disp.to_le_bytes());
            }
            EM_AARCH64 => {
                let delta_pages = ((slot_vaddr >> 12) as i64) - ((stub_vaddr >> 12) as i64);
                let u = delta_pages as u32;
                let adrp = 0x9000_0010u32 | ((u & 3) << 29) | (((u >> 2) & 0x7_FFFF) << 5);
                let page_off = (slot_vaddr & 0xFFF) as u32;
                let ldr = 0xF940_0210u32 | ((page_off >> 3) << 10);
                let br = 0xD61F_0200u32;
                patched_image[stub_off_in_img..stub_off_in_img + 4]
                    .copy_from_slice(&adrp.to_le_bytes());
                patched_image[stub_off_in_img + 4..stub_off_in_img + 8]
                    .copy_from_slice(&ldr.to_le_bytes());
                patched_image[stub_off_in_img + 8..stub_off_in_img + 12]
                    .copy_from_slice(&br.to_le_bytes());
            }
            _ => unreachable!(),
        }
    }

    let entry_vaddr = base_vaddr + (code_off + entry_offset) as u64;
    let reloc_type: u64 = if e_machine == EM_AARCH64 { 1025 } else { 6 }; // R_*_GLOB_DAT

    let mut out = vec![0u8; rw_fileoff + rw_size];

    // Elf64_Ehdr
    out[0..16].copy_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    out[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    out[18..20].copy_from_slice(&e_machine.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[24..32].copy_from_slice(&entry_vaddr.to_le_bytes());
    out[32..40].copy_from_slice(&(ehdr_size as u64).to_le_bytes());
    out[52..54].copy_from_slice(&(ehdr_size as u16).to_le_bytes());
    out[54..56].copy_from_slice(&(phdr_size as u16).to_le_bytes());
    out[56..58].copy_from_slice(&(phnum as u16).to_le_bytes());

    let write_phdr = |buf: &mut [u8],
                      idx: usize,
                      p_type: u32,
                      p_flags: u32,
                      off: u64,
                      vaddr: u64,
                      sz: u64,
                      align: u64| {
        let p = ehdr_size + idx * phdr_size;
        buf[p..p + 4].copy_from_slice(&p_type.to_le_bytes());
        buf[p + 4..p + 8].copy_from_slice(&p_flags.to_le_bytes());
        buf[p + 8..p + 16].copy_from_slice(&off.to_le_bytes());
        buf[p + 16..p + 24].copy_from_slice(&vaddr.to_le_bytes());
        buf[p + 24..p + 32].copy_from_slice(&vaddr.to_le_bytes());
        buf[p + 32..p + 40].copy_from_slice(&sz.to_le_bytes());
        buf[p + 40..p + 48].copy_from_slice(&sz.to_le_bytes());
        buf[p + 48..p + 56].copy_from_slice(&align.to_le_bytes());
    };
    write_phdr(
        &mut out,
        0,
        6,
        4,
        ehdr_size as u64,
        base_vaddr + ehdr_size as u64,
        (phdr_size * phnum) as u64,
        8,
    ); // PT_PHDR
    write_phdr(
        &mut out,
        1,
        3,
        4,
        interp_off as u64,
        base_vaddr + interp_off as u64,
        interp_len as u64,
        1,
    ); // PT_INTERP
    write_phdr(
        &mut out,
        2,
        1,
        5,
        0,
        base_vaddr,
        rx_size as u64,
        p_align as u64,
    ); // PT_LOAD R|X
    write_phdr(
        &mut out,
        3,
        1,
        6,
        rw_fileoff as u64,
        rw_vaddr,
        rw_size as u64,
        p_align as u64,
    ); // PT_LOAD R|W
    write_phdr(
        &mut out,
        4,
        2,
        6,
        rw_fileoff as u64,
        rw_vaddr,
        dyn_size as u64,
        8,
    ); // PT_DYNAMIC

    // .interp
    out[interp_off..interp_off + interp_len].copy_from_slice(&interp_bytes);
    // .hash
    out[hash_off..hash_off + 4].copy_from_slice(&1u32.to_le_bytes()); // nbucket
    out[hash_off + 4..hash_off + 8].copy_from_slice(&((n_syms + 1) as u32).to_le_bytes()); // nchain
    // .dynsym
    for (i, &name_off) in sym_name_offs.iter().enumerate() {
        let p = dynsym_off + (i + 1) * 24;
        out[p..p + 4].copy_from_slice(&name_off.to_le_bytes());
        out[p + 4] = 0x12; // STB_GLOBAL | STT_FUNC
    }
    // .dynstr
    out[dynstr_off..dynstr_off + dynstr_len].copy_from_slice(&dynstr);
    // .rela.dyn
    for i in 0..n_syms {
        let p = rela_off + i * 24;
        let r_offset = got_vaddr + (i * 8) as u64;
        let r_info = (((i + 1) as u64) << 32) | reloc_type;
        out[p..p + 8].copy_from_slice(&r_offset.to_le_bytes());
        out[p + 8..p + 16].copy_from_slice(&r_info.to_le_bytes());
    }
    // .text + .stubs + .rodata
    out[code_off..code_off + image.len()].copy_from_slice(&patched_image);
    // .dynamic
    for (i, &(tag, val)) in dyn_entries.iter().enumerate() {
        let p = rw_fileoff + i * 16;
        out[p..p + 8].copy_from_slice(&tag.to_le_bytes());
        out[p + 8..p + 16].copy_from_slice(&val.to_le_bytes());
    }
    out
}
