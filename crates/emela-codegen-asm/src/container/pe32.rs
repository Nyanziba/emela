//! Minimal Windows x86_64 PE32+ executable writer (`kernel32.dll` IAT + RIP-relative `.text`).
//!
//! Emits a valid PE32+ console executable (`IMAGE_SUBSYSTEM_WINDOWS_CUI`) importing Win32
//! functions from `kernel32.dll` and carrying a minimal `.reloc` section so `DYNAMIC_BASE`
//! (ASLR) stays enabled without absolute relocations in `.text`.

use crate::container::align_up;

/// Virtual address (RVA) of `.text` inside the PE32+ image.
pub const TEXT_RVA: u32 = 0x1000;
/// Default RVA of `.rdata` when `.text` fits in a single 4 KiB page.
pub const RDATA_RVA: u32 = 0x2000;

/// Describes the IAT layout produced in `.rdata` for `kernel32.dll`.
#[derive(Debug, Clone)]
pub struct PeImportLayout {
    pub rdata_rva: u32,
    /// RVA of the IAT (`DataDirectory[12]`); slot `i` lives at `iat_rva + i * 8`.
    pub iat_rva: u32,
    pub iat_size: u32,
    /// RVA of the Import Directory Table (`DataDirectory[1]`).
    pub idt_rva: u32,
    pub idt_size: u32,
    /// Raw `.rdata` section bytes.
    pub rdata: Vec<u8>,
}

/// Builds `.rdata` at the default [`RDATA_RVA`] for `kernel32.dll` imports.
pub fn build_kernel32_imports(imports: &[&str]) -> PeImportLayout {
    build_kernel32_imports_at(RDATA_RVA, imports)
}

/// Builds `.rdata` at `rdata_rva` containing an Import Directory Table, ILT, IAT, and Hint/Name
/// entries for `kernel32.dll`.
pub fn build_kernel32_imports_at(rdata_rva: u32, imports: &[&str]) -> PeImportLayout {
    let n = imports.len();
    let iat_off: usize = 0;
    let iat_size = (n + 1) * 8;
    let ilt_off = iat_off + iat_size;
    let idt_off = ilt_off + iat_size;
    let idt_size: usize = 40;
    let dll_name_off = idt_off + idt_size;
    let dll_name = b"KERNEL32.DLL\0";

    let mut hn_offsets = Vec::with_capacity(n);
    let mut cur = align_up(dll_name_off + dll_name.len(), 2);
    for name in imports {
        hn_offsets.push(cur);
        cur = align_up(cur + 2 + name.len() + 1, 2);
    }

    let mut rdata = vec![0u8; cur];
    for (i, &hn_off) in hn_offsets.iter().enumerate() {
        let rva = (rdata_rva as u64) + (hn_off as u64);
        rdata[iat_off + i * 8..iat_off + (i + 1) * 8].copy_from_slice(&rva.to_le_bytes());
        rdata[ilt_off + i * 8..ilt_off + (i + 1) * 8].copy_from_slice(&rva.to_le_bytes());
    }

    let ilt_rva = rdata_rva + ilt_off as u32;
    let dll_rva = rdata_rva + dll_name_off as u32;
    let iat_rva = rdata_rva + iat_off as u32;
    rdata[idt_off..idt_off + 4].copy_from_slice(&ilt_rva.to_le_bytes());
    rdata[idt_off + 12..idt_off + 16].copy_from_slice(&dll_rva.to_le_bytes());
    rdata[idt_off + 16..idt_off + 20].copy_from_slice(&iat_rva.to_le_bytes());

    rdata[dll_name_off..dll_name_off + dll_name.len()].copy_from_slice(dll_name);
    for (name, &hn_off) in imports.iter().zip(&hn_offsets) {
        rdata[hn_off + 2..hn_off + 2 + name.len()].copy_from_slice(name.as_bytes());
    }

    PeImportLayout {
        rdata_rva,
        iat_rva,
        iat_size: iat_size as u32,
        idt_rva: rdata_rva + idt_off as u32,
        idt_size: idt_size as u32,
        rdata,
    }
}

/// Computes the contiguous `.rdata` RVA immediately following `.text` of `code_len` bytes.
pub fn rdata_rva_for_code_len(code_len: usize) -> u32 {
    TEXT_RVA + align_up(code_len.max(1), 0x1000) as u32
}

/// Emits a valid Windows x86_64 PE32+ executable image with contiguous `.text`, `.rdata`, `.reloc`.
pub fn emit_pe32_executable(code: &[u8], entry_offset: u32, imports: &PeImportLayout) -> Vec<u8> {
    let file_align: usize = 0x200;
    let sect_align: u32 = 0x1000;
    let image_base: u64 = 0x0000_0001_4000_0000;

    let rdata_rva = imports.rdata_rva;
    debug_assert_eq!(rdata_rva, rdata_rva_for_code_len(code.len()));
    let reloc_rva = rdata_rva + align_up(imports.rdata.len().max(1), sect_align as usize) as u32;

    let text_raw_off: usize = file_align; // 0x200
    let text_raw_size: usize = align_up(code.len().max(1), file_align);
    let rdata_raw_off: usize = text_raw_off + text_raw_size;
    let rdata_raw_size: usize = align_up(imports.rdata.len().max(1), file_align);
    // Minimal 8-byte empty base relocation block (PageRVA=0, BlockSize=8) so DYNAMIC_BASE is valid.
    let reloc_bytes: [u8; 8] = [0, 0, 0, 0, 8, 0, 0, 0];
    let reloc_raw_off: usize = rdata_raw_off + rdata_raw_size;
    let reloc_raw_size: usize = file_align;
    let total_file_size = reloc_raw_off + reloc_raw_size;

    let size_of_image: u32 = reloc_rva + sect_align;
    let mut out = vec![0u8; total_file_size];

    // ---- DOS Header (64 bytes) ----
    out[0..2].copy_from_slice(b"MZ");
    out[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());

    // ---- PE Signature + COFF File Header (4 + 20 = 24 bytes at 0x40) ----
    let mut p = 0x40;
    out[p..p + 4].copy_from_slice(b"PE\0\0");
    p += 4;
    out[p..p + 2].copy_from_slice(&0x8664u16.to_le_bytes());
    out[p + 2..p + 4].copy_from_slice(&3u16.to_le_bytes());
    out[p + 16..p + 18].copy_from_slice(&240u16.to_le_bytes());
    out[p + 18..p + 20].copy_from_slice(&0x0022u16.to_le_bytes());
    p += 20;

    // ---- Optional Header PE32+ (240 bytes) ----
    let opt = p;
    out[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
    out[opt + 4..opt + 8].copy_from_slice(&(text_raw_size as u32).to_le_bytes());
    out[opt + 16..opt + 20].copy_from_slice(&(TEXT_RVA + entry_offset).to_le_bytes());
    out[opt + 20..opt + 24].copy_from_slice(&TEXT_RVA.to_le_bytes());
    out[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
    out[opt + 32..opt + 36].copy_from_slice(&sect_align.to_le_bytes());
    out[opt + 36..opt + 40].copy_from_slice(&(file_align as u32).to_le_bytes());
    out[opt + 40..opt + 42].copy_from_slice(&6u16.to_le_bytes());
    out[opt + 48..opt + 50].copy_from_slice(&6u16.to_le_bytes());
    out[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
    out[opt + 60..opt + 64].copy_from_slice(&(file_align as u32).to_le_bytes());
    out[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // WINDOWS_CUI
    out[opt + 70..opt + 72].copy_from_slice(&0x0160u16.to_le_bytes()); // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT
    out[opt + 72..opt + 80].copy_from_slice(&0x0010_0000u64.to_le_bytes());
    out[opt + 80..opt + 88].copy_from_slice(&0x1000u64.to_le_bytes());
    out[opt + 88..opt + 96].copy_from_slice(&0x0010_0000u64.to_le_bytes());
    out[opt + 96..opt + 104].copy_from_slice(&0x1000u64.to_le_bytes());
    out[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

    let dd = opt + 112;
    out[dd + 8..dd + 12].copy_from_slice(&imports.idt_rva.to_le_bytes());
    out[dd + 12..dd + 16].copy_from_slice(&imports.idt_size.to_le_bytes());
    out[dd + 40..dd + 44].copy_from_slice(&reloc_rva.to_le_bytes());
    out[dd + 44..dd + 48].copy_from_slice(&(reloc_bytes.len() as u32).to_le_bytes());
    out[dd + 96..dd + 100].copy_from_slice(&imports.iat_rva.to_le_bytes());
    out[dd + 100..dd + 104].copy_from_slice(&imports.iat_size.to_le_bytes());
    p += 240;

    let write_section = |buf: &mut [u8],
                         off: usize,
                         name: &[u8; 8],
                         vsize: u32,
                         vaddr: u32,
                         raw_size: u32,
                         raw_off: u32,
                         chars: u32| {
        buf[off..off + 8].copy_from_slice(name);
        buf[off + 8..off + 12].copy_from_slice(&vsize.to_le_bytes());
        buf[off + 12..off + 16].copy_from_slice(&vaddr.to_le_bytes());
        buf[off + 16..off + 20].copy_from_slice(&raw_size.to_le_bytes());
        buf[off + 20..off + 24].copy_from_slice(&raw_off.to_le_bytes());
        buf[off + 36..off + 40].copy_from_slice(&chars.to_le_bytes());
    };
    write_section(
        &mut out,
        p,
        b".text\0\0\0",
        code.len() as u32,
        TEXT_RVA,
        text_raw_size as u32,
        text_raw_off as u32,
        0x6000_0020,
    );
    write_section(
        &mut out,
        p + 40,
        b".rdata\0\0",
        imports.rdata.len() as u32,
        rdata_rva,
        rdata_raw_size as u32,
        rdata_raw_off as u32,
        0x4000_0040,
    );
    write_section(
        &mut out,
        p + 80,
        b".reloc\0\0",
        reloc_bytes.len() as u32,
        reloc_rva,
        reloc_raw_size as u32,
        reloc_raw_off as u32,
        0x4200_0040,
    );

    out[text_raw_off..text_raw_off + code.len()].copy_from_slice(code);
    out[rdata_raw_off..rdata_raw_off + imports.rdata.len()].copy_from_slice(&imports.rdata);
    out[reloc_raw_off..reloc_raw_off + reloc_bytes.len()].copy_from_slice(&reloc_bytes);
    out
}
