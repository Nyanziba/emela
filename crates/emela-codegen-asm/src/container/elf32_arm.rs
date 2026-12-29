//! ARMv7E-M (Cortex-M4/M4F, Thumb-2) ELF32 container writers.
//!
//! - [`emit_baremetal_elf32`]: standalone `ET_EXEC` Flash image starting with a Cortex-M vector
//!   table at `flash_origin` (ready for QEMU or `STM32_Programmer_CLI`).
//! - [`extract_raw_flash_bin`]: extracts the contiguous Flash payload from an emitted `ET_EXEC`.
//! - [`emit_relocatable_elf32`]: `ET_REL` `.o` with valid AEABI Cortex-M4F `.ARM.attributes`,
//!   `$t` Thumb mapping symbol, and optional `.rel.text` for linking directly with
//!   `arm-none-eabi-gcc -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard -mthumb`.

use crate::container::align_up;
use crate::isa::thumb2::ArmReloc;

pub const EM_ARM: u16 = 40;
pub const EF_ARM_EABI_VER5: u32 = 0x0500_0000;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_REL: u32 = 9;
const SHT_ARM_ATTRIBUTES: u32 = 0x7000_0003;

const SHF_ALLOC: u32 = 0x2;
const SHF_EXECINSTR: u32 = 0x4;

/// Global Thumb function symbol exported in an `ET_REL` ELF32 object.
#[derive(Debug, Clone)]
pub struct ArmSymbol {
    pub name: String,
    /// Byte offset inside `.text` (without Thumb bit; writer sets bit 0 in `st_value`).
    pub offset: u32,
    pub size: u32,
}

/// Emits a standalone bare-metal ARM EABI5 ELF32 executable (`ET_EXEC`).
///
/// `image` is loaded at `flash_origin` (and should start with the Cortex-M vector table).
/// `entry_vaddr` is the address of `Reset_Handler` without the Thumb bit (bit 0 is set here).
pub fn emit_baremetal_elf32(flash_origin: u32, image: &[u8], entry_vaddr: u32) -> Vec<u8> {
    const EHDR_SIZE: usize = 52;
    const PHDR_SIZE: usize = 32;
    const IMG_OFF: usize = 0x100;

    let mut out = Vec::with_capacity(IMG_OFF + image.len());
    // ---- Elf32_Ehdr (52 bytes) ----
    out.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // EI_MAG
        1,    // ELFCLASS32
        1,    // ELFDATA2LSB
        1,    // EV_CURRENT
        0,    // ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0, // padding
    ]);
    out.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC
    out.extend_from_slice(&EM_ARM.to_le_bytes()); // e_machine = EM_ARM
    out.extend_from_slice(&1u32.to_le_bytes()); // e_version
    out.extend_from_slice(&(entry_vaddr | 1).to_le_bytes()); // e_entry (Thumb bit set)
    out.extend_from_slice(&(EHDR_SIZE as u32).to_le_bytes()); // e_phoff
    out.extend_from_slice(&0u32.to_le_bytes()); // e_shoff
    out.extend_from_slice(&EF_ARM_EABI_VER5.to_le_bytes()); // e_flags
    out.extend_from_slice(&(EHDR_SIZE as u16).to_le_bytes()); // e_ehsize
    out.extend_from_slice(&(PHDR_SIZE as u16).to_le_bytes()); // e_phentsize
    out.extend_from_slice(&1u16.to_le_bytes()); // e_phnum
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shnum
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx
    debug_assert_eq!(out.len(), EHDR_SIZE);

    // ---- Elf32_Phdr (32 bytes): PT_LOAD (R|X) ----
    out.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD
    out.extend_from_slice(&(IMG_OFF as u32).to_le_bytes()); // p_offset
    out.extend_from_slice(&flash_origin.to_le_bytes()); // p_vaddr
    out.extend_from_slice(&flash_origin.to_le_bytes()); // p_paddr
    out.extend_from_slice(&(image.len() as u32).to_le_bytes()); // p_filesz
    out.extend_from_slice(&(image.len() as u32).to_le_bytes()); // p_memsz
    out.extend_from_slice(&5u32.to_le_bytes()); // p_flags = PF_R | PF_X
    out.extend_from_slice(&0x100u32.to_le_bytes()); // p_align
    debug_assert_eq!(out.len(), EHDR_SIZE + PHDR_SIZE);

    out.resize(IMG_OFF, 0);
    out.extend_from_slice(image);
    out
}

/// Extracts the raw Flash binary payload from a bare-metal ELF32 produced by
/// [`emit_baremetal_elf32`].
pub fn extract_raw_flash_bin(elf: &[u8]) -> Option<Vec<u8>> {
    if elf.len() < 52 + 32 || &elf[0..4] != b"\x7FELF" || elf[4] != 1 {
        return None;
    }
    let phoff = u32::from_le_bytes(elf[28..32].try_into().ok()?) as usize;
    if elf.len() < phoff + 32 {
        return None;
    }
    let p_offset = u32::from_le_bytes(elf[phoff + 4..phoff + 8].try_into().ok()?) as usize;
    let p_filesz = u32::from_le_bytes(elf[phoff + 16..phoff + 20].try_into().ok()?) as usize;
    let end = p_offset.checked_add(p_filesz)?;
    if end > elf.len() {
        return None;
    }
    Some(elf[p_offset..end].to_vec())
}

/// Builds the `.ARM.attributes` section matching STM32G473RC (`cortex-m4`, `fpv4-sp-d16`,
/// `mfloat-abi=hard`, `mthumb`).
fn build_arm_attributes() -> Vec<u8> {
    let mut tags = Vec::new();
    // Tag_CPU_name (5): "7E-M\0"
    tags.push(5);
    tags.extend_from_slice(b"7E-M\0");
    // Tag_CPU_arch (6): v7E-M (13)
    tags.extend_from_slice(&[6, 13]);
    // Tag_CPU_arch_profile (7): Microcontroller ('M')
    tags.extend_from_slice(&[7, b'M']);
    // Tag_THUMB_ISA_use (9): Thumb-2 (2)
    tags.extend_from_slice(&[9, 2]);
    // Tag_FP_arch (10): VFPv4-D16 (6)
    tags.extend_from_slice(&[10, 6]);
    // Tag_ABI_PCS_wchar_t (18): 4
    tags.extend_from_slice(&[18, 4]);
    // Tag_ABI_FP_denormal (20): Needed (1)
    tags.extend_from_slice(&[20, 1]);
    // Tag_ABI_FP_exceptions (21): Needed (1)
    tags.extend_from_slice(&[21, 1]);
    // Tag_ABI_FP_number_model (23): IEEE 754 (3)
    tags.extend_from_slice(&[23, 3]);
    // Tag_ABI_align_needed (24): 8-byte (1)
    tags.extend_from_slice(&[24, 1]);
    // Tag_ABI_align_preserved (25): 8-byte except leaf SP (1)
    tags.extend_from_slice(&[25, 1]);
    // Tag_ABI_enum_size (26): small (1)
    tags.extend_from_slice(&[26, 1]);
    // Tag_ABI_HardFP_use (27): SP only (1)
    tags.extend_from_slice(&[27, 1]);
    // Tag_ABI_VFP_args (28): VFP registers (1)
    tags.extend_from_slice(&[28, 1]);
    // Tag_CPU_unaligned_access (34): v6 (1)
    tags.extend_from_slice(&[34, 1]);

    // Tag_File (1) + u32 size (including tag byte and 4-byte size) + tags
    let file_sub_len = (1 + 4 + tags.len()) as u32;
    let vendor = b"aeabi\0";
    let sec_len = (4 + vendor.len() + file_sub_len as usize) as u32;

    let mut out = Vec::with_capacity(1 + sec_len as usize);
    out.push(b'A'); // format-version
    out.extend_from_slice(&sec_len.to_le_bytes());
    out.extend_from_slice(vendor);
    out.push(1); // Tag_File
    out.extend_from_slice(&file_sub_len.to_le_bytes());
    out.extend_from_slice(&tags);
    out
}

struct StrTab(Vec<u8>);

impl StrTab {
    fn new() -> Self {
        Self(vec![0])
    }

    fn add(&mut self, s: &str) -> u32 {
        let off = self.0.len() as u32;
        self.0.extend_from_slice(s.as_bytes());
        self.0.push(0);
        off
    }
}

struct Shdr {
    name: u32,
    sh_type: u32,
    flags: u32,
    addr: u32,
    offset: u32,
    size: u32,
    link: u32,
    info: u32,
    addralign: u32,
    entsize: u32,
}

impl Shdr {
    fn null() -> Self {
        Self {
            name: 0,
            sh_type: 0,
            flags: 0,
            addr: 0,
            offset: 0,
            size: 0,
            link: 0,
            info: 0,
            addralign: 0,
            entsize: 0,
        }
    }

    fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.name.to_le_bytes());
        out.extend_from_slice(&self.sh_type.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.addr.to_le_bytes());
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&self.size.to_le_bytes());
        out.extend_from_slice(&self.link.to_le_bytes());
        out.extend_from_slice(&self.info.to_le_bytes());
        out.extend_from_slice(&self.addralign.to_le_bytes());
        out.extend_from_slice(&self.entsize.to_le_bytes());
    }
}

fn push_sym(out: &mut Vec<u8>, name: u32, value: u32, size: u32, info: u8, shndx: u16) {
    out.extend_from_slice(&name.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    out.push(info);
    out.push(0); // st_other
    out.extend_from_slice(&shndx.to_le_bytes());
}

/// Emits a relocatable ARM EABI5 ELF32 object (`.o`) for linking with STM32 C firmware.
pub fn emit_relocatable_elf32(code: &[u8], symbols: &[ArmSymbol], relocs: &[ArmReloc]) -> Vec<u8> {
    let attrs = build_arm_attributes();

    let mut shstrtab = StrTab::new();
    let name_text = shstrtab.add(".text");
    let name_attrs = shstrtab.add(".ARM.attributes");
    let name_rel_text = if relocs.is_empty() {
        0
    } else {
        shstrtab.add(".rel.text")
    };
    let name_symtab = shstrtab.add(".symtab");
    let name_strtab = shstrtab.add(".strtab");
    let name_shstrtab = shstrtab.add(".shstrtab");

    let mut strtab = StrTab::new();
    let mut symtab = Vec::new();
    // 0: NULL
    push_sym(&mut symtab, 0, 0, 0, 0, 0);
    // 1: .text section symbol (STB_LOCAL=0, STT_SECTION=3)
    push_sym(&mut symtab, 0, 0, 0, 3, 1);
    // 2: $t mapping symbol (STB_LOCAL=0, STT_NOTYPE=0)
    let dollar_t = strtab.add("$t");
    push_sym(&mut symtab, dollar_t, 0, 0, 0, 1);
    const FIRST_GLOBAL: u32 = 3;
    for sym in symbols {
        let name_off = strtab.add(&sym.name);
        // STB_GLOBAL (1 << 4) | STT_FUNC (2) = 0x12
        push_sym(&mut symtab, name_off, sym.offset | 1, sym.size, 0x12, 1);
    }

    let mut rel_bytes = Vec::with_capacity(relocs.len() * 8);
    for r in relocs {
        rel_bytes.extend_from_slice(&r.offset.to_le_bytes());
        let r_info = (r.sym_idx << 8) | (r.r_type as u32);
        rel_bytes.extend_from_slice(&r_info.to_le_bytes());
    }

    let has_rel = !relocs.is_empty();
    let symtab_idx: u32 = if has_rel { 4 } else { 3 };
    let strtab_idx: u32 = symtab_idx + 1;
    let shstrtab_idx: u32 = strtab_idx + 1;
    let shnum: u16 = (shstrtab_idx + 1) as u16;

    // Reserve Elf32_Ehdr (52 bytes).
    let mut out = vec![0u8; 52];

    let text_off = out.len() as u32;
    out.extend_from_slice(code);

    let attrs_off = out.len() as u32;
    out.extend_from_slice(&attrs);

    let rel_off = if has_rel {
        let aligned = align_up(out.len(), 4);
        out.resize(aligned, 0);
        let off = out.len() as u32;
        out.extend_from_slice(&rel_bytes);
        off
    } else {
        0
    };

    let sym_aligned = align_up(out.len(), 4);
    out.resize(sym_aligned, 0);
    let symtab_off = out.len() as u32;
    out.extend_from_slice(&symtab);

    let strtab_off = out.len() as u32;
    out.extend_from_slice(&strtab.0);

    let shstrtab_off = out.len() as u32;
    out.extend_from_slice(&shstrtab.0);

    let sh_aligned = align_up(out.len(), 4);
    out.resize(sh_aligned, 0);
    let shoff = out.len() as u32;

    let mut shdrs = vec![
        Shdr::null(),
        Shdr {
            name: name_text,
            sh_type: SHT_PROGBITS,
            flags: SHF_ALLOC | SHF_EXECINSTR,
            addr: 0,
            offset: text_off,
            size: code.len() as u32,
            link: 0,
            info: 0,
            addralign: 4,
            entsize: 0,
        },
        Shdr {
            name: name_attrs,
            sh_type: SHT_ARM_ATTRIBUTES,
            flags: 0,
            addr: 0,
            offset: attrs_off,
            size: attrs.len() as u32,
            link: 0,
            info: 0,
            addralign: 1,
            entsize: 0,
        },
    ];
    if has_rel {
        shdrs.push(Shdr {
            name: name_rel_text,
            sh_type: SHT_REL,
            flags: 0,
            addr: 0,
            offset: rel_off,
            size: rel_bytes.len() as u32,
            link: symtab_idx,
            info: 1, // applies to .text
            addralign: 4,
            entsize: 8,
        });
    }
    shdrs.push(Shdr {
        name: name_symtab,
        sh_type: SHT_SYMTAB,
        flags: 0,
        addr: 0,
        offset: symtab_off,
        size: symtab.len() as u32,
        link: strtab_idx,
        info: FIRST_GLOBAL,
        addralign: 4,
        entsize: 16,
    });
    shdrs.push(Shdr {
        name: name_strtab,
        sh_type: SHT_STRTAB,
        flags: 0,
        addr: 0,
        offset: strtab_off,
        size: strtab.0.len() as u32,
        link: 0,
        info: 0,
        addralign: 1,
        entsize: 0,
    });
    shdrs.push(Shdr {
        name: name_shstrtab,
        sh_type: SHT_STRTAB,
        flags: 0,
        addr: 0,
        offset: shstrtab_off,
        size: shstrtab.0.len() as u32,
        link: 0,
        info: 0,
        addralign: 1,
        entsize: 0,
    });
    for sh in &shdrs {
        sh.write_to(&mut out);
    }

    // ---- Patch Elf32_Ehdr (52 bytes) ----
    let mut ehdr = Vec::with_capacity(52);
    ehdr.extend_from_slice(&[0x7F, b'E', b'L', b'F', 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    ehdr.extend_from_slice(&1u16.to_le_bytes()); // e_type = ET_REL
    ehdr.extend_from_slice(&EM_ARM.to_le_bytes()); // e_machine = EM_ARM
    ehdr.extend_from_slice(&1u32.to_le_bytes()); // e_version
    ehdr.extend_from_slice(&0u32.to_le_bytes()); // e_entry
    ehdr.extend_from_slice(&0u32.to_le_bytes()); // e_phoff
    ehdr.extend_from_slice(&shoff.to_le_bytes()); // e_shoff
    ehdr.extend_from_slice(&EF_ARM_EABI_VER5.to_le_bytes()); // e_flags
    ehdr.extend_from_slice(&52u16.to_le_bytes()); // e_ehsize
    ehdr.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize
    ehdr.extend_from_slice(&0u16.to_le_bytes()); // e_phnum
    ehdr.extend_from_slice(&40u16.to_le_bytes()); // e_shentsize
    ehdr.extend_from_slice(&shnum.to_le_bytes()); // e_shnum
    ehdr.extend_from_slice(&(shstrtab_idx as u16).to_le_bytes()); // e_shstrndx
    out[0..52].copy_from_slice(&ehdr);
    out
}
