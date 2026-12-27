//! Standalone Apple Silicon (arm64) Mach-O 64-bit executable writer with embedded SHA-256
//! `LC_CODE_SIGNATURE` (zero external linker, zero external `codesign`).

use sha2::{Digest, Sha256};

use crate::container::align_up;

fn push_fixed_str<const N: usize>(out: &mut Vec<u8>, s: &str) {
    let mut buf = [0u8; N];
    let bytes = s.as_bytes();
    let len = bytes.len().min(N);
    buf[..len].copy_from_slice(&bytes[..len]);
    out.extend_from_slice(&buf);
}

/// Emits a self-signed Darwin arm64 `MH_EXECUTE` binary ready to execute directly on Apple Silicon.
///
/// `entry_offset` is the byte offset of the entry point (`LC_MAIN`) inside `code`.
pub fn emit_arm64_executable(code: &[u8], entry_offset: usize, ident: &str) -> Vec<u8> {
    emit_arm64_executable_split(code, code.len(), entry_offset, ident)
}

/// Emits a self-signed Darwin arm64 `MH_EXECUTE` binary splitting `__TEXT,__text` (`code_len`
/// pure instruction bytes) from `__TEXT,__const` (trailing rodata bytes) so `otool -tV` and
/// debuggers disassemble only instructions.
pub fn emit_arm64_executable_split(
    image: &[u8],
    code_len: usize,
    entry_offset: usize,
    ident: &str,
) -> Vec<u8> {
    let image_size = image.len();
    let code_size = code_len.min(image_size);
    let rodata_size = image_size - code_size;
    let has_rodata = rodata_size > 0;
    let nsects: u32 = if has_rodata { 2 } else { 1 };
    let code_off: usize = 0x1000;
    // Apple Silicon requires 16 KiB (0x4000) segment alignment for __TEXT and __LINKEDIT.
    let text_seg_size = align_up(code_off + image_size, 0x4000);

    // Ad-hoc CodeDirectory (4 KiB code-signing pages = 2^12).
    let cs_page_size: usize = 4096;
    let cs_page_log2: u8 = 12;
    let n_code_slots = text_seg_size / cs_page_size;
    let mut ident_bytes = ident.as_bytes().to_vec();
    ident_bytes.push(0);
    let cd_header_len: usize = 88;
    let ident_off = cd_header_len;
    let hash_off = ident_off + ident_bytes.len();
    let cd_len = hash_off + n_code_slots * 32;
    let sb_len = 12 + 8 + cd_len;
    let sig_size = align_up(sb_len, 16);
    let linkedit_off = text_seg_size;
    let linkedit_vmsize = align_up(sig_size, 0x4000);

    let vm_base: u64 = 0x1_0000_0000;

    // ---- Build 10 Load Commands (552 bytes total) ----
    let mut cmds = Vec::with_capacity(552);

    // 1. LC_SEGMENT_64 __PAGEZERO (72 bytes)
    cmds.extend_from_slice(&0x19u32.to_le_bytes());
    cmds.extend_from_slice(&72u32.to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__PAGEZERO");
    cmds.extend_from_slice(&0u64.to_le_bytes());
    cmds.extend_from_slice(&vm_base.to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());

    // 2. LC_SEGMENT_64 __TEXT + __text (+ optional __const) section(s)
    let text_cmd_size: u32 = 72 + 80 * nsects;
    cmds.extend_from_slice(&0x19u32.to_le_bytes());
    cmds.extend_from_slice(&text_cmd_size.to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__TEXT");
    cmds.extend_from_slice(&vm_base.to_le_bytes());
    cmds.extend_from_slice(&(text_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());
    cmds.extend_from_slice(&(text_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&5u32.to_le_bytes()); // maxprot = R|X
    cmds.extend_from_slice(&5u32.to_le_bytes()); // initprot = R|X
    cmds.extend_from_slice(&nsects.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    // section_64 __text (pure instructions only)
    push_fixed_str::<16>(&mut cmds, "__text");
    push_fixed_str::<16>(&mut cmds, "__TEXT");
    cmds.extend_from_slice(&(vm_base + code_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(code_size as u64).to_le_bytes());
    cmds.extend_from_slice(&(code_off as u32).to_le_bytes());
    cmds.extend_from_slice(&2u32.to_le_bytes()); // align = 2^2 = 4
    cmds.extend_from_slice(&0u32.to_le_bytes()); // reloff
    cmds.extend_from_slice(&0u32.to_le_bytes()); // nreloc
    cmds.extend_from_slice(&0x8000_0400u32.to_le_bytes()); // PURE_INSTRUCTIONS | SOME_INSTRUCTIONS
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    if has_rodata {
        let ro_off = code_off + code_size;
        push_fixed_str::<16>(&mut cmds, "__const");
        push_fixed_str::<16>(&mut cmds, "__TEXT");
        cmds.extend_from_slice(&(vm_base + ro_off as u64).to_le_bytes());
        cmds.extend_from_slice(&(rodata_size as u64).to_le_bytes());
        cmds.extend_from_slice(&(ro_off as u32).to_le_bytes());
        cmds.extend_from_slice(&2u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes()); // S_REGULAR
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
    }

    // 3. LC_SEGMENT_64 __LINKEDIT (72 bytes)
    cmds.extend_from_slice(&0x19u32.to_le_bytes());
    cmds.extend_from_slice(&72u32.to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__LINKEDIT");
    cmds.extend_from_slice(&(vm_base + text_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&(linkedit_vmsize as u64).to_le_bytes());
    cmds.extend_from_slice(&(linkedit_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(sig_size as u64).to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes()); // R
    cmds.extend_from_slice(&1u32.to_le_bytes()); // R
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());

    // 4. LC_LOAD_DYLINKER (32 bytes)
    cmds.extend_from_slice(&0x0Eu32.to_le_bytes());
    cmds.extend_from_slice(&32u32.to_le_bytes());
    cmds.extend_from_slice(&12u32.to_le_bytes());
    push_fixed_str::<20>(&mut cmds, "/usr/lib/dyld");

    // 5. LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib (56 bytes)
    cmds.extend_from_slice(&0x0Cu32.to_le_bytes());
    cmds.extend_from_slice(&56u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&2u32.to_le_bytes());
    cmds.extend_from_slice(&0x054F_2803u32.to_le_bytes());
    cmds.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    push_fixed_str::<32>(&mut cmds, "/usr/lib/libSystem.B.dylib");

    // 6. LC_BUILD_VERSION (24 bytes: PLATFORM_MACOS, minos 14.0, sdk 15.0)
    cmds.extend_from_slice(&0x32u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes());
    cmds.extend_from_slice(&0x000E_0000u32.to_le_bytes());
    cmds.extend_from_slice(&0x000F_0000u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());

    // 7. LC_MAIN (24 bytes)
    cmds.extend_from_slice(&0x8000_0028u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&((code_off + entry_offset) as u64).to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());

    // 8. LC_SYMTAB (24 bytes)
    cmds.extend_from_slice(&0x02u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&(linkedit_off as u32).to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&(linkedit_off as u32).to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());

    // 9. LC_DYSYMTAB (80 bytes)
    cmds.extend_from_slice(&0x0Bu32.to_le_bytes());
    cmds.extend_from_slice(&80u32.to_le_bytes());
    cmds.resize(cmds.len() + 72, 0);

    // 10. LC_CODE_SIGNATURE (16 bytes)
    cmds.extend_from_slice(&0x1Du32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&(linkedit_off as u32).to_le_bytes());
    cmds.extend_from_slice(&(sig_size as u32).to_le_bytes());

    // ---- Mach-O 64 Header (32 bytes) + Load Commands + Code ----
    let mut text_segment = Vec::with_capacity(text_seg_size + sig_size);
    text_segment.extend_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
    text_segment.extend_from_slice(&0x0100_000Cu32.to_le_bytes()); // CPU_TYPE_ARM64
    text_segment.extend_from_slice(&0u32.to_le_bytes()); // CPU_SUBTYPE_ARM64_ALL
    text_segment.extend_from_slice(&2u32.to_le_bytes()); // MH_EXECUTE
    text_segment.extend_from_slice(&10u32.to_le_bytes()); // ncmds
    text_segment.extend_from_slice(&(cmds.len() as u32).to_le_bytes());
    text_segment.extend_from_slice(&0x0020_0085u32.to_le_bytes()); // NOUNDEFS | DYLDLINK | TWOLEVEL | PIE
    text_segment.extend_from_slice(&0u32.to_le_bytes()); // reserved
    text_segment.extend_from_slice(&cmds);

    debug_assert!(text_segment.len() <= code_off);
    text_segment.resize(code_off, 0);
    text_segment.extend_from_slice(image);
    text_segment.resize(text_seg_size, 0);

    // ---- SHA-256 Ad-Hoc CodeDirectory (big-endian) ----
    let mut sig = Vec::with_capacity(sig_size);
    // SuperBlob (12 + 8 = 20 bytes)
    sig.extend_from_slice(&0xFADE_0CC0u32.to_be_bytes());
    sig.extend_from_slice(&(sb_len as u32).to_be_bytes());
    sig.extend_from_slice(&1u32.to_be_bytes()); // count = 1
    sig.extend_from_slice(&0u32.to_be_bytes()); // CSSLOT_CODEDIRECTORY
    sig.extend_from_slice(&20u32.to_be_bytes()); // offset
    // CodeDirectory v0x20400 (88-byte header + ident + hashes)
    sig.extend_from_slice(&0xFADE_0C02u32.to_be_bytes());
    sig.extend_from_slice(&(cd_len as u32).to_be_bytes());
    sig.extend_from_slice(&0x0002_0400u32.to_be_bytes());
    sig.extend_from_slice(&0x0002_0002u32.to_be_bytes()); // CS_ADHOC | CS_LINKER_SIGNED
    sig.extend_from_slice(&(hash_off as u32).to_be_bytes());
    sig.extend_from_slice(&(ident_off as u32).to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes()); // nSpecialSlots
    sig.extend_from_slice(&(n_code_slots as u32).to_be_bytes());
    sig.extend_from_slice(&(text_seg_size as u32).to_be_bytes());
    sig.extend_from_slice(&[32, 2, 0, cs_page_log2]); // hashSize=32, SHA256=2, platform=0, pageSize=log2(4096)
    sig.extend_from_slice(&0u32.to_be_bytes()); // spare2
    sig.extend_from_slice(&0u32.to_be_bytes()); // scatterOffset
    sig.extend_from_slice(&0u32.to_be_bytes()); // teamOffset
    sig.extend_from_slice(&0u32.to_be_bytes()); // spare3
    sig.extend_from_slice(&0u64.to_be_bytes()); // codeLimit64
    sig.extend_from_slice(&0u64.to_be_bytes()); // execSegBase
    sig.extend_from_slice(&(text_seg_size as u64).to_be_bytes()); // execSegLimit
    sig.extend_from_slice(&1u64.to_be_bytes()); // CS_EXECSEG_MAIN_BINARY
    sig.extend_from_slice(&ident_bytes);

    for slot in 0..n_code_slots {
        let page = &text_segment[slot * cs_page_size..(slot + 1) * cs_page_size];
        let digest = Sha256::digest(page);
        sig.extend_from_slice(&digest);
    }
    sig.resize(sig_size, 0);

    text_segment.extend_from_slice(&sig);
    text_segment
}
