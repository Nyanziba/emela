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

/// One dynamically linked Mach-O dylib or framework and the C symbol names imported from it
/// (without leading `_`; the writer prepends `_` in `LC_DYLD_CHAINED_FIXUPS` and `LC_SYMTAB`).
#[derive(Debug, Clone, Copy)]
pub struct MachoDylib<'a> {
    pub path: &'a str,
    pub symbols: &'a [&'a str],
}

/// Options and fault-injection hooks for [`emit_arm64_dynamic_executable`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DynamicMachoOptions<'a> {
    /// Optional `LC_RPATH` entries emitted after `LC_LOAD_DYLIB`.
    pub rpaths: &'a [&'a str],
    /// Fault injection: truncate `CodeDirectory.codeLimit` to `__TEXT` only, omitting
    /// `__DATA_CONST` and pre-signature `__LINKEDIT` pages (reproduces kernel `SIGKILL`).
    pub corrupt_codesign_omit_data_const: bool,
    /// Fault injection: override `lib_ordinal` for one flat import index `(import_idx, ordinal)`.
    pub override_lib_ordinal: Option<(usize, u8)>,
}

/// Emits a self-signed Darwin arm64 `MH_EXECUTE` binary with two-level namespace
/// `LC_DYLD_CHAINED_FIXUPS`, `__TEXT,__stubs`, `__DATA_CONST,__got`, optional `LC_RPATH`,
/// and embedded SHA-256 `LC_CODE_SIGNATURE` (zero external `ld`, `as`, `cc`, or `codesign`).
///
/// `image` is laid out as:
/// - `[0 .. text_len]`: `__TEXT,__text`
/// - `[text_len .. text_len + stubs_len]`: `__TEXT,__stubs` (`total_imports * 12` placeholder bytes,
///   patched in place with `adrp x16; ldr x16, [x16, #off]; br x16`)
/// - `[text_len + stubs_len .. image.len()]`: optional `__TEXT,__const`
pub fn emit_arm64_dynamic_executable(
    image: &[u8],
    text_len: usize,
    stubs_len: usize,
    entry_offset: usize,
    ident: &str,
    dylibs: &[MachoDylib<'_>],
    opts: DynamicMachoOptions<'_>,
) -> Vec<u8> {
    let mut flat_imports: Vec<(u8, &str)> = Vec::new();
    for (idx, dylib) in dylibs.iter().enumerate() {
        let ordinal = (idx + 1) as u8;
        for &sym in dylib.symbols {
            flat_imports.push((ordinal, sym));
        }
    }
    let total_imports = flat_imports.len();
    assert_eq!(
        stubs_len,
        total_imports * 12,
        "stubs_len ({stubs_len}) must equal total_imports * 12 ({})",
        total_imports * 12
    );
    assert!(text_len + stubs_len <= image.len());

    let text_size = text_len;
    let rodata_size = image.len() - (text_len + stubs_len);
    let has_rodata = rodata_size > 0;
    let n_text_sects: u32 = if has_rodata { 3 } else { 2 };

    // Calculate load commands size first so `code_off` stays 4 KiB-aligned for `ADRP`.
    let text_cmd_size: usize = 72 + 80 * (n_text_sects as usize);
    let dylib_cmds_size: usize = dylibs
        .iter()
        .map(|d| align_up(24 + d.path.len() + 1, 8))
        .sum();
    let rpath_cmds_size: usize = opts
        .rpaths
        .iter()
        .map(|p| align_up(12 + p.len() + 1, 8))
        .sum();
    let fixed_cmds_size: usize = 72 // __PAGEZERO
        + text_cmd_size // __TEXT
        + (72 + 80) // __DATA_CONST + __got
        + 72 // __LINKEDIT
        + 16 // LC_DYLD_CHAINED_FIXUPS
        + 16 // LC_DYLD_EXPORTS_TRIE
        + 24 // LC_SYMTAB
        + 80 // LC_DYSYMTAB
        + 32 // LC_LOAD_DYLINKER
        + 24 // LC_BUILD_VERSION
        + 24 // LC_MAIN
        + dylib_cmds_size
        + rpath_cmds_size
        + 16; // LC_CODE_SIGNATURE
    let ncmds: u32 = 12 + dylibs.len() as u32 + opts.rpaths.len() as u32;
    let code_off = align_up(32 + fixed_cmds_size, 0x1000);

    let vm_base: u64 = 0x1_0000_0000;
    let text_seg_size = align_up(code_off + image.len(), 0x4000);
    let got_size = total_imports * 8;
    let data_const_off = text_seg_size;
    let data_const_seg_size = align_up(got_size.max(1), 0x4000);
    let linkedit_off = data_const_off + data_const_seg_size;

    // ---- Build __TEXT image copy with patched stubs ----
    let mut patched_image = image.to_vec();
    for i in 0..total_imports {
        let stub_off_in_img = text_len + i * 12;
        let stub_vaddr = vm_base + (code_off + stub_off_in_img) as u64;
        let slot_vaddr = vm_base + (data_const_off + i * 8) as u64;
        let delta_pages = ((slot_vaddr >> 12) as i64) - ((stub_vaddr >> 12) as i64);
        assert!(
            (-(1 << 20)..(1 << 20)).contains(&delta_pages),
            "stub ADRP target out of range: {delta_pages} pages"
        );
        let u = delta_pages as u32;
        let immlo = u & 0x3;
        let immhi = (u >> 2) & 0x7_FFFF;
        let adrp = 0x9000_0010u32 | (immlo << 29) | (immhi << 5);
        let page_off = (slot_vaddr & 0xFFF) as u32;
        let ldr = 0xF940_0210u32 | ((page_off >> 3) << 10);
        let br = 0xD61F_0200u32;
        patched_image[stub_off_in_img..stub_off_in_img + 4].copy_from_slice(&adrp.to_le_bytes());
        patched_image[stub_off_in_img + 4..stub_off_in_img + 8].copy_from_slice(&ldr.to_le_bytes());
        patched_image[stub_off_in_img + 8..stub_off_in_img + 12].copy_from_slice(&br.to_le_bytes());
    }

    // ---- Build __DATA_CONST (__got) with DYLD_CHAINED_PTR_64_OFFSET bind chain ----
    let mut data_const = vec![0u8; data_const_seg_size];
    for i in 0..total_imports {
        let is_last_in_page = (i + 1 == total_imports) || (i + 1).is_multiple_of(2048);
        let next: u64 = if is_last_in_page { 0 } else { 2 }; // 4-byte stride => 8-byte step
        let val: u64 = (1u64 << 63) | (next << 51) | (i as u64);
        data_const[i * 8..(i + 1) * 8].copy_from_slice(&val.to_le_bytes());
    }

    // ---- Build __LINKEDIT payload ----
    let mut linkedit = Vec::new();

    // 1. LC_DYLD_CHAINED_FIXUPS
    let fixups_off = linkedit_off;
    let mut fixups = Vec::new();
    let starts_offset: u32 = 32; // 28B header + 4B pad
    fixups.resize(starts_offset as usize, 0);
    // dyld_chained_starts_in_image (4 segments: PAGEZERO, TEXT, DATA_CONST, LINKEDIT)
    let seg_info_offset_dc: u32 = 24; // 20B struct + 4B pad
    fixups.extend_from_slice(&4u32.to_le_bytes()); // seg_count
    fixups.extend_from_slice(&0u32.to_le_bytes()); // PAGEZERO
    fixups.extend_from_slice(&0u32.to_le_bytes()); // TEXT
    if total_imports > 0 {
        fixups.extend_from_slice(&seg_info_offset_dc.to_le_bytes()); // DATA_CONST
    } else {
        fixups.extend_from_slice(&0u32.to_le_bytes());
    }
    fixups.extend_from_slice(&0u32.to_le_bytes()); // LINKEDIT
    fixups.resize(starts_offset as usize + seg_info_offset_dc as usize, 0);

    if total_imports > 0 {
        let page_count = total_imports.div_ceil(2048);
        let seg_struct_size = align_up(22 + 2 * page_count, 4);
        fixups.extend_from_slice(&(seg_struct_size as u32).to_le_bytes());
        fixups.extend_from_slice(&0x4000u16.to_le_bytes()); // page_size
        fixups.extend_from_slice(&6u16.to_le_bytes()); // DYLD_CHAINED_PTR_64_OFFSET
        fixups.extend_from_slice(&(data_const_off as u64).to_le_bytes()); // segment_offset
        fixups.extend_from_slice(&0u32.to_le_bytes()); // max_valid_pointer
        fixups.extend_from_slice(&(page_count as u16).to_le_bytes());
        for _ in 0..page_count {
            fixups.extend_from_slice(&0u16.to_le_bytes()); // first bind entry at offset 0 of page
        }
        let target_len = starts_offset as usize + seg_info_offset_dc as usize + seg_struct_size;
        fixups.resize(target_len, 0);
    }
    let imports_offset = align_up(fixups.len(), 8) as u32;
    fixups.resize(imports_offset as usize, 0);

    let mut symbols_pool = vec![0u8]; // offset 0 reserved as empty string
    let mut strtab_offsets = Vec::with_capacity(total_imports);
    for (i, &(orig_ord, sym_name)) in flat_imports.iter().enumerate() {
        let ord = match opts.override_lib_ordinal {
            Some((target_idx, bad_ord)) if target_idx == i => bad_ord,
            _ => orig_ord,
        };
        let name_off = symbols_pool.len() as u32;
        strtab_offsets.push((name_off, ord));
        symbols_pool.push(b'_');
        symbols_pool.extend_from_slice(sym_name.as_bytes());
        symbols_pool.push(0);
        let entry: u32 = (ord as u32 & 0xFF) | (name_off << 9);
        fixups.extend_from_slice(&entry.to_le_bytes());
    }
    let symbols_offset = fixups.len() as u32;
    fixups.extend_from_slice(&symbols_pool);
    let fixups_aligned = align_up(fixups.len(), 8);
    fixups.resize(fixups_aligned, 0);

    // Patch dyld_chained_fixups_header (28 bytes)
    fixups[0..4].copy_from_slice(&0u32.to_le_bytes()); // fixups_version
    fixups[4..8].copy_from_slice(&starts_offset.to_le_bytes());
    fixups[8..12].copy_from_slice(&imports_offset.to_le_bytes());
    fixups[12..16].copy_from_slice(&symbols_offset.to_le_bytes());
    fixups[16..20].copy_from_slice(&(total_imports as u32).to_le_bytes());
    fixups[20..24].copy_from_slice(&1u32.to_le_bytes()); // DYLD_CHAINED_IMPORT
    fixups[24..28].copy_from_slice(&0u32.to_le_bytes()); // symbols_format = uncompressed
    let fixups_size = fixups.len();
    linkedit.extend_from_slice(&fixups);

    // 2. LC_DYLD_EXPORTS_TRIE (empty root node, 8-byte aligned)
    let exports_off = linkedit_off + linkedit.len();
    let exports_size = 8usize;
    linkedit.extend_from_slice(&[0u8; 8]);

    // 3. LC_SYMTAB + LC_DYSYMTAB
    let symoff = linkedit_off + linkedit.len();
    for &(name_off, ord) in &strtab_offsets {
        linkedit.extend_from_slice(&name_off.to_le_bytes()); // n_strx
        linkedit.push(0x01); // N_EXT | N_UNDF
        linkedit.push(0); // n_sect
        linkedit.extend_from_slice(&((ord as u16) << 8).to_le_bytes()); // n_desc (library ordinal)
        linkedit.extend_from_slice(&0u64.to_le_bytes()); // n_value
    }
    let indirectsymoff = linkedit_off + linkedit.len();
    for i in 0..total_imports {
        linkedit.extend_from_slice(&(i as u32).to_le_bytes()); // __stubs
    }
    for i in 0..total_imports {
        linkedit.extend_from_slice(&(i as u32).to_le_bytes()); // __got
    }
    let stroff = linkedit_off + linkedit.len();
    linkedit.extend_from_slice(&symbols_pool);
    let strsize = align_up(symbols_pool.len(), 8);
    linkedit.resize(stroff - linkedit_off + strsize, 0);

    // Pad pre-signature __LINKEDIT to 16-byte alignment
    let sig_rel = align_up(linkedit.len(), 16);
    linkedit.resize(sig_rel, 0);
    let sig_fileoff = linkedit_off + sig_rel;

    // Pre-compute CodeDirectory size
    let code_limit = if opts.corrupt_codesign_omit_data_const {
        text_seg_size
    } else {
        sig_fileoff
    };
    let cs_page_size: usize = 4096;
    let cs_page_log2: u8 = 12;
    let n_code_slots = code_limit.div_ceil(cs_page_size);
    let mut ident_bytes = ident.as_bytes().to_vec();
    ident_bytes.push(0);
    let cd_header_len: usize = 88;
    let ident_off = cd_header_len;
    let hash_off = ident_off + ident_bytes.len();
    let cd_len = hash_off + n_code_slots * 32;
    let sb_len = 12 + 8 + cd_len;
    let sig_size = align_up(sb_len, 16);
    let linkedit_filesize = sig_rel + sig_size;
    let linkedit_vmsize = align_up(linkedit_filesize, 0x4000);

    // ---- Build Load Commands ----
    let mut cmds = Vec::with_capacity(fixed_cmds_size);

    // 1. LC_SEGMENT_64 __PAGEZERO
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

    // 2. LC_SEGMENT_64 __TEXT (__text, __stubs, optional __const)
    cmds.extend_from_slice(&0x19u32.to_le_bytes());
    cmds.extend_from_slice(&(text_cmd_size as u32).to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__TEXT");
    cmds.extend_from_slice(&vm_base.to_le_bytes());
    cmds.extend_from_slice(&(text_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());
    cmds.extend_from_slice(&(text_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&5u32.to_le_bytes()); // R|X
    cmds.extend_from_slice(&5u32.to_le_bytes()); // R|X
    cmds.extend_from_slice(&n_text_sects.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    // __text
    push_fixed_str::<16>(&mut cmds, "__text");
    push_fixed_str::<16>(&mut cmds, "__TEXT");
    cmds.extend_from_slice(&(vm_base + code_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(text_size as u64).to_le_bytes());
    cmds.extend_from_slice(&(code_off as u32).to_le_bytes());
    cmds.extend_from_slice(&2u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0x8000_0400u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    // __stubs
    let stubs_off = code_off + text_len;
    push_fixed_str::<16>(&mut cmds, "__stubs");
    push_fixed_str::<16>(&mut cmds, "__TEXT");
    cmds.extend_from_slice(&(vm_base + stubs_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(stubs_len as u64).to_le_bytes());
    cmds.extend_from_slice(&(stubs_off as u32).to_le_bytes());
    cmds.extend_from_slice(&2u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0x8000_0408u32.to_le_bytes()); // S_SYMBOL_STUBS | PURE/SOME_INSTRUCTIONS
    cmds.extend_from_slice(&0u32.to_le_bytes()); // reserved1: indirect symtab index
    cmds.extend_from_slice(&12u32.to_le_bytes()); // reserved2: stub byte size
    cmds.extend_from_slice(&0u32.to_le_bytes());
    if has_rodata {
        let ro_off = code_off + text_len + stubs_len;
        push_fixed_str::<16>(&mut cmds, "__const");
        push_fixed_str::<16>(&mut cmds, "__TEXT");
        cmds.extend_from_slice(&(vm_base + ro_off as u64).to_le_bytes());
        cmds.extend_from_slice(&(rodata_size as u64).to_le_bytes());
        cmds.extend_from_slice(&(ro_off as u32).to_le_bytes());
        cmds.extend_from_slice(&2u32.to_le_bytes()); // align 2^2 = 4 (stubs_len may not be 16B-aligned)
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes()); // S_REGULAR
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
    }

    // 3. LC_SEGMENT_64 __DATA_CONST (__got)
    cmds.extend_from_slice(&0x19u32.to_le_bytes());
    cmds.extend_from_slice(&152u32.to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__DATA_CONST");
    cmds.extend_from_slice(&(vm_base + data_const_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(data_const_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&(data_const_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(data_const_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&3u32.to_le_bytes()); // R|W
    cmds.extend_from_slice(&3u32.to_le_bytes()); // R|W
    cmds.extend_from_slice(&1u32.to_le_bytes());
    cmds.extend_from_slice(&0x10u32.to_le_bytes()); // SG_READ_ONLY
    push_fixed_str::<16>(&mut cmds, "__got");
    push_fixed_str::<16>(&mut cmds, "__DATA_CONST");
    cmds.extend_from_slice(&(vm_base + data_const_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(got_size as u64).to_le_bytes());
    cmds.extend_from_slice(&(data_const_off as u32).to_le_bytes());
    cmds.extend_from_slice(&3u32.to_le_bytes()); // align 2^3 = 8
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0x06u32.to_le_bytes()); // S_NON_LAZY_SYMBOL_POINTERS
    cmds.extend_from_slice(&(total_imports as u32).to_le_bytes()); // reserved1
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());

    // 4. LC_SEGMENT_64 __LINKEDIT
    cmds.extend_from_slice(&0x19u32.to_le_bytes());
    cmds.extend_from_slice(&72u32.to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__LINKEDIT");
    cmds.extend_from_slice(&(vm_base + linkedit_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(linkedit_vmsize as u64).to_le_bytes());
    cmds.extend_from_slice(&(linkedit_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(linkedit_filesize as u64).to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());

    // 5. LC_DYLD_CHAINED_FIXUPS
    cmds.extend_from_slice(&0x8000_0034u32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&(fixups_off as u32).to_le_bytes());
    cmds.extend_from_slice(&(fixups_size as u32).to_le_bytes());

    // 6. LC_DYLD_EXPORTS_TRIE
    cmds.extend_from_slice(&0x8000_0033u32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&(exports_off as u32).to_le_bytes());
    cmds.extend_from_slice(&(exports_size as u32).to_le_bytes());

    // 7. LC_SYMTAB
    cmds.extend_from_slice(&0x02u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&(symoff as u32).to_le_bytes());
    cmds.extend_from_slice(&(total_imports as u32).to_le_bytes());
    cmds.extend_from_slice(&(stroff as u32).to_le_bytes());
    cmds.extend_from_slice(&(strsize as u32).to_le_bytes());

    // 8. LC_DYSYMTAB
    cmds.extend_from_slice(&0x0Bu32.to_le_bytes());
    cmds.extend_from_slice(&80u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes()); // ilocalsym
    cmds.extend_from_slice(&0u32.to_le_bytes()); // nlocalsym
    cmds.extend_from_slice(&0u32.to_le_bytes()); // iextdefsym
    cmds.extend_from_slice(&0u32.to_le_bytes()); // nextdefsym
    cmds.extend_from_slice(&0u32.to_le_bytes()); // iundefsym
    cmds.extend_from_slice(&(total_imports as u32).to_le_bytes()); // nundefsym
    cmds.extend_from_slice(&0u32.to_le_bytes()); // tocoff
    cmds.extend_from_slice(&0u32.to_le_bytes()); // ntoc
    cmds.extend_from_slice(&0u32.to_le_bytes()); // modtaboff
    cmds.extend_from_slice(&0u32.to_le_bytes()); // nmodtab
    cmds.extend_from_slice(&0u32.to_le_bytes()); // extrefsymoff
    cmds.extend_from_slice(&0u32.to_le_bytes()); // nextrefsyms
    cmds.extend_from_slice(&(indirectsymoff as u32).to_le_bytes());
    cmds.extend_from_slice(&((total_imports * 2) as u32).to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes()); // extreloff
    cmds.extend_from_slice(&0u32.to_le_bytes()); // nextrel
    cmds.extend_from_slice(&0u32.to_le_bytes()); // locreloff
    cmds.extend_from_slice(&0u32.to_le_bytes()); // nlocrel

    // 9. LC_LOAD_DYLINKER
    cmds.extend_from_slice(&0x0Eu32.to_le_bytes());
    cmds.extend_from_slice(&32u32.to_le_bytes());
    cmds.extend_from_slice(&12u32.to_le_bytes());
    push_fixed_str::<20>(&mut cmds, "/usr/lib/dyld");

    // 10. LC_BUILD_VERSION (PLATFORM_MACOS, minos 14.0, sdk 15.0)
    cmds.extend_from_slice(&0x32u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes());
    cmds.extend_from_slice(&0x000E_0000u32.to_le_bytes());
    cmds.extend_from_slice(&0x000F_0000u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());

    // 11. LC_MAIN
    cmds.extend_from_slice(&0x8000_0028u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&((code_off + entry_offset) as u64).to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());

    // 12. LC_LOAD_DYLIB entries
    for dylib in dylibs {
        let cmdsize = align_up(24 + dylib.path.len() + 1, 8);
        cmds.extend_from_slice(&0x0Cu32.to_le_bytes());
        cmds.extend_from_slice(&(cmdsize as u32).to_le_bytes());
        cmds.extend_from_slice(&24u32.to_le_bytes());
        cmds.extend_from_slice(&2u32.to_le_bytes()); // timestamp
        cmds.extend_from_slice(&0x0001_0000u32.to_le_bytes()); // current_version
        cmds.extend_from_slice(&0x0001_0000u32.to_le_bytes()); // compatibility_version
        let start = cmds.len();
        cmds.extend_from_slice(dylib.path.as_bytes());
        cmds.push(0);
        cmds.resize(start + (cmdsize - 24), 0);
    }

    // 13. Optional LC_RPATH entries
    for rpath in opts.rpaths {
        let cmdsize = align_up(12 + rpath.len() + 1, 8);
        cmds.extend_from_slice(&0x8000_001Cu32.to_le_bytes());
        cmds.extend_from_slice(&(cmdsize as u32).to_le_bytes());
        cmds.extend_from_slice(&12u32.to_le_bytes());
        let start = cmds.len();
        cmds.extend_from_slice(rpath.as_bytes());
        cmds.push(0);
        cmds.resize(start + (cmdsize - 12), 0);
    }

    // 14. LC_CODE_SIGNATURE
    cmds.extend_from_slice(&0x1Du32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&(sig_fileoff as u32).to_le_bytes());
    cmds.extend_from_slice(&(sig_size as u32).to_le_bytes());

    debug_assert_eq!(cmds.len(), fixed_cmds_size);

    // ---- Assemble full binary ----
    let mut out = Vec::with_capacity(sig_fileoff + sig_size);
    out.extend_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
    out.extend_from_slice(&0x0100_000Cu32.to_le_bytes()); // CPU_TYPE_ARM64
    out.extend_from_slice(&0u32.to_le_bytes()); // CPU_SUBTYPE_ARM64_ALL
    out.extend_from_slice(&2u32.to_le_bytes()); // MH_EXECUTE
    out.extend_from_slice(&ncmds.to_le_bytes());
    out.extend_from_slice(&(cmds.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x0020_0085u32.to_le_bytes()); // NOUNDEFS | DYLDLINK | TWOLEVEL | PIE
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&cmds);

    debug_assert!(out.len() <= code_off);
    out.resize(code_off, 0);
    out.extend_from_slice(&patched_image);
    out.resize(text_seg_size, 0);
    out.extend_from_slice(&data_const);
    out.extend_from_slice(&linkedit);
    debug_assert_eq!(out.len(), sig_fileoff);

    // ---- Embedded SHA-256 Ad-Hoc CodeDirectory covering 0..code_limit ----
    let mut sig = Vec::with_capacity(sig_size);
    sig.extend_from_slice(&0xFADE_0CC0u32.to_be_bytes());
    sig.extend_from_slice(&(sb_len as u32).to_be_bytes());
    sig.extend_from_slice(&1u32.to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&20u32.to_be_bytes());

    sig.extend_from_slice(&0xFADE_0C02u32.to_be_bytes());
    sig.extend_from_slice(&(cd_len as u32).to_be_bytes());
    sig.extend_from_slice(&0x0002_0400u32.to_be_bytes());
    sig.extend_from_slice(&0x0002_0002u32.to_be_bytes()); // CS_ADHOC | CS_LINKER_SIGNED
    sig.extend_from_slice(&(hash_off as u32).to_be_bytes());
    sig.extend_from_slice(&(ident_off as u32).to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&(n_code_slots as u32).to_be_bytes());
    sig.extend_from_slice(&(code_limit as u32).to_be_bytes());
    sig.extend_from_slice(&[32, 2, 0, cs_page_log2]);
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&0u64.to_be_bytes());
    sig.extend_from_slice(&0u64.to_be_bytes());
    sig.extend_from_slice(&(text_seg_size as u64).to_be_bytes());
    sig.extend_from_slice(&1u64.to_be_bytes()); // CS_EXECSEG_MAIN_BINARY
    sig.extend_from_slice(&ident_bytes);

    for slot in 0..n_code_slots {
        let start = slot * cs_page_size;
        let end = (start + cs_page_size).min(code_limit);
        let digest = Sha256::digest(&out[start..end]);
        sig.extend_from_slice(&digest);
    }
    sig.resize(sig_size, 0);

    out.extend_from_slice(&sig);
    out
}

/// Emits a self-signed Darwin x86_64 `MH_EXECUTE` binary with two-level namespace
/// `LC_DYLD_CHAINED_FIXUPS`, 6-byte RIP-relative `__TEXT,__stubs`, 4 KiB-aligned
/// `__DATA_CONST,__got`, optional `LC_RPATH`, and embedded SHA-256 `LC_CODE_SIGNATURE`
/// (zero external `ld`, `as`, `cc`, or `codesign`).
pub fn emit_x86_64_dynamic_executable(
    image: &[u8],
    text_len: usize,
    stubs_len: usize,
    entry_offset: usize,
    ident: &str,
    dylibs: &[MachoDylib<'_>],
    opts: DynamicMachoOptions<'_>,
) -> Vec<u8> {
    let mut flat_imports: Vec<(u8, &str)> = Vec::new();
    for (idx, dylib) in dylibs.iter().enumerate() {
        let ordinal = (idx + 1) as u8;
        for &sym in dylib.symbols {
            flat_imports.push((ordinal, sym));
        }
    }
    let total_imports = flat_imports.len();
    assert_eq!(
        stubs_len,
        total_imports * 6,
        "x86_64 stubs_len ({stubs_len}) must equal total_imports * 6 ({})",
        total_imports * 6
    );
    assert!(text_len + stubs_len <= image.len());

    let text_size = text_len;
    let rodata_size = image.len() - (text_len + stubs_len);
    let has_rodata = rodata_size > 0;
    let n_text_sects: u32 = if has_rodata { 3 } else { 2 };

    let text_cmd_size: usize = 72 + 80 * (n_text_sects as usize);
    let dylib_cmds_size: usize = dylibs
        .iter()
        .map(|d| align_up(24 + d.path.len() + 1, 8))
        .sum();
    let rpath_cmds_size: usize = opts
        .rpaths
        .iter()
        .map(|p| align_up(12 + p.len() + 1, 8))
        .sum();
    let fixed_cmds_size: usize = 72 // __PAGEZERO
        + text_cmd_size // __TEXT
        + (72 + 80) // __DATA_CONST + __got
        + 72 // __LINKEDIT
        + 16 // LC_DYLD_CHAINED_FIXUPS
        + 16 // LC_DYLD_EXPORTS_TRIE
        + 24 // LC_SYMTAB
        + 80 // LC_DYSYMTAB
        + 32 // LC_LOAD_DYLINKER
        + 24 // LC_BUILD_VERSION
        + 24 // LC_MAIN
        + dylib_cmds_size
        + rpath_cmds_size
        + 16; // LC_CODE_SIGNATURE
    let ncmds: u32 = 12 + dylibs.len() as u32 + opts.rpaths.len() as u32;
    let code_off = align_up(32 + fixed_cmds_size, 0x1000);

    let vm_base: u64 = 0x1_0000_0000;
    let seg_align: usize = 0x1000; // 4 KiB pages on x86_64
    let text_seg_size = align_up(code_off + image.len(), seg_align);
    let got_size = total_imports * 8;
    let data_const_off = text_seg_size;
    let data_const_seg_size = align_up(got_size.max(1), seg_align);
    let linkedit_off = data_const_off + data_const_seg_size;

    // ---- Patch 6-byte RIP-relative stubs: `jmp qword ptr [rip + disp32]` ----
    let mut patched_image = image.to_vec();
    for i in 0..total_imports {
        let stub_off_in_img = text_len + i * 6;
        let stub_vaddr = vm_base + (code_off + stub_off_in_img) as u64;
        let slot_vaddr = vm_base + (data_const_off + i * 8) as u64;
        let disp = (slot_vaddr as i64 - (stub_vaddr + 6) as i64) as i32;
        patched_image[stub_off_in_img] = 0xFF;
        patched_image[stub_off_in_img + 1] = 0x25;
        patched_image[stub_off_in_img + 2..stub_off_in_img + 6]
            .copy_from_slice(&disp.to_le_bytes());
    }

    // ---- __DATA_CONST (__got) with DYLD_CHAINED_PTR_64_OFFSET bind chain (512 slots / 4 KiB page) ----
    let mut data_const = vec![0u8; data_const_seg_size];
    for i in 0..total_imports {
        let is_last_in_page = (i + 1 == total_imports) || (i + 1).is_multiple_of(512);
        let next: u64 = if is_last_in_page { 0 } else { 2 }; // 4-byte stride => 8-byte step
        let val: u64 = (1u64 << 63) | (next << 51) | (i as u64);
        data_const[i * 8..(i + 1) * 8].copy_from_slice(&val.to_le_bytes());
    }

    // ---- Build __LINKEDIT payload ----
    let mut linkedit = Vec::new();
    let fixups_off = linkedit_off;
    let mut fixups = Vec::new();
    let starts_offset: u32 = 32;
    fixups.resize(starts_offset as usize, 0);
    let seg_info_offset_dc: u32 = 24;
    fixups.extend_from_slice(&4u32.to_le_bytes());
    fixups.extend_from_slice(&0u32.to_le_bytes());
    fixups.extend_from_slice(&0u32.to_le_bytes());
    fixups.extend_from_slice(
        &(if total_imports > 0 {
            seg_info_offset_dc
        } else {
            0
        })
        .to_le_bytes(),
    );
    fixups.extend_from_slice(&0u32.to_le_bytes());
    fixups.resize(starts_offset as usize + seg_info_offset_dc as usize, 0);

    if total_imports > 0 {
        let page_count = total_imports.div_ceil(512);
        let seg_struct_size = align_up(22 + 2 * page_count, 4);
        fixups.extend_from_slice(&(seg_struct_size as u32).to_le_bytes());
        fixups.extend_from_slice(&(seg_align as u16).to_le_bytes()); // 0x1000
        fixups.extend_from_slice(&6u16.to_le_bytes()); // DYLD_CHAINED_PTR_64_OFFSET
        fixups.extend_from_slice(&(data_const_off as u64).to_le_bytes());
        fixups.extend_from_slice(&0u32.to_le_bytes());
        fixups.extend_from_slice(&(page_count as u16).to_le_bytes());
        for _ in 0..page_count {
            fixups.extend_from_slice(&0u16.to_le_bytes());
        }
        fixups.resize(
            starts_offset as usize + seg_info_offset_dc as usize + seg_struct_size,
            0,
        );
    }
    let imports_offset = align_up(fixups.len(), 8) as u32;
    fixups.resize(imports_offset as usize, 0);

    let mut symbols_pool = vec![0u8];
    let mut strtab_offsets = Vec::with_capacity(total_imports);
    for (i, &(orig_ord, sym_name)) in flat_imports.iter().enumerate() {
        let ord = match opts.override_lib_ordinal {
            Some((target_idx, bad_ord)) if target_idx == i => bad_ord,
            _ => orig_ord,
        };
        let name_off = symbols_pool.len() as u32;
        strtab_offsets.push((name_off, ord));
        symbols_pool.push(b'_');
        symbols_pool.extend_from_slice(sym_name.as_bytes());
        symbols_pool.push(0);
        let entry: u32 = (ord as u32 & 0xFF) | (name_off << 9);
        fixups.extend_from_slice(&entry.to_le_bytes());
    }
    let symbols_offset = fixups.len() as u32;
    fixups.extend_from_slice(&symbols_pool);
    let fixups_aligned = align_up(fixups.len(), 8);
    fixups.resize(fixups_aligned, 0);
    fixups[0..4].copy_from_slice(&0u32.to_le_bytes());
    fixups[4..8].copy_from_slice(&starts_offset.to_le_bytes());
    fixups[8..12].copy_from_slice(&imports_offset.to_le_bytes());
    fixups[12..16].copy_from_slice(&symbols_offset.to_le_bytes());
    fixups[16..20].copy_from_slice(&(total_imports as u32).to_le_bytes());
    fixups[20..24].copy_from_slice(&1u32.to_le_bytes());
    fixups[24..28].copy_from_slice(&0u32.to_le_bytes());
    let fixups_size = fixups.len();
    linkedit.extend_from_slice(&fixups);

    let exports_off = linkedit_off + linkedit.len();
    let exports_size = 8usize;
    linkedit.extend_from_slice(&[0u8; 8]);

    let symoff = linkedit_off + linkedit.len();
    for &(name_off, ord) in &strtab_offsets {
        linkedit.extend_from_slice(&name_off.to_le_bytes());
        linkedit.push(0x01);
        linkedit.push(0);
        linkedit.extend_from_slice(&((ord as u16) << 8).to_le_bytes());
        linkedit.extend_from_slice(&0u64.to_le_bytes());
    }
    let indirectsymoff = linkedit_off + linkedit.len();
    for i in 0..total_imports {
        linkedit.extend_from_slice(&(i as u32).to_le_bytes());
    }
    for i in 0..total_imports {
        linkedit.extend_from_slice(&(i as u32).to_le_bytes());
    }
    let stroff = linkedit_off + linkedit.len();
    linkedit.extend_from_slice(&symbols_pool);
    let strsize = align_up(symbols_pool.len(), 8);
    linkedit.resize(stroff - linkedit_off + strsize, 0);

    let sig_rel = align_up(linkedit.len(), 16);
    linkedit.resize(sig_rel, 0);
    let sig_fileoff = linkedit_off + sig_rel;

    let code_limit = if opts.corrupt_codesign_omit_data_const {
        text_seg_size
    } else {
        sig_fileoff
    };
    let cs_page_size: usize = 4096;
    let cs_page_log2: u8 = 12;
    let n_code_slots = code_limit.div_ceil(cs_page_size);
    let mut ident_bytes = ident.as_bytes().to_vec();
    ident_bytes.push(0);
    let cd_header_len: usize = 88;
    let ident_off = cd_header_len;
    let hash_off = ident_off + ident_bytes.len();
    let cd_len = hash_off + n_code_slots * 32;
    let sb_len = 12 + 8 + cd_len;
    let sig_size = align_up(sb_len, 16);
    let linkedit_filesize = sig_rel + sig_size;
    let linkedit_vmsize = align_up(linkedit_filesize, seg_align);

    let mut cmds = Vec::with_capacity(fixed_cmds_size);
    // __PAGEZERO
    cmds.extend_from_slice(&0x19u32.to_le_bytes());
    cmds.extend_from_slice(&72u32.to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__PAGEZERO");
    cmds.extend_from_slice(&0u64.to_le_bytes());
    cmds.extend_from_slice(&vm_base.to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());
    cmds.extend_from_slice(&[0u8; 16]);

    // __TEXT
    cmds.extend_from_slice(&0x19u32.to_le_bytes());
    cmds.extend_from_slice(&(text_cmd_size as u32).to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__TEXT");
    cmds.extend_from_slice(&vm_base.to_le_bytes());
    cmds.extend_from_slice(&(text_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());
    cmds.extend_from_slice(&(text_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&5u32.to_le_bytes());
    cmds.extend_from_slice(&5u32.to_le_bytes());
    cmds.extend_from_slice(&n_text_sects.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    // __text
    push_fixed_str::<16>(&mut cmds, "__text");
    push_fixed_str::<16>(&mut cmds, "__TEXT");
    cmds.extend_from_slice(&(vm_base + code_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(text_size as u64).to_le_bytes());
    cmds.extend_from_slice(&(code_off as u32).to_le_bytes());
    cmds.extend_from_slice(&4u32.to_le_bytes());
    cmds.extend_from_slice(&[0u8; 8]);
    cmds.extend_from_slice(&0x8000_0400u32.to_le_bytes());
    cmds.extend_from_slice(&[0u8; 12]);
    // __stubs (6-byte stubs, align = 1)
    let stubs_off = code_off + text_len;
    push_fixed_str::<16>(&mut cmds, "__stubs");
    push_fixed_str::<16>(&mut cmds, "__TEXT");
    cmds.extend_from_slice(&(vm_base + stubs_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(stubs_len as u64).to_le_bytes());
    cmds.extend_from_slice(&(stubs_off as u32).to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes());
    cmds.extend_from_slice(&[0u8; 8]);
    cmds.extend_from_slice(&0x8000_0408u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&6u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());
    if has_rodata {
        let ro_off = code_off + text_len + stubs_len;
        push_fixed_str::<16>(&mut cmds, "__const");
        push_fixed_str::<16>(&mut cmds, "__TEXT");
        cmds.extend_from_slice(&(vm_base + ro_off as u64).to_le_bytes());
        cmds.extend_from_slice(&(rodata_size as u64).to_le_bytes());
        cmds.extend_from_slice(&(ro_off as u32).to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&[0u8; 24]);
    }

    // __DATA_CONST (__got)
    cmds.extend_from_slice(&0x19u32.to_le_bytes());
    cmds.extend_from_slice(&152u32.to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__DATA_CONST");
    cmds.extend_from_slice(&(vm_base + data_const_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(data_const_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&(data_const_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(data_const_seg_size as u64).to_le_bytes());
    cmds.extend_from_slice(&3u32.to_le_bytes());
    cmds.extend_from_slice(&3u32.to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes());
    cmds.extend_from_slice(&0x10u32.to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__got");
    push_fixed_str::<16>(&mut cmds, "__DATA_CONST");
    cmds.extend_from_slice(&(vm_base + data_const_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(got_size as u64).to_le_bytes());
    cmds.extend_from_slice(&(data_const_off as u32).to_le_bytes());
    cmds.extend_from_slice(&3u32.to_le_bytes());
    cmds.extend_from_slice(&[0u8; 8]);
    cmds.extend_from_slice(&0x06u32.to_le_bytes());
    cmds.extend_from_slice(&(total_imports as u32).to_le_bytes());
    cmds.extend_from_slice(&[0u8; 8]);

    // __LINKEDIT
    cmds.extend_from_slice(&0x19u32.to_le_bytes());
    cmds.extend_from_slice(&72u32.to_le_bytes());
    push_fixed_str::<16>(&mut cmds, "__LINKEDIT");
    cmds.extend_from_slice(&(vm_base + linkedit_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(linkedit_vmsize as u64).to_le_bytes());
    cmds.extend_from_slice(&(linkedit_off as u64).to_le_bytes());
    cmds.extend_from_slice(&(linkedit_filesize as u64).to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes());
    cmds.extend_from_slice(&[0u8; 8]);

    // LC_DYLD_CHAINED_FIXUPS, LC_DYLD_EXPORTS_TRIE, LC_SYMTAB, LC_DYSYMTAB
    cmds.extend_from_slice(&0x8000_0034u32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&(fixups_off as u32).to_le_bytes());
    cmds.extend_from_slice(&(fixups_size as u32).to_le_bytes());

    cmds.extend_from_slice(&0x8000_0033u32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&(exports_off as u32).to_le_bytes());
    cmds.extend_from_slice(&(exports_size as u32).to_le_bytes());

    cmds.extend_from_slice(&0x02u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&(symoff as u32).to_le_bytes());
    cmds.extend_from_slice(&(total_imports as u32).to_le_bytes());
    cmds.extend_from_slice(&(stroff as u32).to_le_bytes());
    cmds.extend_from_slice(&(strsize as u32).to_le_bytes());

    cmds.extend_from_slice(&0x0Bu32.to_le_bytes());
    cmds.extend_from_slice(&80u32.to_le_bytes());
    cmds.extend_from_slice(&[0u8; 16]);
    cmds.extend_from_slice(&0u32.to_le_bytes());
    cmds.extend_from_slice(&(total_imports as u32).to_le_bytes());
    cmds.extend_from_slice(&[0u8; 24]);
    cmds.extend_from_slice(&(indirectsymoff as u32).to_le_bytes());
    cmds.extend_from_slice(&((total_imports * 2) as u32).to_le_bytes());
    cmds.extend_from_slice(&[0u8; 16]);

    // LC_LOAD_DYLINKER
    cmds.extend_from_slice(&0x0Eu32.to_le_bytes());
    cmds.extend_from_slice(&32u32.to_le_bytes());
    cmds.extend_from_slice(&12u32.to_le_bytes());
    push_fixed_str::<20>(&mut cmds, "/usr/lib/dyld");

    // LC_BUILD_VERSION (macOS 14.0, SDK 15.0)
    cmds.extend_from_slice(&0x32u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes());
    cmds.extend_from_slice(&0x000E_0000u32.to_le_bytes());
    cmds.extend_from_slice(&0x000F_0000u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes());

    // LC_MAIN
    cmds.extend_from_slice(&0x8000_0028u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&((code_off + entry_offset) as u64).to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());

    // LC_LOAD_DYLIB
    for dylib in dylibs {
        let cmdsize = align_up(24 + dylib.path.len() + 1, 8);
        cmds.extend_from_slice(&0x0Cu32.to_le_bytes());
        cmds.extend_from_slice(&(cmdsize as u32).to_le_bytes());
        cmds.extend_from_slice(&24u32.to_le_bytes());
        cmds.extend_from_slice(&2u32.to_le_bytes());
        cmds.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        cmds.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        let start = cmds.len();
        cmds.extend_from_slice(dylib.path.as_bytes());
        cmds.push(0);
        cmds.resize(start + (cmdsize - 24), 0);
    }

    // LC_RPATH
    for rpath in opts.rpaths {
        let cmdsize = align_up(12 + rpath.len() + 1, 8);
        cmds.extend_from_slice(&0x8000_001Cu32.to_le_bytes());
        cmds.extend_from_slice(&(cmdsize as u32).to_le_bytes());
        cmds.extend_from_slice(&12u32.to_le_bytes());
        let start = cmds.len();
        cmds.extend_from_slice(rpath.as_bytes());
        cmds.push(0);
        cmds.resize(start + (cmdsize - 12), 0);
    }

    // LC_CODE_SIGNATURE
    cmds.extend_from_slice(&0x1Du32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&(sig_fileoff as u32).to_le_bytes());
    cmds.extend_from_slice(&(sig_size as u32).to_le_bytes());

    debug_assert_eq!(cmds.len(), fixed_cmds_size);

    let mut out = Vec::with_capacity(sig_fileoff + sig_size);
    out.extend_from_slice(&0xFEED_FACFu32.to_le_bytes());
    out.extend_from_slice(&0x0100_0007u32.to_le_bytes()); // CPU_TYPE_X86_64
    out.extend_from_slice(&3u32.to_le_bytes()); // CPU_SUBTYPE_X86_64_ALL
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&ncmds.to_le_bytes());
    out.extend_from_slice(&(cmds.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x0020_0085u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&cmds);

    out.resize(code_off, 0);
    out.extend_from_slice(&patched_image);
    out.resize(text_seg_size, 0);
    out.extend_from_slice(&data_const);
    out.extend_from_slice(&linkedit);
    debug_assert_eq!(out.len(), sig_fileoff);

    let mut sig = Vec::with_capacity(sig_size);
    sig.extend_from_slice(&0xFADE_0CC0u32.to_be_bytes());
    sig.extend_from_slice(&(sb_len as u32).to_be_bytes());
    sig.extend_from_slice(&1u32.to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&20u32.to_be_bytes());
    sig.extend_from_slice(&0xFADE_0C02u32.to_be_bytes());
    sig.extend_from_slice(&(cd_len as u32).to_be_bytes());
    sig.extend_from_slice(&0x0002_0400u32.to_be_bytes());
    sig.extend_from_slice(&0x0002_0002u32.to_be_bytes());
    sig.extend_from_slice(&(hash_off as u32).to_be_bytes());
    sig.extend_from_slice(&(ident_off as u32).to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&(n_code_slots as u32).to_be_bytes());
    sig.extend_from_slice(&(code_limit as u32).to_be_bytes());
    sig.extend_from_slice(&[32, 2, 0, cs_page_log2]);
    sig.extend_from_slice(&[0u8; 16]);
    sig.extend_from_slice(&0u64.to_be_bytes());
    sig.extend_from_slice(&0u64.to_be_bytes());
    sig.extend_from_slice(&(text_seg_size as u64).to_be_bytes());
    sig.extend_from_slice(&1u64.to_be_bytes());
    sig.extend_from_slice(&ident_bytes);
    for slot in 0..n_code_slots {
        let start = slot * cs_page_size;
        let end = (start + cs_page_size).min(code_limit);
        sig.extend_from_slice(&Sha256::digest(&out[start..end]));
    }
    sig.resize(sig_size, 0);
    out.extend_from_slice(&sig);
    out
}
