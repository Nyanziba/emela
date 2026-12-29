//! Direct x86-64-v1 (SSE2 baseline) machine-code encoder with `rel32` label and rodata backpatching.
//!
//! Shared by both Linux x86_64 (ELF64) and Windows x86_64 (PE32+). Uses only x86-64-v1 + SSE2
//! instructions so binaries run on every x86_64 CPU without SSE4.1/AVX assumptions, and uses
//! RIP-relative addressing for all rodata and IAT accesses so `.text` requires zero base
//! relocations under Windows ASLR (`DYNAMIC_BASE`).

use rustc_hash::FxHashMap;

/// x86_64 64-bit general-purpose registers (hardware encoding 0..15).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    pub const fn from_arg_idx(idx: usize) -> Reg {
        // Internal Emela-to-Emela calling convention on x86_64: rdi, rsi, rdx, rcx, r8, r9, r10, r11
        match idx {
            0 => Reg::Rdi,
            1 => Reg::Rsi,
            2 => Reg::Rdx,
            3 => Reg::Rcx,
            4 => Reg::R8,
            5 => Reg::R9,
            6 => Reg::R10,
            7 => Reg::R11,
            _ => unreachable!(),
        }
    }
}

/// x86_64 condition codes (`0F 8x rel32`, `0F 9x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    B = 0x2,  // unsigned < (CF=1)
    Ae = 0x3, // unsigned >= (CF=0)
    E = 0x4,  // == (ZF=1)
    Ne = 0x5, // != (ZF=0)
    Be = 0x6, // unsigned <= (CF=1 || ZF=1)
    A = 0x7,  // unsigned > (CF=0 && ZF=0)
    P = 0xA,  // parity / NaN (PF=1)
    Np = 0xB, // no parity / ordered (PF=0)
    L = 0xC,  // signed <
    Ge = 0xD, // signed >=
    Le = 0xE, // signed <=
    G = 0xF,  // signed >
}

impl Cond {
    /// Returns the exact logical inverse condition code (XOR low bit).
    pub const fn invert(self) -> Cond {
        match self {
            Cond::B => Cond::Ae,
            Cond::Ae => Cond::B,
            Cond::E => Cond::Ne,
            Cond::Ne => Cond::E,
            Cond::Be => Cond::A,
            Cond::A => Cond::Be,
            Cond::P => Cond::Np,
            Cond::Np => Cond::P,
            Cond::L => Cond::Ge,
            Cond::Ge => Cond::L,
            Cond::Le => Cond::G,
            Cond::G => Cond::Le,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(pub u32);

#[derive(Debug, Clone, Copy)]
struct Rel32Fixup {
    /// Offset of the 4-byte `rel32` field inside `bytes`.
    patch_off: usize,
    /// Offset of the next instruction (`RIP` when executing the branch/reference).
    next_ip: usize,
    target: Label,
}

/// Streaming x86_64 machine-code buffer with 32-bit RIP-relative backpatching and rodata pool.
#[derive(Debug, Default)]
pub struct X86_64Buf {
    bytes: Vec<u8>,
    next_label: u32,
    labels: FxHashMap<Label, usize>,
    fixups: Vec<Rel32Fixup>,
    /// Read-only data blobs appended after `.text`, each with `(label, bytes, label_offset)`.
    rodata: Vec<(Label, Vec<u8>, usize)>,
}

impl X86_64Buf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_label(&mut self) -> Label {
        let id = Label(self.next_label);
        self.next_label += 1;
        id
    }

    pub fn bind(&mut self, label: Label) {
        let off = self.bytes.len();
        let prev = self.labels.insert(label, off);
        debug_assert!(prev.is_none(), "label {label:?} bound twice");
    }

    /// Registers a read-only data blob placed directly after `.text` (16-byte aligned) and
    /// addressable via [`Self::lea_rip_label`].
    pub fn add_rodata(&mut self, data: Vec<u8>) -> Label {
        let label = self.new_label();
        self.rodata.push((label, data, 0));
        label
    }

    /// Registers a static immortal heap object with a 16-byte Perceus RC header
    /// (`[rc = 0u32, aux = 0u32, desc = 0u64]`) immediately preceding `payload`.
    /// The returned `Label` points directly at `payload` (offset `+16`).
    pub fn add_static_obj(&mut self, payload: Vec<u8>) -> Label {
        self.add_static_obj_with_aux(0, payload)
    }

    /// Registers a static immortal heap object with a 16-byte Perceus RC header
    /// (`[rc = 0u32, aux: u32, desc = 0u64]`) immediately preceding `payload`.
    /// The returned `Label` points directly at `payload` (offset `+16`).
    pub fn add_static_obj_with_aux(&mut self, aux: u32, payload: Vec<u8>) -> Label {
        let label = self.new_label();
        let mut data = Vec::with_capacity(16 + payload.len());
        data.extend_from_slice(&0u32.to_le_bytes());
        data.extend_from_slice(&aux.to_le_bytes());
        data.extend_from_slice(&0u64.to_le_bytes());
        data.extend_from_slice(&payload);
        self.rodata.push((label, data, 16));
        label
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    #[inline]
    fn rex(w: bool, r: u8, x: u8, b: u8) -> u8 {
        0x40 | ((w as u8) << 3) | (((r >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1)
    }

    #[inline]
    fn emit_rex_if_needed(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let rex = Self::rex(w, r, x, b);
        if rex != 0x40 {
            self.bytes.push(rex);
        }
    }

    /// Emits `ModRM` (+ `SIB` if `base` is `Rsp`/`R12`) + `disp32` for `[base + disp32]`.
    fn emit_modrm_disp32(&mut self, reg_field: u8, base: Reg, disp32: i32) {
        let b = (base as u8) & 7;
        let r = reg_field & 7;
        self.bytes.push(0x80 | (r << 3) | b);
        if b == 4 {
            // RSP / R12 requires SIB byte 0x24 (scale=0, index=4=none, base=4)
            self.bytes.push(0x24);
        }
        self.bytes.extend_from_slice(&disp32.to_le_bytes());
    }

    pub fn push(&mut self, r: Reg) {
        let code = r as u8;
        if code >= 8 {
            self.bytes.push(0x41);
        }
        self.bytes.push(0x50 + (code & 7));
    }

    pub fn pop(&mut self, r: Reg) {
        let code = r as u8;
        if code >= 8 {
            self.bytes.push(0x41);
        }
        self.bytes.push(0x58 + (code & 7));
    }

    /// `mov dst, src` (64-bit).
    pub fn mov_rr(&mut self, dst: Reg, src: Reg) {
        self.bytes.push(Self::rex(true, src as u8, 0, dst as u8));
        self.bytes.push(0x89);
        self.bytes
            .push(0xC0 | (((src as u8) & 7) << 3) | ((dst as u8) & 7));
    }

    /// `mov dst32, src32` (zero-extends into 64-bit `dst`).
    pub fn mov_rr32(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_if_needed(false, src as u8, 0, dst as u8);
        self.bytes.push(0x89);
        self.bytes
            .push(0xC0 | (((src as u8) & 7) << 3) | ((dst as u8) & 7));
    }

    /// `movsxd dst64, src32` (sign-extends 32-bit into 64-bit).
    pub fn movsxd(&mut self, dst: Reg, src: Reg) {
        self.bytes.push(Self::rex(true, dst as u8, 0, src as u8));
        self.bytes.push(0x63);
        self.bytes
            .push(0xC0 | (((dst as u8) & 7) << 3) | ((src as u8) & 7));
    }

    /// `mov dst, imm64` (`REX.W B8+rd iq`).
    pub fn mov_imm64(&mut self, dst: Reg, imm: u64) {
        self.bytes.push(Self::rex(true, 0, 0, dst as u8));
        self.bytes.push(0xB8 + ((dst as u8) & 7));
        self.bytes.extend_from_slice(&imm.to_le_bytes());
    }

    /// `mov dst32, imm32` (zero-extends to 64-bit `dst`).
    pub fn mov_imm32(&mut self, dst: Reg, imm: u32) {
        if (dst as u8) >= 8 {
            self.bytes.push(0x41);
        }
        self.bytes.push(0xB8 + ((dst as u8) & 7));
        self.bytes.extend_from_slice(&imm.to_le_bytes());
    }

    /// `mov qword ptr [base + disp32], src`.
    pub fn mov_mr_disp32(&mut self, base: Reg, disp32: i32, src: Reg) {
        self.bytes.push(Self::rex(true, src as u8, 0, base as u8));
        self.bytes.push(0x89);
        self.emit_modrm_disp32(src as u8, base, disp32);
    }

    /// `mov dst, qword ptr [base + disp32]`.
    pub fn mov_rm_disp32(&mut self, dst: Reg, base: Reg, disp32: i32) {
        self.bytes.push(Self::rex(true, dst as u8, 0, base as u8));
        self.bytes.push(0x8B);
        self.emit_modrm_disp32(dst as u8, base, disp32);
    }

    /// `mov dword ptr [base + disp32], src32`.
    pub fn mov_mr32_disp32(&mut self, base: Reg, disp32: i32, src: Reg) {
        self.emit_rex_if_needed(false, src as u8, 0, base as u8);
        self.bytes.push(0x89);
        self.emit_modrm_disp32(src as u8, base, disp32);
    }

    /// `mov dst32, dword ptr [base + disp32]` (zero-extends to 64-bit `dst`).
    pub fn mov_rm32_disp32(&mut self, dst: Reg, base: Reg, disp32: i32) {
        self.emit_rex_if_needed(false, dst as u8, 0, base as u8);
        self.bytes.push(0x8B);
        self.emit_modrm_disp32(dst as u8, base, disp32);
    }

    /// `lea dst, [base + disp32]`.
    pub fn lea_rm_disp32(&mut self, dst: Reg, base: Reg, disp32: i32) {
        self.bytes.push(Self::rex(true, dst as u8, 0, base as u8));
        self.bytes.push(0x8D);
        self.emit_modrm_disp32(dst as u8, base, disp32);
    }

    /// `lea dst, [rip + rel32]` targeting `label`.
    pub fn lea_rip_label(&mut self, dst: Reg, target: Label) {
        self.bytes.push(Self::rex(true, dst as u8, 0, 0));
        self.bytes.push(0x8D);
        self.bytes.push((((dst as u8) & 7) << 3) | 0x05);
        let patch_off = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        let next_ip = self.bytes.len();
        self.fixups.push(Rel32Fixup {
            patch_off,
            next_ip,
            target,
        });
    }

    /// `mov byte ptr [base], src8` (works for any `base != Rsp/R12/Rbp/R13`, e.g. `R9`/`R10`/`Rdi`/`Rsi`).
    pub fn mov_mr8_disp0(&mut self, base: Reg, src: Reg) {
        // Always emit REX so spl/bpl/sil/dil/r8b..r15b are addressed uniformly.
        self.bytes.push(Self::rex(false, src as u8, 0, base as u8));
        self.bytes.push(0x88);
        let b = (base as u8) & 7;
        debug_assert!(b != 4 && b != 5, "use disp32 for rsp/rbp/r12/r13");
        self.bytes.push((((src as u8) & 7) << 3) | b);
    }

    /// `mov byte ptr [base + idx], src8` (`idx != Rsp`, `base != Rbp/R13`).
    pub fn mov_mr8_indexed(&mut self, base: Reg, idx: Reg, src: Reg) {
        debug_assert!(idx != Reg::Rsp && ((base as u8) & 7) != 5);
        self.bytes
            .push(Self::rex(false, src as u8, idx as u8, base as u8));
        self.bytes.push(0x88);
        self.bytes.push((((src as u8) & 7) << 3) | 0x04); // Mod=00, RM=100 (SIB)
        self.bytes
            .push((((idx as u8) & 7) << 3) | ((base as u8) & 7));
    }

    /// `movzx dst64, byte ptr [base + idx]` (`idx != Rsp`, `base != Rbp/R13`).
    pub fn movzx_rm8_indexed(&mut self, dst: Reg, base: Reg, idx: Reg) {
        debug_assert!(idx != Reg::Rsp && ((base as u8) & 7) != 5);
        self.bytes
            .push(Self::rex(true, dst as u8, idx as u8, base as u8));
        self.bytes.extend_from_slice(&[0x0F, 0xB6]);
        self.bytes.push((((dst as u8) & 7) << 3) | 0x04);
        self.bytes
            .push((((idx as u8) & 7) << 3) | ((base as u8) & 7));
    }

    /// `mov dst, qword ptr [base + idx*8]` (`idx != Rsp`, `base != Rbp/R13`).
    pub fn mov_rm_indexed8(&mut self, dst: Reg, base: Reg, idx: Reg) {
        debug_assert!(idx != Reg::Rsp && ((base as u8) & 7) != 5);
        self.bytes
            .push(Self::rex(true, dst as u8, idx as u8, base as u8));
        self.bytes.push(0x8B);
        self.bytes.push((((dst as u8) & 7) << 3) | 0x04);
        self.bytes
            .push(0xC0 | (((idx as u8) & 7) << 3) | ((base as u8) & 7));
    }

    /// `mov dst, qword ptr [base + idx*8 + disp8]` (`idx != Rsp`; works for ALL 16 base regs including `Rbp`/`R13`).
    pub fn mov_rm_indexed8_disp8(&mut self, dst: Reg, base: Reg, idx: Reg, disp8: i8) {
        debug_assert!(idx != Reg::Rsp);
        self.bytes
            .push(Self::rex(true, dst as u8, idx as u8, base as u8));
        self.bytes.push(0x8B);
        self.bytes.push(0x40 | (((dst as u8) & 7) << 3) | 0x04);
        self.bytes
            .push(0xC0 | (((idx as u8) & 7) << 3) | ((base as u8) & 7));
        self.bytes.push(disp8 as u8);
    }

    /// `mov qword ptr [base + idx*8], src` (`idx != Rsp`, `base != Rbp/R13`).
    pub fn mov_mr_indexed8(&mut self, base: Reg, idx: Reg, src: Reg) {
        debug_assert!(idx != Reg::Rsp && ((base as u8) & 7) != 5);
        self.bytes
            .push(Self::rex(true, src as u8, idx as u8, base as u8));
        self.bytes.push(0x89);
        self.bytes.push((((src as u8) & 7) << 3) | 0x04);
        self.bytes
            .push(0xC0 | (((idx as u8) & 7) << 3) | ((base as u8) & 7));
    }

    // ---- Integer ALU ----

    pub fn add_rr_sized(&mut self, is64: bool, dst: Reg, src: Reg) {
        self.emit_rex_if_needed(is64, src as u8, 0, dst as u8);
        self.bytes.push(0x01);
        self.bytes
            .push(0xC0 | (((src as u8) & 7) << 3) | ((dst as u8) & 7));
    }

    pub fn add_rr(&mut self, dst: Reg, src: Reg) {
        self.add_rr_sized(true, dst, src);
    }

    pub fn sub_rr_sized(&mut self, is64: bool, dst: Reg, src: Reg) {
        self.emit_rex_if_needed(is64, src as u8, 0, dst as u8);
        self.bytes.push(0x29);
        self.bytes
            .push(0xC0 | (((src as u8) & 7) << 3) | ((dst as u8) & 7));
    }

    pub fn sub_rr(&mut self, dst: Reg, src: Reg) {
        self.sub_rr_sized(true, dst, src);
    }

    pub fn add_r_imm32_sized(&mut self, is64: bool, dst: Reg, imm: i32) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        if let Ok(imm8) = i8::try_from(imm) {
            self.bytes.push(0x83);
            self.bytes.push(0xC0 | ((dst as u8) & 7));
            self.bytes.push(imm8 as u8);
        } else {
            self.bytes.push(0x81);
            self.bytes.push(0xC0 | ((dst as u8) & 7));
            self.bytes.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn sub_r_imm32_sized(&mut self, is64: bool, dst: Reg, imm: i32) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        if let Ok(imm8) = i8::try_from(imm) {
            self.bytes.push(0x83);
            self.bytes.push(0xE8 | ((dst as u8) & 7));
            self.bytes.push(imm8 as u8);
        } else {
            self.bytes.push(0x81);
            self.bytes.push(0xE8 | ((dst as u8) & 7));
            self.bytes.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn add_r_imm32(&mut self, dst: Reg, imm: i32) {
        self.bytes.push(Self::rex(true, 0, 0, dst as u8));
        self.bytes.push(0x81);
        self.bytes.push(0xC0 | ((dst as u8) & 7));
        self.bytes.extend_from_slice(&imm.to_le_bytes());
    }

    pub fn sub_r_imm32(&mut self, dst: Reg, imm: i32) {
        self.bytes.push(Self::rex(true, 0, 0, dst as u8));
        self.bytes.push(0x81);
        self.bytes.push(0xE8 | ((dst as u8) & 7));
        self.bytes.extend_from_slice(&imm.to_le_bytes());
    }

    pub fn sub_rsp_imm32(&mut self, imm: u32) {
        self.sub_r_imm32(Reg::Rsp, imm as i32);
    }

    pub fn add_rsp_imm32(&mut self, imm: u32) {
        self.add_r_imm32(Reg::Rsp, imm as i32);
    }

    pub fn imul_rr_sized(&mut self, is64: bool, dst: Reg, src: Reg) {
        self.emit_rex_if_needed(is64, dst as u8, 0, src as u8);
        self.bytes.extend_from_slice(&[0x0F, 0xAF]);
        self.bytes
            .push(0xC0 | (((dst as u8) & 7) << 3) | ((src as u8) & 7));
    }

    pub fn imul_rr(&mut self, dst: Reg, src: Reg) {
        self.imul_rr_sized(true, dst, src);
    }

    pub fn neg_r(&mut self, is64: bool, dst: Reg) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        self.bytes.push(0xF7);
        self.bytes.push(0xD8 | ((dst as u8) & 7));
    }

    pub fn not_r(&mut self, is64: bool, dst: Reg) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        self.bytes.push(0xF7);
        self.bytes.push(0xD0 | ((dst as u8) & 7));
    }

    pub fn and_rr(&mut self, is64: bool, dst: Reg, src: Reg) {
        self.emit_rex_if_needed(is64, src as u8, 0, dst as u8);
        self.bytes.push(0x21);
        self.bytes
            .push(0xC0 | (((src as u8) & 7) << 3) | ((dst as u8) & 7));
    }

    pub fn or_rr(&mut self, is64: bool, dst: Reg, src: Reg) {
        self.emit_rex_if_needed(is64, src as u8, 0, dst as u8);
        self.bytes.push(0x09);
        self.bytes
            .push(0xC0 | (((src as u8) & 7) << 3) | ((dst as u8) & 7));
    }

    pub fn xor_rr(&mut self, is64: bool, dst: Reg, src: Reg) {
        self.emit_rex_if_needed(is64, src as u8, 0, dst as u8);
        self.bytes.push(0x31);
        self.bytes
            .push(0xC0 | (((src as u8) & 7) << 3) | ((dst as u8) & 7));
    }

    /// `and r32, 0xFF` (zero-extends low 8 bits into 64-bit reg).
    pub fn and_u8_mask(&mut self, dst: Reg) {
        self.emit_rex_if_needed(false, 0, 0, dst as u8);
        self.bytes.push(0x81);
        self.bytes.push(0xE0 | ((dst as u8) & 7));
        self.bytes.extend_from_slice(&0xFFu32.to_le_bytes());
    }

    /// `and r64/r32, imm8` (sign-extended `imm8`, e.g. `-8` for 8-byte alignment).
    pub fn and_r_imm8(&mut self, is64: bool, dst: Reg, imm8: i8) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        self.bytes.push(0x83);
        self.bytes.push(0xE0 | ((dst as u8) & 7));
        self.bytes.push(imm8 as u8);
    }

    pub fn cdq(&mut self) {
        self.bytes.push(0x99);
    }

    pub fn cqo(&mut self) {
        self.bytes.extend_from_slice(&[0x48, 0x99]);
    }

    pub fn idiv_r(&mut self, is64: bool, divisor: Reg) {
        self.emit_rex_if_needed(is64, 0, 0, divisor as u8);
        self.bytes.push(0xF7);
        self.bytes.push(0xF8 | ((divisor as u8) & 7));
    }

    pub fn div_r(&mut self, is64: bool, divisor: Reg) {
        self.emit_rex_if_needed(is64, 0, 0, divisor as u8);
        self.bytes.push(0xF7);
        self.bytes.push(0xF0 | ((divisor as u8) & 7));
    }

    /// `mul r64` (`RDX:RAX = RAX * src`, unsigned 64x64->128 multiply).
    pub fn mul_r64(&mut self, src: Reg) {
        self.bytes.push(Self::rex(true, 0, 0, src as u8));
        self.bytes.push(0xF7);
        self.bytes.push(0xE0 | ((src as u8) & 7));
    }

    /// `adc dst, src` (64-bit add with carry flag `CF`).
    pub fn adc_rr(&mut self, dst: Reg, src: Reg) {
        self.bytes.push(Self::rex(true, src as u8, 0, dst as u8));
        self.bytes.push(0x11);
        self.bytes
            .push(0xC0 | (((src as u8) & 7) << 3) | ((dst as u8) & 7));
    }

    /// `bsf dst, src` (64-bit bit scan forward: index of lowest set bit).
    pub fn bsf_rr(&mut self, dst: Reg, src: Reg) {
        self.bytes.push(Self::rex(true, dst as u8, 0, src as u8));
        self.bytes.extend_from_slice(&[0x0F, 0xBC]);
        self.bytes
            .push(0xC0 | (((dst as u8) & 7) << 3) | ((src as u8) & 7));
    }

    /// `bsr dst, src` (64-bit bit scan reverse: index of highest set bit).
    pub fn bsr_rr(&mut self, dst: Reg, src: Reg) {
        self.bytes.push(Self::rex(true, dst as u8, 0, src as u8));
        self.bytes.extend_from_slice(&[0x0F, 0xBD]);
        self.bytes
            .push(0xC0 | (((dst as u8) & 7) << 3) | ((src as u8) & 7));
    }

    /// `shrd dst, src, cl` (64-bit double-precision right shift).
    pub fn shrd_cl(&mut self, dst: Reg, src: Reg) {
        self.bytes.push(Self::rex(true, src as u8, 0, dst as u8));
        self.bytes.extend_from_slice(&[0x0F, 0xAD]);
        self.bytes
            .push(0xC0 | (((src as u8) & 7) << 3) | ((dst as u8) & 7));
    }

    pub fn shl_cl(&mut self, is64: bool, dst: Reg) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        self.bytes.push(0xD3);
        self.bytes.push(0xE0 | ((dst as u8) & 7));
    }

    pub fn shr_cl(&mut self, is64: bool, dst: Reg) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        self.bytes.push(0xD3);
        self.bytes.push(0xE8 | ((dst as u8) & 7));
    }

    pub fn sar_cl(&mut self, is64: bool, dst: Reg) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        self.bytes.push(0xD3);
        self.bytes.push(0xF8 | ((dst as u8) & 7));
    }

    pub fn sar_imm(&mut self, is64: bool, dst: Reg, imm8: u8) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        self.bytes.push(0xC1);
        self.bytes.push(0xF8 | ((dst as u8) & 7));
        self.bytes.push(imm8);
    }

    pub fn shr_imm(&mut self, is64: bool, dst: Reg, imm8: u8) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        self.bytes.push(0xC1);
        self.bytes.push(0xE8 | ((dst as u8) & 7));
        self.bytes.push(imm8);
    }

    pub fn shl_imm(&mut self, is64: bool, dst: Reg, imm8: u8) {
        self.emit_rex_if_needed(is64, 0, 0, dst as u8);
        self.bytes.push(0xC1);
        self.bytes.push(0xE0 | ((dst as u8) & 7));
        self.bytes.push(imm8);
    }

    pub fn cmp_rr_sized(&mut self, is64: bool, lhs: Reg, rhs: Reg) {
        self.emit_rex_if_needed(is64, rhs as u8, 0, lhs as u8);
        self.bytes.push(0x39);
        self.bytes
            .push(0xC0 | (((rhs as u8) & 7) << 3) | ((lhs as u8) & 7));
    }

    pub fn cmp_rr(&mut self, lhs: Reg, rhs: Reg) {
        self.cmp_rr_sized(true, lhs, rhs);
    }

    pub fn cmp_r_imm32(&mut self, is64: bool, lhs: Reg, imm: i32) {
        self.emit_rex_if_needed(is64, 0, 0, lhs as u8);
        self.bytes.push(0x81);
        self.bytes.push(0xF8 | ((lhs as u8) & 7));
        self.bytes.extend_from_slice(&imm.to_le_bytes());
    }

    pub fn test_rr(&mut self, is64: bool, lhs: Reg, rhs: Reg) {
        self.emit_rex_if_needed(is64, rhs as u8, 0, lhs as u8);
        self.bytes.push(0x85);
        self.bytes
            .push(0xC0 | (((rhs as u8) & 7) << 3) | ((lhs as u8) & 7));
    }

    /// `cmov<cond> dst, src` (64-bit if `is64`, else 32-bit zero-extending).
    pub fn cmov_rr(&mut self, is64: bool, cond: Cond, dst: Reg, src: Reg) {
        self.emit_rex_if_needed(is64, dst as u8, 0, src as u8);
        self.bytes.extend_from_slice(&[
            0x0F,
            0x40 | (cond as u8),
            0xC0 | (((dst as u8) & 7) << 3) | ((src as u8) & 7),
        ]);
    }

    /// Sets `dst` to `0` or `1` based on `cond` (`setcc dst8; movzx dst, dst8`).
    pub fn setcc_bool(&mut self, cond: Cond, dst: Reg) {
        // Always emit REX so low byte of any register 0..15 is addressable cleanly.
        self.bytes.push(Self::rex(false, 0, 0, dst as u8));
        self.bytes.extend_from_slice(&[0x0F, 0x90 | (cond as u8)]);
        self.bytes.push(0xC0 | ((dst as u8) & 7));
        // movzx dst64, dst8
        self.bytes.push(Self::rex(true, dst as u8, 0, dst as u8));
        self.bytes.extend_from_slice(&[0x0F, 0xB6]);
        self.bytes
            .push(0xC0 | (((dst as u8) & 7) << 3) | ((dst as u8) & 7));
    }

    // ---- SSE2 Scalar Float64 (xmm0..xmm15) ----

    /// `movq xmm, r64` (`66 REX.W 0F 6E /r`).
    pub fn movq_xmm_r64(&mut self, xmm: u8, src: Reg) {
        self.bytes.push(0x66);
        self.bytes.push(Self::rex(true, xmm, 0, src as u8));
        self.bytes.extend_from_slice(&[0x0F, 0x6E]);
        self.bytes.push(0xC0 | ((xmm & 7) << 3) | ((src as u8) & 7));
    }

    /// `movq r64, xmm` (`66 REX.W 0F 7E /r`).
    pub fn movq_r64_xmm(&mut self, dst: Reg, xmm: u8) {
        self.bytes.push(0x66);
        self.bytes.push(Self::rex(true, xmm, 0, dst as u8));
        self.bytes.extend_from_slice(&[0x0F, 0x7E]);
        self.bytes.push(0xC0 | ((xmm & 7) << 3) | ((dst as u8) & 7));
    }

    /// `movd xmm, r32` (`66 [REX] 0F 6E /r`).
    pub fn movd_xmm_r32(&mut self, xmm: u8, src: Reg) {
        self.bytes.push(0x66);
        self.emit_rex_if_needed(false, xmm, 0, src as u8);
        self.bytes.extend_from_slice(&[0x0F, 0x6E]);
        self.bytes.push(0xC0 | ((xmm & 7) << 3) | ((src as u8) & 7));
    }

    /// `movd r32, xmm` (`66 [REX] 0F 7E /r`).
    pub fn movd_r32_xmm(&mut self, dst: Reg, xmm: u8) {
        self.bytes.push(0x66);
        self.emit_rex_if_needed(false, xmm, 0, dst as u8);
        self.bytes.extend_from_slice(&[0x0F, 0x7E]);
        self.bytes.push(0xC0 | ((xmm & 7) << 3) | ((dst as u8) & 7));
    }

    /// `movss dst_xmm, dword ptr [base + disp32]` (`F3 [REX] 0F 10 /r`).
    pub fn movss_rm_disp32(&mut self, dst: u8, base: Reg, disp32: i32) {
        self.bytes.push(0xF3);
        self.emit_rex_if_needed(false, dst, 0, base as u8);
        self.bytes.extend_from_slice(&[0x0F, 0x10]);
        self.emit_modrm_disp32(dst, base, disp32);
    }

    /// `movss dword ptr [base + disp32], src_xmm` (`F3 [REX] 0F 11 /r`).
    pub fn movss_mr_disp32(&mut self, base: Reg, disp32: i32, src: u8) {
        self.bytes.push(0xF3);
        self.emit_rex_if_needed(false, src, 0, base as u8);
        self.bytes.extend_from_slice(&[0x0F, 0x11]);
        self.emit_modrm_disp32(src, base, disp32);
    }

    /// `cvtss2sd dst_xmm, src_xmm` (`F3 [REX] 0F 5A /r`).
    pub fn cvtss2sd(&mut self, dst: u8, src: u8) {
        self.bytes.push(0xF3);
        self.emit_rex_if_needed(false, dst, 0, src);
        self.bytes
            .extend_from_slice(&[0x0F, 0x5A, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    /// `mov r8b, imm8` (`[REX] B0+r imm8`, e.g., `mov al, imm8` for SysV variadic XMM count).
    pub fn mov_r8_imm8(&mut self, dst: Reg, imm: u8) {
        let d = dst as u8;
        if d >= 4 {
            self.bytes.push(0x40 | (d >> 3));
        }
        self.bytes.push(0xB0 | (d & 7));
        self.bytes.push(imm);
    }

    /// `nop` (`90`).
    pub fn nop(&mut self) {
        self.bytes.push(0x90);
    }

    /// `jmp qword ptr [rip + disp32]` (`FF 25 disp32`).
    pub fn jmp_rip_rel32(&mut self, disp32: i32) {
        self.bytes.extend_from_slice(&[0xFF, 0x25]);
        self.bytes.extend_from_slice(&disp32.to_le_bytes());
    }

    /// `movapd dst_xmm, src_xmm` (`66 [REX] 0F 28 /r`, `xmm0..xmm15`): 128-bit move avoids SSE2
    /// `movsd reg, reg` partial-register false dependency stalls on Intel & AMD CPUs!
    pub fn movapd_rr(&mut self, dst: u8, src: u8) {
        self.bytes.push(0x66);
        self.emit_rex_if_needed(false, dst, 0, src);
        self.bytes
            .extend_from_slice(&[0x0F, 0x28, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    /// `movsd dst_xmm, qword ptr [rip + rel32]` targeting a `.rodata` f64 literal (`xmm0..xmm15`).
    pub fn movsd_rip_label(&mut self, dst: u8, target: Label) {
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(false, dst, 0, 0);
        self.bytes
            .extend_from_slice(&[0x0F, 0x10, ((dst & 7) << 3) | 0x05]);
        let patch_off = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        let next_ip = self.bytes.len();
        self.fixups.push(Rel32Fixup {
            patch_off,
            next_ip,
            target,
        });
    }

    /// `movsd dst_xmm, qword ptr [base + disp32]` (`xmm0..xmm15`).
    pub fn movsd_rm_disp32(&mut self, dst: u8, base: Reg, disp32: i32) {
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(false, dst, 0, base as u8);
        self.bytes.extend_from_slice(&[0x0F, 0x10]);
        self.emit_modrm_disp32(dst, base, disp32);
    }

    /// `movsd qword ptr [base + disp32], src_xmm` (`xmm0..xmm15`).
    pub fn movsd_mr_disp32(&mut self, base: Reg, disp32: i32, src: u8) {
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(false, src, 0, base as u8);
        self.bytes.extend_from_slice(&[0x0F, 0x11]);
        self.emit_modrm_disp32(src, base, disp32);
    }

    /// `movsd dst_xmm, qword ptr [base + idx*8 + disp8]` (`idx != Rsp`, `xmm0..xmm15`, any base).
    pub fn movsd_rm_indexed8_disp8(&mut self, dst: u8, base: Reg, idx: Reg, disp8: i8) {
        debug_assert!(idx != Reg::Rsp);
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(false, dst, idx as u8, base as u8);
        self.bytes.extend_from_slice(&[0x0F, 0x10]);
        self.bytes.push(0x40 | ((dst & 7) << 3) | 0x04);
        self.bytes
            .push(0xC0 | (((idx as u8) & 7) << 3) | ((base as u8) & 7));
        self.bytes.push(disp8 as u8);
    }

    pub fn addsd(&mut self, dst: u8, src: u8) {
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(false, dst, 0, src);
        self.bytes
            .extend_from_slice(&[0x0F, 0x58, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    pub fn subsd(&mut self, dst: u8, src: u8) {
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(false, dst, 0, src);
        self.bytes
            .extend_from_slice(&[0x0F, 0x5C, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    pub fn mulsd(&mut self, dst: u8, src: u8) {
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(false, dst, 0, src);
        self.bytes
            .extend_from_slice(&[0x0F, 0x59, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    pub fn divsd(&mut self, dst: u8, src: u8) {
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(false, dst, 0, src);
        self.bytes
            .extend_from_slice(&[0x0F, 0x5E, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    pub fn ucomisd(&mut self, a: u8, b: u8) {
        self.bytes.push(0x66);
        self.emit_rex_if_needed(false, a, 0, b);
        self.bytes
            .extend_from_slice(&[0x0F, 0x2E, 0xC0 | ((a & 7) << 3) | (b & 7)]);
    }

    /// `cmpsd dst, src, imm8` (`F2 [REX] 0F C2 /r ib`): writes all-1s/all-0s mask into low 64 bits of `dst`.
    pub fn cmpsd(&mut self, dst: u8, src: u8, imm8: u8) {
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(false, dst, 0, src);
        self.bytes
            .extend_from_slice(&[0x0F, 0xC2, 0xC0 | ((dst & 7) << 3) | (src & 7), imm8]);
    }

    /// `andpd dst, src` (`66 [REX] 0F 54 /r`).
    pub fn andpd(&mut self, dst: u8, src: u8) {
        self.bytes.push(0x66);
        self.emit_rex_if_needed(false, dst, 0, src);
        self.bytes
            .extend_from_slice(&[0x0F, 0x54, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    /// `andnpd dst, src` (`66 [REX] 0F 55 /r`): `dst = (~dst) & src`.
    pub fn andnpd(&mut self, dst: u8, src: u8) {
        self.bytes.push(0x66);
        self.emit_rex_if_needed(false, dst, 0, src);
        self.bytes
            .extend_from_slice(&[0x0F, 0x55, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    /// `orpd dst, src` (`66 [REX] 0F 56 /r`).
    pub fn orpd(&mut self, dst: u8, src: u8) {
        self.bytes.push(0x66);
        self.emit_rex_if_needed(false, dst, 0, src);
        self.bytes
            .extend_from_slice(&[0x0F, 0x56, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    /// `cvtsi2sd xmm, r64` (if `is64`) or `r32`.
    pub fn cvtsi2sd(&mut self, is64: bool, xmm: u8, src: Reg) {
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(is64, xmm, 0, src as u8);
        self.bytes.extend_from_slice(&[0x0F, 0x2A]);
        self.bytes.push(0xC0 | ((xmm & 7) << 3) | ((src as u8) & 7));
    }

    /// `cvttsd2si r64, xmm` (if `is64`) or `r32`.
    pub fn cvttsd2si(&mut self, is64: bool, dst: Reg, xmm: u8) {
        self.bytes.push(0xF2);
        self.emit_rex_if_needed(is64, dst as u8, 0, xmm);
        self.bytes.extend_from_slice(&[0x0F, 0x2C]);
        self.bytes.push(0xC0 | (((dst as u8) & 7) << 3) | (xmm & 7));
    }

    // ---- Branches, Calls, Syscalls ----

    /// `jmp rel32`.
    pub fn jmp(&mut self, target: Label) {
        self.bytes.push(0xE9);
        let patch_off = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        let next_ip = self.bytes.len();
        self.fixups.push(Rel32Fixup {
            patch_off,
            next_ip,
            target,
        });
    }

    /// `jcc rel32`.
    pub fn jcc(&mut self, cond: Cond, target: Label) {
        self.bytes.push(0x0F);
        self.bytes.push(0x80 | (cond as u8));
        let patch_off = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        let next_ip = self.bytes.len();
        self.fixups.push(Rel32Fixup {
            patch_off,
            next_ip,
            target,
        });
    }

    /// `call rel32`.
    pub fn call(&mut self, target: Label) {
        self.bytes.push(0xE8);
        let patch_off = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        let next_ip = self.bytes.len();
        self.fixups.push(Rel32Fixup {
            patch_off,
            next_ip,
            target,
        });
    }

    /// `call r64` (`[REX.B] FF /2`).
    pub fn call_r(&mut self, target: Reg) {
        self.emit_rex_if_needed(false, 0, 0, target as u8);
        self.bytes.push(0xFF);
        self.bytes.push(0xD0 | ((target as u8) & 7));
    }

    /// `call [rip + disp32]` (Win32 IAT indirect call, zero base relocations needed!).
    pub fn call_rip_rel32(&mut self, disp32: i32) {
        self.bytes.extend_from_slice(&[0xFF, 0x15]);
        self.bytes.extend_from_slice(&disp32.to_le_bytes());
    }

    /// Emits `call [rip + disp32]` targeting `iat_slot_rva` when `.text` starts at `text_rva`.
    pub fn call_pe_iat(&mut self, text_rva: u32, iat_slot_rva: u32) {
        // Next RIP RVA will be text_rva + cur_len + 6
        let next_rva = text_rva + (self.bytes.len() as u32) + 6;
        let disp = (iat_slot_rva as i64 - next_rva as i64) as i32;
        self.call_rip_rel32(disp);
    }

    /// `syscall` (`0F 05`, Linux x86_64).
    pub fn syscall(&mut self) {
        self.bytes.extend_from_slice(&[0x0F, 0x05]);
    }

    pub fn ret(&mut self) {
        self.bytes.push(0xC3);
    }

    pub fn finish(mut self) -> Result<Vec<u8>, String> {
        // Append rodata after `.text` (16-byte aligned) when present.
        if !self.rodata.is_empty() {
            for (label, data, label_off) in self.rodata {
                while !self.bytes.len().is_multiple_of(16) {
                    self.bytes.push(0);
                }
                let off = self.bytes.len();
                self.labels.insert(label, off + label_off);
                self.bytes.extend_from_slice(&data);
                while !self.bytes.len().is_multiple_of(8) {
                    self.bytes.push(0);
                }
            }
        }

        for fix in self.fixups {
            let target_off = *self
                .labels
                .get(&fix.target)
                .ok_or_else(|| format!("unresolved x86_64 label {:?}", fix.target))?;
            let delta = target_off as isize - fix.next_ip as isize;
            let rel32 =
                i32::try_from(delta).map_err(|_| format!("x86_64 rel32 out of range: {delta}"))?;
            self.bytes[fix.patch_off..fix.patch_off + 4].copy_from_slice(&rel32.to_le_bytes());
        }
        Ok(self.bytes)
    }
}
