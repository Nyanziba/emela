//! Direct ARMv8.0-A (AArch64) 32-bit machine-code encoder with label backpatching.
//!
//! Uses only ARMv8.0-A baseline instructions so binaries run identically on Apple Silicon,
//! Raspberry Pi 4/5, and Orange Pi, and never touches Darwin-reserved register `x18`.

use rustc_hash::FxHashMap;

/// AArch64 condition codes (`B.cond`, `CSET`, `CSEL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Cond {
    Eq = 0x0,
    Ne = 0x1,
    Cs = 0x2, // HS (unsigned >=)
    Cc = 0x3, // LO (unsigned <)
    Mi = 0x4, // < 0 / FP <
    Pl = 0x5,
    Vs = 0x6, // unordered (NaN)
    Vc = 0x7,
    Hi = 0x8, // unsigned >
    Ls = 0x9, // unsigned <=
    Ge = 0xA, // signed >=
    Lt = 0xB, // signed <
    Gt = 0xC, // signed >
    Le = 0xD, // signed <=
}

impl Cond {
    /// Returns the exact logical inverse condition code (XOR low bit).
    pub const fn invert(self) -> Cond {
        match self {
            Cond::Eq => Cond::Ne,
            Cond::Ne => Cond::Eq,
            Cond::Cs => Cond::Cc,
            Cond::Cc => Cond::Cs,
            Cond::Mi => Cond::Pl,
            Cond::Pl => Cond::Mi,
            Cond::Vs => Cond::Vc,
            Cond::Vc => Cond::Vs,
            Cond::Hi => Cond::Ls,
            Cond::Ls => Cond::Hi,
            Cond::Ge => Cond::Lt,
            Cond::Lt => Cond::Ge,
            Cond::Gt => Cond::Le,
            Cond::Le => Cond::Gt,
        }
    }
}

/// Symbolic label inside an [`AArch64Buf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(pub u32);

#[derive(Debug, Clone, Copy)]
enum FixupKind {
    /// `B` / `BL`: signed 26-bit instruction offset (`imm26` at bits 0..26).
    Branch26,
    /// `B.cond` / `CBZ` / `CBNZ`: signed 19-bit instruction offset (`imm19` at bits 5..24).
    Branch19,
    /// `ADRP Xd, page` + `ADD Xd, Xd, #page_off`: signed 21-bit page delta (±4 GiB).
    AdrpAdd,
}

#[derive(Debug, Clone, Copy)]
struct Fixup {
    /// Word index inside `words`.
    word_idx: usize,
    target: Label,
    kind: FixupKind,
}

/// Streaming AArch64 machine-code buffer with local/function label resolution and rodata pool.
#[derive(Debug, Default)]
pub struct AArch64Buf {
    words: Vec<u32>,
    next_label: u32,
    labels: FxHashMap<Label, usize>,
    fixups: Vec<Fixup>,
    /// Read-only data appended immediately after `.text` (16-byte aligned), each tagged with a
    /// `Label` and the byte offset inside the blob where the label points (`0` for raw data, `16`
    /// for static heap objects whose RC header precedes the payload).
    rodata: Vec<(Label, Vec<u8>, usize)>,
}

impl AArch64Buf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_label(&mut self) -> Label {
        let id = Label(self.next_label);
        self.next_label += 1;
        id
    }

    pub fn bind(&mut self, label: Label) {
        let byte_off = self.words.len() * 4;
        let prev = self.labels.insert(label, byte_off);
        debug_assert!(prev.is_none(), "label {label:?} bound twice");
    }

    /// Registers a read-only byte blob that will be placed directly after `.text` and addressable
    /// via [`Self::adr`].
    pub fn add_rodata(&mut self, bytes: Vec<u8>) -> Label {
        let label = self.new_label();
        self.rodata.push((label, bytes, 0));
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
        let mut bytes = Vec::with_capacity(16 + payload.len());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&aux.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&payload);
        self.rodata.push((label, bytes, 16));
        label
    }

    pub fn cur_offset(&self) -> usize {
        self.words.len() * 4
    }

    #[inline]
    pub fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    // ---- Integer ALU (64-bit `X` and 32-bit `W`) ----

    pub fn mov_reg(&mut self, rd: u32, rm: u32) {
        // ORR Xd, XZR, Xm
        self.emit(0xAA00_03E0 | ((rm & 31) << 16) | (rd & 31));
    }

    pub fn mov_sp_to_reg(&mut self, rd: u32) {
        // ADD Xd, SP, #0
        self.add_imm64(rd, 31, 0);
    }

    pub fn mov_reg_to_sp(&mut self, rn: u32) {
        // ADD SP, Xn, #0
        self.add_imm64(31, rn, 0);
    }

    pub fn add_imm(&mut self, is64: bool, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn sub_imm(&mut self, is64: bool, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x5100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn add_imm64(&mut self, rd: u32, rn: u32, imm12: u32) {
        self.add_imm(true, rd, rn, imm12);
    }

    pub fn sub_imm64(&mut self, rd: u32, rn: u32, imm12: u32) {
        self.sub_imm(true, rd, rn, imm12);
    }

    /// `ADD rd, rn, #(imm12 << 12)` (for stack frames and offsets >= 4 KiB).
    pub fn add_imm_lsl12(&mut self, is64: bool, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1140_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `SUB rd, rn, #(imm12 << 12)` (for stack frames and offsets >= 4 KiB).
    pub fn sub_imm_lsl12(&mut self, is64: bool, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x5140_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn add_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x0B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `ADD rd, rn, rm, LSL #shift` (32-bit or 64-bit shifted-register add).
    pub fn add_reg_lsl(&mut self, is64: bool, rd: u32, rn: u32, rm: u32, shift: u32) {
        debug_assert!(shift < if is64 { 64 } else { 32 });
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(
            sf | 0x0B00_0000
                | ((rm & 31) << 16)
                | ((shift & 63) << 10)
                | ((rn & 31) << 5)
                | (rd & 31),
        );
    }

    pub fn sub_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x4B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `SUB rd, rn, rm, LSL #shift` (32-bit or 64-bit shifted-register sub).
    pub fn sub_reg_lsl(&mut self, is64: bool, rd: u32, rn: u32, rm: u32, shift: u32) {
        debug_assert!(shift < if is64 { 64 } else { 32 });
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(
            sf | 0x4B00_0000
                | ((rm & 31) << 16)
                | ((shift & 63) << 10)
                | ((rn & 31) << 5)
                | (rd & 31),
        );
    }

    pub fn neg_reg(&mut self, is64: bool, rd: u32, rm: u32) {
        // SUB rd, ZR, rm
        self.sub_reg(is64, rd, 31, rm);
    }

    pub fn mul_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        // MADD rd, rn, rm, ZR
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1B00_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `MADD rd, rn, rm, ra` (`rd = ra + rn * rm`).
    pub fn madd_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32, ra: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(
            sf | 0x1B00_0000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31),
        );
    }

    pub fn msub_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32, ra: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(
            sf | 0x1B00_8000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31),
        );
    }

    pub fn sdiv_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1AC0_0C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn udiv_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1AC0_0800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn and_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x0A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn orr_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x2A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn eor_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x4A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn mvn_reg(&mut self, is64: bool, rd: u32, rm: u32) {
        // ORN rd, ZR, rm
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x2A20_03E0 | ((rm & 31) << 16) | (rd & 31));
    }

    pub fn lslv_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1AC0_2000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn lsrv_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1AC0_2400 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn asrv_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1AC0_2800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `SMULL Xd, Wn, Wm` (`SMADDL Xd, Wn, Wm, XZR`: signed 32x32->64 multiply).
    pub fn smull_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9B20_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `UMULH Xd, Xn, Xm` (high 64 bits of unsigned 64x64->128 multiply).
    pub fn umulh(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9BC0_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `ADDS Rd, Rn, Rm` (sets NZCV flags including unsigned carry `C`).
    pub fn adds_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x2B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `ADC Rd, Rn, Rm` (`Rd = Rn + Rm + C`).
    pub fn adc_reg(&mut self, is64: bool, rd: u32, rn: u32, rm: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `SUBS Rd, Rn, #imm12` (sets NZCV flags).
    pub fn subs_imm(&mut self, is64: bool, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x7100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `RBIT Rd, Rn` (reverses all bits).
    pub fn rbit(&mut self, is64: bool, rd: u32, rn: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x5AC0_0000 | ((rn & 31) << 5) | (rd & 31));
    }

    /// `CLZ Rd, Rn` (counts leading zero bits).
    pub fn clz(&mut self, is64: bool, rd: u32, rn: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x5AC0_1000 | ((rn & 31) << 5) | (rd & 31));
    }

    /// `ASR Xd, Xn, #shift` (`SBFM Xd, Xn, #shift, #63`, `0..=63`).
    pub fn asr_imm64(&mut self, rd: u32, rn: u32, shift: u32) {
        debug_assert!(shift < 64);
        self.emit(0x9340_FC00 | ((shift & 63) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `LSR Xd, Xn, #shift` (`UBFM Xd, Xn, #shift, #63`, `0..=63`).
    pub fn lsr_imm64(&mut self, rd: u32, rn: u32, shift: u32) {
        debug_assert!(shift < 64);
        self.emit(0xD340_FC00 | ((shift & 63) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `LSL Xd, Xn, #shift` (`UBFM Xd, Xn, #(64-shift), #(63-shift)`, `1..=63`).
    pub fn lsl_imm64(&mut self, rd: u32, rn: u32, shift: u32) {
        debug_assert!((1..=63).contains(&shift));
        let immr = (64 - shift) & 63;
        let imms = (63 - shift) & 63;
        self.emit(0xD340_0000 | (immr << 16) | (imms << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `LSL Wd, Wn, #shift` (`UBFM Wd, Wn, #(32-shift), #(31-shift)`, `1..=31`).
    pub fn lsl_imm32(&mut self, rd: u32, rn: u32, shift: u32) {
        debug_assert!((1..=31).contains(&shift));
        let immr = (32 - shift) & 31;
        let imms = (31 - shift) & 31;
        self.emit(0x5300_0000 | (immr << 16) | (imms << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn sxtw(&mut self, rd: u32, rn: u32) {
        // SBFM Xd, Xn, #0, #31
        self.emit(0x9340_7C00 | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn uxtw(&mut self, rd: u32, rn: u32) {
        // ORR Wd, WZR, Wn (zero-extends 32-bit into 64-bit Xd)
        self.emit(0x2A00_03E0 | ((rn & 31) << 16) | (rd & 31));
    }

    pub fn and_u8_mask(&mut self, rd: u32, rn: u32) {
        // AND Wd, Wn, #0xFF (N=0, immr=0, imms=7)
        self.emit(0x1200_1C00 | ((rn & 31) << 5) | (rd & 31));
    }

    /// `AND Wd, Wn, #((1<<bits)-1)` (32-bit, `1..=31`) or `AND Xd, Xn, #((1<<bits)-1)` (64-bit, `1..=63`).
    pub fn and_low_bits_mask(&mut self, is64: bool, rd: u32, rn: u32, bits: u32) {
        debug_assert!((1..=(if is64 { 63 } else { 31 })).contains(&bits));
        let base = if is64 { 0x9240_0000 } else { 0x1200_0000 };
        self.emit(base | ((bits - 1) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `AND Xd, Xn, #-8` (clears low 3 bits for 8-byte alignment: N=1, immr=61, imms=60).
    pub fn and_align8(&mut self, rd: u32, rn: u32) {
        self.emit(0x927D_F000 | ((rn & 31) << 5) | (rd & 31));
    }

    /// `AND Xd, Xn, #-16` (clears low 4 bits for 16-byte alignment: N=1, immr=60, imms=59).
    pub fn and_align16(&mut self, rd: u32, rn: u32) {
        self.emit(0x927C_EC00 | ((rn & 31) << 5) | (rd & 31));
    }

    pub fn cmp_reg(&mut self, is64: bool, rn: u32, rm: u32) {
        // SUBS ZR, rn, rm
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x6B00_001F | ((rm & 31) << 16) | ((rn & 31) << 5));
    }

    pub fn cmp_imm(&mut self, is64: bool, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x7100_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5));
    }

    pub fn cset(&mut self, rd: u32, cond: Cond) {
        // CSINC Wd, WZR, WZR, invert(cond)
        let inv = (cond as u32) ^ 1;
        self.emit(0x1A9F_07E0 | (inv << 12) | (rd & 31));
    }

    pub fn csel(&mut self, is64: bool, rd: u32, rn: u32, rm: u32, cond: Cond) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(
            sf | 0x1A80_0000
                | ((rm & 31) << 16)
                | ((cond as u32) << 12)
                | ((rn & 31) << 5)
                | (rd & 31),
        );
    }

    // ---- Immediates (MOVZ / MOVK / MOVN) ----

    pub fn movz(&mut self, rd: u32, imm16: u16, hw: u32) {
        debug_assert!(hw < 4);
        self.emit(0xD280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }

    pub fn movk(&mut self, rd: u32, imm16: u16, hw: u32) {
        debug_assert!(hw < 4);
        self.emit(0xF280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }

    pub fn movn(&mut self, rd: u32, imm16: u16, hw: u32) {
        debug_assert!(hw < 4);
        self.emit(0x9280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }

    /// Loads any 64-bit constant into `Xd` using the fewest `MOVZ`/`MOVN`/`MOVK` instructions.
    pub fn load_imm64(&mut self, rd: u32, val: u64) {
        if val <= 0xFFFF {
            self.movz(rd, val as u16, 0);
            return;
        }
        let inv = !val;
        if inv <= 0xFFFF {
            self.movn(rd, inv as u16, 0);
            return;
        }
        let mut first = true;
        for hw in 0..4u32 {
            let chunk = ((val >> (hw * 16)) & 0xFFFF) as u16;
            if chunk != 0 || (hw == 0 && val == 0) {
                if first {
                    self.movz(rd, chunk, hw);
                    first = false;
                } else {
                    self.movk(rd, chunk, hw);
                }
            }
        }
    }

    // ---- Memory Load/Store ----

    /// `STP Xt1, Xt2, [Xn, #imm7*8]!` (pre-index signed 7-bit scaled by 8, e.g. `-16`).
    pub fn stp_pre(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 8 == 0);
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        self.emit(0xA980_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
    }

    /// `LDP Xt1, Xt2, [Xn], #imm7*8` (post-index signed 7-bit scaled by 8, e.g. `16`).
    pub fn ldp_post(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 8 == 0);
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        self.emit(0xA8C0_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
    }

    /// `STP Dt1, Dt2, [Xn, #imm7*8]!` (pre-index FP64 callee-save push).
    pub fn stp_d_pre(&mut self, dt1: u32, dt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 8 == 0);
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        self.emit(0x6D80_0000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt1 & 31));
    }

    /// `LDP Dt1, Dt2, [Xn], #imm7*8` (post-index FP64 callee-save pop).
    pub fn ldp_d_post(&mut self, dt1: u32, dt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 8 == 0);
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        self.emit(0x6CC0_0000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt1 & 31));
    }

    /// `STR Xt, [Xn, #uimm12*8]` (unsigned offset, 0..32760).
    pub fn str_uoff64(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off.is_multiple_of(8) && (byte_off / 8) < 4096);
        let imm12 = byte_off / 8;
        self.emit(0xF900_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `LDR Xt, [Xn, #uimm12*8]` (unsigned offset, 0..32760).
    pub fn ldr_uoff64(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off.is_multiple_of(8) && (byte_off / 8) < 4096);
        let imm12 = byte_off / 8;
        self.emit(0xF940_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `STUR Xt, [Xn, #simm9]` (signed byte offset `-256..255`).
    pub fn stur64(&mut self, rt: u32, rn: u32, byte_off: i32) {
        debug_assert!((-256..=255).contains(&byte_off));
        let imm9 = (byte_off as u32) & 0x1FF;
        self.emit(0xF800_0000 | (imm9 << 12) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `LDUR Xt, [Xn, #simm9]` (signed byte offset `-256..255`).
    pub fn ldur64(&mut self, rt: u32, rn: u32, byte_off: i32) {
        debug_assert!((-256..=255).contains(&byte_off));
        let imm9 = (byte_off as u32) & 0x1FF;
        self.emit(0xF840_0000 | (imm9 << 12) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `STUR Wt, [Xn, #simm9]` (32-bit store, signed byte offset `-256..255`).
    pub fn stur32(&mut self, rt: u32, rn: u32, byte_off: i32) {
        debug_assert!((-256..=255).contains(&byte_off));
        let imm9 = (byte_off as u32) & 0x1FF;
        self.emit(0xB800_0000 | (imm9 << 12) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `LDUR Wt, [Xn, #simm9]` (32-bit zero-extending load, signed byte offset `-256..255`).
    pub fn ldur32(&mut self, rt: u32, rn: u32, byte_off: i32) {
        debug_assert!((-256..=255).contains(&byte_off));
        let imm9 = (byte_off as u32) & 0x1FF;
        self.emit(0xB840_0000 | (imm9 << 12) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `STRB Wt, [Xn, #uimm12]`.
    pub fn strb_uoff(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off < 4096);
        self.emit(0x3900_0000 | (byte_off << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `LDRB Wt, [Xn, #uimm12]`.
    pub fn ldrb_uoff(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off < 4096);
        self.emit(0x3940_0000 | (byte_off << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `STR Wt, [Xn, #uimm12*4]` (32-bit unsigned-offset store, 0..16380).
    pub fn str_uoff32(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off.is_multiple_of(4) && (byte_off / 4) < 4096);
        let imm12 = byte_off / 4;
        self.emit(0xB900_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `LDR Wt, [Xn, #uimm12*4]` (32-bit unsigned-offset zero-extending load, 0..16380).
    pub fn ldr_uoff32(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off.is_multiple_of(4) && (byte_off / 4) < 4096);
        let imm12 = byte_off / 4;
        self.emit(0xB940_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `STR St, [Xn, #uimm12*4]` (32-bit FP32 unsigned-offset store, 0..16380).
    pub fn str_s_uoff(&mut self, st: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off.is_multiple_of(4) && (byte_off / 4) < 4096);
        let imm12 = byte_off / 4;
        self.emit(0xBD00_0000 | (imm12 << 10) | ((rn & 31) << 5) | (st & 31));
    }

    /// `LDR St, [Xn, #uimm12*4]` (32-bit FP32 unsigned-offset load, 0..16380).
    pub fn ldr_s_uoff(&mut self, st: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off.is_multiple_of(4) && (byte_off / 4) < 4096);
        let imm12 = byte_off / 4;
        self.emit(0xBD40_0000 | (imm12 << 10) | ((rn & 31) << 5) | (st & 31));
    }

    /// `STRB Wt, [Xn, Xm]`.
    pub fn strb_reg(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0x3820_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `LDRB Wt, [Xn, Xm]`.
    pub fn ldrb_reg(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0x3860_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `LDR Xt, [Xn, Xm, LSL #3]` (64-bit word indexed load).
    pub fn ldr_reg_lsl3(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0xF860_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `STR Xt, [Xn, Xm, LSL #3]` (64-bit word indexed store).
    pub fn str_reg_lsl3(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0xF820_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `LDR Dt, [Xn, Xm, LSL #3]` (direct 64-bit FP indexed load, zero GPR->FPR fmov!).
    pub fn ldr_d_reg_lsl3(&mut self, dt: u32, rn: u32, rm: u32) {
        self.emit(0xFC60_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (dt & 31));
    }

    /// `LDR Dt, [Xn, #uimm12*8]` (unsigned offset FP64 load, 0..32760).
    pub fn ldr_d_uoff(&mut self, dt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off.is_multiple_of(8) && (byte_off / 8) < 4096);
        let imm12 = byte_off / 8;
        self.emit(0xFD40_0000 | (imm12 << 10) | ((rn & 31) << 5) | (dt & 31));
    }

    /// `LDRH Wt, [Xn, Xm, LSL #1]` (16-bit halfword indexed load for Base-100 digit LUT).
    pub fn ldrh_reg_lsl1(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0x7860_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `STRH Wt, [Xn, Xm]` (unscaled 16-bit halfword store).
    pub fn strh_reg(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0x7820_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `STRH Wt, [Xn, #uimm12*2]` (unsigned-offset 16-bit halfword store).
    pub fn strh_uoff(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off.is_multiple_of(2) && (byte_off / 2) < 4096);
        let imm12 = byte_off / 2;
        self.emit(0x7900_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `FMOV Dd, Dn` (FP64 register-to-register move).
    pub fn fmov_d(&mut self, dd: u32, dn: u32) {
        self.emit(0x1E60_4000 | ((dn & 31) << 5) | (dd & 31));
    }

    /// `FMADD Dd, Dn, Dm, Da` (`Dd = Da + Dn * Dm`, single-rounding fused multiply-add).
    pub fn fmadd_d(&mut self, dd: u32, dn: u32, dm: u32, da: u32) {
        self.emit(
            0x1F40_0000 | ((dm & 31) << 16) | ((da & 31) << 10) | ((dn & 31) << 5) | (dd & 31),
        );
    }

    // ---- Scalar Float64 (D registers) ----

    /// `FMOV Dd, Xn` (bit-preserving GPR -> FPR).
    pub fn fmov_d_from_x(&mut self, dd: u32, xn: u32) {
        self.emit(0x9E67_0000 | ((xn & 31) << 5) | (dd & 31));
    }

    /// `FMOV Xd, Dn` (bit-preserving FPR -> GPR).
    pub fn fmov_x_from_d(&mut self, xd: u32, dn: u32) {
        self.emit(0x9E66_0000 | ((dn & 31) << 5) | (xd & 31));
    }

    /// `FMOV Sd, Wn` (bit-preserving GPR32 -> FP32).
    pub fn fmov_s_from_w(&mut self, sd: u32, wn: u32) {
        self.emit(0x1E27_0000 | ((wn & 31) << 5) | (sd & 31));
    }

    /// `FMOV Wd, Sn` (bit-preserving FP32 -> GPR32).
    pub fn fmov_w_from_s(&mut self, wd: u32, sn: u32) {
        self.emit(0x1E26_0000 | ((sn & 31) << 5) | (wd & 31));
    }

    /// `FCVT Sd, Dn` (IEEE 754 binary64 -> binary32 conversion).
    pub fn fcvt_s_from_d(&mut self, sd: u32, dn: u32) {
        self.emit(0x1E62_4000 | ((dn & 31) << 5) | (sd & 31));
    }

    /// `FCVT Dd, Sn` (IEEE 754 binary32 -> binary64 conversion).
    pub fn fcvt_d_from_s(&mut self, dd: u32, sn: u32) {
        self.emit(0x1E22_C000 | ((sn & 31) << 5) | (dd & 31));
    }

    pub fn fadd_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1E60_2800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fsub_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1E60_3800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fmul_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1E60_0800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fdiv_d(&mut self, dd: u32, dn: u32, dm: u32) {
        self.emit(0x1E60_1800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fneg_d(&mut self, dd: u32, dn: u32) {
        self.emit(0x1E61_4000 | ((dn & 31) << 5) | (dd & 31));
    }

    pub fn fcmp_d(&mut self, dn: u32, dm: u32) {
        self.emit(0x1E60_2000 | ((dm & 31) << 16) | ((dn & 31) << 5));
    }

    /// `FCSEL Dd, Dn, Dm, cond` (branchless FP64 conditional select).
    pub fn fcsel_d(&mut self, dd: u32, dn: u32, dm: u32, cond: Cond) {
        self.emit(
            0x1E60_0C00 | ((dm & 31) << 16) | ((cond as u32) << 12) | ((dn & 31) << 5) | (dd & 31),
        );
    }

    // ---- ARMv8.0-A Baseline NEON (Strict IEEE-754 2-lane F64) ----

    /// `LDP Qt1, Qt2, [Xn, #byte_off]` (load pair of 128-bit Q registers, `byte_off` multiple of 16).
    pub fn ldp_q_off(&mut self, qt1: u32, qt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 16 == 0 && (-1024..=1008).contains(&byte_off));
        let imm7 = ((byte_off / 16) as u32) & 0x7F;
        self.emit(0xAD40_0000 | (imm7 << 15) | ((qt2 & 31) << 10) | ((rn & 31) << 5) | (qt1 & 31));
    }

    /// `FMUL Vd.2D, Vn.2D, Vm.2D` (2-lane strict IEEE-754 FP64 multiply; bit-exact vs 2 scalar `fmul`).
    pub fn fmul_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6E60_DC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
    }

    /// `DUP Dd, Vn.D[1]` (`MOV Dd, Vn.D[1]`: extract lane 1 of 2xF64 vector into scalar `Dd`).
    pub fn dup_d_from_v1(&mut self, dd: u32, vn: u32) {
        self.emit(0x5E18_0400 | ((vn & 31) << 5) | (dd & 31));
    }

    /// `SCVTF Dd, Wn` (signed 32-bit int -> f64).
    pub fn scvtf_d_from_w(&mut self, dd: u32, wn: u32) {
        self.emit(0x1E62_0000 | ((wn & 31) << 5) | (dd & 31));
    }

    /// `FCVTZS Xd/Wd, Dn` (truncate toward zero f64 -> i64/i32).
    pub fn fcvtzs_from_d(&mut self, is64: bool, rd: u32, dn: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1E78_0000 | ((dn & 31) << 5) | (rd & 31));
    }

    /// `FCVTMS Xd/Wd, Dn` (floor toward -inf f64 -> i64/i32).
    pub fn fcvtms_from_d(&mut self, is64: bool, rd: u32, dn: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1E70_0000 | ((dn & 31) << 5) | (rd & 31));
    }

    /// `FCVTPS Xd/Wd, Dn` (ceil toward +inf f64 -> i64/i32).
    pub fn fcvtps_from_d(&mut self, is64: bool, rd: u32, dn: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1E68_0000 | ((dn & 31) << 5) | (rd & 31));
    }

    /// `FCVTAS Xd/Wd, Dn` (round ties away from zero f64 -> i64/i32: exact match for `Float.round`!).
    pub fn fcvtas_from_d(&mut self, is64: bool, rd: u32, dn: u32) {
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x1E64_0000 | ((dn & 31) << 5) | (rd & 31));
    }

    /// `FCVTZS Wd, Dn` (truncate toward zero f64 -> i32).
    pub fn fcvtzs_w_from_d(&mut self, wd: u32, dn: u32) {
        self.fcvtzs_from_d(false, wd, dn);
    }

    /// `FCVTMS Wd, Dn` (floor toward -inf f64 -> i32).
    pub fn fcvtms_w_from_d(&mut self, wd: u32, dn: u32) {
        self.fcvtms_from_d(false, wd, dn);
    }

    /// `FCVTPS Wd, Dn` (ceil toward +inf f64 -> i32).
    pub fn fcvtps_w_from_d(&mut self, wd: u32, dn: u32) {
        self.fcvtps_from_d(false, wd, dn);
    }

    /// `FCVTAS Wd, Dn` (round ties away from zero f64 -> i32).
    pub fn fcvtas_w_from_d(&mut self, wd: u32, dn: u32) {
        self.fcvtas_from_d(false, wd, dn);
    }

    // ---- Branches, Calls, PC-relative Addressing, Syscalls ----

    pub fn b(&mut self, target: Label) {
        let word_idx = self.words.len();
        self.emit(0x1400_0000);
        self.fixups.push(Fixup {
            word_idx,
            target,
            kind: FixupKind::Branch26,
        });
    }

    pub fn bl(&mut self, target: Label) {
        let word_idx = self.words.len();
        self.emit(0x9400_0000);
        self.fixups.push(Fixup {
            word_idx,
            target,
            kind: FixupKind::Branch26,
        });
    }

    /// `BLR Xn` (indirect call through register `Xn`).
    pub fn blr(&mut self, rn: u32) {
        self.emit(0xD63F_0000 | ((rn & 31) << 5));
    }

    /// `BR Xn` (indirect branch through register `Xn`).
    pub fn br(&mut self, rn: u32) {
        self.emit(0xD61F_0000 | ((rn & 31) << 5));
    }

    pub fn b_cond(&mut self, cond: Cond, target: Label) {
        let word_idx = self.words.len();
        self.emit(0x5400_0000 | (cond as u32));
        self.fixups.push(Fixup {
            word_idx,
            target,
            kind: FixupKind::Branch19,
        });
    }

    pub fn cbz(&mut self, is64: bool, rt: u32, target: Label) {
        let word_idx = self.words.len();
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x3400_0000 | (rt & 31));
        self.fixups.push(Fixup {
            word_idx,
            target,
            kind: FixupKind::Branch19,
        });
    }

    pub fn cbnz(&mut self, is64: bool, rt: u32, target: Label) {
        let word_idx = self.words.len();
        let sf = if is64 { 0x8000_0000 } else { 0 };
        self.emit(sf | 0x3500_0000 | (rt & 31));
        self.fixups.push(Fixup {
            word_idx,
            target,
            kind: FixupKind::Branch19,
        });
    }

    /// `ADRP Xd, page; ADD Xd, Xd, #page_off` (PC-relative address within ±4 GiB).
    /// Requires the emitted image base address to be 4 KiB-aligned.
    pub fn adr(&mut self, rd: u32, target: Label) {
        let word_idx = self.words.len();
        let r = rd & 31;
        self.emit(0x9000_0000 | r);
        self.emit(0x9100_0000 | (r << 5) | r);
        self.fixups.push(Fixup {
            word_idx,
            target,
            kind: FixupKind::AdrpAdd,
        });
    }

    pub fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    pub fn svc(&mut self, imm16: u16) {
        self.emit(0xD400_0001 | ((imm16 as u32) << 5));
    }

    /// Number of pure instruction bytes emitted so far (excluding appended `.rodata`).
    pub fn code_len(&self) -> usize {
        self.words.len() * 4
    }

    /// Finalizes code + rodata, resolves all branch and ADR fixups, and returns the flat byte image.
    pub fn finish(mut self) -> Result<Vec<u8>, String> {
        // Place rodata right after code words, aligning each blob to a 16-byte boundary so
        // static RC headers (`[ptr - 16]`), 64-bit table loads, and payloads stay aligned.
        let code_len = self.words.len() * 4;
        let mut rodata_bytes = Vec::new();
        for (label, data, label_off) in self.rodata {
            while !(code_len + rodata_bytes.len()).is_multiple_of(16) {
                rodata_bytes.push(0);
            }
            let off = code_len + rodata_bytes.len();
            self.labels.insert(label, off + label_off);
            rodata_bytes.extend_from_slice(&data);
            while !(code_len + rodata_bytes.len()).is_multiple_of(8) {
                rodata_bytes.push(0);
            }
        }

        for fix in self.fixups {
            let target_off = *self
                .labels
                .get(&fix.target)
                .ok_or_else(|| format!("unresolved AArch64 label {:?}", fix.target))?;
            let pc_off = fix.word_idx * 4;
            let delta_bytes = target_off as isize - pc_off as isize;
            match fix.kind {
                FixupKind::Branch26 => {
                    if delta_bytes % 4 != 0 {
                        return Err("unaligned B26 branch target".into());
                    }
                    let imm26 = delta_bytes / 4;
                    if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                        return Err(format!("B26 target out of range: {imm26}"));
                    }
                    self.words[fix.word_idx] |= (imm26 as u32) & 0x03FF_FFFF;
                }
                FixupKind::Branch19 => {
                    if delta_bytes % 4 != 0 {
                        return Err("unaligned B19 branch target".into());
                    }
                    let imm19 = delta_bytes / 4;
                    if !(-(1 << 18)..(1 << 18)).contains(&imm19) {
                        return Err(format!("B19 target out of range: {imm19}"));
                    }
                    self.words[fix.word_idx] |= ((imm19 as u32) & 0x0007_FFFF) << 5;
                }
                FixupKind::AdrpAdd => {
                    let pc_page = (pc_off >> 12) as isize;
                    let target_page = (target_off >> 12) as isize;
                    let delta_pages = target_page - pc_page;
                    if !(-(1 << 20)..(1 << 20)).contains(&delta_pages) {
                        return Err(format!("ADRP target out of range: {delta_pages} pages"));
                    }
                    let u = delta_pages as u32;
                    let immlo = u & 0x3;
                    let immhi = (u >> 2) & 0x7_FFFF;
                    self.words[fix.word_idx] |= (immlo << 29) | (immhi << 5);
                    let page_off = (target_off & 0xFFF) as u32;
                    self.words[fix.word_idx + 1] |= page_off << 10;
                }
            }
        }

        let mut out = Vec::with_capacity(code_len + rodata_bytes.len());
        for w in self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&rodata_bytes);
        Ok(out)
    }
}
