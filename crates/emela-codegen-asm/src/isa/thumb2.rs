//! Direct Thumb-2 (ARMv7E-M, Cortex-M4/M4F) machine-code encoder.
//!
//! Critical encoding rule: 16-bit Thumb instructions are emitted as one little-endian halfword,
//! and 32-bit Thumb-2 instructions are emitted as `hw1` (LE) followed by `hw2` (LE), never as a
//! single 32-bit LE word.

/// ARMv7E-M core registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Reg {
    R0 = 0,
    R1 = 1,
    R2 = 2,
    R3 = 3,
    R4 = 4,
    R5 = 5,
    R6 = 6,
    R7 = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    Sp = 13,
    Lr = 14,
    Pc = 15,
}

impl Reg {
    #[inline]
    pub const fn num(self) -> u16 {
        self as u16
    }

    #[inline]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u16)
    }
}

/// ARM condition codes (bits `[3:0]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Cond {
    Eq = 0x0,
    Ne = 0x1,
    Cs = 0x2,
    Cc = 0x3,
    Mi = 0x4,
    Pl = 0x5,
    Vs = 0x6,
    Vc = 0x7,
    Hi = 0x8,
    Ls = 0x9,
    Ge = 0xA,
    Lt = 0xB,
    Gt = 0xC,
    Le = 0xD,
}

impl Cond {
    #[inline]
    pub const fn invert(self) -> Self {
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

/// Opaque code or rodata label resolved during [`Thumb2Buf::finish`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(pub usize);

/// Relocation entry emitted for `ET_REL` ARM ELF32 object files (`.rel.text`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArmReloc {
    /// Byte offset inside `.text`.
    pub offset: u32,
    /// `R_ARM_THM_MOVW_ABS_NC` (47) or `R_ARM_THM_MOVT_ABS` (48).
    pub r_type: u8,
    /// Symbol table index (1 = `.text` section symbol).
    pub sym_idx: u32,
}

/// ELF32 `R_ARM_THM_MOVW_ABS_NC`.
pub const R_ARM_THM_MOVW_ABS_NC: u8 = 47;
/// ELF32 `R_ARM_THM_MOVT_ABS`.
pub const R_ARM_THM_MOVT_ABS: u8 = 48;

#[derive(Debug, Clone, Copy)]
enum FixupKind {
    Branch,
    BranchCond(Cond),
    Call,
    MovwMovtAbs {
        rd: Reg,
        base_addr: u32,
        is_thumb_fn: bool,
        record_reloc: bool,
    },
}

#[derive(Debug, Clone, Copy)]
struct Fixup {
    pos: usize,
    target: Label,
    kind: FixupKind,
}

/// Two-pass Thumb-2 instruction and inline constant buffer.
#[derive(Debug, Default)]
pub struct Thumb2Buf {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
    relocs: Vec<ArmReloc>,
}

impl Thumb2Buf {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.code.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.code.is_empty()
    }

    pub fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    pub fn bind(&mut self, label: Label) {
        debug_assert!(self.labels[label.0].is_none(), "label bound twice");
        self.labels[label.0] = Some(self.code.len());
    }

    pub fn label_offset(&self, label: Label) -> Option<usize> {
        self.labels[label.0]
    }

    #[inline]
    pub fn emit16(&mut self, hw: u16) {
        self.code.extend_from_slice(&hw.to_le_bytes());
    }

    #[inline]
    pub fn emit32(&mut self, hw1: u16, hw2: u16) {
        self.code.extend_from_slice(&hw1.to_le_bytes());
        self.code.extend_from_slice(&hw2.to_le_bytes());
    }

    pub fn emit_u32(&mut self, word: u32) {
        self.code.extend_from_slice(&word.to_le_bytes());
    }

    pub fn emit_bytes(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    pub fn align4(&mut self) {
        while (self.code.len() & 3) != 0 {
            self.code.push(0);
        }
    }

    pub fn align4_nop(&mut self) {
        if (self.code.len() & 2) != 0 {
            self.nop();
        }
    }

    pub fn patch_u32(&mut self, offset: usize, word: u32) {
        self.code[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }

    // ---- Moves & immediates ----

    /// `MOV Rd, Rm` (16-bit T1, supports `r0..r15`).
    pub fn mov_reg(&mut self, rd: Reg, rm: Reg) {
        let d = rd.num();
        let m = rm.num();
        let hw = 0x4600 | ((d & 8) << 4) | (m << 3) | (d & 7);
        self.emit16(hw);
    }

    /// `MOVW Rd, #imm16` (32-bit T3).
    pub fn movw(&mut self, rd: Reg, imm16: u16) {
        let (hw1, hw2) = encode_movw(rd, imm16);
        self.emit32(hw1, hw2);
    }

    /// `MOVT Rd, #imm16` (32-bit T1).
    pub fn movt(&mut self, rd: Reg, imm16: u16) {
        let (hw1, hw2) = encode_movt(rd, imm16);
        self.emit32(hw1, hw2);
    }

    /// Materializes a 32-bit constant into `rd` using `MOVW` (+ `MOVT` if upper 16 bits != 0).
    pub fn mov_imm32(&mut self, rd: Reg, val: u32) {
        self.movw(rd, val as u16);
        let hi = (val >> 16) as u16;
        if hi != 0 {
            self.movt(rd, hi);
        }
    }

    /// Emits a fixed 8-byte `MOVW` + `MOVT` pair loading `base_addr + target_off | thumb_bit`.
    /// When `record_reloc` is true (`ET_REL`), records `R_ARM_THM_MOVW_ABS_NC` and
    /// `R_ARM_THM_MOVT_ABS` against `.text` section symbol 1.
    pub fn mov_label_addr(
        &mut self,
        rd: Reg,
        target: Label,
        base_addr: u32,
        is_thumb_fn: bool,
        record_reloc: bool,
    ) {
        let pos = self.code.len();
        self.movw(rd, 0);
        self.movt(rd, 0);
        self.fixups.push(Fixup {
            pos,
            target,
            kind: FixupKind::MovwMovtAbs {
                rd,
                base_addr,
                is_thumb_fn,
                record_reloc,
            },
        });
    }

    // ---- 32-bit ALU (supports r0..r12) ----

    pub fn add_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        if rd == Reg::Sp && rn == Reg::Sp {
            let m = rm.num();
            self.emit16(0x4485 | (m << 3));
            return;
        }
        self.emit32(0xEB00 | rn.num(), (rd.num() << 8) | rm.num());
    }

    pub fn adds_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xEB10 | rn.num(), (rd.num() << 8) | rm.num());
    }

    pub fn adc_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xEB40 | rn.num(), (rd.num() << 8) | rm.num());
    }

    pub fn sub_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xEBA0 | rn.num(), (rd.num() << 8) | rm.num());
    }

    pub fn subs_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xEBB0 | rn.num(), (rd.num() << 8) | rm.num());
    }

    pub fn sbc_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xEB60 | rn.num(), (rd.num() << 8) | rm.num());
    }

    /// `RSB.W Rd, Rn, #0` (32-bit negation).
    pub fn rsb_imm0(&mut self, rd: Reg, rn: Reg) {
        self.emit32(0xF1C0 | rn.num(), rd.num() << 8);
    }

    /// `RSBS.W Rd, Rn, #0` (32-bit negation setting flags).
    pub fn rsbs_imm0(&mut self, rd: Reg, rn: Reg) {
        self.emit32(0xF1D0 | rn.num(), rd.num() << 8);
    }

    /// `ADDW Rd, Rn, #imm12` (`0..=4095`).
    pub fn addw(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 <= 0x0FFF);
        let i = (imm12 >> 11) & 1;
        let imm3 = (imm12 >> 8) & 7;
        let imm8 = imm12 & 0xFF;
        self.emit32(
            0xF200 | (i << 10) | rn.num(),
            (imm3 << 12) | (rd.num() << 8) | imm8,
        );
    }

    /// `SUBW Rd, Rn, #imm12` (`0..=4095`).
    pub fn subw(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 <= 0x0FFF);
        let i = (imm12 >> 11) & 1;
        let imm3 = (imm12 >> 8) & 7;
        let imm8 = imm12 & 0xFF;
        self.emit32(
            0xF2A0 | (i << 10) | rn.num(),
            (imm3 << 12) | (rd.num() << 8) | imm8,
        );
    }

    /// `ADD SP, SP, #imm` handling arbitrary frame sizes (uses `R12` when `imm > 4095`).
    pub fn add_sp(&mut self, imm: u32) {
        if imm == 0 {
            return;
        }
        if imm <= 0x0FFF {
            self.addw(Reg::Sp, Reg::Sp, imm as u16);
        } else {
            self.mov_imm32(Reg::R12, imm);
            self.add_reg(Reg::Sp, Reg::Sp, Reg::R12);
        }
    }

    /// `SUB SP, SP, #imm` handling arbitrary frame sizes (uses `R12` when `imm > 4095`).
    pub fn sub_sp(&mut self, imm: u32) {
        if imm == 0 {
            return;
        }
        if imm <= 0x0FFF {
            self.subw(Reg::Sp, Reg::Sp, imm as u16);
        } else {
            self.mov_imm32(Reg::R12, imm);
            self.sub_reg(Reg::Sp, Reg::Sp, Reg::R12);
        }
    }

    pub fn mul(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xFB00 | rn.num(), 0xF000 | (rd.num() << 8) | rm.num());
    }

    pub fn mla(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit32(
            0xFB00 | rn.num(),
            (ra.num() << 12) | (rd.num() << 8) | rm.num(),
        );
    }

    pub fn mls(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit32(
            0xFB00 | rn.num(),
            (ra.num() << 12) | (rd.num() << 8) | 0x0010 | rm.num(),
        );
    }

    pub fn smull(&mut self, rdlo: Reg, rdhi: Reg, rn: Reg, rm: Reg) {
        self.emit32(
            0xFB80 | rn.num(),
            (rdlo.num() << 12) | (rdhi.num() << 8) | rm.num(),
        );
    }

    pub fn umull(&mut self, rdlo: Reg, rdhi: Reg, rn: Reg, rm: Reg) {
        self.emit32(
            0xFBA0 | rn.num(),
            (rdlo.num() << 12) | (rdhi.num() << 8) | rm.num(),
        );
    }

    pub fn sdiv(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xFB90 | rn.num(), 0xF0F0 | (rd.num() << 8) | rm.num());
    }

    pub fn udiv(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xFBB0 | rn.num(), 0xF0F0 | (rd.num() << 8) | rm.num());
    }

    pub fn and_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xEA00 | rn.num(), (rd.num() << 8) | rm.num());
    }

    pub fn orr_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xEA40 | rn.num(), (rd.num() << 8) | rm.num());
    }

    pub fn eor_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xEA80 | rn.num(), (rd.num() << 8) | rm.num());
    }

    pub fn mvn_reg(&mut self, rd: Reg, rm: Reg) {
        self.emit32(0xEA6F, (rd.num() << 8) | rm.num());
    }

    pub fn lsl_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xFA00 | rn.num(), 0xF000 | (rd.num() << 8) | rm.num());
    }

    pub fn lsr_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xFA20 | rn.num(), 0xF000 | (rd.num() << 8) | rm.num());
    }

    pub fn asr_reg(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(0xFA40 | rn.num(), 0xF000 | (rd.num() << 8) | rm.num());
    }

    /// `LSL.W Rd, Rm, #imm5` (`imm5` in `1..=31`).
    pub fn lsl_imm(&mut self, rd: Reg, rm: Reg, imm5: u8) {
        debug_assert!((1..=31).contains(&imm5));
        let imm3 = ((imm5 >> 2) & 7) as u16;
        let imm2 = (imm5 & 3) as u16;
        self.emit32(
            0xEA4F,
            (imm3 << 12) | (rd.num() << 8) | (imm2 << 6) | rm.num(),
        );
    }

    /// `LSR.W Rd, Rm, #imm5` (`imm5` in `1..=31`).
    pub fn lsr_imm(&mut self, rd: Reg, rm: Reg, imm5: u8) {
        debug_assert!((1..=31).contains(&imm5));
        let imm3 = ((imm5 >> 2) & 7) as u16;
        let imm2 = (imm5 & 3) as u16;
        self.emit32(
            0xEA4F,
            (imm3 << 12) | (rd.num() << 8) | (imm2 << 6) | 0x0010 | rm.num(),
        );
    }

    /// `ASR.W Rd, Rm, #imm5` (`imm5` in `1..=31`).
    pub fn asr_imm(&mut self, rd: Reg, rm: Reg, imm5: u8) {
        debug_assert!((1..=31).contains(&imm5));
        let imm3 = ((imm5 >> 2) & 7) as u16;
        let imm2 = (imm5 & 3) as u16;
        self.emit32(
            0xEA4F,
            (imm3 << 12) | (rd.num() << 8) | (imm2 << 6) | 0x0020 | rm.num(),
        );
    }

    pub fn uxtb(&mut self, rd: Reg, rm: Reg) {
        self.emit32(0xFA5F, 0xF080 | (rd.num() << 8) | rm.num());
    }

    pub fn sxtb(&mut self, rd: Reg, rm: Reg) {
        self.emit32(0xFA4F, 0xF080 | (rd.num() << 8) | rm.num());
    }

    pub fn uxth(&mut self, rd: Reg, rm: Reg) {
        self.emit32(0xFA1F, 0xF080 | (rd.num() << 8) | rm.num());
    }

    pub fn sxth(&mut self, rd: Reg, rm: Reg) {
        self.emit32(0xFA0F, 0xF080 | (rd.num() << 8) | rm.num());
    }

    pub fn cmp_reg(&mut self, rn: Reg, rm: Reg) {
        self.emit32(0xEBB0 | rn.num(), 0x0F00 | rm.num());
    }

    pub fn cmp_imm8(&mut self, rn: Reg, imm8: u8) {
        self.emit32(0xF1B0 | rn.num(), 0x0F00 | (imm8 as u16));
    }

    pub fn tst_reg(&mut self, rn: Reg, rm: Reg) {
        self.emit32(0xEA10 | rn.num(), 0x0F00 | rm.num());
    }

    /// `IT <cond>` (16-bit single-instruction If-Then block).
    pub fn it(&mut self, cond: Cond) {
        self.emit16(0xBF00 | ((cond as u16) << 4) | 0x08);
    }

    // ---- Memory & stack ----

    pub fn ldr_imm12(&mut self, rt: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 <= 0x0FFF);
        self.emit32(0xF8D0 | rn.num(), (rt.num() << 12) | imm12);
    }

    pub fn str_imm12(&mut self, rt: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 <= 0x0FFF);
        self.emit32(0xF8C0 | rn.num(), (rt.num() << 12) | imm12);
    }

    pub fn ldr_imm8_neg(&mut self, rt: Reg, rn: Reg, imm8: u8) {
        self.emit32(0xF850 | rn.num(), (rt.num() << 12) | 0x0C00 | (imm8 as u16));
    }

    pub fn str_imm8_neg(&mut self, rt: Reg, rn: Reg, imm8: u8) {
        self.emit32(0xF840 | rn.num(), (rt.num() << 12) | 0x0C00 | (imm8 as u16));
    }

    pub fn ldrb_imm12(&mut self, rt: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 <= 0x0FFF);
        self.emit32(0xF890 | rn.num(), (rt.num() << 12) | imm12);
    }

    pub fn strb_imm12(&mut self, rt: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 <= 0x0FFF);
        self.emit32(0xF880 | rn.num(), (rt.num() << 12) | imm12);
    }

    pub fn ldr_reg_lsl(&mut self, rt: Reg, rn: Reg, rm: Reg, shift2: u8) {
        debug_assert!(shift2 <= 3);
        self.emit32(
            0xF850 | rn.num(),
            (rt.num() << 12) | ((shift2 as u16) << 4) | rm.num(),
        );
    }

    pub fn str_reg_lsl(&mut self, rt: Reg, rn: Reg, rm: Reg, shift2: u8) {
        debug_assert!(shift2 <= 3);
        self.emit32(
            0xF840 | rn.num(),
            (rt.num() << 12) | ((shift2 as u16) << 4) | rm.num(),
        );
    }

    /// `PUSH.W {reglist}` (or `STR.W Rt, [SP, #-4]!` when `reglist` has 1 bit).
    pub fn push(&mut self, reglist: u16) {
        debug_assert_ne!(reglist, 0);
        if reglist.count_ones() == 1 {
            let rt = reglist.trailing_zeros() as u16;
            self.emit32(0xF84D, (rt << 12) | 0x0D04);
        } else {
            self.emit32(0xE92D, reglist);
        }
    }

    /// `POP.W {reglist}` (or `LDR.W Rt, [SP], #4` when `reglist` has 1 bit).
    pub fn pop(&mut self, reglist: u16) {
        debug_assert_ne!(reglist, 0);
        if reglist.count_ones() == 1 {
            let rt = reglist.trailing_zeros() as u16;
            self.emit32(0xF85D, (rt << 12) | 0x0B04);
        } else {
            self.emit32(0xE8BD, reglist);
        }
    }

    // ---- Control flow & system ----

    pub fn b(&mut self, target: Label) {
        let pos = self.code.len();
        self.emit32(0xF000, 0x9000);
        self.fixups.push(Fixup {
            pos,
            target,
            kind: FixupKind::Branch,
        });
    }

    pub fn b_cond(&mut self, cond: Cond, target: Label) {
        let pos = self.code.len();
        self.emit32(0xF000 | ((cond as u16) << 6), 0x8000);
        self.fixups.push(Fixup {
            pos,
            target,
            kind: FixupKind::BranchCond(cond),
        });
    }

    pub fn bl(&mut self, target: Label) {
        let pos = self.code.len();
        self.emit32(0xF000, 0xD000);
        self.fixups.push(Fixup {
            pos,
            target,
            kind: FixupKind::Call,
        });
    }

    pub fn bx(&mut self, rm: Reg) {
        self.emit16(0x4700 | (rm.num() << 3));
    }

    pub fn blx(&mut self, rm: Reg) {
        self.emit16(0x4780 | (rm.num() << 3));
    }

    pub fn nop(&mut self) {
        self.emit16(0xBF00);
    }

    pub fn wfi(&mut self) {
        self.emit16(0xBF30);
    }

    pub fn bkpt(&mut self, imm8: u8) {
        self.emit16(0xBE00 | (imm8 as u16));
    }

    /// Resolves all label fixups and returns `(code_bytes, relocs)`.
    pub fn finish(&mut self) -> Result<(Vec<u8>, Vec<ArmReloc>), String> {
        let mut out = std::mem::take(&mut self.code);
        let mut relocs = std::mem::take(&mut self.relocs);
        for f in &self.fixups {
            let target_off = self.labels[f.target.0]
                .ok_or_else(|| format!("unbound Thumb-2 label {}", f.target.0))?;
            match f.kind {
                FixupKind::Branch => {
                    let imm = target_off as i64 - (f.pos as i64 + 4);
                    let (hw1, hw2) = encode_b_t4(imm, false)?;
                    write_hw32(&mut out, f.pos, hw1, hw2);
                }
                FixupKind::Call => {
                    let imm = target_off as i64 - (f.pos as i64 + 4);
                    let (hw1, hw2) = encode_b_t4(imm, true)?;
                    write_hw32(&mut out, f.pos, hw1, hw2);
                }
                FixupKind::BranchCond(cond) => {
                    let imm = target_off as i64 - (f.pos as i64 + 4);
                    let (hw1, hw2) = encode_b_cond_t3(cond, imm)?;
                    write_hw32(&mut out, f.pos, hw1, hw2);
                }
                FixupKind::MovwMovtAbs {
                    rd,
                    base_addr,
                    is_thumb_fn,
                    record_reloc,
                } => {
                    let val = base_addr.wrapping_add(target_off as u32) | u32::from(is_thumb_fn);
                    let (w1, w2) = encode_movw(rd, val as u16);
                    let (t1, t2) = encode_movt(rd, (val >> 16) as u16);
                    write_hw32(&mut out, f.pos, w1, w2);
                    write_hw32(&mut out, f.pos + 4, t1, t2);
                    if record_reloc {
                        relocs.push(ArmReloc {
                            offset: f.pos as u32,
                            r_type: R_ARM_THM_MOVW_ABS_NC,
                            sym_idx: 1,
                        });
                        relocs.push(ArmReloc {
                            offset: (f.pos + 4) as u32,
                            r_type: R_ARM_THM_MOVT_ABS,
                            sym_idx: 1,
                        });
                    }
                }
            }
        }
        Ok((out, relocs))
    }
}

#[inline]
fn write_hw32(out: &mut [u8], pos: usize, hw1: u16, hw2: u16) {
    out[pos..pos + 2].copy_from_slice(&hw1.to_le_bytes());
    out[pos + 2..pos + 4].copy_from_slice(&hw2.to_le_bytes());
}

#[inline]
fn encode_movw(rd: Reg, imm16: u16) -> (u16, u16) {
    let imm4 = (imm16 >> 12) & 0xF;
    let i = (imm16 >> 11) & 1;
    let imm3 = (imm16 >> 8) & 0x7;
    let imm8 = imm16 & 0xFF;
    (
        0xF240 | (i << 10) | imm4,
        (imm3 << 12) | (rd.num() << 8) | imm8,
    )
}

#[inline]
fn encode_movt(rd: Reg, imm16: u16) -> (u16, u16) {
    let imm4 = (imm16 >> 12) & 0xF;
    let i = (imm16 >> 11) & 1;
    let imm3 = (imm16 >> 8) & 0x7;
    let imm8 = imm16 & 0xFF;
    (
        0xF2C0 | (i << 10) | imm4,
        (imm3 << 12) | (rd.num() << 8) | imm8,
    )
}

fn encode_b_t4(imm: i64, is_call: bool) -> Result<(u16, u16), String> {
    if (imm & 1) != 0 || !(-(1 << 24)..=(1 << 24) - 2).contains(&imm) {
        return Err(format!("Thumb-2 B/BL offset out of range: {imm}"));
    }
    let u = imm as u32;
    let s = ((u >> 24) & 1) as u16;
    let i1 = ((u >> 23) & 1) as u16;
    let i2 = ((u >> 22) & 1) as u16;
    let j1 = (!(i1 ^ s)) & 1;
    let j2 = (!(i2 ^ s)) & 1;
    let imm10 = ((u >> 12) & 0x3FF) as u16;
    let imm11 = ((u >> 1) & 0x7FF) as u16;
    let hw1 = 0xF000 | (s << 10) | imm10;
    let base2 = if is_call { 0xD000 } else { 0x9000 };
    let hw2 = base2 | (j1 << 13) | (j2 << 11) | imm11;
    Ok((hw1, hw2))
}

fn encode_b_cond_t3(cond: Cond, imm: i64) -> Result<(u16, u16), String> {
    if (imm & 1) != 0 || !(-(1 << 20)..=(1 << 20) - 2).contains(&imm) {
        return Err(format!("Thumb-2 B.<cond> offset out of range: {imm}"));
    }
    let u = imm as u32;
    let s = ((u >> 20) & 1) as u16;
    let j2 = ((u >> 19) & 1) as u16;
    let j1 = ((u >> 18) & 1) as u16;
    let imm6 = ((u >> 12) & 0x3F) as u16;
    let imm11 = ((u >> 1) & 0x7FF) as u16;
    let hw1 = 0xF000 | (s << 10) | ((cond as u16) << 6) | imm6;
    let hw2 = 0x8000 | (j1 << 13) | (j2 << 11) | imm11;
    Ok((hw1, hw2))
}
