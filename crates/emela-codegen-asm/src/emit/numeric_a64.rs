//! AArch64 numeric builtins and the shared integer-only number parser.
//! Both targets emit straight-line instructions and local branches through their own encoders.

use emela_core::Builtin;
use emela_lir::{Function, Operand, VarId};

use super::{AArch64Emitter, FnCtx};
use crate::isa::aarch64::{AArch64Buf, Cond, Label};
use Test::{Above, Below, Equal, Less, NotEqual};

impl AArch64Emitter<'_> {
    pub(super) fn emit_numeric_runtime_helpers(&mut self, option_none: Label) {
        if !self.numeric_needs.any() {
            return;
        }
        let some = self.buf.new_label();
        let none = self.buf.new_label();
        if self.numeric_needs.int_parse {
            self.buf.bind(self.int_parse_helper);
            self.buf.integer(true, none);
            self.buf.b(some);
        }
        if self.numeric_needs.uint_parse {
            self.buf.bind(self.uint_parse_helper);
            self.buf.integer(false, none);
            self.buf.b(some);
        }
        if self.numeric_needs.float_parse {
            self.buf.bind(self.float_parse_helper);
            self.buf.sub_imm64(31, 31, FLOAT_FRAME);
            self.buf.mov_sp_to_reg(4);
            let invalid = self.buf.new_label();
            self.buf.float(invalid);
            self.buf.add_imm64(31, 31, FLOAT_FRAME);
            self.buf.b(some);
            self.buf.bind(invalid);
            self.buf.add_imm64(31, 31, FLOAT_FRAME);
        }
        self.buf.bind(none);
        self.buf.adr(0, option_none);
        self.buf.ret();
        self.buf.bind(some);
        self.numeric_some();
        self.buf.ret();
    }

    fn numeric_some(&mut self) {
        self.buf.stp_pre(0, 30, 31, -16);
        self.buf.movz(0, 16, 0);
        self.buf.movz(1, 0, 0);
        self.buf.bl(self.alloc_rc_helper);
        self.buf.ldp_post(1, 30, 31, 16);
        self.buf.str_uoff64(31, 0, 0);
        self.buf.str_uoff64(1, 0, 8);
    }

    pub(super) fn emit_numeric_builtin(
        &mut self,
        _f: &Function,
        ctx: &FnCtx,
        dst: Option<VarId>,
        op: Builtin,
        args: &[Operand],
    ) {
        let Some(d) = dst else { return };
        self.load_operand(ctx, &args[0], 0);
        if op == Builtin::FloatParse {
            self.buf.bl(self.float_parse_helper);
        } else if op == Builtin::IntParse {
            self.buf.bl(self.int_parse_helper);
        } else if let Some(max) = unsigned_limit(op) {
            self.buf.load_imm64(1, max);
            self.buf.bl(self.uint_parse_helper);
        } else {
            if let Some(rhs) = args.get(1) {
                self.load_operand(ctx, rhs, 1);
            }
            let none = self.buf.new_label();
            let done = self.buf.new_label();
            self.buf.checked(op, none);
            self.numeric_some();
            self.buf.b(done);
            self.buf.bind(none);
            let label = self.intern_static_ctor(1);
            self.buf.adr(0, label);
            self.buf.bind(done);
        }
        self.store_var(ctx, d, 0);
    }
}

pub(super) fn unsigned_limit(op: Builtin) -> Option<u64> {
    if op == Builtin::UInt8Parse {
        Some(255)
    } else if op == Builtin::UIntParse {
        Some(u32::MAX.into())
    } else if op == Builtin::UInt64Parse {
        Some(u64::MAX)
    } else {
        None
    }
}

#[derive(Clone, Copy)]
pub(super) enum Test {
    Equal,
    NotEqual,
    Below,
    Above,
    Less,
}

impl From<Test> for Cond {
    fn from(value: Test) -> Self {
        match value {
            Equal => Self::Eq,
            NotEqual => Self::Ne,
            Below => Self::Cc,
            Above => Self::Hi,
            Less => Self::Lt,
        }
    }
}

impl NumericAsm for AArch64Buf {
    type R = u32;
    type L = Label;
    const REGS: [u32; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    fn label(&mut self) -> Label {
        self.new_label()
    }
    fn mark(&mut self, l: Label) {
        self.bind(l);
    }
    fn jump(&mut self, l: Label) {
        self.b(l);
    }
    fn branch(&mut self, a: u32, b: u32, t: Test, l: Label) {
        self.cmp_reg(true, a, b);
        self.b_cond(t.into(), l);
    }
    fn branch_i(&mut self, a: u32, b: u32, t: Test, l: Label) {
        self.cmp_imm(true, a, b);
        self.b_cond(t.into(), l);
    }
    fn imm(&mut self, r: u32, v: u64) {
        self.load_imm64(r, v);
    }
    fn copy(&mut self, d: u32, s: u32) {
        self.mov_reg(d, s);
    }
    fn extend(&mut self, r: u32) {
        self.sxtw(r, r);
    }
    fn low(&mut self, r: u32) {
        self.uxtw(r, r);
    }
    fn add(&mut self, d: u32, r: u32) {
        self.add_reg(true, d, d, r);
    }
    fn sub(&mut self, d: u32, r: u32) {
        self.sub_reg(true, d, d, r);
    }
    fn negate(&mut self, r: u32) {
        self.neg_reg(true, r, r);
    }
    fn delta(&mut self, r: u32, k: i32) {
        if k < 0 {
            self.sub_imm64(r, r, k.unsigned_abs());
        } else {
            self.add_imm64(r, r, k as u32);
        }
    }
    fn shl(&mut self, r: u32, n: u8) {
        self.lsl_imm64(r, r, n.into());
    }
    fn shr(&mut self, r: u32, n: u8) {
        self.lsr_imm64(r, r, n.into());
    }
    fn and(&mut self, d: u32, r: u32) {
        self.and_reg(true, d, d, r);
    }
    fn xor(&mut self, d: u32, r: u32) {
        self.eor_reg(true, d, d, r);
    }
    fn or(&mut self, d: u32, r: u32) {
        self.orr_reg(true, d, d, r);
    }
    fn length(&mut self, d: u32, p: u32) {
        self.ldr_uoff64(d, p, 0);
    }
    fn byte(&mut self, d: u32, p: u32, i: u32) {
        self.ldrb_reg(d, p, i);
    }
    fn load(&mut self, d: u32, p: u32, i: u32) {
        self.ldr_reg_lsl3(d, p, i);
    }
    fn store(&mut self, p: u32, i: u32, r: u32) {
        self.str_reg_lsl3(r, p, i);
    }
}

/// Register operations used by both encoders. The first two registers are the arguments,
/// the first nine are volatile, and the float helper additionally gets three temporaries
/// and the address of its scratch space in register 4.
pub(super) trait NumericAsm {
    type R: Copy;
    type L: Copy;
    const REGS: [Self::R; 12];
    fn label(&mut self) -> Self::L;
    fn mark(&mut self, l: Self::L);
    fn jump(&mut self, l: Self::L);
    fn branch(&mut self, a: Self::R, b: Self::R, t: Test, l: Self::L);
    fn branch_i(&mut self, a: Self::R, b: u32, t: Test, l: Self::L);
    fn imm(&mut self, r: Self::R, v: u64);
    fn copy(&mut self, d: Self::R, s: Self::R);
    fn extend(&mut self, r: Self::R);
    fn low(&mut self, r: Self::R);
    fn add(&mut self, d: Self::R, r: Self::R);
    fn sub(&mut self, d: Self::R, r: Self::R);
    fn negate(&mut self, r: Self::R);
    fn delta(&mut self, r: Self::R, k: i32);
    fn shl(&mut self, r: Self::R, n: u8);
    fn shr(&mut self, r: Self::R, n: u8);
    fn and(&mut self, d: Self::R, r: Self::R);
    fn xor(&mut self, d: Self::R, r: Self::R);
    fn or(&mut self, d: Self::R, r: Self::R);
    fn length(&mut self, d: Self::R, p: Self::R);
    fn byte(&mut self, d: Self::R, p: Self::R, i: Self::R);
    fn load(&mut self, d: Self::R, p: Self::R, i: Self::R);
    fn store(&mut self, p: Self::R, i: Self::R, r: Self::R);

    fn checked(&mut self, op: Builtin, none: Self::L) {
        use Builtin::{
            Int64CheckedAdd, Int64CheckedSub, IntCheckedAdd, IntCheckedSub, UInt8CheckedAdd,
            UInt8CheckedSub, UInt8FromInt, UInt64CheckedAdd, UInt64CheckedSub, UInt64FromInt64,
            UInt64ToInt64, UInt64ToUInt, UIntCheckedAdd, UIntCheckedSub, UIntFromInt64,
        };
        let [a, b, tmp, ..] = Self::REGS;
        let add = matches!(
            op,
            IntCheckedAdd | Int64CheckedAdd | UInt8CheckedAdd | UIntCheckedAdd | UInt64CheckedAdd
        );
        if matches!(op, IntCheckedAdd | IntCheckedSub) {
            self.extend(a);
            self.extend(b);
            if add {
                self.add(a, b);
            } else {
                self.sub(a, b);
            }
            self.copy(tmp, a);
            self.extend(tmp);
            self.branch(a, tmp, NotEqual, none);
        } else if matches!(op, Int64CheckedAdd | Int64CheckedSub) {
            // Overflow when the result changed sign from a and either changed sign
            // from b (addition) or a and b had different signs (subtraction).
            self.copy(tmp, a);
            if add {
                self.add(a, b);
                self.xor(b, a);
            } else {
                self.sub(a, b);
                self.xor(b, tmp);
            }
            self.xor(tmp, a);
            self.and(tmp, b);
            self.branch_i(tmp, 0, Less, none);
        } else if matches!(op, UInt64FromInt64 | UInt64ToInt64) {
            self.branch_i(a, 0, Less, none);
        } else if matches!(op, UInt64CheckedAdd | UInt64CheckedSub) {
            if add {
                self.add(a, b);
                self.branch(a, b, Below, none);
            } else {
                self.branch(a, b, Below, none);
                self.sub(a, b);
            }
        } else {
            if matches!(
                op,
                UInt8CheckedAdd | UInt8CheckedSub | UIntCheckedAdd | UIntCheckedSub
            ) {
                self.low(a);
                self.low(b);
                if add {
                    self.add(a, b);
                } else {
                    self.sub(a, b);
                }
            }
            // An unsigned upper-bound test also rejects negatives and a borrow.
            if matches!(op, UInt8FromInt | UInt8CheckedAdd | UInt8CheckedSub) {
                self.branch_i(a, 255, Above, none);
            } else {
                debug_assert!(matches!(
                    op,
                    UIntFromInt64 | UInt64ToUInt | UIntCheckedAdd | UIntCheckedSub
                ));
                self.imm(tmp, u32::MAX.into());
                self.branch(a, tmp, Above, none);
                self.extend(a);
            }
        }
    }

    /// Consume an optional sign and require at least one remaining byte.
    fn sign(&mut self, negative: Self::R, invalid: Self::L) {
        let [p, len, i, _, _, _, _, _, ch, ..] = Self::REGS;
        let skip = self.label();
        let done = self.label();
        self.imm(negative, 0);
        self.branch(i, len, Equal, invalid);
        self.byte(ch, p, i);
        self.branch_i(ch, b'+'.into(), Equal, skip);
        self.branch_i(ch, b'-'.into(), NotEqual, done);
        self.imm(negative, 1);
        self.mark(skip);
        self.delta(i, 1);
        self.branch(i, len, Equal, invalid);
        self.mark(done);
    }

    // Check against the full-width cutoff before multiplying. Narrower
    // limits can then be checked once at the end without risking wraparound.
    fn integer(&mut self, signed: bool, none: Self::L) {
        let [p, len, i, negative, max, value, cutoff, tmp, ch, ..] = Self::REGS;
        if !signed {
            self.copy(max, len);
        }
        self.length(len, p);
        self.delta(p, 8);
        self.imm(i, 0);
        self.sign(negative, none);
        if signed {
            self.imm(max, i32::MAX as u64);
            self.add(max, negative);
        } else {
            self.branch_i(negative, 0, NotEqual, none);
        }
        self.imm(value, 0);
        self.imm(cutoff, u64::MAX / 10);
        let digits = self.label();
        let accumulate = self.label();
        self.mark(digits);
        self.byte(ch, p, i);
        self.delta(ch, -i32::from(b'0'));
        self.branch_i(ch, 9, Above, none);
        self.branch(value, cutoff, Above, none);
        self.branch(value, cutoff, Below, accumulate);
        self.branch_i(ch, (u64::MAX % 10) as u32, Above, none);
        self.mark(accumulate);
        self.copy(tmp, value);
        self.shl(tmp, 3);
        self.shl(value, 1);
        self.add(value, tmp);
        self.add(value, ch);
        self.delta(i, 1);
        self.branch(i, len, Below, digits);
        self.branch(value, max, Above, none);
        self.copy(p, value);
        let done = self.label();
        if signed {
            self.branch_i(negative, 0, Equal, done);
            self.negate(p);
        } else {
            // UInt uses the same sign-extended word representation as Int.
            self.imm(tmp, u32::MAX.into());
            self.branch(max, tmp, NotEqual, done);
            self.extend(p);
        }
        self.mark(done);
    }

    fn literal(&mut self, bytes: &[u8], invalid: Self::L) {
        let [p, len, i, _, _, _, _, _, ch, ..] = Self::REGS;
        self.copy(ch, i);
        self.delta(ch, bytes.len() as i32);
        self.branch(ch, len, NotEqual, invalid);
        for &b in bytes {
            self.byte(ch, p, i);
            self.branch_i(ch, b.into(), NotEqual, invalid);
            self.delta(i, 1);
        }
    }

    fn float(&mut self, invalid: Self::L) {
        let [p, len, i, sign, n, top, scale, digits, ch, _, index, frac] = Self::REGS;
        let signed = self.label();
        let decimal = self.label();
        let zero = self.label();
        let infinity = self.label();
        let apply_sign = self.label();
        let done = self.label();

        self.length(len, p);
        self.delta(p, 8);
        self.imm(i, 0);
        self.branch_i(len, 0, Equal, invalid);
        self.byte(ch, p, i);
        self.branch_i(ch, b'N'.into(), NotEqual, signed);
        self.literal(b"NaN", invalid);
        self.imm(p, f64::NAN.to_bits());
        self.jump(done);
        self.mark(signed);
        self.sign(sign, invalid);
        self.shl(sign, 63);
        self.byte(ch, p, i);
        self.branch_i(ch, b'I'.into(), NotEqual, decimal);
        self.literal(b"Infinity", invalid);
        self.jump(infinity);

        self.mark(decimal);
        // Clear both arrays. They share a high-water mark so comparison can
        // read either at any active index, including leading zero limbs.
        let clear = self.label();
        self.imm(index, 0);
        self.imm(ch, 0);
        self.mark(clear);
        self.store(n, index, ch);
        self.delta(index, 1);
        self.branch_i(index, 2 * LIMBS, Below, clear);
        self.imm(top, 1);
        self.imm(scale, 0);
        self.imm(digits, 0);
        self.imm(frac, 0);
        self.mantissa(invalid);
        self.branch_i(digits, 0, Equal, zero);
        // The scientific decimal exponent is scale + digits - 1. Bias it
        // by 324 so both range checks use small non-negative immediates.
        self.copy(ch, scale);
        self.add(ch, digits);
        self.delta(ch, 323);
        self.branch_i(ch, 0, Less, zero);
        self.branch_i(ch, 632, Above, infinity);
        self.binary64(infinity);
        self.jump(apply_sign);
        self.mark(zero);
        self.imm(p, 0);
        self.jump(apply_sign);
        self.mark(infinity);
        self.imm(p, f64::INFINITY.to_bits());
        self.mark(apply_sign);
        self.shr(sign, 63);
        self.shl(sign, 63);
        self.or(p, sign);
        self.mark(done);
    }

    /// Accumulate significant digits in a base-2^32 numerator. Beyond the
    /// last possible rounding boundary only a sticky bit is needed, stored
    /// in the low bits of the sign register. Still validate every byte.
    fn mantissa(&mut self, invalid: Self::L) {
        let [p, len, i, sign, n, _, scale, digits, ch, _, _, frac] = Self::REGS;
        let first = self.label();
        let digit = self.label();
        let nonzero = self.label();
        let tail = self.label();
        let next = self.label();
        let exponent = self.label();
        let done = self.label();

        self.mark(first);
        self.branch(i, len, Equal, invalid);
        self.byte(ch, p, i);
        self.delta(ch, -i32::from(b'0'));
        self.branch_i(ch, 9, Above, invalid);
        self.mark(digit);
        self.sub(scale, frac);
        self.branch_i(digits, DIGITS, Equal, tail);
        self.branch_i(digits, 0, NotEqual, nonzero);
        self.branch_i(ch, 0, Equal, next);
        self.mark(nonzero);
        self.delta(digits, 1);
        self.multiply(n, true);
        self.jump(next);
        self.mark(tail);
        self.delta(scale, 1);
        self.or(sign, ch);
        self.mark(next);
        self.delta(i, 1);
        self.branch(i, len, Equal, done);
        self.byte(ch, p, i);
        self.delta(ch, -i32::from(b'0'));
        self.branch_i(ch, 10, Below, digit);
        self.delta(ch, i32::from(b'0'));
        self.branch_i(ch, b'e'.into(), Equal, exponent);
        self.branch_i(ch, b'E'.into(), Equal, exponent);
        self.branch_i(ch, b'.'.into(), NotEqual, invalid);
        self.branch_i(frac, 0, NotEqual, invalid);
        self.imm(frac, 1);
        self.delta(i, 1);
        self.jump(first);

        self.mark(exponent);
        self.delta(i, 1);
        self.exponent(invalid);
        self.mark(done);
    }

    fn exponent(&mut self, invalid: Self::L) {
        let [p, len, i, _, _, _, scale, _, ch, value, tmp, negative] = Self::REGS;
        self.sign(negative, invalid);
        self.imm(value, 0);
        let digit = self.label();
        let next = self.label();
        let positive = self.label();
        self.mark(digit);
        self.byte(ch, p, i);
        self.delta(ch, -i32::from(b'0'));
        self.branch_i(ch, 9, Above, invalid);
        // Once the exponent exceeds the entire string length plus the
        // binary64 decimal range, no decimal point position can offset it.
        self.copy(tmp, len);
        self.delta(tmp, 1024);
        self.branch(value, tmp, Above, next);
        self.copy(tmp, value);
        self.shl(tmp, 3);
        self.shl(value, 1);
        self.add(value, tmp);
        self.add(value, ch);
        self.mark(next);
        self.delta(i, 1);
        self.branch(i, len, Below, digit);
        self.branch_i(negative, 0, Equal, positive);
        self.negate(value);
        self.mark(positive);
        self.add(scale, value);
    }

    /// Multiply a little-endian limb array by ten or two and add the
    /// incoming carry. The 32-bit limbs leave room for the full product.
    fn multiply(&mut self, base: Self::R, decimal: bool) {
        let [_, _, _, _, _, top, _, _, carry, limb, index, _] = Self::REGS;
        let next = self.label();
        let done = self.label();
        self.imm(index, 0);
        self.mark(next);
        self.load(limb, base, index);
        self.shl(limb, 1);
        self.add(carry, limb);
        if decimal {
            self.shl(limb, 2);
            self.add(carry, limb);
        }
        self.copy(limb, carry);
        self.low(limb);
        self.store(base, index, limb);
        self.shr(carry, 32);
        self.delta(index, 1);
        self.branch(index, top, Below, next);
        self.branch_i(carry, 0, Equal, done);
        self.store(base, top, carry);
        self.delta(top, 1);
        self.mark(done);
    }

    fn below_denominator(&mut self, below: Self::L) {
        let [_, d, _, _, n, top, _, _, a, b, index, _] = Self::REGS;
        let next = self.label();
        let above = self.label();
        self.copy(index, top);
        self.mark(next);
        self.delta(index, -1);
        self.load(a, n, index);
        self.load(b, d, index);
        self.branch(a, b, Below, below);
        self.branch(a, b, Above, above);
        self.branch_i(index, 0, NotEqual, next);
        self.mark(above);
    }

    fn subtract_denominator(&mut self) {
        let [_, d, _, _, n, top, _, _, borrow, a, index, b] = Self::REGS;
        let next = self.label();
        self.imm(index, 0);
        self.imm(borrow, 0);
        self.mark(next);
        self.load(a, n, index);
        self.load(b, d, index);
        self.sub(a, b);
        self.sub(a, borrow);
        self.copy(borrow, a);
        self.shr(borrow, 63);
        self.low(a);
        self.store(n, index, a);
        self.delta(index, 1);
        self.branch(index, top, Below, next);
    }

    /// Convert N * 10^scale to N / D, then extract the significand by
    /// binary long division. The exponent is biased by 1022, so the
    /// leading bit adds the remaining unit of bias for normals, while
    /// subnormals at exponent zero need no special packing or re-rounding.
    fn binary64(&mut self, infinity: Self::L) {
        let [q, d, bits, _, n, _, scale, exp, carry, _, index, _] = Self::REGS;
        let positive = self.label();
        let negative = self.label();
        let normalize = self.label();
        self.copy(d, n);
        self.delta(d, (LIMBS * 8) as i32);
        self.imm(index, 0);
        self.imm(carry, 1);
        self.store(d, index, carry);
        self.branch_i(scale, 0, Less, negative);
        self.mark(positive);
        self.branch_i(scale, 0, Equal, normalize);
        self.imm(carry, 0);
        self.multiply(n, true);
        self.delta(scale, -1);
        self.jump(positive);
        self.mark(negative);
        self.imm(carry, 0);
        self.multiply(d, true);
        self.delta(scale, 1);
        self.branch_i(scale, 0, NotEqual, negative);

        self.mark(normalize);
        self.imm(exp, 1022);
        let up = self.label();
        let down = self.label();
        let divide = self.label();
        self.mark(up);
        self.below_denominator(down);
        self.imm(carry, 0);
        self.multiply(d, false);
        self.delta(exp, 1);
        self.jump(up);
        self.mark(down);
        self.branch_i(exp, 0, Equal, divide);
        self.imm(carry, 0);
        self.multiply(n, false);
        self.delta(exp, -1);
        self.below_denominator(down);

        self.mark(divide);
        self.branch_i(exp, 2045, Above, infinity);
        self.imm(q, 0);
        self.imm(bits, 54);
        let next = self.label();
        let skip = self.label();
        self.mark(next);
        self.shl(q, 1);
        self.below_denominator(skip);
        self.subtract_denominator();
        self.delta(q, 1);
        self.mark(skip);
        self.imm(carry, 0);
        self.multiply(n, false);
        self.delta(bits, -1);
        self.branch_i(bits, 0, NotEqual, next);
        self.round();
    }

    /// The low bit of q is the guard bit. An exact tie rounds upward only
    /// when the retained significand is odd. Addition propagates a carry
    /// into the exponent, including at the normal and infinity boundaries.
    fn round(&mut self) {
        let [q, _, _, sign, n, top, _, exp, one, tmp, index, _] = Self::REGS;
        let next = self.label();
        let increment = self.label();
        let pack = self.label();
        self.imm(one, 1);
        self.copy(tmp, q);
        self.and(tmp, one);
        self.shr(q, 1);
        self.branch_i(tmp, 0, Equal, pack);
        self.and(one, q);
        self.branch_i(one, 0, NotEqual, increment);
        self.copy(tmp, sign);
        self.shl(tmp, 1);
        self.branch_i(tmp, 0, NotEqual, increment);
        self.imm(index, 0);
        self.mark(next);
        self.load(tmp, n, index);
        self.branch_i(tmp, 0, NotEqual, increment);
        self.delta(index, 1);
        self.branch(index, top, Below, next);
        self.jump(pack);
        self.mark(increment);
        self.delta(q, 1);
        self.mark(pack);
        self.shl(exp, 52);
        self.add(q, exp);
    }
}

// A binary64 midpoint is m * 2^e with m < 2^54 and e >= -1075.
// For e < 0, m * 5^(-e) has at most 768 decimal digits. Thus 800 digits
// plus a sticky bit distinguish every midpoint, even for a very long input.
// After the decimal range check D <= 10^1123 and N < 10^800. Doubling
// during normalization and division stays below 4 * 10^1123 (< 2^3733).
const DIGITS: u32 = 800;
const LIMBS: u32 = 120;
pub(super) const FLOAT_FRAME: u32 = 2 * LIMBS * 8;
