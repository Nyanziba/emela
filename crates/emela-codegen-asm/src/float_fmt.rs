//! Exact shortest round-trip IEEE-754 `binary64` decimal formatting (Ryu `d2s`).
//!
//! Reference: Ulf Adams, "Ryu: Fast Float-to-String Conversion" (PLDI 2018).
//!
//! Both AArch64 and x86_64 code generators embed the deterministic lookup tables produced by
//! [`pow5_inv_split_bytes`] and [`pow5_split_bytes`] on demand (only when `Builtin::FloatToString`
//! is reachable). Zero external crates and zero host libc/JS calls are used.

pub(crate) const DOUBLE_POW5_INV_BITCOUNT: i32 = 125;
pub(crate) const DOUBLE_POW5_BITCOUNT: i32 = 125;
pub(crate) const POW5_INV_TABLE_LEN: usize = 292;
pub(crate) const POW5_TABLE_LEN: usize = 326;

/// Upper bound on `ceil(log2(5^e)) + 1` (exact for `0 <= e <= 3528`).
#[inline]
pub(crate) fn pow5bits(e: i32) -> i32 {
    if e == 0 {
        1
    } else {
        ((e * 1_217_359) >> 19) + 1
    }
}

/// Arbitrary-precision unsigned integer in base `2^32`, little-endian limbs.
#[derive(Clone)]
struct BigUint(Vec<u32>);

impl BigUint {
    fn from_u64(v: u64) -> Self {
        let mut limbs = Vec::new();
        if v != 0 {
            limbs.push(v as u32);
            let hi = (v >> 32) as u32;
            if hi != 0 {
                limbs.push(hi);
            }
        }
        Self(limbs)
    }

    fn one_shl(bits: u32) -> Self {
        let full = (bits / 32) as usize;
        let rem = bits % 32;
        let mut limbs = vec![0u32; full + 1];
        limbs[full] = 1u32 << rem;
        Self(limbs)
    }

    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }

    fn mul_small(&mut self, m: u32) {
        let mut carry = 0u64;
        for limb in &mut self.0 {
            let prod = (*limb as u64) * (m as u64) + carry;
            *limb = prod as u32;
            carry = prod >> 32;
        }
        if carry != 0 {
            self.0.push(carry as u32);
        }
    }

    fn shr(&self, bits: u32) -> Self {
        let full = (bits / 32) as usize;
        let rem = bits % 32;
        if full >= self.0.len() {
            return Self(Vec::new());
        }
        let mut out = Vec::with_capacity(self.0.len() - full);
        for i in full..self.0.len() {
            let lo = self.0[i] >> rem;
            let hi = if rem != 0 && i + 1 < self.0.len() {
                self.0[i + 1] << (32 - rem)
            } else {
                0
            };
            out.push(lo | hi);
        }
        let mut res = Self(out);
        res.trim();
        res
    }

    fn shl(&self, bits: u32) -> Self {
        if self.0.is_empty() {
            return Self(Vec::new());
        }
        let full = (bits / 32) as usize;
        let rem = bits % 32;
        let mut out = vec![0u32; full];
        let mut carry = 0u32;
        for &limb in &self.0 {
            out.push((limb << rem) | carry);
            carry = if rem != 0 { limb >> (32 - rem) } else { 0 };
        }
        if carry != 0 {
            out.push(carry);
        }
        Self(out)
    }

    fn cmp_big(&self, other: &Self) -> std::cmp::Ordering {
        let a = self.0.len();
        let b = other.0.len();
        if a != b {
            return a.cmp(&b);
        }
        for i in (0..a).rev() {
            if self.0[i] != other.0[i] {
                return self.0[i].cmp(&other.0[i]);
            }
        }
        std::cmp::Ordering::Equal
    }

    fn sub_assign(&mut self, other: &Self) {
        let mut borrow = 0i64;
        for i in 0..self.0.len() {
            let rhs = other.0.get(i).copied().unwrap_or(0) as i64;
            let diff = (self.0[i] as i64) - rhs - borrow;
            if diff < 0 {
                self.0[i] = (diff + (1i64 << 32)) as u32;
                borrow = 1;
            } else {
                self.0[i] = diff as u32;
                borrow = 0;
            }
        }
        debug_assert_eq!(borrow, 0);
        self.trim();
    }

    fn bit_len(&self) -> u32 {
        match self.0.last() {
            None => 0,
            Some(&top) => ((self.0.len() - 1) as u32) * 32 + (32 - top.leading_zeros()),
        }
    }

    /// Computes `ceil(self / denom)` via exact binary long division.
    fn div_ceil(&self, denom: &Self) -> u128 {
        debug_assert!(!denom.0.is_empty());
        let mut rem = self.clone();
        rem.trim();
        let mut q = 0u128;
        let denom_bits = denom.bit_len();
        while rem.cmp_big(denom) != std::cmp::Ordering::Less {
            let rem_bits = rem.bit_len();
            let mut shift = rem_bits.saturating_sub(denom_bits);
            let mut shifted = denom.shl(shift);
            if shifted.cmp_big(&rem) == std::cmp::Ordering::Greater {
                shift -= 1;
                shifted = denom.shl(shift);
            }
            rem.sub_assign(&shifted);
            debug_assert!(shift < 128);
            q |= 1u128 << shift;
        }
        if !rem.0.is_empty() {
            q += 1;
        }
        q
    }

    fn to_u128(&self) -> u128 {
        let mut v = 0u128;
        for (i, &limb) in self.0.iter().enumerate() {
            debug_assert!(i < 4);
            v |= (limb as u128) << (i * 32);
        }
        v
    }
}

/// Generates `DOUBLE_POW5_INV_SPLIT[0..292]`: entry `q` is `ceil(2^k / 5^q)` with
/// `k = DOUBLE_POW5_INV_BITCOUNT + pow5bits(q) - 1`.
pub(crate) fn pow5_inv_split() -> Vec<(u64, u64)> {
    let mut table = Vec::with_capacity(POW5_INV_TABLE_LEN);
    let mut pow5 = BigUint::from_u64(1);
    for q in 0..POW5_INV_TABLE_LEN {
        let k = (DOUBLE_POW5_INV_BITCOUNT + pow5bits(q as i32) - 1) as u32;
        let num = BigUint::one_shl(k);
        let entry = num.div_ceil(&pow5);
        table.push((entry as u64, (entry >> 64) as u64));
        pow5.mul_small(5);
    }
    table
}

/// Generates `DOUBLE_POW5_SPLIT[0..326]`: entry `i` is `ceil(5^i / 2^k)` when `k > 0`,
/// else `5^i << (-k)`, with `k = pow5bits(i) - DOUBLE_POW5_BITCOUNT`.
pub(crate) fn pow5_split() -> Vec<(u64, u64)> {
    let mut table = Vec::with_capacity(POW5_TABLE_LEN);
    let mut pow5 = BigUint::from_u64(1);
    for i in 0..POW5_TABLE_LEN {
        let k = pow5bits(i as i32) - DOUBLE_POW5_BITCOUNT;
        let entry = if k > 0 {
            // `5^i` is odd for all `i >= 1`, so `5^i / 2^k` has a nonzero fractional part;
            // adding 1 matches Ryu's `DOUBLE_POW5_SPLIT` convention (`floor(5^i / 2^k) + 1`).
            pow5.shr(k as u32).to_u128() + 1
        } else if k < 0 {
            pow5.shl((-k) as u32).to_u128()
        } else {
            pow5.to_u128()
        };
        table.push((entry as u64, (entry >> 64) as u64));
        pow5.mul_small(5);
    }
    table
}

/// Serializes `DOUBLE_POW5_INV_SPLIT` as little-endian `[lo: u64, hi: u64]` pairs (4,672 bytes).
pub(crate) fn pow5_inv_split_bytes() -> Vec<u8> {
    let table = pow5_inv_split();
    let mut out = Vec::with_capacity(table.len() * 16);
    for (lo, hi) in table {
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&hi.to_le_bytes());
    }
    out
}

/// Serializes `DOUBLE_POW5_SPLIT` as little-endian `[lo: u64, hi: u64]` pairs (5,216 bytes).
pub(crate) fn pow5_split_bytes() -> Vec<u8> {
    let table = pow5_split();
    let mut out = Vec::with_capacity(table.len() * 16);
    for (lo, hi) in table {
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&hi.to_le_bytes());
    }
    out
}

#[cfg(test)]
#[inline]
fn mul_shift_64(m: u64, mul: (u64, u64), j: i32) -> u64 {
    let b0 = (m as u128) * (mul.0 as u128);
    let b2 = (m as u128) * (mul.1 as u128);
    let sum = (b0 >> 64) + b2;
    let shift = j - 64;
    debug_assert!((0..128).contains(&shift));
    if shift >= 64 {
        ((sum >> 64) >> (shift - 64)) as u64
    } else {
        (sum >> shift) as u64
    }
}

#[cfg(test)]
#[inline]
fn pow5_factor(mut value: u64) -> i32 {
    let mut count = 0;
    while value != 0 && value.is_multiple_of(5) {
        value /= 5;
        count += 1;
    }
    count
}

#[cfg(test)]
#[inline]
fn multiple_of_power_of_5(value: u64, p: i32) -> bool {
    pow5_factor(value) >= p
}

#[cfg(test)]
#[inline]
fn multiple_of_power_of_2(value: u64, p: i32) -> bool {
    (value & ((1u64 << p) - 1)) == 0
}

#[cfg(test)]
fn format_f64_with_tables(x: f64, inv: &[(u64, u64)], fwd: &[(u64, u64)]) -> String {
    let bits = x.to_bits();
    let sign = (bits >> 63) != 0;
    let ieee_exp = ((bits >> 52) & 0x7FF) as i32;
    let ieee_mant = bits & ((1u64 << 52) - 1);

    if ieee_exp == 0x7FF {
        return if ieee_mant != 0 {
            "NaN".to_owned()
        } else if sign {
            "-Infinity".to_owned()
        } else {
            "Infinity".to_owned()
        };
    }
    if ieee_exp == 0 && ieee_mant == 0 {
        return "0.0".to_owned();
    }

    let (e2, m2) = if ieee_exp == 0 {
        (1 - 1023 - 52 - 2, ieee_mant)
    } else {
        (ieee_exp - 1023 - 52 - 2, (1u64 << 52) | ieee_mant)
    };
    let even = (m2 & 1) == 0;
    let accept_bounds = even;

    let mv = 4 * m2;
    let mm_shift = u64::from(ieee_mant != 0 || ieee_exp <= 1);
    let mp = mv + 2;
    let mm = mv - 1 - mm_shift;

    let (mut vr, mut vp, mut vm, e10, mut vr_is_trailing_zeros, mut vm_is_trailing_zeros) =
        if e2 >= 0 {
            let mut vr_tz = false;
            let mut vm_tz = false;
            let q = ((e2 * 78_913) >> 18) - i32::from(e2 > 3);
            let k = DOUBLE_POW5_INV_BITCOUNT + pow5bits(q) - 1;
            let i = -e2 + q + k;
            let mul = inv[q as usize];
            let vr = mul_shift_64(mv, mul, i);
            let mut vp = mul_shift_64(mp, mul, i);
            let vm = mul_shift_64(mm, mul, i);
            if q <= 21 {
                if mv.is_multiple_of(5) {
                    vr_tz = multiple_of_power_of_5(mv, q);
                } else if accept_bounds {
                    vm_tz = multiple_of_power_of_5(mm, q);
                } else {
                    vp -= u64::from(multiple_of_power_of_5(mp, q));
                }
            }
            (vr, vp, vm, q, vr_tz, vm_tz)
        } else {
            let mut vr_tz = false;
            let mut vm_tz = false;
            let q = (((-e2) * 732_923) >> 20) - i32::from(-e2 > 1);
            let i = -e2 - q;
            let k = pow5bits(i) - DOUBLE_POW5_BITCOUNT;
            let j = q - k;
            let mul = fwd[i as usize];
            let vr = mul_shift_64(mv, mul, j);
            let mut vp = mul_shift_64(mp, mul, j);
            let vm = mul_shift_64(mm, mul, j);
            if q <= 1 {
                vr_tz = true;
                if accept_bounds {
                    vm_tz = mm_shift == 1;
                } else {
                    vp -= 1;
                }
            } else if q < 63 {
                vr_tz = multiple_of_power_of_2(mv, q - 1);
            }
            (vr, vp, vm, q + e2, vr_tz, vm_tz)
        };

    let mut removed = 0i32;
    let mut last_removed_digit = 0u8;
    let output: u64 = if vm_is_trailing_zeros || vr_is_trailing_zeros {
        while vp / 10 > vm / 10 {
            vm_is_trailing_zeros &= vm.is_multiple_of(10);
            vr_is_trailing_zeros &= last_removed_digit == 0;
            last_removed_digit = (vr % 10) as u8;
            vr /= 10;
            vp /= 10;
            vm /= 10;
            removed += 1;
        }
        if vm_is_trailing_zeros {
            while vm.is_multiple_of(10) {
                vr_is_trailing_zeros &= last_removed_digit == 0;
                last_removed_digit = (vr % 10) as u8;
                vr /= 10;
                vm /= 10;
                removed += 1;
            }
        }
        if vr_is_trailing_zeros && last_removed_digit == 5 && vr.is_multiple_of(2) {
            last_removed_digit = 4;
        }
        let round_up =
            (vr == vm && (!accept_bounds || !vm_is_trailing_zeros)) || last_removed_digit >= 5;
        vr + u64::from(round_up)
    } else {
        while vp / 10 > vm / 10 {
            last_removed_digit = (vr % 10) as u8;
            vr /= 10;
            vp /= 10;
            vm /= 10;
            removed += 1;
        }
        vr + u64::from(vr == vm || last_removed_digit >= 5)
    };

    let exp = e10 + removed;

    // Convert `output` to ASCII decimal digits (MSB first).
    let mut rev = [0u8; 24];
    let mut k_orig = 0usize;
    let mut v = output;
    if v == 0 {
        rev[0] = b'0';
        k_orig = 1;
    } else {
        while v != 0 {
            rev[k_orig] = b'0' + (v % 10) as u8;
            v /= 10;
            k_orig += 1;
        }
    }
    let mut digits = [0u8; 24];
    for idx in 0..k_orig {
        digits[idx] = rev[k_orig - 1 - idx];
    }
    let n = exp + k_orig as i32;
    let mut k = k_orig;
    while k > 1 && digits[k - 1] == b'0' {
        k -= 1;
    }

    let mut out = String::with_capacity(32);
    if sign {
        out.push('-');
    }
    if (k as i32) <= n && n <= 21 {
        out.push_str(std::str::from_utf8(&digits[..k]).unwrap());
        for _ in (k as i32)..n {
            out.push('0');
        }
        out.push_str(".0");
    } else if 0 < n && n <= 21 {
        let split = n as usize;
        out.push_str(std::str::from_utf8(&digits[..split]).unwrap());
        out.push('.');
        out.push_str(std::str::from_utf8(&digits[split..k]).unwrap());
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        for _ in n..0 {
            out.push('0');
        }
        out.push_str(std::str::from_utf8(&digits[..k]).unwrap());
    } else {
        let e = n - 1;
        out.push(digits[0] as char);
        if k > 1 {
            out.push('.');
            out.push_str(std::str::from_utf8(&digits[1..k]).unwrap());
        }
        out.push('e');
        if e < 0 {
            out.push('-');
            out.push_str(&(-e).to_string());
        } else {
            out.push('+');
            out.push_str(&e.to_string());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_strictly_shortest(x: f64, s: &str) -> bool {
        let body = s.strip_prefix('-').unwrap_or(s);
        let (mant, exp_str) = match body.find('e') {
            Some(pos) => (&body[..pos], Some(&body[pos + 1..])),
            None => (body, None),
        };
        let digits: Vec<u8> = mant.bytes().filter(u8::is_ascii_digit).collect();
        // Trim trailing zeros only for the `.0` / fixed-point integer case.
        let mut sig = digits.clone();
        while sig.len() > 1 && sig.last() == Some(&b'0') {
            sig.pop();
        }
        // Skip leading zeros for `0.000xxx`.
        let first_nz = sig.iter().position(|&b| b != b'0').unwrap_or(sig.len());
        let sig = &sig[first_nz..];
        if sig.len() <= 1 {
            return true;
        }
        // Reconstruct `d_0 . d_1 ... d_{len-1} e E` where `E` matches `x`.
        let base_exp: i32 = match (mant.find('.'), exp_str) {
            (Some(dot), Some(e)) => e.parse::<i32>().unwrap() - first_nz as i32 + (dot as i32 - 1),
            (None, Some(e)) => e.parse::<i32>().unwrap() - first_nz as i32,
            (Some(dot), None) => (dot as i32 - 1) - first_nz as i32,
            (None, None) => (mant.len() as i32 - 1) - first_nz as i32,
        };
        let neg = if x.is_sign_negative() { "-" } else { "" };
        // Drop the last significant digit and test both floor and ceil neighbors.
        let lo = sig[..sig.len() - 1].to_vec();
        let mut hi = lo.clone();
        let mut carry = 1u8;
        for b in hi.iter_mut().rev() {
            let v = (*b - b'0') + carry;
            if v == 10 {
                *b = b'0';
                carry = 1;
            } else {
                *b = b'0' + v;
                carry = 0;
                break;
            }
        }
        let hi_exp = if carry != 0 {
            hi.insert(0, b'1');
            base_exp + 1
        } else {
            base_exp
        };
        let fmt_cand = |d: &[u8], e: i32| -> String {
            if d.len() == 1 {
                format!("{neg}{}e{e:+}", d[0] as char)
            } else {
                format!(
                    "{neg}{}.{}e{e:+}",
                    d[0] as char,
                    std::str::from_utf8(&d[1..]).unwrap()
                )
            }
        };
        let lo_val: f64 = fmt_cand(&lo, base_exp).parse().unwrap();
        let hi_val: f64 = fmt_cand(&hi, hi_exp).parse().unwrap();
        lo_val != x && hi_val != x
    }

    fn verify_one(x: f64, inv: &[(u64, u64)], fwd: &[(u64, u64)]) {
        let s = format_f64_with_tables(x, inv, fwd);
        if x.is_nan() {
            assert_eq!(s, "NaN");
            return;
        }
        if x == f64::INFINITY {
            assert_eq!(s, "Infinity");
            return;
        }
        if x == f64::NEG_INFINITY {
            assert_eq!(s, "-Infinity");
            return;
        }
        if x == 0.0 {
            assert_eq!(s, "0.0");
            return;
        }
        let parsed: f64 = s
            .parse()
            .unwrap_or_else(|e| panic!("invalid float string {s:?} for {x:?}: {e}"));
        assert_eq!(
            parsed.to_bits(),
            x.to_bits(),
            "round-trip mismatch for {x:?}: formatted {s:?} parsed back as {parsed:?}"
        );
        if !s.contains('.') && !s.contains('e') {
            panic!("finite float {x:?} formatted without `.` or `e`: {s:?}");
        }
        assert!(
            is_strictly_shortest(x, &s),
            "formatted {s:?} for {x:?} is not strictly shortest!"
        );
    }

    #[test]
    fn pow5_tables_stay_within_u128_headroom() {
        let inv = pow5_inv_split();
        let fwd = pow5_split();
        assert_eq!(inv.len(), POW5_INV_TABLE_LEN);
        assert_eq!(fwd.len(), POW5_TABLE_LEN);
        for (q, &(_lo, hi)) in inv.iter().enumerate() {
            assert!(
                hi < (1u64 << 62),
                "pow5_inv_split[{q}] hi overflow: {hi:#x}"
            );
        }
        for (i, &(_lo, hi)) in fwd.iter().enumerate() {
            assert!(hi < (1u64 << 62), "pow5_split[{i}] hi overflow: {hi:#x}");
        }
        // Check `j` bounds for every valid `e2`.
        for e2 in 0..=969 {
            let q = ((e2 * 78_913) >> 18) - i32::from(e2 > 3);
            assert!(q >= 0 && (q as usize) < inv.len());
            let k = DOUBLE_POW5_INV_BITCOUNT + pow5bits(q) - 1;
            let i = -e2 + q + k;
            assert!(
                (64..192).contains(&i),
                "e2={e2} q={q} k={k} shift i={i} out of range"
            );
        }
        for e2 in -1076..=-1 {
            let q = (((-e2) * 732_923) >> 20) - i32::from(-e2 > 1);
            let i = -e2 - q;
            assert!(i >= 0 && (i as usize) < fwd.len());
            let k = pow5bits(i) - DOUBLE_POW5_BITCOUNT;
            let j = q - k;
            assert!(
                (64..192).contains(&j),
                "e2={e2} q={q} i={i} k={k} shift j={j} out of range"
            );
        }
    }

    #[test]
    fn ryu_reference_exact_specials_boundaries_powers_and_100k_random() {
        let inv = pow5_inv_split();
        let fwd = pow5_split();
        assert_eq!(format_f64_with_tables(f64::NAN, &inv, &fwd), "NaN");
        assert_eq!(
            format_f64_with_tables(f64::INFINITY, &inv, &fwd),
            "Infinity"
        );
        assert_eq!(
            format_f64_with_tables(f64::NEG_INFINITY, &inv, &fwd),
            "-Infinity"
        );
        assert_eq!(format_f64_with_tables(0.0, &inv, &fwd), "0.0");
        assert_eq!(format_f64_with_tables(-0.0, &inv, &fwd), "0.0");
        assert_eq!(format_f64_with_tables(1.0, &inv, &fwd), "1.0");
        assert_eq!(format_f64_with_tables(-1.0, &inv, &fwd), "-1.0");
        assert_eq!(format_f64_with_tables(1.25, &inv, &fwd), "1.25");
        assert_eq!(format_f64_with_tables(0.1, &inv, &fwd), "0.1");
        assert_eq!(
            format_f64_with_tables(0.1 + 0.2, &inv, &fwd),
            "0.30000000000000004"
        );
        assert_eq!(format_f64_with_tables(1e-6, &inv, &fwd), "0.000001");
        assert_eq!(format_f64_with_tables(1e-7, &inv, &fwd), "1e-7");
        assert_eq!(
            format_f64_with_tables(1e20, &inv, &fwd),
            "100000000000000000000.0"
        );
        assert_eq!(format_f64_with_tables(1e21, &inv, &fwd), "1e+21");
        assert_eq!(
            format_f64_with_tables(9.999_999_999_999_999e20, &inv, &fwd),
            "999999999999999900000.0"
        );
        assert_eq!(format_f64_with_tables(5e-324, &inv, &fwd), "5e-324");
        assert_eq!(
            format_f64_with_tables(f64::from_bits(0x000F_FFFF_FFFF_FFFF), &inv, &fwd),
            "2.225073858507201e-308"
        );
        assert_eq!(
            format_f64_with_tables(f64::MIN_POSITIVE, &inv, &fwd),
            "2.2250738585072014e-308"
        );
        assert_eq!(
            format_f64_with_tables(f64::MAX, &inv, &fwd),
            "1.7976931348623157e+308"
        );
        assert_eq!(
            format_f64_with_tables(f64::MIN, &inv, &fwd),
            "-1.7976931348623157e+308"
        );

        // All exact powers of 2 (subnormals through 2^1023).
        for exp in -1074i32..=1023 {
            let x = if exp < -1022 {
                f64::from_bits(1u64 << (exp + 1074))
            } else {
                f64::from_bits(((exp + 1023) as u64) << 52)
            };
            verify_one(x, &inv, &fwd);
            verify_one(-x, &inv, &fwd);
        }

        // All powers of 10 from 1e-323 to 1e308.
        for exp in -323i32..=308 {
            let s = format!("1e{exp}");
            let x: f64 = s.parse().unwrap();
            verify_one(x, &inv, &fwd);
            verify_one(-x, &inv, &fwd);
        }

        // 100,000 deterministic xorshift64 bit patterns.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..100_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            verify_one(f64::from_bits(state), &inv, &fwd);
        }
    }

    #[test]
    fn demand_driven_ryu_tables_omitted_without_float_to_string() {
        use crate::{Entry, compile_for_platform, platform::Platform};

        let contains = |hay: &[u8], needle: &[u8]| {
            !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
        };

        let mut num_core = emela_core::Module::default();
        num_core.functions.alloc(emela_core::Function {
            origin: None,
            name: "main".to_owned(),
            exported: true,
            host_exports: Vec::new(),
            type_params: 0,
            set_params: Vec::new(),
            params: Vec::new(),
            ret: emela_core::TypeId::UNIT,
            fails: false,
            suspends: false,
            constant: false,
            external: None,
            sets: None,
            body: emela_core::Expr::Lit(emela_core::Lit::Unit),
        });

        let mut fts_core = emela_core::Module::default();
        let x_param = fts_core.local("x", emela_core::TypeId::FLOAT);
        let fmt_id = fts_core.functions.alloc(emela_core::Function {
            origin: None,
            name: "fmt_f".to_owned(),
            exported: false,
            host_exports: Vec::new(),
            type_params: 0,
            set_params: Vec::new(),
            params: vec![x_param],
            ret: emela_core::TypeId::STRING,
            fails: false,
            suspends: false,
            constant: false,
            external: None,
            sets: None,
            body: emela_core::Expr::Builtin {
                op: emela_core::Builtin::FloatToString,
                ty_args: Vec::new(),
                args: vec![emela_core::Expr::Var(x_param)],
            },
        });
        let ignored = fts_core.local("_", emela_core::TypeId::STRING);
        fts_core.functions.alloc(emela_core::Function {
            origin: None,
            name: "main".to_owned(),
            exported: true,
            host_exports: Vec::new(),
            type_params: 0,
            set_params: Vec::new(),
            params: Vec::new(),
            ret: emela_core::TypeId::UNIT,
            fails: false,
            suspends: false,
            constant: false,
            external: None,
            sets: None,
            body: emela_core::Expr::Let {
                var: ignored,
                value: Box::new(emela_core::Expr::Call {
                    callee: emela_core::Callee::Direct {
                        f: fmt_id,
                        ty_args: Vec::new(),
                    },
                    args: vec![emela_core::Expr::Lit(emela_core::Lit::Float(1.25))],
                    fails: false,
                    suspends: false,
                }),
                body: Box::new(emela_core::Expr::Lit(emela_core::Lit::Unit)),
            },
        });

        let inv_sig = &pow5_inv_split_bytes()[..64];
        let fwd_sig = &pow5_split_bytes()[..64];
        let opts = emela_lir::opt::Options::default();
        for plat in [
            Platform::MacOsArm64,
            Platform::LinuxAarch64,
            Platform::LinuxX86_64,
            Platform::WindowsX86_64,
        ] {
            let num_out = compile_for_platform(&num_core, &Entry::Main, plat, true, opts)
                .expect("compile numeric-only");
            assert!(
                !contains(&num_out.executable, inv_sig) && !contains(&num_out.executable, fwd_sig),
                "{} numeric-only binary unexpectedly embedded Ryu tables",
                plat.name()
            );
            let fts_out = compile_for_platform(&fts_core, &Entry::Main, plat, true, opts)
                .expect("compile Float.to_string");
            assert!(
                contains(&fts_out.executable, inv_sig) && contains(&fts_out.executable, fwd_sig),
                "{} Float.to_string binary missing Ryu tables",
                plat.name()
            );
        }
    }
}
