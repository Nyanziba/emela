//! The two binary formats of the Float runtime.
//!
//! The runtime works on exact decimals, and every binary32 is a binary64, so the functions here
//! hold a value as an `f64` for both types. A type decides the neighbours of a value, and with them
//! the rounding interval that the display and the reading of a decimal test.

use super::*;

/// The type whose neighbours count: `Float` (binary64) or `Float32` (binary32).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Width {
    Double,
    Single,
}

impl Width {
    /// The number of bits of the mantissa field.
    pub(super) fn mantissa_bits(self) -> i64 {
        match self {
            Width::Double => 52,
            Width::Single => 23,
        }
    }

    /// The exponent field shifted down to bit 0, all ones.
    pub(super) fn exponent_mask(self) -> i64 {
        match self {
            Width::Double => 0x7ff,
            Width::Single => 0xff,
        }
    }

    /// The exponent of the smallest subnormal, `2^e`.
    pub(super) fn min_exponent(self) -> i32 {
        match self {
            Width::Double => -1074,
            Width::Single => -149,
        }
    }

    pub(super) fn infinity_bits(self) -> i64 {
        self.exponent_mask() << self.mantissa_bits()
    }

    /// The largest finite value.
    pub(super) fn max(self) -> f64 {
        match self {
            Width::Double => f64::MAX,
            Width::Single => f64::from(f32::MAX),
        }
    }

    pub(super) fn min_subnormal(self) -> f64 {
        match self {
            Width::Double => f64::from_bits(1),
            Width::Single => f64::from(f32::from_bits(1)),
        }
    }

    /// Pushes parameter 0, a value of the type, as an `f64`.
    pub(super) fn value(self, ins: &mut InstructionSink) {
        ins.local_get(0);
        if self == Width::Single {
            ins.f64_promote_f32();
        }
    }

    /// Replaces the `f64` on the stack, a value of the type, with its bits in the type as an `i64`.
    pub(super) fn to_bits(self, ins: &mut InstructionSink) {
        match self {
            Width::Double => ins.i64_reinterpret_f64(),
            Width::Single => ins
                .f32_demote_f64()
                .i32_reinterpret_f32()
                .i64_extend_i32_u(),
        };
    }

    /// The inverse of [`Width::to_bits`].
    pub(super) fn value_of_bits(self, ins: &mut InstructionSink) {
        match self {
            Width::Double => ins.f64_reinterpret_i64(),
            Width::Single => ins.i32_wrap_i64().f32_reinterpret_i32().f64_promote_f32(),
        };
    }

    /// Stores the `f64` on the stack, a value of the type, in slot 0 of the object below it.
    pub(super) fn store(self, ins: &mut InstructionSink) {
        match self {
            Width::Double => ins.f64_store(mem(HDR, 8)),
            Width::Single => ins.f32_demote_f64().f32_store(mem(HDR, 4)),
        };
    }

    // ---- the runtime functions of the type ----

    pub(super) fn bounds(self) -> &'static str {
        match self {
            Width::Double => "float_bounds",
            Width::Single => "float32_bounds",
        }
    }

    pub(super) fn some(self) -> &'static str {
        match self {
            Width::Double => "float_some",
            Width::Single => "float32_some",
        }
    }

    pub(super) fn to_int(self) -> &'static str {
        match self {
            Width::Double => "float_to_int",
            Width::Single => "float32_to_int",
        }
    }

    pub(super) fn to_string(self) -> &'static str {
        match self {
            Width::Double => "float_to_string",
            Width::Single => "float32_to_string",
        }
    }
}
