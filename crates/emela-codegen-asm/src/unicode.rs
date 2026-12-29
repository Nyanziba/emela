//! Shared Unicode 17.0.0 packed range tables for `--target asm` grapheme segmentation (UAX #29).
//!
//! Both the AArch64 and x86_64 emitters embed the exact same little-endian `u64` tables generated
//! from `crates/emela-codegen-wasm/data/unicode/17.0.0/`:
//! - bits  0..32: `first` Unicode scalar value (inclusive)
//! - bits 32..56: `last` Unicode scalar value (inclusive, `<= 0x10_FFFF`, fits in 24 bits)
//! - bits 56..64: property class (`u8`; `0` is the default class omitted from the table)

use crate::unicode_tables;

pub(crate) const GCB_COUNT: usize = unicode_tables::GCB.len();
pub(crate) const EXT_PICT_COUNT: usize = unicode_tables::EXTENDED_PICTOGRAPHIC.len();
pub(crate) const INCB_COUNT: usize = unicode_tables::INCB.len();

/// Packs sorted, disjoint `(first, last, class)` ranges into little-endian `u64` records.
pub(crate) fn encode_range_table(ranges: &[(u32, u32, u8)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ranges.len() * 8);
    let mut prev_last: Option<u32> = None;
    for &(first, last, cls) in ranges {
        assert!(
            first <= last && last <= 0x10_FFFF,
            "invalid Unicode range {first:#X}..={last:#X}"
        );
        if let Some(pl) = prev_last {
            assert!(
                pl < first,
                "Unicode ranges not strictly ascending/disjoint: {pl:#X} >= {first:#X}"
            );
        }
        prev_last = Some(last);
        let entry = u64::from(first) | (u64::from(last) << 32) | (u64::from(cls) << 56);
        out.extend_from_slice(&entry.to_le_bytes());
    }
    out
}

pub(crate) fn gcb_table_bytes() -> Vec<u8> {
    encode_range_table(unicode_tables::GCB)
}

pub(crate) fn ext_pict_table_bytes() -> Vec<u8> {
    encode_range_table(unicode_tables::EXTENDED_PICTOGRAPHIC)
}

pub(crate) fn incb_table_bytes() -> Vec<u8> {
    encode_range_table(unicode_tables::INCB)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unicode_tables::{
        GCB_CONTROL, GCB_CR, GCB_EXTEND, GCB_L, GCB_LF, GCB_LV, GCB_LVT, GCB_PREPEND,
        GCB_REGIONAL_INDICATOR, GCB_SPACING_MARK, GCB_T, GCB_V, GCB_ZWJ, INCB_CONSONANT,
        INCB_EXTEND, INCB_LINKER,
    };

    fn decode_u64_table(bytes: &[u8]) -> Vec<u64> {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect()
    }

    fn lookup_packed(table: &[u64], cp: u32) -> u8 {
        if table.is_empty() || cp < (table[0] as u32) {
            return 0;
        }
        let mut lo = 0usize;
        let mut hi = table.len();
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if (table[mid] as u32) <= cp {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let entry = table[lo];
        let last = ((entry << 8) >> 40) as u32;
        if cp <= last { (entry >> 56) as u8 } else { 0 }
    }

    fn utf8_next(bytes: &[u8], i: usize) -> (u32, usize) {
        let b = bytes[i];
        if b < 0x80 {
            (u32::from(b), 1)
        } else if b < 0xE0 {
            (
                (u32::from(b & 0x1F) << 6) | u32::from(bytes[i + 1] & 0x3F),
                2,
            )
        } else if b < 0xF0 {
            (
                (u32::from(b & 0x0F) << 12)
                    | (u32::from(bytes[i + 1] & 0x3F) << 6)
                    | u32::from(bytes[i + 2] & 0x3F),
                3,
            )
        } else {
            (
                (u32::from(b & 0x07) << 18)
                    | (u32::from(bytes[i + 1] & 0x3F) << 12)
                    | (u32::from(bytes[i + 2] & 0x3F) << 6)
                    | u32::from(bytes[i + 3] & 0x3F),
                4,
            )
        }
    }

    fn gcb_packed(gcb: &[u64], cp: u32) -> u8 {
        if cp < 0x80 {
            return match cp {
                0x0D => GCB_CR,
                0x0A => GCB_LF,
                0x00..=0x1F | 0x7F => GCB_CONTROL,
                _ => 0,
            };
        }
        if (0xAC00..=0xD7A3).contains(&cp) {
            return if (cp - 0xAC00).is_multiple_of(28) {
                GCB_LV
            } else {
                GCB_LVT
            };
        }
        lookup_packed(gcb, cp)
    }

    fn is_gcb_control(cls: u8) -> bool {
        cls == GCB_CONTROL || cls == GCB_CR || cls == GCB_LF
    }

    /// Pure-Rust mirror of the emitted AArch64/x86_64 `_em_grapheme_end` algorithm over packed tables.
    fn grapheme_end_packed(
        gcb: &[u64],
        ep_tbl: &[u64],
        incb_tbl: &[u64],
        bytes: &[u8],
        start: usize,
    ) -> usize {
        let n = bytes.len();
        let (cp0, len0) = utf8_next(bytes, start);
        let mut i = start + len0;
        if cp0 < 0x80 && cp0 != 0x0D && (i >= n || bytes[i] < 0x80) {
            return i;
        }
        let mut prev = gcb_packed(gcb, cp0);
        let mut ep = u8::from(lookup_packed(ep_tbl, cp0) != 0);
        let mut ri = u8::from(prev == GCB_REGIONAL_INDICATOR);
        let mut chain = u8::from(lookup_packed(incb_tbl, cp0) == INCB_CONSONANT);
        while i < n {
            let (cp, len) = utf8_next(bytes, i);
            let cls = gcb_packed(gcb, cp);
            let cur = lookup_packed(incb_tbl, cp);
            let pict = lookup_packed(ep_tbl, cp) != 0;
            let no_break = (prev == GCB_CR && cls == GCB_LF)
                || (!is_gcb_control(prev)
                    && !is_gcb_control(cls)
                    && ((prev == GCB_L
                        && (cls == GCB_L || cls == GCB_V || cls == GCB_LV || cls == GCB_LVT))
                        || ((prev == GCB_LV || prev == GCB_V) && (cls == GCB_V || cls == GCB_T))
                        || ((prev == GCB_LVT || prev == GCB_T) && cls == GCB_T)
                        || cls == GCB_EXTEND
                        || cls == GCB_ZWJ
                        || cls == GCB_SPACING_MARK
                        || prev == GCB_PREPEND
                        || (cur == INCB_CONSONANT && chain == 2)
                        || (ep == 2 && pict)
                        || (prev == GCB_REGIONAL_INDICATOR
                            && cls == GCB_REGIONAL_INDICATOR
                            && (ri & 1) == 1)));
            if !no_break {
                return i;
            }
            ep = if pict || (cls == GCB_EXTEND && ep == 1) {
                1
            } else if cls == GCB_ZWJ && ep == 1 {
                2
            } else {
                0
            };
            ri = if cls == GCB_REGIONAL_INDICATOR {
                ri.wrapping_add(1)
            } else {
                0
            };
            chain = if cur == INCB_CONSONANT {
                1
            } else if chain >= 1 && cur == INCB_LINKER {
                2
            } else if chain >= 1 && cur == INCB_EXTEND {
                chain
            } else {
                0
            };
            prev = cls;
            i += len;
        }
        n
    }

    fn grapheme_boundaries_packed(
        gcb: &[u64],
        ep_tbl: &[u64],
        incb_tbl: &[u64],
        s: &str,
    ) -> Vec<usize> {
        let bytes = s.as_bytes();
        let mut bounds = vec![0];
        let mut i = 0;
        while i < bytes.len() {
            i = grapheme_end_packed(gcb, ep_tbl, incb_tbl, bytes, i);
            bounds.push(i);
        }
        bounds
    }

    #[test]
    fn packed_tables_match_all_766_official_grapheme_break_tests() {
        let gcb = decode_u64_table(&gcb_table_bytes());
        let ep = decode_u64_table(&ext_pict_table_bytes());
        let incb = decode_u64_table(&incb_table_bytes());
        assert_eq!(gcb.len(), GCB_COUNT);
        assert_eq!(ep.len(), EXT_PICT_COUNT);
        assert_eq!(incb.len(), INCB_COUNT);

        let text =
            include_str!("../../emela-codegen-wasm/data/unicode/17.0.0/GraphemeBreakTest.txt");
        assert!(text.contains("GraphemeBreakTest-17.0.0.txt"));
        let mut count = 0usize;
        for (line_no, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            count += 1;
            let mut s = String::new();
            let mut expected = Vec::new();
            for token in line.split_whitespace() {
                match token {
                    "÷" => expected.push(s.len()),
                    "×" => {}
                    hex => {
                        let cp = u32::from_str_radix(hex, 16).expect("code point");
                        s.push(char::from_u32(cp).expect("scalar value"));
                    }
                }
            }
            let got = grapheme_boundaries_packed(&gcb, &ep, &incb, &s);
            assert_eq!(
                got,
                expected,
                "GraphemeBreakTest line {} failed for {s:?}: {raw}",
                line_no + 1
            );
        }
        assert_eq!(count, 766);
    }

    fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
        !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
    }

    fn build_numeric_only_module() -> emela_core::Module {
        let mut core = emela_core::Module::default();
        core.functions.alloc(emela_core::Function {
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
        core
    }

    fn build_string_length_module() -> emela_core::Module {
        let mut core = emela_core::Module::default();
        let s_param = core.local("s", emela_core::TypeId::STRING);
        let helper_id = core.functions.alloc(emela_core::Function {
            origin: None,
            name: "str_len".to_owned(),
            exported: false,
            host_exports: Vec::new(),
            type_params: 0,
            set_params: Vec::new(),
            params: vec![s_param],
            ret: emela_core::TypeId::INT,
            fails: false,
            suspends: false,
            constant: false,
            external: None,
            sets: None,
            body: emela_core::Expr::Builtin {
                op: emela_core::Builtin::StringLength,
                ty_args: Vec::new(),
                args: vec![emela_core::Expr::Var(s_param)],
            },
        });
        let ignored = core.local("_", emela_core::TypeId::INT);
        core.functions.alloc(emela_core::Function {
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
                        f: helper_id,
                        ty_args: Vec::new(),
                    },
                    args: vec![emela_core::Expr::Lit(emela_core::Lit::String(
                        "e\u{301}\u{1f469}\u{200d}\u{1f527}".to_owned(),
                    ))],
                    fails: false,
                    suspends: false,
                }),
                body: Box::new(emela_core::Expr::Lit(emela_core::Lit::Unit)),
            },
        });
        core
    }

    #[test]
    fn numeric_only_binary_excludes_unicode_tables_while_string_length_includes_them() {
        use crate::platform::Platform;
        use crate::{Entry, compile_for_platform};

        let gcb = gcb_table_bytes();
        let ep = ext_pict_table_bytes();
        let incb = incb_table_bytes();
        let table_total = gcb.len() + ep.len() + incb.len();
        assert!(
            table_total >= 9 * 1024,
            "expected >= 9 KiB of packed Unicode tables, got {table_total}"
        );

        let numeric = build_numeric_only_module();
        let with_len = build_string_length_module();
        let opts = emela_lir::opt::Options::default();

        for plat in [
            Platform::MacOsArm64,
            Platform::LinuxAarch64,
            Platform::LinuxX86_64,
            Platform::WindowsX86_64,
        ] {
            let num_out =
                compile_for_platform(&numeric, &Entry::Main, plat, false, opts).expect("numeric");
            let str_out = compile_for_platform(&with_len, &Entry::Main, plat, false, opts)
                .expect("string_length");

            assert!(
                !contains_bytes(&num_out.executable, &gcb),
                "{}: numeric-only binary must not embed GCB table",
                plat.name()
            );
            assert!(
                !contains_bytes(&num_out.executable, &ep),
                "{}: numeric-only binary must not embed Extended_Pictographic table",
                plat.name()
            );
            assert!(
                !contains_bytes(&num_out.executable, &incb),
                "{}: numeric-only binary must not embed InCB table",
                plat.name()
            );

            assert!(
                contains_bytes(&str_out.executable, &gcb),
                "{}: String.length binary must embed GCB table",
                plat.name()
            );
            assert!(
                contains_bytes(&str_out.executable, &ep),
                "{}: String.length binary must embed Extended_Pictographic table",
                plat.name()
            );
            assert!(
                contains_bytes(&str_out.executable, &incb),
                "{}: String.length binary must embed InCB table",
                plat.name()
            );

            let delta = str_out.executable.len() as isize - num_out.executable.len() as isize;
            assert!(
                delta >= 9 * 1024,
                "{}: expected String.length binary to be >= 9 KiB larger than numeric-only (numeric={}, string_length={}, delta={})",
                plat.name(),
                num_out.executable.len(),
                str_out.executable.len(),
                delta
            );
            eprintln!(
                "size_delta {}: numeric={}B string_length={}B delta=+{}B (tables={}B)",
                plat.name(),
                num_out.executable.len(),
                str_out.executable.len(),
                delta,
                table_total
            );
        }

        // Verify non-grapheme M4 ops (trim + contains + String ==) do NOT embed UCD tables,
        // while String.chars and String.split DO embed them.
        let mut non_grapheme = emela_core::Module::default();
        let s_p = non_grapheme.local("s", emela_core::TypeId::STRING);
        let t_p = non_grapheme.local("t", emela_core::TypeId::STRING);
        let v_trim = non_grapheme.local("vt", emela_core::TypeId::STRING);
        let v_eq = non_grapheme.local("ve", emela_core::TypeId::BOOL);
        let helper_ng = non_grapheme.functions.alloc(emela_core::Function {
            origin: None,
            name: "ng".to_owned(),
            exported: false,
            host_exports: Vec::new(),
            type_params: 0,
            set_params: Vec::new(),
            params: vec![s_p, t_p],
            ret: emela_core::TypeId::BOOL,
            fails: false,
            suspends: false,
            constant: false,
            external: None,
            sets: None,
            body: emela_core::Expr::Let {
                var: v_trim,
                value: Box::new(emela_core::Expr::Builtin {
                    op: emela_core::Builtin::StringTrim,
                    ty_args: Vec::new(),
                    args: vec![emela_core::Expr::Var(s_p)],
                }),
                body: Box::new(emela_core::Expr::Let {
                    var: v_eq,
                    value: Box::new(emela_core::Expr::Binary {
                        op: emela_core::BinOp::Eq,
                        ty: emela_core::OpTy::String,
                        lhs: Box::new(emela_core::Expr::Var(v_trim)),
                        rhs: Box::new(emela_core::Expr::Var(t_p)),
                    }),
                    body: Box::new(emela_core::Expr::Binary {
                        op: emela_core::BinOp::And,
                        ty: emela_core::OpTy::Bool,
                        lhs: Box::new(emela_core::Expr::Var(v_eq)),
                        rhs: Box::new(emela_core::Expr::Builtin {
                            op: emela_core::Builtin::StringContains,
                            ty_args: Vec::new(),
                            args: vec![emela_core::Expr::Var(s_p), emela_core::Expr::Var(t_p)],
                        }),
                    }),
                }),
            },
        });
        let ng_ign = non_grapheme.local("_", emela_core::TypeId::BOOL);
        non_grapheme.functions.alloc(emela_core::Function {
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
                var: ng_ign,
                value: Box::new(emela_core::Expr::Call {
                    callee: emela_core::Callee::Direct {
                        f: helper_ng,
                        ty_args: Vec::new(),
                    },
                    args: vec![
                        emela_core::Expr::Lit(emela_core::Lit::String(" a ".to_owned())),
                        emela_core::Expr::Lit(emela_core::Lit::String("a".to_owned())),
                    ],
                    fails: false,
                    suspends: false,
                }),
                body: Box::new(emela_core::Expr::Lit(emela_core::Lit::Unit)),
            },
        });

        let build_two_arg_str = |op: emela_core::Builtin, two_args: bool| -> emela_core::Module {
            let mut m = emela_core::Module::default();
            let a = m.local("a", emela_core::TypeId::STRING);
            let b = m.local("b", emela_core::TypeId::STRING);
            let str_list = m
                .types
                .intern(emela_core::Type::List(emela_core::TypeId::STRING));
            let args = if two_args {
                vec![emela_core::Expr::Var(a), emela_core::Expr::Var(b)]
            } else {
                vec![emela_core::Expr::Var(a)]
            };
            let params = if two_args { vec![a, b] } else { vec![a] };
            let h = m.functions.alloc(emela_core::Function {
                origin: None,
                name: "op_fn".to_owned(),
                exported: false,
                host_exports: Vec::new(),
                type_params: 0,
                set_params: Vec::new(),
                params,
                ret: str_list,
                fails: false,
                suspends: false,
                constant: false,
                external: None,
                sets: None,
                body: emela_core::Expr::Builtin {
                    op,
                    ty_args: Vec::new(),
                    args,
                },
            });
            let ign = m.local("_", str_list);
            let call_args = if two_args {
                vec![
                    emela_core::Expr::Lit(emela_core::Lit::String("x".to_owned())),
                    emela_core::Expr::Lit(emela_core::Lit::String(",".to_owned())),
                ]
            } else {
                vec![emela_core::Expr::Lit(emela_core::Lit::String(
                    "x".to_owned(),
                ))]
            };
            m.functions.alloc(emela_core::Function {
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
                    var: ign,
                    value: Box::new(emela_core::Expr::Call {
                        callee: emela_core::Callee::Direct {
                            f: h,
                            ty_args: Vec::new(),
                        },
                        args: call_args,
                        fails: false,
                        suspends: false,
                    }),
                    body: Box::new(emela_core::Expr::Lit(emela_core::Lit::Unit)),
                },
            });
            m
        };

        let chars_mod = build_two_arg_str(emela_core::Builtin::StringChars, false);
        let split_mod = build_two_arg_str(emela_core::Builtin::StringSplit, true);

        for plat in [
            Platform::MacOsArm64,
            Platform::LinuxAarch64,
            Platform::LinuxX86_64,
            Platform::WindowsX86_64,
        ] {
            let ng_out = compile_for_platform(&non_grapheme, &Entry::Main, plat, false, opts)
                .expect("non_grapheme");
            assert!(
                !contains_bytes(&ng_out.executable, &gcb)
                    && !contains_bytes(&ng_out.executable, &ep)
                    && !contains_bytes(&ng_out.executable, &incb),
                "{}: trim/contains/eq must not embed UCD grapheme tables",
                plat.name()
            );
            let chars_out =
                compile_for_platform(&chars_mod, &Entry::Main, plat, false, opts).expect("chars");
            let split_out =
                compile_for_platform(&split_mod, &Entry::Main, plat, false, opts).expect("split");
            assert!(
                contains_bytes(&chars_out.executable, &gcb)
                    && contains_bytes(&chars_out.executable, &ep)
                    && contains_bytes(&chars_out.executable, &incb),
                "{}: String.chars must embed UCD grapheme tables",
                plat.name()
            );
            assert!(
                contains_bytes(&split_out.executable, &gcb)
                    && contains_bytes(&split_out.executable, &ep)
                    && contains_bytes(&split_out.executable, &incb),
                "{}: String.split must embed UCD grapheme tables",
                plat.name()
            );
            eprintln!(
                "size_m4_no_ucd {}: trim+contains+eq={}B chars={}B split={}B",
                plat.name(),
                ng_out.executable.len(),
                chars_out.executable.len(),
                split_out.executable.len()
            );
        }
    }
}
