//! Target-independent differential numeric & IEEE-754 property-based oracle tests.
//!
//! Compares `--target native` (C) and `--target wasm` (when `cc` / `wasmtime` are available)
//! against the Tier-1 `--target js` oracle across normative integer wrapping, `INT_MIN / -1`,
//! shift clamping/defects, and IEEE-754 float comparison/rounding edge cases using `proptest`.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use emela_driver::{
    Analysis, CoreC, CoreJs, CoreWasm, Input, Lower, OsFs, Output, RunOptions, RunOutput, Target,
    cc_command, js_host_program, run, wasmtime_program,
};
use proptest::prelude::*;

type Outcome = (i32, String, String);

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "emela-numeric-proptest-{}-{n}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn have_node() -> bool {
    Command::new(js_host_program())
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn have_cc() -> bool {
    let (cc, flags) = cc_command();
    Command::new(&cc)
        .args(&flags)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn have_wasmtime() -> bool {
    Command::new(wasmtime_program())
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn run_source(tag: &str, src: &str, target: Target) -> Result<Outcome, Box<Analysis>> {
    let work = unique_dir(&format!("{tag}-{target}"));
    let src_path = work.join("main.emel");
    std::fs::write(&src_path, src).expect("write test source");

    let input = Input::resolve(&OsFs, &src_path).expect("resolve single-file input");
    let out_dir = work.join("out");
    let js_host = match target {
        Target::Wasm => wasmtime_program(),
        Target::Js | Target::Native => js_host_program(),
    };
    let options = RunOptions {
        out_dir,
        js_host,
        args: Vec::new(),
        output: Output::Capture,
    };

    let mut frontend = Lower::default().with_target(target).with_optimize(false);
    let (analysis, output) = match target {
        Target::Js => run(
            &OsFs,
            &input,
            &mut frontend,
            &mut CoreJs,
            &options,
            |_, _| {},
        ),
        Target::Native => {
            let mut backend = CoreC::default();
            run(
                &OsFs,
                &input,
                &mut frontend,
                &mut backend,
                &options,
                |_, _| {},
            )
        }
        Target::Wasm => {
            let mut backend = CoreWasm::default();
            run(
                &OsFs,
                &input,
                &mut frontend,
                &mut backend,
                &options,
                |_, _| {},
            )
        }
    };

    let _ = std::fs::remove_dir_all(&work);

    match output {
        Some(RunOutput {
            code,
            stdout,
            stderr,
        }) if !analysis.has_errors() => Ok((
            code,
            String::from_utf8_lossy(&stdout).replace("\r\n", "\n"),
            String::from_utf8_lossy(&stderr).replace("\r\n", "\n"),
        )),
        _ => Err(Box::new(analysis)),
    }
}

fn split_before_defect(stderr: &str) -> (&str, Option<&str>) {
    if let Some(idx) = stderr.find("defect: ") {
        (&stderr[..idx], Some(&stderr[idx..]))
    } else {
        (stderr, None)
    }
}

fn outcomes_match(js: &Outcome, other: &Outcome) -> bool {
    if js.0 != other.0 || js.1 != other.1 {
        return false;
    }
    if js.0 == 101 {
        let (js_pre, js_def) = split_before_defect(&js.2);
        let (ot_pre, ot_def) = split_before_defect(&other.2);
        js_pre == ot_pre && js_def.is_some() && ot_def.is_some()
    } else {
        js.2 == other.2
    }
}

fn assert_targets_match_js(tag: &str, src: &str) -> Result<(), String> {
    if !have_node() {
        return Ok(());
    }
    let js = run_source(tag, src, Target::Js)
        .map_err(|a| format!("[{tag}] JS oracle failed: {:?}", a.diagnostics))?;
    if have_cc() {
        let nat = run_source(tag, src, Target::Native)
            .map_err(|a| format!("[{tag}] native failed: {:?}", a.diagnostics))?;
        if !outcomes_match(&js, &nat) {
            return Err(format!(
                "[{tag}] JS vs native mismatch:\n  JS : {js:?}\n  NAT: {nat:?}\nSource:\n{src}"
            ));
        }
    }
    if have_wasmtime() {
        let wasm = run_source(tag, src, Target::Wasm)
            .map_err(|a| format!("[{tag}] wasm failed: {:?}", a.diagnostics))?;
        if !outcomes_match(&js, &wasm) {
            return Err(format!(
                "[{tag}] JS vs wasm mismatch:\n  JS  : {js:?}\n  WASM: {wasm:?}\nSource:\n{src}"
            ));
        }
    }
    Ok(())
}

#[test]
fn numeric_edge_cases_match_js_oracle() {
    let src = r#"
fn id(v: Int) -> Int { v }
fn main() {
  int_min = id(-2147483647) - 1
  int_max = id(2147483647)
  _ = dbg(int_min / id(-1))
  _ = dbg(int_min % id(-1))
  _ = dbg(int_max + id(1))
  _ = dbg(int_min - id(1))
  _ = dbg(Int.shift_left(id(1), id(31)))
  _ = dbg(Int.shift_left(id(1), id(32)))
  _ = dbg(Int.shift_right(int_min, id(32)))
  _ = dbg(Int.shift_right_unsigned(int_min, id(31)))
  _ = dbg(Float.round(2.5))
  _ = dbg(Float.round(-2.5))
  _ = dbg(Float.floor(-2.1))
  _ = dbg(Float.ceil(2.1))
  ()
}
"#;
    assert_targets_match_js("edge_cases", src).unwrap();
}

fn boundary_int() -> impl Strategy<Value = i32> {
    prop_oneof![
        Just(0),
        Just(1),
        Just(-1),
        Just(2),
        Just(-2),
        Just(31),
        Just(32),
        Just(i32::MAX),
        Just(i32::MIN),
        any::<i32>(),
    ]
}

fn boundary_float_expr() -> impl Strategy<Value = &'static str> {
    prop_oneof![
        Just("0.0"),
        Just("-0.0"),
        Just("0.5"),
        Just("-0.5"),
        Just("2.5"),
        Just("-2.5"),
        Just("2147483647.4"),
        Just("-2147483648.4"),
        Just("2147483648.0"),
        Just("(0.0 / 0.0)"),
        Just("(1.0 / 0.0)"),
        Just("(-1.0 / 0.0)"),
    ]
}

fn emela_i32_lit(v: i32) -> String {
    if v == i32::MIN {
        "(-2147483647 - 1)".to_owned()
    } else {
        v.to_string()
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 12,
        .. ProptestConfig::default()
    })]

    #[test]
    fn proptest_int_ops_and_branches_match_js_oracle(
        a in boundary_int(),
        b in boundary_int(),
        shift in prop_oneof![Just(-1i32), Just(0), Just(1), Just(31), Just(32)],
        op in 0u8..11,
    ) {
        let expr = match op {
            0 => "x + y",
            1 => "x - y",
            2 => "x * y",
            3 => "x / y",
            4 => "x % y",
            5 => "Int.bit_and(x, y)",
            6 => "Int.bit_or(x, y)",
            7 => "Int.bit_xor(x, y)",
            8 => "Int.shift_left(x, s)",
            9 => "Int.shift_right(x, s)",
            _ => "Int.shift_right_unsigned(x, s)",
        };
        let src = format!(
            "fn id(v: Int) -> Int {{ v }}\n\
             fn main() {{\n\
               x = id({a})\n\
               y = id({b})\n\
               s = id({s})\n\
               r = if x < y {{ {expr} }} else {{ ({expr}) + 1 }}\n\
               _ = dbg(r)\n\
             }}\n",
            a = emela_i32_lit(a),
            b = emela_i32_lit(b),
            s = emela_i32_lit(shift),
        );
        if let Err(msg) = assert_targets_match_js("prop_int", &src) {
            prop_assert!(false, "{msg}");
        }
    }

    #[test]
    fn proptest_float_cmp_and_rounding_match_js_oracle(
        a in boundary_float_expr(),
        b in boundary_float_expr(),
        round_op in 0u8..4,
    ) {
        let round_fn = match round_op {
            0 => "Float.floor",
            1 => "Float.ceil",
            2 => "Float.round",
            _ => "Float.truncate",
        };
        let src = format!(
            "fn f(v: Float) -> Float {{ v }}\n\
             fn main() {{\n\
               a = f({a})\n\
               b = f({b})\n\
               _ = dbg(a == b)\n\
               _ = dbg(a != b)\n\
               _ = dbg(a < b)\n\
               _ = dbg(a <= b)\n\
               _ = dbg(a > b)\n\
               _ = dbg(a >= b)\n\
               _ = dbg({round_fn}(a))\n\
             }}\n"
        );
        if let Err(msg) = assert_targets_match_js("prop_float", &src) {
            prop_assert!(false, "{msg}");
        }
    }
}
