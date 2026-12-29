//! Differential parity, strict bidirectional XFAIL ledger, and property-based fuzzer
//! comparing `--target asm` (both `--opt` and `--no-opt`) against the Tier-1 `--target js` oracle.
//!
//! Every normative edge case in `crates/emela-codegen-asm/SPEC_COVERAGE.md` is verified here so
//! spec omissions cannot slip through unnoticed across AArch64 (macOS / Linux) and x86_64
//! (Linux / Windows).

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use emela_driver::{
    Analysis, CoreAsm, CoreJs, Input, Lower, OsFs, Output, RunOptions, RunOutput, Severity, Target,
    run,
};
use proptest::prelude::*;

type Outcome = (i32, String, String);

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("emela-asm-parity-{}-{n}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn require_node_host() -> Option<PathBuf> {
    let host = emela_driver::js_host_program();
    let ok = Command::new(&host)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if ok {
        Some(host)
    } else if std::env::var_os("EMELA_ASM_REQUIRE_NODE").is_some() {
        panic!(
            "EMELA_ASM_REQUIRE_NODE is set, but JS oracle `{}` is not available",
            host.display()
        );
    } else {
        eprintln!(
            "skipping asm_parity: JS oracle `{}` is not installed",
            host.display()
        );
        None
    }
}

fn run_source(
    tag: &str,
    src: &str,
    experimental: &[&str],
    target: Target,
    optimize: bool,
) -> Result<Outcome, Box<Analysis>> {
    let work = unique_dir(&format!("{tag}-{target}-opt{}", usize::from(optimize)));
    let src_path = work.join("main.emel");
    std::fs::write(&src_path, src).expect("write test source");

    let mut input = Input::resolve(&OsFs, &src_path).expect("resolve single-file input");
    input.experimental = experimental.iter().map(|s| (*s).to_owned()).collect();

    let out_dir = work.join("out");
    let options = RunOptions {
        out_dir,
        js_host: emela_driver::js_host_program(),
        args: Vec::new(),
        output: Output::Capture,
    };

    let mut frontend = Lower::default().with_target(target).with_optimize(optimize);
    let (analysis, output) = match target {
        Target::Js => run(
            &OsFs,
            &input,
            &mut frontend,
            &mut CoreJs,
            &options,
            |_, _| {},
        ),
        Target::Asm => {
            let mut backend = CoreAsm::default()
                .with_optimize(optimize)
                .with_leak_check(true);
            run(
                &OsFs,
                &input,
                &mut frontend,
                &mut backend,
                &options,
                |_, _| {},
            )
        }
        Target::Native | Target::Wasm => unreachable!("asm_parity only runs js and asm"),
    };

    let _ = std::fs::remove_dir_all(&work);

    match output {
        Some(RunOutput {
            code,
            stdout,
            stderr,
            ..
        }) if !analysis.has_errors() => Ok((
            code,
            String::from_utf8_lossy(&stdout).replace("\r\n", "\n"),
            String::from_utf8_lossy(&stderr).replace("\r\n", "\n"),
        )),
        _ => Err(Box::new(analysis)),
    }
}

fn diag_summary(analysis: &Analysis) -> Vec<String> {
    analysis
        .diagnostics
        .iter()
        .map(|d| format!("{:?}: {}", d.code, d.message))
        .collect()
}

fn split_before_defect(stderr: &str) -> (&str, Option<&str>) {
    if let Some(idx) = stderr.find("defect: ") {
        (&stderr[..idx], Some(&stderr[idx..]))
    } else {
        (stderr, None)
    }
}

fn outcomes_match(js: &Outcome, asm: &Outcome) -> bool {
    if js.0 != asm.0 || js.1 != asm.1 {
        return false;
    }
    if js.0 == 101 {
        // Spec [target.defect]: exit code 101, all output before `defect: ` must match verbatim,
        // and both targets must report a `defect: ` diagnostic on stderr.
        let (js_pre, js_def) = split_before_defect(&js.2);
        let (asm_pre, asm_def) = split_before_defect(&asm.2);
        js_pre == asm_pre && js_def.is_some() && asm_def.is_some()
    } else {
        js.2 == asm.2
    }
}

/// Runs `src` on `--target js`, `--target asm` (opt), and `--target asm --no-opt`, asserting
/// identical observable behavior across all three.
fn assert_parity(name: &str, src: &str, experimental: &[&str]) {
    if require_node_host().is_none() {
        return;
    }
    let js = run_source(name, src, experimental, Target::Js, true)
        .unwrap_or_else(|a| panic!("[{name}] JS oracle failed: {:?}", diag_summary(&a)));

    for optimize in [true, false] {
        let mode = if optimize { "asm(opt)" } else { "asm(no-opt)" };
        let asm = run_source(name, src, experimental, Target::Asm, optimize).unwrap_or_else(|a| {
            panic!("[{name}] {mode} failed to compile: {:?}", diag_summary(&a))
        });
        assert!(
            outcomes_match(&js, &asm),
            "[{name}] parity mismatch between JS oracle and {mode}:\n  JS : {js:?}\n  ASM: {asm:?}\nSource:\n{src}"
        );
    }
}

// ============================================================================
// Pillar 2A: Normative Spec Differential Parity Suite (JS vs ASM opt & no-opt)
// ============================================================================

#[test]
fn parity_int32_wrapping_div_rem_and_bitops() {
    assert_parity(
        "int32_edges",
        r#"
fn id(x: Int) -> Int { x }

fn main() {
  int_min = id(-2147483647 - 1)
  int_max = id(2147483647)
  _ = dbg(int_max + 1)
  _ = dbg(int_min - 1)
  _ = dbg(-int_min)
  _ = dbg(int_min * -1)
  _ = dbg(int_min / -1)
  _ = dbg(int_min % -1)
  _ = dbg(id(-7) / id(2))
  _ = dbg(id(-7) % id(2))
  _ = dbg(id(7) / id(-2))
  _ = dbg(id(7) % id(-2))
  _ = dbg(Int.bit_and(id(0xF0F0), id(0x0FF0)))
  _ = dbg(Int.bit_or(id(0xF000), id(0x00F0)))
  _ = dbg(Int.bit_xor(id(0xFFFF), id(0x0F0F)))
  _ = dbg(Int.bit_not(id(0)))
  _ = dbg(Int.bit_not(int_max))
}
"#,
        &[],
    );
}

#[test]
fn parity_int64_wrapping_div_rem_and_shifts() {
    assert_parity(
        "int64_edges",
        r#"
fn id64(x: Int64) -> Int64 { x }

fn main() {
  i64_max: Int64 = id64(9223372036854775807)
  i64_min: Int64 = i64_max + 1
  _ = dbg(i64_min)
  _ = dbg(i64_min - 1)
  _ = dbg(-i64_min)
  _ = dbg(i64_min / -1)
  _ = dbg(i64_min % -1)
  _ = dbg(id64(-17) / id64(5))
  _ = dbg(id64(-17) % id64(5))
  _ = dbg(Int64.shift_left(id64(1), 63))
  _ = dbg(Int64.shift_left(id64(1), 64))
  _ = dbg(Int64.shift_right(i64_min, 63))
  _ = dbg(Int64.shift_right(i64_min, 64))
  _ = dbg(Int64.shift_right(id64(12345), 64))
  _ = dbg(Int64.shift_right_unsigned(i64_min, 63))
  _ = dbg(Int64.shift_right_unsigned(i64_min, 64))
  _ = dbg(Int64.bit_not(id64(0)))
}
"#,
        &[],
    );
}

#[test]
fn parity_int32_shifts_and_clamping() {
    assert_parity(
        "int32_shifts",
        r#"
fn id(x: Int) -> Int { x }

fn main() {
  int_min = id(-2147483647 - 1)
  _ = dbg(Int.shift_left(id(1), id(0)))
  _ = dbg(Int.shift_left(id(1), id(31)))
  _ = dbg(Int.shift_left(id(1), id(32)))
  _ = dbg(Int.shift_left(id(1), id(100)))
  _ = dbg(Int.shift_right(int_min, id(0)))
  _ = dbg(Int.shift_right(int_min, id(31)))
  _ = dbg(Int.shift_right(int_min, id(32)))
  _ = dbg(Int.shift_right(id(42), id(32)))
  _ = dbg(Int.shift_right_unsigned(int_min, id(1)))
  _ = dbg(Int.shift_right_unsigned(int_min, id(31)))
  _ = dbg(Int.shift_right_unsigned(int_min, id(32)))
}
"#,
        &[],
    );
}

#[test]
fn parity_unsigned_types_arithmetic_and_shifts() {
    assert_parity(
        "unsigned_edges",
        r#"
fn u8_id(x: UInt8) -> UInt8 { x }
fn u32_id(x: UInt) -> UInt { x }
fn u64_id(x: UInt64) -> UInt64 { x }

fn main() {
  a: UInt8 = u8_id(250)
  b: UInt8 = u8_id(10)
  _ = dbg(a + b)
  _ = dbg(b - a)
  _ = dbg(a * b)
  _ = dbg(a / b)
  _ = dbg(a % b)
  _ = dbg(UInt8.bit_not(u8_id(0)))
  _ = dbg(UInt8.shift_left(u8_id(1), 7))
  _ = dbg(UInt8.shift_left(u8_id(1), 8))
  _ = dbg(UInt8.shift_right(u8_id(255), 4))
  _ = dbg(UInt8.shift_right(u8_id(255), 8))

  x: UInt = u32_id(4294967290)
  y: UInt = u32_id(10)
  _ = dbg(x + y)
  _ = dbg(y - x)
  _ = dbg(x / y)
  _ = dbg(x % y)
  _ = dbg(x > y)
  _ = dbg(UInt.shift_left(u32_id(1), 31))
  _ = dbg(UInt.shift_left(u32_id(1), 32))
  _ = dbg(UInt.shift_right(x, 31))
  _ = dbg(UInt.shift_right(x, 32))

  p: UInt64 = u64_id(18446744073709551610)
  q: UInt64 = u64_id(10)
  _ = dbg(p + q)
  _ = dbg(q - p)
  _ = dbg(p / q)
  _ = dbg(p % q)
  _ = dbg(p > q)
  _ = dbg(UInt64.shift_left(u64_id(1), 63))
  _ = dbg(UInt64.shift_left(u64_id(1), 64))
  _ = dbg(UInt64.shift_right(p, 63))
  _ = dbg(UInt64.shift_right(p, 64))
}
"#,
        &["unsigned-int"],
    );
}

#[test]
fn parity_float_ieee754_nan_inf_signed_zero_and_rounding() {
    assert_parity(
        "float_edges",
        r#"
fn f(x: Float) -> Float { x }

fn main() {
  nan = f(0.0) / f(0.0)
  inf = f(1.0) / f(0.0)
  ninf = f(-1.0) / f(0.0)
  nzero = f(-0.0)
  pzero = f(0.0)

  _ = dbg(nan == nan)
  _ = dbg(nan != nan)
  _ = dbg(nan < 0.0)
  _ = dbg(nan <= 0.0)
  _ = dbg(nan > 0.0)
  _ = dbg(nan >= 0.0)
  _ = dbg(nzero == pzero)
  _ = dbg((f(1.0) / nzero) == ninf)
  _ = dbg((f(1.0) / pzero) == inf)

  # Rounding and exact i32 boundary values
  _ = dbg(Float.floor(f(2.9)))
  _ = dbg(Float.floor(f(-2.1)))
  _ = dbg(Float.floor(f(2147483647.5)))
  _ = dbg(Float.floor(f(-2147483648.0)))

  _ = dbg(Float.ceil(f(2.1)))
  _ = dbg(Float.ceil(f(-2.9)))
  _ = dbg(Float.ceil(f(-2147483648.5)))
  _ = dbg(Float.ceil(f(2147483647.0)))

  # Spec: Float.round uses ties away from zero!
  _ = dbg(Float.round(f(0.5)))
  _ = dbg(Float.round(f(-0.5)))
  _ = dbg(Float.round(f(1.5)))
  _ = dbg(Float.round(f(-1.5)))
  _ = dbg(Float.round(f(2.5)))
  _ = dbg(Float.round(f(-2.5)))
  _ = dbg(Float.round(f(2147483647.4)))
  _ = dbg(Float.round(f(-2147483648.4)))

  _ = dbg(Float.truncate(f(2.9)))
  _ = dbg(Float.truncate(f(-2.9)))
  _ = dbg(Float.truncate(f(2147483647.9)))
  _ = dbg(Float.truncate(f(-2147483648.9)))
}
"#,
        &[],
    );
}

#[test]
fn parity_defects_div_zero_negative_shift_and_float_overflow() {
    let cases: &[(&str, &str, &[&str])] = &[
        (
            "defect_int_div_zero",
            "fn d(a: Int, b: Int) -> Int { a / b }\nfn main() {\n  _ = dbg(1)\n  _ = d(10, 0)\n}\n",
            &[],
        ),
        (
            "defect_int_rem_zero",
            "fn r(a: Int, b: Int) -> Int { a % b }\nfn main() {\n  _ = dbg(2)\n  _ = r(10, 0)\n}\n",
            &[],
        ),
        (
            "defect_int64_div_zero",
            "fn d(a: Int64, b: Int64) -> Int64 { a / b }\nfn main() {\n  _ = d(10, 0)\n}\n",
            &[],
        ),
        (
            "defect_u8_div_zero",
            "fn d(a: UInt8, b: UInt8) -> UInt8 { a / b }\nfn main() {\n  _ = d(10, 0)\n}\n",
            &["unsigned-int"],
        ),
        (
            "defect_int_neg_shift",
            "fn s(a: Int, n: Int) -> Int { Int.shift_left(a, n) }\nfn main() {\n  _ = dbg(3)\n  _ = s(1, -1)\n}\n",
            &[],
        ),
        (
            "defect_u32_neg_shift",
            "fn s(a: UInt, n: Int) -> UInt { UInt.shift_right(a, n) }\nfn main() {\n  _ = s(1, -1)\n}\n",
            &["unsigned-int"],
        ),
        (
            "defect_float_floor_nan",
            "fn f(x: Float) -> Float { x }\nfn main() {\n  _ = Float.floor(f(0.0) / f(0.0))\n}\n",
            &[],
        ),
        (
            "defect_float_floor_overflow",
            "fn f(x: Float) -> Float { x }\nfn main() {\n  _ = Float.floor(f(2147483648.0))\n}\n",
            &[],
        ),
        (
            "defect_float_ceil_underflow",
            "fn f(x: Float) -> Float { x }\nfn main() {\n  _ = Float.ceil(f(-2147483649.0))\n}\n",
            &[],
        ),
        (
            "defect_float_round_overflow",
            "fn f(x: Float) -> Float { x }\nfn main() {\n  _ = Float.round(f(2147483647.5))\n}\n",
            &[],
        ),
        (
            "defect_float_truncate_overflow",
            "fn f(x: Float) -> Float { x }\nfn main() {\n  _ = Float.truncate(f(30000000000.0))\n}\n",
            &[],
        ),
    ];

    for (name, src, exp) in cases {
        assert_parity(name, src, exp);
    }
}

#[test]
fn parity_control_flow_eval_order_exit_code_and_bundled_core_numeric() {
    assert_parity(
        "loop_100k_and_recursion",
        r#"
import Std.Process.{ExitCode, exit_code}

fn fib(n: Int) -> Int {
  if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}

fn sum_to(n: Int) -> Int {
  loop go(i: 0, acc: 0) {
    if i > n { acc } else { go(i + 1, acc + i) }
  }
}

fn main() -> ExitCode {
  _ = dbg(fib(12))
  _ = dbg(sum_to(100000))
  exit_code(42)
}
"#,
        &[],
    );

    assert_parity(
        "eval_order_and_short_circuit",
        r#"
fn trace(tag: Int, val: Int) -> Int {
  _ = dbg(tag)
  val
}

fn trace_bool(tag: Int, val: Bool) -> Bool {
  _ = dbg(tag)
  val
}

fn add3(a: Int, b: Int, c: Int) -> Int { a + b + c }

fn main() {
  _ = dbg(add3(trace(1, 10), trace(2, 20), trace(3, 30)))
  _ = dbg(trace_bool(10, False) && trace_bool(11, True))
  _ = dbg(trace_bool(20, True) || trace_bool(21, False))
  _ = dbg(trace_bool(30, True) && trace_bool(31, False))
  _ = dbg(trace_bool(40, False) || trace_bool(41, True))
}
"#,
        &[],
    );

    // Bundled Core numeric/Ord/Float stdlib functions (exercises monomorphization + trait impls!).
    assert_parity(
        "bundled_core_numeric",
        r#"
fn f(x: Float) -> Float { x }
fn id(x: Int) -> Int { x }

fn main() {
  int_min = id(-2147483647 - 1)
  _ = dbg(Ord.compare(int_min, id(2147483647)) == Less)
  _ = dbg(Ord.compare(id(2), id(1)) == Greater)
  _ = dbg(Ord.compare(id(1), id(1)) == Equal)
  _ = dbg(Int.min(id(-2), id(3)))
  _ = dbg(Int.max(id(-2), id(3)))
  _ = dbg(Int.abs(id(-3)))
  _ = dbg(Int.abs(id(0)))
  _ = dbg(Int.abs(int_min))
  nan = f(0.0) / f(0.0)
  inf = f(1.0) / f(0.0)
  _ = dbg(Float.is_nan(nan))
  _ = dbg(!Float.is_nan(inf))
  _ = dbg(!Float.is_nan(f(-0.0)))
  _ = dbg(Float.compare(nan, nan) == Equal)
  _ = dbg(Float.compare(nan, inf) == Greater)
  _ = dbg(Float.compare(inf, nan) == Less)
  _ = dbg(Float.compare(-inf, inf) == Less)
  _ = dbg(Float.compare(f(2.0), f(1.0)) == Greater)
  _ = dbg(Float.compare(f(0.0), f(-0.0)) == Equal)
  _ = dbg(Float.is_nan(Float.max(nan, f(1.0))))
  _ = dbg(Float.is_nan(Float.max(f(1.0), nan)))
  _ = dbg(Float.min(nan, f(1.0)) == 1.0)
  _ = dbg(Float.min(f(1.0), nan) == 1.0)
  _ = dbg(Float.abs(f(-2.0)) == 2.0)
  _ = dbg(Float.abs(-inf) == inf)
  _ = dbg(Float.is_nan(Float.abs(nan)))
  _ = dbg(f(1.0) / Float.abs(f(-0.0)) == inf)
  _ = dbg(f(1.0) / Float.min(f(-0.0), f(0.0)) == -inf)
  _ = dbg(f(1.0) / Float.max(f(0.0), f(-0.0)) == inf)
}
"#,
        &[],
    );
}

#[test]
fn external_reachability_enforces_e5001_only_when_reachable() {
    // Unreachable `@external` is allowed by spec 12.1 (dead code never binds).
    let unreachable_src = r#"
@external(js, "Math.abs")
fn unused_abs(x: Int) -> Int uses {}

fn main() {
  _ = dbg(123)
}
"#;
    assert_parity("external_unreachable", unreachable_src, &[]);

    // Reachable user `@external` MUST fail with E5001 on `--target asm` (even if trying to spoof
    // an internal `__asm_rt_*` runtime symbol!).
    let spoof_src = r#"
@external(c, "__asm_rt_mem_load64")
fn spoof(addr: Int64, off: Int) -> Int64 uses {}

fn main() {
  _ = dbg(spoof(Int64.from_int(0), 0))
}
"#;
    let spoof_err = run_source("external_spoof_rt", spoof_src, &[], Target::Asm, true)
        .expect_err("user code must not invoke internal __asm_rt_* intrinsics");
    let spoof_codes: Vec<Option<&str>> = spoof_err.diagnostics.iter().map(|d| d.code).collect();
    assert!(
        spoof_codes.contains(&Some("E5001")),
        "expected E5001 for spoofed __asm_rt_*, got: {:?}",
        diag_summary(&spoof_err)
    );

    let spoof_net_src = r#"
@external(c, "__asm_rt_tcp_listen")
fn spoof_listen(port: Int, backlog: Int) -> Int uses {}

fn main() {
  _ = dbg(spoof_listen(18080, 16))
}
"#;
    let spoof_net_err = run_source("external_spoof_net", spoof_net_src, &[], Target::Asm, true)
        .expect_err("user code must not invoke internal __asm_rt_tcp_* intrinsics");
    let spoof_net_codes: Vec<Option<&str>> =
        spoof_net_err.diagnostics.iter().map(|d| d.code).collect();
    assert!(
        spoof_net_codes.contains(&Some("E5001")),
        "expected E5001 for spoofed __asm_rt_tcp_listen, got: {:?}",
        diag_summary(&spoof_net_err)
    );

    // Reachable user `@external` MUST fail with E5001 on `--target asm`.
    let reachable_src = r#"
@external(js, "Math.abs")
fn js_abs(x: Int) -> Int uses {}

fn main() {
  _ = dbg(js_abs(-5))
}
"#;
    let err = run_source("external_reachable", reachable_src, &[], Target::Asm, true)
        .expect_err("reachable user @external must fail on asm");
    let codes: Vec<Option<&str>> = err.diagnostics.iter().map(|d| d.code).collect();
    assert!(
        codes.contains(&Some("E5001")),
        "expected E5001 for reachable @external on asm, got: {:?}",
        diag_summary(&err)
    );
}

#[test]
fn parity_enums_records_recursive_trees_lists_and_closures() {
    assert_parity(
        "enums_records_and_trees",
        r#"
enum Color {
  Red
  Rgb(Int, Int, Int)
}

type Point(x: Int, y: Int)

enum Tree {
  Leaf
  Node(Tree, Int, Tree)
}

fn insert(t: Tree, v: Int) -> Tree {
  t match {
    Leaf -> Node(Leaf, v, Leaf)
    Node(l, x, r) where v < x -> Node(insert(l, v), x, r)
    Node(l, x, r) -> Node(l, x, insert(r, v))
  }
}

fn sum_tree(t: Tree) -> Int {
  t match {
    Leaf -> 0
    Node(l, x, r) -> sum_tree(l) + x + sum_tree(r)
  }
}

fn color_val(c: Color) -> Int {
  c match {
    Red -> 0
    Rgb(r, g, b) -> r * 100 + g * 10 + b
  }
}

fn main() {
  _ = dbg(color_val(Red))
  _ = dbg(color_val(Rgb(1, 2, 3)))
  p = Point(10, 32)
  _ = dbg(p.x + p.y)
  t = Leaf |> insert(5) |> insert(2) |> insert(8) |> insert(1) |> insert(3)
  _ = dbg(sum_tree(t))
}
"#,
        &[],
    );

    assert_parity(
        "lists_and_closures",
        r#"
fn apply(f: fn(Int) -> Int, x: Int) -> Int { f(x) }

fn make_mul(n: Int) -> fn(Int) -> Int {
  |x| x * n
}

fn adder(a: Int) -> fn(Int) -> fn(Int) -> Int {
  |b| |c| a + b + c
}

fn main() {
  k = 10
  _ = dbg(apply(|x| x + k, 5))
  _ = dbg(make_mul(6)(7))
  _ = dbg(adder(10)(20)(12))

  xs = [1, 2, 3, 4, 5]
  ys = List.map(xs, |x| x * 10 + 1)
  total = List.fold(ys, 0, |acc, x| acc + x)
  _ = dbg(total)
  _ = dbg(List.length(xs))
  _ = dbg(List.fold(List.reverse(xs), 0, |acc, x| acc * 10 + x))
}
"#,
        &[],
    );
}

#[test]
fn parity_arrays_and_string_join() {
    assert_parity(
        "arrays_and_string_join",
        r#"
import Std.Array

fn id(x: Int) -> Int { x }

fn main() {
  # String.concat / String.join (and Show for List[Int] which calls StringJoin!)
  _ = dbg(String.concat(["hello ", "asm", "!"]))
  _ = dbg(["a", "b", "c"].join(", "))
  _ = dbg([].join(", "))
  _ = dbg(["solo"].join("-"))
  _ = dbg([1, 2, 3])

  # Array.from_list, size, get, get_or, set (immutable!), slice, concat, map, fold, to_list
  xs = Array.from_list([id(10), id(20), id(30), id(40)])
  _ = dbg(Array.size(xs))
  _ = dbg(Array.get(xs, id(1)).or(-1))
  _ = dbg(Array.get(xs, id(-1)).or(-1))
  _ = dbg(Array.get(xs, id(4)).or(-1))
  v2 = Array.get(xs, id(2)) match {
    Some(x) -> x
    None -> 0
  }
  _ = dbg(v2)

  # Immutable Array.set: original xs must remain unchanged!
  ys = Array.set(xs, id(1), id(99))
  _ = dbg(Array.get(xs, id(1)).or(-1))
  _ = dbg(Array.get(ys, id(1)).or(-1))

  # Array.slice clamping edge cases
  s1 = Array.slice(ys, id(1), id(3))
  s2 = Array.slice(ys, id(-5), id(100))
  s3 = Array.slice(ys, id(3), id(1))
  _ = dbg(Array.to_list(s1))
  _ = dbg(Array.size(s2))
  _ = dbg(Array.size(s3))

  # Array.concat / append / map / fold / reverse
  cat = Array.concat([s1, Array.from_list([id(7), id(8)])])
  _ = dbg(Array.to_list(cat))
  mapped = Array.map(cat, |x| x * 2)
  _ = dbg(Array.fold(mapped, 0, |acc, x| acc + x))
  _ = dbg(Array.to_list(Array.reverse(s1)))
}
"#,
        &[],
    );

    // Array.set out-of-bounds must raise a defect (exit 101) matching JS!
    assert_parity(
        "defect_array_set_oob",
        r#"
import Std.Array

fn id(x: Int) -> Int { x }

fn main() {
  xs = Array.from_list([id(1), id(2)])
  _ = dbg(Array.size(xs))
  _ = Array.set(xs, id(2), id(9))
}
"#,
        &[],
    );

    assert_parity(
        "defect_array_set_negative",
        r#"
import Std.Array

fn id(x: Int) -> Int { x }

fn main() {
  xs = Array.from_list([id(1), id(2)])
  _ = Array.set(xs, id(-1), id(9))
}
"#,
        &[],
    );
}

#[test]
fn parity_string_length_graphemes() {
    // Use explicit Unicode escapes so editors never NFC-normalize decomposing sequences.
    assert_parity(
        "string_length_graphemes",
        r#"
fn pick_piece(i: Int) -> String {
  if i == 0 {
    "e"
  } else if i == 1 {
    "\u{301}"
  } else if i == 2 {
    "\u{1f469}"
  } else if i == 3 {
    "\u{200d}"
  } else if i == 4 {
    "\u{1f527}"
  } else if i == 5 {
    "\r"
  } else {
    "\n"
  }
}

fn build_dynamic(start: Int, count: Int) -> String {
  loop go(i: 0, acc: "") {
    if i >= count {
      acc
    } else {
      go(i + 1, String.append(acc, pick_piece(start + i)))
    }
  }
}

fn measure(s: String) -> Int {
  _ = dbg(String.byte_size(s))
  String.length(s)
}

fn check_case(s: String, expected_len: Int, expected_bytes: Int) -> Int {
  got_len = String.length(s)
  got_bytes = String.byte_size(s)
  if got_len == expected_len && got_bytes == expected_bytes {
    1
  } else {
    _ = dbg(got_len)
    _ = dbg(got_bytes)
    0
  }
}

fn main() {
  # Section 5 M2 normative table (length and byte_size)
  samples = [
    "",
    "hello",
    "\r\n",
    "e\u{301}",
    "\u{e9}",
    "\u{65e5}\u{672c}\u{8a9e}",
    "\u{1f469}\u{200d}\u{1f527}",
    "\u{1f1ef}\u{1f1f5}\u{1f1fa}\u{1f1f8}",
    "A\u{0}B",
    # Hangul L/V/T/LV/LVT (GB6, GB7, GB8)
    "\u{1100}\u{1161}\u{11a8}",
    "\u{ac00}\u{11a8}",
    "\u{ac01}\u{11a8}",
    "\u{ac00}\u{ac00}",
    # Indic GB9c
    "\u{0915}\u{094d}\u{0937}",
    "\u{0915}\u{094d}\u{200d}\u{0937}",
    "\u{0915}\u{094d}\u{0937}\u{0924}\u{094d}\u{0930}\u{093f}\u{092f}",
    # ASCII fast-path edges and control characters (GB3, GB4, GB5)
    "abc\u{301}",
    "\r\n\r\n",
    "\r\r",
    "\ra",
    "\u{0}\u{301}",
    # ZWJ, Extend, SpacingMark, Prepend, Regional Indicator odd/even runs
    "\u{1f3f3}\u{fe0f}\u{200d}\u{1f308}",
    "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}\u{200d}\u{1f466}",
    "\u{1f1ef}\u{1f1f5}\u{1f1fa}\u{1f1f8}\u{1f1eb}\u{1f1f7}",
    "\u{1f1ef}\u{1f1f5}\u{1f1fa}",
    "\u{1f1e6}",
    "\u{600}a",
    "a\u{0903}",
  ]
  _ = dbg(List.fold(samples, 0, |acc, s| acc * 10 + String.length(s)))
  _ = dbg(List.fold(samples, 0, |acc, s| acc + String.byte_size(s)))

  # Explicit per-case assertions matching the section 5 M2 table
  ok = check_case("", 0, 0)
    + check_case("hello", 5, 5)
    + check_case("\r\n", 1, 2)
    + check_case("e\u{301}", 1, 3)
    + check_case("\u{e9}", 1, 2)
    + check_case("\u{65e5}\u{672c}\u{8a9e}", 3, 9)
    + check_case("\u{1f469}\u{200d}\u{1f527}", 1, 11)
    + check_case("\u{1f1ef}\u{1f1f5}\u{1f1fa}\u{1f1f8}", 2, 16)
    + check_case("A\u{0}B", 3, 3)
  _ = dbg(ok)

  # Runtime-constructed dynamic strings inside the same binary (defeats constant folding).
  # Note: Std.Process.Args requires effects/handlers (M7), so dynamic inputs are built via loop/append/join.
  dyn_decomposed = build_dynamic(0, 2)
  dyn_zwj = build_dynamic(2, 3)
  dyn_crlf = build_dynamic(5, 2)
  dyn_joined = String.join(["A", "\u{0}", "B"], "")
  dyn_mixed = String.append(dyn_decomposed, dyn_zwj)
  _ = dbg(measure(dyn_decomposed))
  _ = dbg(measure(dyn_zwj))
  _ = dbg(measure(dyn_crlf))
  _ = dbg(measure(dyn_joined))
  _ = dbg(measure(dyn_mixed))
}
"#,
        &[],
    );
}

#[test]
fn parity_string_chars_and_empty_split() {
    assert_parity(
        "string_chars_and_empty_split",
        r#"
fn pick_piece(i: Int) -> String {
  if i == 0 {
    "e"
  } else if i == 1 {
    "\u{301}"
  } else if i == 2 {
    "\u{1f469}"
  } else if i == 3 {
    "\u{200d}"
  } else if i == 4 {
    "\u{1f527}"
  } else if i == 5 {
    "\u{0}"
  } else {
    "B"
  }
}

fn build_dynamic(start: Int, count: Int) -> String {
  loop go(i: 0, acc: "") {
    if i >= count {
      acc
    } else {
      go(i + 1, String.append(acc, pick_piece(start + i)))
    }
  }
}

fn check_roundtrip(s: String) -> Int {
  cs = String.chars(s)
  sp = String.split(s, "")
  rebuilt = String.join(cs, "")
  same_text = if rebuilt == s { 1 } else { 0 }
  same_bytes = if String.byte_size(rebuilt) == String.byte_size(s) { 1 } else { 0 }
  same_split = if String.join(cs, "|") == String.join(sp, "|") { 1 } else { 0 }
  same_len = if List.length(cs) == String.length(s) { 1 } else { 0 }
  same_text + same_bytes + same_split + same_len
}

fn main() {
  samples = [
    "",
    "hello",
    "\r\n",
    "e\u{301}",
    "\u{e9}",
    "\u{65e5}\u{672c}\u{8a9e}",
    "\u{1f469}\u{200d}\u{1f527}",
    "\u{1f1ef}\u{1f1f5}\u{1f1fa}\u{1f1f8}",
    "A\u{0}B",
    # Hangul L/V/T/LV/LVT
    "\u{1100}\u{1161}\u{11a8}",
    "\u{ac00}\u{11a8}",
    "\u{ac01}\u{11a8}",
    "\u{ac00}\u{ac00}",
    # Indic GB9c
    "\u{0915}\u{094d}\u{0937}",
    "\u{0915}\u{094d}\u{200d}\u{0937}",
  ]
  _ = dbg(List.length(String.chars("")))
  _ = dbg(List.length(String.split("", "")))
  _ = dbg(List.fold(samples, 0, |acc, s| acc + check_roundtrip(s)))
  _ = dbg(String.join(String.chars("e\u{301}\u{1f469}\u{200d}\u{1f527}\u{1f1ef}\u{1f1f5}"), "|"))
  _ = dbg(String.join(String.split("A\u{0}B\r\n", ""), "|"))

  # Dynamic runtime-constructed strings inside the same binary
  d1 = build_dynamic(0, 5)
  d2 = String.join(["A", build_dynamic(5, 2)], "")
  _ = dbg(check_roundtrip(d1))
  _ = dbg(check_roundtrip(d2))
  _ = dbg(String.join(String.chars(d1), "|"))
  _ = dbg(String.byte_size(String.join(String.split(d2, ""), "")))
}
"#,
        &[],
    );
}

#[test]
fn parity_string_search_split_trim_ascii_codepoints_and_cmp() {
    assert_parity(
        "string_search_split_trim_ascii_codepoints_and_cmp",
        r##"
fn b2i(b: Bool) -> Int { if b { 1 } else { 0 } }

# Leaf-shaped helper using PrimTy::String comparisons (regression-tests fn_has_calls).
fn cmp_leaf(a: String, b: String) -> Int {
  b2i(a == b) * 1
    + b2i(a != b) * 2
    + b2i(a < b) * 4
    + b2i(a <= b) * 8
    + b2i(a > b) * 16
    + b2i(a >= b) * 32
}

fn check_split(s: String, sep: String) -> Int {
  parts = String.split(s, sep)
  rejoined = String.join(parts, sep)
  ok_rt = if rejoined == s { 1 } else { 0 }
  ok_bs = if String.byte_size(rejoined) == String.byte_size(s) { 1 } else { 0 }
  _ = dbg(List.length(parts))
  ok_rt + ok_bs
}

fn opt_bytes(o: Option[String]) -> Int {
  o match {
    Some(s) -> String.byte_size(s)
    None -> -1
  }
}

fn opt_cp_eq(cp: Int) -> Int {
  String.from_code_point(cp) match {
    Some(s) -> String.code_points(s) match {
      [got] -> if got == cp { 1 } else { 0 }
      _ -> 0
    }
    None -> 0
  }
}

fn main() {
  # Search: contains, starts_with, ends_with (code point sequences, no NFC, internal NUL)
  _ = dbg(b2i(String.contains("", "")))
  _ = dbg(b2i(String.contains("abc", "")))
  _ = dbg(b2i(String.contains("", "a")))
  _ = dbg(b2i(String.contains("abc", "abcd")))
  _ = dbg(b2i(String.contains("e\u{301}", "e")))
  _ = dbg(b2i(String.contains("e\u{301}", "\u{301}")))
  _ = dbg(b2i(String.contains("\u{e9}", "e\u{301}")))
  _ = dbg(b2i(String.contains("A\u{0}B", "\u{0}B")))
  _ = dbg(b2i(String.starts_with("e\u{301}", "e")))
  _ = dbg(b2i(String.starts_with("e\u{301}", "\u{301}")))
  _ = dbg(b2i(String.starts_with("", "")))
  _ = dbg(b2i(String.starts_with("a", "ab")))
  _ = dbg(b2i(String.ends_with("e\u{301}", "\u{301}")))
  _ = dbg(b2i(String.ends_with("e\u{301}", "e")))
  _ = dbg(b2i(String.ends_with("A\u{0}B", "\u{0}B")))
  _ = dbg(b2i(String.ends_with("a", "ba")))

  # Non-empty split + round-trip
  _ = dbg(check_split("", ","))
  _ = dbg(check_split(",", ","))
  _ = dbg(check_split("a,,b", ","))
  _ = dbg(check_split("a,b,", ","))
  _ = dbg(check_split("e\u{301}x", "\u{301}"))
  _ = dbg(check_split("A\u{0}B\u{0}", "\u{0}"))
  _ = dbg(String.join(String.split("a,b,,c,", ","), "|"))
  _ = dbg(String.join(String.split("e\u{301}x", "\u{301}"), "|"))

  # Trim: all 25 Unicode White_Space scalars on both ends; keep U+FEFF and U+200B
  ws = "\u{9}\u{a}\u{b}\u{c}\u{d} \u{85}\u{a0}\u{1680}\u{2000}\u{2001}\u{2002}\u{2003}\u{2004}\u{2005}\u{2006}\u{2007}\u{2008}\u{2009}\u{200a}\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}"
  _ = dbg(String.byte_size(String.trim(ws)))
  _ = dbg(String.byte_size(String.trim("")))
  _ = dbg(String.trim(String.join([ws, "hi \u{0} mid", ws], "")))
  _ = dbg(String.byte_size(String.trim(String.join([ws, "\u{feff}", ws], ""))))
  _ = dbg(String.byte_size(String.trim(String.join([ws, "\u{200b}", ws], ""))))
  _ = dbg(b2i(String.trim("\u{feff}ok\u{200b}") == "\u{feff}ok\u{200b}"))

  # ASCII case conversion (boundaries, non-ASCII untouched, internal NUL untouched, immutability)
  orig = "@AZ[`az{\u{c9}\u{e9}\u{3a9}\u{65e5}\u{1f469}\u{200d}\u{1f527}\u{0}A"
  lo = String.to_ascii_lowercase(orig)
  up = String.to_ascii_uppercase(orig)
  _ = dbg(lo)
  _ = dbg(up)
  _ = dbg(b2i(orig == "@AZ[`az{\u{c9}\u{e9}\u{3a9}\u{65e5}\u{1f469}\u{200d}\u{1f527}\u{0}A"))
  _ = dbg(String.byte_size(lo))
  _ = dbg(String.byte_size(up))

  # Code points and from_code_point boundaries + invalid inputs
  cps = [0, 0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xe000, 0xffff, 0x10000, 0x10ffff]
  _ = dbg(List.fold(cps, 0, |acc, c| acc + opt_cp_eq(c)))
  _ = dbg(opt_bytes(String.from_code_point(0)))
  _ = dbg(opt_bytes(String.from_code_point(0x7f)))
  _ = dbg(opt_bytes(String.from_code_point(0x80)))
  _ = dbg(opt_bytes(String.from_code_point(0x800)))
  _ = dbg(opt_bytes(String.from_code_point(0x10ffff)))
  _ = dbg(opt_bytes(String.from_code_point(-1)))
  _ = dbg(opt_bytes(String.from_code_point(0xd800)))
  _ = dbg(opt_bytes(String.from_code_point(0xdfff)))
  _ = dbg(opt_bytes(String.from_code_point(0x110000)))
  _ = dbg(List.fold(String.code_points("A\u{0}\u{e9}\u{3042}\u{1f600}"), 0, |acc, c| acc * 31 + c))

  # String comparisons (empty, equal, prefix, internal NUL, no NFC, UTF-8 scalar order)
  _ = dbg(cmp_leaf("", ""))
  _ = dbg(cmp_leaf("abc", "abc"))
  _ = dbg(cmp_leaf("ab", "abc"))
  _ = dbg(cmp_leaf("abc", "ab"))
  _ = dbg(cmp_leaf("a\u{0}a", "a\u{0}b"))
  _ = dbg(cmp_leaf("e\u{301}", "\u{e9}"))
  _ = dbg(cmp_leaf("a", "\u{e9}"))
  _ = dbg(cmp_leaf("\u{e9}", "\u{3042}"))
  _ = dbg(cmp_leaf("\u{3042}", "\u{1f600}"))

  # ShowString escaping parity (`"`, `\`, `#{`, `#`, `\n`, `\t`, `\r`, control bytes)
  _ = dbg("\"\\\#{x}#x\n\t\r\u{0}\u{b}\u{1f}\u{7f}")
  _ = dbg("#")
}
"##,
        &[],
    );
}

#[test]
fn parity_float_to_string_and_dbg() {
    assert_parity(
        "float_to_string_and_dbg",
        r##"
fn f(x: Float) -> Float { x }
fn show(x: Float) -> String { Float.to_string(f(x)) }

fn main() {
  _ = dbg(f(0.0))
  _ = dbg(f(-0.0))
  _ = dbg(f(1.0))
  _ = dbg(f(-1.0))
  _ = dbg(f(1.25))
  _ = dbg(f(0.1))
  _ = dbg(f(0.2))
  _ = dbg(f(0.1) + f(0.2))
  _ = dbg(f(0.3))
  _ = dbg(f(0.0) / f(0.0))
  _ = dbg(f(1.0) / f(0.0))
  _ = dbg(f(-1.0) / f(0.0))
  _ = dbg(f(5.0e-324))
  _ = dbg(f(2.225073858507201e-308))
  _ = dbg(f(2.2250738585072014e-308))
  _ = dbg(f(1.7976931348623157e+308))
  _ = dbg(f(-1.7976931348623157e+308))
  _ = dbg(f(1.0e-6))
  _ = dbg(f(1.0e-7))
  _ = dbg(f(9.999999999999999e-7))
  _ = dbg(f(1.0e20))
  _ = dbg(f(1.0e21))
  _ = dbg(f(999999999999999900000.0))
  _ = dbg(f(1.0e-100))
  _ = dbg(f(1.0e100))
  _ = dbg(f(1234567890123456.0))
  _ = dbg(show(1.25))
  _ = dbg("#{f(0.1)}|#{f(-0.0)}|#{f(1.0e21)}|#{f(1.0e-7)}|#{f(5.0e-324)}")
}
"##,
        &[],
    );
}

#[test]
fn parity_perceus_rc_ownership_cow_and_deep_drop() {
    assert_parity(
        "perceus_rc_ownership",
        r##"
import Std.Array.{Array}

enum Boxed {
  Empty
  Pair(String, List[String])
}

enum Tree {
  Leaf(Int)
  Node(String, Tree, Tree)
}

fn mk_str_list(n: Int) -> List[String] {
  loop go(i: 0, acc: []) {
    if i >= n { acc } else { go(i + 1, ["item-#{i}", ..acc]) }
  }
}

fn build_str_tree(depth: Int, seed: Int) -> Tree {
  if depth <= 0 {
    Leaf(seed)
  } else {
    ns = seed * 1664525 + 1013904223
    Node("n", build_str_tree(depth - 1, ns), build_str_tree(depth - 1, ns + 1))
  }
}

fn sum_str_tree(t: Tree) -> Int {
  t match {
    Leaf(v) -> v
    Node(s, l, r) -> String.byte_size(s) + sum_str_tree(l) + sum_str_tree(r)
  }
}

fn mk_ints(n: Int) -> List[Int] {
  loop go(i: 0, acc: []) {
    if i >= n { acc } else { go(i + 1, [i % 97, ..acc]) }
  }
}

fn make_adder(prefix: String, tag: Int) -> fn(Int) -> String {
  |x| "#{prefix}:#{tag + x}"
}

fn early_branch(flag: Bool, s: String) -> String {
  b = Pair(s, [s, "tail"])
  if flag {
    b match {
      Empty -> "empty"
      Pair(h, xs) -> String.join([h, ..xs], ",")
    }
  } else {
    "skipped"
  }
}

fn cow_and_unique_array_ops() -> Int {
  # Unique in-place Array.set over 10,000 updates on Array[String].
  base = Array.from_list(["a", "b", "c", "d"])
  updated = loop go(i: 0, arr: base) {
    if i >= 10000 {
      arr
    } else {
      go(i + 1, Array.set(arr, i % 4, "v#{i % 13}"))
    }
  }
  # Self-aliasing unique update: a[0] = a[0] must dup before drop!
  aliased = Array.set(updated, 0, Array.get(updated, 0).or("none"))

  # Shared COW Array.set: original must remain unchanged.
  shared_a = Array.from_list(["x", "y", "z"])
  shared_b = Array.set(shared_a, 1, "CHANGED")
  cow_ok = if Array.get(shared_a, 1).or("") == "y" && Array.get(shared_b, 1).or("") == "CHANGED" {
    1
  } else {
    0
  }

  # All Array builtins on Array[String] and Array[Int] (incl. ArrayMapRange fusion under --opt).
  sl = Array.slice(shared_b, 0, 2)
  cc = Array.concat([sl, Array.from_list(["w"])])
  lst = Array.to_list(cc)
  mr_s = Array.from_list(List.map(List.range(0, 4), |i| "m#{i}"))
  mr_i = Array.from_list(List.map(List.range(0, 5), |i| i * 3))
  ai = Array.concat([Array.from_list([10, 20]), Array.slice(mr_i, 1, 4)])

  # Huge (> 1 MiB) Array[Int] exercising bin=63 OS map/unmap (plus cons-builder fusion under --opt).
  huge_sum = loop iter(k: 0, acc: 0) {
    if k >= 3 {
      acc
    } else {
      big = Array.from_list(mk_ints(200000))
      iter(k + 1, acc + Array.size(big) + Array.get(big, 199999).or(0))
    }
  }

  String.byte_size(String.join(lst, "|"))
    + String.byte_size(Array.get(aliased, 0).or(""))
    + String.byte_size(Array.get(mr_s, 3).or(""))
    + Array.size(ai)
    + cow_ok
    + huge_sum
}

fn main() {
  # Closures capturing String + Int
  f = make_adder("hi", 10)
  _ = dbg(f(5))
  _ = dbg(early_branch(True, "ok"))
  _ = dbg(early_branch(False, "drop"))

  # Deep iterative drop of 100,000-element List[String]
  big_list = mk_str_list(100000)
  _ = dbg(List.length(big_list))

  # Repeated depth-14 Tree build + drop (16,383 nodes per tree)
  tree_acc = loop tr(k: 0, acc: 0) {
    if k >= 4 {
      acc
    } else {
      t = build_str_tree(14, k + 1)
      tr(k + 1, acc + (sum_str_tree(t) % 1000))
    }
  }
  _ = dbg(tree_acc)

  _ = dbg(cow_and_unique_array_ops())
}
"##,
        &[],
    );
}

// ============================================================================
// Pillar 2B: Strict Bidirectional XFAIL Burndown Ledger
// ============================================================================

/// Features not yet implemented on `--target asm`.
///
/// Rules enforced by `xfail_ledger_is_strict_and_bidirectional`:
/// 1. Every snippet MUST compile and run cleanly on `--target js` and match its expected
///    exit code, stdout, and stderr verbatim.
/// 2. Every snippet MUST fail to compile on `--target asm` under BOTH `--opt` and `--no-opt`
///    with an uncoded `Unsupported` error diagnostic (never parse/type/E5001/internal errors)
///    matching `expected_asm_diag_substrings`.
/// 3. If a snippet unexpectedly starts passing on `--target asm` in either optimization mode,
///    THIS TEST FAILS so you must remove it from `XFAIL_CASES` and promote it to the parity suite!
#[allow(dead_code)]
struct XfailCase {
    name: &'static str,
    src: &'static str,
    expected_js_exit: i32,
    expected_js_stdout: &'static str,
    expected_js_stderr: &'static str,
    expected_asm_diag_substrings: &'static [&'static str],
}

const XFAIL_CASES: &[XfailCase] = &[];

#[test]
fn xfail_ledger_is_strict_and_bidirectional() {
    if require_node_host().is_none() {
        return;
    }
    for case in XFAIL_CASES {
        let name = case.name;
        // 1. Must be valid Emela on the JS oracle and match the expected observable outcome.
        let js = run_source(&format!("xfail_js_{name}"), case.src, &[], Target::Js, true)
            .unwrap_or_else(|a| panic!("[xfail:{name}] JS oracle failed: {:?}", diag_summary(&a)));
        let expected_js = (
            case.expected_js_exit,
            case.expected_js_stdout.to_owned(),
            case.expected_js_stderr.to_owned(),
        );
        assert_eq!(
            js, expected_js,
            "[xfail:{name}] JS oracle outcome drifted from expected value"
        );

        // 2. Must still fail compilation on `--target asm` under BOTH opt and no-opt with the
        //    expected unsupported-feature diagnostic (never an unrelated error or silent pass).
        for optimize in [true, false] {
            let mode = if optimize { "opt" } else { "no-opt" };
            match run_source(
                &format!("xfail_asm_{name}_{mode}"),
                case.src,
                &[],
                Target::Asm,
                optimize,
            ) {
                Ok(outcome) => panic!(
                    "[xfail:{name}:{mode}] UNEXPECTED PASS on --target asm ({outcome:?})! \
                     Remove `{name}` from XFAIL_CASES (or narrow it) and promote it to the parity suite."
                ),
                Err(analysis) => {
                    let errors: Vec<_> = analysis
                        .diagnostics
                        .iter()
                        .filter(|d| d.severity == Severity::Error)
                        .collect();
                    assert!(
                        !errors.is_empty(),
                        "[xfail:{name}:{mode}] failed without an error diagnostic: {:?}",
                        diag_summary(&analysis)
                    );
                    for err in &errors {
                        assert!(
                            err.code.is_none(),
                            "[xfail:{name}:{mode}] unexpected coded error {:?}: {}",
                            err.code,
                            err.message
                        );
                        assert!(
                            !err.message.to_ascii_lowercase().contains("internal error"),
                            "[xfail:{name}:{mode}] internal error masquerading as XFAIL: {}",
                            err.message
                        );
                    }
                    let matched = errors.iter().any(|err| {
                        case.expected_asm_diag_substrings
                            .iter()
                            .all(|needle| err.message.contains(needle))
                    });
                    assert!(
                        matched,
                        "[xfail:{name}:{mode}] diagnostics did not match expected unsupported reason {:?}: {:?}",
                        case.expected_asm_diag_substrings,
                        diag_summary(&analysis)
                    );
                }
            }
        }
    }
}

// ============================================================================
// Pillar 2C: Proptest Differential Fuzzer (Random Programs vs JS Oracle)
// ============================================================================

fn boundary_int() -> impl Strategy<Value = i32> {
    prop_oneof![
        Just(0),
        Just(1),
        Just(-1),
        Just(2),
        Just(-2),
        Just(7),
        Just(-7),
        Just(31),
        Just(32),
        Just(63),
        Just(64),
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
        Just("1.5"),
        Just("-1.5"),
        Just("2.5"),
        Just("-2.5"),
        Just("2147483647.4"),
        Just("2147483647.5"),
        Just("-2147483648.4"),
        Just("-2147483648.5"),
        Just("2147483648.0"),
        Just("-2147483649.0"),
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
        cases: 24,
        .. ProptestConfig::default()
    })]

    #[test]
    fn proptest_int_ops_and_branches_match_js_oracle(
        a in boundary_int(),
        b in boundary_int(),
        shift in prop_oneof![Just(-1i32), Just(0), Just(1), Just(15), Just(31), Just(32), Just(40)],
        op in 0u8..11,
    ) {
        if require_node_host().is_none() {
            return Ok(());
        }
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
        let js = run_source("prop_int", &src, &[], Target::Js, true)
            .expect("generated int program must run on JS");
        let asm = run_source("prop_int", &src, &[], Target::Asm, false)
            .expect("generated int program must compile on ASM");
        prop_assert!(
            outcomes_match(&js, &asm),
            "proptest int mismatch:\n  JS : {:?}\n  ASM: {:?}\nSource:\n{}",
            js, asm, src
        );
    }

    #[test]
    fn proptest_float_cmp_and_rounding_match_js_oracle(
        a in boundary_float_expr(),
        b in boundary_float_expr(),
        round_op in 0u8..4,
    ) {
        if require_node_host().is_none() {
            return Ok(());
        }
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
        let js = run_source("prop_float", &src, &[], Target::Js, true)
            .expect("generated float program must run on JS");
        let asm = run_source("prop_float", &src, &[], Target::Asm, false)
            .expect("generated float program must compile on ASM");
        prop_assert!(
            outcomes_match(&js, &asm),
            "proptest float mismatch:\n  JS : {:?}\n  ASM: {:?}\nSource:\n{}",
            js, asm, src
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 40,
        .. ProptestConfig::default()
    })]

    #[test]
    fn proptest_float_to_string_matches_js_oracle(
        bits in prop::collection::vec(any::<u64>(), 5),
    ) {
        if require_node_host().is_none() {
            return Ok(());
        }
        let mut lines = String::new();
        for b in bits {
            let x = f64::from_bits(b);
            let expr = if x.is_nan() {
                "(f(0.0) / f(0.0))".to_owned()
            } else if x == f64::INFINITY {
                "(f(1.0) / f(0.0))".to_owned()
            } else if x == f64::NEG_INFINITY {
                "(f(-1.0) / f(0.0))".to_owned()
            } else if x == 0.0 {
                if x.is_sign_negative() { "-0.0".to_owned() } else { "0.0".to_owned() }
            } else {
                let raw = format!("{x:?}");
                let s = if let Some(pos) = raw.find('e')
                    && !raw[..pos].contains('.')
                {
                    format!("{}.0{}", &raw[..pos], &raw[pos..])
                } else {
                    raw
                };
                if s.starts_with('-') { format!("({s})") } else { s }
            };
            lines.push_str(&format!("  _ = dbg(f({expr}))\n"));
        }
        let src = format!("fn f(v: Float) -> Float {{ v }}\nfn main() {{\n{lines}}}\n");
        let js = run_source("prop_fts_js", &src, &[], Target::Js, true)
            .expect("generated float_to_string program must run on JS");
        for optimize in [true, false] {
            let asm = run_source("prop_fts_asm", &src, &[], Target::Asm, optimize)
                .expect("generated float_to_string program must compile on ASM");
            prop_assert!(
                outcomes_match(&js, &asm),
                "proptest float_to_string mismatch (opt={}):\n  JS : {:?}\n  ASM: {:?}\nSource:\n{}",
                optimize, js, asm, src
            );
        }
    }
}

#[test]
fn parity_array_set_inplace_and_cow_aliasing() {
    assert_parity(
        "array_set_inplace_and_cow",
        r#"
import Std.Array.{Array}

fn fill_linear(a: Array[Int], i: Int, n: Int) -> Array[Int] {
  if i >= n {
    a
  } else {
    fill_linear(Array.set(a, i, i * 3 + 1), i + 1, n)
  }
}

fn main() {
  # 1. Linear rc==1 in-place fill
  a1 = fill_linear(Array.repeat(0, 8), 0, 8)
  _ = dbg(Array.get(a1, 0).or(-1))
  _ = dbg(Array.get(a1, 7).or(-1))

  # 2. Direct sharing (rc > 1): mutating b must not corrupt a1
  b1 = Array.set(a1, 0, 999)
  _ = dbg(Array.get(a1, 0).or(-1))
  _ = dbg(Array.get(b1, 0).or(-1))

  # 3. Escaping into Option, Tuple, List, Closure (RC-counted container pinning)
  base = Array.from_list([10, 20, 30])
  wrapped = Some(base)
  pair = (base, 1)
  lst = [base]
  getter = || Array.get(base, 1).or(-1)
  m1 = wrapped match {
    None -> base
    Some(x) -> Array.set(x, 1, 777)
  }
  (p_arr, _) = pair
  m2 = Array.set(p_arr, 0, 555)
  _ = dbg(Array.get(base, 0).or(-1))
  _ = dbg(Array.get(base, 1).or(-1))
  _ = dbg(Array.get(m1, 1).or(-1))
  _ = dbg(Array.get(m2, 0).or(-1))
  _ = dbg(getter())
  _ = dbg(List.length(lst))

  # 4. Linear accumulator inside Array.fold
  idxs = Array.from_list([0, 1, 2, 1, 0, 2, 2])
  hist = Array.fold(idxs, Array.repeat(0, 3), |acc, k| {
    cur = Array.get(acc, k).or(0)
    Array.set(acc, k, cur + 1)
  })
  _ = dbg(Array.get(hist, 0).or(-1))
  _ = dbg(Array.get(hist, 1).or(-1))
  _ = dbg(Array.get(hist, 2).or(-1))

  # 5. Nested Array[Array[Int]] created via Array.repeat
  nested = Array.repeat(Array.from_list([1, 2]), 3)
  inner0 = Array.get(nested, 0).or(Array.from_list([]))
  inner0_mod = Array.set(inner0, 0, 42)
  inner1 = Array.get(nested, 1).or(Array.from_list([]))
  _ = dbg(Array.get(inner0_mod, 0).or(-1))
  _ = dbg(Array.get(inner1, 0).or(-1))
}
"#,
        &[],
    );
}

#[test]
fn parity_scalar_record_edges() {
    assert_parity(
        "record_recur",
        r#"
type Point(x: Int, y: Int)

fn walk(n: Int, a: Point, b: Point) -> Int {
  if n <= 0 {
    a.x + b.y
  } else if n % 4 == 0 {
    walk(n - 1, a, a)
  } else {
    walk(n - 1, Point(x: a.y + b.x, y: a.x + b.y + n), a)
  }
}

fn main() {
  _ = dbg(walk(1000, Point(x: 1, y: 2), Point(x: 3, y: 4)))
}
"#,
        &[],
    );
    assert_parity(
        "record_escape",
        r#"
type Point(x: Int, y: Int)

fn make(x: Int) -> Point {
  Point(x: x, y: x + 1)
}

fn read(p: Point) -> Int {
  p.x + p.y
}

fn main() {
  _ = dbg(read(make(41)))
}
"#,
        &[],
    );
}

#[test]
fn parity_perceus_rc_reuse_and_escaping_records() {
    assert_parity(
        "perceus_rc_escaping_and_shared_records",
        r#"
import Std.Array

type Pair(x: Int, y: Int)
type Vec3(x: Float, y: Float, z: Float)

enum Shape {
  Empty
  Dot(Int)
  Rect(Int, Int, Int)
}

# 1. Escaping (returned) record loop: exercises Perceus static reuse + free-list recycling!
fn step_pair(n: Int, p: Pair) -> Pair {
  if n <= 0 {
    p
  } else {
    step_pair(n - 1, Pair(x: p.y, y: p.x + p.y + n))
  }
}

# 2. Escaping dynamically-shared record loop: exercises BOTH rc==1 recycle AND rc>1 dec!
fn step_shared(n: Int, a: Pair, b: Pair) -> Pair {
  if n <= 0 {
    Pair(x: a.x + b.x, y: a.y + b.y)
  } else if n % 4 == 0 {
    step_shared(n - 1, a, a)
  } else {
    step_shared(n - 1, Pair(x: a.y + b.x, y: a.x + b.y + n), a)
  }
}

# 3. Non-escaping Float record across calls/loops: exercises generalized scalarize_record_calls!
fn step_vec3(n: Int, v: Vec3) -> Float {
  if n <= 0 {
    v.x + v.y + v.z
  } else {
    step_vec3(n - 1, Vec3(x: v.x + 0.5, y: v.y - 0.25, z: v.z + 1.0))
  }
}

# 4. Multi-variant Block enum switching sizes across iterations (bin-checked dynamic reuse!)
fn step_shape(n: Int, s: Shape, acc: Int) -> Int {
  if n <= 0 {
    acc
  } else {
    next = if n % 3 == 0 {
      Empty
    } else if n % 3 == 1 {
      Dot(n)
    } else {
      Rect(n, n + 1, n + 2)
    }
    v = s match {
      Empty -> 0
      Dot(a) -> a
      Rect(a, b, c) -> a + b + c
    }
    step_shape(n - 1, next, acc + v)
  }
}

# 5. Negative & INT_MIN power-of-2 modulo zero checks
fn check_mod_zero(x: Int) -> Int {
  a = if x % 4 == 0 { 1 } else { 0 }
  b = if x % 8 != 0 { 2 } else { 0 }
  c = if x % 2 == 0 { 4 } else { 0 }
  a + b + c
}

fn id(x: Int) -> Int { x }

fn main() {
  r1 = step_pair(5000, Pair(x: 1, y: 2))
  _ = dbg(r1.x)
  _ = dbg(r1.y)

  r2 = step_shared(5000, Pair(x: 1, y: 2), Pair(x: 3, y: 4))
  _ = dbg(r2.x)
  _ = dbg(r2.y)

  _ = dbg(Float.round(step_vec3(1000, Vec3(x: 1.0, y: 2.0, z: 3.0)) * 100.0))
  _ = dbg(step_shape(3000, Empty, 0))

  # 6. Shared escaping record stored in Option/List/Array/Tuple/Closure
  pinned = Pair(x: 11, y: 22)
  opt = Some(pinned)
  lst = [pinned]
  arr = Array.from_list([pinned])
  tup = (pinned, 99)
  cls = || pinned.x * 10 + pinned.y
  churn = step_pair(2000, Pair(x: 5, y: 6))
  _ = dbg(churn.x)
  opt_val = opt match {
    None -> -1
    Some(p) -> p.x + p.y
  }
  _ = dbg(opt_val)
  _ = dbg(List.length(lst))
  arr_val = Array.get(arr, 0) match {
    None -> -1
    Some(p) -> p.x + p.y
  }
  _ = dbg(arr_val)
  (tp, tk) = tup
  _ = dbg(tp.x + tp.y + tk)
  _ = dbg(cls())

  # 7. Immortal .rodata Option::None (Array.get OOB) dup/drop/stored-in-list
  xs = Array.from_list([10, 20])
  oob = Array.get(xs, id(99))
  oob_list = [oob, oob]
  _ = dbg(List.length(oob_list))
  _ = dbg(oob.or(-7))

  # 8. Signed negative & INT_MIN % 2^k == 0 parity
  _ = dbg(check_mod_zero(id(0)))
  _ = dbg(check_mod_zero(id(-1)))
  _ = dbg(check_mod_zero(id(-4)))
  _ = dbg(check_mod_zero(id(-7)))
  _ = dbg(check_mod_zero(id(-8)))
  _ = dbg(check_mod_zero(id(-2147483647 - 1)))
}
"#,
        &[],
    );
}

#[test]
fn parity_effect_suspend_handler_and_combined_bytes_cell() {
    assert_parity(
        "effect_suspend_handler",
        r#"
effect Ask {
  suspend fn ask() -> Int
}

handler AskConst: Ask {
  fn ask() { 41 }
}

fn ask_plus_one() -> Int uses { Ask } {
  (use Ask).ask() + 1
}

fn main() {
  v = with AskConst {
    ask_plus_one()
  }
  _ = dbg(v)
}
"#,
        &[],
    );

    assert_parity(
        "stateful_cell_handler_suspend_and_release",
        r##"
import Std.State.{State}

effect Step {
  suspend fn step(n: Int) -> Int
}

effect Log {
  fn log(msg: String) -> ()
}

handler ScopedLog(name: String): Log {
  init(name: String) {
    _ = dbg("open #{name}")
    Self(name:)
  }
  release {
    _ = dbg("close #{self.name}")
  }
  fn log(msg) {
    _ = dbg("#{self.name}: #{msg}")
  }
}

handler Stepper: Step {
  fn step(n) {
    st = use State[Int]
    st.update(|x| x + n)
    log_st = use State[String]
    log_st.update(|s| "#{s}#{n},")
    st.get()
  }
}

fn run_steps(k: Int) -> Int uses { Step, Log } {
  if k <= 0 {
    0
  } else {
    v = (use Step).step(k)
    (use Log).log("v=#{v}")
    v + run_steps(k - 1)
  }
}

fn main() {
  ((total, trace), count) = State.run(0, || {
    State.run("", || {
      with ScopedLog("job"), Stepper {
        run_steps(4)
      }
    })
  })
  _ = dbg(total)
  _ = dbg(trace)
  _ = dbg(count)
}
"##,
        &[],
    );

    assert_parity(
        "bytes_hex_defect_unwinds_release",
        r#"
import Std.Bytes.{Bytes}

effect Guard {
  fn ping() -> Int
}

handler GuardH: Guard {
  init { Self }
  release { _ = dbg("release guard") }
  fn ping() { 1 }
}

fn main() {
  with GuardH() {
    _ = dbg((use Guard).ping())
    _ = dbg(Bytes.hex("not-hex"))
  }
}
"#,
        &[],
    );
}

#[test]
fn parity_deep_make_coalesce_lower_bound_and_map_update() {
    assert_parity(
        "deep_make_coalesce",
        r#"
enum Chain {
  End
  Link(Int, Chain)
}

fn build(n: Int, acc: Chain) -> Chain {
  if n <= 0 { acc } else { build(n - 1, Link(n, acc)) }
}

fn sum_chain(c: Chain, acc: Int) -> Int {
  c match {
    End -> acc
    Link(v, rest) -> sum_chain(rest, acc + v)
  }
}

fn main() {
  _ = dbg(sum_chain(build(1000, End), 0))
}
"#,
        &[],
    );

    assert_parity(
        "array_lower_bound_edges",
        r#"
import Std.Array.{Array}

fn main() {
  a = Array.from_list([1, 3, 3, 3, 5, 8])
  _ = dbg(Array.lower_bound(a, 0))
  _ = dbg(Array.lower_bound(a, 1))
  _ = dbg(Array.lower_bound(a, 3))
  _ = dbg(Array.lower_bound(a, 4))
  _ = dbg(Array.lower_bound(a, 8))
  _ = dbg(Array.lower_bound(a, 9))
}
"#,
        &[],
    );

    assert_parity(
        "map_update_rc_local_bases",
        r##"
import Std.Map.{Map}

error Stop(code: Int)

fn maybe_fail(x: Int) -> Int fails Stop {
  if x == 3 { fail Stop(code: x) }
  x
}

fn main() {
  m = Map.from_list([(1, "a"), (2, "b"), (3, "c")])
  m2 = Map.update(m, 2, |old| Option.map(old, |v| "#{v}!"))
  _ = dbg(Map.get(m2, 2).or("missing"))
  m3 = Map.update(m2, 4, |_| Some("d"))
  _ = dbg(Map.size(m3))
  unchanged = Map.update(m3, 2, |_| Some("#{maybe_fail(3)}")) escape {
    Stop(code:) -> {
      _ = dbg("stopped #{code}")
      m3
    }
  }
  _ = dbg(unchanged == m3)
}
"##,
        &[],
    );
}

#[test]
fn parity_recursive_vnode_and_array_deep_rc() {
    assert_parity(
        "recursive_vnode_and_array_deep_rc",
        r#"
import Std.Array.{Array}

enum VNode {
  Text(Int, Int)
  Elem(Int, List[VNode])
  KeyedItem(Int, Int, Int)
}

fn sum_vnode(n: VNode) -> Int {
  n match {
    Text(a, b) -> a + b
    KeyedItem(k, a, b) -> k + a + b
    Elem(id, cs) -> id + sum_list(cs, 0)
  }
}

fn sum_list(xs: List[VNode], acc: Int) -> Int {
  xs match {
    [] -> acc
    [h, ..t] -> sum_list(t, acc + sum_vnode(h))
  }
}

fn build_rows(n: Int, frame: Int) -> Array[VNode] {
  seed = KeyedItem(0, 0, 0)
  buf = Array.repeat(seed, n)
  loop go(i: 0, out: buf) {
    if i >= n {
      out
    } else {
      go(i + 1, Array.set(out, i, KeyedItem(i, frame, i * 3 + frame)))
    }
  }
}

fn sum_rows(rows: Array[VNode]) -> Int {
  n = Array.size(rows)
  seed = Text(0, 0)
  loop go(i: 0, acc: 0) {
    if i >= n {
      acc
    } else {
      go(i + 1, acc + sum_vnode(Array.get(rows, i).or(seed)))
    }
  }
}

fn run_frames(frames: Int) -> Int {
  loop go(f: 0, acc: 0, prev: build_rows(16, 0)) {
    if f >= frames {
      acc + sum_rows(prev)
    } else {
      # Also exercise COW aliasing on Array[VNode], Option[VNode], List[VNode], recursive Elem!
      next = build_rows(16, f + 1)
      cow = Array.set(prev, 2, Elem(f, [Text(f, 1), KeyedItem(2, 3, f)]))
      opt = Array.get(cow, 2)
      ov = opt match {
        Some(v) -> sum_vnode(v)
        None -> 0
      }
      sl = Array.slice(next, 1, 5)
      cat = Array.concat([sl, Array.from_list([Text(f, 7)])])
      ls = Array.to_list(cat)
      tree = Elem(f, ls)
      go(f + 1, acc + ov + sum_vnode(tree) + sum_rows(prev), next)
    }
  }
}

enum Chain {
  End
  Link(Int, Chain)
}

fn build_chain(n: Int) -> Chain {
  loop go(i: 0, acc: End) {
    if i >= n { acc } else { go(i + 1, Link(i, acc)) }
  }
}

fn sum_chain_head(c: Chain) -> Int {
  c match {
    End -> 0
    Link(v, _) -> v
  }
}

fn main() {
  _ = dbg(run_frames(50))
  # O(1)-stack tail-recursive drop of a 200,000-node user-defined recursive enum!
  _ = dbg(sum_chain_head(build_chain(200000)))
}
"#,
        &[],
    );
}

#[test]
fn parity_checked_errors_fail_escape_and_uncaught() {
    assert_parity(
        "checked_errors_fail_and_escape",
        r#"
error InvalidShape(rows: Int, cols: Int) derive Show
error InvalidCell(row: Int, col: Int) derive Show
error EmptyInput

fn checked_size(rows: Int, cols: Int) -> Int fails InvalidShape {
  if rows < 0 || cols < 0 { fail InvalidShape(rows:, cols:) }
  rows * cols
}

fn checked_offset(rows: Int, cols: Int, row: Int, col: Int) -> Int fails InvalidShape | InvalidCell {
  _ = checked_size(rows, cols)
  if row < 0 || row >= rows || col < 0 || col >= cols { fail InvalidCell(row:, col:) }
  row * cols + col
}

fn require_nonempty(n: Int) -> Int fails EmptyInput {
  if n == 0 { fail EmptyInput }
  n
}

fn apply_fail[A, B](x: A, f: fn(A) -> B fails InvalidShape | InvalidCell) -> B fails InvalidShape | InvalidCell {
  f(x)
}

fn main() {
  # 1. Normal path through failing functions
  _ = dbg(checked_offset(2, 3, 1, 2) escape {
    InvalidShape(_, _) -> -1
    InvalidCell(_, _) -> -2
  })

  # 2. Multi-error `escape` discrimination (IsError / AsError across distinct error enums)
  _ = dbg(checked_offset(-1, 3, 0, 0) escape {
    InvalidShape(r, c) -> r * 100 + c
    InvalidCell(_, _) -> -2
  })
  _ = dbg(checked_offset(2, 3, 2, 1) escape {
    InvalidShape(_, _) -> -1
    InvalidCell(r, c) -> r * 10 + c
  })

  # 3. 0-field error enum
  _ = dbg(require_nonempty(0) escape { EmptyInput -> 999 })
  _ = dbg(require_nonempty(42) escape { EmptyInput -> 999 })

  # 4. Propagation through higher-order indirect closure call
  _ = dbg(apply_fail(5, |k| checked_offset(2, 2, k, 0)) escape {
    InvalidShape(_, _) -> -1
    InvalidCell(r, _) -> r + 100
  })
  _ = dbg(apply_fail(1, |k| checked_offset(2, 2, k, 1)) escape {
    InvalidShape(_, _) -> -1
    InvalidCell(_, _) -> -2
  })
}
"#,
        &[],
    );

    // 5. Uncaught `error` reaching `main` must print `error: <shown>\n` to stderr and exit 1!
    assert_parity(
        "checked_error_uncaught_show",
        r#"
error InvalidCell(row: Int, col: Int) derive Show

fn boom(r: Int, c: Int) -> Int fails InvalidCell {
  fail InvalidCell(row: r, col: c)
}

fn main() -> Int fails InvalidCell {
  boom(2, 3)
}
"#,
        &[],
    );

    // 6. Uncaught error without `derive Show` prints `error: <Name>\n` and exits 1!
    assert_parity(
        "checked_error_uncaught_name_only",
        r#"
error RetryLater

fn main() -> Int fails RetryLater {
  fail RetryLater
}
"#,
        &[],
    );
}

#[test]
fn parity_nested_if_conv_recur_loop_fallthrough() {
    // Regression test for AArch64 `emit_seq` + `fallthrough_loop_lbl`: when a
    // branching array loop contains nested `if`s whose inner `else` sequences
    // end in `Term::Unreachable` after an `emit_if_conv_recur` (as in
    // `process_batch` after inlining `eval_tx`), the inner `IfConvRecur` must
    // branch explicitly to the loop check instead of falling into the trailing
    // `Term::Unreachable` (`exit(101)`) block.
    assert_parity(
        "nested_if_conv_recur_loop_fallthrough",
        r#"
import Std.Array.{Array}

enum TxOutcome {
  Committed(Int, Int)
  Rejected(Int)
}

fn eval_tx(balance: Int, amount: Int, risk_tier: Int) -> TxOutcome {
  if amount <= 0 {
    Rejected(1)
  } else {
    fee = if risk_tier == 0 {
      amount / 100
    } else if risk_tier == 1 {
      (amount * 2) / 100 + 5
    } else {
      (amount * 3) / 100 + 15
    }
    total = amount + fee
    if total > balance {
      Rejected(2)
    } else if total > 50000 {
      Rejected(3)
    } else {
      Committed(balance - total, fee)
    }
  }
}

fn process_batch(
  balances: Array[Int],
  from_ids: Array[Int],
  amounts: Array[Int],
  tiers: Array[Int],
  n_tx: Int,
) -> Int {
  loop go(i: 0, ok_cnt: 0, rej_cnt: 0, fee_sum: 0, audit: 0) {
    if i < n_tx {
      acct = Array.get(from_ids, i).or(0)
      bal = Array.get(balances, acct).or(0)
      amt = Array.get(amounts, i).or(0)
      tier = Array.get(tiers, i).or(0)
      eval_tx(bal, amt, tier) match {
        Committed(rem, fee) -> go(
          i + 1,
          ok_cnt + 1,
          rej_cnt,
          fee_sum + fee,
          Int.bit_xor(audit * 33 + rem, fee),
        )
        Rejected(code) -> go(
          i + 1,
          ok_cnt,
          rej_cnt + 1,
          fee_sum,
          Int.bit_xor(audit * 31 + code, i),
        )
      }
    } else {
      ok_cnt * 1000003 + rej_cnt * 9176 + fee_sum + audit
    }
  }
}

fn main() {
  # Cover every branch: amount <= 0, tier 0/1/2, total > balance, total > 50000, Committed.
  balances = Array.from_list([1000, 60000, 20000, 80000])
  from_ids = Array.from_list([0, 0, 1, 1, 2, 2, 3, 3])
  amounts  = Array.from_list([0, -5, 500, 55000, 25000, 1000, 5000, 52000])
  tiers    = Array.from_list([0, 2, 0, 2, 1, 2, 1, 2])
  _ = dbg(process_batch(balances, from_ids, amounts, tiers, 8))
}
"#,
        &[],
    );
}
