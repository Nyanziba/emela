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
    Analysis, CoreAsm, CoreJs, Input, Lower, OsFs, Output, RunOptions, RunOutput, Target, build,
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
            let docker_target = if std::env::var_os("EMELA_ASM_DOCKER_ARM64").is_some() {
                Some((
                    emela_codegen_asm::platform::Platform::LinuxAarch64,
                    "linux/arm64",
                ))
            } else if std::env::var_os("EMELA_ASM_DOCKER_X64").is_some() {
                Some((
                    emela_codegen_asm::platform::Platform::LinuxX86_64,
                    "linux/amd64",
                ))
            } else {
                None
            };
            if let Some((docker_plat, docker_arch)) = docker_target {
                let mut backend = CoreAsm::default()
                    .with_optimize(optimize)
                    .with_platform(docker_plat);
                let (analysis, entry) =
                    build(&OsFs, &input, &mut frontend, &mut backend, &options.out_dir);
                let output = if !analysis.has_errors()
                    && let Some(exe) = entry
                {
                    let mount = format!("{}:/work:ro", options.out_dir.display());
                    let bin_name = exe.file_name().expect("bin name").to_string_lossy();
                    let out = Command::new("docker")
                        .args([
                            "run",
                            "--rm",
                            "--platform",
                            docker_arch,
                            "-v",
                            &mount,
                            "alpine:latest",
                            &format!("/work/{bin_name}"),
                        ])
                        .output()
                        .unwrap_or_else(|e| panic!("run docker {docker_arch}: {e}"));
                    let code = out.status.code().unwrap_or_else(|| {
                        #[cfg(unix)]
                        {
                            use std::os::unix::process::ExitStatusExt;
                            out.status.signal().map_or(-1, |s| 128 + s)
                        }
                        #[cfg(not(unix))]
                        {
                            -1
                        }
                    });
                    Some(RunOutput {
                        code,
                        stdout: out.stdout,
                        stderr: out.stderr,
                    })
                } else {
                    None
                };
                (analysis, output)
            } else {
                let mut backend = CoreAsm::default().with_optimize(optimize);
                run(
                    &OsFs,
                    &input,
                    &mut frontend,
                    &mut backend,
                    &options,
                    |_, _| {},
                )
            }
        }
        Target::Native | Target::Wasm => unreachable!("asm_parity only runs js and asm"),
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

  # 3. Escaping into Option, Tuple, List, Closure (sticky-shared pinning)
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

// ============================================================================
// Pillar 2B: Strict Bidirectional XFAIL Burndown Ledger
// ============================================================================

/// Features not yet implemented on `--target asm`.
///
/// Rules enforced by `xfail_ledger_is_strict_and_bidirectional`:
/// 1. Every snippet MUST compile and run cleanly on `--target js` (proving the test is valid).
/// 2. Every snippet MUST fail to compile on `--target asm` with an explicit diagnostic
///    (never silently miscompile or crash!).
/// 3. If a snippet unexpectedly starts passing on `--target asm`, THIS TEST FAILS so you
///    must remove it from `XFAIL_CASES` and promote it to the parity suite!
const XFAIL_CASES: &[(&str, &str)] = &[(
    "effect_suspend_handler",
    r#"
effect Ask {
  suspend fn ask() -> Int
}

handler AskConst: Ask {
  suspend fn ask(resume) { resume(41) }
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
)];

#[test]
fn xfail_ledger_is_strict_and_bidirectional() {
    if require_node_host().is_none() {
        return;
    }
    for (name, src) in XFAIL_CASES {
        // 1. Must be valid Emela on the JS oracle.
        run_source(&format!("xfail_js_{name}"), src, &[], Target::Js, true)
            .unwrap_or_else(|a| panic!("[xfail:{name}] JS oracle failed: {:?}", diag_summary(&a)));

        // 2. Must still fail compilation on `--target asm` (if it starts passing, promote it!).
        match run_source(&format!("xfail_asm_{name}"), src, &[], Target::Asm, false) {
            Ok(outcome) => panic!(
                "[xfail:{name}] UNEXPECTED PASS on --target asm ({outcome:?})! \
                 Remove `{name}` from XFAIL_CASES and add it to the parity suite."
            ),
            Err(analysis) => {
                assert!(
                    analysis.has_errors(),
                    "[xfail:{name}] failed without an error diagnostic"
                );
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
               _ = dbg(a)\n\
               _ = dbg(b)\n\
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

# 4. Multi-variant Block enum switching sizes across iterations (max_words free-list soundness!)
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

  # 6. Sticky-shared pinning when escaping record is stored in Option/List/Array/Tuple/Closure
  pinned = Pair(x: 11, y: 22)
  opt = Some(pinned)
  lst = [pinned]
  arr = Array.from_list([pinned])
  tup = (pinned, 99)
  cls = || pinned.x * 10 + pinned.y
  # Churn thousands of same-class Pair allocations after pinning: pinned MUST stay intact!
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
fn parity_float_to_string_pure_emela_dragon4() {
    assert_parity(
        "float_to_string_dragon4",
        r#"
fn f(x: Float) -> Float { x }

fn main() {
  nan = f(0.0) / f(0.0)
  inf = f(1.0) / f(0.0)
  ninf = f(-1.0) / f(0.0)

  # Special values & signed zero (`-0.0` formats as `0.0` per JS/Emela spec!)
  _ = dbg(nan)
  _ = dbg(inf)
  _ = dbg(ninf)
  _ = dbg(f(0.0))
  _ = dbg(f(-0.0))

  # Integral values (`k <= n <= 21` get `.0`)
  _ = dbg(f(1.0))
  _ = dbg(f(-1.0))
  _ = dbg(f(42.0))
  _ = dbg(f(1000000.0))
  _ = dbg(f(1.0e20))
  _ = dbg(f(-1.0e20))

  # Fixed decimal & shortest round-trip tricky numbers
  _ = dbg(f(0.1))
  _ = dbg(f(0.2))
  _ = dbg(f(0.3))
  _ = dbg(f(0.1) + f(0.2))
  _ = dbg(f(1.25))
  _ = dbg(f(-3.141592653589793))
  _ = dbg(f(0.9999999999999999))
  _ = dbg(f(1.0000000000000002))
  _ = dbg(f(0.000001))
  _ = dbg(f(-0.000001))
  _ = dbg(f(0.0000012345))

  # Scientific thresholds (`n > 21` and `n <= -6`)
  _ = dbg(f(1.0e21))
  _ = dbg(f(-1.0e21))
  _ = dbg(f(1.5e21))
  _ = dbg(f(1.0e-7))
  _ = dbg(f(-1.0e-7))
  _ = dbg(f(1.2345e-7))
  _ = dbg(f(1.0e100))
  _ = dbg(f(1.0e-100))

  # Extreme normals, powers of 2, and subnormals
  _ = dbg(f(1.7976931348623157e308))
  _ = dbg(f(-1.7976931348623157e308))
  _ = dbg(f(2.2250738585072014e-308))
  _ = dbg(f(2.225073858507201e-308))
  _ = dbg(f(5.0e-324))
  _ = dbg(f(-5.0e-324))
  _ = dbg(f(1.0) / f(3.0))
  _ = dbg(f(1.0) / f(7.0))

  # Direct Float.to_string & string interpolation
  _ = dbg("val=#{f(1.25)} zero=#{f(-0.0)} big=#{f(1.0e21)}")
}
"#,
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
fn parity_string_unicode_and_self_hosted_runtime() {
    assert_parity(
        "string_unicode_self_hosted",
        r#"
fn id(s: String) -> String { s }

fn main() {
  # 1. Unicode 17.0.0 UAX #29 grapheme cluster String.length (pure-Emela self-hosted!)
  _ = dbg(String.length(id("")))
  _ = dbg(String.length(id("hello")))
  _ = dbg(String.length(id("a\r\nb")))
  _ = dbg(String.length(id("日本語")))
  _ = dbg(String.length(id("e\u{0301}")))
  _ = dbg(String.length(id("👍")))
  _ = dbg(String.length(id("👍🏽")))
  _ = dbg(String.length(id("👨‍👩‍👧‍👦")))
  _ = dbg(String.length(id("🇯🇵🇺🇸")))
  _ = dbg(String.length(id("🇯🇵a🇺🇸")))

  # 2. Substring predicates
  _ = dbg(String.contains(id("hello world"), id("world")))
  _ = dbg(String.contains(id("hello world"), id("")))
  _ = dbg(String.contains(id("hello"), id("hello!")))
  _ = dbg(String.contains(id("日本語テスト"), id("語テ")))
  _ = dbg(String.starts_with(id("GET /health HTTP/1.1"), id("GET ")))
  _ = dbg(String.starts_with(id("GET /health"), id("POST")))
  _ = dbg(String.ends_with(id("index.html"), id(".html")))
  _ = dbg(String.ends_with(id("index.html"), id(".js")))

  # 3. Unicode White_Space trim (ASCII + NBSP + EM SPACE + IDEOGRAPHIC SPACE)
  _ = dbg(String.trim(id("  \t\r\nhello world \n\t ")))
  _ = dbg(String.trim(id("\u{3000}\u{00A0}\u{2003}日本語\u{3000}\u{00A0}")))
  _ = dbg(String.trim(id("   \u{3000}\t  ")))
  _ = dbg(String.trim(id("")))

  # 4. ASCII case conversion (preserves non-ASCII UTF-8 bytes)
  _ = dbg(String.to_ascii_lowercase(id("Hello, HTTP/1.1 日本語! Z09A")))
  _ = dbg(String.to_ascii_uppercase(id("Hello, http/1.1 日本語! z09a")))

  # 5. Pure-Emela String equality & lexicographical ordering
  _ = dbg(id("abc") == id("abc"))
  _ = dbg(id("abc") == id("abd"))
  _ = dbg(id("abc") != id("abd"))
  _ = dbg(id("abc") < id("abd"))
  _ = dbg(id("abc") <= id("abc"))
  _ = dbg(id("abd") > id("abc"))
  _ = dbg(id("ab") < id("abc"))
  _ = dbg(id("あ") < id("い"))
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
