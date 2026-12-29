//! Scalar leaf inlining, constant-divisor specialization, `Make` -> `Switch Tag` deforestation,
//! and common constant-divisor sinking end to end (`LirRules::scalar_inline`): with the flag on,
//! native C (with `-DEMELA_LEAK_CHECK`) and WASM build and run the same program with the exact
//! same observable result as the default build, while removing short-lived enum allocations and
//! specializing constant-divisor loops.

use std::path::{Path, PathBuf};
use std::process::Command;

use emela_driver::{
    Analysis, CoreC, CoreWasm, Input, Lower, OsFs, Output, RunOptions, RunOutput, Target,
    cc_command, js_host_program, run, wasmtime_program,
};
use emela_lir::opt::{LirRules, Options};

const PROGRAM: &str = r#"
import Std.Array.{Array}

enum TxOutcome {
  Committed(Int, Int)
  Rejected(Int)
}

type Pt(x: Float, y: Float)

fn wrap_point(x: Float, y: Float) -> Option[Pt] {
  if x >= -1000.0 && x < 1000.0 {
    ix = Float.floor(x)
    Some(Pt(x: Float.from_int(ix), y: y))
  } else {
    None
  }
}

fn gen_ints(n: Int, seed0: Int, modulus: Int) -> List[Int] {
  loop go(i: 0, s: seed0, acc: []) {
    if i < n {
      ns = s * 1664525 + 1013904223
      raw = ns % modulus
      v = if raw < 0 { 0 - raw } else { raw }
      go(i + 1, ns, [v, ..acc])
    } else {
      acc
    }
  }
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
  k = String.byte_size(String.join(["a", "b"], ""))
  balances = Array.from_list(gen_ints(64, 5 + k, 100000))
  n_tx = 512
  from_ids = Array.from_list(gen_ints(n_tx, 11 + k, 64))
  amounts = Array.from_list(gen_ints(n_tx, 35 + k, 60000))
  tiers = Array.from_list(gen_ints(n_tx, 69 + k, 3))
  r = process_batch(balances, from_ids, amounts, tiers, n_tx)
  p_chk = wrap_point(Float.from_int(k) + 1.5, 2.5) match {
    None -> -1
    Some(p) -> Float.round(p.x + p.y)
  }
  _ = dbg("tx=#{r}:#{p_chk}")
  ()
}
"#;

fn on_options() -> Options {
    Options {
        rules: LirRules {
            scalar_inline: true,
            ..LirRules::default()
        },
    }
}

fn off_options() -> Options {
    Options {
        rules: LirRules {
            scalar_inline: false,
            ..LirRules::default()
        },
    }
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

fn source(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("emela-scalar-inline-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("main.emel");
    std::fs::write(&path, PROGRAM).unwrap();
    path
}

fn out_dir(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "emela-scalar-inline-out-{}-{name}",
        std::process::id()
    ))
}

type Outcome = (i32, String, String);

fn outcome(analysis: &Analysis, output: Option<RunOutput>) -> Result<Outcome, Vec<String>> {
    match output {
        Some(RunOutput {
            code,
            stdout,
            stderr,
            ..
        }) if !analysis.has_errors() => Ok((
            code,
            String::from_utf8_lossy(&stdout).into_owned(),
            String::from_utf8_lossy(&stderr).into_owned(),
        )),
        _ => Err(analysis
            .diagnostics
            .iter()
            .map(|d| format!("{:?} {}", d.code, d.message))
            .collect()),
    }
}

fn run_native(path: &Path, options: Options, name: &str) -> (Outcome, String) {
    let (cc, mut flags) = cc_command();
    flags.push("-DEMELA_LEAK_CHECK".to_owned());
    let flags: Vec<&str> = flags.iter().map(String::as_str).collect();
    let mut backend = CoreC::with_cc(cc, &flags).with_lir_options(options);
    let input = Input::resolve(&OsFs, path).unwrap();
    let dir = out_dir(name);
    let run_options = RunOptions {
        out_dir: dir.clone(),
        js_host: js_host_program(),
        args: Vec::new(),
        output: Output::Capture,
    };
    let mut frontend = Lower::default()
        .with_target(Target::Native)
        .with_optimize(true);
    let (analysis, output) = run(
        &OsFs,
        &input,
        &mut frontend,
        &mut backend,
        &run_options,
        |_, _| {},
    );
    let c_src = std::fs::read_to_string(dir.join("main.c"))
        .unwrap_or_else(|e| panic!("the emitted C source is missing: {e}"));
    let _ = std::fs::remove_dir_all(&dir);
    let outcome = outcome(&analysis, output)
        .unwrap_or_else(|errors| panic!("the native build failed:\n{}", errors.join("\n")));
    (outcome, c_src)
}

fn run_wasm(path: &Path, options: Options, name: &str) -> (Outcome, Vec<u8>) {
    let mut backend = CoreWasm::default().with_lir_options(options);
    let input = Input::resolve(&OsFs, path).unwrap();
    let dir = out_dir(name);
    let run_options = RunOptions {
        out_dir: dir.clone(),
        js_host: wasmtime_program(),
        args: Vec::new(),
        output: Output::Capture,
    };
    let mut frontend = Lower::default()
        .with_target(Target::Wasm)
        .with_optimize(true);
    let (analysis, output) = run(
        &OsFs,
        &input,
        &mut frontend,
        &mut backend,
        &run_options,
        |_, _| {},
    );
    let wasm = std::fs::read(dir.join("main.wasm"))
        .unwrap_or_else(|e| panic!("the emitted component is missing: {e}"));
    let _ = std::fs::remove_dir_all(&dir);
    let outcome = outcome(&analysis, output)
        .unwrap_or_else(|errors| panic!("the WASM build failed:\n{}", errors.join("\n")));
    (outcome, wasm)
}

#[test]
fn scalar_inline_preserves_native_behaviour_leaks_nothing_and_deforests_c() {
    if !have_cc() {
        return;
    }
    let path = source("native");
    let (off, off_c) = run_native(&path, off_options(), "native-off");
    let (on, on_c) = run_native(&path, on_options(), "native-on");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());

    assert_eq!(off.0, 0, "default build failed or leaked: {off:?}");
    assert_eq!(on.0, 0, "scalar_inline build failed or leaked: {on:?}");
    assert_eq!(off, on, "scalar_inline changed observable native behaviour");
    assert_ne!(
        off_c, on_c,
        "scalar_inline flag did not reach the C backend"
    );
    // Specialized constant-divisor clones (`spec_`) should appear in the optimized C output.
    assert!(
        on_c.contains("spec_"),
        "expected specialized const-divisor functions in emitted C"
    );
}

#[test]
fn scalar_inline_preserves_wasm_behaviour_and_changes_output() {
    if !have_wasmtime() {
        return;
    }
    let path = source("wasm");
    let (off, off_wasm) = run_wasm(&path, off_options(), "wasm-off");
    let (on, on_wasm) = run_wasm(&path, on_options(), "wasm-on");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());

    assert_eq!(off.0, 0, "default WASM build failed: {off:?}");
    assert_eq!(on.0, 0, "scalar_inline WASM build failed: {on:?}");
    assert_eq!(off, on, "scalar_inline changed observable WASM behaviour");
    assert_ne!(off_wasm, on_wasm, "scalar_inline did not reach WASM");
}
