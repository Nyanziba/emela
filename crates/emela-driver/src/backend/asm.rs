//! The direct machine-code target (`[target.asm]`, Tier 2): lowers Core IR -> Heap IR ->
//! standalone executable binary directly via `emela-codegen-asm`, with zero C compiler, zero
//! external assembler, and zero external linker or signer.

use std::path::{Path, PathBuf};

use emela_codegen_asm::{
    AsmError, AsmErrorKind, Entry, RuntimeConfig, RuntimeProfile, RuntimeTarget, TestEntry,
    compile_for_platform_with_runtime, platform::Platform,
};

use crate::backend::testing::{TestBackend, TestModule};
use crate::check::analysis::Analysis;
use crate::diagnostic::{Diagnostic, code};
use crate::output::{BuildOutput, OutputFile};
use crate::pipeline::{Backend, Runner};

/// Turns the Core IR directly into a standalone executable (`emela build --target asm`).
#[derive(Debug, Clone, Copy)]
pub struct CoreAsm {
    optimize: bool,
    lir_options: emela_lir::opt::Options,
    platform: Option<Platform>,
    leak_check: bool,
    runtime: RuntimeConfig,
}

impl Default for CoreAsm {
    fn default() -> Self {
        Self {
            optimize: true,
            lir_options: emela_lir::opt::Options::default(),
            platform: Platform::host(),
            leak_check: false,
            runtime: RuntimeConfig::for_profile(RuntimeProfile::Standard, RuntimeTarget::Asm),
        }
    }
}

impl CoreAsm {
    pub fn with_optimize(mut self, optimize: bool) -> Self {
        self.optimize = optimize;
        self
    }

    pub fn with_platform(mut self, platform: Platform) -> Self {
        self.platform = Some(platform);
        self
    }

    pub fn with_leak_check(mut self, leak_check: bool) -> Self {
        self.leak_check = leak_check;
        self
    }

    pub fn with_runtime(mut self, runtime: RuntimeConfig) -> Self {
        self.runtime = runtime;
        self
    }

    fn target_platform(&self) -> Result<Platform, Vec<Diagnostic>> {
        self.platform.ok_or_else(|| {
            vec![Diagnostic::error(
                "target `asm` is not supported on this host OS/architecture yet",
            )]
        })
    }
}

impl Backend<emela_core::Module> for CoreAsm {
    fn emit(
        &mut self,
        module: &emela_core::Module,
        _: &Analysis,
    ) -> Result<BuildOutput, Vec<Diagnostic>> {
        let platform = self.target_platform()?;
        let out = compile_for_platform_with_runtime(
            module,
            &Entry::Main,
            platform,
            self.optimize,
            self.lir_options,
            self.leak_check,
            self.runtime,
        )
        .map_err(diagnostics)?;
        Ok(BuildOutput {
            files: vec![OutputFile::new(out.executable_name, out.executable)],
            entry: PathBuf::from(out.executable_name),
        })
    }

    fn finish(&mut self, _out_dir: &Path, entry: PathBuf) -> Result<PathBuf, Vec<Diagnostic>> {
        make_executable(&entry)?;
        Ok(entry)
    }

    fn runner(&self) -> Runner {
        Runner::Native
    }
}

impl TestBackend<TestModule> for CoreAsm {
    fn test_names(&self, program: &TestModule) -> Vec<String> {
        program.tests.iter().map(|t| t.name.clone()).collect()
    }

    fn emit_tests(
        &mut self,
        program: &TestModule,
        selected: &[usize],
        _: &Analysis,
    ) -> Result<BuildOutput, Vec<Diagnostic>> {
        let platform = self.target_platform()?;
        let tests = selected
            .iter()
            .map(|&i| TestEntry {
                name: program.tests[i].name.clone(),
                function: program.tests[i].function,
            })
            .collect();
        let out = compile_for_platform_with_runtime(
            &program.module,
            &Entry::Tests(tests),
            platform,
            self.optimize,
            self.lir_options,
            self.leak_check,
            self.runtime,
        )
        .map_err(diagnostics)?;
        Ok(BuildOutput {
            files: vec![OutputFile::new(out.executable_name, out.executable)],
            entry: PathBuf::from(out.executable_name),
        })
    }

    fn finish(&mut self, _out_dir: &Path, entry: PathBuf) -> Result<PathBuf, Vec<Diagnostic>> {
        make_executable(&entry)?;
        Ok(entry)
    }

    fn runner(&self) -> Runner {
        Runner::Native
    }
}

fn make_executable(path: &Path) -> Result<(), Vec<Diagnostic>> {
    #[cfg(unix)]
    {
        use crate::diagnostic::Location;
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).map_err(|err| {
            vec![
                Diagnostic::error(format!("cannot mark executable: {err}"))
                    .with_code(code::CANNOT_WRITE_OUTPUT)
                    .at(Location::Path(path.to_path_buf())),
            ]
        })?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

fn diagnostics(errors: Vec<AsmError>) -> Vec<Diagnostic> {
    errors
        .into_iter()
        .map(|e| {
            let d = Diagnostic::error(e.message);
            match e.kind {
                AsmErrorKind::ExternalUnsupported => d.with_code(code::MISSING_EXTERNAL_TARGET),
                AsmErrorKind::Unsupported | AsmErrorKind::Internal => d,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::Lower;
    use crate::pipeline::build;
    use crate::project::Input;
    use crate::source::MemoryFiles;
    use crate::target::Target;

    const E2E_SRC: &str = r##"
import Std.Array
import Std.Process.{ExitCode, exit_code}

fn fib(n: Int) -> Int {
  if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}

fn sum_to(n: Int) -> Int {
  loop go(i: 1, acc: 0) {
    if i > n { acc } else { go(i + 1, acc + i) }
  }
}

enum Boxed {
  Empty
  Pair(Int, Int)
}

fn apply_fn(f: fn(Int) -> Int, x: Int) -> Int { f(x) }

fn check_semantics() -> Int {
  int_min = -2147483647 - 1
  ok1 = if (int_min / -1) == int_min { 1 } else { 0 }
  ok2 = if (int_min % -1) == 0 { 1 } else { 0 }
  ok3 = if Float.round(2.5) == 3 && Float.round(-2.5) == -3 { 1 } else { 0 }
  ok4 = if Float.floor(2147483647.5) == 2147483647 && Float.ceil(-2147483648.5) == int_min { 1 } else { 0 }
  ok5 = if Int.shift_left(1, 32) == 0 && Ord.compare(int_min, 1) == Less { 1 } else { 0 }
  p = Pair(2, 3)
  pv = p match {
    Empty -> 0
    Pair(x, y) -> x + y
  }
  k = 10
  ls = List.fold(List.map([1, 2, 3], |x| apply_fn(|y| y + k, x)), 0, |a, b| a + b)
  arr = Array.set(Array.from_list([10, 20, 30]), 1, 99)
  asum = Array.fold(Array.slice(arr, 0, 2), 0, |a, b| a + b)
  ok6 = if pv == 5 && ls == 36 && asum == 109 { 1 } else { 0 }
  ok1 + ok2 + ok3 + ok4 + ok5 + ok6
}

fn main() -> ExitCode {
  a = fib(10)
  b = sum_to(5)
  c = check_semantics()
  u: UInt64 = 18446744073709551615
  tag = ["asm", "cross"].join("-")
  _ = dbg("#{tag}: fib=#{a} sum=#{b} sem=#{c} u64=#{u}")
  exit_code(a + b + c)
}
"##;

    #[test]
    fn cross_compiles_real_emela_program_to_all_four_platforms() {
        let fs = MemoryFiles::new([
            (
                "/proj/Pome.toml",
                "[pome]\nname = \"cross\"\nversion = \"0.1.0\"\nemela = \"0.29.2\"\n\n[experimental]\nunsigned-int = true\n",
            ),
            ("/proj/src/main.emel", E2E_SRC),
        ]);
        let input = Input::resolve(&fs, Path::new("/proj")).expect("input");
        let tmp = tempfile::tempdir().expect("tempdir");

        for (plat, expected_magic) in [
            (Platform::MacOsArm64, &[0xCFu8, 0xFA, 0xED, 0xFE][..]),
            (Platform::LinuxAarch64, b"\x7FELF"),
            (Platform::LinuxX86_64, b"\x7FELF"),
            (Platform::WindowsX86_64, b"MZ"),
        ] {
            let out_dir = tmp.path().join(plat.name());
            let mut frontend = Lower::default()
                .with_target(Target::Asm)
                .with_optimize(false);
            let mut backend = CoreAsm::default().with_optimize(false).with_platform(plat);
            let (analysis, entry) = build(&fs, &input, &mut frontend, &mut backend, &out_dir);
            assert!(
                !analysis.has_errors(),
                "errors for {}: {:?}",
                plat.name(),
                analysis.diagnostics
            );
            let exe_path = entry.expect("executable written");
            let bytes = std::fs::read(&exe_path).expect("read exe");
            assert!(
                bytes.starts_with(expected_magic),
                "{} unexpected magic",
                plat.name()
            );

            // Execute on host platform natively!
            if Some(plat) == Platform::host() {
                let out = std::process::Command::new(&exe_path)
                    .output()
                    .expect("run host exe");
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert_eq!(out.status.code(), Some(76), "host stderr: {stderr}");
                assert!(
                    stderr.contains("asm-cross: fib=55 sum=15 sem=6 u64=18446744073709551615"),
                    "host stderr: {stderr}"
                );
            }

            // Optional Docker cross-execution check for Linux x86_64 & Linux aarch64!
            if std::env::var_os("EMELA_ASM_DOCKER_TEST").is_some()
                && matches!(plat, Platform::LinuxX86_64 | Platform::LinuxAarch64)
            {
                let docker_plat = if plat == Platform::LinuxX86_64 {
                    "linux/amd64"
                } else {
                    "linux/arm64"
                };
                let mount = format!("{}:/work:ro", out_dir.display());
                let out = std::process::Command::new("docker")
                    .args([
                        "run",
                        "--rm",
                        "--platform",
                        docker_plat,
                        "-v",
                        &mount,
                        "alpine:latest",
                        "/work/main",
                    ])
                    .output()
                    .expect("run docker");
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert_eq!(
                    out.status.code(),
                    Some(76),
                    "docker {docker_plat} failed: stderr={stderr}"
                );
                assert!(
                    stderr.contains("asm-cross: fib=55 sum=15 sem=6 u64=18446744073709551615"),
                    "docker {docker_plat} stderr={stderr}"
                );
            }
        }
    }

    const OPT_WORKLOADS_SRC: &str = r##"
import Std.Array.{Array}

enum Tree {
  Leaf(Int)
  Node(Int, Tree, Tree)
}

enum TxOutcome {
  Committed(Int, Int)
  Rejected(Int)
}

fn fib(n: Int) -> Int {
  if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}

fn build_tree(depth: Int, seed: Int) -> Tree {
  if depth <= 0 {
    Leaf(seed)
  } else {
    next = seed * 1664525 + 1013904223
    Node(seed % 97, build_tree(depth - 1, next), build_tree(depth - 1, next + 1))
  }
}

fn sum_tree(t: Tree) -> Int {
  t match {
    Leaf(v) -> v
    Node(v, l, r) -> v + sum_tree(l) + sum_tree(r)
  }
}

fn gen_coord(n: Int, seed0: Int) -> List[Float] {
  loop go(i: 0, s: seed0, acc: []) {
    if i < n {
      ns = s * 1664525 + 1013904223
      v = Float.from_int((ns % 2000) - 1000) * 0.05
      go(i + 1, ns, [v, ..acc])
    } else {
      acc
    }
  }
}

fn pc_transform_crop(xs: Array[Float], ys: Array[Float], zs: Array[Float], n: Int) -> Float {
  loop go(i: 0, sx: 0.0, sy: 0.0, sz: 0.0, cnt: 0) {
    if i < n {
      x = Array.get(xs, i).or(0.0)
      y = Array.get(ys, i).or(0.0)
      z = Array.get(zs, i).or(0.0)
      tx = 0.8660254 * x - 0.5 * y + 1.25
      ty = 0.5 * x + 0.8660254 * y - 0.75
      tz = z + 0.4
      d2 = tx * tx + ty * ty + tz * tz
      if d2 < 1225.0 {
        go(i + 1, sx + tx, sy + ty, sz + tz, cnt + 1)
      } else {
        go(i + 1, sx, sy, sz, cnt)
      }
    } else {
      sx + sy + sz + Float.from_int(cnt)
    }
  }
}

fn pc_voxel_hash(xs: Array[Float], ys: Array[Float], zs: Array[Float], n: Int) -> Int {
  loop go(i: 0, h: 0) {
    if i < n {
      x = Array.get(xs, i).or(0.0)
      y = Array.get(ys, i).or(0.0)
      z = Array.get(zs, i).or(0.0)
      vx = Float.floor(x * 4.0)
      vy = Float.floor(y * 4.0)
      vz = Float.floor(z * 4.0)
      key = vx * 73856093 + vy * 19349663 + vz * 83492791
      go(i + 1, Int.bit_xor(h * 31 + key, key))
    } else {
      h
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

fn id_int(x: Int) -> Int { x }

fn main() {
  cold_arr = Array.from_list([id_int(1), id_int(2)])
  cold_sum = Array.get(cold_arr, 0).or(0) + Array.get(cold_arr, 1).or(0)
  k = String.byte_size(String.join(["a", "b"], ""))
  f = fib(18 + k)
  t = sum_tree(build_tree(8 + k, 1))
  xs = Array.from_list(gen_coord(256, 11))
  ys = Array.from_list(gen_coord(256, 29))
  zs = Array.from_list(gen_coord(256, 47))
  pc = Float.round(pc_transform_crop(xs, ys, zs, 256))
  vh = pc_voxel_hash(xs, ys, zs, 256)
  bals = Array.from_list(gen_ints(64, 13, 80000))
  froms = Array.from_list(gen_ints(512, 31, 64))
  amts = Array.from_list(gen_ints(512, 53, 60000))
  tiers = Array.from_list(gen_ints(512, 71, 3))
  tx = process_batch(bals, froms, amts, tiers, 512)
  _ = dbg("opt: cold=#{cold_sum} fib=#{f} tree=#{t} pc=#{pc}:#{vh} tx=#{tx}")
  ()
}
"##;

    #[test]
    fn cross_compiles_optimized_workloads_to_all_four_platforms() {
        let fs = MemoryFiles::new([
            (
                "/proj/Pome.toml",
                "[pome]\nname = \"opt_workloads\"\nversion = \"0.1.0\"\nemela = \"0.29.2\"\n",
            ),
            ("/proj/src/main.emel", OPT_WORKLOADS_SRC),
        ]);
        let input = Input::resolve(&fs, Path::new("/proj")).expect("input");
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut host_out: Option<String> = None;

        for (plat, expected_magic) in [
            (Platform::MacOsArm64, &[0xCFu8, 0xFA, 0xED, 0xFE][..]),
            (Platform::LinuxAarch64, b"\x7FELF"),
            (Platform::LinuxX86_64, b"\x7FELF"),
            (Platform::WindowsX86_64, b"MZ"),
        ] {
            let out_dir = tmp.path().join(plat.name());
            let mut frontend = Lower::default()
                .with_target(Target::Asm)
                .with_optimize(true);
            let mut backend = CoreAsm::default().with_optimize(true).with_platform(plat);
            let (analysis, entry) = build(&fs, &input, &mut frontend, &mut backend, &out_dir);
            assert!(
                !analysis.has_errors(),
                "errors for {}: {:?}",
                plat.name(),
                analysis.diagnostics
            );
            let exe_path = entry.expect("executable written");
            let bytes = std::fs::read(&exe_path).expect("read exe");
            assert!(
                bytes.starts_with(expected_magic),
                "{} unexpected magic",
                plat.name()
            );

            if Some(plat) == Platform::host() {
                let out = std::process::Command::new(&exe_path)
                    .output()
                    .expect("run host exe");
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
                assert!(out.status.success(), "host failed: {stderr}");
                assert!(
                    stderr.contains("fib=6765"),
                    "unexpected host output: {stderr}"
                );
                host_out = Some(stderr);
            }

            if std::env::var_os("EMELA_ASM_DOCKER_TEST").is_some()
                && matches!(plat, Platform::LinuxX86_64 | Platform::LinuxAarch64)
            {
                let docker_plat = if plat == Platform::LinuxX86_64 {
                    "linux/amd64"
                } else {
                    "linux/arm64"
                };
                let mount = format!("{}:/work:ro", out_dir.display());
                let out = std::process::Command::new("docker")
                    .args([
                        "run",
                        "--rm",
                        "--platform",
                        docker_plat,
                        "-v",
                        &mount,
                        "alpine:latest",
                        "/work/main",
                    ])
                    .output()
                    .expect("run docker");
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
                assert!(
                    out.status.success(),
                    "docker {docker_plat} failed (code {:?}): {stderr}",
                    out.status.code()
                );
                if let Some(ref expected) = host_out {
                    assert_eq!(
                        &stderr, expected,
                        "cross-architecture parity mismatch on {docker_plat}!"
                    );
                }
            }
        }
    }

    fn emela_str_literal(s: &str) -> String {
        let mut out = String::from("\"");
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '#' => out.push_str("\\#"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                ' '..='~' => out.push(c),
                _ => out.push_str(&format!("\\u{{{:x}}}", c as u32)),
            }
        }
        out.push('"');
        out
    }

    fn parse_grapheme_break_test_prefixes() -> Vec<(i32, String, usize)> {
        let text =
            include_str!("../../../emela-codegen-wasm/data/unicode/17.0.0/GraphemeBreakTest.txt");
        assert!(
            text.contains("GraphemeBreakTest-17.0.0.txt"),
            "vendored test file is not Unicode 17.0.0"
        );
        let mut case_count = 0usize;
        let mut next_id = 0i32;
        let mut prefixes = Vec::new();
        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            case_count += 1;
            let mut prefix = String::new();
            let mut clusters = 0usize;
            let mut at_break = true;
            for token in line.split_whitespace() {
                match token {
                    "÷" => {
                        at_break = true;
                    }
                    "×" => {
                        at_break = false;
                    }
                    hex => {
                        let cp = u32::from_str_radix(hex, 16).expect("code point");
                        let ch = char::from_u32(cp).expect("scalar value");
                        if at_break {
                            clusters += 1;
                        }
                        prefix.push(ch);
                        prefixes.push((next_id, prefix.clone(), clusters));
                        next_id += 1;
                        at_break = false;
                    }
                }
            }
        }
        assert_eq!(case_count, 766, "expected all 766 GraphemeBreakTest cases");
        prefixes
    }

    #[test]
    fn string_length_grapheme_break_test_all_766_cases_and_platforms() {
        let prefixes = parse_grapheme_break_test_prefixes();
        let mut src = String::from(
            r#"import Std.Process.{ExitCode, exit_code}

enum GCase {
  GCase(Int, String, Int)
}

fn run_batch(cases: List[GCase]) -> Int {
  loop go(rem: cases, bad: 0) {
    rem match {
      [] -> bad
      [GCase(id, text, want), ..rest] -> {
        got = String.length(text)
        if got == want {
          go(rest, bad)
        } else {
          _ = dbg(id)
          _ = dbg(got)
          _ = dbg(want)
          go(rest, bad + 1)
        }
      }
    }
  }
}
"#,
        );

        let batch_size = 64;
        let mut batch_names = Vec::new();
        for (bi, chunk) in prefixes.chunks(batch_size).enumerate() {
            let name = format!("batch_{bi}");
            src.push_str(&format!("\nfn {name}() -> Int {{\n  run_batch([\n"));
            for (id, s, want) in chunk {
                src.push_str(&format!(
                    "    GCase({id}, {}, {want}),\n",
                    emela_str_literal(s)
                ));
            }
            src.push_str("  ])\n}\n");
            batch_names.push(name);
        }

        src.push_str("\nfn main() -> ExitCode {\n  bad = ");
        src.push_str(
            &batch_names
                .iter()
                .map(|n| format!("{n}()"))
                .collect::<Vec<_>>()
                .join(" + "),
        );
        src.push_str("\n  if bad == 0 { exit_code(0) } else { exit_code(1) }\n}\n");

        let fs = MemoryFiles::new([
            (
                "/proj/Pome.toml",
                "[pome]\nname = \"gbt766\"\nversion = \"0.1.0\"\nemela = \"0.29.2\"\n",
            ),
            ("/proj/src/main.emel", src.as_str()),
        ]);
        let input = Input::resolve(&fs, Path::new("/proj")).expect("input");
        let tmp = tempfile::tempdir().expect("tempdir");

        for optimize in [true, false] {
            let mode = if optimize { "opt" } else { "no-opt" };
            for (plat, expected_magic) in [
                (Platform::MacOsArm64, &[0xCFu8, 0xFA, 0xED, 0xFE][..]),
                (Platform::LinuxAarch64, b"\x7FELF"),
                (Platform::LinuxX86_64, b"\x7FELF"),
                (Platform::WindowsX86_64, b"MZ"),
            ] {
                let out_dir = tmp.path().join(format!("{}-{mode}", plat.name()));
                let mut frontend = Lower::default()
                    .with_target(Target::Asm)
                    .with_optimize(optimize);
                let mut backend = CoreAsm::default()
                    .with_optimize(optimize)
                    .with_platform(plat);
                let (analysis, entry) = build(&fs, &input, &mut frontend, &mut backend, &out_dir);
                assert!(
                    !analysis.has_errors(),
                    "errors for {} ({mode}): {:?}",
                    plat.name(),
                    analysis.diagnostics
                );
                let exe_path = entry.expect("executable written");
                let bytes = std::fs::read(&exe_path).expect("read exe");
                assert!(
                    bytes.starts_with(expected_magic),
                    "{} ({mode}) unexpected magic",
                    plat.name()
                );
                if matches!(plat, Platform::LinuxAarch64 | Platform::LinuxX86_64) {
                    let expected_machine = if plat == Platform::LinuxAarch64 {
                        0x00B7u16
                    } else {
                        0x003Eu16
                    };
                    let expected_align = if plat == Platform::LinuxAarch64 {
                        0x1_0000u64
                    } else {
                        0x1000u64
                    };
                    assert_eq!(
                        u16::from_le_bytes([bytes[18], bytes[19]]),
                        expected_machine,
                        "{} ({mode}) unexpected ELF e_machine",
                        plat.name()
                    );
                    assert_eq!(
                        u64::from_le_bytes(bytes[112..120].try_into().unwrap()),
                        expected_align,
                        "{} ({mode}) unexpected ELF p_align",
                        plat.name()
                    );
                } else if plat == Platform::WindowsX86_64 {
                    assert_eq!(&bytes[0x40..0x44], b"PE\0\0");
                }

                if Some(plat) == Platform::host() {
                    let out = std::process::Command::new(&exe_path)
                        .output()
                        .expect("run host exe");
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    assert_eq!(
                        out.status.code(),
                        Some(0),
                        "host {} ({mode}) failed over {} prefixes: stderr={stderr}",
                        plat.name(),
                        prefixes.len()
                    );
                    assert!(
                        stderr.is_empty(),
                        "host {} ({mode}) unexpected stderr: {stderr}",
                        plat.name()
                    );
                }

                if std::env::var_os("EMELA_ASM_DOCKER_TEST").is_some()
                    && matches!(plat, Platform::LinuxX86_64 | Platform::LinuxAarch64)
                {
                    let docker_plat = if plat == Platform::LinuxX86_64 {
                        "linux/amd64"
                    } else {
                        "linux/arm64"
                    };
                    let mount = format!("{}:/work:ro", out_dir.display());
                    let out = std::process::Command::new("docker")
                        .args([
                            "run",
                            "--rm",
                            "--platform",
                            docker_plat,
                            "-v",
                            &mount,
                            "alpine:latest",
                            "/work/main",
                        ])
                        .output()
                        .expect("run docker");
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    assert_eq!(
                        out.status.code(),
                        Some(0),
                        "docker {docker_plat} ({mode}) failed over {} prefixes: stderr={stderr}",
                        prefixes.len()
                    );
                    assert!(
                        stderr.is_empty(),
                        "docker {docker_plat} ({mode}) unexpected stderr: {stderr}"
                    );
                }
            }
        }
    }

    fn parse_grapheme_break_test_cases() -> Vec<(i32, String, Vec<String>)> {
        let text =
            include_str!("../../../emela-codegen-wasm/data/unicode/17.0.0/GraphemeBreakTest.txt");
        assert!(
            text.contains("GraphemeBreakTest-17.0.0.txt"),
            "vendored test file is not Unicode 17.0.0"
        );
        let mut cases = Vec::new();
        for (idx, raw) in text
            .lines()
            .filter_map(|line| {
                let stripped = line.split('#').next().unwrap_or("").trim();
                (!stripped.is_empty()).then_some(stripped)
            })
            .enumerate()
        {
            let mut graphemes = Vec::new();
            let mut current = String::new();
            for token in raw.split_whitespace() {
                match token {
                    "÷" => {
                        if !current.is_empty() {
                            graphemes.push(std::mem::take(&mut current));
                        }
                    }
                    "×" => {}
                    hex => {
                        let cp = u32::from_str_radix(hex, 16).expect("code point");
                        current.push(char::from_u32(cp).expect("scalar value"));
                    }
                }
            }
            assert!(current.is_empty(), "test line ends with break");
            let full = graphemes.concat();
            cases.push((idx as i32, full, graphemes));
        }
        assert_eq!(cases.len(), 766, "expected all 766 GraphemeBreakTest cases");
        cases
    }

    fn build_and_verify_cross_platform(name: &str, src: &str, expected_stderr: &str) {
        let fs = MemoryFiles::new([
            (
                "/proj/Pome.toml",
                "[pome]\nname = \"cross_str\"\nversion = \"0.1.0\"\nemela = \"0.29.2\"\n",
            ),
            ("/proj/src/main.emel", src),
        ]);
        let input = Input::resolve(&fs, Path::new("/proj")).expect("input");
        let tmp = tempfile::tempdir().expect("tempdir");

        for optimize in [true, false] {
            let mode = if optimize { "opt" } else { "no-opt" };
            for (plat, expected_magic) in [
                (Platform::MacOsArm64, &[0xCFu8, 0xFA, 0xED, 0xFE][..]),
                (Platform::LinuxAarch64, b"\x7FELF"),
                (Platform::LinuxX86_64, b"\x7FELF"),
                (Platform::WindowsX86_64, b"MZ"),
            ] {
                let out_dir = tmp.path().join(format!("{name}-{}-{mode}", plat.name()));
                let mut frontend = Lower::default()
                    .with_target(Target::Asm)
                    .with_optimize(optimize);
                let mut backend = CoreAsm::default()
                    .with_optimize(optimize)
                    .with_platform(plat);
                let (analysis, entry) = build(&fs, &input, &mut frontend, &mut backend, &out_dir);
                assert!(
                    !analysis.has_errors(),
                    "{name} errors for {} ({mode}): {:?}",
                    plat.name(),
                    analysis.diagnostics
                );
                let exe_path = entry.expect("executable written");
                let bytes = std::fs::read(&exe_path).expect("read exe");
                assert!(
                    bytes.starts_with(expected_magic),
                    "{name} {} ({mode}) unexpected magic",
                    plat.name()
                );
                if matches!(plat, Platform::LinuxAarch64 | Platform::LinuxX86_64) {
                    let expected_machine = if plat == Platform::LinuxAarch64 {
                        0x00B7u16
                    } else {
                        0x003Eu16
                    };
                    let expected_align = if plat == Platform::LinuxAarch64 {
                        0x1_0000u64
                    } else {
                        0x1000u64
                    };
                    assert_eq!(
                        u16::from_le_bytes([bytes[18], bytes[19]]),
                        expected_machine,
                        "{name} {} ({mode}) unexpected ELF e_machine",
                        plat.name()
                    );
                    assert_eq!(
                        u64::from_le_bytes(bytes[112..120].try_into().unwrap()),
                        expected_align,
                        "{name} {} ({mode}) unexpected ELF p_align",
                        plat.name()
                    );
                } else if plat == Platform::WindowsX86_64 {
                    assert_eq!(&bytes[0x40..0x44], b"PE\0\0");
                }

                if Some(plat) == Platform::host() {
                    let out = std::process::Command::new(&exe_path)
                        .output()
                        .expect("run host exe");
                    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
                    assert_eq!(
                        out.status.code(),
                        Some(0),
                        "{name} host {} ({mode}) failed: stderr={stderr}",
                        plat.name()
                    );
                    assert_eq!(
                        stderr,
                        expected_stderr,
                        "{name} host {} ({mode}) unexpected stderr",
                        plat.name()
                    );
                }

                if std::env::var_os("EMELA_ASM_DOCKER_TEST").is_some()
                    && matches!(plat, Platform::LinuxX86_64 | Platform::LinuxAarch64)
                {
                    let docker_plat = if plat == Platform::LinuxX86_64 {
                        "linux/amd64"
                    } else {
                        "linux/arm64"
                    };
                    let mount = format!("{}:/work:ro", out_dir.display());
                    let out = std::process::Command::new("docker")
                        .args([
                            "run",
                            "--rm",
                            "--platform",
                            docker_plat,
                            "-v",
                            &mount,
                            "alpine:latest",
                            "/work/main",
                        ])
                        .output()
                        .expect("run docker");
                    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
                    assert_eq!(
                        out.status.code(),
                        Some(0),
                        "{name} docker {docker_plat} ({mode}) failed: stderr={stderr}"
                    );
                    assert_eq!(
                        stderr, expected_stderr,
                        "{name} docker {docker_plat} ({mode}) unexpected stderr"
                    );
                }
            }
        }
    }

    #[test]
    fn string_chars_and_split_grapheme_break_test_all_766_cases_and_platforms() {
        let cases = parse_grapheme_break_test_cases();
        let mut src = String::from(
            r#"import Std.Process.{ExitCode, exit_code}

enum CCase {
  CCase(Int, String, String, Int)
}

fn run_batch(cases: List[CCase]) -> Int {
  loop go(rem: cases, bad: 0) {
    rem match {
      [] -> bad
      [CCase(id, text, want, want_len), ..rest] -> {
        cs = String.chars(text)
        sp = String.split(text, "")
        got_c = String.join(cs, "\u{1f}")
        got_s = String.join(sp, "\u{1f}")
        rt = String.join(cs, "")
        if got_c == want && got_s == want && rt == text && String.length(text) == want_len {
          go(rest, bad)
        } else {
          _ = dbg(id)
          go(rest, bad + 1)
        }
      }
    }
  }
}
"#,
        );

        let mut batch_names = Vec::new();
        for (bi, chunk) in cases.chunks(64).enumerate() {
            let name = format!("batch_{bi}");
            src.push_str(&format!("\nfn {name}() -> Int {{\n  run_batch([\n"));
            for (id, full, graphemes) in chunk {
                let want = graphemes.join("\u{1f}");
                src.push_str(&format!(
                    "    CCase({id}, {}, {}, {}),\n",
                    emela_str_literal(full),
                    emela_str_literal(&want),
                    graphemes.len()
                ));
            }
            src.push_str("  ])\n}\n");
            batch_names.push(name);
        }

        src.push_str("\nfn main() -> ExitCode {\n  bad = ");
        src.push_str(
            &batch_names
                .iter()
                .map(|n| format!("{n}()"))
                .collect::<Vec<_>>()
                .join(" + "),
        );
        src.push_str("\n  if bad == 0 { exit_code(0) } else { exit_code(1) }\n}\n");

        build_and_verify_cross_platform("gbt766_chars_split", &src, "");
    }

    #[test]
    fn string_m4_operations_cross_platform() {
        let src = r##"import Std.Process.{ExitCode, exit_code}

fn b2i(b: Bool) -> Int { if b { 1 } else { 0 } }

fn cmp_leaf(a: String, b: String) -> Int {
  b2i(a == b) * 1
    + b2i(a != b) * 2
    + b2i(a < b) * 4
    + b2i(a <= b) * 8
    + b2i(a > b) * 16
    + b2i(a >= b) * 32
}

fn main() -> ExitCode {
  ws = "\u{9}\u{a}\u{b}\u{c}\u{d} \u{85}\u{a0}\u{1680}\u{2000}\u{2001}\u{2002}\u{2003}\u{2004}\u{2005}\u{2006}\u{2007}\u{2008}\u{2009}\u{200a}\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}"
  ok_search = b2i(String.contains("", ""))
    + b2i(String.contains("e\u{301}", "e"))
    + b2i(String.contains("e\u{301}", "\u{301}"))
    + b2i(!String.contains("\u{e9}", "e\u{301}"))
    + b2i(String.contains("A\u{0}B", "\u{0}B"))
    + b2i(String.starts_with("e\u{301}", "e"))
    + b2i(!String.starts_with("e\u{301}", "\u{301}"))
    + b2i(String.ends_with("e\u{301}", "\u{301}"))
    + b2i(String.ends_with("A\u{0}B", "\u{0}B"))
  sp1 = String.split("", ",")
  sp2 = String.split("a,,b,", ",")
  sp3 = String.split("A\u{0}B\u{0}", "\u{0}")
  ok_split = b2i(List.length(sp1) == 1 && String.join(sp1, ",") == "")
    + b2i(List.length(sp2) == 4 && String.join(sp2, ",") == "a,,b,")
    + b2i(List.length(sp3) == 3 && String.join(sp3, "\u{0}") == "A\u{0}B\u{0}")
  ok_trim = b2i(String.trim(ws) == "")
    + b2i(String.trim(String.join([ws, "\u{feff}ok\u{200b}", ws], "")) == "\u{feff}ok\u{200b}")
    + b2i(String.trim(String.join([ws, "a\u{0}b", ws], "")) == "a\u{0}b")
  orig = "@AZ[`az{\u{c9}\u{e9}\u{65e5}\u{1f469}\u{200d}\u{1f527}\u{0}A"
  ok_ascii = b2i(String.to_ascii_lowercase(orig) == "@az[`az{\u{c9}\u{e9}\u{65e5}\u{1f469}\u{200d}\u{1f527}\u{0}a")
    + b2i(String.to_ascii_uppercase(orig) == "@AZ[`AZ{\u{c9}\u{e9}\u{65e5}\u{1f469}\u{200d}\u{1f527}\u{0}A")
  fcp_ok = String.from_code_point(0x10ffff) match {
    Some(s) -> String.code_points(s) match {
      [cp] -> b2i(cp == 0x10ffff)
      _ -> 0
    }
    None -> 0
  }
  fcp_bad = String.from_code_point(0xd800) match {
    Some(_) -> 0
    None -> 1
  }
  fcp_neg = String.from_code_point(-1) match {
    Some(_) -> 0
    None -> 1
  }
  ok_cmp = b2i(cmp_leaf("", "") == 41)
    + b2i(cmp_leaf("a\u{0}a", "a\u{0}b") == 14)
    + b2i(cmp_leaf("abc", "ab") == 50)
    + b2i(cmp_leaf("e\u{301}", "\u{e9}") == 14)
    + b2i(cmp_leaf("\u{e9}", "\u{1f600}") == 14)
  total = ok_search + ok_split + ok_trim + ok_ascii + fcp_ok + fcp_bad + fcp_neg + ok_cmp
  _ = dbg("\"\\\#{x}#x\n\t\r\u{0}\u{b}\u{1f}\u{7f}")
  if total == 25 {
    exit_code(0)
  } else {
    _ = dbg(total)
    exit_code(1)
  }
}
"##;
        let expected_stderr = "\"\\\"\\\\\\#{x}#x\\n\\t\\r\\u{0}\\u{b}\\u{1f}\\u{7f}\"\n";
        build_and_verify_cross_platform("string_m4", src, expected_stderr);
    }

    #[test]
    fn float_to_string_cross_platform() {
        let src = r##"fn f(x: Float) -> Float { x }

fn main() {
  _ = dbg(f(0.0))
  _ = dbg(f(-0.0))
  _ = dbg(f(1.0))
  _ = dbg(f(1.25))
  _ = dbg(f(0.1) + f(0.2))
  _ = dbg(f(0.0) / f(0.0))
  _ = dbg(f(1.0) / f(0.0))
  _ = dbg(f(-1.0) / f(0.0))
  _ = dbg(f(5.0e-324))
  _ = dbg(f(2.225073858507201e-308))
  _ = dbg(f(2.2250738585072014e-308))
  _ = dbg(f(1.7976931348623157e+308))
  _ = dbg(f(1.0e-6))
  _ = dbg(f(1.0e-7))
  _ = dbg(f(1.0e20))
  _ = dbg(f(1.0e21))
  _ = dbg("#{Float.to_string(f(-1234.5))}")
}
"##;
        let expected_stderr = concat!(
            "0.0\n0.0\n1.0\n1.25\n0.30000000000000004\nNaN\nInfinity\n-Infinity\n",
            "5e-324\n2.225073858507201e-308\n2.2250738585072014e-308\n",
            "1.7976931348623157e+308\n0.000001\n1e-7\n100000000000000000000.0\n",
            "1e+21\n\"-1234.5\"\n"
        );
        build_and_verify_cross_platform("float_to_string", src, expected_stderr);
    }

    #[test]
    fn perceus_rc_leak_check_cross_platform() {
        let src = r##"
import Std.Array.{Array}
import Std.Process.{ExitCode, exit_code}

enum Node {
  Leaf(Int)
  Branch(String, Node, Node)
}

fn build(depth: Int, seed: Int) -> Node {
  if depth <= 0 {
    Leaf(seed)
  } else {
    ns = seed * 1664525 + 1013904223
    Branch("x", build(depth - 1, ns), build(depth - 1, ns + 1))
  }
}

fn count_nodes(t: Node) -> Int {
  t match {
    Leaf(_) -> 1
    Branch(s, l, r) -> String.byte_size(s) + count_nodes(l) + count_nodes(r)
  }
}

fn mk_ints(n: Int) -> List[Int] {
  loop go(i: 0, acc: []) {
    if i >= n { acc } else { go(i + 1, [i % 13, ..acc]) }
  }
}

fn main() -> ExitCode {
  shared = Array.from_list(["a", "b", "c"])
  copied = Array.set(shared, 1, "B")
  huge = Array.from_list(mk_ints(200000))
  mr_s = Array.from_list(List.map(List.range(0, 8), |i| "s#{i}"))
  t_sum = loop go(k: 0, acc: 0) {
    if k >= 3 {
      acc
    } else {
      t = build(10, k + 1)
      go(k + 1, acc + count_nodes(t))
    }
  }
  ok = Array.get(shared, 1).or("") == "b"
    && Array.get(copied, 1).or("") == "B"
    && Array.size(huge) == 200000
    && Array.get(mr_s, 7).or("") == "s7"
    && t_sum == 6141
  _ = dbg(ok)
  if ok { exit_code(0) } else { exit_code(1) }
}
"##;
        let expected_stderr = "True\n";
        let fs = MemoryFiles::new([
            (
                "/proj/Pome.toml",
                "[pome]\nname = \"rc_leak\"\nversion = \"0.1.0\"\nemela = \"0.29.2\"\n",
            ),
            ("/proj/src/main.emel", src),
        ]);
        let input = Input::resolve(&fs, Path::new("/proj")).expect("resolve");
        let tmp = tempfile::tempdir().expect("tempdir");
        for (plat, expected_magic) in [
            (Platform::MacOsArm64, &b"\xcf\xfa\xed\xfe"[..]),
            (Platform::LinuxAarch64, &b"\x7fELF"[..]),
            (Platform::LinuxX86_64, &b"\x7fELF"[..]),
            (Platform::WindowsX86_64, &b"MZ"[..]),
        ] {
            let out_dir = tmp.path().join(plat.name());
            let mut frontend = Lower::default()
                .with_target(Target::Asm)
                .with_optimize(true);
            let mut backend = CoreAsm::default()
                .with_optimize(true)
                .with_platform(plat)
                .with_leak_check(true);
            let (analysis, entry) = build(&fs, &input, &mut frontend, &mut backend, &out_dir);
            assert!(
                !analysis.has_errors(),
                "errors for {}: {:?}",
                plat.name(),
                analysis.diagnostics
            );
            let exe_path = entry.expect("executable written");
            let bytes = std::fs::read(&exe_path).expect("read exe");
            assert!(
                bytes.starts_with(expected_magic),
                "{} unexpected magic",
                plat.name()
            );
            if plat == Platform::WindowsX86_64 {
                assert!(
                    bytes
                        .windows(b"VirtualFree".len())
                        .any(|w| w == b"VirtualFree"),
                    "Windows PE32+ binary missing VirtualFree import"
                );
            }
            if Some(plat) == Platform::host() {
                let out = std::process::Command::new(&exe_path)
                    .output()
                    .expect("run host exe");
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert_eq!(out.status.code(), Some(0), "host stderr: {stderr}");
                assert_eq!(stderr, expected_stderr, "host stderr mismatch");
            }
            if std::env::var_os("EMELA_ASM_DOCKER_TEST").is_some()
                && matches!(plat, Platform::LinuxX86_64 | Platform::LinuxAarch64)
            {
                let docker_plat = if plat == Platform::LinuxX86_64 {
                    "linux/amd64"
                } else {
                    "linux/arm64"
                };
                let mount = format!("{}:/work:ro", out_dir.display());
                let out = std::process::Command::new("docker")
                    .args([
                        "run",
                        "--rm",
                        "--platform",
                        docker_plat,
                        "-v",
                        &mount,
                        "alpine:latest",
                        "/work/main",
                    ])
                    .output()
                    .expect("run docker");
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert_eq!(
                    out.status.code(),
                    Some(0),
                    "docker {docker_plat} failed: stderr={stderr}"
                );
                assert_eq!(stderr, expected_stderr, "docker {docker_plat} stderr");
            }
        }
    }

    #[test]
    fn bytes_cell_and_m7_effects_cross_platform() {
        let combined_ok = r##"
import Std.Bytes.{Bytes}
import Std.State.{State}

error Boom(code: Int)

effect Ask {
  suspend fn ask(n: Int) -> Int
}

effect Log {
  fn log(msg: String) -> ()
}

handler ScopedLog: Log {
  init { Self }
  release { _ = dbg("release log") }
  fn log(msg) { _ = dbg(msg) }
}

handler Adder: Ask {
  fn ask(n) {
    st <- State[Int]
    st.update(|x| x + n)
    st.get()
  }
}

fn may_fail(flag: Bool) -> Int fails Boom {
  if flag { fail Boom(code: 7) }
  10
}

fn main() {
  raw = Bytes.from_list([0, 255, 16, 171]).or(Bytes.empty())
  hex = Bytes.to_hex(raw)
  b64 = Bytes.to_base64(raw)
  joined = Bytes.concat([Bytes.slice(raw, 0, 2), Bytes.slice(raw, 2, 4)])
  txt = Bytes.decode_utf8(Bytes.encode_utf8("日本語")).or("bad")
  ok_bytes = Bytes.from_hex(hex) == Some(joined) && Bytes.from_base64(b64) == Some(raw) && txt == "日本語"
  ((res, s_out), total) = State.run(0, || {
    State.run("init", || {
      with ScopedLog(), Adder {
        ask <- Ask
        state <- State[String]
        log <- Log
        a = ask.ask(20)
        b = ask.ask(22)
        state.set("#{a}:#{b}")
        log.log("ok=#{ok_bytes}")
        c = may_fail(True) escape { Boom(code:) -> code }
        b + c
      }
    })
  })
  _ = dbg("#{res}:#{s_out}:#{total}")
}
"##;

        let interrupted_escape = r##"
import Std.Queue.{Queue, QueueClosed}

effect Wait {
  suspend fn wait() -> Int
}

effect Tag {
  fn tag() -> String
}

handler Ignores: Wait {
  fn wait() {
    with q = Queue[Int](capacity: 1) {
      q.take() escape { QueueClosed -> panic("closed") }
    }
  }
}

handler MainTag: Tag {
  init { Self }
  release { _ = dbg("close main") }
  fn tag() { "m" }
}

fn main() -> () uses { Async } {
  with Ignores, MainTag() {
    wait <- Wait
    n = wait.wait()
    _ = dbg("never #{n}")
  }
}
"##;

        let bytes_hex_release_defect = r##"
import Std.Bytes.{Bytes}

effect Guard {
  fn ping() -> ()
}

handler GuardH: Guard {
  init { Self }
  release { _ = dbg("release") }
  fn ping() { () }
}

fn main() {
  with GuardH() {
    _ = dbg(Bytes.hex("zz"))
  }
}
"##;

        let cases = [
            (
                "combined_ok",
                combined_ok,
                0,
                "ok=True\nrelease log\n49:20:42:42\n",
                false,
            ),
            (
                "interrupted_escape",
                interrupted_escape,
                101,
                "\"close main\"\ndefect: deadlock\nnote: the body waits in `take` of `q`\n",
                false,
            ),
            (
                "bytes_hex_release_defect",
                bytes_hex_release_defect,
                101,
                "\"release\"\n",
                true,
            ),
        ];

        let tmp = tempfile::tempdir().expect("tempdir");
        for (name, src, expected_code, expected_stderr, defect_prefix) in cases {
            let fs = MemoryFiles::new([
                (
                    "/proj/Pome.toml",
                    "[pome]\nname = \"bytes_m7\"\nversion = \"0.1.0\"\nemela = \"0.29.3\"\n",
                ),
                ("/proj/src/main.emel", src),
            ]);
            let input = Input::resolve(&fs, Path::new("/proj")).expect("resolve");
            for (plat, expected_magic) in [
                (Platform::MacOsArm64, &b"\xcf\xfa\xed\xfe"[..]),
                (Platform::LinuxAarch64, &b"\x7fELF"[..]),
                (Platform::LinuxX86_64, &b"\x7fELF"[..]),
                (Platform::WindowsX86_64, &b"MZ"[..]),
            ] {
                let out_dir = tmp.path().join(format!("{name}-{}", plat.name()));
                let mut frontend = Lower::default()
                    .with_target(Target::Asm)
                    .with_optimize(true);
                let mut backend = CoreAsm::default()
                    .with_optimize(true)
                    .with_platform(plat)
                    .with_leak_check(true);
                let (analysis, entry) = build(&fs, &input, &mut frontend, &mut backend, &out_dir);
                assert!(
                    !analysis.has_errors(),
                    "{name} errors for {}: {:?}",
                    plat.name(),
                    analysis.diagnostics
                );
                let exe_path = entry.expect("executable written");
                let bytes = std::fs::read(&exe_path).expect("read exe");
                assert!(
                    bytes.starts_with(expected_magic),
                    "{name} {} unexpected magic",
                    plat.name()
                );
                let check_stderr = |ctx: &str, code: Option<i32>, stderr: &str| {
                    assert_eq!(code, Some(expected_code), "{ctx}: stderr={stderr}");
                    if defect_prefix {
                        assert!(
                            stderr.starts_with(expected_stderr) && stderr.contains("defect: "),
                            "{ctx}: expected prefix {expected_stderr:?} and `defect: `, got {stderr:?}"
                        );
                    } else if expected_code == 0 {
                        assert_eq!(
                            stderr, "\"ok=True\"\n\"release log\"\n\"49:20:42:42\"\n",
                            "{ctx}"
                        );
                    } else {
                        assert_eq!(stderr, expected_stderr, "{ctx}");
                    }
                };
                if Some(plat) == Platform::host() {
                    let out = std::process::Command::new(&exe_path)
                        .output()
                        .expect("run host exe");
                    check_stderr(
                        &format!("{name} host"),
                        out.status.code(),
                        &String::from_utf8_lossy(&out.stderr),
                    );
                }
                if std::env::var_os("EMELA_ASM_DOCKER_TEST").is_some()
                    && matches!(plat, Platform::LinuxX86_64 | Platform::LinuxAarch64)
                {
                    let docker_plat = if plat == Platform::LinuxX86_64 {
                        "linux/amd64"
                    } else {
                        "linux/arm64"
                    };
                    let mount = format!("{}:/work:ro", out_dir.display());
                    let out = std::process::Command::new("docker")
                        .args([
                            "run",
                            "--rm",
                            "--platform",
                            docker_plat,
                            "-v",
                            &mount,
                            "alpine:latest",
                            "/work/main",
                        ])
                        .output()
                        .expect("run docker");
                    check_stderr(
                        &format!("{name} docker {docker_plat}"),
                        out.status.code(),
                        &String::from_utf8_lossy(&out.stderr),
                    );
                }
            }
        }
    }
}
