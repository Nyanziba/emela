//! The direct machine-code target (`[target.asm]`, Tier 2): lowers Core IR -> Heap IR ->
//! standalone executable binary directly via `emela-codegen-asm`, with zero C compiler, zero
//! external assembler, and zero external linker or signer.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use emela_codegen_asm::{
    AsmError, AsmErrorKind, AsmRuntimes, Entry, RUNTIME_FLOAT_TO_STRING_SRC, RUNTIME_STRING_SRC,
    TestEntry, compile_for_platform_with_runtime, platform::Platform, prepare_runtime_lir,
    prepare_runtime_lir_multi,
};

use crate::backend::testing::{TestBackend, TestModule};
use crate::check::analysis::Analysis;
use crate::diagnostic::{Diagnostic, Location, code};
use crate::frontend::Lower;
use crate::output::{BuildOutput, OutputFile};
use crate::pipeline::{Backend, Runner};
use crate::project::Input;
use crate::source::MemoryFiles;
use crate::target::Target;

fn rt_float_to_string_lir() -> &'static emela_lir::Module {
    static CACHE: OnceLock<emela_lir::Module> = OnceLock::new();
    CACHE.get_or_init(|| {
        let fs = MemoryFiles::new([("/rt/float_to_string.emel", RUNTIME_FLOAT_TO_STRING_SRC)]);
        let input = Input::resolve(&fs, Path::new("/rt/float_to_string.emel"))
            .expect("bundled asm runtime input resolves");
        let mut frontend = Lower::default()
            .with_target(Target::Native)
            .with_optimize(false);
        let (analysis, core_mod) = crate::check(&fs, &input, &mut frontend);
        assert!(
            !analysis.has_errors(),
            "bundled asm runtime float_to_string check failed: {:?}",
            analysis.diagnostics
        );
        let core_mod = core_mod.expect("bundled asm runtime float_to_string lowers");
        prepare_runtime_lir(&core_mod, "float_to_string")
            .expect("bundled asm runtime float_to_string prepares LIR")
    })
}

fn rt_string_lir() -> &'static emela_lir::Module {
    static CACHE: OnceLock<emela_lir::Module> = OnceLock::new();
    CACHE.get_or_init(|| {
        let fs = MemoryFiles::new([("/rt/string_rt.emel", RUNTIME_STRING_SRC)]);
        let input = Input::resolve(&fs, Path::new("/rt/string_rt.emel"))
            .expect("bundled asm string runtime input resolves");
        let mut frontend = Lower::default()
            .with_target(Target::Native)
            .with_optimize(false);
        let (analysis, core_mod) = crate::check(&fs, &input, &mut frontend);
        assert!(
            !analysis.has_errors(),
            "bundled asm string runtime check failed: {:?}",
            analysis.diagnostics
        );
        let core_mod = core_mod.expect("bundled asm string runtime lowers");
        prepare_runtime_lir_multi(
            &core_mod,
            &[
                "string_eq",
                "string_ne",
                "string_lt",
                "string_le",
                "string_gt",
                "string_ge",
                "string_length",
                "string_contains",
                "string_starts_with",
                "string_ends_with",
                "string_trim",
                "string_ascii_lower",
                "string_ascii_upper",
            ],
        )
        .expect("bundled asm string runtime prepares LIR")
    })
}

pub fn asm_runtimes() -> AsmRuntimes<'static> {
    AsmRuntimes {
        float_to_string: Some(rt_float_to_string_lir()),
        string: Some(rt_string_lir()),
    }
}

/// Turns the Core IR directly into a standalone executable (`emela build --target asm`).
#[derive(Debug, Clone, Copy)]
pub struct CoreAsm {
    optimize: bool,
    lir_options: emela_lir::opt::Options,
    platform: Option<Platform>,
}

impl Default for CoreAsm {
    fn default() -> Self {
        Self {
            optimize: true,
            lir_options: emela_lir::opt::Options::default(),
            platform: Platform::host(),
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
            asm_runtimes(),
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
            asm_runtimes(),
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
}
