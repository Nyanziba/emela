//! The direct machine-code target (`[target.asm]`, Tier 2): lowers Core IR -> Heap IR ->
//! standalone executable binary directly via `emela-codegen-asm`, with zero C compiler, zero
//! external assembler, and zero external linker or signer.

use std::path::{Path, PathBuf};

use emela_codegen_asm::{
    AsmError, AsmErrorKind, Entry, TestEntry, compile_for_platform, platform::Platform,
};

use crate::backend::testing::{TestBackend, TestModule};
use crate::check::analysis::Analysis;
use crate::diagnostic::{Diagnostic, Location, code};
use crate::output::{BuildOutput, OutputFile};
use crate::pipeline::{Backend, Runner};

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
        let out = compile_for_platform(
            module,
            &Entry::Main,
            platform,
            self.optimize,
            self.lir_options,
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
        let out = compile_for_platform(
            &program.module,
            &Entry::Tests(tests),
            platform,
            self.optimize,
            self.lir_options,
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
}
