//! M9 cooperative fibers. Compare both optimization levels with JS, including diagnostics,
//! exit status and ordering. A nonempty RC heap exits with 99. Run the ignored test with
//! Docker to exercise both Linux instruction sets.

use std::path::{Path, PathBuf};
use std::process::Command;

use emela_codegen_asm::platform::Platform;
use emela_driver::{
    CoreAsm, CoreJs, Input, Lower, OsFs, Output, RunOptions, RunOutput, RuntimeConfig,
    RuntimeProfile, RuntimeTarget, Target, build, run,
};

/// What a program did: its exit code, stdout and stderr.
#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    code: i32,
    stdout: String,
    stderr: String,
}

impl From<RunOutput> for Outcome {
    fn from(o: RunOutput) -> Self {
        Outcome {
            code: o.code,
            stdout: String::from_utf8(o.stdout).expect("stdout is UTF-8"),
            stderr: String::from_utf8(o.stderr).expect("stderr is UTF-8"),
        }
    }
}

fn write_source(dir: &Path, src: &str) -> Input {
    let path = dir.join("main.emel");
    std::fs::write(&path, src).expect("write the program");
    let mut input = Input::resolve(&OsFs, &path).expect("resolve the program");
    for line in src.lines() {
        if let Some(rest) = line.strip_prefix("# experimental:") {
            for feat in rest.split_whitespace() {
                input.experimental.push(feat.to_owned());
            }
        }
    }
    input
}

fn asm_backend(optimize: bool) -> CoreAsm {
    CoreAsm::default()
        .with_runtime(RuntimeConfig::for_profile(
            RuntimeProfile::Server,
            RuntimeTarget::Asm,
        ))
        .with_optimize(optimize)
        .with_leak_check(true)
}

fn run_source(name: &str, src: &str, target: Target, optimize: bool) -> Outcome {
    let work = tempfile::tempdir().expect("create a directory");
    let input = write_source(work.path(), src);
    let options = RunOptions {
        out_dir: work.path().join("out"),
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
        Target::Asm => run(
            &OsFs,
            &input,
            &mut frontend,
            &mut asm_backend(optimize),
            &options,
            |_, _| {},
        ),
        Target::Native | Target::Wasm => unreachable!(),
    };
    let messages: Vec<_> = analysis.diagnostics.iter().map(|d| &d.message).collect();
    match output {
        Some(output) if !analysis.has_errors() => output.into(),
        _ => panic!("{name}: {target} (optimize={optimize}) failed: {messages:#?}"),
    }
}

/// Whether the JS host is there. `EMELA_ASM_REQUIRE_NODE` makes a missing one an error.
fn have_js_host() -> bool {
    let host = emela_driver::js_host_program();
    let found = Command::new(&host)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    assert!(
        found || std::env::var_os("EMELA_ASM_REQUIRE_NODE").is_none(),
        "the JS host {} is not available",
        host.display()
    );
    found
}

// Repeated joins and wakeups retain references even if a losing completion
// is dropped, or cancellation arrives between a wakeup and the next turn.
const REPEATED: &str = r#"
import Std.Task.{Task}
import Std.Deferred.{Deferred}
import Std.Exit.{Exit, Success, Failure}

fn main() -> () uses { Async } {
  with ready = Deferred[()], data = Deferred[List[String]] {
    with tasks = Task.Group {
      h = tasks.start(|| {
        ready.complete(())
        data.await()
      })
      ready.await()
      dbg(data.poll())
      dbg(data.complete(["one", "two"]))
      dbg(data.complete(["lost"]))
      dbg(h.join())
      dbg(h.join())
      dbg(data.poll())
      dbg(data.await())
      ()
    }
  }
  with ready = Deferred[()], data = Deferred[List[String]] {
    with tasks = Task.Group {
      tasks.start(|| {
        ready.complete(())
        _ = dbg(data.await())
        panic("cancelled task resumed")
      })
      ready.await()
      _ = data.complete(["discarded"])
    }
  }
  with tasks = Task.Group {
    tasks.start(|| panic("cancelled task started"))
    ()
  }
  r = Exit.attempt(|| with tasks = Task.Group {
    h = tasks.start(|| 21)
    h.join() + h.join()
  })
  r match {
    Success(n) -> { _ = dbg(n) }
    Failure(_) -> panic("unexpected failure")
  }
}
"#;

// suspend_external, external_effect and unsigned_external need custom C/JS foreign functions.
// operation_unwinding and attempt_cause use Clock.sleep. Cover the clock-independent part of
// attempt_cause separately. immediate_semaphore only needs print and runs here.
macro_rules! programs {
    ($($name:ident),+ $(,)?) => {
        const PROGRAMS: &[&str] = &[$(stringify!($name)),+];
        $(#[test] fn $name() {
            if !have_js_host() { eprintln!("skipping: no JS host"); return; }
            let name = stringify!($name);
            let src = program(name);
            for optimize in [true, false] {
                let js = run_source(name, &src, Target::Js, optimize);
                if name == "repeated_joins" {
                    assert_eq!(js.code, 0, "{js:?}");
                    assert!(js.stderr.ends_with("42\n"), "{js:?}");
                    assert!(!js.stderr.contains("discarded"), "{js:?}");
                }
                let asm = run_source(name, &src, Target::Asm, optimize);
                assert_ne!(asm.code, 99, "{name}: leak (optimize={optimize})");
                assert_eq!(asm, js, "{name}: optimize={optimize}");
            }
        })+
    };
}

programs!(
    repeated_joins,
    array_map_range_defect_edges,
    attempt_cause,
    attempt_interrupted,
    attempt_unwinding,
    builtin_handlers,
    effect_alias_task,
    escape_wildcard,
    escape_wildcard_interrupt,
    exit_code_suspend,
    generic_main,
    immediate_deferred,
    immediate_deferred_interrupted,
    immediate_semaphore,
    option_array,
    option_error_operators,
    range_fold_map,
    suspend_abandoned,
    suspend_after_resume,
    suspend_resume,
    task_background,
    task_background_open,
    task_deferred,
    task_failures,
    task_fairness,
    task_group,
    task_main_fails,
    task_notes,
    task_queue,
    task_semaphore,
    task_unwinding,
);

fn program(name: &str) -> String {
    if name == "repeated_joins" {
        return REPEATED.to_owned();
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../emela-codegen-c/tests/programs");
    let src = std::fs::read_to_string(dir.join(format!("{name}.emel"))).expect("read a program");
    let src = if name == "attempt_cause" {
        let (before, rest) = src.split_once("fn nap(").unwrap();
        let (_, main) = rest.split_once("fn main()").unwrap();
        let (body, _) = main.split_once("  start = Instant").unwrap();
        let imports = before
            .lines()
            .filter(|l| {
                !l.starts_with("import Std.Clock")
                    && !l.starts_with("import Std.Instant")
                    && !l.starts_with("import Std.State")
            })
            .collect::<Vec<_>>()
            .join("\n");
        format!("{imports}\nfn main(){body}\n}}\n")
    } else {
        src
    };
    // `asm` has no external functions: print with `dbg`.
    src.replace("@external(js, \"console.log\")\n", "")
        .replace("@external(c, \"./print.c\", \"emela_test_print\")\n", "")
        .replace(
            "fn print(s: String) -> () uses {}",
            "fn print(s: String) -> () { _ = dbg(s) }",
        )
}

fn cross_build(dir: &Path, name: &str, src: &str, platform: Platform, optimize: bool) -> PathBuf {
    std::fs::create_dir_all(dir).expect("create a directory");
    let input = write_source(dir, src);
    let mut frontend = Lower::default()
        .with_target(Target::Asm)
        .with_optimize(optimize);
    let mut backend = asm_backend(optimize).with_platform(platform);
    let (analysis, path) = build(&OsFs, &input, &mut frontend, &mut backend, &dir.join("out"));
    assert!(!analysis.has_errors(), "{name}: {:?}", analysis.diagnostics);
    path.expect("built executable")
}

#[test]
fn windows_fiber_runtime_is_demand_driven() {
    let work = tempfile::tempdir().unwrap();
    let effects = r#"
effect Answer { suspend fn get() -> Int }
handler Now: Answer { suspend fn get(resume) { resume(42) } }
fn main() -> () uses { Async } { with a = Now { _ = dbg(a.get()) } }
"#;
    let marker = b"task group was used after it closed";
    for optimize in [true, false] {
        for (name, src, needs) in [("fiber", REPEATED, true), ("effects", effects, false)] {
            let dir = work.path().join(format!("{name}-{optimize}"));
            let path = cross_build(&dir, name, src, Platform::WindowsX86_64, optimize);
            let bytes = std::fs::read(path).unwrap();
            assert!(bytes.starts_with(b"MZ"));
            assert_eq!(bytes.windows(marker.len()).any(|w| w == marker), needs);
        }
    }
}

// ---- Linux executables ----

/// Builds every program for Linux on both ISAs, runs them in containers, and compares with `js`.
#[test]
#[ignore = "needs Docker with both linux/amd64 and linux/arm64"]
fn linux_targets() {
    let work = tempfile::tempdir().expect("create a directory");
    let programs: Vec<_> = PROGRAMS.iter().map(|&name| (name, program(name))).collect();
    let expected: Vec<_> = programs
        .iter()
        .map(|(name, src)| {
            [true, false].map(|optimize| run_source(name, src, Target::Js, optimize))
        })
        .collect();
    let mut failed = Vec::new();
    for (platform, docker) in [
        (Platform::LinuxX86_64, "linux/amd64"),
        (Platform::LinuxAarch64, "linux/arm64"),
    ] {
        let root = work.path().join(docker.replace('/', "-"));
        let mut dirs: Vec<(usize, bool, PathBuf)> = Vec::new();
        for (i, (name, src)) in programs.iter().enumerate() {
            for optimize in [true, false] {
                let dir = root.join(format!("{i}-{optimize}"));
                cross_build(&dir, name, src, platform, optimize);
                dirs.push((i, optimize, dir));
            }
        }
        let status = Command::new("docker")
            .args(["run", "--rm", "--platform", docker, "-v"])
            .arg(format!("{}:/work", root.display()))
            .args([
                "alpine:latest",
                "sh",
                "-c",
                "for d in /work/*; do timeout 60 $d/out/main >$d/stdout 2>$d/stderr; echo $? >$d/code; done",
            ])
            .status()
            .expect("run docker");
        assert!(status.success(), "docker {docker} failed");
        for (i, optimize, dir) in dirs {
            let read = |f: &str| std::fs::read_to_string(dir.join(f)).expect("read a result");
            let got = Outcome {
                code: read("code").trim().parse().expect("an exit code"),
                stdout: read("stdout"),
                stderr: read("stderr"),
            };
            if got != expected[i][usize::from(!optimize)] {
                eprintln!(
                    "{docker} {} (optimize={optimize}):\n{got:#?}\nexpected {:#?}",
                    programs[i].0,
                    expected[i][usize::from(!optimize)]
                );
                failed.push((docker, &programs[i].0, optimize));
            }
        }
    }
    assert!(failed.is_empty(), "failed: {failed:#?}");
}
