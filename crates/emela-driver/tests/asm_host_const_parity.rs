//! Checks the host boundary of target `asm` (arguments, standard output and standard error, closed
//! pipes), module `const`s, and the defects whose message holds a value: against target `js` where
//! the outcome does not depend on timing, with and without optimization, and with no object live
//! at the end (a leak exits with 99). Also checks what the target accepts and where it writes.
//!
//! `linux_targets` runs the same programs as Linux executables of both ISAs; it needs Docker:
//!
//! ```sh
//! cargo test -p emela-driver --test asm_host_const_parity -- --ignored
//! ```

use std::ffi::OsString;
use std::io::Write;
#[cfg(unix)]
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::Child;
use std::process::{Command, Stdio};
#[cfg(unix)]
use std::time::{Duration, Instant};

use emela_codegen_asm::platform::Platform;
use emela_driver::{
    Analysis, CoreAsm, CoreJs, DoctorFormat, Input, Lower, LowerTests, OsFs, Output, RunOptions,
    RunOutput, Target, TestOptions, TestOutcome, build, code, default_test_out_dir_for, doctor,
    project_target, run, test,
};

/// What a program did: its exit code, stdout and stderr. A signal has no exit code.
#[derive(Debug, PartialEq, Eq, Clone)]
struct Outcome {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl From<RunOutput> for Outcome {
    fn from(o: RunOutput) -> Self {
        Outcome {
            code: Some(o.code),
            stdout: String::from_utf8(o.stdout).expect("stdout is UTF-8"),
            stderr: String::from_utf8(o.stderr).expect("stderr is UTF-8"),
        }
    }
}

// ---- Programs ----

/// A program, how it is started, and what it is to do.
struct Case {
    name: &'static str,
    src: String,
    args: &'static [&'static str],
    code: i32,
    stdout: &'static str,
    stderr: &'static str,
}

fn input_of(dir: &Path, src: &str) -> Input {
    let path = dir.join("main.emel");
    std::fs::write(&path, src).expect("write the program");
    let mut input = Input::resolve(&OsFs, &path).expect("resolve the program");
    input.experimental = vec!["unsigned-int".to_owned()];
    input
}

fn asm_backend(optimize: bool) -> CoreAsm {
    CoreAsm::default()
        .with_optimize(optimize)
        .with_leak_check(true)
}

fn asm_frontend(optimize: bool) -> Lower {
    Lower::default()
        .with_target(Target::Asm)
        .with_optimize(optimize)
}

fn messages(analysis: &Analysis) -> Vec<&str> {
    let all = analysis.diagnostics.iter();
    all.map(|d| d.message.as_str()).collect()
}

/// Builds the program in `dir` and returns the executable.
fn compile(dir: &Path, name: &str, src: &str, optimize: bool, platform: Platform) -> PathBuf {
    std::fs::create_dir_all(dir).expect("create a directory");
    let mut backend = asm_backend(optimize).with_platform(platform);
    let (analysis, entry) = build(
        &OsFs,
        &input_of(dir, src),
        &mut asm_frontend(optimize),
        &mut backend,
        &dir.join("out"),
    );
    match entry {
        Some(entry) if !analysis.has_errors() => entry,
        _ => panic!("{name} (optimize={optimize}): {:#?}", messages(&analysis)),
    }
}

fn run_js(case: &Case) -> Outcome {
    let work = tempfile::tempdir().expect("create a directory");
    let options = RunOptions {
        out_dir: work.path().join("out"),
        js_host: emela_driver::js_host_program(),
        args: case.args.iter().map(OsString::from).collect(),
        output: Output::Capture,
    };
    let (analysis, output) = run(
        &OsFs,
        &input_of(work.path(), &case.src),
        &mut Lower::default(),
        &mut CoreJs,
        &options,
        |_, _| {},
    );
    match output {
        Some(output) if !analysis.has_errors() => output.into(),
        _ => panic!("{}: js: {:#?}", case.name, messages(&analysis)),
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

fn fixture(name: &str) -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../emela-codegen-c/tests/programs");
    let src = std::fs::read_to_string(dir.join(format!("{name}.emel")))
        .expect("read a program")
        .replace("\r\n", "\n");
    // `asm` has no external functions of a program: print with `dbg`.
    // The const probe must stay pure. dbg now requires Io.
    let src = src.replace("  print(\"probe\")\n", "");
    src.replace("@external(js, \"console.log\")\n", "")
        .replace("@external(c, \"./print.c\", \"emela_test_print\")\n", "")
        .replace(
            "pure fn print(s: String) -> ()",
            "fn print(s: String) -> () { _ = dbg(s) }",
        )
}

/// Every program whose outcome does not depend on timing.
fn cases() -> Vec<Case> {
    let case = |name, src: &str, args, code, stdout, stderr| Case {
        name,
        src: src.to_owned(),
        args,
        code,
        stdout,
        stderr,
    };
    vec![
        // ---- Arguments ----
        case(
            "process_args",
            &fixture("process_args"),
            &[],
            0,
            "[] None None\n",
            "",
        ),
        case("args_none", ARGS, &[], 0, "0 [] None None None None\n", ""),
        case(
            "args",
            ARGS,
            &["alpha", "beta gamma", "日本語"],
            0,
            "3 [\"alpha\", \"beta gamma\", \"日本語\"] Some(\"alpha\") Some(\"日本語\") None None\n",
            "",
        ),
        case(
            "args_edges",
            ARGS,
            &["", "é\"\\\t", "😀 --flag"],
            0,
            "3 [\"\", \"é\\\"\\\\\\t\", \"😀 --flag\"] Some(\"\") Some(\"😀 --flag\") None None\n",
            "",
        ),
        case(
            "args_and_exit_code",
            r##"
import Std.Process.{Args, ExitCode, SystemArgs, exit_code}
fn main() -> ExitCode { with SystemArgs { exit_code(List.length((use Args).list()) + 40) } }
"##,
            &["a", "b"],
            42,
            "",
            "",
        ),
        // ---- Standard output and standard error ----
        case(
            "process_stdout",
            &fixture("process_stdout"),
            &[],
            0,
            "ab\nc\nd\r\ne\nno newline",
            "xy\n1\nz\n",
        ),
        case(
            "empty_writes",
            r##"
import Std.Console.{Console, SystemConsole}
import Std.Process.{Stderr, Stdout, SystemStderr, SystemStdout}
fn main() {
  with SystemConsole, SystemStdout, SystemStderr {
    (use Stdout).print("")
    (use Console).print_line("")
    (use Stderr).print("")
    (use Console).print_error_line("")
    (use Stdout).print_line("あ\u{0}b")
  }
}
"##,
            &[],
            0,
            "\nあ\0b\n",
            "\n",
        ),
        // ---- Constants ----
        case(
            "consts",
            &fixture("consts"),
            &[],
            101,
            "",
            "\"hello 3\"\n\"[\\\"a\\\", \\\"b\\\", \\\"c\\\"] 21 hello 3\"\n22\n\
             defect: while evaluating const BROKEN: division by zero\n",
        ),
        case(
            "const_self_release",
            &fixture("const_self_release"),
            &[],
            101,
            "",
            "defect: const SELF refers to itself while being evaluated\n\
             note: the release of handler PoolH also failed: release failed\n",
        ),
        case(
            "bytes_hex_defect",
            &fixture("bytes_hex_defect"),
            &[],
            101,
            "",
            "Bytes.hex(\"ff\")\ndefect: while evaluating const BROKEN: Bytes.hex was given a \
             string that is not hexadecimal: \"8 9\"\n",
        ),
        case(
            "consts_are_evaluated_once",
            r##"
type Point(x: Int, y: Float, tags: List[String])

const COUNT: Int = List.length([1, 2, 3])
const RATIO: Float = Float.from_int(COUNT) / 2.0
const ORIGIN: Point = Point(x: COUNT, y: RATIO, tags: List.map([1, 2], |n| "t#{n + COUNT}"))
const LONG: Int64 = Int64.from_int(COUNT) * 5000000000
const NOTHING: () = ()
const UNUSED: String = panic("unused")

fn sum(n: Int, acc: Int) -> Int { if n == 0 { acc } else { sum(n - 1, acc + ORIGIN.x + COUNT) } }

fn main() {
  _ = dbg("start")
  _ = dbg(ORIGIN.tags)
  _ = dbg(sum(1000, 0))
  _ = dbg("#{ORIGIN.x} #{ORIGIN.y} #{RATIO} #{LONG} #{List.length(ORIGIN.tags)}")
  NOTHING
  NOTHING
}
"##,
            &[],
            0,
            "",
            "\"start\"\n[\"t4\", \"t5\"]\n6000\n\"3 1.5 1.5 15000000000 2\"\n",
        ),
        // The const in the middle adds its name to the message, too.
        case(
            "nested_broken_consts",
            r##"
const ZERO: Int = List.length([1]) - 1
const INNER: String = "#{7 / ZERO}"
const OUTER: List[String] = ["kept", INNER]
fn main() { _ = dbg(OUTER) }
"##,
            &[],
            101,
            "",
            "defect: while evaluating const OUTER: while evaluating const INNER: division by zero\n",
        ),
        // The release evaluates the const again and gets the remembered defect.
        case(
            "broken_const_is_remembered",
            r##"
effect Guard { fn check() -> Int }
handler Uses: Guard {
  init { Self }
  fn check() { BROKEN }
  release { _ = dbg(BROKEN) }
}
fn divide(n: Int) -> Int {
  n / List.length(List.map([0], |x| x)) / (n - 7)
}
const BROKEN: Int = divide(7)
fn main() { with Uses() { _ = dbg((use Guard).check()) } }
"##,
            &[],
            101,
            "",
            "defect: while evaluating const BROKEN: division by zero\n\
             note: the release of handler Uses also failed: while evaluating const BROKEN: division by zero\n",
        ),
        // ---- Defects with a value ----
        case(
            "defect_shift",
            &fixture("defect_shift"),
            &[],
            101,
            "",
            "\"1000000000\"\n\"8\"\ndefect: cannot convert 30000000000.0 to Int\n",
        ),
        case(
            "unsigned_shift_negative",
            &fixture("unsigned_shift_negative"),
            &[],
            101,
            "",
            "15\ndefect: negative shift amount: -1\n",
        ),
        case(
            "shift_by_the_minimum",
            r##"
fn shift(n: Int, by: Int) -> Int { Int.shift_right(n, by) }
fn main() {
  _ = dbg(shift(-8, 40))
  _ = dbg(shift(1, 0 - 2147483647 - 1))
}
"##,
            &[],
            101,
            "",
            "-1\ndefect: negative shift amount: -2147483648\n",
        ),
        case(
            "shift_of_a_long",
            r##"
fn shift(n: Int64, by: Int) -> Int64 { Int64.shift_left(n, by) }
fn main() {
  _ = dbg(shift(Int64.from_int(1), 40))
  _ = dbg(shift(Int64.from_int(1), -17))
}
"##,
            &[],
            101,
            "",
            "1099511627776\ndefect: negative shift amount: -17\n",
        ),
        case(
            "float_out_of_range",
            r##"
fn convert(x: Float) -> Int { Float.truncate(x) }
fn main() {
  _ = dbg(convert(-2147483648.5))
  _ = dbg(convert(2147483647.9))
  _ = dbg(convert(-2147483649.0))
}
"##,
            &[],
            101,
            "",
            "-2147483648\n2147483647\ndefect: cannot convert -2147483649.0 to Int\n",
        ),
        case(
            "float_not_a_number",
            r##"
fn nan(x: Float) -> Float { x / x }
fn main() { _ = dbg(Float.ceil(nan(0.0))) }
"##,
            &[],
            101,
            "",
            "defect: cannot convert NaN to Int\n",
        ),
        case(
            "float_infinite",
            r##"
fn over(x: Float) -> Float { -1.0 / x }
fn main() { _ = dbg(Float.round(over(0.0))) }
"##,
            &[],
            101,
            "",
            "defect: cannot convert -Infinity to Int\n",
        ),
        // The objects in registers at the defect are released: leaves keep them there.
        case(
            "shift_keeps_live_objects",
            &live_objects("Int.shift_left(1, by)"),
            &[],
            101,
            "",
            "18\n\"released\"\ndefect: negative shift amount: -3\n",
        ),
        case(
            "float_keeps_live_objects",
            &live_objects("Float.floor(Float.from_int(by) * 1.0e10) + 1"),
            &[],
            101,
            "",
            "11\n\"released\"\ndefect: cannot convert -30000000000.0 to Int\n",
        ),
    ]
}

const ARGS: &str = r##"
import Std.Console.{Console, SystemConsole}
import Std.Process.{Args, SystemArgs}
fn main() {
  with SystemArgs, SystemConsole {
    a = use Args
    all = a.list()
    (use Console).print_line(
      "#{List.length(all)} #{all} #{a.get(0)} #{a.get(2)} #{a.get(-1)} #{a.get(2147483647)}",
    )
  }
}
"##;

/// A leaf with many live references, integers and Floats around `op`, which fails for a negative
/// `by`, under a handler with a release.
fn live_objects(op: &str) -> String {
    format!(
        r##"
effect Guard {{ fn check() -> () }}
handler Released: Guard {{
  init {{ Self }}
  fn check() {{ () }}
  release {{ _ = dbg("released") }}
}}
fn leaf(a: String, b: String, c: List[Int], d: List[Int], x: Float, y: Float, by: Int) -> Int {{
  p = by * 3
  q = by + 5
  z = x * y + 1.5
  w = x - y
  r = {op}
  s = String.byte_size(a) + String.byte_size(b) + List.length(c) + List.length(d)
  if z > w {{ r + s + p - p + q - q }} else {{ s }}
}}
fn call(by: Int) -> Int {{
  n = by + 10
  leaf("a#{{n}}", "bc#{{n}}", List.map([1, 2], |v| v + n), List.map([n], |v| v), 2.5, 0.5, by)
}}
fn main() {{
  with Released() {{
    (use Guard).check()
    _ = dbg(call({start}))
    _ = dbg(call(-3))
  }}
}}
"##,
        start = if op.starts_with("Int") { 3 } else { 0 },
    )
}

/// Runs `check` on every case at once, so that one run lists all that fail.
fn for_each_case(cases: &[Case], check: impl Fn(&Case) + Sync) {
    let bad: Vec<&str> = std::thread::scope(|scope| {
        let running: Vec<_> = cases
            .iter()
            .map(|case| (case.name, scope.spawn(|| check(case))))
            .collect();
        running
            .into_iter()
            .filter_map(|(name, thread)| thread.join().is_err().then_some(name))
            .collect()
    });
    assert!(bad.is_empty(), "failed: {bad:?}");
}

fn expected(case: &Case) -> Outcome {
    Outcome {
        code: Some(case.code),
        stdout: case.stdout.to_owned(),
        stderr: case.stderr.to_owned(),
    }
}

/// `js` does what each case says, so the tables cannot hold a wrong expectation.
#[test]
fn js_agrees_with_the_cases() {
    if !have_js_host() {
        eprintln!("skipping js_agrees_with_the_cases: no JS host");
        return;
    }
    for some in cases().chunks(8) {
        for_each_case(some, |case| {
            assert_eq!(run_js(case), expected(case), "{}: js", case.name);
        });
    }
}

#[test]
fn asm_agrees_with_the_cases() {
    let Some(platform) = Platform::host() else {
        return;
    };
    for_each_case(&cases(), |case| {
        for optimize in [true, false] {
            let work = tempfile::tempdir().expect("create a directory");
            let exe = compile(work.path(), case.name, &case.src, optimize, platform);
            let args: Vec<OsString> = case.args.iter().map(OsString::from).collect();
            assert_eq!(
                execute(&exe, &args),
                expected(case),
                "{}: asm (optimize={optimize})",
                case.name
            );
        }
    });
}

/// The Windows executables cannot run here; they are to build at least.
#[test]
fn builds_for_windows() {
    for_each_case(&cases(), |case| {
        let work = tempfile::tempdir().expect("create a directory");
        let exe = compile(
            work.path(),
            case.name,
            &case.src,
            true,
            Platform::WindowsX86_64,
        );
        let bytes = std::fs::read(exe).expect("read the executable");
        assert!(bytes.starts_with(b"MZ"), "{}", case.name);
    });
}

// ---- Processes ----

/// Waits for the program, and kills one that does not end.
#[cfg(unix)]
fn wait(mut child: Child) -> Option<i32> {
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().expect("wait for the program") {
            return status.code();
        }
        if start.elapsed() > Duration::from_secs(60) {
            child.kill().expect("kill the program");
            panic!("the program did not end");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn execute(exe: &Path, args: &[OsString]) -> Outcome {
    let output = Command::new(exe)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("start the program");
    Outcome {
        code: output.status.code(),
        stdout: String::from_utf8(output.stdout).expect("stdout is UTF-8"),
        stderr: String::from_utf8(output.stderr).expect("stderr is UTF-8"),
    }
}

/// Each maximal ill-formed subsequence of an argument becomes U+FFFD (`[api.std.process]`).
#[cfg(unix)]
#[test]
fn arguments_that_are_not_utf_8() {
    use std::os::unix::ffi::OsStringExt;
    let Some(platform) = Platform::host() else {
        return;
    };
    let args: [&[u8]; 14] = [
        b"a\xFFb",
        b"\xE3\x81",
        b"\xE3\x81x",
        b"\xE3\x81\xE3\x81\x82",
        b"\xED\xA0\x80",
        b"\xED\x9F\xBF",
        b"\xE0\x9F\xBF\xE0\xA0\x80",
        b"\xF0\x9F\x98\x80\xF0\x9F\x98",
        b"\xF0\x8F\xBF\xBF",
        b"\xF4\x8F\xBF\xBF\xF4\x90\x80\x80",
        b"\xF5\x80",
        b"\xC0\xAF\xC1\xBF\xC2\x80",
        b"\x80\xBF",
        b"\xC2",
    ];
    let src = r##"
import Std.Process.{Args, Stdout, SystemArgs, SystemStdout}
fn main() { with SystemArgs, SystemStdout { (use Stdout).print(String.join((use Args).list(), "|")) } }
"##;
    let work = tempfile::tempdir().expect("create a directory");
    let exe = compile(work.path(), "invalid_args", src, true, platform);
    let given: Vec<OsString> = args
        .iter()
        .map(|a| OsString::from_vec(a.to_vec()))
        .collect();
    let lossy: Vec<_> = args.iter().map(|a| String::from_utf8_lossy(a)).collect();
    let got = execute(&exe, &given);
    assert_eq!((got.code, got.stderr.as_str()), (Some(0), ""));
    assert_eq!(got.stdout, lossy.join("|"));
}

// ---- Closed pipes ----

/// Writes lines to standard output for ever, by `write`, under a handler whose release writes to
/// both streams.
fn endless(write: &str) -> String {
    format!(
        r##"
import Std.Console.{{Console, SystemConsole}}
import Std.Process.{{Stderr, Stdout, SystemStderr, SystemStdout}}
effect Guard {{ fn check() -> () }}
handler Released(label: String): Guard {{
  init(label: String) {{ Self(label: "released #{{label}}") }}
  fn check() {{ () }}
  release {{
    (use Stdout).print_line("discarded")
    (use Stderr).print_line(self.label)
  }}
}}
fn forever(i: Int) -> () uses {{ Console, Stdout }} {{
  {write}
  forever(i + 1)
}}
fn main() {{
  with SystemConsole, SystemStdout, SystemStderr {{
    with Released("outer") {{ with Released("inner") {{ forever(0) }} }}
    (use Stderr).print_line("not reached")
  }}
}}
"##
    )
}

/// The programs that write to standard output for ever, with what they write to standard error.
fn endless_programs() -> Vec<(&'static str, String, &'static str)> {
    const RELEASED: &str = "released inner\nreleased outer\n";
    vec![
        (
            "stdout",
            endless("(use Stdout).print_line(\"line #{i}\")"),
            RELEASED,
        ),
        (
            "print",
            endless("(use Stdout).print(\"line #{i}\\n\")"),
            RELEASED,
        ),
        (
            "console",
            endless("(use Console).print_line(\"line #{i}\")"),
            RELEASED,
        ),
        // A defect on the way out changes neither the exit code nor standard error.
        (
            "failing_release",
            r##"
import Std.Process.{Stdout, SystemStdout}
effect Guard { fn check() -> () }
handler Bad: Guard {
  init { Self }
  fn check() { () }
  release { panic("in release") }
}
fn forever(i: Int) -> () uses { Stdout } {
  (use Stdout).print_line("line #{i}")
  forever(i + 1)
}
fn main() { with SystemStdout { with Bad() { forever(0) } } }
"##
            .to_owned(),
            "",
        ),
    ]
}

/// The first write to a standard output whose reader is gone unwinds the program: the releases
/// run, their writes to it are discarded, and the program exits with 141. It has an exit code, so
/// no signal ended it.
#[cfg(unix)]
#[test]
fn a_closed_stdout_unwinds_with_141() {
    let Some(platform) = Platform::host() else {
        return;
    };
    for (name, src, released) in endless_programs() {
        for optimize in [true, false] {
            let work = tempfile::tempdir().expect("create a directory");
            let exe = compile(work.path(), name, &src, optimize, platform);
            let mut child = Command::new(exe)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("start the program");
            let mut stdout = BufReader::new(child.stdout.take().expect("a pipe"));
            let mut stderr = child.stderr.take().expect("a pipe");
            let mut first = String::new();
            stdout.read_line(&mut first).expect("read a line");
            assert_eq!(first, "line 0\n", "{name}");
            drop(stdout);
            let code = wait(child);
            let mut errors = String::new();
            stderr.read_to_string(&mut errors).expect("read stderr");
            assert_eq!(
                (code, errors.as_str()),
                (Some(141), released),
                "{name} (optimize={optimize})"
            );
        }
    }
}

/// Writes to standard error from every place that can, then `done` to standard output.
const ERRORS: &str = r##"
import Std.Console.{Console, SystemConsole}
import Std.Process.{Stderr, Stdout, SystemStderr, SystemStdout}
fn errors(i: Int) -> () uses { Console, Stderr, Io } {
  if i < 20000 {
    (use Stderr).print_line("error #{i}")
    (use Console).print_error_line("console error #{i}")
    _ = dbg(i)
    errors(i + 1)
  }
}
fn main() {
  with SystemConsole, SystemStdout, SystemStderr {
    errors(0)
    (use Stdout).print_line("done")
  }
}
"##;

/// The programs that write to standard error, with what they write to standard output.
const ERROR_PROGRAMS: [(&str, &str, &str); 2] = [
    ("errors", ERRORS, "done\n"),
    // `dbg` alone writes there, too.
    (
        "only_dbg",
        r##"
fn count(i: Int) -> () {
  if i < 20000 {
    _ = dbg(i)
    count(i + 1)
  }
}
fn main() { count(0) }
"##,
        "",
    ),
];

/// Writes to a standard error whose reader is gone are discarded, and the program goes on.
#[cfg(unix)]
#[test]
fn a_closed_stderr_is_discarded() {
    let Some(platform) = Platform::host() else {
        return;
    };
    for (name, src, expected) in ERROR_PROGRAMS {
        for optimize in [true, false] {
            let work = tempfile::tempdir().expect("create a directory");
            let exe = compile(work.path(), name, src, optimize, platform);
            let mut child = Command::new(exe)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("start the program");
            drop(child.stderr.take());
            let mut stdout = child.stdout.take().expect("a pipe");
            let code = wait(child);
            let mut text = String::new();
            stdout.read_to_string(&mut text).expect("read stdout");
            assert_eq!(
                (code, text.as_str()),
                (Some(0), expected),
                "{name} (optimize={optimize})"
            );
        }
    }
}

/// Nothing of a long output is lost when the reader is slow and the descriptor does not block.
#[cfg(unix)]
#[test]
fn a_full_nonblocking_stdout_is_waited_for() {
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    let Some(platform) = Platform::host() else {
        return;
    };
    let src = r##"
import Std.Process.{Stdout, SystemStdout}
fn main() {
  with SystemStdout {
    (use Stdout).print(String.join(List.map(List.range(0, 200000), |i| "line #{i}"), "\n"))
    (use Stdout).print_line(" end")
  }
}
"##;
    let work = tempfile::tempdir().expect("create a directory");
    let exe = compile(work.path(), "long", src, true, platform);
    let (mut ours, theirs) = UnixStream::pair().expect("create a socket pair");
    theirs.set_nonblocking(true).expect("make it nonblocking");
    let child = Command::new(exe)
        .stdin(Stdio::null())
        .stdout(Stdio::from(OwnedFd::from(theirs)))
        .spawn()
        .expect("start the program");
    std::thread::sleep(Duration::from_millis(200));
    let mut text = String::new();
    ours.read_to_string(&mut text).expect("read the output");
    assert_eq!(wait(child), Some(0));
    let lines: Vec<String> = (0..200_000).map(|i| format!("line {i}")).collect();
    assert!(
        text == format!("{} end\n", lines.join("\n")),
        "{}",
        text.len()
    );
}

// ---- `emela test` ----

fn write_project(dir: &Path, pome: &str, main: &str) -> Input {
    std::fs::create_dir_all(dir.join("src")).expect("create a directory");
    std::fs::write(dir.join("Pome.toml"), pome).expect("write Pome.toml");
    std::fs::write(dir.join("src/main.emel"), main).expect("write the program");
    Input::resolve(&OsFs, dir).expect("resolve the project")
}

fn run_tests(input: &Input, target: Target, optimize: bool) -> (Vec<TestOutcome>, String) {
    let options = TestOptions {
        out_dir: default_test_out_dir_for(input, target),
        js_host: emela_driver::js_host_program(),
        filter: None,
        output: Output::Capture,
        reporter: emela_driver::Reporter::Plain,
        color: false,
    };
    let mut frontend = LowerTests::default().with_target(target);
    let mut out = Vec::new();
    let (analysis, report) = if target == Target::Js {
        test(
            &OsFs,
            input,
            &mut frontend,
            &mut CoreJs,
            &options,
            |_| {},
            &mut out,
        )
    } else {
        test(
            &OsFs,
            input,
            &mut frontend,
            &mut asm_backend(optimize),
            &options,
            |_| {},
            &mut out,
        )
    };
    assert!(
        !analysis.has_errors(),
        "{target}: {:?}",
        messages(&analysis)
    );
    let results = report.expect("the tests ran").results;
    (
        results.into_iter().map(|r| r.outcome).collect(),
        String::from_utf8(out).expect("UTF-8"),
    )
}

/// Constants live as long as the program, so a later test sees the value and the defect that an
/// earlier one left.
#[test]
fn consts_and_defects_in_tests() {
    if !have_js_host() || Platform::host().is_none() {
        eprintln!("skipping consts_and_defects_in_tests");
        return;
    }
    let work = tempfile::tempdir().expect("create a directory");
    let main = r##"
effect Pool { fn get() -> Int }
handler PoolH: Pool {
  init { Self }
  release { () }
  fn get() { 0 }
}
fn probe() -> Bool { True }
fn shift(by: Int) -> Int { Int.shift_left(1, by) }

const NAMES: List[String] = List.map([1, 2], |n| "n#{n}")
const BROKEN: Int = List.length(NAMES) / (List.length(NAMES) - 2)
const CHECKED: Int = checked(List.length(NAMES))
const SELF: Int = with PoolH() { if probe() { SELF } else { 0 } }

fn checked(n: Int) -> Int {
  assert n == 3
  n
}

fn main() { () }

@test
fn value() { assert NAMES == ["n1", "n2"] }
@test
fn value_again() { assert List.length(NAMES) == 2 }
@test
fn broken() { assert BROKEN == 1 }
@test
fn broken_again() { assert BROKEN == 1 }
@test
fn failed_assert() { assert CHECKED == 1 }
@test
fn self_reference() { assert SELF == 1 }
@test
fn negative() { assert shift(-2) == 1 }
@test
fn last() { assert shift(2) == 4 }
"##;
    let input = write_project(work.path(), "", main);
    let js = run_tests(&input, Target::Js, true);
    assert_eq!(js.0.len(), 8);
    assert_eq!(js.0[7], TestOutcome::Passed);
    for optimize in [true, false] {
        assert_eq!(
            run_tests(&input, Target::Asm, optimize),
            js,
            "asm (optimize={optimize}) and js differ"
        );
    }
}

// ---- What the target accepts, and where it writes ----

/// The diagnostics of a program that does not build.
fn rejected(src: &str) -> Vec<(Option<&'static str>, String)> {
    let work = tempfile::tempdir().expect("create a directory");
    let out = work.path().join("out");
    let (analysis, entry) = build(
        &OsFs,
        &input_of(work.path(), src),
        &mut asm_frontend(true),
        &mut asm_backend(true),
        &out,
    );
    assert!(entry.is_none() && analysis.has_errors(), "it built");
    assert!(!out.exists(), "a failed build writes nothing");
    let errors = analysis.diagnostics.into_iter();
    errors
        .filter(|d| d.severity == emela_driver::Severity::Error)
        .map(|d| (d.code, d.message))
        .collect()
}

#[test]
fn outputs_are_kept_apart() {
    let Some(platform) = Platform::host() else {
        return;
    };
    let name = if platform == Platform::WindowsX86_64 {
        "main.exe"
    } else {
        "main"
    };
    let work = tempfile::tempdir().expect("create a directory");
    let main = "fn main() { _ = dbg(\"main\") }\n@test\nfn passes() { assert 1 + 1 == 2 }\n";
    let input = write_project(work.path(), "[build]\ntarget = \"asm\"\n", main);
    assert_eq!(
        project_target(&OsFs, &input).expect("a target"),
        Some(Target::Asm)
    );
    let out = input.default_out_dir_for(Target::Asm);
    let (analysis, built) = build(
        &OsFs,
        &input,
        &mut asm_frontend(true),
        &mut asm_backend(true),
        &out,
    );
    assert!(!analysis.has_errors(), "{:?}", messages(&analysis));
    let built = built.expect("an executable");
    assert_eq!(built, input.base.join("target/emela/asm").join(name));
    let before = std::fs::read(&built).expect("read the executable");

    let (outcomes, _) = run_tests(&input, Target::Asm, true);
    assert_eq!(outcomes, [TestOutcome::Passed]);
    let tests = input.base.join("target/emela/test-asm").join(name);
    assert!(tests.is_file(), "{} is missing", tests.display());
    assert!(std::fs::read(&built).expect("read the executable") == before);
    assert_eq!(execute(&built, &[]).stderr, "\"main\"\n");
}

#[test]
fn a_program_without_main_does_nothing() {
    let Some(platform) = Platform::host() else {
        return;
    };
    let work = tempfile::tempdir().expect("create a directory");
    let exe = compile(
        work.path(),
        "library",
        "pub fn f() -> Int { 1 }\n",
        true,
        platform,
    );
    let nothing = Outcome {
        code: Some(0),
        stdout: String::new(),
        stderr: String::new(),
    };
    assert_eq!(execute(&exe, &[]), nothing);
}

#[test]
fn rejects_what_the_target_does_not_have() {
    let service = "import Std.Http\nimport Std.Http.Request.{Request}\nimport Std.Http.Response.{Response}\n\n@entry(Http.serve)\npub fn app(request: Request) -> Response {\n  Response.new(200, request.url)\n}\n";
    let errors = rejected(service);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].0, Some(code::HTTP_SERVICE_ON_C));

    let errors = rejected(
        "@export(asm, \"add\")\npub fn add(a: Int, b: Int) -> Int { a + b }\nfn main() { () }\n",
    );
    assert_eq!(errors.len(), 1, "{errors:?}");

    let errors = rejected(
        "@external(js, \"console.log\")\nfn log(s: String) -> () uses {}\nfn main() { log(\"x\") }\n",
    );
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].0, Some(code::MISSING_EXTERNAL_TARGET));
}

/// Only an external function that the program can call needs a binding: neither an unused one nor
/// one behind an operation that nothing performs.
#[test]
fn accepts_unbound_externals_that_nothing_calls() {
    let Some(platform) = Platform::host() else {
        return;
    };
    let src = r##"
import Std.Console.{Console}
import Std.Platform.{Platform}

@external(js, "console.log")
fn log(s: String) -> () uses {}

effect Two {
  fn used() -> Int
  fn unused(s: String) -> ()
}
handler Both: Two {
  fn used() { 7 }
  fn unused(s) { log(s) }
}
fn main() { with Platform(), Both { (use Console).print_line("#{(use Two).used()}") } }
"##;
    for optimize in [true, false] {
        let work = tempfile::tempdir().expect("create a directory");
        let exe = compile(work.path(), "unbound", src, optimize, platform);
        let got = execute(&exe, &[]);
        assert_eq!(
            (got.code, got.stdout.as_str(), got.stderr.as_str()),
            (Some(0), "7\n", "")
        );
    }
}

/// The environment variable that marks the child of [`needs_no_tools`].
const CHILD: &str = "EMELA_ASM_HOST_CHILD";

/// The build starts no program: it works without a `PATH` and with a C compiler that is not there.
/// The environment belongs to the whole process, so a child runs the build.
#[test]
fn needs_no_tools() {
    if Platform::host().is_none() {
        return;
    }
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().expect("this test"))
            .args(["--exact", "needs_no_tools"])
            .env(CHILD, "1")
            .env("EMELA_CC", "/nonexistent/cc")
            .env("PATH", "")
            .output()
            .expect("start the child");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        return;
    }
    let work = tempfile::tempdir().expect("create a directory");
    let input = write_project(
        work.path(),
        "",
        "fn main() { _ = dbg(1) }\n@test\nfn t() { () }\n",
    );
    let options = RunOptions {
        out_dir: input.default_out_dir_for(Target::Asm),
        js_host: "/nonexistent/node".into(),
        args: Vec::new(),
        output: Output::Capture,
    };
    let (analysis, output) = run(
        &OsFs,
        &input,
        &mut asm_frontend(true),
        &mut asm_backend(true),
        &options,
        |_, _| {},
    );
    assert!(!analysis.has_errors(), "{:?}", messages(&analysis));
    assert_eq!(output.expect("the program ran").stderr, b"1\n");
    let (outcomes, _) = run_tests(&input, Target::Asm, true);
    assert_eq!(outcomes, [TestOutcome::Passed]);
}

#[test]
fn doctor_needs_no_program() {
    let (json, code) = doctor(Some(Target::Asm), "0.0.0", DoctorFormat::Json, false);
    assert_eq!(code, 0, "{json}");
    let compact: String = json.split_whitespace().collect();
    let asm = compact
        .split("{\"target\":")
        .find(|t| t.starts_with("\"asm\""))
        .unwrap_or_else(|| panic!("no target asm: {json}"));
    assert!(asm.contains("\"required\":true"), "{json}");
    assert!(asm.contains("\"programs\":[]"), "{json}");
}

// ---- Linux executables ----

/// How the shell in the container starts a program: with its streams kept, or with a reader of
/// one that goes away.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pipe {
    Kept,
    ClosedStdout,
    ClosedStderr,
}

/// Builds every program for Linux on both ISAs, runs them in containers, and checks what they do.
#[test]
#[ignore = "needs Docker with both linux/amd64 and linux/arm64"]
fn linux_targets() {
    let mut programs: Vec<(Case, Pipe)> = cases().into_iter().map(|c| (c, Pipe::Kept)).collect();
    for (name, src, stderr) in endless_programs() {
        let case = Case {
            name,
            src,
            args: &[],
            code: 141,
            stdout: "line 0\n",
            stderr,
        };
        programs.push((case, Pipe::ClosedStdout));
    }
    for (name, src, stdout) in ERROR_PROGRAMS {
        let case = Case {
            name,
            src: src.to_owned(),
            args: &[],
            code: 0,
            stdout,
            stderr: "",
        };
        programs.push((case, Pipe::ClosedStderr));
    }

    std::thread::scope(|scope| {
        for (platform, docker) in [
            (Platform::LinuxX86_64, "linux/amd64"),
            (Platform::LinuxAarch64, "linux/arm64"),
        ] {
            let programs = &programs;
            scope.spawn(move || run_in_container(programs, platform, docker));
        }
    });
}

fn run_in_container(programs: &[(Case, Pipe)], platform: Platform, docker: &str) {
    let work = tempfile::tempdir().expect("create a directory");
    let quote = |s: &str| format!("'{}'", s.replace('\'', "'\\''"));
    let mut script = String::new();
    let mut runs = Vec::new();
    for (i, (case, pipe)) in programs.iter().enumerate() {
        for optimize in [true, false] {
            let id = format!("{i}-{optimize}");
            let dir = work.path().join(&id);
            compile(&dir, case.name, &case.src, optimize, platform);
            let args: String = case.args.iter().map(|a| format!(" {}", quote(a))).collect();
            let start = format!("timeout 60 /work/{id}/out/main{args}");
            script.push_str(&format!("cd /work/{id}\n"));
            script.push_str(&match pipe {
                Pipe::Kept => format!("{start} >stdout 2>stderr; echo $? >code\n"),
                Pipe::ClosedStdout => {
                    format!("{{ {start} 2>stderr; echo $? >code; }} | head -n 1 >stdout\n")
                }
                Pipe::ClosedStderr => {
                    format!("{{ {start} 2>&1 >stdout; echo $? >code; }} | true; : >stderr\n")
                }
            });
            runs.push((case, optimize, dir));
        }
    }
    let mut child = Command::new("docker")
        .args(["run", "--rm", "-i", "--platform", docker, "-v"])
        .arg(format!("{}:/work", work.path().display()))
        .args(["alpine:latest", "sh"])
        .stdin(Stdio::piped())
        .spawn()
        .expect("run docker");
    let mut stdin = child.stdin.take().expect("a pipe");
    stdin.write_all(script.as_bytes()).expect("send the script");
    drop(stdin);
    let status = child.wait().expect("wait for docker");
    assert!(status.success(), "docker {docker} failed");
    let mut failed = Vec::new();
    for (case, optimize, dir) in runs {
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).expect("read a result");
        let got = Outcome {
            code: Some(read("code").trim().parse().expect("an exit code")),
            stdout: read("stdout"),
            stderr: read("stderr"),
        };
        if got != expected(case) {
            eprintln!("{docker} {} (optimize={optimize}): {got:#?}", case.name);
            failed.push((case.name, optimize));
        }
    }
    assert!(failed.is_empty(), "{docker}: failed: {failed:#?}");
}
