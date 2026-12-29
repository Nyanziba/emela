//! Checks effects, handlers, `suspend fn`, typed failures and defect unwinding of target `asm`
//! against target `js`: the exit code, stdout and stderr are the same, with and without
//! optimization, and no object is live at the end (a leak exits with 99).
//!
//! `linux_targets` runs the same programs as Linux executables of both ISAs; it needs Docker:
//!
//! ```sh
//! cargo test -p emela-driver --test asm_effects_parity -- --ignored
//! ```

use std::path::{Path, PathBuf};
use std::process::Command;

use emela_codegen_asm::platform::Platform;
use emela_driver::{
    CoreAsm, CoreJs, Input, Lower, LowerTests, OsFs, Output, RunOptions, RunOutput, Target,
    TestOptions, TestOutcome, build, run, test,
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

/// Runs the program on both targets, and checks that it ends with the code and that the last lines
/// of stderr are `stderr_end`, so that the comparison cannot pass on two equally wrong targets.
fn check(name: &str, src: &str, code: i32, stderr_end: &str) {
    if !have_js_host() {
        eprintln!("skipping {name}: no JS host");
        return;
    }
    let js = run_source(name, src, Target::Js, true);
    assert_eq!(js.code, code, "{name}: js: {js:#?}");
    assert!(js.stderr.ends_with(stderr_end), "{name}: js: {js:#?}");
    for optimize in [true, false] {
        let asm = run_source(name, src, Target::Asm, optimize);
        assert_eq!(asm, js, "{name}: asm (optimize={optimize}) and js differ");
    }
}

/// A program with the exit code and the end of the stderr it is to have.
type Case = (&'static str, &'static str, i32, &'static str);

macro_rules! cases {
    ($($name:ident: $code:literal, $end:literal, $src:expr;)*) => {
        $(#[test]
        fn $name() {
            check(stringify!($name), $src, $code, $end);
        })*

        const CASES: &[Case] = &[$((stringify!($name), $src, $code, $end)),*];
    };
}

cases! {
    repeated_defect_notes: 0, "\"defect: same\"\n", r##"
import Std.Exit.{Exit, Success, Failure}
import Std.Cause.{Cause}

effect Guard { fn ping() -> () }
handler Bad: Guard {
  init { Self }
  fn ping() { () }
  release { panic("release") }
}
fn boom() -> Int { panic("same") }
fn main() {
  first = Exit.attempt(|| with Bad() { boom() })
  second = Exit.attempt(|| boom())
  first match {
    Success(_) -> panic("unexpected success")
    Failure(c) -> { _ = dbg(Cause.to_string(c)) }
  }
  second match {
    Success(_) -> panic("unexpected success")
    Failure(c) -> { _ = dbg(Cause.to_string(c)) }
  }
}
"##;

    // ---- Handlers of `fn` operations ----

    ask_const: 42, "", r##"
import Std.Process.{ExitCode, exit_code}

effect Ask { fn ask() -> Int }
handler AskConst: Ask { fn ask() { 41 } }

fn main() -> ExitCode {
  n = with AskConst { (use Ask).ask() + 1 }
  exit_code(n)
}
"##;

    plain_handlers: 0, "\"done\"\n", r##"
effect Ask {
  fn ask() -> Int
  fn say(what: String, times: Int) -> String
}
effect Name { fn name() -> String }

handler Const(n: Int, tag: String): Ask {
  init(n: Int) { Self(n:, tag: "tag #{n}") }
  fn ask() { self.n }
  fn say(what, times) { "#{self.tag}: #{what} x#{times}" }
}
handler Named: Name { fn name() { "outer" } }
# An operation that uses the handler outside.
handler Prefixed: Name { fn name() { "inner of #{(use Name).name()}" } }

fn total(n: Int, acc: Int) -> Int uses { Ask } {
  if n == 0 { acc } else { total(n - 1, acc + (use Ask).ask()) }
}

fn show() -> String uses { Ask, Name } {
  "#{(use Name).name()} #{(use Ask).say("hi", total(3, 0))}"
}

fn main() {
  with Const(n: 2), Named {
    _ = dbg(show())
    # Shadows both, and gives them back.
    with Const(n: 5), Prefixed {
      _ = dbg(show())
      with Const(n: 7) { _ = dbg(show()) }
    }
    _ = dbg(show())
    ask = use Ask
    _ = dbg(List.map([1, 2, 3], |x| x * ask.ask()))
  }
  _ = dbg("done")
}
"##;

    // ---- `suspend fn` operations ----

    suspend_values: 0, "\"end\"\n", r##"
effect Get {
  suspend fn int(n: Int) -> Int
  suspend fn long(n: Int64) -> Int64
  suspend fn float(x: Float) -> Float
  suspend fn text(s: String) -> String
  suspend fn option(n: Int) -> Option[String]
  suspend fn unit(n: Int) -> ()
}
handler Now: Get {
  fn int(n) { n + 1 }
  fn long(n) { n * n }
  fn float(x) { x / 2.0 }
  fn text(s) {
    _ = dbg("returning #{s}")
    "<#{s}>"
  }
  fn option(n) { if n == 0 { None } else { Some("some #{n}") } }
  fn unit(n) {
    _ = dbg(n)
    ()
  }
}

fn all(tag: String) -> String uses { Get } {
  g = use Get
  a = g.int(41)
  b = g.long(Int64.from_int(100000))
  c = g.float(5.0)
  d = g.text(tag)
  e = g.option(0).or("none")
  f = g.option(a).or("none")
  g.unit(a)
  # Every value is still there after the suspension points between.
  "#{a} #{b} #{c} #{d} #{e} #{f} #{tag}"
}

fn main() {
  with Now {
    _ = dbg(all("sync"))
    # The value is dropped.
    _ = (use Get).text("dropped")
  }
  _ = dbg("end")
}
"##;

    suspend_values_async: 0, "\"end\"\n", r##"
effect Get {
  suspend fn int(n: Int) -> Int
  suspend fn long(n: Int64) -> Int64
  suspend fn float(x: Float) -> Float
  suspend fn text(s: String) -> String
  suspend fn option(n: Int) -> Option[String]
  suspend fn unit(n: Int) -> ()
}
effect Tick { suspend fn tick() -> () }
handler Ticks: Tick { fn tick() { () } }

# Exercise repeated suspension points before returning.
fn spin(n: Int) -> () uses { Tick } {
  if n == 0 { () } else {
    (use Tick).tick()
    spin(n - 1)
  }
}

handler Slow: Get {
  fn int(n) {
    spin(1100)
    n + 1
  }
  fn long(n) {
    spin(1100)
    n * n
  }
  fn float(x) {
    spin(1100)
    x / 2.0
  }
  fn text(s) {
    spin(1100)
    _ = dbg("returning #{s}")
    "<#{s}>"
  }
  fn option(n) {
    spin(1100)
    if n == 0 { None } else { Some("some #{n}") }
  }
  fn unit(n) {
    spin(1100)
    _ = dbg(n)
    ()
  }
}

fn all(tag: String) -> String uses { Get } {
  g = use Get
  a = g.int(41)
  b = g.long(Int64.from_int(100000))
  c = g.float(5.0)
  d = g.text(tag)
  e = g.option(0).or("none")
  f = g.option(a).or("none")
  g.unit(a)
  "#{a} #{b} #{c} #{d} #{e} #{f} #{tag}"
}

fn main() -> () uses { Async } {
  with Ticks, Slow {
    _ = dbg(all("async"))
    _ = (use Get).text("dropped")
  }
  _ = dbg("end")
}
"##;

    suspend_nested: 0, "\"total 1111\"\n", r##"
effect Step { suspend fn step(n: Int) -> Int }
effect Name { fn name() -> String }

handler Base: Step { fn step(n) { n + 1 } }
# Calls the outer handler from a nested operation.
handler Twice: Step {
  fn step(n) {
    a = helper(n)
    b = (use Step).step(a)
    b * 10
  }
}
handler Res(label: String): Name {
  init(label: String) {
    _ = (use Step).step(0)
    _ = dbg("open #{label}")
    Self(label:)
  }
  fn name() { self.label }
  release {
    n = (use Step).step(1)
    _ = dbg("close #{self.label} #{n}")
  }
}

fn helper(n: Int) -> Int uses { Step } {
  xs = [n, n + 1]
  m = (use Step).step(n)
  List.fold(xs, m, |a, x| a + x)
}

fn work(n: Int) -> Int uses { Step, Io } {
  loop go(i: 0, acc: 0) {
    if i == n { acc } else {
      v = with Res(label: "r#{i}") { (use Step).step(i) + String.length((use Name).name()) }
      go(i + 1, acc + v)
    }
  }
}

fn main() {
  with Base {
    _ = dbg(work(2))
    with Twice {
      _ = dbg(work(2))
      with Twice { _ = dbg(helper(1)) }
    }
  }
  _ = dbg("total #{1000 + 111}")
}
"##;

    suspend_many_arguments: 0, "\"1 2 3 4 5 6 7 8 9 ten\"\n", r##"
effect Many {
  suspend fn seven(a: Int, b: Int, c: Int, d: Int, e: Int, f: Int, g: String) -> String
  suspend fn ten(
    a: Int, b: Int, c: Int, d: Int, e: Int, f: Int, g: Int, h: Int, i: Int, j: String,
  ) -> String
  fn plain(
    a: Int, b: Int, c: Int, d: Int, e: Int, f: Int, g: Int, h: Int, i: Int, j: String,
  ) -> String
}
handler Join: Many {
  fn seven(a, b, c, d, e, f, g) { "#{a} #{b} #{c} #{d} #{e} #{f} #{g}" }
  fn ten(a, b, c, d, e, f, g, h, i, j) {
    "#{a} #{b} #{c} #{d} #{e} #{f} #{g} #{h} #{i} #{j}"
  }
  fn plain(a, b, c, d, e, f, g, h, i, j) {
    "#{a} #{b} #{c} #{d} #{e} #{f} #{g} #{h} #{i} #{j}"
  }
}

fn call(n: Int, s: String) -> String uses { Many, Io } {
  m = use Many
  first = m.seven(n, n + 1, n + 2, n + 3, n + 4, n + 5, s)
  second = m.plain(n, n + 1, n + 2, n + 3, n + 4, n + 5, n + 6, n + 7, n + 8, first)
  _ = dbg(second)
  m.ten(n, n + 1, n + 2, n + 3, n + 4, n + 5, n + 6, n + 7, n + 8, s)
}

fn main() {
  with Join { _ = dbg(call(1, "ten")) }
}
"##;

    // ---- A queue with no producer ----

    not_resumed_in_place: 101, "\"release outer\"\ndefect: deadlock\nnote: the body waits in `take` of `q`\n", r##"
import Std.Queue.{Queue, QueueClosed}
effect Wait { suspend fn wait() -> Int }
effect Name { fn name() -> String }
handler Ignores: Wait { fn wait() { with q = Queue[Int](capacity: 1) { q.take() escape { QueueClosed -> panic("closed") } } } }
handler Res(label: String): Name {
  init(label: String) { Self(label:) }
  fn name() { self.label }
  release { _ = dbg("release #{self.label}") }
}

fn waits(xs: List[String]) -> Int uses { Wait, Name, Io } {
  with Res("frame") {
    n = (use Wait).wait()
    _ = dbg("after wait #{n} #{xs}")
    n
  }
}

fn main() {
  with Res("outer") {
    with Res("inner"), Ignores {
      _ = dbg(waits(["a", "b"]))
    }
    _ = dbg("not reached")
  }
}
"##;

    not_resumed_stalls: 101, "\"release outer\"\ndefect: deadlock\nnote: the body waits in `take` of `q`\n", r##"
import Std.Queue.{Queue, QueueClosed}
effect Wait { suspend fn wait() -> Int }
effect Name { fn name() -> String }
handler Ignores: Wait { fn wait() { with q = Queue[Int](capacity: 1) { q.take() escape { QueueClosed -> panic("closed") } } } }
handler Res(label: String): Name {
  init(label: String) { Self(label:) }
  fn name() { self.label }
  release { _ = dbg("release #{self.label}") }
}

fn waits(xs: List[String]) -> Int uses { Wait, Name, Io } {
  with Res("frame") {
    n = (use Wait).wait()
    _ = dbg("after wait #{n} #{xs}")
    n
  }
}

# With `Async` the host reports a stall before the deadlock unwinds.
fn main() -> () uses { Async } {
  with Res("outer") {
    with Res("inner"), Ignores {
      _ = dbg(waits(["a", "b"]))
    }
    _ = dbg("not reached")
  }
}
"##;

    // The implementation waits too: its releases end before those of its caller, and a release
    // that suspends runs to its end.
    not_resumed_implementation: 101,
        "\"close impl\"\n\"closed impl\"\n\"close main\"\n\"closed main\"\ndefect: deadlock\nnote: the body waits in `take` of `q`\n", r##"
import Std.Queue.{Queue, QueueClosed}
effect Wait { suspend fn wait() -> Int }
effect Outer { suspend fn outer(n: Int) -> Int }
effect Tick { suspend fn tick() -> () }
effect Name { fn name() -> String }
handler Ignores: Wait { fn wait() { with q = Queue[Int](capacity: 1) { q.take() escape { QueueClosed -> panic("closed") } } } }
handler Ticks: Tick { fn tick() { () } }
fn spin(n: Int) -> () uses { Tick } {
  if n == 0 { () } else {
    (use Tick).tick()
    spin(n - 1)
  }
}
handler Res(label: String): Name {
  init(label: String) { Self(label:) }
  fn name() { self.label }
  release {
    _ = dbg("close #{self.label}")
    spin(2500)
    _ = dbg("closed #{self.label}")
  }
}
handler Waits: Outer {
  fn outer(n) {
    m = with Res("impl") {
      spin(1500)
      (use Wait).wait()
    }
    m + n
  }
}

fn main() -> () uses { Async } {
  with Ticks, Ignores, Waits, Res("main") {
    n = (use Outer).outer(1)
    _ = dbg("never #{n}")
  }
}
"##;

    many_pauses: 0, "\"60000\"\n", r##"
effect Tick { suspend fn tick(n: Int) -> Int }
handler Ticks: Tick { fn tick(n) { n + 1 } }

fn spin(n: Int, acc: Int, label: String) -> String uses { Tick } {
  if n == 0 { "#{acc}" } else { spin(n - 1, (use Tick).tick(acc), label) }
}

fn main() -> () uses { Async } {
  with Ticks { _ = dbg(spin(60000, 0, "kept")) }
}
"##;

    // ---- Typed failures ----

    fail_escape: 0, "\"end\"\n", r##"
error NotFound(id: Int)
error Invalid(reason: String, codes: List[Int]) derive Show
error Empty
error Other

effect Name { fn name() -> String }
handler Res(label: String): Name {
  init(label: String) { Self(label:) }
  fn name() { self.label }
  release { _ = dbg("release #{self.label}") }
}

fn find(id: Int) -> String fails NotFound | Empty {
  with Res("find #{id}") {
    if id == 0 { fail Empty }
    if id > 2 { fail NotFound(id:) }
    "user #{id} #{(use Name).name()}"
  }
}

fn check(id: Int) -> String fails NotFound | Invalid | Empty | Other {
  if id < -5 { fail Other }
  if id < 0 { fail Invalid(reason: "negative", codes: [id, 0]) }
  with Res("check") { find(id) }
}

fn describe(id: Int) -> String {
  check(id) escape {
    NotFound(id:) where id > 5 -> "far #{id}"
    NotFound(id:) -> "missing #{id}"
    Invalid(reason:, codes:) -> "invalid: #{reason} #{codes}"
    Empty -> "empty"
    Other -> "other"
  }
}

fn partial(id: Int) -> String fails Invalid | Other {
  check(id) escape {
    NotFound(_) -> "nf"
    Empty -> "e"
  }
}

fn main() {
  _ = dbg(List.map([1, 3, 9, -1, -9, 0], describe))
  _ = dbg(partial(4) escape {
    Invalid(..) -> "i"
    Other -> "o"
  })
  _ = dbg(partial(-4) escape {
    Invalid(..) -> "i"
    Other -> "o"
  })
  _ = dbg(partial(-7) escape {
    Invalid(..) -> "i"
    Other -> "o"
  })
  _ = dbg("end")
}
"##;

    fail_operation: 0, "\"caught gone 2\"\n", r##"
error Gone(why: String)

effect Load {
  fn plain(n: Int) -> String fails Gone
  suspend fn load(n: Int) -> String fails Gone
}
handler Loads: Load {
  fn plain(n) {
    if n > 1 { fail Gone(why: "plain #{n}") }
    "p#{n}"
  }
  fn load(n) {
    if n > 1 { fail Gone(why: "gone #{n}") }
    "l#{n}"
  }
}

fn both(n: Int) -> String fails Gone uses { Load } {
  a = (use Load).load(n) escape { Gone(why:) where n == 3 -> "three" }
  b = (use Load).plain(1)
  "#{a} #{b}"
}

fn main() {
  with Loads {
    try_load = |n| both(n) escape { Gone(why:) -> "caught #{why}" }
    _ = dbg((use Load).plain(5) escape { Gone(why:) -> why })
    _ = dbg(try_load(1))
    _ = dbg(try_load(3))
    _ = dbg(try_load(2))
  }
}
"##;

    main_fails: 1, "\"release a\"\nerror: Stop(code: 3, why: \"no \\\"x\\\"\")\n", r##"
error Stop(code: Int, why: String) derive Show
error Quiet

effect Name { fn name() -> String }
handler Res(label: String): Name {
  init(label: String) { Self(label:) }
  fn name() { self.label }
  release { _ = dbg("release #{self.label}") }
}

fn work(n: Int) -> Int fails Stop | Quiet {
  if n == 0 { fail Quiet }
  if n > 2 { fail Stop(code: n, why: "no \"x\"") }
  n
}

fn main() -> () fails Stop | Quiet {
  with Res("a") {
    with Res("b") {
      _ = dbg(work(1))
      _ = dbg(work(3))
    }
  }
}
"##;

    main_fails_without_show: 1, "error: Quiet\n", r##"
error Quiet
fn main() -> () fails Quiet uses { Async } { fail Quiet }
"##;

    // ---- Defects ----

    panic_unwinds: 101, "\"release a\"\ndefect: stopped at 3\n", r##"
effect Name { fn name() -> String }
handler Res(label: String): Name {
  init(label: String) {
    _ = dbg("open #{label}")
    Self(label:)
  }
  fn name() { self.label }
  release { _ = dbg("release #{self.label}") }
}

fn work(n: Int, xs: List[String]) -> Int uses { Name, Io } {
  if n == 3 { panic("stopped at #{n}") }
  with Res("c#{n}") {
    m = work(n + 1, [(use Name).name(), ..xs])
    _ = dbg("not reached #{xs}")
    m
  }
}

fn main() {
  with Res("a") {
    with Res("b") { _ = dbg(work(1, [])) }
  }
}
"##;

    release_also_fails: 101,
        "\"release first\"\ndefect: work failed\nnote: the release of handler Inner also failed: inner failed\nnote: the release of handler Outer also failed: division by zero\n",
        r##"
effect Name { fn name() -> String }
handler First: Name {
  init { Self }
  fn name() { "first" }
  release { _ = dbg("release first") }
}
handler Outer(label: String, parts: Int): Name {
  init { Self(label: "outer", parts: 0) }
  fn name() { self.label }
  release {
    _ = dbg("release #{self.label}")
    _ = dbg(10 / self.parts)
  }
}
handler Inner: Name {
  init { Self }
  fn name() { "inner" }
  release {
    _ = dbg("release inner")
    panic("inner failed")
  }
}

fn main() {
  with First() {
    with Outer() {
      with Inner() {
        _ = dbg((use Name).name())
        panic("work failed")
      }
    }
  }
}
"##;

    // A release defect becomes a note on the deadlock.
    release_fails_during_deadlock: 101, "\"release first\"\ndefect: deadlock\nnote: the body waits in `take` of `q`\nnote: the release of handler Bad also failed: release failed\n", r##"
import Std.Queue.{Queue, QueueClosed}
effect Wait { suspend fn wait() -> Int }
effect Name { fn name() -> String }
handler Ignores: Wait { fn wait() { with q = Queue[Int](capacity: 1) { q.take() escape { QueueClosed -> panic("closed") } } } }
handler First: Name {
  init { Self }
  fn name() { "first" }
  release { _ = dbg("release first") }
}
handler Bad: Name {
  init { Self }
  fn name() { "bad" }
  release { panic("release failed") }
}
fn main() {
  with First(), Ignores {
    with Bad() { _ = dbg((use Wait).wait()) }
  }
}
"##;

    // A deadlock during cleanup becomes a note on the original defect.
    release_deadlocks: 101, "\"release first\"\ndefect: work failed\nnote: the release of handler Waits also failed: deadlock\nnote: the body waits in `take` of `q`\n", r##"
import Std.Queue.{Queue, QueueClosed}
effect Wait { suspend fn wait() -> Int }
effect Name { fn name() -> String }
handler Ignores: Wait { fn wait() { with q = Queue[Int](capacity: 1) { q.take() escape { QueueClosed -> panic("closed") } } } }
handler First: Name {
  init { Self }
  fn name() { "first" }
  release { _ = dbg("release first") }
}
handler Waits: Name {
  init { Self }
  fn name() { "waits" }
  release { _ = dbg((use Wait).wait()) }
}
fn main() {
  with Ignores, First() {
    with Waits() { panic("work failed") }
  }
}
"##;

    defect_kinds: 101, "defect: not yet implemented\n", r##"
effect Name { fn name() -> String }
handler Res: Name {
  init { Self }
  fn name() { "res" }
  release { _ = dbg("release") }
}
fn main() {
  with Res() { _ = dbg((use Name).name())
  todo() }
}
"##;

    assert_fails: 101, "", r##"
effect Name { fn name() -> String }
handler Res: Name {
  init { Self }
  fn name() { "res" }
  release { _ = dbg("release") }
}
fn main() {
  with Res() {
    n = String.length((use Name).name())
    assert n == 3
    assert n == 4
  }
}
"##;

    division_unwinds: 101, "\"release\"\ndefect: division by zero\n", r##"
effect Num { fn num() -> Int }
handler Zero(names: List[String]): Num {
  init { Self(names: ["z"]) }
  fn num() { List.length(self.names) - 1 }
  release { _ = dbg("release") }
}
fn main() {
  with Zero() {
    xs = ["kept", "alive"]
    n = 10 / (use Num).num()
    _ = dbg("#{n} #{xs}")
  }
}
"##;

    array_set_unwinds: 101,
        "\"release\"\ndefect: Array.set was given position 7 in an array of size 2\n", r##"
import Std.Array.{Array}

effect Num { fn num() -> Int }
handler Seven: Num {
  init { Self }
  fn num() { 7 }
  release { _ = dbg("release") }
}
fn main() {
  with Seven() {
    a = Array.from_list(["a", "b"])
    b = Array.set(a, (use Num).num(), "c")
    _ = dbg("#{a} #{b}")
  }
}
"##;

    map_range_defect: 101, "3\n\"release\"\ndefect: at 3\n", r##"
import Std.Array.{Array}

effect Num { fn num() -> Int }
handler Three: Num {
  init { Self }
  fn num() { 3 }
  release { _ = dbg("release") }
}
fn main() {
  with Three() {
    n = use Num
    # The function is not called again after the defect.
    a = Array.from_list(List.map(List.range(0, 6), |i| {
      _ = dbg(i)
      if i == n.num() { panic("at #{i}") }
      "element #{i}"
    }))
    _ = dbg(Array.size(a))
  }
}
"##;

    // A defect after a nested suspension still unwinds the caller.
    defect_after_wait: 101, "\"release\"\ndefect: late\n", r##"
import Std.Task.{Tasks}
effect Get { suspend fn get() -> String }
handler Late: Get {
  init { Self }
  fn get() {
    with tasks = Tasks() {
      h = tasks.start(|| "one")
      _ = dbg(h.join())
      _ = dbg(h.join())
      panic("late")
    }
  }
  release { _ = dbg("release") }
}
fn main() -> () uses { Async } { with Late() { _ = dbg((use Get).get()) } }
"##;

    // Every frame of the recursion is saved, and runs again after each pause.
    deep_frames: 0, "\"release main\"\n", r##"
import Std.Queue.{Queue, QueueClosed}
effect Tick { suspend fn tick(n: Int) -> Int }
effect Stop { suspend fn stop() -> Int }
effect Name { fn name() -> String }
handler Ticks: Tick { fn tick(n) { n + 1 } }
handler Ignores: Stop { fn stop() { with q = Queue[Int](capacity: 1) { q.take() escape { QueueClosed -> panic("closed") } } } }
handler Res(label: String): Name {
  init(label: String) { Self(label:) }
  fn name() { self.label }
  release { _ = dbg("release #{self.label}") }
}
fn spin(n: Int) -> () uses { Tick } {
  if n == 0 { () } else {
    _ = (use Tick).tick(n)
    spin(n - 1)
  }
}
fn down(n: Int, s: String) -> Int uses { Tick, Stop, Io } {
  if n == 0 { spin(1500)
    1 } else {
    k = "#{n}"
    r = down(n - 1, k)
    spin(3)
    r + String.length(k) + String.length(s)
  }
}
fn main() -> () uses { Async } {
  with Ticks, Ignores, Res("main") { _ = dbg(down(500, "x")) }
}
"##;

    interrupted_deep: 101, "\"release r40\"\ndefect: deadlock\nnote: the body waits in `take` of `q`\n", r##"
import Std.Queue.{Queue, QueueClosed}
effect Tick { suspend fn tick(n: Int) -> Int }
effect Stop { suspend fn stop() -> Int }
effect Name { fn name() -> String }
handler Ticks: Tick { fn tick(n) { n + 1 } }
handler Ignores: Stop { fn stop() { with q = Queue[Int](capacity: 1) { q.take() escape { QueueClosed -> panic("closed") } } } }
handler Res(label: String): Name {
  init(label: String) { Self(label:) }
  fn name() { self.label }
  release { _ = dbg("release #{self.label}") }
}
fn nest(n: Int) -> Int uses { Tick, Stop, Io } {
  if n == 0 { (use Stop).stop() } else {
    with Res("r#{n}") { nest(n - 1) + String.length((use Name).name()) }
  }
}
fn main() { with Ticks, Ignores { _ = dbg(nest(40)) } }
"##;

    show_of_late_failure_fails: 101, "defect: show failed 5\n", r##"
error Bad(n: Int)
impl Bad: Show {
  fn show(self) { if self.n == 0 { "zero" } else { panic("show failed #{self.n}") } }
}
effect Late { suspend fn late() -> Int fails Bad }
handler Later: Late {
  fn late() {
    fail Bad(n: 5)
  }
}
fn main() {
  with later = Later {
    _ = later.late() escape {
      Bad(n:) -> {
        _ = dbg(Bad(n:))
        0
      }
    }
  }
}
"##;
}

/// A function with more saved references than the reference mask of a descriptor has bits.
fn many_saved_variables() -> String {
    let mut lets = String::new();
    let mut uses = String::new();
    for i in 0..70 {
        lets += &format!("  s{i} = \"s{i} #{{n}}\"\n  f{i} = Float.from_int(n) + {i}.5\n");
        uses += &format!("  t = \"#{{t}} #{{s{i}}} #{{f{i}}}\"\n");
    }
    format!(
        r##"
effect Tick {{ suspend fn tick() -> () }}
handler Ticks: Tick {{ fn tick() {{ () }} }}
fn spin(n: Int) -> () uses {{ Tick }} {{
  if n == 0 {{ () }} else {{
    (use Tick).tick()
    spin(n - 1)
  }}
}}
fn wide(n: Int) -> String uses {{ Tick }} {{
{lets}  spin(1500)
  t = ""
{uses}  t
}}
fn main() -> () uses {{ Async }} {{
  with Ticks {{ _ = dbg(wide(3)) }}
}}
"##
    )
}

#[test]
fn saves_many_variables() {
    check("saves_many_variables", &many_saved_variables(), 0, "\"\n");
}

// ---- Tests ----

/// The outcome of every `@test` function, with its message and location, is the same.
#[test]
fn test_outcomes() {
    if !have_js_host() {
        eprintln!("skipping test_outcomes: no JS host");
        return;
    }
    let main = r##"
import Std.Queue.{Queue, QueueClosed}
error Bad(why: String) derive Show
effect Name { fn name() -> String }
effect Wait { suspend fn wait() -> Int }
handler Ignores: Wait { fn wait() { with q = Queue[Int](capacity: 1) { q.take() escape { QueueClosed -> panic("closed") } } } }
handler Res: Name {
  init { Self }
  fn name() { "res" }
  release { _ = dbg("release") }
}
fn main() { () }

@test
fn passes() { assert 1 + 1 == 2 }

@test
fn fails_assert() {
  with Res() {
    n = String.length((use Name).name())
    assert n == 4
  }
}

@test
fn panics() { panic("tab\t\"quoted\" \\ あ\n") }

@test
fn stops() -> () fails Bad { fail Bad(why: "x\"y") }

@test
fn never_resumed() { with Ignores { assert (use Wait).wait() == 1 } }

@test
fn passes_after_the_others() -> () fails Bad { () }
"##;
    let fs = emela_driver::MemoryFiles::new([("app/Pome.toml", ""), ("app/src/main.emel", main)]);
    let input = Input::resolve(&fs, Path::new("app")).expect("resolve the project");
    let mut runs = Vec::new();
    for (target, optimize) in [
        (Target::Js, true),
        (Target::Asm, true),
        (Target::Asm, false),
    ] {
        let work = tempfile::tempdir().expect("create a directory");
        let options = TestOptions {
            out_dir: work.path().join("out"),
            js_host: emela_driver::js_host_program(),
            filter: None,
            output: Output::Capture,
            reporter: emela_driver::Reporter::Plain,
            color: false,
        };
        let mut frontend = LowerTests::default().with_target(target);
        let mut out = Vec::new();
        let (analysis, report) = match target {
            Target::Js => test(
                &fs,
                &input,
                &mut frontend,
                &mut CoreJs,
                &options,
                |_| {},
                &mut out,
            ),
            Target::Asm => test(
                &fs,
                &input,
                &mut frontend,
                &mut asm_backend(optimize),
                &options,
                |_| {},
                &mut out,
            ),
            Target::Native | Target::Wasm => unreachable!(),
        };
        assert!(
            !analysis.has_errors(),
            "{target}: {:?}",
            analysis.diagnostics
        );
        let results: Vec<(String, TestOutcome)> = report
            .expect("the tests ran")
            .results
            .into_iter()
            .map(|r| (r.name, r.outcome))
            .collect();
        runs.push((results, String::from_utf8(out).expect("UTF-8")));
    }
    let outcomes: Vec<_> = runs[0].0.iter().map(|(_, o)| o.clone()).collect();
    assert_eq!(outcomes.len(), 6);
    assert_eq!(outcomes[0], TestOutcome::Passed);
    assert!(matches!(outcomes[4], TestOutcome::Defect(_)));
    assert_eq!(outcomes[5], TestOutcome::Passed);
    assert_eq!(runs[1], runs[0], "asm (optimize=true) and js differ");
    assert_eq!(runs[2], runs[0], "asm (optimize=false) and js differ");
}

// ---- The conformance programs of the C backend ----

/// The programs of `emela-codegen-c/tests/programs` within what target `asm` supports.
const CORPUS: &[&str] = &[
    "array",
    "array_captured_reads",
    "array_compose",
    "array_effects",
    "array_generic_reads",
    "array_loops_fills",
    "array_loops_reads",
    "array_loops_writes",
    "array_repeat",
    "bytes_get",
    "array_map_range",
    "array_map_range_defect",
    "array_set_defect",
    "array_set_negative",
    "ascii_case",
    "borrow_read_only_builtins",
    "bound_items_not_by_name",
    "bytes",
    "bytes_hex_defect",
    "call_order",
    "capability_handlers",
    "capability_trait",
    "capability_values",
    "closures",
    "const_self_release",
    "consts",
    "core_bool",
    "core_numeric",
    "data",
    "deep",
    "defect_assert",
    "defect_release",
    "defect_shift",
    "derive_encode_decode",
    "each",
    "effect_alias",
    "effect_labels",
    "effects",
    "error_without_show",
    "errors",
    "exit_code",
    "exit_code_discarded",
    "exit_code_error",
    "exit_code_escape",
    "exit_code_negative",
    "exit_code_out_of_range",
    "exit_code_runtime_numbers",
    "field_presence",
    "float_show",
    "generic_handler",
    "generic_handler_member",
    "generic_handler_member_capability",
    "graphemes",
    "handler_init_args",
    "handler_member_argument_names",
    "handler_member_capability_arguments",
    "handler_member_failure",
    "handler_member_suspend",
    "handler_members",
    "handler_self",
    "http_values",
    "impl_handler_param_patterns",
    "inspect",
    "label_provider_in_same_with",
    "lambda_patterns",
    "layer_parameters",
    "list_costs",
    "local_fn",
    "loop_expr",
    "main_fails",
    "main_fails_fn",
    "map_update",
    "match_guard",
    "member_items_without_a_name",
    "method_calls",
    "multi_effect_handler",
    "multi_effect_handler_member",
    "numbers",
    "option_error_operators_main_fails",
    "owned_updates",
    "process_args",
    "process_stdout",
    "shift_constant",
    "string_concat",
    "string_literals",
    "strings",
    "suspend_dropped",
    "unsigned",
    "unsigned64_rem_zero",
    "unsigned_div_zero",
    "unsigned_shift_negative",
    "variant_qualified",
    "widen_effects_in_containers",
    "with_parenthesized_items",
];

fn corpus_program(name: &str) -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../emela-codegen-c/tests/programs");
    let src = std::fs::read_to_string(dir.join(format!("{name}.emel")))
        .expect("read a program")
        .replace("\r\n", "\n");
    // `asm` has no external functions: print with `dbg`.
    // Exercise the same waits and interruptions on the scheduler's virtual clock.
    let src = if name == "array_effects" {
        src.replace("Clock, SystemClock", "Clock, TestClock")
            .replace(
                "import Std.Task",
                "import Std.Task\nimport Std.Instant.{Instant}",
            )
            .replace(
                "with SystemClock {",
                "with State(Instant.from_unix_milliseconds(Int64.from_int(0))), TestClock {",
            )
    } else {
        src
    };
    // The const probe must stay pure. dbg now requires Io.
    let src = src.replace("  print(\"probe\")\n", "");
    src.replace("@external(js, \"console.log\")\n", "")
        .replace("@external(c, \"./print.c\", \"emela_test_print\")\n", "")
        .replace(
            "pure fn print(s: String) -> ()",
            "fn print(s: String) -> () { _ = dbg(s) }",
        )
}

#[test]
fn corpus() {
    if !have_js_host() {
        eprintln!("skipping the corpus: no JS host");
        return;
    }
    let names: Vec<String> = match std::env::var("EMELA_ASM_CORPUS") {
        Ok(names) => names.split(',').map(str::to_owned).collect(),
        Err(_) => CORPUS.iter().map(|&n| n.to_owned()).collect(),
    };
    let compare = |name: &str| {
        let src = corpus_program(name);
        let js = run_source(name, &src, Target::Js, true);
        for optimize in [true, false] {
            let asm = run_source(name, &src, Target::Asm, optimize);
            assert_eq!(asm, js, "{name}: asm (optimize={optimize}) and js differ");
        }
    };
    // Every program runs, so that one run lists all that fail.
    let mut bad: Vec<&str> = Vec::new();
    for some in names.chunks(8) {
        std::thread::scope(|scope| {
            let running: Vec<_> = some
                .iter()
                .map(|name| (name, scope.spawn(|| compare(name))))
                .collect();
            for (name, thread) in running {
                if thread.join().is_err() {
                    bad.push(name);
                }
            }
        });
    }
    assert!(bad.is_empty(), "failed: {bad:?}");
}

// ---- Linux executables ----

/// Builds every program for Linux on both ISAs, runs them in containers, and compares with `js`.
#[test]
#[ignore = "needs Docker with both linux/amd64 and linux/arm64"]
fn linux_targets() {
    let work = tempfile::tempdir().expect("create a directory");
    let mut programs: Vec<(String, String)> = CASES
        .iter()
        .map(|&(name, src, ..)| (name.to_owned(), src.to_owned()))
        .collect();
    programs.push(("saves_many_variables".to_owned(), many_saved_variables()));
    programs.extend(
        CORPUS
            .iter()
            .map(|&n| (format!("corpus-{n}"), corpus_program(n))),
    );
    let expected: Vec<Outcome> = programs
        .iter()
        .map(|(name, src)| run_source(name, src, Target::Js, true))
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
                std::fs::create_dir_all(&dir).expect("create a directory");
                let input = write_source(&dir, src);
                let mut frontend = Lower::default()
                    .with_target(Target::Asm)
                    .with_optimize(optimize);
                let mut backend = asm_backend(optimize).with_platform(platform);
                let (analysis, _) =
                    build(&OsFs, &input, &mut frontend, &mut backend, &dir.join("out"));
                assert!(!analysis.has_errors(), "{name}: {:?}", analysis.diagnostics);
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
            if got != expected[i] {
                eprintln!(
                    "{docker} {} (optimize={optimize}):\n{got:#?}\nexpected {:#?}",
                    programs[i].0, expected[i]
                );
                failed.push((docker, &programs[i].0, optimize));
            }
        }
    }
    assert!(failed.is_empty(), "failed: {failed:#?}");
}
