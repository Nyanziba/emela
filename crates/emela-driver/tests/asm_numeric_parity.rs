//! Numeric builtins against the JS oracle, including leak checks in both optimization modes.
//! Run with --ignored to exercise both Linux architectures in Docker.

use std::path::{Path, PathBuf};
use std::process::Command;

use emela_codegen_asm::platform::Platform;
use emela_driver::{
    CoreAsm, CoreJs, Input, Lower, OsFs, Output, RunOptions, RunOutput, Target, build, run,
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
    input.experimental.push("unsigned-int".to_owned());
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
        Some(_) | None => panic!("{name}: {target} (optimize={optimize}) failed: {messages:#?}"),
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

fn corpus_program(name: &str) -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../emela-codegen-c/tests/programs");
    let src = std::fs::read_to_string(dir.join(format!("{name}.emel")))
        .expect("read a program")
        .replace("\r\n", "\n");
    // `asm` has no external functions: print with `dbg`.
    src.replace("@external(js, \"console.log\")\n", "")
        .replace("@external(c, \"./print.c\", \"emela_test_print\")\n", "")
        .replace(
            "pure fn print(s: String) -> ()",
            "fn print(s: String) -> () { _ = dbg(s) }",
        )
}

const CHECKED: &str = r#"
fn signed(a: Int, b: Int) {
  _ = dbg((Int.checked_add(a, b), Int.checked_sub(a, b), UInt8.from_int(a)))
}
fn wide(a: Int64, b: Int64) {
  _ = dbg((Int64.checked_add(a, b), Int64.checked_sub(a, b), UInt.from_int64(a), UInt64.from_int64(a)))
}
fn unsigned(a: UInt64, b: UInt64) {
  _ = dbg((UInt64.checked_add(a, b), UInt64.checked_sub(a, b), UInt64.to_int64(a), UInt64.to_uint(a)))
  x = UInt.from_int64(UInt64.to_int64_bits(a)).or(0)
  y = UInt.from_int64(UInt64.to_int64_bits(b)).or(0)
  _ = dbg((UInt.checked_add(x, y), UInt.checked_sub(x, y)))
  u = UInt8.from_int_bits(UInt.to_int_bits(x))
  v = UInt8.from_int_bits(UInt.to_int_bits(y))
  _ = dbg((UInt8.checked_add(u, v), UInt8.checked_sub(u, v)))
}
fn main() {
  lo = -2147483647 - 1
  signed(lo, 1)
  signed(lo, -1)
  signed(2147483647, 1)
  signed(2147483647, -1)
  signed(0, lo)
  signed(-1, -1)
  signed(255, 1)
  signed(256, 1)
  min: Int64 = 0 - 9223372036854775807 - 1
  wide(min, -1)
  wide(min, 1)
  wide(9223372036854775807, 1)
  wide(9223372036854775807, -1)
  wide(-1, min)
  wide(0, min)
  wide(4294967295, 1)
  wide(4294967296, 1)
  unsigned(0, 1)
  unsigned(254, 1)
  unsigned(255, 1)
  unsigned(4294967295, 1)
  unsigned(4294967296, 1)
  unsigned(9223372036854775807, 1)
  unsigned(9223372036854775808, 1)
  unsigned(18446744073709551615, 1)
  unsigned(0, 18446744073709551615)
}
"#;

fn integers() -> String {
    r##"
fn check(s: String) {
  a = Int.parse(s).to_string() escape { ParseError(_) -> "err" }
  b = UInt8.parse(s).to_string() escape { ParseError(_) -> "err" }
  c = UInt.parse(s).to_string() escape { ParseError(_) -> "err" }
  d = UInt64.parse(s).to_string() escape { ParseError(_) -> "err" }
  _ = dbg((a,b,c,d))
}
fn main() {
  List.each(["0", "-0", "+0", "-1", "+007", "255", "256", "2147483647", "-2147483648",
    "-2147483649", "2147483648", "4294967295", "+4294967296", "18446744073709551615",
    "18446744073709551616", "18446744073709551620", "", "+", "-", "--7", "-+2",
    " 1", "1 ", "1_0", "0xF", "3.0", "1e2", "1\u{0}3", "９", "LONG", "ZEROS42"], check)
}
"##
    .replace("LONG", &"9".repeat(4096))
    .replace("ZEROS", &"0".repeat(4096))
}

fn floats() -> String {
    // The shortest round-tripping output distinguishes adjacent binary64 values.
    // Reciprocals distinguish the two zeros, which have identical Show output.
    // Five units in the last place divided by ten gives exactly 2^-1075.
    // Append a distant nonzero digit before applying the exponent to cross
    // the midpoint between zero and the smallest subnormal.
    let half = format!("{:.1074}", f64::from_bits(5));
    let sweep = (-324..=308)
        .step_by(17)
        .map(|e| format!(r#""-6.283185307179586476925286766559e{e}""#))
        .collect::<Vec<_>>()
        .join(", ");
    r##"
fn describe(s: String) -> String fails ParseError {
  x = Float.parse(s)
  "#{x} #{1.0 / x}"
}
fn check(s: String) {
  value = describe(s) escape { ParseError(_) -> "err" }
  _ = dbg(value)
}
fn main() {
  List.each(["NaN", "+NaN", "-NaN", "nan", "Infinity", "+Infinity", "-Infinity", "Inf", "infinity",
    "", "+", "-", ".", "1.", ".5", "1.e2", "1.2.3", "1e", "1e+", "1e-", "1e1x", "1e1.0",
    " 1", "1 ", "1\u{0}0", "1\n", "0x10", "3_4", "1..3", "。", "0", "-0", "+0.0", "-0.0",
    "01.20e-1", "+123.45E+06", "-1.25", "1.5", "0.1", "100", "10e-1", "1e23",
    "HALFe-1", "-HALFe-1", "HALFZEROS1e-1", "HALFZEROS1e-1x", SWEEP,
    "5e-324", "-5e-324", "2.4703282292062327e-324", "2.4703282292062328e-324",
    "2.225073858507201e-308", "2.2250738585072014e-308", "1.7976931348623157e308",
    "1.7976931348623158e308", "1.7976931348623159e308", "-1e309", "1e-325", "-1e-400",
    "9007199254740993", "9007199254740995", "1.00000000000000011102230246251565404236316680908203125",
    "1.00000000000000033306690738754696212708950042724609375",
    "1.00000000000000011102230246251565404236316680908203125ZEROS1",
    "1ZEROSe-4096", "0.ZEROS1e4097", "-0eLONG", "1eLONG", "1e-LONG", "1eLONGx", "LONG"], check)
}
"##
    .replace("HALF", &half)
    .replace("SWEEP", &sweep)
    .replace("LONG", &"9".repeat(4096))
    .replace("ZEROS", &"0".repeat(4096))
}

macro_rules! corpus {
    ($($name:ident),+ $(,)?) => {
        const CORPUS: &[&str] = &[$(stringify!($name)),+];
        $(#[test]
        fn $name() {
            let name = stringify!($name);
            check(name, &corpus_program(name));
        })+
    };
}

corpus! {
    numbers, unsigned, float_show, shift_constant, unsigned_div_zero,
    unsigned64_rem_zero, unsigned_shift_negative, defect_shift,
}

fn oracle(name: &str, src: &str) -> Outcome {
    let js = run_source(name, src, Target::Js, true);
    let defect = matches!(
        name,
        "shift_constant"
            | "unsigned_div_zero"
            | "unsigned64_rem_zero"
            | "unsigned_shift_negative"
            | "defect_shift"
    );
    assert_eq!(js.code, if defect { 101 } else { 0 }, "{name}: {js:?}");
    assert!(!js.stderr.is_empty(), "{name} produced no observations");
    js
}

fn check(name: &str, src: &str) {
    if !have_js_host() {
        return;
    }
    let js = oracle(name, src);
    for optimize in [true, false] {
        let asm = run_source(name, src, Target::Asm, optimize);
        assert_eq!(asm, js, "{name}: optimize={optimize}");
    }
}

#[test]
fn checked() {
    check("checked", CHECKED);
}

#[test]
fn integer_parse() {
    check("integers", &integers());
}

#[test]
fn float_parse() {
    check("floats", &floats());
}

// ---- Linux executables ----

/// Builds every program for Linux on both ISAs, runs them in containers, and compares with `js`.
#[test]
#[ignore = "needs Docker with both linux/amd64 and linux/arm64"]
fn linux_targets() {
    let work = tempfile::tempdir().expect("create a directory");
    let mut programs = vec![
        ("checked", CHECKED.to_owned()),
        ("integers", integers()),
        ("floats", floats()),
    ];
    programs.extend(CORPUS.iter().map(|&n| (n, corpus_program(n))));
    let expected: Vec<Outcome> = programs
        .iter()
        .map(|(name, src)| oracle(name, src))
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
                if analysis.has_errors() {
                    eprintln!(
                        "{docker} {name} (optimize={optimize}): {:?}",
                        analysis.diagnostics
                    );
                    failed.push((docker, *name, optimize));
                    continue;
                }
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
                failed.push((docker, programs[i].0, optimize));
            }
        }
    }
    assert!(failed.is_empty(), "failed: {failed:#?}");
}
