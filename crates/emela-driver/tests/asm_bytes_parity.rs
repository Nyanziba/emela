//! Check Std.Bytes against JS with Perceus leak checks in both asm optimization modes.

use std::process::Command;

use emela_driver::{
    CoreAsm, CoreJs, Input, Lower, OsFs, Output, RunOptions, RunOutput, Target, run,
};

fn run_source(src: &str, target: Target, optimize: bool) -> RunOutput {
    let work = tempfile::tempdir().expect("create test directory");
    let path = work.path().join("main.emel");
    std::fs::write(&path, src).expect("write test source");
    let input = Input::resolve(&OsFs, &path).expect("resolve test source");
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
        Target::Native | Target::Wasm => unreachable!(),
    };
    assert!(
        !analysis.has_errors() && output.is_some(),
        "{target} (optimize={optimize}) failed: {:?}",
        analysis
            .diagnostics
            .iter()
            .map(|d| &d.message)
            .collect::<Vec<_>>()
    );
    output.unwrap()
}

fn assert_parity(src: &str) {
    compare(|target, optimize| run_source(src, target, optimize));
}

fn compare(execute: impl Fn(Target, bool) -> RunOutput) {
    let host = emela_driver::js_host_program();
    if !Command::new(&host)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        assert!(
            std::env::var_os("EMELA_ASM_REQUIRE_NODE").is_none(),
            "required JS oracle {} unavailable",
            host.display()
        );
        eprintln!("skipping asm_bytes_parity: {} unavailable", host.display());
        return;
    }
    let js = execute(Target::Js, true);
    assert_eq!(
        js.code,
        0,
        "JS oracle failed: {}",
        String::from_utf8_lossy(&js.stderr)
    );
    for optimize in [true, false] {
        let asm = execute(Target::Asm, optimize);
        assert_eq!(
            (asm.code, &asm.stdout, &asm.stderr),
            (js.code, &js.stdout, &js.stderr),
            "asm (optimize={optimize}), stderr: {}",
            String::from_utf8_lossy(&asm.stderr)
        );
    }
}

#[test]
fn lists_and_lookup() {
    assert_parity(
        r#"
import Std.Bytes.{Bytes}

fn main() {
  end = dbg(256)
  empty = Bytes.from_list([])
  _ = dbg(empty.is_some())
  _ = dbg(Bytes.is_empty(empty.or(Bytes.empty())))
  _ = dbg(Bytes.to_list(Bytes.empty()).length())
  _ = dbg(Bytes.get(Bytes.empty(), 0).is_none())
  xs = List.range(0, end)
  b = Bytes.from_list(xs).or(Bytes.empty())
  _ = dbg(Bytes.size(b))
  _ = dbg(Bytes.is_empty(b))
  _ = dbg(Bytes.to_list(b) == xs)
  _ = dbg(Bytes.get(b, 0).or(-1))
  _ = dbg(Bytes.get(b, 128).or(-1))
  _ = dbg(Bytes.get(b, end - 1).or(-1))
  _ = dbg(Bytes.get(b, -1).is_none())
  _ = dbg(Bytes.get(b, end).is_none())
  _ = dbg(Bytes.get(b, 2147483647).is_none())
  _ = dbg(Bytes.from_list([0, -1, 42]).is_none())
  _ = dbg(Bytes.from_list([0, 255, end]).is_none())
}
"#,
    );
}

#[test]
fn slices_and_concat() {
    assert_parity(
        r#"
import Std.Bytes.{Bytes}

fn main() {
  last = dbg(255)
  b = Bytes.from_list([65, 0, last, 66]).or(Bytes.empty())
  n = Bytes.size(b)
  full = Bytes.slice(b, 0, n)
  _ = dbg(Bytes.to_hex(Bytes.slice(b, -5, 2)))
  _ = dbg(Bytes.to_hex(Bytes.slice(b, 1, 999)))
  _ = dbg(Bytes.is_empty(Bytes.slice(b, 3, 1)))
  _ = dbg(Bytes.is_empty(Bytes.slice(b, 10, 99)))
  _ = dbg(Bytes.is_empty(Bytes.slice(b, -5, -1)))
  _ = dbg(Bytes.is_empty(Bytes.concat([])))
  _ = dbg(Bytes.to_hex(Bytes.concat([b])))
  _ = dbg(Bytes.to_hex(Bytes.append(b, full)))
  joined = Bytes.concat([Bytes.empty(), b, Bytes.empty(), full, b])
  _ = dbg(Bytes.to_hex(joined))
  _ = dbg(Bytes.to_hex(Bytes.slice(joined, -1, 999)))
  _ = dbg(Bytes.to_hex(full))
}
"#,
    );
}

#[test]
fn utf8_validation_and_shared_storage() {
    assert_parity(
        r#"
import Std.Bytes.{Bytes}

fn invalid(xs: List[Int]) -> Bool {
  Bytes.decode_utf8(Bytes.from_list(xs).or(Bytes.empty())).is_none()
}

fn main() {
  _ = dbg(Bytes.decode_utf8(Bytes.encode_utf8("ASCII")).or("bad"))
  text = String.append(dbg("日本語"), "😀")
  b = Bytes.encode_utf8(text)
  _ = dbg(Bytes.size(b))
  _ = dbg(Bytes.to_hex(b))
  s = Bytes.decode_utf8(b).or("bad")
  _ = dbg(s == text)
  _ = dbg(Bytes.decode_utf8(Bytes.slice(b, 0, 9)).or("bad"))
  _ = dbg(s)
  _ = dbg(invalid([0x80]))
  _ = dbg(invalid([0xc0, 0xaf]))
  _ = dbg(invalid([0xe2, 0x82]))
  _ = dbg(invalid([0xed, 0xa0, 0x80]))
  _ = dbg(invalid([0xf4, 0x90, 0x80, 0x80]))
}
"#,
    );
}

#[test]
fn hex() {
    assert_parity(
        r#"
import Std.Bytes.{Bytes}

fn main() {
  b = Bytes.from_hex(dbg("00fF10Ab")).or(Bytes.empty())
  _ = dbg(Bytes.to_hex(b))
  _ = dbg(Bytes.from_hex("abc").is_none())
  _ = dbg(Bytes.from_hex("g0").is_none())
  _ = dbg(Bytes.from_hex("").is_some())
}
"#,
    );
}

#[test]
fn base64() {
    assert_parity(
        r#"
import Std.Bytes.{Bytes}

fn check(s: String) {
  b = Bytes.encode_utf8(s)
  encoded = Bytes.to_base64(b)
  _ = dbg(encoded)
  _ = dbg(Bytes.from_base64(encoded) == Some(b))
}

fn main() {
  b = Bytes.from_list([0, dbg(255), 16, 171]).or(Bytes.empty())
  check("f")
  check("fo")
  check("foo")
  _ = dbg(Bytes.to_base64(b))
  _ = dbg(Bytes.from_base64("Zh==").is_none())
  _ = dbg(Bytes.from_base64("Zg").is_none())
  _ = dbg(Bytes.from_base64("Zm*v").is_none())
}
"#,
    );
}

#[test]
fn unsigned_lexicographic_order() {
    assert_parity(
        r#"
import Std.Bytes.{Bytes}

fn main() {
  x = dbg(128)
  a = Bytes.from_list([0, x]).or(Bytes.empty())
  b = Bytes.from_list([0, x - 1]).or(Bytes.empty())
  same = Bytes.concat([a])
  prefix = Bytes.slice(a, 0, 1)
  _ = dbg(a == same)
  _ = dbg(a != b)
  _ = dbg(b < a)
  _ = dbg(a <= same)
  _ = dbg(a > prefix)
  _ = dbg(b >= a)
  _ = dbg(prefix < b)
}
"#,
    );
}

/// Cells are internal to Core. Exercise their ownership rules directly, independently of State.
#[test]
fn cells_retain_reads_and_replace_contents() {
    use emela_core::{Builtin, Expr, Lit, Module, Type, TypeId};
    use emela_driver::{Analysis, Backend, write_output};

    let mut module = Module::new();
    let mut bindings = Vec::new();
    let string = |suffix: &str| Expr::Builtin {
        op: Builtin::StringAppend,
        ty_args: vec![],
        args: vec![
            Expr::Lit(Lit::String("value:".into())),
            Expr::Lit(Lit::String(suffix.into())),
        ],
    };
    for (ty, initial, replacement) in [
        (
            TypeId::INT,
            Expr::Lit(Lit::Int(-1)),
            Expr::Lit(Lit::Int(42)),
        ),
        (TypeId::STRING, string("old"), string("new")),
    ] {
        let cell = module.local("cell", Type::Cell(ty));
        let old = module.local("old", ty);
        let call = |op, args| Expr::Builtin {
            op,
            ty_args: vec![ty],
            args,
        };
        let get = || call(Builtin::CellGet, vec![Expr::Var(cell)]);
        let set = |value| call(Builtin::CellSet, vec![Expr::Var(cell), value]);
        bindings.push((cell, call(Builtin::CellNew, vec![initial])));
        bindings.push((old, get()));
        bindings.push((module.local("same", TypeId::UNIT), set(get())));
        bindings.push((module.local("replace", TypeId::UNIT), set(replacement)));
        for value in [Expr::Var(old), get()] {
            bindings.push((module.local("shown", ty), call(Builtin::Dbg, vec![value])));
        }
    }
    let mut body = Expr::Lit(Lit::Unit);
    for (var, value) in bindings.into_iter().rev() {
        body = Expr::Let {
            var,
            value: Box::new(value),
            body: Box::new(body),
        };
    }
    let main = module.declare("main", true);
    module.define(main, vec![], TypeId::UNIT, body);

    compare(|target, optimize| {
        let work = tempfile::tempdir().unwrap();
        let mut asm = CoreAsm::default()
            .with_optimize(optimize)
            .with_leak_check(true);
        let backend: &mut dyn Backend<Module> = match target {
            Target::Js => &mut CoreJs,
            Target::Asm => &mut asm,
            Target::Native | Target::Wasm => unreachable!(),
        };
        let output = backend.emit(&module, &Analysis::default()).unwrap();
        let path = write_output(work.path(), &output).unwrap();
        let entry = backend.finish(work.path(), path).unwrap();
        let output = if target == Target::Js {
            Command::new(emela_driver::js_host_program())
                .arg(entry)
                .output()
        } else {
            Command::new(entry).output()
        }
        .unwrap();
        RunOutput {
            code: output.status.code().expect("program exited normally"),
            stdout: output.stdout,
            stderr: output.stderr,
            profile: None,
        }
    });
}
