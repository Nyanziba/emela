//! What a module sees of `Float32` (Experimental `single-precision`) with and without the feature, and the
//! type of a floating-point literal (`[intro.experimental]`, `[lex.literal]`, `[api.float32]`).

use emela_driver::{Typecheck, render};

use super::check_files;

/// The diagnostics of `src` as `app/src/main.emel` of a project whose `Pome.toml` is `manifest`.
fn rendered(manifest: &str, src: &str) -> String {
    let mut frontend = Typecheck::default();
    let analysis = check_files(
        &[("app/Pome.toml", manifest), ("app/src/main.emel", src)],
        "app",
        &mut frontend,
    );
    render(&analysis.diagnostics, &analysis.sources, false)
}

const ENABLED: &str = "[experimental]\nsingle-precision = true\n";

/// Without the feature, neither the type nor the module is found (E2101).
#[test]
fn without_the_feature() {
    insta::assert_snapshot!(rendered(
        "",
        r#"fn half(x: Float32) -> Float32 { x / 2.0 }

fn main() {
  dbg(Float32.from_int(1))
  ()
}
"#
    ));
}

/// Without the feature, a Pome can have its own `Float32`.
#[test]
fn a_type_of_the_program_named_float32() {
    assert_eq!(
        rendered(
            "",
            r#"type Float32(bits: Int)

fn main() {
  dbg(Float32(1).bits)
  ()
}
"#
        ),
        ""
    );
}

/// A literal takes the floating-point type its context requires, before or after the literal. One
/// that nothing has decided is a Float, at the latest where a method is called on it: the type
/// found for `x` there does not change later.
#[test]
fn literals_take_the_type_of_the_context() {
    assert_eq!(
        rendered(
            ENABLED,
            r#"fn half(x: Float32) -> Float32 { x / 2.0 }

fn to_float(x: Float) -> Float { x }

fn main() {
  a = 1.5
  dbg(half(a))
  b = 1.5
  dbg(b.floor())
  dbg(to_float(b))
  c = 1.5
  dbg(to_float(c))
  d: List[Float32] = [1.0, 2.0]
  dbg(List.map([1.5, 2.5], |x| x.round()))
  dbg(List.fold(d, 0.0, |sum, x| sum + x))
  ()
}
"#
        ),
        ""
    );
}

/// There is no implicit conversion between the numeric types (E3001), a literal without a `.` is an
/// integer, and a floating-point literal is not one. A Float32 has no Ord (E3302), like a Float.
#[test]
fn no_implicit_conversion() {
    insta::assert_snapshot!(rendered(
        ENABLED,
        r#"fn f(x: Float32, y: Float, n: Int) -> Float32 {
  a = x + y
  b = x * n
  c = x + 1
  d: Int = 1.5
  e = 1.5
  g = e.floor()
  h: Float32 = e
  i = List.sort([x, h])
  x
}

fn main() {
  ()
}
"#
    ));
}

/// Literal patterns are compared as Float32 values: two texts of the same value make the second
/// arm unreachable.
#[test]
fn literal_patterns() {
    insta::assert_snapshot!(rendered(
        ENABLED,
        r#"fn f(x: Float32) -> Int {
  x match {
    0.1 -> 1
    0.10000000149011612 -> 2
    _ -> 3
  }
}

fn g(x: Float) -> Int {
  x match {
    0.1 -> 1
    0.10000000149011612 -> 2
    _ -> 3
  }
}

fn main() {
  dbg(f(0.1) + g(0.1))
  ()
}
"#
    ));
}
