//! What a module sees of `Std.Numeric` (Experimental `numeric-traits`) with and without the
//! feature, and the diagnostics of its traits (`[intro.experimental]`, `[api.std.numeric]`).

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

const ENABLED: &str = "[experimental]\nnumeric-traits = true\n";

/// Without the feature, the module is not found (E2004).
#[test]
fn without_the_feature() {
    insta::assert_snapshot!(rendered(
        "",
        r#"import Std.Numeric.{Num}

fn main() {
  ()
}
"#
    ));
}

/// `numeric-traits` is enough to use `Real` on a Float: `float-math` hides the names of `Float`,
/// not the functions of `Real`. The impls of the bundled types
/// satisfy the bounds.
#[test]
fn without_float_math() {
    assert_eq!(
        rendered(
            ENABLED,
            r#"import Std.Numeric.{Num, Real}

fn length[A: Real](x: A, y: A) -> A {
  Real.sqrt(x.mul(x).add(y.mul(y)))
}

fn main() {
  x = 3.5
  dbg(length(x, Real.pi()))
  dbg(x.floor())
  dbg(sum([1, 2]))
  ()
}

fn sum[A: Num](xs: List[A]) -> A {
  List.fold(xs, Num.zero(), |total, x| Num.add(total, x))
}
"#
        ),
        ""
    );
}

/// With `float-math` too, `x.sin()` on a Float is `Float.sin` and not ambiguous (E3110), because
/// `Real.sin` does not take `self` (`[type.rules]`).
#[test]
fn method_calls_on_a_float_are_not_ambiguous() {
    assert_eq!(
        rendered(
            "[experimental]\nnumeric-traits = true\nfloat-math = true\n",
            r#"import Std.Numeric.{Num, Real}

fn main() {
  x = 0.5
  dbg((x.sqrt(), x.sin(), x.cos(), x.tan(), x.asin(), x.acos(), x.atan(), x.atan2(1.0)))
  ()
}
"#
        ),
        ""
    );
}

/// An integer type does not satisfy Real (E3302), and an impl has to give every function (E3301).
#[test]
fn bounds_and_impls() {
    insta::assert_snapshot!(rendered(
        ENABLED,
        r#"import Std.Numeric.{Num, Real}

type Fixed(raw: Int)

impl Fixed: Num {
  fn zero() { Fixed(0) }
  fn one() { Fixed(65536) }
  fn add(self, other) { Fixed(self.raw + other.raw) }
}

fn half[A: Real](x: A) -> A {
  x.div(Real.from_int(2))
}

fn main() {
  dbg(half(3))
  ()
}
"#
    ));
}
