# The subset of Emela

What the self-hosted compiler accepts. Every accepted program is an Emela program with the same
meaning as under Stage-0, except for the differences at the end. The compiler rejects the rest with
an error (`Module:line:column: message`) and exit code 1. The subset is the same for every target.

## Declarations

- `import A.B` and `import A.B.{item, ..}`.
- `fn`, with type parameters and the bounds `Eq`, `Ord` and `Show`, and `fails E1 | E2`.
  At most 8 parameters.
- `type` (records) and `error` with named fields, and `enum`, where the fields may have no name.
  `derive`, `pub` and `opaque`.
- `const`. The type may be left out only for an Int or String literal.
- `@test`. `@intrinsic` is only for `lib/`.

## Expressions

- Int (32 bits, decimal and hexadecimal), Bool, `()`, tuples, lists and `[a, ..rest]`.
- Strings with escapes and `#{ }` interpolation, and `"""` strings without escapes or interpolation.
- Calls with positional and named arguments (`name:` too), `value.function(..)` and `|>`.
- `Record(field: v, ..base)` and `record.field`.
- `+ - * / %`, comparisons, `&& || !`.
- Blocks, bindings with patterns, local functions, `|x| body`, `if`, `match` with `where`,
  `loop name(p: v) { .. }`, `fail`, `escape` and `assert`.
- `with` of `SystemArgs`, `SystemStdout` and `SystemStderr`, and `args <- Args`,
  `out <- Stdout`, `err <- Stderr`.

## Patterns

`_`, names, Int, String and const patterns, constructors with positional or named fields and `..`,
tuples, and lists with a rest. A `match` has to cover every value.

## Library

`Bool`, `Eq`, `Int`, `List`, `Option`, `Ord`, `Prelude`, `String`, `Std.Array`, `Std.Bytes`,
`Std.Map` and `Std.Process`, each with a part of the functions of Emela. They are in `lib/`.

## Left out

Float and the other number types, `trait` and `impl`, `effect`, `handler`, `layer` and `uses`,
the layer `Process`, `suspend` and fibers, `@external`, `dbg` and `inspect`, Show for anything
but Int, String and Bool, and functions with `fails` as values or as local functions.

## Differences

- `main` has no `fails` clause. Under Stage-0 it may have one.
- A failed `assert` writes `defect: assertion failed`, without the expression and its values.
- The recursion depth is limited by a stack of 1 GiB, and not by the 8 MiB of the system. The
  process needs that much address space.
