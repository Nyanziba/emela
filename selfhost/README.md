# The self-hosted compiler

An Emela compiler written in Emela. It compiles a subset of the language (`docs/subset.md`), in
which it is written itself, to an executable file:

| Target | File |
| --- | --- |
| `macos-arm64` (the default, on every system) | Mach-O with an ad-hoc signature |
| `linux-arm64` | static ELF64, for kernels with pages of 4, 16 or 64 KiB |

It writes the machine code, the file and the signature itself: no C compiler, assembler, linker,
LLVM or `codesign` takes part. The bytes depend only on the sources and the target, and not on the
system where the compiler runs.

    bin/bootstrap                 # the stages on macOS and Linux, and the check that they agree
    bin/conformance --linux build/stage2-linux-arm64 build/stage2
                                  # the output of the test programs against Stage-0
    bin/emelac build/stage2 build tests/programs/hello.emel hello
    bin/emelac --target linux-arm64 build/stage2 build tests/programs/hello.emel hello-linux
    bin/emelac build/stage2 test . selftest && ./selftest

The checks on Linux run in Docker (`bin/linux`). `bin/bootstrap --macos-only`, and
`bin/conformance` without `--linux`, leave them out.

Stage-0 is an `emela` with `--target asm` that has `Std.Process`. The scripts take the
`target/debug/emela` of this repository, or the path given as the last argument.

## Bootstrap

| File in `build/` | Made by | On |
| --- | --- | --- |
| `stage1` | Stage-0 (`emela build --target asm`, in Rust) | macOS |
| `stage2` | `stage1` | macOS |
| `stage3` | `stage2` | macOS |
| `stage2-linux-arm64` | `stage2` | macOS |
| `stage3-linux-arm64` | `stage2-linux-arm64` | Linux |
| `stage3-macos-from-linux` | `stage2-linux-arm64` | Linux |

`stage2`, `stage3` and `stage3-macos-from-linux` are the same bytes, and so are
`stage2-linux-arm64` and `stage3-linux-arm64`. The file of Stage-1 differs, since another compiler
generated its code.

## Continuous integration

`bin/ci` does the same without `--target asm` and without macOS (`.github/workflows/ci-emela.yml`).
Stage-0 compiles the compiler through C (`--target native`) on any system, and this seed writes
`stage2` and `stage2-linux-arm64`. The second one then has to reproduce both on Linux for arm64,
and passes the test programs there. The programs for macOS are made but do not run.

A seed through C and Stage-1 give the same `stage2`, byte by byte.

## Input and output

`--target asm` of Stage-0 has no file system. The compiler takes the names and the sources of the
modules as arguments, and writes the executable in hexadecimal to standard output. `bin/emelac`
reads the files and turns the text into bytes with `xxd`. The sources together have to fit in the
1 MiB that macOS allows for arguments, and on Linux every module in 128 KiB.

A write that fails ends the output without an error, as in the programs of Stage-0.

## Source

`Lexer`, `Parser` (to `Syntax`), `Scope` (names), `Check`, `Infer` and `Coverage` (to `Core`),
`Codegen` (to `Aarch`), `Runtime` (allocation, garbage collection and system calls, through
`AsmText`), `Assembler`, and `Macho` with `Digest` (the file and its signature) or `Elf`. What
differs between the systems is in `Runtime`, `Macho` and `Elf`; `Target` names them.
