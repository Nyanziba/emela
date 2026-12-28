//! Emits standalone native machine code directly from the Heap IR (`--target asm`, Tier 2).
//!
//! Zero C emission, zero C compiler (`cc`), zero external assembler, and zero external linker or
//! code signer are invoked. The crate is structured orthogonally into three layers:
//!
//! 1. **Heap IR lowering** ([`emit`]): lowers `emela_lir::Module` (after monomorphisation,
//!    closure conversion, explicit defects, state machines, and Perceus RC) while enforcing
//!    Emela's normative semantics (`[target.number]`, `[target.tail-call]`, `[dyn]`).
//! 2. **ISA encoders** ([`isa`]): bit-exact machine-code encoders for AArch64 (ARMv8.0-A) and
//!    x86_64 (x86-64-v1 SSE2).
//! 3. **Executable containers** ([`container`]): Mach-O 64-bit with embedded SHA-256
//!    `LC_CODE_SIGNATURE` (macOS arm64), static ELF64 (Linux x86_64 and 64 KiB-aligned Linux
//!    aarch64), and PE32+ (Windows x86_64).

#![deny(clippy::wildcard_enum_match_arm)]

pub mod container;
mod emit;
pub mod isa;
pub mod platform;

use emela_core::FnId;

use crate::platform::Platform;

/// What the emitted executable runs.
#[derive(Debug, Clone)]
pub enum Entry {
    /// The entry module's `main` (an exported fn named `main`). Without one, the executable
    /// exits 0 immediately (`[target.asm.output]`).
    Main,
    /// Test functions (`emela test --target asm`), called one by one in order.
    Tests(Vec<TestEntry>),
}

/// A test function of [`Entry::Tests`].
#[derive(Debug, Clone)]
pub struct TestEntry {
    pub name: String,
    pub function: FnId,
}

/// The standalone executable produced by [`compile`].
#[derive(Debug, Clone)]
pub struct AsmOutput {
    /// Raw executable bytes (`main` on Unix, `main.exe` on Windows).
    pub executable: Vec<u8>,
    /// Observable filename inside the output directory (`main` or `main.exe`).
    pub executable_name: &'static str,
    /// Platform the executable was built for.
    pub platform: Platform,
}

/// Why a program cannot be compiled directly to machine code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmError {
    pub kind: AsmErrorKind,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsmErrorKind {
    /// Reachable user `@external` function (E5001, `[target.asm.external]`).
    ExternalUnsupported,
    /// Construct not implemented on target `asm` yet (`[target.asm.unsupported]`).
    Unsupported,
    /// Internal compiler or IR invariant failure.
    Internal,
}

impl AsmError {
    pub(crate) fn new(kind: AsmErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for AsmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Compiles lowered Core IR directly to a standalone executable for the host platform.
pub fn compile(core: &emela_core::Module, entry: &Entry) -> Result<AsmOutput, Vec<AsmError>> {
    let platform = Platform::host().ok_or_else(|| {
        vec![AsmError::new(
            AsmErrorKind::Unsupported,
            "target `asm` is not supported on this host OS/architecture yet",
        )]
    })?;
    compile_for_platform(
        core,
        entry,
        platform,
        true,
        emela_lir::opt::Options::default(),
    )
}

/// Compiles lowered Core IR directly to a standalone executable for `platform`.
pub fn compile_for_platform(
    core: &emela_core::Module,
    entry: &Entry,
    platform: Platform,
    optimize: bool,
    lir_options: emela_lir::opt::Options,
) -> Result<AsmOutput, Vec<AsmError>> {
    let roots: Vec<FnId> = match entry {
        Entry::Main => core
            .functions
            .iter()
            .filter(|(_, f)| f.exported && f.name == "main" && f.host_exports.is_empty())
            .map(|(id, _)| id)
            .collect(),
        Entry::Tests(tests) => tests.iter().map(|t| t.function).collect(),
    };

    let (mono, copies) = emela_core::monomorphize_from(core, &roots);
    let mut copied = Vec::with_capacity(roots.len());
    for (&root, copy) in roots.iter().zip(copies) {
        match copy {
            Some(copy) => copied.push(emela_lir::FnId::from_raw(la_arena::RawIdx::from(
                u32::from(copy.into_raw()),
            ))),
            None => {
                return Err(vec![AsmError::new(
                    AsmErrorKind::Internal,
                    format!(
                        "internal error in monomorphisation: entry `{}` is generic and takes arguments",
                        core.functions[root].name
                    ),
                )]);
            }
        }
    }

    let run = match entry {
        Entry::Main => emit::Run::Main(copied.first().copied()),
        Entry::Tests(tests) => emit::Run::Tests(
            tests
                .iter()
                .zip(copied)
                .map(|(t, copy)| (t.name.clone(), copy))
                .collect(),
        ),
    };

    if let Err(errors) = emela_core::verify_monomorphic(&mono) {
        return Err(internal("monomorphisation", errors));
    }
    let mut lir = emela_lir::from_core(mono).map_err(|errors| internal("from_core", errors))?;
    let mut effective_options = lir_options;
    if optimize {
        effective_options.rules.scalar_inline = true;
        effective_options.rules.sra_records = true;
    }
    emela_lir::to_heap_with_options(&mut lir, optimize, effective_options);
    if optimize && effective_options.rules.sra {
        emela_lir::opt::scalarize_record_calls(&mut lir);
    }
    // Always run Perceus drop specialisation (and constructor reuse when optimizing) AFTER
    // `scalarize_record_calls` compacts statements so `drop_kinds` and `reuse` IDs are final!
    let _ = emela_lir::opt::drop_spec::run(&mut lir);
    if optimize {
        let _ = emela_lir::opt::reuse::run(&mut lir);
    }
    if cfg!(debug_assertions)
        && let Err(errors) = emela_lir::verify(&lir)
    {
        return Err(internal("the Heap IR verifier", errors));
    }

    match platform {
        Platform::MacOsArm64 | Platform::LinuxAarch64 => emit::emit_aarch64(&lir, &run, platform),
        Platform::LinuxX86_64 | Platform::WindowsX86_64 => {
            emit::x86_64::emit_x86_64(&lir, &run, platform)
        }
    }
}

fn internal<E: std::fmt::Display>(stage: &str, errors: Vec<E>) -> Vec<AsmError> {
    let lines: Vec<String> = errors.iter().map(ToString::to_string).collect();
    vec![AsmError::new(
        AsmErrorKind::Internal,
        format!("internal error in {stage}:\n{}", lines.join("\n")),
    )]
}
