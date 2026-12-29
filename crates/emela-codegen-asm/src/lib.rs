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

use emela_core::{Builtin, FnId};
use rustc_hash::FxHashMap;

use crate::platform::Platform;

/// Pure-Emela self-hosted runtime source implementing IEEE-754 `Float.to_string` (Dragon4).
pub const RUNTIME_FLOAT_TO_STRING_SRC: &str = include_str!("../runtime/float_to_string.emel");

/// Internal name prefix tagging compiler-spliced runtime intrinsics so user `@external` code
/// can never invoke low-level memory/bitcast intrinsics (still enforced as E5001).
pub(crate) const ASM_RT_PREFIX: &str = "__emela_asm_rt::";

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

/// Compiles a pure-Emela internal runtime module (e.g. [`RUNTIME_FLOAT_TO_STRING_SRC`]) down to
/// Heap IR rooted at `entry_name`, tagging its `@external` declarations with the internal
/// `__emela_asm_rt::` prefix so they can be spliced into any target `asm` module on demand.
pub fn prepare_runtime_lir(
    core: &emela_core::Module,
    entry_name: &str,
) -> Result<emela_lir::Module, Vec<AsmError>> {
    let suffix = format!(".{entry_name}");
    let roots: Vec<FnId> = core
        .functions
        .iter()
        .filter(|(_, f)| {
            f.external.is_none()
                && (f.name == entry_name || f.name.ends_with(&suffix))
                && f.host_exports.is_empty()
        })
        .map(|(id, _)| id)
        .collect();
    if roots.is_empty() {
        return Err(vec![AsmError::new(
            AsmErrorKind::Internal,
            format!("internal runtime module missing exported `{entry_name}`"),
        )]);
    }
    let (mono, _) = emela_core::monomorphize_from(core, &roots);
    if let Err(errors) = emela_core::verify_monomorphic(&mono) {
        return Err(internal("runtime monomorphisation", errors));
    }
    let mut lir =
        emela_lir::from_core(mono).map_err(|errors| internal("runtime from_core", errors))?;
    let mut opts = emela_lir::opt::Options::default();
    opts.rules.scalar_inline = true;
    opts.rules.sra_records = true;
    emela_lir::to_heap_with_options(&mut lir, true, opts);
    emela_lir::opt::scalarize_record_calls(&mut lir);
    let _ = emela_lir::opt::drop_spec::run(&mut lir);
    let _ = emela_lir::opt::reuse::run(&mut lir);
    if cfg!(debug_assertions)
        && let Err(errors) = emela_lir::verify(&lir)
    {
        return Err(internal("runtime Heap IR verifier", errors));
    }
    // Spliced runtime functions share fixed pre-interned primitive TypeIds across modules;
    // verify no module-local TypeIds (enums/tuples/lists/arrays) escaped into the runtime LIR.
    for (_, f) in lir.functions.iter() {
        for (_, v) in f.vars.iter() {
            debug_assert!(
                matches!(
                    lir.core.ty(v.ty),
                    emela_core::Type::Int
                        | emela_core::Type::Int64
                        | emela_core::Type::UInt8
                        | emela_core::Type::UInt
                        | emela_core::Type::UInt64
                        | emela_core::Type::Float
                        | emela_core::Type::Bool
                        | emela_core::Type::String
                        | emela_core::Type::Unit
                        | emela_core::Type::Never
                ),
                "spliced runtime `{}` must only use pre-interned primitive TypeIds",
                f.name
            );
        }
    }
    for (_, f) in lir.functions.iter_mut() {
        if let Some(ext) = &f.external {
            if let Some(binding) = ext.binding("c")
                && let emela_core::HostRef::Global(sym) = &binding.host
            {
                f.name = format!("{ASM_RT_PREFIX}{sym}");
            }
        } else if f.name == entry_name || f.name.ends_with(&suffix) {
            f.name = format!("{ASM_RT_PREFIX}entry::{entry_name}");
        }
    }
    Ok(lir)
}

fn lir_uses_builtin(lir: &emela_lir::Module, target: Builtin) -> bool {
    lir.functions.iter().any(|(_, f)| {
        f.stmts.iter().any(|(_, s)| {
            matches!(
                s,
                emela_lir::Stmt::Let {
                    value: emela_lir::Value::Builtin { op, .. },
                    ..
                } if *op == target
            )
        })
    })
}

fn splice_runtime_for_builtin(
    lir: &mut emela_lir::Module,
    rt: &emela_lir::Module,
    builtin: Builtin,
    entry_name: &str,
) -> Result<(), Vec<AsmError>> {
    let entry_tag = format!("{ASM_RT_PREFIX}entry::{entry_name}");
    let mut fn_map: FxHashMap<emela_lir::FnId, emela_lir::FnId> = FxHashMap::default();
    let mut entry_id: Option<emela_lir::FnId> = None;
    for (old_id, f) in rt.functions.iter() {
        let mut cloned = f.clone();
        if cloned.name == entry_tag {
            cloned.exported = false;
        }
        let new_id = lir.functions.alloc(cloned);
        fn_map.insert(old_id, new_id);
        if f.name == entry_tag {
            entry_id = Some(new_id);
        }
    }
    let Some(target_fn) = entry_id else {
        return Err(vec![AsmError::new(
            AsmErrorKind::Internal,
            format!("spliced runtime missing `{entry_tag}`"),
        )]);
    };
    // Remap internal `Callee::Direct` / `FnRef` / `MakeClosure` references inside spliced fns.
    for &new_id in fn_map.values() {
        let f = &mut lir.functions[new_id];
        for (_, stmt) in f.stmts.iter_mut() {
            if let emela_lir::Stmt::Let { value, .. } = stmt {
                match value {
                    emela_lir::Value::Call {
                        callee: emela_lir::Callee::Direct(fid),
                        ..
                    }
                    | emela_lir::Value::FnRef(fid)
                    | emela_lir::Value::MakeClosure { function: fid, .. } => {
                        if let Some(&mapped) = fn_map.get(fid) {
                            *fid = mapped;
                        }
                    }
                    emela_lir::Value::Const(_)
                    | emela_lir::Value::Prim { .. }
                    | emela_lir::Value::Builtin { .. }
                    | emela_lir::Value::Runtime { .. }
                    | emela_lir::Value::Call { .. }
                    | emela_lir::Value::Make { .. }
                    | emela_lir::Value::Field { .. }
                    | emela_lir::Value::Tag(_)
                    | emela_lir::Value::Coerce(_)
                    | emela_lir::Value::Tuple(_)
                    | emela_lir::Value::TupleGet { .. }
                    | emela_lir::Value::List { .. }
                    | emela_lir::Value::ListIsEmpty(_)
                    | emela_lir::Value::ListHead(_)
                    | emela_lir::Value::ListTail(_)
                    | emela_lir::Value::EnvGet { .. }
                    | emela_lir::Value::EvLookup { .. }
                    | emela_lir::Value::EvExtend { .. }
                    | emela_lir::Value::Closure(_)
                    | emela_lir::Value::Handler { .. }
                    | emela_lir::Value::Fiber { .. }
                    | emela_lir::Value::IsError { .. }
                    | emela_lir::Value::AsError { .. } => {}
                }
            }
        }
    }
    // Rewrite every `Builtin::FloatToString` call in user/stdlib functions to `Callee::Direct(target_fn)`.
    for (_, f) in lir.functions.iter_mut() {
        for (_, stmt) in f.stmts.iter_mut() {
            if let emela_lir::Stmt::Let { value, .. } = stmt
                && let emela_lir::Value::Builtin { op, args } = value
                && *op == builtin
            {
                let call_args = std::mem::take(args);
                *value = emela_lir::Value::Call {
                    callee: emela_lir::Callee::Direct(target_fn),
                    args: call_args,
                    suspends: false,
                    on_fail: None,
                };
            }
        }
    }
    Ok(())
}

/// Compiles lowered Core IR directly to a standalone executable for `platform`.
pub fn compile_for_platform(
    core: &emela_core::Module,
    entry: &Entry,
    platform: Platform,
    optimize: bool,
    lir_options: emela_lir::opt::Options,
) -> Result<AsmOutput, Vec<AsmError>> {
    compile_for_platform_with_runtime(core, entry, platform, optimize, lir_options, None)
}

/// Compiles lowered Core IR directly to a standalone executable for `platform`, optionally
/// splicing the pure-Emela self-hosted runtime for `Float.to_string` when referenced.
pub fn compile_for_platform_with_runtime(
    core: &emela_core::Module,
    entry: &Entry,
    platform: Platform,
    optimize: bool,
    lir_options: emela_lir::opt::Options,
    rt_float_to_string: Option<&emela_lir::Module>,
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
    if let Some(rt_f) = rt_float_to_string
        && lir_uses_builtin(&lir, Builtin::FloatToString)
    {
        splice_runtime_for_builtin(&mut lir, rt_f, Builtin::FloatToString, "float_to_string")?;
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
