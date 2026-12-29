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
mod float_fmt;
pub mod isa;
pub mod platform;
mod unicode;
mod unicode_tables;

use emela_core::FnId;

pub use emela_lir::runtime::{
    AllocatorPolicy, CapabilityLayer, CoreRuntimeLayer, DemandLayer, FIXED_POOL_DEFAULT_BYTES,
    FIXED_POOL_MIN_BYTES, HostCapability, PlatformSubstrate, RuntimeConfig, RuntimeOverrides,
    RuntimeProfile, RuntimeTarget, SchedulerPolicy,
};

use crate::platform::Platform;

/// Prefix rewriting compiler-owned `@external(c, "__asm_rt_*")` declarations after LIR verification.
pub(crate) const ASM_RT_PREFIX: &str = "__emela_asm_rt::";

/// Bundled pure-Emela standalone HTTP/1.1 server source for `--target asm` TCP E2E tests.
#[doc(hidden)]
pub const RUNTIME_HTTP_SERVER_SRC: &str = include_str!("../runtime/http_server.emel");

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

/// Demand-driven runtime footprint summary for the emitted binary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeFootprint {
    pub needs_heap: bool,
    pub needs_defects: bool,
    pub needs_strings: bool,
    pub needs_arrays: bool,
    pub needs_semihosting_io: bool,
    pub uses_dynamic_effects: bool,
    pub uses_suspension: bool,
    pub runtime_bytes: usize,
    pub code_bytes: usize,
}

/// The standalone executable or object produced by [`compile`].
#[derive(Debug, Clone)]
pub struct AsmOutput {
    /// Raw executable bytes (`main` on Unix, `main.exe` on Windows, `main.elf` / `main.o` on ARM).
    pub executable: Vec<u8>,
    /// Observable filename inside the output directory (`main`, `main.exe`, `main.elf`, or `main.o`).
    pub executable_name: &'static str,
    /// Platform the executable was built for.
    pub platform: Platform,
    /// Demand-driven runtime requirements and byte footprint.
    pub footprint: RuntimeFootprint,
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
    compile_for_platform_checked(core, entry, platform, optimize, lir_options, false)
}

/// Internal entry point enabling runtime Perceus RC leak checking (`em_live == 0`, exit `99` on leak).
#[doc(hidden)]
pub fn compile_for_platform_checked(
    core: &emela_core::Module,
    entry: &Entry,
    platform: Platform,
    optimize: bool,
    lir_options: emela_lir::opt::Options,
    leak_check: bool,
) -> Result<AsmOutput, Vec<AsmError>> {
    compile_for_platform_inner(
        core,
        entry,
        platform,
        optimize,
        lir_options,
        leak_check,
        RuntimeConfig::for_profile(RuntimeProfile::Standard, RuntimeTarget::Asm),
        false,
    )
}

/// Compiles lowered Core IR directly to a standalone executable for `platform` using an explicit
/// 4-layer [`RuntimeConfig`].
pub fn compile_for_platform_with_runtime(
    core: &emela_core::Module,
    entry: &Entry,
    platform: Platform,
    optimize: bool,
    lir_options: emela_lir::opt::Options,
    leak_check: bool,
    runtime: RuntimeConfig,
) -> Result<AsmOutput, Vec<AsmError>> {
    compile_for_platform_inner(
        core,
        entry,
        platform,
        optimize,
        lir_options,
        leak_check,
        runtime,
        false,
    )
}

/// Compiles a compiler-owned trusted runtime program whose `@external(c, "__asm_rt_*")`
/// declarations bind directly to internal asm runtime intrinsics.
///
/// # Security boundary
/// Strictly for bundled, compiler-owned runtime programs. Never pass untrusted user modules here;
/// all user compilation MUST go through [`compile_for_platform`] so E5001 is enforced.
#[doc(hidden)]
pub fn compile_trusted_runtime_program(
    core: &emela_core::Module,
    platform: Platform,
    optimize: bool,
    leak_check: bool,
) -> Result<AsmOutput, Vec<AsmError>> {
    compile_for_platform_inner(
        core,
        &Entry::Main,
        platform,
        optimize,
        emela_lir::opt::Options::default(),
        leak_check,
        RuntimeConfig::for_profile(RuntimeProfile::Server, RuntimeTarget::Asm),
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_for_platform_inner(
    core: &emela_core::Module,
    entry: &Entry,
    platform: Platform,
    optimize: bool,
    lir_options: emela_lir::opt::Options,
    leak_check: bool,
    runtime: RuntimeConfig,
    trust_internal_rt_externals: bool,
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

    let mut run = match entry {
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
    let mut scheduler = mono.scheduler.map(|s| {
        s.functions()
            .map(|id| emela_lir::FnId::from_raw(la_arena::RawIdx::from(u32::from(id.into_raw()))))
    });
    let mut lir = emela_lir::from_core(mono).map_err(|errors| internal("from_core", errors))?;
    let flow_reach = emela_lir::analysis::reach::Reachability::walk(&lir, &run.roots());
    let policy_errors = emela_lir::runtime::validate_capabilities_and_scheduler(
        &lir,
        &flow_reach,
        &runtime,
        !trust_internal_rt_externals,
    );
    if !policy_errors.is_empty() {
        return Err(policy_errors
            .into_iter()
            .map(|e| AsmError::new(AsmErrorKind::Unsupported, e.message))
            .collect());
    }
    let mut effective_options = lir_options;
    // The Heap IR reuse pass now moves fields at Drop into nullable cell
    // variables. The asm emitters instead select reuse on their own RC layout.
    effective_options.rules.reuse = false;
    if optimize {
        effective_options.rules.scalar_inline = true;
        effective_options.rules.sra_records = true;
    }
    emela_lir::to_heap_with_options(&mut lir, optimize, effective_options);
    if optimize && effective_options.rules.sra {
        emela_lir::opt::scalarize_record_calls(&mut lir);
    }
    // Statement IDs are final only after record scalarization.
    let _ = emela_lir::opt::drop_spec::run(&mut lir);
    if cfg!(debug_assertions)
        && let Err(errors) = emela_lir::verify(&lir)
    {
        return Err(internal("the Heap IR verifier", errors));
    }
    // The runtime calls the scheduler directly. These calls have no LIR call sites.
    let mut roots = run.roots();
    let own = roots.len();
    roots.extend(scheduler.iter().flatten().copied());
    let mut heap_reach = emela_lir::analysis::reach::Reachability::walk(&lir, &roots);
    if runtime.demand.prune_unreachable_fns {
        let pruned = emela_lir::analysis::reach::prune_functions(&mut lir, &roots, &heap_reach);
        run.set_roots(&pruned.roots[..own]);
        if let Some(callbacks) = &mut scheduler {
            callbacks.copy_from_slice(&pruned.roots[own..]);
        }
        if cfg!(debug_assertions)
            && let Err(errors) = emela_lir::verify(&lir)
        {
            return Err(internal("the Heap IR verifier", errors));
        }
        heap_reach = emela_lir::analysis::reach::Reachability::walk(&lir, &pruned.roots);
    }
    let alloc_errors =
        emela_lir::runtime::validate_no_heap(&lir, &heap_reach, &runtime, false, |_| false);
    if !alloc_errors.is_empty() {
        return Err(alloc_errors
            .into_iter()
            .map(|e| AsmError::new(AsmErrorKind::Unsupported, e.message))
            .collect());
    }
    if trust_internal_rt_externals {
        for (_, f) in lir.functions.iter_mut() {
            if let Some(ext) = &f.external
                && let Some(binding) = ext.binding("c")
                && let emela_core::HostRef::Global(sym) = &binding.host
                && sym.starts_with("__asm_rt_")
            {
                f.name = format!("{ASM_RT_PREFIX}{sym}");
            }
        }
    }

    match platform {
        Platform::MacOsArm64 | Platform::LinuxAarch64 => {
            emit::emit_aarch64(&lir, &run, scheduler, platform, leak_check, runtime)
        }
        Platform::LinuxX86_64 | Platform::WindowsX86_64 => {
            emit::x86_64::emit_x86_64(&lir, &run, scheduler, platform, leak_check, runtime)
        }
        Platform::Stm32G473Rc | Platform::CortexM4Qemu | Platform::Stm32G473RcObj => {
            emit::thumb2::emit_thumb2(&lir, &run, platform, runtime)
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
