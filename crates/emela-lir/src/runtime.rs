//! Shared 4-layer selectable runtime configuration and static policy validators.
//!
//! Both `--target asm` and `--target wasm` consume the same four orthogonal layers:
//!
//! 1. **Layer 1 — [`PlatformSubstrate`]**: OS / minimal host substrate (`Minimal`, `StandardHost`,
//!    `ServiceHost`).
//! 2. **Layer 2 — [`CoreRuntimeLayer`]**: memory management ([`AllocatorPolicy`]: `NoHeap`,
//!    `FixedPoolRc`, `PerceusRc`) and execution/scheduling engine ([`SchedulerPolicy`]: `None`,
//!    `DirectSuspend`, `AsyncReactor`).
//! 3. **Layer 3 — [`CapabilityLayer`]**: allowed host capabilities (`ProcessArgs`, `ProcessStdio`,
//!    `Env`, `FileSystem`, `Clock`, `Random`, `NetworkTcp`, `HttpService`).
//! 4. **Layer 4 — [`DemandLayer`]**: reachability pruning and demand-driven runtime stripping.

use emela_core::{Builtin, TypeId};
use rustc_hash::FxHashSet;

use crate::analysis::reach::Reachability;
use crate::ir::{Function, Module, OnFail, RuntimeOp, SeqId, Stmt, Value};

/// Minimum allowed budget for [`AllocatorPolicy::FixedPoolRc`] (64 KiB).
pub const FIXED_POOL_MIN_BYTES: u32 = 64 * 1024;
/// Default memory budget for [`RuntimeProfile::Embedded`] (256 KiB).
pub const FIXED_POOL_DEFAULT_BYTES: u32 = 256 * 1024;

/// Targets that support selectable 4-layer runtime profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimeTarget {
    Asm,
    Wasm,
}

/// User-facing runtime presets.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimeProfile {
    /// Microcontroller / minimal footprint profile (fixed-pool RC, sync-only, no OS host caps,
    /// aggressive reachability pruning).
    Embedded,
    /// Default general-purpose program profile (Perceus RC, standard host capabilities).
    #[default]
    Standard,
    /// Long-running service profile (Perceus RC with larger slabs, async reactor policy,
    /// service host capabilities).
    Server,
}

impl RuntimeProfile {
    pub const NAMES: [&'static str; 3] = ["embedded", "standard", "server"];

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "embedded" => Some(Self::Embedded),
            "standard" => Some(Self::Standard),
            "server" => Some(Self::Server),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Embedded => "embedded",
            Self::Standard => "standard",
            Self::Server => "server",
        }
    }
}

/// Layer 1: hardware / host execution substrate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlatformSubstrate {
    Minimal,
    StandardHost,
    ServiceHost,
}

/// Layer 2a: memory allocation and reclamation strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AllocatorPolicy {
    /// Forbid all dynamic heap allocation at compile time (zero `mmap`/`memory.grow`).
    NoHeap,
    /// GC-free Perceus RC bounded to a single fixed-size pool (`>= 64 KiB`).
    FixedPoolRc { max_bytes: u32 },
    /// Unbounded GC-free Perceus RC (2 MiB / 4 MiB slabs on `asm`, growable linear memory on `wasm`).
    PerceusRc,
}

impl AllocatorPolicy {
    pub const NAMES: [&'static str; 3] = ["none", "fixed_pool_rc", "perceus_rc"];

    pub fn parse(name: &str, pool_bytes: Option<u32>) -> Result<Self, String> {
        match name {
            "none" => {
                if pool_bytes.is_some() {
                    return Err("`pool_bytes` cannot be used with `allocator = \"none\"`".into());
                }
                Ok(Self::NoHeap)
            }
            "fixed_pool_rc" => {
                let max_bytes = pool_bytes.unwrap_or(FIXED_POOL_DEFAULT_BYTES);
                if max_bytes < FIXED_POOL_MIN_BYTES {
                    return Err(format!(
                        "`pool_bytes` must be at least {FIXED_POOL_MIN_BYTES} bytes, got {max_bytes}"
                    ));
                }
                Ok(Self::FixedPoolRc { max_bytes })
            }
            "perceus_rc" => {
                if pool_bytes.is_some() {
                    return Err(
                        "`pool_bytes` cannot be used with `allocator = \"perceus_rc\"`".into(),
                    );
                }
                Ok(Self::PerceusRc)
            }
            other => Err(format!(
                "unknown allocator `{other}` (expected one of \"none\", \"fixed_pool_rc\", \"perceus_rc\")"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoHeap => "none",
            Self::FixedPoolRc { .. } => "fixed_pool_rc",
            Self::PerceusRc => "perceus_rc",
        }
    }
}

/// Layer 2b: suspension and concurrency scheduler policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SchedulerPolicy {
    /// Strictly synchronous code only; forbids `suspend fn` and fibers.
    None,
    /// Single-strand `suspend fn` / effect continuations; forbids multi-fiber `Std.Task` / `Exit.attempt`.
    DirectSuspend,
    /// Multi-fiber cooperative / async reactor scheduling.
    AsyncReactor,
}

impl SchedulerPolicy {
    pub const NAMES: [&'static str; 3] = ["none", "direct_suspend", "async_reactor"];

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "direct_suspend" => Some(Self::DirectSuspend),
            "async_reactor" => Some(Self::AsyncReactor),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::DirectSuspend => "direct_suspend",
            Self::AsyncReactor => "async_reactor",
        }
    }
}

/// Layer 2: core runtime engine pairing allocator and scheduler policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CoreRuntimeLayer {
    pub allocator: AllocatorPolicy,
    pub scheduler: SchedulerPolicy,
}

/// Individual host capabilities governed by Layer 3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostCapability {
    ProcessArgs,
    ProcessStdio,
    Env,
    FileSystem,
    Clock,
    Random,
    NetworkTcp,
    HttpService,
}

impl HostCapability {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProcessArgs => "process_args",
            Self::ProcessStdio => "process_stdio",
            Self::Env => "env",
            Self::FileSystem => "filesystem",
            Self::Clock => "clock",
            Self::Random => "random",
            Self::NetworkTcp => "network_tcp",
            Self::HttpService => "http_service",
        }
    }
}

/// Layer 3: allowed host capabilities exposed to pure-Emela effect layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CapabilityLayer {
    pub process_args: bool,
    pub process_stdio: bool,
    pub env: bool,
    pub filesystem: bool,
    pub clock: bool,
    pub random: bool,
    pub network_tcp: bool,
    pub http_service: bool,
}

impl CapabilityLayer {
    pub const fn embedded() -> Self {
        Self {
            process_args: false,
            process_stdio: false,
            env: false,
            filesystem: false,
            clock: false,
            random: false,
            network_tcp: false,
            http_service: false,
        }
    }

    pub const fn standard() -> Self {
        Self {
            process_args: true,
            process_stdio: true,
            env: true,
            filesystem: true,
            clock: true,
            random: true,
            network_tcp: true,
            http_service: true,
        }
    }

    pub const fn server() -> Self {
        Self::standard()
    }

    pub const fn allows(self, cap: HostCapability) -> bool {
        match cap {
            HostCapability::ProcessArgs => self.process_args,
            HostCapability::ProcessStdio => self.process_stdio,
            HostCapability::Env => self.env,
            HostCapability::FileSystem => self.filesystem,
            HostCapability::Clock => self.clock,
            HostCapability::Random => self.random,
            HostCapability::NetworkTcp => self.network_tcp,
            HostCapability::HttpService => self.http_service,
        }
    }
}

/// Layer 4: demand-driven dead-code and runtime-table stripping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DemandLayer {
    pub strip_unused: bool,
    pub prune_unreachable_fns: bool,
}

/// Optional fine-grained overrides applied on top of a [`RuntimeProfile`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RuntimeOverrides {
    pub allocator: Option<AllocatorPolicy>,
    pub scheduler: Option<SchedulerPolicy>,
}

impl RuntimeOverrides {
    pub const fn is_empty(self) -> bool {
        self.allocator.is_none() && self.scheduler.is_none()
    }
}

/// Complete resolved 4-layer runtime configuration for a compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RuntimeConfig {
    pub profile: RuntimeProfile,
    pub platform: PlatformSubstrate,
    pub core: CoreRuntimeLayer,
    pub capabilities: CapabilityLayer,
    pub demand: DemandLayer,
}

impl RuntimeConfig {
    /// Builds the default 4-layer configuration for `profile` on `target`.
    pub const fn for_profile(profile: RuntimeProfile, target: RuntimeTarget) -> Self {
        match profile {
            RuntimeProfile::Embedded => Self {
                profile,
                platform: PlatformSubstrate::Minimal,
                core: CoreRuntimeLayer {
                    allocator: AllocatorPolicy::FixedPoolRc {
                        max_bytes: FIXED_POOL_DEFAULT_BYTES,
                    },
                    scheduler: SchedulerPolicy::None,
                },
                capabilities: CapabilityLayer::embedded(),
                demand: DemandLayer {
                    strip_unused: true,
                    prune_unreachable_fns: true,
                },
            },
            RuntimeProfile::Standard => {
                let _ = target;
                Self {
                    profile,
                    platform: PlatformSubstrate::StandardHost,
                    core: CoreRuntimeLayer {
                        allocator: AllocatorPolicy::PerceusRc,
                        scheduler: SchedulerPolicy::AsyncReactor,
                    },
                    capabilities: CapabilityLayer::standard(),
                    demand: DemandLayer {
                        strip_unused: true,
                        prune_unreachable_fns: false,
                    },
                }
            }
            RuntimeProfile::Server => Self {
                profile,
                platform: PlatformSubstrate::ServiceHost,
                core: CoreRuntimeLayer {
                    allocator: AllocatorPolicy::PerceusRc,
                    scheduler: SchedulerPolicy::AsyncReactor,
                },
                capabilities: CapabilityLayer::server(),
                demand: DemandLayer {
                    strip_unused: true,
                    prune_unreachable_fns: false,
                },
            },
        }
    }

    /// Applies optional fine-grained Layer 2 overrides.
    pub const fn with_overrides(mut self, overrides: RuntimeOverrides) -> Self {
        if let Some(allocator) = overrides.allocator {
            self.core.allocator = allocator;
        }
        if let Some(scheduler) = overrides.scheduler {
            self.core.scheduler = scheduler;
        }
        self
    }

    /// Returns `true` when this configuration equals the unmodified default `standard` profile.
    pub fn is_default_standard(self, target: RuntimeTarget) -> bool {
        self == Self::for_profile(RuntimeProfile::Standard, target)
    }
}

/// Maps bundled `Std.*` external function names to their Layer 3 host capability.
pub fn classify_std_capability(fn_name: &str) -> Option<HostCapability> {
    match fn_name {
        "Std.Process.arg_count" | "Std.Process.arg_at" => Some(HostCapability::ProcessArgs),
        "Std.Process.write_stdout"
        | "Std.Process.write_stderr"
        | "Std.Process.set_exit_code"
        | "Std.Console.console_log"
        | "Std.Console.console_error" => Some(HostCapability::ProcessStdio),
        "Std.Clock.now_milliseconds" | "Std.Clock.sleep_milliseconds" => {
            Some(HostCapability::Clock)
        }
        // `Std.Clock.when_stalled` is a pure in-process TestClock hook.
        "Std.Clock.when_stalled" => None,
        name if name.starts_with("Std.Env.") => Some(HostCapability::Env),
        name if name.starts_with("Std.FileSystem.") => Some(HostCapability::FileSystem),
        name if name.starts_with("Std.Random.") => Some(HostCapability::Random),
        name if name.starts_with("Std.Tcp.") => Some(HostCapability::NetworkTcp),
        name if name.starts_with("Std.Http.") => Some(HostCapability::HttpService),
        _ => None,
    }
}

/// A static policy violation detected against the chosen 4-layer runtime configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimePolicyError {
    pub layer: &'static str,
    pub message: String,
}

impl RuntimePolicyError {
    fn new(layer: &'static str, message: impl Into<String>) -> Self {
        Self {
            layer,
            message: message.into(),
        }
    }
}

fn push_unique(
    errors: &mut Vec<RuntimePolicyError>,
    seen: &mut FxHashSet<String>,
    err: RuntimePolicyError,
) {
    if seen.insert(err.message.clone()) {
        errors.push(err);
    }
}

fn display_name(name: &str) -> &str {
    name.split(['$', '[']).next().unwrap_or(name)
}

/// A single suspending strand also uses Scheduler.in_place and rethrows its
/// result with CauseRaise. Classify the scheduler entry points that request
/// concurrency, not the kernel operations shared by its implementation.
fn uses_fibers(m: &Module, f: &Function) -> bool {
    !f.name.starts_with("Rootstock.Scheduler.")
        && f.body.is_some_and(|body| seq_has_fiber(m, f, body))
}

fn scheduler_concurrency(name: &str) -> bool {
    matches!(
        display_name(name),
        "Rootstock.Scheduler.scope"
            | "Rootstock.Scheduler.fork"
            | "Rootstock.Scheduler.join"
            | "Rootstock.Scheduler.attempt"
            | "Rootstock.Scheduler.begin"
            | "Rootstock.Scheduler.sleep_until"
    )
}

fn seq_has_fiber(m: &Module, f: &Function, seq_id: SeqId) -> bool {
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                value, on_defect, ..
            } => {
                if let Value::Call {
                    callee: crate::Callee::Direct(id),
                    ..
                }
                | Value::FnRef(id) = value
                    && scheduler_concurrency(&m.functions[*id].name)
                {
                    return true;
                }
                let hit = match value {
                    Value::Fiber { op, .. } => {
                        !matches!(op, emela_core::FiberOp::CauseRaise { .. })
                    }
                    Value::Closure(cls) => seq_has_fiber(m, f, cls.body),
                    Value::Call {
                        on_fail: Some(OnFail::Handle { body, .. }),
                        ..
                    } => seq_has_fiber(m, f, *body),
                    Value::Const(_)
                    | Value::Prim { .. }
                    | Value::Call { .. }
                    | Value::Builtin { .. }
                    | Value::Make { .. }
                    | Value::Field { .. }
                    | Value::Tag(_)
                    | Value::Tuple(_)
                    | Value::TupleGet { .. }
                    | Value::List { .. }
                    | Value::ListIsEmpty(_)
                    | Value::ListHead(_)
                    | Value::ListTail(_)
                    | Value::FnRef(_)
                    | Value::MakeClosure { .. }
                    | Value::EnvGet { .. }
                    | Value::EvLookup { .. }
                    | Value::EvExtend { .. }
                    | Value::Handler { .. }
                    | Value::IsError { .. }
                    | Value::AsError { .. }
                    | Value::Runtime { .. }
                    | Value::Coerce(_) => false,
                };
                if hit || on_defect.is_some_and(|d| seq_has_fiber(m, f, d)) {
                    return true;
                }
            }
            Stmt::If { then, else_, .. } => {
                if seq_has_fiber(m, f, *then) || seq_has_fiber(m, f, *else_) {
                    return true;
                }
            }
            Stmt::Switch { cases, default, .. } => {
                if cases.iter().any(|c| seq_has_fiber(m, f, c.body))
                    || default.is_some_and(|d| seq_has_fiber(m, f, d))
                {
                    return true;
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                if seq_has_fiber(m, f, *body) {
                    return true;
                }
            }
            Stmt::Protect { body, cleanup, .. } => {
                if seq_has_fiber(m, f, *body) || seq_has_fiber(m, f, *cleanup) {
                    return true;
                }
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
    false
}

fn seq_has_suspending(f: &Function, seq_id: SeqId) -> bool {
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                value, on_defect, ..
            } => {
                let hit = match value {
                    Value::Runtime { op, .. } => match op {
                        RuntimeOp::Hold
                        | RuntimeOp::Unhold
                        | RuntimeOp::Released
                        | RuntimeOp::Point => true,
                        RuntimeOp::ShowString
                        | RuntimeOp::Concat
                        | RuntimeOp::DebugPrint
                        | RuntimeOp::Release
                        | RuntimeOp::Defect
                        | RuntimeOp::DefectAt
                        | RuntimeOp::DefectTake
                        | RuntimeOp::DefectResume
                        | RuntimeOp::ReleaseFailed
                        | RuntimeOp::ReleaseRaised
                        | RuntimeOp::ArrayOwn
                        | RuntimeOp::ArrayNew => false,
                    },
                    Value::Closure(cls) => cls.suspends || seq_has_suspending(f, cls.body),
                    Value::Call {
                        suspends, on_fail, ..
                    } => {
                        *suspends
                            || matches!(on_fail, Some(OnFail::Handle { body, .. }) if seq_has_suspending(f, *body))
                    }
                    Value::Fiber {
                        on_fail: Some(OnFail::Handle { body, .. }),
                        ..
                    } => seq_has_suspending(f, *body),
                    Value::Const(_)
                    | Value::Prim { .. }
                    | Value::Builtin { .. }
                    | Value::Make { .. }
                    | Value::Field { .. }
                    | Value::Tag(_)
                    | Value::Tuple(_)
                    | Value::TupleGet { .. }
                    | Value::List { .. }
                    | Value::ListIsEmpty(_)
                    | Value::ListHead(_)
                    | Value::ListTail(_)
                    | Value::FnRef(_)
                    | Value::MakeClosure { .. }
                    | Value::EnvGet { .. }
                    | Value::EvLookup { .. }
                    | Value::EvExtend { .. }
                    | Value::Handler { .. }
                    | Value::Fiber { .. }
                    | Value::IsError { .. }
                    | Value::AsError { .. }
                    | Value::Coerce(_) => false,
                };
                if hit || on_defect.is_some_and(|d| seq_has_suspending(f, d)) {
                    return true;
                }
            }
            Stmt::If { then, else_, .. } => {
                if seq_has_suspending(f, *then) || seq_has_suspending(f, *else_) {
                    return true;
                }
            }
            Stmt::Switch { cases, default, .. } => {
                if cases.iter().any(|c| seq_has_suspending(f, c.body))
                    || default.is_some_and(|d| seq_has_suspending(f, d))
                {
                    return true;
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                if seq_has_suspending(f, *body) {
                    return true;
                }
            }
            Stmt::Protect { body, cleanup, .. } => {
                if seq_has_suspending(f, *body) || seq_has_suspending(f, *cleanup) {
                    return true;
                }
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
    false
}

/// Validates Layer 3 host capabilities and Layer 2 scheduler policy on Flow IR.
pub fn validate_capabilities_and_scheduler(
    m: &Module,
    reach: &Reachability,
    config: &RuntimeConfig,
    check_capabilities: bool,
) -> Vec<RuntimePolicyError> {
    let mut errors = Vec::new();
    let mut seen = FxHashSet::default();

    if check_capabilities {
        if m.core.http_service && !config.capabilities.http_service {
            push_unique(
                &mut errors,
                &mut seen,
                RuntimePolicyError::new(
                    "capability",
                    format!(
                        "runtime profile `{}` forbids host capability `{}` required by `@entry(Http.serve)`",
                        config.profile.as_str(),
                        HostCapability::HttpService.as_str()
                    ),
                ),
            );
        }
        for &ext_id in reach.externals() {
            let f = &m.functions[ext_id];
            if let Some(cap) = classify_std_capability(&f.name)
                && !config.capabilities.allows(cap)
            {
                push_unique(
                    &mut errors,
                    &mut seen,
                    RuntimePolicyError::new(
                        "capability",
                        format!(
                            "runtime profile `{}` forbids host capability `{}` required by `{}`",
                            config.profile.as_str(),
                            cap.as_str(),
                            display_name(&f.name)
                        ),
                    ),
                );
            }
        }
    }

    for fid in reach.called() {
        let f = &m.functions[fid];
        match config.core.scheduler {
            SchedulerPolicy::None => {
                if f.suspends || f.body.is_some_and(|body| seq_has_suspending(f, body)) {
                    push_unique(
                        &mut errors,
                        &mut seen,
                        RuntimePolicyError::new(
                            "scheduler",
                            format!(
                                "runtime scheduler `none` forbids suspending code in `{}`",
                                display_name(&f.name)
                            ),
                        ),
                    );
                }
                if uses_fibers(m, f) {
                    push_unique(
                        &mut errors,
                        &mut seen,
                        RuntimePolicyError::new(
                            "scheduler",
                            format!(
                                "runtime scheduler `none` forbids multi-fiber concurrency (`Std.Task` / `Exit.attempt`) in `{}`",
                                display_name(&f.name)
                            ),
                        ),
                    );
                }
            }
            SchedulerPolicy::DirectSuspend => {
                if uses_fibers(m, f) {
                    push_unique(
                        &mut errors,
                        &mut seen,
                        RuntimePolicyError::new(
                            "scheduler",
                            format!(
                                "runtime scheduler `direct_suspend` forbids multi-fiber concurrency (`Std.Task` / `Exit.attempt`) in `{}`",
                                display_name(&f.name)
                            ),
                        ),
                    );
                }
            }
            SchedulerPolicy::AsyncReactor => {}
        }
    }

    errors
}

/// Validates Layer 2 [`AllocatorPolicy::NoHeap`] on Heap IR.
///
/// `static_zero_capture_closure` is `true` when the backend lowers 0-capture closures to static
/// read-only records without allocating on the heap (`wasm`), and `false` when every closure
/// record is heap-allocated (`asm`).
///
/// `is_value_held(ty)` returns `true` for scalar record/tuple types that the backend unboxes
/// completely into locals/registers without allocating a heap box.
pub fn validate_no_heap(
    m: &Module,
    reach: &Reachability,
    config: &RuntimeConfig,
    static_zero_capture_closure: bool,
    is_value_held: impl Fn(TypeId) -> bool,
) -> Vec<RuntimePolicyError> {
    if config.core.allocator != AllocatorPolicy::NoHeap {
        return Vec::new();
    }

    fn walk_seq(
        f: &Function,
        seq_id: SeqId,
        static_zero_capture_closure: bool,
        is_value_held: &impl Fn(TypeId) -> bool,
        errors: &mut Vec<RuntimePolicyError>,
        seen: &mut FxHashSet<String>,
    ) {
        let name = display_name(&f.name);
        let seq = &f.seqs[seq_id];
        for &sid in &seq.stmts {
            match &f.stmts[sid] {
                Stmt::Let {
                    dst,
                    value,
                    on_defect,
                    ..
                } => {
                    let dst_is_value_held = dst.is_some_and(|d| is_value_held(f.vars[d].ty));
                    match value {
                        Value::Make { args, .. } if !args.is_empty() && !dst_is_value_held => {
                            push_unique(
                                errors,
                                seen,
                                RuntimePolicyError::new(
                                    "allocator",
                                    format!(
                                        "runtime allocator `none` forbids heap-allocated constructor in `{name}`"
                                    ),
                                ),
                            );
                        }
                        Value::Tuple(items) if !items.is_empty() && !dst_is_value_held => {
                            push_unique(
                                errors,
                                seen,
                                RuntimePolicyError::new(
                                    "allocator",
                                    format!(
                                        "runtime allocator `none` forbids heap-allocated tuple in `{name}`"
                                    ),
                                ),
                            );
                        }
                        Value::List { elems, .. } if !elems.is_empty() => {
                            push_unique(
                                errors,
                                seen,
                                RuntimePolicyError::new(
                                    "allocator",
                                    format!(
                                        "runtime allocator `none` forbids heap-allocated list in `{name}`"
                                    ),
                                ),
                            );
                        }
                        Value::Closure(cls)
                            if !static_zero_capture_closure || !cls.captures.is_empty() =>
                        {
                            let msg = if !cls.captures.is_empty() {
                                format!(
                                    "runtime allocator `none` forbids capturing closure allocation in `{name}`"
                                )
                            } else {
                                format!(
                                    "runtime allocator `none` forbids closure allocation in `{name}`"
                                )
                            };
                            push_unique(errors, seen, RuntimePolicyError::new("allocator", msg));
                        }
                        Value::MakeClosure { captures, .. }
                            if !static_zero_capture_closure || !captures.is_empty() =>
                        {
                            let msg = if !captures.is_empty() {
                                format!(
                                    "runtime allocator `none` forbids capturing closure allocation in `{name}`"
                                )
                            } else {
                                format!(
                                    "runtime allocator `none` forbids closure allocation in `{name}`"
                                )
                            };
                            push_unique(errors, seen, RuntimePolicyError::new("allocator", msg));
                        }
                        Value::Handler { .. } => {
                            push_unique(
                                errors,
                                seen,
                                RuntimePolicyError::new(
                                    "allocator",
                                    format!(
                                        "runtime allocator `none` forbids effect handler allocation in `{name}`"
                                    ),
                                ),
                            );
                        }
                        Value::EvExtend { bindings, .. } if !bindings.is_empty() => {
                            push_unique(
                                errors,
                                seen,
                                RuntimePolicyError::new(
                                    "allocator",
                                    format!(
                                        "runtime allocator `none` forbids evidence table allocation in `{name}`"
                                    ),
                                ),
                            );
                        }
                        Value::Fiber { .. } => {
                            push_unique(
                                errors,
                                seen,
                                RuntimePolicyError::new(
                                    "allocator",
                                    format!(
                                        "runtime allocator `none` forbids fiber allocation in `{name}`"
                                    ),
                                ),
                            );
                        }
                        Value::Runtime { op, .. } if runtime_op_allocates(*op) => {
                            push_unique(
                                errors,
                                seen,
                                RuntimePolicyError::new(
                                    "allocator",
                                    format!(
                                        "runtime allocator `none` forbids runtime op `{}` allocation in `{name}`",
                                        op.name()
                                    ),
                                ),
                            );
                        }
                        Value::Builtin { op, .. } if builtin_allocates(*op) => {
                            push_unique(
                                errors,
                                seen,
                                RuntimePolicyError::new(
                                    "allocator",
                                    format!(
                                        "runtime allocator `none` forbids allocating builtin `{op:?}` in `{name}`"
                                    ),
                                ),
                            );
                        }
                        Value::Const(_)
                        | Value::Prim { .. }
                        | Value::Call { .. }
                        | Value::Builtin { .. }
                        | Value::Runtime { .. }
                        | Value::Make { .. }
                        | Value::Field { .. }
                        | Value::Tag(_)
                        | Value::Tuple(_)
                        | Value::TupleGet { .. }
                        | Value::List { .. }
                        | Value::ListIsEmpty(_)
                        | Value::ListHead(_)
                        | Value::ListTail(_)
                        | Value::FnRef(_)
                        | Value::Closure(_)
                        | Value::MakeClosure { .. }
                        | Value::EnvGet { .. }
                        | Value::EvLookup { .. }
                        | Value::EvExtend { .. }
                        | Value::IsError { .. }
                        | Value::AsError { .. }
                        | Value::Coerce(_) => {}
                    }
                    if let Value::Call {
                        on_fail: Some(OnFail::Handle { body, .. }),
                        ..
                    } = value
                    {
                        walk_seq(
                            f,
                            *body,
                            static_zero_capture_closure,
                            is_value_held,
                            errors,
                            seen,
                        );
                    }
                    if let Some(d) = on_defect {
                        walk_seq(
                            f,
                            *d,
                            static_zero_capture_closure,
                            is_value_held,
                            errors,
                            seen,
                        );
                    }
                }
                Stmt::If { then, else_, .. } => {
                    walk_seq(
                        f,
                        *then,
                        static_zero_capture_closure,
                        is_value_held,
                        errors,
                        seen,
                    );
                    walk_seq(
                        f,
                        *else_,
                        static_zero_capture_closure,
                        is_value_held,
                        errors,
                        seen,
                    );
                }
                Stmt::Switch { cases, default, .. } => {
                    for c in cases {
                        walk_seq(
                            f,
                            c.body,
                            static_zero_capture_closure,
                            is_value_held,
                            errors,
                            seen,
                        );
                    }
                    if let Some(d) = default {
                        walk_seq(
                            f,
                            *d,
                            static_zero_capture_closure,
                            is_value_held,
                            errors,
                            seen,
                        );
                    }
                }
                Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                    walk_seq(
                        f,
                        *body,
                        static_zero_capture_closure,
                        is_value_held,
                        errors,
                        seen,
                    );
                }
                Stmt::Protect { body, cleanup, .. } => {
                    walk_seq(
                        f,
                        *body,
                        static_zero_capture_closure,
                        is_value_held,
                        errors,
                        seen,
                    );
                    walk_seq(
                        f,
                        *cleanup,
                        static_zero_capture_closure,
                        is_value_held,
                        errors,
                        seen,
                    );
                }
                Stmt::Dup(_) | Stmt::Drop(_) => {}
            }
        }
    }

    let mut errors = Vec::new();
    let mut seen = FxHashSet::default();
    for fid in reach.called() {
        let f = &m.functions[fid];
        if f.external.is_some() {
            continue;
        }
        if let Some(body) = f.body {
            walk_seq(
                f,
                body,
                static_zero_capture_closure,
                &is_value_held,
                &mut errors,
                &mut seen,
            );
        }
    }
    errors
}

fn runtime_op_allocates(op: RuntimeOp) -> bool {
    match op {
        RuntimeOp::ShowString | RuntimeOp::Concat | RuntimeOp::ArrayOwn | RuntimeOp::ArrayNew => {
            true
        }
        RuntimeOp::DebugPrint
        | RuntimeOp::Release
        | RuntimeOp::Defect
        | RuntimeOp::DefectAt
        | RuntimeOp::DefectTake
        | RuntimeOp::DefectResume
        | RuntimeOp::Hold
        | RuntimeOp::Unhold
        | RuntimeOp::Released
        | RuntimeOp::ReleaseFailed
        | RuntimeOp::ReleaseRaised
        | RuntimeOp::Point => false,
    }
}

/// Returns `true` if `op` may allocate on the heap (exhaustive match, no wildcard).
pub fn builtin_allocates(op: Builtin) -> bool {
    match op {
        // Non-allocating scalar / inspection / defect builtins.
        Builtin::StringLength
        | Builtin::StringByteSize
        | Builtin::StringContains
        | Builtin::StringStartsWith
        | Builtin::StringEndsWith
        | Builtin::IntBitAnd
        | Builtin::IntBitOr
        | Builtin::IntBitXor
        | Builtin::IntBitNot
        | Builtin::IntShiftLeft
        | Builtin::IntShiftRight
        | Builtin::IntShiftRightUnsigned
        | Builtin::Int64FromInt
        | Builtin::Int64ToInt
        | Builtin::Int64BitAnd
        | Builtin::Int64BitOr
        | Builtin::Int64BitXor
        | Builtin::Int64BitNot
        | Builtin::Int64ShiftLeft
        | Builtin::Int64ShiftRight
        | Builtin::Int64ShiftRightUnsigned
        | Builtin::UInt8ToInt
        | Builtin::UInt8FromIntBits
        | Builtin::UInt8BitAnd
        | Builtin::UInt8BitOr
        | Builtin::UInt8BitXor
        | Builtin::UInt8BitNot
        | Builtin::UInt8ShiftLeft
        | Builtin::UInt8ShiftRight
        | Builtin::UIntToInt64
        | Builtin::UIntFromIntBits
        | Builtin::UIntToIntBits
        | Builtin::UIntBitAnd
        | Builtin::UIntBitOr
        | Builtin::UIntBitXor
        | Builtin::UIntBitNot
        | Builtin::UIntShiftLeft
        | Builtin::UIntShiftRight
        | Builtin::UInt64FromUInt
        | Builtin::UInt64FromInt64Bits
        | Builtin::UInt64ToInt64Bits
        | Builtin::UInt64BitAnd
        | Builtin::UInt64BitOr
        | Builtin::UInt64BitXor
        | Builtin::UInt64BitNot
        | Builtin::UInt64ShiftLeft
        | Builtin::UInt64ShiftRight
        | Builtin::FloatFromInt
        | Builtin::FloatFloor
        | Builtin::FloatCeil
        | Builtin::FloatRound
        | Builtin::FloatTruncate
        | Builtin::BytesSize
        | Builtin::BytesGetOr
        | Builtin::ArraySize
        | Builtin::ArrayGetOr
        | Builtin::ArrayLoadUnchecked
        | Builtin::ArrayStoreUnchecked
        | Builtin::Panic
        | Builtin::Todo
        | Builtin::Dbg
        | Builtin::DebugPrint
        | Builtin::AssertFail
        | Builtin::CellGet
        | Builtin::CellSet => false,

        // Builtins that allocate strings, lists, arrays, bytes, cells, or Option boxes.
        Builtin::StringAppend
        | Builtin::StringSplit
        | Builtin::StringChars
        | Builtin::StringJoin
        | Builtin::StringTrim
        | Builtin::StringCodePoints
        | Builtin::StringFromCodePoint
        | Builtin::StringAsciiLower
        | Builtin::StringAsciiUpper
        | Builtin::ShowNested
        | Builtin::ShowString
        | Builtin::Inspect
        | Builtin::IntToString
        | Builtin::IntParse
        | Builtin::IntCheckedAdd
        | Builtin::IntCheckedSub
        | Builtin::Int64ToString
        | Builtin::Int64CheckedAdd
        | Builtin::Int64CheckedSub
        | Builtin::UInt8FromInt
        | Builtin::UInt8ToString
        | Builtin::UInt8Parse
        | Builtin::UInt8CheckedAdd
        | Builtin::UInt8CheckedSub
        | Builtin::UIntFromInt64
        | Builtin::UIntToString
        | Builtin::UIntParse
        | Builtin::UIntCheckedAdd
        | Builtin::UIntCheckedSub
        | Builtin::UInt64ToUInt
        | Builtin::UInt64FromInt64
        | Builtin::UInt64ToInt64
        | Builtin::UInt64ToString
        | Builtin::UInt64Parse
        | Builtin::UInt64CheckedAdd
        | Builtin::UInt64CheckedSub
        | Builtin::FloatToString
        | Builtin::FloatParse
        | Builtin::BytesFromList
        | Builtin::BytesToList
        | Builtin::BytesGet
        | Builtin::BytesSlice
        | Builtin::BytesConcat
        | Builtin::BytesEncodeUtf8
        | Builtin::BytesDecodeValidUtf8
        | Builtin::ArrayFromList
        | Builtin::ArrayToList
        | Builtin::ArrayFill
        | Builtin::ArrayGet
        | Builtin::ArraySet
        | Builtin::ArraySlice
        | Builtin::ArrayConcat
        | Builtin::ArrayMapRange
        | Builtin::CellNew => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_profiles_and_overrides() {
        assert_eq!(
            RuntimeProfile::parse("embedded"),
            Some(RuntimeProfile::Embedded)
        );
        assert_eq!(
            RuntimeProfile::parse("standard"),
            Some(RuntimeProfile::Standard)
        );
        assert_eq!(
            RuntimeProfile::parse("server"),
            Some(RuntimeProfile::Server)
        );
        assert_eq!(RuntimeProfile::parse("unknown"), None);

        assert_eq!(
            AllocatorPolicy::parse("none", None),
            Ok(AllocatorPolicy::NoHeap)
        );
        assert!(AllocatorPolicy::parse("none", Some(65536)).is_err());
        assert_eq!(
            AllocatorPolicy::parse("fixed_pool_rc", None),
            Ok(AllocatorPolicy::FixedPoolRc {
                max_bytes: FIXED_POOL_DEFAULT_BYTES
            })
        );
        assert!(AllocatorPolicy::parse("fixed_pool_rc", Some(1024)).is_err());
        assert_eq!(
            AllocatorPolicy::parse("fixed_pool_rc", Some(65536)),
            Ok(AllocatorPolicy::FixedPoolRc { max_bytes: 65536 })
        );
        assert_eq!(
            AllocatorPolicy::parse("perceus_rc", None),
            Ok(AllocatorPolicy::PerceusRc)
        );
        assert!(AllocatorPolicy::parse("perceus_rc", Some(65536)).is_err());
        assert!(AllocatorPolicy::parse("gc", None).is_err());

        assert_eq!(SchedulerPolicy::parse("none"), Some(SchedulerPolicy::None));
        assert_eq!(
            SchedulerPolicy::parse("direct_suspend"),
            Some(SchedulerPolicy::DirectSuspend)
        );
        assert_eq!(
            SchedulerPolicy::parse("async_reactor"),
            Some(SchedulerPolicy::AsyncReactor)
        );
        assert_eq!(SchedulerPolicy::parse("threads"), None);
    }

    #[test]
    fn default_standard_and_overrides_work() {
        let asm_std = RuntimeConfig::for_profile(RuntimeProfile::Standard, RuntimeTarget::Asm);
        assert!(asm_std.is_default_standard(RuntimeTarget::Asm));
        assert_eq!(asm_std.core.scheduler, SchedulerPolicy::AsyncReactor);

        let wasm_std = RuntimeConfig::for_profile(RuntimeProfile::Standard, RuntimeTarget::Wasm);
        assert!(wasm_std.is_default_standard(RuntimeTarget::Wasm));
        assert_eq!(wasm_std.core.scheduler, SchedulerPolicy::AsyncReactor);

        let emb = RuntimeConfig::for_profile(RuntimeProfile::Embedded, RuntimeTarget::Asm)
            .with_overrides(RuntimeOverrides {
                allocator: Some(AllocatorPolicy::NoHeap),
                scheduler: None,
            });
        assert!(!emb.is_default_standard(RuntimeTarget::Asm));
        assert_eq!(emb.core.allocator, AllocatorPolicy::NoHeap);
        assert_eq!(emb.core.scheduler, SchedulerPolicy::None);
        assert!(emb.demand.prune_unreachable_fns);
        assert!(!emb.capabilities.allows(HostCapability::ProcessArgs));
    }

    #[test]
    fn classifies_std_capabilities() {
        assert_eq!(
            classify_std_capability("Std.Process.arg_count"),
            Some(HostCapability::ProcessArgs)
        );
        assert_eq!(
            classify_std_capability("Std.Console.console_log"),
            Some(HostCapability::ProcessStdio)
        );
        assert_eq!(
            classify_std_capability("Std.Env.env_get"),
            Some(HostCapability::Env)
        );
        assert_eq!(
            classify_std_capability("Std.FileSystem.host_read_text"),
            Some(HostCapability::FileSystem)
        );
        assert_eq!(
            classify_std_capability("Std.Clock.now_milliseconds"),
            Some(HostCapability::Clock)
        );
        assert_eq!(classify_std_capability("Std.Clock.when_stalled"), None);
        assert_eq!(
            classify_std_capability("Std.Random.random_int"),
            Some(HostCapability::Random)
        );
        assert_eq!(
            classify_std_capability("Std.Tcp.host_open_registry"),
            Some(HostCapability::NetworkTcp)
        );
        assert_eq!(
            classify_std_capability("Std.Http.host_read"),
            Some(HostCapability::HttpService)
        );
        assert_eq!(classify_std_capability("user.fn"), None);
    }
}
