//! Heap IR (`emela_lir`) -> AArch64 direct machine-code emitter.
//!
//! Targets both `Platform::MacOsArm64` (Darwin Mach-O + BSD `svc #0x80`) and
//! `Platform::LinuxAarch64` (Linux ELF64 + `svc #0`), preserving Emela's normative semantics:
//! - Division / remainder by zero raises a defect (`defect: division by zero\n`, exit 101).
//! - `INT_MIN / -1` wraps (`sdiv` + `msub`).
//! - `UInt8` masks low 8 bits; `UInt`/`UInt64` use unsigned division and unsigned comparisons.
//! - Shift counts `< 0` raise a defect; `>= width` clamp to `0` (or sign-fill for signed `>>`).
//! - IEEE 754 `Float` comparisons handle `NaN` accurately; `Float -> Int` checks `NaN` and range.
//! - `Stmt::Loop` + `Term::Recur` executes in constant stack space (guaranteed self-tail loops).

mod bytes_a64;
mod bytes_x64;
mod effects_a64;
mod effects_x64;
mod fiber;
mod host_a64;
mod host_x64;
mod numeric_a64;
mod numeric_x64;
mod rt_intrinsics_a64;
mod rt_intrinsics_x64;
pub(crate) mod thumb2;
pub(crate) mod x86_64;

use emela_core::Builtin;
use emela_lir::{
    Callee, CaseKey, Const, FnId, Function, LabelId, Module, Operand, PrimOp, PrimTy, Repr,
    RuntimeOp, SeqId, Stmt, SwitchOn, Term, Value, VarId,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::container::{elf64, macho};
use crate::isa::aarch64::{AArch64Buf, Cond, Label};
use crate::platform::Platform;
use crate::unicode::{
    EXT_PICT_COUNT, GCB_COUNT, INCB_COUNT, ext_pict_table_bytes, gcb_table_bytes, incb_table_bytes,
};
use crate::unicode_tables::{
    GCB_CONTROL, GCB_CR, GCB_EXTEND, GCB_L, GCB_LF, GCB_LV, GCB_LVT, GCB_PREPEND,
    GCB_REGIONAL_INDICATOR, GCB_SPACING_MARK, GCB_T, GCB_V, GCB_ZWJ, INCB_CONSONANT, INCB_EXTEND,
    INCB_LINKER,
};
use crate::{
    AllocatorPolicy, AsmError, AsmErrorKind, AsmOutput, FIXED_POOL_MIN_BYTES, PlatformSubstrate,
    RuntimeConfig, RuntimeFootprint,
};

/// Entry point to emit.
pub(crate) enum Run {
    Main(Option<FnId>),
    Tests(Vec<(String, FnId)>),
}

impl Run {
    pub(crate) fn roots(&self) -> Vec<FnId> {
        match self {
            Run::Main(main) => main.iter().copied().collect(),
            Run::Tests(tests) => tests.iter().map(|&(_, id)| id).collect(),
        }
    }

    pub(crate) fn set_roots(&mut self, roots: &[FnId]) {
        let mut iter = roots.iter().copied();
        match self {
            Run::Main(main) => {
                if main.is_some() {
                    *main = iter.next();
                }
            }
            Run::Tests(tests) => {
                for (_, id) in tests {
                    *id = iter.next().expect("a test is a root");
                }
            }
        }
    }
}

pub(super) struct AArch64Emitter<'a> {
    pub(super) m: &'a Module,
    pub(super) platform: Platform,
    pub(super) runtime: RuntimeConfig,
    pub(super) buf: AArch64Buf,
    pub(super) fn_labels: FxHashMap<FnId, Label>,
    pub(super) fn_resume_labels: FxHashMap<FnId, Label>,
    /// Optional fused `Array`-building companion entry points for counted cons-list builders.
    fused_array_labels: FxHashMap<FnId, (Label, ConsListBuilder)>,
    strings: FxHashMap<String, Label>,
    static_ctors: FxHashMap<u32, Label>,
    pub(super) static_error_ctors: FxHashMap<(u32, u32), Label>,
    pub(super) interrupted_obj: Option<Label>,
    pub(super) leak_check: bool,
    pub(super) defect_div0: Label,
    pub(super) defect_shift: Label,
    pub(super) defect_float_range: Label,
    pub(super) defect_array_bounds: Label,
    pub(super) defect_str_helper: Label,
    pub(super) write_stderr_helper: Label,
    pub(super) write_stdout_helper: Label,
    pub(super) exit_helper: Label,
    pub(super) alloc_helper: Label,
    pub(super) alloc_rc_helper: Label,
    pub(super) free_helper: Label,
    pub(super) int_to_str_helper: Label,
    pub(super) uint_to_str_helper: Label,
    pub(super) concat2_helper: Label,
    pub(super) concat_n_helper: Label,
    string_join_helper: Label,
    string_length_helper: Label,
    string_chars_helper: Label,
    string_split_helper: Label,
    string_contains_helper: Label,
    string_starts_with_helper: Label,
    string_ends_with_helper: Label,
    string_trim_helper: Label,
    ascii_case_helper: Label,
    string_code_points_helper: Label,
    string_from_code_point_helper: Label,
    str_eq_helper: Label,
    str_cmp_helper: Label,
    pub(super) float_to_str_helper: Label,
    show_string_helper: Label,
    string_needs: StringRuntimeNeeds,
    pub(super) numeric_needs: NumericRuntimeNeeds,
    pub(super) host_needs: HostRuntimeNeeds,
    pub(super) bytes_needs: BytesRuntimeNeeds,
    pub(super) effect_needs: EffectRuntimeNeeds,
    uses_fmod: bool,
    fmod_helper: Label,
    pub(super) int_parse_helper: Label,
    pub(super) uint_parse_helper: Label,
    pub(super) float_parse_helper: Label,
    pub(super) const_enter_helper: Label,
    pub(super) const_leave_helper: Label,
    pub(super) const_cleanup_helper: Label,
    pub(super) defect_neg_shift_val_helper: Label,
    pub(super) defect_float_range_val_helper: Label,
    pub(super) write_stdout_checked_helper: Label,
    pub(super) write_stderr_checked_helper: Label,
    pub(super) bytes_from_list_helper: Label,
    pub(super) bytes_to_list_helper: Label,
    pub(super) bytes_get_helper: Label,
    pub(super) bytes_slice_helper: Label,
    pub(super) bytes_concat_helper: Label,
    pub(super) ensure_rt_state_helper: Label,
    pub(super) frame_free_helper: Label,
    pub(super) raise_helper: Label,
    pub(super) defect_take_helper: Label,
    pub(super) defect_resume_helper: Label,
    pub(super) show_error_helper: Label,
    pub(super) ev_new_helper: Label,
    pub(super) ev_lookup_helper: Label,
    pub(super) frame_push_helper: Label,
    pub(super) run_helper: Label,
    #[allow(dead_code)]
    pub(super) fiber_labels: [Label; 32],
    array_from_list_helper: Label,
    array_to_list_helper: Label,
    array_get_helper: Label,
    array_set_helper: Label,
    array_slice_helper: Label,
    array_concat_helper: Label,
    array_map_range_helper: Label,
    pub(super) errors: Vec<AsmError>,
}

pub(super) struct FnCtx {
    pub(super) fn_id: FnId,
    /// Positive byte offset below `x29` (frame pointer) for spilled `VarId`s.
    /// Stored at `[x29, #-off]`.
    pub(super) slots: FxHashMap<VarId, i32>,
    /// Hot integer/ref `VarId`s pinned directly to callee-saved GPRs `x19..=x26` (never `x18`, never arena `x27`/`x28`).
    pub(super) gprs: FxHashMap<VarId, u32>,
    /// Hot `Repr::F64` `VarId`s pinned directly to callee-saved FPRs `d8..=d15`.
    pub(super) fprs: FxHashMap<VarId, u32>,
    /// Number of callee-saved GPR pairs (`0..=4`) and FPR pairs (`0..=4`) saved in prologue.
    pub(super) saved_gpr_pairs: usize,
    pub(super) saved_fpr_pairs: usize,
    /// Total stack frame size (16-byte aligned) reserved below `x29`.
    pub(super) frame_size: u32,
    /// Active `Stmt::Block` exit labels and optional destination slots.
    blocks: FxHashMap<LabelId, (Label, Option<VarId>)>,
    /// Stack of enclosing `Stmt::Loop` `(header_label, loop_vars)`.
    loops: Vec<(Label, Vec<VarId>)>,
    /// Epilogue label for `Term::Return`.
    pub(super) epilogue: Label,
    /// Total runtime read counts per `VarId` (used for safe compare-and-branch / MADD / coalescing).
    use_counts: FxHashMap<VarId, u32>,
    /// True if any variables are pinned to caller-saved `x12..=x15` / `d16..=d23` (leaf functions only).
    uses_caller_saved_pins: bool,
    /// Inside a hoisted-bounds fast loop, the induction variable known to satisfy `0 <= iv < arr.len`.
    in_bounds_iv: Option<VarId>,
    /// Array variables whose lengths are proven `>= limit` on entry to the current fast loop.
    in_bounds_arrays: Vec<VarId>,
    /// Subset of `in_bounds_arrays` whose pinned GPR is biased by `+8` (data ptr) inside the fast loop.
    biased_arrays: Vec<VarId>,
    /// Leaf-function loop-invariant F64 constants (`f64::to_bits()`) hoisted into `d24..=d31`.
    f64_consts: FxHashMap<u64, u32>,
    /// Leaf-function loop-invariant integer constants (incl. Warren magic divisors) hoisted into spare GPRs.
    int_consts: FxHashMap<u64, u32>,
    /// When emitting a fused `ArrayFromList(cons_builder)` companion function, redirects cons to direct array store!
    fused_builder: Option<ConsListBuilder>,
    /// If `Some(lbl)`, the current statement sits immediately before `lbl` (so a trailing `b lbl` is a no-op!).
    fallthrough_loop_lbl: Option<Label>,
    /// True when the function suspends, fails, or contains `on_defect`/`on_fail`/`on_suspend` edges.
    pub(super) has_control_edges: bool,
    /// Recorded resume points `(state, saved_vars, dst, resume_label)` for state-machine functions.
    pub(super) resumes: Vec<(u32, Vec<VarId>, Option<VarId>, Label)>,
    /// Dedicated stack slots holding incoming `(fr, in_val)` at resume entry.
    pub(super) resume_fr_slot: Option<i32>,
    pub(super) resume_in_slot: Option<i32>,
}

/// Describes a pure function whose body is a counted `0..limit` loop prepending `[elem, ..acc]`
/// onto `acc = []` and returning `acc`, eligible for zero-list `Array.from_list` stream fusion!
#[derive(Clone)]
pub(super) struct ConsListBuilder {
    pub(super) loop_body: SeqId,
    pub(super) iv: VarId,
    pub(super) acc: VarId,
    pub(super) limit: Operand,
    pub(super) cons_dst: VarId,
    /// If `iv` is initialized from a function parameter (lifted `loop go(i: 0, ...)`), its param index.
    pub(super) iv_init_param: Option<usize>,
    /// If `acc` is initialized from a function parameter (lifted `loop go(..., acc: [])`), its param index.
    pub(super) acc_init_param: Option<usize>,
    /// True when the fused array elements have `Repr::Ref` (sets `DESC_REF_ARRAY`).
    pub(super) elem_is_ref: bool,
}

// ---- Perceus RC descriptor constants & helpers (shared by AArch64 and x86_64) ----
pub(super) const DESC_REF_ARRAY: u64 = 1u64 << 63;
pub(super) const DESC_EXT: u64 = 1u64 << 62;
pub(super) const DESC_BIN_SHIFT: u32 = 56;
pub(super) const DESC_BIN_HUGE: u64 = 63;
pub(super) const DESC_MASK_BITS: u64 = (1u64 << 56) - 1;
pub(super) const RT_STATE_BINS_OFF: u32 = 32;
pub(super) const RT_STATE_LIVE_OFF: u32 = 8;
pub(super) const RT_STATE_EXIT_CODE_OFF: u32 = 16;
pub(super) const RT_STATE_INIT_SKIP: u32 = 4096;
pub(super) const SLAB_CHUNK_BYTES: u32 = 0x0020_0000; // 2 MiB
pub(super) const SERVER_SLAB_CHUNK_BYTES: u32 = 0x0040_0000; // 4 MiB

// Header `aux` tags (`[obj - 12]`, `u32`). Error enum objects use `enum_id + 1` (`1..0x8000_0000`).
pub(super) const AUX_INTERRUPTED: u32 = 0x8000_0002;
pub(super) const AUX_SELF_REFERENCE: u32 = 0x8000_0004;

// M7 runtime state offsets inside the zeroed 4 KiB `rt_state` header (`+256..+504`).
pub(super) const RT_STATE_DEFECT_OFF: u32 = 256;
pub(super) const RT_STATE_FAILURE_OFF: u32 = 264;
pub(super) const RT_STATE_SUSPENDING_OFF: u32 = 280;
pub(super) const RT_STATE_SUSP_HEAD_OFF: u32 = 288;
pub(super) const RT_STATE_SUSP_TAIL_OFF: u32 = 296;
pub(super) const RT_STATE_ROOT_OVER_OFF: u32 = 376;
pub(super) const RT_STATE_ROOT_MODE_OFF: u32 = 384;
pub(super) const RT_STATE_ROOT_VAL_OFF: u32 = 392;
pub(super) const RT_STATE_ARGC_OFF: u32 = 464;
pub(super) const RT_STATE_ARGV_OFF: u32 = 472;
pub(super) const RT_STATE_STDOUT_CLOSED_OFF: u32 = 480;
pub(super) const RT_STATE_STDERR_CLOSED_OFF: u32 = 488;
pub(super) const RT_STATE_CONSTS_OFF: u32 = 496;

/// Maps payload byte size to `(bin_idx, block_size)` for the 28 LIFO bins, or `None` for huge
/// OS-mapped allocations (`> 1 MiB`, `bin_idx = 63`).
pub(super) fn rc_size_class(payload_bytes: usize) -> Option<(u64, u32)> {
    let p = payload_bytes.max(16);
    let total = (16 + p + 15) & !15;
    if total <= 272 {
        Some((((total >> 4) - 2) as u64, total as u32))
    } else if total <= (1 << 20) {
        let pow = usize::BITS - (total - 1).leading_zeros();
        Some(((16 + (pow - 9)) as u64, 1u32 << pow))
    } else {
        None
    }
}

pub(super) fn operand_repr(f: &Function, op: &Operand) -> Repr {
    match op {
        Operand::Var(v) => f.vars[*v].repr,
        Operand::Const(Const::String(_)) => Repr::Ref,
        Operand::Const(
            Const::Int(_) | Const::Int64(_) | Const::Float(_) | Const::Bool(_) | Const::Unit,
        ) => Repr::I64,
    }
}

pub(super) fn array_elem_is_ref(core: &emela_core::Module, ty: emela_core::TypeId) -> bool {
    matches!(core.ty(ty), emela_core::Type::Array(elem) if emela_lir::repr_of(core, *elem) == Repr::Ref)
}

pub(super) fn compute_ref_mask_bits(
    f: &Function,
    first_slot: usize,
    args: &[Operand],
) -> Option<u64> {
    if first_slot + args.len() > 56 {
        return None;
    }
    let mut mask = 0u64;
    for (i, arg) in args.iter().enumerate() {
        if operand_repr(f, arg) == Repr::Ref {
            mask |= 1u64 << (first_slot + i);
        }
    }
    Some(mask)
}

pub(super) fn build_ext_mask_blob(f: &Function, first_slot: usize, args: &[Operand]) -> Vec<u8> {
    let total_slots = first_slot + args.len();
    let n_words = total_slots.div_ceil(64);
    let mut words = vec![0u64; n_words];
    for (i, arg) in args.iter().enumerate() {
        if operand_repr(f, arg) == Repr::Ref {
            let slot = first_slot + i;
            words[slot / 64] |= 1u64 << (slot % 64);
        }
    }
    let mut blob = Vec::with_capacity(8 + n_words * 8);
    blob.extend_from_slice(&(n_words as u64).to_le_bytes());
    for w in words {
        blob.extend_from_slice(&w.to_le_bytes());
    }
    blob
}

pub(super) fn compute_capture_mask_bits(
    f: &Function,
    first_slot: usize,
    captures: &[VarId],
) -> Option<u64> {
    if first_slot + captures.len() > 56 {
        return None;
    }
    let mut mask = 0u64;
    for (i, &cap) in captures.iter().enumerate() {
        if f.vars[cap].repr == Repr::Ref {
            mask |= 1u64 << (first_slot + i);
        }
    }
    Some(mask)
}

pub(super) fn build_ext_capture_mask_blob(
    f: &Function,
    first_slot: usize,
    captures: &[VarId],
) -> Vec<u8> {
    let total_slots = first_slot + captures.len();
    let n_words = total_slots.div_ceil(64);
    let mut words = vec![0u64; n_words];
    for (i, &cap) in captures.iter().enumerate() {
        if f.vars[cap].repr == Repr::Ref {
            let slot = first_slot + i;
            words[slot / 64] |= 1u64 << (slot % 64);
        }
    }
    let mut blob = Vec::with_capacity(8 + n_words * 8);
    blob.extend_from_slice(&(n_words as u64).to_le_bytes());
    for w in words {
        blob.extend_from_slice(&w.to_le_bytes());
    }
    blob
}

pub(super) fn seq_has_rc_ops(f: &Function, seq_id: SeqId) -> bool {
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Dup(_) | Stmt::Drop(_) => return true,
            Stmt::If { then, else_, .. } => {
                if seq_has_rc_ops(f, *then) || seq_has_rc_ops(f, *else_) {
                    return true;
                }
            }
            Stmt::Switch { cases, default, .. } => {
                if cases.iter().any(|c| seq_has_rc_ops(f, c.body))
                    || default.is_some_and(|d| seq_has_rc_ops(f, d))
                {
                    return true;
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                if seq_has_rc_ops(f, *body) {
                    return true;
                }
            }
            Stmt::Protect { body, cleanup, .. } => {
                if seq_has_rc_ops(f, *body) || seq_has_rc_ops(f, *cleanup) {
                    return true;
                }
            }
            Stmt::Let { .. } => {}
        }
    }
    false
}

/// Computes Warren's exact unsigned 32-bit magic multiplier `(m_u32, shift)` for signed 32-bit
/// division by constant `d >= 2`. For ALL `n: i32` (`i32::MIN..=i32::MAX`):
/// `let q = ((n as i64) * (m_u32 as i64)) >> (32 + shift);`
/// `n / d == (q as i32) + ((q as u64) >> 63) as i32`.
pub(super) fn magic_u32_for_signed_div32(d: i32) -> (u32, u32) {
    debug_assert!(d >= 2);
    let ad = d as u64;
    let two31: u64 = 1u64 << 31;
    let anc = two31 - 1 - (two31 % ad);
    let mut p: u32 = 31;
    let mut q1 = two31 / anc;
    let mut r1 = two31 - q1 * anc;
    let mut q2 = two31 / ad;
    let mut r2 = two31 - q2 * ad;
    loop {
        p += 1;
        q1 <<= 1;
        r1 <<= 1;
        if r1 >= anc {
            q1 += 1;
            r1 -= anc;
        }
        q2 <<= 1;
        r2 <<= 1;
        if r2 >= ad {
            q2 += 1;
            r2 -= ad;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    ((q2 + 1) as u32, p - 32)
}

/// Describes a counted `0 <= iv < limit` (+1) loop with internal `If`/`Switch` branches where
/// every `Term::Recur` increments `iv` by `+1` and loop-invariant arrays are read via `ArrayGetOr`.
pub(super) struct BranchingArrayLoop {
    pub(super) cmp_op: PrimOp,
    pub(super) cmp_ty: PrimTy,
    pub(super) cmp_args: Vec<Operand>,
    pub(super) if_dst: Option<VarId>,
    pub(super) cont_seq: SeqId,
    pub(super) exit_seq: SeqId,
    pub(super) continue_on_true: bool,
    pub(super) iv: VarId,
    pub(super) limit: Operand,
    pub(super) hoisted_arrays: Vec<VarId>,
}

/// Base-case expression eligible for zero-frame shrink-wrapped return before prologue.
pub(super) enum BaseExpr {
    Param(usize),
    Const(Const),
    ParamField { param_idx: usize, field_idx: usize },
}

/// Base-case guard shape for shrink-wrapped additive tail-recursion elimination.
pub(super) enum TailRecGuard {
    IfCmp {
        op: PrimOp,
        ty: PrimTy,
        args: Vec<Operand>,
        base_on_true: bool,
    },
    SwitchTag {
        param_idx: usize,
        rec_variant: u32,
    },
}

/// Pure single-parameter step expression used by 2-level associative double-spine TCO.
#[derive(Debug, Clone, Copy)]
pub(super) enum PureParamExpr {
    SubImm { is64: bool, imm: i32 },
    AddImm { is64: bool, imm: i32 },
    Field(usize),
}

/// Binary additive self-recursion (`prefix_add(p) + f(sub_arg(p)) + f(tail_arg(p))`, e.g. `fib`
/// and `sum_tree`) eligible for 2-level nested TCO loops + inline base-case short-circuiting.
#[derive(Debug, Clone, Copy)]
pub(super) struct DoubleAdditiveRec {
    pub(super) prefix_add: Option<PureParamExpr>,
    pub(super) sub_arg: PureParamExpr,
    pub(super) tail_arg: PureParamExpr,
}

fn extract_pure_param_expr(
    param: VarId,
    op: &Operand,
    defs: &FxHashMap<VarId, &Value>,
) -> Option<PureParamExpr> {
    let Operand::Var(v) = op else {
        return None;
    };
    let val = defs.get(v)?;
    match val {
        Value::Field { base, index, .. } if *base == param => Some(PureParamExpr::Field(*index)),
        Value::Prim {
            op: PrimOp::Sub,
            ty,
            args,
        } if matches!(
            ty,
            PrimTy::I32 | PrimTy::Pos | PrimTy::I64 | PrimTy::U32 | PrimTy::U64
        ) && args[0] == Operand::Var(param) =>
        {
            let k = match &args[1] {
                Operand::Const(Const::Int(i)) if (0..4096).contains(i) => *i,
                Operand::Const(Const::Int64(i)) if (0..4096).contains(i) => *i as i32,
                Operand::Var(_) | Operand::Const(_) => return None,
            };
            Some(PureParamExpr::SubImm {
                is64: matches!(ty, PrimTy::I64 | PrimTy::U64),
                imm: k,
            })
        }
        Value::Prim {
            op: PrimOp::Add,
            ty,
            args,
        } if matches!(
            ty,
            PrimTy::I32 | PrimTy::Pos | PrimTy::I64 | PrimTy::U32 | PrimTy::U64
        ) =>
        {
            let other = if args[0] == Operand::Var(param) {
                &args[1]
            } else if args[1] == Operand::Var(param) {
                &args[0]
            } else {
                return None;
            };
            let k = match other {
                Operand::Const(Const::Int(i)) if (0..4096).contains(i) => *i,
                Operand::Const(Const::Int64(i)) if (0..4096).contains(i) => *i as i32,
                Operand::Var(_) | Operand::Const(_) => return None,
            };
            Some(PureParamExpr::AddImm {
                is64: matches!(ty, PrimTy::I64 | PrimTy::U64),
                imm: k,
            })
        }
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
        | Value::Closure(_)
        | Value::MakeClosure { .. }
        | Value::EnvGet { .. }
        | Value::EvLookup { .. }
        | Value::EvExtend { .. }
        | Value::Handler { .. }
        | Value::Fiber { .. }
        | Value::IsError { .. }
        | Value::AsError { .. }
        | Value::Runtime { .. }
        | Value::Coerce(_) => None,
    }
}

/// Checks if a single-parameter `AdditiveTailRec` has the binary form
/// `f(p) = prefix_add(p) + f(sub_arg(p)) + f(tail_arg(p))` (e.g. `fib`, `sum_tree`).
pub(super) fn match_double_additive_rec(
    f: &Function,
    self_id: FnId,
    tco: &AdditiveTailRec,
) -> Option<DoubleAdditiveRec> {
    if f.params.len() != 1 || tco.tail_args.len() != 1 {
        return None;
    }
    let param = f.params[0];
    let mut defs: FxHashMap<VarId, &Value> = FxHashMap::default();
    let mut self_call: Option<(VarId, &Operand)> = None;

    for &sid in &tco.rec_prefix_stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                dst: Some(d),
                value:
                    Value::Call {
                        callee: Callee::Direct(target),
                        args,
                        on_fail: None,
                        ..
                    },
                on_suspend: None,
                ..
            } if *target == self_id && args.len() == 1 => {
                if self_call.is_some() {
                    return None;
                }
                self_call = Some((*d, &args[0]));
            }
            Stmt::Let {
                dst: Some(d),
                value:
                    v @ (Value::Field { .. }
                    | Value::Prim {
                        op: PrimOp::Add | PrimOp::Sub,
                        ..
                    }),
                on_suspend: None,
                ..
            } => {
                defs.insert(*d, v);
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
            Stmt::Let { .. }
            | Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Protect { .. } => return None,
        }
    }

    let (call_res, sub_op) = self_call?;
    let sub_arg = extract_pure_param_expr(param, sub_op, &defs)?;
    let tail_arg = extract_pure_param_expr(param, &tco.tail_args[0], &defs)?;

    let prefix_add = if tco.add_other == Operand::Var(call_res) {
        None
    } else if let Operand::Var(vs) = tco.add_other
        && let Some(Value::Prim {
            op: PrimOp::Add,
            ty,
            args,
        }) = defs.get(&vs)
        && *ty == tco.acc_ty
    {
        let other_op = if args[0] == Operand::Var(call_res) {
            &args[1]
        } else if args[1] == Operand::Var(call_res) {
            &args[0]
        } else {
            return None;
        };
        Some(extract_pure_param_expr(param, other_op, &defs)?)
    } else {
        return None;
    };

    Some(DoubleAdditiveRec {
        prefix_add,
        sub_arg,
        tail_arg,
    })
}

/// Describes a self-recursive function whose recursive arm ends in `other + self(tail_args)`
/// (e.g. `fib`, `sum_tree`, `list_sum`), eligible for shrink-wrapping + accumulator loop TCO.
pub(super) struct AdditiveTailRec {
    pub(super) guard: TailRecGuard,
    pub(super) base_expr: BaseExpr,
    pub(super) rec_prefix_stmts: Vec<emela_lir::StmtId>,
    pub(super) add_other: Operand,
    pub(super) acc_ty: PrimTy,
    pub(super) tail_args: Vec<Operand>,
}

/// Describes a canonical single-exit loop eligible for bottom-tested rotation and coalescing.
pub(super) struct CanonicalLoop {
    pub(super) cmp_op: PrimOp,
    pub(super) cmp_ty: PrimTy,
    pub(super) cmp_args: Vec<Operand>,
    pub(super) if_dst: Option<VarId>,
    pub(super) exit_seq: SeqId,
    pub(super) recur_seq: SeqId,
    pub(super) recur_args: Vec<Operand>,
    /// True when the loop continues on `cmp == true` (so exits on `cmp.invert()`).
    pub(super) continue_on_true: bool,
}

/// Describes a counted `0 <= iv < limit` (+1) loop whose body accesses loop-invariant arrays
/// either via `ArrayGetOr` or via nested `Array.get match` bounds-check `If`s (`ArraySize` +
/// `ArrayLoadUnchecked`), eligible for hoisted bounds checking + 4x unrolling.
pub(super) struct GuardedArrayLoop {
    pub(super) cmp_op: PrimOp,
    pub(super) cmp_ty: PrimTy,
    pub(super) cmp_args: Vec<Operand>,
    pub(super) if_dst: Option<VarId>,
    pub(super) exit_seq: SeqId,
    pub(super) continue_on_true: bool,
    pub(super) iv: VarId,
    pub(super) limit: Operand,
    pub(super) hoisted_arrays: Vec<VarId>,
    pub(super) fast_stmts: Vec<emela_lir::StmtId>,
    pub(super) recur_args: Vec<Operand>,
    /// True when the loop came from nested `Array.get match` guards (needs original `body` slow path).
    pub(super) has_nested_guards: bool,
}

/// Demand-driven flags controlling which string runtime helpers and Unicode tables are emitted.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct StringRuntimeNeeds {
    pub(super) string_length: bool,
    pub(super) string_chars: bool,
    pub(super) string_split: bool,
    pub(super) contains: bool,
    pub(super) starts_with: bool,
    pub(super) ends_with: bool,
    pub(super) string_trim: bool,
    pub(super) ascii_case: bool,
    pub(super) code_points: bool,
    pub(super) from_code_point: bool,
    pub(super) str_cmp: bool,
    pub(super) show_string: bool,
    pub(super) float_to_string: bool,
}

impl StringRuntimeNeeds {
    pub(super) fn str_find(self) -> bool {
        self.contains || self.string_split
    }

    pub(super) fn grapheme_tables(self) -> bool {
        self.string_length || self.string_chars
    }

    pub(super) fn utf8_next(self) -> bool {
        self.grapheme_tables() || self.string_trim || self.code_points
    }

    pub(super) fn str_from_slice(self) -> bool {
        self.string_chars || self.string_split || self.string_trim
    }

    pub(super) fn any(self) -> bool {
        self.string_length
            || self.string_chars
            || self.string_split
            || self.contains
            || self.starts_with
            || self.ends_with
            || self.string_trim
            || self.ascii_case
            || self.code_points
            || self.from_code_point
            || self.str_cmp
            || self.show_string
            || self.float_to_string
    }
}

/// Scans reachable function bodies in `m` to collect required string runtime helpers.
pub(super) fn collect_string_runtime_needs(m: &Module) -> StringRuntimeNeeds {
    fn walk_seq(f: &Function, seq_id: SeqId, needs: &mut StringRuntimeNeeds) {
        let seq = &f.seqs[seq_id];
        for &stmt_id in &seq.stmts {
            match &f.stmts[stmt_id] {
                Stmt::Let {
                    value, on_defect, ..
                } => {
                    match value {
                        Value::Builtin { op, .. } => match op {
                            Builtin::StringLength => needs.string_length = true,
                            Builtin::StringChars => needs.string_chars = true,
                            Builtin::StringSplit => {
                                needs.string_split = true;
                                needs.string_chars = true;
                            }
                            Builtin::StringContains => needs.contains = true,
                            Builtin::StringStartsWith => needs.starts_with = true,
                            Builtin::StringEndsWith => needs.ends_with = true,
                            Builtin::StringTrim => needs.string_trim = true,
                            Builtin::StringAsciiLower | Builtin::StringAsciiUpper => {
                                needs.ascii_case = true;
                            }
                            Builtin::StringCodePoints => needs.code_points = true,
                            Builtin::StringFromCodePoint => needs.from_code_point = true,
                            Builtin::FloatToString
                            | Builtin::FloatFloor
                            | Builtin::FloatCeil
                            | Builtin::FloatRound
                            | Builtin::FloatTruncate => needs.float_to_string = true,
                            Builtin::StringByteSize
                            | Builtin::StringAppend
                            | Builtin::StringJoin
                            | Builtin::ShowNested
                            | Builtin::ShowString
                            | Builtin::IntToString
                            | Builtin::IntParse
                            | Builtin::IntCheckedAdd
                            | Builtin::IntCheckedSub
                            | Builtin::Int64FromInt
                            | Builtin::Int64ToInt
                            | Builtin::Int64ToString
                            | Builtin::Int64CheckedAdd
                            | Builtin::Int64CheckedSub
                            | Builtin::UInt8FromInt
                            | Builtin::UInt8ToInt
                            | Builtin::UInt8FromIntBits
                            | Builtin::UInt8ToString
                            | Builtin::UInt8Parse
                            | Builtin::UInt8CheckedAdd
                            | Builtin::UInt8CheckedSub
                            | Builtin::UIntFromInt64
                            | Builtin::UIntToInt64
                            | Builtin::UIntFromIntBits
                            | Builtin::UIntToIntBits
                            | Builtin::UIntToString
                            | Builtin::UIntParse
                            | Builtin::UIntCheckedAdd
                            | Builtin::UIntCheckedSub
                            | Builtin::UInt64FromUInt
                            | Builtin::UInt64ToUInt
                            | Builtin::UInt64FromInt64
                            | Builtin::UInt64ToInt64
                            | Builtin::UInt64FromInt64Bits
                            | Builtin::UInt64ToInt64Bits
                            | Builtin::UInt64ToString
                            | Builtin::UInt64Parse
                            | Builtin::UInt64CheckedAdd
                            | Builtin::UInt64CheckedSub
                            | Builtin::IntBitAnd
                            | Builtin::UIntBitAnd
                            | Builtin::UInt8BitAnd
                            | Builtin::IntBitOr
                            | Builtin::UIntBitOr
                            | Builtin::UInt8BitOr
                            | Builtin::IntBitXor
                            | Builtin::UIntBitXor
                            | Builtin::UInt8BitXor
                            | Builtin::IntBitNot
                            | Builtin::UIntBitNot
                            | Builtin::UInt8BitNot
                            | Builtin::Int64BitAnd
                            | Builtin::UInt64BitAnd
                            | Builtin::Int64BitOr
                            | Builtin::UInt64BitOr
                            | Builtin::Int64BitXor
                            | Builtin::UInt64BitXor
                            | Builtin::Int64BitNot
                            | Builtin::UInt64BitNot
                            | Builtin::IntShiftLeft
                            | Builtin::IntShiftRight
                            | Builtin::IntShiftRightUnsigned
                            | Builtin::Int64ShiftLeft
                            | Builtin::Int64ShiftRight
                            | Builtin::Int64ShiftRightUnsigned
                            | Builtin::UInt8ShiftLeft
                            | Builtin::UInt8ShiftRight
                            | Builtin::UIntShiftLeft
                            | Builtin::UIntShiftRight
                            | Builtin::UInt64ShiftLeft
                            | Builtin::UInt64ShiftRight
                            | Builtin::FloatFromInt
                            | Builtin::FloatParse
                            | Builtin::ArrayFill
                            | Builtin::ArrayStoreUnchecked
                            | Builtin::ArrayFromList
                            | Builtin::ArrayToList
                            | Builtin::ArraySize
                            | Builtin::ArrayGet
                            | Builtin::ArrayGetOr
                            | Builtin::ArrayLoadUnchecked
                            | Builtin::ArraySet
                            | Builtin::ArraySlice
                            | Builtin::ArrayConcat
                            | Builtin::ArrayMapRange
                            | Builtin::BytesFromList
                            | Builtin::BytesToList
                            | Builtin::BytesSize
                            | Builtin::BytesGetOr
                            | Builtin::BytesGet
                            | Builtin::BytesSlice
                            | Builtin::BytesConcat
                            | Builtin::BytesEncodeUtf8
                            | Builtin::BytesDecodeValidUtf8
                            | Builtin::Panic
                            | Builtin::Todo
                            | Builtin::Dbg
                            | Builtin::Inspect
                            | Builtin::DebugPrint
                            | Builtin::AssertFail
                            | Builtin::CellNew
                            | Builtin::CellGet
                            | Builtin::CellSet => {}
                        },
                        Value::Prim { ty, .. } if *ty == PrimTy::String => {
                            needs.str_cmp = true;
                        }
                        Value::Runtime {
                            op: RuntimeOp::ShowString,
                            ..
                        } => {
                            needs.show_string = true;
                        }
                        Value::Const(_)
                        | Value::Prim { .. }
                        | Value::Call { .. }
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
                        | Value::Handler { .. }
                        | Value::Fiber { .. }
                        | Value::Runtime { .. }
                        | Value::Coerce(_)
                        | Value::IsError { .. }
                        | Value::AsError { .. } => {}
                    }
                    if let Some(d_seq) = on_defect {
                        walk_seq(f, *d_seq, needs);
                    }
                    if let Value::Call {
                        on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                        ..
                    }
                    | Value::Fiber {
                        on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                        ..
                    } = value
                    {
                        walk_seq(f, *body, needs);
                    }
                }
                Stmt::If { then, else_, .. } => {
                    walk_seq(f, *then, needs);
                    walk_seq(f, *else_, needs);
                }
                Stmt::Switch { cases, default, .. } => {
                    for c in cases {
                        walk_seq(f, c.body, needs);
                    }
                    if let Some(def) = default {
                        walk_seq(f, *def, needs);
                    }
                }
                Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                    walk_seq(f, *body, needs);
                }
                Stmt::Protect { body, cleanup, .. } => {
                    walk_seq(f, *body, needs);
                    walk_seq(f, *cleanup, needs);
                }
                Stmt::Dup(_) | Stmt::Drop(_) => {}
            }
        }
    }

    let mut needs = StringRuntimeNeeds::default();
    for (_, f) in m.functions.iter() {
        if let Some(body) = f.body {
            walk_seq(f, body, &mut needs);
        }
    }
    needs
}

/// Demand-driven flags controlling which numeric parsing runtime helpers are emitted.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct NumericRuntimeNeeds {
    pub(super) int_parse: bool,
    pub(super) uint_parse: bool,
    pub(super) float_parse: bool,
}

impl NumericRuntimeNeeds {
    #[allow(dead_code)]
    pub(super) fn any(&self) -> bool {
        self.int_parse || self.uint_parse || self.float_parse
    }
}

/// Demand-driven flags controlling host boundary, module `const`, and defect formatting helpers.
#[derive(Debug, Default, Clone)]
pub(super) struct HostRuntimeNeeds {
    pub(super) uses_args: bool,
    pub(super) uses_stdout: bool,
    pub(super) uses_stderr: bool,
    pub(super) const_indices: FxHashMap<FnId, usize>,
    pub(super) const_count: usize,
    pub(super) uses_shift_defect: bool,
    pub(super) uses_float_int_defect: bool,
}

impl HostRuntimeNeeds {
    #[allow(dead_code)]
    pub(super) fn needs_entry_init(&self) -> bool {
        self.uses_args || self.uses_stdout || self.uses_stderr
    }
}

pub(super) fn collect_numeric_runtime_needs(m: &Module) -> NumericRuntimeNeeds {
    fn walk_seq(f: &Function, seq_id: SeqId, needs: &mut NumericRuntimeNeeds) {
        let seq = &f.seqs[seq_id];
        for &sid in &seq.stmts {
            match &f.stmts[sid] {
                Stmt::Let {
                    value, on_defect, ..
                } => {
                    if let Value::Builtin { op, .. } = value {
                        match op {
                            Builtin::IntParse => needs.int_parse = true,
                            Builtin::UInt8Parse | Builtin::UIntParse | Builtin::UInt64Parse => {
                                needs.uint_parse = true;
                            }
                            Builtin::FloatParse => needs.float_parse = true,
                            Builtin::StringLength
                            | Builtin::StringByteSize
                            | Builtin::StringAppend
                            | Builtin::StringContains
                            | Builtin::StringStartsWith
                            | Builtin::StringEndsWith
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
                            | Builtin::IntToString
                            | Builtin::IntCheckedAdd
                            | Builtin::IntCheckedSub
                            | Builtin::IntBitAnd
                            | Builtin::IntBitOr
                            | Builtin::IntBitXor
                            | Builtin::IntBitNot
                            | Builtin::IntShiftLeft
                            | Builtin::IntShiftRight
                            | Builtin::IntShiftRightUnsigned
                            | Builtin::Int64FromInt
                            | Builtin::Int64ToString
                            | Builtin::Int64ToInt
                            | Builtin::Int64BitAnd
                            | Builtin::Int64BitOr
                            | Builtin::Int64BitXor
                            | Builtin::Int64BitNot
                            | Builtin::Int64ShiftLeft
                            | Builtin::Int64ShiftRight
                            | Builtin::Int64ShiftRightUnsigned
                            | Builtin::Int64CheckedAdd
                            | Builtin::Int64CheckedSub
                            | Builtin::UInt8ToInt
                            | Builtin::UInt8FromInt
                            | Builtin::UInt8FromIntBits
                            | Builtin::UInt8ToString
                            | Builtin::UInt8CheckedAdd
                            | Builtin::UInt8CheckedSub
                            | Builtin::UInt8BitAnd
                            | Builtin::UInt8BitOr
                            | Builtin::UInt8BitXor
                            | Builtin::UInt8BitNot
                            | Builtin::UInt8ShiftLeft
                            | Builtin::UInt8ShiftRight
                            | Builtin::UIntToInt64
                            | Builtin::UIntFromInt64
                            | Builtin::UIntFromIntBits
                            | Builtin::UIntToIntBits
                            | Builtin::UIntToString
                            | Builtin::UIntCheckedAdd
                            | Builtin::UIntCheckedSub
                            | Builtin::UIntBitAnd
                            | Builtin::UIntBitOr
                            | Builtin::UIntBitXor
                            | Builtin::UIntBitNot
                            | Builtin::UIntShiftLeft
                            | Builtin::UIntShiftRight
                            | Builtin::UInt64FromUInt
                            | Builtin::UInt64ToUInt
                            | Builtin::UInt64FromInt64
                            | Builtin::UInt64ToInt64
                            | Builtin::UInt64FromInt64Bits
                            | Builtin::UInt64ToInt64Bits
                            | Builtin::UInt64ToString
                            | Builtin::UInt64CheckedAdd
                            | Builtin::UInt64CheckedSub
                            | Builtin::UInt64BitAnd
                            | Builtin::UInt64BitOr
                            | Builtin::UInt64BitXor
                            | Builtin::UInt64BitNot
                            | Builtin::UInt64ShiftLeft
                            | Builtin::UInt64ShiftRight
                            | Builtin::FloatToString
                            | Builtin::FloatFromInt
                            | Builtin::FloatFloor
                            | Builtin::FloatCeil
                            | Builtin::FloatRound
                            | Builtin::FloatTruncate
                            | Builtin::BytesFromList
                            | Builtin::BytesToList
                            | Builtin::BytesSize
                            | Builtin::BytesGetOr
                            | Builtin::BytesGet
                            | Builtin::BytesSlice
                            | Builtin::BytesConcat
                            | Builtin::BytesEncodeUtf8
                            | Builtin::BytesDecodeValidUtf8
                            | Builtin::ArrayFill
                            | Builtin::ArrayStoreUnchecked
                            | Builtin::ArrayFromList
                            | Builtin::ArrayToList
                            | Builtin::ArraySize
                            | Builtin::ArrayGet
                            | Builtin::ArrayGetOr
                            | Builtin::ArrayLoadUnchecked
                            | Builtin::ArraySet
                            | Builtin::ArraySlice
                            | Builtin::ArrayConcat
                            | Builtin::ArrayMapRange
                            | Builtin::Panic
                            | Builtin::Todo
                            | Builtin::Dbg
                            | Builtin::Inspect
                            | Builtin::DebugPrint
                            | Builtin::AssertFail
                            | Builtin::CellNew
                            | Builtin::CellGet
                            | Builtin::CellSet => {}
                        }
                    }
                    if let Value::Call {
                        on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                        ..
                    }
                    | Value::Fiber {
                        on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                        ..
                    } = value
                    {
                        walk_seq(f, *body, needs);
                    }
                    if let Some(d) = on_defect {
                        walk_seq(f, *d, needs);
                    }
                }
                Stmt::If { then, else_, .. } => {
                    walk_seq(f, *then, needs);
                    walk_seq(f, *else_, needs);
                }
                Stmt::Switch { cases, default, .. } => {
                    for c in cases {
                        walk_seq(f, c.body, needs);
                    }
                    if let Some(d) = default {
                        walk_seq(f, *d, needs);
                    }
                }
                Stmt::Loop { body, .. } | Stmt::Block { body, .. } => walk_seq(f, *body, needs),
                Stmt::Protect { body, cleanup, .. } => {
                    walk_seq(f, *body, needs);
                    walk_seq(f, *cleanup, needs);
                }
                Stmt::Dup(_) | Stmt::Drop(_) => {}
            }
        }
    }
    let mut needs = NumericRuntimeNeeds::default();
    for (_, f) in m.functions.iter() {
        if let Some(body) = f.body {
            walk_seq(f, body, &mut needs);
        }
    }
    needs
}

pub(super) fn collect_host_runtime_needs(m: &Module) -> HostRuntimeNeeds {
    fn walk_seq(f: &Function, seq_id: SeqId, needs: &mut HostRuntimeNeeds) {
        let seq = &f.seqs[seq_id];
        for &sid in &seq.stmts {
            match &f.stmts[sid] {
                Stmt::Let {
                    value, on_defect, ..
                } => {
                    if let Value::Builtin { op, .. } = value {
                        match op {
                            Builtin::IntShiftLeft
                            | Builtin::IntShiftRight
                            | Builtin::IntShiftRightUnsigned
                            | Builtin::Int64ShiftLeft
                            | Builtin::Int64ShiftRight
                            | Builtin::Int64ShiftRightUnsigned
                            | Builtin::UInt8ShiftLeft
                            | Builtin::UInt8ShiftRight
                            | Builtin::UIntShiftLeft
                            | Builtin::UIntShiftRight
                            | Builtin::UInt64ShiftLeft
                            | Builtin::UInt64ShiftRight => needs.uses_shift_defect = true,
                            Builtin::FloatFloor
                            | Builtin::FloatCeil
                            | Builtin::FloatRound
                            | Builtin::FloatTruncate => needs.uses_float_int_defect = true,
                            Builtin::StringLength
                            | Builtin::StringByteSize
                            | Builtin::StringAppend
                            | Builtin::StringContains
                            | Builtin::StringStartsWith
                            | Builtin::StringEndsWith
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
                            | Builtin::IntToString
                            | Builtin::IntParse
                            | Builtin::IntCheckedAdd
                            | Builtin::IntCheckedSub
                            | Builtin::IntBitAnd
                            | Builtin::IntBitOr
                            | Builtin::IntBitXor
                            | Builtin::IntBitNot
                            | Builtin::Int64FromInt
                            | Builtin::Int64ToString
                            | Builtin::Int64ToInt
                            | Builtin::Int64BitAnd
                            | Builtin::Int64BitOr
                            | Builtin::Int64BitXor
                            | Builtin::Int64BitNot
                            | Builtin::Int64CheckedAdd
                            | Builtin::Int64CheckedSub
                            | Builtin::UInt8ToInt
                            | Builtin::UInt8FromInt
                            | Builtin::UInt8FromIntBits
                            | Builtin::UInt8ToString
                            | Builtin::UInt8Parse
                            | Builtin::UInt8CheckedAdd
                            | Builtin::UInt8CheckedSub
                            | Builtin::UInt8BitAnd
                            | Builtin::UInt8BitOr
                            | Builtin::UInt8BitXor
                            | Builtin::UInt8BitNot
                            | Builtin::UIntToInt64
                            | Builtin::UIntFromInt64
                            | Builtin::UIntFromIntBits
                            | Builtin::UIntToIntBits
                            | Builtin::UIntToString
                            | Builtin::UIntParse
                            | Builtin::UIntCheckedAdd
                            | Builtin::UIntCheckedSub
                            | Builtin::UIntBitAnd
                            | Builtin::UIntBitOr
                            | Builtin::UIntBitXor
                            | Builtin::UIntBitNot
                            | Builtin::UInt64FromUInt
                            | Builtin::UInt64ToUInt
                            | Builtin::UInt64FromInt64
                            | Builtin::UInt64ToInt64
                            | Builtin::UInt64FromInt64Bits
                            | Builtin::UInt64ToInt64Bits
                            | Builtin::UInt64ToString
                            | Builtin::UInt64Parse
                            | Builtin::UInt64CheckedAdd
                            | Builtin::UInt64CheckedSub
                            | Builtin::UInt64BitAnd
                            | Builtin::UInt64BitOr
                            | Builtin::UInt64BitXor
                            | Builtin::UInt64BitNot
                            | Builtin::FloatToString
                            | Builtin::FloatFromInt
                            | Builtin::FloatParse
                            | Builtin::BytesFromList
                            | Builtin::BytesToList
                            | Builtin::BytesSize
                            | Builtin::BytesGetOr
                            | Builtin::BytesGet
                            | Builtin::BytesSlice
                            | Builtin::BytesConcat
                            | Builtin::BytesEncodeUtf8
                            | Builtin::BytesDecodeValidUtf8
                            | Builtin::ArrayFill
                            | Builtin::ArrayStoreUnchecked
                            | Builtin::ArrayFromList
                            | Builtin::ArrayToList
                            | Builtin::ArraySize
                            | Builtin::ArrayGet
                            | Builtin::ArrayGetOr
                            | Builtin::ArrayLoadUnchecked
                            | Builtin::ArraySet
                            | Builtin::ArraySlice
                            | Builtin::ArrayConcat
                            | Builtin::ArrayMapRange
                            | Builtin::Dbg
                            | Builtin::Inspect
                            | Builtin::DebugPrint
                            | Builtin::CellNew
                            | Builtin::CellGet
                            | Builtin::CellSet => {}
                            Builtin::Panic | Builtin::Todo | Builtin::AssertFail => {
                                needs.uses_stderr = true;
                            }
                        }
                    }
                    if matches!(
                        value,
                        Value::Runtime {
                            op: RuntimeOp::DebugPrint,
                            ..
                        }
                    ) {
                        needs.uses_stderr = true;
                    }
                    if let Value::Call {
                        on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                        ..
                    }
                    | Value::Fiber {
                        on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                        ..
                    } = value
                    {
                        walk_seq(f, *body, needs);
                    }
                    if let Some(d) = on_defect {
                        walk_seq(f, *d, needs);
                    }
                }
                Stmt::If { then, else_, .. } => {
                    walk_seq(f, *then, needs);
                    walk_seq(f, *else_, needs);
                }
                Stmt::Switch { cases, default, .. } => {
                    for c in cases {
                        walk_seq(f, c.body, needs);
                    }
                    if let Some(d) = default {
                        walk_seq(f, *d, needs);
                    }
                }
                Stmt::Loop { body, .. } | Stmt::Block { body, .. } => walk_seq(f, *body, needs),
                Stmt::Protect { body, cleanup, .. } => {
                    walk_seq(f, *body, needs);
                    walk_seq(f, *cleanup, needs);
                }
                Stmt::Dup(_) | Stmt::Drop(_) => {}
            }
        }
    }
    let mut needs = HostRuntimeNeeds::default();
    for (id, f) in m.functions.iter() {
        if f.external.is_some() {
            match f.name.as_str() {
                "Std.Process.arg_count" | "Std.Process.arg_at" => needs.uses_args = true,
                "Std.Process.write_stdout" | "Std.Console.console_log" => needs.uses_stdout = true,
                "Std.Process.write_stderr" | "Std.Console.console_error" => {
                    needs.uses_stderr = true;
                }
                _ => {}
            }
        }
        if f.fails {
            needs.uses_stderr = true;
        }
        if f.constant {
            let idx = needs.const_count;
            needs.const_indices.insert(id, idx);
            needs.const_count += 1;
        }
        if let Some(body) = f.body {
            walk_seq(f, body, &mut needs);
        }
    }
    needs
}

/// Demand-driven flags controlling which `Std.Bytes` runtime helpers are emitted.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct BytesRuntimeNeeds {
    pub(super) from_list: bool,
    pub(super) to_list: bool,
    pub(super) get: bool,
    pub(super) slice: bool,
    pub(super) concat: bool,
}

/// Demand-driven flags controlling which M7 runtime helpers are emitted.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct EffectRuntimeNeeds {
    pub(super) scheduler: Option<[FnId; 10]>,
    pub(super) needs_rt_state: bool,
    pub(super) needs_effects_runtime: bool,
    pub(super) needs_fiber_runtime: bool,
    pub(super) needs_ev_helpers: bool,
    pub(super) needs_defect_resume: bool,
}

pub(super) fn is_machine(f: &Function) -> bool {
    f.suspends
        && f.body.is_some()
        && f.stmts.iter().any(|(_, s)| {
            matches!(
                s,
                Stmt::Let {
                    on_suspend: Some(_),
                    ..
                }
            )
        })
}

pub(super) fn stmt_has_control_edges(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let {
            value,
            on_defect,
            on_suspend,
            ..
        } => {
            on_defect.is_some()
                || on_suspend.is_some()
                || matches!(
                    value,
                    Value::Call {
                        on_fail: Some(_),
                        ..
                    } | Value::Fiber {
                        on_fail: Some(_),
                        ..
                    }
                )
        }
        Stmt::If { .. }
        | Stmt::Switch { .. }
        | Stmt::Loop { .. }
        | Stmt::Block { .. }
        | Stmt::Protect { .. }
        | Stmt::Dup(_)
        | Stmt::Drop(_) => false,
    }
}

pub(super) fn seq_has_control_edges(f: &Function, seq_id: SeqId) -> bool {
    let seq = &f.seqs[seq_id];
    if matches!(seq.term, Term::Fail(_) | Term::Unwind) {
        return true;
    }
    for &sid in &seq.stmts {
        let s = &f.stmts[sid];
        if stmt_has_control_edges(s) {
            return true;
        }
        match s {
            Stmt::If { then, else_, .. } => {
                if seq_has_control_edges(f, *then) || seq_has_control_edges(f, *else_) {
                    return true;
                }
            }
            Stmt::Switch { cases, default, .. } => {
                if cases.iter().any(|c| seq_has_control_edges(f, c.body))
                    || default.is_some_and(|d| seq_has_control_edges(f, d))
                {
                    return true;
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                if seq_has_control_edges(f, *body) {
                    return true;
                }
            }
            Stmt::Protect { body, cleanup, .. } => {
                if seq_has_control_edges(f, *body) || seq_has_control_edges(f, *cleanup) {
                    return true;
                }
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
    false
}

pub(super) fn collect_bytes_runtime_needs(m: &Module) -> BytesRuntimeNeeds {
    fn walk_seq(f: &Function, seq_id: SeqId, needs: &mut BytesRuntimeNeeds) {
        let seq = &f.seqs[seq_id];
        for &sid in &seq.stmts {
            match &f.stmts[sid] {
                Stmt::Let {
                    value, on_defect, ..
                } => {
                    if let Value::Builtin { op, .. } = value {
                        match op {
                            Builtin::BytesFromList => needs.from_list = true,
                            Builtin::BytesToList => needs.to_list = true,
                            Builtin::BytesGet => needs.get = true,
                            Builtin::BytesGetOr => {}
                            Builtin::BytesSlice => needs.slice = true,
                            Builtin::BytesConcat => needs.concat = true,
                            Builtin::BytesSize
                            | Builtin::BytesEncodeUtf8
                            | Builtin::BytesDecodeValidUtf8
                            | Builtin::StringLength
                            | Builtin::StringByteSize
                            | Builtin::StringAppend
                            | Builtin::StringContains
                            | Builtin::StringStartsWith
                            | Builtin::StringEndsWith
                            | Builtin::StringChars
                            | Builtin::StringSplit
                            | Builtin::StringJoin
                            | Builtin::StringTrim
                            | Builtin::StringCodePoints
                            | Builtin::StringFromCodePoint
                            | Builtin::StringAsciiLower
                            | Builtin::StringAsciiUpper
                            | Builtin::ArrayFill
                            | Builtin::ArrayStoreUnchecked
                            | Builtin::ArrayFromList
                            | Builtin::ArrayToList
                            | Builtin::ArraySize
                            | Builtin::ArrayGet
                            | Builtin::ArrayGetOr
                            | Builtin::ArrayLoadUnchecked
                            | Builtin::ArraySet
                            | Builtin::ArraySlice
                            | Builtin::ArrayConcat
                            | Builtin::ArrayMapRange
                            | Builtin::IntToString
                            | Builtin::IntParse
                            | Builtin::IntCheckedAdd
                            | Builtin::IntCheckedSub
                            | Builtin::IntBitAnd
                            | Builtin::IntBitOr
                            | Builtin::IntBitXor
                            | Builtin::IntBitNot
                            | Builtin::IntShiftLeft
                            | Builtin::IntShiftRight
                            | Builtin::IntShiftRightUnsigned
                            | Builtin::Int64FromInt
                            | Builtin::Int64ToInt
                            | Builtin::Int64ToString
                            | Builtin::Int64CheckedAdd
                            | Builtin::Int64CheckedSub
                            | Builtin::Int64BitAnd
                            | Builtin::Int64BitOr
                            | Builtin::Int64BitXor
                            | Builtin::Int64BitNot
                            | Builtin::Int64ShiftLeft
                            | Builtin::Int64ShiftRight
                            | Builtin::Int64ShiftRightUnsigned
                            | Builtin::UInt8ToInt
                            | Builtin::UInt8FromInt
                            | Builtin::UInt8FromIntBits
                            | Builtin::UInt8ToString
                            | Builtin::UInt8Parse
                            | Builtin::UInt8CheckedAdd
                            | Builtin::UInt8CheckedSub
                            | Builtin::UInt8BitAnd
                            | Builtin::UInt8BitOr
                            | Builtin::UInt8BitXor
                            | Builtin::UInt8BitNot
                            | Builtin::UInt8ShiftLeft
                            | Builtin::UInt8ShiftRight
                            | Builtin::UIntToInt64
                            | Builtin::UIntFromInt64
                            | Builtin::UIntFromIntBits
                            | Builtin::UIntToIntBits
                            | Builtin::UIntToString
                            | Builtin::UIntParse
                            | Builtin::UIntCheckedAdd
                            | Builtin::UIntCheckedSub
                            | Builtin::UIntBitAnd
                            | Builtin::UIntBitOr
                            | Builtin::UIntBitXor
                            | Builtin::UIntBitNot
                            | Builtin::UIntShiftLeft
                            | Builtin::UIntShiftRight
                            | Builtin::UInt64FromUInt
                            | Builtin::UInt64ToUInt
                            | Builtin::UInt64FromInt64
                            | Builtin::UInt64ToInt64
                            | Builtin::UInt64FromInt64Bits
                            | Builtin::UInt64ToInt64Bits
                            | Builtin::UInt64ToString
                            | Builtin::UInt64Parse
                            | Builtin::UInt64CheckedAdd
                            | Builtin::UInt64CheckedSub
                            | Builtin::UInt64BitAnd
                            | Builtin::UInt64BitOr
                            | Builtin::UInt64BitXor
                            | Builtin::UInt64BitNot
                            | Builtin::UInt64ShiftLeft
                            | Builtin::UInt64ShiftRight
                            | Builtin::FloatToString
                            | Builtin::FloatFromInt
                            | Builtin::FloatFloor
                            | Builtin::FloatCeil
                            | Builtin::FloatRound
                            | Builtin::FloatTruncate
                            | Builtin::FloatParse
                            | Builtin::Panic
                            | Builtin::Todo
                            | Builtin::AssertFail
                            | Builtin::Dbg
                            | Builtin::Inspect
                            | Builtin::CellNew
                            | Builtin::CellGet
                            | Builtin::CellSet
                            | Builtin::ShowNested
                            | Builtin::ShowString
                            | Builtin::DebugPrint => {}
                        }
                    }
                    if let Some(d_seq) = on_defect {
                        walk_seq(f, *d_seq, needs);
                    }
                    if let Value::Call {
                        on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                        ..
                    }
                    | Value::Fiber {
                        on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                        ..
                    } = value
                    {
                        walk_seq(f, *body, needs);
                    }
                }
                Stmt::If { then, else_, .. } => {
                    walk_seq(f, *then, needs);
                    walk_seq(f, *else_, needs);
                }
                Stmt::Switch { cases, default, .. } => {
                    for c in cases {
                        walk_seq(f, c.body, needs);
                    }
                    if let Some(d) = default {
                        walk_seq(f, *d, needs);
                    }
                }
                Stmt::Loop { body, .. } | Stmt::Block { body, .. } => walk_seq(f, *body, needs),
                Stmt::Protect { body, cleanup, .. } => {
                    walk_seq(f, *body, needs);
                    walk_seq(f, *cleanup, needs);
                }
                Stmt::Dup(_) | Stmt::Drop(_) => {}
            }
        }
    }
    let mut needs = BytesRuntimeNeeds::default();
    for (_, f) in m.functions.iter() {
        if let Some(body) = f.body {
            walk_seq(f, body, &mut needs);
        }
    }
    needs
}

pub(super) fn collect_effect_runtime_needs(m: &Module) -> EffectRuntimeNeeds {
    fn walk_seq(f: &Function, seq_id: SeqId, needs: &mut EffectRuntimeNeeds) {
        let seq = &f.seqs[seq_id];
        if matches!(seq.term, Term::Fail(_) | Term::Unwind) {
            needs.needs_rt_state = true;
        }
        for &sid in &seq.stmts {
            match &f.stmts[sid] {
                Stmt::Let {
                    value,
                    on_defect,
                    on_suspend,
                    ..
                } => {
                    if on_defect.is_some() {
                        needs.needs_rt_state = true;
                    }
                    if on_suspend.is_some() {
                        needs.needs_rt_state = true;
                        needs.needs_effects_runtime = true;
                    }
                    match value {
                        Value::Call {
                            callee, on_fail, ..
                        } => {
                            if on_fail.is_some() {
                                needs.needs_rt_state = true;
                            }
                            if matches!(callee, Callee::Op { .. }) {
                                needs.needs_rt_state = true;
                                needs.needs_effects_runtime = true;
                            }
                            if let Some(emela_lir::OnFail::Handle { body, .. }) = on_fail {
                                walk_seq(f, *body, needs);
                            }
                        }
                        Value::Fiber { on_fail, .. } => {
                            needs.needs_rt_state = true;
                            needs.needs_effects_runtime = true;
                            needs.needs_fiber_runtime = true;
                            if let Some(emela_lir::OnFail::Handle { body, .. }) = on_fail {
                                walk_seq(f, *body, needs);
                            }
                        }
                        Value::Handler { .. } => {
                            needs.needs_rt_state = true;
                            needs.needs_effects_runtime = true;
                        }
                        Value::EvExtend { base, bindings } => {
                            if base.is_some() || !bindings.is_empty() {
                                needs.needs_rt_state = true;
                                needs.needs_ev_helpers = true;
                            }
                        }
                        Value::EvLookup { .. } => {
                            needs.needs_rt_state = true;
                            needs.needs_ev_helpers = true;
                        }
                        Value::IsError { .. } | Value::AsError { .. } => {
                            needs.needs_rt_state = true;
                        }
                        Value::Runtime { op, .. } => match op {
                            RuntimeOp::Defect
                            | RuntimeOp::DefectAt
                            | RuntimeOp::DefectTake
                            | RuntimeOp::Release => needs.needs_rt_state = true,
                            RuntimeOp::ArrayNew | RuntimeOp::ArrayOwn => {}
                            RuntimeOp::ReleaseRaised
                            | RuntimeOp::ReleaseFailed
                            | RuntimeOp::Released => {
                                needs.needs_rt_state = true;
                                needs.needs_defect_resume = true;
                            }
                            RuntimeOp::DefectResume => {
                                needs.needs_rt_state = true;
                                needs.needs_defect_resume = true;
                            }
                            RuntimeOp::Hold | RuntimeOp::Unhold | RuntimeOp::Point => {
                                needs.needs_rt_state = true;
                                needs.needs_effects_runtime = true;
                            }
                            RuntimeOp::ShowString | RuntimeOp::Concat | RuntimeOp::DebugPrint => {}
                        },
                        Value::Builtin { op, .. } => match op {
                            Builtin::Panic
                            | Builtin::Todo
                            | Builtin::AssertFail
                            | Builtin::ArraySet
                            | Builtin::FloatFloor
                            | Builtin::FloatCeil
                            | Builtin::FloatRound
                            | Builtin::FloatTruncate
                            | Builtin::IntShiftLeft
                            | Builtin::IntShiftRight
                            | Builtin::IntShiftRightUnsigned
                            | Builtin::Int64ShiftLeft
                            | Builtin::Int64ShiftRight
                            | Builtin::Int64ShiftRightUnsigned
                            | Builtin::UInt8ShiftLeft
                            | Builtin::UInt8ShiftRight
                            | Builtin::UIntShiftLeft
                            | Builtin::UIntShiftRight
                            | Builtin::UInt64ShiftLeft
                            | Builtin::UInt64ShiftRight => needs.needs_rt_state = true,
                            Builtin::StringLength
                            | Builtin::StringByteSize
                            | Builtin::StringAppend
                            | Builtin::StringContains
                            | Builtin::StringStartsWith
                            | Builtin::StringEndsWith
                            | Builtin::StringChars
                            | Builtin::StringSplit
                            | Builtin::StringJoin
                            | Builtin::StringTrim
                            | Builtin::StringCodePoints
                            | Builtin::StringFromCodePoint
                            | Builtin::StringAsciiLower
                            | Builtin::StringAsciiUpper
                            | Builtin::ArrayFill
                            | Builtin::ArrayStoreUnchecked
                            | Builtin::ArrayFromList
                            | Builtin::ArrayToList
                            | Builtin::ArraySize
                            | Builtin::ArrayGet
                            | Builtin::ArrayGetOr
                            | Builtin::ArrayLoadUnchecked
                            | Builtin::ArraySlice
                            | Builtin::ArrayConcat
                            | Builtin::ArrayMapRange
                            | Builtin::BytesFromList
                            | Builtin::BytesToList
                            | Builtin::BytesSize
                            | Builtin::BytesGetOr
                            | Builtin::BytesGet
                            | Builtin::BytesSlice
                            | Builtin::BytesConcat
                            | Builtin::BytesEncodeUtf8
                            | Builtin::BytesDecodeValidUtf8
                            | Builtin::IntToString
                            | Builtin::IntParse
                            | Builtin::IntCheckedAdd
                            | Builtin::IntCheckedSub
                            | Builtin::IntBitAnd
                            | Builtin::IntBitOr
                            | Builtin::IntBitXor
                            | Builtin::IntBitNot
                            | Builtin::Int64FromInt
                            | Builtin::Int64ToInt
                            | Builtin::Int64ToString
                            | Builtin::Int64CheckedAdd
                            | Builtin::Int64CheckedSub
                            | Builtin::Int64BitAnd
                            | Builtin::Int64BitOr
                            | Builtin::Int64BitXor
                            | Builtin::Int64BitNot
                            | Builtin::UInt8ToInt
                            | Builtin::UInt8FromInt
                            | Builtin::UInt8FromIntBits
                            | Builtin::UInt8ToString
                            | Builtin::UInt8Parse
                            | Builtin::UInt8CheckedAdd
                            | Builtin::UInt8CheckedSub
                            | Builtin::UInt8BitAnd
                            | Builtin::UInt8BitOr
                            | Builtin::UInt8BitXor
                            | Builtin::UInt8BitNot
                            | Builtin::UIntToInt64
                            | Builtin::UIntFromInt64
                            | Builtin::UIntFromIntBits
                            | Builtin::UIntToIntBits
                            | Builtin::UIntToString
                            | Builtin::UIntParse
                            | Builtin::UIntCheckedAdd
                            | Builtin::UIntCheckedSub
                            | Builtin::UIntBitAnd
                            | Builtin::UIntBitOr
                            | Builtin::UIntBitXor
                            | Builtin::UIntBitNot
                            | Builtin::UInt64FromUInt
                            | Builtin::UInt64ToUInt
                            | Builtin::UInt64FromInt64
                            | Builtin::UInt64ToInt64
                            | Builtin::UInt64FromInt64Bits
                            | Builtin::UInt64ToInt64Bits
                            | Builtin::UInt64ToString
                            | Builtin::UInt64Parse
                            | Builtin::UInt64CheckedAdd
                            | Builtin::UInt64CheckedSub
                            | Builtin::UInt64BitAnd
                            | Builtin::UInt64BitOr
                            | Builtin::UInt64BitXor
                            | Builtin::UInt64BitNot
                            | Builtin::FloatToString
                            | Builtin::FloatFromInt
                            | Builtin::FloatParse
                            | Builtin::Dbg
                            | Builtin::Inspect
                            | Builtin::CellNew
                            | Builtin::CellGet
                            | Builtin::CellSet
                            | Builtin::ShowNested
                            | Builtin::ShowString
                            | Builtin::DebugPrint => {}
                        },
                        Value::Const(_)
                        | Value::Prim { .. }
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
                        | Value::Coerce(_) => {}
                    }
                    if let Some(d_seq) = on_defect {
                        walk_seq(f, *d_seq, needs);
                    }
                }
                Stmt::If { then, else_, .. } => {
                    walk_seq(f, *then, needs);
                    walk_seq(f, *else_, needs);
                }
                Stmt::Switch { cases, default, .. } => {
                    for c in cases {
                        walk_seq(f, c.body, needs);
                    }
                    if let Some(d) = default {
                        walk_seq(f, *d, needs);
                    }
                }
                Stmt::Loop { body, .. } | Stmt::Block { body, .. } => walk_seq(f, *body, needs),
                Stmt::Protect { body, cleanup, .. } => {
                    walk_seq(f, *body, needs);
                    walk_seq(f, *cleanup, needs);
                }
                Stmt::Dup(_) | Stmt::Drop(_) => {}
            }
        }
    }
    let mut needs = EffectRuntimeNeeds::default();
    for (_, f) in m.functions.iter() {
        if f.suspends {
            needs.needs_rt_state = true;
            needs.needs_effects_runtime = true;
        }
        if f.fails || f.constant {
            needs.needs_rt_state = true;
        }
        if f.external.is_some()
            && matches!(
                f.name.as_str(),
                "Std.Process.set_exit_code"
                    | "Std.Process.arg_count"
                    | "Std.Process.arg_at"
                    | "Std.Process.write_stdout"
                    | "Std.Process.write_stderr"
                    | "Std.Console.console_log"
                    | "Std.Console.console_error"
            )
        {
            needs.needs_rt_state = true;
        }
        if let Some(body) = f.body {
            walk_seq(f, body, &mut needs);
        }
    }
    needs
}

/// Returns true if any reachable function contains `PrimOp::Rem` on `PrimTy::F64`.
pub(super) fn module_uses_fmod(m: &Module) -> bool {
    fn walk_seq(f: &Function, seq_id: SeqId) -> bool {
        let seq = &f.seqs[seq_id];
        for &sid in &seq.stmts {
            match &f.stmts[sid] {
                Stmt::Let {
                    value, on_defect, ..
                } => {
                    if matches!(
                        value,
                        Value::Prim {
                            op: PrimOp::Rem,
                            ty: PrimTy::F64,
                            ..
                        }
                    ) {
                        return true;
                    }
                    if let Value::Call {
                        on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                        ..
                    }
                    | Value::Fiber {
                        on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                        ..
                    } = value
                        && walk_seq(f, *body)
                    {
                        return true;
                    }
                    if let Some(d) = on_defect
                        && walk_seq(f, *d)
                    {
                        return true;
                    }
                }
                Stmt::If { then, else_, .. } => {
                    if walk_seq(f, *then) || walk_seq(f, *else_) {
                        return true;
                    }
                }
                Stmt::Switch { cases, default, .. } => {
                    if cases.iter().any(|c| walk_seq(f, c.body))
                        || default.is_some_and(|d| walk_seq(f, d))
                    {
                        return true;
                    }
                }
                Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                    if walk_seq(f, *body) {
                        return true;
                    }
                }
                Stmt::Protect { body, cleanup, .. } => {
                    if walk_seq(f, *body) || walk_seq(f, *cleanup) {
                        return true;
                    }
                }
                Stmt::Dup(_) | Stmt::Drop(_) => {}
            }
        }
        false
    }
    m.functions
        .iter()
        .any(|(_, f)| f.body.is_some_and(|body| walk_seq(f, body)))
}

pub(super) fn fn_has_calls(f: &Function, seq_id: SeqId) -> bool {
    let seq = &f.seqs[seq_id];
    for &stmt_id in &seq.stmts {
        match &f.stmts[stmt_id] {
            Stmt::Let {
                dst,
                value,
                on_defect,
                on_suspend,
            } => {
                if on_defect.is_some() || on_suspend.is_some() {
                    return true;
                }
                match value {
                    Value::Call { .. }
                    | Value::Runtime { .. }
                    | Value::Tuple(_)
                    | Value::List { .. }
                    | Value::MakeClosure { .. }
                    | Value::Handler { .. }
                    | Value::EvLookup { .. }
                    | Value::Fiber { .. } => return true,
                    Value::EvExtend { base, bindings }
                        if base.is_some() || !bindings.is_empty() =>
                    {
                        return true;
                    }
                    Value::Make { .. } => {
                        if dst.is_some_and(|d| f.vars[d].repr == Repr::Ref) {
                            return true;
                        }
                    }
                    Value::Builtin { op, .. } => match op {
                        Builtin::Int64FromInt
                        | Builtin::Int64ToInt
                        | Builtin::UIntFromIntBits
                        | Builtin::UIntToIntBits
                        | Builtin::UInt8ToInt
                        | Builtin::UInt8FromIntBits
                        | Builtin::UIntToInt64
                        | Builtin::UInt64FromUInt
                        | Builtin::UInt64FromInt64Bits
                        | Builtin::UInt64ToInt64Bits
                        | Builtin::IntBitAnd
                        | Builtin::UIntBitAnd
                        | Builtin::UInt8BitAnd
                        | Builtin::IntBitOr
                        | Builtin::UIntBitOr
                        | Builtin::UInt8BitOr
                        | Builtin::IntBitXor
                        | Builtin::UIntBitXor
                        | Builtin::UInt8BitXor
                        | Builtin::IntBitNot
                        | Builtin::UIntBitNot
                        | Builtin::UInt8BitNot
                        | Builtin::Int64BitAnd
                        | Builtin::UInt64BitAnd
                        | Builtin::Int64BitOr
                        | Builtin::UInt64BitOr
                        | Builtin::Int64BitXor
                        | Builtin::UInt64BitXor
                        | Builtin::Int64BitNot
                        | Builtin::UInt64BitNot
                        | Builtin::IntShiftLeft
                        | Builtin::IntShiftRight
                        | Builtin::IntShiftRightUnsigned
                        | Builtin::Int64ShiftLeft
                        | Builtin::Int64ShiftRight
                        | Builtin::Int64ShiftRightUnsigned
                        | Builtin::UInt8ShiftLeft
                        | Builtin::UInt8ShiftRight
                        | Builtin::UIntShiftLeft
                        | Builtin::UIntShiftRight
                        | Builtin::UInt64ShiftLeft
                        | Builtin::UInt64ShiftRight
                        | Builtin::FloatFromInt
                        | Builtin::FloatFloor
                        | Builtin::FloatCeil
                        | Builtin::FloatRound
                        | Builtin::FloatTruncate
                        | Builtin::StringByteSize
                        | Builtin::ArraySize
                        | Builtin::ArrayGetOr
                        | Builtin::ArrayLoadUnchecked
                        | Builtin::BytesSize
                        | Builtin::BytesEncodeUtf8
                        | Builtin::BytesDecodeValidUtf8
                        | Builtin::CellGet => {}
                        Builtin::StringAppend
                        | Builtin::StringJoin
                        | Builtin::IntToString
                        | Builtin::Int64ToString
                        | Builtin::UInt8ToString
                        | Builtin::UIntToString
                        | Builtin::UInt64ToString
                        | Builtin::ArrayFill
                        | Builtin::ArrayStoreUnchecked
                        | Builtin::ArrayFromList
                        | Builtin::ArrayToList
                        | Builtin::ArrayGet
                        | Builtin::ArraySet
                        | Builtin::ArraySlice
                        | Builtin::ArrayConcat
                        | Builtin::ArrayMapRange
                        | Builtin::StringLength
                        | Builtin::StringContains
                        | Builtin::StringStartsWith
                        | Builtin::StringEndsWith
                        | Builtin::StringSplit
                        | Builtin::StringChars
                        | Builtin::StringTrim
                        | Builtin::StringCodePoints
                        | Builtin::StringFromCodePoint
                        | Builtin::StringAsciiLower
                        | Builtin::StringAsciiUpper
                        | Builtin::ShowNested
                        | Builtin::IntParse
                        | Builtin::IntCheckedAdd
                        | Builtin::IntCheckedSub
                        | Builtin::Int64CheckedAdd
                        | Builtin::Int64CheckedSub
                        | Builtin::UInt8FromInt
                        | Builtin::UInt8Parse
                        | Builtin::UInt8CheckedAdd
                        | Builtin::UInt8CheckedSub
                        | Builtin::UIntFromInt64
                        | Builtin::UIntParse
                        | Builtin::UIntCheckedAdd
                        | Builtin::UIntCheckedSub
                        | Builtin::UInt64ToUInt
                        | Builtin::UInt64FromInt64
                        | Builtin::UInt64ToInt64
                        | Builtin::UInt64Parse
                        | Builtin::UInt64CheckedAdd
                        | Builtin::UInt64CheckedSub
                        | Builtin::FloatToString
                        | Builtin::FloatParse
                        | Builtin::BytesFromList
                        | Builtin::BytesToList
                        | Builtin::BytesGetOr
                        | Builtin::BytesGet
                        | Builtin::BytesSlice
                        | Builtin::BytesConcat
                        | Builtin::Panic
                        | Builtin::Todo
                        | Builtin::Dbg
                        | Builtin::Inspect
                        | Builtin::CellNew
                        | Builtin::CellSet
                        | Builtin::ShowString
                        | Builtin::DebugPrint
                        | Builtin::AssertFail => return true,
                    },
                    Value::Prim { op, ty, .. }
                        if *ty == PrimTy::String || (*ty == PrimTy::F64 && *op == PrimOp::Rem) =>
                    {
                        return true;
                    }
                    Value::Const(_)
                    | Value::Prim { .. }
                    | Value::Field { .. }
                    | Value::TupleGet { .. }
                    | Value::Tag(_)
                    | Value::Coerce(_)
                    | Value::ListIsEmpty(_)
                    | Value::ListHead(_)
                    | Value::ListTail(_)
                    | Value::EnvGet { .. }
                    | Value::EvExtend { .. }
                    | Value::FnRef(_)
                    | Value::Closure(_)
                    | Value::IsError { .. }
                    | Value::AsError { .. } => {}
                }
            }
            Stmt::If { then, else_, .. } => {
                if fn_has_calls(f, *then) || fn_has_calls(f, *else_) {
                    return true;
                }
            }
            Stmt::Switch { cases, default, .. } => {
                if cases.iter().any(|c| fn_has_calls(f, c.body))
                    || default.is_some_and(|d| fn_has_calls(f, d))
                {
                    return true;
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                if fn_has_calls(f, *body) {
                    return true;
                }
            }
            Stmt::Dup(_) | Stmt::Protect { .. } => {}
            Stmt::Drop(_) => return true,
        }
    }
    matches!(seq.term, Term::Fail(_))
}

fn seq_contains_recur(f: &Function, seq_id: SeqId) -> bool {
    let seq = &f.seqs[seq_id];
    if matches!(seq.term, Term::Recur(_)) {
        return true;
    }
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::If { then, else_, .. } => {
                if seq_contains_recur(f, *then) || seq_contains_recur(f, *else_) {
                    return true;
                }
            }
            Stmt::Switch { cases, default, .. } => {
                if cases.iter().any(|c| seq_contains_recur(f, c.body))
                    || default.is_some_and(|d| seq_contains_recur(f, d))
                {
                    return true;
                }
            }
            Stmt::Block { body, .. } => {
                if seq_contains_recur(f, *body) {
                    return true;
                }
            }
            Stmt::Let { .. }
            | Stmt::Loop { .. }
            | Stmt::Dup(_)
            | Stmt::Drop(_)
            | Stmt::Protect { .. } => {}
        }
    }
    false
}

fn is_flat_recur_seq(f: &Function, seq_id: SeqId, use_counts: &FxHashMap<VarId, u32>) -> bool {
    let seq = &f.seqs[seq_id];
    if !matches!(seq.term, Term::Recur(_)) {
        return false;
    }
    let mut i = 0;
    while i < seq.stmts.len() {
        match &f.stmts[seq.stmts[i]] {
            Stmt::Let {
                on_suspend: None, ..
            } => {
                if i + 1 < seq.stmts.len()
                    && match_if_conv_value(f, &seq.stmts, i, use_counts).is_some()
                {
                    i += 2;
                    continue;
                }
                i += 1;
            }
            Stmt::Dup(_) | Stmt::Drop(_) => return false,
            Stmt::Let {
                on_suspend: Some(_),
                ..
            }
            | Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Protect { .. } => return false,
        }
    }
    true
}

pub(super) fn match_canonical_loop(
    f: &Function,
    body_seq: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
) -> Option<CanonicalLoop> {
    let seq = &f.seqs[body_seq];
    if seq.stmts.len() != 2 {
        return None;
    }
    let Stmt::Let {
        dst: Some(cond_var),
        value: Value::Prim { op, ty, args },
        on_suspend: None,
        ..
    } = &f.stmts[seq.stmts[0]]
    else {
        return None;
    };
    if !matches!(
        op,
        PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge
    ) || *ty == PrimTy::String
    {
        return None;
    }
    if use_counts.get(cond_var).copied().unwrap_or(0) != 1 {
        return None;
    }
    let Stmt::If {
        dst: if_dst,
        cond: Operand::Var(if_var),
        then,
        else_,
    } = &f.stmts[seq.stmts[1]]
    else {
        return None;
    };
    if if_var != cond_var {
        return None;
    }
    if is_flat_recur_seq(f, *else_, use_counts) && !seq_contains_recur(f, *then) {
        let Term::Recur(recur_args) = &f.seqs[*else_].term else {
            return None;
        };
        Some(CanonicalLoop {
            cmp_op: *op,
            cmp_ty: *ty,
            cmp_args: args.clone(),
            if_dst: *if_dst,
            exit_seq: *then,
            recur_seq: *else_,
            recur_args: recur_args.clone(),
            continue_on_true: false,
        })
    } else if is_flat_recur_seq(f, *then, use_counts) && !seq_contains_recur(f, *else_) {
        let Term::Recur(recur_args) = &f.seqs[*then].term else {
            return None;
        };
        Some(CanonicalLoop {
            cmp_op: *op,
            cmp_ty: *ty,
            cmp_args: args.clone(),
            if_dst: *if_dst,
            exit_seq: *else_,
            recur_seq: *then,
            recur_args: recur_args.clone(),
            continue_on_true: true,
        })
    } else {
        None
    }
}

pub(super) struct DynamicReusePlan {
    pub(super) old_v: VarId,
    pub(super) new_bin: u64,
    pub(super) bytes: u32,
    pub(super) make_idx: usize,
    pub(super) dst: VarId,
    pub(super) variant: u32,
    pub(super) args: Vec<Operand>,
}

/// Returns `(bin_idx, payload_bytes)` for reference-free, finalizer-free, non-error heap
/// `Make`/`Tuple` types eligible for dynamic Perceus FBIP reuse on the 16-byte RC header.
pub(super) fn block_rc_reuse_info(
    core: &emela_core::Module,
    ty: emela_core::TypeId,
) -> Option<(u64, u32)> {
    if emela_lir::repr_of(core, ty) != Repr::Ref
        || emela_lir::opt::drop_spec::classify(core, ty)
            != emela_lir::opt::drop_spec::DropKind::Block
    {
        return None;
    }
    let words = match core.ty(ty) {
        emela_core::Type::Tuple(fields) => fields.len(),
        emela_core::Type::Enum(id, _) => {
            let def = &core.enums[*id];
            if def.external || def.error {
                return None;
            }
            1 + def.variants.iter().map(|v| v.tys.len()).max().unwrap_or(0)
        }
        emela_core::Type::Int
        | emela_core::Type::Int64
        | emela_core::Type::UInt8
        | emela_core::Type::UInt
        | emela_core::Type::UInt64
        | emela_core::Type::Float
        | emela_core::Type::Bool
        | emela_core::Type::Unit
        | emela_core::Type::Never
        | emela_core::Type::String
        | emela_core::Type::Bytes
        | emela_core::Type::Array(_)
        | emela_core::Type::List(_)
        | emela_core::Type::Fn(_)
        | emela_core::Type::Handler(_)
        | emela_core::Type::Evidence
        | emela_core::Type::Cell(_)
        | emela_core::Type::Any
        | emela_core::Type::Param(_)
        | emela_core::Type::Set(_) => return None,
    };
    if (1..=8).contains(&words) {
        let bytes = (words * 8) as u32;
        let (bin_idx, _) = rc_size_class(bytes as usize)?;
        Some((bin_idx, bytes))
    } else {
        None
    }
}

/// Matches Perceus dynamic FBIP reuse on the universal 16-byte RC header:
/// `Stmt::Drop(old_v)` (`DropKind::Block`) followed by zero or more pure non-allocating
/// scalar/field statements (not reading `old_v`) and a non-error `Value::Make` of matching
/// bin class and no `Repr::Ref` fields.
pub(super) fn match_dynamic_perceus_reuse(
    core: &emela_core::Module,
    f: &Function,
    stmts: &[emela_lir::StmtId],
    idx: usize,
) -> Option<DynamicReusePlan> {
    let Stmt::Drop(old_v) = f.stmts[stmts[idx]] else {
        return None;
    };
    if f.drop_kinds.get(&stmts[idx]) != Some(&emela_lir::DropKind::Block) {
        return None;
    }
    let (old_bin, _) = block_rc_reuse_info(core, f.vars[old_v].ty)?;
    let limit = stmts.len().min(idx + 14);
    for (j, &sid) in stmts.iter().enumerate().take(limit).skip(idx + 1) {
        match &f.stmts[sid] {
            Stmt::Let {
                dst: Some(d),
                value: Value::Make { ctor, args },
                on_defect: None,
                on_suspend: None,
            } => {
                if !f.reuse.contains_key(&sid)
                    && !core.enums[ctor.enum_id].error
                    && block_rc_reuse_info(core, f.vars[*d].ty).map(|x| x.0) == Some(old_bin)
                    && args.iter().all(|a| operand_repr(f, a) != Repr::Ref)
                    && !args.contains(&Operand::Var(old_v))
                {
                    let bytes = (((1 + args.len()) * 8) as u32).max(16);
                    let (new_bin, _) = rc_size_class(bytes as usize)?;
                    if new_bin == old_bin {
                        return Some(DynamicReusePlan {
                            old_v,
                            new_bin,
                            bytes,
                            make_idx: j,
                            dst: *d,
                            variant: ctor.variant as u32,
                            args: args.clone(),
                        });
                    }
                }
                return None;
            }
            Stmt::Let {
                dst,
                value,
                on_defect: None,
                on_suspend: None,
            } => {
                if stmt_reads_var(&f.stmts[sid], old_v) {
                    return None;
                }
                let ok = value_is_pure_fast_step(f, *dst, value)
                    || matches!(value, Value::Field { .. } | Value::TupleGet { .. });
                if !ok {
                    return None;
                }
            }
            Stmt::Let { .. }
            | Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Protect { .. }
            | Stmt::Dup(_)
            | Stmt::Drop(_) => return None,
        }
    }
    None
}

pub(super) struct BranchingTailLoop {
    pub(super) cmp_op: PrimOp,
    pub(super) cmp_ty: PrimTy,
    pub(super) cmp_args: Vec<Operand>,
    pub(super) if_dst: Option<VarId>,
    pub(super) exit_seq: SeqId,
    pub(super) cont_seq: SeqId,
    pub(super) continue_on_true: bool,
}

/// Matches any `Stmt::Loop` whose body is `if exit_cmp { exit_seq } else { cont_seq }` (or vice
/// versa) where `exit_seq` has no `Recur` and `cont_seq` has no control edges and terminates in
/// `Recur` / non-yielding exit (`Term::Unreachable | Term::Unwind`).
pub(super) fn match_branching_tail_loop(
    f: &Function,
    body: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
) -> Option<BranchingTailLoop> {
    let seq = &f.seqs[body];
    if seq.stmts.len() != 2 {
        return None;
    }
    let Stmt::Let {
        dst: Some(cond_var),
        value: Value::Prim { op, ty, args },
        on_defect: None,
        on_suspend: None,
    } = &f.stmts[seq.stmts[0]]
    else {
        return None;
    };
    if !matches!(
        op,
        PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge
    ) || *ty == PrimTy::String
        || use_counts.get(cond_var).copied().unwrap_or(0) != 1
    {
        return None;
    }
    let Stmt::If {
        dst: if_dst,
        cond: Operand::Var(if_var),
        then,
        else_,
    } = &f.stmts[seq.stmts[1]]
    else {
        return None;
    };
    if if_var != cond_var {
        return None;
    }
    if !seq_contains_recur(f, *then)
        && seq_contains_recur(f, *else_)
        && !seq_has_control_edges(f, *else_)
        && matches!(f.seqs[*else_].term, Term::Unreachable | Term::Unwind)
    {
        Some(BranchingTailLoop {
            cmp_op: *op,
            cmp_ty: *ty,
            cmp_args: args.clone(),
            if_dst: *if_dst,
            exit_seq: *then,
            cont_seq: *else_,
            continue_on_true: false,
        })
    } else if !seq_contains_recur(f, *else_)
        && seq_contains_recur(f, *then)
        && !seq_has_control_edges(f, *then)
        && matches!(f.seqs[*then].term, Term::Unreachable | Term::Unwind)
    {
        Some(BranchingTailLoop {
            cmp_op: *op,
            cmp_ty: *ty,
            cmp_args: args.clone(),
            if_dst: *if_dst,
            exit_seq: *else_,
            cont_seq: *then,
            continue_on_true: true,
        })
    } else {
        None
    }
}

fn stmt_reads_var(stmt: &Stmt, target: VarId) -> bool {
    let op_is = |o: &Operand| *o == Operand::Var(target);
    match stmt {
        Stmt::Let {
            value, on_suspend, ..
        } => {
            if on_suspend
                .as_ref()
                .is_some_and(|edge| edge.saved.contains(&target))
            {
                return true;
            }
            match value {
                Value::Const(_) | Value::FnRef(_) | Value::Closure(_) => false,
                Value::Prim { args, .. }
                | Value::Builtin { args, .. }
                | Value::Runtime { args, .. }
                | Value::Make { args, .. }
                | Value::Tuple(args)
                | Value::Fiber { args, .. } => args.iter().any(op_is),
                Value::Call { callee, args, .. } => {
                    let c_hit = match callee {
                        Callee::Direct(_) => false,
                        Callee::Indirect(v) => *v == target,
                        Callee::Op { handler, .. } => *handler == target,
                    };
                    c_hit || args.iter().any(op_is)
                }
                Value::Field { base, .. }
                | Value::TupleGet { base, .. }
                | Value::EnvGet { env: base, .. }
                | Value::EvLookup { ev: base, .. }
                | Value::Tag(base)
                | Value::Coerce(base)
                | Value::ListIsEmpty(base)
                | Value::ListHead(base)
                | Value::ListTail(base)
                | Value::IsError { error: base, .. }
                | Value::AsError { error: base, .. } => *base == target,
                Value::List { elems, tail } => {
                    elems.iter().any(op_is) || tail.as_ref().is_some_and(op_is)
                }
                Value::MakeClosure { captures, .. } => captures.contains(&target),
                Value::EvExtend { base, bindings } => {
                    *base == Some(target) || bindings.iter().any(|&(_, h)| h == target)
                }
                Value::Handler { ops, .. } => ops.contains(&target),
            }
        }
        Stmt::If { cond, .. } => op_is(cond),
        Stmt::Switch { on, .. } => match *on {
            SwitchOn::Tag(v) | SwitchOn::Lit(v) => v == target,
        },
        Stmt::Loop { inits, .. } => inits.iter().any(op_is),
        Stmt::Dup(v) | Stmt::Drop(v) => *v == target,
        Stmt::Block { .. } | Stmt::Protect { .. } => false,
    }
}

fn count_stmt_var_reads(stmt: &Stmt, target: VarId) -> u32 {
    let op_cnt = |o: &Operand| u32::from(*o == Operand::Var(target));
    match stmt {
        Stmt::Let {
            value, on_suspend, ..
        } => {
            let susp_cnt = on_suspend.as_ref().map_or(0, |edge| {
                edge.saved.iter().map(|&v| u32::from(v == target)).sum()
            });
            susp_cnt
                + match value {
                    Value::Const(_) | Value::FnRef(_) | Value::Closure(_) => 0,
                    Value::Prim { args, .. }
                    | Value::Builtin { args, .. }
                    | Value::Runtime { args, .. }
                    | Value::Make { args, .. }
                    | Value::Tuple(args)
                    | Value::Fiber { args, .. } => args.iter().map(op_cnt).sum(),
                    Value::Call { callee, args, .. } => {
                        let c = match callee {
                            Callee::Direct(_) => 0,
                            Callee::Indirect(v) => u32::from(*v == target),
                            Callee::Op { handler, .. } => u32::from(*handler == target),
                        };
                        c + args.iter().map(op_cnt).sum::<u32>()
                    }
                    Value::Field { base, .. }
                    | Value::TupleGet { base, .. }
                    | Value::EnvGet { env: base, .. }
                    | Value::EvLookup { ev: base, .. }
                    | Value::Tag(base)
                    | Value::Coerce(base)
                    | Value::ListIsEmpty(base)
                    | Value::ListHead(base)
                    | Value::ListTail(base)
                    | Value::IsError { error: base, .. }
                    | Value::AsError { error: base, .. } => u32::from(*base == target),
                    Value::List { elems, tail } => {
                        elems.iter().map(op_cnt).sum::<u32>() + tail.as_ref().map_or(0, op_cnt)
                    }
                    Value::MakeClosure { captures, .. } => {
                        captures.iter().map(|&c| u32::from(c == target)).sum()
                    }
                    Value::EvExtend { base, bindings } => {
                        u32::from(*base == Some(target))
                            + bindings
                                .iter()
                                .map(|&(_, h)| u32::from(h == target))
                                .sum::<u32>()
                    }
                    Value::Handler { ops, .. } => ops.iter().map(|&o| u32::from(o == target)).sum(),
                }
        }
        Stmt::If { cond, .. } => op_cnt(cond),
        Stmt::Switch { on, .. } => match *on {
            SwitchOn::Tag(v) | SwitchOn::Lit(v) => u32::from(v == target),
        },
        Stmt::Loop { inits, .. } => inits.iter().map(op_cnt).sum(),
        Stmt::Dup(v) | Stmt::Drop(v) => u32::from(*v == target),
        Stmt::Block { .. } | Stmt::Protect { .. } => 0,
    }
}

/// Finds loop-recur temporaries that can safely share their target `loop_var`'s exact register,
/// eliminating `mov`/`fmov` copies on every loop backedge!
fn coalesce_recur_stmts(
    f: &Function,
    vars: &[VarId],
    stmts: &[emela_lir::StmtId],
    recur_args: &[Operand],
    use_counts: &FxHashMap<VarId, u32>,
    coalesced: &mut FxHashMap<VarId, VarId>,
) {
    let mut claimed_targets: Vec<VarId> = Vec::new();
    for (k, arg) in recur_args.iter().enumerate() {
        let lv = vars[k];
        let Operand::Var(tmp) = *arg else {
            continue;
        };
        if tmp == lv
            || f.vars[tmp].repr != f.vars[lv].repr
            || coalesced.contains_key(&tmp)
            || claimed_targets.contains(&lv)
        {
            continue;
        }
        let Some(def_idx) = stmts
            .iter()
            .position(|&s| matches!(f.stmts[s], Stmt::Let { dst: Some(d), .. } if d == tmp))
        else {
            continue;
        };
        let lv_read_after = stmts[def_idx + 1..]
            .iter()
            .any(|&s| count_stmt_var_reads_deep(f, &f.stmts[s], lv) != 0)
            || recur_args
                .iter()
                .enumerate()
                .any(|(j, a)| j != k && *a == Operand::Var(lv));
        if lv_read_after {
            continue;
        }
        let local_uses: u32 = stmts[def_idx + 1..]
            .iter()
            .map(|&s| count_stmt_var_reads(&f.stmts[s], tmp))
            .sum::<u32>()
            + recur_args
                .iter()
                .map(|a| u32::from(*a == Operand::Var(tmp)))
                .sum::<u32>();
        if local_uses == use_counts.get(&tmp).copied().unwrap_or(0) {
            coalesced.insert(tmp, lv);
            claimed_targets.push(lv);
        }
    }
}

fn coalesce_nested_loop_arms(
    f: &Function,
    vars: &[VarId],
    seq_id: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
    no_coalesce_seqs: &FxHashSet<SeqId>,
    coalesced: &mut FxHashMap<VarId, VarId>,
) {
    if no_coalesce_seqs.contains(&seq_id) {
        return;
    }
    let seq = &f.seqs[seq_id];
    if let Term::Recur(recur_args) = &seq.term {
        coalesce_recur_stmts(f, vars, &seq.stmts, recur_args, use_counts, coalesced);
    }
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::If { then, else_, .. } => {
                coalesce_nested_loop_arms(f, vars, *then, use_counts, no_coalesce_seqs, coalesced);
                coalesce_nested_loop_arms(f, vars, *else_, use_counts, no_coalesce_seqs, coalesced);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    coalesce_nested_loop_arms(
                        f,
                        vars,
                        c.body,
                        use_counts,
                        no_coalesce_seqs,
                        coalesced,
                    );
                }
                if let Some(d) = default {
                    coalesce_nested_loop_arms(f, vars, *d, use_counts, no_coalesce_seqs, coalesced);
                }
            }
            Stmt::Block { body, .. } => {
                coalesce_nested_loop_arms(f, vars, *body, use_counts, no_coalesce_seqs, coalesced);
            }
            Stmt::Let { .. }
            | Stmt::Loop { .. }
            | Stmt::Dup(_)
            | Stmt::Drop(_)
            | Stmt::Protect { .. } => {}
        }
    }
}

pub(super) fn collect_loop_coalescing(
    f: &Function,
    seq_id: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
    no_coalesce_seqs: &FxHashSet<SeqId>,
    coalesced: &mut FxHashMap<VarId, VarId>,
) {
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Loop { vars, body, .. } => {
                if let Some(cl) = match_canonical_loop(f, *body, use_counts) {
                    coalesce_recur_stmts(
                        f,
                        vars,
                        &f.seqs[cl.recur_seq].stmts,
                        &cl.recur_args,
                        use_counts,
                        coalesced,
                    );
                } else if let Some(gl) = match_guarded_array_loop(f, vars, *body, use_counts) {
                    coalesce_recur_stmts(
                        f,
                        vars,
                        &gl.fast_stmts,
                        &gl.recur_args,
                        use_counts,
                        coalesced,
                    );
                } else {
                    coalesce_nested_loop_arms(
                        f,
                        vars,
                        *body,
                        use_counts,
                        no_coalesce_seqs,
                        coalesced,
                    );
                }
                collect_loop_coalescing(f, *body, use_counts, no_coalesce_seqs, coalesced);
            }
            Stmt::If { then, else_, .. } => {
                collect_loop_coalescing(f, *then, use_counts, no_coalesce_seqs, coalesced);
                collect_loop_coalescing(f, *else_, use_counts, no_coalesce_seqs, coalesced);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    collect_loop_coalescing(f, c.body, use_counts, no_coalesce_seqs, coalesced);
                }
                if let Some(d) = default {
                    collect_loop_coalescing(f, *d, use_counts, no_coalesce_seqs, coalesced);
                }
            }
            Stmt::Block { body, .. } => {
                collect_loop_coalescing(f, *body, use_counts, no_coalesce_seqs, coalesced);
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) | Stmt::Protect { .. } => {}
        }
    }
}

fn value_is_pure_fast_step(f: &Function, dst: Option<VarId>, value: &Value) -> bool {
    match value {
        Value::Call { .. }
        | Value::Runtime { .. }
        | Value::Tuple(_)
        | Value::List { .. }
        | Value::MakeClosure { .. }
        | Value::Handler { .. }
        | Value::Fiber { .. } => false,
        Value::Make { .. } => dst.is_none_or(|d| f.vars[d].repr != Repr::Ref),
        Value::Builtin { op, .. } => match op {
            Builtin::Int64FromInt
            | Builtin::Int64ToInt
            | Builtin::UIntFromIntBits
            | Builtin::UIntToIntBits
            | Builtin::UInt8ToInt
            | Builtin::UInt8FromIntBits
            | Builtin::UIntToInt64
            | Builtin::UInt64FromUInt
            | Builtin::UInt64FromInt64Bits
            | Builtin::UInt64ToInt64Bits
            | Builtin::IntBitAnd
            | Builtin::UIntBitAnd
            | Builtin::UInt8BitAnd
            | Builtin::IntBitOr
            | Builtin::UIntBitOr
            | Builtin::UInt8BitOr
            | Builtin::IntBitXor
            | Builtin::UIntBitXor
            | Builtin::UInt8BitXor
            | Builtin::IntBitNot
            | Builtin::UIntBitNot
            | Builtin::UInt8BitNot
            | Builtin::Int64BitAnd
            | Builtin::UInt64BitAnd
            | Builtin::Int64BitOr
            | Builtin::UInt64BitOr
            | Builtin::Int64BitXor
            | Builtin::UInt64BitXor
            | Builtin::Int64BitNot
            | Builtin::UInt64BitNot
            | Builtin::IntShiftLeft
            | Builtin::IntShiftRight
            | Builtin::IntShiftRightUnsigned
            | Builtin::Int64ShiftLeft
            | Builtin::Int64ShiftRight
            | Builtin::Int64ShiftRightUnsigned
            | Builtin::UInt8ShiftLeft
            | Builtin::UInt8ShiftRight
            | Builtin::UIntShiftLeft
            | Builtin::UIntShiftRight
            | Builtin::UInt64ShiftLeft
            | Builtin::UInt64ShiftRight
            | Builtin::FloatFromInt
            | Builtin::FloatFloor
            | Builtin::FloatCeil
            | Builtin::FloatRound
            | Builtin::FloatTruncate
            | Builtin::StringByteSize
            | Builtin::ArraySize => true,
            Builtin::ArrayGetOr | Builtin::ArrayLoadUnchecked => {
                dst.is_none_or(|d| f.vars[d].repr != Repr::Ref)
            }
            Builtin::StringLength
            | Builtin::StringAppend
            | Builtin::StringContains
            | Builtin::StringStartsWith
            | Builtin::StringEndsWith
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
            | Builtin::ArrayFill
            | Builtin::ArrayStoreUnchecked
            | Builtin::ArrayFromList
            | Builtin::ArrayToList
            | Builtin::ArrayGet
            | Builtin::ArraySet
            | Builtin::ArraySlice
            | Builtin::ArrayConcat
            | Builtin::ArrayMapRange
            | Builtin::BytesFromList
            | Builtin::BytesToList
            | Builtin::BytesSize
            | Builtin::BytesGetOr
            | Builtin::BytesGet
            | Builtin::BytesSlice
            | Builtin::BytesConcat
            | Builtin::BytesEncodeUtf8
            | Builtin::BytesDecodeValidUtf8
            | Builtin::Panic
            | Builtin::Todo
            | Builtin::Dbg
            | Builtin::Inspect
            | Builtin::DebugPrint
            | Builtin::AssertFail
            | Builtin::CellNew
            | Builtin::CellGet
            | Builtin::CellSet => false,
        },
        Value::Prim { op, ty, .. } => {
            *ty != PrimTy::String && !(*ty == PrimTy::F64 && *op == PrimOp::Rem)
        }
        Value::Const(_)
        | Value::Field { .. }
        | Value::TupleGet { .. }
        | Value::Tag(_)
        | Value::Coerce(_)
        | Value::ListIsEmpty(_)
        | Value::ListHead(_)
        | Value::ListTail(_)
        | Value::EnvGet { .. }
        | Value::EvLookup { .. }
        | Value::EvExtend { .. }
        | Value::FnRef(_)
        | Value::Closure(_)
        | Value::IsError { .. }
        | Value::AsError { .. } => true,
    }
}

/// Checks if a 3-statement tail matches Emela's lowered `Array.get(arr, iv) match` bounds guard:
/// `ge0 = (iv >= 0); ok = if ge0 { len = ArraySize(arr); yield (iv < len) } else { yield false }; if ok { inner } else { oob_exit }`
fn match_array_bounds_guard_triple(
    f: &Function,
    s0: emela_lir::StmtId,
    s1: emela_lir::StmtId,
    s2: emela_lir::StmtId,
    iv: VarId,
    use_counts: &FxHashMap<VarId, u32>,
) -> Option<(VarId, SeqId)> {
    let Stmt::Let {
        dst: Some(ge0),
        value:
            Value::Prim {
                op: ge_op,
                ty: PrimTy::I32 | PrimTy::Pos,
                args: ge_args,
            },
        on_suspend: None,
        ..
    } = &f.stmts[s0]
    else {
        return None;
    };
    let checks_ge0 = (*ge_op == PrimOp::Ge
        && ge_args[0] == Operand::Var(iv)
        && ge_args[1] == Operand::Const(Const::Int(0)))
        || (*ge_op == PrimOp::Le
            && ge_args[0] == Operand::Const(Const::Int(0))
            && ge_args[1] == Operand::Var(iv));
    if !checks_ge0 || use_counts.get(ge0).copied().unwrap_or(0) != 1 {
        return None;
    }

    let Stmt::If {
        dst: Some(ok),
        cond: Operand::Var(c1),
        then: chk_then,
        else_: chk_else,
    } = &f.stmts[s1]
    else {
        return None;
    };
    if c1 != ge0 || use_counts.get(ok).copied().unwrap_or(0) != 1 {
        return None;
    }
    let else_seq = &f.seqs[*chk_else];
    if !else_seq.stmts.is_empty()
        || else_seq.term != Term::Yield(Some(Operand::Const(Const::Bool(false))))
    {
        return None;
    }
    let then_seq = &f.seqs[*chk_then];
    if then_seq
        .stmts
        .iter()
        .any(|&s| matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
    {
        return None;
    }
    let then_eff: Vec<emela_lir::StmtId> = then_seq.stmts.clone();
    if then_eff.len() != 2 {
        return None;
    }
    let Stmt::Let {
        dst: Some(len_v),
        value:
            Value::Builtin {
                op: Builtin::ArraySize,
                args: sz_args,
            },
        on_suspend: None,
        ..
    } = &f.stmts[then_eff[0]]
    else {
        return None;
    };
    let Operand::Var(arr_v) = sz_args[0] else {
        return None;
    };
    let Stmt::Let {
        dst: Some(lt_v),
        value:
            Value::Prim {
                op: lt_op,
                ty: PrimTy::I32 | PrimTy::Pos,
                args: lt_args,
            },
        on_suspend: None,
        ..
    } = &f.stmts[then_eff[1]]
    else {
        return None;
    };
    let checks_lt = (*lt_op == PrimOp::Lt
        && lt_args[0] == Operand::Var(iv)
        && lt_args[1] == Operand::Var(*len_v))
        || (*lt_op == PrimOp::Gt
            && lt_args[0] == Operand::Var(*len_v)
            && lt_args[1] == Operand::Var(iv));
    if !checks_lt || then_seq.term != Term::Yield(Some(Operand::Var(*lt_v))) {
        return None;
    }

    let Stmt::If {
        cond: Operand::Var(c2),
        then: inner_seq,
        else_: oob_exit,
        ..
    } = &f.stmts[s2]
    else {
        return None;
    };
    if c2 != ok || seq_contains_recur(f, *oob_exit) {
        return None;
    }
    Some((arr_v, *inner_seq))
}

struct GuardedAcc {
    fast_stmts: Vec<emela_lir::StmtId>,
    hoisted_arrays: Vec<VarId>,
    has_nested_guards: bool,
}

fn peel_guarded_array_chain(
    f: &Function,
    seq_id: SeqId,
    iv: VarId,
    vars: &[VarId],
    use_counts: &FxHashMap<VarId, u32>,
    acc: &mut GuardedAcc,
) -> Option<Vec<Operand>> {
    let seq = &f.seqs[seq_id];
    let mut i = 0;
    while i < seq.stmts.len() {
        if i + 3 == seq.stmts.len()
            && matches!(seq.term, Term::Yield(_))
            && let Some((arr_v, inner_seq)) = match_array_bounds_guard_triple(
                f,
                seq.stmts[i],
                seq.stmts[i + 1],
                seq.stmts[i + 2],
                iv,
                use_counts,
            )
        {
            if vars.contains(&arr_v) {
                return None;
            }
            if !acc.hoisted_arrays.contains(&arr_v) {
                acc.hoisted_arrays.push(arr_v);
            }
            acc.has_nested_guards = true;
            return peel_guarded_array_chain(f, inner_seq, iv, vars, use_counts, acc);
        }
        let sid = seq.stmts[i];
        match &f.stmts[sid] {
            Stmt::Let {
                dst,
                value,
                on_suspend: None,
                ..
            } => {
                if !value_is_pure_fast_step(f, *dst, value) {
                    return None;
                }
                if let Value::Builtin {
                    op: Builtin::ArrayGetOr,
                    args,
                } = value
                    && dst.is_none_or(|d| f.vars[d].repr != Repr::Ref)
                    && let (Operand::Var(arr), Operand::Var(idx)) = (&args[0], &args[1])
                    && *idx == iv
                    && !vars.contains(arr)
                    && !acc.hoisted_arrays.contains(arr)
                {
                    acc.hoisted_arrays.push(*arr);
                }
                acc.fast_stmts.push(sid);
            }
            Stmt::Dup(_) | Stmt::Drop(_) => return None,
            Stmt::Let {
                on_suspend: Some(_),
                ..
            }
            | Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Protect { .. } => return None,
        }
        i += 1;
    }
    if let Term::Recur(args) = &seq.term {
        Some(args.clone())
    } else {
        None
    }
}

/// Recognizes a strict IEEE-754 FP64 dot-product loop over two hoisted, biased arrays:
/// `acc = acc + xs[i] * ys[i]; i = i + 1` (with `ArrayGetOr` or `ArrayLoadUnchecked`).
/// Returns `(xs, ys, acc)` when eligible for 8-element ARMv8.0-A NEON `ldp q + fmul.2d`
/// paired with strictly ordered left-to-right scalar `fadd` (zero rounding/associativity change!).
fn match_f64_dot_loop(
    f: &Function,
    vars: &[VarId],
    gl: &GuardedArrayLoop,
    biased: &[VarId],
) -> Option<(VarId, VarId, VarId)> {
    let mut load_xs: Option<(VarId, VarId)> = None;
    let mut load_ys: Option<(VarId, VarId)> = None;
    let mut mul_dst: Option<(VarId, VarId, VarId)> = None;
    let mut add_dst: Option<(VarId, VarId, VarId)> = None;
    let mut iv_next: Option<VarId> = None;
    let mut eff_count = 0usize;

    for &sid in &gl.fast_stmts {
        match &f.stmts[sid] {
            Stmt::Dup(_) | Stmt::Drop(_) => continue,
            Stmt::Let {
                dst: Some(d),
                value,
                on_suspend: None,
                ..
            } => {
                eff_count += 1;
                match value {
                    Value::Builtin {
                        op: Builtin::ArrayGetOr | Builtin::ArrayLoadUnchecked,
                        args,
                    } if args.len() >= 2
                        && f.vars[*d].repr == Repr::F64
                        && args[1] == Operand::Var(gl.iv) =>
                    {
                        let Operand::Var(arr) = args[0] else {
                            return None;
                        };
                        if !biased.contains(&arr) {
                            return None;
                        }
                        if load_xs.is_none() {
                            load_xs = Some((*d, arr));
                        } else if load_ys.is_none() {
                            load_ys = Some((*d, arr));
                        } else {
                            return None;
                        }
                    }
                    Value::Prim {
                        op: PrimOp::Mul,
                        ty: PrimTy::F64,
                        args,
                    } if mul_dst.is_none() => {
                        let (Operand::Var(a), Operand::Var(b)) = (&args[0], &args[1]) else {
                            return None;
                        };
                        mul_dst = Some((*d, *a, *b));
                    }
                    Value::Prim {
                        op: PrimOp::Add,
                        ty: PrimTy::F64,
                        args,
                    } if add_dst.is_none() => {
                        let (Operand::Var(a), Operand::Var(b)) = (&args[0], &args[1]) else {
                            return None;
                        };
                        add_dst = Some((*d, *a, *b));
                    }
                    Value::Prim {
                        op: PrimOp::Add,
                        ty: PrimTy::I32 | PrimTy::Pos,
                        args,
                    } if iv_next.is_none()
                        && ((args[0] == Operand::Var(gl.iv)
                            && args[1] == Operand::Const(Const::Int(1)))
                            || (args[1] == Operand::Var(gl.iv)
                                && args[0] == Operand::Const(Const::Int(1)))) =>
                    {
                        iv_next = Some(*d);
                    }
                    Value::Const(_)
                    | Value::Prim { .. }
                    | Value::Builtin { .. }
                    | Value::Runtime { .. }
                    | Value::Call { .. }
                    | Value::Make { .. }
                    | Value::Field { .. }
                    | Value::Tuple(_)
                    | Value::TupleGet { .. }
                    | Value::Tag(_)
                    | Value::Coerce(_)
                    | Value::List { .. }
                    | Value::ListIsEmpty(_)
                    | Value::ListHead(_)
                    | Value::ListTail(_)
                    | Value::FnRef(_)
                    | Value::Closure(_)
                    | Value::MakeClosure { .. }
                    | Value::EnvGet { .. }
                    | Value::EvExtend { .. }
                    | Value::EvLookup { .. }
                    | Value::Handler { .. }
                    | Value::Fiber { .. }
                    | Value::IsError { .. }
                    | Value::AsError { .. } => return None,
                }
            }
            Stmt::Let { .. }
            | Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Protect { .. } => return None,
        }
    }
    if eff_count != 5 {
        return None;
    }
    let (va, xs) = load_xs?;
    let (vb, ys) = load_ys?;
    let (vp, ma, mb) = mul_dst?;
    if !((ma == va && mb == vb) || (ma == vb && mb == va)) {
        return None;
    }
    let (vacc_next, aa, ab) = add_dst?;
    let iv_n = iv_next?;
    let acc = if ab == vp && vars.contains(&aa) {
        aa
    } else if aa == vp && vars.contains(&ab) {
        ab
    } else {
        return None;
    };
    if f.vars[acc].repr != Repr::F64 {
        return None;
    }
    for (&v, rarg) in vars.iter().zip(&gl.recur_args) {
        if v == gl.iv {
            if *rarg != Operand::Var(iv_n) {
                return None;
            }
        } else if v == acc {
            if *rarg != Operand::Var(vacc_next) {
                return None;
            }
        } else if *rarg != Operand::Var(v) {
            return None;
        }
    }
    Some((xs, ys, acc))
}

/// Checks if a loop is a counted `0 <= iv < limit` (+1) loop accessing loop-invariant arrays via
/// either `ArrayGetOr` OR nested `Array.get match` bounds-check `If`s (`ArrayLoadUnchecked`).
pub(super) fn match_guarded_array_loop(
    f: &Function,
    vars: &[VarId],
    body_seq: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
) -> Option<GuardedArrayLoop> {
    let seq = &f.seqs[body_seq];
    if seq.stmts.len() != 2 {
        return None;
    }
    let Stmt::Let {
        dst: Some(cond_var),
        value: Value::Prim { op, ty, args },
        on_suspend: None,
        ..
    } = &f.stmts[seq.stmts[0]]
    else {
        return None;
    };
    if !matches!(*ty, PrimTy::I32 | PrimTy::Pos)
        || use_counts.get(cond_var).copied().unwrap_or(0) != 1
    {
        return None;
    }
    let Stmt::If {
        dst: if_dst,
        cond: Operand::Var(if_var),
        then,
        else_,
    } = &f.stmts[seq.stmts[1]]
    else {
        return None;
    };
    if if_var != cond_var {
        return None;
    }
    let (continue_on_true, cont_seq, exit_seq) =
        if *op == PrimOp::Lt && !seq_contains_recur(f, *else_) {
            (true, *then, *else_)
        } else if *op == PrimOp::Ge && !seq_contains_recur(f, *then) {
            (false, *else_, *then)
        } else {
            return None;
        };

    let Operand::Var(iv) = args[0] else {
        return None;
    };
    let iv_pos = vars.iter().position(|&v| v == iv)?;
    let limit = args[1].clone();
    if let Operand::Var(lv) = limit
        && vars.contains(&lv)
    {
        return None;
    }

    let mut acc = GuardedAcc {
        fast_stmts: Vec::new(),
        hoisted_arrays: Vec::new(),
        has_nested_guards: false,
    };
    let recur_args = peel_guarded_array_chain(f, cont_seq, iv, vars, use_counts, &mut acc)?;
    let GuardedAcc {
        fast_stmts,
        hoisted_arrays,
        has_nested_guards,
    } = acc;

    if hoisted_arrays.is_empty() {
        return None;
    }
    // Verify `limit` and all `hoisted_arrays` are truly loop-invariant (not defined in `fast_stmts`).
    let is_defined_in_fast = |v: VarId| {
        fast_stmts
            .iter()
            .any(|&s| matches!(f.stmts[s], Stmt::Let { dst: Some(d), .. } if d == v))
    };
    if let Operand::Var(lv) = limit
        && is_defined_in_fast(lv)
    {
        return None;
    }
    if hoisted_arrays.iter().any(|&a| is_defined_in_fast(a)) {
        return None;
    }

    // Verify `iv` steps by +1.
    let Operand::Var(iv_next) = recur_args[iv_pos] else {
        return None;
    };
    let is_plus_one = fast_stmts.iter().any(|&s| {
        matches!(
            &f.stmts[s],
            Stmt::Let {
                dst: Some(d),
                value: Value::Prim {
                    op: PrimOp::Add,
                    ty: PrimTy::I32 | PrimTy::Pos,
                    args: a,
                },
                ..
            } if *d == iv_next
                && ((a[0] == Operand::Var(iv) && a[1] == Operand::Const(Const::Int(1)))
                    || (a[1] == Operand::Var(iv) && a[0] == Operand::Const(Const::Int(1))))
        )
    });
    if !is_plus_one {
        return None;
    }

    Some(GuardedArrayLoop {
        cmp_op: *op,
        cmp_ty: *ty,
        cmp_args: args.clone(),
        if_dst: *if_dst,
        exit_seq,
        continue_on_true,
        iv,
        limit,
        hoisted_arrays,
        fast_stmts,
        recur_args,
        has_nested_guards,
    })
}

pub(super) enum UnrollDir {
    /// Count-up `iv < limit` with `iv += 1`.
    UpLt(Operand),
    /// Count-down `iv > limit_gt` (e.g. `if n <= 0 { exit } else { ... n - 1 }`) with `iv -= 1`.
    DownGt(i32),
}

pub(super) struct UnrollableLoop {
    pub(super) iv: VarId,
    pub(super) dir: UnrollDir,
}

/// Checks if a flat canonical loop is a small pure counted `iv < limit` (+1) or
/// `iv > c` / `iv >= c` (-1) loop eligible for 4x unrolling.
pub(super) fn match_unrollable_counted_loop(
    f: &Function,
    vars: &[VarId],
    cl: &CanonicalLoop,
) -> Option<UnrollableLoop> {
    if !matches!(cl.cmp_ty, PrimTy::I32 | PrimTy::Pos) {
        return None;
    }
    let is_lt_continue = (cl.cmp_op == PrimOp::Lt && cl.continue_on_true)
        || (cl.cmp_op == PrimOp::Ge && !cl.continue_on_true);
    let is_gt_continue = (cl.cmp_op == PrimOp::Gt && cl.continue_on_true)
        || (cl.cmp_op == PrimOp::Le && !cl.continue_on_true);
    let is_ge_continue = (cl.cmp_op == PrimOp::Ge && cl.continue_on_true)
        || (cl.cmp_op == PrimOp::Lt && !cl.continue_on_true);
    if !is_lt_continue && !is_gt_continue && !is_ge_continue {
        return None;
    }
    let Operand::Var(iv) = cl.cmp_args[0] else {
        return None;
    };
    let iv_pos = vars.iter().position(|&v| v == iv)?;
    let limit = cl.cmp_args[1].clone();
    let rseq = &f.seqs[cl.recur_seq];
    if rseq.stmts.len() > 8 {
        return None;
    }
    if let Operand::Var(lv) = limit
        && (vars.contains(&lv)
            || rseq
                .stmts
                .iter()
                .any(|&s| matches!(f.stmts[s], Stmt::Let { dst: Some(d), .. } if d == lv)))
    {
        return None;
    }
    if !rseq.stmts.iter().all(|&s| match &f.stmts[s] {
        Stmt::Let {
            dst,
            value,
            on_defect: None,
            on_suspend: None,
        } => value_is_pure_fast_step(f, *dst, value),
        Stmt::Dup(_) | Stmt::Drop(_) => false,
        Stmt::Let { .. }
        | Stmt::If { .. }
        | Stmt::Switch { .. }
        | Stmt::Loop { .. }
        | Stmt::Block { .. }
        | Stmt::Protect { .. } => false,
    }) {
        return None;
    }
    let Operand::Var(iv_next) = cl.recur_args[iv_pos] else {
        return None;
    };
    if is_lt_continue {
        let is_plus_one = rseq.stmts.iter().any(|&s| {
            matches!(
                &f.stmts[s],
                Stmt::Let {
                    dst: Some(d),
                    value: Value::Prim {
                        op: PrimOp::Add,
                        ty: PrimTy::I32 | PrimTy::Pos,
                        args,
                    },
                    ..
                } if *d == iv_next
                    && ((args[0] == Operand::Var(iv) && args[1] == Operand::Const(Const::Int(1)))
                        || (args[1] == Operand::Var(iv) && args[0] == Operand::Const(Const::Int(1))))
            )
        });
        if is_plus_one {
            return Some(UnrollableLoop {
                iv,
                dir: UnrollDir::UpLt(limit),
            });
        }
    }
    if is_gt_continue || is_ge_continue {
        let limit_gt = match limit {
            Operand::Const(Const::Int(c)) if is_gt_continue && c <= i32::MAX - 4 => Some(c),
            Operand::Const(Const::Int(c))
                if is_ge_continue && c > i32::MIN && c <= i32::MAX - 3 =>
            {
                Some(c - 1)
            }
            Operand::Var(_) | Operand::Const(_) => None,
        }?;
        let is_minus_one = rseq.stmts.iter().any(|&s| {
            matches!(
                &f.stmts[s],
                Stmt::Let {
                    dst: Some(d),
                    value: Value::Prim {
                        op: PrimOp::Sub,
                        ty: PrimTy::I32 | PrimTy::Pos,
                        args,
                    },
                    ..
                } if *d == iv_next
                    && args[0] == Operand::Var(iv)
                    && args[1] == Operand::Const(Const::Int(1))
            ) || matches!(
                &f.stmts[s],
                Stmt::Let {
                    dst: Some(d),
                    value: Value::Prim {
                        op: PrimOp::Add,
                        ty: PrimTy::I32 | PrimTy::Pos,
                        args,
                    },
                    ..
                } if *d == iv_next
                    && ((args[0] == Operand::Var(iv) && args[1] == Operand::Const(Const::Int(-1)))
                        || (args[1] == Operand::Var(iv) && args[0] == Operand::Const(Const::Int(-1))))
            )
        });
        if is_minus_one {
            return Some(UnrollableLoop {
                iv,
                dir: UnrollDir::DownGt(limit_gt),
            });
        }
    }
    None
}

struct BranchVerifyCtx<'a> {
    iv: VarId,
    iv_pos: usize,
    vars: &'a [VarId],
    arrays: Vec<VarId>,
    defined_vars: Vec<VarId>,
    saw_recur: bool,
}

fn verify_branching_array_seq(f: &Function, seq_id: SeqId, bctx: &mut BranchVerifyCtx<'_>) -> bool {
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                dst,
                value,
                on_suspend: None,
                ..
            } => {
                if let Some(d) = dst {
                    bctx.defined_vars.push(*d);
                }
                if let Value::Builtin {
                    op: Builtin::ArrayGetOr,
                    args,
                } = value
                    && dst.is_none_or(|d| f.vars[d].repr != Repr::Ref)
                    && let (Operand::Var(arr), Operand::Var(idx)) = (&args[0], &args[1])
                    && *idx == bctx.iv
                    && !bctx.vars.contains(arr)
                    && !bctx.arrays.contains(arr)
                {
                    bctx.arrays.push(*arr);
                }
            }
            Stmt::If {
                dst, then, else_, ..
            } => {
                if let Some(d) = dst {
                    bctx.defined_vars.push(*d);
                }
                if !verify_branching_array_seq(f, *then, bctx)
                    || !verify_branching_array_seq(f, *else_, bctx)
                {
                    return false;
                }
            }
            Stmt::Switch {
                dst,
                cases,
                default,
                ..
            } => {
                if let Some(d) = dst {
                    bctx.defined_vars.push(*d);
                }
                for c in cases {
                    if !verify_branching_array_seq(f, c.body, bctx) {
                        return false;
                    }
                }
                if let Some(d_seq) = default
                    && !verify_branching_array_seq(f, *d_seq, bctx)
                {
                    return false;
                }
            }
            Stmt::Block { dst, body, .. } => {
                if let Some(d) = dst {
                    bctx.defined_vars.push(*d);
                }
                if !verify_branching_array_seq(f, *body, bctx) {
                    return false;
                }
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
            Stmt::Loop { .. }
            | Stmt::Let {
                on_suspend: Some(_),
                ..
            }
            | Stmt::Protect { .. } => {
                return false;
            }
        }
    }
    if let Term::Recur(rargs) = &seq.term {
        bctx.saw_recur = true;
        let Operand::Var(iv_next) = rargs[bctx.iv_pos] else {
            return false;
        };
        let is_plus_one = seq.stmts.iter().any(|&s| {
            matches!(
                &f.stmts[s],
                Stmt::Let {
                    dst: Some(d),
                    value: Value::Prim {
                        op: PrimOp::Add,
                        ty: PrimTy::I32 | PrimTy::Pos,
                        args,
                    },
                    ..
                } if *d == iv_next
                    && ((args[0] == Operand::Var(bctx.iv)
                        && args[1] == Operand::Const(Const::Int(1)))
                        || (args[1] == Operand::Var(bctx.iv)
                            && args[0] == Operand::Const(Const::Int(1))))
            )
        });
        if !is_plus_one {
            return false;
        }
    }
    true
}

/// Matches a counted `0 <= iv < limit` (+1) loop whose body has `If`/`Switch` branches
/// (e.g. pointcloud range-crop or transaction batch dispatch) accessing loop-invariant arrays
/// via `ArrayGetOr(arr, iv, _)`, enabling hoisted bounds checks across all branches!
pub(super) fn match_branching_array_loop(
    f: &Function,
    vars: &[VarId],
    body_seq: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
) -> Option<BranchingArrayLoop> {
    let seq = &f.seqs[body_seq];
    if seq.stmts.len() != 2 {
        return None;
    }
    let Stmt::Let {
        dst: Some(cond_var),
        value: Value::Prim { op, ty, args },
        on_suspend: None,
        ..
    } = &f.stmts[seq.stmts[0]]
    else {
        return None;
    };
    if !matches!(*ty, PrimTy::I32 | PrimTy::Pos)
        || use_counts.get(cond_var).copied().unwrap_or(0) != 1
    {
        return None;
    }
    let Stmt::If {
        dst: if_dst,
        cond: Operand::Var(if_var),
        then,
        else_,
    } = &f.stmts[seq.stmts[1]]
    else {
        return None;
    };
    if if_var != cond_var {
        return None;
    }
    let (continue_on_true, cont_seq, exit_seq) =
        if *op == PrimOp::Lt && !seq_contains_recur(f, *else_) {
            (true, *then, *else_)
        } else if *op == PrimOp::Ge && !seq_contains_recur(f, *then) {
            (false, *else_, *then)
        } else {
            return None;
        };
    if seq_has_rc_ops(f, cont_seq) {
        return None;
    }
    let Operand::Var(iv) = args[0] else {
        return None;
    };
    let iv_pos = vars.iter().position(|&v| v == iv)?;
    let limit = args[1].clone();
    if let Operand::Var(lv) = limit
        && vars.contains(&lv)
    {
        return None;
    }
    let mut bctx = BranchVerifyCtx {
        iv,
        iv_pos,
        vars,
        arrays: Vec::new(),
        defined_vars: Vec::new(),
        saw_recur: false,
    };
    if !verify_branching_array_seq(f, cont_seq, &mut bctx)
        || !bctx.saw_recur
        || bctx.arrays.is_empty()
    {
        return None;
    }
    if let Operand::Var(lv) = limit
        && bctx.defined_vars.contains(&lv)
    {
        return None;
    }
    bctx.arrays.retain(|a| !bctx.defined_vars.contains(a));
    if bctx.arrays.is_empty() {
        return None;
    }
    Some(BranchingArrayLoop {
        cmp_op: *op,
        cmp_ty: *ty,
        cmp_args: args.clone(),
        if_dst: *if_dst,
        cont_seq,
        exit_seq,
        continue_on_true,
        iv,
        limit,
        hoisted_arrays: bctx.arrays,
    })
}

fn stmts_only_index_array(
    f: &Function,
    stmts: &[emela_lir::StmtId],
    arr: VarId,
    iv: VarId,
) -> bool {
    for &sid in stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                value:
                    Value::Builtin {
                        op: Builtin::ArrayGetOr | Builtin::ArrayLoadUnchecked,
                        args,
                    },
                on_suspend: None,
                ..
            } if args.first() == Some(&Operand::Var(arr))
                && args.get(1) == Some(&Operand::Var(iv))
                && args.get(2) != Some(&Operand::Var(arr)) => {}
            stmt if stmt_reads_var(stmt, arr) => return false,
            Stmt::If { then, else_, .. } => {
                if !seq_only_index_array_no_escape(f, *then, arr, iv)
                    || !seq_only_index_array_no_escape(f, *else_, arr, iv)
                {
                    return false;
                }
            }
            Stmt::Switch { cases, default, .. } => {
                if cases
                    .iter()
                    .any(|c| !seq_only_index_array_no_escape(f, c.body, arr, iv))
                    || default.is_some_and(|d| !seq_only_index_array_no_escape(f, d, arr, iv))
                {
                    return false;
                }
            }
            Stmt::Block { body, .. } => {
                if !seq_only_index_array_no_escape(f, *body, arr, iv) {
                    return false;
                }
            }
            Stmt::Loop { .. } | Stmt::Protect { .. } => return false,
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
    true
}

fn seq_only_index_array_no_escape(f: &Function, seq_id: SeqId, arr: VarId, iv: VarId) -> bool {
    let seq = &f.seqs[seq_id];
    if !stmts_only_index_array(f, &seq.stmts, arr, iv) {
        return false;
    }
    match &seq.term {
        Term::Recur(args) => !args.contains(&Operand::Var(arr)),
        Term::Yield(op) => op.as_ref() != Some(&Operand::Var(arr)),
        Term::Defect(_, _) | Term::Unwind | Term::Unreachable => true,
        Term::Return(_) | Term::Break { .. } | Term::Fail(_) => false,
    }
}

// ============================================================================
// Branchless If-Conversion (shared analysis for AArch64 CSEL/FCSEL & x86_64 CMOV/SSE2)
// ============================================================================

/// Value-producing pure `if (a <cmp> b) { then -> yield t } else { else_ -> yield e }`
/// eligible for speculative branchless selection (`CSEL`/`FCSEL` or `CMOV`/SSE2 blend).
pub(super) struct IfConvValue {
    pub(super) cmp_op: PrimOp,
    pub(super) cmp_ty: PrimTy,
    pub(super) cmp_args: Vec<Operand>,
    pub(super) dst: VarId,
    pub(super) then: SeqId,
    pub(super) else_: SeqId,
    pub(super) else_yield: Operand,
}

/// Pure, trap-free `If` tree whose leaves all execute `Term::Recur` on the enclosing loop.
pub(super) enum IfConvRecur {
    Leaf {
        seq_id: SeqId,
        stmts: Vec<emela_lir::StmtId>,
        args: Vec<Operand>,
    },
    Branch {
        prefix_stmts: Vec<emela_lir::StmtId>,
        cmp_op: PrimOp,
        cmp_ty: PrimTy,
        cmp_args: Vec<Operand>,
        then_seq: SeqId,
        else_seq: SeqId,
        then: Box<IfConvRecur>,
        else_: Box<IfConvRecur>,
    },
}

pub(super) struct IfConvRecurPlan {
    pub(super) tree: IfConvRecur,
    /// Indices `k` into `loop_vars` where every leaf computes `lv[k] + 1` (single-use I32).
    pub(super) common_inc_vars: Vec<usize>,
    /// Exact `StmtId`s skipped inside leaf emission because `common_inc_vars` or `deferred_ops` handle them.
    pub(super) skipped_inc_stmts: FxHashSet<emela_lir::StmtId>,
    /// Single-use `I32` `Add`/`Sub` leaf outputs deferred right to the `CSEL` site (eliminates spills!).
    pub(super) deferred_ops: FxHashMap<VarId, (PrimOp, Operand, Operand)>,
}

/// Alias-safety information gathered before register allocation so speculative arms never
/// clobber live loop variables, sibling leaf outputs, or outer comparison operands.
pub(super) struct IfConvProtection {
    pub(super) no_coalesce_seqs: FxHashSet<SeqId>,
    pub(super) protected_vars: FxHashSet<VarId>,
    /// Variables skipped by `common_inc_vars` / `deferred_ops` (need no pinned GPR!).
    pub(super) skipped_vars: FxHashSet<VarId>,
    /// Leaf `SeqId`s inside `IfConvRecur` whose non-deferred outputs are pinned to scratch `x13..=x15`.
    pub(super) recur_leaf_seqs: FxHashSet<SeqId>,
    /// Per-`IfConvRecur` list of non-deferred integer leaf output `VarId`s (up to 3 -> `x13, x14, x15`).
    pub(super) recur_leaf_output_groups: Vec<Vec<VarId>>,
}

fn value_is_speculatively_safe(f: &Function, value: &Value) -> bool {
    match value {
        Value::Const(_) | Value::Coerce(_) | Value::ListIsEmpty(_) => true,
        Value::Tag(v) => f.vars[*v].repr != Repr::Ref,
        Value::Prim { op, ty, args } => {
            if *ty == PrimTy::String {
                return false;
            }
            match op {
                PrimOp::Div | PrimOp::Rem => {
                    matches!(*ty, PrimTy::I32 | PrimTy::Pos)
                        && matches!(args.get(1), Some(Operand::Const(Const::Int(d))) if *d >= 2)
                }
                PrimOp::Add
                | PrimOp::Sub
                | PrimOp::Mul
                | PrimOp::Neg
                | PrimOp::Not
                | PrimOp::Eq
                | PrimOp::Ne
                | PrimOp::Lt
                | PrimOp::Le
                | PrimOp::Gt
                | PrimOp::Ge => true,
            }
        }
        Value::Builtin { op, args } => match op {
            Builtin::Int64FromInt
            | Builtin::Int64ToInt
            | Builtin::UIntFromIntBits
            | Builtin::UIntToIntBits
            | Builtin::UInt8ToInt
            | Builtin::UInt8FromIntBits
            | Builtin::UIntToInt64
            | Builtin::UInt64FromUInt
            | Builtin::UInt64FromInt64Bits
            | Builtin::UInt64ToInt64Bits
            | Builtin::IntBitAnd
            | Builtin::UIntBitAnd
            | Builtin::UInt8BitAnd
            | Builtin::IntBitOr
            | Builtin::UIntBitOr
            | Builtin::UInt8BitOr
            | Builtin::IntBitXor
            | Builtin::UIntBitXor
            | Builtin::UInt8BitXor
            | Builtin::IntBitNot
            | Builtin::UIntBitNot
            | Builtin::UInt8BitNot
            | Builtin::Int64BitAnd
            | Builtin::UInt64BitAnd
            | Builtin::Int64BitOr
            | Builtin::UInt64BitOr
            | Builtin::Int64BitXor
            | Builtin::UInt64BitXor
            | Builtin::Int64BitNot
            | Builtin::UInt64BitNot
            | Builtin::FloatFromInt => true,
            Builtin::IntShiftLeft
            | Builtin::IntShiftRight
            | Builtin::IntShiftRightUnsigned
            | Builtin::Int64ShiftLeft
            | Builtin::Int64ShiftRight
            | Builtin::Int64ShiftRightUnsigned
            | Builtin::UInt8ShiftLeft
            | Builtin::UInt8ShiftRight
            | Builtin::UIntShiftLeft
            | Builtin::UIntShiftRight
            | Builtin::UInt64ShiftLeft
            | Builtin::UInt64ShiftRight => {
                matches!(args.get(1), Some(Operand::Const(Const::Int(s))) if *s >= 0)
            }
            Builtin::StringLength
            | Builtin::StringByteSize
            | Builtin::StringAppend
            | Builtin::StringContains
            | Builtin::StringStartsWith
            | Builtin::StringEndsWith
            | Builtin::StringSplit
            | Builtin::StringChars
            | Builtin::StringJoin
            | Builtin::StringTrim
            | Builtin::StringCodePoints
            | Builtin::StringFromCodePoint
            | Builtin::StringAsciiLower
            | Builtin::StringAsciiUpper
            | Builtin::ShowNested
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
            | Builtin::FloatFloor
            | Builtin::FloatCeil
            | Builtin::FloatRound
            | Builtin::FloatTruncate
            | Builtin::BytesFromList
            | Builtin::BytesToList
            | Builtin::BytesSize
            | Builtin::BytesGetOr
            | Builtin::BytesGet
            | Builtin::BytesSlice
            | Builtin::BytesConcat
            | Builtin::BytesEncodeUtf8
            | Builtin::BytesDecodeValidUtf8
            | Builtin::ArrayFill
            | Builtin::ArrayStoreUnchecked
            | Builtin::ArrayFromList
            | Builtin::ArrayToList
            | Builtin::ArraySize
            | Builtin::ArrayGet
            | Builtin::ArraySet
            | Builtin::ArraySlice
            | Builtin::ArrayConcat
            | Builtin::Panic
            | Builtin::Todo
            | Builtin::Dbg
            | Builtin::Inspect
            | Builtin::CellNew
            | Builtin::CellGet
            | Builtin::CellSet
            | Builtin::ShowString
            | Builtin::DebugPrint
            | Builtin::AssertFail
            | Builtin::ArrayGetOr
            | Builtin::ArrayLoadUnchecked
            | Builtin::ArrayMapRange => false,
        },
        Value::Call { .. }
        | Value::Runtime { .. }
        | Value::Make { .. }
        | Value::Field { .. }
        | Value::Tuple(_)
        | Value::TupleGet { .. }
        | Value::List { .. }
        | Value::ListHead(_)
        | Value::ListTail(_)
        | Value::MakeClosure { .. }
        | Value::EnvGet { .. }
        | Value::EvLookup { .. }
        | Value::EvExtend { .. }
        | Value::FnRef(_)
        | Value::Closure(_)
        | Value::Handler { .. }
        | Value::Fiber { .. }
        | Value::IsError { .. }
        | Value::AsError { .. } => false,
    }
}

fn stmts_are_speculatively_safe(
    f: &Function,
    stmts: &[emela_lir::StmtId],
    use_counts: &FxHashMap<VarId, u32>,
    budget: &mut usize,
) -> bool {
    let mut i = 0;
    while i < stmts.len() {
        match &f.stmts[stmts[i]] {
            Stmt::Dup(_) | Stmt::Drop(_) => return false,
            Stmt::Let {
                value,
                on_suspend: None,
                ..
            } => {
                // Allow nested if-convertible value `If` chains (e.g. `if t==0 ... else if t==1 ...`).
                if i + 1 < stmts.len()
                    && match_if_conv_value_with_budget(f, stmts, i, use_counts, budget).is_some()
                {
                    i += 2;
                    continue;
                }
                if *budget == 0 || !value_is_speculatively_safe(f, value) {
                    return false;
                }
                *budget -= 1;
                i += 1;
            }
            Stmt::Let {
                on_suspend: Some(_),
                ..
            }
            | Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Protect { .. } => return false,
        }
    }
    true
}

fn match_if_conv_value_with_budget(
    f: &Function,
    stmts: &[emela_lir::StmtId],
    idx: usize,
    use_counts: &FxHashMap<VarId, u32>,
    budget: &mut usize,
) -> Option<IfConvValue> {
    if idx + 1 >= stmts.len() {
        return None;
    }
    let Stmt::Let {
        dst: Some(cond_var),
        value: Value::Prim { op, ty, args },
        on_suspend: None,
        ..
    } = &f.stmts[stmts[idx]]
    else {
        return None;
    };
    if !matches!(
        op,
        PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge
    ) || *ty == PrimTy::String
        || use_counts.get(cond_var).copied().unwrap_or(0) != 1
    {
        return None;
    }
    let Stmt::If {
        dst: Some(if_dst),
        cond: Operand::Var(if_var),
        then,
        else_,
    } = &f.stmts[stmts[idx + 1]]
    else {
        return None;
    };
    if if_var != cond_var || f.vars[*if_dst].repr == Repr::Void {
        return None;
    }
    let Term::Yield(Some(_)) = &f.seqs[*then].term else {
        return None;
    };
    let Term::Yield(Some(else_yield)) = &f.seqs[*else_].term else {
        return None;
    };
    let mut rem = *budget;
    if !stmts_are_speculatively_safe(f, &f.seqs[*then].stmts, use_counts, &mut rem)
        || !stmts_are_speculatively_safe(f, &f.seqs[*else_].stmts, use_counts, &mut rem)
    {
        return None;
    }
    *budget = rem;
    Some(IfConvValue {
        cmp_op: *op,
        cmp_ty: *ty,
        cmp_args: args.clone(),
        dst: *if_dst,
        then: *then,
        else_: *else_,
        else_yield: else_yield.clone(),
    })
}

pub(super) fn match_if_conv_value(
    f: &Function,
    stmts: &[emela_lir::StmtId],
    idx: usize,
    use_counts: &FxHashMap<VarId, u32>,
) -> Option<IfConvValue> {
    let mut budget = 16usize;
    match_if_conv_value_with_budget(f, stmts, idx, use_counts, &mut budget)
}

fn match_if_conv_recur_seq(
    f: &Function,
    seq_id: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
    loop_vars: &[VarId],
    depth_left: usize,
    budget: &mut usize,
) -> Option<IfConvRecur> {
    let seq = &f.seqs[seq_id];
    if let Term::Recur(args) = &seq.term {
        if args.len() != loop_vars.len() {
            return None;
        }
        let mut rem = *budget;
        if !stmts_are_speculatively_safe(f, &seq.stmts, use_counts, &mut rem) {
            return None;
        }
        *budget = rem;
        return Some(IfConvRecur::Leaf {
            seq_id,
            stmts: seq.stmts.clone(),
            args: args.clone(),
        });
    }
    if depth_left == 0 {
        return None;
    }
    // Check if the last two non-Dup/Drop statements form a nested `(cmp, If)` recur branch.
    let eff_indices: Vec<usize> = seq
        .stmts
        .iter()
        .enumerate()
        .filter(|&(_, &s)| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
        .map(|(i, _)| i)
        .collect();
    if eff_indices.len() < 2 {
        return None;
    }
    let cmp_pos = eff_indices[eff_indices.len() - 2];
    let if_pos = eff_indices[eff_indices.len() - 1];
    let Stmt::Let {
        dst: Some(cond_var),
        value: Value::Prim { op, ty, args },
        on_suspend: None,
        ..
    } = &f.stmts[seq.stmts[cmp_pos]]
    else {
        return None;
    };
    if !matches!(
        op,
        PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge
    ) || *ty == PrimTy::String
        || use_counts.get(cond_var).copied().unwrap_or(0) != 1
    {
        return None;
    }
    let Stmt::If {
        cond: Operand::Var(if_var),
        then,
        else_,
        ..
    } = &f.stmts[seq.stmts[if_pos]]
    else {
        return None;
    };
    if if_var != cond_var {
        return None;
    }
    let prefix = &seq.stmts[..cmp_pos];
    let mut rem = *budget;
    if !stmts_are_speculatively_safe(f, prefix, use_counts, &mut rem) {
        return None;
    }
    let then_node =
        match_if_conv_recur_seq(f, *then, use_counts, loop_vars, depth_left - 1, &mut rem)?;
    let else_node =
        match_if_conv_recur_seq(f, *else_, use_counts, loop_vars, depth_left - 1, &mut rem)?;
    *budget = rem;
    Some(IfConvRecur::Branch {
        prefix_stmts: prefix.to_vec(),
        cmp_op: *op,
        cmp_ty: *ty,
        cmp_args: args.clone(),
        then_seq: *then,
        else_seq: *else_,
        then: Box::new(then_node),
        else_: Box::new(else_node),
    })
}

fn collect_recur_leaves<'a>(
    node: &'a IfConvRecur,
    out: &mut Vec<(&'a [emela_lir::StmtId], &'a [Operand])>,
) {
    match node {
        IfConvRecur::Leaf { stmts, args, .. } => out.push((stmts.as_slice(), args.as_slice())),
        IfConvRecur::Branch { then, else_, .. } => {
            collect_recur_leaves(then, out);
            collect_recur_leaves(else_, out);
        }
    }
}

pub(super) fn match_if_conv_recur(
    f: &Function,
    stmts: &[emela_lir::StmtId],
    idx: usize,
    use_counts: &FxHashMap<VarId, u32>,
    loop_vars: &[VarId],
) -> Option<IfConvRecurPlan> {
    if idx + 1 >= stmts.len() || loop_vars.is_empty() {
        return None;
    }
    // Only match when no effective statements follow the `If` (both arms unconditionally `Recur`).
    if stmts[idx + 2..]
        .iter()
        .any(|&s| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
    {
        return None;
    }
    let Stmt::Let {
        dst: Some(cond_var),
        value: Value::Prim { op, ty, args },
        on_suspend: None,
        ..
    } = &f.stmts[stmts[idx]]
    else {
        return None;
    };
    if !matches!(
        op,
        PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge
    ) || *ty == PrimTy::String
        || use_counts.get(cond_var).copied().unwrap_or(0) != 1
    {
        return None;
    }
    let Stmt::If {
        cond: Operand::Var(if_var),
        then,
        else_,
        ..
    } = &f.stmts[stmts[idx + 1]]
    else {
        return None;
    };
    if if_var != cond_var {
        return None;
    }

    let mut budget = 24usize;
    let then_node = match_if_conv_recur_seq(f, *then, use_counts, loop_vars, 1, &mut budget)?;
    let else_node = match_if_conv_recur_seq(f, *else_, use_counts, loop_vars, 1, &mut budget)?;
    // Keep at least one top-level child as a leaf (handles all 2-way and `if / else if / else` chains
    // with zero extra staging registers on both AArch64 and x86_64!).
    if !matches!(then_node, IfConvRecur::Leaf { .. })
        && !matches!(else_node, IfConvRecur::Leaf { .. })
    {
        return None;
    }
    let tree = IfConvRecur::Branch {
        prefix_stmts: Vec::new(),
        cmp_op: *op,
        cmp_ty: *ty,
        cmp_args: args.clone(),
        then_seq: *then,
        else_seq: *else_,
        then: Box::new(then_node),
        else_: Box::new(else_node),
    };

    // Verify no cross-`loop_var` alias (e.g. `Recur(b, a)`), so each `lv[k]` can be selected in-place!
    let mut leaves = Vec::new();
    collect_recur_leaves(&tree, &mut leaves);
    for &(_, leaf_args) in &leaves {
        for (k, arg) in leaf_args.iter().enumerate() {
            if let Operand::Var(v) = arg
                && loop_vars.contains(v)
                && *v != loop_vars[k]
            {
                return None;
            }
        }
    }

    // Detect `lv[k] + 1` computed identically across every leaf (e.g. loop counter `i + 1`)
    // so we skip duplicate `add`s and emit a single `lv[k] += 1` after all leaves read old `lv[k]`.
    let mut common_inc_vars = Vec::new();
    let mut skipped_inc_stmts = FxHashSet::default();
    for (k, &lv) in loop_vars.iter().enumerate() {
        if f.vars[lv].repr != Repr::I32 {
            continue;
        }
        let mut inc_sids = Vec::with_capacity(leaves.len());
        let all_inc = leaves.iter().all(|&(leaf_stmts, leaf_args)| {
            let Operand::Var(v) = leaf_args[k] else {
                return false;
            };
            if use_counts.get(&v).copied().unwrap_or(0) != 1 {
                return false;
            }
            if let Some(&sid) = leaf_stmts.iter().find(|&&s| {
                matches!(
                    &f.stmts[s],
                    Stmt::Let {
                        dst: Some(d),
                        value: Value::Prim {
                            op: PrimOp::Add,
                            ty: PrimTy::I32 | PrimTy::Pos,
                            args,
                        },
                        on_suspend: None,
                        ..
                    } if *d == v
                        && ((args[0] == Operand::Var(lv)
                            && args[1] == Operand::Const(Const::Int(1)))
                            || (args[1] == Operand::Var(lv)
                                && args[0] == Operand::Const(Const::Int(1))))
                )
            }) {
                inc_sids.push(sid);
                true
            } else {
                false
            }
        });
        if all_inc {
            common_inc_vars.push(k);
            skipped_inc_stmts.extend(inc_sids);
        }
    }

    // Collect all `VarId`s defined inside any leaf so we know which operands are outer/loop values.
    let mut leaf_defined = FxHashSet::default();
    for &(leaf_stmts, _) in &leaves {
        for &sid in leaf_stmts {
            if let Some(d) = f.stmts[sid].dst() {
                leaf_defined.insert(d);
            }
        }
    }
    // Defer single-use `I32` `Add`/`Sub` leaf outputs whose inputs are live outside the leaves
    // (e.g. `ok + 1`, `rej + 1`, `fee_sum + fee`, `cnt + 1`) right to the `CSEL` site!
    let mut deferred_ops = FxHashMap::default();
    for &(leaf_stmts, leaf_args) in &leaves {
        for (k, arg) in leaf_args.iter().enumerate() {
            if common_inc_vars.contains(&k) {
                continue;
            }
            let Operand::Var(v) = *arg else {
                continue;
            };
            if f.vars[v].repr != Repr::I32 || use_counts.get(&v).copied().unwrap_or(0) != 1 {
                continue;
            }
            if let Some(&sid) = leaf_stmts.iter().find(|&&s| {
                matches!(
                    &f.stmts[s],
                    Stmt::Let {
                        dst: Some(d),
                        value: Value::Prim {
                            op: PrimOp::Add | PrimOp::Sub,
                            ty: PrimTy::I32 | PrimTy::Pos,
                            args,
                        },
                        on_suspend: None,
                        ..
                    } if *d == v
                        && args.iter().all(|a| match a {
                            Operand::Var(av) => !leaf_defined.contains(av),
                            Operand::Const(_) => true,
                        })
                )
            }) && let Stmt::Let {
                value: Value::Prim { op, args, .. },
                ..
            } = &f.stmts[sid]
            {
                deferred_ops.insert(v, (*op, args[0].clone(), args[1].clone()));
                skipped_inc_stmts.insert(sid);
            }
        }
    }

    Some(IfConvRecurPlan {
        tree,
        common_inc_vars,
        skipped_inc_stmts,
        deferred_ops,
    })
}

fn mark_seq_tree_no_coalesce(f: &Function, seq_id: SeqId, out: &mut FxHashSet<SeqId>) {
    out.insert(seq_id);
    for &sid in &f.seqs[seq_id].stmts {
        match &f.stmts[sid] {
            Stmt::If { then, else_, .. } => {
                mark_seq_tree_no_coalesce(f, *then, out);
                mark_seq_tree_no_coalesce(f, *else_, out);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    mark_seq_tree_no_coalesce(f, c.body, out);
                }
                if let Some(d) = default {
                    mark_seq_tree_no_coalesce(f, *d, out);
                }
            }
            Stmt::Block { body, .. } | Stmt::Loop { body, .. } => {
                mark_seq_tree_no_coalesce(f, *body, out);
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) | Stmt::Protect { .. } => {}
        }
    }
}

fn mark_recur_tree_protection(
    f: &Function,
    node: &IfConvRecur,
    plan: &IfConvRecurPlan,
    use_counts: &FxHashMap<VarId, u32>,
    prot: &mut IfConvProtection,
    leaf_outputs_out: &mut Vec<VarId>,
    leaf_seqs_out: &mut Vec<SeqId>,
) {
    match node {
        IfConvRecur::Leaf {
            seq_id,
            stmts,
            args,
        } => {
            prot.no_coalesce_seqs.insert(*seq_id);
            leaf_seqs_out.push(*seq_id);
            for (k, arg) in args.iter().enumerate() {
                if let Operand::Var(v) = arg {
                    if plan.common_inc_vars.contains(&k) {
                        prot.skipped_vars.insert(*v);
                    } else if plan.deferred_ops.contains_key(v) {
                        // AArch64 skips materializing deferred ops; x86_64 still evaluates them
                        // in leaves, so keep them in `protected_vars` for x86_64 scratch safety!
                        prot.skipped_vars.insert(*v);
                        prot.protected_vars.insert(*v);
                    } else {
                        prot.protected_vars.insert(*v);
                        // Track leaf-defined integer outputs for zero-spill scratch pinning (`x13..=x15`).
                        if !matches!(f.vars[*v].repr, Repr::Void | Repr::F64)
                            && stmts.iter().any(|&s| f.stmts[s].dst() == Some(*v))
                            && !leaf_outputs_out.contains(v)
                        {
                            leaf_outputs_out.push(*v);
                        }
                    }
                }
            }
            // Protect operands of deferred ops so they aren't clobbered by local scratch.
            for (op_a, op_b) in plan.deferred_ops.values().map(|(_, a, b)| (a, b)) {
                if let Operand::Var(v) = op_a {
                    prot.protected_vars.insert(*v);
                }
                if let Operand::Var(v) = op_b {
                    prot.protected_vars.insert(*v);
                }
            }
            // Also scan leaf stmts for nested `IfConvValue` (to protect their `cmp_args`).
            scan_stmts_for_if_conv(f, stmts, use_counts, None, prot);
        }
        IfConvRecur::Branch {
            prefix_stmts,
            cmp_args,
            then_seq,
            else_seq,
            then,
            else_,
            ..
        } => {
            prot.no_coalesce_seqs.insert(*then_seq);
            prot.no_coalesce_seqs.insert(*else_seq);
            for a in cmp_args {
                if let Operand::Var(v) = a {
                    prot.protected_vars.insert(*v);
                }
            }
            scan_stmts_for_if_conv(f, prefix_stmts, use_counts, None, prot);
            mark_recur_tree_protection(
                f,
                then,
                plan,
                use_counts,
                prot,
                leaf_outputs_out,
                leaf_seqs_out,
            );
            mark_recur_tree_protection(
                f,
                else_,
                plan,
                use_counts,
                prot,
                leaf_outputs_out,
                leaf_seqs_out,
            );
        }
    }
}

fn scan_stmts_for_if_conv(
    f: &Function,
    stmts: &[emela_lir::StmtId],
    use_counts: &FxHashMap<VarId, u32>,
    loop_vars: Option<&[VarId]>,
    prot: &mut IfConvProtection,
) {
    let mut idx = 0;
    while idx < stmts.len() {
        if let Some(lvs) = loop_vars
            && let Some(plan) = match_if_conv_recur(f, stmts, idx, use_counts, lvs)
        {
            let mut group = Vec::new();
            let mut lseqs = Vec::new();
            mark_recur_tree_protection(
                f, &plan.tree, &plan, use_counts, prot, &mut group, &mut lseqs,
            );
            if !group.is_empty() && group.len() <= 3 {
                prot.recur_leaf_seqs.extend(lseqs);
                prot.recur_leaf_output_groups.push(group);
            }
            idx += 2;
            continue;
        }
        if let Some(val_if) = match_if_conv_value(f, stmts, idx, use_counts) {
            if let Stmt::Let { dst: Some(cv), .. } = &f.stmts[stmts[idx]] {
                prot.skipped_vars.insert(*cv);
            }
            mark_seq_tree_no_coalesce(f, val_if.then, &mut prot.no_coalesce_seqs);
            mark_seq_tree_no_coalesce(f, val_if.else_, &mut prot.no_coalesce_seqs);
            for a in &val_if.cmp_args {
                if let Operand::Var(v) = a {
                    prot.protected_vars.insert(*v);
                }
            }
            scan_stmts_for_if_conv(f, &f.seqs[val_if.then].stmts, use_counts, None, prot);
            scan_stmts_for_if_conv(f, &f.seqs[val_if.else_].stmts, use_counts, None, prot);
            idx += 2;
            continue;
        }
        match &f.stmts[stmts[idx]] {
            Stmt::If { then, else_, .. } => {
                scan_stmts_for_if_conv(f, &f.seqs[*then].stmts, use_counts, loop_vars, prot);
                scan_stmts_for_if_conv(f, &f.seqs[*else_].stmts, use_counts, loop_vars, prot);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    scan_stmts_for_if_conv(f, &f.seqs[c.body].stmts, use_counts, loop_vars, prot);
                }
                if let Some(d) = default {
                    scan_stmts_for_if_conv(f, &f.seqs[*d].stmts, use_counts, loop_vars, prot);
                }
            }
            Stmt::Loop { vars, body, .. } => {
                scan_stmts_for_if_conv(f, &f.seqs[*body].stmts, use_counts, Some(vars), prot);
            }
            Stmt::Block { body, .. } => {
                scan_stmts_for_if_conv(f, &f.seqs[*body].stmts, use_counts, loop_vars, prot);
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) | Stmt::Protect { .. } => {}
        }
        idx += 1;
    }
}

pub(super) fn match_cons_list_builder(f: &Function) -> Option<ConsListBuilder> {
    let body = f.body?;
    if f.external.is_some() || f.suspends || f.fails || f.env.is_some() || f.params.len() > 8 {
        return None;
    }
    let mut def_depth = FxHashMap::default();
    let mut scores = FxHashMap::default();
    let mut use_counts = FxHashMap::default();
    for &p in &f.params {
        def_depth.insert(p, 0);
        *scores.entry(p).or_insert(0) += 4;
    }
    analyze_seq(f, body, 0, &mut def_depth, &mut scores, &mut use_counts);

    let bseq = &f.seqs[body];
    let Term::Return(Some(Operand::Var(ret_v))) = &bseq.term else {
        return None;
    };
    let eff: Vec<emela_lir::StmtId> = bseq
        .stmts
        .iter()
        .copied()
        .filter(|&s| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
        .collect();
    let loop_sid = *eff.last()?;
    let Stmt::Loop {
        dst: Some(loop_dst),
        vars,
        inits,
        body: loop_body,
    } = &f.stmts[loop_sid]
    else {
        return None;
    };
    if loop_dst != ret_v {
        return None;
    }
    let cl = match_canonical_loop(f, *loop_body, &use_counts)?;
    if !matches!(cl.cmp_ty, PrimTy::I32 | PrimTy::Pos) {
        return None;
    }
    let is_lt_guard = (cl.cmp_op == PrimOp::Lt && cl.continue_on_true)
        || (cl.cmp_op == PrimOp::Ge && !cl.continue_on_true);
    if !is_lt_guard {
        return None;
    }
    let Operand::Var(iv) = cl.cmp_args[0] else {
        return None;
    };
    let iv_pos = vars.iter().position(|&v| v == iv)?;
    let iv_init_param = match &inits[iv_pos] {
        Operand::Const(Const::Int(0)) => None,
        Operand::Var(p) => Some(f.params.iter().position(|&fp| fp == *p)?),
        _ => return None,
    };
    let limit = cl.cmp_args[1].clone();
    if let Operand::Var(lv) = &limit {
        // `limit` must be loop-invariant (a param or defined before the loop in `bseq`).
        let defined_before = f.params.contains(lv)
            || eff[..eff.len() - 1]
                .iter()
                .any(|&s| f.stmts[s].dst() == Some(*lv));
        if vars.contains(lv) || !defined_before {
            return None;
        }
    }

    // `exit_seq` must simply yield `acc`!
    let eseq = &f.seqs[cl.exit_seq];
    if eseq
        .stmts
        .iter()
        .any(|&s| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
    {
        return None;
    }
    let Term::Yield(Some(Operand::Var(acc))) = &eseq.term else {
        return None;
    };
    let acc_pos = vars.iter().position(|&v| v == *acc)?;
    if acc_pos == iv_pos || use_counts.get(acc).copied().unwrap_or(0) != 2 {
        return None;
    }
    // `inits[acc_pos]` must be either a local `[]` or a parameter (verified `[]` at the call site).
    let Operand::Var(init_acc_v) = inits[acc_pos] else {
        return None;
    };
    let is_local_empty_list = eff[..eff.len() - 1].iter().any(|&s| {
        matches!(
            &f.stmts[s],
            Stmt::Let {
                dst: Some(d),
                value: Value::List { elems, tail: None },
                on_suspend: None,
                ..
            } if *d == init_acc_v && elems.is_empty()
        )
    });
    let acc_init_param = if is_local_empty_list {
        None
    } else {
        Some(f.params.iter().position(|&fp| fp == init_acc_v)?)
    };

    // `recur_seq` must increment `iv` by +1 and prepend a single element `[elem, ..acc]`!
    let rseq = &f.seqs[cl.recur_seq];
    let Operand::Var(iv_next) = cl.recur_args[iv_pos] else {
        return None;
    };
    let iv_is_plus_one = rseq.stmts.iter().any(|&s| {
        matches!(
            &f.stmts[s],
            Stmt::Let {
                dst: Some(d),
                value: Value::Prim {
                    op: PrimOp::Add,
                    ty: PrimTy::I32 | PrimTy::Pos,
                    args,
                },
                on_suspend: None,
                ..
            } if *d == iv_next
                && ((args[0] == Operand::Var(iv) && args[1] == Operand::Const(Const::Int(1)))
                    || (args[1] == Operand::Var(iv) && args[0] == Operand::Const(Const::Int(1))))
        )
    });
    if !iv_is_plus_one {
        return None;
    }
    let Operand::Var(acc_next) = cl.recur_args[acc_pos] else {
        return None;
    };
    if use_counts.get(&acc_next).copied().unwrap_or(0) != 1 {
        return None;
    }
    let mut elem_is_ref = false;
    let has_single_cons = rseq.stmts.iter().any(|&s| match &f.stmts[s] {
        Stmt::Let {
            dst: Some(d),
            value: Value::List {
                elems,
                tail: Some(t),
            },
            on_suspend: None,
            ..
        } if *d == acc_next && elems.len() == 1 && *t == Operand::Var(*acc) => {
            elem_is_ref = operand_repr(f, &elems[0]) == Repr::Ref;
            true
        }
        Stmt::Let { .. }
        | Stmt::If { .. }
        | Stmt::Switch { .. }
        | Stmt::Loop { .. }
        | Stmt::Block { .. }
        | Stmt::Protect { .. }
        | Stmt::Dup(_)
        | Stmt::Drop(_) => false,
    });
    if !has_single_cons {
        return None;
    }
    if rseq
        .stmts
        .iter()
        .any(|&s| matches!(f.stmts[s], Stmt::Dup(v) | Stmt::Drop(v) if v == *acc || v == acc_next))
        || seq_has_rc_ops(f, cl.exit_seq)
    {
        return None;
    }
    Some(ConsListBuilder {
        loop_body: *loop_body,
        iv,
        acc: *acc,
        limit,
        cons_dst: acc_next,
        iv_init_param,
        acc_init_param,
        elem_is_ref,
    })
}

pub(super) fn call_args_match_fused_builder(
    f: &Function,
    stmts_before: &[emela_lir::StmtId],
    call_args: &[Operand],
    fb: &ConsListBuilder,
) -> bool {
    if let Some(iv_p) = fb.iv_init_param
        && call_args.get(iv_p) != Some(&Operand::Const(Const::Int(0)))
    {
        return false;
    }
    if let Some(acc_p) = fb.acc_init_param {
        let Some(Operand::Var(v)) = call_args.get(acc_p) else {
            return false;
        };
        let is_empty = stmts_before.iter().any(|&s| {
            matches!(
                &f.stmts[s],
                Stmt::Let {
                    dst: Some(d),
                    value: Value::List { elems, tail: None },
                    on_suspend: None,
                    ..
                } if *d == *v && elems.is_empty()
            )
        });
        if !is_empty {
            return false;
        }
    }
    true
}

fn count_var_rc_ops_in_fn(f: &Function, target: VarId) -> (u32, u32) {
    fn walk(f: &Function, seq_id: SeqId, target: VarId, dups: &mut u32, drops: &mut u32) {
        for &sid in &f.seqs[seq_id].stmts {
            match &f.stmts[sid] {
                Stmt::Dup(v) if *v == target => *dups += 1,
                Stmt::Drop(v) if *v == target => *drops += 1,
                Stmt::If { then, else_, .. } => {
                    walk(f, *then, target, dups, drops);
                    walk(f, *else_, target, dups, drops);
                }
                Stmt::Switch { cases, default, .. } => {
                    for c in cases {
                        walk(f, c.body, target, dups, drops);
                    }
                    if let Some(d) = default {
                        walk(f, *d, target, dups, drops);
                    }
                }
                Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                    walk(f, *body, target, dups, drops);
                }
                Stmt::Protect { body, cleanup, .. } => {
                    walk(f, *body, target, dups, drops);
                    walk(f, *cleanup, target, dups, drops);
                }
                Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => {}
            }
        }
    }
    let Some(body) = f.body else {
        return (0, 0);
    };
    let (mut dups, mut drops) = (0, 0);
    walk(f, body, target, &mut dups, &mut drops);
    (dups, drops)
}

pub(super) fn match_array_from_list_call_fusion(
    f: &Function,
    stmts: &[emela_lir::StmtId],
    idx: usize,
    use_counts: &FxHashMap<VarId, u32>,
) -> Option<(FnId, Vec<Operand>, Option<VarId>, usize)> {
    let Stmt::Let {
        dst: Some(list_v),
        value:
            Value::Call {
                callee: Callee::Direct(cid),
                args,
                on_fail: None,
                ..
            },
        on_suspend: None,
        ..
    } = &f.stmts[stmts[idx]]
    else {
        return None;
    };
    let (dups, drops) = count_var_rc_ops_in_fn(f, *list_v);
    if dups != 0 || use_counts.get(list_v).copied().unwrap_or(0) != 1 + drops {
        return None;
    }
    let mut j = idx + 1;
    while j < stmts.len() && matches!(f.stmts[stmts[j]], Stmt::Dup(_) | Stmt::Drop(_)) {
        if matches!(f.stmts[stmts[j]], Stmt::Dup(v) if v == *list_v) {
            return None;
        }
        j += 1;
    }
    if j >= stmts.len() {
        return None;
    }
    let Stmt::Let {
        dst: arr_dst,
        value:
            Value::Builtin {
                op: Builtin::ArrayFromList,
                args: afl_args,
            },
        on_suspend: None,
        ..
    } = &f.stmts[stmts[j]]
    else {
        return None;
    };
    if afl_args.first() != Some(&Operand::Var(*list_v)) {
        return None;
    }
    Some((*cid, args.clone(), *arr_dst, j + 1 - idx))
}

fn collect_needed_fused_builders_in_seq(
    f: &Function,
    seq_id: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
    candidates: &FxHashMap<FnId, ConsListBuilder>,
    needed: &mut FxHashSet<FnId>,
) {
    let stmts = &f.seqs[seq_id].stmts;
    for idx in 0..stmts.len() {
        if let Some((cid, call_args, _, _)) =
            match_array_from_list_call_fusion(f, stmts, idx, use_counts)
            && let Some(cb) = candidates.get(&cid)
            && call_args_match_fused_builder(f, &stmts[..idx], &call_args, cb)
        {
            needed.insert(cid);
        }
        match &f.stmts[stmts[idx]] {
            Stmt::If { then, else_, .. } => {
                collect_needed_fused_builders_in_seq(f, *then, use_counts, candidates, needed);
                collect_needed_fused_builders_in_seq(f, *else_, use_counts, candidates, needed);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    collect_needed_fused_builders_in_seq(f, c.body, use_counts, candidates, needed);
                }
                if let Some(d) = default {
                    collect_needed_fused_builders_in_seq(f, *d, use_counts, candidates, needed);
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                collect_needed_fused_builders_in_seq(f, *body, use_counts, candidates, needed);
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) | Stmt::Protect { .. } => {}
        }
    }
}

pub(super) fn collect_fused_array_builders(m: &Module) -> FxHashMap<FnId, ConsListBuilder> {
    let mut candidates = FxHashMap::default();
    for (id, f) in m.functions.iter() {
        if f.suspends || f.fails || f.body.is_some_and(|b| seq_has_control_edges(f, b)) {
            continue;
        }
        if let Some(cb) = match_cons_list_builder(f) {
            candidates.insert(id, cb);
        }
    }
    if candidates.is_empty() {
        return FxHashMap::default();
    }
    let mut needed = FxHashSet::default();
    for (_, f) in m.functions.iter() {
        let Some(body) = f.body else {
            continue;
        };
        let mut def_depth = FxHashMap::default();
        let mut scores = FxHashMap::default();
        let mut use_counts = FxHashMap::default();
        for &p in &f.params {
            def_depth.insert(p, 0);
        }
        analyze_seq(f, body, 0, &mut def_depth, &mut scores, &mut use_counts);
        collect_needed_fused_builders_in_seq(f, body, &use_counts, &candidates, &mut needed);
    }
    candidates.retain(|id, _| needed.contains(id));
    candidates
}

pub(super) fn collect_if_conv_protection(
    f: &Function,
    body: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
) -> IfConvProtection {
    let mut prot = IfConvProtection {
        no_coalesce_seqs: FxHashSet::default(),
        protected_vars: FxHashSet::default(),
        skipped_vars: FxHashSet::default(),
        recur_leaf_seqs: FxHashSet::default(),
        recur_leaf_output_groups: Vec::new(),
    };
    scan_stmts_for_if_conv(f, &f.seqs[body].stmts, use_counts, None, &mut prot);
    prot
}

fn stmt_is_barrier_for_caller_saved(f: &Function, stmt: &Stmt) -> bool {
    if stmt_has_control_edges(stmt) {
        return true;
    }
    match stmt {
        Stmt::Let { dst, value, .. } => {
            if matches!(value, Value::EvLookup { .. } | Value::Handler { .. })
                || matches!(value, Value::EvExtend { base, bindings } if base.is_some() || !bindings.is_empty())
                || matches!(
                    value,
                    Value::Builtin {
                        op: Builtin::BytesFromList
                            | Builtin::BytesToList
                            | Builtin::BytesGetOr
                            | Builtin::BytesGet
                            | Builtin::BytesSlice
                            | Builtin::BytesConcat
                            | Builtin::CellNew
                            | Builtin::CellSet,
                        ..
                    }
                )
            {
                return true;
            }
            !value_is_pure_fast_step(f, *dst, value)
        }
        Stmt::If { .. } | Stmt::Switch { .. } | Stmt::Loop { .. } | Stmt::Block { .. } => true,
        Stmt::Drop(_) => true,
        Stmt::Dup(_) | Stmt::Protect { .. } => false,
    }
}

fn count_term_var_reads(term: &Term, target: VarId) -> u32 {
    let op_cnt = |o: &Operand| u32::from(*o == Operand::Var(target));
    match term {
        Term::Yield(Some(o)) | Term::Return(Some(o)) | Term::Break { value: Some(o), .. } => {
            op_cnt(o)
        }
        Term::Recur(args) => args.iter().map(op_cnt).sum(),
        Term::Defect(o, _) | Term::Fail(o) => op_cnt(o),
        Term::Yield(None)
        | Term::Return(None)
        | Term::Break { value: None, .. }
        | Term::Unwind
        | Term::Unreachable => 0,
    }
}

fn count_seq_var_reads_deep(f: &Function, seq_id: SeqId, target: VarId) -> u32 {
    let seq = &f.seqs[seq_id];
    let mut sum = count_term_var_reads(&seq.term, target);
    for &sid in &seq.stmts {
        sum += count_stmt_var_reads_deep(f, &f.stmts[sid], target);
    }
    sum
}

// Inlined branches and blocks can still read the old induction variable
// after a temporary has computed the next iteration's value.
fn count_stmt_var_reads_deep(f: &Function, stmt: &Stmt, target: VarId) -> u32 {
    let mut sum = count_stmt_var_reads(stmt, target);
    match stmt {
        Stmt::If { then, else_, .. } => {
            sum += count_seq_var_reads_deep(f, *then, target);
            sum += count_seq_var_reads_deep(f, *else_, target);
        }
        Stmt::Switch { cases, default, .. } => {
            for c in cases {
                sum += count_seq_var_reads_deep(f, c.body, target);
            }
            if let Some(d) = default {
                sum += count_seq_var_reads_deep(f, *d, target);
            }
        }
        Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
            sum += count_seq_var_reads_deep(f, *body, target);
        }
        Stmt::Let {
            on_defect, value, ..
        } => {
            if let Some(body) = on_defect {
                sum += count_seq_var_reads_deep(f, *body, target);
            }
            if let Value::Call {
                on_fail: Some(emela_lir::OnFail::Handle { body, .. }),
                ..
            } = value
            {
                sum += count_seq_var_reads_deep(f, *body, target);
            }
        }
        Stmt::Protect { body, cleanup, .. } => {
            sum += count_seq_var_reads_deep(f, *body, target);
            sum += count_seq_var_reads_deep(f, *cleanup, target);
        }
        Stmt::Dup(_) | Stmt::Drop(_) => {}
    }
    sum
}

fn is_fused_madd_mul(
    f: &Function,
    stmts: &[emela_lir::StmtId],
    idx: usize,
    use_counts: &FxHashMap<VarId, u32>,
) -> bool {
    if idx + 1 >= stmts.len() {
        return false;
    }
    let Stmt::Let {
        dst: Some(mul_var),
        value:
            Value::Prim {
                op: PrimOp::Mul,
                ty: mul_ty,
                ..
            },
        on_suspend: None,
        ..
    } = &f.stmts[stmts[idx]]
    else {
        return false;
    };
    if !matches!(
        mul_ty,
        PrimTy::I32 | PrimTy::Pos | PrimTy::I64 | PrimTy::U32 | PrimTy::U64
    ) || use_counts.get(mul_var).copied().unwrap_or(0) != 1
    {
        return false;
    }
    matches!(
        &f.stmts[stmts[idx + 1]],
        Stmt::Let {
            dst: Some(_),
            value: Value::Prim {
                op: PrimOp::Add,
                ty: add_ty,
                args: add_args,
            },
            on_suspend: None,
            ..
        } if add_ty == mul_ty
            && (add_args[0] == Operand::Var(*mul_var) || add_args[1] == Operand::Var(*mul_var))
    )
}

/// Assigns straight-line, call-free local integer temporaries (including branchless `IfConvValue`
/// results!) within each `Seq` to caller-saved scratch registers (`pool`), passing non-overlapping
/// sub-pools into `IfConvValue` children and reusing registers across disjoint `If`/`Switch` arms!
#[allow(clippy::too_many_arguments)]
pub(super) fn assign_call_free_seq_locals<R: Copy + PartialEq>(
    f: &Function,
    seq_id: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
    coalesced: &FxHashMap<VarId, VarId>,
    protected_vars: &FxHashSet<VarId>,
    skipped_vars: &FxHashSet<VarId>,
    skip_fused_madd: bool,
    pool: &[R],
    out: &mut FxHashMap<VarId, R>,
) {
    let seq = &f.seqs[seq_id];
    let is_if_conv_at = |if_idx: usize| -> bool {
        if_idx > 0 && match_if_conv_value(f, &seq.stmts, if_idx - 1, use_counts).is_some()
    };
    // Collect eligible local integer/ref intervals `(def_idx, last_use_idx, var)` in this `Seq`.
    let mut intervals: Vec<(usize, usize, VarId)> = Vec::new();
    for (def_idx, &sid) in seq.stmts.iter().enumerate() {
        let candidate_var = match &f.stmts[sid] {
            Stmt::Let {
                dst: Some(v),
                value,
                on_suspend: None,
                ..
            } if !matches!(value, Value::List { .. } | Value::Runtime { .. }) => Some(*v),
            Stmt::If { dst: Some(v), .. } if is_if_conv_at(def_idx) => Some(*v),
            Stmt::Let { .. }
            | Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Dup(_)
            | Stmt::Drop(_)
            | Stmt::Protect { .. } => None,
        };
        if let Some(v) = candidate_var {
            if coalesced.contains_key(&v)
                || protected_vars.contains(&v)
                || skipped_vars.contains(&v)
                || out.contains_key(&v)
                || matches!(f.vars[v].repr, Repr::Void | Repr::F64)
                || (skip_fused_madd && is_fused_madd_mul(f, &seq.stmts, def_idx, use_counts))
            {
                continue;
            }
            let total_uses = use_counts.get(&v).copied().unwrap_or(0);
            if total_uses == 0 {
                continue;
            }
            let mut local_uses = 0u32;
            let mut last_use = def_idx;
            let mut crossed_barrier = false;
            for (u_idx, &u_sid) in seq.stmts.iter().enumerate().skip(def_idx + 1) {
                let is_multi_call_stmt = matches!(
                    &f.stmts[u_sid],
                    Stmt::Let {
                        value: Value::Make { .. }
                            | Value::List { .. }
                            | Value::Tuple(_)
                            | Value::MakeClosure { .. }
                            | Value::Runtime { .. },
                        ..
                    }
                ) || matches!(
                    &f.stmts[u_sid],
                    Stmt::Let {
                        value: Value::Call { args, .. },
                        ..
                    } if args.len() > 3
                );
                if is_multi_call_stmt {
                    crossed_barrier = true;
                    break;
                }
                let is_if_conv = is_if_conv_at(u_idx);
                let c = if is_if_conv && let Stmt::If { then, else_, .. } = &f.stmts[u_sid] {
                    count_stmt_var_reads(&f.stmts[u_sid], v)
                        + count_seq_var_reads_deep(f, *then, v)
                        + count_seq_var_reads_deep(f, *else_, v)
                } else {
                    count_stmt_var_reads(&f.stmts[u_sid], v)
                };
                if c > 0 {
                    local_uses += c;
                    last_use = u_idx;
                }
                if local_uses < total_uses
                    && !is_if_conv
                    && stmt_is_barrier_for_caller_saved(f, &f.stmts[u_sid])
                {
                    crossed_barrier = true;
                    break;
                }
            }
            if !crossed_barrier {
                let tc = count_term_var_reads(&seq.term, v);
                if tc > 0 {
                    local_uses += tc;
                    last_use = seq.stmts.len();
                }
            }
            if !crossed_barrier && local_uses == total_uses {
                intervals.push((def_idx, last_use, v));
            }
        }
    }
    // Linear-scan greedy coloring over `pool` within this `Seq`.
    // Keep intervals with `a_end >= start` active so a statement's dst never aliases its own input!
    let mut assigned_intervals: Vec<(usize, usize, R)> = Vec::new();
    let mut active: Vec<(usize, R)> = Vec::new();
    for (start, end, v) in intervals {
        active.retain(|&(a_end, _)| a_end >= start);
        if let Some(&reg) = pool.iter().find(|r| !active.iter().any(|(_, ar)| ar == *r)) {
            out.insert(v, reg);
            active.push((end, reg));
            assigned_intervals.push((start, end, reg));
        }
    }

    for (s_idx, &sid) in seq.stmts.iter().enumerate() {
        match &f.stmts[sid] {
            Stmt::If { then, else_, .. } => {
                // For call-free `IfConvValue` statements, exclude any outer scratch registers
                // currently live at `s_idx` (including `If.dst`!) so children never clobber them!
                let child_pool_storage: Vec<R>;
                let child_pool: &[R] = if is_if_conv_at(s_idx) {
                    child_pool_storage = pool
                        .iter()
                        .copied()
                        .filter(|r| {
                            !assigned_intervals
                                .iter()
                                .any(|&(st, en, ar)| ar == *r && st <= s_idx && s_idx <= en)
                        })
                        .collect();
                    &child_pool_storage
                } else {
                    pool
                };
                assign_call_free_seq_locals(
                    f,
                    *then,
                    use_counts,
                    coalesced,
                    protected_vars,
                    skipped_vars,
                    skip_fused_madd,
                    child_pool,
                    out,
                );
                assign_call_free_seq_locals(
                    f,
                    *else_,
                    use_counts,
                    coalesced,
                    protected_vars,
                    skipped_vars,
                    skip_fused_madd,
                    child_pool,
                    out,
                );
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    assign_call_free_seq_locals(
                        f,
                        c.body,
                        use_counts,
                        coalesced,
                        protected_vars,
                        skipped_vars,
                        skip_fused_madd,
                        pool,
                        out,
                    );
                }
                if let Some(d) = default {
                    assign_call_free_seq_locals(
                        f,
                        *d,
                        use_counts,
                        coalesced,
                        protected_vars,
                        skipped_vars,
                        skip_fused_madd,
                        pool,
                        out,
                    );
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                assign_call_free_seq_locals(
                    f,
                    *body,
                    use_counts,
                    coalesced,
                    protected_vars,
                    skipped_vars,
                    skip_fused_madd,
                    pool,
                    out,
                );
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) | Stmt::Protect { .. } => {}
        }
    }
}

/// Assigns straight-line, call-free local `Repr::F64` temporaries within each `Seq` to
/// scratch FP registers (`pool`), returning the maximum number of distinct pool slots used.
pub(super) fn assign_call_free_seq_f64_locals<R: Copy + PartialEq>(
    f: &Function,
    seq_id: SeqId,
    use_counts: &FxHashMap<VarId, u32>,
    coalesced: &FxHashMap<VarId, VarId>,
    protected_vars: &FxHashSet<VarId>,
    pool: &[R],
    out: &mut FxHashMap<VarId, R>,
) -> usize {
    let seq = &f.seqs[seq_id];
    let mut intervals: Vec<(usize, usize, VarId)> = Vec::new();
    for (def_idx, &sid) in seq.stmts.iter().enumerate() {
        if let Stmt::Let {
            dst: Some(v),
            on_suspend: None,
            ..
        } = &f.stmts[sid]
        {
            if coalesced.contains_key(v)
                || protected_vars.contains(v)
                || out.contains_key(v)
                || f.vars[*v].repr != Repr::F64
            {
                continue;
            }
            let total_uses = use_counts.get(v).copied().unwrap_or(0);
            if total_uses == 0 {
                continue;
            }
            let mut local_uses = 0u32;
            let mut last_use = def_idx;
            let mut crossed_barrier = false;
            for (u_idx, &u_sid) in seq.stmts.iter().enumerate().skip(def_idx + 1) {
                let c = count_stmt_var_reads(&f.stmts[u_sid], *v);
                if c > 0 {
                    local_uses += c;
                    last_use = u_idx;
                }
                if local_uses < total_uses && stmt_is_barrier_for_caller_saved(f, &f.stmts[u_sid]) {
                    crossed_barrier = true;
                    break;
                }
            }
            if !crossed_barrier {
                let tc = count_term_var_reads(&seq.term, *v);
                if tc > 0 {
                    local_uses += tc;
                    last_use = seq.stmts.len();
                }
            }
            if !crossed_barrier && local_uses == total_uses {
                intervals.push((def_idx, last_use, *v));
            }
        }
    }
    let mut max_used = 0usize;
    let mut active: Vec<(usize, R)> = Vec::new();
    for (start, end, v) in intervals {
        active.retain(|&(a_end, _)| a_end >= start);
        if let Some((slot_idx, &reg)) = pool
            .iter()
            .enumerate()
            .find(|(_, r)| !active.iter().any(|(_, ar)| ar == *r))
        {
            out.insert(v, reg);
            active.push((end, reg));
            max_used = max_used.max(slot_idx + 1);
        }
    }

    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::If { then, else_, .. } => {
                max_used = max_used.max(assign_call_free_seq_f64_locals(
                    f,
                    *then,
                    use_counts,
                    coalesced,
                    protected_vars,
                    pool,
                    out,
                ));
                max_used = max_used.max(assign_call_free_seq_f64_locals(
                    f,
                    *else_,
                    use_counts,
                    coalesced,
                    protected_vars,
                    pool,
                    out,
                ));
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    max_used = max_used.max(assign_call_free_seq_f64_locals(
                        f,
                        c.body,
                        use_counts,
                        coalesced,
                        protected_vars,
                        pool,
                        out,
                    ));
                }
                if let Some(d) = default {
                    max_used = max_used.max(assign_call_free_seq_f64_locals(
                        f,
                        *d,
                        use_counts,
                        coalesced,
                        protected_vars,
                        pool,
                        out,
                    ));
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                max_used = max_used.max(assign_call_free_seq_f64_locals(
                    f,
                    *body,
                    use_counts,
                    coalesced,
                    protected_vars,
                    pool,
                    out,
                ));
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) | Stmt::Protect { .. } => {}
        }
    }
    max_used
}

pub(super) fn collect_loop_int_consts(
    f: &Function,
    seq_id: SeqId,
    in_loop: bool,
    counts: &mut FxHashMap<u64, u32>,
) {
    let record_op = |op: &Operand, is_cmp_or_add: bool, counts: &mut FxHashMap<u64, u32>| {
        let val = match op {
            Operand::Const(Const::Int(i)) => {
                if is_cmp_or_add && (0..4096).contains(i) {
                    return;
                }
                if *i >= 0 && *i <= 0xFFFF && !is_cmp_or_add {
                    // Single `movz` is cheap unless used repeatedly inside a loop; still hoist > 4095!
                    if *i < 4096 {
                        return;
                    }
                }
                (*i as i64) as u64
            }
            Operand::Const(Const::Int64(i)) => {
                if is_cmp_or_add && (0..4096).contains(i) {
                    return;
                }
                if *i >= 0 && *i < 4096 {
                    return;
                }
                *i as u64
            }
            Operand::Var(_)
            | Operand::Const(Const::Float(_) | Const::Bool(_) | Const::String(_) | Const::Unit) => {
                return;
            }
        };
        // Weight multi-instruction constants (> 16-bit) higher since hoisting saves 2+ insts per use!
        let weight = if val <= 0xFFFF || (!val) <= 0xFFFF {
            1
        } else {
            3
        };
        *counts.entry(val).or_insert(0) += weight;
    };
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let { value, .. } => match value {
                Value::Prim { op, ty, args }
                    if in_loop && !matches!(ty, PrimTy::F64 | PrimTy::String) =>
                {
                    if matches!(op, PrimOp::Div | PrimOp::Rem)
                        && matches!(*ty, PrimTy::I32 | PrimTy::Pos)
                        && let Operand::Const(Const::Int(d)) = args[1]
                        && d >= 2
                    {
                        let (m_u32, _) = magic_u32_for_signed_div32(d);
                        let w = if m_u32 > 0xFFFF { 3 } else { 1 };
                        *counts.entry(m_u32 as u64).or_insert(0) += w;
                    } else if *op == PrimOp::Mul {
                        for a in args {
                            // Don't hoist strength-reduced small multipliers (`2^s`, `2^s+1`, `2^s-1`).
                            let is_strength_reduced = matches!(
                                a,
                                Operand::Const(Const::Int(c))
                                    if matches!(*c, 0 | 1 | 2 | 3 | 4 | 5 | 7 | 8 | 9 | 15 | 16 | 17 | 31 | 32 | 33 | 63 | 64 | 65)
                            );
                            if !is_strength_reduced {
                                record_op(a, false, counts);
                            }
                        }
                    } else {
                        let is_imm12_op = matches!(
                            op,
                            PrimOp::Add
                                | PrimOp::Sub
                                | PrimOp::Eq
                                | PrimOp::Ne
                                | PrimOp::Lt
                                | PrimOp::Le
                                | PrimOp::Gt
                                | PrimOp::Ge
                        );
                        for a in args {
                            record_op(a, is_imm12_op, counts);
                        }
                    }
                }
                Value::Const(_)
                | Value::Prim { .. }
                | Value::Builtin { .. }
                | Value::Call { .. }
                | Value::Runtime { .. }
                | Value::Make { .. }
                | Value::Field { .. }
                | Value::Tag(_)
                | Value::Coerce(_)
                | Value::Tuple(_)
                | Value::TupleGet { .. }
                | Value::List { .. }
                | Value::ListIsEmpty(_)
                | Value::ListHead(_)
                | Value::ListTail(_)
                | Value::MakeClosure { .. }
                | Value::EnvGet { .. }
                | Value::EvLookup { .. }
                | Value::EvExtend { .. }
                | Value::FnRef(_)
                | Value::Closure(_)
                | Value::Handler { .. }
                | Value::Fiber { .. }
                | Value::IsError { .. }
                | Value::AsError { .. } => {}
            },
            Stmt::If { then, else_, .. } => {
                collect_loop_int_consts(f, *then, in_loop, counts);
                collect_loop_int_consts(f, *else_, in_loop, counts);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    collect_loop_int_consts(f, c.body, in_loop, counts);
                }
                if let Some(d) = default {
                    collect_loop_int_consts(f, *d, in_loop, counts);
                }
            }
            Stmt::Loop { body, .. } => {
                collect_loop_int_consts(f, *body, true, counts);
            }
            Stmt::Block { body, .. } => {
                collect_loop_int_consts(f, *body, in_loop, counts);
            }
            Stmt::Dup(_) | Stmt::Drop(_) | Stmt::Protect { .. } => {}
        }
    }
}

pub(super) fn collect_loop_f64_consts(
    f: &Function,
    seq_id: SeqId,
    in_loop: bool,
    counts: &mut FxHashMap<u64, u32>,
) {
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let { value, .. } => match value {
                Value::Const(Const::Float(v)) if in_loop => {
                    *counts.entry(v.to_bits()).or_insert(0) += 1;
                }
                Value::Prim { args, .. } | Value::Builtin { args, .. } => {
                    if in_loop {
                        for a in args {
                            if let Operand::Const(Const::Float(v)) = a {
                                *counts.entry(v.to_bits()).or_insert(0) += 1;
                            }
                        }
                    }
                }
                Value::Const(_)
                | Value::Call { .. }
                | Value::Runtime { .. }
                | Value::Make { .. }
                | Value::Field { .. }
                | Value::Tag(_)
                | Value::Coerce(_)
                | Value::Tuple(_)
                | Value::TupleGet { .. }
                | Value::List { .. }
                | Value::ListIsEmpty(_)
                | Value::ListHead(_)
                | Value::ListTail(_)
                | Value::MakeClosure { .. }
                | Value::EnvGet { .. }
                | Value::EvLookup { .. }
                | Value::EvExtend { .. }
                | Value::FnRef(_)
                | Value::Closure(_)
                | Value::Handler { .. }
                | Value::Fiber { .. }
                | Value::IsError { .. }
                | Value::AsError { .. } => {}
            },
            Stmt::If { then, else_, .. } => {
                collect_loop_f64_consts(f, *then, in_loop, counts);
                collect_loop_f64_consts(f, *else_, in_loop, counts);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    collect_loop_f64_consts(f, c.body, in_loop, counts);
                }
                if let Some(d) = default {
                    collect_loop_f64_consts(f, *d, in_loop, counts);
                }
            }
            Stmt::Loop { body, .. } => {
                collect_loop_f64_consts(f, *body, true, counts);
            }
            Stmt::Block { body, .. } => {
                collect_loop_f64_consts(f, *body, in_loop, counts);
            }
            Stmt::Dup(_) | Stmt::Drop(_) | Stmt::Protect { .. } => {}
        }
    }
}

fn extract_arm_result_op(term: &Term, break_label: Option<LabelId>) -> Option<&Operand> {
    match term {
        Term::Yield(Some(op)) => Some(op),
        Term::Break {
            label,
            value: Some(op),
        } if break_label == Some(*label) => Some(op),
        Term::Yield(None)
        | Term::Return(_)
        | Term::Break { .. }
        | Term::Recur(_)
        | Term::Unwind
        | Term::Unreachable
        | Term::Fail(_)
        | Term::Defect(_, _) => None,
    }
}

fn match_simple_base_seq(
    f: &Function,
    seq_id: SeqId,
    break_label: Option<LabelId>,
) -> Option<BaseExpr> {
    let seq = &f.seqs[seq_id];
    let eff: Vec<emela_lir::StmtId> = seq
        .stmts
        .iter()
        .copied()
        .filter(|&s| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
        .collect();
    let y_op = extract_arm_result_op(&seq.term, break_label)?;
    if eff.is_empty() {
        match y_op {
            Operand::Var(v) => f.params.iter().position(|&p| p == *v).map(BaseExpr::Param),
            Operand::Const(c) => Some(BaseExpr::Const(c.clone())),
        }
    } else if eff.len() == 1
        && let Stmt::Let {
            dst: Some(fv),
            value: Value::Field { base, index, .. },
            on_suspend: None,
            ..
        } = &f.stmts[eff[0]]
        && *y_op == Operand::Var(*fv)
    {
        f.params
            .iter()
            .position(|&p| p == *base)
            .map(|param_idx| BaseExpr::ParamField {
                param_idx,
                field_idx: *index,
            })
    } else {
        None
    }
}

fn match_additive_rec_seq(
    f: &Function,
    self_id: FnId,
    seq_id: SeqId,
    break_label: Option<LabelId>,
    use_counts: &FxHashMap<VarId, u32>,
) -> Option<(Vec<emela_lir::StmtId>, Operand, PrimTy, Vec<Operand>)> {
    let seq = &f.seqs[seq_id];
    let eff: Vec<emela_lir::StmtId> = seq
        .stmts
        .iter()
        .copied()
        .filter(|&s| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
        .collect();
    if eff.len() < 2 {
        return None;
    }
    let Operand::Var(ret_v) = extract_arm_result_op(&seq.term, break_label)? else {
        return None;
    };
    let Stmt::Let {
        dst: Some(sum_v),
        value:
            Value::Prim {
                op: PrimOp::Add,
                ty: acc_ty,
                args: add_args,
            },
        on_suspend: None,
        ..
    } = &f.stmts[eff[eff.len() - 1]]
    else {
        return None;
    };
    if sum_v != ret_v
        || !matches!(
            acc_ty,
            PrimTy::I32 | PrimTy::Pos | PrimTy::I64 | PrimTy::U32 | PrimTy::U64
        )
    {
        return None;
    }
    let Stmt::Let {
        dst: Some(tail_v),
        value:
            Value::Call {
                callee: Callee::Direct(target),
                args: tail_args,
                on_fail: None,
                ..
            },
        on_suspend: None,
        ..
    } = &f.stmts[eff[eff.len() - 2]]
    else {
        return None;
    };
    if *target != self_id
        || tail_args.len() != f.params.len()
        || use_counts.get(tail_v).copied().unwrap_or(0) != 1
    {
        return None;
    }
    let other = if add_args[0] == Operand::Var(*tail_v) {
        add_args[1].clone()
    } else if add_args[1] == Operand::Var(*tail_v) {
        add_args[0].clone()
    } else {
        return None;
    };
    Some((
        eff[..eff.len() - 2].to_vec(),
        other,
        *acc_ty,
        tail_args.clone(),
    ))
}

/// Detects self-recursive functions eligible for shrink-wrapping + additive accumulator TCO
/// (e.g. `fib(n)` and `sum_tree(t)`).
pub(super) fn match_additive_tail_rec(
    f: &Function,
    self_id: FnId,
    use_counts: &FxHashMap<VarId, u32>,
) -> Option<AdditiveTailRec> {
    let body = f.body?;
    if f.suspends || f.params.is_empty() || f.params.len() > 4 || seq_has_rc_ops(f, body) {
        return None;
    }
    let bseq = &f.seqs[body];
    let Term::Return(Some(Operand::Var(ret_v))) = &bseq.term else {
        return None;
    };
    let eff: Vec<emela_lir::StmtId> = bseq
        .stmts
        .iter()
        .copied()
        .filter(|&s| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
        .collect();

    // Pattern 1: `If` base case + additive recursive arm (e.g. `fib(n)`).
    if eff.len() == 2
        && let Stmt::Let {
            dst: Some(cond_v),
            value: Value::Prim { op, ty, args },
            on_suspend: None,
            ..
        } = &f.stmts[eff[0]]
        && matches!(
            op,
            PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge
        )
        && !matches!(ty, PrimTy::F64 | PrimTy::String)
        && use_counts.get(cond_v).copied().unwrap_or(0) == 1
        && args.iter().all(|a| match a {
            Operand::Const(_) => true,
            Operand::Var(v) => f.params.contains(v),
        })
        && let Stmt::If {
            dst: Some(if_dst),
            cond: Operand::Var(cv),
            then,
            else_,
        } = &f.stmts[eff[1]]
        && cv == cond_v
        && if_dst == ret_v
    {
        if let (Some(base_expr), Some((rec_prefix_stmts, add_other, acc_ty, tail_args))) = (
            match_simple_base_seq(f, *then, None),
            match_additive_rec_seq(f, self_id, *else_, None, use_counts),
        ) {
            return Some(AdditiveTailRec {
                guard: TailRecGuard::IfCmp {
                    op: *op,
                    ty: *ty,
                    args: args.clone(),
                    base_on_true: true,
                },
                base_expr,
                rec_prefix_stmts,
                add_other,
                acc_ty,
                tail_args,
            });
        }
        if let (Some(base_expr), Some((rec_prefix_stmts, add_other, acc_ty, tail_args))) = (
            match_simple_base_seq(f, *else_, None),
            match_additive_rec_seq(f, self_id, *then, None, use_counts),
        ) {
            return Some(AdditiveTailRec {
                guard: TailRecGuard::IfCmp {
                    op: *op,
                    ty: *ty,
                    args: args.clone(),
                    base_on_true: false,
                },
                base_expr,
                rec_prefix_stmts,
                add_other,
                acc_ty,
                tail_args,
            });
        }
    }

    // Pattern 2: 2-variant `Switch Tag(param)` (directly OR wrapped in `Stmt::Block` with `Term::Break`,
    // which is how `emela-lir` lowers `match`!) — e.g. `sum_tree(t)`.
    let (sw_stmt_id, break_label) = if eff.len() == 1 {
        match &f.stmts[eff[0]] {
            Stmt::Switch {
                dst: Some(sw_dst), ..
            } if sw_dst == ret_v => (Some(eff[0]), None),
            Stmt::Block {
                dst: Some(blk_dst),
                label,
                body: blk_body,
            } if blk_dst == ret_v => {
                let inner_eff: Vec<emela_lir::StmtId> = f.seqs[*blk_body]
                    .stmts
                    .iter()
                    .copied()
                    .filter(|&s| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
                    .collect();
                if inner_eff.len() == 1
                    && matches!(
                        f.seqs[*blk_body].term,
                        Term::Unreachable | Term::Unwind | Term::Yield(_)
                    )
                {
                    (Some(inner_eff[0]), Some(*label))
                } else {
                    (None, None)
                }
            }
            Stmt::Let { .. }
            | Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Dup(_)
            | Stmt::Drop(_)
            | Stmt::Protect { .. } => (None, None),
        }
    } else {
        (None, None)
    };

    if let Some(sw_sid) = sw_stmt_id
        && let Stmt::Switch {
            on: SwitchOn::Tag(scrut),
            cases,
            default,
            ..
        } = &f.stmts[sw_sid]
        && f.vars[*scrut].repr == Repr::Ref
        && cases.len() == 2
        && cases.iter().all(|c| c.keys.len() == 1)
        && default.is_none_or(|d| matches!(f.seqs[d].term, Term::Unreachable | Term::Unwind))
        && let Some(param_idx) = f.params.iter().position(|&p| p == *scrut)
        && let (CaseKey::Variant(v0), CaseKey::Variant(v1)) = (&cases[0].keys[0], &cases[1].keys[0])
    {
        if let (Some(base_expr), Some((rec_prefix_stmts, add_other, acc_ty, tail_args))) = (
            match_simple_base_seq(f, cases[0].body, break_label),
            match_additive_rec_seq(f, self_id, cases[1].body, break_label, use_counts),
        ) {
            return Some(AdditiveTailRec {
                guard: TailRecGuard::SwitchTag {
                    param_idx,
                    rec_variant: *v1 as u32,
                },
                base_expr,
                rec_prefix_stmts,
                add_other,
                acc_ty,
                tail_args,
            });
        }
        if let (Some(base_expr), Some((rec_prefix_stmts, add_other, acc_ty, tail_args))) = (
            match_simple_base_seq(f, cases[1].body, break_label),
            match_additive_rec_seq(f, self_id, cases[0].body, break_label, use_counts),
        ) {
            return Some(AdditiveTailRec {
                guard: TailRecGuard::SwitchTag {
                    param_idx,
                    rec_variant: *v0 as u32,
                },
                base_expr,
                rec_prefix_stmts,
                add_other,
                acc_ty,
                tail_args,
            });
        }
    }

    None
}

fn imm12_const(op: &Operand) -> Option<u32> {
    match op {
        Operand::Const(Const::Int(i)) if (0..4096).contains(i) => Some(*i as u32),
        Operand::Const(Const::Int64(i)) if (0..4096).contains(i) => Some(*i as u32),
        Operand::Var(_)
        | Operand::Const(
            Const::Int(_)
            | Const::Int64(_)
            | Const::Float(_)
            | Const::Bool(_)
            | Const::String(_)
            | Const::Unit,
        ) => None,
    }
}

fn count_operand(
    op: &Operand,
    weight: u32,
    loop_depth: u32,
    def_depth: &FxHashMap<VarId, u32>,
    scores: &mut FxHashMap<VarId, u32>,
    uses: &mut FxHashMap<VarId, u32>,
) {
    if let Operand::Var(v) = op {
        // Loop-invariant variables (defined outside an enclosing loop and read inside it) get a
        // 16x priority boost so loop bounds / constants / array bases never spill to stack!
        let is_loop_inv = def_depth.get(v).is_some_and(|&dd| loop_depth > dd);
        let boost = if is_loop_inv {
            weight.saturating_mul(16)
        } else {
            weight
        };
        *scores.entry(*v).or_insert(0) = scores.get(v).copied().unwrap_or(0).saturating_add(boost);
        *uses.entry(*v).or_insert(0) += 1;
    }
}

pub(super) fn analyze_seq(
    f: &Function,
    seq_id: SeqId,
    loop_depth: u32,
    def_depth: &mut FxHashMap<VarId, u32>,
    scores: &mut FxHashMap<VarId, u32>,
    uses: &mut FxHashMap<VarId, u32>,
) {
    let w = 1u32 << (loop_depth.min(3) * 4);
    let seq = &f.seqs[seq_id];
    for &stmt_id in &seq.stmts {
        match &f.stmts[stmt_id] {
            Stmt::Let {
                dst,
                value,
                on_defect,
                on_suspend,
            } => {
                if let Some(d) = dst {
                    def_depth.entry(*d).or_insert(loop_depth);
                    *scores.entry(*d).or_insert(0) =
                        scores.get(d).copied().unwrap_or(0).saturating_add(w);
                }
                if let Some(edge) = on_suspend {
                    for &sv in &edge.saved {
                        count_operand(&Operand::Var(sv), w, loop_depth, def_depth, scores, uses);
                    }
                }
                if let Some(d_seq) = on_defect {
                    analyze_seq(f, *d_seq, loop_depth, def_depth, scores, uses);
                }
                if let Value::Call {
                    on_fail: Some(emela_lir::OnFail::Handle { error, body }),
                    ..
                }
                | Value::Fiber {
                    on_fail: Some(emela_lir::OnFail::Handle { error, body }),
                    ..
                } = value
                {
                    def_depth.entry(*error).or_insert(loop_depth);
                    *scores.entry(*error).or_insert(0) =
                        scores.get(error).copied().unwrap_or(0).saturating_add(w);
                    analyze_seq(f, *body, loop_depth, def_depth, scores, uses);
                }
                match value {
                    Value::Const(_) => {}
                    Value::Prim { args, .. }
                    | Value::Builtin { args, .. }
                    | Value::Runtime { args, .. }
                    | Value::Make { args, .. }
                    | Value::Tuple(args) => {
                        for a in args {
                            count_operand(a, w, loop_depth, def_depth, scores, uses);
                        }
                    }
                    Value::Call { callee, args, .. } => {
                        match callee {
                            Callee::Direct(_) => {}
                            Callee::Indirect(v) => {
                                count_operand(
                                    &Operand::Var(*v),
                                    w,
                                    loop_depth,
                                    def_depth,
                                    scores,
                                    uses,
                                );
                            }
                            Callee::Op { handler, .. } => {
                                count_operand(
                                    &Operand::Var(*handler),
                                    w,
                                    loop_depth,
                                    def_depth,
                                    scores,
                                    uses,
                                );
                            }
                        }
                        for a in args {
                            count_operand(a, w, loop_depth, def_depth, scores, uses);
                        }
                    }
                    Value::Field { base, .. }
                    | Value::TupleGet { base, .. }
                    | Value::EnvGet { env: base, .. }
                    | Value::EvLookup { ev: base, .. }
                    | Value::Tag(base)
                    | Value::Coerce(base)
                    | Value::ListIsEmpty(base)
                    | Value::ListHead(base)
                    | Value::ListTail(base)
                    | Value::IsError { error: base, .. }
                    | Value::AsError { error: base, .. } => {
                        count_operand(&Operand::Var(*base), w, loop_depth, def_depth, scores, uses);
                    }
                    Value::List { elems, tail } => {
                        for e in elems {
                            count_operand(e, w, loop_depth, def_depth, scores, uses);
                        }
                        if let Some(t) = tail {
                            count_operand(t, w, loop_depth, def_depth, scores, uses);
                        }
                    }
                    Value::MakeClosure { captures, .. } => {
                        for &c in captures {
                            count_operand(&Operand::Var(c), w, loop_depth, def_depth, scores, uses);
                        }
                    }
                    Value::EvExtend { base, bindings } => {
                        if let Some(b) = base {
                            count_operand(
                                &Operand::Var(*b),
                                w,
                                loop_depth,
                                def_depth,
                                scores,
                                uses,
                            );
                        }
                        for &(_, h) in bindings {
                            count_operand(&Operand::Var(h), w, loop_depth, def_depth, scores, uses);
                        }
                    }
                    Value::Handler { ops, .. } => {
                        for &o in ops {
                            count_operand(&Operand::Var(o), w, loop_depth, def_depth, scores, uses);
                        }
                    }
                    Value::Fiber { args, .. } => {
                        for a in args {
                            count_operand(a, w, loop_depth, def_depth, scores, uses);
                        }
                    }
                    Value::FnRef(_) | Value::Closure(_) => {}
                }
            }
            Stmt::If {
                dst,
                cond,
                then,
                else_,
            } => {
                if let Some(d) = dst {
                    def_depth.entry(*d).or_insert(loop_depth);
                    *scores.entry(*d).or_insert(0) =
                        scores.get(d).copied().unwrap_or(0).saturating_add(w);
                }
                count_operand(cond, w, loop_depth, def_depth, scores, uses);
                analyze_seq(f, *then, loop_depth, def_depth, scores, uses);
                analyze_seq(f, *else_, loop_depth, def_depth, scores, uses);
            }
            Stmt::Switch {
                dst,
                on,
                cases,
                default,
            } => {
                if let Some(d) = dst {
                    def_depth.entry(*d).or_insert(loop_depth);
                    *scores.entry(*d).or_insert(0) =
                        scores.get(d).copied().unwrap_or(0).saturating_add(w);
                }
                let scrut = match *on {
                    SwitchOn::Tag(v) | SwitchOn::Lit(v) => v,
                };
                count_operand(&Operand::Var(scrut), w, loop_depth, def_depth, scores, uses);
                for c in cases {
                    analyze_seq(f, c.body, loop_depth, def_depth, scores, uses);
                }
                if let Some(d) = default {
                    analyze_seq(f, *d, loop_depth, def_depth, scores, uses);
                }
            }
            Stmt::Loop {
                dst,
                vars,
                inits,
                body,
            } => {
                if let Some(d) = dst {
                    def_depth.entry(*d).or_insert(loop_depth);
                    *scores.entry(*d).or_insert(0) =
                        scores.get(d).copied().unwrap_or(0).saturating_add(w);
                }
                for a in inits {
                    count_operand(a, w, loop_depth, def_depth, scores, uses);
                }
                let inner_w = 1u32 << ((loop_depth + 1).min(3) * 4);
                for &v in vars {
                    def_depth.insert(v, loop_depth + 1);
                    *scores.entry(v).or_insert(0) = scores
                        .get(&v)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(inner_w.saturating_mul(32));
                }
                analyze_seq(f, *body, loop_depth + 1, def_depth, scores, uses);
            }
            Stmt::Block { dst, body, .. } => {
                if let Some(d) = dst {
                    def_depth.entry(*d).or_insert(loop_depth);
                    *scores.entry(*d).or_insert(0) =
                        scores.get(d).copied().unwrap_or(0).saturating_add(w);
                }
                analyze_seq(f, *body, loop_depth, def_depth, scores, uses);
            }
            Stmt::Dup(v) | Stmt::Drop(v) => {
                count_operand(&Operand::Var(*v), w, loop_depth, def_depth, scores, uses);
            }
            Stmt::Protect { .. } => {}
        }
    }
    match &seq.term {
        Term::Yield(Some(op))
        | Term::Return(Some(op))
        | Term::Break {
            value: Some(op), ..
        } => {
            count_operand(op, w, loop_depth, def_depth, scores, uses);
        }
        Term::Recur(args) => {
            for a in args {
                count_operand(a, w, loop_depth, def_depth, scores, uses);
            }
        }
        Term::Defect(op, _) | Term::Fail(op) => {
            count_operand(op, w, loop_depth, def_depth, scores, uses);
        }
        Term::Yield(None)
        | Term::Return(None)
        | Term::Break { value: None, .. }
        | Term::Unwind
        | Term::Unreachable => {}
    }
}

pub(crate) fn emit_aarch64(
    m: &Module,
    run: &Run,
    scheduler: Option<[FnId; 10]>,
    platform: Platform,
    leak_check: bool,
    runtime: RuntimeConfig,
) -> Result<AsmOutput, Vec<AsmError>> {
    let mut e = AArch64Emitter::new(m, platform, leak_check, runtime);
    e.effect_needs.scheduler = scheduler;
    let entry_label = e.buf.new_label();

    // Assign a label to every function in the module. Frontend reachability (`E5001`)
    // rejects genuinely reachable unbound externals; dead handler-vtable externals receive
    // trap stubs from `emit_host_external_fn`.
    for (id, f) in m.functions.iter() {
        let lbl = e.buf.new_label();
        e.fn_labels.insert(id, lbl);
        if is_machine(f) {
            let rlbl = e.buf.new_label();
            e.fn_resume_labels.insert(id, rlbl);
        }
    }

    let fused_builders = collect_fused_array_builders(m);
    for (cid, fb) in &fused_builders {
        let lbl = e.buf.new_label();
        e.fused_array_labels.insert(*cid, (lbl, fb.clone()));
    }

    // 1. Entrypoint `_start` / `LC_MAIN` at offset 0.
    let entry_offset = e.buf.cur_offset();
    e.buf.bind(entry_label);
    e.emit_entry(run);

    // 2. Runtime helpers (write_stdout, write_stderr, exit, defects, int_to_string).
    let rt_start = e.buf.cur_offset();
    e.emit_runtime_helpers();
    let runtime_bytes = e.buf.cur_offset() - rt_start;
    let footprint_needs_heap = e.runtime.core.allocator != AllocatorPolicy::NoHeap;
    let footprint_needs_strings = e.string_needs.any();
    let footprint_uses_effects = e.effect_needs.needs_effects_runtime;

    // 3. Emit every function body (and bundled runtime shims).
    for (id, f) in m.functions.iter() {
        let lbl = e.fn_labels[&id];
        e.buf.bind(lbl);
        if let Some(sym) = f.name.strip_prefix(crate::ASM_RT_PREFIX) {
            e.emit_asm_rt_intrinsic(sym);
            continue;
        }
        if f.external.is_some() {
            e.emit_host_external_fn(id, f);
            continue;
        }
        if f.constant {
            let body_lbl = e.buf.new_label();
            e.emit_const_wrapper(id, f, body_lbl);
            e.buf.bind(body_lbl);
            e.emit_function(id, f, None);
            continue;
        }
        e.emit_function(id, f, None);
        if let Some(fb) = fused_builders.get(&id) {
            let (flbl, _) = &e.fused_array_labels[&id];
            let flbl = *flbl;
            e.buf.bind(flbl);
            e.emit_function(id, f, Some(fb.clone()));
        }
    }

    if !e.errors.is_empty() {
        return Err(e.errors);
    }

    let code_len = e.buf.code_len();
    let code = e
        .buf
        .finish()
        .map_err(|msg| vec![AsmError::new(AsmErrorKind::Internal, msg)])?;

    let executable = match platform {
        Platform::MacOsArm64 => {
            macho::emit_arm64_executable_split(&code, code_len, entry_offset, "emela-asm")
        }
        Platform::LinuxAarch64 => {
            elf64::emit_static_executable(elf64::EM_AARCH64, &code, entry_offset)
        }
        Platform::LinuxX86_64
        | Platform::WindowsX86_64
        | Platform::Stm32G473Rc
        | Platform::CortexM4Qemu
        | Platform::Stm32G473RcObj => {
            return Err(vec![AsmError::new(
                AsmErrorKind::Unsupported,
                format!("AArch64 emitter cannot target {}", platform.name()),
            )]);
        }
    };

    Ok(AsmOutput {
        executable,
        executable_name: platform.abi().executable_name,
        platform,
        footprint: RuntimeFootprint {
            needs_heap: footprint_needs_heap,
            needs_defects: true,
            needs_strings: footprint_needs_strings,
            needs_arrays: true,
            needs_semihosting_io: false,
            uses_dynamic_effects: footprint_uses_effects,
            uses_suspension: footprint_uses_effects,
            runtime_bytes,
            code_bytes: code_len,
        },
    })
}

impl<'a> AArch64Emitter<'a> {
    fn new(m: &'a Module, platform: Platform, leak_check: bool, runtime: RuntimeConfig) -> Self {
        let mut buf = AArch64Buf::new();
        let defect_div0 = buf.new_label();
        let defect_shift = buf.new_label();
        let defect_float_range = buf.new_label();
        let defect_array_bounds = buf.new_label();
        let defect_str_helper = buf.new_label();
        let write_stderr_helper = buf.new_label();
        let write_stdout_helper = buf.new_label();
        let exit_helper = buf.new_label();
        let alloc_helper = buf.new_label();
        let alloc_rc_helper = buf.new_label();
        let free_helper = buf.new_label();
        let int_to_str_helper = buf.new_label();
        let uint_to_str_helper = buf.new_label();
        let concat2_helper = buf.new_label();
        let concat_n_helper = buf.new_label();
        let string_join_helper = buf.new_label();
        let string_length_helper = buf.new_label();
        let string_chars_helper = buf.new_label();
        let string_split_helper = buf.new_label();
        let string_contains_helper = buf.new_label();
        let string_starts_with_helper = buf.new_label();
        let string_ends_with_helper = buf.new_label();
        let string_trim_helper = buf.new_label();
        let ascii_case_helper = buf.new_label();
        let string_code_points_helper = buf.new_label();
        let string_from_code_point_helper = buf.new_label();
        let str_eq_helper = buf.new_label();
        let str_cmp_helper = buf.new_label();
        let float_to_str_helper = buf.new_label();
        let show_string_helper = buf.new_label();
        let string_needs = collect_string_runtime_needs(m);
        let numeric_needs = collect_numeric_runtime_needs(m);
        let host_needs = collect_host_runtime_needs(m);
        let bytes_needs = collect_bytes_runtime_needs(m);
        let effect_needs = collect_effect_runtime_needs(m);
        let uses_fmod = module_uses_fmod(m);
        let fmod_helper = buf.new_label();
        let int_parse_helper = buf.new_label();
        let uint_parse_helper = buf.new_label();
        let float_parse_helper = buf.new_label();
        let const_enter_helper = buf.new_label();
        let const_leave_helper = buf.new_label();
        let const_cleanup_helper = buf.new_label();
        let defect_neg_shift_val_helper = buf.new_label();
        let defect_float_range_val_helper = buf.new_label();
        let write_stdout_checked_helper = buf.new_label();
        let write_stderr_checked_helper = buf.new_label();
        let bytes_from_list_helper = buf.new_label();
        let bytes_to_list_helper = buf.new_label();
        let bytes_get_helper = buf.new_label();
        let bytes_slice_helper = buf.new_label();
        let bytes_concat_helper = buf.new_label();
        let ensure_rt_state_helper = buf.new_label();
        let frame_free_helper = buf.new_label();
        let raise_helper = buf.new_label();
        let defect_take_helper = buf.new_label();
        let defect_resume_helper = buf.new_label();
        let show_error_helper = buf.new_label();
        let ev_new_helper = buf.new_label();
        let ev_lookup_helper = buf.new_label();
        let frame_push_helper = buf.new_label();
        let run_helper = buf.new_label();
        let fiber_labels = std::array::from_fn(|_| buf.new_label());
        let array_from_list_helper = buf.new_label();
        let array_to_list_helper = buf.new_label();
        let array_get_helper = buf.new_label();
        let array_set_helper = buf.new_label();
        let array_slice_helper = buf.new_label();
        let array_concat_helper = buf.new_label();
        let array_map_range_helper = buf.new_label();
        Self {
            m,
            platform,
            runtime,
            buf,
            fn_labels: FxHashMap::default(),
            fn_resume_labels: FxHashMap::default(),
            fused_array_labels: FxHashMap::default(),
            strings: FxHashMap::default(),
            static_ctors: FxHashMap::default(),
            static_error_ctors: FxHashMap::default(),
            interrupted_obj: None,
            leak_check,
            defect_div0,
            defect_shift,
            defect_float_range,
            defect_array_bounds,
            defect_str_helper,
            write_stderr_helper,
            write_stdout_helper,
            exit_helper,
            alloc_helper,
            alloc_rc_helper,
            free_helper,
            int_to_str_helper,
            uint_to_str_helper,
            concat2_helper,
            concat_n_helper,
            string_join_helper,
            string_length_helper,
            string_chars_helper,
            string_split_helper,
            string_contains_helper,
            string_starts_with_helper,
            string_ends_with_helper,
            string_trim_helper,
            ascii_case_helper,
            string_code_points_helper,
            string_from_code_point_helper,
            str_eq_helper,
            str_cmp_helper,
            float_to_str_helper,
            show_string_helper,
            string_needs,
            numeric_needs,
            host_needs,
            bytes_needs,
            effect_needs,
            uses_fmod,
            fmod_helper,
            int_parse_helper,
            uint_parse_helper,
            float_parse_helper,
            const_enter_helper,
            const_leave_helper,
            const_cleanup_helper,
            defect_neg_shift_val_helper,
            defect_float_range_val_helper,
            write_stdout_checked_helper,
            write_stderr_checked_helper,
            bytes_from_list_helper,
            bytes_to_list_helper,
            bytes_get_helper,
            bytes_slice_helper,
            bytes_concat_helper,
            ensure_rt_state_helper,
            frame_free_helper,
            raise_helper,
            defect_take_helper,
            defect_resume_helper,
            show_error_helper,
            ev_new_helper,
            ev_lookup_helper,
            frame_push_helper,
            run_helper,
            fiber_labels,
            array_from_list_helper,
            array_to_list_helper,
            array_get_helper,
            array_set_helper,
            array_slice_helper,
            array_concat_helper,
            array_map_range_helper,
            errors: Vec::new(),
        }
    }

    /// Interns a static immortal UTF-8 string as `[rc=0, aux=0, desc=0] | [u64 byte_len, bytes..., 0]`.
    pub(super) fn intern_string(&mut self, s: &str) -> Label {
        if let Some(&lbl) = self.strings.get(s) {
            return lbl;
        }
        let mut blob = Vec::with_capacity(8 + s.len() + 1);
        blob.extend_from_slice(&(s.len() as u64).to_le_bytes());
        blob.extend_from_slice(s.as_bytes());
        blob.push(0);
        let lbl = self.buf.add_static_obj(blob);
        self.strings.insert(s.to_owned(), lbl);
        lbl
    }

    /// Interns a static immortal nullary constructor `[rc=0, aux=0, desc=0] | [u64 variant]`.
    pub(super) fn intern_static_ctor(&mut self, variant: u32) -> Label {
        if let Some(&lbl) = self.static_ctors.get(&variant) {
            return lbl;
        }
        let lbl = self
            .buf
            .add_static_obj((variant as u64).to_le_bytes().to_vec());
        self.static_ctors.insert(variant, lbl);
        lbl
    }

    /// Emits `rc += 1` inline for a non-null, non-static object pointer in `reg`.
    pub(super) fn emit_inline_dup(&mut self, reg: u32) {
        let tmp = if reg == 9 { 10 } else { 9 };
        let done = self.buf.new_label();
        self.buf.cbz(true, reg, done);
        self.buf.ldur32(tmp, reg, -16);
        self.buf.cbz(false, tmp, done);
        self.buf.add_imm(false, tmp, tmp, 1);
        self.buf.stur32(tmp, reg, -16);
        self.buf.bind(done);
    }

    /// Emits `rc -= 1; if rc == 0 { _em_free(reg) }` inline for a non-null, non-static pointer.
    pub(super) fn emit_inline_drop(&mut self, reg: u32) {
        let tmp = if reg == 9 { 10 } else { 9 };
        let done = self.buf.new_label();
        self.buf.cbz(true, reg, done);
        self.buf.ldur32(tmp, reg, -16);
        self.buf.cbz(false, tmp, done);
        self.buf.subs_imm(false, tmp, tmp, 1);
        self.buf.stur32(tmp, reg, -16);
        self.buf.b_cond(Cond::Ne, done);
        if reg != 0 {
            self.buf.mov_reg(0, reg);
        }
        self.buf.bl(self.free_helper);
        self.buf.bind(done);
    }

    pub(super) fn slab_chunk_bytes(&self) -> u32 {
        match self.runtime.core.allocator {
            AllocatorPolicy::NoHeap => 0,
            AllocatorPolicy::FixedPoolRc { max_bytes } => {
                (max_bytes.max(FIXED_POOL_MIN_BYTES) + 4095) & !4095
            }
            AllocatorPolicy::PerceusRc => match self.runtime.platform {
                PlatformSubstrate::ServiceHost => SERVER_SLAB_CHUNK_BYTES,
                PlatformSubstrate::Minimal | PlatformSubstrate::StandardHost => SLAB_CHUNK_BYTES,
            },
        }
    }

    /// Emits optional leak check preserving `status_reg` (0..255) across the check.
    pub(super) fn emit_leak_check_and_exit(&mut self, status_reg: u32) {
        if self.leak_check && self.runtime.core.allocator != AllocatorPolicy::NoHeap {
            let clean = self.buf.new_label();
            self.buf.cbz(true, 28, clean);
            self.buf.ldr_uoff64(20, 28, RT_STATE_LIVE_OFF);
            self.buf.cbz(true, 20, clean);
            let pfx = self.intern_string("emela-asm: memory leak detected (");
            let sfx = self.intern_string(" live objects)\n");
            self.buf.adr(0, pfx);
            self.buf.bl(self.write_stderr_helper);
            self.buf.mov_reg(0, 20);
            self.buf.bl(self.uint_to_str_helper);
            self.buf.bl(self.write_stderr_helper);
            self.buf.adr(0, sfx);
            self.buf.bl(self.write_stderr_helper);
            self.buf.movz(0, 99, 0);
            self.buf.bl(self.exit_helper);
            self.buf.bind(clean);
        }
        if status_reg != 0 {
            self.buf.mov_reg(0, status_reg);
        }
        self.buf.bl(self.exit_helper);
    }

    pub(super) fn emit_os_mmap_imm(&mut self, len_bytes: u32) {
        self.buf.load_imm64(1, len_bytes as u64);
        self.emit_os_mmap_reg(1);
    }

    pub(super) fn emit_os_mmap_reg(&mut self, len_reg: u32) {
        if len_reg != 1 {
            self.buf.mov_reg(1, len_reg);
        }
        self.buf.movz(0, 0, 0); // addr = NULL
        self.buf.movz(2, 3, 0); // PROT_READ | PROT_WRITE
        match self.platform {
            Platform::MacOsArm64 => {
                self.buf.movz(3, 0x1002, 0); // MAP_PRIVATE | MAP_ANON
                self.buf.movn(4, 0, 0);
                self.buf.movz(5, 0, 0);
                self.buf.movz(16, 197, 0); // SYS_mmap
                self.buf.svc(0x80);
            }
            Platform::LinuxAarch64 => {
                self.buf.movz(3, 0x22, 0); // MAP_PRIVATE | MAP_ANONYMOUS
                self.buf.movn(4, 0, 0);
                self.buf.movz(5, 0, 0);
                self.buf.movz(8, 222, 0); // __NR_mmap
                self.buf.svc(0);
            }
            Platform::LinuxX86_64
            | Platform::WindowsX86_64
            | Platform::Stm32G473Rc
            | Platform::CortexM4Qemu
            | Platform::Stm32G473RcObj => {
                unreachable!("AArch64 emitter only handles AArch64 platforms")
            }
        }
    }

    /// Decrements `child_reg`'s RC (skipping null and static `rc == 0`); if it reaches 0, pushes
    /// `child_reg` onto the intrusive `worklist_reg` via `[child_reg - 16]`. Clobbers `x11`.
    pub(super) fn emit_free_push_child(&mut self, child_reg: u32, worklist_reg: u32) {
        let skip = self.buf.new_label();
        self.buf.cbz(true, child_reg, skip);
        self.buf.ldur32(11, child_reg, -16);
        self.buf.cbz(false, 11, skip);
        self.buf.subs_imm(false, 11, 11, 1);
        self.buf.stur32(11, child_reg, -16);
        self.buf.b_cond(Cond::Ne, skip);
        self.buf.stur64(worklist_reg, child_reg, -16);
        self.buf.mov_reg(worklist_reg, child_reg);
        self.buf.bind(skip);
    }

    /// Interns an extended `.rodata` ref-mask `[u64 n_words, u64 mask_0, ...]` for objects with
    /// more than 56 payload slots.
    pub(super) fn intern_ext_desc_blob(&mut self, blob: Vec<u8>) -> Label {
        self.buf.add_rodata(blob)
    }

    pub(super) fn emit_os_write(&mut self, fd: u16) {
        // Expects: x1 = buf_ptr, x2 = len. Clobbers x0, x1, x2, x8/x16.
        self.buf.movz(0, fd, 0);
        match self.platform {
            Platform::MacOsArm64 => {
                self.buf.movz(16, 4, 0); // SYS_write = 4
                self.buf.svc(0x80);
            }
            Platform::LinuxAarch64 => {
                self.buf.movz(8, 64, 0); // __NR_write = 64
                self.buf.svc(0);
            }
            Platform::LinuxX86_64
            | Platform::WindowsX86_64
            | Platform::Stm32G473Rc
            | Platform::CortexM4Qemu
            | Platform::Stm32G473RcObj => {
                unreachable!("AArch64 emitter only handles AArch64 platforms")
            }
        }
    }

    pub(super) fn emit_os_exit(&mut self) {
        // Expects: x0 = exit status.
        match self.platform {
            Platform::MacOsArm64 => {
                self.buf.movz(16, 1, 0); // SYS_exit = 1
                self.buf.svc(0x80);
            }
            Platform::LinuxAarch64 => {
                self.buf.movz(8, 94, 0); // __NR_exit_group = 94
                self.buf.svc(0);
            }
            Platform::LinuxX86_64
            | Platform::WindowsX86_64
            | Platform::Stm32G473Rc
            | Platform::CortexM4Qemu
            | Platform::Stm32G473RcObj => {
                unreachable!("AArch64 emitter only handles AArch64 platforms")
            }
        }
    }

    fn emit_entry(&mut self, run: &Run) {
        if self.host_needs.uses_args {
            // Capture raw `(argc, argv)` before prologue changes `sp` or clobbers `x0`/`x1`.
            match self.platform {
                Platform::MacOsArm64 => {
                    self.buf.mov_reg(19, 0);
                    self.buf.mov_reg(20, 1);
                }
                Platform::LinuxAarch64 => {
                    self.buf.ldr_uoff64(19, 31, 0);
                    self.buf.add_imm64(20, 31, 8);
                }
                Platform::LinuxX86_64
                | Platform::WindowsX86_64
                | Platform::Stm32G473Rc
                | Platform::CortexM4Qemu
                | Platform::Stm32G473RcObj => {
                    unreachable!("AArch64 emitter only handles AArch64 platforms")
                }
            }
        }
        // Save FP/LR in case LC_MAIN expects a normal frame, though we exit via syscall.
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.mov_sp_to_reg(29);
        // Initialize global allocator registers: x27 = arena_cur, x28 = rt_state (0 until first alloc).
        self.buf.movz(27, 0, 0);
        self.buf.movz(28, 0, 0);
        if self.runtime.core.allocator == AllocatorPolicy::NoHeap
            && (self.effect_needs.needs_rt_state
                || self.host_needs.uses_args
                || self.host_needs.const_count > 0)
        {
            // Reserve a zeroed 512-byte stack-backed `rt_state` so `NoHeap` programs with
            // `panic`/`assert` or test runners never invoke `mmap` or `VirtualAlloc`.
            self.buf.sub_imm64(31, 31, 512);
            self.buf.mov_sp_to_reg(28);
            self.buf.movz(9, 0, 0);
            self.buf.movz(10, 0, 0);
            let zero_loop = self.buf.new_label();
            self.buf.bind(zero_loop);
            self.buf.str_reg_lsl3(10, 28, 9);
            self.buf.add_imm64(9, 9, 1);
            self.buf.cmp_imm(true, 9, 64);
            self.buf.b_cond(Cond::Lt, zero_loop);
        }
        self.emit_host_entry_init();
        if self.emit_m7_entry(run) {
            return;
        }
        match run {
            Run::Main(None) => {
                self.buf.movz(0, 0, 0);
                self.buf.bl(self.exit_helper);
            }
            Run::Main(Some(main_id)) => {
                let main_lbl = self.fn_labels[main_id];
                let ret_ty = self.m.functions[*main_id].ret;
                let ret_is_ref = emela_lir::repr_of(&self.m.core, ret_ty) == Repr::Ref;
                self.buf.bl(main_lbl);
                let is_exit_code = matches!(
                    self.m.core.ty(ret_ty),
                    emela_core::Type::Enum(id, _) if self.m.core.enums[*id].name.ends_with("ExitCode")
                );
                if is_exit_code {
                    if ret_is_ref {
                        self.buf.ldr_uoff64(19, 0, 8);
                        self.emit_inline_drop(0);
                    } else {
                        self.buf.mov_reg(19, 0);
                    }
                } else {
                    if ret_is_ref {
                        self.emit_inline_drop(0);
                    }
                    let no_state = self.buf.new_label();
                    self.buf.movz(19, 0, 0);
                    self.buf.cbz(true, 28, no_state);
                    self.buf.ldr_uoff64(19, 28, RT_STATE_EXIT_CODE_OFF);
                    self.buf.bind(no_state);
                }
                self.emit_const_cleanup();
                self.emit_leak_check_and_exit(19);
            }
            Run::Tests(tests) => {
                for (name, fn_id) in tests {
                    let fn_lbl = self.fn_labels[fn_id];
                    let ret_is_ref =
                        emela_lir::repr_of(&self.m.core, self.m.functions[*fn_id].ret) == Repr::Ref;
                    self.buf.bl(fn_lbl);
                    if ret_is_ref {
                        self.emit_inline_drop(0);
                    }
                    // Emit standard test protocol line to stdout.
                    let escaped = name.replace('\\', "\\\\").replace('"', "\\\"");
                    let line = format!(
                        "\u{1e}emela-test {{\"event\":\"result\",\"name\":\"{escaped}\",\"outcome\":\"ok\"}}\n"
                    );
                    let lbl = self.intern_string(&line);
                    self.buf.adr(0, lbl);
                    self.buf.bl(self.write_stdout_helper);
                }
                let done = self.intern_string("\u{1e}emela-test {\"event\":\"done\"}\n");
                self.buf.adr(0, done);
                self.buf.bl(self.write_stdout_helper);
                self.buf.movz(19, 0, 0);
                self.emit_const_cleanup();
                self.emit_leak_check_and_exit(19);
            }
        }
    }

    fn emit_runtime_helpers(&mut self) {
        // _em_write_stdout(x0 = string_obj_ptr { u64 len; u8 bytes[]; })
        self.buf.bind(self.write_stdout_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.ldr_uoff64(2, 0, 0); // x2 = len
        self.buf.add_imm64(1, 0, 8); // x1 = ptr + 8
        self.emit_os_write(1);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_write_stderr(x0 = string_obj_ptr)
        self.buf.bind(self.write_stderr_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.ldr_uoff64(2, 0, 0);
        self.buf.add_imm64(1, 0, 8);
        self.emit_os_write(2);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_exit(x0 = status)
        self.buf.bind(self.exit_helper);
        self.emit_os_exit();

        // _em_defect_str(x0 = msg string_obj_ptr) -> prints "defect: <msg>\n" to stderr, exits 101
        let prefix = self.intern_string("defect: ");
        let nl = self.intern_string("\n");
        self.buf.bind(self.defect_str_helper);
        self.buf.stp_pre(19, 30, 31, -16);
        self.buf.mov_reg(19, 0); // save msg ptr in x19
        self.buf.adr(0, prefix);
        self.buf.bl(self.write_stderr_helper);
        self.buf.mov_reg(0, 19);
        self.buf.bl(self.write_stderr_helper);
        self.buf.adr(0, nl);
        self.buf.bl(self.write_stderr_helper);
        self.buf.movz(0, 101, 0);
        self.buf.bl(self.exit_helper);

        // Fixed defect thunks
        let div0_msg = self.intern_string("division by zero");
        self.buf.bind(self.defect_div0);
        self.buf.adr(0, div0_msg);
        self.buf.b(self.defect_str_helper);

        let shift_msg = self.intern_string("negative shift amount");
        self.buf.bind(self.defect_shift);
        self.buf.adr(0, shift_msg);
        self.buf.b(self.defect_str_helper);

        let float_msg = self.intern_string("float out of range for Int");
        self.buf.bind(self.defect_float_range);
        self.buf.adr(0, float_msg);
        self.buf.b(self.defect_str_helper);

        let arr_msg = self.intern_string("array index out of range");
        self.buf.bind(self.defect_array_bounds);
        self.buf.adr(0, arr_msg);
        self.buf.b(self.defect_str_helper);

        // _em_alloc(x0 = byte_size) -> x0 = 16-byte aligned RW memory (desc_flags = 0).
        // Falls straight through into `_em_alloc_rc(x0 = byte_size, x1 = desc_flags)`.
        self.buf.bind(self.alloc_helper);
        self.buf.movz(1, 0, 0);

        match self.runtime.core.allocator {
            AllocatorPolicy::NoHeap => {
                let no_heap_msg = self.intern_string("out of memory: runtime allocator is none");
                self.buf.bind(self.alloc_rc_helper);
                self.buf.adr(0, no_heap_msg);
                self.buf.b(self.defect_str_helper);
                self.buf.bind(self.free_helper);
                self.buf.ret();
            }
            AllocatorPolicy::FixedPoolRc { .. } | AllocatorPolicy::PerceusRc => {
                let is_fixed_pool = matches!(
                    self.runtime.core.allocator,
                    AllocatorPolicy::FixedPoolRc { .. }
                );
                let slab_bytes = self.slab_chunk_bytes();
                let oom_fixed_pool = self.buf.new_label();

                // _em_alloc_rc(x0 = byte_size, x1 = desc_flags) -> x0 = 16-byte aligned payload ptr
                // with initialized negative-offset header `[x0 - 16] = { rc: u32 = 1, aux: u32 = 0, desc: u64 }`.
                // Preserves x19..=x26, x29, x30; updates x27 (arena_cur) and x28 (rt_state).
                self.buf.bind(self.alloc_rc_helper);
                let alloc_min_ok = self.buf.new_label();
                self.buf.cmp_imm(true, 0, 16);
                self.buf.b_cond(Cond::Cs, alloc_min_ok);
                self.buf.movz(0, 16, 0);
                self.buf.bind(alloc_min_ok);
                self.buf.add_imm64(9, 0, 31);
                self.buf.and_align16(9, 9); // x9 = total = align16(16 + max(size, 16))

                let alloc_huge = self.buf.new_label();
                let alloc_large_bin = self.buf.new_label();
                let alloc_have_bin = self.buf.new_label();
                let alloc_bump = self.buf.new_label();
                let alloc_refill = self.buf.new_label();
                let alloc_init = self.buf.new_label();

                self.buf.movz(12, 0x0010, 1); // 1 MiB = 0x10_0000
                self.buf.cmp_reg(true, 9, 12);
                self.buf.b_cond(Cond::Hi, alloc_huge);

                self.buf.cmp_imm(true, 9, 272);
                self.buf.b_cond(Cond::Hi, alloc_large_bin);
                // Small bin 0..=15: exact 16-byte increments 32..=272.
                self.buf.lsr_imm64(10, 9, 4);
                self.buf.sub_imm64(10, 10, 2); // x10 = bin_idx
                self.buf.mov_reg(11, 9); // x11 = block_size
                self.buf.b(alloc_have_bin);

                // Power-of-2 bin 16..=27: 512 B .. 1 MiB.
                self.buf.bind(alloc_large_bin);
                self.buf.sub_imm64(12, 9, 1);
                self.buf.clz(true, 12, 12);
                self.buf.movz(13, 64, 0);
                self.buf.sub_reg(true, 12, 13, 12); // pow = 64 - clz(total - 1) in 9..=20
                self.buf.add_imm64(10, 12, 7); // bin_idx = 16 + (pow - 9) = pow + 7
                self.buf.movz(11, 1, 0);
                self.buf.lslv_reg(true, 11, 11, 12); // block_size = 1 << pow

                self.buf.bind(alloc_have_bin);
                self.buf.cbz(true, 28, alloc_refill);
                // Try LIFO free-list bin pop first.
                self.buf.add_imm64(12, 28, RT_STATE_BINS_OFF);
                self.buf.add_reg_lsl(true, 12, 12, 10, 3);
                self.buf.ldr_uoff64(13, 12, 0); // head
                self.buf.cbz(true, 13, alloc_bump);
                self.buf.ldr_uoff64(14, 13, 0); // next
                self.buf.str_uoff64(14, 12, 0);
                self.buf.mov_reg(12, 13); // raw = head
                self.buf.b(alloc_init);

                // Try bump from current slab.
                self.buf.bind(alloc_bump);
                self.buf.mov_reg(12, 27); // raw = arena_cur
                self.buf.add_reg(true, 13, 12, 11); // next_cur
                self.buf.ldr_uoff64(14, 28, 0); // arena_end
                self.buf.cmp_reg(true, 13, 14);
                self.buf.b_cond(Cond::Hi, alloc_refill);
                self.buf.mov_reg(27, 13);

                self.buf.bind(alloc_init);
                self.buf.movz(13, 1, 0);
                self.buf.str_uoff64(13, 12, 0); // rc = 1, aux = 0
                self.buf.lsl_imm64(14, 10, DESC_BIN_SHIFT);
                self.buf.orr_reg(true, 14, 14, 1); // desc = (bin << 56) | desc_flags
                self.buf.str_uoff64(14, 12, 8);
                self.buf.ldr_uoff64(15, 28, RT_STATE_LIVE_OFF);
                self.buf.add_imm64(15, 15, 1);
                self.buf.str_uoff64(15, 28, RT_STATE_LIVE_OFF);
                self.buf.add_imm64(0, 12, 16);
                self.buf.ret();

                // Slow path: refill OS slab (first chunk reserves initial 4 KiB as zeroed rt_state).
                self.buf.bind(alloc_refill);
                if is_fixed_pool {
                    self.buf.cbnz(true, 28, oom_fixed_pool);
                }
                self.buf.stp_pre(29, 30, 31, -16);
                self.buf.stp_pre(19, 20, 31, -16);
                self.buf.stp_pre(21, 22, 31, -16);
                self.buf.mov_reg(19, 10); // bin_idx
                self.buf.mov_reg(20, 11); // block_size
                self.buf.mov_reg(21, 1); // desc_flags
                self.emit_os_mmap_imm(slab_bytes);
                let refill_has_state = self.buf.new_label();
                let refill_done_raw = self.buf.new_label();
                let refill_oom = self.buf.new_label();
                self.buf.cbnz(true, 28, refill_has_state);
                self.buf.mov_reg(28, 0); // rt_state = base
                self.buf.movz(13, RT_STATE_INIT_SKIP as u16, 0);
                self.buf.add_reg(true, 12, 0, 13); // raw = base + 4096
                self.buf.b(refill_done_raw);
                self.buf.bind(refill_has_state);
                self.buf.mov_reg(12, 0); // raw = base
                self.buf.bind(refill_done_raw);
                self.buf.add_reg(true, 27, 12, 20); // arena_cur = raw + block_size
                self.buf.load_imm64(13, u64::from(slab_bytes));
                self.buf.add_reg(true, 13, 0, 13);
                self.buf.str_uoff64(13, 28, 0); // arena_end = base + slab_bytes
                if is_fixed_pool {
                    self.buf.cmp_reg(true, 27, 13);
                    self.buf.b_cond(Cond::Hi, refill_oom);
                }
                self.buf.movz(13, 1, 0);
                self.buf.str_uoff64(13, 12, 0);
                self.buf.lsl_imm64(14, 19, DESC_BIN_SHIFT);
                self.buf.orr_reg(true, 14, 14, 21);
                self.buf.str_uoff64(14, 12, 8);
                self.buf.ldr_uoff64(15, 28, RT_STATE_LIVE_OFF);
                self.buf.add_imm64(15, 15, 1);
                self.buf.str_uoff64(15, 28, RT_STATE_LIVE_OFF);
                self.buf.add_imm64(0, 12, 16);
                self.buf.ldp_post(21, 22, 31, 16);
                self.buf.ldp_post(19, 20, 31, 16);
                self.buf.ldp_post(29, 30, 31, 16);
                self.buf.ret();
                if is_fixed_pool {
                    self.buf.bind(refill_oom);
                    self.buf.ldp_post(21, 22, 31, 16);
                    self.buf.ldp_post(19, 20, 31, 16);
                    self.buf.ldp_post(29, 30, 31, 16);
                    self.buf.b(oom_fixed_pool);
                }

                // Huge OS-mapped path (`total > 1 MiB`, `bin_idx = 63`).
                self.buf.bind(alloc_huge);
                if is_fixed_pool {
                    let fixed_oom_msg =
                        self.intern_string("out of memory: fixed pool limit exceeded");
                    self.buf.bind(oom_fixed_pool);
                    self.buf.adr(0, fixed_oom_msg);
                    self.buf.b(self.defect_str_helper);
                } else {
                    self.buf.stp_pre(29, 30, 31, -16);
                    self.buf.stp_pre(19, 20, 31, -16);
                    self.buf.stp_pre(21, 22, 31, -16);
                    self.buf.mov_reg(19, 0); // payload_bytes
                    self.buf.mov_reg(20, 1); // desc_flags
                    let huge_has_state = self.buf.new_label();
                    self.buf.cbnz(true, 28, huge_has_state);
                    self.emit_os_mmap_imm(slab_bytes);
                    self.buf.mov_reg(28, 0);
                    self.buf.movz(13, RT_STATE_INIT_SKIP as u16, 0);
                    self.buf.add_reg(true, 27, 0, 13);
                    self.buf.load_imm64(13, u64::from(slab_bytes));
                    self.buf.add_reg(true, 13, 0, 13);
                    self.buf.str_uoff64(13, 28, 0);
                    self.buf.bind(huge_has_state);
                    // chunk_size = align_up(32 + payload_bytes, 65536)
                    self.buf.add_imm64(21, 19, 32);
                    self.buf.load_imm64(9, 65535);
                    self.buf.add_reg(true, 21, 21, 9);
                    self.buf.load_imm64(9, !0xFFFFu64);
                    self.buf.and_reg(true, 21, 21, 9);
                    self.emit_os_mmap_reg(21);
                    self.buf.str_uoff64(21, 0, 0); // chunk_size
                    self.buf.str_uoff64(31, 0, 8);
                    self.buf.movz(13, 1, 0);
                    self.buf.str_uoff64(13, 0, 16); // rc = 1, aux = 0
                    self.buf.load_imm64(14, DESC_BIN_HUGE << DESC_BIN_SHIFT);
                    self.buf.orr_reg(true, 14, 14, 20);
                    self.buf.str_uoff64(14, 0, 24); // desc
                    self.buf.ldr_uoff64(15, 28, RT_STATE_LIVE_OFF);
                    self.buf.add_imm64(15, 15, 1);
                    self.buf.str_uoff64(15, 28, RT_STATE_LIVE_OFF);
                    self.buf.add_imm64(0, 0, 32);
                    self.buf.ldp_post(21, 22, 31, 16);
                    self.buf.ldp_post(19, 20, 31, 16);
                    self.buf.ldp_post(29, 30, 31, 16);
                    self.buf.ret();
                }

                // _em_free(x0 = obj_ptr whose rc just reached 0).
                // Strictly iterative intrusive worklist using `[cur - 16]` as next pointer.
                // Preserves x19..=x28, x29, x30 and touches zero FPRs.
                self.buf.bind(self.free_helper);
                self.buf.stp_pre(29, 30, 31, -16);
                self.buf.stp_pre(19, 20, 31, -16);
                self.buf.stp_pre(21, 22, 31, -16);
                self.buf.stp_pre(23, 24, 31, -16);
                self.buf.stp_pre(25, 26, 31, -16);
                self.buf.mov_reg(19, 0); // worklist = obj
                self.buf.stur64(31, 19, -16); // next = NULL

                let fr_outer = self.buf.new_label();
                let fr_done = self.buf.new_label();
                let fr_not_arr = self.buf.new_label();
                let fr_arr_lp = self.buf.new_label();
                let fr_reclaim = self.buf.new_label();
                let fr_inline = self.buf.new_label();
                let fr_ext_outer = self.buf.new_label();
                let fr_ext_inner = self.buf.new_label();
                let fr_ext_next = self.buf.new_label();
                let fr_inl_lp = self.buf.new_label();
                let fr_huge = self.buf.new_label();

                self.buf.bind(fr_outer);
                self.buf.cbz(true, 19, fr_done);
                self.buf.mov_reg(20, 19); // cur
                self.buf.ldur64(19, 20, -16); // worklist = cur->next
                // live_count--
                self.buf.ldr_uoff64(9, 28, RT_STATE_LIVE_OFF);
                self.buf.sub_imm64(9, 9, 1);
                self.buf.str_uoff64(9, 28, RT_STATE_LIVE_OFF);
                self.buf.ldur64(21, 20, -8); // desc
                self.emit_m7_free_evidence_check(20, 19, fr_reclaim);

                // Check bit 63 (is_ref_array).
                self.buf.lsr_imm64(9, 21, 63);
                self.buf.cbz(true, 9, fr_not_arr);
                self.buf.ldr_uoff64(22, 20, 0); // len
                self.buf.movz(23, 1, 0);
                self.buf.bind(fr_arr_lp);
                self.buf.cmp_reg(true, 23, 22);
                self.buf.b_cond(Cond::Gt, fr_reclaim);
                self.buf.ldr_reg_lsl3(10, 20, 23); // child
                self.emit_free_push_child(10, 19);
                self.buf.add_imm64(23, 23, 1);
                self.buf.b(fr_arr_lp);

                // Check bit 62 (is_ext_desc).
                self.buf.bind(fr_not_arr);
                self.buf.lsr_imm64(9, 21, 62);
                self.buf.movz(10, 1, 0);
                self.buf.and_reg(true, 9, 9, 10);
                self.buf.cbz(true, 9, fr_inline);
                self.buf.load_imm64(9, DESC_MASK_BITS);
                self.buf.and_reg(true, 22, 21, 9); // ext_desc_ptr
                self.buf.ldr_uoff64(23, 22, 0); // n_words
                self.buf.movz(24, 0, 0); // word_idx
                self.buf.bind(fr_ext_outer);
                self.buf.cmp_reg(true, 24, 23);
                self.buf.b_cond(Cond::Cs, fr_reclaim);
                self.buf.add_imm64(9, 22, 8);
                self.buf.ldr_reg_lsl3(25, 9, 24); // mask
                self.buf.lsl_imm64(26, 24, 6); // base_slot
                self.buf.bind(fr_ext_inner);
                self.buf.cbz(true, 25, fr_ext_next);
                self.buf.rbit(true, 9, 25);
                self.buf.clz(true, 9, 9); // bit
                self.buf.sub_imm64(10, 25, 1);
                self.buf.and_reg(true, 25, 25, 10);
                self.buf.add_reg(true, 9, 9, 26); // slot
                self.buf.ldr_reg_lsl3(10, 20, 9);
                self.emit_free_push_child(10, 19);
                self.buf.b(fr_ext_inner);
                self.buf.bind(fr_ext_next);
                self.buf.add_imm64(24, 24, 1);
                self.buf.b(fr_ext_outer);

                // Inline 56-bit ref-mask.
                self.buf.bind(fr_inline);
                self.buf.load_imm64(9, DESC_MASK_BITS);
                self.buf.and_reg(true, 25, 21, 9);
                self.buf.bind(fr_inl_lp);
                self.buf.cbz(true, 25, fr_reclaim);
                self.buf.rbit(true, 9, 25);
                self.buf.clz(true, 9, 9); // slot
                self.buf.sub_imm64(10, 25, 1);
                self.buf.and_reg(true, 25, 25, 10);
                self.buf.ldr_reg_lsl3(10, 20, 9);
                self.emit_free_push_child(10, 19);
                self.buf.b(fr_inl_lp);

                // Reclaim block (`bin = (desc >> 56) & 0x3F`).
                self.buf.bind(fr_reclaim);
                self.buf.lsr_imm64(9, 21, DESC_BIN_SHIFT);
                self.buf.movz(10, 0x3F, 0);
                self.buf.and_reg(true, 9, 9, 10);
                self.buf.cmp_imm(true, 9, DESC_BIN_HUGE as u32);
                self.buf.b_cond(Cond::Eq, fr_huge);
                self.buf.sub_imm64(10, 20, 16); // raw
                self.buf.add_imm64(11, 28, RT_STATE_BINS_OFF);
                self.buf.add_reg_lsl(true, 11, 11, 9, 3);
                self.buf.ldr_uoff64(12, 11, 0); // old head
                self.buf.str_uoff64(12, 10, 0);
                self.buf.str_uoff64(10, 11, 0);
                self.buf.b(fr_outer);

                // Huge allocation: munmap(cur - 32, [cur - 32]).
                self.buf.bind(fr_huge);
                self.buf.sub_imm64(0, 20, 32);
                self.buf.ldr_uoff64(1, 0, 0);
                match self.platform {
                    Platform::MacOsArm64 => {
                        self.buf.movz(16, 73, 0); // SYS_munmap
                        self.buf.svc(0x80);
                    }
                    Platform::LinuxAarch64 => {
                        self.buf.movz(8, 215, 0); // __NR_munmap
                        self.buf.svc(0);
                    }
                    Platform::LinuxX86_64
                    | Platform::WindowsX86_64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => {
                        unreachable!("AArch64 emitter only handles AArch64 platforms")
                    }
                }
                self.buf.b(fr_outer);

                self.buf.bind(fr_done);
                self.buf.ldp_post(25, 26, 31, 16);
                self.buf.ldp_post(23, 24, 31, 16);
                self.buf.ldp_post(21, 22, 31, 16);
                self.buf.ldp_post(19, 20, 31, 16);
                self.buf.ldp_post(29, 30, 31, 16);
                self.buf.ret();
            }
        }

        // _em_uint_to_str(x0 = unsigned u64) / _em_int_to_str(x0 = signed i64) -> x0 = string_obj_ptr
        let mut d100 = Vec::with_capacity(200);
        for n in 0u8..100 {
            d100.push(b'0' + (n / 10));
            d100.push(b'0' + (n % 10));
        }
        let digits100_lbl = self.buf.add_rodata(d100);
        let fmt_int_common = self.buf.new_label();
        self.buf.bind(self.uint_to_str_helper);
        self.buf.movz(1, 0, 0); // is_signed = 0
        self.buf.b(fmt_int_common);

        self.buf.bind(self.int_to_str_helper);
        self.buf.movz(1, 1, 0); // is_signed = 1
        self.buf.bind(fmt_int_common);
        // Fast frameless Base-100 int/uint formatter: ZERO callee-saved stp/ldp on fast path,
        // 2-digits-per-iter LUT with exact unsigned magic `/100` (`(n * 0x51EB851F) >> 37`) for
        // all `n <= u32::MAX`, inline 32B bump alloc, unrolled 3-qword copy!
        // Stack: [sp+0..48] = scratch, [sp+48..80] = rare slow-alloc save (x29, x30, x9, x11).
        self.buf.sub_imm64(31, 31, 80);
        self.buf.add_imm64(9, 31, 24);
        self.buf.movz(15, 0, 0);
        self.buf.strb_uoff(15, 9, 0); // NUL terminator at [sp+24]
        self.buf.movz(11, 0, 0); // len = 0
        self.buf.movz(12, 0, 0); // is_neg = 0
        let non_neg = self.buf.new_label();
        self.buf.cbz(true, 1, non_neg);
        self.buf.cmp_imm(true, 0, 0);
        self.buf.b_cond(Cond::Ge, non_neg);
        self.buf.movz(12, 1, 0);
        self.buf.neg_reg(true, 0, 0);
        self.buf.bind(non_neg);

        let fast_u32_init = self.buf.new_label();
        self.buf.lsr_imm64(14, 0, 32);
        self.buf.cbz(true, 14, fast_u32_init);
        self.buf.movz(13, 10, 0);
        let big_loop = self.buf.new_label();
        self.buf.bind(big_loop);
        self.buf.udiv_reg(true, 14, 0, 13);
        self.buf.msub_reg(true, 15, 14, 13, 0);
        self.buf.add_imm64(15, 15, b'0' as u32);
        self.buf.sub_imm64(9, 9, 1);
        self.buf.strb_uoff(15, 9, 0);
        self.buf.add_imm64(11, 11, 1);
        self.buf.mov_reg(0, 14);
        self.buf.lsr_imm64(14, 0, 32);
        self.buf.cbnz(true, 14, big_loop);

        // Exact unsigned magic `/ 100` for all `0 <= n <= u32::MAX`: `q = (n * 0x51EB851F) >> 37`.
        self.buf.bind(fast_u32_init);
        self.buf.adr(16, digits100_lbl);
        self.buf.load_imm64(10, 0x0000_0000_51EB_851F);
        self.buf.movz(13, 100, 0);
        let fast_dig100 = self.buf.new_label();
        let lt100 = self.buf.new_label();
        let lt10 = self.buf.new_label();
        let done_dig = self.buf.new_label();
        self.buf.bind(fast_dig100);
        self.buf.cmp_imm(true, 0, 100);
        self.buf.b_cond(Cond::Cc, lt100);
        self.buf.mul_reg(true, 14, 0, 10);
        self.buf.lsr_imm64(14, 14, 37); // q = n / 100
        self.buf.msub_reg(true, 15, 14, 13, 0); // rem = n - q * 100
        self.buf.ldrh_reg_lsl1(15, 16, 15);
        self.buf.sub_imm64(9, 9, 2);
        self.buf.strh_uoff(15, 9, 0);
        self.buf.add_imm64(11, 11, 2);
        self.buf.mov_reg(0, 14);
        self.buf.b(fast_dig100);

        self.buf.bind(lt100);
        self.buf.cmp_imm(true, 0, 10);
        self.buf.b_cond(Cond::Cc, lt10);
        self.buf.ldrh_reg_lsl1(15, 16, 0);
        self.buf.sub_imm64(9, 9, 2);
        self.buf.strh_uoff(15, 9, 0);
        self.buf.add_imm64(11, 11, 2);
        self.buf.b(done_dig);

        self.buf.bind(lt10);
        self.buf.add_imm64(15, 0, b'0' as u32);
        self.buf.sub_imm64(9, 9, 1);
        self.buf.strb_uoff(15, 9, 0);
        self.buf.add_imm64(11, 11, 1);
        self.buf.bind(done_dig);

        let no_minus = self.buf.new_label();
        self.buf.cbz(true, 12, no_minus);
        self.buf.movz(15, b'-' as u16, 0);
        self.buf.sub_imm64(9, 9, 1);
        self.buf.strb_uoff(15, 9, 0);
        self.buf.add_imm64(11, 11, 1);
        self.buf.bind(no_minus);

        // Allocate 32-byte RC string object via `_em_alloc` (uses LIFO bin 1 / slab).
        self.buf.str_uoff64(29, 31, 48);
        self.buf.str_uoff64(30, 31, 56);
        self.buf.str_uoff64(9, 31, 64);
        self.buf.str_uoff64(11, 31, 72);
        self.buf.movz(0, 32, 0);
        self.buf.bl(self.alloc_helper);
        self.buf.ldr_uoff64(11, 31, 72);
        self.buf.ldr_uoff64(9, 31, 64);
        self.buf.ldr_uoff64(30, 31, 56);
        self.buf.ldr_uoff64(29, 31, 48);

        // Store len and unrolled 24-byte copy (zero loop, includes trailing NUL!).
        self.buf.str_uoff64(11, 0, 0);
        self.buf.ldr_uoff64(12, 9, 0);
        self.buf.str_uoff64(12, 0, 8);
        self.buf.ldr_uoff64(12, 9, 8);
        self.buf.str_uoff64(12, 0, 16);
        self.buf.ldr_uoff64(12, 9, 16);
        self.buf.str_uoff64(12, 0, 24);
        self.buf.add_imm64(31, 31, 80);
        self.buf.ret();

        // _em_concat2(x0 = str_a, x1 = str_b) -> x0 = new string_obj_ptr
        self.buf.bind(self.concat2_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.mov_reg(19, 0); // a
        self.buf.mov_reg(20, 1); // b
        self.buf.ldr_uoff64(21, 19, 0); // len_a
        self.buf.ldr_uoff64(22, 20, 0); // len_b
        self.buf.add_reg(true, 0, 21, 22);
        self.buf.add_imm64(0, 0, 16); // header + nul pad
        self.buf.bl(self.alloc_helper);
        // x0 = out; store total len
        self.buf.add_reg(true, 9, 21, 22);
        self.buf.str_uoff64(9, 0, 0);
        // Copy a bytes -> out + 8 (8-byte word loop + byte tail)
        self.buf.add_imm64(10, 0, 8);
        self.buf.add_imm64(11, 19, 8);
        self.buf.mov_reg(12, 21);
        let c1_w8 = self.buf.new_label();
        let c1_b1 = self.buf.new_label();
        let c1_end = self.buf.new_label();
        self.buf.bind(c1_w8);
        self.buf.cmp_imm(true, 12, 8);
        self.buf.b_cond(Cond::Lt, c1_b1);
        self.buf.ldr_uoff64(15, 11, 0);
        self.buf.str_uoff64(15, 10, 0);
        self.buf.add_imm64(11, 11, 8);
        self.buf.add_imm64(10, 10, 8);
        self.buf.sub_imm64(12, 12, 8);
        self.buf.b(c1_w8);
        self.buf.bind(c1_b1);
        self.buf.movz(13, 0, 0);
        let c1_blp = self.buf.new_label();
        self.buf.bind(c1_blp);
        self.buf.cmp_reg(true, 13, 12);
        self.buf.b_cond(Cond::Ge, c1_end);
        self.buf.ldrb_reg(15, 11, 13);
        self.buf.strb_reg(15, 10, 13);
        self.buf.add_imm64(13, 13, 1);
        self.buf.b(c1_blp);
        self.buf.bind(c1_end);
        self.buf.add_reg(true, 10, 10, 12);
        // Copy b bytes -> out + 8 + len_a (8-byte word loop + byte tail)
        self.buf.add_imm64(11, 20, 8);
        self.buf.mov_reg(12, 22);
        let c2_w8 = self.buf.new_label();
        let c2_b1 = self.buf.new_label();
        let c2_end = self.buf.new_label();
        self.buf.bind(c2_w8);
        self.buf.cmp_imm(true, 12, 8);
        self.buf.b_cond(Cond::Lt, c2_b1);
        self.buf.ldr_uoff64(15, 11, 0);
        self.buf.str_uoff64(15, 10, 0);
        self.buf.add_imm64(11, 11, 8);
        self.buf.add_imm64(10, 10, 8);
        self.buf.sub_imm64(12, 12, 8);
        self.buf.b(c2_w8);
        self.buf.bind(c2_b1);
        self.buf.movz(13, 0, 0);
        let c2_blp = self.buf.new_label();
        self.buf.bind(c2_blp);
        self.buf.cmp_reg(true, 13, 12);
        self.buf.b_cond(Cond::Ge, c2_end);
        self.buf.ldrb_reg(15, 11, 13);
        self.buf.strb_reg(15, 10, 13);
        self.buf.add_imm64(13, 13, 1);
        self.buf.b(c2_blp);
        self.buf.bind(c2_end);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        // _em_concat_n(x0 = *const *const String, x1 = count) -> x0 = new string_obj_ptr
        // Frameless fast-path: ZERO callee-saved pushes/pops and inline bump allocation!
        self.buf.bind(self.concat_n_helper);
        self.buf.mov_reg(2, 0); // x2 = parts array ptr
        self.buf.mov_reg(3, 1); // x3 = count
        self.buf.movz(4, 0, 0); // x4 = total_bytes
        self.buf.mov_reg(9, 2); // cursor
        self.buf.mov_reg(10, 3); // remaining
        let cn_p1 = self.buf.new_label();
        let cn_p1_done = self.buf.new_label();
        self.buf.bind(cn_p1);
        self.buf.cbz(true, 10, cn_p1_done);
        self.buf.ldr_uoff64(11, 9, 0);
        self.buf.ldr_uoff64(12, 11, 0);
        self.buf.add_reg(true, 4, 4, 12);
        self.buf.add_imm64(9, 9, 8);
        self.buf.sub_imm64(10, 10, 1);
        self.buf.b(cn_p1);
        self.buf.bind(cn_p1_done);

        // Allocate RC string object: `bytes = total_bytes + 16`.
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(2, 3, 31, -16);
        self.buf.stp_pre(4, 15, 31, -16);
        self.buf.add_imm64(0, 4, 16);
        self.buf.bl(self.alloc_helper);
        self.buf.mov_reg(5, 0);
        self.buf.ldp_post(4, 15, 31, 16);
        self.buf.ldp_post(2, 3, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);

        self.buf.str_uoff64(4, 5, 0);
        self.buf.add_imm64(10, 5, 8); // dst byte cursor
        self.buf.mov_reg(9, 2); // parts cursor
        self.buf.mov_reg(6, 3); // remaining
        let cn_p2 = self.buf.new_label();
        let cn_p2_done = self.buf.new_label();
        self.buf.bind(cn_p2);
        self.buf.cbz(true, 6, cn_p2_done);
        self.buf.ldr_uoff64(13, 9, 0);
        self.buf.ldr_uoff64(12, 13, 0); // part.len
        self.buf.add_imm64(13, 13, 8); // part.bytes
        let cn_w8 = self.buf.new_label();
        let cn_b1 = self.buf.new_label();
        let cn_pdone = self.buf.new_label();
        self.buf.bind(cn_w8);
        self.buf.cmp_imm(true, 12, 8);
        self.buf.b_cond(Cond::Lt, cn_b1);
        self.buf.ldr_uoff64(15, 13, 0);
        self.buf.str_uoff64(15, 10, 0);
        self.buf.add_imm64(13, 13, 8);
        self.buf.add_imm64(10, 10, 8);
        self.buf.sub_imm64(12, 12, 8);
        self.buf.b(cn_w8);
        self.buf.bind(cn_b1);
        self.buf.movz(14, 0, 0);
        let cn_blp = self.buf.new_label();
        self.buf.bind(cn_blp);
        self.buf.cmp_reg(true, 14, 12);
        self.buf.b_cond(Cond::Ge, cn_pdone);
        self.buf.ldrb_reg(15, 13, 14);
        self.buf.strb_reg(15, 10, 14);
        self.buf.add_imm64(14, 14, 1);
        self.buf.b(cn_blp);
        self.buf.bind(cn_pdone);
        self.buf.add_reg(true, 10, 10, 12);
        self.buf.add_imm64(9, 9, 8);
        self.buf.sub_imm64(6, 6, 1);
        self.buf.b(cn_p2);
        self.buf.bind(cn_p2_done);
        self.buf.movz(15, 0, 0);
        self.buf.strb_uoff(15, 10, 0);
        self.buf.mov_reg(0, 5);
        self.buf.ret();

        // Static immortal Option::None object ([rc=0, aux=0, desc=0] | [tag = 1u64])
        let option_none = self.intern_static_ctor(1);

        // _em_string_join(x0 = List[String], x1 = sep_str) -> x0 = String
        self.buf.bind(self.string_join_helper);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.mov_reg(19, 0); // parts
        self.buf.mov_reg(20, 1); // sep
        self.buf.movz(21, 0, 0); // total_bytes
        self.buf.movz(22, 0, 0); // count
        self.buf.mov_reg(9, 19);
        let sj_p1 = self.buf.new_label();
        let sj_p1_done = self.buf.new_label();
        self.buf.bind(sj_p1);
        self.buf.cbz(true, 9, sj_p1_done);
        self.buf.ldr_uoff64(10, 9, 0); // part str
        self.buf.ldr_uoff64(11, 10, 0); // part len
        self.buf.add_reg(true, 21, 21, 11);
        self.buf.add_imm64(22, 22, 1);
        self.buf.ldr_uoff64(9, 9, 8);
        self.buf.b(sj_p1);
        self.buf.bind(sj_p1_done);
        let sj_no_sep = self.buf.new_label();
        self.buf.cmp_imm(true, 22, 1);
        self.buf.b_cond(Cond::Le, sj_no_sep);
        self.buf.sub_imm64(9, 22, 1);
        self.buf.ldr_uoff64(10, 20, 0); // sep.len
        self.buf.mul_reg(true, 9, 9, 10);
        self.buf.add_reg(true, 21, 21, 9);
        self.buf.bind(sj_no_sep);
        self.buf.add_imm64(0, 21, 16);
        self.buf.bl(self.alloc_helper);
        self.buf.str_uoff64(21, 0, 0);
        // Copy pass: x9 = cursor in parts, x10 = dst byte ptr, x11 = index
        self.buf.mov_reg(9, 19);
        self.buf.add_imm64(10, 0, 8);
        self.buf.movz(11, 0, 0);
        let sj_p2 = self.buf.new_label();
        let sj_p2_done = self.buf.new_label();
        self.buf.bind(sj_p2);
        self.buf.cbz(true, 9, sj_p2_done);
        // If x11 != 0, copy sep bytes (fast path for 1-byte sep like `"\n"` / `","`)
        let sj_skip_sep = self.buf.new_label();
        self.buf.cbz(true, 11, sj_skip_sep);
        self.buf.ldr_uoff64(12, 20, 0); // sep.len
        self.buf.add_imm64(13, 20, 8); // sep.bytes
        let sj_sep_multi = self.buf.new_label();
        self.buf.cmp_imm(true, 12, 1);
        self.buf.b_cond(Cond::Ne, sj_sep_multi);
        self.buf.movz(14, 0, 0);
        self.buf.ldrb_reg(15, 13, 14);
        self.buf.strb_uoff(15, 10, 0);
        self.buf.add_imm64(10, 10, 1);
        self.buf.b(sj_skip_sep);
        self.buf.bind(sj_sep_multi);
        self.buf.movz(14, 0, 0);
        let sj_sep_cp = self.buf.new_label();
        let sj_sep_done = self.buf.new_label();
        self.buf.bind(sj_sep_cp);
        self.buf.cmp_reg(true, 14, 12);
        self.buf.b_cond(Cond::Ge, sj_sep_done);
        self.buf.ldrb_reg(15, 13, 14);
        self.buf.strb_reg(15, 10, 14);
        self.buf.add_imm64(14, 14, 1);
        self.buf.b(sj_sep_cp);
        self.buf.bind(sj_sep_done);
        self.buf.add_reg(true, 10, 10, 12);
        self.buf.bind(sj_skip_sep);
        // Copy part bytes (8-byte word loop + byte tail)
        self.buf.ldr_uoff64(13, 9, 0); // part str
        self.buf.ldr_uoff64(12, 13, 0); // part.len
        self.buf.add_imm64(13, 13, 8); // part.bytes
        let sj_part_w8 = self.buf.new_label();
        let sj_part_b1 = self.buf.new_label();
        let sj_part_done = self.buf.new_label();
        self.buf.bind(sj_part_w8);
        self.buf.cmp_imm(true, 12, 8);
        self.buf.b_cond(Cond::Lt, sj_part_b1);
        self.buf.ldr_uoff64(15, 13, 0);
        self.buf.str_uoff64(15, 10, 0);
        self.buf.add_imm64(13, 13, 8);
        self.buf.add_imm64(10, 10, 8);
        self.buf.sub_imm64(12, 12, 8);
        self.buf.b(sj_part_w8);
        self.buf.bind(sj_part_b1);
        self.buf.movz(14, 0, 0);
        let sj_part_cp = self.buf.new_label();
        self.buf.bind(sj_part_cp);
        self.buf.cmp_reg(true, 14, 12);
        self.buf.b_cond(Cond::Ge, sj_part_done);
        self.buf.ldrb_reg(15, 13, 14);
        self.buf.strb_reg(15, 10, 14);
        self.buf.add_imm64(14, 14, 1);
        self.buf.b(sj_part_cp);
        self.buf.bind(sj_part_done);
        self.buf.add_reg(true, 10, 10, 12);
        self.buf.add_imm64(11, 11, 1);
        self.buf.ldr_uoff64(9, 9, 8);
        self.buf.b(sj_p2);
        self.buf.bind(sj_p2_done);
        self.buf.movz(15, 0, 0);
        self.buf.strb_uoff(15, 10, 0);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        if self.runtime.core.allocator != AllocatorPolicy::NoHeap {
            // _em_array_from_list(x0 = List[A], x1 = is_ref_elem) -> x0 = Array[A] ([u64 len, elem_0..])
            self.buf.bind(self.array_from_list_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.mov_reg(19, 0); // list
            self.buf.mov_reg(21, 1); // is_ref
            self.buf.movz(20, 0, 0); // len
            self.buf.mov_reg(9, 19);
            let afl_cnt = self.buf.new_label();
            let afl_cnt_done = self.buf.new_label();
            self.buf.bind(afl_cnt);
            self.buf.cbz(true, 9, afl_cnt_done);
            self.buf.add_imm64(20, 20, 1);
            self.buf.ldr_uoff64(9, 9, 8);
            self.buf.b(afl_cnt);
            self.buf.bind(afl_cnt_done);
            self.buf.add_imm64(0, 20, 1);
            self.buf.lsl_imm64(0, 0, 3);
            self.buf.lsl_imm64(1, 21, 63); // DESC_REF_ARRAY if is_ref != 0
            self.buf.bl(self.alloc_rc_helper);
            self.buf.str_uoff64(20, 0, 0);
            self.buf.mov_reg(12, 19);
            self.buf.movz(13, 1, 0);
            let afl_cp = self.buf.new_label();
            let afl_no_dup = self.buf.new_label();
            let afl_cp_done = self.buf.new_label();
            self.buf.bind(afl_cp);
            self.buf.cbz(true, 12, afl_cp_done);
            self.buf.ldr_uoff64(14, 12, 0);
            self.buf.cbz(true, 21, afl_no_dup);
            self.emit_inline_dup(14);
            self.buf.bind(afl_no_dup);
            self.buf.str_reg_lsl3(14, 0, 13);
            self.buf.add_imm64(13, 13, 1);
            self.buf.ldr_uoff64(12, 12, 8);
            self.buf.b(afl_cp);
            self.buf.bind(afl_cp_done);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();

            // _em_array_to_list(x0 = Array[A]) -> x0 = List[A]
            self.buf.bind(self.array_to_list_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.mov_reg(19, 0); // arr
            self.buf.ldr_uoff64(20, 19, 0); // idx = len
            self.buf.ldur64(22, 19, -8);
            self.buf.lsr_imm64(22, 22, 63); // is_ref = (desc >> 63) & 1
            self.buf.movz(21, 0, 0); // list = NULL
            let atl_lp = self.buf.new_label();
            let atl_no_dup = self.buf.new_label();
            let atl_done = self.buf.new_label();
            self.buf.bind(atl_lp);
            self.buf.cbz(true, 20, atl_done);
            self.buf.movz(0, 16, 0);
            self.buf.movz(1, 2, 0);
            self.buf.orr_reg(true, 1, 1, 22); // ref_mask = 0b10 | is_ref
            self.buf.bl(self.alloc_rc_helper);
            self.buf.ldr_reg_lsl3(12, 19, 20);
            self.buf.cbz(true, 22, atl_no_dup);
            self.emit_inline_dup(12);
            self.buf.bind(atl_no_dup);
            self.buf.str_uoff64(12, 0, 0);
            self.buf.str_uoff64(21, 0, 8);
            self.buf.mov_reg(21, 0);
            self.buf.sub_imm64(20, 20, 1);
            self.buf.b(atl_lp);
            self.buf.bind(atl_done);
            self.buf.mov_reg(0, 21);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();

            // _em_array_get(x0 = Array[A], x1 = i32 index) -> x0 = Option[A]
            self.buf.bind(self.array_get_helper);
            self.buf.sxtw(1, 1);
            self.buf.ldr_uoff64(9, 0, 0); // len
            let ag_oob = self.buf.new_label();
            let ag_no_dup = self.buf.new_label();
            self.buf.cmp_reg(true, 1, 9);
            self.buf.b_cond(Cond::Cs, ag_oob); // unsigned >= covers < 0 and >= len
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.ldur64(20, 0, -8);
            self.buf.lsr_imm64(20, 20, 63); // is_ref
            self.buf.add_imm64(10, 1, 1);
            self.buf.ldr_reg_lsl3(19, 0, 10);
            self.buf.cbz(true, 20, ag_no_dup);
            self.emit_inline_dup(19);
            self.buf.bind(ag_no_dup);
            self.buf.movz(0, 16, 0);
            self.buf.lsl_imm64(1, 20, 1); // ref_mask = is_ref << 1
            self.buf.bl(self.alloc_rc_helper);
            self.buf.movz(9, 0, 0); // Some tag = 0
            self.buf.str_uoff64(9, 0, 0);
            self.buf.str_uoff64(19, 0, 8);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
            self.buf.bind(ag_oob);
            self.buf.adr(0, option_none);
            self.buf.ret();

            // _em_array_set(x0 = owned Array[A], x1 = i32 index, x2 = borrowed value) -> x0 = Array[A]
            // Unique fast path (`rc == 1`): writes in place in O(1) without allocating!
            self.buf.bind(self.array_set_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.stp_pre(23, 24, 31, -16);
            self.buf.mov_reg(19, 0); // old arr (owned!)
            self.buf.sxtw(20, 1); // index
            self.buf.mov_reg(21, 2); // value (borrowed)
            self.buf.ldr_uoff64(22, 19, 0); // len
            let aset_in_bounds = self.buf.new_label();
            self.buf.cmp_reg(true, 20, 22);
            self.buf.b_cond(Cond::Cc, aset_in_bounds);
            self.emit_inline_drop(19);
            self.emit_m7_array_set_oob();

            self.buf.bind(aset_in_bounds);
            self.buf.ldur64(23, 19, -8);
            self.buf.lsr_imm64(23, 23, 63); // is_ref
            self.buf.ldur32(9, 19, -16); // rc
            let aset_copy = self.buf.new_label();
            let aset_inplace_val = self.buf.new_label();
            self.buf.cmp_imm(false, 9, 1);
            self.buf.b_cond(Cond::Ne, aset_copy);

            // Unique in-place mutation (`rc == 1`).
            self.buf.add_imm64(24, 20, 1); // slot = idx + 1
            self.buf.cbz(true, 23, aset_inplace_val);
            let aset_done = self.buf.new_label();
            // Dup new value BEFORE dropping old slot so self-aliasing (`a[i] = a[i]`) stays live.
            self.emit_inline_dup(21);
            self.buf.ldr_reg_lsl3(23, 19, 24); // old elem
            self.buf.str_reg_lsl3(21, 19, 24);
            self.emit_inline_drop(23);
            self.buf.mov_reg(0, 19);
            self.buf.b(aset_done);

            self.buf.bind(aset_inplace_val);
            self.buf.str_reg_lsl3(21, 19, 24);
            self.buf.mov_reg(0, 19);
            self.buf.b(aset_done);

            // Shared COW copy (`rc != 1`).
            self.buf.bind(aset_copy);
            self.buf.add_imm64(0, 22, 1);
            self.buf.lsl_imm64(0, 0, 3);
            self.buf.lsl_imm64(1, 23, 63);
            self.buf.bl(self.alloc_rc_helper);
            self.buf.mov_reg(24, 0); // new arr
            self.buf.str_uoff64(22, 24, 0);
            self.buf.add_imm64(15, 20, 1); // target slot = idx + 1
            self.buf.movz(12, 1, 0);
            let aset_cp = self.buf.new_label();
            let aset_cp_no_dup = self.buf.new_label();
            let aset_cp_next = self.buf.new_label();
            let aset_cp_done = self.buf.new_label();
            self.buf.bind(aset_cp);
            self.buf.cmp_reg(true, 12, 22);
            self.buf.b_cond(Cond::Gt, aset_cp_done);
            self.buf.cmp_reg(true, 12, 15);
            self.buf.b_cond(Cond::Eq, aset_cp_next);
            self.buf.ldr_reg_lsl3(13, 19, 12);
            self.buf.cbz(true, 23, aset_cp_no_dup);
            self.emit_inline_dup(13);
            self.buf.bind(aset_cp_no_dup);
            self.buf.str_reg_lsl3(13, 24, 12);
            self.buf.bind(aset_cp_next);
            self.buf.add_imm64(12, 12, 1);
            self.buf.b(aset_cp);
            self.buf.bind(aset_cp_done);
            let aset_val_store = self.buf.new_label();
            self.buf.cbz(true, 23, aset_val_store);
            self.emit_inline_dup(21);
            self.buf.bind(aset_val_store);
            self.buf.str_reg_lsl3(21, 24, 15);
            self.emit_inline_drop(19);
            self.buf.mov_reg(0, 24);
            self.buf.bind(aset_done);
            self.buf.ldp_post(23, 24, 31, 16);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();

            // _em_array_slice(x0 = Array[A], x1 = i32 from, x2 = i32 to) -> x0 = Array[A]
            self.buf.bind(self.array_slice_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.stp_pre(23, 24, 31, -16);
            self.buf.mov_reg(19, 0); // arr
            self.buf.ldur64(23, 19, -8);
            self.buf.lsr_imm64(23, 23, 63); // is_ref
            self.buf.ldr_uoff64(9, 19, 0); // n
            self.buf.sxtw(20, 1); // from
            self.buf.sxtw(21, 2); // to
            let f_ge0 = self.buf.new_label();
            self.buf.cmp_imm(true, 20, 0);
            self.buf.b_cond(Cond::Ge, f_ge0);
            self.buf.movz(20, 0, 0);
            self.buf.bind(f_ge0);
            let f_len = self.buf.new_label();
            self.buf.cmp_reg(true, 20, 9);
            self.buf.b_cond(Cond::Le, f_len);
            self.buf.mov_reg(20, 9);
            self.buf.bind(f_len);
            let t_ge0 = self.buf.new_label();
            self.buf.cmp_imm(true, 21, 0);
            self.buf.b_cond(Cond::Ge, t_ge0);
            self.buf.movz(21, 0, 0);
            self.buf.bind(t_ge0);
            let t_len = self.buf.new_label();
            self.buf.cmp_reg(true, 21, 9);
            self.buf.b_cond(Cond::Le, t_len);
            self.buf.mov_reg(21, 9);
            self.buf.bind(t_len);
            self.buf.sub_reg(true, 22, 21, 20);
            let cnt_ok = self.buf.new_label();
            self.buf.cmp_imm(true, 22, 0);
            self.buf.b_cond(Cond::Ge, cnt_ok);
            self.buf.movz(22, 0, 0);
            self.buf.bind(cnt_ok);
            self.buf.add_imm64(0, 22, 1);
            self.buf.lsl_imm64(0, 0, 3);
            self.buf.lsl_imm64(1, 23, 63);
            self.buf.bl(self.alloc_rc_helper);
            self.buf.str_uoff64(22, 0, 0);
            self.buf.movz(12, 0, 0);
            let sl_cp = self.buf.new_label();
            let sl_no_dup = self.buf.new_label();
            let sl_done = self.buf.new_label();
            self.buf.bind(sl_cp);
            self.buf.cmp_reg(true, 12, 22);
            self.buf.b_cond(Cond::Ge, sl_done);
            self.buf.add_reg(true, 13, 20, 12);
            self.buf.add_imm64(13, 13, 1);
            self.buf.ldr_reg_lsl3(14, 19, 13);
            self.buf.cbz(true, 23, sl_no_dup);
            self.emit_inline_dup(14);
            self.buf.bind(sl_no_dup);
            self.buf.add_imm64(15, 12, 1);
            self.buf.str_reg_lsl3(14, 0, 15);
            self.buf.add_imm64(12, 12, 1);
            self.buf.b(sl_cp);
            self.buf.bind(sl_done);
            self.buf.ldp_post(23, 24, 31, 16);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();

            // _em_array_concat(x0 = List[Array[A]], x1 = is_ref_elem) -> x0 = Array[A]
            self.buf.bind(self.array_concat_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.mov_reg(19, 0); // parts
            self.buf.mov_reg(21, 1); // is_ref
            self.buf.movz(20, 0, 0); // total
            self.buf.mov_reg(9, 19);
            let ac_p1 = self.buf.new_label();
            let ac_p1_done = self.buf.new_label();
            self.buf.bind(ac_p1);
            self.buf.cbz(true, 9, ac_p1_done);
            self.buf.ldr_uoff64(10, 9, 0); // part arr
            self.buf.ldr_uoff64(11, 10, 0); // part len
            self.buf.add_reg(true, 20, 20, 11);
            self.buf.ldr_uoff64(9, 9, 8);
            self.buf.b(ac_p1);
            self.buf.bind(ac_p1_done);
            self.buf.add_imm64(0, 20, 1);
            self.buf.lsl_imm64(0, 0, 3);
            self.buf.lsl_imm64(1, 21, 63);
            self.buf.bl(self.alloc_rc_helper);
            self.buf.str_uoff64(20, 0, 0);
            self.buf.mov_reg(12, 19);
            self.buf.movz(13, 1, 0); // dst word idx
            let ac_outer = self.buf.new_label();
            let ac_done = self.buf.new_label();
            self.buf.bind(ac_outer);
            self.buf.cbz(true, 12, ac_done);
            self.buf.ldr_uoff64(14, 12, 0); // part arr
            self.buf.ldr_uoff64(15, 14, 0); // part len
            self.buf.movz(16, 1, 0);
            let ac_inner = self.buf.new_label();
            let ac_no_dup = self.buf.new_label();
            let ac_inner_done = self.buf.new_label();
            self.buf.bind(ac_inner);
            self.buf.cmp_reg(true, 16, 15);
            self.buf.b_cond(Cond::Gt, ac_inner_done);
            self.buf.ldr_reg_lsl3(11, 14, 16);
            self.buf.cbz(true, 21, ac_no_dup);
            self.emit_inline_dup(11);
            self.buf.bind(ac_no_dup);
            self.buf.str_reg_lsl3(11, 0, 13);
            self.buf.add_imm64(13, 13, 1);
            self.buf.add_imm64(16, 16, 1);
            self.buf.b(ac_inner);
            self.buf.bind(ac_inner_done);
            self.buf.ldr_uoff64(12, 12, 8);
            self.buf.b(ac_outer);
            self.buf.bind(ac_done);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();

            // _em_array_map_range(x0 = i32 lo, x1 = i32 hi, x2 = closure_f, x3 = is_ref_elem) -> x0 = Array[A]
            self.buf.bind(self.array_map_range_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.stp_pre(23, 24, 31, -16);
            self.buf.sxtw(19, 0); // lo
            self.buf.sxtw(9, 1); // hi
            self.buf.mov_reg(20, 2); // closure_f
            self.buf.mov_reg(24, 3); // is_ref
            self.buf.sub_reg(true, 21, 9, 19); // count = hi - lo
            let mr_ok = self.buf.new_label();
            self.buf.cmp_imm(true, 21, 0);
            self.buf.b_cond(Cond::Ge, mr_ok);
            self.buf.movz(21, 0, 0);
            self.buf.bind(mr_ok);
            self.buf.add_imm64(0, 21, 1);
            self.buf.lsl_imm64(0, 0, 3);
            self.buf.lsl_imm64(1, 24, 63);
            self.buf.bl(self.alloc_rc_helper);
            self.buf.mov_reg(22, 0); // out arr
            self.buf.str_uoff64(21, 22, 0);
            self.buf.movz(23, 0, 0); // i = 0
            let mr_lp = self.buf.new_label();
            let mr_done = self.buf.new_label();
            self.buf.bind(mr_lp);
            self.buf.cmp_reg(true, 23, 21);
            self.buf.b_cond(Cond::Ge, mr_done);
            self.buf.mov_reg(0, 20); // env = closure_f
            self.buf.add_reg(false, 1, 19, 23); // wrapping i32: lo + i
            self.buf.movz(2, 0, 0); // null ev if closure expects one
            self.buf.ldr_uoff64(16, 20, 0);
            self.buf.blr(16);
            self.buf.add_imm64(10, 23, 1);
            self.buf.str_reg_lsl3(0, 22, 10);
            self.buf.add_imm64(23, 23, 1);
            self.buf.b(mr_lp);
            self.buf.bind(mr_done);
            self.buf.mov_reg(0, 22);
            self.buf.ldp_post(23, 24, 31, 16);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }

        if self.string_needs.float_to_string {
            self.emit_float_to_str_helper();
        }
        if self.string_needs.any() {
            self.emit_string_helpers(option_none);
        }
        self.emit_bytes_runtime_helpers();
        self.emit_m7_runtime_helpers();
        self.emit_numeric_runtime_helpers(option_none);
        self.emit_host_runtime_helpers();
        if self.uses_fmod {
            self.emit_fmod_helper();
        }
    }

    /// Emits demand-driven exact bit-level IEEE-754 binary64 `fmod` helper.
    ///
    /// Contract: `_em_fmod(d0 = x, d1 = y) -> d0 = fmod(x, y)`.
    /// Uses only caller-saved scratch registers (`x0..=x7`, `x9`, `x10`, `d0`); no stack frame.
    fn emit_fmod_helper(&mut self) {
        let ret_nan = self.buf.new_label();
        let ret_x = self.buf.new_label();
        let ret_zero = self.buf.new_label();
        let x_norm = self.buf.new_label();
        let x_unpacked = self.buf.new_label();
        let y_norm = self.buf.new_label();
        let y_unpacked = self.buf.new_label();
        let loop_lbl = self.buf.new_label();
        let skip_sub = self.buf.new_label();
        let loop_done = self.buf.new_label();
        let pack_sub = self.buf.new_label();

        self.buf.bind(self.fmod_helper);
        self.buf.fmov_x_from_d(0, 0);
        self.buf.fmov_x_from_d(1, 1);
        self.buf.load_imm64(9, 0x8000_0000_0000_0000);
        self.buf.and_reg(true, 2, 0, 9); // x2 = sx
        self.buf.load_imm64(9, 0x7fff_ffff_ffff_ffff);
        self.buf.and_reg(true, 3, 0, 9); // x3 = ax
        self.buf.and_reg(true, 4, 1, 9); // x4 = ay

        self.buf.cbz(true, 4, ret_nan);
        self.buf.load_imm64(9, 0x7ff0_0000_0000_0000);
        self.buf.cmp_reg(true, 3, 9);
        self.buf.b_cond(Cond::Cs, ret_nan); // ax >= Inf
        self.buf.cmp_reg(true, 4, 9);
        self.buf.b_cond(Cond::Hi, ret_nan); // ay > Inf (NaN)

        self.buf.cmp_reg(true, 3, 4);
        self.buf.b_cond(Cond::Cc, ret_x); // ax < ay
        self.buf.b_cond(Cond::Eq, ret_zero); // ax == ay

        self.buf.load_imm64(10, 0x000f_ffff_ffff_ffff);
        self.buf.load_imm64(9, 1u64 << 52);

        // Unpack x -> (x3 = ex, x5 = mx).
        self.buf.and_reg(true, 5, 3, 10);
        self.buf.lsr_imm64(3, 3, 52);
        self.buf.cbnz(true, 3, x_norm);
        self.buf.clz(true, 7, 5);
        self.buf.sub_imm64(7, 7, 11);
        self.buf.lslv_reg(true, 5, 5, 7);
        self.buf.movz(3, 1, 0);
        self.buf.sub_reg(true, 3, 3, 7);
        self.buf.b(x_unpacked);
        self.buf.bind(x_norm);
        self.buf.orr_reg(true, 5, 5, 9);
        self.buf.bind(x_unpacked);

        // Unpack y -> (x4 = ey, x6 = my).
        self.buf.and_reg(true, 6, 4, 10);
        self.buf.lsr_imm64(4, 4, 52);
        self.buf.cbnz(true, 4, y_norm);
        self.buf.clz(true, 7, 6);
        self.buf.sub_imm64(7, 7, 11);
        self.buf.lslv_reg(true, 6, 6, 7);
        self.buf.movz(4, 1, 0);
        self.buf.sub_reg(true, 4, 4, 7);
        self.buf.b(y_unpacked);
        self.buf.bind(y_norm);
        self.buf.orr_reg(true, 6, 6, 9);
        self.buf.bind(y_unpacked);

        // Reduction loop: n = ex - ey >= 0.
        self.buf.sub_reg(true, 7, 3, 4);
        self.buf.bind(loop_lbl);
        self.buf.cmp_reg(true, 5, 6);
        self.buf.b_cond(Cond::Cc, skip_sub);
        self.buf.sub_reg(true, 5, 5, 6);
        self.buf.cbz(true, 5, ret_zero);
        self.buf.bind(skip_sub);
        self.buf.cbz(true, 7, loop_done);
        self.buf.lsl_imm64(5, 5, 1);
        self.buf.sub_imm64(7, 7, 1);
        self.buf.b(loop_lbl);
        self.buf.bind(loop_done);

        // Re-pack (x2 = sx, x4 = ey, x5 = mx).
        self.buf.cbz(true, 5, ret_zero);
        self.buf.clz(true, 7, 5);
        self.buf.sub_imm64(7, 7, 11);
        self.buf.lslv_reg(true, 5, 5, 7);
        self.buf.sub_reg(true, 4, 4, 7);
        self.buf.cmp_imm(true, 4, 0);
        self.buf.b_cond(Cond::Le, pack_sub);

        self.buf.and_reg(true, 5, 5, 10);
        self.buf.lsl_imm64(4, 4, 52);
        self.buf.orr_reg(true, 0, 2, 4);
        self.buf.orr_reg(true, 0, 0, 5);
        self.buf.fmov_d_from_x(0, 0);
        self.buf.ret();

        self.buf.bind(pack_sub);
        self.buf.movz(7, 1, 0);
        self.buf.sub_reg(true, 7, 7, 4);
        self.buf.lsrv_reg(true, 5, 5, 7);
        self.buf.orr_reg(true, 0, 2, 5);
        self.buf.fmov_d_from_x(0, 0);
        self.buf.ret();

        self.buf.bind(ret_x);
        self.buf.ret();

        self.buf.bind(ret_zero);
        self.buf.fmov_d_from_x(0, 2);
        self.buf.ret();

        self.buf.bind(ret_nan);
        self.buf.load_imm64(0, 0x7ff8_0000_0000_0000);
        self.buf.fmov_d_from_x(0, 0);
        self.buf.ret();
    }

    /// Emits demand-driven Ryu `d2s` shortest round-trip `Float.to_string` helper (`[float_fmt]`).
    /// Only emitted when `Builtin::FloatToString` is reachable, keeping non-float binaries free
    /// of the ~9.9 KiB `pow5` lookup tables.
    ///
    /// Contract: `_em_float_to_str(x0 = f64_bits) -> x0 = String`.
    /// Preserves `x19..=x28`, `x29`, `x30`; maintains 16-byte stack alignment.
    fn emit_float_to_str_helper(&mut self) {
        let nan_str = self.intern_string("NaN");
        let inf_str = self.intern_string("Infinity");
        let ninf_str = self.intern_string("-Infinity");
        let zero_str = self.intern_string("0.0");
        let inv_tbl = self
            .buf
            .add_rodata(crate::float_fmt::pow5_inv_split_bytes());
        let fwd_tbl = self.buf.add_rodata(crate::float_fmt::pow5_split_bytes());

        // Leaf sub-helper: `_em_ryu_mul_shift(x0 = m, x1 = entry_ptr, x2 = j) -> x0`.
        // Clobbers only x0, x9..x15.
        let mul_shift_lbl = self.buf.new_label();
        self.buf.bind(mul_shift_lbl);
        self.buf.ldr_uoff64(9, 1, 0); // lo
        self.buf.ldr_uoff64(10, 1, 8); // hi
        self.buf.umulh(11, 0, 9); // b0_hi
        self.buf.mul_reg(true, 12, 0, 10); // b2_lo
        self.buf.umulh(13, 0, 10); // b2_hi
        self.buf.adds_reg(true, 12, 12, 11); // sum_lo
        self.buf.adc_reg(true, 13, 13, 31); // sum_hi
        self.buf.sub_imm64(14, 2, 64); // shift = j - 64
        let ms_ge64 = self.buf.new_label();
        let ms_zero = self.buf.new_label();
        self.buf.cmp_imm(true, 14, 64);
        self.buf.b_cond(Cond::Cs, ms_ge64);
        self.buf.cbz(true, 14, ms_zero);
        self.buf.lsrv_reg(true, 12, 12, 14);
        self.buf.movz(15, 64, 0);
        self.buf.sub_reg(true, 15, 15, 14);
        self.buf.lslv_reg(true, 13, 13, 15);
        self.buf.orr_reg(true, 0, 12, 13);
        self.buf.ret();
        self.buf.bind(ms_zero);
        self.buf.mov_reg(0, 12);
        self.buf.ret();
        self.buf.bind(ms_ge64);
        self.buf.sub_imm64(14, 14, 64);
        self.buf.lsrv_reg(true, 0, 13, 14);
        self.buf.ret();

        // Leaf sub-helper: `_em_ryu_mult5(x0 = val, x1 = q) -> x0 = 0|1`.
        // Returns 1 iff `val` is divisible by `5^q`. Clobbers x0, x1, x9, x10, x11.
        let mult5_lbl = self.buf.new_label();
        self.buf.bind(mult5_lbl);
        self.buf.movz(9, 5, 0);
        let m5_lp = self.buf.new_label();
        let m5_yes = self.buf.new_label();
        let m5_no = self.buf.new_label();
        self.buf.bind(m5_lp);
        self.buf.cbz(true, 1, m5_yes);
        self.buf.udiv_reg(true, 10, 0, 9);
        self.buf.msub_reg(true, 11, 10, 9, 0);
        self.buf.cbnz(true, 11, m5_no);
        self.buf.mov_reg(0, 10);
        self.buf.sub_imm64(1, 1, 1);
        self.buf.b(m5_lp);
        self.buf.bind(m5_yes);
        self.buf.movz(0, 1, 0);
        self.buf.ret();
        self.buf.bind(m5_no);
        self.buf.movz(0, 0, 0);
        self.buf.ret();

        self.buf.bind(self.float_to_str_helper);
        // Fast frameless special-value checks (NaN, +/-Infinity, +/-0.0).
        self.buf.lsr_imm64(9, 0, 63); // sign
        self.buf.lsr_imm64(10, 0, 52);
        self.buf.movz(11, 0x7FF, 0);
        self.buf.and_reg(true, 10, 10, 11); // ieee_exp
        self.buf.load_imm64(12, (1u64 << 52) - 1);
        self.buf.and_reg(true, 12, 0, 12); // ieee_mant

        let fts_not_spec = self.buf.new_label();
        let fts_nan = self.buf.new_label();
        let fts_ninf = self.buf.new_label();
        let fts_zero = self.buf.new_label();
        self.buf.cmp_imm(true, 10, 0x7FF);
        self.buf.b_cond(Cond::Ne, fts_not_spec);
        self.buf.cbnz(true, 12, fts_nan);
        self.buf.cbnz(true, 9, fts_ninf);
        self.buf.adr(0, inf_str);
        self.buf.ret();
        self.buf.bind(fts_ninf);
        self.buf.adr(0, ninf_str);
        self.buf.ret();
        self.buf.bind(fts_nan);
        self.buf.adr(0, nan_str);
        self.buf.ret();

        self.buf.bind(fts_not_spec);
        self.buf.orr_reg(true, 13, 10, 12);
        self.buf.cbz(true, 13, fts_zero);

        // Allocate frame for finite non-zero conversion.
        // [sp+0..32]=rev, [sp+32..64]=digits, [sp+64..112]=out,
        // [sp+112]=mv, [sp+120]=mp, [sp+128]=mm, [sp+136]=mm_shift.
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.mov_sp_to_reg(29);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.stp_pre(23, 24, 31, -16);
        self.buf.stp_pre(25, 26, 31, -16);
        self.buf.sub_imm64(31, 31, 144);

        self.buf.mov_reg(19, 9); // x19 = sign
        // Decode (e2, m2): subnormal vs normal.
        let fts_normal = self.buf.new_label();
        let fts_decoded = self.buf.new_label();
        self.buf.cbnz(true, 10, fts_normal);
        self.buf.load_imm64(13, (-1076i64) as u64); // e2 = 1 - 1023 - 52 - 2
        self.buf.mov_reg(14, 12); // m2 = ieee_mant
        self.buf.b(fts_decoded);
        self.buf.bind(fts_normal);
        self.buf.sub_imm64(13, 10, 1077); // e2 = ieee_exp - 1023 - 52 - 2
        self.buf.load_imm64(14, 1u64 << 52);
        self.buf.orr_reg(true, 14, 14, 12); // m2 = (1 << 52) | ieee_mant
        self.buf.bind(fts_decoded);

        // x24 flags: bit 0 = accept_bounds, bit 1 = vr_tz, bit 2 = vm_tz.
        self.buf.movz(15, 1, 0);
        self.buf.and_reg(true, 15, 14, 15); // m2 & 1
        self.buf.cmp_imm(true, 15, 0);
        self.buf.cset(24, Cond::Eq); // accept_bounds = even

        // mv = 4 * m2, mm_shift = (ieee_mant != 0 || ieee_exp <= 1), mp = mv + 2, mm = mv - 1 - mm_shift.
        self.buf.lsl_imm64(15, 14, 2); // mv
        self.buf.str_uoff64(15, 31, 112);
        self.buf.add_imm64(16, 15, 2); // mp
        self.buf.str_uoff64(16, 31, 120);
        let fts_mms1 = self.buf.new_label();
        let fts_mms_done = self.buf.new_label();
        self.buf.cbnz(true, 12, fts_mms1);
        self.buf.cmp_imm(true, 10, 1);
        self.buf.b_cond(Cond::Ls, fts_mms1);
        self.buf.movz(16, 0, 0);
        self.buf.b(fts_mms_done);
        self.buf.bind(fts_mms1);
        self.buf.movz(16, 1, 0);
        self.buf.bind(fts_mms_done);
        self.buf.str_uoff64(16, 31, 136); // mm_shift
        self.buf.sub_imm64(15, 15, 1);
        self.buf.sub_reg(true, 15, 15, 16); // mm
        self.buf.str_uoff64(15, 31, 128);

        let fts_neg_e2 = self.buf.new_label();
        let fts_scaled = self.buf.new_label();
        self.buf.cmp_imm(true, 13, 0);
        self.buf.b_cond(Cond::Lt, fts_neg_e2);

        // ---- Branch e2 >= 0 ----
        self.buf.load_imm64(9, 78_913);
        self.buf.mul_reg(true, 10, 13, 9);
        self.buf.lsr_imm64(10, 10, 18); // log10_pow2(e2)
        self.buf.cmp_imm(true, 13, 3);
        self.buf.cset(11, Cond::Gt);
        self.buf.sub_reg(true, 25, 10, 11); // x25 = q
        self.buf.mov_reg(23, 25); // x23 = e10 = q
        // pow5bits(q)
        let p5b_pos_done = self.buf.new_label();
        self.buf.movz(10, 1, 0);
        self.buf.cbz(true, 25, p5b_pos_done);
        self.buf.load_imm64(9, 1_217_359);
        self.buf.mul_reg(true, 10, 25, 9);
        self.buf.lsr_imm64(10, 10, 19);
        self.buf.add_imm64(10, 10, 1);
        self.buf.bind(p5b_pos_done);
        // i = -e2 + q + 124 + pow5bits(q)
        self.buf.add_imm64(26, 10, 124);
        self.buf.add_reg(true, 26, 26, 25);
        self.buf.sub_reg(true, 26, 26, 13); // x26 = i
        // entry_ptr = inv_tbl + (q << 4)
        self.buf.adr(9, inv_tbl);
        self.buf.lsl_imm64(10, 25, 4);
        self.buf.add_reg(true, 22, 9, 10); // x22 = entry_ptr (temp)

        self.buf.ldr_uoff64(0, 31, 112); // mv
        self.buf.mov_reg(1, 22);
        self.buf.mov_reg(2, 26);
        self.buf.bl(mul_shift_lbl);
        self.buf.mov_reg(20, 0); // x20 = vr
        self.buf.ldr_uoff64(0, 31, 120); // mp
        self.buf.mov_reg(1, 22);
        self.buf.mov_reg(2, 26);
        self.buf.bl(mul_shift_lbl);
        self.buf.mov_reg(21, 0); // x21 = vp
        self.buf.ldr_uoff64(0, 31, 128); // mm
        self.buf.mov_reg(1, 22);
        self.buf.mov_reg(2, 26);
        self.buf.bl(mul_shift_lbl);
        self.buf.mov_reg(22, 0); // x22 = vm

        self.buf.cmp_imm(true, 25, 21);
        self.buf.b_cond(Cond::Gt, fts_scaled);
        // if mv % 5 == 0
        self.buf.ldr_uoff64(9, 31, 112); // mv
        self.buf.movz(10, 5, 0);
        self.buf.udiv_reg(true, 11, 9, 10);
        self.buf.msub_reg(true, 11, 11, 10, 9);
        let pos_not_div5 = self.buf.new_label();
        let pos_not_acc = self.buf.new_label();
        self.buf.cbnz(true, 11, pos_not_div5);
        self.buf.mov_reg(0, 9);
        self.buf.mov_reg(1, 25);
        self.buf.bl(mult5_lbl);
        self.buf.lsl_imm64(0, 0, 1);
        self.buf.orr_reg(true, 24, 24, 0); // vr_tz = mult5(mv, q)
        self.buf.b(fts_scaled);
        self.buf.bind(pos_not_div5);
        self.buf.movz(9, 1, 0);
        self.buf.and_reg(true, 9, 24, 9);
        self.buf.cbz(true, 9, pos_not_acc);
        self.buf.ldr_uoff64(0, 31, 128); // mm
        self.buf.mov_reg(1, 25);
        self.buf.bl(mult5_lbl);
        self.buf.lsl_imm64(0, 0, 2);
        self.buf.orr_reg(true, 24, 24, 0); // vm_tz = mult5(mm, q)
        self.buf.b(fts_scaled);
        self.buf.bind(pos_not_acc);
        self.buf.ldr_uoff64(0, 31, 120); // mp
        self.buf.mov_reg(1, 25);
        self.buf.bl(mult5_lbl);
        self.buf.sub_reg(true, 21, 21, 0); // vp -= mult5(mp, q)
        self.buf.b(fts_scaled);

        // ---- Branch e2 < 0 ----
        self.buf.bind(fts_neg_e2);
        self.buf.neg_reg(true, 13, 13); // -e2 > 0
        self.buf.load_imm64(9, 732_923);
        self.buf.mul_reg(true, 10, 13, 9);
        self.buf.lsr_imm64(10, 10, 20); // log10_pow5(-e2)
        self.buf.cmp_imm(true, 13, 1);
        self.buf.cset(11, Cond::Gt);
        self.buf.sub_reg(true, 25, 10, 11); // x25 = q
        self.buf.sub_reg(true, 23, 25, 13); // x23 = e10 = q + e2 = q - (-e2)
        self.buf.sub_reg(true, 14, 13, 25); // i = -e2 - q
        // pow5bits(i)
        let p5b_neg_done = self.buf.new_label();
        self.buf.movz(10, 1, 0);
        self.buf.cbz(true, 14, p5b_neg_done);
        self.buf.load_imm64(9, 1_217_359);
        self.buf.mul_reg(true, 10, 14, 9);
        self.buf.lsr_imm64(10, 10, 19);
        self.buf.add_imm64(10, 10, 1);
        self.buf.bind(p5b_neg_done);
        // j = q - (pow5bits(i) - 125) = q + 125 - pow5bits(i)
        self.buf.add_imm64(26, 25, 125);
        self.buf.sub_reg(true, 26, 26, 10); // x26 = j
        // entry_ptr = fwd_tbl + (i << 4)
        self.buf.adr(9, fwd_tbl);
        self.buf.lsl_imm64(10, 14, 4);
        self.buf.add_reg(true, 22, 9, 10); // x22 = entry_ptr (temp)

        self.buf.ldr_uoff64(0, 31, 112); // mv
        self.buf.mov_reg(1, 22);
        self.buf.mov_reg(2, 26);
        self.buf.bl(mul_shift_lbl);
        self.buf.mov_reg(20, 0); // x20 = vr
        self.buf.ldr_uoff64(0, 31, 120); // mp
        self.buf.mov_reg(1, 22);
        self.buf.mov_reg(2, 26);
        self.buf.bl(mul_shift_lbl);
        self.buf.mov_reg(21, 0); // x21 = vp
        self.buf.ldr_uoff64(0, 31, 128); // mm
        self.buf.mov_reg(1, 22);
        self.buf.mov_reg(2, 26);
        self.buf.bl(mul_shift_lbl);
        self.buf.mov_reg(22, 0); // x22 = vm

        let neg_q_gt1 = self.buf.new_label();
        let neg_not_acc = self.buf.new_label();
        self.buf.cmp_imm(true, 25, 1);
        self.buf.b_cond(Cond::Gt, neg_q_gt1);
        // q <= 1: vr_tz = true
        self.buf.movz(9, 2, 0);
        self.buf.orr_reg(true, 24, 24, 9);
        self.buf.movz(9, 1, 0);
        self.buf.and_reg(true, 9, 24, 9);
        self.buf.cbz(true, 9, neg_not_acc);
        self.buf.ldr_uoff64(9, 31, 136); // mm_shift
        self.buf.lsl_imm64(9, 9, 2);
        self.buf.orr_reg(true, 24, 24, 9); // vm_tz = (mm_shift == 1)
        self.buf.b(fts_scaled);
        self.buf.bind(neg_not_acc);
        self.buf.sub_imm64(21, 21, 1); // vp -= 1
        self.buf.b(fts_scaled);

        self.buf.bind(neg_q_gt1);
        self.buf.cmp_imm(true, 25, 63);
        self.buf.b_cond(Cond::Cs, fts_scaled);
        // vr_tz = ((mv & ((1 << (q - 1)) - 1)) == 0)
        self.buf.sub_imm64(9, 25, 1);
        self.buf.movz(10, 1, 0);
        self.buf.lslv_reg(true, 10, 10, 9);
        self.buf.sub_imm64(10, 10, 1);
        self.buf.ldr_uoff64(11, 31, 112); // mv
        self.buf.and_reg(true, 11, 11, 10);
        self.buf.cbnz(true, 11, fts_scaled);
        self.buf.movz(9, 2, 0);
        self.buf.orr_reg(true, 24, 24, 9);

        // ---- Step 4: Shortest decimal selection ----
        self.buf.bind(fts_scaled);
        self.buf.movz(25, 0, 0); // x25 = last_removed_digit
        self.buf.movz(26, 0, 0); // x26 = removed
        self.buf.movz(13, 10, 0); // x13 = 10
        let fts_fast = self.buf.new_label();
        let fts_gen_lp = self.buf.new_label();
        let fts_gen_after = self.buf.new_label();
        let fts_vm_lp = self.buf.new_label();
        let fts_vm_after = self.buf.new_label();
        let fts_gen_even_done = self.buf.new_label();
        let fts_round_up = self.buf.new_label();
        let fts_have_out = self.buf.new_label();

        self.buf.movz(9, 6, 0); // vr_tz (2) | vm_tz (4)
        self.buf.and_reg(true, 9, 24, 9);
        self.buf.cbz(true, 9, fts_fast);

        // General trailing-zeros loop.
        self.buf.bind(fts_gen_lp);
        self.buf.udiv_reg(true, 9, 21, 13); // vp / 10
        self.buf.udiv_reg(true, 10, 22, 13); // vm / 10
        self.buf.cmp_reg(true, 9, 10);
        self.buf.b_cond(Cond::Ls, fts_gen_after);
        self.buf.msub_reg(true, 11, 10, 13, 22); // vm % 10
        let g_keep_vmtz = self.buf.new_label();
        self.buf.cbz(true, 11, g_keep_vmtz);
        self.buf.movz(12, 3, 0); // keep bits 0..=1, clear bit 2
        self.buf.and_reg(true, 24, 24, 12);
        self.buf.bind(g_keep_vmtz);
        let g_keep_vrtz = self.buf.new_label();
        self.buf.cbz(true, 25, g_keep_vrtz);
        self.buf.movz(12, 5, 0); // keep bits 0 & 2, clear bit 1
        self.buf.and_reg(true, 24, 24, 12);
        self.buf.bind(g_keep_vrtz);
        self.buf.udiv_reg(true, 12, 20, 13); // vr / 10
        self.buf.msub_reg(true, 25, 12, 13, 20); // last_removed_digit = vr % 10
        self.buf.mov_reg(20, 12);
        self.buf.mov_reg(21, 9);
        self.buf.mov_reg(22, 10);
        self.buf.add_imm64(26, 26, 1);
        self.buf.b(fts_gen_lp);

        self.buf.bind(fts_gen_after);
        self.buf.movz(9, 4, 0);
        self.buf.and_reg(true, 9, 24, 9);
        self.buf.cbz(true, 9, fts_vm_after);
        self.buf.bind(fts_vm_lp);
        self.buf.udiv_reg(true, 10, 22, 13); // vm / 10
        self.buf.msub_reg(true, 11, 10, 13, 22); // vm % 10
        self.buf.cbnz(true, 11, fts_vm_after);
        let v_keep_vrtz = self.buf.new_label();
        self.buf.cbz(true, 25, v_keep_vrtz);
        self.buf.movz(12, 5, 0);
        self.buf.and_reg(true, 24, 24, 12);
        self.buf.bind(v_keep_vrtz);
        self.buf.udiv_reg(true, 12, 20, 13);
        self.buf.msub_reg(true, 25, 12, 13, 20);
        self.buf.mov_reg(20, 12);
        self.buf.mov_reg(22, 10);
        self.buf.add_imm64(26, 26, 1);
        self.buf.b(fts_vm_lp);

        self.buf.bind(fts_vm_after);
        // If vr_tz && last_removed_digit == 5 && vr % 2 == 0 -> last_removed_digit = 4
        self.buf.movz(9, 2, 0);
        self.buf.and_reg(true, 9, 24, 9);
        self.buf.cbz(true, 9, fts_gen_even_done);
        self.buf.cmp_imm(true, 25, 5);
        self.buf.b_cond(Cond::Ne, fts_gen_even_done);
        self.buf.movz(9, 1, 0);
        self.buf.and_reg(true, 9, 20, 9);
        self.buf.cbnz(true, 9, fts_gen_even_done);
        self.buf.movz(25, 4, 0);
        self.buf.bind(fts_gen_even_done);
        // round_up = (vr == vm && !(accept_bounds && vm_tz)) || last_removed_digit >= 5
        self.buf.cmp_imm(true, 25, 5);
        self.buf.b_cond(Cond::Cs, fts_round_up);
        self.buf.cmp_reg(true, 20, 22);
        self.buf.b_cond(Cond::Ne, fts_have_out);
        self.buf.movz(9, 5, 0); // accept_bounds (1) | vm_tz (4)
        self.buf.and_reg(true, 10, 24, 9);
        self.buf.cmp_imm(true, 10, 5);
        self.buf.b_cond(Cond::Ne, fts_round_up);
        self.buf.b(fts_have_out);

        // Fast non-trailing-zeros loop.
        self.buf.bind(fts_fast);
        let fts_fast_lp = self.buf.new_label();
        let fts_fast_after = self.buf.new_label();
        self.buf.bind(fts_fast_lp);
        self.buf.udiv_reg(true, 9, 21, 13);
        self.buf.udiv_reg(true, 10, 22, 13);
        self.buf.cmp_reg(true, 9, 10);
        self.buf.b_cond(Cond::Ls, fts_fast_after);
        self.buf.udiv_reg(true, 12, 20, 13);
        self.buf.msub_reg(true, 25, 12, 13, 20);
        self.buf.mov_reg(20, 12);
        self.buf.mov_reg(21, 9);
        self.buf.mov_reg(22, 10);
        self.buf.add_imm64(26, 26, 1);
        self.buf.b(fts_fast_lp);
        self.buf.bind(fts_fast_after);
        self.buf.cmp_imm(true, 25, 5);
        self.buf.b_cond(Cond::Cs, fts_round_up);
        self.buf.cmp_reg(true, 20, 22);
        self.buf.b_cond(Cond::Ne, fts_have_out);

        self.buf.bind(fts_round_up);
        self.buf.add_imm64(20, 20, 1);
        self.buf.bind(fts_have_out);
        self.buf.add_reg(true, 23, 23, 26); // x23 = exp = e10 + removed

        // ---- Step 5: Convert output -> ASCII digits in [sp+32..64] ----
        self.buf.mov_sp_to_reg(9); // rev base
        self.buf.movz(10, 0, 0); // k_orig
        let d_nz = self.buf.new_label();
        let d_rev_done = self.buf.new_label();
        let d_rev_lp = self.buf.new_label();
        self.buf.cbnz(true, 20, d_nz);
        self.buf.movz(11, u16::from(b'0'), 0);
        self.buf.strb_uoff(11, 9, 0);
        self.buf.movz(10, 1, 0);
        self.buf.b(d_rev_done);
        self.buf.bind(d_nz);
        self.buf.bind(d_rev_lp);
        self.buf.cbz(true, 20, d_rev_done);
        self.buf.udiv_reg(true, 11, 20, 13);
        self.buf.msub_reg(true, 12, 11, 13, 20);
        self.buf.add_imm(false, 12, 12, u32::from(b'0'));
        self.buf.strb_reg(12, 9, 10);
        self.buf.add_imm64(10, 10, 1);
        self.buf.mov_reg(20, 11);
        self.buf.b(d_rev_lp);
        self.buf.bind(d_rev_done);

        // Reverse into digits[0..k_orig] at [sp+32].
        self.buf.add_imm64(11, 31, 32); // digits base
        self.buf.movz(12, 0, 0);
        let d_cp_lp = self.buf.new_label();
        let d_cp_done = self.buf.new_label();
        self.buf.bind(d_cp_lp);
        self.buf.cmp_reg(true, 12, 10);
        self.buf.b_cond(Cond::Cs, d_cp_done);
        self.buf.sub_reg(true, 14, 10, 12);
        self.buf.sub_imm64(14, 14, 1);
        self.buf.ldrb_reg(15, 9, 14);
        self.buf.strb_reg(15, 11, 12);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(d_cp_lp);
        self.buf.bind(d_cp_done);

        // n = exp + k_orig (x23); trim trailing zeros -> x24 = k.
        self.buf.add_reg(true, 23, 23, 10);
        self.buf.mov_reg(24, 10);
        let d_trim_lp = self.buf.new_label();
        let d_trim_done = self.buf.new_label();
        self.buf.bind(d_trim_lp);
        self.buf.cmp_imm(true, 24, 1);
        self.buf.b_cond(Cond::Ls, d_trim_done);
        self.buf.sub_imm64(14, 24, 1);
        self.buf.ldrb_reg(15, 11, 14);
        self.buf.cmp_imm(false, 15, u32::from(b'0'));
        self.buf.b_cond(Cond::Ne, d_trim_done);
        self.buf.sub_imm64(24, 24, 1);
        self.buf.b(d_trim_lp);
        self.buf.bind(d_trim_done);

        // Format into out buffer [sp+64..112], x22 = cursor.
        self.buf.add_imm64(21, 31, 64); // out base
        self.buf.mov_reg(22, 21); // cursor
        let fmt_no_sign = self.buf.new_label();
        self.buf.cbz(true, 19, fmt_no_sign);
        self.buf.movz(15, u16::from(b'-'), 0);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.bind(fmt_no_sign);

        let fmt_check_frac = self.buf.new_label();
        let fmt_check_lead = self.buf.new_label();
        let fmt_sci = self.buf.new_label();
        let fmt_done = self.buf.new_label();

        // Case 1: k <= n && n <= 21 -> digits[0..k], (n-k) '0's, ".0"
        self.buf.cmp_reg(true, 24, 23);
        self.buf.b_cond(Cond::Gt, fmt_check_frac);
        self.buf.cmp_imm(true, 23, 21);
        self.buf.b_cond(Cond::Gt, fmt_check_frac);
        self.buf.movz(12, 0, 0);
        let c1_d = self.buf.new_label();
        let c1_z = self.buf.new_label();
        let c1_zd = self.buf.new_label();
        self.buf.bind(c1_d);
        self.buf.cmp_reg(true, 12, 24);
        self.buf.b_cond(Cond::Cs, c1_z);
        self.buf.ldrb_reg(15, 11, 12);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(c1_d);
        self.buf.bind(c1_z);
        self.buf.cmp_reg(true, 12, 23);
        self.buf.b_cond(Cond::Ge, c1_zd);
        self.buf.movz(15, u16::from(b'0'), 0);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(c1_z);
        self.buf.bind(c1_zd);
        self.buf.movz(15, u16::from(b'.'), 0);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.movz(15, u16::from(b'0'), 0);
        self.buf.strb_uoff(15, 22, 1);
        self.buf.add_imm64(22, 22, 2);
        self.buf.b(fmt_done);

        // Case 2: 0 < n && n <= 21 -> digits[0..n], '.', digits[n..k]
        self.buf.bind(fmt_check_frac);
        self.buf.cmp_imm(true, 23, 0);
        self.buf.b_cond(Cond::Le, fmt_check_lead);
        self.buf.cmp_imm(true, 23, 21);
        self.buf.b_cond(Cond::Gt, fmt_sci);
        self.buf.movz(12, 0, 0);
        let c2_p1 = self.buf.new_label();
        let c2_dot = self.buf.new_label();
        let c2_p2 = self.buf.new_label();
        self.buf.bind(c2_p1);
        self.buf.cmp_reg(true, 12, 23);
        self.buf.b_cond(Cond::Cs, c2_dot);
        self.buf.ldrb_reg(15, 11, 12);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(c2_p1);
        self.buf.bind(c2_dot);
        self.buf.movz(15, u16::from(b'.'), 0);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.bind(c2_p2);
        self.buf.cmp_reg(true, 12, 24);
        self.buf.b_cond(Cond::Cs, fmt_done);
        self.buf.ldrb_reg(15, 11, 12);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(c2_p2);

        // Case 3: -6 < n && n <= 0 -> "0.", (-n) '0's, digits[0..k]
        self.buf.bind(fmt_check_lead);
        self.buf.load_imm64(9, (-6i64) as u64);
        self.buf.cmp_reg(true, 23, 9);
        self.buf.b_cond(Cond::Le, fmt_sci);
        self.buf.movz(15, u16::from(b'0'), 0);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.movz(15, u16::from(b'.'), 0);
        self.buf.strb_uoff(15, 22, 1);
        self.buf.add_imm64(22, 22, 2);
        self.buf.mov_reg(12, 23);
        let c3_z = self.buf.new_label();
        let c3_d = self.buf.new_label();
        self.buf.bind(c3_z);
        self.buf.cmp_imm(true, 12, 0);
        self.buf.b_cond(Cond::Ge, c3_d);
        self.buf.movz(15, u16::from(b'0'), 0);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(c3_z);
        self.buf.bind(c3_d);
        self.buf.movz(12, 0, 0);
        let c3_dlp = self.buf.new_label();
        self.buf.bind(c3_dlp);
        self.buf.cmp_reg(true, 12, 24);
        self.buf.b_cond(Cond::Cs, fmt_done);
        self.buf.ldrb_reg(15, 11, 12);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(c3_dlp);

        // Case 4: scientific `d[.ddd]e(+|-)exp` (unpadded exponent).
        self.buf.bind(fmt_sci);
        self.buf.movz(12, 0, 0);
        self.buf.ldrb_reg(15, 11, 12);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        let sc_exp = self.buf.new_label();
        self.buf.cmp_imm(true, 24, 1);
        self.buf.b_cond(Cond::Ls, sc_exp);
        self.buf.movz(15, u16::from(b'.'), 0);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.movz(12, 1, 0);
        let sc_dlp = self.buf.new_label();
        self.buf.bind(sc_dlp);
        self.buf.cmp_reg(true, 12, 24);
        self.buf.b_cond(Cond::Cs, sc_exp);
        self.buf.ldrb_reg(15, 11, 12);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(sc_dlp);
        self.buf.bind(sc_exp);
        self.buf.movz(15, u16::from(b'e'), 0);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.sub_imm64(23, 23, 1); // e = n - 1
        let sc_pos = self.buf.new_label();
        let sc_sign_done = self.buf.new_label();
        self.buf.cmp_imm(true, 23, 0);
        self.buf.b_cond(Cond::Ge, sc_pos);
        self.buf.movz(15, u16::from(b'-'), 0);
        self.buf.neg_reg(true, 23, 23);
        self.buf.b(sc_sign_done);
        self.buf.bind(sc_pos);
        self.buf.movz(15, u16::from(b'+'), 0);
        self.buf.bind(sc_sign_done);
        self.buf.strb_uoff(15, 22, 1);
        self.buf.add_imm64(22, 22, 2);
        // Format unsigned `e` (0..=324) into [sp+0..8], then reverse into cursor.
        self.buf.mov_sp_to_reg(9);
        self.buf.movz(10, 0, 0);
        let sc_e_lp = self.buf.new_label();
        let sc_e_cp = self.buf.new_label();
        self.buf.bind(sc_e_lp);
        self.buf.udiv_reg(true, 11, 23, 13);
        self.buf.msub_reg(true, 12, 11, 13, 23);
        self.buf.add_imm(false, 12, 12, u32::from(b'0'));
        self.buf.strb_reg(12, 9, 10);
        self.buf.add_imm64(10, 10, 1);
        self.buf.mov_reg(23, 11);
        self.buf.cbnz(true, 23, sc_e_lp);
        self.buf.bind(sc_e_cp);
        self.buf.cbz(true, 10, fmt_done);
        self.buf.sub_imm64(10, 10, 1);
        self.buf.ldrb_reg(15, 9, 10);
        self.buf.strb_uoff(15, 22, 0);
        self.buf.add_imm64(22, 22, 1);
        self.buf.b(sc_e_cp);

        // Allocate final String `[u64 len, bytes..., 0]`.
        self.buf.bind(fmt_done);
        self.buf.sub_reg(true, 23, 22, 21); // len
        self.buf.add_imm64(0, 23, 16);
        self.buf.bl(self.alloc_helper);
        self.buf.str_uoff64(23, 0, 0);
        self.buf.add_imm64(10, 0, 8);
        self.buf.movz(12, 0, 0);
        let fc_lp = self.buf.new_label();
        let fc_done = self.buf.new_label();
        self.buf.bind(fc_lp);
        self.buf.cmp_reg(true, 12, 23);
        self.buf.b_cond(Cond::Cs, fc_done);
        self.buf.ldrb_reg(15, 21, 12);
        self.buf.strb_reg(15, 10, 12);
        self.buf.add_imm64(12, 12, 1);
        self.buf.b(fc_lp);
        self.buf.bind(fc_done);
        self.buf.movz(15, 0, 0);
        self.buf.strb_reg(15, 10, 23);

        self.buf.add_imm64(31, 31, 144);
        self.buf.ldp_post(25, 26, 31, 16);
        self.buf.ldp_post(23, 24, 31, 16);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();

        self.buf.bind(fts_zero);
        self.buf.adr(0, zero_str);
        self.buf.ret();
    }

    /// Emits demand-driven string runtime helpers for M2-M4 operations.
    /// Only the helpers reachable in the lowered module are emitted, and the ~9.8 KiB Unicode
    /// 17.0.0 UAX #29 range tables are emitted only when `String.length`, `String.chars`, or
    /// `String.split` is reachable.
    ///
    /// ABI & safety invariants:
    /// - Preserves callee-saved `x19..=x26`, `x29`, `x30`; never touches `x18`, `x27`, or `x28`
    ///   (except inside `_em_alloc` calls).
    /// - Borrows all input strings (`[u64 byte_len, u8 bytes[0..byte_len], 0]`) without mutating
    ///   or freeing them and without depending on NUL termination.
    /// - Maintains 16-byte stack alignment across every call.
    fn emit_string_helpers(&mut self, option_none: Label) {
        let needs = self.string_needs;
        let utf8_next_helper = self.buf.new_label();
        let ucd_class_helper = self.buf.new_label();
        let gcb_helper = self.buf.new_label();
        let grapheme_end_helper = self.buf.new_label();
        let str_from_slice_helper = self.buf.new_label();
        let str_find_helper = self.buf.new_label();
        let is_ws_helper = self.buf.new_label();

        if needs.utf8_next() {
            // _em_utf8_next(x0 = bytes_ptr, x1 = offset) -> (x0 = cp, x1 = byte_len)
            // Leaf decoder for valid UTF-8; borrows `bytes_ptr`; clobbers `x0, x1, x9..=x12`.
            self.buf.bind(utf8_next_helper);
            self.buf.ldrb_reg(9, 0, 1); // b0
            let u8_multi = self.buf.new_label();
            self.buf.cmp_imm(false, 9, 0x80);
            self.buf.b_cond(Cond::Cs, u8_multi);
            self.buf.mov_reg(0, 9);
            self.buf.movz(1, 1, 0);
            self.buf.ret();

            self.buf.bind(u8_multi);
            let u8_3or4 = self.buf.new_label();
            self.buf.cmp_imm(false, 9, 0xE0);
            self.buf.b_cond(Cond::Cs, u8_3or4);
            self.buf.add_imm64(10, 1, 1);
            self.buf.ldrb_reg(10, 0, 10);
            self.buf.movz(12, 0x1F, 0);
            self.buf.and_reg(false, 9, 9, 12);
            self.buf.lsl_imm32(9, 9, 6);
            self.buf.movz(12, 0x3F, 0);
            self.buf.and_reg(false, 10, 10, 12);
            self.buf.orr_reg(false, 0, 9, 10);
            self.buf.movz(1, 2, 0);
            self.buf.ret();

            self.buf.bind(u8_3or4);
            let u8_4 = self.buf.new_label();
            self.buf.cmp_imm(false, 9, 0xF0);
            self.buf.b_cond(Cond::Cs, u8_4);
            self.buf.add_imm64(10, 1, 1);
            self.buf.ldrb_reg(10, 0, 10);
            self.buf.add_imm64(11, 1, 2);
            self.buf.ldrb_reg(11, 0, 11);
            self.buf.movz(12, 0x0F, 0);
            self.buf.and_reg(false, 9, 9, 12);
            self.buf.lsl_imm32(9, 9, 12);
            self.buf.movz(12, 0x3F, 0);
            self.buf.and_reg(false, 10, 10, 12);
            self.buf.lsl_imm32(10, 10, 6);
            self.buf.orr_reg(false, 9, 9, 10);
            self.buf.and_reg(false, 11, 11, 12);
            self.buf.orr_reg(false, 0, 9, 11);
            self.buf.movz(1, 3, 0);
            self.buf.ret();

            self.buf.bind(u8_4);
            self.buf.movz(12, 0x07, 0);
            self.buf.and_reg(false, 9, 9, 12);
            self.buf.lsl_imm32(9, 9, 18);
            self.buf.movz(12, 0x3F, 0);
            self.buf.add_imm64(10, 1, 1);
            self.buf.ldrb_reg(10, 0, 10);
            self.buf.and_reg(false, 10, 10, 12);
            self.buf.lsl_imm32(10, 10, 12);
            self.buf.orr_reg(false, 9, 9, 10);
            self.buf.add_imm64(10, 1, 2);
            self.buf.ldrb_reg(10, 0, 10);
            self.buf.and_reg(false, 10, 10, 12);
            self.buf.lsl_imm32(10, 10, 6);
            self.buf.orr_reg(false, 9, 9, 10);
            self.buf.add_imm64(10, 1, 3);
            self.buf.ldrb_reg(10, 0, 10);
            self.buf.and_reg(false, 10, 10, 12);
            self.buf.orr_reg(false, 0, 9, 10);
            self.buf.movz(1, 4, 0);
            self.buf.ret();
        }

        if needs.str_from_slice() {
            // _em_str_from_slice(x0 = bytes_ptr, x1 = byte_len) -> x0 = new_str_ptr
            // Copies `byte_len` bytes into a freshly allocated `[u64 len, bytes..., 0]` object.
            self.buf.bind(str_from_slice_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.mov_sp_to_reg(29);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.mov_reg(19, 0); // src
            self.buf.mov_reg(20, 1); // len
            self.buf.add_imm64(0, 1, 16);
            self.buf.bl(self.alloc_helper);
            self.buf.str_uoff64(20, 0, 0);
            self.buf.add_imm64(10, 0, 8); // dst cursor
            self.buf.mov_reg(11, 19); // src cursor
            self.buf.mov_reg(12, 20); // remaining
            let sfs_w8 = self.buf.new_label();
            let sfs_b1 = self.buf.new_label();
            let sfs_done = self.buf.new_label();
            self.buf.bind(sfs_w8);
            self.buf.cmp_imm(true, 12, 8);
            self.buf.b_cond(Cond::Lt, sfs_b1);
            self.buf.ldr_uoff64(13, 11, 0);
            self.buf.str_uoff64(13, 10, 0);
            self.buf.add_imm64(11, 11, 8);
            self.buf.add_imm64(10, 10, 8);
            self.buf.sub_imm64(12, 12, 8);
            self.buf.b(sfs_w8);
            self.buf.bind(sfs_b1);
            self.buf.movz(13, 0, 0);
            let sfs_blp = self.buf.new_label();
            self.buf.bind(sfs_blp);
            self.buf.cmp_reg(true, 13, 12);
            self.buf.b_cond(Cond::Ge, sfs_done);
            self.buf.ldrb_reg(14, 11, 13);
            self.buf.strb_reg(14, 10, 13);
            self.buf.add_imm64(13, 13, 1);
            self.buf.b(sfs_blp);
            self.buf.bind(sfs_done);
            self.buf.movz(14, 0, 0);
            self.buf.strb_reg(14, 10, 12);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }

        if needs.grapheme_tables() {
            debug_assert!(GCB_COUNT <= u16::MAX as usize);
            debug_assert!(EXT_PICT_COUNT <= u16::MAX as usize);
            debug_assert!(INCB_COUNT <= u16::MAX as usize);

            let gcb_table = self.buf.add_rodata(gcb_table_bytes());
            let ext_pict_table = self.buf.add_rodata(ext_pict_table_bytes());
            let incb_table = self.buf.add_rodata(incb_table_bytes());

            // _em_ucd_class(x0 = table_ptr, x1 = count, x2 = cp) -> x0 = cls
            self.buf.bind(ucd_class_helper);
            let ucd_zero = self.buf.new_label();
            let ucd_loop = self.buf.new_label();
            let ucd_done = self.buf.new_label();
            self.buf.cbz(true, 1, ucd_zero);
            self.buf.ldr_uoff64(9, 0, 0);
            self.buf.uxtw(10, 9);
            self.buf.cmp_reg(false, 2, 10);
            self.buf.b_cond(Cond::Cc, ucd_zero);
            self.buf.movz(9, 0, 0);
            self.buf.mov_reg(10, 1);
            self.buf.bind(ucd_loop);
            self.buf.sub_reg(true, 11, 10, 9);
            self.buf.cmp_imm(true, 11, 1);
            self.buf.b_cond(Cond::Ls, ucd_done);
            self.buf.lsr_imm64(11, 11, 1);
            self.buf.add_reg(true, 11, 9, 11);
            self.buf.ldr_reg_lsl3(12, 0, 11);
            self.buf.uxtw(12, 12);
            self.buf.cmp_reg(false, 12, 2);
            self.buf.csel(true, 9, 11, 9, Cond::Ls);
            self.buf.csel(true, 10, 10, 11, Cond::Ls);
            self.buf.b(ucd_loop);
            self.buf.bind(ucd_done);
            self.buf.ldr_reg_lsl3(12, 0, 9);
            self.buf.lsl_imm64(11, 12, 8);
            self.buf.lsr_imm64(11, 11, 40);
            self.buf.cmp_reg(false, 2, 11);
            self.buf.b_cond(Cond::Hi, ucd_zero);
            self.buf.lsr_imm64(0, 12, 56);
            self.buf.ret();
            self.buf.bind(ucd_zero);
            self.buf.movz(0, 0, 0);
            self.buf.ret();

            // _em_gcb(x0 = cp) -> x0 = gcb_cls
            self.buf.bind(gcb_helper);
            let gcb_not_ascii = self.buf.new_label();
            let gcb_ret_ctl = self.buf.new_label();
            let gcb_lookup = self.buf.new_label();
            self.buf.cmp_imm(false, 0, 0x80);
            self.buf.b_cond(Cond::Cs, gcb_not_ascii);
            let gcb_not_cr = self.buf.new_label();
            self.buf.cmp_imm(false, 0, 0x0D);
            self.buf.b_cond(Cond::Ne, gcb_not_cr);
            self.buf.movz(0, u16::from(GCB_CR), 0);
            self.buf.ret();
            self.buf.bind(gcb_not_cr);
            let gcb_not_lf = self.buf.new_label();
            self.buf.cmp_imm(false, 0, 0x0A);
            self.buf.b_cond(Cond::Ne, gcb_not_lf);
            self.buf.movz(0, u16::from(GCB_LF), 0);
            self.buf.ret();
            self.buf.bind(gcb_not_lf);
            self.buf.cmp_imm(false, 0, 0x20);
            self.buf.b_cond(Cond::Cc, gcb_ret_ctl);
            self.buf.cmp_imm(false, 0, 0x7F);
            self.buf.b_cond(Cond::Eq, gcb_ret_ctl);
            self.buf.movz(0, 0, 0);
            self.buf.ret();
            self.buf.bind(gcb_ret_ctl);
            self.buf.movz(0, u16::from(GCB_CONTROL), 0);
            self.buf.ret();
            self.buf.bind(gcb_not_ascii);
            self.buf.movz(9, 0xAC00, 0);
            self.buf.cmp_reg(false, 0, 9);
            self.buf.b_cond(Cond::Cc, gcb_lookup);
            self.buf.movz(10, 0xD7A3, 0);
            self.buf.cmp_reg(false, 0, 10);
            self.buf.b_cond(Cond::Hi, gcb_lookup);
            self.buf.sub_reg(false, 9, 0, 9);
            self.buf.movz(10, 28, 0);
            self.buf.udiv_reg(false, 11, 9, 10);
            self.buf.msub_reg(false, 11, 11, 10, 9);
            self.buf.movz(0, u16::from(GCB_LV), 0);
            self.buf.movz(10, u16::from(GCB_LVT), 0);
            self.buf.cmp_imm(false, 11, 0);
            self.buf.csel(false, 0, 0, 10, Cond::Eq);
            self.buf.ret();
            self.buf.bind(gcb_lookup);
            self.buf.mov_reg(2, 0);
            self.buf.adr(0, gcb_table);
            self.buf.movz(1, GCB_COUNT as u16, 0);
            self.buf.b(ucd_class_helper);

            // _em_grapheme_end(x0 = bytes_ptr, x1 = byte_len, x2 = start_off) -> x0 = end_off
            self.buf.bind(grapheme_end_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.mov_sp_to_reg(29);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.stp_pre(23, 24, 31, -16);
            self.buf.stp_pre(25, 26, 31, -16);
            self.buf.sub_imm64(31, 31, 32);

            self.buf.mov_reg(19, 0);
            self.buf.mov_reg(20, 1);
            self.buf.mov_reg(21, 2);
            self.buf.mov_reg(0, 19);
            self.buf.mov_reg(1, 21);
            self.buf.bl(utf8_next_helper);
            self.buf.mov_reg(26, 0);
            self.buf.add_reg(true, 21, 21, 1);

            let ge_init = self.buf.new_label();
            let ge_ret_i = self.buf.new_label();
            let ge_ret_n = self.buf.new_label();
            let ge_epilogue = self.buf.new_label();
            self.buf.cmp_imm(false, 26, 0x80);
            self.buf.b_cond(Cond::Cs, ge_init);
            self.buf.cmp_imm(false, 26, 0x0D);
            self.buf.b_cond(Cond::Eq, ge_init);
            self.buf.cmp_reg(true, 21, 20);
            self.buf.b_cond(Cond::Cs, ge_ret_i);
            self.buf.ldrb_reg(9, 19, 21);
            self.buf.cmp_imm(false, 9, 0x80);
            self.buf.b_cond(Cond::Cc, ge_ret_i);

            self.buf.bind(ge_init);
            self.buf.mov_reg(0, 26);
            self.buf.bl(gcb_helper);
            self.buf.mov_reg(22, 0);
            self.buf.adr(0, ext_pict_table);
            self.buf.movz(1, EXT_PICT_COUNT as u16, 0);
            self.buf.mov_reg(2, 26);
            self.buf.bl(ucd_class_helper);
            self.buf.cmp_imm(false, 0, 0);
            self.buf.cset(23, Cond::Ne);
            self.buf
                .cmp_imm(false, 22, u32::from(GCB_REGIONAL_INDICATOR));
            self.buf.cset(24, Cond::Eq);
            self.buf.adr(0, incb_table);
            self.buf.movz(1, INCB_COUNT as u16, 0);
            self.buf.mov_reg(2, 26);
            self.buf.bl(ucd_class_helper);
            self.buf.cmp_imm(false, 0, u32::from(INCB_CONSONANT));
            self.buf.cset(25, Cond::Eq);

            let ge_loop = self.buf.new_label();
            let ge_keep = self.buf.new_label();
            let ge_check_non_ctl = self.buf.new_label();
            let ge_check_gb7 = self.buf.new_label();
            let ge_check_gb8 = self.buf.new_label();
            let ge_check_gb9 = self.buf.new_label();

            self.buf.bind(ge_loop);
            self.buf.cmp_reg(true, 21, 20);
            self.buf.b_cond(Cond::Cs, ge_ret_n);
            self.buf.mov_reg(0, 19);
            self.buf.mov_reg(1, 21);
            self.buf.bl(utf8_next_helper);
            self.buf.mov_reg(26, 0);
            self.buf.str_uoff64(1, 31, 0);
            self.buf.mov_reg(0, 26);
            self.buf.bl(gcb_helper);
            self.buf.str_uoff64(0, 31, 8);
            self.buf.adr(0, incb_table);
            self.buf.movz(1, INCB_COUNT as u16, 0);
            self.buf.mov_reg(2, 26);
            self.buf.bl(ucd_class_helper);
            self.buf.str_uoff64(0, 31, 16);
            self.buf.adr(0, ext_pict_table);
            self.buf.movz(1, EXT_PICT_COUNT as u16, 0);
            self.buf.mov_reg(2, 26);
            self.buf.bl(ucd_class_helper);
            self.buf.ldr_uoff64(9, 31, 8);
            self.buf.ldr_uoff64(10, 31, 16);

            self.buf.cmp_imm(false, 22, u32::from(GCB_CR));
            self.buf.b_cond(Cond::Ne, ge_check_non_ctl);
            self.buf.cmp_imm(false, 9, u32::from(GCB_LF));
            self.buf.b_cond(Cond::Eq, ge_keep);
            self.buf.b(ge_ret_i);

            self.buf.bind(ge_check_non_ctl);
            self.buf.cmp_imm(false, 22, u32::from(GCB_CONTROL));
            self.buf.b_cond(Cond::Eq, ge_ret_i);
            self.buf.cmp_imm(false, 22, u32::from(GCB_LF));
            self.buf.b_cond(Cond::Eq, ge_ret_i);
            self.buf.cmp_imm(false, 9, u32::from(GCB_CONTROL));
            self.buf.b_cond(Cond::Eq, ge_ret_i);
            self.buf.cmp_imm(false, 9, u32::from(GCB_CR));
            self.buf.b_cond(Cond::Eq, ge_ret_i);
            self.buf.cmp_imm(false, 9, u32::from(GCB_LF));
            self.buf.b_cond(Cond::Eq, ge_ret_i);

            self.buf.cmp_imm(false, 22, u32::from(GCB_L));
            self.buf.b_cond(Cond::Ne, ge_check_gb7);
            self.buf.cmp_imm(false, 9, u32::from(GCB_L));
            self.buf.b_cond(Cond::Eq, ge_keep);
            self.buf.cmp_imm(false, 9, u32::from(GCB_V));
            self.buf.b_cond(Cond::Eq, ge_keep);
            self.buf.cmp_imm(false, 9, u32::from(GCB_LV));
            self.buf.b_cond(Cond::Eq, ge_keep);
            self.buf.cmp_imm(false, 9, u32::from(GCB_LVT));
            self.buf.b_cond(Cond::Eq, ge_keep);

            self.buf.bind(ge_check_gb7);
            let ge_gb7_match = self.buf.new_label();
            self.buf.cmp_imm(false, 22, u32::from(GCB_LV));
            self.buf.b_cond(Cond::Eq, ge_gb7_match);
            self.buf.cmp_imm(false, 22, u32::from(GCB_V));
            self.buf.b_cond(Cond::Ne, ge_check_gb8);
            self.buf.bind(ge_gb7_match);
            self.buf.cmp_imm(false, 9, u32::from(GCB_V));
            self.buf.b_cond(Cond::Eq, ge_keep);
            self.buf.cmp_imm(false, 9, u32::from(GCB_T));
            self.buf.b_cond(Cond::Eq, ge_keep);

            self.buf.bind(ge_check_gb8);
            let ge_gb8_match = self.buf.new_label();
            self.buf.cmp_imm(false, 22, u32::from(GCB_LVT));
            self.buf.b_cond(Cond::Eq, ge_gb8_match);
            self.buf.cmp_imm(false, 22, u32::from(GCB_T));
            self.buf.b_cond(Cond::Ne, ge_check_gb9);
            self.buf.bind(ge_gb8_match);
            self.buf.cmp_imm(false, 9, u32::from(GCB_T));
            self.buf.b_cond(Cond::Eq, ge_keep);

            self.buf.bind(ge_check_gb9);
            self.buf.cmp_imm(false, 9, u32::from(GCB_EXTEND));
            self.buf.b_cond(Cond::Eq, ge_keep);
            self.buf.cmp_imm(false, 9, u32::from(GCB_ZWJ));
            self.buf.b_cond(Cond::Eq, ge_keep);
            self.buf.cmp_imm(false, 9, u32::from(GCB_SPACING_MARK));
            self.buf.b_cond(Cond::Eq, ge_keep);
            self.buf.cmp_imm(false, 22, u32::from(GCB_PREPEND));
            self.buf.b_cond(Cond::Eq, ge_keep);

            let ge_check_gb11 = self.buf.new_label();
            self.buf.cmp_imm(false, 10, u32::from(INCB_CONSONANT));
            self.buf.b_cond(Cond::Ne, ge_check_gb11);
            self.buf.cmp_imm(false, 25, 2);
            self.buf.b_cond(Cond::Eq, ge_keep);

            self.buf.bind(ge_check_gb11);
            let ge_check_gb12 = self.buf.new_label();
            self.buf.cmp_imm(false, 23, 2);
            self.buf.b_cond(Cond::Ne, ge_check_gb12);
            self.buf.cbnz(false, 0, ge_keep);

            self.buf.bind(ge_check_gb12);
            self.buf
                .cmp_imm(false, 22, u32::from(GCB_REGIONAL_INDICATOR));
            self.buf.b_cond(Cond::Ne, ge_ret_i);
            self.buf
                .cmp_imm(false, 9, u32::from(GCB_REGIONAL_INDICATOR));
            self.buf.b_cond(Cond::Ne, ge_ret_i);
            self.buf.movz(11, 1, 0);
            self.buf.and_reg(false, 11, 24, 11);
            self.buf.cbnz(false, 11, ge_keep);
            self.buf.b(ge_ret_i);

            self.buf.bind(ge_keep);
            let ge_ep_1 = self.buf.new_label();
            let ge_ep_zero = self.buf.new_label();
            let ge_ep_done = self.buf.new_label();
            self.buf.cbnz(false, 0, ge_ep_1);
            self.buf.cmp_imm(false, 23, 1);
            self.buf.b_cond(Cond::Ne, ge_ep_zero);
            self.buf.cmp_imm(false, 9, u32::from(GCB_EXTEND));
            self.buf.b_cond(Cond::Eq, ge_ep_1);
            self.buf.cmp_imm(false, 9, u32::from(GCB_ZWJ));
            self.buf.b_cond(Cond::Ne, ge_ep_zero);
            self.buf.movz(23, 2, 0);
            self.buf.b(ge_ep_done);
            self.buf.bind(ge_ep_1);
            self.buf.movz(23, 1, 0);
            self.buf.b(ge_ep_done);
            self.buf.bind(ge_ep_zero);
            self.buf.movz(23, 0, 0);
            self.buf.bind(ge_ep_done);

            let ge_ri_zero = self.buf.new_label();
            let ge_ri_done = self.buf.new_label();
            self.buf
                .cmp_imm(false, 9, u32::from(GCB_REGIONAL_INDICATOR));
            self.buf.b_cond(Cond::Ne, ge_ri_zero);
            self.buf.add_imm(false, 24, 24, 1);
            self.buf.and_u8_mask(24, 24);
            self.buf.b(ge_ri_done);
            self.buf.bind(ge_ri_zero);
            self.buf.movz(24, 0, 0);
            self.buf.bind(ge_ri_done);

            let ge_ch_check_link = self.buf.new_label();
            let ge_ch_check_ext = self.buf.new_label();
            let ge_ch_zero = self.buf.new_label();
            let ge_ch_done = self.buf.new_label();
            self.buf.cmp_imm(false, 10, u32::from(INCB_CONSONANT));
            self.buf.b_cond(Cond::Ne, ge_ch_check_link);
            self.buf.movz(25, 1, 0);
            self.buf.b(ge_ch_done);
            self.buf.bind(ge_ch_check_link);
            self.buf.cmp_imm(false, 25, 1);
            self.buf.b_cond(Cond::Cc, ge_ch_zero);
            self.buf.cmp_imm(false, 10, u32::from(INCB_LINKER));
            self.buf.b_cond(Cond::Ne, ge_ch_check_ext);
            self.buf.movz(25, 2, 0);
            self.buf.b(ge_ch_done);
            self.buf.bind(ge_ch_check_ext);
            self.buf.cmp_imm(false, 10, u32::from(INCB_EXTEND));
            self.buf.b_cond(Cond::Eq, ge_ch_done);
            self.buf.bind(ge_ch_zero);
            self.buf.movz(25, 0, 0);
            self.buf.bind(ge_ch_done);

            self.buf.mov_reg(22, 9);
            self.buf.ldr_uoff64(11, 31, 0);
            self.buf.add_reg(true, 21, 21, 11);
            self.buf.b(ge_loop);

            self.buf.bind(ge_ret_n);
            self.buf.mov_reg(0, 20);
            self.buf.b(ge_epilogue);
            self.buf.bind(ge_ret_i);
            self.buf.mov_reg(0, 21);
            self.buf.bind(ge_epilogue);
            self.buf.add_imm64(31, 31, 32);
            self.buf.ldp_post(25, 26, 31, 16);
            self.buf.ldp_post(23, 24, 31, 16);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }

        if needs.string_length {
            // _em_string_length(x0 = borrowed_str_ptr) -> x0 = grapheme_count
            self.buf.bind(self.string_length_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.mov_sp_to_reg(29);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.add_imm64(19, 0, 8);
            self.buf.ldr_uoff64(20, 0, 0);
            self.buf.movz(21, 0, 0);
            self.buf.movz(22, 0, 0);
            let sl_loop = self.buf.new_label();
            let sl_done = self.buf.new_label();
            self.buf.bind(sl_loop);
            self.buf.cmp_reg(true, 21, 20);
            self.buf.b_cond(Cond::Cs, sl_done);
            self.buf.mov_reg(0, 19);
            self.buf.mov_reg(1, 20);
            self.buf.mov_reg(2, 21);
            self.buf.bl(grapheme_end_helper);
            self.buf.mov_reg(21, 0);
            self.buf.add_imm64(22, 22, 1);
            self.buf.b(sl_loop);
            self.buf.bind(sl_done);
            self.buf.mov_reg(0, 22);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }

        if needs.string_chars {
            // _em_string_chars(x0 = borrowed_str_ptr) -> x0 = List[String]
            self.buf.bind(self.string_chars_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.mov_sp_to_reg(29);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.stp_pre(23, 24, 31, -16);
            self.buf.add_imm64(19, 0, 8); // bytes_ptr
            self.buf.ldr_uoff64(20, 0, 0); // byte_len
            self.buf.movz(21, 0, 0); // i = 0
            self.buf.movz(22, 0, 0); // head = NULL
            self.buf.movz(23, 0, 0); // tail = NULL
            let sc_loop = self.buf.new_label();
            let sc_done = self.buf.new_label();
            let sc_first = self.buf.new_label();
            let sc_linked = self.buf.new_label();
            self.buf.bind(sc_loop);
            self.buf.cmp_reg(true, 21, 20);
            self.buf.b_cond(Cond::Cs, sc_done);
            self.buf.mov_reg(0, 19);
            self.buf.mov_reg(1, 20);
            self.buf.mov_reg(2, 21);
            self.buf.bl(grapheme_end_helper);
            self.buf.mov_reg(24, 0); // end
            self.buf.add_reg(true, 0, 19, 21);
            self.buf.sub_reg(true, 1, 24, 21);
            self.buf.mov_reg(21, 24); // advance i = end
            self.buf.bl(str_from_slice_helper);
            self.buf.mov_reg(24, 0); // seg
            self.buf.movz(0, 16, 0);
            self.buf.movz(1, 3, 0); // cons(String, List)
            self.buf.bl(self.alloc_rc_helper);
            self.buf.str_uoff64(24, 0, 0);
            self.buf.movz(9, 0, 0);
            self.buf.str_uoff64(9, 0, 8);
            self.buf.cbz(true, 23, sc_first);
            self.buf.str_uoff64(0, 23, 8);
            self.buf.mov_reg(23, 0);
            self.buf.b(sc_linked);
            self.buf.bind(sc_first);
            self.buf.mov_reg(22, 0);
            self.buf.mov_reg(23, 0);
            self.buf.bind(sc_linked);
            self.buf.b(sc_loop);
            self.buf.bind(sc_done);
            self.buf.mov_reg(0, 22);
            self.buf.ldp_post(23, 24, 31, 16);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }

        if needs.str_find() {
            // _em_str_find(x0 = s, x1 = sub, x2 = from) -> x0 = i64 offset or -1 (leaf)
            // Clobbers `x0, x1, x2, x9..=x15`.
            self.buf.bind(str_find_helper);
            self.buf.ldr_uoff64(9, 0, 0); // n
            self.buf.ldr_uoff64(10, 1, 0); // m
            let sf_not_empty = self.buf.new_label();
            let sf_not_found = self.buf.new_label();
            self.buf.cbnz(true, 10, sf_not_empty);
            self.buf.mov_reg(0, 2);
            self.buf.ret();
            self.buf.bind(sf_not_empty);
            self.buf.cmp_reg(true, 10, 9);
            self.buf.b_cond(Cond::Hi, sf_not_found);
            self.buf.sub_reg(true, 11, 9, 10); // limit = n - m
            self.buf.cmp_reg(true, 2, 11);
            self.buf.b_cond(Cond::Hi, sf_not_found);
            self.buf.add_imm64(12, 0, 8); // hay
            self.buf.add_imm64(13, 1, 8); // needle
            self.buf.movz(15, 0, 0);
            self.buf.ldrb_reg(14, 13, 15); // needle[0]
            let sf_outer = self.buf.new_label();
            let sf_inner = self.buf.new_label();
            let sf_next = self.buf.new_label();
            let sf_found = self.buf.new_label();
            self.buf.bind(sf_outer);
            self.buf.cmp_reg(true, 2, 11);
            self.buf.b_cond(Cond::Hi, sf_not_found);
            self.buf.ldrb_reg(15, 12, 2);
            self.buf.cmp_reg(false, 15, 14);
            self.buf.b_cond(Cond::Ne, sf_next);
            self.buf.movz(9, 1, 0); // j = 1
            self.buf.bind(sf_inner);
            self.buf.cmp_reg(true, 9, 10);
            self.buf.b_cond(Cond::Cs, sf_found);
            self.buf.add_reg(true, 15, 2, 9);
            self.buf.ldrb_reg(15, 12, 15);
            self.buf.ldrb_reg(0, 13, 9);
            self.buf.cmp_reg(false, 15, 0);
            self.buf.b_cond(Cond::Ne, sf_next);
            self.buf.add_imm64(9, 9, 1);
            self.buf.b(sf_inner);
            self.buf.bind(sf_next);
            self.buf.add_imm64(2, 2, 1);
            self.buf.b(sf_outer);
            self.buf.bind(sf_found);
            self.buf.mov_reg(0, 2);
            self.buf.ret();
            self.buf.bind(sf_not_found);
            self.buf.movn(0, 0, 0);
            self.buf.ret();
        }

        if needs.contains {
            // _em_string_contains(x0 = s, x1 = sub) -> x0 = 0|1
            self.buf.bind(self.string_contains_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.movz(2, 0, 0);
            self.buf.bl(str_find_helper);
            self.buf.cmp_imm(true, 0, 0);
            self.buf.cset(0, Cond::Ge);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }

        if needs.starts_with {
            // _em_string_starts_with(x0 = s, x1 = prefix) -> x0 = 0|1 (leaf)
            self.buf.bind(self.string_starts_with_helper);
            self.buf.ldr_uoff64(9, 0, 0); // n
            self.buf.ldr_uoff64(10, 1, 0); // m
            let sw_no = self.buf.new_label();
            let sw_yes = self.buf.new_label();
            let sw_loop = self.buf.new_label();
            self.buf.cmp_reg(true, 10, 9);
            self.buf.b_cond(Cond::Hi, sw_no);
            self.buf.add_imm64(11, 0, 8);
            self.buf.add_imm64(12, 1, 8);
            self.buf.movz(13, 0, 0);
            self.buf.bind(sw_loop);
            self.buf.cmp_reg(true, 13, 10);
            self.buf.b_cond(Cond::Cs, sw_yes);
            self.buf.ldrb_reg(14, 11, 13);
            self.buf.ldrb_reg(15, 12, 13);
            self.buf.cmp_reg(false, 14, 15);
            self.buf.b_cond(Cond::Ne, sw_no);
            self.buf.add_imm64(13, 13, 1);
            self.buf.b(sw_loop);
            self.buf.bind(sw_yes);
            self.buf.movz(0, 1, 0);
            self.buf.ret();
            self.buf.bind(sw_no);
            self.buf.movz(0, 0, 0);
            self.buf.ret();
        }

        if needs.ends_with {
            // _em_string_ends_with(x0 = s, x1 = suffix) -> x0 = 0|1 (leaf)
            self.buf.bind(self.string_ends_with_helper);
            self.buf.ldr_uoff64(9, 0, 0); // n
            self.buf.ldr_uoff64(10, 1, 0); // m
            let ew_no = self.buf.new_label();
            let ew_yes = self.buf.new_label();
            let ew_loop = self.buf.new_label();
            self.buf.cmp_reg(true, 10, 9);
            self.buf.b_cond(Cond::Hi, ew_no);
            self.buf.sub_reg(true, 11, 9, 10);
            self.buf.add_reg(true, 11, 0, 11);
            self.buf.add_imm64(11, 11, 8);
            self.buf.add_imm64(12, 1, 8);
            self.buf.movz(13, 0, 0);
            self.buf.bind(ew_loop);
            self.buf.cmp_reg(true, 13, 10);
            self.buf.b_cond(Cond::Cs, ew_yes);
            self.buf.ldrb_reg(14, 11, 13);
            self.buf.ldrb_reg(15, 12, 13);
            self.buf.cmp_reg(false, 14, 15);
            self.buf.b_cond(Cond::Ne, ew_no);
            self.buf.add_imm64(13, 13, 1);
            self.buf.b(ew_loop);
            self.buf.bind(ew_yes);
            self.buf.movz(0, 1, 0);
            self.buf.ret();
            self.buf.bind(ew_no);
            self.buf.movz(0, 0, 0);
            self.buf.ret();
        }

        if needs.string_split {
            // _em_string_split(x0 = s, x1 = sep) -> x0 = List[String]
            self.buf.bind(self.string_split_helper);
            self.buf.ldr_uoff64(9, 1, 0);
            let sp_nonempty = self.buf.new_label();
            self.buf.cbnz(true, 9, sp_nonempty);
            self.buf.b(self.string_chars_helper);

            self.buf.bind(sp_nonempty);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.mov_sp_to_reg(29);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.stp_pre(23, 24, 31, -16);
            self.buf.stp_pre(25, 26, 31, -16);
            self.buf.mov_reg(19, 0); // s
            self.buf.mov_reg(20, 1); // sep
            self.buf.ldr_uoff64(21, 19, 0); // n
            self.buf.ldr_uoff64(22, 20, 0); // m
            self.buf.movz(23, 0, 0); // start
            self.buf.movz(24, 0, 0); // head
            self.buf.movz(25, 0, 0); // tail

            let sp_loop = self.buf.new_label();
            let sp_last = self.buf.new_label();
            let sp_first = self.buf.new_label();
            let sp_linked = self.buf.new_label();
            let sp_last_first = self.buf.new_label();
            let sp_done = self.buf.new_label();
            self.buf.bind(sp_loop);
            self.buf.mov_reg(0, 19);
            self.buf.mov_reg(1, 20);
            self.buf.mov_reg(2, 23);
            self.buf.bl(str_find_helper);
            self.buf.cmp_imm(true, 0, 0);
            self.buf.b_cond(Cond::Lt, sp_last);
            self.buf.mov_reg(26, 0); // at
            self.buf.add_imm64(0, 19, 8);
            self.buf.add_reg(true, 0, 0, 23);
            self.buf.sub_reg(true, 1, 26, 23);
            self.buf.add_reg(true, 23, 26, 22); // start = at + m
            self.buf.bl(str_from_slice_helper);
            self.buf.mov_reg(26, 0);
            self.buf.movz(0, 16, 0);
            self.buf.movz(1, 3, 0); // cons(String, List)
            self.buf.bl(self.alloc_rc_helper);
            self.buf.str_uoff64(26, 0, 0);
            self.buf.movz(9, 0, 0);
            self.buf.str_uoff64(9, 0, 8);
            self.buf.cbz(true, 25, sp_first);
            self.buf.str_uoff64(0, 25, 8);
            self.buf.mov_reg(25, 0);
            self.buf.b(sp_linked);
            self.buf.bind(sp_first);
            self.buf.mov_reg(24, 0);
            self.buf.mov_reg(25, 0);
            self.buf.bind(sp_linked);
            self.buf.b(sp_loop);

            self.buf.bind(sp_last);
            self.buf.add_imm64(0, 19, 8);
            self.buf.add_reg(true, 0, 0, 23);
            self.buf.sub_reg(true, 1, 21, 23);
            self.buf.bl(str_from_slice_helper);
            self.buf.mov_reg(26, 0);
            self.buf.movz(0, 16, 0);
            self.buf.movz(1, 3, 0); // cons(String, List)
            self.buf.bl(self.alloc_rc_helper);
            self.buf.str_uoff64(26, 0, 0);
            self.buf.movz(9, 0, 0);
            self.buf.str_uoff64(9, 0, 8);
            self.buf.cbz(true, 25, sp_last_first);
            self.buf.str_uoff64(0, 25, 8);
            self.buf.b(sp_done);
            self.buf.bind(sp_last_first);
            self.buf.mov_reg(24, 0);
            self.buf.bind(sp_done);
            self.buf.mov_reg(0, 24);
            self.buf.ldp_post(25, 26, 31, 16);
            self.buf.ldp_post(23, 24, 31, 16);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }

        if needs.string_trim {
            // _em_is_white_space(x0 = cp) -> x0 = 0|1 (leaf; exact 25 Unicode White_Space scalars)
            self.buf.bind(is_ws_helper);
            let ws_yes = self.buf.new_label();
            let ws_no = self.buf.new_label();
            let ws_not_ascii = self.buf.new_label();
            let ws_not_2000 = self.buf.new_label();
            self.buf.cmp_imm(false, 0, 0x20);
            self.buf.b_cond(Cond::Eq, ws_yes);
            self.buf.cmp_imm(false, 0, 0x09);
            self.buf.b_cond(Cond::Cc, ws_no);
            self.buf.cmp_imm(false, 0, 0x0D);
            self.buf.b_cond(Cond::Ls, ws_yes);
            self.buf.cmp_imm(false, 0, 0x80);
            self.buf.b_cond(Cond::Cs, ws_not_ascii);
            self.buf.b(ws_no);
            self.buf.bind(ws_not_ascii);
            self.buf.cmp_imm(false, 0, 0x85);
            self.buf.b_cond(Cond::Eq, ws_yes);
            self.buf.cmp_imm(false, 0, 0xA0);
            self.buf.b_cond(Cond::Eq, ws_yes);
            self.buf.movz(9, 0x1680, 0);
            self.buf.cmp_reg(false, 0, 9);
            self.buf.b_cond(Cond::Eq, ws_yes);
            self.buf.movz(9, 0x2000, 0);
            self.buf.cmp_reg(false, 0, 9);
            self.buf.b_cond(Cond::Cc, ws_no);
            self.buf.movz(9, 0x200A, 0);
            self.buf.cmp_reg(false, 0, 9);
            self.buf.b_cond(Cond::Ls, ws_yes);
            self.buf.bind(ws_not_2000);
            let _ = ws_not_2000;
            for ws_cp in [0x2028u16, 0x2029, 0x202F, 0x205F, 0x3000] {
                self.buf.movz(9, ws_cp, 0);
                self.buf.cmp_reg(false, 0, 9);
                self.buf.b_cond(Cond::Eq, ws_yes);
            }
            self.buf.bind(ws_no);
            self.buf.movz(0, 0, 0);
            self.buf.ret();
            self.buf.bind(ws_yes);
            self.buf.movz(0, 1, 0);
            self.buf.ret();

            // _em_string_trim(x0 = borrowed_str_ptr) -> x0 = String
            self.buf.bind(self.string_trim_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.mov_sp_to_reg(29);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.stp_pre(23, 24, 31, -16);
            self.buf.mov_reg(19, 0); // s
            self.buf.add_imm64(20, 19, 8); // bytes
            self.buf.ldr_uoff64(21, 19, 0); // n
            self.buf.movz(22, 0, 0); // start
            self.buf.mov_reg(23, 21); // end

            let tr_fwd = self.buf.new_label();
            let tr_bwd = self.buf.new_label();
            let tr_bwd_seek = self.buf.new_label();
            let tr_bwd_dec = self.buf.new_label();
            let tr_slice = self.buf.new_label();
            let tr_done = self.buf.new_label();

            self.buf.bind(tr_fwd);
            self.buf.cmp_reg(true, 22, 23);
            self.buf.b_cond(Cond::Cs, tr_bwd);
            self.buf.mov_reg(0, 20);
            self.buf.mov_reg(1, 22);
            self.buf.bl(utf8_next_helper);
            self.buf.mov_reg(24, 1); // len
            self.buf.bl(is_ws_helper);
            self.buf.cbz(false, 0, tr_bwd);
            self.buf.add_reg(true, 22, 22, 24);
            self.buf.b(tr_fwd);

            self.buf.bind(tr_bwd);
            self.buf.cmp_reg(true, 23, 22);
            self.buf.b_cond(Cond::Ls, tr_slice);
            self.buf.sub_imm64(24, 23, 1);
            self.buf.bind(tr_bwd_seek);
            self.buf.cmp_reg(true, 24, 22);
            self.buf.b_cond(Cond::Ls, tr_bwd_dec);
            self.buf.ldrb_reg(9, 20, 24);
            self.buf.movz(10, 0xC0, 0);
            self.buf.and_reg(false, 9, 9, 10);
            self.buf.cmp_imm(false, 9, 0x80);
            self.buf.b_cond(Cond::Ne, tr_bwd_dec);
            self.buf.sub_imm64(24, 24, 1);
            self.buf.b(tr_bwd_seek);
            self.buf.bind(tr_bwd_dec);
            self.buf.mov_reg(0, 20);
            self.buf.mov_reg(1, 24);
            self.buf.bl(utf8_next_helper);
            self.buf.bl(is_ws_helper);
            self.buf.cbz(false, 0, tr_slice);
            self.buf.mov_reg(23, 24);
            self.buf.b(tr_bwd);

            self.buf.bind(tr_slice);
            let tr_alloc = self.buf.new_label();
            self.buf.cbnz(true, 22, tr_alloc);
            self.buf.cmp_reg(true, 23, 21);
            self.buf.b_cond(Cond::Ne, tr_alloc);
            self.buf.mov_reg(0, 19);
            self.emit_inline_dup(0);
            self.buf.b(tr_done);
            self.buf.bind(tr_alloc);
            self.buf.add_reg(true, 0, 20, 22);
            self.buf.sub_reg(true, 1, 23, 22);
            self.buf.bl(str_from_slice_helper);
            self.buf.bind(tr_done);
            self.buf.ldp_post(23, 24, 31, 16);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }

        if needs.ascii_case {
            // _em_ascii_case(x0 = s, x1 = lo, x2 = hi) -> x0 = String
            self.buf.bind(self.ascii_case_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.mov_sp_to_reg(29);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.mov_reg(19, 0);
            self.buf.ldr_uoff64(20, 19, 0);
            self.buf.mov_reg(21, 1);
            self.buf.mov_reg(22, 2);
            self.buf.add_imm64(0, 20, 16);
            self.buf.bl(self.alloc_helper);
            self.buf.str_uoff64(20, 0, 0);
            self.buf.add_imm64(9, 19, 8);
            self.buf.add_imm64(10, 0, 8);
            self.buf.movz(11, 0, 0);
            self.buf.movz(14, 0x20, 0);
            let ac_loop = self.buf.new_label();
            let ac_done = self.buf.new_label();
            let ac_store = self.buf.new_label();
            self.buf.bind(ac_loop);
            self.buf.cmp_reg(true, 11, 20);
            self.buf.b_cond(Cond::Cs, ac_done);
            self.buf.ldrb_reg(12, 9, 11);
            self.buf.cmp_reg(false, 12, 21);
            self.buf.b_cond(Cond::Cc, ac_store);
            self.buf.cmp_reg(false, 12, 22);
            self.buf.b_cond(Cond::Hi, ac_store);
            self.buf.eor_reg(false, 12, 12, 14);
            self.buf.bind(ac_store);
            self.buf.strb_reg(12, 10, 11);
            self.buf.add_imm64(11, 11, 1);
            self.buf.b(ac_loop);
            self.buf.bind(ac_done);
            self.buf.movz(12, 0, 0);
            self.buf.strb_reg(12, 10, 20);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }

        if needs.code_points {
            // _em_string_code_points(x0 = borrowed_str_ptr) -> x0 = List[Int]
            self.buf.bind(self.string_code_points_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.mov_sp_to_reg(29);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.stp_pre(23, 24, 31, -16);
            self.buf.add_imm64(19, 0, 8);
            self.buf.ldr_uoff64(20, 0, 0);
            self.buf.movz(21, 0, 0);
            self.buf.movz(22, 0, 0);
            self.buf.movz(23, 0, 0);
            let cp_loop = self.buf.new_label();
            let cp_first = self.buf.new_label();
            let cp_linked = self.buf.new_label();
            let cp_done = self.buf.new_label();
            self.buf.bind(cp_loop);
            self.buf.cmp_reg(true, 21, 20);
            self.buf.b_cond(Cond::Cs, cp_done);
            self.buf.mov_reg(0, 19);
            self.buf.mov_reg(1, 21);
            self.buf.bl(utf8_next_helper);
            self.buf.mov_reg(24, 0);
            self.buf.add_reg(true, 21, 21, 1);
            self.buf.movz(0, 16, 0);
            self.buf.movz(1, 2, 0); // cons(Int, List)
            self.buf.bl(self.alloc_rc_helper);
            self.buf.str_uoff64(24, 0, 0);
            self.buf.movz(9, 0, 0);
            self.buf.str_uoff64(9, 0, 8);
            self.buf.cbz(true, 23, cp_first);
            self.buf.str_uoff64(0, 23, 8);
            self.buf.mov_reg(23, 0);
            self.buf.b(cp_linked);
            self.buf.bind(cp_first);
            self.buf.mov_reg(22, 0);
            self.buf.mov_reg(23, 0);
            self.buf.bind(cp_linked);
            self.buf.b(cp_loop);
            self.buf.bind(cp_done);
            self.buf.mov_reg(0, 22);
            self.buf.ldp_post(23, 24, 31, 16);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }

        if needs.from_code_point {
            // _em_string_from_code_point(x0 = cp_i32) -> x0 = Option[String]
            self.buf.bind(self.string_from_code_point_helper);
            self.buf.uxtw(0, 0);
            let fcp_none = self.buf.new_label();
            let fcp_ok = self.buf.new_label();
            self.buf.load_imm64(9, 0x10_FFFF);
            self.buf.cmp_reg(false, 0, 9);
            self.buf.b_cond(Cond::Hi, fcp_none);
            self.buf.movz(9, 0xD800, 0);
            self.buf.cmp_reg(false, 0, 9);
            self.buf.b_cond(Cond::Cc, fcp_ok);
            self.buf.movz(9, 0xDFFF, 0);
            self.buf.cmp_reg(false, 0, 9);
            self.buf.b_cond(Cond::Ls, fcp_none);

            self.buf.bind(fcp_ok);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.mov_sp_to_reg(29);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.mov_reg(19, 0);
            self.buf.movz(0, 16, 0);
            self.buf.bl(self.alloc_helper);
            self.buf.mov_reg(20, 0); // str_obj

            let fcp_2 = self.buf.new_label();
            let fcp_3 = self.buf.new_label();
            let fcp_4 = self.buf.new_label();
            let fcp_wrap = self.buf.new_label();

            self.buf.cmp_imm(false, 19, 0x80);
            self.buf.b_cond(Cond::Cs, fcp_2);
            self.buf.movz(9, 1, 0);
            self.buf.str_uoff64(9, 20, 0);
            self.buf.strb_uoff(19, 20, 8);
            self.buf.movz(9, 0, 0);
            self.buf.strb_uoff(9, 20, 9);
            self.buf.b(fcp_wrap);

            self.buf.bind(fcp_2);
            self.buf.cmp_imm(false, 19, 0x800);
            self.buf.b_cond(Cond::Cs, fcp_3);
            self.buf.movz(9, 2, 0);
            self.buf.str_uoff64(9, 20, 0);
            self.buf.lsr_imm64(9, 19, 6);
            self.buf.movz(10, 0xC0, 0);
            self.buf.orr_reg(false, 9, 9, 10);
            self.buf.strb_uoff(9, 20, 8);
            self.buf.movz(10, 0x3F, 0);
            self.buf.and_reg(false, 9, 19, 10);
            self.buf.movz(10, 0x80, 0);
            self.buf.orr_reg(false, 9, 9, 10);
            self.buf.strb_uoff(9, 20, 9);
            self.buf.movz(9, 0, 0);
            self.buf.strb_uoff(9, 20, 10);
            self.buf.b(fcp_wrap);

            self.buf.bind(fcp_3);
            self.buf.movz(9, 0xFFFF, 0);
            self.buf.cmp_reg(false, 19, 9);
            self.buf.b_cond(Cond::Hi, fcp_4);
            self.buf.movz(9, 3, 0);
            self.buf.str_uoff64(9, 20, 0);
            self.buf.movz(11, 0x3F, 0);
            self.buf.movz(12, 0x80, 0);
            self.buf.lsr_imm64(9, 19, 12);
            self.buf.movz(10, 0xE0, 0);
            self.buf.orr_reg(false, 9, 9, 10);
            self.buf.strb_uoff(9, 20, 8);
            self.buf.lsr_imm64(9, 19, 6);
            self.buf.and_reg(false, 9, 9, 11);
            self.buf.orr_reg(false, 9, 9, 12);
            self.buf.strb_uoff(9, 20, 9);
            self.buf.and_reg(false, 9, 19, 11);
            self.buf.orr_reg(false, 9, 9, 12);
            self.buf.strb_uoff(9, 20, 10);
            self.buf.movz(9, 0, 0);
            self.buf.strb_uoff(9, 20, 11);
            self.buf.b(fcp_wrap);

            self.buf.bind(fcp_4);
            self.buf.movz(9, 4, 0);
            self.buf.str_uoff64(9, 20, 0);
            self.buf.movz(11, 0x3F, 0);
            self.buf.movz(12, 0x80, 0);
            self.buf.lsr_imm64(9, 19, 18);
            self.buf.movz(10, 0xF0, 0);
            self.buf.orr_reg(false, 9, 9, 10);
            self.buf.strb_uoff(9, 20, 8);
            self.buf.lsr_imm64(9, 19, 12);
            self.buf.and_reg(false, 9, 9, 11);
            self.buf.orr_reg(false, 9, 9, 12);
            self.buf.strb_uoff(9, 20, 9);
            self.buf.lsr_imm64(9, 19, 6);
            self.buf.and_reg(false, 9, 9, 11);
            self.buf.orr_reg(false, 9, 9, 12);
            self.buf.strb_uoff(9, 20, 10);
            self.buf.and_reg(false, 9, 19, 11);
            self.buf.orr_reg(false, 9, 9, 12);
            self.buf.strb_uoff(9, 20, 11);
            self.buf.movz(9, 0, 0);
            self.buf.strb_uoff(9, 20, 12);

            self.buf.bind(fcp_wrap);
            self.buf.movz(0, 16, 0);
            self.buf.movz(1, 2, 0); // Option::Some(String)
            self.buf.bl(self.alloc_rc_helper);
            self.buf.movz(9, 0, 0); // Option::Some tag = 0
            self.buf.str_uoff64(9, 0, 0);
            self.buf.str_uoff64(20, 0, 8);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();

            self.buf.bind(fcp_none);
            self.buf.adr(0, option_none);
            self.buf.ret();
        }

        if needs.str_cmp {
            // _em_str_eq(x0 = a, x1 = b) -> x0 = 0|1 (leaf)
            self.buf.bind(self.str_eq_helper);
            let eq_yes = self.buf.new_label();
            let eq_no = self.buf.new_label();
            let eq_loop = self.buf.new_label();
            self.buf.cmp_reg(true, 0, 1);
            self.buf.b_cond(Cond::Eq, eq_yes);
            self.buf.ldr_uoff64(9, 0, 0);
            self.buf.ldr_uoff64(10, 1, 0);
            self.buf.cmp_reg(true, 9, 10);
            self.buf.b_cond(Cond::Ne, eq_no);
            self.buf.add_imm64(11, 0, 8);
            self.buf.add_imm64(12, 1, 8);
            self.buf.movz(13, 0, 0);
            self.buf.bind(eq_loop);
            self.buf.cmp_reg(true, 13, 9);
            self.buf.b_cond(Cond::Cs, eq_yes);
            self.buf.ldrb_reg(14, 11, 13);
            self.buf.ldrb_reg(15, 12, 13);
            self.buf.cmp_reg(false, 14, 15);
            self.buf.b_cond(Cond::Ne, eq_no);
            self.buf.add_imm64(13, 13, 1);
            self.buf.b(eq_loop);
            self.buf.bind(eq_yes);
            self.buf.movz(0, 1, 0);
            self.buf.ret();
            self.buf.bind(eq_no);
            self.buf.movz(0, 0, 0);
            self.buf.ret();

            // _em_str_cmp(x0 = a, x1 = b) -> x0 = i64 (-1|0|1) (leaf; unsigned UTF-8 byte order)
            self.buf.bind(self.str_cmp_helper);
            let cmp_loop = self.buf.new_label();
            let cmp_tail = self.buf.new_label();
            let cmp_lt = self.buf.new_label();
            let cmp_gt = self.buf.new_label();
            self.buf.ldr_uoff64(9, 0, 0); // na
            self.buf.ldr_uoff64(10, 1, 0); // nb
            self.buf.cmp_reg(true, 9, 10);
            self.buf.csel(true, 11, 9, 10, Cond::Cc); // min(na, nb)
            self.buf.add_imm64(12, 0, 8);
            self.buf.add_imm64(13, 1, 8);
            self.buf.movz(14, 0, 0);
            self.buf.bind(cmp_loop);
            self.buf.cmp_reg(true, 14, 11);
            self.buf.b_cond(Cond::Cs, cmp_tail);
            self.buf.ldrb_reg(15, 12, 14);
            self.buf.ldrb_reg(0, 13, 14);
            self.buf.cmp_reg(false, 15, 0);
            self.buf.b_cond(Cond::Cc, cmp_lt);
            self.buf.b_cond(Cond::Hi, cmp_gt);
            self.buf.add_imm64(14, 14, 1);
            self.buf.b(cmp_loop);
            self.buf.bind(cmp_tail);
            self.buf.cmp_reg(true, 9, 10);
            self.buf.b_cond(Cond::Cc, cmp_lt);
            self.buf.b_cond(Cond::Hi, cmp_gt);
            self.buf.movz(0, 0, 0);
            self.buf.ret();
            self.buf.bind(cmp_lt);
            self.buf.movn(0, 0, 0);
            self.buf.ret();
            self.buf.bind(cmp_gt);
            self.buf.movz(0, 1, 0);
            self.buf.ret();
        }

        if needs.show_string {
            // _em_show_string(x0 = borrowed_str_ptr) -> x0 = quoted/escaped String
            // Matches `em_show_string` (`emela_runtime.c`): escapes `"`, `\`, `#{`, `\n`, `\t`,
            // `\r`, and control bytes `< 0x20 || == 0x7F` as lowercase `\u{x}`.
            self.buf.bind(self.show_string_helper);
            self.buf.stp_pre(29, 30, 31, -16);
            self.buf.mov_sp_to_reg(29);
            self.buf.stp_pre(19, 20, 31, -16);
            self.buf.stp_pre(21, 22, 31, -16);
            self.buf.stp_pre(23, 24, 31, -16);
            self.buf.add_imm64(19, 0, 8); // src_bytes
            self.buf.ldr_uoff64(20, 0, 0); // n
            // Worst-case expansion is 6 bytes per input byte (`\u{7f}`) + 2 quotes + 8B hdr + NUL.
            self.buf.lsl_imm64(10, 20, 1);
            self.buf.add_reg_lsl(true, 10, 10, 20, 2);
            self.buf.add_imm64(0, 10, 19);
            self.buf.bl(self.alloc_helper);
            self.buf.mov_reg(21, 0); // out
            self.buf.add_imm64(22, 21, 8); // dst cursor
            self.buf.movz(9, u16::from(b'"'), 0);
            self.buf.strb_uoff(9, 22, 0);
            self.buf.add_imm64(22, 22, 1);
            self.buf.movz(23, 0, 0); // i = 0

            let ss_loop = self.buf.new_label();
            let ss_done = self.buf.new_label();
            let ss_next = self.buf.new_label();
            let ss_not_quote = self.buf.new_label();
            let ss_not_bs = self.buf.new_label();
            let ss_not_hash = self.buf.new_label();
            let ss_not_nl = self.buf.new_label();
            let ss_not_tab = self.buf.new_label();
            let ss_not_cr = self.buf.new_label();
            let ss_ctrl = self.buf.new_label();
            let ss_raw = self.buf.new_label();
            let ss_low_hex = self.buf.new_label();
            let ss_hi_alpha = self.buf.new_label();
            let ss_hi_emit = self.buf.new_label();
            let ss_lo_alpha = self.buf.new_label();
            let ss_lo_emit = self.buf.new_label();

            self.buf.bind(ss_loop);
            self.buf.cmp_reg(true, 23, 20);
            self.buf.b_cond(Cond::Cs, ss_done);
            self.buf.ldrb_reg(9, 19, 23); // c

            self.buf.cmp_imm(false, 9, u32::from(b'"'));
            self.buf.b_cond(Cond::Ne, ss_not_quote);
            self.buf.movz(10, u16::from(b'\\'), 0);
            self.buf.strb_uoff(10, 22, 0);
            self.buf.movz(10, u16::from(b'"'), 0);
            self.buf.strb_uoff(10, 22, 1);
            self.buf.add_imm64(22, 22, 2);
            self.buf.b(ss_next);

            self.buf.bind(ss_not_quote);
            self.buf.cmp_imm(false, 9, u32::from(b'\\'));
            self.buf.b_cond(Cond::Ne, ss_not_bs);
            self.buf.movz(10, u16::from(b'\\'), 0);
            self.buf.strb_uoff(10, 22, 0);
            self.buf.strb_uoff(10, 22, 1);
            self.buf.add_imm64(22, 22, 2);
            self.buf.b(ss_next);

            self.buf.bind(ss_not_bs);
            self.buf.cmp_imm(false, 9, u32::from(b'#'));
            self.buf.b_cond(Cond::Ne, ss_not_hash);
            self.buf.add_imm64(10, 23, 1);
            self.buf.cmp_reg(true, 10, 20);
            self.buf.b_cond(Cond::Cs, ss_raw);
            self.buf.ldrb_reg(11, 19, 10);
            self.buf.cmp_imm(false, 11, u32::from(b'{'));
            self.buf.b_cond(Cond::Ne, ss_raw);
            self.buf.movz(10, u16::from(b'\\'), 0);
            self.buf.strb_uoff(10, 22, 0);
            self.buf.movz(10, u16::from(b'#'), 0);
            self.buf.strb_uoff(10, 22, 1);
            self.buf.add_imm64(22, 22, 2);
            self.buf.b(ss_next);

            self.buf.bind(ss_not_hash);
            self.buf.cmp_imm(false, 9, u32::from(b'\n'));
            self.buf.b_cond(Cond::Ne, ss_not_nl);
            self.buf.movz(10, u16::from(b'\\'), 0);
            self.buf.strb_uoff(10, 22, 0);
            self.buf.movz(10, u16::from(b'n'), 0);
            self.buf.strb_uoff(10, 22, 1);
            self.buf.add_imm64(22, 22, 2);
            self.buf.b(ss_next);

            self.buf.bind(ss_not_nl);
            self.buf.cmp_imm(false, 9, u32::from(b'\t'));
            self.buf.b_cond(Cond::Ne, ss_not_tab);
            self.buf.movz(10, u16::from(b'\\'), 0);
            self.buf.strb_uoff(10, 22, 0);
            self.buf.movz(10, u16::from(b't'), 0);
            self.buf.strb_uoff(10, 22, 1);
            self.buf.add_imm64(22, 22, 2);
            self.buf.b(ss_next);

            self.buf.bind(ss_not_tab);
            self.buf.cmp_imm(false, 9, u32::from(b'\r'));
            self.buf.b_cond(Cond::Ne, ss_not_cr);
            self.buf.movz(10, u16::from(b'\\'), 0);
            self.buf.strb_uoff(10, 22, 0);
            self.buf.movz(10, u16::from(b'r'), 0);
            self.buf.strb_uoff(10, 22, 1);
            self.buf.add_imm64(22, 22, 2);
            self.buf.b(ss_next);

            self.buf.bind(ss_not_cr);
            self.buf.cmp_imm(false, 9, 0x20);
            self.buf.b_cond(Cond::Cc, ss_ctrl);
            self.buf.cmp_imm(false, 9, 0x7F);
            self.buf.b_cond(Cond::Ne, ss_raw);

            self.buf.bind(ss_ctrl);
            self.buf.movz(10, u16::from(b'\\'), 0);
            self.buf.strb_uoff(10, 22, 0);
            self.buf.movz(10, u16::from(b'u'), 0);
            self.buf.strb_uoff(10, 22, 1);
            self.buf.movz(10, u16::from(b'{'), 0);
            self.buf.strb_uoff(10, 22, 2);
            self.buf.add_imm64(22, 22, 3);
            self.buf.cmp_imm(false, 9, 0x10);
            self.buf.b_cond(Cond::Cc, ss_low_hex);
            self.buf.lsr_imm64(10, 9, 4);
            self.buf.cmp_imm(false, 10, 10);
            self.buf.b_cond(Cond::Cs, ss_hi_alpha);
            self.buf.add_imm(false, 10, 10, u32::from(b'0'));
            self.buf.b(ss_hi_emit);
            self.buf.bind(ss_hi_alpha);
            self.buf.add_imm(false, 10, 10, 0x57);
            self.buf.bind(ss_hi_emit);
            self.buf.strb_uoff(10, 22, 0);
            self.buf.add_imm64(22, 22, 1);
            self.buf.bind(ss_low_hex);
            self.buf.movz(11, 0x0F, 0);
            self.buf.and_reg(false, 10, 9, 11);
            self.buf.cmp_imm(false, 10, 10);
            self.buf.b_cond(Cond::Cs, ss_lo_alpha);
            self.buf.add_imm(false, 10, 10, u32::from(b'0'));
            self.buf.b(ss_lo_emit);
            self.buf.bind(ss_lo_alpha);
            self.buf.add_imm(false, 10, 10, 0x57);
            self.buf.bind(ss_lo_emit);
            self.buf.strb_uoff(10, 22, 0);
            self.buf.movz(10, u16::from(b'}'), 0);
            self.buf.strb_uoff(10, 22, 1);
            self.buf.add_imm64(22, 22, 2);
            self.buf.b(ss_next);

            self.buf.bind(ss_raw);
            self.buf.strb_uoff(9, 22, 0);
            self.buf.add_imm64(22, 22, 1);

            self.buf.bind(ss_next);
            self.buf.add_imm64(23, 23, 1);
            self.buf.b(ss_loop);

            self.buf.bind(ss_done);
            self.buf.movz(9, u16::from(b'"'), 0);
            self.buf.strb_uoff(9, 22, 0);
            self.buf.add_imm64(22, 22, 1);
            self.buf.movz(9, 0, 0);
            self.buf.strb_uoff(9, 22, 0);
            self.buf.sub_reg(true, 10, 22, 21);
            self.buf.sub_imm64(10, 10, 8);
            self.buf.str_uoff64(10, 21, 0);
            self.buf.mov_reg(0, 21);
            self.buf.ldp_post(23, 24, 31, 16);
            self.buf.ldp_post(21, 22, 31, 16);
            self.buf.ldp_post(19, 20, 31, 16);
            self.buf.ldp_post(29, 30, 31, 16);
            self.buf.ret();
        }
    }

    /// Fast inline RC allocation for compile-time fixed payload size and inline 56-bit `desc_flags`
    /// (zero call overhead on LIFO bin-pop and slab bump!). Clobbers `x9, x10, x12, x13` (and `x0`/`x1`
    /// on cold slow-path call).
    pub(super) fn emit_inline_alloc_rc(&mut self, bytes: u32, desc_flags: u64, out_reg: u32) {
        let Some((bin_idx, block_size)) = rc_size_class(bytes as usize) else {
            self.buf.load_imm64(0, bytes as u64);
            self.buf.load_imm64(1, desc_flags);
            self.buf.bl(self.alloc_rc_helper);
            if out_reg != 0 {
                self.buf.mov_reg(out_reg, 0);
            }
            return;
        };
        let bin_off = RT_STATE_BINS_OFF + (bin_idx as u32) * 8;
        let slow_lbl = self.buf.new_label();
        let bump_lbl = self.buf.new_label();
        let init_lbl = self.buf.new_label();
        let done_lbl = self.buf.new_label();

        self.buf.cbz(true, 28, slow_lbl);
        self.buf.ldr_uoff64(9, 28, bin_off); // head
        self.buf.cbz(true, 9, bump_lbl);
        self.buf.ldr_uoff64(10, 9, 0); // next
        self.buf.str_uoff64(10, 28, bin_off);
        self.buf.b(init_lbl);

        self.buf.bind(bump_lbl);
        self.buf.mov_reg(9, 27); // raw = arena_cur
        if block_size < 4096 {
            self.buf.add_imm64(10, 27, block_size);
        } else {
            self.buf.load_imm64(10, block_size as u64);
            self.buf.add_reg(true, 10, 27, 10);
        }
        self.buf.ldr_uoff64(12, 28, 0); // arena_end
        self.buf.cmp_reg(true, 10, 12);
        self.buf.b_cond(Cond::Hi, slow_lbl);
        self.buf.mov_reg(27, 10);

        self.buf.bind(init_lbl);
        self.buf.movz(10, 1, 0);
        self.buf.str_uoff64(10, 9, 0); // rc = 1, aux = 0
        self.buf
            .load_imm64(12, (bin_idx << DESC_BIN_SHIFT) | desc_flags);
        self.buf.str_uoff64(12, 9, 8);
        self.buf.ldr_uoff64(13, 28, RT_STATE_LIVE_OFF);
        self.buf.add_imm64(13, 13, 1);
        self.buf.str_uoff64(13, 28, RT_STATE_LIVE_OFF);
        self.buf.add_imm64(out_reg, 9, 16);
        self.buf.b(done_lbl);

        self.buf.bind(slow_lbl);
        self.buf.load_imm64(0, bytes as u64);
        self.buf.load_imm64(1, desc_flags);
        self.buf.bl(self.alloc_rc_helper);
        if out_reg != 0 {
            self.buf.mov_reg(out_reg, 0);
        }
        self.buf.bind(done_lbl);
    }

    fn emit_base_expr_into_x0(&mut self, f: &Function, ctx: Option<&FnCtx>, base: &BaseExpr) {
        match base {
            BaseExpr::Param(idx) => {
                if let Some(c) = ctx {
                    self.load_var(c, f.params[*idx], 0);
                } else if *idx != 0 {
                    self.buf.mov_reg(0, *idx as u32);
                }
            }
            BaseExpr::Const(c) => match c {
                Const::Int(i) => self.buf.load_imm64(0, (*i as i64) as u64),
                Const::Int64(i) => self.buf.load_imm64(0, *i as u64),
                Const::Bool(b) => self.buf.movz(0, u16::from(*b), 0),
                Const::Float(fv) => self.buf.load_imm64(0, fv.to_bits()),
                Const::String(s) => {
                    let lbl = self.intern_string(s);
                    self.buf.adr(0, lbl);
                }
                Const::Unit => self.buf.movz(0, 0, 0),
            },
            BaseExpr::ParamField {
                param_idx,
                field_idx,
            } => {
                let base_r = if let Some(c) = ctx {
                    self.gpr_operand(c, &Operand::Var(f.params[*param_idx]), 9)
                } else {
                    *param_idx as u32
                };
                self.buf
                    .ldr_uoff64(0, base_r, ((*field_idx + 1) * 8) as u32);
            }
        }
    }

    fn emit_tco_guard_branch_if_rec(
        &mut self,
        f: &Function,
        ctx: Option<&FnCtx>,
        guard: &TailRecGuard,
        rec_lbl: Label,
    ) {
        match guard {
            TailRecGuard::IfCmp {
                op,
                ty,
                args,
                base_on_true,
            } => {
                let is64 = matches!(ty, PrimTy::I64 | PrimTy::U64);
                let is_unsigned = matches!(ty, PrimTy::U8 | PrimTy::U32 | PrimTy::U64);
                let load_arg = |this: &mut Self, opnd: &Operand, scratch: u32| -> u32 {
                    if let Some(c) = ctx {
                        this.gpr_operand(c, opnd, scratch)
                    } else if let Operand::Var(v) = opnd
                        && let Some(idx) = f.params.iter().position(|&p| p == *v)
                    {
                        idx as u32
                    } else {
                        match opnd {
                            Operand::Const(Const::Int(i)) => {
                                this.buf.load_imm64(scratch, (*i as i64) as u64)
                            }
                            Operand::Const(Const::Int64(i)) => {
                                this.buf.load_imm64(scratch, *i as u64)
                            }
                            Operand::Const(Const::Bool(b)) => {
                                this.buf.movz(scratch, u16::from(*b), 0)
                            }
                            Operand::Var(_)
                            | Operand::Const(Const::Float(_) | Const::String(_) | Const::Unit) => {
                                unreachable!()
                            }
                        }
                        scratch
                    }
                };
                let r0 = load_arg(self, &args[0], 9);
                if let Some(k) = imm12_const(&args[1]) {
                    self.buf.cmp_imm(is64, r0, k);
                } else {
                    let r1 = load_arg(self, &args[1], 10);
                    self.buf.cmp_reg(is64, r0, r1);
                }
                let base_cond = match (op, is_unsigned) {
                    (PrimOp::Eq, _) => Cond::Eq,
                    (PrimOp::Ne, _) => Cond::Ne,
                    (PrimOp::Lt, false) => Cond::Lt,
                    (PrimOp::Le, false) => Cond::Le,
                    (PrimOp::Gt, false) => Cond::Gt,
                    (PrimOp::Ge, false) => Cond::Ge,
                    (PrimOp::Lt, true) => Cond::Cc,
                    (PrimOp::Le, true) => Cond::Ls,
                    (PrimOp::Gt, true) => Cond::Hi,
                    (PrimOp::Ge, true) => Cond::Cs,
                    (
                        PrimOp::Add
                        | PrimOp::Sub
                        | PrimOp::Mul
                        | PrimOp::Div
                        | PrimOp::Rem
                        | PrimOp::Neg
                        | PrimOp::Not,
                        _,
                    ) => unreachable!(),
                };
                let rec_cond = if *base_on_true {
                    base_cond.invert()
                } else {
                    base_cond
                };
                self.buf.b_cond(rec_cond, rec_lbl);
            }
            TailRecGuard::SwitchTag {
                param_idx,
                rec_variant,
                ..
            } => {
                let base_r = if let Some(c) = ctx {
                    self.gpr_operand(c, &Operand::Var(f.params[*param_idx]), 9)
                } else {
                    *param_idx as u32
                };
                self.buf.ldr_uoff64(9, base_r, 0);
                if *rec_variant == 1 {
                    self.buf.cbnz(false, 9, rec_lbl);
                } else if *rec_variant == 0 {
                    self.buf.cbz(false, 9, rec_lbl);
                } else {
                    self.buf.cmp_imm(false, 9, *rec_variant);
                    self.buf.b_cond(Cond::Eq, rec_lbl);
                }
            }
        }
    }

    fn emit_pure_param_expr_a64(&mut self, expr: PureParamExpr, dst: u32, src: u32) {
        match expr {
            PureParamExpr::SubImm { is64, imm } => {
                self.buf.sub_imm(is64, dst, src, imm as u32);
            }
            PureParamExpr::AddImm { is64, imm } => {
                self.buf.add_imm(is64, dst, src, imm as u32);
            }
            PureParamExpr::Field(idx) => {
                self.buf.ldr_uoff64(dst, src, ((idx + 1) * 8) as u32);
            }
        }
    }

    fn emit_base_expr_from_reg_a64(&mut self, base: &BaseExpr, dst: u32, param_reg: u32) {
        match base {
            BaseExpr::Param(0) => {
                if dst != param_reg {
                    self.buf.mov_reg(dst, param_reg);
                }
            }
            BaseExpr::ParamField {
                param_idx: 0,
                field_idx,
            } => {
                self.buf
                    .ldr_uoff64(dst, param_reg, ((*field_idx + 1) * 8) as u32);
            }
            BaseExpr::Const(c) => match c {
                Const::Int(i) => self.buf.load_imm64(dst, (*i as i64) as u64),
                Const::Int64(i) => self.buf.load_imm64(dst, *i as u64),
                Const::Bool(b) => self.buf.movz(dst, u16::from(*b), 0),
                Const::Float(fv) => self.buf.load_imm64(dst, fv.to_bits()),
                Const::String(s) => {
                    let lbl = self.intern_string(s);
                    self.buf.adr(dst, lbl);
                }
                Const::Unit => self.buf.movz(dst, 0, 0),
            },
            BaseExpr::Param(_) | BaseExpr::ParamField { .. } => {
                unreachable!("double TCO only handles 1-param functions")
            }
        }
    }

    fn emit_tco_guard_on_reg_a64(
        &mut self,
        param: VarId,
        param_reg: u32,
        guard: &TailRecGuard,
        target_lbl: Label,
        branch_on_rec: bool,
    ) {
        match guard {
            TailRecGuard::IfCmp {
                op,
                ty,
                args,
                base_on_true,
            } => {
                let is64 = matches!(ty, PrimTy::I64 | PrimTy::U64);
                let is_unsigned = matches!(ty, PrimTy::U8 | PrimTy::U32 | PrimTy::U64);
                let load_op = |this: &mut Self, opnd: &Operand, scratch: u32| -> u32 {
                    if *opnd == Operand::Var(param) {
                        param_reg
                    } else {
                        match opnd {
                            Operand::Const(Const::Int(i)) => {
                                this.buf.load_imm64(scratch, (*i as i64) as u64)
                            }
                            Operand::Const(Const::Int64(i)) => {
                                this.buf.load_imm64(scratch, *i as u64)
                            }
                            Operand::Const(Const::Bool(b)) => {
                                this.buf.movz(scratch, u16::from(*b), 0)
                            }
                            Operand::Var(_)
                            | Operand::Const(Const::Float(_) | Const::String(_) | Const::Unit) => {
                                unreachable!()
                            }
                        }
                        scratch
                    }
                };
                let r0 = load_op(self, &args[0], 9);
                if let Some(k) = imm12_const(&args[1]) {
                    self.buf.cmp_imm(is64, r0, k);
                } else {
                    let r1 = load_op(self, &args[1], 10);
                    self.buf.cmp_reg(is64, r0, r1);
                }
                let base_cond = match (op, is_unsigned) {
                    (PrimOp::Eq, _) => Cond::Eq,
                    (PrimOp::Ne, _) => Cond::Ne,
                    (PrimOp::Lt, false) => Cond::Lt,
                    (PrimOp::Le, false) => Cond::Le,
                    (PrimOp::Gt, false) => Cond::Gt,
                    (PrimOp::Ge, false) => Cond::Ge,
                    (PrimOp::Lt, true) => Cond::Cc,
                    (PrimOp::Le, true) => Cond::Ls,
                    (PrimOp::Gt, true) => Cond::Hi,
                    (PrimOp::Ge, true) => Cond::Cs,
                    (
                        PrimOp::Add
                        | PrimOp::Sub
                        | PrimOp::Mul
                        | PrimOp::Div
                        | PrimOp::Rem
                        | PrimOp::Neg
                        | PrimOp::Not,
                        _,
                    ) => unreachable!(),
                };
                let rec_cond = if *base_on_true {
                    base_cond.invert()
                } else {
                    base_cond
                };
                let cond = if branch_on_rec {
                    rec_cond
                } else {
                    rec_cond.invert()
                };
                self.buf.b_cond(cond, target_lbl);
            }
            TailRecGuard::SwitchTag { rec_variant, .. } => {
                self.buf.ldr_uoff64(9, param_reg, 0);
                if *rec_variant == 1 {
                    if branch_on_rec {
                        self.buf.cbnz(false, 9, target_lbl);
                    } else {
                        self.buf.cbz(false, 9, target_lbl);
                    }
                } else if *rec_variant == 0 {
                    if branch_on_rec {
                        self.buf.cbz(false, 9, target_lbl);
                    } else {
                        self.buf.cbnz(false, 9, target_lbl);
                    }
                } else {
                    self.buf.cmp_imm(false, 9, *rec_variant);
                    let cond = if branch_on_rec { Cond::Eq } else { Cond::Ne };
                    self.buf.b_cond(cond, target_lbl);
                }
            }
        }
    }

    /// 2-level nested associative TCO with **lazy frameless shrink-wrapping** for binary additive
    /// recursion (`fib`, `sum_tree`):
    /// 1. Base case (`is_base(p)`): returns immediately with zero `stp`/`ldp`.
    /// 2. Frameless 2-spine loop in caller-saved regs (`x13 = acc`, `x1 = outer p`, `x2 = inner a`):
    ///    handles ALL height-0/1/2 calls (`fib(0..=5)`, height-2 `sum_tree` subtrees) with ZERO
    ///    stack saves/restores!
    /// 3. `.promote`: saves `x29/x30/x19..x22` ONCE on the first deep recursive `bl self` and
    ///    finishes in the callee-saved 2-spine loop.
    fn emit_double_additive_tail_rec(
        &mut self,
        fn_id: FnId,
        f: &Function,
        tco: &AdditiveTailRec,
        drec: DoubleAdditiveRec,
    ) {
        let param = f.params[0];
        let is64 = matches!(tco.acc_ty, PrimTy::I64 | PrimTy::U64);
        let self_lbl = self.fn_labels[&fn_id];

        // 1. Shrink-wrapped ZERO-FRAME fast base case!
        let fl_entry = self.buf.new_label();
        self.emit_tco_guard_on_reg_a64(param, 0, &tco.guard, fl_entry, true);
        self.emit_base_expr_from_reg_a64(&tco.base_expr, 0, 0);
        self.buf.ret();

        // 2. Frameless 2-spine fast loop (`x13 = acc`, `x1 = outer p`, `x2 = inner a`):
        let promote_lbl = self.buf.new_label();
        let fl_outer = self.buf.new_label();
        let fl_inner = self.buf.new_label();
        let fl_inner_base = self.buf.new_label();
        self.buf.bind(fl_entry);
        self.buf.mov_reg(1, 0); // x1 = p
        self.buf.movz(13, 0, 0); // x13 = acc = 0

        self.buf.bind(fl_outer);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_a64(padd, 9, 1);
            self.buf.add_reg(is64, 13, 13, 9);
        }
        self.emit_pure_param_expr_a64(drec.sub_arg, 2, 1); // a = sub(p)
        self.emit_pure_param_expr_a64(drec.tail_arg, 1, 1); // p = tail(p)
        self.emit_tco_guard_on_reg_a64(param, 2, &tco.guard, fl_inner_base, false);

        self.buf.bind(fl_inner);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_a64(padd, 9, 2);
            self.buf.add_reg(is64, 13, 13, 9);
        }
        self.emit_pure_param_expr_a64(drec.sub_arg, 0, 2); // x0 = a1 = sub(a)
        self.emit_pure_param_expr_a64(drec.tail_arg, 2, 2); // a = tail(a)
        let fl_not_h0 = self.buf.new_label();
        let fl_next_a = self.buf.new_label();
        self.emit_tco_guard_on_reg_a64(param, 0, &tco.guard, fl_not_h0, true);
        self.emit_base_expr_from_reg_a64(&tco.base_expr, 9, 0);
        self.buf.add_reg(is64, 13, 13, 9);
        self.buf.b(fl_next_a);

        self.buf.bind(fl_not_h0);
        self.emit_pure_param_expr_a64(drec.sub_arg, 11, 0); // x11 = b1
        self.emit_tco_guard_on_reg_a64(param, 11, &tco.guard, promote_lbl, true);
        self.emit_pure_param_expr_a64(drec.tail_arg, 12, 0); // x12 = b2
        self.emit_tco_guard_on_reg_a64(param, 12, &tco.guard, promote_lbl, true);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_a64(padd, 9, 0);
            self.buf.add_reg(is64, 13, 13, 9);
        }
        self.emit_base_expr_from_reg_a64(&tco.base_expr, 9, 11);
        self.buf.add_reg(is64, 13, 13, 9);
        self.emit_base_expr_from_reg_a64(&tco.base_expr, 9, 12);
        self.buf.add_reg(is64, 13, 13, 9);

        self.buf.bind(fl_next_a);
        self.emit_tco_guard_on_reg_a64(param, 2, &tco.guard, fl_inner, true);

        self.buf.bind(fl_inner_base);
        self.emit_base_expr_from_reg_a64(&tco.base_expr, 9, 2);
        self.buf.add_reg(is64, 13, 13, 9);
        self.emit_tco_guard_on_reg_a64(param, 1, &tco.guard, fl_outer, true);

        self.emit_base_expr_from_reg_a64(&tco.base_expr, 0, 1);
        self.buf.add_reg(is64, 0, 0, 13);
        self.buf.ret();

        // 3. Lazy promotion: only reached when a deep recursive `bl self(x0)` is actually needed!
        let outer_lbl = self.buf.new_label();
        let inner_lbl = self.buf.new_label();
        let inner_base = self.buf.new_label();
        self.buf.bind(promote_lbl);
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.stp_pre(19, 20, 31, -16);
        self.buf.stp_pre(21, 22, 31, -16);
        self.buf.mov_reg(19, 13); // x19 = acc
        self.buf.mov_reg(20, 1); // x20 = outer p
        self.buf.mov_reg(21, 2); // x21 = inner a
        self.buf.bl(self_lbl); // x0 already holds `a1`!
        self.buf.add_reg(is64, 19, 19, 0);
        self.emit_tco_guard_on_reg_a64(param, 21, &tco.guard, inner_lbl, true);
        self.buf.b(inner_base);

        self.buf.bind(outer_lbl);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_a64(padd, 9, 20);
            self.buf.add_reg(is64, 19, 19, 9);
        }
        self.emit_pure_param_expr_a64(drec.sub_arg, 21, 20); // a = sub(p)
        self.emit_pure_param_expr_a64(drec.tail_arg, 20, 20); // p = tail(p)
        self.emit_tco_guard_on_reg_a64(param, 21, &tco.guard, inner_base, false);

        self.buf.bind(inner_lbl);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_a64(padd, 9, 21);
            self.buf.add_reg(is64, 19, 19, 9);
        }
        self.emit_pure_param_expr_a64(drec.sub_arg, 0, 21); // x0 = a1 = sub(a)
        self.emit_pure_param_expr_a64(drec.tail_arg, 21, 21); // a = tail(a)
        let call_done = self.buf.new_label();
        let do_call = self.buf.new_label();
        let h1_done = self.buf.new_label();
        let not_base0 = self.buf.new_label();
        self.emit_tco_guard_on_reg_a64(param, 0, &tco.guard, not_base0, true);
        self.emit_base_expr_from_reg_a64(&tco.base_expr, 0, 0);
        self.buf.b(call_done);

        self.buf.bind(not_base0);
        self.emit_pure_param_expr_a64(drec.sub_arg, 11, 0); // x11 = b1
        self.emit_tco_guard_on_reg_a64(param, 11, &tco.guard, do_call, true);
        self.emit_pure_param_expr_a64(drec.tail_arg, 12, 0); // x12 = b2
        self.emit_tco_guard_on_reg_a64(param, 12, &tco.guard, do_call, true);
        if let Some(padd) = drec.prefix_add {
            self.emit_pure_param_expr_a64(padd, 9, 0);
            self.buf.add_reg(is64, 19, 19, 9);
        }
        self.emit_base_expr_from_reg_a64(&tco.base_expr, 9, 11);
        self.buf.add_reg(is64, 19, 19, 9);
        self.emit_base_expr_from_reg_a64(&tco.base_expr, 9, 12);
        self.buf.add_reg(is64, 19, 19, 9);
        self.buf.b(h1_done);

        self.buf.bind(do_call);
        self.buf.bl(self_lbl);
        self.buf.bind(call_done);
        self.buf.add_reg(is64, 19, 19, 0);
        self.buf.bind(h1_done);
        self.emit_tco_guard_on_reg_a64(param, 21, &tco.guard, inner_lbl, true);

        self.buf.bind(inner_base);
        self.emit_base_expr_from_reg_a64(&tco.base_expr, 9, 21);
        self.buf.add_reg(is64, 19, 19, 9);
        self.emit_tco_guard_on_reg_a64(param, 20, &tco.guard, outer_lbl, true);

        self.emit_base_expr_from_reg_a64(&tco.base_expr, 0, 20);
        self.buf.add_reg(is64, 0, 0, 19);
        self.buf.ldp_post(21, 22, 31, 16);
        self.buf.ldp_post(19, 20, 31, 16);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();
    }

    fn emit_additive_tail_rec(
        &mut self,
        fn_id: FnId,
        f: &Function,
        tco: &AdditiveTailRec,
        use_counts: FxHashMap<VarId, u32>,
    ) {
        if let Some(drec) = match_double_additive_rec(f, fn_id, tco) {
            self.emit_double_additive_tail_rec(fn_id, f, tco, drec);
            return;
        }
        // 1. Shrink-wrapped ZERO-FRAME fast base case BEFORE prologue!
        // All leaf calls (e.g. `fib(0)/fib(1)` or `Leaf(v)`) execute ~3 instructions + `ret`!
        let rec_entry = self.buf.new_label();
        self.emit_tco_guard_branch_if_rec(f, None, &tco.guard, rec_entry);
        self.emit_base_expr_into_x0(f, None, &tco.base_expr);
        self.buf.ret();

        // 2. Recursive path: minimal callee-saved footprint + accumulator register (`acc_reg`).
        self.buf.bind(rec_entry);
        // Coalesce tail-arg temporaries directly onto `f.params` (e.g. `n - 2` -> `n`, `r` -> `t`)
        // when `lv` is not read by `tco.add_other`!
        let mut tail_coalesced = FxHashMap::default();
        coalesce_recur_stmts(
            f,
            &f.params,
            &tco.rec_prefix_stmts,
            &tco.tail_args,
            &use_counts,
            &mut tail_coalesced,
        );
        tail_coalesced.retain(|_, &mut lv| tco.add_other != Operand::Var(lv));

        // Analyze `rec_prefix_stmts` directly (after stripping the eliminated tail call!) so
        // values like `f1 = fib(n - 1)` or `vs = v + sum_tree(l)` live in caller-saved `x12..=x15`!
        let mut temp_locals: FxHashMap<VarId, u32> = FxHashMap::default();
        let pool = [12u32, 13, 14, 15];
        let mut intervals: Vec<(usize, usize, VarId)> = Vec::new();
        for (def_idx, &sid) in tco.rec_prefix_stmts.iter().enumerate() {
            if let Stmt::Let {
                dst: Some(v),
                on_suspend: None,
                ..
            } = &f.stmts[sid]
            {
                if f.params.contains(v)
                    || tail_coalesced.contains_key(v)
                    || matches!(f.vars[*v].repr, Repr::Void | Repr::F64)
                {
                    continue;
                }
                let mut crossed_barrier = false;
                let mut last_use = def_idx;
                let mut uses_found = 0u32;
                let total_uses = use_counts.get(v).copied().unwrap_or(0);
                for (u_idx, &u_sid) in tco.rec_prefix_stmts.iter().enumerate().skip(def_idx + 1) {
                    let is_multi_call = matches!(
                        &f.stmts[u_sid],
                        Stmt::Let {
                            value: Value::Make { .. }
                                | Value::List { .. }
                                | Value::Tuple(_)
                                | Value::MakeClosure { .. }
                                | Value::Runtime { .. },
                            ..
                        }
                    );
                    if is_multi_call {
                        crossed_barrier = true;
                        break;
                    }
                    let c = count_stmt_var_reads(&f.stmts[u_sid], *v);
                    if c > 0 {
                        uses_found += c;
                        last_use = u_idx;
                    }
                    if uses_found < total_uses
                        && stmt_is_barrier_for_caller_saved(f, &f.stmts[u_sid])
                    {
                        crossed_barrier = true;
                        break;
                    }
                }
                if !crossed_barrier {
                    let tail_c = u32::from(tco.add_other == Operand::Var(*v))
                        + tco
                            .tail_args
                            .iter()
                            .map(|a| u32::from(*a == Operand::Var(*v)))
                            .sum::<u32>();
                    if tail_c > 0 {
                        uses_found += tail_c;
                        last_use = tco.rec_prefix_stmts.len();
                    }
                }
                if !crossed_barrier && uses_found == total_uses && total_uses > 0 {
                    intervals.push((def_idx, last_use, *v));
                }
            }
        }
        let mut active: Vec<(usize, u32)> = Vec::new();
        for (start, end, v) in intervals {
            active.retain(|&(a_end, _)| a_end >= start);
            if let Some(&reg) = pool.iter().find(|r| !active.iter().any(|(_, ar)| ar == *r)) {
                temp_locals.insert(v, reg);
                active.push((end, reg));
            }
        }

        let mut gprs: FxHashMap<VarId, u32> = FxHashMap::default();
        let uses_caller_saved_pins = !temp_locals.is_empty();
        // Collect ONLY vars live across calls in `rec_prefix_stmts` + `params`.
        let mut needed: Vec<VarId> = Vec::new();
        for &p in &f.params {
            needed.push(p);
        }
        for &sid in &tco.rec_prefix_stmts {
            if let Stmt::Let { dst: Some(d), .. } = &f.stmts[sid]
                && !temp_locals.contains_key(d)
                && !tail_coalesced.contains_key(d)
                && !needed.contains(d)
            {
                needed.push(*d);
            }
        }
        let mut callee_gpr_count = 0usize;
        let acc_reg = 19u32;
        callee_gpr_count += 1;
        for &vid in needed.iter().take(7) {
            gprs.insert(vid, 19 + callee_gpr_count as u32);
            callee_gpr_count += 1;
        }
        for (vid, reg) in temp_locals {
            gprs.entry(vid).or_insert(reg);
        }
        for (&tmp, &param) in &tail_coalesced {
            if let Some(&r) = gprs.get(&param) {
                gprs.insert(tmp, r);
            }
        }
        let saved_gpr_pairs = callee_gpr_count.div_ceil(2);
        // Only allocate stack slots for vars actually touched by `rec_prefix_stmts` + `params`!
        let mut slots = FxHashMap::default();
        let mut next_off: i32 = 8;
        for &vid in &needed {
            if !gprs.contains_key(&vid) {
                slots.insert(vid, next_off);
                next_off += 8;
            }
        }
        for (&tmp, &param) in &tail_coalesced {
            if let Some(&off) = slots.get(&param) {
                slots.insert(tmp, off);
            }
        }
        let raw_bytes = (next_off - 8) as usize;
        let frame_size = ((raw_bytes + 15) & !15) as u32;
        let epilogue = self.buf.new_label();
        let mut ctx = FnCtx {
            fn_id,
            slots,
            gprs,
            fprs: FxHashMap::default(),
            saved_gpr_pairs,
            saved_fpr_pairs: 0,
            frame_size,
            blocks: FxHashMap::default(),
            loops: Vec::new(),
            epilogue,
            use_counts,
            uses_caller_saved_pins,
            in_bounds_iv: None,
            in_bounds_arrays: Vec::new(),
            biased_arrays: Vec::new(),
            f64_consts: FxHashMap::default(),
            int_consts: FxHashMap::default(),
            fused_builder: None,
            fallthrough_loop_lbl: None,
            has_control_edges: false,
            resumes: Vec::new(),
            resume_fr_slot: None,
            resume_in_slot: None,
        };

        self.buf.stp_pre(29, 30, 31, -16);
        if ctx.frame_size > 0 {
            self.buf.mov_sp_to_reg(29);
            self.sub_sp(ctx.frame_size);
        }
        for p in 0..ctx.saved_gpr_pairs {
            let r1 = 19 + (p as u32) * 2;
            self.buf.stp_pre(r1, r1 + 1, 31, -16);
        }
        for (idx, &param_id) in f.params.iter().enumerate() {
            self.store_var(&ctx, param_id, idx as u32);
        }
        self.buf.movz(acc_reg, 0, 0);

        let is64 = matches!(tco.acc_ty, PrimTy::I64 | PrimTy::U64);
        let loop_lbl = self.buf.new_label();
        self.buf.bind(loop_lbl);
        // Emit `rec_prefix_stmts`, short-circuiting direct self-calls with an inline base-case
        // check (eliminates ~50-62% of all recursive `bl`/`ret` pairs in `fib` and `sum_tree`!).
        let mut chunk_start = 0usize;
        for (idx, &sid) in tco.rec_prefix_stmts.iter().enumerate() {
            if let Stmt::Let {
                dst,
                value:
                    Value::Call {
                        callee: Callee::Direct(target),
                        args,
                        on_fail: None,
                        ..
                    },
                on_suspend: None,
                ..
            } = &f.stmts[sid]
                && *target == fn_id
                && args.len() == f.params.len()
            {
                if chunk_start < idx {
                    self.emit_stmt_slice(f, &mut ctx, &tco.rec_prefix_stmts[chunk_start..idx]);
                }
                for (i, arg) in args.iter().enumerate() {
                    self.load_operand(&ctx, arg, i as u32);
                }
                let do_call = self.buf.new_label();
                let call_done = self.buf.new_label();
                self.emit_tco_guard_branch_if_rec(f, None, &tco.guard, do_call);
                self.emit_base_expr_into_x0(f, None, &tco.base_expr);
                self.buf.b(call_done);
                self.buf.bind(do_call);
                let self_lbl = self.fn_labels[&fn_id];
                self.buf.bl(self_lbl);
                self.buf.bind(call_done);
                if let Some(d) = dst {
                    self.store_var(&ctx, *d, 0);
                }
                chunk_start = idx + 1;
            }
        }
        if chunk_start < tco.rec_prefix_stmts.len() {
            self.emit_stmt_slice(f, &mut ctx, &tco.rec_prefix_stmts[chunk_start..]);
        }
        let add_r = self.gpr_operand(&ctx, &tco.add_other, 9);
        self.buf.add_reg(is64, acc_reg, acc_reg, add_r);
        self.emit_recur_assigns(f, &ctx, &f.params, &tco.tail_args);
        self.emit_tco_guard_branch_if_rec(f, Some(&ctx), &tco.guard, loop_lbl);

        // Base case inside loop: return `base_expr + acc_reg`.
        self.emit_base_expr_into_x0(f, Some(&ctx), &tco.base_expr);
        self.buf.add_reg(is64, 0, 0, acc_reg);

        self.buf.bind(ctx.epilogue);
        for p in (0..ctx.saved_gpr_pairs).rev() {
            let r1 = 19 + (p as u32) * 2;
            self.buf.ldp_post(r1, r1 + 1, 31, 16);
        }
        if ctx.frame_size > 0 {
            self.buf.mov_reg_to_sp(29);
        }
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();
    }

    fn emit_function(&mut self, fn_id: FnId, f: &Function, fused_builder: Option<ConsListBuilder>) {
        let Some(body) = f.body else {
            return;
        };
        let is_mach = is_machine(f);
        let has_control_edges = f.suspends || f.fails || seq_has_control_edges(f, body);

        // Score variables by loop-weighted hotness and pin the top 8 GPRs (`x19..=x26`) and
        // top 8 F64s (`d8..=d15`) to callee-saved registers.
        let mut def_depth = FxHashMap::default();
        let mut scores = FxHashMap::default();
        let mut use_counts = FxHashMap::default();
        for &p in &f.params {
            def_depth.insert(p, 0);
            *scores.entry(p).or_insert(0) += 4;
        }
        analyze_seq(f, body, 0, &mut def_depth, &mut scores, &mut use_counts);

        if !has_control_edges && let Some(tco) = match_additive_tail_rec(f, fn_id, &use_counts) {
            self.emit_additive_tail_rec(fn_id, f, &tco, use_counts);
            return;
        }

        let if_conv_prot = if has_control_edges {
            IfConvProtection {
                no_coalesce_seqs: FxHashSet::default(),
                protected_vars: FxHashSet::default(),
                skipped_vars: FxHashSet::default(),
                recur_leaf_seqs: FxHashSet::default(),
                recur_leaf_output_groups: Vec::new(),
            }
        } else {
            collect_if_conv_protection(f, body, &use_counts)
        };
        let mut coalesced = FxHashMap::default();
        if !has_control_edges {
            collect_loop_coalescing(
                f,
                body,
                &use_counts,
                &if_conv_prot.no_coalesce_seqs,
                &mut coalesced,
            );
        }
        if let Some(fb) = &fused_builder {
            // Fused `Array.from_list` reads `fb.iv` when storing `arr[limit - iv] = elem`,
            // so `iv_next = iv + 1` must never overwrite `fb.iv` before the fused store!
            coalesced.retain(|_, &mut lv| lv != fb.iv);
        }
        let is_leaf = !has_control_edges && !fn_has_calls(f, body);

        // Assign straight-line call-free local integer temporaries to caller-saved `x12..=x15`
        // (or `x12` inside `IfConvRecur` leaves so `x13..=x15` hold up to 3 leaf outputs with ZERO
        // stack spills!) and straight-line call-free local F64 temporaries to `d4..=d7`.
        let mut local_scratch_gprs = FxHashMap::default();
        if !has_control_edges {
            assign_call_free_seq_locals(
                f,
                body,
                &use_counts,
                &coalesced,
                &if_conv_prot.protected_vars,
                &if_conv_prot.skipped_vars,
                true,
                &[12u32, 13, 14, 15],
                &mut local_scratch_gprs,
            );
        }
        // Inside `IfConvRecur` leaf sequences whose outputs fit in `x13..=x15`, re-color intra-leaf
        // temps onto `[x12, x16]` only and pin the leaf outputs directly into `x13, x14, x15`!
        if !if_conv_prot.recur_leaf_output_groups.is_empty() {
            for &lseq in &if_conv_prot.recur_leaf_seqs {
                for &sid in &f.seqs[lseq].stmts {
                    if let Some(d) = f.stmts[sid].dst() {
                        local_scratch_gprs.remove(&d);
                    }
                }
                assign_call_free_seq_locals(
                    f,
                    lseq,
                    &use_counts,
                    &coalesced,
                    &if_conv_prot.protected_vars,
                    &if_conv_prot.skipped_vars,
                    true,
                    &[12u32, 16u32],
                    &mut local_scratch_gprs,
                );
            }
            for group in &if_conv_prot.recur_leaf_output_groups {
                for (i, &vid) in group.iter().enumerate() {
                    local_scratch_gprs.insert(vid, 13 + i as u32);
                }
            }
        }
        let mut local_scratch_fprs = FxHashMap::default();
        if !has_control_edges {
            assign_call_free_seq_f64_locals(
                f,
                body,
                &use_counts,
                &coalesced,
                &if_conv_prot.protected_vars,
                &[4u32, 5, 6, 7],
                &mut local_scratch_fprs,
            );
        }

        let mut int_candidates: Vec<(u32, VarId)> = Vec::new();
        let mut f64_candidates: Vec<(u32, VarId)> = Vec::new();
        for (vid, vdata) in f.vars.iter() {
            if coalesced.contains_key(&vid)
                || local_scratch_gprs.contains_key(&vid)
                || local_scratch_fprs.contains_key(&vid)
                || if_conv_prot.skipped_vars.contains(&vid)
            {
                continue;
            }
            let sc = scores.get(&vid).copied().unwrap_or(0);
            if sc == 0 || vdata.repr == Repr::Void {
                continue;
            }
            if vdata.repr == Repr::F64 {
                f64_candidates.push((sc, vid));
            } else {
                int_candidates.push((sc, vid));
            }
        }
        int_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        f64_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        const LEAF_EXTRA_GPRS: [u32; 9] = [8, 7, 6, 5, 4, 3, 2, 1, 0];
        let mut int_const_pairs: Vec<(u32, u64)> = Vec::new();
        if is_leaf {
            let mut int_counts = FxHashMap::default();
            collect_loop_int_consts(f, body, false, &mut int_counts);
            int_const_pairs = int_counts.into_iter().map(|(val, c)| (c, val)).collect();
            int_const_pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        }
        // Reserve up to 2 leaf GPRs for ultra-hot multi-instruction loop constants (e.g. Warren
        // `/100` magic `0x51eb851f` used 3x/iter or hash primes) plus all surplus leaf GPRs!
        let total_leaf_gprs = 8 + LEAF_EXTRA_GPRS.len();
        let hot_const_reserve = if is_leaf {
            int_const_pairs
                .iter()
                .filter(|&&(w, _)| w >= 3)
                .count()
                .min(2)
        } else {
            0
        };
        let gpr_limit = if is_leaf {
            total_leaf_gprs - hot_const_reserve
        } else {
            8
        };
        let fpr_limit = if is_leaf { 16 } else { 8 };
        let mut gprs = FxHashMap::default();
        let mut callee_gpr_count = 0usize;
        let mut uses_caller_saved_pins =
            !local_scratch_gprs.is_empty() || !local_scratch_fprs.is_empty();
        let mut pinned_gpr_count = 0usize;
        for (idx, &(_, vid)) in int_candidates.iter().take(gpr_limit).enumerate() {
            if idx < 8 {
                gprs.insert(vid, 19 + idx as u32); // x19..=x26 (never x18, never x27/x28 arena!)
                callee_gpr_count += 1;
            } else {
                gprs.insert(vid, LEAF_EXTRA_GPRS[idx - 8]); // x8, x7..=x0 (leaf-only caller-saved!)
                uses_caller_saved_pins = true;
            }
            pinned_gpr_count += 1;
        }
        let mut int_consts = FxHashMap::default();
        let mut hoisted_int_list: Vec<(u64, u32)> = Vec::new();
        if is_leaf && !int_const_pairs.is_empty() {
            // Collect all remaining free GPRs (preferring caller-saved `LEAF_EXTRA_GPRS` so we
            // don't push extra callee-saved pairs unnecessarily!).
            let mut free_const_regs: Vec<u32> = Vec::new();
            let used_extra = pinned_gpr_count.saturating_sub(8);
            for &r in &LEAF_EXTRA_GPRS[used_extra..] {
                free_const_regs.push(r);
            }
            for (&reg, &(_, val)) in free_const_regs.iter().zip(int_const_pairs.iter()) {
                int_consts.insert(val, reg);
                hoisted_int_list.push((val, reg));
                uses_caller_saved_pins = true;
            }
        }
        for (vid, reg) in local_scratch_gprs {
            gprs.insert(vid, reg);
        }
        let mut fprs = FxHashMap::default();
        let mut callee_fpr_count = 0usize;
        for (idx, &(_, vid)) in f64_candidates.iter().take(fpr_limit).enumerate() {
            if idx < 8 {
                fprs.insert(vid, 8 + idx as u32); // d8..=d15
                callee_fpr_count += 1;
            } else {
                fprs.insert(vid, 16 + (idx - 8) as u32); // d16..=d23 (leaf-only caller-saved!)
                uses_caller_saved_pins = true;
            }
        }
        for (vid, dreg) in local_scratch_fprs {
            fprs.insert(vid, dreg);
        }
        // Hoist up to 8 loop-invariant F64 constants into `d24..=d31` in leaf functions!
        let mut f64_consts = FxHashMap::default();
        let mut hoisted_f64_list: Vec<(u64, u32)> = Vec::new();
        if is_leaf {
            let mut f64_counts = FxHashMap::default();
            collect_loop_f64_consts(f, body, false, &mut f64_counts);
            let mut pairs: Vec<(u32, u64)> =
                f64_counts.into_iter().map(|(bits, c)| (c, bits)).collect();
            pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (idx, &(_, bits)) in pairs.iter().take(8).enumerate() {
                let d_reg = 24 + idx as u32;
                f64_consts.insert(bits, d_reg);
                hoisted_f64_list.push((bits, d_reg));
            }
        }
        // Apply coalesced loop-recur aliases so temporaries write directly into their loop var's reg!
        for (&tmp, &lv) in &coalesced {
            if let Some(&r) = gprs.get(&lv) {
                gprs.insert(tmp, r);
            } else if let Some(&d) = fprs.get(&lv) {
                fprs.insert(tmp, d);
            }
        }
        let saved_gpr_pairs = callee_gpr_count.div_ceil(2);
        let saved_fpr_pairs = callee_fpr_count.div_ceil(2);

        // Assign an 8-byte stack slot below x29 ONLY for live (`scores > 0`) spilled VarIds!
        let mut slots = FxHashMap::default();
        let mut next_off: i32 = 8;
        for (vid, _) in f.vars.iter() {
            if scores.get(&vid).copied().unwrap_or(0) > 0
                && !gprs.contains_key(&vid)
                && !fprs.contains_key(&vid)
                && !coalesced.contains_key(&vid)
                && !if_conv_prot.skipped_vars.contains(&vid)
            {
                slots.insert(vid, next_off);
                next_off += 8;
            }
        }
        for (&tmp, &lv) in &coalesced {
            if let Some(&off) = slots.get(&lv) {
                slots.insert(tmp, off);
            }
        }
        let (resume_fr_slot, resume_in_slot) = if is_mach {
            let fr_s = next_off;
            next_off += 8;
            let in_s = next_off;
            next_off += 8;
            (Some(fr_s), Some(in_s))
        } else {
            (None, None)
        };
        let raw_bytes = (next_off - 8) as usize;
        let frame_size = ((raw_bytes + 15) & !15) as u32;
        let epilogue = self.buf.new_label();
        let mut ctx = FnCtx {
            fn_id,
            slots,
            gprs,
            fprs,
            saved_gpr_pairs,
            saved_fpr_pairs,
            frame_size,
            blocks: FxHashMap::default(),
            loops: Vec::new(),
            epilogue,
            use_counts,
            uses_caller_saved_pins,
            in_bounds_iv: None,
            in_bounds_arrays: Vec::new(),
            biased_arrays: Vec::new(),
            f64_consts,
            int_consts,
            fused_builder,
            fallthrough_loop_lbl: None,
            has_control_edges,
            resumes: Vec::new(),
            resume_fr_slot,
            resume_in_slot,
        };

        // Prologue: push x29, x30; x29 = sp; sp -= frame_size; save callee-saved GPR/FPR pairs.
        self.emit_fn_prologue(&ctx);

        // Safely move incoming register params x0..x7 (guarding against clobbering unread arg
        // regs when leaf functions pin x0..=x7!) and stack-passed params [x29, #16 + (idx-8)*8].
        let reg_count = f.params.len().min(8);
        let has_param_alias = ctx.uses_caller_saved_pins
            && f.params[..reg_count].iter().enumerate().any(|(i, &pid)| {
                ctx.gprs
                    .get(&pid)
                    .is_some_and(|&dst_r| ((i + 1)..reg_count).any(|j| j as u32 == dst_r))
            });
        if has_param_alias {
            let tmp_bytes = (((reg_count * 8) + 15) & !15) as u32;
            self.sub_sp(tmp_bytes);
            for i in 0..reg_count {
                self.buf.str_uoff64(i as u32, 31, (i * 8) as u32);
            }
            for (i, &param_id) in f.params[..reg_count].iter().enumerate() {
                self.buf.ldr_uoff64(9, 31, (i * 8) as u32);
                self.store_var(&ctx, param_id, 9);
            }
            self.buf.add_imm64(31, 31, tmp_bytes);
        } else {
            for (idx, &param_id) in f.params[..reg_count].iter().enumerate() {
                self.store_var(&ctx, param_id, idx as u32);
            }
        }
        for (k, &param_id) in f.params[reg_count..].iter().enumerate() {
            self.buf.ldr_uoff64(9, 29, (16 + k * 8) as u32);
            self.store_var(&ctx, param_id, 9);
        }

        // Load hoisted loop-invariant constants AFTER incoming params are moved out of x0..x7!
        for (bits, d_reg) in hoisted_f64_list {
            self.buf.load_imm64(9, bits);
            self.buf.fmov_d_from_x(d_reg, 9);
        }
        for (val, g_reg) in hoisted_int_list {
            self.buf.load_imm64(g_reg, val);
        }

        self.emit_seq(f, &mut ctx, body, None);
        if is_mach {
            self.emit_m7_resume_dispatch(f, &mut ctx, fn_id);
        }

        // Epilogue: restore callee-saved FPR/GPR pairs; sp = x29; pop x29, x30; ret.
        self.buf.bind(ctx.epilogue);
        self.emit_fn_epilogue(&ctx);
    }

    pub(super) fn emit_fn_prologue(&mut self, ctx: &FnCtx) {
        self.buf.stp_pre(29, 30, 31, -16);
        self.buf.mov_sp_to_reg(29);
        self.sub_sp(ctx.frame_size);
        for p in 0..ctx.saved_gpr_pairs {
            let r1 = 19 + (p as u32) * 2;
            self.buf.stp_pre(r1, r1 + 1, 31, -16);
        }
        for p in 0..ctx.saved_fpr_pairs {
            let d1 = 8 + (p as u32) * 2;
            self.buf.stp_d_pre(d1, d1 + 1, 31, -16);
        }
    }

    pub(super) fn emit_fn_epilogue(&mut self, ctx: &FnCtx) {
        for p in (0..ctx.saved_fpr_pairs).rev() {
            let d1 = 8 + (p as u32) * 2;
            self.buf.ldp_d_post(d1, d1 + 1, 31, 16);
        }
        for p in (0..ctx.saved_gpr_pairs).rev() {
            let r1 = 19 + (p as u32) * 2;
            self.buf.ldp_post(r1, r1 + 1, 31, 16);
        }
        self.buf.mov_reg_to_sp(29);
        self.buf.ldp_post(29, 30, 31, 16);
        self.buf.ret();
    }

    pub(super) fn sub_sp(&mut self, mut bytes: u32) {
        while bytes > 0 {
            let step = bytes.min(4080);
            self.buf.sub_imm64(31, 31, step);
            bytes -= step;
        }
    }

    pub(super) fn store_var(&mut self, ctx: &FnCtx, var: VarId, reg: u32) {
        if let Some(&r) = ctx.gprs.get(&var) {
            if r != reg {
                self.buf.mov_reg(r, reg);
            }
            return;
        }
        if let Some(&d) = ctx.fprs.get(&var) {
            self.buf.fmov_d_from_x(d, reg);
            return;
        }
        let off = ctx.slots[&var];
        if off <= 256 {
            self.buf.stur64(reg, 29, -off);
        } else {
            // x17 = x29 - off (x17 is intra-procedural scratch; never touches x18!)
            self.buf.load_imm64(17, off as u64);
            self.buf.sub_reg(true, 17, 29, 17);
            self.buf.str_uoff64(reg, 17, 0);
        }
    }

    pub(super) fn load_var(&mut self, ctx: &FnCtx, var: VarId, reg: u32) {
        if let Some(&r) = ctx.gprs.get(&var) {
            if r != reg {
                self.buf.mov_reg(reg, r);
            }
            return;
        }
        if let Some(&d) = ctx.fprs.get(&var) {
            self.buf.fmov_x_from_d(reg, d);
            return;
        }
        let off = ctx.slots[&var];
        if off <= 256 {
            self.buf.ldur64(reg, 29, -off);
        } else {
            self.buf.load_imm64(17, off as u64);
            self.buf.sub_reg(true, 17, 29, 17);
            self.buf.ldr_uoff64(reg, 17, 0);
        }
    }

    /// Returns a GPR holding `op` without copying if `op` is already pinned in a GPR or hoisted int constant.
    pub(super) fn gpr_operand(&mut self, ctx: &FnCtx, op: &Operand, fallback: u32) -> u32 {
        if let Operand::Var(v) = op
            && let Some(&r) = ctx.gprs.get(v)
        {
            return r;
        }
        if let Operand::Const(Const::Int(i)) = op
            && let Some(&r) = ctx.int_consts.get(&((*i as i64) as u64))
        {
            return r;
        }
        if let Operand::Const(Const::Int64(i)) = op
            && let Some(&r) = ctx.int_consts.get(&(*i as u64))
        {
            return r;
        }
        self.load_operand(ctx, op, fallback);
        fallback
    }

    fn gpr_dst(ctx: &FnCtx, dst: Option<VarId>, fallback: u32) -> u32 {
        if let Some(d) = dst
            && let Some(&r) = ctx.gprs.get(&d)
        {
            return r;
        }
        fallback
    }

    fn finish_gpr_dst(&mut self, ctx: &FnCtx, dst: Option<VarId>, reg: u32) {
        if let Some(d) = dst
            && ctx.gprs.get(&d) != Some(&reg)
        {
            self.store_var(ctx, d, reg);
        }
    }

    /// Returns an FPR holding `op` without `fmov` if `op` is pinned in `d8..=d23` or hoisted in `d24..=d31`.
    fn f64_operand(&mut self, ctx: &FnCtx, op: &Operand, fallback_d: u32) -> u32 {
        if let Operand::Var(v) = op
            && let Some(&d) = ctx.fprs.get(v)
        {
            return d;
        }
        if let Operand::Const(Const::Float(fv)) = op
            && let Some(&d) = ctx.f64_consts.get(&fv.to_bits())
        {
            return d;
        }
        self.load_operand(ctx, op, 9);
        self.buf.fmov_d_from_x(fallback_d, 9);
        fallback_d
    }

    fn f64_dst(ctx: &FnCtx, dst: Option<VarId>, fallback_d: u32) -> u32 {
        if let Some(d) = dst
            && let Some(&dr) = ctx.fprs.get(&d)
        {
            return dr;
        }
        fallback_d
    }

    fn finish_f64_dst(&mut self, ctx: &FnCtx, dst: Option<VarId>, d_reg: u32) {
        if let Some(d) = dst {
            if let Some(&target_d) = ctx.fprs.get(&d) {
                if target_d != d_reg {
                    self.buf.fmov_d(target_d, d_reg);
                }
            } else {
                self.buf.fmov_x_from_d(9, d_reg);
                self.store_var(ctx, d, 9);
            }
        }
    }

    pub(super) fn load_operand(&mut self, ctx: &FnCtx, op: &Operand, reg: u32) {
        match op {
            Operand::Var(v) => self.load_var(ctx, *v, reg),
            Operand::Const(c) => match c {
                Const::Int(i) => self.buf.load_imm64(reg, (*i as i64) as u64),
                Const::Int64(i) => self.buf.load_imm64(reg, *i as u64),
                Const::Float(fv) => self.buf.load_imm64(reg, fv.to_bits()),
                Const::Bool(b) => self.buf.movz(reg, u16::from(*b), 0),
                Const::String(s) => {
                    let lbl = self.intern_string(s);
                    self.buf.adr(reg, lbl);
                }
                Const::Unit => self.buf.movz(reg, 0, 0),
            },
        }
    }

    fn emit_seq_stmts(&mut self, f: &Function, ctx: &mut FnCtx, seq_id: SeqId) {
        let stmts = &f.seqs[seq_id].stmts;
        self.emit_stmt_slice(f, ctx, stmts);
    }

    fn emit_stmt_slice(&mut self, f: &Function, ctx: &mut FnCtx, stmts: &[emela_lir::StmtId]) {
        let mut idx = 0;
        while idx < stmts.len() {
            // 0. Zero-list `Array.from_list(cons_builder(...))` stream fusion: calls the direct
            //    array-writing companion entry point instead of building + copying a linked list!
            if !stmt_has_control_edges(&f.stmts[stmts[idx]])
                && let Some((cid, call_args, arr_dst, consumed)) =
                    match_array_from_list_call_fusion(f, stmts, idx, &ctx.use_counts)
                && let Some((flbl, fb)) = self.fused_array_labels.get(&cid).cloned()
                && call_args_match_fused_builder(f, &stmts[..idx], &call_args, &fb)
            {
                for (i, arg) in call_args.iter().take(8).enumerate() {
                    self.load_operand(ctx, arg, i as u32);
                }
                self.buf.bl(flbl);
                if let Some(d) = arr_dst {
                    self.store_var(ctx, d, 0);
                }
                if let Stmt::Let {
                    dst: Some(list_v), ..
                } = &f.stmts[stmts[idx]]
                {
                    // Zero out skipped list binding so any later `Stmt::Drop(list_v)` is a no-op.
                    self.buf.movz(9, 0, 0);
                    self.store_var(ctx, *list_v, 9);
                    for &mid_sid in &stmts[idx + 1..idx + consumed - 1] {
                        match &f.stmts[mid_sid] {
                            Stmt::Drop(v) if v == list_v => {}
                            Stmt::Dup(_) | Stmt::Drop(_) => {
                                self.emit_stmt(f, ctx, mid_sid);
                            }
                            Stmt::Let { .. }
                            | Stmt::If { .. }
                            | Stmt::Switch { .. }
                            | Stmt::Loop { .. }
                            | Stmt::Block { .. }
                            | Stmt::Protect { .. } => {
                                unreachable!("fusion window contains only Dup/Drop")
                            }
                        }
                    }
                }
                idx += consumed;
                continue;
            }
            // 1. MADD fusion: `let t = a * b; let r = t + c` (or `c + t`) -> `madd r, a, b, c`!
            if idx + 1 < stmts.len()
                && !stmt_has_control_edges(&f.stmts[stmts[idx]])
                && !stmt_has_control_edges(&f.stmts[stmts[idx + 1]])
                && let Stmt::Let {
                    dst: Some(mul_var),
                    value:
                        Value::Prim {
                            op: PrimOp::Mul,
                            ty: mul_ty,
                            args: mul_args,
                        },
                    on_suspend: None,
                    ..
                } = &f.stmts[stmts[idx]]
                && matches!(
                    mul_ty,
                    PrimTy::I32 | PrimTy::Pos | PrimTy::I64 | PrimTy::U32 | PrimTy::U64
                )
                && ctx.use_counts.get(mul_var).copied().unwrap_or(0) == 1
                && let Stmt::Let {
                    dst: add_dst,
                    value:
                        Value::Prim {
                            op: PrimOp::Add,
                            ty: add_ty,
                            args: add_args,
                        },
                    on_suspend: None,
                    ..
                } = &f.stmts[stmts[idx + 1]]
                && add_ty == mul_ty
            {
                let addend = if add_args[0] == Operand::Var(*mul_var) {
                    Some(&add_args[1])
                } else if add_args[1] == Operand::Var(*mul_var) {
                    Some(&add_args[0])
                } else {
                    None
                };
                if let Some(c_op) = addend {
                    let is64 = matches!(mul_ty, PrimTy::I64 | PrimTy::U64);
                    let width = if is64 { 64u32 } else { 32u32 };
                    let extract = |op: &Operand| -> Option<u64> {
                        match op {
                            Operand::Const(Const::Int(v)) if !is64 && *v >= 2 => Some(*v as u64),
                            Operand::Const(Const::Int64(v)) if is64 && *v >= 2 => Some(*v as u64),
                            Operand::Var(_) | Operand::Const(_) => None,
                        }
                    };
                    let const_factor = if let Some(k) = extract(&mul_args[1]) {
                        Some((&mul_args[0], k))
                    } else {
                        extract(&mul_args[0]).map(|k| (&mul_args[1], k))
                    };
                    let d_reg = Self::gpr_dst(ctx, *add_dst, 9);
                    let mut emitted = false;
                    if let Some((var_op, k)) = const_factor {
                        if k.is_power_of_two() && k.trailing_zeros() < width {
                            // `x * (2^s) + c` -> single-cycle `ADD d, c, x, LSL #s`!
                            let s = k.trailing_zeros();
                            let rv = self.gpr_operand(ctx, var_op, 9);
                            let rc = self.gpr_operand(ctx, c_op, 11);
                            self.buf.add_reg_lsl(is64, d_reg, rc, rv, s);
                            emitted = true;
                        } else if (k + 1).is_power_of_two()
                            && (k + 1).trailing_zeros() >= 2
                            && (k + 1).trailing_zeros() < width
                        {
                            // `x * (2^s - 1) + c = (c - x) + (x << s)` (e.g. `*31 + key`):
                            // 2 single-cycle ALU ops instead of `mov #31` + 3-cycle `madd`!
                            let s = (k + 1).trailing_zeros();
                            let rv = self.gpr_operand(ctx, var_op, 9);
                            let rc = self.gpr_operand(ctx, c_op, 11);
                            self.buf.sub_reg(is64, 10, rc, rv);
                            self.buf.add_reg_lsl(is64, d_reg, 10, rv, s);
                            emitted = true;
                        } else if (k - 1).is_power_of_two() && (k - 1).trailing_zeros() < width {
                            // `x * (2^s + 1) + c = (c + x) + (x << s)` (e.g. `*33 + rem`):
                            // 2 single-cycle ALU ops instead of `mov #33` + 3-cycle `madd`!
                            let s = (k - 1).trailing_zeros();
                            let rv = self.gpr_operand(ctx, var_op, 9);
                            let rc = self.gpr_operand(ctx, c_op, 11);
                            self.buf.add_reg(is64, 10, rc, rv);
                            self.buf.add_reg_lsl(is64, d_reg, 10, rv, s);
                            emitted = true;
                        }
                    }
                    if !emitted {
                        let r0 = self.gpr_operand(ctx, &mul_args[0], 9);
                        let r1 = self.gpr_operand(ctx, &mul_args[1], 10);
                        let rc = self.gpr_operand(ctx, c_op, 11);
                        self.buf.madd_reg(is64, d_reg, r0, r1, rc);
                    }
                    self.finish_gpr_dst(ctx, *add_dst, d_reg);
                    idx += 2;
                    continue;
                }
            }
            // 2a. Perceus dynamic FBIP reuse on the universal 16-byte RC header:
            // `Drop(old_v) ... pure scalar/field stmts ... Make(d)` of matching bin class and
            // no `Repr::Ref` fields -> reuse `old_v` directly in place when `rc == 1 && bin == new_bin`!
            if !ctx.has_control_edges
                && let Some(plan) = match_dynamic_perceus_reuse(&self.m.core, f, stmts, idx)
            {
                let saved_ft = ctx.fallthrough_loop_lbl.take();
                for &mid_sid in &stmts[idx + 1..plan.make_idx] {
                    self.emit_stmt(f, ctx, mid_sid);
                }
                let slow_drop = self.buf.new_label();
                let slow_alloc = self.buf.new_label();
                let init_fields = self.buf.new_label();
                self.load_var(ctx, plan.old_v, 11);
                self.buf.cbz(true, 11, slow_alloc);
                self.buf.ldur32(10, 11, -16);
                self.buf.cmp_imm(false, 10, 1);
                self.buf.b_cond(Cond::Ne, slow_drop);
                self.buf.ldur64(10, 11, -8);
                self.buf.lsr_imm64(10, 10, DESC_BIN_SHIFT);
                self.buf.cmp_imm(true, 10, plan.new_bin as u32);
                self.buf.b_cond(Cond::Eq, init_fields);
                self.buf.bind(slow_drop);
                self.emit_inline_drop(11);
                self.buf.bind(slow_alloc);
                self.emit_inline_alloc_rc(plan.bytes, 0, 11);

                self.buf.bind(init_fields);
                if plan.variant == 0 {
                    self.buf.str_uoff64(31, 11, 0);
                } else {
                    self.buf.load_imm64(9, plan.variant as u64);
                    self.buf.str_uoff64(9, 11, 0);
                }
                for (i, arg) in plan.args.iter().enumerate() {
                    let ar = self.gpr_operand(ctx, arg, 9);
                    self.buf.str_uoff64(ar, 11, ((i + 1) * 8) as u32);
                }
                self.store_var(ctx, plan.dst, 11);
                ctx.fallthrough_loop_lbl = saved_ft;
                idx = plan.make_idx + 1;
                continue;
            }
            // 2b. Branchless Diamond `Recur` if-conversion (AArch64 `CSEL` / `FCSEL`):
            // Eliminates random loop-body branch mispredictions (e.g. pointcloud crop, tx dispatch)
            // while remaining 100% strict IEEE-754 bit-exact!
            if !ctx.has_control_edges
                && let Some((hdr_lbl, loop_vars)) = ctx.loops.last().cloned()
                && let Some(plan) = match_if_conv_recur(f, stmts, idx, &ctx.use_counts, &loop_vars)
            {
                self.emit_if_conv_recur(f, ctx, &plan, &loop_vars, hdr_lbl);
                return;
            }
            // 2c. Branchless Value-producing `If` if-conversion (AArch64 `CSEL` / `FCSEL`):
            // Eliminates branch mispredictions in pure value selects (e.g. `abs`, `fee` tier dispatch).
            if !ctx.has_control_edges
                && let Some(val_if) = match_if_conv_value(f, stmts, idx, &ctx.use_counts)
            {
                let saved_ft = ctx.fallthrough_loop_lbl.take();
                self.emit_if_conv_value(f, ctx, &val_if);
                ctx.fallthrough_loop_lbl = saved_ft;
                idx += 2;
                continue;
            }
            // 2d. Fused compare-and-branch: `let c = a <cmp> b; if c { then } else { else_ }`
            // when `c` is single-use: emits `cmp/fcmp + b.!cond else_lbl` directly!
            if idx + 1 < stmts.len()
                && !stmt_has_control_edges(&f.stmts[stmts[idx]])
                && let Stmt::Let {
                    dst: Some(cond_var),
                    value: Value::Prim { op, ty, args },
                    on_suspend: None,
                    ..
                } = &f.stmts[stmts[idx]]
                && matches!(
                    op,
                    PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge
                )
                && *ty != PrimTy::String
                && ctx.use_counts.get(cond_var).copied().unwrap_or(0) == 1
                && let Stmt::If {
                    dst: if_dst,
                    cond: Operand::Var(if_var),
                    then,
                    else_,
                } = &f.stmts[stmts[idx + 1]]
                && if_var == cond_var
            {
                let else_lbl = self.buf.new_label();
                let end_lbl = self.buf.new_label();
                let is_tail_if = stmts[idx + 2..].is_empty();
                let saved_ft = ctx.fallthrough_loop_lbl.take();
                let cond = self.emit_cmp_flags(ctx, *op, *ty, args);
                self.buf.b_cond(cond.invert(), else_lbl);
                self.emit_seq(f, ctx, *then, *if_dst);
                self.buf.b(end_lbl);
                self.buf.bind(else_lbl);
                if is_tail_if {
                    ctx.fallthrough_loop_lbl = saved_ft;
                }
                self.emit_seq(f, ctx, *else_, *if_dst);
                ctx.fallthrough_loop_lbl = if is_tail_if { None } else { saved_ft };
                self.buf.bind(end_lbl);
                idx += 2;
                continue;
            }
            let is_last_eff = idx + 1 == stmts.len();
            if !is_last_eff {
                let saved_ft = ctx.fallthrough_loop_lbl.take();
                self.emit_stmt(f, ctx, stmts[idx]);
                ctx.fallthrough_loop_lbl = saved_ft;
            } else {
                self.emit_stmt(f, ctx, stmts[idx]);
            }
            idx += 1;
        }
    }

    fn emit_if_conv_value(&mut self, f: &Function, ctx: &mut FnCtx, val_if: &IfConvValue) {
        // 1. Speculatively evaluate `then` and store its yielded result directly into `val_if.dst`.
        self.emit_seq(f, ctx, val_if.then, Some(val_if.dst));
        // 2. Speculatively evaluate `else_` statements (without overwriting `val_if.dst`).
        self.emit_seq_stmts(f, ctx, val_if.else_);
        // 3. Stage `else_yield` into `d2` (F64) or `x11` (GPR), untouched by `emit_cmp_flags`.
        if f.vars[val_if.dst].repr == Repr::F64 {
            let e_d = self.f64_operand(ctx, &val_if.else_yield, 2);
            if e_d != 2 {
                self.buf.fmov_d(2, e_d);
            }
            let cond = self.emit_cmp_flags(ctx, val_if.cmp_op, val_if.cmp_ty, &val_if.cmp_args);
            let t_d = self.f64_operand(ctx, &Operand::Var(val_if.dst), 0);
            let out_d = Self::f64_dst(ctx, Some(val_if.dst), 0);
            self.buf.fcsel_d(out_d, t_d, 2, cond);
            self.finish_f64_dst(ctx, Some(val_if.dst), out_d);
        } else {
            self.load_operand(ctx, &val_if.else_yield, 11);
            let cond = self.emit_cmp_flags(ctx, val_if.cmp_op, val_if.cmp_ty, &val_if.cmp_args);
            let t_r = self.gpr_operand(ctx, &Operand::Var(val_if.dst), 9);
            let out_r = Self::gpr_dst(ctx, Some(val_if.dst), 9);
            self.buf.csel(true, out_r, t_r, 11, cond);
            self.finish_gpr_dst(ctx, Some(val_if.dst), out_r);
        }
    }

    fn emit_if_conv_recur_eval_stmts(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        node: &IfConvRecur,
        skipped: &FxHashSet<emela_lir::StmtId>,
    ) {
        match node {
            IfConvRecur::Leaf { stmts, .. } => {
                if skipped.is_empty() {
                    self.emit_stmt_slice(f, ctx, stmts);
                } else {
                    let filtered: Vec<emela_lir::StmtId> = stmts
                        .iter()
                        .copied()
                        .filter(|s| !skipped.contains(s))
                        .collect();
                    self.emit_stmt_slice(f, ctx, &filtered);
                }
            }
            IfConvRecur::Branch {
                prefix_stmts,
                then,
                else_,
                ..
            } => {
                if !prefix_stmts.is_empty() {
                    self.emit_stmt_slice(f, ctx, prefix_stmts);
                }
                self.emit_if_conv_recur_eval_stmts(f, ctx, then, skipped);
                self.emit_if_conv_recur_eval_stmts(f, ctx, else_, skipped);
            }
        }
    }

    /// Loads an `IfConvRecur` leaf operand, materializing any deferred `I32` `Add`/`Sub` directly
    /// into `fallback` without modifying NZCV flags (safe inside Depth-1 and Depth-2 `CSEL` chains!).
    fn eval_recur_leaf_gpr_a64(
        &mut self,
        ctx: &FnCtx,
        op: &Operand,
        plan: &IfConvRecurPlan,
        fallback: u32,
        aux: u32,
    ) -> u32 {
        if let Operand::Var(v) = op
            && let Some((prim_op, a, b)) = plan.deferred_ops.get(v)
        {
            match prim_op {
                PrimOp::Add => {
                    if let Some(k) = imm12_const(b) {
                        let ra = self.gpr_operand(ctx, a, fallback);
                        self.buf.add_imm(false, fallback, ra, k);
                    } else if let Some(k) = imm12_const(a) {
                        let rb = self.gpr_operand(ctx, b, fallback);
                        self.buf.add_imm(false, fallback, rb, k);
                    } else {
                        let ra = self.gpr_operand(ctx, a, fallback);
                        let rb = self.gpr_operand(ctx, b, aux);
                        self.buf.add_reg(false, fallback, ra, rb);
                    }
                    return fallback;
                }
                PrimOp::Sub => {
                    if let Some(k) = imm12_const(b) {
                        let ra = self.gpr_operand(ctx, a, fallback);
                        self.buf.sub_imm(false, fallback, ra, k);
                    } else {
                        let ra = self.gpr_operand(ctx, a, fallback);
                        let rb = self.gpr_operand(ctx, b, aux);
                        self.buf.sub_reg(false, fallback, ra, rb);
                    }
                    return fallback;
                }
                PrimOp::Mul
                | PrimOp::Div
                | PrimOp::Rem
                | PrimOp::Neg
                | PrimOp::Not
                | PrimOp::Eq
                | PrimOp::Ne
                | PrimOp::Lt
                | PrimOp::Le
                | PrimOp::Gt
                | PrimOp::Ge => unreachable!(),
            }
        }
        self.gpr_operand(ctx, op, fallback)
    }

    fn eval_recur_node_for_var_a64(
        &mut self,
        ctx: &FnCtx,
        plan: &IfConvRecurPlan,
        node: &IfConvRecur,
        k: usize,
        is_f64: bool,
        target_reg: u32,
    ) -> u32 {
        match node {
            IfConvRecur::Leaf { args, .. } => {
                if is_f64 {
                    self.f64_operand(ctx, &args[k], target_reg)
                } else {
                    self.eval_recur_leaf_gpr_a64(ctx, &args[k], plan, target_reg, 9)
                }
            }
            IfConvRecur::Branch {
                cmp_op,
                cmp_ty,
                cmp_args,
                then,
                else_,
                ..
            } => {
                // Fast-path when both subtrees yield the exact same operand for `lv[k]`.
                if let (IfConvRecur::Leaf { args: ta, .. }, IfConvRecur::Leaf { args: ea, .. }) =
                    (then.as_ref(), else_.as_ref())
                    && ta[k] == ea[k]
                {
                    return if is_f64 {
                        self.f64_operand(ctx, &ta[k], target_reg)
                    } else {
                        self.eval_recur_leaf_gpr_a64(ctx, &ta[k], plan, target_reg, 9)
                    };
                }
                let then_is_leaf = matches!(then.as_ref(), IfConvRecur::Leaf { .. });
                if is_f64 {
                    let (t_d, e_d) = if then_is_leaf {
                        let e_d = self.eval_recur_node_for_var_a64(ctx, plan, else_, k, true, 3);
                        let t_d = self.eval_recur_node_for_var_a64(ctx, plan, then, k, true, 2);
                        (t_d, e_d)
                    } else {
                        let t_d = self.eval_recur_node_for_var_a64(ctx, plan, then, k, true, 2);
                        let e_d = self.eval_recur_node_for_var_a64(ctx, plan, else_, k, true, 3);
                        (t_d, e_d)
                    };
                    let cond = self.emit_cmp_flags(ctx, *cmp_op, *cmp_ty, cmp_args);
                    self.buf.fcsel_d(target_reg, t_d, e_d, cond);
                    target_reg
                } else {
                    let (t_r, e_r) = if then_is_leaf {
                        let e_r = self.eval_recur_node_for_var_a64(ctx, plan, else_, k, false, 16);
                        let t_r = self.eval_recur_node_for_var_a64(ctx, plan, then, k, false, 11);
                        (t_r, e_r)
                    } else {
                        let t_r = self.eval_recur_node_for_var_a64(ctx, plan, then, k, false, 11);
                        let e_r = self.eval_recur_node_for_var_a64(ctx, plan, else_, k, false, 16);
                        (t_r, e_r)
                    };
                    let cond = self.emit_cmp_flags(ctx, *cmp_op, *cmp_ty, cmp_args);
                    self.buf.csel(true, target_reg, t_r, e_r, cond);
                    target_reg
                }
            }
        }
    }

    fn emit_if_conv_recur(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        plan: &IfConvRecurPlan,
        loop_vars: &[VarId],
        hdr_lbl: Label,
    ) {
        // 1. Speculatively execute all leaf statements (none clobber `loop_vars` or each other).
        self.emit_if_conv_recur_eval_stmts(f, ctx, &plan.tree, &plan.skipped_inc_stmts);

        // 2. Depth-1 fast path: emit `cmp`/`fcmp` ONCE and reuse NZCV flags across every `CSEL`/`FCSEL`!
        if let IfConvRecur::Branch {
            cmp_op,
            cmp_ty,
            cmp_args,
            then,
            else_,
            ..
        } = &plan.tree
            && let (IfConvRecur::Leaf { args: ta, .. }, IfConvRecur::Leaf { args: ea, .. }) =
                (then.as_ref(), else_.as_ref())
        {
            let cond = self.emit_cmp_flags(ctx, *cmp_op, *cmp_ty, cmp_args);
            for (k, &lv) in loop_vars.iter().enumerate() {
                if plan.common_inc_vars.contains(&k) {
                    continue;
                }
                if ta[k] == ea[k] {
                    if ta[k] != Operand::Var(lv) {
                        if f.vars[lv].repr == Repr::F64 {
                            let d = self.f64_operand(ctx, &ta[k], 0);
                            self.finish_f64_dst(ctx, Some(lv), d);
                        } else {
                            let r = self.eval_recur_leaf_gpr_a64(ctx, &ta[k], plan, 9, 10);
                            self.finish_gpr_dst(ctx, Some(lv), r);
                        }
                    }
                    continue;
                }
                if f.vars[lv].repr == Repr::F64 {
                    let t_d = self.f64_operand(ctx, &ta[k], 0);
                    let e_d = self.f64_operand(ctx, &ea[k], 1);
                    let out_d = Self::f64_dst(ctx, Some(lv), 0);
                    self.buf.fcsel_d(out_d, t_d, e_d, cond);
                    self.finish_f64_dst(ctx, Some(lv), out_d);
                } else {
                    let t_r = self.eval_recur_leaf_gpr_a64(ctx, &ta[k], plan, 9, 11);
                    let e_r = self.eval_recur_leaf_gpr_a64(ctx, &ea[k], plan, 10, 11);
                    let out_r = Self::gpr_dst(ctx, Some(lv), 9);
                    self.buf.csel(true, out_r, t_r, e_r, cond);
                    self.finish_gpr_dst(ctx, Some(lv), out_r);
                }
            }
        } else if let IfConvRecur::Branch {
            cmp_op: op1,
            cmp_ty: ty1,
            cmp_args: args1,
            then: then1,
            else_: else1,
            ..
        } = &plan.tree
            && let (
                IfConvRecur::Leaf { args: a_args, .. },
                IfConvRecur::Branch {
                    cmp_op: op2,
                    cmp_ty: ty2,
                    cmp_args: args2,
                    then: then2,
                    else_: else2,
                    ..
                },
            ) = (then1.as_ref(), else1.as_ref())
            && let (IfConvRecur::Leaf { args: b_args, .. }, IfConvRecur::Leaf { args: c_args, .. }) =
                (then2.as_ref(), else2.as_ref())
            && loop_vars.iter().all(|&lv| f.vars[lv].repr != Repr::F64)
        {
            // Fast Depth-2 `if c1 { A } else if c2 { B } else { C }` path:
            // Emits `cmp2` ONCE and `cmp1` ONCE! Any `lv[k]` where `A[k]` and `B[k]` compute
            // the same value (e.g. `ok`, `rej`, `fee_sum`) shares ONE `w12 = c1 || c2` select!
            let same_leaf_val = |x: &Operand, y: &Operand| -> bool {
                if x == y {
                    return true;
                }
                if let (Operand::Var(vx), Operand::Var(vy)) = (x, y)
                    && let (Some(dx), Some(dy)) =
                        (plan.deferred_ops.get(vx), plan.deferred_ops.get(vy))
                {
                    return dx == dy;
                }
                false
            };
            let mut ab_same_ks: Vec<usize> = Vec::new();
            let mut diff_ks: Vec<usize> = Vec::new();
            for (k, &lv) in loop_vars.iter().enumerate() {
                if plan.common_inc_vars.contains(&k) {
                    continue;
                }
                if same_leaf_val(&a_args[k], &b_args[k]) {
                    if same_leaf_val(&a_args[k], &c_args[k]) {
                        if a_args[k] != Operand::Var(lv) {
                            let r = self.eval_recur_leaf_gpr_a64(ctx, &a_args[k], plan, 9, 10);
                            self.finish_gpr_dst(ctx, Some(lv), r);
                        }
                    } else {
                        ab_same_ks.push(k);
                    }
                } else {
                    diff_ks.push(k);
                }
            }
            if diff_ks.len() <= 1 {
                // Single-pass: `cmp2` -> save `w12 = c2` + select `diff_ks[0]` into `x16`,
                // then `cmp1` -> save `w11 = c1` + select `diff_ks[0]` into `lv`,
                // then `orr w12, w11, w12; cmp w12, #0` -> select ALL `ab_same_ks` with 0 more `cmp`s!
                let cond2 = self.emit_cmp_flags(ctx, *op2, *ty2, args2);
                if !ab_same_ks.is_empty() {
                    self.buf.cset(12, cond2); // x12 is dead after leaf eval!
                }
                if let Some(&dk) = diff_ks.first() {
                    let br = self.eval_recur_leaf_gpr_a64(ctx, &b_args[dk], plan, 9, 11);
                    let cr = self.eval_recur_leaf_gpr_a64(ctx, &c_args[dk], plan, 10, 11);
                    self.buf.csel(true, 16, br, cr, cond2);
                }
                let cond1 = self.emit_cmp_flags(ctx, *op1, *ty1, args1);
                if !ab_same_ks.is_empty() {
                    self.buf.cset(11, cond1);
                }
                if let Some(&dk) = diff_ks.first() {
                    let lv = loop_vars[dk];
                    let ar = self.eval_recur_leaf_gpr_a64(ctx, &a_args[dk], plan, 9, 10);
                    let out_r = Self::gpr_dst(ctx, Some(lv), 9);
                    self.buf.csel(true, out_r, ar, 16, cond1);
                    self.finish_gpr_dst(ctx, Some(lv), out_r);
                }
                if !ab_same_ks.is_empty() {
                    self.buf.orr_reg(false, 12, 11, 12);
                    self.buf.cmp_imm(false, 12, 0);
                    for k in ab_same_ks {
                        let lv = loop_vars[k];
                        let ab_r = self.eval_recur_leaf_gpr_a64(ctx, &a_args[k], plan, 9, 11);
                        let c_r = self.eval_recur_leaf_gpr_a64(ctx, &c_args[k], plan, 10, 11);
                        let out_r = Self::gpr_dst(ctx, Some(lv), 9);
                        self.buf.csel(true, out_r, ab_r, c_r, Cond::Ne);
                        self.finish_gpr_dst(ctx, Some(lv), out_r);
                    }
                }
            } else {
                for (k, &lv) in loop_vars.iter().enumerate() {
                    if plan.common_inc_vars.contains(&k) {
                        continue;
                    }
                    let out_r = Self::gpr_dst(ctx, Some(lv), 9);
                    let res_r =
                        self.eval_recur_node_for_var_a64(ctx, plan, &plan.tree, k, false, out_r);
                    self.finish_gpr_dst(ctx, Some(lv), res_r);
                }
            }
        } else {
            // General Depth-2+ tree: select each `lv[k]` via recursive `CSEL`/`FCSEL` (zero branches!).
            for (k, &lv) in loop_vars.iter().enumerate() {
                if plan.common_inc_vars.contains(&k) {
                    continue;
                }
                let is_f64 = f.vars[lv].repr == Repr::F64;
                if is_f64 {
                    let out_d = Self::f64_dst(ctx, Some(lv), 0);
                    let res_d =
                        self.eval_recur_node_for_var_a64(ctx, plan, &plan.tree, k, true, out_d);
                    self.finish_f64_dst(ctx, Some(lv), res_d);
                } else {
                    let out_r = Self::gpr_dst(ctx, Some(lv), 9);
                    let res_r =
                        self.eval_recur_node_for_var_a64(ctx, plan, &plan.tree, k, false, out_r);
                    self.finish_gpr_dst(ctx, Some(lv), res_r);
                }
            }
        }

        // 3. Apply common `lv[k] += 1` increments once (after all leaves read the old `lv[k]`).
        for &k in &plan.common_inc_vars {
            let lv = loop_vars[k];
            let cur = self.gpr_operand(ctx, &Operand::Var(lv), 9);
            let out = Self::gpr_dst(ctx, Some(lv), 9);
            self.buf.add_imm(false, out, cur, 1);
            self.finish_gpr_dst(ctx, Some(lv), out);
        }

        if ctx.fallthrough_loop_lbl != Some(hdr_lbl) {
            self.buf.b(hdr_lbl);
        }
    }

    /// Commits `Term::Recur` arguments into `loop_vars` via a zero-stack parallel-move
    /// sequentializer (topological peel for acyclic DAGs + `x10`/`d1` cycle breaker for swaps/cycles).
    fn emit_recur_assigns(
        &mut self,
        f: &Function,
        ctx: &FnCtx,
        loop_vars: &[VarId],
        args: &[Operand],
    ) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum MoveLoc {
            Gpr(u32),
            Fpr(u32),
            Slot(i32),
        }
        #[derive(Clone, Copy)]
        enum MoveSrc<'a> {
            Loc(MoveLoc),
            Const(&'a Operand),
            CycleGpr, // held in x10 (never allocated in ctx.gprs, never clobbered by x9/x17)
            CycleFpr, // held in d1 (never allocated in ctx.fprs, never clobbered by d0)
        }
        let var_loc = |v: VarId| -> MoveLoc {
            if let Some(&r) = ctx.gprs.get(&v) {
                MoveLoc::Gpr(r)
            } else if let Some(&d) = ctx.fprs.get(&v) {
                MoveLoc::Fpr(d)
            } else {
                MoveLoc::Slot(ctx.slots[&v])
            }
        };
        let load_slot = |buf: &mut AArch64Buf, off: i32, reg: u32| {
            if off <= 256 {
                buf.ldur64(reg, 29, -off);
            } else {
                buf.load_imm64(17, off as u64);
                buf.sub_reg(true, 17, 29, 17);
                buf.ldr_uoff64(reg, 17, 0);
            }
        };
        let store_slot = |buf: &mut AArch64Buf, reg: u32, off: i32| {
            if off <= 256 {
                buf.stur64(reg, 29, -off);
            } else {
                buf.load_imm64(17, off as u64);
                buf.sub_reg(true, 17, 29, 17);
                buf.str_uoff64(reg, 17, 0);
            }
        };

        let mut pending: Vec<(MoveSrc<'_>, MoveLoc, bool)> = Vec::with_capacity(args.len());
        for (op, &lv) in args.iter().zip(loop_vars.iter()) {
            let dst = var_loc(lv);
            let is_f64 = f.vars[lv].repr == Repr::F64;
            let src = match op {
                Operand::Var(v) => {
                    let sl = var_loc(*v);
                    if sl == dst {
                        continue;
                    }
                    MoveSrc::Loc(sl)
                }
                Operand::Const(_) => MoveSrc::Const(op),
            };
            pending.push((src, dst, is_f64));
        }

        while !pending.is_empty() {
            let ready = pending.iter().enumerate().position(|(i, (_, dst, _))| {
                !pending
                    .iter()
                    .enumerate()
                    .any(|(j, (src, _, _))| j != i && matches!(src, MoveSrc::Loc(sl) if sl == dst))
            });
            if let Some(idx) = ready {
                let (src, dst, _is_f64) = pending.remove(idx);
                match (src, dst) {
                    (MoveSrc::Loc(MoveLoc::Gpr(_)) | MoveSrc::CycleGpr, dst_loc) => {
                        let sr = if matches!(src, MoveSrc::CycleGpr) {
                            10
                        } else if let MoveSrc::Loc(MoveLoc::Gpr(r)) = src {
                            r
                        } else {
                            unreachable!()
                        };
                        match dst_loc {
                            MoveLoc::Gpr(dr) => {
                                if dr != sr {
                                    self.buf.mov_reg(dr, sr);
                                }
                            }
                            MoveLoc::Fpr(dd) => self.buf.fmov_d_from_x(dd, sr),
                            MoveLoc::Slot(off) => store_slot(&mut self.buf, sr, off),
                        }
                    }
                    (MoveSrc::Loc(MoveLoc::Fpr(_)) | MoveSrc::CycleFpr, dst_loc) => {
                        let sd = if matches!(src, MoveSrc::CycleFpr) {
                            1
                        } else if let MoveSrc::Loc(MoveLoc::Fpr(d)) = src {
                            d
                        } else {
                            unreachable!()
                        };
                        match dst_loc {
                            MoveLoc::Fpr(dd) => {
                                if dd != sd {
                                    self.buf.fmov_d(dd, sd);
                                }
                            }
                            MoveLoc::Gpr(dr) => self.buf.fmov_x_from_d(dr, sd),
                            MoveLoc::Slot(off) => {
                                self.buf.fmov_x_from_d(9, sd);
                                store_slot(&mut self.buf, 9, off);
                            }
                        }
                    }
                    (MoveSrc::Loc(MoveLoc::Slot(soff)), dst_loc) => match dst_loc {
                        MoveLoc::Gpr(dr) => load_slot(&mut self.buf, soff, dr),
                        MoveLoc::Fpr(dd) => {
                            load_slot(&mut self.buf, soff, 9);
                            self.buf.fmov_d_from_x(dd, 9);
                        }
                        MoveLoc::Slot(doff) => {
                            load_slot(&mut self.buf, soff, 9);
                            store_slot(&mut self.buf, 9, doff);
                        }
                    },
                    (MoveSrc::Const(op), dst_loc) => match dst_loc {
                        MoveLoc::Fpr(dd) => {
                            let d = self.f64_operand(ctx, op, dd);
                            if d != dd {
                                self.buf.fmov_d(dd, d);
                            }
                        }
                        MoveLoc::Gpr(dr) => self.load_operand(ctx, op, dr),
                        MoveLoc::Slot(doff) => {
                            self.load_operand(ctx, op, 9);
                            store_slot(&mut self.buf, 9, doff);
                        }
                    },
                }
            } else {
                let (_, cycle_dst, _) = pending[0];
                let replacement = match cycle_dst {
                    MoveLoc::Fpr(sd) => {
                        self.buf.fmov_d(1, sd);
                        MoveSrc::CycleFpr
                    }
                    MoveLoc::Gpr(sr) => {
                        self.buf.mov_reg(10, sr);
                        MoveSrc::CycleGpr
                    }
                    MoveLoc::Slot(soff) => {
                        load_slot(&mut self.buf, soff, 10);
                        MoveSrc::CycleGpr
                    }
                };
                for (src, _, _) in &mut pending {
                    if matches!(src, MoveSrc::Loc(sl) if *sl == cycle_dst) {
                        *src = match replacement {
                            MoveSrc::CycleFpr => MoveSrc::CycleFpr,
                            MoveSrc::CycleGpr => MoveSrc::CycleGpr,
                            MoveSrc::Loc(_) | MoveSrc::Const(_) => unreachable!(),
                        };
                    }
                }
            }
        }
    }

    fn emit_term(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        seq_id: SeqId,
        yield_dst: Option<VarId>,
    ) {
        let seq = &f.seqs[seq_id];
        match &seq.term {
            Term::Yield(val) => {
                if let (Some(dst), Some(op)) = (yield_dst, val) {
                    if ctx.fprs.contains_key(&dst) {
                        let d_src = self.f64_operand(ctx, op, 0);
                        self.finish_f64_dst(ctx, Some(dst), d_src);
                    } else {
                        let d_reg = Self::gpr_dst(ctx, Some(dst), 9);
                        let r = self.gpr_operand(ctx, op, d_reg);
                        self.finish_gpr_dst(ctx, Some(dst), r);
                    }
                }
            }
            Term::Return(val) => {
                if let Some(op) = val {
                    self.load_operand(ctx, op, 0);
                } else {
                    self.buf.movz(0, 0, 0);
                }
                self.buf.b(ctx.epilogue);
            }
            Term::Break { label, value } => {
                if let Some(&(exit_lbl, dst_opt)) = ctx.blocks.get(label) {
                    if let (Some(dst), Some(op)) = (dst_opt, value) {
                        if ctx.fprs.contains_key(&dst) {
                            let d_src = self.f64_operand(ctx, op, 0);
                            self.finish_f64_dst(ctx, Some(dst), d_src);
                        } else {
                            let r = self.gpr_operand(ctx, op, 9);
                            self.finish_gpr_dst(ctx, Some(dst), r);
                        }
                    }
                    self.buf.b(exit_lbl);
                } else {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Internal,
                        format!("unknown break label in `{}`", f.name),
                    ));
                }
            }
            Term::Recur(args) => {
                if let Some((hdr_lbl, loop_vars)) = ctx.loops.last().cloned() {
                    self.emit_recur_assigns(f, ctx, &loop_vars, args);
                    if ctx.fallthrough_loop_lbl != Some(hdr_lbl) {
                        self.buf.b(hdr_lbl);
                    }
                } else {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Internal,
                        format!("`recur` outside loop in `{}`", f.name),
                    ));
                }
            }
            Term::Unwind | Term::Fail(_) => self.emit_m7_term(f, ctx, &seq.term),
            Term::Unreachable => {
                self.buf.movz(0, 101, 0);
                self.buf.bl(self.exit_helper);
            }
            Term::Defect(op, _) => {
                self.load_operand(ctx, op, 0);
                self.buf.b(self.defect_str_helper);
            }
        }
    }

    pub(super) fn emit_seq(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        seq_id: SeqId,
        yield_dst: Option<VarId>,
    ) {
        // Only preserve `fallthrough_loop_lbl` across `emit_seq_stmts` when `emit_term` emits
        // zero instructions; otherwise a trailing `Term::Unreachable` / `Term::Unwind` / etc.
        // sits between `emit_seq_stmts` and the loop header, so inner `Recur` / `IfConvRecur`
        // MUST emit an explicit branch rather than falling into the terminator.
        let term_emits_nothing = matches!(f.seqs[seq_id].term, Term::Yield(None))
            || (matches!(f.seqs[seq_id].term, Term::Yield(_)) && yield_dst.is_none());
        let saved_ft = if term_emits_nothing {
            None
        } else {
            ctx.fallthrough_loop_lbl.take()
        };
        self.emit_seq_stmts(f, ctx, seq_id);
        if saved_ft.is_some() {
            ctx.fallthrough_loop_lbl = saved_ft;
        }
        self.emit_term(f, ctx, seq_id, yield_dst);
        ctx.fallthrough_loop_lbl = None;
    }

    fn emit_stmt(&mut self, f: &Function, ctx: &mut FnCtx, sid: emela_lir::StmtId) {
        let stmt = &f.stmts[sid];
        match stmt {
            Stmt::Let {
                dst,
                value,
                on_defect,
                on_suspend,
            } => {
                let reuse_var = f.reuse.get(&sid).copied();
                self.emit_m7_stmt_let(
                    f,
                    ctx,
                    sid,
                    *dst,
                    value,
                    *on_defect,
                    on_suspend.as_ref(),
                    reuse_var,
                );
            }
            Stmt::If {
                dst,
                cond,
                then,
                else_,
            } => {
                let else_lbl = self.buf.new_label();
                let end_lbl = self.buf.new_label();
                let saved_ft = ctx.fallthrough_loop_lbl.take();
                let cr = self.gpr_operand(ctx, cond, 9);
                self.buf.cbz(false, cr, else_lbl);
                self.emit_seq(f, ctx, *then, *dst);
                self.buf.b(end_lbl);
                self.buf.bind(else_lbl);
                ctx.fallthrough_loop_lbl = saved_ft;
                self.emit_seq(f, ctx, *else_, *dst);
                ctx.fallthrough_loop_lbl = None;
                self.buf.bind(end_lbl);
            }
            Stmt::Switch {
                dst,
                on,
                cases,
                default,
            } => {
                let (scrut_var, is64) = match *on {
                    SwitchOn::Tag(v) => (v, false),
                    SwitchOn::Lit(v) => (v, f.vars[v].repr == Repr::I64),
                };
                let end_lbl = self.buf.new_label();
                let mut case_labels = Vec::with_capacity(cases.len());
                for _ in cases {
                    case_labels.push(self.buf.new_label());
                }
                let default_lbl = self.buf.new_label();

                self.load_var(ctx, scrut_var, 9);
                if matches!(*on, SwitchOn::Tag(_)) && f.vars[scrut_var].repr == Repr::Ref {
                    // Heap enum object: word 0 stores the variant tag.
                    self.buf.ldr_uoff64(9, 9, 0);
                }
                for (case, &lbl) in cases.iter().zip(&case_labels) {
                    for key in &case.keys {
                        let key_val: u64 = match key {
                            CaseKey::Variant(idx) => *idx as u64,
                            CaseKey::Lit(Const::Int(i)) => (*i as i64) as u64,
                            CaseKey::Lit(Const::Int64(i)) => *i as u64,
                            CaseKey::Lit(Const::Bool(b)) => u64::from(*b),
                            CaseKey::Lit(Const::Float(_) | Const::String(_) | Const::Unit) => {
                                self.errors.push(AsmError::new(
                                    AsmErrorKind::Unsupported,
                                    format!("unsupported switch key in `{}`", f.name),
                                ));
                                return;
                            }
                        };
                        self.buf.load_imm64(10, key_val);
                        self.buf.cmp_reg(is64, 9, 10);
                        self.buf.b_cond(Cond::Eq, lbl);
                    }
                }
                self.buf.b(default_lbl);

                let saved_ft = ctx.fallthrough_loop_lbl.take();
                for (case, &lbl) in cases.iter().zip(&case_labels) {
                    self.buf.bind(lbl);
                    self.emit_seq(f, ctx, case.body, *dst);
                    self.buf.b(end_lbl);
                }
                self.buf.bind(default_lbl);
                if let Some(def_seq) = default {
                    ctx.fallthrough_loop_lbl = saved_ft;
                    self.emit_seq(f, ctx, *def_seq, *dst);
                    ctx.fallthrough_loop_lbl = None;
                }
                self.buf.bind(end_lbl);
            }
            Stmt::Loop {
                dst,
                vars,
                inits,
                body,
            } => {
                let saved_loop_ft = ctx.fallthrough_loop_lbl.take();
                for (&v, init) in vars.iter().zip(inits) {
                    if f.vars[v].repr == Repr::F64 {
                        let d = self.f64_operand(ctx, init, 0);
                        self.finish_f64_dst(ctx, Some(v), d);
                    } else if let Some(&dst_r) = ctx.gprs.get(&v) {
                        self.load_operand(ctx, init, dst_r);
                    } else {
                        let r = self.gpr_operand(ctx, init, 9);
                        self.store_var(ctx, v, r);
                    }
                }
                if let Some(fb) = ctx.fused_builder.clone()
                    && fb.loop_body == *body
                {
                    // Allocate `(max(0, limit) + 1) * 8` array once and write `[len = n]` into `acc`!
                    self.load_operand(ctx, &fb.limit, 9);
                    self.buf.sxtw(9, 9);
                    self.buf.cmp_imm(true, 9, 0);
                    self.buf.csel(true, 9, 31, 9, Cond::Lt); // x9 = max(0, limit) (x31=XZR!)
                    self.buf.add_imm64(0, 9, 1);
                    self.buf.lsl_imm64(0, 0, 3);
                    self.buf
                        .load_imm64(1, if fb.elem_is_ref { DESC_REF_ARRAY } else { 0 });
                    self.buf.bl(self.alloc_rc_helper);
                    self.load_operand(ctx, &fb.limit, 9);
                    self.buf.sxtw(9, 9);
                    self.buf.cmp_imm(true, 9, 0);
                    self.buf.csel(true, 9, 31, 9, Cond::Lt);
                    self.buf.str_uoff64(9, 0, 0); // arr.len = max(0, limit)
                    self.store_var(ctx, fb.acc, 0);
                }
                if !seq_has_control_edges(f, *body)
                    && let Some(gl) = match_guarded_array_loop(f, vars, *body, &ctx.use_counts)
                {
                    let exit_lbl = self.buf.new_label();
                    let slow_lbl = self.buf.new_label();
                    let fast4_lbl = self.buf.new_label();
                    let fast1_lbl = self.buf.new_label();
                    let done_lbl = self.buf.new_label();

                    // Initial loop entry guard: jump straight to exit if 0 iterations.
                    let entry_cond = self.emit_cmp_flags(ctx, gl.cmp_op, gl.cmp_ty, &gl.cmp_args);
                    let continue_cond = if gl.continue_on_true {
                        entry_cond
                    } else {
                        entry_cond.invert()
                    };
                    self.buf.b_cond(continue_cond.invert(), exit_lbl);

                    // Hoisted bounds check: `iv >= 0` and `limit <= arr.len` for all guarded arrays.
                    let iv_r = self.gpr_operand(ctx, &Operand::Var(gl.iv), 9);
                    self.buf.cmp_imm(false, iv_r, 0);
                    self.buf.b_cond(Cond::Lt, slow_lbl);
                    let lim_r = self.gpr_operand(ctx, &gl.limit, 11);
                    self.buf.sxtw(11, lim_r);
                    for &arr in &gl.hoisted_arrays {
                        let arr_r = self.gpr_operand(ctx, &Operand::Var(arr), 9);
                        self.buf.ldr_uoff64(10, arr_r, 0); // arr.len
                        self.buf.cmp_reg(true, 11, 10);
                        self.buf.b_cond(Cond::Gt, slow_lbl);
                    }

                    // Normalize pinned `iv` to clean 64-bit unsigned (`0 <= x_iv < 2^31`) once;
                    // every `add w_iv, w_iv, #1` keeps the upper 32 bits zeroed!
                    if let Some(&piv) = ctx.gprs.get(&gl.iv) {
                        self.buf.sxtw(piv, piv);
                    }
                    // Bias pinned hoisted array pointers by `+8` (data start) when only read by
                    // indexed loads in `fast_stmts`, eliminating `add x10, x_iv, #1` on every load!
                    let biased: Vec<VarId> = gl
                        .hoisted_arrays
                        .iter()
                        .copied()
                        .filter(|&arr| {
                            ctx.gprs.contains_key(&arr)
                                && !gl.recur_args.contains(&Operand::Var(arr))
                                && stmts_only_index_array(f, &gl.fast_stmts, arr, gl.iv)
                        })
                        .collect();
                    for &arr in &biased {
                        let r = ctx.gprs[&arr];
                        self.buf.add_imm64(r, r, 8);
                    }
                    let neon_dot =
                        match_f64_dot_loop(f, vars, &gl, &biased).and_then(|(xs, ys, acc)| {
                            let xs_r = *ctx.gprs.get(&xs)?;
                            let ys_r = *ctx.gprs.get(&ys)?;
                            let iv_r = *ctx.gprs.get(&gl.iv)?;
                            let acc_d = *ctx.fprs.get(&acc)?;
                            // Ensure NEON scratch (`q0..q7`, `d16`, `d17`) and GPR ptr scratch (`x12`, `x13`)
                            // are disjoint from `acc_d` and live pinned regs (`xs_r`, `ys_r`, `iv_r`).
                            if acc_d <= 7 || acc_d == 16 || acc_d == 17 {
                                return None;
                            }
                            if [xs_r, ys_r, iv_r]
                                .iter()
                                .any(|&r| r == 12 || r == 13 || r == 16)
                            {
                                return None;
                            }
                            Some((xs_r, ys_r, iv_r, acc_d))
                        });

                    // Unroll 8x for compact inner bodies (like `dot` / `sum_arr`, matching clang -O3),
                    // or 4x for larger bodies (like `pc_voxel_hash`).
                    let unroll_n: u32 = if neon_dot.is_some() || gl.fast_stmts.len() <= 8 {
                        8
                    } else {
                        4
                    };
                    let lim_r = self.gpr_operand(ctx, &gl.limit, 10);
                    self.buf.sub_imm(false, 16, lim_r, unroll_n - 1);

                    let prev_iv = ctx.in_bounds_iv.replace(gl.iv);
                    let prev_arrays =
                        std::mem::replace(&mut ctx.in_bounds_arrays, gl.hoisted_arrays);
                    let prev_biased = std::mem::replace(&mut ctx.biased_arrays, biased.clone());
                    let fast_exit_lbl = self.buf.new_label();

                    let iv_r = self.gpr_operand(ctx, &Operand::Var(gl.iv), 9);
                    self.buf.cmp_reg(false, iv_r, 16);
                    self.buf.b_cond(Cond::Ge, fast1_lbl);

                    // Fast unrolled bounds-check-free loop (strict left-to-right IEEE-754 order!).
                    if let Some((xs_r, ys_r, iv_r, acc_d)) = neon_dot {
                        self.buf.add_reg_lsl(true, 12, xs_r, iv_r, 3);
                        self.buf.add_reg_lsl(true, 13, ys_r, iv_r, 3);
                        self.buf.bind(fast4_lbl);
                        self.buf.ldp_q_off(0, 1, 12, 0);
                        self.buf.ldp_q_off(2, 3, 12, 32);
                        self.buf.ldp_q_off(4, 5, 13, 0);
                        self.buf.ldp_q_off(6, 7, 13, 32);
                        self.buf.fmul_2d(0, 0, 4);
                        self.buf.fmul_2d(1, 1, 5);
                        self.buf.fmul_2d(2, 2, 6);
                        self.buf.fmul_2d(3, 3, 7);
                        self.buf.fadd_d(acc_d, acc_d, 0);
                        self.buf.dup_d_from_v1(16, 0);
                        self.buf.fadd_d(acc_d, acc_d, 16);
                        self.buf.fadd_d(acc_d, acc_d, 1);
                        self.buf.dup_d_from_v1(17, 1);
                        self.buf.fadd_d(acc_d, acc_d, 17);
                        self.buf.fadd_d(acc_d, acc_d, 2);
                        self.buf.dup_d_from_v1(16, 2);
                        self.buf.fadd_d(acc_d, acc_d, 16);
                        self.buf.fadd_d(acc_d, acc_d, 3);
                        self.buf.dup_d_from_v1(17, 3);
                        self.buf.fadd_d(acc_d, acc_d, 17);
                        self.buf.add_imm64(12, 12, 64);
                        self.buf.add_imm64(13, 13, 64);
                        self.buf.add_imm(false, iv_r, iv_r, 8);
                        self.buf.cmp_reg(false, iv_r, 16);
                        self.buf.b_cond(Cond::Lt, fast4_lbl);
                    } else {
                        self.buf.bind(fast4_lbl);
                        for _ in 0..unroll_n {
                            self.emit_stmt_slice(f, ctx, &gl.fast_stmts);
                            self.emit_recur_assigns(f, ctx, vars, &gl.recur_args);
                        }
                        let iv_r = self.gpr_operand(ctx, &Operand::Var(gl.iv), 9);
                        self.buf.cmp_reg(false, iv_r, 16);
                        self.buf.b_cond(Cond::Lt, fast4_lbl);
                    }

                    // Scalar cleanup for 0..3 remaining elements.
                    self.buf.bind(fast1_lbl);
                    let iv_r = self.gpr_operand(ctx, &Operand::Var(gl.iv), 9);
                    let lim_r = self.gpr_operand(ctx, &gl.limit, 10);
                    self.buf.cmp_reg(false, iv_r, lim_r);
                    self.buf.b_cond(Cond::Ge, fast_exit_lbl);
                    let fast1_body = self.buf.new_label();
                    self.buf.bind(fast1_body);
                    self.emit_stmt_slice(f, ctx, &gl.fast_stmts);
                    self.emit_recur_assigns(f, ctx, vars, &gl.recur_args);
                    let iv_r = self.gpr_operand(ctx, &Operand::Var(gl.iv), 9);
                    let lim_r = self.gpr_operand(ctx, &gl.limit, 10);
                    self.buf.cmp_reg(false, iv_r, lim_r);
                    self.buf.b_cond(Cond::Lt, fast1_body);
                    self.buf.bind(fast_exit_lbl);
                    for &arr in &biased {
                        let r = ctx.gprs[&arr];
                        self.buf.sub_imm64(r, r, 8);
                    }
                    self.buf.b(exit_lbl);

                    ctx.in_bounds_iv = prev_iv;
                    ctx.in_bounds_arrays = prev_arrays;
                    ctx.biased_arrays = prev_biased;

                    // General fallback loop when `iv < 0` or `limit > arr.len`.
                    self.buf.bind(slow_lbl);
                    if gl.has_nested_guards {
                        ctx.loops.push((slow_lbl, vars.clone()));
                        self.emit_seq(f, ctx, *body, *dst);
                        ctx.loops.pop();
                        self.buf.b(done_lbl);
                    } else {
                        self.emit_stmt_slice(f, ctx, &gl.fast_stmts);
                        self.emit_recur_assigns(f, ctx, vars, &gl.recur_args);
                        let slow_cond =
                            self.emit_cmp_flags(ctx, gl.cmp_op, gl.cmp_ty, &gl.cmp_args);
                        let slow_cont = if gl.continue_on_true {
                            slow_cond
                        } else {
                            slow_cond.invert()
                        };
                        self.buf.b_cond(slow_cont, slow_lbl);
                    }

                    self.buf.bind(exit_lbl);
                    self.emit_seq(f, ctx, gl.exit_seq, gl.if_dst);
                    self.emit_term(f, ctx, *body, *dst);
                    self.buf.bind(done_lbl);
                } else if !seq_has_control_edges(f, *body)
                    && let Some(cl) = match_canonical_loop(f, *body, &ctx.use_counts)
                {
                    let exit_lbl = self.buf.new_label();
                    // Initial loop entry guard: jump straight to exit if 0 iterations.
                    let entry_cond = self.emit_cmp_flags(ctx, cl.cmp_op, cl.cmp_ty, &cl.cmp_args);
                    let continue_cond = if cl.continue_on_true {
                        entry_cond
                    } else {
                        entry_cond.invert()
                    };
                    self.buf.b_cond(continue_cond.invert(), exit_lbl);

                    if let Some(ul) = match_unrollable_counted_loop(f, vars, &cl) {
                        // 4x-unrolled tight counted leaf loop (count-up or count-down).
                        let unroll4_lbl = self.buf.new_label();
                        let tail_lbl = self.buf.new_label();
                        match ul.dir {
                            UnrollDir::UpLt(limit) => {
                                let iv_r = self.gpr_operand(ctx, &Operand::Var(ul.iv), 9);
                                self.buf.cmp_imm(false, iv_r, 0);
                                self.buf.b_cond(Cond::Lt, tail_lbl);
                                let lim_r = self.gpr_operand(ctx, &limit, 10);
                                self.buf.sub_imm(false, 16, lim_r, 3);
                                let iv_r = self.gpr_operand(ctx, &Operand::Var(ul.iv), 9);
                                self.buf.cmp_reg(false, iv_r, 16);
                                self.buf.b_cond(Cond::Ge, tail_lbl);

                                self.buf.bind(unroll4_lbl);
                                for _ in 0..4 {
                                    self.emit_seq_stmts(f, ctx, cl.recur_seq);
                                    self.emit_recur_assigns(f, ctx, vars, &cl.recur_args);
                                }
                                let iv_r = self.gpr_operand(ctx, &Operand::Var(ul.iv), 9);
                                self.buf.cmp_reg(false, iv_r, 16);
                                self.buf.b_cond(Cond::Lt, unroll4_lbl);
                            }
                            UnrollDir::DownGt(limit_gt) => {
                                let thresh = limit_gt + 3;
                                let iv_r = self.gpr_operand(ctx, &Operand::Var(ul.iv), 9);
                                if (0..4096).contains(&thresh) {
                                    self.buf.cmp_imm(false, iv_r, thresh as u32);
                                } else {
                                    self.buf.load_imm64(16, (thresh as u32) as u64);
                                    self.buf.cmp_reg(false, iv_r, 16);
                                }
                                self.buf.b_cond(Cond::Le, tail_lbl);

                                self.buf.bind(unroll4_lbl);
                                for _ in 0..4 {
                                    self.emit_seq_stmts(f, ctx, cl.recur_seq);
                                    self.emit_recur_assigns(f, ctx, vars, &cl.recur_args);
                                }
                                let iv_r = self.gpr_operand(ctx, &Operand::Var(ul.iv), 9);
                                if (0..4096).contains(&thresh) {
                                    self.buf.cmp_imm(false, iv_r, thresh as u32);
                                } else {
                                    self.buf.cmp_reg(false, iv_r, 16);
                                }
                                self.buf.b_cond(Cond::Gt, unroll4_lbl);
                            }
                        }

                        self.buf.bind(tail_lbl);
                        let tail_cond =
                            self.emit_cmp_flags(ctx, cl.cmp_op, cl.cmp_ty, &cl.cmp_args);
                        let tail_cont = if cl.continue_on_true {
                            tail_cond
                        } else {
                            tail_cond.invert()
                        };
                        self.buf.b_cond(tail_cont.invert(), exit_lbl);
                        let tail_body = self.buf.new_label();
                        self.buf.bind(tail_body);
                        self.emit_seq_stmts(f, ctx, cl.recur_seq);
                        self.emit_recur_assigns(f, ctx, vars, &cl.recur_args);
                        let bot_cond = self.emit_cmp_flags(ctx, cl.cmp_op, cl.cmp_ty, &cl.cmp_args);
                        let bot_cont = if cl.continue_on_true {
                            bot_cond
                        } else {
                            bot_cond.invert()
                        };
                        self.buf.b_cond(bot_cont, tail_body);
                    } else {
                        // Bottom-tested general loop: 1 single branch per iteration!
                        let body_lbl = self.buf.new_label();
                        self.buf.bind(body_lbl);
                        self.emit_seq_stmts(f, ctx, cl.recur_seq);
                        self.emit_recur_assigns(f, ctx, vars, &cl.recur_args);
                        let bot_cond = self.emit_cmp_flags(ctx, cl.cmp_op, cl.cmp_ty, &cl.cmp_args);
                        let bot_cont = if cl.continue_on_true {
                            bot_cond
                        } else {
                            bot_cond.invert()
                        };
                        self.buf.b_cond(bot_cont, body_lbl);
                    }

                    self.buf.bind(exit_lbl);
                    self.emit_seq(f, ctx, cl.exit_seq, cl.if_dst);
                    self.emit_term(f, ctx, *body, *dst);
                } else if !seq_has_control_edges(f, *body)
                    && let Some(bl) = match_branching_array_loop(f, vars, *body, &ctx.use_counts)
                {
                    let exit_lbl = self.buf.new_label();
                    let slow_lbl = self.buf.new_label();
                    let fast_hdr = self.buf.new_label();
                    let done_lbl = self.buf.new_label();

                    let entry_cond = self.emit_cmp_flags(ctx, bl.cmp_op, bl.cmp_ty, &bl.cmp_args);
                    let continue_cond = if bl.continue_on_true {
                        entry_cond
                    } else {
                        entry_cond.invert()
                    };
                    self.buf.b_cond(continue_cond.invert(), exit_lbl);

                    let iv_r = self.gpr_operand(ctx, &Operand::Var(bl.iv), 9);
                    self.buf.cmp_imm(false, iv_r, 0);
                    self.buf.b_cond(Cond::Lt, slow_lbl);
                    let lim_r = self.gpr_operand(ctx, &bl.limit, 11);
                    self.buf.sxtw(11, lim_r);
                    for &arr in &bl.hoisted_arrays {
                        let arr_r = self.gpr_operand(ctx, &Operand::Var(arr), 9);
                        self.buf.ldr_uoff64(10, arr_r, 0);
                        self.buf.cmp_reg(true, 11, 10);
                        self.buf.b_cond(Cond::Gt, slow_lbl);
                    }

                    if let Some(&piv) = ctx.gprs.get(&bl.iv) {
                        self.buf.sxtw(piv, piv);
                    }
                    let biased: Vec<VarId> = bl
                        .hoisted_arrays
                        .iter()
                        .copied()
                        .filter(|&arr| {
                            ctx.gprs.contains_key(&arr)
                                && seq_only_index_array_no_escape(f, bl.cont_seq, arr, bl.iv)
                        })
                        .collect();
                    for &arr in &biased {
                        let r = ctx.gprs[&arr];
                        self.buf.add_imm64(r, r, 8);
                    }
                    let prev_iv = ctx.in_bounds_iv.replace(bl.iv);
                    let prev_arrays =
                        std::mem::replace(&mut ctx.in_bounds_arrays, bl.hoisted_arrays);
                    let prev_biased = std::mem::replace(&mut ctx.biased_arrays, biased.clone());

                    let prev_ft = ctx.fallthrough_loop_lbl.take();
                    // If `cont_seq` is straight-line stmts ending in a Depth-1 branchless `IfConvRecur`
                    // (e.g. `pc_transform_crop`), 2x-unroll it with zero internal branches!
                    let is_branchless_unrollable = {
                        let cseq = &f.seqs[bl.cont_seq];
                        matches!(cseq.term, Term::Unreachable | Term::Unwind)
                            && cseq.stmts.len() >= 2
                            && cseq.stmts[..cseq.stmts.len() - 2].iter().all(|&s| {
                                matches!(
                                    f.stmts[s],
                                    Stmt::Let {
                                        on_suspend: None,
                                        ..
                                    } | Stmt::Dup(_)
                                        | Stmt::Drop(_)
                                )
                            })
                            && match_if_conv_recur(
                                f,
                                &cseq.stmts,
                                cseq.stmts.len() - 2,
                                &ctx.use_counts,
                                vars,
                            )
                            .is_some_and(|p| {
                                matches!(
                                    &p.tree,
                                    IfConvRecur::Branch { then, else_, .. }
                                        if matches!(then.as_ref(), IfConvRecur::Leaf { .. })
                                            && matches!(else_.as_ref(), IfConvRecur::Leaf { .. })
                                )
                            })
                    };

                    if is_branchless_unrollable {
                        let fast1_lbl = self.buf.new_label();
                        let fast1_hdr = self.buf.new_label();
                        let fast_unbias = self.buf.new_label();
                        let lim_r = self.gpr_operand(ctx, &bl.limit, 10);
                        self.buf.sub_imm(false, 16, lim_r, 1);
                        let iv_r = self.gpr_operand(ctx, &Operand::Var(bl.iv), 9);
                        self.buf.cmp_reg(false, iv_r, 16);
                        self.buf.b_cond(Cond::Ge, fast1_lbl);

                        let loop_check = self.buf.new_label();
                        self.buf.bind(fast_hdr);
                        ctx.loops.push((loop_check, vars.clone()));
                        ctx.fallthrough_loop_lbl = Some(loop_check);
                        self.emit_seq_stmts(f, ctx, bl.cont_seq);
                        ctx.fallthrough_loop_lbl = Some(loop_check);
                        self.emit_seq_stmts(f, ctx, bl.cont_seq);
                        ctx.fallthrough_loop_lbl = None;
                        ctx.loops.pop();
                        self.buf.bind(loop_check);
                        let iv_r = self.gpr_operand(ctx, &Operand::Var(bl.iv), 9);
                        self.buf.cmp_reg(false, iv_r, 16);
                        self.buf.b_cond(Cond::Lt, fast_hdr);

                        self.buf.bind(fast1_lbl);
                        let iv_r = self.gpr_operand(ctx, &Operand::Var(bl.iv), 9);
                        let lim_r = self.gpr_operand(ctx, &bl.limit, 10);
                        self.buf.cmp_reg(false, iv_r, lim_r);
                        self.buf.b_cond(Cond::Ge, fast_unbias);
                        let loop_check1 = self.buf.new_label();
                        self.buf.bind(fast1_hdr);
                        ctx.loops.push((loop_check1, vars.clone()));
                        ctx.fallthrough_loop_lbl = Some(loop_check1);
                        self.emit_seq_stmts(f, ctx, bl.cont_seq);
                        ctx.fallthrough_loop_lbl = None;
                        ctx.loops.pop();
                        self.buf.bind(loop_check1);
                        let iv_r = self.gpr_operand(ctx, &Operand::Var(bl.iv), 9);
                        let lim_r = self.gpr_operand(ctx, &bl.limit, 10);
                        self.buf.cmp_reg(false, iv_r, lim_r);
                        self.buf.b_cond(Cond::Lt, fast1_hdr);
                        self.buf.bind(fast_unbias);
                        for &arr in &biased {
                            let r = ctx.gprs[&arr];
                            self.buf.sub_imm64(r, r, 8);
                        }
                        self.buf.b(exit_lbl);
                    } else {
                        self.buf.bind(fast_hdr);
                        let loop_check = self.buf.new_label();
                        ctx.loops.push((loop_check, vars.clone()));
                        if matches!(f.seqs[bl.cont_seq].term, Term::Unreachable | Term::Unwind) {
                            // Every path in `cont_seq` ends in `Recur` -> emit stmts only and bind
                            // `loop_check` directly below (zero dead `bl exit` / zero `b +4`!).
                            ctx.fallthrough_loop_lbl = Some(loop_check);
                            self.emit_seq_stmts(f, ctx, bl.cont_seq);
                            ctx.fallthrough_loop_lbl = None;
                        } else {
                            self.emit_seq(f, ctx, bl.cont_seq, bl.if_dst);
                            for &arr in &biased {
                                let r = ctx.gprs[&arr];
                                self.buf.sub_imm64(r, r, 8);
                            }
                            self.buf.b(done_lbl);
                        }
                        ctx.loops.pop();
                        self.buf.bind(loop_check);
                        let bot_cond = self.emit_cmp_flags(ctx, bl.cmp_op, bl.cmp_ty, &bl.cmp_args);
                        let bot_cont = if bl.continue_on_true {
                            bot_cond
                        } else {
                            bot_cond.invert()
                        };
                        self.buf.b_cond(bot_cont, fast_hdr);
                        for &arr in &biased {
                            let r = ctx.gprs[&arr];
                            self.buf.sub_imm64(r, r, 8);
                        }
                        self.buf.b(exit_lbl);
                    }
                    ctx.fallthrough_loop_lbl = prev_ft;

                    ctx.in_bounds_iv = prev_iv;
                    ctx.in_bounds_arrays = prev_arrays;
                    ctx.biased_arrays = prev_biased;

                    self.buf.bind(slow_lbl);
                    ctx.loops.push((slow_lbl, vars.clone()));
                    self.emit_seq(f, ctx, *body, *dst);
                    ctx.loops.pop();
                    self.buf.b(done_lbl);

                    self.buf.bind(exit_lbl);
                    self.emit_seq(f, ctx, bl.exit_seq, bl.if_dst);
                    self.emit_term(f, ctx, *body, *dst);
                    self.buf.bind(done_lbl);
                } else if !seq_has_control_edges(f, *body)
                    && let Some(bt) = match_branching_tail_loop(f, *body, &ctx.use_counts)
                {
                    let exit_lbl = self.buf.new_label();
                    let body_hdr = self.buf.new_label();
                    let loop_check = self.buf.new_label();
                    let entry_cond = self.emit_cmp_flags(ctx, bt.cmp_op, bt.cmp_ty, &bt.cmp_args);
                    let continue_cond = if bt.continue_on_true {
                        entry_cond
                    } else {
                        entry_cond.invert()
                    };
                    self.buf.b_cond(continue_cond.invert(), exit_lbl);

                    let prev_ft = ctx.fallthrough_loop_lbl.take();
                    self.buf.bind(body_hdr);
                    ctx.loops.push((loop_check, vars.clone()));
                    ctx.fallthrough_loop_lbl = Some(loop_check);
                    self.emit_seq_stmts(f, ctx, bt.cont_seq);
                    ctx.fallthrough_loop_lbl = prev_ft;
                    ctx.loops.pop();

                    self.buf.bind(loop_check);
                    let bot_cond = self.emit_cmp_flags(ctx, bt.cmp_op, bt.cmp_ty, &bt.cmp_args);
                    let bot_cont = if bt.continue_on_true {
                        bot_cond
                    } else {
                        bot_cond.invert()
                    };
                    self.buf.b_cond(bot_cont, body_hdr);

                    self.buf.bind(exit_lbl);
                    self.emit_seq(f, ctx, bt.exit_seq, bt.if_dst);
                    self.emit_term(f, ctx, *body, *dst);
                } else {
                    let hdr_lbl = self.buf.new_label();
                    self.buf.bind(hdr_lbl);
                    ctx.loops.push((hdr_lbl, vars.clone()));
                    self.emit_seq(f, ctx, *body, *dst);
                    ctx.loops.pop();
                }
                ctx.fallthrough_loop_lbl = saved_loop_ft;
            }
            Stmt::Block { dst, label, body } => {
                let exit_lbl = self.buf.new_label();
                ctx.blocks.insert(*label, (exit_lbl, *dst));
                self.emit_seq(f, ctx, *body, *dst);
                self.buf.bind(exit_lbl);
                ctx.blocks.remove(label);
            }
            Stmt::Dup(v) => {
                if f.vars[*v].repr == Repr::Ref {
                    let r = self.gpr_operand(ctx, &Operand::Var(*v), 9);
                    self.emit_inline_dup(r);
                }
            }
            Stmt::Drop(v) => {
                if f.vars[*v].repr == Repr::Ref {
                    let r = self.gpr_operand(ctx, &Operand::Var(*v), 9);
                    self.emit_inline_drop(r);
                }
            }
            Stmt::Protect { .. } => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Internal,
                    format!(
                        "unexpected Flow IR `Protect` in Heap IR function `{}`",
                        f.name
                    ),
                ));
            }
        }
    }

    pub(super) fn emit_value(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        dst: Option<VarId>,
        value: &Value,
        reuse_var: Option<VarId>,
    ) {
        match value {
            Value::Const(c) => {
                if let Some(d) = dst {
                    if ctx.fprs.contains_key(&d) {
                        let d_src = self.f64_operand(ctx, &Operand::Const(c.clone()), 0);
                        self.finish_f64_dst(ctx, Some(d), d_src);
                    } else {
                        let d_reg = Self::gpr_dst(ctx, Some(d), 9);
                        let r = self.gpr_operand(ctx, &Operand::Const(c.clone()), d_reg);
                        self.finish_gpr_dst(ctx, Some(d), r);
                    }
                }
            }
            Value::Prim { op, ty, args } => self.emit_prim(ctx, dst, *op, *ty, args),
            Value::Call { callee, args, .. } => match callee {
                Callee::Direct(target_id) => {
                    let extra = args.len().saturating_sub(8);
                    let stack_bytes = (((extra * 8) + 15) & !15) as u32;
                    if stack_bytes > 0 {
                        self.sub_sp(stack_bytes);
                        for (k, arg) in args[8..].iter().enumerate() {
                            self.load_operand(ctx, arg, 9);
                            self.buf.str_uoff64(9, 31, (k * 8) as u32);
                        }
                    }
                    for (i, arg) in args.iter().take(8).enumerate() {
                        self.load_operand(ctx, arg, i as u32);
                    }
                    let lbl = self.fn_labels[target_id];
                    self.buf.bl(lbl);
                    if stack_bytes > 0 {
                        let mut rem = stack_bytes;
                        while rem > 0 {
                            let step = rem.min(4080);
                            self.buf.add_imm64(31, 31, step);
                            rem -= step;
                        }
                    }
                    if let Some(d) = dst {
                        self.store_var(ctx, d, 0);
                    }
                }
                Callee::Indirect(cls_var) => {
                    let extra = args.len().saturating_sub(7);
                    let stack_bytes = (((extra * 8) + 15) & !15) as u32;
                    if stack_bytes > 0 {
                        self.sub_sp(stack_bytes);
                        for (k, arg) in args[7..].iter().enumerate() {
                            self.load_operand(ctx, arg, 9);
                            self.buf.str_uoff64(9, 31, (k * 8) as u32);
                        }
                    }
                    self.load_var(ctx, *cls_var, 0);
                    for (i, arg) in args.iter().take(7).enumerate() {
                        self.load_operand(ctx, arg, (i + 1) as u32);
                    }
                    // Closure object layout: [fn_ptr, capture_0, capture_1, ...]
                    self.buf.ldr_uoff64(16, 0, 0);
                    self.buf.blr(16);
                    if stack_bytes > 0 {
                        let mut rem = stack_bytes;
                        while rem > 0 {
                            let step = rem.min(4080);
                            self.buf.add_imm64(31, 31, step);
                            rem -= step;
                        }
                    }
                    if let Some(d) = dst {
                        self.store_var(ctx, d, 0);
                    }
                }
                Callee::Op {
                    handler,
                    effect,
                    op,
                } => {
                    self.emit_m7_callee_op(f, ctx, dst, *handler, *effect, *op, args);
                }
            },
            Value::Runtime { op, args } => match op {
                RuntimeOp::DebugPrint => {
                    if let Some(arg) = args.first() {
                        let nl = self.intern_string("\n");
                        self.load_operand(ctx, arg, 0);
                        self.buf.bl(self.write_stderr_helper);
                        self.buf.adr(0, nl);
                        self.buf.bl(self.write_stderr_helper);
                    }
                }
                RuntimeOp::ShowString => {
                    if let (Some(d), Some(arg)) = (dst, args.first()) {
                        self.load_operand(ctx, arg, 0);
                        self.buf.bl(self.show_string_helper);
                        self.store_var(ctx, d, 0);
                    }
                }
                RuntimeOp::Concat => {
                    if let Some(d) = dst {
                        if args.len() == 2 {
                            self.load_operand(ctx, &args[0], 0);
                            self.load_operand(ctx, &args[1], 1);
                            self.buf.bl(self.concat2_helper);
                            self.store_var(ctx, d, 0);
                        } else if args.len() > 2 {
                            let stack_bytes = (((args.len() * 8) + 15) & !15) as u32;
                            self.sub_sp(stack_bytes);
                            for (k, arg) in args.iter().enumerate() {
                                self.load_operand(ctx, arg, 9);
                                self.buf.str_uoff64(9, 31, (k * 8) as u32);
                            }
                            self.buf.mov_sp_to_reg(0);
                            self.buf.load_imm64(1, args.len() as u64);
                            self.buf.bl(self.concat_n_helper);
                            let mut rem = stack_bytes;
                            while rem > 0 {
                                let step = rem.min(4080);
                                self.buf.add_imm64(31, 31, step);
                                rem -= step;
                            }
                            self.store_var(ctx, d, 0);
                        } else if let Some(first) = args.first() {
                            self.load_operand(ctx, first, 9);
                            self.emit_inline_dup(9);
                            self.store_var(ctx, d, 9);
                        }
                    }
                }
                RuntimeOp::Defect
                | RuntimeOp::DefectAt
                | RuntimeOp::Release
                | RuntimeOp::ReleaseFailed
                | RuntimeOp::ReleaseRaised
                | RuntimeOp::Released
                | RuntimeOp::ArrayOwn
                | RuntimeOp::ArrayNew
                | RuntimeOp::DefectTake
                | RuntimeOp::DefectResume
                | RuntimeOp::Hold
                | RuntimeOp::Unhold
                | RuntimeOp::Point => {
                    self.emit_m7_runtime_op(f, ctx, dst, *op, args);
                }
            },
            Value::Builtin { op, args } => self.emit_builtin(f, ctx, dst, *op, args),
            Value::Make { ctor, args } => {
                if let Some(d) = dst {
                    let is_error = self.m.core.enums[ctor.enum_id].error;
                    if f.vars[d].repr != Repr::Ref {
                        // Unit-only enum (all variants have 0 fields): immediate integer tag.
                        self.buf.load_imm64(9, ctor.variant as u64);
                        self.store_var(ctx, d, 9);
                    } else if args.is_empty() {
                        // Nullary boxed constructor: static immortal rodata object (`rc = 0`).
                        let lbl = if is_error {
                            self.emit_m7_static_error_ctor(*ctor)
                        } else {
                            self.intern_static_ctor(ctor.variant as u32)
                        };
                        self.buf.adr(9, lbl);
                        self.store_var(ctx, d, 9);
                    } else {
                        // Heap enum/record object: [u64 tag, field_0, field_1, ...]
                        if let Some(old_v) = reuse_var {
                            // Perceus static constructor reuse (`LirRules::reuse`): drop every old
                            // `Repr::Ref` field in slot order BEFORE overwriting the slots, and
                            // keep `old_v` in a 16-byte aligned stack temp so `d` never clobbers
                            // coalesced operand reads before all fields are written.
                            self.buf.sub_imm64(31, 31, 16);
                            self.load_var(ctx, old_v, 11);
                            self.buf.str_uoff64(11, 31, 0);
                            for (i, arg) in args.iter().enumerate() {
                                if operand_repr(f, arg) == Repr::Ref {
                                    self.buf.ldr_uoff64(10, 31, 0);
                                    self.buf.ldr_uoff64(9, 10, ((i + 1) * 8) as u32);
                                    self.emit_inline_drop(9);
                                }
                            }
                            self.buf.ldr_uoff64(11, 31, 0);
                            self.buf.add_imm64(31, 31, 16);
                            if ctor.variant == 0 {
                                self.buf.str_uoff64(31, 11, 0);
                            } else {
                                self.buf.load_imm64(9, ctor.variant as u64);
                                self.buf.str_uoff64(9, 11, 0);
                            }
                            for (i, arg) in args.iter().enumerate() {
                                self.load_operand(ctx, arg, 9);
                                self.buf.str_uoff64(9, 11, ((i + 1) * 8) as u32);
                            }
                            self.store_var(ctx, d, 11);
                        } else {
                            let bytes = ((1 + args.len()) * 8) as u32;
                            if let Some(mask) = compute_ref_mask_bits(f, 1, args) {
                                self.emit_inline_alloc_rc(bytes, mask, 11);
                            } else {
                                let ext_lbl =
                                    self.intern_ext_desc_blob(build_ext_mask_blob(f, 1, args));
                                self.buf.load_imm64(0, bytes as u64);
                                self.buf.adr(1, ext_lbl);
                                self.buf.load_imm64(9, DESC_EXT);
                                self.buf.orr_reg(true, 1, 1, 9);
                                self.buf.bl(self.alloc_rc_helper);
                                self.buf.mov_reg(11, 0);
                            }
                            if is_error {
                                self.emit_m7_tag_error_obj(ctor.enum_id, 11);
                            }
                            if ctor.variant == 0 {
                                self.buf.str_uoff64(31, 11, 0);
                            } else {
                                self.buf.load_imm64(9, ctor.variant as u64);
                                self.buf.str_uoff64(9, 11, 0);
                            }
                            for (i, arg) in args.iter().enumerate() {
                                self.load_operand(ctx, arg, 9);
                                self.buf.str_uoff64(9, 11, ((i + 1) * 8) as u32);
                            }
                            self.store_var(ctx, d, 11);
                        }
                    }
                }
            }
            Value::Field { base, index, .. } => {
                if let Some(d) = dst {
                    let base_r = self.gpr_operand(ctx, &Operand::Var(*base), 10);
                    if let Some(&dd) = ctx.fprs.get(&d) {
                        self.buf.ldr_uoff64(9, base_r, ((*index + 1) * 8) as u32);
                        self.buf.fmov_d_from_x(dd, 9);
                    } else {
                        let d_reg = Self::gpr_dst(ctx, Some(d), 9);
                        self.buf
                            .ldr_uoff64(d_reg, base_r, ((*index + 1) * 8) as u32);
                        self.finish_gpr_dst(ctx, Some(d), d_reg);
                    }
                }
            }
            Value::Tag(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, 9);
                    if f.vars[*v].repr == Repr::Ref {
                        self.buf.ldr_uoff64(9, 9, 0);
                    }
                    self.store_var(ctx, d, 9);
                }
            }
            Value::Coerce(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, 9);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::Tuple(elems) => {
                if let Some(d) = dst {
                    if elems.is_empty() {
                        self.buf.movz(9, 0, 0);
                        self.store_var(ctx, d, 9);
                    } else {
                        let bytes = (elems.len() * 8) as u32;
                        if let Some(mask) = compute_ref_mask_bits(f, 0, elems) {
                            self.emit_inline_alloc_rc(bytes, mask, 11);
                        } else {
                            let ext_lbl =
                                self.intern_ext_desc_blob(build_ext_mask_blob(f, 0, elems));
                            self.buf.load_imm64(0, bytes as u64);
                            self.buf.adr(1, ext_lbl);
                            self.buf.load_imm64(9, DESC_EXT);
                            self.buf.orr_reg(true, 1, 1, 9);
                            self.buf.bl(self.alloc_rc_helper);
                            self.buf.mov_reg(11, 0);
                        }
                        for (i, elem) in elems.iter().enumerate() {
                            self.load_operand(ctx, elem, 9);
                            self.buf.str_uoff64(9, 11, (i * 8) as u32);
                        }
                        self.store_var(ctx, d, 11);
                    }
                }
            }
            Value::TupleGet { base, index } => {
                if let Some(d) = dst {
                    self.load_var(ctx, *base, 10);
                    self.buf.ldr_uoff64(9, 10, (*index * 8) as u32);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::List { elems, tail } => {
                if let Some(d) = dst {
                    if let Some(fb) = &ctx.fused_builder
                        && fb.cons_dst == d
                        && elems.len() == 1
                    {
                        // Fused `Array.from_list` stream store: `arr[limit - iv] = elem`!
                        let lim_r = self.gpr_operand(ctx, &fb.limit, 10);
                        let iv_r = self.gpr_operand(ctx, &Operand::Var(fb.iv), 11);
                        self.buf.sub_reg(false, 10, lim_r, iv_r);
                        let arr_r = self.gpr_operand(ctx, &Operand::Var(fb.acc), 11);
                        self.load_operand(ctx, &elems[0], 9);
                        self.buf.str_reg_lsl3(9, arr_r, 10);
                        self.store_var(ctx, d, arr_r);
                        return;
                    }
                    // Cons cell layout: [head: u64, tail_ptr: u64]; empty list = 0 (NULL).
                    if let Some(t) = tail {
                        self.load_operand(ctx, t, 9);
                    } else {
                        self.buf.movz(9, 0, 0);
                    }
                    if elems.is_empty() {
                        self.store_var(ctx, d, 9);
                    } else {
                        self.buf.sub_imm64(31, 31, 16);
                        self.buf.str_uoff64(9, 31, 0);
                        for elem in elems.iter().rev() {
                            let mask = 0b10u64 | u64::from(operand_repr(f, elem) == Repr::Ref);
                            self.emit_inline_alloc_rc(16, mask, 11);
                            self.load_operand(ctx, elem, 9);
                            self.buf.ldr_uoff64(10, 31, 0);
                            self.buf.str_uoff64(9, 11, 0);
                            self.buf.str_uoff64(10, 11, 8);
                            self.buf.str_uoff64(11, 31, 0);
                        }
                        self.buf.ldr_uoff64(9, 31, 0);
                        self.buf.add_imm64(31, 31, 16);
                        self.store_var(ctx, d, 9);
                    }
                }
            }
            Value::ListIsEmpty(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, 9);
                    self.buf.cmp_imm(true, 9, 0);
                    self.buf.cset(9, Cond::Eq);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::ListHead(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, 10);
                    self.buf.ldr_uoff64(9, 10, 0);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::ListTail(v) => {
                if let Some(d) = dst {
                    self.load_var(ctx, *v, 10);
                    self.buf.ldr_uoff64(9, 10, 8);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::MakeClosure { function, captures } => {
                if let Some(d) = dst {
                    // Closure layout: [fn_ptr: u64, capture_0, capture_1, ...]
                    let bytes = ((1 + captures.len()) * 8) as u64;
                    self.buf.load_imm64(0, bytes);
                    if let Some(mask) = compute_capture_mask_bits(f, 1, captures) {
                        self.buf.load_imm64(1, mask);
                    } else {
                        let ext_lbl =
                            self.intern_ext_desc_blob(build_ext_capture_mask_blob(f, 1, captures));
                        self.buf.adr(1, ext_lbl);
                        self.buf.load_imm64(9, DESC_EXT);
                        self.buf.orr_reg(true, 1, 1, 9);
                    }
                    self.buf.bl(self.alloc_rc_helper);
                    self.buf.mov_reg(11, 0);
                    let fn_lbl = self.fn_labels[function];
                    self.buf.adr(9, fn_lbl);
                    self.buf.str_uoff64(9, 11, 0);
                    for (i, &cap) in captures.iter().enumerate() {
                        self.load_var(ctx, cap, 9);
                        self.buf.str_uoff64(9, 11, ((i + 1) * 8) as u32);
                    }
                    self.store_var(ctx, d, 11);
                }
            }
            Value::EnvGet { env, index } => {
                if let Some(d) = dst {
                    self.load_var(ctx, *env, 10);
                    self.buf.ldr_uoff64(9, 10, ((*index + 1) * 8) as u32);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::EvExtend { base, bindings } if base.is_none() && bindings.is_empty() => {
                // Empty evidence table is NULL (0), passed to pure function values.
                if let Some(d) = dst {
                    self.buf.movz(9, 0, 0);
                    self.store_var(ctx, d, 9);
                }
            }
            Value::EvLookup { .. }
            | Value::EvExtend { .. }
            | Value::Handler { .. }
            | Value::Fiber { .. }
            | Value::IsError { .. }
            | Value::AsError { .. } => {
                self.emit_m7_value(f, ctx, dst, value);
            }
            Value::FnRef(_) | Value::Closure(_) => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    format!(
                        "unconverted closure construct in `{}` is not supported on target `asm`",
                        f.name
                    ),
                ));
            }
        }
    }

    /// Emits `cmp`/`fcmp` for a comparison `PrimOp` and returns the AArch64 `Cond` when true.
    fn emit_cmp_flags(&mut self, ctx: &FnCtx, op: PrimOp, ty: PrimTy, args: &[Operand]) -> Cond {
        if ty == PrimTy::F64 {
            let d0 = self.f64_operand(ctx, &args[0], 0);
            let d1 = self.f64_operand(ctx, &args[1], 1);
            self.buf.fcmp_d(d0, d1);
            return match op {
                PrimOp::Eq => Cond::Eq,
                PrimOp::Ne => Cond::Ne,
                PrimOp::Lt => Cond::Mi,
                PrimOp::Le => Cond::Ls,
                PrimOp::Gt => Cond::Gt,
                PrimOp::Ge => Cond::Ge,
                PrimOp::Add
                | PrimOp::Sub
                | PrimOp::Mul
                | PrimOp::Div
                | PrimOp::Rem
                | PrimOp::Neg
                | PrimOp::Not => unreachable!(),
            };
        }
        let is64 = matches!(ty, PrimTy::I64 | PrimTy::U64);
        let is_unsigned = matches!(ty, PrimTy::U8 | PrimTy::U32 | PrimTy::U64);
        let lhs = self.gpr_operand(ctx, &args[0], 9);
        if let Some(k) = imm12_const(&args[1]) {
            self.buf.cmp_imm(is64, lhs, k);
        } else {
            let rhs = self.gpr_operand(ctx, &args[1], 10);
            self.buf.cmp_reg(is64, lhs, rhs);
        }
        match (op, is_unsigned) {
            (PrimOp::Eq, _) => Cond::Eq,
            (PrimOp::Ne, _) => Cond::Ne,
            (PrimOp::Lt, false) => Cond::Lt,
            (PrimOp::Le, false) => Cond::Le,
            (PrimOp::Gt, false) => Cond::Gt,
            (PrimOp::Ge, false) => Cond::Ge,
            (PrimOp::Lt, true) => Cond::Cc,
            (PrimOp::Le, true) => Cond::Ls,
            (PrimOp::Gt, true) => Cond::Hi,
            (PrimOp::Ge, true) => Cond::Cs,
            (
                PrimOp::Add
                | PrimOp::Sub
                | PrimOp::Mul
                | PrimOp::Div
                | PrimOp::Rem
                | PrimOp::Neg
                | PrimOp::Not,
                _,
            ) => unreachable!(),
        }
    }

    fn emit_prim(
        &mut self,
        ctx: &FnCtx,
        dst: Option<VarId>,
        op: PrimOp,
        ty: PrimTy,
        args: &[Operand],
    ) {
        if ty == PrimTy::F64 {
            self.emit_prim_f64(ctx, dst, op, args);
            return;
        }
        if ty == PrimTy::String {
            match op {
                PrimOp::Eq => {
                    self.load_operand(ctx, &args[0], 0);
                    self.load_operand(ctx, &args[1], 1);
                    self.buf.bl(self.str_eq_helper);
                    if let Some(d) = dst {
                        self.store_var(ctx, d, 0);
                    }
                }
                PrimOp::Ne => {
                    self.load_operand(ctx, &args[0], 0);
                    self.load_operand(ctx, &args[1], 1);
                    self.buf.bl(self.str_eq_helper);
                    self.buf.cmp_imm(false, 0, 0);
                    self.buf.cset(0, Cond::Eq);
                    if let Some(d) = dst {
                        self.store_var(ctx, d, 0);
                    }
                }
                PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                    self.load_operand(ctx, &args[0], 0);
                    self.load_operand(ctx, &args[1], 1);
                    self.buf.bl(self.str_cmp_helper);
                    self.buf.cmp_imm(true, 0, 0);
                    let cond = match op {
                        PrimOp::Lt => Cond::Lt,
                        PrimOp::Le => Cond::Le,
                        PrimOp::Gt => Cond::Gt,
                        PrimOp::Ge => Cond::Ge,
                        PrimOp::Add
                        | PrimOp::Sub
                        | PrimOp::Mul
                        | PrimOp::Div
                        | PrimOp::Rem
                        | PrimOp::Neg
                        | PrimOp::Not
                        | PrimOp::Eq
                        | PrimOp::Ne => unreachable!(),
                    };
                    self.buf.cset(0, cond);
                    if let Some(d) = dst {
                        self.store_var(ctx, d, 0);
                    }
                }
                PrimOp::Add
                | PrimOp::Sub
                | PrimOp::Mul
                | PrimOp::Div
                | PrimOp::Rem
                | PrimOp::Neg
                | PrimOp::Not => {
                    self.errors.push(AsmError::new(
                        AsmErrorKind::Unsupported,
                        format!("string primitive `{op:?}` is not supported on target `asm`"),
                    ));
                }
            }
            return;
        }
        let is64 = matches!(ty, PrimTy::I64 | PrimTy::U64);
        let is_unsigned = matches!(ty, PrimTy::U8 | PrimTy::U32 | PrimTy::U64);
        let is_u8 = ty == PrimTy::U8;
        let d_reg = Self::gpr_dst(ctx, dst, 9);

        match op {
            PrimOp::Neg => {
                let r0 = self.gpr_operand(ctx, &args[0], 9);
                self.buf.neg_reg(is64, d_reg, r0);
                if is_u8 {
                    self.buf.and_u8_mask(d_reg, d_reg);
                }
            }
            PrimOp::Not => {
                let r0 = self.gpr_operand(ctx, &args[0], 9);
                self.buf.cmp_imm(false, r0, 0);
                self.buf.cset(d_reg, Cond::Eq);
            }
            PrimOp::Add => {
                if !is_u8 && let Some(k) = imm12_const(&args[1]) {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    self.buf.add_imm(is64, d_reg, r0, k);
                } else if !is_u8 && let Some(k) = imm12_const(&args[0]) {
                    let r1 = self.gpr_operand(ctx, &args[1], 9);
                    self.buf.add_imm(is64, d_reg, r1, k);
                } else {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    let r1 = self.gpr_operand(ctx, &args[1], 10);
                    self.buf.add_reg(is64, d_reg, r0, r1);
                    if is_u8 {
                        self.buf.and_u8_mask(d_reg, d_reg);
                    }
                }
            }
            PrimOp::Sub => {
                if !is_u8 && let Some(k) = imm12_const(&args[1]) {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    self.buf.sub_imm(is64, d_reg, r0, k);
                } else {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    let r1 = self.gpr_operand(ctx, &args[1], 10);
                    self.buf.sub_reg(is64, d_reg, r0, r1);
                    if is_u8 {
                        self.buf.and_u8_mask(d_reg, d_reg);
                    }
                }
            }
            PrimOp::Mul => {
                // Strength-reduce small constant multiplies (`0, 1, 2^s, 2^s+1, 2^s-1`) to 1-cycle
                // shifts / shifted-adds (`lsl`, `add rd, r, r, lsl #s`, `lsl + sub`).
                let const_mul = if !is_u8 {
                    let extract = |op: &Operand| -> Option<u64> {
                        match op {
                            Operand::Const(Const::Int(c)) if !is64 && *c >= 0 => Some(*c as u64),
                            Operand::Const(Const::Int64(c)) if is64 && *c >= 0 => Some(*c as u64),
                            Operand::Var(_) | Operand::Const(_) => None,
                        }
                    };
                    if let Some(c) = extract(&args[1]) {
                        Some((&args[0], c))
                    } else {
                        extract(&args[0]).map(|c| (&args[1], c))
                    }
                } else {
                    None
                };
                let width = if is64 { 64u32 } else { 32u32 };
                let mut handled = false;
                if let Some((var_op, c)) = const_mul {
                    if c == 0 {
                        self.buf.movz(d_reg, 0, 0);
                        handled = true;
                    } else if c == 1 {
                        let rv = self.gpr_operand(ctx, var_op, d_reg);
                        if rv != d_reg {
                            self.buf.mov_reg(d_reg, rv);
                        }
                        handled = true;
                    } else if c.is_power_of_two() && c.trailing_zeros() < width {
                        let s = c.trailing_zeros();
                        let rv = self.gpr_operand(ctx, var_op, 9);
                        if is64 {
                            self.buf.lsl_imm64(d_reg, rv, s);
                        } else {
                            self.buf.lsl_imm32(d_reg, rv, s);
                        }
                        handled = true;
                    } else if (c - 1).is_power_of_two() && (c - 1).trailing_zeros() < width {
                        // `x * (2^s + 1) = x + (x << s)` -> single-cycle `ADD rd, rv, rv, LSL #s`!
                        let s = (c - 1).trailing_zeros();
                        let rv = self.gpr_operand(ctx, var_op, 9);
                        self.buf.add_reg_lsl(is64, d_reg, rv, rv, s);
                        handled = true;
                    } else if (c + 1).is_power_of_two()
                        && (c + 1).trailing_zeros() >= 2
                        && (c + 1).trailing_zeros() < width
                    {
                        // `x * (2^s - 1) = (x << s) - x` -> 2 single-cycle ALU ops (no 3c mul!).
                        let s = (c + 1).trailing_zeros();
                        let rv = self.gpr_operand(ctx, var_op, 9);
                        if is64 {
                            self.buf.lsl_imm64(10, rv, s);
                        } else {
                            self.buf.lsl_imm32(10, rv, s);
                        }
                        self.buf.sub_reg(is64, d_reg, 10, rv);
                        handled = true;
                    }
                }
                if !handled {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    let r1 = self.gpr_operand(ctx, &args[1], 10);
                    self.buf.mul_reg(is64, d_reg, r0, r1);
                    if is_u8 {
                        self.buf.and_u8_mask(d_reg, d_reg);
                    }
                }
            }
            PrimOp::Div => {
                if matches!(ty, PrimTy::I32 | PrimTy::Pos)
                    && let Operand::Const(Const::Int(d)) = args[1]
                    && d >= 2
                {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    let (m_u32, shift) = magic_u32_for_signed_div32(d);
                    let m_reg = if let Some(&hr) = ctx.int_consts.get(&(m_u32 as u64)) {
                        hr
                    } else {
                        self.buf.load_imm64(10, m_u32 as u64);
                        10
                    };
                    if m_u32 < 0x8000_0000 {
                        self.buf.smull_reg(9, r0, m_reg);
                    } else {
                        self.buf.sxtw(9, r0);
                        self.buf.mul_reg(true, 9, 9, m_reg);
                    }
                    self.buf.asr_imm64(9, 9, 32 + shift);
                    self.buf.lsr_imm64(10, 9, 63);
                    self.buf.add_reg(false, d_reg, 9, 10);
                } else {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    let r1 = self.gpr_operand(ctx, &args[1], 10);
                    // Spec [target.number]: division by zero is a defect!
                    self.buf.cbz(is64, r1, self.defect_div0);
                    if is_unsigned {
                        self.buf.udiv_reg(is64, d_reg, r0, r1);
                    } else {
                        self.buf.sdiv_reg(is64, d_reg, r0, r1);
                    }
                }
            }
            PrimOp::Rem => {
                if matches!(ty, PrimTy::I32 | PrimTy::Pos)
                    && let Operand::Const(Const::Int(d)) = args[1]
                    && d >= 2
                {
                    let r0 = self.gpr_operand(ctx, &args[0], 11);
                    let (m_u32, shift) = magic_u32_for_signed_div32(d);
                    let m_reg = if let Some(&hr) = ctx.int_consts.get(&(m_u32 as u64)) {
                        hr
                    } else {
                        self.buf.load_imm64(10, m_u32 as u64);
                        10
                    };
                    if m_u32 < 0x8000_0000 {
                        self.buf.smull_reg(9, r0, m_reg);
                    } else {
                        self.buf.sxtw(9, r0);
                        self.buf.mul_reg(true, 9, 9, m_reg);
                    }
                    self.buf.asr_imm64(9, 9, 32 + shift);
                    self.buf.lsr_imm64(10, 9, 63);
                    self.buf.add_reg(false, 9, 9, 10);
                    self.buf.load_imm64(10, d as u64);
                    self.buf.msub_reg(false, d_reg, 9, 10, r0);
                } else {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    let r1 = self.gpr_operand(ctx, &args[1], 10);
                    self.buf.cbz(is64, r1, self.defect_div0);
                    if is_unsigned {
                        self.buf.udiv_reg(is64, 11, r0, r1);
                    } else {
                        self.buf.sdiv_reg(is64, 11, r0, r1);
                    }
                    self.buf.msub_reg(is64, d_reg, 11, r1, r0);
                }
            }
            PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                let cond = self.emit_cmp_flags(ctx, op, ty, args);
                self.buf.cset(d_reg, cond);
            }
        }
        self.finish_gpr_dst(ctx, dst, d_reg);
    }

    fn emit_prim_f64(&mut self, ctx: &FnCtx, dst: Option<VarId>, op: PrimOp, args: &[Operand]) {
        match op {
            PrimOp::Neg => {
                let d0 = self.f64_operand(ctx, &args[0], 0);
                let dd = Self::f64_dst(ctx, dst, 0);
                self.buf.fneg_d(dd, d0);
                self.finish_f64_dst(ctx, dst, dd);
            }
            PrimOp::Add | PrimOp::Sub | PrimOp::Mul | PrimOp::Div => {
                let d0 = self.f64_operand(ctx, &args[0], 0);
                let d1 = self.f64_operand(ctx, &args[1], 1);
                let dd = Self::f64_dst(ctx, dst, 0);
                match op {
                    PrimOp::Add => self.buf.fadd_d(dd, d0, d1),
                    PrimOp::Sub => self.buf.fsub_d(dd, d0, d1),
                    PrimOp::Mul => self.buf.fmul_d(dd, d0, d1),
                    PrimOp::Div => self.buf.fdiv_d(dd, d0, d1),
                    PrimOp::Neg
                    | PrimOp::Rem
                    | PrimOp::Not
                    | PrimOp::Eq
                    | PrimOp::Ne
                    | PrimOp::Lt
                    | PrimOp::Le
                    | PrimOp::Gt
                    | PrimOp::Ge => unreachable!(),
                }
                self.finish_f64_dst(ctx, dst, dd);
            }
            PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                let cond = self.emit_cmp_flags(ctx, op, PrimTy::F64, args);
                let d_reg = Self::gpr_dst(ctx, dst, 9);
                self.buf.cset(d_reg, cond);
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            PrimOp::Rem => {
                let d0 = self.f64_operand(ctx, &args[0], 0);
                if d0 != 0 {
                    self.buf.fmov_d(0, d0);
                }
                let d1 = self.f64_operand(ctx, &args[1], 1);
                if d1 != 1 {
                    self.buf.fmov_d(1, d1);
                }
                self.buf.bl(self.fmod_helper);
                self.finish_f64_dst(ctx, dst, 0);
            }
            PrimOp::Not => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    format!(
                        "float primitive `{}` is not supported on target `asm` yet",
                        op.symbol()
                    ),
                ));
            }
        }
    }

    fn emit_builtin(
        &mut self,
        f: &Function,
        ctx: &FnCtx,
        dst: Option<VarId>,
        op: Builtin,
        args: &[Operand],
    ) {
        match op {
            Builtin::Int64FromInt => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.sxtw(9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::Int64ToInt | Builtin::UIntFromIntBits | Builtin::UIntToIntBits => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.sxtw(9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::UInt8ToInt | Builtin::UInt8FromIntBits => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.and_u8_mask(9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::UIntToInt64 | Builtin::UInt64FromUInt => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.uxtw(9, 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::UInt64FromInt64Bits | Builtin::UInt64ToInt64Bits => {
                self.load_operand(ctx, &args[0], 9);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::IntBitAnd | Builtin::UIntBitAnd | Builtin::UInt8BitAnd => {
                let d_reg = Self::gpr_dst(ctx, dst, 9);
                let low_mask_bits = |op: &Operand| -> Option<u32> {
                    let Operand::Const(Const::Int(m)) = op else {
                        return None;
                    };
                    let mu = *m as u32;
                    if mu != 0 && mu != u32::MAX && (mu & (mu + 1)) == 0 {
                        Some(mu.count_ones())
                    } else {
                        None
                    }
                };
                if let Some(bits) = low_mask_bits(&args[1]) {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    self.buf.and_low_bits_mask(false, d_reg, r0, bits);
                } else if let Some(bits) = low_mask_bits(&args[0]) {
                    let r1 = self.gpr_operand(ctx, &args[1], 9);
                    self.buf.and_low_bits_mask(false, d_reg, r1, bits);
                } else {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    let r1 = self.gpr_operand(ctx, &args[1], 10);
                    self.buf.and_reg(false, d_reg, r0, r1);
                }
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::IntBitOr | Builtin::UIntBitOr | Builtin::UInt8BitOr => {
                let r0 = self.gpr_operand(ctx, &args[0], 9);
                let r1 = self.gpr_operand(ctx, &args[1], 10);
                let d_reg = Self::gpr_dst(ctx, dst, 9);
                self.buf.orr_reg(false, d_reg, r0, r1);
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::IntBitXor | Builtin::UIntBitXor | Builtin::UInt8BitXor => {
                let r0 = self.gpr_operand(ctx, &args[0], 9);
                let r1 = self.gpr_operand(ctx, &args[1], 10);
                let d_reg = Self::gpr_dst(ctx, dst, 9);
                self.buf.eor_reg(false, d_reg, r0, r1);
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::IntBitNot | Builtin::UIntBitNot => {
                let r0 = self.gpr_operand(ctx, &args[0], 9);
                let d_reg = Self::gpr_dst(ctx, dst, 9);
                self.buf.mvn_reg(false, d_reg, r0);
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::UInt8BitNot => {
                let r0 = self.gpr_operand(ctx, &args[0], 9);
                let d_reg = Self::gpr_dst(ctx, dst, 9);
                self.buf.mvn_reg(false, d_reg, r0);
                self.buf.and_u8_mask(d_reg, d_reg);
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::Int64BitAnd | Builtin::UInt64BitAnd => {
                let d_reg = Self::gpr_dst(ctx, dst, 9);
                let low_mask_bits = |op: &Operand| -> Option<u32> {
                    let Operand::Const(Const::Int64(m)) = op else {
                        return None;
                    };
                    let mu = *m as u64;
                    if mu != 0 && mu != u64::MAX && (mu & (mu + 1)) == 0 {
                        Some(mu.count_ones())
                    } else {
                        None
                    }
                };
                if let Some(bits) = low_mask_bits(&args[1]) {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    self.buf.and_low_bits_mask(true, d_reg, r0, bits);
                } else if let Some(bits) = low_mask_bits(&args[0]) {
                    let r1 = self.gpr_operand(ctx, &args[1], 9);
                    self.buf.and_low_bits_mask(true, d_reg, r1, bits);
                } else {
                    let r0 = self.gpr_operand(ctx, &args[0], 9);
                    let r1 = self.gpr_operand(ctx, &args[1], 10);
                    self.buf.and_reg(true, d_reg, r0, r1);
                }
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::Int64BitOr | Builtin::UInt64BitOr => {
                let r0 = self.gpr_operand(ctx, &args[0], 9);
                let r1 = self.gpr_operand(ctx, &args[1], 10);
                let d_reg = Self::gpr_dst(ctx, dst, 9);
                self.buf.orr_reg(true, d_reg, r0, r1);
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::Int64BitXor | Builtin::UInt64BitXor => {
                let r0 = self.gpr_operand(ctx, &args[0], 9);
                let r1 = self.gpr_operand(ctx, &args[1], 10);
                let d_reg = Self::gpr_dst(ctx, dst, 9);
                self.buf.eor_reg(true, d_reg, r0, r1);
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::Int64BitNot | Builtin::UInt64BitNot => {
                let r0 = self.gpr_operand(ctx, &args[0], 9);
                let d_reg = Self::gpr_dst(ctx, dst, 9);
                self.buf.mvn_reg(true, d_reg, r0);
                self.finish_gpr_dst(ctx, dst, d_reg);
            }
            Builtin::IntShiftLeft
            | Builtin::IntShiftRight
            | Builtin::IntShiftRightUnsigned
            | Builtin::Int64ShiftLeft
            | Builtin::Int64ShiftRight
            | Builtin::Int64ShiftRightUnsigned
            | Builtin::UInt8ShiftLeft
            | Builtin::UInt8ShiftRight
            | Builtin::UIntShiftLeft
            | Builtin::UIntShiftRight
            | Builtin::UInt64ShiftLeft
            | Builtin::UInt64ShiftRight => {
                let (is64, width, is_u8, is_left, is_signed_right) =
                    if matches!(op, Builtin::IntShiftLeft | Builtin::UIntShiftLeft) {
                        (false, 32u32, false, true, false)
                    } else if matches!(op, Builtin::IntShiftRight) {
                        (false, 32u32, false, false, true)
                    } else if matches!(op, Builtin::IntShiftRightUnsigned | Builtin::UIntShiftRight)
                    {
                        (false, 32u32, false, false, false)
                    } else if matches!(op, Builtin::UInt8ShiftLeft) {
                        (false, 8u32, true, true, false)
                    } else if matches!(op, Builtin::UInt8ShiftRight) {
                        (false, 8u32, true, false, false)
                    } else if matches!(op, Builtin::Int64ShiftLeft | Builtin::UInt64ShiftLeft) {
                        (true, 64u32, false, true, false)
                    } else if matches!(op, Builtin::Int64ShiftRight) {
                        (true, 64u32, false, false, true)
                    } else {
                        (true, 64u32, false, false, false)
                    };
                self.load_operand(ctx, &args[0], 9);
                if is_u8 {
                    self.buf.and_u8_mask(9, 9);
                }
                self.load_operand(ctx, &args[1], 10);
                // Spec [target.number]: negative shift count -> defect!
                let raise_shift = self.buf.new_label();
                let clamped = self.buf.new_label();
                let done = self.buf.new_label();
                self.buf.cmp_imm(false, 10, 0);
                self.buf.b_cond(Cond::Lt, raise_shift);
                self.buf.cmp_imm(false, 10, width);
                self.buf.b_cond(Cond::Ge, clamped);
                if is_left {
                    self.buf.lslv_reg(is64, 9, 9, 10);
                    if is_u8 {
                        self.buf.and_u8_mask(9, 9);
                    }
                } else if is_signed_right {
                    self.buf.asrv_reg(is64, 9, 9, 10);
                } else {
                    self.buf.lsrv_reg(is64, 9, 9, 10);
                }
                self.buf.b(done);
                self.buf.bind(clamped);
                if is_signed_right {
                    self.buf.movz(11, (width - 1) as u16, 0);
                    self.buf.asrv_reg(is64, 9, 9, 11);
                } else {
                    self.buf.movz(9, 0, 0);
                }
                self.buf.b(done);
                self.buf.bind(raise_shift);
                self.emit_neg_shift_defect(ctx, &args[1]);
                if self.effect_needs.needs_rt_state {
                    self.buf.movz(9, 0, 0);
                }
                self.buf.bind(done);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::FloatFromInt => {
                let r = self.gpr_operand(ctx, &args[0], 9);
                let dd = Self::f64_dst(ctx, dst, 0);
                self.buf.scvtf_d_from_w(dd, r);
                self.finish_f64_dst(ctx, dst, dd);
            }
            Builtin::FloatFloor
            | Builtin::FloatCeil
            | Builtin::FloatRound
            | Builtin::FloatTruncate => {
                // Fast exact spec [target.number] (6 instructions!):
                // 1. `fcmp d, d; b.vs defect` rejects NaN.
                // 2. `fcvt{m,p,a,z}s x9, d` converts with exact rounding and saturates ±Inf / |x|>=2^63
                //    to i64::MIN / i64::MAX.
                // 3. `sxtw x10, w9; cmp x9, x10; b.ne defect` holds iff `x9 in [i32::MIN, i32::MAX]`!
                let d_in = self.f64_operand(ctx, &args[0], 0);
                let raise_float = self.buf.new_label();
                let done_float = self.buf.new_label();
                self.buf.fcmp_d(d_in, d_in);
                self.buf.b_cond(Cond::Vs, raise_float);
                let out = Self::gpr_dst(ctx, dst, 9);
                if op == Builtin::FloatFloor {
                    self.buf.fcvtms_from_d(true, out, d_in);
                } else if op == Builtin::FloatCeil {
                    self.buf.fcvtps_from_d(true, out, d_in);
                } else if op == Builtin::FloatRound {
                    self.buf.fcvtas_from_d(true, out, d_in);
                } else {
                    self.buf.fcvtzs_from_d(true, out, d_in);
                }
                self.buf.sxtw(10, out);
                self.buf.cmp_reg(true, out, 10);
                self.buf.b_cond(Cond::Ne, raise_float);
                self.buf.b(done_float);
                self.buf.bind(raise_float);
                self.emit_float_range_defect(ctx, &args[0]);
                if self.effect_needs.needs_rt_state {
                    self.buf.movz(out, 0, 0);
                }
                self.buf.bind(done_float);
                self.finish_gpr_dst(ctx, dst, out);
            }
            Builtin::StringByteSize => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.ldr_uoff64(9, 9, 0);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::StringLength => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.string_length_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringChars => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.string_chars_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringSplit => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.buf.bl(self.string_split_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringContains => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.buf.bl(self.string_contains_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringStartsWith => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.buf.bl(self.string_starts_with_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringEndsWith => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.buf.bl(self.string_ends_with_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringTrim => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.string_trim_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringCodePoints => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.string_code_points_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringFromCodePoint => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.string_from_code_point_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringAsciiLower => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.movz(1, u16::from(b'A'), 0);
                self.buf.movz(2, u16::from(b'Z'), 0);
                self.buf.bl(self.ascii_case_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringAsciiUpper => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.movz(1, u16::from(b'a'), 0);
                self.buf.movz(2, u16::from(b'z'), 0);
                self.buf.bl(self.ascii_case_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringAppend => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.buf.bl(self.concat2_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::StringJoin => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.buf.bl(self.string_join_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArrayFill | Builtin::ArrayStoreUnchecked => {
                effects_a64::array_builtin(self, f, ctx, dst, op, args);
            }
            Builtin::ArrayFromList => {
                let is_ref = dst.is_some_and(|d| array_elem_is_ref(&self.m.core, f.vars[d].ty));
                self.load_operand(ctx, &args[0], 0);
                self.buf.movz(1, u16::from(is_ref), 0);
                self.buf.bl(self.array_from_list_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArrayToList => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.array_to_list_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArraySize => {
                self.load_operand(ctx, &args[0], 9);
                self.buf.ldr_uoff64(9, 9, 0);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 9);
                }
            }
            Builtin::ArrayGet => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.buf.bl(self.array_get_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArrayGetOr => {
                // Inside a hoisted-bounds fast loop, `0 <= idx < arr.len` is already proven!
                if let (Operand::Var(arr_v), Operand::Var(idx_v)) = (&args[0], &args[1])
                    && ctx.in_bounds_iv == Some(*idx_v)
                    && ctx.in_bounds_arrays.contains(arr_v)
                {
                    let arr = self.gpr_operand(ctx, &args[0], 9);
                    let idx = if let Some(&piv) = ctx.gprs.get(idx_v) {
                        // Pinned `iv` is already zero-extended to 64 bits before `fast4_lbl`!
                        piv
                    } else {
                        let r = self.gpr_operand(ctx, &args[1], 10);
                        self.buf.sxtw(10, r);
                        10
                    };
                    let eff_idx = if ctx.biased_arrays.contains(arr_v) {
                        idx
                    } else {
                        self.buf.add_imm64(10, idx, 1);
                        10
                    };
                    if let Some(d) = dst
                        && let Some(&dd) = ctx.fprs.get(&d)
                    {
                        self.buf.ldr_d_reg_lsl3(dd, arr, eff_idx);
                    } else {
                        let out = Self::gpr_dst(ctx, dst, 9);
                        self.buf.ldr_reg_lsl3(out, arr, eff_idx);
                        self.finish_gpr_dst(ctx, dst, out);
                    }
                    return;
                }
                let arr = self.gpr_operand(ctx, &args[0], 9);
                let idx = self.gpr_operand(ctx, &args[1], 10);
                self.buf.sxtw(10, idx);
                self.buf.ldr_uoff64(11, arr, 0); // len
                let oob = self.buf.new_label();
                let done = self.buf.new_label();
                self.buf.cmp_reg(true, 10, 11);
                self.buf.b_cond(Cond::Cs, oob);
                self.buf.add_imm64(10, 10, 1);
                if let Some(d) = dst
                    && let Some(&dd) = ctx.fprs.get(&d)
                {
                    self.buf.ldr_d_reg_lsl3(dd, arr, 10);
                    self.buf.b(done);
                    self.buf.bind(oob);
                    let def_d = self.f64_operand(
                        ctx,
                        args.get(2).unwrap_or(&Operand::Const(Const::Unit)),
                        dd,
                    );
                    if def_d != dd {
                        self.buf.fmov_d(dd, def_d);
                    }
                    self.buf.bind(done);
                } else {
                    let out = Self::gpr_dst(ctx, dst, 9);
                    self.buf.ldr_reg_lsl3(out, arr, 10);
                    self.buf.b(done);
                    self.buf.bind(oob);
                    self.load_operand(
                        ctx,
                        args.get(2).unwrap_or(&Operand::Const(Const::Unit)),
                        out,
                    );
                    self.buf.bind(done);
                    if dst.is_some_and(|d| f.vars[d].repr == Repr::Ref) {
                        self.emit_inline_dup(out);
                    }
                    self.finish_gpr_dst(ctx, dst, out);
                }
            }
            Builtin::ArrayLoadUnchecked => {
                let arr = self.gpr_operand(ctx, &args[0], 9);
                let idx = if let Operand::Var(idx_v) = &args[1]
                    && ctx.in_bounds_iv == Some(*idx_v)
                    && let Some(&piv) = ctx.gprs.get(idx_v)
                {
                    piv
                } else {
                    let r = self.gpr_operand(ctx, &args[1], 10);
                    self.buf.sxtw(10, r);
                    10
                };
                let is_biased = matches!(
                    (&args[0], &args[1]),
                    (Operand::Var(arr_v), Operand::Var(idx_v))
                        if ctx.in_bounds_iv == Some(*idx_v) && ctx.biased_arrays.contains(arr_v)
                );
                let eff_idx = if is_biased {
                    idx
                } else {
                    self.buf.add_imm64(10, idx, 1);
                    10
                };
                if let Some(d) = dst
                    && let Some(&dd) = ctx.fprs.get(&d)
                {
                    self.buf.ldr_d_reg_lsl3(dd, arr, eff_idx);
                } else {
                    let out = Self::gpr_dst(ctx, dst, 9);
                    self.buf.ldr_reg_lsl3(out, arr, eff_idx);
                    if dst.is_some_and(|d| f.vars[d].repr == Repr::Ref) {
                        self.emit_inline_dup(out);
                    }
                    self.finish_gpr_dst(ctx, dst, out);
                }
            }
            Builtin::ArraySet => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.load_operand(ctx, args.get(2).unwrap_or(&Operand::Const(Const::Unit)), 2);
                self.buf.bl(self.array_set_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArraySlice => {
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.load_operand(ctx, &args[2], 2);
                self.buf.bl(self.array_slice_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArrayConcat => {
                let is_ref = dst.is_some_and(|d| array_elem_is_ref(&self.m.core, f.vars[d].ty));
                self.load_operand(ctx, &args[0], 0);
                self.buf.movz(1, u16::from(is_ref), 0);
                self.buf.bl(self.array_concat_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::ArrayMapRange => {
                let is_ref = dst.is_some_and(|d| array_elem_is_ref(&self.m.core, f.vars[d].ty));
                self.load_operand(ctx, &args[0], 0);
                self.load_operand(ctx, &args[1], 1);
                self.load_operand(ctx, &args[2], 2);
                self.buf.movz(3, u16::from(is_ref), 0);
                self.buf.bl(self.array_map_range_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::IntToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.sxtw(0, 0);
                self.buf.bl(self.int_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::Int64ToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.int_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::UInt8ToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.and_u8_mask(0, 0);
                self.buf.bl(self.uint_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::UIntToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.uxtw(0, 0);
                self.buf.bl(self.uint_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::FloatToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.float_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::UInt64ToString => {
                self.load_operand(ctx, &args[0], 0);
                self.buf.bl(self.uint_to_str_helper);
                if let Some(d) = dst {
                    self.store_var(ctx, d, 0);
                }
            }
            Builtin::BytesFromList
            | Builtin::BytesToList
            | Builtin::BytesSize
            | Builtin::BytesGetOr
            | Builtin::BytesGet
            | Builtin::BytesSlice
            | Builtin::BytesConcat
            | Builtin::BytesEncodeUtf8
            | Builtin::BytesDecodeValidUtf8 => {
                self.emit_bytes_builtin(f, ctx, dst, op, args);
            }
            Builtin::CellNew | Builtin::CellGet | Builtin::CellSet => {
                self.emit_cell_builtin(f, ctx, dst, op, args);
            }
            Builtin::Panic | Builtin::Todo | Builtin::AssertFail => {
                self.emit_m7_builtin_defect(f, ctx, op, args);
            }
            Builtin::IntParse
            | Builtin::IntCheckedAdd
            | Builtin::IntCheckedSub
            | Builtin::Int64CheckedAdd
            | Builtin::Int64CheckedSub
            | Builtin::UInt8FromInt
            | Builtin::UInt8Parse
            | Builtin::UInt8CheckedAdd
            | Builtin::UInt8CheckedSub
            | Builtin::UIntFromInt64
            | Builtin::UIntParse
            | Builtin::UIntCheckedAdd
            | Builtin::UIntCheckedSub
            | Builtin::UInt64ToUInt
            | Builtin::UInt64FromInt64
            | Builtin::UInt64ToInt64
            | Builtin::UInt64Parse
            | Builtin::UInt64CheckedAdd
            | Builtin::UInt64CheckedSub
            | Builtin::FloatParse => {
                self.emit_numeric_builtin(f, ctx, dst, op, args);
            }
            // Explicit burndown list of not-yet-implemented builtins (no `_` wildcard allowed!).
            Builtin::ShowNested
            | Builtin::Dbg
            | Builtin::Inspect
            | Builtin::ShowString
            | Builtin::DebugPrint => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    format!(
                        "builtin `{op:?}` in `{}` is not supported on target `asm` yet",
                        f.name
                    ),
                ));
            }
        }
    }
}

#[cfg(test)]
mod demand_tests {
    use super::{
        collect_bytes_runtime_needs, collect_effect_runtime_needs, collect_host_runtime_needs,
        collect_numeric_runtime_needs,
    };
    use crate::{Entry, compile_for_platform, platform::Platform};

    #[test]
    fn numeric_only_module_excludes_bytes_and_m7_helpers() {
        let mut core = emela_core::Module::default();
        core.functions.alloc(emela_core::Function {
            origin: None,
            name: "main".to_owned(),
            exported: true,
            host_exports: Vec::new(),
            type_params: 0,
            set_params: Vec::new(),
            params: Vec::new(),
            ret: emela_core::TypeId::INT,
            fails: false,
            suspends: false,
            constant: false,
            external: None,
            sets: None,
            body: emela_core::Expr::Binary {
                op: emela_core::BinOp::Add,
                ty: emela_core::OpTy::Int,
                lhs: Box::new(emela_core::Expr::Lit(emela_core::Lit::Int(1))),
                rhs: Box::new(emela_core::Expr::Lit(emela_core::Lit::Int(2))),
            },
        });

        let opts = emela_lir::opt::Options::default();
        let mut lir = emela_lir::from_core(core.clone()).expect("lower to Flow IR");
        emela_lir::to_heap_with_options(&mut lir, true, opts);

        let bytes_needs = collect_bytes_runtime_needs(&lir);
        assert!(
            !bytes_needs.from_list
                && !bytes_needs.to_list
                && !bytes_needs.get
                && !bytes_needs.slice
                && !bytes_needs.concat,
            "numeric-only module unexpectedly requested Bytes helpers: {bytes_needs:?}"
        );

        let effect_needs = collect_effect_runtime_needs(&lir);
        assert!(
            !effect_needs.needs_rt_state
                && !effect_needs.needs_effects_runtime
                && !effect_needs.needs_ev_helpers
                && !effect_needs.needs_defect_resume,
            "numeric-only module unexpectedly requested M7 helpers: {effect_needs:?}"
        );

        let numeric_needs = collect_numeric_runtime_needs(&lir);
        assert!(
            !numeric_needs.any(),
            "numeric-only module unexpectedly requested numeric parse helpers: {numeric_needs:?}"
        );

        let host_needs = collect_host_runtime_needs(&lir);
        assert!(
            !host_needs.uses_args
                && !host_needs.uses_stdout
                && !host_needs.uses_stderr
                && host_needs.const_count == 0
                && !host_needs.uses_shift_defect
                && !host_needs.uses_float_int_defect,
            "numeric-only module unexpectedly requested host/const helpers: {host_needs:?}"
        );

        let contains = |hay: &[u8], needle: &[u8]| {
            !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
        };
        for plat in [Platform::MacOsArm64, Platform::LinuxX86_64] {
            let out = compile_for_platform(&core, &Entry::Main, plat, true, opts)
                .expect("compile numeric-only");
            for marker in [
                &b"resume was already called"[..],
                &b"interrupted"[..],
                &b"unhandled error"[..],
            ] {
                assert!(
                    !contains(&out.executable, marker),
                    "{} numeric-only binary unexpectedly embedded {:?}",
                    plat.name(),
                    String::from_utf8_lossy(marker)
                );
            }
        }
    }
}
