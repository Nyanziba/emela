//! Scalar leaf inlining, constant-divisor specialization, `Make` -> `Switch Tag` deforestation,
//! and common constant-divisor sinking on the Heap IR (`LirRules::scalar_inline`).
//!
//! 1. **Small non-recursive callee inlining** (`inline_small_callees`): inlines small leaf-in-call-
//!    graph functions (e.g. `eval_tx`) into callers so call overhead vanishes and downstream passes
//!    see the producer and consumer together.
//! 2. **`Make` -> `Switch Tag` + `Field` deforestation** (`deforest_make_switch`): when a single-use
//!    enum value produced exclusively by `Value::Make` leaves (directly or through `If`/`Switch`/
//!    `Block` trees) is immediately consumed by a `SwitchOn::Tag` whose arms only read its fields,
//!    splices each matching arm directly into the corresponding `Make` leaf and eliminates the heap
//!    allocation, tag write/read, and branch dispatch entirely.

use crate::{
    Callee, Case, CaseKey, Const, FnId, Function, LabelData, LabelId, Module, Operand, PrimOp,
    PrimTy, Repr, Seq, SeqId, Stmt, StmtId, SwitchOn, Term, Value, VarId, opt::Stats,
};
use emela_core::Builtin;
use rustc_hash::{FxHashMap, FxHashSet};

const MAX_INLINE_CALLEE_STMTS: usize = 48;
const MAX_INLINES_PER_CALLER: usize = 16;
const MAX_DEFOREST_EXPANSION: usize = 256;

/// Runs leaf inlining, constant-divisor specialization, `Make` -> `Switch` deforestation, and
/// common constant-divisor sinking across all functions in `m`.
///
/// Preconditions: `m` is at [`crate::Stage::RefCounted`].
/// Postconditions: `m` remains well-typed under [`crate::verify`].
pub fn run(m: &mut Module) -> Stats {
    let inlined_calls = inline_small_callees(m);
    let specialized_const_divs = specialize_const_divisors(m);
    let mut deforested_switches = 0u32;
    let mut sunk_const_divs = 0u32;
    for (_, f) in m.functions.iter_mut() {
        deforested_switches += deforest_function(f);
        sunk_const_divs += sink_common_const_div_in_function(f);
        rewrite_pow2_rem_in_function(f);
    }
    Stats {
        inlined_calls,
        specialized_const_divs,
        deforested_switches,
        sunk_const_divs,
        ..Stats::default()
    }
}

// ============================================================================
// Pass 3: Sink common constant I32 division out of pure value-producing `If`s
// (e.g. `if t==0 { a/100 } else if t==1 { (a*2)/100 + 5 } else { (a*3)/100 + 15 }`
//  -> single `/ 100` instead of 3 separate 64-bit magic multiplies!)
// ============================================================================

struct DivArmInfo {
    /// Prefix statements before the `div` (excluding `div`, optional `+ bias`, and any hoisted bias stmts).
    prefix_stmts: Vec<StmtId>,
    /// Optional pure `(cmp, If)` statements inside `prefix_stmts` that define `bias` (hoistable out).
    hoisted_bias_stmts: Vec<StmtId>,
    num: Operand,
    divisor: i32,
    bias: Operand,
}

fn stmt_reads_any_in(f: &Function, sid: StmtId, defined: &FxHashSet<VarId>) -> bool {
    let op_hit = |o: &Operand| matches!(o, Operand::Var(v) if defined.contains(v));
    match &f.stmts[sid] {
        Stmt::Let { value, .. } => match value {
            Value::Const(_) | Value::FnRef(_) | Value::Closure(_) => false,
            Value::Prim { args, .. }
            | Value::Builtin { args, .. }
            | Value::Runtime { args, .. }
            | Value::Make { args, .. }
            | Value::Tuple(args)
            | Value::Fiber { args, .. } => args.iter().any(op_hit),
            Value::Call { callee, args, .. } => {
                let c = match callee {
                    Callee::Direct(_) => false,
                    Callee::Indirect(v) => defined.contains(v),
                    Callee::Op { handler, .. } => defined.contains(handler),
                };
                c || args.iter().any(op_hit)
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
            | Value::AsError { error: base, .. } => defined.contains(base),
            Value::List { elems, tail } => {
                elems.iter().any(op_hit) || tail.as_ref().is_some_and(op_hit)
            }
            Value::MakeClosure { captures, .. } => captures.iter().any(|c| defined.contains(c)),
            Value::EvExtend { base, bindings } => {
                base.is_some_and(|b| defined.contains(&b))
                    || bindings.iter().any(|(_, h)| defined.contains(h))
            }
            Value::Handler { ops, .. } => ops.iter().any(|o| defined.contains(o)),
        },
        Stmt::If {
            cond, then, else_, ..
        } => {
            op_hit(cond)
                || seq_reads_any_in(f, *then, defined)
                || seq_reads_any_in(f, *else_, defined)
        }
        Stmt::Switch {
            on, cases, default, ..
        } => {
            let s = match *on {
                SwitchOn::Tag(v) | SwitchOn::Lit(v) => defined.contains(&v),
            };
            s || cases.iter().any(|c| seq_reads_any_in(f, c.body, defined))
                || default.is_some_and(|d| seq_reads_any_in(f, d, defined))
        }
        Stmt::Loop { inits, body, .. } => {
            inits.iter().any(op_hit) || seq_reads_any_in(f, *body, defined)
        }
        Stmt::Block { body, .. } => seq_reads_any_in(f, *body, defined),
        Stmt::Protect { body, cleanup, .. } => {
            seq_reads_any_in(f, *body, defined) || seq_reads_any_in(f, *cleanup, defined)
        }
        Stmt::Dup(v) | Stmt::Drop(v) => defined.contains(v),
    }
}

fn seq_reads_any_in(f: &Function, seq_id: SeqId, defined: &FxHashSet<VarId>) -> bool {
    let seq = &f.seqs[seq_id];
    let op_hit = |o: &Operand| matches!(o, Operand::Var(v) if defined.contains(v));
    if seq.stmts.iter().any(|&s| stmt_reads_any_in(f, s, defined)) {
        return true;
    }
    match &seq.term {
        Term::Yield(Some(o))
        | Term::Return(Some(o))
        | Term::Break { value: Some(o), .. }
        | Term::Defect(o, _)
        | Term::Fail(o) => op_hit(o),
        Term::Recur(args) => args.iter().any(op_hit),
        Term::Yield(None)
        | Term::Return(None)
        | Term::Break { value: None, .. }
        | Term::Unwind
        | Term::Unreachable => false,
    }
}

fn is_pure_const_if_stmt(f: &Function, sid: StmtId) -> bool {
    let Stmt::If {
        dst: Some(_),
        then,
        else_,
        ..
    } = &f.stmts[sid]
    else {
        return false;
    };
    let arm_ok = |seq_id: SeqId| {
        let seq = &f.seqs[seq_id];
        seq.stmts
            .iter()
            .all(|&s| matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
            && matches!(seq.term, Term::Yield(Some(_)))
    };
    arm_ok(*then) && arm_ok(*else_)
}

fn match_div_arm(f: &Function, seq_id: SeqId, uses: &FxHashMap<VarId, u32>) -> Option<DivArmInfo> {
    let seq = &f.seqs[seq_id];
    let Term::Yield(Some(Operand::Var(res_v))) = &seq.term else {
        return None;
    };
    let eff: Vec<usize> = seq
        .stmts
        .iter()
        .enumerate()
        .filter(|&(_, &s)| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)))
        .map(|(i, _)| i)
        .collect();
    if eff.is_empty() {
        return None;
    }
    let last_pos = *eff.last()?;
    // Pattern A: `res_v = num / d`
    if let Stmt::Let {
        dst: Some(d_v),
        value:
            Value::Prim {
                op: PrimOp::Div,
                ty: PrimTy::I32,
                args,
            },
        on_suspend: None,
        ..
    } = &f.stmts[seq.stmts[last_pos]]
        && d_v == res_v
        && let Operand::Const(Const::Int(div_k)) = args[1]
        && div_k >= 2
    {
        return Some(DivArmInfo {
            prefix_stmts: seq.stmts[..last_pos].to_vec(),
            hoisted_bias_stmts: Vec::new(),
            num: args[0].clone(),
            divisor: div_k,
            bias: Operand::Const(Const::Int(0)),
        });
    }
    // Pattern B: `q = num / d; res_v = q + bias`
    if eff.len() >= 2 {
        let div_pos = eff[eff.len() - 2];
        if let Stmt::Let {
            dst: Some(add_v),
            value:
                Value::Prim {
                    op: PrimOp::Add,
                    ty: PrimTy::I32,
                    args: add_args,
                },
            on_suspend: None,
            ..
        } = &f.stmts[seq.stmts[last_pos]]
            && add_v == res_v
            && let Stmt::Let {
                dst: Some(q_v),
                value:
                    Value::Prim {
                        op: PrimOp::Div,
                        ty: PrimTy::I32,
                        args: div_args,
                    },
                on_suspend: None,
                ..
            } = &f.stmts[seq.stmts[div_pos]]
            && uses.get(q_v).copied().unwrap_or(0) == 1
            && let Operand::Const(Const::Int(div_k)) = div_args[1]
            && div_k >= 2
        {
            let bias_op = if add_args[0] == Operand::Var(*q_v) {
                Some(add_args[1].clone())
            } else if add_args[1] == Operand::Var(*q_v) {
                Some(add_args[0].clone())
            } else {
                None
            }?;
            let prefix = &seq.stmts[..div_pos];
            // Check whether `bias_op` is constant / defined outside `prefix`, OR defined by a
            // single hoistable pure `If` stmt inside `prefix` (from an inner sunk `If`!).
            let mut prefix_defs = FxHashSet::default();
            for &ps in prefix {
                if let Some(pd) = f.stmts[ps].dst() {
                    prefix_defs.insert(pd);
                }
            }
            if let Operand::Var(bv) = &bias_op
                && prefix_defs.contains(bv)
            {
                let bpos = prefix.iter().position(|&s| f.stmts[s].dst() == Some(*bv))?;
                let bsid = prefix[bpos];
                if !is_pure_const_if_stmt(f, bsid) {
                    return None;
                }
                // Check if `bsid`'s condition var is defined by a pure `Prim` right before `bsid`.
                let mut hoist_indices = vec![bpos];
                let mut hoist_defs = FxHashSet::from_iter([*bv]);
                if let Stmt::If {
                    cond: Operand::Var(cv),
                    ..
                } = &f.stmts[bsid]
                    && prefix_defs.contains(cv)
                {
                    let cpos = prefix.iter().position(|&s| f.stmts[s].dst() == Some(*cv))?;
                    if !matches!(
                        &f.stmts[prefix[cpos]],
                        Stmt::Let {
                            value: Value::Prim { .. },
                            on_suspend: None,
                            ..
                        }
                    ) {
                        return None;
                    }
                    hoist_indices.push(cpos);
                    hoist_defs.insert(*cv);
                }
                hoist_indices.sort_unstable();
                let mut other_defs = prefix_defs.clone();
                for v in &hoist_defs {
                    other_defs.remove(v);
                }
                for &hi in &hoist_indices {
                    if stmt_reads_any_in(f, prefix[hi], &other_defs) {
                        return None;
                    }
                }
                if prefix.iter().enumerate().any(|(idx, &s)| {
                    !hoist_indices.contains(&idx) && stmt_reads_any_in(f, s, &hoist_defs)
                }) {
                    return None;
                }
                let hoisted_bias_stmts: Vec<StmtId> =
                    hoist_indices.iter().map(|&i| prefix[i]).collect();
                let rem_prefix: Vec<StmtId> = prefix
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| !hoist_indices.contains(idx))
                    .map(|(_, &s)| s)
                    .collect();
                return Some(DivArmInfo {
                    prefix_stmts: rem_prefix,
                    hoisted_bias_stmts,
                    num: div_args[0].clone(),
                    divisor: div_k,
                    bias: bias_op,
                });
            }
            return Some(DivArmInfo {
                prefix_stmts: prefix.to_vec(),
                hoisted_bias_stmts: Vec::new(),
                num: div_args[0].clone(),
                divisor: div_k,
                bias: bias_op,
            });
        }
    }
    None
}

fn sink_common_const_div_in_seq(
    f: &mut Function,
    seq_id: SeqId,
    uses: &FxHashMap<VarId, u32>,
) -> bool {
    let orig_stmts = f.seqs[seq_id].stmts.clone();
    let mut changed = false;
    let mut new_stmts = Vec::with_capacity(orig_stmts.len());

    for sid in orig_stmts {
        // Recurse bottom-up first so nested `else if` chains sink inner-to-outer!
        let children: Vec<SeqId> = match &f.stmts[sid] {
            Stmt::If { then, else_, .. } => vec![*then, *else_],
            Stmt::Switch { cases, default, .. } => {
                let mut v: Vec<SeqId> = cases.iter().map(|c| c.body).collect();
                if let Some(d) = default {
                    v.push(*d);
                }
                v
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => vec![*body],
            Stmt::Protect { body, cleanup, .. } => vec![*body, *cleanup],
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => Vec::new(),
        };
        for c in children {
            if sink_common_const_div_in_seq(f, c, uses) {
                changed = true;
            }
        }

        if let Stmt::If {
            dst: Some(if_dst),
            cond,
            then,
            else_,
        } = f.stmts[sid].clone()
            && f.vars[if_dst].repr == Repr::I32
            && let (Some(ta), Some(ea)) =
                (match_div_arm(f, then, uses), match_div_arm(f, else_, uses))
            && ta.divisor == ea.divisor
        {
            // Push any hoisted pure bias `(cmp, If)` before the new `If`s!
            // Keep `cond` immediately adjacent to `num_if_sid` so `(cmp, If)` stays fused!
            let cond_def_pos = if let Operand::Var(cv) = &cond {
                new_stmts
                    .iter()
                    .rposition(|&s: &StmtId| f.stmts[s].dst() == Some(*cv))
            } else {
                None
            };
            let insert_at = cond_def_pos.unwrap_or(new_stmts.len());
            let mut hoisted = Vec::new();
            hoisted.extend(ta.hoisted_bias_stmts);
            hoisted.extend(ea.hoisted_bias_stmts);
            if !hoisted.is_empty() {
                new_stmts.splice(insert_at..insert_at, hoisted);
            }
            let num_v = f.vars.alloc(f.vars[if_dst].clone());
            let new_then = f.seqs.alloc(Seq {
                stmts: ta.prefix_stmts,
                term: Term::Yield(Some(ta.num)),
            });
            let new_else = f.seqs.alloc(Seq {
                stmts: ea.prefix_stmts,
                term: Term::Yield(Some(ea.num)),
            });
            let num_if_sid = f.stmts.alloc(Stmt::If {
                dst: Some(num_v),
                cond: cond.clone(),
                then: new_then,
                else_: new_else,
            });
            new_stmts.push(num_if_sid);

            let zero_bias = ta.bias == Operand::Const(Const::Int(0))
                && ea.bias == Operand::Const(Const::Int(0));
            if zero_bias {
                let div_sid = f.stmts.alloc(Stmt::Let {
                    dst: Some(if_dst),
                    value: Value::Prim {
                        op: PrimOp::Div,
                        ty: PrimTy::I32,
                        args: vec![Operand::Var(num_v), Operand::Const(Const::Int(ta.divisor))],
                    },
                    on_defect: None,
                    on_suspend: None,
                });
                new_stmts.push(div_sid);
            } else {
                // Clone the condition comparison so BOTH `num_if` and `bias_if` keep single-use
                // fused `(cmp, If)` pairs eligible for branchless `CSEL`/`CMOV`!
                let bias_cond = if let Operand::Var(cv) = &cond
                    && let Some(&csid) = new_stmts
                        .iter()
                        .rev()
                        .find(|&&s| f.stmts[s].dst() == Some(*cv))
                    && let Stmt::Let {
                        value: Value::Prim { op, ty, args },
                        on_suspend: None,
                        ..
                    } = f.stmts[csid].clone()
                {
                    let cv2 = f.vars.alloc(f.vars[*cv].clone());
                    let csid2 = f.stmts.alloc(Stmt::Let {
                        dst: Some(cv2),
                        value: Value::Prim { op, ty, args },
                        on_defect: None,
                        on_suspend: None,
                    });
                    new_stmts.push(csid2);
                    Operand::Var(cv2)
                } else {
                    cond
                };
                let bias_v = f.vars.alloc(f.vars[if_dst].clone());
                let bt_seq = f.seqs.alloc(Seq {
                    stmts: Vec::new(),
                    term: Term::Yield(Some(ta.bias)),
                });
                let be_seq = f.seqs.alloc(Seq {
                    stmts: Vec::new(),
                    term: Term::Yield(Some(ea.bias)),
                });
                let bias_if_sid = f.stmts.alloc(Stmt::If {
                    dst: Some(bias_v),
                    cond: bias_cond,
                    then: bt_seq,
                    else_: be_seq,
                });
                let q_v = f.vars.alloc(f.vars[if_dst].clone());
                let div_sid = f.stmts.alloc(Stmt::Let {
                    dst: Some(q_v),
                    value: Value::Prim {
                        op: PrimOp::Div,
                        ty: PrimTy::I32,
                        args: vec![Operand::Var(num_v), Operand::Const(Const::Int(ta.divisor))],
                    },
                    on_defect: None,
                    on_suspend: None,
                });
                let add_sid = f.stmts.alloc(Stmt::Let {
                    dst: Some(if_dst),
                    value: Value::Prim {
                        op: PrimOp::Add,
                        ty: PrimTy::I32,
                        args: vec![Operand::Var(q_v), Operand::Var(bias_v)],
                    },
                    on_defect: None,
                    on_suspend: None,
                });
                new_stmts.push(bias_if_sid);
                new_stmts.push(div_sid);
                new_stmts.push(add_sid);
            }
            changed = true;
            continue;
        }

        new_stmts.push(sid);
    }

    f.seqs[seq_id].stmts = new_stmts;
    changed
}

fn sink_common_const_div_in_function(f: &mut Function) -> u32 {
    let Some(body) = f.body else {
        return 0;
    };
    if f.suspends {
        return 0;
    }
    let mut count = 0u32;
    for _ in 0..3 {
        let mut uses = FxHashMap::default();
        count_non_rc_uses(f, body, &mut uses);
        if !sink_common_const_div_in_seq(f, body, &uses) {
            break;
        }
        count += 1;
    }
    count
}

// ============================================================================
// Pass 1b: Constant-divisor specialization for small loop helpers (e.g. `gen_ints`)
// ============================================================================

fn collect_div_rem_divisor_params(f: &Function, seq_id: SeqId, out: &mut FxHashSet<usize>) {
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                value:
                    Value::Prim {
                        op: PrimOp::Div | PrimOp::Rem,
                        ty: PrimTy::I32,
                        args,
                    },
                ..
            } => {
                if let Some(Operand::Var(v)) = args.get(1)
                    && let Some(pidx) = f.params.iter().position(|&p| p == *v)
                {
                    out.insert(pidx);
                }
            }
            Stmt::If { then, else_, .. } => {
                collect_div_rem_divisor_params(f, *then, out);
                collect_div_rem_divisor_params(f, *else_, out);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    collect_div_rem_divisor_params(f, c.body, out);
                }
                if let Some(d) = default {
                    collect_div_rem_divisor_params(f, *d, out);
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                collect_div_rem_divisor_params(f, *body, out);
            }
            Stmt::Protect { body, cleanup, .. } => {
                collect_div_rem_divisor_params(f, *body, out);
                collect_div_rem_divisor_params(f, *cleanup, out);
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
}

/// Checks that `var` is only ever referenced in `Operand` positions (never `SwitchOn`/`Field.base`/etc.),
/// so substituting `Operand::Var(var)` -> `Operand::Const(c)` throughout `f` is 100% sound.
fn var_only_used_as_operand(f: &Function, seq_id: SeqId, target: VarId) -> bool {
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let { value, .. } => match value {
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
                | Value::AsError { error: base, .. }
                    if *base == target =>
                {
                    return false;
                }
                Value::Call { callee, .. } => match callee {
                    Callee::Indirect(v) if *v == target => return false,
                    Callee::Op { handler, .. } if *handler == target => return false,
                    Callee::Direct(_) | Callee::Indirect(_) | Callee::Op { .. } => {}
                },
                Value::MakeClosure { captures, .. } if captures.contains(&target) => return false,
                Value::EvExtend { base, bindings }
                    if *base == Some(target) || bindings.iter().any(|&(_, h)| h == target) =>
                {
                    return false;
                }
                Value::Handler { ops, .. } if ops.contains(&target) => return false,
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
                | Value::Coerce(_) => {}
            },
            Stmt::If { then, else_, .. } => {
                if !var_only_used_as_operand(f, *then, target)
                    || !var_only_used_as_operand(f, *else_, target)
                {
                    return false;
                }
            }
            Stmt::Switch {
                on, cases, default, ..
            } => {
                if matches!(*on, SwitchOn::Tag(v) | SwitchOn::Lit(v) if v == target) {
                    return false;
                }
                if cases
                    .iter()
                    .any(|c| !var_only_used_as_operand(f, c.body, target))
                    || default.is_some_and(|d| !var_only_used_as_operand(f, d, target))
                {
                    return false;
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                if !var_only_used_as_operand(f, *body, target) {
                    return false;
                }
            }
            Stmt::Protect { body, cleanup, .. } => {
                if !var_only_used_as_operand(f, *body, target)
                    || !var_only_used_as_operand(f, *cleanup, target)
                {
                    return false;
                }
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
    true
}

fn subst_const_in_operand(op: &mut Operand, subs: &FxHashMap<VarId, Const>) {
    if let Operand::Var(v) = op
        && let Some(c) = subs.get(v)
    {
        *op = Operand::Const(c.clone());
    }
}

fn subst_consts_in_seq(f: &mut Function, seq_id: SeqId, subs: &FxHashMap<VarId, Const>) {
    let stmts = f.seqs[seq_id].stmts.clone();
    let mut kept = Vec::with_capacity(stmts.len());
    let mut const_bools: FxHashMap<VarId, bool> = FxHashMap::default();
    for sid in stmts {
        let mut drop_stmt = false;
        let mut splice_seq: Option<SeqId> = None;
        let mut children: Vec<SeqId> = Vec::new();
        match &mut f.stmts[sid] {
            Stmt::Dup(v) | Stmt::Drop(v) if subs.contains_key(v) => {
                drop_stmt = true;
            }
            Stmt::Let { dst, value, .. } => {
                match value {
                    Value::Prim { args, .. }
                    | Value::Builtin { args, .. }
                    | Value::Runtime { args, .. }
                    | Value::Make { args, .. }
                    | Value::Tuple(args)
                    | Value::Call { args, .. }
                    | Value::Fiber { args, .. } => {
                        for a in args {
                            subst_const_in_operand(a, subs);
                        }
                    }
                    Value::List { elems, tail } => {
                        for e in elems {
                            subst_const_in_operand(e, subs);
                        }
                        if let Some(t) = tail {
                            subst_const_in_operand(t, subs);
                        }
                    }
                    Value::Const(_)
                    | Value::Field { .. }
                    | Value::Tag(_)
                    | Value::Coerce(_)
                    | Value::TupleGet { .. }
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
                    | Value::IsError { .. }
                    | Value::AsError { .. } => {}
                }
                // Constant-fold integer comparisons on two constant operands (e.g. `1024 == 0`
                // from lowered division-by-zero guards after constant-divisor specialization!).
                if let Value::Prim {
                    op,
                    ty: PrimTy::I32,
                    args,
                } = value
                    && args.len() == 2
                    && let (Operand::Const(Const::Int(a)), Operand::Const(Const::Int(b))) =
                        (&args[0], &args[1])
                {
                    let folded = match op {
                        PrimOp::Eq => Some(*a == *b),
                        PrimOp::Ne => Some(*a != *b),
                        PrimOp::Lt => Some(*a < *b),
                        PrimOp::Le => Some(*a <= *b),
                        PrimOp::Gt => Some(*a > *b),
                        PrimOp::Ge => Some(*a >= *b),
                        PrimOp::Add
                        | PrimOp::Sub
                        | PrimOp::Mul
                        | PrimOp::Div
                        | PrimOp::Rem
                        | PrimOp::Neg
                        | PrimOp::Not => None,
                    };
                    if let Some(res) = folded {
                        *value = Value::Const(Const::Bool(res));
                        if let Some(d) = *dst {
                            const_bools.insert(d, res);
                        }
                    }
                }
            }
            Stmt::If {
                dst,
                cond,
                then,
                else_,
            } => {
                subst_const_in_operand(cond, subs);
                let known = match cond {
                    Operand::Const(Const::Bool(b)) => Some(*b),
                    Operand::Var(v) => const_bools.get(v).copied(),
                    _ => None,
                };
                if let Some(b) = known
                    && dst.is_none()
                {
                    let taken = if b { *then } else { *else_ };
                    if matches!(f.seqs[taken].term, Term::Yield(None)) {
                        splice_seq = Some(taken);
                    }
                }
                if splice_seq.is_none() {
                    children.push(*then);
                    children.push(*else_);
                }
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    children.push(c.body);
                }
                if let Some(d) = default {
                    children.push(*d);
                }
            }
            Stmt::Loop { inits, body, .. } => {
                for a in inits {
                    subst_const_in_operand(a, subs);
                }
                children.push(*body);
            }
            Stmt::Block { body, .. } => children.push(*body),
            Stmt::Protect { body, cleanup, .. } => {
                children.push(*body);
                children.push(*cleanup);
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
        if let Some(taken) = splice_seq {
            subst_consts_in_seq(f, taken, subs);
            kept.extend(f.seqs[taken].stmts.iter().copied());
            continue;
        }
        for c in children {
            subst_consts_in_seq(f, c, subs);
        }
        if !drop_stmt {
            kept.push(sid);
        }
    }
    f.seqs[seq_id].stmts = kept;
    match &mut f.seqs[seq_id].term {
        Term::Yield(Some(op))
        | Term::Return(Some(op))
        | Term::Break {
            value: Some(op), ..
        }
        | Term::Defect(op, _)
        | Term::Fail(op) => subst_const_in_operand(op, subs),
        Term::Recur(args) => {
            for a in args {
                subst_const_in_operand(a, subs);
            }
        }
        Term::Yield(None)
        | Term::Return(None)
        | Term::Break { value: None, .. }
        | Term::Unwind
        | Term::Unreachable => {}
    }
}

fn collect_const_div_calls_in_seq(
    f: &Function,
    caller_id: FnId,
    seq_id: SeqId,
    div_params: &FxHashMap<FnId, FxHashSet<usize>>,
    out: &mut Vec<(FnId, Vec<(usize, i32)>)>,
) {
    for &sid in &f.seqs[seq_id].stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                value:
                    Value::Call {
                        callee: Callee::Direct(cid),
                        args,
                        on_fail: None,
                        ..
                    },
                on_suspend: None,
                ..
            } if *cid != caller_id => {
                if let Some(pidxs) = div_params.get(cid) {
                    let mut consts: Vec<(usize, i32)> = pidxs
                        .iter()
                        .filter_map(|&pidx| match args.get(pidx) {
                            Some(Operand::Const(Const::Int(d))) if *d >= 2 => Some((pidx, *d)),
                            _ => None,
                        })
                        .collect();
                    if !consts.is_empty() {
                        consts.sort_unstable();
                        out.push((*cid, consts));
                    }
                }
            }
            Stmt::If { then, else_, .. } => {
                collect_const_div_calls_in_seq(f, caller_id, *then, div_params, out);
                collect_const_div_calls_in_seq(f, caller_id, *else_, div_params, out);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    collect_const_div_calls_in_seq(f, caller_id, c.body, div_params, out);
                }
                if let Some(d) = default {
                    collect_const_div_calls_in_seq(f, caller_id, *d, div_params, out);
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                collect_const_div_calls_in_seq(f, caller_id, *body, div_params, out);
            }
            Stmt::Protect { body, cleanup, .. } => {
                collect_const_div_calls_in_seq(f, caller_id, *body, div_params, out);
                collect_const_div_calls_in_seq(f, caller_id, *cleanup, div_params, out);
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
}

type ConstDivSpecKey = (FnId, Vec<(usize, i32)>);

fn rewrite_const_div_calls_in_seq(
    f: &mut Function,
    caller_id: FnId,
    seq_id: SeqId,
    div_params: &FxHashMap<FnId, FxHashSet<usize>>,
    spec_map: &FxHashMap<ConstDivSpecKey, FnId>,
) {
    let stmts = f.seqs[seq_id].stmts.clone();
    for sid in stmts {
        let mut children = Vec::new();
        match &mut f.stmts[sid] {
            Stmt::Let {
                value:
                    Value::Call {
                        callee: Callee::Direct(cid),
                        args,
                        on_fail: None,
                        ..
                    },
                on_suspend: None,
                ..
            } if *cid != caller_id => {
                if let Some(pidxs) = div_params.get(cid) {
                    let mut consts: Vec<(usize, i32)> = pidxs
                        .iter()
                        .filter_map(|&pidx| match args.get(pidx) {
                            Some(Operand::Const(Const::Int(d))) if *d >= 2 => Some((pidx, *d)),
                            _ => None,
                        })
                        .collect();
                    if !consts.is_empty() {
                        consts.sort_unstable();
                        if let Some(&spec_id) = spec_map.get(&(*cid, consts)) {
                            *cid = spec_id;
                        }
                    }
                }
            }
            Stmt::If { then, else_, .. } => {
                children.push(*then);
                children.push(*else_);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    children.push(c.body);
                }
                if let Some(d) = default {
                    children.push(*d);
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => children.push(*body),
            Stmt::Protect { body, cleanup, .. } => {
                children.push(*body);
                children.push(*cleanup);
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
        for c in children {
            rewrite_const_div_calls_in_seq(f, caller_id, c, div_params, spec_map);
        }
    }
}

/// Clones small pure functions when called with a constant `I32` divisor `>= 2` (e.g. `gen_ints`
/// called with `1024`, `60000`, `3`), replacing runtime `sdiv` with Warren magic multiplication!
fn specialize_const_divisors(m: &mut Module) -> u32 {
    let mut div_params: FxHashMap<FnId, FxHashSet<usize>> = FxHashMap::default();
    for (id, f) in m.functions.iter() {
        let Some(body) = f.body else {
            continue;
        };
        if f.external.is_some()
            || f.suspends
            || f.fails
            || f.env.is_some()
            || f.stmts.len() > MAX_INLINE_CALLEE_STMTS
        {
            continue;
        }
        let mut pidxs = FxHashSet::default();
        collect_div_rem_divisor_params(f, body, &mut pidxs);
        pidxs.retain(|&pidx| var_only_used_as_operand(f, body, f.params[pidx]));
        if !pidxs.is_empty() {
            div_params.insert(id, pidxs);
        }
    }
    if div_params.is_empty() {
        return 0;
    }

    let mut needed: Vec<(FnId, Vec<(usize, i32)>)> = Vec::new();
    for (caller_id, f) in m.functions.iter() {
        if let Some(body) = f.body {
            collect_const_div_calls_in_seq(f, caller_id, body, &div_params, &mut needed);
        }
    }
    if needed.is_empty() {
        return 0;
    }

    let mut spec_map: FxHashMap<ConstDivSpecKey, FnId> = FxHashMap::default();
    for (cid, consts) in needed {
        if spec_map.len() >= 16 {
            break;
        }
        let key = (cid, consts.clone());
        if spec_map.contains_key(&key) {
            continue;
        }
        let mut cloned = m.functions[cid].clone();
        let body = cloned.body.expect("specialized callee has body");
        let mut subs = FxHashMap::default();
        for &(pidx, d) in &consts {
            subs.insert(cloned.params[pidx], Const::Int(d));
        }
        subst_consts_in_seq(&mut cloned, body, &subs);
        cloned.name = format!("{}$spec_{}", cloned.name, spec_map.len());
        let new_id = m.functions.alloc(cloned);
        spec_map.insert(key, new_id);
    }

    let fn_ids: Vec<FnId> = m.functions.iter().map(|(id, _)| id).collect();
    for fid in fn_ids {
        if let Some(body) = m.functions[fid].body {
            rewrite_const_div_calls_in_seq(
                &mut m.functions[fid],
                fid,
                body,
                &div_params,
                &spec_map,
            );
        }
    }
    spec_map.len() as u32
}

// ============================================================================
// Pass 1: Small non-recursive callee inlining
// ============================================================================

fn seq_is_plain_unwind(f: &Function, seq_id: SeqId) -> bool {
    let seq = &f.seqs[seq_id];
    matches!(seq.term, Term::Unwind | Term::Unreachable)
        && seq
            .stmts
            .iter()
            .all(|&sid| matches!(f.stmts[sid], Stmt::Dup(_) | Stmt::Drop(_)))
}

fn seq_is_inlineable(f: &Function, seq_id: SeqId) -> bool {
    let seq = &f.seqs[seq_id];
    match &seq.term {
        Term::Yield(_)
        | Term::Return(_)
        | Term::Break { .. }
        | Term::Unwind
        | Term::Unreachable => {}
        Term::Fail(_) | Term::Recur(_) | Term::Defect(_, _) => return false,
    }
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                value,
                on_defect,
                on_suspend,
                ..
            } => {
                if on_suspend.is_some() {
                    return false;
                }
                if let Some(dseq) = on_defect
                    && !seq_is_plain_unwind(f, *dseq)
                {
                    return false;
                }
                match value {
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
                    | Value::Coerce(_) => {}
                    Value::Call { .. }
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
                    | Value::Runtime { .. } => return false,
                }
            }
            Stmt::If { then, else_, .. } => {
                if !seq_is_inlineable(f, *then) || !seq_is_inlineable(f, *else_) {
                    return false;
                }
            }
            Stmt::Switch { cases, default, .. } => {
                if cases.iter().any(|c| !seq_is_inlineable(f, c.body))
                    || default.is_some_and(|d| !seq_is_inlineable(f, d))
                {
                    return false;
                }
            }
            Stmt::Block { body, .. } => {
                if !seq_is_inlineable(f, *body) {
                    return false;
                }
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
            Stmt::Loop { .. } | Stmt::Protect { .. } => return false,
        }
    }
    true
}

fn fn_is_inlineable_callee(f: &Function) -> bool {
    let Some(body) = f.body else {
        return false;
    };
    f.external.is_none()
        && !f.constant
        && !f.suspends
        && !f.fails
        && f.env.is_none()
        && f.stmts.len() <= MAX_INLINE_CALLEE_STMTS
        && seq_is_inlineable(f, body)
        && !seq_has_defect_landing(f, body)
}

fn remap_operand(op: &Operand, var_map: &FxHashMap<VarId, VarId>) -> Operand {
    match op {
        Operand::Var(v) => Operand::Var(*var_map.get(v).unwrap_or(v)),
        Operand::Const(c) => Operand::Const(c.clone()),
    }
}

fn remap_value(val: &Value, var_map: &FxHashMap<VarId, VarId>) -> Value {
    let mut cloned = val.clone();
    cloned.for_each_var_mut(|v| {
        if let Some(&nv) = var_map.get(v) {
            *v = nv;
        }
    });
    cloned
}

fn seq_has_defect_landing(f: &Function, seq_id: SeqId) -> bool {
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let { on_defect, .. } => {
                if on_defect.is_some() {
                    return true;
                }
            }
            Stmt::If { then, else_, .. } => {
                if seq_has_defect_landing(f, *then) || seq_has_defect_landing(f, *else_) {
                    return true;
                }
            }
            Stmt::Switch { cases, default, .. } => {
                if cases.iter().any(|c| seq_has_defect_landing(f, c.body))
                    || default.is_some_and(|d| seq_has_defect_landing(f, d))
                {
                    return true;
                }
            }
            Stmt::Block { body, .. } | Stmt::Loop { body, .. } => {
                if seq_has_defect_landing(f, *body) {
                    return true;
                }
            }
            Stmt::Protect { body, cleanup, .. } => {
                if seq_has_defect_landing(f, *body) || seq_has_defect_landing(f, *cleanup) {
                    return true;
                }
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
    false
}

fn clone_callee_seq(
    caller: &mut Function,
    callee: &Function,
    seq_id: SeqId,
    ret_lbl: LabelId,
    var_map: &mut FxHashMap<VarId, VarId>,
    label_map: &mut FxHashMap<LabelId, LabelId>,
) -> SeqId {
    let old_seq = &callee.seqs[seq_id];
    let mut new_stmts = Vec::with_capacity(old_seq.stmts.len());
    for &sid in &old_seq.stmts {
        let new_stmt = match &callee.stmts[sid] {
            Stmt::Let {
                dst,
                value,
                on_defect,
                on_suspend,
                ..
            } => {
                let new_val = remap_value(value, var_map);
                let new_defect = on_defect.map(|dseq| {
                    clone_callee_seq(caller, callee, dseq, ret_lbl, var_map, label_map)
                });
                let new_dst = dst.map(|d| {
                    let nv = caller.vars.alloc(callee.vars[d].clone());
                    var_map.insert(d, nv);
                    if callee.rc_local_bases.contains(&d)
                        || (callee.vars[d].repr == Repr::Ref
                            && matches!(
                                value,
                                Value::Field { .. }
                                    | Value::TupleGet { .. }
                                    | Value::ListHead(_)
                                    | Value::ListTail(_)
                                    | Value::EnvGet { .. }
                                    | Value::Coerce(_)
                            ))
                    {
                        caller.rc_local_bases.insert(nv);
                    }
                    nv
                });
                Stmt::Let {
                    dst: new_dst,
                    value: new_val,
                    on_defect: new_defect,
                    on_suspend: on_suspend.clone(),
                }
            }
            Stmt::If {
                dst,
                cond,
                then,
                else_,
            } => {
                let new_cond = remap_operand(cond, var_map);
                let new_then = clone_callee_seq(caller, callee, *then, ret_lbl, var_map, label_map);
                let new_else =
                    clone_callee_seq(caller, callee, *else_, ret_lbl, var_map, label_map);
                let new_dst = dst.map(|d| {
                    let nv = caller.vars.alloc(callee.vars[d].clone());
                    var_map.insert(d, nv);
                    nv
                });
                Stmt::If {
                    dst: new_dst,
                    cond: new_cond,
                    then: new_then,
                    else_: new_else,
                }
            }
            Stmt::Switch {
                dst,
                on,
                cases,
                default,
            } => {
                let new_on = match *on {
                    SwitchOn::Tag(v) => SwitchOn::Tag(*var_map.get(&v).unwrap_or(&v)),
                    SwitchOn::Lit(v) => SwitchOn::Lit(*var_map.get(&v).unwrap_or(&v)),
                };
                let new_cases = cases
                    .iter()
                    .map(|c| Case {
                        keys: c.keys.clone(),
                        body: clone_callee_seq(caller, callee, c.body, ret_lbl, var_map, label_map),
                    })
                    .collect();
                let new_def = default
                    .map(|d| clone_callee_seq(caller, callee, d, ret_lbl, var_map, label_map));
                let new_dst = dst.map(|d| {
                    let nv = caller.vars.alloc(callee.vars[d].clone());
                    var_map.insert(d, nv);
                    nv
                });
                Stmt::Switch {
                    dst: new_dst,
                    on: new_on,
                    cases: new_cases,
                    default: new_def,
                }
            }
            Stmt::Block { dst, label, body } => {
                let new_lbl = caller.labels.alloc(callee.labels[*label].clone());
                label_map.insert(*label, new_lbl);
                let new_body = clone_callee_seq(caller, callee, *body, ret_lbl, var_map, label_map);
                let new_dst = dst.map(|d| {
                    let nv = caller.vars.alloc(callee.vars[d].clone());
                    var_map.insert(d, nv);
                    nv
                });
                Stmt::Block {
                    dst: new_dst,
                    label: new_lbl,
                    body: new_body,
                }
            }
            Stmt::Dup(v) => Stmt::Dup(*var_map.get(v).unwrap_or(v)),
            Stmt::Drop(v) => Stmt::Drop(*var_map.get(v).unwrap_or(v)),
            Stmt::Loop { .. } | Stmt::Protect { .. } => {
                unreachable!("verified absent by seq_is_inlineable")
            }
        };
        new_stmts.push(caller.stmts.alloc(new_stmt));
    }

    let new_term = match &old_seq.term {
        Term::Yield(op) => Term::Yield(op.as_ref().map(|o| remap_operand(o, var_map))),
        Term::Return(op) => Term::Break {
            label: ret_lbl,
            value: op.as_ref().map(|o| remap_operand(o, var_map)),
        },
        Term::Break { label, value } => Term::Break {
            label: *label_map.get(label).unwrap_or(label),
            value: value.as_ref().map(|o| remap_operand(o, var_map)),
        },
        Term::Unwind => Term::Unwind,
        Term::Unreachable => Term::Unreachable,
        Term::Fail(_) | Term::Recur(_) | Term::Defect(_, _) => {
            unreachable!("verified absent by seq_is_inlineable")
        }
    };
    caller.seqs.alloc(Seq {
        stmts: new_stmts,
        term: new_term,
    })
}

fn inline_in_seq(
    caller: &mut Function,
    caller_id: crate::FnId,
    seq_id: SeqId,
    callees: &FxHashMap<crate::FnId, Function>,
    inline_budget: &mut usize,
) {
    let orig_stmts = caller.seqs[seq_id].stmts.clone();
    let mut new_stmts = Vec::with_capacity(orig_stmts.len());

    for sid in orig_stmts {
        let inline_match = match &caller.stmts[sid] {
            Stmt::Let {
                dst,
                value:
                    Value::Call {
                        callee: Callee::Direct(cid),
                        args,
                        suspends: false,
                        on_fail: None,
                    },
                on_defect,
                on_suspend: None,
            } if *inline_budget > 0
                && *cid != caller_id
                && callees.get(cid).is_some_and(|c| {
                    c.params.len() == args.len()
                        && !c.params.iter().zip(args.iter()).any(|(&p, a)| {
                            c.vars[p].repr == Repr::Ref && matches!(a, Operand::Const(_))
                        })
                        && (on_defect.is_none()
                            || !c.body.is_some_and(|b| seq_has_defect_landing(c, b)))
                }) =>
            {
                Some((*dst, *cid, args.clone()))
            }
            Stmt::Let { .. }
            | Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Protect { .. }
            | Stmt::Dup(_)
            | Stmt::Drop(_) => None,
        };

        if let Some((dst, cid, args)) = inline_match {
            let callee = &callees[&cid];
            let callee_body = callee.body.expect("inlineable callee has body");
            *inline_budget -= 1;

            let mut var_map = FxHashMap::default();
            for (&callee_param, arg) in callee.params.iter().zip(&args) {
                match arg {
                    Operand::Var(caller_v) => {
                        var_map.insert(callee_param, *caller_v);
                    }
                    Operand::Const(c) => {
                        let tmp = caller.vars.alloc(callee.vars[callee_param].clone());
                        let let_sid = caller.stmts.alloc(Stmt::Let {
                            dst: Some(tmp),
                            value: Value::Const(c.clone()),
                            on_defect: None,
                            on_suspend: None,
                        });
                        new_stmts.push(let_sid);
                        var_map.insert(callee_param, tmp);
                    }
                }
            }
            let ret_lbl = caller.labels.alloc(LabelData {
                hint: format!("inline_{}", callee.name),
            });
            let mut label_map = FxHashMap::default();
            let cloned_body = clone_callee_seq(
                caller,
                callee,
                callee_body,
                ret_lbl,
                &mut var_map,
                &mut label_map,
            );
            let blk_sid = caller.stmts.alloc(Stmt::Block {
                dst,
                label: ret_lbl,
                body: cloned_body,
            });
            new_stmts.push(blk_sid);
            continue;
        }

        // Recurse into compound statements.
        let child_seqs: Vec<SeqId> = match &caller.stmts[sid] {
            Stmt::If { then, else_, .. } => vec![*then, *else_],
            Stmt::Switch { cases, default, .. } => {
                let mut v: Vec<SeqId> = cases.iter().map(|c| c.body).collect();
                if let Some(d) = default {
                    v.push(*d);
                }
                v
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => vec![*body],
            Stmt::Protect { body, cleanup, .. } => vec![*body, *cleanup],
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => Vec::new(),
        };
        for child in child_seqs {
            inline_in_seq(caller, caller_id, child, callees, inline_budget);
        }
        new_stmts.push(sid);
    }

    caller.seqs[seq_id].stmts = new_stmts;
}

fn inline_small_callees(m: &mut Module) -> u32 {
    let mut callees = FxHashMap::default();
    for (id, f) in m.functions.iter() {
        if fn_is_inlineable_callee(f) {
            callees.insert(id, f.clone());
        }
    }
    if callees.is_empty() {
        return 0;
    }
    let fn_ids: Vec<crate::FnId> = m.functions.iter().map(|(id, _)| id).collect();
    let mut inlined = 0u32;
    for fid in fn_ids {
        let Some(body) = m.functions[fid].body else {
            continue;
        };
        if m.functions[fid].suspends {
            continue;
        }
        let mut budget = MAX_INLINES_PER_CALLER;
        inline_in_seq(&mut m.functions[fid], fid, body, &callees, &mut budget);
        inlined += (MAX_INLINES_PER_CALLER - budget) as u32;
    }
    inlined
}

// ============================================================================
// Pass 2: `Make` -> `Switch Tag` + `Field` deforestation
// ============================================================================

fn count_operand_uses(op: &Operand, uses: &mut FxHashMap<VarId, u32>) {
    if let Operand::Var(v) = op {
        *uses.entry(*v).or_insert(0) += 1;
    }
}

/// Counts all non-RC (`Dup`/`Drop`-excluded) variable uses across a `Seq` tree.
fn count_non_rc_uses(f: &Function, seq_id: SeqId, uses: &mut FxHashMap<VarId, u32>) {
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                value, on_defect, ..
            } => {
                value.for_each_var(|v| *uses.entry(v).or_insert(0) += 1);
                if let Some(dseq) = on_defect {
                    count_non_rc_uses(f, *dseq, uses);
                }
            }
            Stmt::If {
                cond, then, else_, ..
            } => {
                count_operand_uses(cond, uses);
                count_non_rc_uses(f, *then, uses);
                count_non_rc_uses(f, *else_, uses);
            }
            Stmt::Switch {
                on, cases, default, ..
            } => {
                let sv = match *on {
                    SwitchOn::Tag(v) | SwitchOn::Lit(v) => v,
                };
                *uses.entry(sv).or_insert(0) += 1;
                for c in cases {
                    count_non_rc_uses(f, c.body, uses);
                }
                if let Some(d) = default {
                    count_non_rc_uses(f, *d, uses);
                }
            }
            Stmt::Loop { inits, body, .. } => {
                for a in inits {
                    count_operand_uses(a, uses);
                }
                count_non_rc_uses(f, *body, uses);
            }
            Stmt::Block { body, .. } => {
                count_non_rc_uses(f, *body, uses);
            }
            Stmt::Protect { body, cleanup, .. } => {
                count_non_rc_uses(f, *body, uses);
                count_non_rc_uses(f, *cleanup, uses);
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
    match &seq.term {
        Term::Yield(Some(op))
        | Term::Return(Some(op))
        | Term::Break {
            value: Some(op), ..
        }
        | Term::Fail(op)
        | Term::Defect(op, _) => count_operand_uses(op, uses),
        Term::Recur(args) => {
            for a in args {
                count_operand_uses(a, uses);
            }
        }
        Term::Yield(None)
        | Term::Return(None)
        | Term::Break { value: None, .. }
        | Term::Unwind
        | Term::Unreachable => {}
    }
}

/// Counts `Value::Field { base == target, .. }` reads in `seq_id`, returning `None` if `target`
/// is used in ANY other non-RC way inside `seq_id`.
fn count_safe_field_reads(f: &Function, seq_id: SeqId, target: VarId) -> Option<u32> {
    let seq = &f.seqs[seq_id];
    let mut count = 0u32;
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                value: Value::Field { base, .. },
                on_suspend: None,
                ..
            } if *base == target => {
                count += 1;
            }
            Stmt::Let {
                value,
                on_defect,
                on_suspend,
                ..
            } => {
                if on_suspend.is_some()
                    || matches!(
                        value,
                        Value::Call {
                            on_fail: Some(crate::OnFail::Handle { .. }),
                            ..
                        } | Value::Fiber {
                            on_fail: Some(crate::OnFail::Handle { .. }),
                            ..
                        }
                    )
                {
                    return None;
                }
                let mut bad = false;
                value.for_each_var(|v| {
                    if v == target {
                        bad = true;
                    }
                });
                if bad {
                    return None;
                }
                if let Some(dseq) = on_defect {
                    count += count_safe_field_reads(f, *dseq, target)?;
                }
            }
            Stmt::If {
                cond, then, else_, ..
            } => {
                if *cond == Operand::Var(target) {
                    return None;
                }
                count += count_safe_field_reads(f, *then, target)?;
                count += count_safe_field_reads(f, *else_, target)?;
            }
            Stmt::Switch {
                on, cases, default, ..
            } => {
                let sv = match *on {
                    SwitchOn::Tag(v) | SwitchOn::Lit(v) => v,
                };
                if sv == target {
                    return None;
                }
                for c in cases {
                    count += count_safe_field_reads(f, c.body, target)?;
                }
                if let Some(d) = default {
                    count += count_safe_field_reads(f, *d, target)?;
                }
            }
            Stmt::Loop { inits, body, .. } => {
                if inits.contains(&Operand::Var(target)) {
                    return None;
                }
                count += count_safe_field_reads(f, *body, target)?;
            }
            Stmt::Block { body, .. } => {
                count += count_safe_field_reads(f, *body, target)?;
            }
            Stmt::Protect { body, cleanup, .. } => {
                count += count_safe_field_reads(f, *body, target)?;
                count += count_safe_field_reads(f, *cleanup, target)?;
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
    let term_uses_target = match &seq.term {
        Term::Yield(Some(op))
        | Term::Return(Some(op))
        | Term::Break {
            value: Some(op), ..
        }
        | Term::Fail(op)
        | Term::Defect(op, _) => *op == Operand::Var(target),
        Term::Recur(args) => args.contains(&Operand::Var(target)),
        Term::Yield(None)
        | Term::Return(None)
        | Term::Break { value: None, .. }
        | Term::Unwind
        | Term::Unreachable => false,
    };
    if term_uses_target { None } else { Some(count) }
}

fn seq_stmt_count(f: &Function, seq_id: SeqId) -> usize {
    let seq = &f.seqs[seq_id];
    let mut n = 0usize;
    for &sid in &seq.stmts {
        n += 1;
        match &f.stmts[sid] {
            Stmt::If { then, else_, .. } => {
                n += seq_stmt_count(f, *then) + seq_stmt_count(f, *else_);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    n += seq_stmt_count(f, c.body);
                }
                if let Some(d) = default {
                    n += seq_stmt_count(f, *d);
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                n += seq_stmt_count(f, *body);
            }
            Stmt::Protect { body, cleanup, .. } => {
                n += seq_stmt_count(f, *body) + seq_stmt_count(f, *cleanup);
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
    n
}

#[derive(Clone, Copy)]
enum CaseYieldAction {
    Keep,
    BreakOut,
    ToUnreachable,
}

struct SwitchConsumer {
    cons_dst: Option<VarId>,
    /// `Some(lbl)` when the switch was wrapped in `Stmt::Block { label: lbl, .. }`.
    outer_block_lbl: Option<LabelId>,
    yield_action: CaseYieldAction,
    cases: Vec<Case>,
    default: Option<SeqId>,
}

impl SwitchConsumer {
    fn case_body_for_variant(&self, variant: usize) -> Option<SeqId> {
        for c in &self.cases {
            if c.keys.contains(&CaseKey::Variant(variant)) {
                return Some(c.body);
            }
        }
        self.default
    }

    fn max_arm_stmts(&self, f: &Function) -> usize {
        let mut m = self
            .cases
            .iter()
            .map(|c| seq_stmt_count(f, c.body))
            .max()
            .unwrap_or(0);
        if let Some(d) = self.default {
            m = m.max(seq_stmt_count(f, d));
        }
        m
    }
}

fn match_switch_consumer(f: &Function, sid: StmtId, target: VarId) -> Option<SwitchConsumer> {
    match &f.stmts[sid] {
        Stmt::Switch {
            dst,
            on: SwitchOn::Tag(v),
            cases,
            default,
        } if *v == target => Some(SwitchConsumer {
            cons_dst: *dst,
            outer_block_lbl: None,
            yield_action: CaseYieldAction::BreakOut,
            cases: cases.clone(),
            default: *default,
        }),
        Stmt::Block { dst, label, body } => {
            let bseq = &f.seqs[*body];
            let eff: Vec<StmtId> = bseq
                .stmts
                .iter()
                .copied()
                .filter(|&s| !matches!(f.stmts[s], Stmt::Dup(w) | Stmt::Drop(w) if w == target))
                .collect();
            if eff.len() != 1 {
                return None;
            }
            if let Stmt::Switch {
                dst: sw_dst,
                on: SwitchOn::Tag(v),
                cases,
                default,
            } = &f.stmts[eff[0]]
                && *v == target
            {
                let yield_action = match &bseq.term {
                    Term::Unreachable if sw_dst.is_none() => CaseYieldAction::ToUnreachable,
                    Term::Yield(None) if sw_dst.is_none() && dst.is_none() => {
                        CaseYieldAction::BreakOut
                    }
                    Term::Yield(Some(Operand::Var(yv))) if *sw_dst == Some(*yv) => {
                        CaseYieldAction::BreakOut
                    }
                    Term::Yield(_)
                    | Term::Return(_)
                    | Term::Break { .. }
                    | Term::Recur(_)
                    | Term::Fail(_)
                    | Term::Defect(_, _)
                    | Term::Unwind
                    | Term::Unreachable => return None,
                };
                Some(SwitchConsumer {
                    cons_dst: *dst,
                    outer_block_lbl: Some(*label),
                    yield_action,
                    cases: cases.clone(),
                    default: *default,
                })
            } else {
                None
            }
        }
        Stmt::Let { .. }
        | Stmt::If { .. }
        | Stmt::Switch { .. }
        | Stmt::Loop { .. }
        | Stmt::Protect { .. }
        | Stmt::Dup(_)
        | Stmt::Drop(_) => None,
    }
}

/// Checks if a producer `Stmt` defining `dst` produces its value exclusively via `Value::Make`
/// leaves (through arbitrary `If`/`Switch`/`Block` nesting) and counts the leaves.
fn verify_producer_stmt(
    f: &Function,
    sid: StmtId,
    uses: &FxHashMap<VarId, u32>,
    cons: &SwitchConsumer,
    leaves: &mut usize,
) -> bool {
    match &f.stmts[sid] {
        Stmt::Let {
            value: Value::Make { ctor, args },
            on_suspend: None,
            ..
        } => {
            // Only deforest scalar-payload constructors so removing `Make` + `Drop(target)` never
            // leaks reference fields whose ownership was transferred into `Make`.
            let all_scalar = args
                .iter()
                .all(|a| !matches!(a, Operand::Var(v) if f.vars[*v].repr == Repr::Ref));
            if all_scalar && cons.case_body_for_variant(ctor.variant).is_some() {
                *leaves += 1;
                true
            } else {
                false
            }
        }
        Stmt::If { then, else_, .. } => {
            verify_producer_seq(f, *then, None, true, uses, cons, leaves)
                && verify_producer_seq(f, *else_, None, true, uses, cons, leaves)
        }
        Stmt::Switch { cases, default, .. } => {
            cases
                .iter()
                .all(|c| verify_producer_seq(f, c.body, None, true, uses, cons, leaves))
                && default.is_none_or(|d| verify_producer_seq(f, d, None, true, uses, cons, leaves))
        }
        Stmt::Block { label, body, .. } => {
            verify_producer_seq(f, *body, Some(*label), true, uses, cons, leaves)
        }
        Stmt::Let { .. }
        | Stmt::Loop { .. }
        | Stmt::Protect { .. }
        | Stmt::Dup(_)
        | Stmt::Drop(_) => false,
    }
}

fn verify_producer_seq(
    f: &Function,
    seq_id: SeqId,
    break_lbl: Option<LabelId>,
    catch_yield: bool,
    uses: &FxHashMap<VarId, u32>,
    cons: &SwitchConsumer,
    leaves: &mut usize,
) -> bool {
    let seq = &f.seqs[seq_id];
    // Find the last non-Dup/Drop statement in `seq.stmts` if this seq yields/breaks a value.
    let produced_var = match &seq.term {
        Term::Yield(Some(Operand::Var(v))) if catch_yield => Some(*v),
        Term::Yield(_) if catch_yield => return false,
        Term::Break {
            label,
            value: Some(Operand::Var(v)),
        } if break_lbl == Some(*label) => Some(*v),
        Term::Break { label, .. } if break_lbl == Some(*label) => return false,
        Term::Yield(_)
        | Term::Return(_)
        | Term::Break { .. }
        | Term::Recur(_)
        | Term::Unwind
        | Term::Unreachable
        | Term::Fail(_)
        | Term::Defect(_, _) => None,
    };

    let last_eff_pos = seq
        .stmts
        .iter()
        .rposition(|&s| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)));

    // Any inner `Break { label: break_lbl }` inside earlier statements must also be verified!
    let check_end = if let Some(v) = produced_var {
        let Some(pos) = last_eff_pos else {
            return false;
        };
        let producer_sid = seq.stmts[pos];
        if f.stmts[producer_sid].dst() != Some(v) || uses.get(&v).copied().unwrap_or(0) != 1 {
            return false;
        }
        if !verify_producer_stmt(f, producer_sid, uses, cons, leaves) {
            return false;
        }
        if !matches!(
            f.stmts[producer_sid],
            Stmt::Let {
                value: Value::Make { .. },
                ..
            }
        ) && seq.stmts[pos + 1..]
            .iter()
            .any(|&s| !matches!(f.stmts[s], Stmt::Dup(w) | Stmt::Drop(w) if w == v))
        {
            return false;
        }
        pos
    } else {
        seq.stmts.len()
    };

    if let Some(bl) = break_lbl {
        for &sid in &seq.stmts[..check_end] {
            if !verify_inner_breaks(f, sid, bl, uses, cons, leaves) {
                return false;
            }
        }
    }
    true
}

fn verify_inner_breaks(
    f: &Function,
    sid: StmtId,
    break_lbl: LabelId,
    uses: &FxHashMap<VarId, u32>,
    cons: &SwitchConsumer,
    leaves: &mut usize,
) -> bool {
    match &f.stmts[sid] {
        Stmt::If { then, else_, .. } => {
            verify_producer_seq(f, *then, Some(break_lbl), false, uses, cons, leaves)
                && verify_producer_seq(f, *else_, Some(break_lbl), false, uses, cons, leaves)
        }
        Stmt::Switch { cases, default, .. } => {
            cases
                .iter()
                .all(|c| verify_producer_seq(f, c.body, Some(break_lbl), false, uses, cons, leaves))
                && default.is_none_or(|d| {
                    verify_producer_seq(f, d, Some(break_lbl), false, uses, cons, leaves)
                })
        }
        Stmt::Block { body, .. } => {
            verify_producer_seq(f, *body, Some(break_lbl), false, uses, cons, leaves)
        }
        Stmt::Loop { body, .. } => {
            verify_producer_seq(f, *body, Some(break_lbl), false, uses, cons, leaves)
        }
        Stmt::Protect { body, cleanup, .. } => {
            verify_producer_seq(f, *body, Some(break_lbl), false, uses, cons, leaves)
                && verify_producer_seq(f, *cleanup, Some(break_lbl), false, uses, cons, leaves)
        }
        Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => true,
    }
}

struct CaseCloneCtx<'a> {
    scrut: VarId,
    make_args: &'a [Operand],
    out_lbl: LabelId,
    var_map: FxHashMap<VarId, VarId>,
    label_map: FxHashMap<LabelId, LabelId>,
}

/// Clones a `Switch` case body into `f`, replacing `Field { base == scrut, index: k }` with
/// `make_args[k]`, dropping `Dup(scrut)`/`Drop(scrut)`, and applying `yield_action` to top-level
/// `Term::Yield`.
fn clone_case_seq_into(
    f: &mut Function,
    src_seq: SeqId,
    yield_action: CaseYieldAction,
    cctx: &mut CaseCloneCtx<'_>,
) -> (Vec<StmtId>, Term) {
    let orig_stmts = f.seqs[src_seq].stmts.clone();
    let orig_term = f.seqs[src_seq].term.clone();
    let mut new_stmts = Vec::with_capacity(orig_stmts.len());

    for sid in orig_stmts {
        let stmt = f.stmts[sid].clone();
        match stmt {
            Stmt::Dup(v) | Stmt::Drop(v) if v == cctx.scrut => {
                // Scrutinee is deforested; omit RC op on it.
            }
            Stmt::Let {
                dst,
                value: Value::Field { base, index, .. },
                on_suspend: None,
                ..
            } if base == cctx.scrut => {
                if let Some(d) = dst {
                    match &cctx.make_args[index] {
                        Operand::Var(av) => {
                            let mapped = *cctx.var_map.get(av).unwrap_or(av);
                            cctx.var_map.insert(d, mapped);
                        }
                        Operand::Const(c) => {
                            let nv = f.vars.alloc(f.vars[d].clone());
                            cctx.var_map.insert(d, nv);
                            let let_sid = f.stmts.alloc(Stmt::Let {
                                dst: Some(nv),
                                value: Value::Const(c.clone()),
                                on_defect: None,
                                on_suspend: None,
                            });
                            new_stmts.push(let_sid);
                        }
                    }
                }
            }
            Stmt::Let {
                dst,
                value,
                on_defect,
                on_suspend,
            } => {
                let new_val = remap_value(&value, &cctx.var_map);
                let new_def = on_defect.map(|dseq| {
                    let (ds, dt) = clone_case_seq_into(f, dseq, CaseYieldAction::Keep, cctx);
                    f.seqs.alloc(Seq {
                        stmts: ds,
                        term: dt,
                    })
                });
                let new_dst = dst.map(|d| {
                    let nv = f.vars.alloc(f.vars[d].clone());
                    cctx.var_map.insert(d, nv);
                    if f.rc_local_bases.contains(&d) {
                        f.rc_local_bases.insert(nv);
                    }
                    nv
                });
                let new_sid = f.stmts.alloc(Stmt::Let {
                    dst: new_dst,
                    value: new_val,
                    on_defect: new_def,
                    on_suspend,
                });
                new_stmts.push(new_sid);
            }
            Stmt::If {
                dst,
                cond,
                then,
                else_,
            } => {
                let new_cond = remap_operand(&cond, &cctx.var_map);
                let (ts, tt) = clone_case_seq_into(f, then, CaseYieldAction::Keep, cctx);
                let new_then = f.seqs.alloc(Seq {
                    stmts: ts,
                    term: tt,
                });
                let (es, et) = clone_case_seq_into(f, else_, CaseYieldAction::Keep, cctx);
                let new_else = f.seqs.alloc(Seq {
                    stmts: es,
                    term: et,
                });
                let new_dst = dst.map(|d| {
                    let nv = f.vars.alloc(f.vars[d].clone());
                    cctx.var_map.insert(d, nv);
                    nv
                });
                let new_sid = f.stmts.alloc(Stmt::If {
                    dst: new_dst,
                    cond: new_cond,
                    then: new_then,
                    else_: new_else,
                });
                new_stmts.push(new_sid);
            }
            Stmt::Switch {
                dst,
                on,
                cases,
                default,
            } => {
                let new_on = match on {
                    SwitchOn::Tag(v) => SwitchOn::Tag(*cctx.var_map.get(&v).unwrap_or(&v)),
                    SwitchOn::Lit(v) => SwitchOn::Lit(*cctx.var_map.get(&v).unwrap_or(&v)),
                };
                let new_cases = cases
                    .into_iter()
                    .map(|c| {
                        let (cs, ct) = clone_case_seq_into(f, c.body, CaseYieldAction::Keep, cctx);
                        Case {
                            keys: c.keys,
                            body: f.seqs.alloc(Seq {
                                stmts: cs,
                                term: ct,
                            }),
                        }
                    })
                    .collect();
                let new_def = default.map(|d| {
                    let (ds, dt) = clone_case_seq_into(f, d, CaseYieldAction::Keep, cctx);
                    f.seqs.alloc(Seq {
                        stmts: ds,
                        term: dt,
                    })
                });
                let new_dst = dst.map(|d| {
                    let nv = f.vars.alloc(f.vars[d].clone());
                    cctx.var_map.insert(d, nv);
                    nv
                });
                let new_sid = f.stmts.alloc(Stmt::Switch {
                    dst: new_dst,
                    on: new_on,
                    cases: new_cases,
                    default: new_def,
                });
                new_stmts.push(new_sid);
            }
            Stmt::Loop {
                dst,
                vars,
                inits,
                body,
            } => {
                let new_inits = inits
                    .iter()
                    .map(|a| remap_operand(a, &cctx.var_map))
                    .collect();
                let new_vars: Vec<VarId> = vars
                    .iter()
                    .map(|&v| {
                        let nv = f.vars.alloc(f.vars[v].clone());
                        cctx.var_map.insert(v, nv);
                        nv
                    })
                    .collect();
                let (bs, bt) = clone_case_seq_into(f, body, CaseYieldAction::Keep, cctx);
                let new_body = f.seqs.alloc(Seq {
                    stmts: bs,
                    term: bt,
                });
                let new_dst = dst.map(|d| {
                    let nv = f.vars.alloc(f.vars[d].clone());
                    cctx.var_map.insert(d, nv);
                    nv
                });
                let new_sid = f.stmts.alloc(Stmt::Loop {
                    dst: new_dst,
                    vars: new_vars,
                    inits: new_inits,
                    body: new_body,
                });
                new_stmts.push(new_sid);
            }
            Stmt::Block { dst, label, body } => {
                let new_lbl = f.labels.alloc(f.labels[label].clone());
                cctx.label_map.insert(label, new_lbl);
                let (bs, bt) = clone_case_seq_into(f, body, CaseYieldAction::Keep, cctx);
                let new_body = f.seqs.alloc(Seq {
                    stmts: bs,
                    term: bt,
                });
                let new_dst = dst.map(|d| {
                    let nv = f.vars.alloc(f.vars[d].clone());
                    cctx.var_map.insert(d, nv);
                    nv
                });
                let new_sid = f.stmts.alloc(Stmt::Block {
                    dst: new_dst,
                    label: new_lbl,
                    body: new_body,
                });
                new_stmts.push(new_sid);
            }
            Stmt::Protect { dst, body, cleanup } => {
                let (bs, bt) = clone_case_seq_into(f, body, CaseYieldAction::Keep, cctx);
                let new_body = f.seqs.alloc(Seq {
                    stmts: bs,
                    term: bt,
                });
                let (cs, ct) = clone_case_seq_into(f, cleanup, CaseYieldAction::Keep, cctx);
                let new_cleanup = f.seqs.alloc(Seq {
                    stmts: cs,
                    term: ct,
                });
                let new_dst = dst.map(|d| {
                    let nv = f.vars.alloc(f.vars[d].clone());
                    cctx.var_map.insert(d, nv);
                    nv
                });
                let new_sid = f.stmts.alloc(Stmt::Protect {
                    dst: new_dst,
                    body: new_body,
                    cleanup: new_cleanup,
                });
                new_stmts.push(new_sid);
            }
            Stmt::Dup(v) => {
                let new_sid = f
                    .stmts
                    .alloc(Stmt::Dup(*cctx.var_map.get(&v).unwrap_or(&v)));
                new_stmts.push(new_sid);
            }
            Stmt::Drop(v) => {
                let new_sid = f
                    .stmts
                    .alloc(Stmt::Drop(*cctx.var_map.get(&v).unwrap_or(&v)));
                new_stmts.push(new_sid);
            }
        }
    }

    let new_term = match orig_term {
        Term::Yield(op) => match yield_action {
            CaseYieldAction::BreakOut => Term::Break {
                label: cctx.out_lbl,
                value: op.as_ref().map(|o| remap_operand(o, &cctx.var_map)),
            },
            CaseYieldAction::ToUnreachable => Term::Unreachable,
            CaseYieldAction::Keep => {
                Term::Yield(op.as_ref().map(|o| remap_operand(o, &cctx.var_map)))
            }
        },
        Term::Return(op) => Term::Return(op.as_ref().map(|o| remap_operand(o, &cctx.var_map))),
        Term::Break { label, value } => Term::Break {
            label: *cctx.label_map.get(&label).unwrap_or(&label),
            value: value.as_ref().map(|o| remap_operand(o, &cctx.var_map)),
        },
        Term::Recur(args) => Term::Recur(
            args.iter()
                .map(|a| remap_operand(a, &cctx.var_map))
                .collect(),
        ),
        Term::Fail(op) => Term::Fail(remap_operand(&op, &cctx.var_map)),
        Term::Defect(op, loc) => Term::Defect(remap_operand(&op, &cctx.var_map), loc),
        Term::Unwind => Term::Unwind,
        Term::Unreachable => Term::Unreachable,
    };
    (new_stmts, new_term)
}

struct RewriteCtx<'a> {
    scrut: VarId,
    cons: &'a SwitchConsumer,
    out_lbl: LabelId,
    yield_action: CaseYieldAction,
    dead_vars: FxHashSet<VarId>,
}

fn rewrite_producer_stmt(f: &mut Function, sid: StmtId, rctx: &mut RewriteCtx<'_>) {
    match f.stmts[sid].clone() {
        Stmt::If {
            cond, then, else_, ..
        } => {
            f.stmts[sid] = Stmt::If {
                dst: None,
                cond,
                then,
                else_,
            };
            rewrite_producer_seq(f, then, None, true, rctx);
            rewrite_producer_seq(f, else_, None, true, rctx);
        }
        Stmt::Switch {
            on, cases, default, ..
        } => {
            f.stmts[sid] = Stmt::Switch {
                dst: None,
                on,
                cases: cases.clone(),
                default,
            };
            for c in &cases {
                rewrite_producer_seq(f, c.body, None, true, rctx);
            }
            if let Some(d) = default {
                rewrite_producer_seq(f, d, None, true, rctx);
            }
        }
        Stmt::Block { label, body, .. } => {
            f.stmts[sid] = Stmt::Block {
                dst: None,
                label,
                body,
            };
            rewrite_producer_seq(f, body, Some(label), true, rctx);
        }
        Stmt::Let { .. }
        | Stmt::Loop { .. }
        | Stmt::Protect { .. }
        | Stmt::Dup(_)
        | Stmt::Drop(_) => unreachable!("leaf Make handled in rewrite_producer_seq"),
    }
}

fn rewrite_producer_seq(
    f: &mut Function,
    seq_id: SeqId,
    break_lbl: Option<LabelId>,
    catch_yield: bool,
    rctx: &mut RewriteCtx<'_>,
) {
    let term = f.seqs[seq_id].term.clone();
    let produced_var = match &term {
        Term::Yield(Some(Operand::Var(v))) if catch_yield => Some(*v),
        Term::Break {
            label,
            value: Some(Operand::Var(v)),
        } if break_lbl == Some(*label) => Some(*v),
        Term::Yield(_)
        | Term::Return(_)
        | Term::Break { .. }
        | Term::Recur(_)
        | Term::Unwind
        | Term::Unreachable
        | Term::Fail(_)
        | Term::Defect(_, _) => None,
    };

    let stmts = f.seqs[seq_id].stmts.clone();
    let last_eff_pos = stmts
        .iter()
        .rposition(|&s| !matches!(f.stmts[s], Stmt::Dup(_) | Stmt::Drop(_)));

    let inner_end = if let Some(v) = produced_var {
        let pos = last_eff_pos.expect("verified producer stmt");
        rctx.dead_vars.insert(v);
        pos
    } else {
        stmts.len()
    };

    if let Some(bl) = break_lbl {
        for &sid in &stmts[..inner_end] {
            rewrite_inner_breaks(f, sid, bl, rctx);
        }
    }

    if produced_var.is_some() {
        let pos = last_eff_pos.expect("verified producer stmt");
        let producer_sid = stmts[pos];
        if let Stmt::Let {
            value: Value::Make { ctor, args },
            ..
        } = f.stmts[producer_sid].clone()
        {
            let case_body = rctx
                .cons
                .case_body_for_variant(ctor.variant)
                .expect("verified variant case");
            let mut cctx = CaseCloneCtx {
                scrut: rctx.scrut,
                make_args: &args,
                out_lbl: rctx.out_lbl,
                var_map: FxHashMap::default(),
                label_map: FxHashMap::default(),
            };
            let (spliced_stmts, spliced_term) =
                clone_case_seq_into(f, case_body, rctx.yield_action, &mut cctx);
            let trailing: Vec<StmtId> = stmts[pos + 1..]
                .iter()
                .copied()
                .filter(|&s| !matches!(f.stmts[s], Stmt::Dup(w) | Stmt::Drop(w) if Some(w) == produced_var))
                .collect();
            let mut updated = Vec::with_capacity(pos + trailing.len() + spliced_stmts.len());
            updated.extend_from_slice(&stmts[..pos]);
            updated.extend(trailing);
            updated.extend(spliced_stmts);
            f.seqs[seq_id].stmts = updated;
            f.seqs[seq_id].term = spliced_term;
        } else {
            rewrite_producer_stmt(f, producer_sid, rctx);
            // Compound producer stmt now routes all leaves to `out_lbl` / `Recur`; clear term!
            f.seqs[seq_id].stmts.truncate(pos + 1);
            f.seqs[seq_id].term = Term::Unreachable;
        }
    }
}

fn rewrite_inner_breaks(
    f: &mut Function,
    sid: StmtId,
    break_lbl: LabelId,
    rctx: &mut RewriteCtx<'_>,
) {
    match f.stmts[sid].clone() {
        Stmt::If { then, else_, .. } => {
            rewrite_producer_seq(f, then, Some(break_lbl), false, rctx);
            rewrite_producer_seq(f, else_, Some(break_lbl), false, rctx);
        }
        Stmt::Switch { cases, default, .. } => {
            for c in &cases {
                rewrite_producer_seq(f, c.body, Some(break_lbl), false, rctx);
            }
            if let Some(d) = default {
                rewrite_producer_seq(f, d, Some(break_lbl), false, rctx);
            }
        }
        Stmt::Block { body, .. } | Stmt::Loop { body, .. } => {
            rewrite_producer_seq(f, body, Some(break_lbl), false, rctx);
        }
        Stmt::Protect { body, cleanup, .. } => {
            rewrite_producer_seq(f, body, Some(break_lbl), false, rctx);
            rewrite_producer_seq(f, cleanup, Some(break_lbl), false, rctx);
        }
        Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => {}
    }
}

fn strip_dead_rc_in_seq(f: &mut Function, seq_id: SeqId, dead: &FxHashSet<VarId>) {
    f.seqs[seq_id].stmts.retain(|&sid| match f.stmts[sid] {
        Stmt::Dup(v) | Stmt::Drop(v) => !dead.contains(&v),
        Stmt::Let { .. }
        | Stmt::If { .. }
        | Stmt::Switch { .. }
        | Stmt::Loop { .. }
        | Stmt::Block { .. }
        | Stmt::Protect { .. } => true,
    });
    let stmts = f.seqs[seq_id].stmts.clone();
    for sid in stmts {
        let children: Vec<SeqId> = match &f.stmts[sid] {
            Stmt::If { then, else_, .. } => vec![*then, *else_],
            Stmt::Switch { cases, default, .. } => {
                let mut v: Vec<SeqId> = cases.iter().map(|c| c.body).collect();
                if let Some(d) = default {
                    v.push(*d);
                }
                v
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => vec![*body],
            Stmt::Protect { body, cleanup, .. } => vec![*body, *cleanup],
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => Vec::new(),
        };
        for c in children {
            strip_dead_rc_in_seq(f, c, dead);
        }
    }
}

fn deforest_in_seq(
    f: &mut Function,
    seq_id: SeqId,
    uses: &FxHashMap<VarId, u32>,
    dead_vars: &mut FxHashSet<VarId>,
) -> bool {
    let mut changed = false;
    let orig_stmts = f.seqs[seq_id].stmts.clone();
    let mut new_stmts = Vec::with_capacity(orig_stmts.len());
    let mut i = 0usize;

    while i < orig_stmts.len() {
        let s_prod = orig_stmts[i];
        let mut fused = false;

        if let Some(res) = f.stmts[s_prod].dst()
            && f.vars[res].repr == Repr::Ref
        {
            let mut j = i + 1;
            while j < orig_stmts.len()
                && matches!(f.stmts[orig_stmts[j]], Stmt::Dup(v) | Stmt::Drop(v) if v == res)
            {
                j += 1;
            }
            if j < orig_stmts.len()
                && let Some(cons) = match_switch_consumer(f, orig_stmts[j], res)
            {
                // Verify `res` is ONLY used by this switch tag + field reads inside its arms.
                let mut safe_uses = Some(1u32);
                for c in &cons.cases {
                    if let Some(acc) = safe_uses {
                        safe_uses = count_safe_field_reads(f, c.body, res).map(|k| acc + k);
                    }
                }
                if let (Some(acc), Some(d)) = (safe_uses, cons.default) {
                    safe_uses = count_safe_field_reads(f, d, res).map(|k| acc + k);
                }
                let total_uses = uses.get(&res).copied().unwrap_or(0);
                let mut leaves = 0usize;
                if safe_uses == Some(total_uses)
                    && verify_producer_stmt(f, s_prod, uses, &cons, &mut leaves)
                    && leaves > 0
                    && leaves.saturating_mul(cons.max_arm_stmts(f)) <= MAX_DEFOREST_EXPANSION
                {
                    let out_lbl = cons.outer_block_lbl.unwrap_or_else(|| {
                        f.labels.alloc(LabelData {
                            hint: "deforest_switch".to_owned(),
                        })
                    });
                    let yield_action = cons.yield_action;

                    if let Stmt::Let {
                        value: Value::Make { ctor, args },
                        ..
                    } = f.stmts[s_prod].clone()
                    {
                        let case_body = cons
                            .case_body_for_variant(ctor.variant)
                            .expect("verified variant case");
                        let mut cctx = CaseCloneCtx {
                            scrut: res,
                            make_args: &args,
                            out_lbl,
                            var_map: FxHashMap::default(),
                            label_map: FxHashMap::default(),
                        };
                        let (spliced_stmts, spliced_term) =
                            clone_case_seq_into(f, case_body, yield_action, &mut cctx);
                        let blk_body = f.seqs.alloc(Seq {
                            stmts: spliced_stmts,
                            term: spliced_term,
                        });
                        let blk_sid = f.stmts.alloc(Stmt::Block {
                            dst: cons.cons_dst,
                            label: out_lbl,
                            body: blk_body,
                        });
                        new_stmts.push(blk_sid);
                    } else {
                        let mut rctx = RewriteCtx {
                            scrut: res,
                            cons: &cons,
                            out_lbl,
                            yield_action,
                            dead_vars: FxHashSet::default(),
                        };
                        rctx.dead_vars.insert(res);
                        rewrite_producer_stmt(f, s_prod, &mut rctx);
                        dead_vars.extend(rctx.dead_vars);
                        let blk_body = f.seqs.alloc(Seq {
                            stmts: vec![s_prod],
                            term: Term::Unreachable,
                        });
                        let blk_sid = f.stmts.alloc(Stmt::Block {
                            dst: cons.cons_dst,
                            label: out_lbl,
                            body: blk_body,
                        });
                        new_stmts.push(blk_sid);
                    }

                    dead_vars.insert(res);
                    i = j + 1;
                    fused = true;
                    changed = true;
                }
            }
        }

        if !fused {
            let children: Vec<SeqId> = match &f.stmts[s_prod] {
                Stmt::If { then, else_, .. } => vec![*then, *else_],
                Stmt::Switch { cases, default, .. } => {
                    let mut v: Vec<SeqId> = cases.iter().map(|c| c.body).collect();
                    if let Some(d) = default {
                        v.push(*d);
                    }
                    v
                }
                Stmt::Loop { body, .. } | Stmt::Block { body, .. } => vec![*body],
                Stmt::Protect { body, cleanup, .. } => vec![*body, *cleanup],
                Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => Vec::new(),
            };
            for c in children {
                if deforest_in_seq(f, c, uses, dead_vars) {
                    changed = true;
                }
            }
            new_stmts.push(s_prod);
            i += 1;
        }
    }

    f.seqs[seq_id].stmts = new_stmts;
    changed
}

fn deforest_function(f: &mut Function) -> u32 {
    let Some(body) = f.body else {
        return 0;
    };
    if f.suspends {
        return 0;
    }
    let mut count = 0u32;
    for _ in 0..4 {
        let mut uses = FxHashMap::default();
        count_non_rc_uses(f, body, &mut uses);
        let mut dead_vars = FxHashSet::default();
        if !deforest_in_seq(f, body, &uses, &mut dead_vars) {
            break;
        }
        count += 1;
        if !dead_vars.is_empty() {
            strip_dead_rc_in_seq(f, body, &dead_vars);
        }
    }
    count
}

// ============================================================================
// Pass 4: Power-of-2 modulo strength reduction
// - Unsigned `x % 2^k` -> `x & (2^k - 1)` unconditionally.
// - Signed `x % 2^k` whose ONLY uses are `== 0` / `!= 0` -> `x & (2^k - 1)`
//   (exact in two's complement for ALL signed integers including negative values and INT_MIN!).
// ============================================================================

fn collect_rem_zero_uses(
    f: &Function,
    seq_id: SeqId,
    total_uses: &mut FxHashMap<VarId, u32>,
    zero_cmp_uses: &mut FxHashMap<VarId, u32>,
) {
    fn bump_op(total_uses: &mut FxHashMap<VarId, u32>, op: &Operand) {
        if let Operand::Var(v) = op {
            *total_uses.entry(*v).or_insert(0) += 1;
        }
    }
    let seq = &f.seqs[seq_id];
    for &sid in &seq.stmts {
        match &f.stmts[sid] {
            Stmt::Let {
                value, on_defect, ..
            } => {
                match value {
                    Value::Const(_) | Value::FnRef(_) | Value::Closure(_) => {}
                    Value::Prim { op, ty, args } => {
                        for a in args {
                            bump_op(total_uses, a);
                        }
                        if matches!(op, PrimOp::Eq | PrimOp::Ne) && args.len() == 2 {
                            let is_zero = |o: &Operand| {
                                matches!(
                                    (ty, o),
                                    (
                                        PrimTy::I32 | PrimTy::U32 | PrimTy::U8,
                                        Operand::Const(Const::Int(0)),
                                    ) | (
                                        PrimTy::I64 | PrimTy::U64,
                                        Operand::Const(Const::Int64(0)),
                                    )
                                )
                            };
                            if let Operand::Var(v) = args[0]
                                && is_zero(&args[1])
                            {
                                *zero_cmp_uses.entry(v).or_insert(0) += 1;
                            } else if let Operand::Var(v) = args[1]
                                && is_zero(&args[0])
                            {
                                *zero_cmp_uses.entry(v).or_insert(0) += 1;
                            }
                        }
                    }
                    Value::Builtin { args, .. }
                    | Value::Runtime { args, .. }
                    | Value::Make { args, .. }
                    | Value::Tuple(args)
                    | Value::Fiber { args, .. } => {
                        for a in args {
                            bump_op(total_uses, a);
                        }
                    }
                    Value::Call { callee, args, .. } => {
                        match callee {
                            Callee::Direct(_) => {}
                            Callee::Indirect(v) => {
                                *total_uses.entry(*v).or_insert(0) += 1;
                            }
                            Callee::Op { handler, .. } => {
                                *total_uses.entry(*handler).or_insert(0) += 1;
                            }
                        }
                        for a in args {
                            bump_op(total_uses, a);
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
                        *total_uses.entry(*base).or_insert(0) += 1;
                    }
                    Value::List { elems, tail } => {
                        for e in elems {
                            bump_op(total_uses, e);
                        }
                        if let Some(t) = tail {
                            bump_op(total_uses, t);
                        }
                    }
                    Value::MakeClosure { captures, .. } => {
                        for &c in captures {
                            *total_uses.entry(c).or_insert(0) += 1;
                        }
                    }
                    Value::EvExtend { base, bindings } => {
                        if let Some(b) = base {
                            *total_uses.entry(*b).or_insert(0) += 1;
                        }
                        for &(_, h) in bindings {
                            *total_uses.entry(h).or_insert(0) += 1;
                        }
                    }
                    Value::Handler { ops, .. } => {
                        for &o in ops {
                            *total_uses.entry(o).or_insert(0) += 1;
                        }
                    }
                }
                if let Some(dseq) = on_defect {
                    collect_rem_zero_uses(f, *dseq, total_uses, zero_cmp_uses);
                }
            }
            Stmt::If {
                cond, then, else_, ..
            } => {
                bump_op(total_uses, cond);
                collect_rem_zero_uses(f, *then, total_uses, zero_cmp_uses);
                collect_rem_zero_uses(f, *else_, total_uses, zero_cmp_uses);
            }
            Stmt::Switch {
                on, cases, default, ..
            } => {
                match *on {
                    SwitchOn::Tag(v) | SwitchOn::Lit(v) => {
                        *total_uses.entry(v).or_insert(0) += 1;
                    }
                }
                for c in cases {
                    collect_rem_zero_uses(f, c.body, total_uses, zero_cmp_uses);
                }
                if let Some(d) = default {
                    collect_rem_zero_uses(f, *d, total_uses, zero_cmp_uses);
                }
            }
            Stmt::Loop { inits, body, .. } => {
                for init in inits {
                    bump_op(total_uses, init);
                }
                collect_rem_zero_uses(f, *body, total_uses, zero_cmp_uses);
            }
            Stmt::Block { body, .. } => {
                collect_rem_zero_uses(f, *body, total_uses, zero_cmp_uses);
            }
            Stmt::Protect { body, cleanup, .. } => {
                collect_rem_zero_uses(f, *body, total_uses, zero_cmp_uses);
                collect_rem_zero_uses(f, *cleanup, total_uses, zero_cmp_uses);
            }
            Stmt::Dup(v) | Stmt::Drop(v) => {
                *total_uses.entry(*v).or_insert(0) += 1;
            }
        }
    }
    match &seq.term {
        Term::Yield(Some(o))
        | Term::Return(Some(o))
        | Term::Break { value: Some(o), .. }
        | Term::Defect(o, _)
        | Term::Fail(o) => bump_op(total_uses, o),
        Term::Recur(args) => {
            for a in args {
                bump_op(total_uses, a);
            }
        }
        Term::Yield(None)
        | Term::Return(None)
        | Term::Break { value: None, .. }
        | Term::Unwind
        | Term::Unreachable => {}
    }
}

fn rewrite_pow2_rem_in_function(f: &mut Function) {
    let Some(body) = f.body else {
        return;
    };
    let mut total_uses = FxHashMap::default();
    let mut zero_cmp_uses = FxHashMap::default();
    collect_rem_zero_uses(f, body, &mut total_uses, &mut zero_cmp_uses);

    for (_, stmt) in f.stmts.iter_mut() {
        let Stmt::Let {
            dst: Some(dv),
            value,
            on_defect,
            on_suspend: None,
        } = stmt
        else {
            continue;
        };
        let Value::Prim {
            op: PrimOp::Rem,
            ty,
            args,
        } = value
        else {
            continue;
        };
        if args.len() != 2 {
            continue;
        }
        let only_zero_cmp = {
            let tot = total_uses.get(dv).copied().unwrap_or(0);
            tot > 0 && zero_cmp_uses.get(dv).copied().unwrap_or(0) == tot
        };
        let replacement = match (ty, &args[1]) {
            (PrimTy::U8, Operand::Const(Const::Int(d))) => {
                let du = *d as u8;
                if du >= 2 && du.is_power_of_two() {
                    Some((Builtin::UInt8BitAnd, Const::Int((du - 1) as i32)))
                } else {
                    None
                }
            }
            (PrimTy::U32, Operand::Const(Const::Int(d))) => {
                let du = *d as u32;
                if du >= 2 && du.is_power_of_two() {
                    Some((Builtin::UIntBitAnd, Const::Int((du - 1) as i32)))
                } else {
                    None
                }
            }
            (PrimTy::U64, Operand::Const(Const::Int64(d))) => {
                let du = *d as u64;
                if du >= 2 && du.is_power_of_two() {
                    Some((Builtin::UInt64BitAnd, Const::Int64((du - 1) as i64)))
                } else {
                    None
                }
            }
            (PrimTy::I32, Operand::Const(Const::Int(d))) if only_zero_cmp => {
                if *d >= 2 && (*d as u32).is_power_of_two() {
                    Some((Builtin::IntBitAnd, Const::Int(*d - 1)))
                } else {
                    None
                }
            }
            (PrimTy::I64, Operand::Const(Const::Int64(d))) if only_zero_cmp => {
                if *d >= 2 && (*d as u64).is_power_of_two() {
                    Some((Builtin::Int64BitAnd, Const::Int64(*d - 1)))
                } else {
                    None
                }
            }
            (
                PrimTy::I32
                | PrimTy::I64
                | PrimTy::U8
                | PrimTy::U32
                | PrimTy::U64
                | PrimTy::F64
                | PrimTy::String
                | PrimTy::Pos,
                _,
            ) => None,
        };
        if let Some((bop, mask)) = replacement {
            let lhs = args[0].clone();
            *value = Value::Builtin {
                op: bop,
                args: vec![lhs, Operand::Const(mask)],
            };
            *on_defect = None;
        }
    }
}
