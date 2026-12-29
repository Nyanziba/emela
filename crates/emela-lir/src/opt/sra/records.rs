//! Closed-world scalar replacement after Heap IR lowering.
//!
//! For a private record R(a,b), replace f(R(a,b)) by f(a,b) and expand
//! loop initializers and back edges in the same order. Fields are already
//! evaluated operands. No field owns a reference, so removing the header
//! also removes exactly the corresponding Dup/Drop operations.
//!
//! A single escaping use rules out the entire type, keeping every caller
//! and callee on the same ABI. Never specialize externally observable ABIs.
use crate::{
    Callee, Function, Module, Operand, Repr, Stmt, SwitchOn, Term, Value, VarData, VarId, repr_of,
};
use emela_core::{Type, TypeId};
use rustc_hash::{FxHashMap, FxHashSet};

type FieldLayouts = FxHashMap<TypeId, Vec<(TypeId, Repr)>>;
type Fields = FxHashMap<VarId, Vec<Operand>>;

/// Expand non-escaping scalar records (`Int`, `Int64`, `UInt*`, `Float`, `Bool`, 1..=4 fields)
/// across direct calls and loop back edges in verified Heap IR.
pub fn scalarize_record_calls(m: &mut Module) {
    let mut layouts = FieldLayouts::default();
    for (_, f) in m.functions.iter() {
        for (_, v) in f.vars.iter() {
            if let Type::Enum(id, _) = m.core.ty(v.ty) {
                let def = &m.core.enums[*id];
                if let [variant] = def.variants.as_slice()
                    && !def.error
                    && !def.external
                    && def.params == 0
                    && (1..=4).contains(&variant.tys.len())
                {
                    let mut fields = Vec::with_capacity(variant.tys.len());
                    let mut all_scalar = true;
                    for &t in &variant.tys {
                        let r = repr_of(&m.core, t);
                        if matches!(r, Repr::I32 | Repr::I64 | Repr::F64) {
                            fields.push((t, r));
                        } else {
                            all_scalar = false;
                            break;
                        }
                    }
                    if all_scalar {
                        layouts.insert(v.ty, fields);
                    }
                }
            }
        }
    }
    if layouts.is_empty() {
        return;
    }
    exclude_escapes(m, &mut layouts);
    for (_, f) in m.functions.iter_mut() {
        if f.vars.iter().any(|(_, v)| layouts.contains_key(&v.ty)) {
            expand(f, &layouts);
        }
    }
}

fn exclude_escapes(m: &Module, layouts: &mut FieldLayouts) {
    let mut taken: FxHashSet<_> = m.error_shows.iter().map(|x| x.1).collect();
    for (_, f) in m.functions.iter() {
        for (_, stmt) in f.stmts.iter() {
            if let Stmt::Let {
                value: Value::FnRef(id) | Value::MakeClosure { function: id, .. },
                ..
            } = stmt
            {
                taken.insert(*id);
            }
        }
    }
    for (id, f) in m.functions.iter() {
        layouts.remove(&f.ret);
        if f.suspends || f.fails || !f.reuse.is_empty() || f.env.is_some() {
            for (_, v) in f.vars.iter() {
                layouts.remove(&v.ty);
            }
            continue;
        }
        let arity: usize = f
            .params
            .iter()
            .map(|v| layouts.get(&f.vars[*v].ty).map_or(1, Vec::len))
            .sum();
        let mut reject = |v: VarId| {
            layouts.remove(&f.vars[v].ty);
        };
        if f.exported || f.external.is_some() || taken.contains(&id) || arity > 8 {
            for &v in &f.params {
                reject(v);
            }
        }
        for (_, stmt) in f.stmts.iter() {
            if let Stmt::Let {
                dst: Some(_),
                value: Value::Make { .. },
                on_defect: None,
                on_suspend: None,
            } = stmt
            {
                // This is the only supported producer besides parameters and loop bindings.
            } else if let Some(v) = stmt.dst() {
                reject(v);
            }
            match stmt {
                Stmt::Let {
                    value: Value::Field { .. },
                    on_defect: None,
                    on_suspend: None,
                    ..
                } => {}
                Stmt::Let {
                    value:
                        Value::Call {
                            callee: Callee::Direct(g),
                            args,
                            suspends: false,
                            on_fail: None,
                        },
                    on_suspend: None,
                    ..
                } => {
                    let target = &m.functions[*g];
                    for (arg, &param) in args.iter().zip(&target.params) {
                        let ty = target.vars[param].ty;
                        if let Operand::Var(v) = arg
                            && f.vars[*v].ty != ty
                        {
                            // Erased calling conventions cannot be expanded positionally.
                            layouts.clear();
                            return;
                        }
                    }
                }
                Stmt::Let {
                    value, on_suspend, ..
                } => {
                    value.for_each_var(&mut reject);
                    if let Some(s) = on_suspend {
                        for &v in &s.saved {
                            reject(v);
                        }
                    }
                }
                Stmt::Switch {
                    on: SwitchOn::Tag(v) | SwitchOn::Lit(v),
                    ..
                } => reject(*v),
                Stmt::Loop { .. }
                | Stmt::Dup(_)
                | Stmt::Drop(_)
                | Stmt::Block { .. }
                | Stmt::If { .. }
                | Stmt::Protect { .. } => {}
            }
        }
        for (_, seq) in f.seqs.iter() {
            match &seq.term {
                Term::Return(Some(Operand::Var(v)))
                | Term::Yield(Some(Operand::Var(v)))
                | Term::Break {
                    value: Some(Operand::Var(v)),
                    ..
                }
                | Term::Fail(Operand::Var(v))
                | Term::Defect(Operand::Var(v), _) => reject(*v),
                Term::Recur(_)
                | Term::Unwind
                | Term::Unreachable
                | Term::Return(_)
                | Term::Yield(_)
                | Term::Break { .. }
                | Term::Fail(_)
                | Term::Defect(..) => {}
            }
        }
    }
}

fn operands(args: &mut Vec<Operand>, fields: &Fields) {
    *args = std::mem::take(args)
        .into_iter()
        .flat_map(|arg| {
            if let Operand::Var(v) = arg
                && let Some(xs) = fields.get(&v)
            {
                return xs.clone();
            }
            vec![arg]
        })
        .collect();
}

fn expand(f: &mut Function, layouts: &FieldLayouts) {
    let mut plan = super::Plan::default();
    let mut fields = Fields::default();
    let mut split = |v: VarId| {
        let Some(field_tys) = layouts.get(&f.vars[v].ty) else {
            return vec![v];
        };
        let vars: Vec<_> = field_tys
            .iter()
            .enumerate()
            .map(|(i, &(ty, repr))| {
                f.vars.alloc(VarData {
                    hint: format!("{}_{}", f.vars[v].hint, i),
                    ty,
                    repr,
                })
            })
            .collect();
        fields.insert(v, vars.iter().copied().map(Operand::Var).collect());
        vars
    };
    let mut borrowed = Vec::new();
    let mut params = Vec::new();
    for (i, &v) in f.params.iter().enumerate() {
        let parts = split(v);
        for &p in &parts {
            borrowed.push(v == p && f.borrowed.get(i).copied().unwrap_or(false));
        }
        params.extend(parts);
    }
    f.params = params;
    f.borrowed = borrowed;
    for (_, s) in f.stmts.iter_mut() {
        if let Stmt::Loop { vars, .. } = s {
            *vars = vars.iter().copied().flat_map(&mut split).collect();
        }
    }
    for (_, s) in f.stmts.iter() {
        if let Stmt::Let {
            dst: Some(v),
            value: Value::Make { args, .. },
            ..
        } = s
            && layouts.contains_key(&f.vars[*v].ty)
        {
            fields.insert(*v, args.clone());
        }
    }
    for (_, seq) in f.seqs.iter_mut() {
        seq.stmts.retain(|id| {
            match &mut f.stmts[*id] {
                Stmt::Let {
                    dst: Some(v),
                    value: Value::Make { .. },
                    ..
                } if fields.contains_key(v) => return false,
                Stmt::Dup(v) | Stmt::Drop(v) if fields.contains_key(v) => {
                    f.drop_kinds.remove(id);
                    return false;
                }
                Stmt::Let { dst, value, .. } => {
                    if let Value::Field { base, index, .. } = value
                        && fields.contains_key(base)
                    {
                        *value = match &fields[base][*index] {
                            Operand::Var(v) => {
                                if let Some(d) = dst {
                                    plan.substitution.insert(*d, *v);
                                }
                                return false;
                            }
                            Operand::Const(c) => Value::Const(c.clone()),
                        };
                    } else if let Value::Call {
                        callee: Callee::Direct(_),
                        args,
                        ..
                    } = value
                    {
                        operands(args, &fields);
                    }
                }
                Stmt::Loop { inits, .. } => operands(inits, &fields),
                Stmt::If { .. }
                | Stmt::Switch { .. }
                | Stmt::Block { .. }
                | Stmt::Protect { .. }
                | Stmt::Dup(_)
                | Stmt::Drop(_) => {}
            }
            true
        });
        if let Term::Recur(args) = &mut seq.term {
            operands(args, &fields);
        }
    }
    plan.apply(f);
    *f = super::compact(f);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Const, FnBuilder, Stage};
    use emela_core::{CtorRef, EnumDef, VariantDef};

    #[test]
    fn closed_calls_lose_the_allocation_and_both_rc_operations() {
        let mut core = emela_core::Module::default();
        let id = core.add_enum(EnumDef {
            name: "Point".into(),
            params: 0,
            variants: vec![VariantDef::positional("Point", vec![TypeId::INT; 2])],
            error: false,
            external: false,
        });
        let point = core.enum_type(id, vec![]);
        let ctor = CtorRef {
            enum_id: id,
            variant: 0,
        };
        let mut m = Module::new(core);
        m.stage = Stage::RefCounted;
        let mut b = FnBuilder::new(&m.core, "get");
        b.set_ret(TypeId::INT);
        let p = b.param("p", point);
        let x = b.assign(
            "x",
            TypeId::INT,
            Value::Field {
                base: p,
                ctor,
                index: 0,
            },
        );
        b.stmt(Stmt::Drop(p));
        b.term(Term::Return(Some(x.into())));
        let get = m.add(b.finish());
        let mut b = FnBuilder::new(&m.core, "caller");
        b.set_ret(TypeId::INT);
        let p = b.assign(
            "p",
            point,
            Value::Make {
                ctor,
                args: vec![Const::Int(9).into(), Const::Int(4).into()],
            },
        );
        b.stmt(Stmt::Dup(p));
        let r = b.assign(
            "r",
            TypeId::INT,
            Value::Call {
                callee: Callee::Direct(get),
                args: vec![p.into()],
                suspends: false,
                on_fail: None,
            },
        );
        b.stmt(Stmt::Drop(p));
        b.term(Term::Return(Some(r.into())));
        m.add(b.finish());
        crate::verify(&m).unwrap();
        m.functions[get].exported = true;
        scalarize_record_calls(&mut m);
        assert_eq!(m.functions[get].params.len(), 1);
        m.functions[get].exported = false;
        scalarize_record_calls(&mut m);
        crate::verify(&m).unwrap();
        assert_eq!(m.functions[get].params.len(), 2);
        for (_, f) in m.functions.iter() {
            for (_, seq) in f.seqs.iter() {
                for &s in &seq.stmts {
                    assert!(!matches!(
                        f.stmts[s],
                        Stmt::Dup(_)
                            | Stmt::Drop(_)
                            | Stmt::Let {
                                value: Value::Make { .. } | Value::Field { .. },
                                ..
                            }
                    ));
                }
            }
        }
    }
}
