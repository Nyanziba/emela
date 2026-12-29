//! Heap IR (`emela_lir`) -> Thumb-2 (ARMv7E-M, Cortex-M4/M4F) direct machine-code emitter.
//!
//! Targets:
//! - `Platform::Stm32G473Rc`: standalone Flash ELF32 at `0x0800_0000` (zero semihosting).
//! - `Platform::CortexM4Qemu`: standalone Flash ELF32 at `0x0000_0000` (ARM semihosting exit/IO).
//! - `Platform::Stm32G473RcObj`: relocatable `ET_REL` `.o` linked directly with STM32 C firmware.
//!
//! Features:
//! - **Demand-driven minimal runtime**: a runtime helper ([`Helper`]) is emitted only when emitted
//!   code branches to it, so pure and statically-resolved-effect programs carry **0 bytes** of
//!   runtime helpers.
//! - **Zero-cost static effects**: accepts modules whose `with`/`handler` operations were already
//!   devirtualized by `emela_core::opt::handlers`; rejects dynamic `EvLookup`/`Handler`/`Callee::Op`
//!   and suspension cleanly with [`AsmErrorKind::Unsupported`].
//! - **Selectable allocator** ([`AllocatorPolicy`]): `NoHeap` emits no allocator, no SRAM setup and
//!   no reference-counting code; `FixedPoolRc` and `PerceusRc` share one reference-counted SRAM
//!   pool that differ only in its size ([`heap_pool_bytes`]).
//!
//! # SRAM pool
//!
//! `r10` holds the 8-byte-aligned pool base and `r9` the bump cursor for the whole run; no emitted
//! function saves or changes them otherwise. The pool starts with the allocator state
//! ([`HEAP_STATE_BYTES`]) and is followed by contiguous blocks. A block is:
//!
//! ```text
//! +0  bits 31..16: block size in 8-byte units; bits 15..0: reference count
//! +4  live block: descriptor; free block: next free block
//! +8  payload (what a reference points to)
//! ```
//!
//! The count fits in 16 bits because every counted reference occupies at least one 4-byte word of
//! the 128 KiB SRAM. A count of 0 marks static data (Flash literals, stack-held constructors),
//! which is never counted, and a free block. The descriptor tells [`Helper::Drop`] which payload
//! words are references: `0` none, [`DESC_REF_ARRAY`] every element of an array, any other value
//! is the Flash address of `[count, offset...]`.
//!
//! Freed blocks go to a list of their exact size (up to [`MAX_BIN_UNITS`]) or to the list of large
//! blocks. When neither a list nor the bump region can serve a request, the pool is walked once,
//! adjacent free blocks are merged, and the request is retried; a second failure is the
//! out-of-memory trap.
//!
//! A defect ends the program at once (no unwinding), so defect landings are never emitted.

use std::collections::VecDeque;

use emela_core::{Builtin, CtorRef, Type};
use emela_lir::{
    Callee, CaseKey, Const, FnId, Function, LabelId, Module, OnFail, Operand, PrimOp, PrimTy, Repr,
    RuntimeOp, SeqId, Stmt, StmtId, SwitchOn, Term, Value, VarId, repr_of,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::container::elf32_arm::{self, ArmSymbol};
use crate::emit::{Run, array_elem_is_ref};
use crate::isa::thumb2::{Cond, Label, Reg, Thumb2Buf};
use crate::platform::{MemoryMap, Platform};
use crate::{AllocatorPolicy, AsmError, AsmErrorKind, AsmOutput, RuntimeConfig, RuntimeFootprint};

/// Reserve left at the top of SRAM for the Cortex-M main stack (16 KiB).
const STACK_RESERVE_BYTES: u32 = 16 * 1024;

/// ARM semihosting `SYS_EXIT_EXTENDED` exit code for defects (as on other `[target.asm]` targets).
const DEFECT_EXIT_CODE: u32 = 101;

/// Exit code of `Default_Handler` under QEMU. It differs from [`DEFECT_EXIT_CODE`] so that a
/// processor fault (such as a main stack overflow) is never mistaken for a defect.
const FAULT_EXIT_CODE: u32 = 102;

/// `BKPT` immediates of the halts on hardware, visible to an attached debugger.
const BKPT_DEFECT: u8 = 1;
const BKPT_UNREACHABLE: u8 = 2;
const BKPT_OUT_OF_MEMORY: u8 = 3;

/// Bytes before the payload of a counted object.
const BLOCK_HEADER_BYTES: u32 = 8;
/// Largest block size (in 8-byte units, header included) with a free list of its own.
const MAX_BIN_UNITS: u32 = 16;
/// Index of the free list of larger blocks, right after those of the exact sizes.
const LARGE_BIN: u32 = MAX_BIN_UNITS + 1;
/// Allocator state at the pool base: word 0 is the pool end, word `i` the head of free list `i`.
const HEAP_STATE_BYTES: u32 = (LARGE_BIN + 1) * 4;
/// Arrays of at least this many elements exceed the whole SRAM; rejecting them before computing
/// the byte size keeps `count * 4 + 4` from wrapping.
const MAX_ARRAY_ELEMS: u32 = 0x8000;
/// Descriptor of an array whose elements are references.
const DESC_REF_ARRAY: u32 = 1;

/// The byte size of the SRAM pool (allocator state included): the whole SRAM below the stack
/// reserve, capped by the budget of [`AllocatorPolicy::FixedPoolRc`].
fn heap_pool_bytes(policy: AllocatorPolicy, mem: &MemoryMap) -> u32 {
    let available = mem.sram_size.saturating_sub(STACK_RESERVE_BYTES);
    match policy {
        AllocatorPolicy::NoHeap => 0,
        AllocatorPolicy::FixedPoolRc { max_bytes } => max_bytes.min(available) & !7,
        AllocatorPolicy::PerceusRc => available & !7,
    }
}

/// Public entry point called from [`crate::compile_for_platform`].
pub(crate) fn emit_thumb2(
    m: &Module,
    run: &Run,
    platform: Platform,
    runtime: RuntimeConfig,
) -> Result<AsmOutput, Vec<AsmError>> {
    let is_obj = platform == Platform::Stm32G473RcObj;
    let is_qemu = platform == Platform::CortexM4Qemu;
    let base_addr = match platform {
        Platform::Stm32G473Rc | Platform::CortexM4Qemu => {
            platform
                .memory_map()
                .expect("bare-metal Thumb-2 platform has a memory map")
                .flash_origin
        }
        Platform::Stm32G473RcObj => 0,
        Platform::MacOsArm64
        | Platform::LinuxAarch64
        | Platform::LinuxX86_64
        | Platform::WindowsX86_64 => {
            return Err(vec![AsmError::new(
                AsmErrorKind::Unsupported,
                format!("Thumb-2 emitter cannot target {}", platform.name()),
            )]);
        }
    };

    // Pass 1 discovers whether true dynamic effect dispatch exists anywhere reachable.
    let initial_reachable = collect_reachable(m, run, None);
    let has_dynamic_dispatch = module_has_dynamic_dispatch(m, &initial_reachable);
    let dead_handler_calls = if !has_dynamic_dispatch {
        collect_dead_handler_calls(m, &initial_reachable)
    } else {
        FxHashMap::default()
    };
    // Pass 2 re-collects reachable functions excluding dead inert handler constructors/calls.
    let reachable = if !has_dynamic_dispatch {
        collect_reachable(m, run, Some(&dead_handler_calls))
    } else {
        initial_reachable
    };
    let mut errors = Vec::new();
    for &id in &reachable {
        let f = &m.functions[id];
        if f.external.is_some() && f.name != "Std.Process.set_exit_code" {
            let name = f.name.split(['$', '[']).next().unwrap_or(&f.name);
            errors.push(AsmError::new(
                AsmErrorKind::ExternalUnsupported,
                format!("external function `{name}` has no binding for target `asm` (Thumb-2)"),
            ));
        }
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    let stack_makes = collect_stack_makes(m, &reachable, &dead_handler_calls);
    let footprint = analyze_runtime_needs(
        m,
        &reachable,
        run,
        platform,
        has_dynamic_dispatch,
        &dead_handler_calls,
        &stack_makes,
    );
    if footprint.uses_dynamic_effects {
        return Err(vec![AsmError::new(
            AsmErrorKind::Unsupported,
            "Thumb-2 bare-metal backend does not support dynamic effects (`EvLookup`/`Handler`/`Callee::Op`) yet; enable optimization (`optimize = true`) for statically-resolved zero-cost effects",
        )]);
    }
    if footprint.uses_suspension {
        return Err(vec![AsmError::new(
            AsmErrorKind::Unsupported,
            "Thumb-2 bare-metal backend does not support `suspend fn` / fibers yet",
        )]);
    }
    // `validate_no_heap` has rejected allocating programs already; this keeps the guarantee local
    // should a lowering of this backend allocate where the shared validator expects none.
    if footprint.needs_heap && runtime.core.allocator == AllocatorPolicy::NoHeap {
        return Err(vec![AsmError::new(
            AsmErrorKind::Unsupported,
            format!(
                "runtime allocator `none` forbids heap allocation on {}",
                platform.name()
            ),
        )]);
    }
    if is_obj && footprint.needs_heap {
        return Err(vec![AsmError::new(
            AsmErrorKind::Unsupported,
            "STM32 relocatable `.o` output currently requires heap-free code (static effects and value types only)",
        )]);
    }

    let mut e = Thumb2Emitter::new(
        m,
        base_addr,
        is_obj,
        is_qemu,
        runtime.core.allocator,
        footprint,
        dead_handler_calls,
        stack_makes,
    );

    // Allocate labels for all reachable functions.
    for &id in &reachable {
        let lbl = e.buf.new_label();
        e.fn_labels.insert(id, lbl);
    }

    let mut vectors = None;
    if !is_obj {
        let mem = platform
            .memory_map()
            .expect("bare-metal Thumb-2 platform has a memory map");
        let reset = e.buf.new_label();
        let default_h = e.buf.new_label();
        vectors = Some((reset, default_h));

        // 16-word (64-byte) Cortex-M Vector Table at offset 0 (flash_origin).
        e.buf.emit_u32(mem.sram_origin + mem.sram_size); // Word 0: initial MSP
        // Word 1..15 patched once Reset_Handler and Default_Handler are bound.
        for _ in 1..16 {
            e.buf.emit_u32(0);
        }

        // Reset_Handler
        e.buf.bind(reset);
        if footprint.needs_heap {
            e.emit_heap_init(
                mem.sram_origin,
                heap_pool_bytes(runtime.core.allocator, &mem),
            );
        }
        e.emit_entry(run);

        // Default_Handler (HardFault / NMI / unexpected IRQ)
        e.buf.bind(default_h);
        e.emit_halt(FAULT_EXIT_CODE, BKPT_DEFECT);
    }

    // Emit all reachable functions.
    let mut exported_syms = Vec::new();
    for &id in &reachable {
        let f = &m.functions[id];
        e.buf.align4();
        let fn_start = e.buf.len();
        let lbl = e.fn_labels[&id];
        e.buf.bind(lbl);

        if f.external.is_some() {
            // `Std.Process.set_exit_code`, which lowering calls as the last action of `main`.
            if is_qemu {
                e.emit_exit_inline();
            } else if !is_obj {
                e.emit_wfi_loop();
            } else {
                e.buf.bx(Reg::Lr);
            }
        } else {
            e.emit_function(id, f);
        }

        let fn_size = (e.buf.len() - fn_start) as u32;
        if is_obj && f.exported {
            exported_syms.push(ArmSymbol {
                name: export_symbol_name(&f.name),
                offset: fn_start as u32,
                size: fn_size,
            });
        }
    }

    // Emit exactly the runtime helpers the code above (and other helpers) branch to.
    let rt_start = e.buf.len();
    e.emit_runtime_helpers();
    e.footprint.runtime_bytes = e.buf.len() - rt_start;

    if !e.errors.is_empty() {
        return Err(e.errors);
    }
    if e.helpers.contains_key(&Helper::Alloc) && !footprint.needs_heap {
        return Err(vec![AsmError::new(
            AsmErrorKind::Internal,
            "Thumb-2 code allocates although the runtime analysis found no allocation",
        )]);
    }

    // Align and emit read-only data (string literals, static constructors, descriptors).
    e.buf.align4();
    e.footprint.code_bytes = e.buf.len();
    e.emit_rodata();

    // Patch Vector Table words 1..15 for bare-metal images.
    let mut entry_vaddr = base_addr;
    if let Some((reset, default_h)) = vectors {
        let reset_off = e.buf.label_offset(reset).expect("reset bound") as u32;
        let def_off = e
            .buf
            .label_offset(default_h)
            .expect("default handler bound") as u32;
        entry_vaddr = base_addr + reset_off;
        e.buf.patch_u32(4, (base_addr + reset_off) | 1);
        for slot in 2..16 {
            e.buf.patch_u32(slot * 4, (base_addr + def_off) | 1);
        }
    }

    let (bytes, relocs) = e
        .buf
        .finish()
        .map_err(|msg| vec![AsmError::new(AsmErrorKind::Internal, msg)])?;

    if let Some(mem) = platform.memory_map()
        && bytes.len() > mem.flash_size as usize
    {
        return Err(vec![AsmError::new(
            AsmErrorKind::Unsupported,
            format!(
                "program needs {} bytes of Flash but {} has {}",
                bytes.len(),
                platform.name(),
                mem.flash_size
            ),
        )]);
    }

    let executable = if is_obj {
        elf32_arm::emit_relocatable_elf32(&bytes, &exported_syms, &relocs)
    } else {
        elf32_arm::emit_baremetal_elf32(base_addr, &bytes, entry_vaddr)
    };

    Ok(AsmOutput {
        executable,
        executable_name: platform.abi().executable_name,
        platform,
        footprint: e.footprint,
    })
}

fn export_symbol_name(name: &str) -> String {
    if name == "main" {
        return "emela_main".to_owned();
    }
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// The statements and sequences of `f` that emitted code can run, in execution order. Defect
/// landings are left out: a defect halts the program instead of entering them.
fn live_code(f: &Function) -> (Vec<StmtId>, Vec<SeqId>) {
    let mut stmts = Vec::new();
    let mut seqs = Vec::new();
    if let Some(body) = f.body {
        walk_live(f, body, &mut stmts, &mut seqs);
    }
    (stmts, seqs)
}

fn walk_live(f: &Function, seq_id: SeqId, stmts: &mut Vec<StmtId>, seqs: &mut Vec<SeqId>) {
    seqs.push(seq_id);
    for &sid in &f.seqs[seq_id].stmts {
        stmts.push(sid);
        match &f.stmts[sid] {
            Stmt::Let { value, .. } => {
                if let Value::Call {
                    on_fail: Some(OnFail::Handle { body, .. }),
                    ..
                } = value
                {
                    walk_live(f, *body, stmts, seqs);
                }
            }
            Stmt::If { then, else_, .. } => {
                walk_live(f, *then, stmts, seqs);
                walk_live(f, *else_, stmts, seqs);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    walk_live(f, c.body, stmts, seqs);
                }
                if let Some(d) = default {
                    walk_live(f, *d, stmts, seqs);
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                walk_live(f, *body, stmts, seqs);
            }
            Stmt::Protect { body, cleanup, .. } => {
                walk_live(f, *body, stmts, seqs);
                walk_live(f, *cleanup, stmts, seqs);
            }
            Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
}

/// Computes functions reachable from `run` (preserving insertion order).
/// When `dead_handler_calls` is provided, skips calls to inert handler constructors and closures
/// used solely inside `Value::Handler`.
fn collect_reachable(
    m: &Module,
    run: &Run,
    dead_handler_calls: Option<&FxHashMap<FnId, FxHashSet<StmtId>>>,
) -> Vec<FnId> {
    let mut visited = FxHashSet::default();
    let mut order = Vec::new();
    let mut stack = Vec::new();
    match run {
        Run::Main(Some(id)) => stack.push(*id),
        Run::Main(None) => {}
        Run::Tests(tests) => {
            for (_, id) in tests {
                stack.push(*id);
            }
        }
    }
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        order.push(id);
        let f = &m.functions[id];
        let dead_calls = dead_handler_calls.and_then(|map| map.get(&id));
        let handler_only = if dead_handler_calls.is_some() {
            find_handler_only_closures(f)
        } else {
            FxHashSet::default()
        };
        for sid in live_code(f).0 {
            let stmt = &f.stmts[sid];
            if dead_calls.is_some_and(|s| s.contains(&sid)) {
                continue;
            }
            match stmt {
                Stmt::Let { dst, value, .. } => match value {
                    Value::Call {
                        callee: Callee::Direct(cid),
                        ..
                    }
                    | Value::FnRef(cid) => {
                        stack.push(*cid);
                    }
                    Value::MakeClosure { function: cid, .. } => {
                        if dead_handler_calls.is_some()
                            && dst.is_some_and(|d| handler_only.contains(&d))
                        {
                            continue;
                        }
                        stack.push(*cid);
                    }
                    Value::Const(_)
                    | Value::Prim { .. }
                    | Value::Call {
                        callee: Callee::Indirect(_) | Callee::Op { .. },
                        ..
                    }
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
                    | Value::Closure(_)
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
                Stmt::If { .. }
                | Stmt::Switch { .. }
                | Stmt::Loop { .. }
                | Stmt::Block { .. }
                | Stmt::Protect { .. }
                | Stmt::Dup(_)
                | Stmt::Drop(_) => {}
            }
        }
    }
    order
}

/// Checks whether any reachable function performs true dynamic effect dispatch.
fn module_has_dynamic_dispatch(m: &Module, reachable: &[FnId]) -> bool {
    for &id in reachable {
        let f = &m.functions[id];
        for sid in live_code(f).0 {
            let stmt = &f.stmts[sid];
            if let Stmt::Let { value, .. } = stmt {
                match value {
                    Value::Call {
                        callee: Callee::Op { .. },
                        ..
                    }
                    | Value::EvLookup { .. } => return true,
                    Value::EvExtend { base, bindings }
                        if base.is_some() || !bindings.is_empty() =>
                    {
                        return true;
                    }
                    Value::Const(_)
                    | Value::Prim { .. }
                    | Value::Call {
                        callee: Callee::Direct(_) | Callee::Indirect(_),
                        ..
                    }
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
                    | Value::EvExtend { .. }
                    | Value::Handler { .. }
                    | Value::Fiber { .. }
                    | Value::IsError { .. }
                    | Value::AsError { .. }
                    | Value::Runtime { .. }
                    | Value::Coerce(_) => {}
                }
            }
        }
    }
    false
}

/// Scans reachable LIR to determine which parts of the runtime the program requires.
fn analyze_runtime_needs(
    m: &Module,
    reachable: &[FnId],
    run: &Run,
    platform: Platform,
    has_dynamic_dispatch: bool,
    dead_handler_calls: &FxHashMap<FnId, FxHashSet<StmtId>>,
    stack_makes: &FxHashMap<FnId, FxHashSet<StmtId>>,
) -> RuntimeFootprint {
    let mut p = RuntimeFootprint::default();
    let is_qemu = platform == Platform::CortexM4Qemu;
    if is_qemu && matches!(run, Run::Tests(_)) {
        p.needs_semihosting_io = true;
    }
    p.uses_dynamic_effects = has_dynamic_dispatch;

    for &id in reachable {
        let f = &m.functions[id];
        let dead_calls = dead_handler_calls.get(&id);
        let fn_stack_makes = stack_makes.get(&id);
        let handler_only_closures = if !has_dynamic_dispatch {
            find_handler_only_closures(f)
        } else {
            FxHashSet::default()
        };
        if f.suspends {
            p.uses_suspension = true;
        }
        let (stmts, seqs) = live_code(f);
        for sid in stmts {
            let stmt = &f.stmts[sid];
            if dead_calls.is_some_and(|s| s.contains(&sid)) {
                continue;
            }
            match stmt {
                Stmt::Let {
                    dst,
                    value,
                    on_suspend,
                    on_defect: _,
                } => {
                    if on_suspend.is_some() {
                        p.uses_suspension = true;
                    }
                    if !has_dynamic_dispatch
                        && matches!(value, Value::MakeClosure { .. })
                        && dst.is_some_and(|d| handler_only_closures.contains(&d))
                    {
                        continue;
                    }
                    match value {
                        Value::Const(_) => {}
                        Value::Prim { op, args, .. } => {
                            if matches!(op, PrimOp::Div | PrimOp::Rem)
                                && args.get(1).is_none_or(may_be_zero)
                            {
                                p.needs_defects = true;
                            }
                        }
                        Value::Call {
                            callee, suspends, ..
                        } => {
                            if *suspends {
                                p.uses_suspension = true;
                            }
                            if matches!(callee, Callee::Op { .. }) {
                                p.uses_dynamic_effects = true;
                            }
                        }
                        Value::Builtin { op, .. } => match op {
                            Builtin::ArrayFill
                            | Builtin::ArrayFromList
                            | Builtin::ArrayToList
                            | Builtin::ArraySet
                            | Builtin::ArraySlice
                            | Builtin::ArrayConcat
                            | Builtin::ArrayMapRange => {
                                p.needs_heap = true;
                                p.needs_arrays = true;
                                if matches!(op, Builtin::ArraySet) {
                                    p.needs_defects = true;
                                }
                            }
                            Builtin::ArrayGet => {
                                p.needs_heap = true;
                                p.needs_arrays = true;
                            }
                            Builtin::ArraySize
                            | Builtin::ArrayGetOr
                            | Builtin::ArrayStoreUnchecked
                            | Builtin::BytesGetOr
                            | Builtin::ArrayLoadUnchecked => {
                                p.needs_arrays = true;
                            }
                            Builtin::StringAppend
                            | Builtin::StringJoin
                            | Builtin::IntToString
                            | Builtin::UIntToString
                            | Builtin::UInt8ToString
                            | Builtin::Int64ToString
                            | Builtin::UInt64ToString => {
                                p.needs_heap = true;
                                p.needs_strings = true;
                            }
                            Builtin::IntShiftLeft
                            | Builtin::IntShiftRight
                            | Builtin::IntShiftRightUnsigned
                            | Builtin::UInt8ShiftLeft
                            | Builtin::UInt8ShiftRight
                            | Builtin::UIntShiftLeft
                            | Builtin::UIntShiftRight
                            | Builtin::Int64ShiftLeft
                            | Builtin::Int64ShiftRight
                            | Builtin::Int64ShiftRightUnsigned
                            | Builtin::UInt64ShiftLeft
                            | Builtin::UInt64ShiftRight => {
                                p.needs_defects = true;
                            }
                            Builtin::Panic | Builtin::Todo | Builtin::AssertFail => {
                                p.needs_defects = true;
                            }
                            Builtin::DebugPrint | Builtin::Dbg => {
                                if is_qemu {
                                    p.needs_semihosting_io = true;
                                }
                            }
                            Builtin::StringLength
                            | Builtin::StringByteSize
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
                            | Builtin::IntBitAnd
                            | Builtin::IntBitOr
                            | Builtin::IntBitXor
                            | Builtin::IntBitNot
                            | Builtin::Int64FromInt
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
                            | Builtin::FloatFloor
                            | Builtin::FloatCeil
                            | Builtin::FloatRound
                            | Builtin::FloatTruncate
                            | Builtin::BytesFromList
                            | Builtin::BytesToList
                            | Builtin::BytesSize
                            | Builtin::BytesGet
                            | Builtin::BytesSlice
                            | Builtin::BytesConcat
                            | Builtin::BytesEncodeUtf8
                            | Builtin::BytesDecodeValidUtf8
                            | Builtin::Inspect
                            | Builtin::CellNew
                            | Builtin::CellGet
                            | Builtin::CellSet
                            | Builtin::ShowString => {}
                        },
                        Value::Make { ctor, args } => {
                            // A constructor without fields is static data.
                            if !args.is_empty()
                                && emela_lir::enum_repr(&m.core, ctor.enum_id) == Repr::Ref
                                && !fn_stack_makes.is_some_and(|s| s.contains(&sid))
                            {
                                p.needs_heap = true;
                            }
                        }
                        Value::Tuple(elems) => {
                            if !elems.is_empty() {
                                p.needs_heap = true;
                            }
                        }
                        Value::List { elems, .. } => {
                            if !elems.is_empty() {
                                p.needs_heap = true;
                            }
                        }
                        Value::MakeClosure { .. } => {
                            p.needs_heap = true;
                        }
                        Value::EvLookup { .. } => {
                            p.uses_dynamic_effects = true;
                        }
                        Value::Handler { .. } => {
                            // Inert handler shell left by `opt::handlers` is erased when
                            // `!has_dynamic_dispatch`.
                        }
                        Value::EvExtend { base, bindings } => {
                            if base.is_some() || !bindings.is_empty() {
                                p.uses_dynamic_effects = true;
                            }
                        }
                        Value::Fiber { .. } => {
                            p.uses_suspension = true;
                        }
                        Value::Runtime { op, .. } => match op {
                            RuntimeOp::Defect | RuntimeOp::DefectAt => {
                                p.needs_defects = true;
                            }
                            RuntimeOp::Concat | RuntimeOp::ShowString => {
                                p.needs_heap = true;
                                p.needs_strings = true;
                            }
                            RuntimeOp::DebugPrint => {
                                if is_qemu {
                                    p.needs_semihosting_io = true;
                                }
                            }
                            RuntimeOp::Hold | RuntimeOp::Unhold | RuntimeOp::Released => {
                                p.uses_suspension = true
                            }
                            RuntimeOp::ArrayNew | RuntimeOp::ArrayOwn => {
                                p.needs_arrays = true;
                                p.needs_heap = true;
                            }
                            RuntimeOp::Release => unreachable!("release in Heap IR"),
                            RuntimeOp::Point
                            | RuntimeOp::ReleaseFailed
                            | RuntimeOp::ReleaseRaised
                            | RuntimeOp::DefectTake
                            | RuntimeOp::DefectResume => {}
                        },
                        Value::Field { .. }
                        | Value::Tag(_)
                        | Value::TupleGet { .. }
                        | Value::ListIsEmpty(_)
                        | Value::ListHead(_)
                        | Value::ListTail(_)
                        | Value::FnRef(_)
                        | Value::Closure(_)
                        | Value::EnvGet { .. }
                        | Value::IsError { .. }
                        | Value::AsError { .. }
                        | Value::Coerce(_) => {}
                    }
                }
                Stmt::If { .. }
                | Stmt::Switch { .. }
                | Stmt::Loop { .. }
                | Stmt::Block { .. }
                | Stmt::Protect { .. }
                | Stmt::Dup(_)
                | Stmt::Drop(_) => {}
            }
        }
        for seq_id in seqs {
            match f.seqs[seq_id].term {
                Term::Defect(_, _) | Term::Unwind => {
                    p.needs_defects = true;
                }
                Term::Yield(_)
                | Term::Return(_)
                | Term::Fail(_)
                | Term::Break { .. }
                | Term::Recur(_)
                | Term::Unreachable => {}
            }
        }
    }
    p
}

/// Runtime helpers, emitted on demand after the program's functions.
///
/// A helper takes arguments in `r0..r3`, returns in `r0` and preserves `r4..r11`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Helper {
    /// Ends the program with a defect. Reached by a branch.
    Defect,
    /// Ends the program because the pool cannot serve a request. Reached by a branch.
    OutOfMemory,
    /// `(string)`: writes the string to the semihosting console.
    Write0,
    /// `(payload bytes, descriptor) -> object` with a count of 1.
    Alloc,
    /// `(element count, descriptor) -> array` with its length set and its elements unset.
    AllocArray,
    /// Merges adjacent free blocks and rebuilds the free lists.
    Compact,
    /// `(reference) -> reference`: adds a reference; null and static data are left alone.
    Dup,
    /// `(reference)`: gives up a reference and frees the object with the last one.
    Drop,
    /// `(destination, source, count, array descriptor)`: copies elements, adding references.
    CopyElems,
    IntToStr,
    UintToStr,
    Concat2,
    ArrayOwn,
    ArrayFill,
    ArrayFromList,
    ArrayToList,
    ArrayGet,
    ArraySet,
    ArraySlice,
    ArrayConcat,
    ArrayMapRange,
}

/// A read-only object placed after the code.
struct Rodata {
    label: Label,
    bytes: Vec<u8>,
    /// Whether a counted reference may point to it, so that it needs a block header (count 0).
    object: bool,
}

struct Thumb2Emitter<'a> {
    m: &'a Module,
    base_addr: u32,
    is_obj: bool,
    is_qemu: bool,
    allocator: AllocatorPolicy,
    footprint: RuntimeFootprint,
    buf: Thumb2Buf,
    fn_labels: FxHashMap<FnId, Label>,
    rodata: Vec<Rodata>,
    strings: FxHashMap<String, Label>,
    /// Constructors without fields, by variant index.
    static_ctors: FxHashMap<usize, Label>,
    /// Descriptors, by the payload offsets of the references.
    descriptors: FxHashMap<Vec<u32>, Label>,
    helpers: FxHashMap<Helper, Label>,
    /// Requested helpers whose body is not emitted yet.
    helper_queue: VecDeque<Helper>,
    dead_handler_calls: FxHashMap<FnId, FxHashSet<StmtId>>,
    stack_makes: FxHashMap<FnId, FxHashSet<StmtId>>,
    errors: Vec<AsmError>,
}

/// An active loop: its head, its variables and the temporary slots of its `recur` arguments.
type LoopCtx = (Label, Vec<VarId>, Vec<u32>);

struct FnCtx {
    /// Byte offset from `sp` for each variable slot (`I32`/`Ref` = 4B, `I64` = 8B).
    slots: FxHashMap<VarId, u32>,
    /// Temporary slots reserved for each loop's parallel `Recur` argument copy (keyed by loop body `SeqId`).
    loop_temps: FxHashMap<SeqId, Vec<u32>>,
    loops: Vec<LoopCtx>,
    /// Active blocks (`label -> (end_label, dst)`).
    blocks: FxHashMap<LabelId, (Label, Option<VarId>)>,
    epilogue: Label,
    handler_only_closures: FxHashSet<VarId>,
    dead_calls: FxHashSet<StmtId>,
    /// Payload offsets from `sp` of the stack-held constructors.
    stack_make_slots: FxHashMap<StmtId, u32>,
}

/// Variant indices of the Prelude's `Option`.
const OPTION_SOME: usize = 0;
const OPTION_NONE: usize = 1;

/// The callee-saved registers most helpers use.
const SAVED_R4_R7: u16 = Reg::R4.bit() | Reg::R5.bit() | Reg::R6.bit() | Reg::R7.bit();
const SAVED_R4_R8: u16 = SAVED_R4_R7 | Reg::R8.bit();

impl<'a> Thumb2Emitter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        m: &'a Module,
        base_addr: u32,
        is_obj: bool,
        is_qemu: bool,
        allocator: AllocatorPolicy,
        footprint: RuntimeFootprint,
        dead_handler_calls: FxHashMap<FnId, FxHashSet<StmtId>>,
        stack_makes: FxHashMap<FnId, FxHashSet<StmtId>>,
    ) -> Self {
        Self {
            m,
            base_addr,
            is_obj,
            is_qemu,
            allocator,
            footprint,
            buf: Thumb2Buf::new(),
            fn_labels: FxHashMap::default(),
            rodata: Vec::new(),
            strings: FxHashMap::default(),
            static_ctors: FxHashMap::default(),
            descriptors: FxHashMap::default(),
            helpers: FxHashMap::default(),
            helper_queue: VecDeque::new(),
            dead_handler_calls,
            stack_makes,
            errors: Vec::new(),
        }
    }

    fn unsupported(&mut self, message: String) {
        self.errors
            .push(AsmError::new(AsmErrorKind::Unsupported, message));
    }

    // ---- Read-only data ----

    fn add_rodata(&mut self, bytes: Vec<u8>, object: bool) -> Label {
        let label = self.buf.new_label();
        self.rodata.push(Rodata {
            label,
            bytes,
            object,
        });
        label
    }

    fn intern_string(&mut self, s: &str) -> Label {
        if let Some(&lbl) = self.strings.get(s) {
            return lbl;
        }
        let mut blob = Vec::with_capacity(4 + s.len() + 1);
        blob.extend_from_slice(&(s.len() as u32).to_le_bytes());
        blob.extend_from_slice(s.as_bytes());
        blob.push(0); // SYS_WRITE0 reads up to a NUL.
        let lbl = self.add_rodata(blob, true);
        self.strings.insert(s.to_owned(), lbl);
        lbl
    }

    /// The static object of a constructor without fields: only its tag.
    fn static_ctor(&mut self, variant: usize) -> Label {
        if let Some(&lbl) = self.static_ctors.get(&variant) {
            return lbl;
        }
        let lbl = self.add_rodata((variant as u32).to_le_bytes().to_vec(), true);
        self.static_ctors.insert(variant, lbl);
        lbl
    }

    /// Loads the descriptor of an object whose references are at the payload offsets `refs`.
    fn load_descriptor(&mut self, rd: Reg, refs: &[u32]) {
        if refs.is_empty() {
            self.buf.mov_imm32(rd, 0);
            return;
        }
        let lbl = if let Some(&lbl) = self.descriptors.get(refs) {
            lbl
        } else {
            let mut blob = (refs.len() as u32).to_le_bytes().to_vec();
            for off in refs {
                blob.extend_from_slice(&off.to_le_bytes());
            }
            let lbl = self.add_rodata(blob, false);
            self.descriptors.insert(refs.to_vec(), lbl);
            lbl
        };
        self.load_data_addr(rd, lbl);
    }

    fn load_data_addr(&mut self, rd: Reg, lbl: Label) {
        self.buf
            .mov_label_addr(rd, lbl, self.base_addr, false, self.is_obj);
    }

    fn emit_rodata(&mut self) {
        for blob in std::mem::take(&mut self.rodata) {
            self.buf.align4();
            if blob.object && self.footprint.needs_heap {
                self.buf.emit_bytes(&[0; BLOCK_HEADER_BYTES as usize]);
            }
            self.buf.bind(blob.label);
            self.buf.emit_bytes(&blob.bytes);
        }
    }

    // ---- Program start and end ----

    /// Emits ARM semihosting `SYS_EXIT_EXTENDED (0x20)` with exit code in `r0`.
    fn emit_exit_inline(&mut self) {
        // Parameter block on stack: [ADP_Stopped_ApplicationExit = 0x20026, exit_code]
        self.buf.subw(Reg::Sp, Reg::Sp, 8);
        self.buf.mov_imm32(Reg::R1, 0x0002_0026);
        self.buf.str_imm12(Reg::R1, Reg::Sp, 0);
        self.buf.str_imm12(Reg::R0, Reg::Sp, 4);
        self.buf.mov_imm32(Reg::R0, 0x20); // SYS_EXIT_EXTENDED
        self.buf.mov_reg(Reg::R1, Reg::Sp);
        self.buf.bkpt(0xAB);
        self.emit_wfi_loop();
    }

    fn emit_wfi_loop(&mut self) {
        let halt = self.buf.new_label();
        self.buf.bind(halt);
        self.buf.wfi();
        self.buf.b(halt);
    }

    /// Ends the program abnormally: exits with `code` under QEMU; on hardware stops at
    /// `BKPT #bkpt` and spins.
    fn emit_halt(&mut self, code: u32, bkpt: u8) {
        if self.is_qemu {
            self.buf.mov_imm32(Reg::R0, code);
            self.emit_exit_inline();
        } else {
            self.buf.bkpt(bkpt);
            let spin = self.buf.new_label();
            self.buf.bind(spin);
            self.buf.b(spin);
        }
    }

    /// Sets up `r9`, `r10` and the allocator state of a pool of `pool_bytes` at `origin`. A pool
    /// too small for the state holds no block, so every allocation is the out-of-memory trap.
    fn emit_heap_init(&mut self, origin: u32, pool_bytes: u32) {
        let end = origin + pool_bytes.max(HEAP_STATE_BYTES);
        self.buf.mov_imm32(Reg::R10, origin);
        self.buf.mov_imm32(Reg::R9, origin + HEAP_STATE_BYTES);
        self.buf.mov_imm32(Reg::R0, end);
        self.buf.str_imm12(Reg::R0, Reg::R10, 0);
        self.emit_clear_bins();
    }

    /// Empties every free list. Clobbers `r0` and `r1`.
    fn emit_clear_bins(&mut self) {
        self.buf.mov_imm32(Reg::R0, 0);
        self.buf.mov_imm32(Reg::R1, 1);
        let lp = self.buf.new_label();
        self.buf.bind(lp);
        self.buf.str_reg_lsl(Reg::R0, Reg::R10, Reg::R1, 2);
        self.buf.addw(Reg::R1, Reg::R1, 1);
        self.buf.cmp_imm8(Reg::R1, (LARGE_BIN + 1) as u8);
        self.buf.b_cond(Cond::Ne, lp);
    }

    fn emit_entry(&mut self, run: &Run) {
        match run {
            Run::Main(None) => {
                self.buf.mov_imm32(Reg::R0, 0);
            }
            Run::Main(Some(main_id)) => {
                let lbl = self.fn_labels[main_id];
                let ret_ty = self.m.functions[*main_id].ret;
                self.buf.bl(lbl);
                let ret_repr = repr_of(&self.m.core, ret_ty);
                let is_exit_code = matches!(
                    self.m.core.ty(ret_ty),
                    Type::Enum(id, _) if self.m.core.enums[*id].name.ends_with("ExitCode")
                );
                if ret_repr == Repr::I32 {
                    // Keep return value in r0 as exit code.
                } else if is_exit_code && ret_repr == Repr::Ref {
                    self.buf.ldr_imm12(Reg::R0, Reg::R0, 4);
                } else {
                    self.buf.mov_imm32(Reg::R0, 0);
                }
            }
            Run::Tests(tests) => {
                for (name, id) in tests {
                    let lbl = self.fn_labels[id];
                    self.buf.bl(lbl);
                    if repr_of(&self.m.core, self.m.functions[*id].ret) == Repr::Ref {
                        self.emit_drop_r0();
                    }
                    if self.is_qemu {
                        let slbl = self.intern_string(&format!("PASS {name}\n"));
                        self.load_data_addr(Reg::R0, slbl);
                        self.call_helper(Helper::Write0);
                    }
                }
                self.buf.mov_imm32(Reg::R0, 0);
            }
        }
        if self.is_qemu {
            self.emit_exit_inline();
        } else {
            self.emit_wfi_loop();
        }
    }

    // ---- Runtime helpers ----

    /// The label of `h`, whose body is emitted after the program's functions.
    fn helper(&mut self, h: Helper) -> Label {
        if let Some(&lbl) = self.helpers.get(&h) {
            return lbl;
        }
        let lbl = self.buf.new_label();
        self.helpers.insert(h, lbl);
        self.helper_queue.push_back(h);
        lbl
    }

    fn call_helper(&mut self, h: Helper) {
        let lbl = self.helper(h);
        self.buf.bl(lbl);
    }

    /// Adds a reference to the object in `r0`, which stays there. Without a heap every reference
    /// is static, so nothing is emitted.
    fn emit_dup_r0(&mut self) {
        if self.footprint.needs_heap {
            self.call_helper(Helper::Dup);
        }
    }

    /// Gives up a reference to the object in `r0`.
    fn emit_drop_r0(&mut self) {
        if self.footprint.needs_heap {
            self.call_helper(Helper::Drop);
        }
    }

    fn emit_runtime_helpers(&mut self) {
        while let Some(h) = self.helper_queue.pop_front() {
            self.buf.align4();
            let lbl = self.helpers[&h];
            self.buf.bind(lbl);
            match h {
                Helper::Defect => self.emit_halt(DEFECT_EXIT_CODE, BKPT_DEFECT),
                Helper::OutOfMemory => self.emit_out_of_memory_helper(),
                Helper::Write0 => {
                    self.buf.addw(Reg::R1, Reg::R0, 4);
                    self.buf.mov_imm32(Reg::R0, 4); // SYS_WRITE0
                    self.buf.bkpt(0xAB);
                    self.buf.bx(Reg::Lr);
                }
                Helper::Alloc => self.emit_alloc_helper(),
                Helper::AllocArray => self.emit_alloc_array_helper(),
                Helper::Compact => self.emit_compact_helper(),
                Helper::Dup => self.emit_dup_helper(),
                Helper::Drop => self.emit_drop_helper(),
                Helper::CopyElems => self.emit_copy_elems_helper(),
                Helper::IntToStr => self.emit_int_to_str_helper(true),
                Helper::UintToStr => self.emit_int_to_str_helper(false),
                Helper::Concat2 => self.emit_concat2_helper(),
                Helper::ArrayOwn => self.emit_array_own_helper(),
                Helper::ArrayFill => self.emit_array_fill_helper(),
                Helper::ArrayFromList => self.emit_array_from_list_helper(),
                Helper::ArrayToList => self.emit_array_to_list_helper(),
                Helper::ArrayGet => self.emit_array_get_helper(),
                Helper::ArraySet => self.emit_array_set_helper(),
                Helper::ArraySlice => self.emit_array_slice_helper(),
                Helper::ArrayConcat => self.emit_array_concat_helper(),
                Helper::ArrayMapRange => self.emit_array_map_range_helper(),
            }
        }
    }

    fn emit_out_of_memory_helper(&mut self) {
        if self.is_qemu {
            let msg = match self.allocator {
                AllocatorPolicy::FixedPoolRc { .. } => {
                    "error: out of memory: fixed pool limit exceeded\n"
                }
                AllocatorPolicy::NoHeap | AllocatorPolicy::PerceusRc => {
                    "error: out of memory: SRAM exhausted\n"
                }
            };
            let lbl = self.intern_string(msg);
            self.load_data_addr(Reg::R0, lbl);
            self.call_helper(Helper::Write0);
        }
        self.emit_halt(DEFECT_EXIT_CODE, BKPT_OUT_OF_MEMORY);
    }

    /// Pushes the free block `block` of `units` (both kept) onto its list, clobbering `idx` and
    /// `tmp`. `idx` may be `units`.
    fn emit_push_free(&mut self, block: Reg, units: Reg, idx: Reg, tmp: Reg) {
        if idx != units {
            self.buf.mov_reg(idx, units);
        }
        self.buf.cmp_imm8(units, MAX_BIN_UNITS as u8);
        self.buf.it(Cond::Hi);
        self.buf.movw(idx, LARGE_BIN as u16);
        self.buf.ldr_reg_lsl(tmp, Reg::R10, idx, 2);
        self.buf.str_imm12(tmp, block, 4);
        self.buf.str_reg_lsl(block, Reg::R10, idx, 2);
    }

    fn emit_alloc_helper(&mut self) {
        let retry = self.buf.new_label();
        let large = self.buf.new_label();
        let search = self.buf.new_label();
        let found = self.buf.new_label();
        let carve = self.buf.new_label();
        let tail = self.buf.new_label();
        let bump = self.buf.new_label();
        let init = self.buf.new_label();
        let exhausted = self.buf.new_label();
        let oom = self.helper(Helper::OutOfMemory);
        let saved = Reg::R4.bit() | Reg::R5.bit() | Reg::R6.bit();
        self.buf.push(saved | Reg::Lr.bit());
        // r4 = block size in units, r5 = descriptor, r6 = whether the pool was compacted.
        self.buf
            .addw(Reg::R4, Reg::R0, (BLOCK_HEADER_BYTES + 7) as u16);
        self.buf.lsr_imm(Reg::R4, Reg::R4, 3);
        self.buf.mov_reg(Reg::R5, Reg::R1);
        self.buf.mov_imm32(Reg::R6, 0);

        self.buf.bind(retry);
        self.buf.cmp_imm8(Reg::R4, MAX_BIN_UNITS as u8);
        self.buf.b_cond(Cond::Hi, large);
        self.buf.ldr_reg_lsl(Reg::R0, Reg::R10, Reg::R4, 2);
        self.buf.cmp_imm8(Reg::R0, 0);
        self.buf.b_cond(Cond::Eq, large);
        self.buf.ldr_imm12(Reg::R1, Reg::R0, 4);
        self.buf.str_reg_lsl(Reg::R1, Reg::R10, Reg::R4, 2);
        self.buf.b(init);

        // First fit among the large blocks. r1 = previous block; the head of the list is at
        // offset 4 of the pseudo block that precedes it in the allocator state.
        self.buf.bind(large);
        self.buf.addw(Reg::R1, Reg::R10, (LARGE_BIN * 4 - 4) as u16);
        self.buf.bind(search);
        self.buf.ldr_imm12(Reg::R0, Reg::R1, 4);
        self.buf.cmp_imm8(Reg::R0, 0);
        self.buf.b_cond(Cond::Eq, bump);
        self.buf.ldr_imm12(Reg::R2, Reg::R0, 0);
        self.buf.lsr_imm(Reg::R2, Reg::R2, 16);
        self.buf.cmp_reg(Reg::R2, Reg::R4);
        self.buf.b_cond(Cond::Cs, found);
        self.buf.mov_reg(Reg::R1, Reg::R0);
        self.buf.b(search);

        // The request takes the end of the block; r2 = units that stay free at its start.
        self.buf.bind(found);
        self.buf.sub_reg(Reg::R2, Reg::R2, Reg::R4);
        self.buf.cmp_imm8(Reg::R2, MAX_BIN_UNITS as u8);
        self.buf.b_cond(Cond::Hi, carve);
        self.buf.ldr_imm12(Reg::R3, Reg::R0, 4);
        self.buf.str_imm12(Reg::R3, Reg::R1, 4);
        self.buf.cmp_imm8(Reg::R2, 0);
        self.buf.b_cond(Cond::Eq, init);
        self.buf.lsl_imm(Reg::R3, Reg::R2, 16);
        self.buf.str_imm12(Reg::R3, Reg::R0, 0);
        self.buf.ldr_reg_lsl(Reg::R3, Reg::R10, Reg::R2, 2);
        self.buf.str_imm12(Reg::R3, Reg::R0, 4);
        self.buf.str_reg_lsl(Reg::R0, Reg::R10, Reg::R2, 2);
        self.buf.b(tail);
        self.buf.bind(carve);
        self.buf.lsl_imm(Reg::R3, Reg::R2, 16);
        self.buf.str_imm12(Reg::R3, Reg::R0, 0);
        self.buf.bind(tail);
        self.buf.lsl_imm(Reg::R2, Reg::R2, 3);
        self.buf.add_reg(Reg::R0, Reg::R0, Reg::R2);
        self.buf.b(init);

        self.buf.bind(bump);
        self.buf.lsl_imm(Reg::R2, Reg::R4, 3);
        self.buf.add_reg(Reg::R2, Reg::R9, Reg::R2);
        self.buf.ldr_imm12(Reg::R3, Reg::R10, 0);
        self.buf.cmp_reg(Reg::R2, Reg::R3);
        self.buf.b_cond(Cond::Hi, exhausted);
        self.buf.mov_reg(Reg::R0, Reg::R9);
        self.buf.mov_reg(Reg::R9, Reg::R2);

        self.buf.bind(init);
        self.buf.lsl_imm(Reg::R2, Reg::R4, 16);
        self.buf.addw(Reg::R2, Reg::R2, 1);
        self.buf.str_imm12(Reg::R2, Reg::R0, 0);
        self.buf.str_imm12(Reg::R5, Reg::R0, 4);
        self.buf.addw(Reg::R0, Reg::R0, BLOCK_HEADER_BYTES as u16);
        self.buf.pop(saved | Reg::Pc.bit());

        self.buf.bind(exhausted);
        self.buf.cmp_imm8(Reg::R6, 0);
        self.buf.b_cond(Cond::Ne, oom);
        self.buf.mov_imm32(Reg::R6, 1);
        self.call_helper(Helper::Compact);
        self.buf.b(retry);
    }

    fn emit_alloc_array_helper(&mut self) {
        let oom = self.helper(Helper::OutOfMemory);
        self.buf.mov_imm32(Reg::R2, MAX_ARRAY_ELEMS);
        self.buf.cmp_reg(Reg::R0, Reg::R2);
        self.buf.b_cond(Cond::Cs, oom);
        self.buf.push(Reg::R4.bit() | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.lsl_imm(Reg::R0, Reg::R0, 2);
        self.buf.addw(Reg::R0, Reg::R0, 4);
        self.call_helper(Helper::Alloc);
        self.buf.str_imm12(Reg::R4, Reg::R0, 0);
        self.buf.pop(Reg::R4.bit() | Reg::Pc.bit());
    }

    fn emit_compact_helper(&mut self) {
        let walk = self.buf.new_label();
        let extend = self.buf.new_label();
        let close = self.buf.new_label();
        let last = self.buf.new_label();
        let done = self.buf.new_label();
        self.buf.push(SAVED_R4_R7 | Reg::Lr.bit());
        self.emit_clear_bins();
        self.buf.addw(Reg::R4, Reg::R10, HEAP_STATE_BYTES as u16);

        self.buf.bind(walk);
        self.buf.cmp_reg(Reg::R4, Reg::R9);
        self.buf.b_cond(Cond::Cs, done);
        self.buf.ldr_imm12(Reg::R5, Reg::R4, 0);
        self.buf.lsr_imm(Reg::R6, Reg::R5, 16);
        self.buf.lsl_imm(Reg::R7, Reg::R6, 3);
        self.buf.add_reg(Reg::R7, Reg::R4, Reg::R7); // r7 = next block
        self.buf.uxth(Reg::R5, Reg::R5);
        self.buf.cmp_imm8(Reg::R5, 0);
        self.buf.b_cond(Cond::Eq, extend);
        self.buf.mov_reg(Reg::R4, Reg::R7);
        self.buf.b(walk);

        // r4 = first block of a free run, r6 = its units so far, r7 = the block after it.
        self.buf.bind(extend);
        self.buf.cmp_reg(Reg::R7, Reg::R9);
        self.buf.b_cond(Cond::Cs, last);
        self.buf.ldr_imm12(Reg::R1, Reg::R7, 0);
        self.buf.uxth(Reg::R2, Reg::R1);
        self.buf.cmp_imm8(Reg::R2, 0);
        self.buf.b_cond(Cond::Ne, close);
        self.buf.lsr_imm(Reg::R1, Reg::R1, 16);
        self.buf.add_reg(Reg::R6, Reg::R6, Reg::R1);
        self.buf.lsl_imm(Reg::R1, Reg::R1, 3);
        self.buf.add_reg(Reg::R7, Reg::R7, Reg::R1);
        self.buf.b(extend);

        self.buf.bind(close);
        self.buf.lsl_imm(Reg::R1, Reg::R6, 16);
        self.buf.str_imm12(Reg::R1, Reg::R4, 0);
        self.emit_push_free(Reg::R4, Reg::R6, Reg::R1, Reg::R2);
        self.buf.mov_reg(Reg::R4, Reg::R7);
        self.buf.b(walk);

        // A free run at the end goes back to the bump region.
        self.buf.bind(last);
        self.buf.mov_reg(Reg::R9, Reg::R4);
        self.buf.bind(done);
        self.buf.pop(SAVED_R4_R7 | Reg::Pc.bit());
    }

    /// Loads the header word of the object `obj` into `hdr` and its count into `count`, and
    /// branches to `skip` when `obj` is null or static.
    fn emit_load_count(&mut self, obj: Reg, hdr: Reg, count: Reg, skip: Label) {
        self.buf.cmp_imm8(obj, 0);
        self.buf.b_cond(Cond::Eq, skip);
        self.buf.ldr_imm8_neg(hdr, obj, 8);
        self.buf.uxth(count, hdr);
        self.buf.cmp_imm8(count, 0);
        self.buf.b_cond(Cond::Eq, skip);
    }

    fn emit_dup_helper(&mut self) {
        let done = self.buf.new_label();
        self.emit_load_count(Reg::R0, Reg::R1, Reg::R2, done);
        self.buf.addw(Reg::R1, Reg::R1, 1);
        self.buf.str_imm8_neg(Reg::R1, Reg::R0, 8);
        self.buf.bind(done);
        self.buf.bx(Reg::Lr);
    }

    /// Objects that die while their owner is freed wait in a list threaded through their count
    /// field (the distance from the pool base in units), so freeing uses constant stack.
    fn emit_drop_helper(&mut self) {
        let ret = self.buf.new_label();
        let object = self.buf.new_label();
        let table = self.buf.new_label();
        let fields = self.buf.new_label();
        let elem = self.buf.new_label();
        let child = self.buf.new_label();
        let dead = self.buf.new_label();
        let first = self.buf.new_label();
        let release = self.buf.new_label();
        let last = self.buf.new_label();
        let done = self.buf.new_label();
        self.emit_load_count(Reg::R0, Reg::R1, Reg::R2, ret);
        self.buf.subw(Reg::R1, Reg::R1, 1);
        self.buf.str_imm8_neg(Reg::R1, Reg::R0, 8);
        self.buf.cmp_imm8(Reg::R2, 1);
        self.buf.b_cond(Cond::Ne, ret);

        self.buf.push(SAVED_R4_R8 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0); // the dead object
        self.buf.mov_imm32(Reg::R5, 0); // the dead objects waiting

        self.buf.bind(object);
        self.buf.ldr_imm8_neg(Reg::R6, Reg::R4, 4); // descriptor
        self.buf.cmp_imm8(Reg::R6, 0);
        self.buf.b_cond(Cond::Eq, release);
        self.buf.cmp_imm8(Reg::R6, DESC_REF_ARRAY as u8);
        self.buf.b_cond(Cond::Ne, table);
        self.buf.ldr_imm12(Reg::R7, Reg::R4, 0); // r7 = references left
        self.buf.b(fields);
        self.buf.bind(table);
        self.buf.ldr_imm12(Reg::R7, Reg::R6, 0);

        self.buf.bind(fields);
        self.buf.cmp_imm8(Reg::R7, 0);
        self.buf.b_cond(Cond::Eq, release);
        self.buf.cmp_imm8(Reg::R6, DESC_REF_ARRAY as u8);
        self.buf.b_cond(Cond::Eq, elem);
        self.buf.ldr_reg_lsl(Reg::R8, Reg::R6, Reg::R7, 2);
        self.buf.ldr_reg_lsl(Reg::R0, Reg::R4, Reg::R8, 0);
        self.buf.b(child);
        self.buf.bind(elem);
        self.buf.ldr_reg_lsl(Reg::R0, Reg::R4, Reg::R7, 2);
        self.buf.bind(child);
        self.buf.subw(Reg::R7, Reg::R7, 1);
        self.emit_load_count(Reg::R0, Reg::R1, Reg::R2, fields);
        self.buf.subw(Reg::R1, Reg::R1, 1);
        self.buf.cmp_imm8(Reg::R2, 1);
        self.buf.b_cond(Cond::Eq, dead);
        self.buf.str_imm8_neg(Reg::R1, Reg::R0, 8);
        self.buf.b(fields);
        self.buf.bind(dead);
        self.buf.cmp_imm8(Reg::R5, 0);
        self.buf.b_cond(Cond::Eq, first);
        self.buf.sub_reg(Reg::R2, Reg::R5, Reg::R10);
        self.buf.lsr_imm(Reg::R2, Reg::R2, 3);
        self.buf.add_reg(Reg::R1, Reg::R1, Reg::R2);
        self.buf.bind(first);
        self.buf.str_imm8_neg(Reg::R1, Reg::R0, 8);
        self.buf.mov_reg(Reg::R5, Reg::R0);
        self.buf.b(fields);

        self.buf.bind(release);
        self.buf.subw(Reg::R0, Reg::R4, BLOCK_HEADER_BYTES as u16);
        self.buf.ldr_imm12(Reg::R1, Reg::R0, 0);
        self.buf.lsr_imm(Reg::R1, Reg::R1, 16);
        self.buf.lsl_imm(Reg::R2, Reg::R1, 16);
        self.buf.str_imm12(Reg::R2, Reg::R0, 0);
        self.emit_push_free(Reg::R0, Reg::R1, Reg::R1, Reg::R2);
        self.buf.cmp_imm8(Reg::R5, 0);
        self.buf.b_cond(Cond::Eq, done);
        self.buf.mov_reg(Reg::R4, Reg::R5);
        self.buf.ldr_imm8_neg(Reg::R1, Reg::R4, 8);
        self.buf.uxth(Reg::R1, Reg::R1);
        self.buf.cmp_imm8(Reg::R1, 0);
        self.buf.b_cond(Cond::Eq, last);
        self.buf.lsl_imm(Reg::R1, Reg::R1, 3);
        self.buf.add_reg(Reg::R5, Reg::R10, Reg::R1);
        self.buf.b(object);
        self.buf.bind(last);
        self.buf.mov_imm32(Reg::R5, 0);
        self.buf.b(object);

        self.buf.bind(done);
        self.buf.pop(SAVED_R4_R8 | Reg::Pc.bit());
        self.buf.bind(ret);
        self.buf.bx(Reg::Lr);
    }

    /// Adds a reference to `r0` when the array descriptor in `desc` marks its elements.
    fn emit_dup_elem(&mut self, desc: Reg) {
        let skip = self.buf.new_label();
        self.buf.cmp_imm8(desc, DESC_REF_ARRAY as u8);
        self.buf.b_cond(Cond::Ne, skip);
        self.call_helper(Helper::Dup);
        self.buf.bind(skip);
    }

    fn emit_copy_elems_helper(&mut self) {
        let lp = self.buf.new_label();
        let done = self.buf.new_label();
        self.buf.push(SAVED_R4_R7 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.mov_reg(Reg::R5, Reg::R1);
        self.buf.mov_reg(Reg::R6, Reg::R2);
        self.buf.mov_reg(Reg::R7, Reg::R3);
        self.buf.bind(lp);
        self.buf.cmp_imm8(Reg::R6, 0);
        self.buf.b_cond(Cond::Eq, done);
        self.buf.ldr_imm12(Reg::R0, Reg::R5, 0);
        self.buf.str_imm12(Reg::R0, Reg::R4, 0);
        self.emit_dup_elem(Reg::R7);
        self.buf.addw(Reg::R4, Reg::R4, 4);
        self.buf.addw(Reg::R5, Reg::R5, 4);
        self.buf.subw(Reg::R6, Reg::R6, 1);
        self.buf.b(lp);
        self.buf.bind(done);
        self.buf.pop(SAVED_R4_R7 | Reg::Pc.bit());
    }

    /// `(number) -> string`: the decimal digits, read as signed or unsigned.
    fn emit_int_to_str_helper(&mut self, signed: bool) {
        self.buf.push(SAVED_R4_R7 | Reg::Lr.bit());
        self.buf.subw(Reg::Sp, Reg::Sp, 16); // scratch buffer for up to 12 chars
        self.buf.mov_imm32(Reg::R4, 0); // is_neg = 0
        self.buf.mov_reg(Reg::R5, Reg::R0); // unsigned magnitude
        if signed {
            let nonneg = self.buf.new_label();
            self.buf.cmp_imm8(Reg::R0, 0);
            self.buf.b_cond(Cond::Ge, nonneg);
            self.buf.mov_imm32(Reg::R4, 1);
            self.buf.rsb_imm0(Reg::R5, Reg::R0); // handles INT_MIN cleanly as u32 0x80000000!
            self.buf.bind(nonneg);
        }
        self.buf.mov_imm32(Reg::R6, 0); // len = 0
        self.buf.mov_imm32(Reg::R7, 10);
        let lp = self.buf.new_label();
        self.buf.bind(lp);
        self.buf.udiv(Reg::R1, Reg::R5, Reg::R7); // q
        self.buf.mls(Reg::R2, Reg::R1, Reg::R7, Reg::R5); // rem
        self.buf.addw(Reg::R2, Reg::R2, b'0' as u16);
        self.buf.add_reg(Reg::R3, Reg::Sp, Reg::R6);
        self.buf.strb_imm12(Reg::R2, Reg::R3, 0);
        self.buf.addw(Reg::R6, Reg::R6, 1);
        self.buf.mov_reg(Reg::R5, Reg::R1);
        self.buf.cmp_imm8(Reg::R5, 0);
        self.buf.b_cond(Cond::Ne, lp);
        if signed {
            let no_minus = self.buf.new_label();
            self.buf.cmp_imm8(Reg::R4, 0);
            self.buf.b_cond(Cond::Eq, no_minus);
            self.buf.mov_imm32(Reg::R2, b'-' as u32);
            self.buf.add_reg(Reg::R3, Reg::Sp, Reg::R6);
            self.buf.strb_imm12(Reg::R2, Reg::R3, 0);
            self.buf.addw(Reg::R6, Reg::R6, 1);
            self.buf.bind(no_minus);
        }
        // Allocate 4 + len + 1 bytes
        self.buf.addw(Reg::R0, Reg::R6, 5);
        self.buf.mov_imm32(Reg::R1, 0);
        self.call_helper(Helper::Alloc);
        self.buf.str_imm12(Reg::R6, Reg::R0, 0); // len
        // Reverse copy digits from stack [sp + r6 - 1 - i] -> [r0 + 4 + i]
        self.buf.mov_imm32(Reg::R1, 0);
        let cp = self.buf.new_label();
        let cp_done = self.buf.new_label();
        self.buf.bind(cp);
        self.buf.cmp_reg(Reg::R1, Reg::R6);
        self.buf.b_cond(Cond::Ge, cp_done);
        self.buf.sub_reg(Reg::R2, Reg::R6, Reg::R1);
        self.buf.subw(Reg::R2, Reg::R2, 1);
        self.buf.add_reg(Reg::R2, Reg::Sp, Reg::R2);
        self.buf.ldrb_imm12(Reg::R2, Reg::R2, 0);
        self.buf.add_reg(Reg::R3, Reg::R0, Reg::R1);
        self.buf.strb_imm12(Reg::R2, Reg::R3, 4);
        self.buf.addw(Reg::R1, Reg::R1, 1);
        self.buf.b(cp);
        self.buf.bind(cp_done);
        self.buf.mov_imm32(Reg::R2, 0);
        self.buf.add_reg(Reg::R3, Reg::R0, Reg::R6);
        self.buf.strb_imm12(Reg::R2, Reg::R3, 4);
        self.buf.addw(Reg::Sp, Reg::Sp, 16);
        self.buf.pop(SAVED_R4_R7 | Reg::Pc.bit());
    }

    /// `(string, string) -> string`. Borrows both.
    fn emit_concat2_helper(&mut self) {
        self.buf.push(SAVED_R4_R7 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.mov_reg(Reg::R5, Reg::R1);
        self.buf.ldr_imm12(Reg::R6, Reg::R4, 0); // len_a
        self.buf.ldr_imm12(Reg::R7, Reg::R5, 0); // len_b
        self.buf.add_reg(Reg::R0, Reg::R6, Reg::R7);
        self.buf.addw(Reg::R0, Reg::R0, 5);
        self.buf.mov_imm32(Reg::R1, 0);
        self.call_helper(Helper::Alloc);
        self.buf.add_reg(Reg::R1, Reg::R6, Reg::R7);
        self.buf.str_imm12(Reg::R1, Reg::R0, 0);
        // Copy a
        self.buf.mov_imm32(Reg::R1, 0);
        let lp1 = self.buf.new_label();
        let d1 = self.buf.new_label();
        self.buf.bind(lp1);
        self.buf.cmp_reg(Reg::R1, Reg::R6);
        self.buf.b_cond(Cond::Cs, d1);
        self.buf.add_reg(Reg::R2, Reg::R4, Reg::R1);
        self.buf.ldrb_imm12(Reg::R2, Reg::R2, 4);
        self.buf.add_reg(Reg::R3, Reg::R0, Reg::R1);
        self.buf.strb_imm12(Reg::R2, Reg::R3, 4);
        self.buf.addw(Reg::R1, Reg::R1, 1);
        self.buf.b(lp1);
        self.buf.bind(d1);
        // Copy b
        self.buf.mov_imm32(Reg::R1, 0);
        let lp2 = self.buf.new_label();
        let d2 = self.buf.new_label();
        self.buf.bind(lp2);
        self.buf.cmp_reg(Reg::R1, Reg::R7);
        self.buf.b_cond(Cond::Cs, d2);
        self.buf.add_reg(Reg::R2, Reg::R5, Reg::R1);
        self.buf.ldrb_imm12(Reg::R2, Reg::R2, 4);
        self.buf.add_reg(Reg::R3, Reg::R0, Reg::R6);
        self.buf.add_reg(Reg::R3, Reg::R3, Reg::R1);
        self.buf.strb_imm12(Reg::R2, Reg::R3, 4);
        self.buf.addw(Reg::R1, Reg::R1, 1);
        self.buf.b(lp2);
        self.buf.bind(d2);
        self.buf.mov_imm32(Reg::R2, 0);
        self.buf.add_reg(Reg::R3, Reg::R0, Reg::R6);
        self.buf.add_reg(Reg::R3, Reg::R3, Reg::R7);
        self.buf.strb_imm12(Reg::R2, Reg::R3, 4);
        self.buf.pop(SAVED_R4_R7 | Reg::Pc.bit());
    }

    /// `(list, array descriptor) -> array`. Borrows the list.
    fn emit_array_from_list_helper(&mut self) {
        let count = self.buf.new_label();
        let counted = self.buf.new_label();
        let lp = self.buf.new_label();
        let done = self.buf.new_label();
        self.buf.push(SAVED_R4_R7 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.mov_reg(Reg::R7, Reg::R1);
        self.buf.mov_imm32(Reg::R0, 0);
        self.buf.mov_reg(Reg::R2, Reg::R4);
        self.buf.bind(count);
        self.buf.cmp_imm8(Reg::R2, 0);
        self.buf.b_cond(Cond::Eq, counted);
        self.buf.addw(Reg::R0, Reg::R0, 1);
        self.buf.ldr_imm12(Reg::R2, Reg::R2, 4);
        self.buf.b(count);
        self.buf.bind(counted);
        self.call_helper(Helper::AllocArray);
        self.buf.mov_reg(Reg::R5, Reg::R0);
        self.buf.mov_imm32(Reg::R6, 1); // word index of the next element
        self.buf.bind(lp);
        self.buf.cmp_imm8(Reg::R4, 0);
        self.buf.b_cond(Cond::Eq, done);
        self.buf.ldr_imm12(Reg::R0, Reg::R4, 0);
        self.buf.str_reg_lsl(Reg::R0, Reg::R5, Reg::R6, 2);
        self.emit_dup_elem(Reg::R7);
        self.buf.addw(Reg::R6, Reg::R6, 1);
        self.buf.ldr_imm12(Reg::R4, Reg::R4, 4);
        self.buf.b(lp);
        self.buf.bind(done);
        self.buf.mov_reg(Reg::R0, Reg::R5);
        self.buf.pop(SAVED_R4_R7 | Reg::Pc.bit());
    }

    /// `(array, list cell descriptor) -> list`. Borrows the array.
    fn emit_array_to_list_helper(&mut self) {
        let lp = self.buf.new_label();
        let done = self.buf.new_label();
        self.buf.push(SAVED_R4_R8 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.mov_reg(Reg::R7, Reg::R1);
        self.buf.ldr_imm8_neg(Reg::R8, Reg::R4, 4);
        self.buf.ldr_imm12(Reg::R5, Reg::R4, 0); // word index of the next element, from the end
        self.buf.mov_imm32(Reg::R6, 0); // the list so far
        self.buf.bind(lp);
        self.buf.cmp_imm8(Reg::R5, 0);
        self.buf.b_cond(Cond::Eq, done);
        self.buf.mov_imm32(Reg::R0, 8);
        self.buf.mov_reg(Reg::R1, Reg::R7);
        self.call_helper(Helper::Alloc);
        self.buf.str_imm12(Reg::R6, Reg::R0, 4);
        self.buf.mov_reg(Reg::R6, Reg::R0);
        self.buf.ldr_reg_lsl(Reg::R0, Reg::R4, Reg::R5, 2);
        self.buf.str_imm12(Reg::R0, Reg::R6, 0);
        self.emit_dup_elem(Reg::R8);
        self.buf.subw(Reg::R5, Reg::R5, 1);
        self.buf.b(lp);
        self.buf.bind(done);
        self.buf.mov_reg(Reg::R0, Reg::R6);
        self.buf.pop(SAVED_R4_R8 | Reg::Pc.bit());
    }

    /// `(array, index, descriptor of Some) -> Option`. Borrows the array.
    fn emit_array_get_helper(&mut self) {
        let none_lbl = self.static_ctor(OPTION_NONE);
        let oob = self.buf.new_label();
        self.buf.ldr_imm12(Reg::R3, Reg::R0, 0);
        self.buf.cmp_reg(Reg::R1, Reg::R3);
        self.buf.b_cond(Cond::Cs, oob); // unsigned >= catches < 0 and >= len
        let saved = Reg::R4.bit() | Reg::R5.bit() | Reg::R6.bit();
        self.buf.push(saved | Reg::Lr.bit());
        self.buf.ldr_imm8_neg(Reg::R5, Reg::R0, 4);
        self.buf.mov_reg(Reg::R6, Reg::R2);
        self.buf.addw(Reg::R1, Reg::R1, 1);
        self.buf.ldr_reg_lsl(Reg::R0, Reg::R0, Reg::R1, 2);
        self.emit_dup_elem(Reg::R5);
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.mov_imm32(Reg::R0, 8);
        self.buf.mov_reg(Reg::R1, Reg::R6);
        self.call_helper(Helper::Alloc);
        self.buf.mov_imm32(Reg::R1, OPTION_SOME as u32);
        self.buf.str_imm12(Reg::R1, Reg::R0, 0);
        self.buf.str_imm12(Reg::R4, Reg::R0, 4);
        self.buf.pop(saved | Reg::Pc.bit());
        self.buf.bind(oob);
        self.load_data_addr(Reg::R0, none_lbl);
        self.buf.bx(Reg::Lr);
    }

    fn emit_array_fill_helper(&mut self) {
        let lp = self.buf.new_label();
        let done = self.buf.new_label();
        self.buf.push(SAVED_R4_R7 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.mov_reg(Reg::R7, Reg::R2);
        self.buf.cmp_imm8(Reg::R1, 0);
        self.buf.it(Cond::Lt);
        self.buf.movw(Reg::R1, 0);
        self.buf.mov_reg(Reg::R6, Reg::R1);
        self.buf.mov_reg(Reg::R0, Reg::R6);
        self.buf.mov_reg(Reg::R1, Reg::R7);
        self.call_helper(Helper::AllocArray);
        self.buf.mov_reg(Reg::R5, Reg::R0);
        self.buf.bind(lp);
        self.buf.cmp_imm8(Reg::R6, 0);
        self.buf.b_cond(Cond::Eq, done);
        self.buf.str_reg_lsl(Reg::R4, Reg::R5, Reg::R6, 2);
        self.buf.mov_reg(Reg::R0, Reg::R4);
        self.emit_dup_elem(Reg::R7);
        self.buf.subw(Reg::R6, Reg::R6, 1);
        self.buf.b(lp);
        self.buf.bind(done);
        self.buf.mov_reg(Reg::R0, Reg::R5);
        self.buf.pop(SAVED_R4_R7 | Reg::Pc.bit());
    }

    fn emit_array_own_helper(&mut self) {
        let write = self.buf.new_label();
        self.buf.push(SAVED_R4_R8 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.ldr_imm8_neg(Reg::R7, Reg::R4, 4);
        self.buf.mov_reg(Reg::R8, Reg::R4); // the array to write
        self.buf.ldr_imm8_neg(Reg::R1, Reg::R4, 8);
        self.buf.uxth(Reg::R1, Reg::R1);
        self.buf.cmp_imm8(Reg::R1, 1);
        self.buf.b_cond(Cond::Eq, write);

        // Shared: write into a copy instead.
        self.buf.ldr_imm12(Reg::R0, Reg::R4, 0);
        self.buf.mov_reg(Reg::R1, Reg::R7);
        self.call_helper(Helper::AllocArray);
        self.buf.mov_reg(Reg::R8, Reg::R0);
        self.buf.addw(Reg::R0, Reg::R8, 4);
        self.buf.addw(Reg::R1, Reg::R4, 4);
        self.buf.ldr_imm12(Reg::R2, Reg::R4, 0);
        self.buf.mov_reg(Reg::R3, Reg::R7);
        self.call_helper(Helper::CopyElems);
        self.buf.mov_reg(Reg::R0, Reg::R4);
        self.call_helper(Helper::Drop);

        self.buf.bind(write);
        self.buf.mov_reg(Reg::R0, Reg::R8);
        self.buf.pop(SAVED_R4_R8 | Reg::Pc.bit());
    }

    /// `(array, index, value) -> array`. Consumes the array, updating it in place when it holds
    /// the last reference; borrows the value.
    fn emit_array_set_helper(&mut self) {
        let defect = self.helper(Helper::Defect);
        let store = self.buf.new_label();
        self.buf.ldr_imm12(Reg::R3, Reg::R0, 0);
        self.buf.cmp_reg(Reg::R1, Reg::R3);
        self.buf.b_cond(Cond::Cs, defect);
        self.buf.push(SAVED_R4_R8 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.addw(Reg::R5, Reg::R1, 1); // word index of the element
        self.buf.mov_reg(Reg::R6, Reg::R2);
        self.buf.ldr_imm8_neg(Reg::R7, Reg::R4, 4);
        self.buf.mov_reg(Reg::R0, Reg::R6);
        self.emit_dup_elem(Reg::R7);
        self.buf.mov_reg(Reg::R0, Reg::R4);
        self.call_helper(Helper::ArrayOwn);
        self.buf.mov_reg(Reg::R8, Reg::R0);
        self.buf.cmp_imm8(Reg::R7, DESC_REF_ARRAY as u8);
        self.buf.b_cond(Cond::Ne, store);
        self.buf.ldr_reg_lsl(Reg::R0, Reg::R8, Reg::R5, 2);
        self.call_helper(Helper::Drop);
        self.buf.bind(store);
        self.buf.str_reg_lsl(Reg::R6, Reg::R8, Reg::R5, 2);
        self.buf.mov_reg(Reg::R0, Reg::R8);
        self.buf.pop(SAVED_R4_R8 | Reg::Pc.bit());
    }

    /// `(array, from, to) -> array`, both ends clamped to the array. Borrows the array.
    fn emit_array_slice_helper(&mut self) {
        self.buf.push(SAVED_R4_R7 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.ldr_imm12(Reg::R3, Reg::R4, 0); // len
        // Clamp `from` to [0, len], then `to` to [from, len].
        self.buf.cmp_imm8(Reg::R1, 0);
        self.buf.it(Cond::Lt);
        self.buf.movw(Reg::R1, 0);
        self.buf.cmp_reg(Reg::R1, Reg::R3);
        self.buf.it(Cond::Gt);
        self.buf.mov_reg(Reg::R1, Reg::R3);
        self.buf.cmp_reg(Reg::R2, Reg::R3);
        self.buf.it(Cond::Gt);
        self.buf.mov_reg(Reg::R2, Reg::R3);
        self.buf.cmp_reg(Reg::R2, Reg::R1);
        self.buf.it(Cond::Lt);
        self.buf.mov_reg(Reg::R2, Reg::R1);
        self.buf.mov_reg(Reg::R5, Reg::R1);
        self.buf.sub_reg(Reg::R6, Reg::R2, Reg::R1);
        self.buf.ldr_imm8_neg(Reg::R7, Reg::R4, 4);
        self.buf.mov_reg(Reg::R0, Reg::R6);
        self.buf.mov_reg(Reg::R1, Reg::R7);
        self.call_helper(Helper::AllocArray);
        self.buf.lsl_imm(Reg::R1, Reg::R5, 2);
        self.buf.add_reg(Reg::R1, Reg::R4, Reg::R1);
        self.buf.addw(Reg::R1, Reg::R1, 4);
        self.buf.mov_reg(Reg::R5, Reg::R0);
        self.buf.addw(Reg::R0, Reg::R0, 4);
        self.buf.mov_reg(Reg::R2, Reg::R6);
        self.buf.mov_reg(Reg::R3, Reg::R7);
        self.call_helper(Helper::CopyElems);
        self.buf.mov_reg(Reg::R0, Reg::R5);
        self.buf.pop(SAVED_R4_R7 | Reg::Pc.bit());
    }

    /// `(list of arrays, array descriptor) -> array`. Borrows the list.
    fn emit_array_concat_helper(&mut self) {
        let sum = self.buf.new_label();
        let summed = self.buf.new_label();
        let lp = self.buf.new_label();
        let done = self.buf.new_label();
        self.buf.push(SAVED_R4_R8 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0);
        self.buf.mov_reg(Reg::R7, Reg::R1);
        self.buf.mov_imm32(Reg::R0, 0);
        self.buf.mov_reg(Reg::R2, Reg::R4);
        self.buf.bind(sum);
        self.buf.cmp_imm8(Reg::R2, 0);
        self.buf.b_cond(Cond::Eq, summed);
        self.buf.ldr_imm12(Reg::R3, Reg::R2, 0);
        self.buf.ldr_imm12(Reg::R3, Reg::R3, 0);
        self.buf.add_reg(Reg::R0, Reg::R0, Reg::R3);
        self.buf.ldr_imm12(Reg::R2, Reg::R2, 4);
        self.buf.b(sum);
        self.buf.bind(summed);
        self.call_helper(Helper::AllocArray);
        self.buf.mov_reg(Reg::R5, Reg::R0);
        self.buf.addw(Reg::R6, Reg::R0, 4); // where the next part goes
        self.buf.bind(lp);
        self.buf.cmp_imm8(Reg::R4, 0);
        self.buf.b_cond(Cond::Eq, done);
        self.buf.ldr_imm12(Reg::R1, Reg::R4, 0);
        self.buf.ldr_imm12(Reg::R2, Reg::R1, 0);
        self.buf.mov_reg(Reg::R0, Reg::R6);
        self.buf.lsl_imm(Reg::R8, Reg::R2, 2);
        self.buf.add_reg(Reg::R6, Reg::R6, Reg::R8);
        self.buf.addw(Reg::R1, Reg::R1, 4);
        self.buf.mov_reg(Reg::R3, Reg::R7);
        self.call_helper(Helper::CopyElems);
        self.buf.ldr_imm12(Reg::R4, Reg::R4, 4);
        self.buf.b(lp);
        self.buf.bind(done);
        self.buf.mov_reg(Reg::R0, Reg::R5);
        self.buf.pop(SAVED_R4_R8 | Reg::Pc.bit());
    }

    /// `(lo, hi, closure, array descriptor) -> array`. Borrows the closure; each result moves
    /// into the array.
    fn emit_array_map_range_helper(&mut self) {
        let lp = self.buf.new_label();
        let done = self.buf.new_label();
        self.buf.push(SAVED_R4_R8 | Reg::Lr.bit());
        self.buf.mov_reg(Reg::R4, Reg::R0); // lo
        self.buf.mov_reg(Reg::R6, Reg::R2); // closure
        // The distance is at most 2^32 - 1, so it is exact as an unsigned number.
        self.buf.sub_reg(Reg::R7, Reg::R1, Reg::R0);
        self.buf.cmp_reg(Reg::R1, Reg::R0);
        self.buf.it(Cond::Le);
        self.buf.movw(Reg::R7, 0);
        self.buf.mov_reg(Reg::R0, Reg::R7);
        self.buf.mov_reg(Reg::R1, Reg::R3);
        self.call_helper(Helper::AllocArray);
        self.buf.mov_reg(Reg::R8, Reg::R0);
        self.buf.mov_imm32(Reg::R5, 0);
        self.buf.bind(lp);
        self.buf.cmp_reg(Reg::R5, Reg::R7);
        self.buf.b_cond(Cond::Cs, done);
        self.buf.mov_reg(Reg::R0, Reg::R6);
        self.buf.add_reg(Reg::R1, Reg::R4, Reg::R5);
        self.buf.ldr_imm12(Reg::R2, Reg::R6, 0);
        self.buf.blx(Reg::R2);
        self.buf.addw(Reg::R5, Reg::R5, 1);
        self.buf.str_reg_lsl(Reg::R0, Reg::R8, Reg::R5, 2);
        self.buf.b(lp);
        self.buf.bind(done);
        self.buf.mov_reg(Reg::R0, Reg::R8);
        self.buf.pop(SAVED_R4_R8 | Reg::Pc.bit());
    }

    fn var_size(f: &Function, v: VarId) -> u32 {
        match f.vars[v].repr {
            Repr::I64 => 8,
            Repr::I32 | Repr::Ref => 4,
            Repr::F64 => 8,
            Repr::Void => 0,
        }
    }

    fn enum_type_args(&self, ty: emela_core::TypeId) -> &[emela_core::TypeId] {
        if let Type::Enum(_, args) = self.m.core.ty(ty) {
            args.as_slice()
        } else {
            &[]
        }
    }

    fn field_offset(&self, ctor: CtorRef, type_args: &[emela_core::TypeId], index: usize) -> u32 {
        let def = &self.m.core.enums[ctor.enum_id].variants[ctor.variant];
        let mut off = 4u32; // tag u32 at offset 0
        for &ty in &def.tys[..index] {
            let sz = match emela_lir::repr_of_subst(&self.m.core, ty, type_args) {
                Repr::I64 | Repr::F64 => 8,
                Repr::I32 | Repr::Ref | Repr::Void => 4,
            };
            off += sz;
        }
        off
    }

    fn ctor_size(&self, ctor: CtorRef, type_args: &[emela_core::TypeId]) -> u32 {
        let def = &self.m.core.enums[ctor.enum_id].variants[ctor.variant];
        let mut off = 4u32;
        for &ty in &def.tys {
            off += match emela_lir::repr_of_subst(&self.m.core, ty, type_args) {
                Repr::I64 | Repr::F64 => 8,
                Repr::I32 | Repr::Ref | Repr::Void => 4,
            };
        }
        off
    }

    fn emit_function(&mut self, id: FnId, f: &Function) {
        let Some(body) = f.body else {
            return;
        };
        let (live_stmts, _) = live_code(f);
        let mut live_vars = f.params.clone();
        for &sid in &live_stmts {
            let stmt = &f.stmts[sid];
            live_vars.extend(stmt.dst());
            if let Stmt::Loop { vars, .. } = stmt {
                live_vars.extend(vars);
            }
        }
        if !self.check_var_types(f, &live_vars) {
            return;
        }

        let dead_calls = self
            .dead_handler_calls
            .get(&id)
            .cloned()
            .unwrap_or_default();
        let fn_stack_makes = self.stack_makes.get(&id).cloned().unwrap_or_default();

        // Compute outgoing stack argument space (bytes beyond r0..r3).
        let mut max_out_bytes = 0u32;
        for &sid in &live_stmts {
            let stmt = &f.stmts[sid];
            if dead_calls.contains(&sid) {
                continue;
            }
            if let Stmt::Let {
                value: Value::Call { callee, args, .. },
                ..
            } = stmt
            {
                let mut words = u32::from(matches!(callee, Callee::Indirect(_)));
                for a in args {
                    words += match self.operand_repr(f, a) {
                        Repr::I64 | Repr::F64 => 2,
                        Repr::I32 | Repr::Ref | Repr::Void => 1,
                    };
                }
                if words > 4 {
                    max_out_bytes = max_out_bytes.max((words - 4) * 4);
                }
            }
        }
        let mut off = max_out_bytes;
        let mut slots = FxHashMap::default();
        for vid in live_vars {
            let sz = Self::var_size(f, vid);
            if sz == 0 {
                continue;
            }
            if f.vars[vid].repr == Repr::I64 && (off & 7) != 0 {
                off += 4;
            }
            slots.insert(vid, off);
            off += sz;
        }
        // Reserve stack slots for sound non-escaping `Value::Make` allocations.
        let make_header = if self.footprint.needs_heap {
            BLOCK_HEADER_BYTES
        } else {
            0
        };
        let mut stack_make_slots = FxHashMap::default();
        for &sid in live_stmts.iter().filter(|s| fn_stack_makes.contains(s)) {
            if let Stmt::Let {
                dst,
                value: Value::Make { ctor, .. },
                ..
            } = &f.stmts[sid]
            {
                let type_args = dst
                    .map(|d| self.enum_type_args(f.vars[d].ty))
                    .unwrap_or(&[]);
                let sz = (self.ctor_size(*ctor, type_args) + 3) & !3;
                off = (off + 3) & !3;
                stack_make_slots.insert(sid, off + make_header);
                off += make_header + sz;
            }
        }
        let mut loop_temps = FxHashMap::default();
        for &sid in &live_stmts {
            if let Stmt::Loop { vars, body, .. } = &f.stmts[sid] {
                let mut tmps = Vec::with_capacity(vars.len());
                for &v in vars {
                    let sz = Self::var_size(f, v);
                    if sz == 8 && (off & 7) != 0 {
                        off += 4;
                    }
                    tmps.push(off);
                    off += sz;
                }
                loop_temps.insert(*body, tmps);
            }
        }
        let frame_size = (off + 7) & !7;

        let saved_mask = Reg::R4.bit()
            | Reg::R5.bit()
            | Reg::R6.bit()
            | Reg::R7.bit()
            | Reg::R8.bit()
            | Reg::R11.bit()
            | Reg::Lr.bit();
        let saved_bytes = saved_mask.count_ones() * 4;
        // Ensure 8-byte stack alignment at call boundaries.
        let pad = if ((saved_bytes + frame_size) & 7) != 0 {
            4
        } else {
            0
        };
        let total_frame = frame_size + pad;

        self.buf.push(saved_mask);
        self.buf.sub_sp(total_frame);

        let epilogue = self.buf.new_label();
        let handler_only_closures = find_handler_only_closures(f);
        let mut ctx = FnCtx {
            slots,
            loop_temps,
            loops: Vec::new(),
            blocks: FxHashMap::default(),
            epilogue,
            handler_only_closures,
            dead_calls,
            stack_make_slots,
        };

        // Spill incoming parameters into their stack slots.
        let mut arg_word = 0u32;
        for &p in &f.params {
            let repr = f.vars[p].repr;
            if repr == Repr::I64 {
                if arg_word < 4 {
                    let lo_reg = reg_arg(arg_word);
                    if arg_word + 1 < 4 {
                        let hi_reg = reg_arg(arg_word + 1);
                        self.store_i64(&ctx, p, lo_reg, hi_reg);
                    } else {
                        self.load_from_sp(Reg::R4, total_frame + saved_bytes);
                        self.store_i64(&ctx, p, lo_reg, Reg::R4);
                    }
                } else {
                    let in_off = total_frame + saved_bytes + (arg_word - 4) * 4;
                    self.load_from_sp(Reg::R0, in_off);
                    self.load_from_sp(Reg::R1, in_off + 4);
                    self.store_i64(&ctx, p, Reg::R0, Reg::R1);
                }
                arg_word += 2;
            } else {
                if arg_word < 4 {
                    self.store_word(&ctx, p, reg_arg(arg_word));
                } else {
                    let in_off = total_frame + saved_bytes + (arg_word - 4) * 4;
                    self.load_from_sp(Reg::R4, in_off);
                    self.store_word(&ctx, p, Reg::R4);
                }
                arg_word += 1;
            }
        }

        self.emit_seq(f, &mut ctx, body, None, None);

        self.buf.bind(epilogue);
        self.buf.add_sp(total_frame);
        let pop_mask = (saved_mask & !Reg::Lr.bit()) | Reg::Pc.bit();
        self.buf.pop(pop_mask);
    }

    /// Reports a variable whose type this backend cannot hold yet.
    fn check_var_types(&mut self, f: &Function, vars: &[VarId]) -> bool {
        for &v in vars {
            if f.vars[v].repr == Repr::F64 {
                self.unsupported(format!(
                    "Float (F64) in `{}` is not supported on Thumb-2 yet",
                    f.name
                ));
                return false;
            }
            // List cells and arrays hold one 32-bit word per element.
            if let Type::List(elem) | Type::Array(elem) = self.m.core.ty(f.vars[v].ty)
                && matches!(repr_of(&self.m.core, *elem), Repr::I64 | Repr::F64)
            {
                self.unsupported(format!(
                    "64-bit List/Array elements in `{}` are not supported on Thumb-2 yet",
                    f.name
                ));
                return false;
            }
        }
        true
    }

    fn operand_repr(&self, f: &Function, op: &Operand) -> Repr {
        match op {
            Operand::Var(v) => f.vars[*v].repr,
            Operand::Const(c) => c.repr(),
        }
    }

    fn load_from_sp(&mut self, rd: Reg, offset: u32) {
        if offset <= 0x0FFF {
            self.buf.ldr_imm12(rd, Reg::Sp, offset as u16);
        } else {
            self.buf.mov_imm32(Reg::R12, offset);
            self.buf.add_reg(Reg::R12, Reg::Sp, Reg::R12);
            self.buf.ldr_imm12(rd, Reg::R12, 0);
        }
    }

    fn store_to_sp(&mut self, rs: Reg, offset: u32) {
        if offset <= 0x0FFF {
            self.buf.str_imm12(rs, Reg::Sp, offset as u16);
        } else {
            // Note: callers must not pass R12 as rs when offset > 4095.
            debug_assert_ne!(rs, Reg::R12);
            self.buf.mov_imm32(Reg::R12, offset);
            self.buf.add_reg(Reg::R12, Reg::Sp, Reg::R12);
            self.buf.str_imm12(rs, Reg::R12, 0);
        }
    }

    fn store_word(&mut self, ctx: &FnCtx, var: VarId, rs: Reg) {
        let off = ctx.slots[&var];
        self.store_to_sp(rs, off);
    }

    fn load_word(&mut self, ctx: &FnCtx, var: VarId, rd: Reg) {
        let off = ctx.slots[&var];
        self.load_from_sp(rd, off);
    }

    fn store_i64(&mut self, ctx: &FnCtx, var: VarId, lo: Reg, hi: Reg) {
        let off = ctx.slots[&var];
        self.store_to_sp(lo, off);
        self.store_to_sp(hi, off + 4);
    }

    fn load_i64(&mut self, ctx: &FnCtx, var: VarId, lo: Reg, hi: Reg) {
        let off = ctx.slots[&var];
        self.load_from_sp(lo, off);
        self.load_from_sp(hi, off + 4);
    }

    fn load_operand_word(&mut self, ctx: &FnCtx, op: &Operand, rd: Reg) {
        match op {
            Operand::Var(v) => self.load_word(ctx, *v, rd),
            Operand::Const(Const::Int(i)) => self.buf.mov_imm32(rd, *i as u32),
            Operand::Const(Const::Bool(b)) => self.buf.mov_imm32(rd, u32::from(*b)),
            Operand::Const(Const::Unit) => self.buf.mov_imm32(rd, 0),
            Operand::Const(Const::String(s)) => {
                let lbl = self.intern_string(s);
                self.load_data_addr(rd, lbl);
            }
            Operand::Const(Const::Int64(i)) => self.buf.mov_imm32(rd, *i as u32),
            Operand::Const(Const::Float(_)) => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Unsupported,
                    "Float (F64) is not supported on Thumb-2 bare-metal yet",
                ));
                self.buf.mov_imm32(rd, 0);
            }
        }
    }

    fn load_operand_i64(&mut self, ctx: &FnCtx, op: &Operand, lo: Reg, hi: Reg) {
        match op {
            Operand::Var(v) => self.load_i64(ctx, *v, lo, hi),
            Operand::Const(Const::Int64(i)) => {
                let u = *i as u64;
                self.buf.mov_imm32(lo, u as u32);
                self.buf.mov_imm32(hi, (u >> 32) as u32);
            }
            Operand::Const(Const::Int(i)) => {
                let u = *i as i64 as u64;
                self.buf.mov_imm32(lo, u as u32);
                self.buf.mov_imm32(hi, (u >> 32) as u32);
            }
            Operand::Const(Const::Bool(_) | Const::String(_) | Const::Float(_) | Const::Unit) => {
                self.buf.mov_imm32(lo, 0);
                self.buf.mov_imm32(hi, 0);
            }
        }
    }

    fn store_result_operand(&mut self, f: &Function, ctx: &FnCtx, dst: VarId, op: &Operand) {
        if f.vars[dst].repr == Repr::I64 {
            self.load_operand_i64(ctx, op, Reg::R0, Reg::R1);
            self.store_i64(ctx, dst, Reg::R0, Reg::R1);
        } else {
            self.load_operand_word(ctx, op, Reg::R0);
            self.store_word(ctx, dst, Reg::R0);
        }
    }

    fn emit_seq(
        &mut self,
        f: &Function,
        ctx: &mut FnCtx,
        seq_id: SeqId,
        yield_dst: Option<VarId>,
        yield_end: Option<Label>,
    ) {
        let seq = &f.seqs[seq_id];
        for &sid in &seq.stmts {
            self.emit_stmt(f, ctx, sid, &f.stmts[sid]);
        }
        match &seq.term {
            Term::Yield(val) => {
                if let (Some(dst), Some(v)) = (yield_dst, val) {
                    self.store_result_operand(f, ctx, dst, v);
                }
                if let Some(end) = yield_end {
                    self.buf.b(end);
                }
            }
            Term::Return(val) => {
                if let Some(v) = val {
                    if self.operand_repr(f, v) == Repr::I64 {
                        self.load_operand_i64(ctx, v, Reg::R0, Reg::R1);
                    } else {
                        self.load_operand_word(ctx, v, Reg::R0);
                    }
                }
                self.buf.b(ctx.epilogue);
            }
            Term::Break { label, value } => {
                let (end_lbl, bdst) = ctx.blocks[label];
                if let (Some(dst), Some(v)) = (bdst, value) {
                    self.store_result_operand(f, ctx, dst, v);
                }
                self.buf.b(end_lbl);
            }
            Term::Recur(args) => {
                let (head, vars, tmps) = ctx.loops.last().expect("Recur inside loop").clone();
                // Evaluate all arguments into temp slots first to prevent clobbering swaps.
                for (i, a) in args.iter().enumerate() {
                    let t_off = tmps[i];
                    if f.vars[vars[i]].repr == Repr::I64 {
                        self.load_operand_i64(ctx, a, Reg::R0, Reg::R1);
                        self.store_to_sp(Reg::R0, t_off);
                        self.store_to_sp(Reg::R1, t_off + 4);
                    } else {
                        self.load_operand_word(ctx, a, Reg::R0);
                        self.store_to_sp(Reg::R0, t_off);
                    }
                }
                for (i, &v) in vars.iter().enumerate() {
                    let t_off = tmps[i];
                    if f.vars[v].repr == Repr::I64 {
                        self.load_from_sp(Reg::R0, t_off);
                        self.load_from_sp(Reg::R1, t_off + 4);
                        self.store_i64(ctx, v, Reg::R0, Reg::R1);
                    } else {
                        self.load_from_sp(Reg::R0, t_off);
                        self.store_word(ctx, v, Reg::R0);
                    }
                }
                self.buf.b(head);
            }
            Term::Defect(_, _) | Term::Unwind => {
                let def = self.helper(Helper::Defect);
                self.buf.b(def);
            }
            Term::Unreachable => {
                self.emit_halt(DEFECT_EXIT_CODE, BKPT_UNREACHABLE);
            }
            Term::Fail(_) => {
                self.unsupported(format!(
                    "typed error `Fail` in `{}` is not supported on Thumb-2 yet",
                    f.name
                ));
            }
        }
    }

    fn emit_stmt(&mut self, f: &Function, ctx: &mut FnCtx, sid: StmtId, stmt: &Stmt) {
        if ctx.dead_calls.contains(&sid) {
            // The call moves its owned arguments into a handler that is never built.
            if let Stmt::Let { dst, value, .. } = stmt {
                if let Value::Call {
                    callee: Callee::Direct(cid),
                    args,
                    ..
                } = value
                {
                    let callee = &self.m.functions[*cid];
                    for (i, a) in args.iter().enumerate() {
                        let borrowed = callee.borrowed.get(i) == Some(&true)
                            || (i == 0 && callee.env.is_some());
                        if !borrowed {
                            self.drop_operand(f, ctx, a);
                        }
                    }
                }
                if let Some(d) = dst {
                    self.buf.mov_imm32(Reg::R0, 0);
                    self.store_word(ctx, *d, Reg::R0);
                }
            }
            return;
        }
        match stmt {
            Stmt::Let {
                dst,
                value,
                on_suspend,
                on_defect: _,
            } => {
                if on_suspend.is_some() {
                    self.unsupported(format!(
                        "suspension in `{}` is not supported on Thumb-2 yet",
                        f.name
                    ));
                    return;
                }
                // A `Make` that reuses the block of a dead value releases that value first; the
                // allocator then hands out its block again.
                if let Some(old) = f.reuse.get(&sid) {
                    self.drop_operand(f, ctx, &Operand::Var(*old));
                }
                self.emit_value(f, ctx, sid, *dst, value);
            }
            Stmt::If {
                dst,
                cond,
                then,
                else_,
            } => {
                let else_lbl = self.buf.new_label();
                let end_lbl = self.buf.new_label();
                self.load_operand_word(ctx, cond, Reg::R0);
                self.buf.cmp_imm8(Reg::R0, 0);
                self.buf.b_cond(Cond::Eq, else_lbl);
                self.emit_seq(f, ctx, *then, *dst, Some(end_lbl));
                self.buf.bind(else_lbl);
                self.emit_seq(f, ctx, *else_, *dst, Some(end_lbl));
                self.buf.bind(end_lbl);
            }
            Stmt::Switch {
                dst,
                on,
                cases,
                default,
            } => {
                let end_lbl = self.buf.new_label();
                let scrut = match on {
                    SwitchOn::Tag(v) => {
                        self.load_word(ctx, *v, Reg::R0);
                        if f.vars[*v].repr == Repr::Ref {
                            self.buf.ldr_imm12(Reg::R0, Reg::R0, 0);
                        }
                        self.buf.mov_reg(Reg::R7, Reg::R0);
                        Reg::R7
                    }
                    SwitchOn::Lit(v) => {
                        self.load_word(ctx, *v, Reg::R7);
                        Reg::R7
                    }
                };
                let is_i64_lit = matches!(on, SwitchOn::Lit(v) if f.vars[*v].repr == Repr::I64);
                if is_i64_lit {
                    self.unsupported(format!(
                        "64-bit literal switch in `{}` is not supported on Thumb-2 yet",
                        f.name
                    ));
                    return;
                }
                let mut case_lbls = Vec::with_capacity(cases.len());
                for c in cases {
                    let clbl = self.buf.new_label();
                    case_lbls.push(clbl);
                    for k in &c.keys {
                        let kv = match k {
                            CaseKey::Variant(i) => *i as u32,
                            CaseKey::Lit(Const::Int(i)) => *i as u32,
                            CaseKey::Lit(Const::Bool(b)) => u32::from(*b),
                            CaseKey::Lit(Const::Int64(i)) => *i as u32,
                            CaseKey::Lit(Const::Float(_) | Const::String(_) | Const::Unit) => {
                                self.unsupported(format!("unsupported switch key in `{}`", f.name));
                                return;
                            }
                        };
                        self.buf.mov_imm32(Reg::R1, kv);
                        self.buf.cmp_reg(scrut, Reg::R1);
                        self.buf.b_cond(Cond::Eq, clbl);
                    }
                }
                if let Some(def_seq) = default {
                    self.emit_seq(f, ctx, *def_seq, *dst, Some(end_lbl));
                } else {
                    self.buf.b(end_lbl);
                }
                for (c, clbl) in cases.iter().zip(case_lbls) {
                    self.buf.bind(clbl);
                    self.emit_seq(f, ctx, c.body, *dst, Some(end_lbl));
                }
                self.buf.bind(end_lbl);
            }
            Stmt::Loop {
                dst,
                vars,
                inits,
                body,
            } => {
                let tmps = ctx.loop_temps[body].clone();
                for (&v, init) in vars.iter().zip(inits) {
                    self.store_result_operand(f, ctx, v, init);
                }
                let head = self.buf.new_label();
                let end = self.buf.new_label();
                self.buf.bind(head);
                ctx.loops.push((head, vars.clone(), tmps));
                self.emit_seq(f, ctx, *body, *dst, Some(end));
                ctx.loops.pop();
                self.buf.bind(end);
            }
            Stmt::Block { dst, label, body } => {
                let end = self.buf.new_label();
                ctx.blocks.insert(*label, (end, *dst));
                self.emit_seq(f, ctx, *body, *dst, Some(end));
                ctx.blocks.remove(label);
                self.buf.bind(end);
            }
            Stmt::Protect { .. } => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Internal,
                    format!("unlowered `Protect` statement in `{}`", f.name),
                ));
            }
            Stmt::Dup(v) => {
                if self.footprint.needs_heap && f.vars[*v].repr == Repr::Ref {
                    self.load_word(ctx, *v, Reg::R0);
                    self.emit_dup_r0();
                }
            }
            Stmt::Drop(v) => self.drop_operand(f, ctx, &Operand::Var(*v)),
        }
    }

    /// Gives up the reference `op` holds. Constants and scalars hold none.
    fn drop_operand(&mut self, f: &Function, ctx: &FnCtx, op: &Operand) {
        if let Operand::Var(v) = op
            && self.footprint.needs_heap
            && f.vars[*v].repr == Repr::Ref
        {
            self.load_word(ctx, *v, Reg::R0);
            self.emit_drop_r0();
        }
    }

    /// Allocates an object of `bytes` payload bytes with references at `refs`, leaving it in `r4`.
    fn emit_alloc_to_r4(&mut self, bytes: u32, refs: &[u32]) {
        self.buf.mov_imm32(Reg::R0, bytes);
        self.load_descriptor(Reg::R1, refs);
        self.call_helper(Helper::Alloc);
        self.buf.mov_reg(Reg::R4, Reg::R0);
    }

    /// Lays `items` out one after another from payload offset `start`. Returns the offsets, the
    /// end, and the offsets that hold references.
    fn layout_operands(
        &self,
        f: &Function,
        items: &[Operand],
        start: u32,
    ) -> (Vec<u32>, u32, Vec<u32>) {
        let mut end = start;
        let mut offs = Vec::with_capacity(items.len());
        let mut refs = Vec::new();
        for a in items {
            let repr = self.operand_repr(f, a);
            if repr == Repr::Ref {
                refs.push(end);
            }
            offs.push(end);
            end += match repr {
                Repr::I64 | Repr::F64 => 8,
                Repr::I32 | Repr::Ref | Repr::Void => 4,
            };
        }
        (offs, end, refs)
    }

    /// Stores `items` at the payload offsets `offs` of the object in `r4`.
    fn store_fields(&mut self, f: &Function, ctx: &FnCtx, items: &[Operand], offs: &[u32]) {
        for (a, &off) in items.iter().zip(offs) {
            if self.operand_repr(f, a) == Repr::I64 {
                self.load_operand_i64(ctx, a, Reg::R0, Reg::R1);
                self.buf.str_imm12(Reg::R0, Reg::R4, off as u16);
                self.buf.str_imm12(Reg::R1, Reg::R4, (off + 4) as u16);
            } else {
                self.load_operand_word(ctx, a, Reg::R0);
                self.buf.str_imm12(Reg::R0, Reg::R4, off as u16);
            }
        }
    }

    fn emit_value(
        &mut self,
        f: &Function,
        ctx: &FnCtx,
        sid: StmtId,
        dst: Option<VarId>,
        value: &Value,
    ) {
        match value {
            Value::Const(c) => {
                if let Some(d) = dst {
                    self.store_result_operand(f, ctx, d, &Operand::Const(c.clone()));
                }
            }
            Value::Prim { op, ty, args } => self.emit_prim(f, ctx, dst, *op, *ty, args),
            Value::Call {
                callee,
                args,
                suspends,
                on_fail,
            } => {
                if *suspends || on_fail.is_some() {
                    self.unsupported(format!(
                        "suspending/failing call in `{}` is not supported on Thumb-2 yet",
                        f.name
                    ));
                    return;
                }
                self.emit_call(f, ctx, dst, callee, args);
            }
            Value::Builtin { op, args } => self.emit_builtin(f, ctx, dst, *op, args),
            Value::Make { ctor, args } => {
                let Some(d) = dst else {
                    for a in args {
                        self.drop_operand(f, ctx, a);
                    }
                    return;
                };
                if emela_lir::enum_repr(&self.m.core, ctor.enum_id) == Repr::I32 {
                    self.buf.mov_imm32(Reg::R0, ctor.variant as u32);
                    self.store_word(ctx, d, Reg::R0);
                    return;
                }
                if args.is_empty() {
                    let lbl = self.static_ctor(ctor.variant);
                    self.load_data_addr(Reg::R0, lbl);
                    self.store_word(ctx, d, Reg::R0);
                    return;
                }
                let type_args = self.enum_type_args(f.vars[d].ty);
                let size = self.ctor_size(*ctor, type_args);
                let offs: Vec<u32> = (0..args.len())
                    .map(|i| self.field_offset(*ctor, type_args, i))
                    .collect();
                if let Some(&slot_off) = ctx.stack_make_slots.get(&sid) {
                    self.buf.mov_imm32(Reg::R4, slot_off);
                    self.buf.mov_reg(Reg::R0, Reg::Sp);
                    self.buf.add_reg(Reg::R4, Reg::R0, Reg::R4);
                    if self.footprint.needs_heap {
                        // A count of 0: never counted, freed with the stack frame.
                        self.buf.mov_imm32(Reg::R0, 0);
                        self.buf
                            .str_imm8_neg(Reg::R0, Reg::R4, BLOCK_HEADER_BYTES as u8);
                    }
                } else {
                    let refs: Vec<u32> = self.m.core.enums[ctor.enum_id].variants[ctor.variant]
                        .tys
                        .iter()
                        .zip(&offs)
                        .filter(|&(&ty, _)| {
                            emela_lir::repr_of_subst(&self.m.core, ty, type_args) == Repr::Ref
                        })
                        .map(|(_, &off)| off)
                        .collect();
                    self.emit_alloc_to_r4(size, &refs);
                }
                self.buf.mov_imm32(Reg::R1, ctor.variant as u32);
                self.buf.str_imm12(Reg::R1, Reg::R4, 0);
                self.store_fields(f, ctx, args, &offs);
                self.store_word(ctx, d, Reg::R4);
            }
            Value::Field { base, ctor, index } => {
                if let Some(d) = dst {
                    let type_args = self.enum_type_args(f.vars[*base].ty);
                    let off = self.field_offset(*ctor, type_args, *index);
                    self.load_word(ctx, *base, Reg::R4);
                    if f.vars[d].repr == Repr::I64 {
                        self.buf.ldr_imm12(Reg::R0, Reg::R4, off as u16);
                        self.buf.ldr_imm12(Reg::R1, Reg::R4, (off + 4) as u16);
                        self.store_i64(ctx, d, Reg::R0, Reg::R1);
                    } else {
                        self.buf.ldr_imm12(Reg::R0, Reg::R4, off as u16);
                        self.store_word(ctx, d, Reg::R0);
                    }
                }
            }
            Value::Tag(v) => {
                if let Some(d) = dst {
                    self.load_word(ctx, *v, Reg::R0);
                    if f.vars[*v].repr == Repr::Ref {
                        self.buf.ldr_imm12(Reg::R0, Reg::R0, 0);
                    }
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Value::Tuple(elems) => {
                let Some(d) = dst else {
                    for a in elems {
                        self.drop_operand(f, ctx, a);
                    }
                    return;
                };
                if elems.is_empty() {
                    self.buf.mov_imm32(Reg::R0, 0);
                    self.store_word(ctx, d, Reg::R0);
                    return;
                }
                let (offs, size, refs) = self.layout_operands(f, elems, 0);
                self.emit_alloc_to_r4(size, &refs);
                self.store_fields(f, ctx, elems, &offs);
                self.store_word(ctx, d, Reg::R4);
            }
            Value::TupleGet { base, index } => {
                if let Some(d) = dst {
                    let Type::Tuple(elem_tys) = self.m.core.ty(f.vars[*base].ty) else {
                        unreachable!("TupleGet base is tuple")
                    };
                    let mut off = 0u32;
                    for &t in &elem_tys[..*index] {
                        off += match repr_of(&self.m.core, t) {
                            Repr::I64 | Repr::F64 => 8,
                            Repr::I32 | Repr::Ref | Repr::Void => 4,
                        };
                    }
                    self.load_word(ctx, *base, Reg::R4);
                    if f.vars[d].repr == Repr::I64 {
                        self.buf.ldr_imm12(Reg::R0, Reg::R4, off as u16);
                        self.buf.ldr_imm12(Reg::R1, Reg::R4, (off + 4) as u16);
                        self.store_i64(ctx, d, Reg::R0, Reg::R1);
                    } else {
                        self.buf.ldr_imm12(Reg::R0, Reg::R4, off as u16);
                        self.store_word(ctx, d, Reg::R0);
                    }
                }
            }
            Value::List { elems, tail } => {
                let Some(d) = dst else {
                    for a in elems.iter().chain(tail) {
                        self.drop_operand(f, ctx, a);
                    }
                    return;
                };
                if let Some(t) = tail {
                    self.load_operand_word(ctx, t, Reg::R4);
                } else {
                    self.buf.mov_imm32(Reg::R4, 0);
                }
                for a in elems.iter().rev() {
                    let refs = list_cell_refs(self.operand_repr(f, a) == Repr::Ref);
                    self.buf.mov_reg(Reg::R5, Reg::R4);
                    self.emit_alloc_to_r4(8, refs);
                    self.load_operand_word(ctx, a, Reg::R1);
                    self.buf.str_imm12(Reg::R1, Reg::R4, 0);
                    self.buf.str_imm12(Reg::R5, Reg::R4, 4);
                }
                self.store_word(ctx, d, Reg::R4);
            }
            Value::ListIsEmpty(v) => {
                if let Some(d) = dst {
                    self.load_word(ctx, *v, Reg::R0);
                    self.buf.cmp_imm8(Reg::R0, 0);
                    self.buf.mov_imm32(Reg::R0, 0);
                    self.buf.it(Cond::Eq);
                    self.buf.movw(Reg::R0, 1);
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Value::ListHead(v) => {
                if let Some(d) = dst {
                    self.load_word(ctx, *v, Reg::R0);
                    self.buf.ldr_imm12(Reg::R0, Reg::R0, 0);
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Value::ListTail(v) => {
                if let Some(d) = dst {
                    self.load_word(ctx, *v, Reg::R0);
                    self.buf.ldr_imm12(Reg::R0, Reg::R0, 4);
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Value::MakeClosure { function, captures } => {
                let captures: Vec<Operand> = captures.iter().map(|&v| Operand::Var(v)).collect();
                let Some(d) = dst.filter(|d| !ctx.handler_only_closures.contains(d)) else {
                    // The closure is never called, but making it consumes its captures.
                    for a in &captures {
                        self.drop_operand(f, ctx, a);
                    }
                    if let Some(d) = dst {
                        self.buf.mov_imm32(Reg::R0, 0);
                        self.store_word(ctx, d, Reg::R0);
                    }
                    return;
                };
                let (offs, size, refs) = self.layout_operands(f, &captures, 4);
                self.emit_alloc_to_r4(size, &refs);
                let target = self.fn_labels[function];
                self.buf
                    .mov_label_addr(Reg::R1, target, self.base_addr, true, self.is_obj);
                self.buf.str_imm12(Reg::R1, Reg::R4, 0);
                self.store_fields(f, ctx, &captures, &offs);
                self.store_word(ctx, d, Reg::R4);
            }
            Value::EnvGet { env, index } => {
                if let Some(d) = dst {
                    let cap_tys = f.env.as_deref().expect("EnvGet inside lifted closure");
                    let mut off = 4u32;
                    for &t in &cap_tys[..*index] {
                        off += match repr_of(&self.m.core, t) {
                            Repr::I64 | Repr::F64 => 8,
                            Repr::I32 | Repr::Ref | Repr::Void => 4,
                        };
                    }
                    self.load_word(ctx, *env, Reg::R4);
                    if f.vars[d].repr == Repr::I64 {
                        self.buf.ldr_imm12(Reg::R0, Reg::R4, off as u16);
                        self.buf.ldr_imm12(Reg::R1, Reg::R4, (off + 4) as u16);
                        self.store_i64(ctx, d, Reg::R0, Reg::R1);
                    } else {
                        self.buf.ldr_imm12(Reg::R0, Reg::R4, off as u16);
                        self.store_word(ctx, d, Reg::R0);
                    }
                }
            }
            Value::EvExtend {
                base: None,
                bindings,
            } if bindings.is_empty() => {
                if let Some(d) = dst {
                    self.buf.mov_imm32(Reg::R0, 0);
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Value::Coerce(v) => {
                if let Some(d) = dst {
                    if f.vars[*v].repr == Repr::I64 {
                        self.load_i64(ctx, *v, Reg::R0, Reg::R1);
                        self.store_i64(ctx, d, Reg::R0, Reg::R1);
                    } else {
                        self.load_word(ctx, *v, Reg::R0);
                        self.store_word(ctx, d, Reg::R0);
                    }
                }
            }
            Value::Runtime { op, args } => match op {
                RuntimeOp::DebugPrint => self.emit_debug_print(ctx, &args[0]),
                RuntimeOp::Defect | RuntimeOp::DefectAt => {
                    let def = self.helper(Helper::Defect);
                    self.buf.b(def);
                }
                RuntimeOp::Release => unreachable!("release in Heap IR"),
                // There is no scheduler. Defects terminate directly, so no cleanup
                // ever runs with a pending defect.
                RuntimeOp::Point | RuntimeOp::ReleaseFailed | RuntimeOp::ReleaseRaised => {}
                RuntimeOp::ArrayOwn => {
                    self.emit_helper_call(ctx, dst, Helper::ArrayOwn, args, None)
                }
                RuntimeOp::ArrayNew => {
                    self.load_operand_word(ctx, &args[0], Reg::R0);
                    self.load_operand_word(ctx, &args[1], Reg::R1);
                    self.buf.cmp_reg(Reg::R1, Reg::R0);
                    self.buf.it(Cond::Lt);
                    self.buf.mov_reg(Reg::R1, Reg::R0);
                    self.buf.sub_reg(Reg::R0, Reg::R1, Reg::R0);
                    self.buf.mov_imm32(Reg::R1, 0);
                    self.call_helper(Helper::AllocArray);
                    if let Some(d) = dst {
                        self.store_word(ctx, d, Reg::R0);
                    }
                }
                RuntimeOp::Concat => {
                    let Some(d) = dst else {
                        return;
                    };
                    self.load_operand_word(ctx, &args[0], Reg::R4);
                    for (i, a) in args[1..].iter().enumerate() {
                        self.buf.mov_reg(Reg::R0, Reg::R4);
                        self.load_operand_word(ctx, a, Reg::R1);
                        self.call_helper(Helper::Concat2);
                        self.buf.mov_reg(Reg::R5, Reg::R4);
                        self.buf.mov_reg(Reg::R4, Reg::R0);
                        if i > 0 {
                            // The string joined so far is a temporary of this operation.
                            self.buf.mov_reg(Reg::R0, Reg::R5);
                            self.emit_drop_r0();
                        }
                    }
                    self.store_word(ctx, d, Reg::R4);
                }
                RuntimeOp::ShowString
                | RuntimeOp::DefectTake
                | RuntimeOp::DefectResume
                | RuntimeOp::Hold
                | RuntimeOp::Unhold
                | RuntimeOp::Released => {
                    self.unsupported(format!(
                        "runtime op `{}` in `{}` is not supported on Thumb-2 yet",
                        op.name(),
                        f.name
                    ));
                }
            },
            Value::Handler { .. } => {
                // Inert handler shell left after static devirtualization (`opt::handlers`).
                if let Some(d) = dst {
                    self.buf.mov_imm32(Reg::R0, 0);
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Value::FnRef(_)
            | Value::Closure(_)
            | Value::EvLookup { .. }
            | Value::EvExtend { .. }
            | Value::Fiber { .. }
            | Value::IsError { .. }
            | Value::AsError { .. } => {
                self.unsupported(format!("unsupported LIR value in `{}` on Thumb-2", f.name));
            }
        }
    }

    fn emit_call(
        &mut self,
        f: &Function,
        ctx: &FnCtx,
        dst: Option<VarId>,
        callee: &Callee,
        args: &[Operand],
    ) {
        let mut words = Vec::new();
        if let Callee::Indirect(cv) = callee {
            words.push((Operand::Var(*cv), Repr::Ref));
        }
        for a in args {
            words.push((a.clone(), self.operand_repr(f, a)));
        }

        // First spill any stack arguments (> word 3).
        let mut w_idx = 0u32;
        for (a, repr) in &words {
            if *repr == Repr::I64 {
                if w_idx >= 4 {
                    self.load_operand_i64(ctx, a, Reg::R0, Reg::R1);
                    self.store_to_sp(Reg::R0, (w_idx - 4) * 4);
                    self.store_to_sp(Reg::R1, (w_idx - 4 + 1) * 4);
                }
                w_idx += 2;
            } else {
                if w_idx >= 4 {
                    self.load_operand_word(ctx, a, Reg::R0);
                    self.store_to_sp(Reg::R0, (w_idx - 4) * 4);
                }
                w_idx += 1;
            }
        }

        // Then load register arguments into r0..r3 via scratch r4..r7 so no slot clobbers another.
        let mut r_idx = 0u32;
        for (a, repr) in &words {
            if r_idx >= 4 {
                break;
            }
            if *repr == Repr::I64 {
                let lo = reg_arg(r_idx);
                if r_idx + 1 < 4 {
                    let hi = reg_arg(r_idx + 1);
                    self.load_operand_i64(ctx, a, lo, hi);
                } else {
                    self.load_operand_i64(ctx, a, lo, Reg::R12);
                    self.store_to_sp(Reg::R12, 0);
                }
                r_idx += 2;
            } else {
                self.load_operand_word(ctx, a, reg_arg(r_idx));
                r_idx += 1;
            }
        }

        match callee {
            Callee::Direct(cid) => {
                let lbl = self.fn_labels[cid];
                self.buf.bl(lbl);
            }
            Callee::Indirect(_) => {
                self.buf.ldr_imm12(Reg::R12, Reg::R0, 0);
                self.buf.blx(Reg::R12);
            }
            Callee::Op { .. } => {
                self.unsupported(format!(
                    "dynamic effect op in `{}` is not supported on Thumb-2",
                    f.name
                ));
            }
        }

        if let Some(d) = dst {
            if f.vars[d].repr == Repr::I64 {
                self.store_i64(ctx, d, Reg::R0, Reg::R1);
            } else {
                self.store_word(ctx, d, Reg::R0);
            }
        } else if let Callee::Direct(cid) = callee
            && repr_of(&self.m.core, self.m.functions[*cid].ret) == Repr::Ref
        {
            self.emit_drop_r0();
        }
    }

    fn emit_debug_print(&mut self, ctx: &FnCtx, message: &Operand) {
        // Hardware has no console: the message is discarded there.
        if self.is_qemu {
            self.load_operand_word(ctx, message, Reg::R0);
            self.call_helper(Helper::Write0);
            let nl = self.intern_string("\n");
            self.load_data_addr(Reg::R0, nl);
            self.call_helper(Helper::Write0);
        }
    }

    /// Calls a helper on the operands `args`, which it borrows (`Array.set` consumes its first),
    /// and stores its result, or gives it up when nothing uses it. `desc` is loaded last, into
    /// the register after the arguments.
    fn emit_helper_call(
        &mut self,
        ctx: &FnCtx,
        dst: Option<VarId>,
        h: Helper,
        args: &[Operand],
        desc: Option<Descriptor>,
    ) {
        for (i, a) in args.iter().enumerate() {
            self.load_operand_word(ctx, a, reg_arg(i as u32));
        }
        let desc_reg = |n: usize| reg_arg(n as u32);
        match desc {
            Some(Descriptor::Array { ref_elems }) => {
                let v = if ref_elems { DESC_REF_ARRAY } else { 0 };
                self.buf.mov_imm32(desc_reg(args.len()), v);
            }
            Some(Descriptor::Payload(refs)) => {
                self.load_descriptor(desc_reg(args.len()), refs);
            }
            None => {}
        }
        self.call_helper(h);
        if let Some(d) = dst {
            self.store_word(ctx, d, Reg::R0);
        } else {
            self.emit_drop_r0();
        }
    }

    fn emit_prim(
        &mut self,
        f: &Function,
        ctx: &FnCtx,
        dst: Option<VarId>,
        op: PrimOp,
        ty: PrimTy,
        args: &[Operand],
    ) {
        match ty {
            PrimTy::I32 | PrimTy::Pos | PrimTy::U8 | PrimTy::U32 => {
                let unsigned = ty == PrimTy::U32;
                let mask_u8 = ty == PrimTy::U8;
                self.load_operand_word(ctx, &args[0], Reg::R0);
                if args.len() == 2 {
                    self.load_operand_word(ctx, &args[1], Reg::R1);
                }
                match op {
                    PrimOp::Add => {
                        self.buf.add_reg(Reg::R0, Reg::R0, Reg::R1);
                        if mask_u8 {
                            self.buf.uxtb(Reg::R0, Reg::R0);
                        }
                    }
                    PrimOp::Sub => {
                        self.buf.sub_reg(Reg::R0, Reg::R0, Reg::R1);
                        if mask_u8 {
                            self.buf.uxtb(Reg::R0, Reg::R0);
                        }
                    }
                    PrimOp::Mul => {
                        self.buf.mul(Reg::R0, Reg::R0, Reg::R1);
                        if mask_u8 {
                            self.buf.uxtb(Reg::R0, Reg::R0);
                        }
                    }
                    PrimOp::Div => {
                        self.emit_zero_divisor_check(&args[1]);
                        if unsigned {
                            self.buf.udiv(Reg::R0, Reg::R0, Reg::R1);
                        } else {
                            // Cortex-M4 SDIV naturally wraps INT_MIN / -1 -> INT_MIN!
                            self.buf.sdiv(Reg::R0, Reg::R0, Reg::R1);
                        }
                    }
                    PrimOp::Rem => {
                        self.emit_zero_divisor_check(&args[1]);
                        if unsigned {
                            self.buf.udiv(Reg::R2, Reg::R0, Reg::R1);
                        } else {
                            self.buf.sdiv(Reg::R2, Reg::R0, Reg::R1);
                        }
                        self.buf.mls(Reg::R0, Reg::R2, Reg::R1, Reg::R0);
                    }
                    PrimOp::Neg => {
                        self.buf.rsb_imm0(Reg::R0, Reg::R0);
                        if mask_u8 {
                            self.buf.uxtb(Reg::R0, Reg::R0);
                        }
                    }
                    PrimOp::Not => {
                        self.buf.cmp_imm8(Reg::R0, 0);
                        self.buf.mov_imm32(Reg::R0, 0);
                        self.buf.it(Cond::Eq);
                        self.buf.movw(Reg::R0, 1);
                    }
                    PrimOp::Eq | PrimOp::Ne | PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                        let cond = match (op, unsigned) {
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
                            _ => unreachable!(),
                        };
                        self.buf.cmp_reg(Reg::R0, Reg::R1);
                        self.buf.mov_imm32(Reg::R0, 0);
                        self.buf.it(cond);
                        self.buf.movw(Reg::R0, 1);
                    }
                }
                if let Some(d) = dst {
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            PrimTy::I64 | PrimTy::U64 => {
                let unsigned = ty == PrimTy::U64;
                self.load_operand_i64(ctx, &args[0], Reg::R0, Reg::R1);
                if args.len() == 2 {
                    self.load_operand_i64(ctx, &args[1], Reg::R2, Reg::R3);
                }
                match op {
                    PrimOp::Add => {
                        self.buf.adds_reg(Reg::R0, Reg::R0, Reg::R2);
                        self.buf.adc_reg(Reg::R1, Reg::R1, Reg::R3);
                        if let Some(d) = dst {
                            self.store_i64(ctx, d, Reg::R0, Reg::R1);
                        }
                    }
                    PrimOp::Sub => {
                        self.buf.subs_reg(Reg::R0, Reg::R0, Reg::R2);
                        self.buf.sbc_reg(Reg::R1, Reg::R1, Reg::R3);
                        if let Some(d) = dst {
                            self.store_i64(ctx, d, Reg::R0, Reg::R1);
                        }
                    }
                    PrimOp::Mul => {
                        self.buf.umull(Reg::R4, Reg::R5, Reg::R0, Reg::R2);
                        self.buf.mla(Reg::R5, Reg::R0, Reg::R3, Reg::R5);
                        self.buf.mla(Reg::R5, Reg::R1, Reg::R2, Reg::R5);
                        if let Some(d) = dst {
                            self.store_i64(ctx, d, Reg::R4, Reg::R5);
                        }
                    }
                    PrimOp::Neg => {
                        self.buf.rsbs_imm0(Reg::R0, Reg::R0);
                        self.buf.mov_imm32(Reg::R4, 0);
                        self.buf.sbc_reg(Reg::R1, Reg::R4, Reg::R1);
                        if let Some(d) = dst {
                            self.store_i64(ctx, d, Reg::R0, Reg::R1);
                        }
                    }
                    PrimOp::Eq | PrimOp::Ne => {
                        self.buf.eor_reg(Reg::R0, Reg::R0, Reg::R2);
                        self.buf.eor_reg(Reg::R1, Reg::R1, Reg::R3);
                        self.buf.orr_reg(Reg::R0, Reg::R0, Reg::R1);
                        self.buf.cmp_imm8(Reg::R0, 0);
                        let cond = if op == PrimOp::Eq { Cond::Eq } else { Cond::Ne };
                        self.buf.mov_imm32(Reg::R0, 0);
                        self.buf.it(cond);
                        self.buf.movw(Reg::R0, 1);
                        if let Some(d) = dst {
                            self.store_word(ctx, d, Reg::R0);
                        }
                    }
                    PrimOp::Lt | PrimOp::Le | PrimOp::Gt | PrimOp::Ge => {
                        let done = self.buf.new_label();
                        let set_true = self.buf.new_label();
                        let set_false = self.buf.new_label();
                        self.buf.cmp_reg(Reg::R1, Reg::R3);
                        let (hi_t, hi_f, lo_t) = match (op, unsigned) {
                            (PrimOp::Lt, false) => (Cond::Lt, Cond::Gt, Cond::Cc),
                            (PrimOp::Le, false) => (Cond::Lt, Cond::Gt, Cond::Ls),
                            (PrimOp::Gt, false) => (Cond::Gt, Cond::Lt, Cond::Hi),
                            (PrimOp::Ge, false) => (Cond::Gt, Cond::Lt, Cond::Cs),
                            (PrimOp::Lt, true) => (Cond::Cc, Cond::Hi, Cond::Cc),
                            (PrimOp::Le, true) => (Cond::Cc, Cond::Hi, Cond::Ls),
                            (PrimOp::Gt, true) => (Cond::Hi, Cond::Cc, Cond::Hi),
                            (PrimOp::Ge, true) => (Cond::Hi, Cond::Cc, Cond::Cs),
                            _ => unreachable!(),
                        };
                        self.buf.b_cond(hi_t, set_true);
                        self.buf.b_cond(hi_f, set_false);
                        self.buf.cmp_reg(Reg::R0, Reg::R2);
                        self.buf.b_cond(lo_t, set_true);
                        self.buf.bind(set_false);
                        self.buf.mov_imm32(Reg::R0, 0);
                        self.buf.b(done);
                        self.buf.bind(set_true);
                        self.buf.mov_imm32(Reg::R0, 1);
                        self.buf.bind(done);
                        if let Some(d) = dst {
                            self.store_word(ctx, d, Reg::R0);
                        }
                    }
                    PrimOp::Div | PrimOp::Rem | PrimOp::Not => {
                        self.unsupported(format!(
                            "64-bit op `{op:?}` in `{}` is not supported on Thumb-2 yet",
                            f.name
                        ));
                    }
                }
            }
            PrimTy::F64 => {
                self.unsupported(format!(
                    "Float (F64) in `{}` is not supported on Thumb-2 yet",
                    f.name
                ));
            }
            PrimTy::String => {
                self.unsupported(format!(
                    "String comparison `{op:?}` in `{}` is not supported on Thumb-2 yet",
                    f.name
                ));
            }
        }
    }

    /// Traps when the divisor, already in `R1`, is zero. A nonzero constant needs no test.
    fn emit_zero_divisor_check(&mut self, divisor: &Operand) {
        if may_be_zero(divisor) {
            let defect = self.helper(Helper::Defect);
            self.buf.cmp_imm8(Reg::R1, 0);
            self.buf.b_cond(Cond::Eq, defect);
        }
    }

    fn emit_shift32(
        &mut self,
        ctx: &FnCtx,
        dst: Option<VarId>,
        args: &[Operand],
        kind: ShiftKind,
        mask_u8: bool,
    ) {
        let def = self.helper(Helper::Defect);
        self.load_operand_word(ctx, &args[0], Reg::R0);
        self.load_operand_word(ctx, &args[1], Reg::R1);
        self.buf.cmp_imm8(Reg::R1, 0);
        self.buf.b_cond(Cond::Lt, def);
        let done = self.buf.new_label();
        let clamp = self.buf.new_label();
        self.buf.cmp_imm8(Reg::R1, 32);
        self.buf.b_cond(Cond::Ge, clamp);
        match kind {
            ShiftKind::Shl => self.buf.lsl_reg(Reg::R0, Reg::R0, Reg::R1),
            ShiftKind::Lsr => self.buf.lsr_reg(Reg::R0, Reg::R0, Reg::R1),
            ShiftKind::Asr => self.buf.asr_reg(Reg::R0, Reg::R0, Reg::R1),
        }
        self.buf.b(done);
        self.buf.bind(clamp);
        match kind {
            ShiftKind::Shl | ShiftKind::Lsr => self.buf.mov_imm32(Reg::R0, 0),
            ShiftKind::Asr => self.buf.asr_imm(Reg::R0, Reg::R0, 31),
        }
        self.buf.bind(done);
        if mask_u8 {
            self.buf.uxtb(Reg::R0, Reg::R0);
        }
        if let Some(d) = dst {
            self.store_word(ctx, d, Reg::R0);
        }
    }

    /// Whether the elements of the array `op` are references.
    fn array_operand_has_refs(&self, f: &Function, op: &Operand) -> bool {
        matches!(op, Operand::Var(v) if array_elem_is_ref(&self.m.core, f.vars[*v].ty))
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
            Builtin::IntBitAnd | Builtin::UIntBitAnd | Builtin::UInt8BitAnd => {
                self.load_operand_word(ctx, &args[0], Reg::R0);
                self.load_operand_word(ctx, &args[1], Reg::R1);
                self.buf.and_reg(Reg::R0, Reg::R0, Reg::R1);
                if op == Builtin::UInt8BitAnd {
                    self.buf.uxtb(Reg::R0, Reg::R0);
                }
                if let Some(d) = dst {
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::IntBitOr | Builtin::UIntBitOr | Builtin::UInt8BitOr => {
                self.load_operand_word(ctx, &args[0], Reg::R0);
                self.load_operand_word(ctx, &args[1], Reg::R1);
                self.buf.orr_reg(Reg::R0, Reg::R0, Reg::R1);
                if op == Builtin::UInt8BitOr {
                    self.buf.uxtb(Reg::R0, Reg::R0);
                }
                if let Some(d) = dst {
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::IntBitXor | Builtin::UIntBitXor | Builtin::UInt8BitXor => {
                self.load_operand_word(ctx, &args[0], Reg::R0);
                self.load_operand_word(ctx, &args[1], Reg::R1);
                self.buf.eor_reg(Reg::R0, Reg::R0, Reg::R1);
                if op == Builtin::UInt8BitXor {
                    self.buf.uxtb(Reg::R0, Reg::R0);
                }
                if let Some(d) = dst {
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::IntBitNot | Builtin::UIntBitNot | Builtin::UInt8BitNot => {
                self.load_operand_word(ctx, &args[0], Reg::R0);
                self.buf.mvn_reg(Reg::R0, Reg::R0);
                if op == Builtin::UInt8BitNot {
                    self.buf.uxtb(Reg::R0, Reg::R0);
                }
                if let Some(d) = dst {
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::IntShiftLeft | Builtin::UIntShiftLeft => {
                self.emit_shift32(ctx, dst, args, ShiftKind::Shl, false);
            }
            Builtin::UInt8ShiftLeft => {
                self.emit_shift32(ctx, dst, args, ShiftKind::Shl, true);
            }
            Builtin::IntShiftRight => {
                self.emit_shift32(ctx, dst, args, ShiftKind::Asr, false);
            }
            Builtin::IntShiftRightUnsigned | Builtin::UIntShiftRight => {
                self.emit_shift32(ctx, dst, args, ShiftKind::Lsr, false);
            }
            Builtin::UInt8ShiftRight => {
                self.emit_shift32(ctx, dst, args, ShiftKind::Lsr, true);
            }
            Builtin::UInt8ToInt
            | Builtin::UInt8FromIntBits
            | Builtin::UIntFromIntBits
            | Builtin::UIntToIntBits => {
                if let Some(d) = dst {
                    self.load_operand_word(ctx, &args[0], Reg::R0);
                    if matches!(op, Builtin::UInt8ToInt | Builtin::UInt8FromIntBits) {
                        self.buf.uxtb(Reg::R0, Reg::R0);
                    }
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::Int64FromInt => {
                if let Some(d) = dst {
                    self.load_operand_word(ctx, &args[0], Reg::R0);
                    self.buf.asr_imm(Reg::R1, Reg::R0, 31);
                    self.store_i64(ctx, d, Reg::R0, Reg::R1);
                }
            }
            Builtin::Int64ToInt => {
                if let Some(d) = dst {
                    self.load_operand_i64(ctx, &args[0], Reg::R0, Reg::R1);
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::UIntToInt64 | Builtin::UInt64FromUInt => {
                if let Some(d) = dst {
                    self.load_operand_word(ctx, &args[0], Reg::R0);
                    self.buf.mov_imm32(Reg::R1, 0);
                    self.store_i64(ctx, d, Reg::R0, Reg::R1);
                }
            }
            Builtin::UInt64FromInt64Bits | Builtin::UInt64ToInt64Bits => {
                if let Some(d) = dst {
                    self.load_operand_i64(ctx, &args[0], Reg::R0, Reg::R1);
                    self.store_i64(ctx, d, Reg::R0, Reg::R1);
                }
            }
            Builtin::Int64BitAnd | Builtin::UInt64BitAnd => {
                self.load_operand_i64(ctx, &args[0], Reg::R0, Reg::R1);
                self.load_operand_i64(ctx, &args[1], Reg::R2, Reg::R3);
                self.buf.and_reg(Reg::R0, Reg::R0, Reg::R2);
                self.buf.and_reg(Reg::R1, Reg::R1, Reg::R3);
                if let Some(d) = dst {
                    self.store_i64(ctx, d, Reg::R0, Reg::R1);
                }
            }
            Builtin::Int64BitOr | Builtin::UInt64BitOr => {
                self.load_operand_i64(ctx, &args[0], Reg::R0, Reg::R1);
                self.load_operand_i64(ctx, &args[1], Reg::R2, Reg::R3);
                self.buf.orr_reg(Reg::R0, Reg::R0, Reg::R2);
                self.buf.orr_reg(Reg::R1, Reg::R1, Reg::R3);
                if let Some(d) = dst {
                    self.store_i64(ctx, d, Reg::R0, Reg::R1);
                }
            }
            Builtin::Int64BitXor | Builtin::UInt64BitXor => {
                self.load_operand_i64(ctx, &args[0], Reg::R0, Reg::R1);
                self.load_operand_i64(ctx, &args[1], Reg::R2, Reg::R3);
                self.buf.eor_reg(Reg::R0, Reg::R0, Reg::R2);
                self.buf.eor_reg(Reg::R1, Reg::R1, Reg::R3);
                if let Some(d) = dst {
                    self.store_i64(ctx, d, Reg::R0, Reg::R1);
                }
            }
            Builtin::Int64BitNot | Builtin::UInt64BitNot => {
                self.load_operand_i64(ctx, &args[0], Reg::R0, Reg::R1);
                self.buf.mvn_reg(Reg::R0, Reg::R0);
                self.buf.mvn_reg(Reg::R1, Reg::R1);
                if let Some(d) = dst {
                    self.store_i64(ctx, d, Reg::R0, Reg::R1);
                }
            }
            Builtin::IntToString => {
                self.emit_helper_call(ctx, dst, Helper::IntToStr, args, None);
            }
            // A UInt8 is held as its value, so its digits are those of the unsigned word.
            Builtin::UIntToString | Builtin::UInt8ToString => {
                self.emit_helper_call(ctx, dst, Helper::UintToStr, args, None);
            }
            // Strings and bytes share their length-prefixed UTF-8 storage.
            Builtin::BytesEncodeUtf8 => {
                if let Some(d) = dst {
                    self.load_operand_word(ctx, &args[0], Reg::R0);
                    self.emit_dup_r0();
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::StringByteSize | Builtin::BytesSize => {
                if let Some(d) = dst {
                    self.load_operand_word(ctx, &args[0], Reg::R0);
                    self.buf.ldr_imm12(Reg::R0, Reg::R0, 0);
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::StringAppend => {
                self.emit_helper_call(ctx, dst, Helper::Concat2, args, None);
            }
            Builtin::ArrayFill
            | Builtin::ArrayFromList
            | Builtin::ArrayConcat
            | Builtin::ArrayMapRange => {
                let ref_elems = dst.is_some_and(|d| array_elem_is_ref(&self.m.core, f.vars[d].ty));
                let h = if op == Builtin::ArrayFill {
                    Helper::ArrayFill
                } else if op == Builtin::ArrayFromList {
                    Helper::ArrayFromList
                } else if op == Builtin::ArrayConcat {
                    Helper::ArrayConcat
                } else {
                    Helper::ArrayMapRange
                };
                let unit_fill;
                let args = if op == Builtin::ArrayFill && args.len() == 1 {
                    unit_fill = [Operand::Const(Const::Unit), args[0].clone()];
                    &unit_fill[..]
                } else {
                    args
                };
                self.emit_helper_call(ctx, dst, h, args, Some(Descriptor::Array { ref_elems }));
            }
            Builtin::ArrayToList => {
                let ref_elems = self.array_operand_has_refs(f, &args[0]);
                let refs = list_cell_refs(ref_elems);
                self.emit_helper_call(
                    ctx,
                    dst,
                    Helper::ArrayToList,
                    args,
                    Some(Descriptor::Payload(refs)),
                );
            }
            Builtin::ArraySize => {
                if let Some(d) = dst {
                    self.load_operand_word(ctx, &args[0], Reg::R0);
                    self.buf.ldr_imm12(Reg::R0, Reg::R0, 0);
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::ArrayGet => {
                let refs: &[u32] = if self.array_operand_has_refs(f, &args[0]) {
                    &[4]
                } else {
                    &[]
                };
                self.emit_helper_call(
                    ctx,
                    dst,
                    Helper::ArrayGet,
                    args,
                    Some(Descriptor::Payload(refs)),
                );
            }
            Builtin::ArrayGetOr => {
                if let Some(d) = dst {
                    self.load_operand_word(ctx, &args[0], Reg::R0);
                    self.load_operand_word(ctx, &args[1], Reg::R1);
                    self.load_operand_word(
                        ctx,
                        args.get(2).unwrap_or(&Operand::Const(Const::Unit)),
                        Reg::R2,
                    );
                    self.buf.ldr_imm12(Reg::R3, Reg::R0, 0);
                    let oob = self.buf.new_label();
                    let done = self.buf.new_label();
                    self.buf.cmp_reg(Reg::R1, Reg::R3);
                    self.buf.b_cond(Cond::Cs, oob);
                    self.buf.addw(Reg::R1, Reg::R1, 1);
                    self.buf.ldr_reg_lsl(Reg::R0, Reg::R0, Reg::R1, 2);
                    self.buf.b(done);
                    self.buf.bind(oob);
                    self.buf.mov_reg(Reg::R0, Reg::R2);
                    self.buf.bind(done);
                    if f.vars[d].repr == Repr::Ref {
                        self.emit_dup_r0();
                    }
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::BytesGetOr => {
                if let Some(d) = dst {
                    self.load_operand_word(ctx, &args[0], Reg::R0);
                    self.load_operand_word(ctx, &args[1], Reg::R1);
                    self.load_operand_word(ctx, &args[2], Reg::R2);
                    self.buf.ldr_imm12(Reg::R3, Reg::R0, 0);
                    let done = self.buf.new_label();
                    self.buf.cmp_reg(Reg::R1, Reg::R3);
                    self.buf.b_cond(Cond::Cs, done);
                    self.buf.add_reg(Reg::R0, Reg::R0, Reg::R1);
                    self.buf.ldrb_imm12(Reg::R2, Reg::R0, 4);
                    self.buf.bind(done);
                    self.store_word(ctx, d, Reg::R2);
                }
            }
            Builtin::ArrayStoreUnchecked => {
                self.load_operand_word(ctx, &args[0], Reg::R0);
                self.load_operand_word(ctx, &args[1], Reg::R1);
                self.load_operand_word(ctx, &args[2], Reg::R2);
                self.buf.addw(Reg::R1, Reg::R1, 1);
                self.buf.str_reg_lsl(Reg::R2, Reg::R0, Reg::R1, 2);
                if let Some(d) = dst {
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::ArrayLoadUnchecked => {
                if let Some(d) = dst {
                    self.load_operand_word(ctx, &args[0], Reg::R0);
                    self.load_operand_word(ctx, &args[1], Reg::R1);
                    self.buf.addw(Reg::R1, Reg::R1, 1);
                    self.buf.ldr_reg_lsl(Reg::R0, Reg::R0, Reg::R1, 2);
                    if f.vars[d].repr == Repr::Ref {
                        self.emit_dup_r0();
                    }
                    self.store_word(ctx, d, Reg::R0);
                }
            }
            Builtin::ArraySet => {
                let value = args.get(2).cloned().unwrap_or(Operand::Const(Const::Unit));
                self.emit_helper_call(
                    ctx,
                    dst,
                    Helper::ArraySet,
                    &[args[0].clone(), args[1].clone(), value],
                    None,
                );
            }
            Builtin::ArraySlice => {
                self.emit_helper_call(ctx, dst, Helper::ArraySlice, args, None);
            }
            Builtin::DebugPrint => self.emit_debug_print(ctx, &args[0]),
            Builtin::Panic | Builtin::Todo | Builtin::AssertFail => {
                let def = self.helper(Helper::Defect);
                self.buf.b(def);
            }
            // Exhaustive burndown list of not-yet-implemented builtins on Thumb-2.
            Builtin::StringLength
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
            | Builtin::IntParse
            | Builtin::IntCheckedAdd
            | Builtin::IntCheckedSub
            | Builtin::Int64ToString
            | Builtin::Int64ShiftLeft
            | Builtin::Int64ShiftRight
            | Builtin::Int64ShiftRightUnsigned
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
            | Builtin::UInt64ToString
            | Builtin::UInt64Parse
            | Builtin::UInt64CheckedAdd
            | Builtin::UInt64CheckedSub
            | Builtin::UInt64ShiftLeft
            | Builtin::UInt64ShiftRight
            | Builtin::FloatToString
            | Builtin::FloatFromInt
            | Builtin::FloatParse
            | Builtin::FloatFloor
            | Builtin::FloatCeil
            | Builtin::FloatRound
            | Builtin::FloatTruncate
            | Builtin::BytesFromList
            | Builtin::BytesToList
            | Builtin::BytesGet
            | Builtin::BytesSlice
            | Builtin::BytesConcat
            | Builtin::BytesDecodeValidUtf8
            | Builtin::Dbg
            | Builtin::Inspect
            | Builtin::CellNew
            | Builtin::CellGet
            | Builtin::CellSet
            | Builtin::ShowString => {
                self.unsupported(format!(
                    "builtin `{op:?}` in `{}` is not supported on Thumb-2 yet",
                    f.name
                ));
            }
        }
    }
}

fn is_pure_handler_ctor(f: &Function) -> bool {
    if f.body.is_none() || f.external.is_some() || f.fails || f.suspends {
        return false;
    }
    let handler_only = find_handler_only_closures(f);
    for (_, stmt) in f.stmts.iter() {
        match stmt {
            Stmt::Dup(_) | Stmt::Drop(_) => {}
            Stmt::Let {
                value: Value::Handler { .. },
                on_defect: None,
                on_suspend: None,
                ..
            } => {}
            Stmt::Let {
                dst: Some(d),
                value: Value::MakeClosure { .. },
                on_defect: None,
                on_suspend: None,
                ..
            } if handler_only.contains(d) => {}
            Stmt::Let { .. }
            | Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Protect { .. } => return false,
        }
    }
    for (_, seq) in f.seqs.iter() {
        match seq.term {
            Term::Return(_) | Term::Yield(_) => {}
            Term::Fail(_)
            | Term::Break { .. }
            | Term::Recur(_)
            | Term::Defect(_, _)
            | Term::Unwind
            | Term::Unreachable => return false,
        }
    }
    true
}

fn collect_dead_handler_calls(
    m: &Module,
    reachable: &[FnId],
) -> FxHashMap<FnId, FxHashSet<StmtId>> {
    let mut out: FxHashMap<FnId, FxHashSet<StmtId>> = FxHashMap::default();
    for &id in reachable {
        let f = &m.functions[id];
        let mut dead = FxHashSet::default();
        for (sid, stmt) in f.stmts.iter() {
            if let Stmt::Let {
                dst,
                value:
                    Value::Call {
                        callee: Callee::Direct(cid),
                        suspends: false,
                        on_fail: None,
                        ..
                    },
                on_defect: None,
                on_suspend: None,
            } = stmt
                && is_pure_handler_ctor(&m.functions[*cid])
            {
                let only_rc = match dst {
                    None => true,
                    Some(d) => !var_has_non_rc_use(f, *d, None),
                };
                if only_rc {
                    dead.insert(sid);
                }
            }
        }
        if !dead.is_empty() {
            out.insert(id, dead);
        }
    }
    out
}

fn var_has_non_rc_use(
    f: &Function,
    target: VarId,
    ignore_stmts: Option<&FxHashSet<StmtId>>,
) -> bool {
    for (sid, stmt) in f.stmts.iter() {
        if ignore_stmts.is_some_and(|s| s.contains(&sid)) {
            continue;
        }
        match stmt {
            Stmt::Dup(_) | Stmt::Drop(_) => {}
            Stmt::Let { value, .. } => {
                let mut hit = false;
                value.for_each_var(|v| {
                    if v == target {
                        hit = true;
                    }
                });
                if hit {
                    return true;
                }
            }
            Stmt::If {
                cond: Operand::Var(v),
                ..
            }
            | Stmt::Switch {
                on: SwitchOn::Tag(v) | SwitchOn::Lit(v),
                ..
            } if *v == target => return true,
            Stmt::If { .. } | Stmt::Switch { .. } | Stmt::Block { .. } | Stmt::Protect { .. } => {}
            Stmt::Loop { inits, .. } => {
                if inits
                    .iter()
                    .any(|op| matches!(op, Operand::Var(v) if *v == target))
                {
                    return true;
                }
            }
        }
    }
    for (_, seq) in f.seqs.iter() {
        match &seq.term {
            Term::Yield(Some(Operand::Var(v)))
            | Term::Return(Some(Operand::Var(v)))
            | Term::Break {
                value: Some(Operand::Var(v)),
                ..
            }
            | Term::Fail(Operand::Var(v))
            | Term::Defect(Operand::Var(v), _)
                if *v == target =>
            {
                return true;
            }
            Term::Recur(ops)
                if ops
                    .iter()
                    .any(|op| matches!(op, Operand::Var(v) if *v == target)) =>
            {
                return true;
            }
            Term::Yield(_)
            | Term::Return(_)
            | Term::Break { .. }
            | Term::Fail(_)
            | Term::Defect(_, _)
            | Term::Recur(_)
            | Term::Unwind
            | Term::Unreachable => {}
        }
    }
    false
}

fn collect_seq_stmts_recursive(f: &Function, seq_id: SeqId, out: &mut FxHashSet<StmtId>) {
    for &sid in &f.seqs[seq_id].stmts {
        out.insert(sid);
        match &f.stmts[sid] {
            Stmt::If { then, else_, .. } => {
                collect_seq_stmts_recursive(f, *then, out);
                collect_seq_stmts_recursive(f, *else_, out);
            }
            Stmt::Switch { cases, default, .. } => {
                for c in cases {
                    collect_seq_stmts_recursive(f, c.body, out);
                }
                if let Some(d) = default {
                    collect_seq_stmts_recursive(f, *d, out);
                }
            }
            Stmt::Loop { body, .. } | Stmt::Block { body, .. } => {
                collect_seq_stmts_recursive(f, *body, out);
            }
            Stmt::Protect { body, cleanup, .. } => {
                collect_seq_stmts_recursive(f, *body, out);
                collect_seq_stmts_recursive(f, *cleanup, out);
            }
            Stmt::Let { .. } | Stmt::Dup(_) | Stmt::Drop(_) => {}
        }
    }
}

/// Whether an integer divisor can be zero, which is a defect.
fn may_be_zero(divisor: &Operand) -> bool {
    !matches!(divisor, Operand::Const(Const::Int(n)) if *n != 0)
}

fn param_is_read_only(
    m: &Module,
    fid: FnId,
    param_idx: usize,
    visited: &mut FxHashSet<(FnId, usize)>,
) -> bool {
    if !visited.insert((fid, param_idx)) {
        return true;
    }
    let f = &m.functions[fid];
    if f.external.is_some() || param_idx >= f.params.len() {
        return false;
    }
    let p = f.params[param_idx];
    for (_, stmt) in f.stmts.iter() {
        match stmt {
            Stmt::Dup(_) | Stmt::Drop(_) => {}
            Stmt::Let { value, .. } => {
                if let Value::Field { base, .. } | Value::Tag(base) = value
                    && *base == p
                {
                    continue;
                }
                if let Value::Call {
                    callee: Callee::Direct(cid),
                    args,
                    ..
                } = value
                {
                    for (ai, arg) in args.iter().enumerate() {
                        if matches!(arg, Operand::Var(v) if *v == p)
                            && !param_is_read_only(m, *cid, ai, visited)
                        {
                            return false;
                        }
                    }
                    continue;
                }
                let mut hit = false;
                value.for_each_var(|v| hit |= v == p);
                if hit {
                    return false;
                }
            }
            Stmt::Switch {
                on: SwitchOn::Tag(_),
                ..
            } => {}
            Stmt::Switch {
                on: SwitchOn::Lit(v),
                ..
            } if *v == p => return false,
            Stmt::If {
                cond: Operand::Var(v),
                ..
            } if *v == p => return false,
            Stmt::Loop { inits, .. }
                if inits
                    .iter()
                    .any(|op| matches!(op, Operand::Var(v) if *v == p)) =>
            {
                return false;
            }
            Stmt::If { .. }
            | Stmt::Switch { .. }
            | Stmt::Loop { .. }
            | Stmt::Block { .. }
            | Stmt::Protect { .. } => {}
        }
    }
    for (_, seq) in f.seqs.iter() {
        match &seq.term {
            Term::Yield(Some(Operand::Var(v)))
            | Term::Return(Some(Operand::Var(v)))
            | Term::Break {
                value: Some(Operand::Var(v)),
                ..
            }
            | Term::Fail(Operand::Var(v))
            | Term::Defect(Operand::Var(v), _)
                if *v == p =>
            {
                return false;
            }
            Term::Recur(ops)
                if ops
                    .iter()
                    .any(|op| matches!(op, Operand::Var(v) if *v == p)) =>
            {
                return false;
            }
            Term::Yield(_)
            | Term::Return(_)
            | Term::Break { .. }
            | Term::Fail(_)
            | Term::Defect(_, _)
            | Term::Recur(_)
            | Term::Unwind
            | Term::Unreachable => {}
        }
    }
    true
}

fn find_stack_makes(
    m: &Module,
    f: &Function,
    dead_calls: Option<&FxHashSet<StmtId>>,
) -> FxHashSet<StmtId> {
    let mut in_loop = FxHashSet::default();
    for (_, stmt) in f.stmts.iter() {
        if let Stmt::Loop { body, .. } = stmt {
            collect_seq_stmts_recursive(f, *body, &mut in_loop);
        }
    }
    // Map block label -> dst, and seq -> enclosing stmt dst for alias propagation.
    let mut block_dsts = FxHashMap::default();
    let mut yield_dsts = FxHashMap::default();
    for (_, stmt) in f.stmts.iter() {
        match stmt {
            Stmt::Block { dst, label, .. } => {
                if let Some(d) = dst {
                    block_dsts.insert(*label, *d);
                }
            }
            Stmt::If {
                dst, then, else_, ..
            } => {
                if let Some(d) = dst {
                    yield_dsts.insert(*then, *d);
                    yield_dsts.insert(*else_, *d);
                }
            }
            Stmt::Switch {
                dst,
                cases,
                default,
                ..
            } => {
                if let Some(d) = dst {
                    for c in cases {
                        yield_dsts.insert(c.body, *d);
                    }
                    if let Some(def) = default {
                        yield_dsts.insert(*def, *d);
                    }
                }
            }
            Stmt::Let { .. }
            | Stmt::Loop { .. }
            | Stmt::Protect { .. }
            | Stmt::Dup(_)
            | Stmt::Drop(_) => {}
        }
    }

    let mut stack_makes = FxHashSet::default();
    for (sid, stmt) in f.stmts.iter() {
        if in_loop.contains(&sid) {
            continue;
        }
        let Stmt::Let {
            dst: Some(v0),
            value: Value::Make { ctor, args },
            ..
        } = stmt
        else {
            continue;
        };
        // A stack-held object is never freed, so it may not own references. One without fields is
        // static data.
        if args.is_empty()
            || emela_lir::enum_repr(&m.core, ctor.enum_id) != Repr::Ref
            || emela_lir::opt::drop_spec::has_reference(&m.core, f.vars[*v0].ty)
        {
            continue;
        }
        // Build transitive alias set within `f` through Block/Break, If/Switch Yield, and Coerce.
        let mut aliases = FxHashSet::default();
        aliases.insert(*v0);
        let mut changed = true;
        while changed {
            changed = false;
            for (_, st) in f.stmts.iter() {
                if let Stmt::Let {
                    dst: Some(d),
                    value: Value::Coerce(v),
                    ..
                } = st
                    && aliases.contains(v)
                    && aliases.insert(*d)
                {
                    changed = true;
                }
            }
            for (seq_id, seq) in f.seqs.iter() {
                match &seq.term {
                    Term::Break {
                        label,
                        value: Some(Operand::Var(v)),
                    } if aliases.contains(v) => {
                        if let Some(&bd) = block_dsts.get(label)
                            && aliases.insert(bd)
                        {
                            changed = true;
                        }
                    }
                    Term::Yield(Some(Operand::Var(v))) if aliases.contains(v) => {
                        if let Some(&yd) = yield_dsts.get(&seq_id)
                            && aliases.insert(yd)
                        {
                            changed = true;
                        }
                    }
                    Term::Break { .. }
                    | Term::Yield(_)
                    | Term::Return(_)
                    | Term::Fail(_)
                    | Term::Recur(_)
                    | Term::Defect(_, _)
                    | Term::Unwind
                    | Term::Unreachable => {}
                }
            }
        }

        // Verify every use of every alias in `f` is non-escaping and read-only.
        let mut ok = true;
        'check: for (u_sid, u_stmt) in f.stmts.iter() {
            if dead_calls.is_some_and(|s| s.contains(&u_sid)) {
                continue;
            }
            match u_stmt {
                Stmt::Dup(_) | Stmt::Drop(_) => {}
                Stmt::Let { value, .. } => {
                    if let Value::Field { base, .. } | Value::Tag(base) | Value::Coerce(base) =
                        value
                        && aliases.contains(base)
                    {
                        continue;
                    }
                    if let Value::Call {
                        callee: Callee::Direct(cid),
                        args,
                        ..
                    } = value
                    {
                        for (ai, arg) in args.iter().enumerate() {
                            if let Operand::Var(v) = arg
                                && aliases.contains(v)
                                && !param_is_read_only(m, *cid, ai, &mut FxHashSet::default())
                            {
                                ok = false;
                                break 'check;
                            }
                        }
                        continue;
                    }
                    value.for_each_var(|v| ok &= !aliases.contains(&v));
                    if !ok {
                        break 'check;
                    }
                }
                Stmt::Switch {
                    on: SwitchOn::Tag(_),
                    ..
                } => {}
                Stmt::Switch {
                    on: SwitchOn::Lit(v),
                    ..
                } if aliases.contains(v) => {
                    ok = false;
                    break 'check;
                }
                Stmt::If {
                    cond: Operand::Var(v),
                    ..
                } if aliases.contains(v) => {
                    ok = false;
                    break 'check;
                }
                Stmt::Loop { inits, .. }
                    if inits
                        .iter()
                        .any(|op| matches!(op, Operand::Var(v) if aliases.contains(v))) =>
                {
                    ok = false;
                    break 'check;
                }
                Stmt::If { .. }
                | Stmt::Switch { .. }
                | Stmt::Loop { .. }
                | Stmt::Block { .. }
                | Stmt::Protect { .. } => {}
            }
        }
        if ok {
            for (seq_id, seq) in f.seqs.iter() {
                match &seq.term {
                    Term::Break {
                        label,
                        value: Some(Operand::Var(v)),
                    } if aliases.contains(v) && block_dsts.contains_key(label) => {}
                    Term::Yield(Some(Operand::Var(v)))
                        if aliases.contains(v) && yield_dsts.contains_key(&seq_id) => {}
                    Term::Yield(Some(Operand::Var(v)))
                    | Term::Return(Some(Operand::Var(v)))
                    | Term::Break {
                        value: Some(Operand::Var(v)),
                        ..
                    }
                    | Term::Fail(Operand::Var(v))
                    | Term::Defect(Operand::Var(v), _)
                        if aliases.contains(v) =>
                    {
                        ok = false;
                        break;
                    }
                    Term::Recur(ops)
                        if ops
                            .iter()
                            .any(|op| matches!(op, Operand::Var(v) if aliases.contains(v))) =>
                    {
                        ok = false;
                        break;
                    }
                    Term::Yield(_)
                    | Term::Return(_)
                    | Term::Break { .. }
                    | Term::Fail(_)
                    | Term::Defect(_, _)
                    | Term::Recur(_)
                    | Term::Unwind
                    | Term::Unreachable => {}
                }
            }
        }
        if ok {
            stack_makes.insert(sid);
        }
    }
    stack_makes
}

fn collect_stack_makes(
    m: &Module,
    reachable: &[FnId],
    dead_handler_calls: &FxHashMap<FnId, FxHashSet<StmtId>>,
) -> FxHashMap<FnId, FxHashSet<StmtId>> {
    let mut out = FxHashMap::default();
    for &id in reachable {
        let makes = find_stack_makes(m, &m.functions[id], dead_handler_calls.get(&id));
        if !makes.is_empty() {
            out.insert(id, makes);
        }
    }
    out
}

fn find_handler_only_closures(f: &Function) -> FxHashSet<VarId> {
    let mut handler_ops = FxHashSet::default();
    for (_, stmt) in f.stmts.iter() {
        if let Stmt::Let {
            value: Value::Handler { ops, .. },
            ..
        } = stmt
        {
            for &op_v in ops {
                handler_ops.insert(op_v);
            }
        }
    }
    if handler_ops.is_empty() {
        return handler_ops;
    }
    let mut used_elsewhere = FxHashSet::default();
    for (_, stmt) in f.stmts.iter() {
        match stmt {
            Stmt::Let {
                value: Value::Handler { .. },
                ..
            }
            | Stmt::Dup(_)
            | Stmt::Drop(_) => {}
            Stmt::Let { value, .. } => {
                value.for_each_var(|v| {
                    used_elsewhere.insert(v);
                });
            }
            Stmt::If {
                cond: Operand::Var(v),
                ..
            }
            | Stmt::Switch {
                on: SwitchOn::Tag(v) | SwitchOn::Lit(v),
                ..
            } => {
                used_elsewhere.insert(*v);
            }
            Stmt::If {
                cond: Operand::Const(_),
                ..
            } => {}
            Stmt::Loop { inits, .. } => {
                for init in inits {
                    if let Operand::Var(v) = init {
                        used_elsewhere.insert(*v);
                    }
                }
            }
            Stmt::Block { .. } | Stmt::Protect { .. } => {}
        }
    }
    for (_, seq) in f.seqs.iter() {
        match &seq.term {
            Term::Yield(Some(Operand::Var(v)))
            | Term::Return(Some(Operand::Var(v)))
            | Term::Break {
                value: Some(Operand::Var(v)),
                ..
            }
            | Term::Fail(Operand::Var(v))
            | Term::Defect(Operand::Var(v), _) => {
                used_elsewhere.insert(*v);
            }
            Term::Recur(ops) => {
                for op in ops {
                    if let Operand::Var(v) = op {
                        used_elsewhere.insert(*v);
                    }
                }
            }
            Term::Yield(Some(Operand::Const(_)) | None)
            | Term::Return(Some(Operand::Const(_)) | None)
            | Term::Break {
                value: Some(Operand::Const(_)) | None,
                ..
            }
            | Term::Fail(Operand::Const(_))
            | Term::Defect(Operand::Const(_), _)
            | Term::Unwind
            | Term::Unreachable => {}
        }
    }
    handler_ops.retain(|v| !used_elsewhere.contains(v));
    handler_ops
}

/// The descriptor argument of a helper that allocates.
#[derive(Debug, Clone, Copy)]
enum Descriptor<'r> {
    Array {
        ref_elems: bool,
    },
    /// References at these payload offsets.
    Payload(&'r [u32]),
}

/// The payload offsets of the references of a list cell (`[head, tail]`).
fn list_cell_refs(ref_head: bool) -> &'static [u32] {
    if ref_head { &[0, 4] } else { &[4] }
}

#[derive(Debug, Clone, Copy)]
enum ShiftKind {
    Shl,
    Lsr,
    Asr,
}

#[inline]
fn reg_arg(idx: u32) -> Reg {
    match idx {
        0 => Reg::R0,
        1 => Reg::R1,
        2 => Reg::R2,
        3 => Reg::R3,
        _ => unreachable!("only r0..r3 are argument registers"),
    }
}
