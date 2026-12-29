//! Structural `wasmparser` verification of the 4-layer selectable runtime on `--target wasm`:
//! - `AllocatorPolicy::NoHeap` caps `MemoryType.maximum == Some(minimum)` and emits ZERO
//!   `memory.grow` instructions.
//! - `AllocatorPolicy::FixedPoolRc` sets `MemoryType.maximum` to the exact page budget covering
//!   `heap_base + max_bytes`.
//! - `RuntimeProfile::Embedded` enables Layer 4 reachability pruning and omits optional WASI
//!   imports.

use crate::common::*;
use emela_codegen_wasm::{
    AllocatorPolicy, RuntimeConfig, RuntimeOverrides, RuntimeProfile, RuntimeTarget, WasmOptions,
    layout,
};
use wasmparser::{Operator, Parser, Payload};

fn memory_limits(bytes: &[u8]) -> (u64, Option<u64>) {
    for payload in Parser::new(0).parse_all(bytes) {
        if let Payload::MemorySection(section) = payload.expect("valid wasm") {
            let mem = section
                .into_iter()
                .next()
                .expect("memory entry")
                .expect("valid memory type");
            return (mem.initial, mem.maximum);
        }
    }
    panic!("no memory section found");
}

fn count_memory_grow(bytes: &[u8]) -> usize {
    let mut count = 0usize;
    for payload in Parser::new(0).parse_all(bytes) {
        if let Payload::CodeSectionEntry(body) = payload.expect("valid wasm") {
            let mut ops = body.get_operators_reader().expect("ops reader");
            while !ops.eof() {
                if matches!(ops.read().expect("op"), Operator::MemoryGrow { .. }) {
                    count += 1;
                }
            }
        }
    }
    count
}

#[test]
fn no_heap_caps_memory_and_emits_no_memory_grow() {
    let src = r#"
fn fib(n: Int) -> Int {
  if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}
fn main() {
  if fib(10) != 55 { panic("bad") }
}
"#;
    let runtime = RuntimeConfig::for_profile(RuntimeProfile::Embedded, RuntimeTarget::Wasm)
        .with_overrides(RuntimeOverrides {
            allocator: Some(AllocatorPolicy::NoHeap),
            scheduler: None,
        });
    let out = to_output_with(
        src,
        WasmOptions {
            runtime,
            ..WasmOptions::default()
        },
    );
    wasmparser::validate(&out.module).expect("valid wasm");
    let (min_pages, max_pages) = memory_limits(&out.module);
    assert_eq!(max_pages, Some(min_pages), "NoHeap must cap memory growth");
    assert_eq!(
        count_memory_grow(&out.module),
        0,
        "NoHeap must not emit memory.grow"
    );
    assert!(
        component_imports(&out.module)
            .iter()
            .all(|i| !i.contains("environment")
                && !i.contains("random")
                && !i.contains("filesystem")),
        "Embedded must not carry optional WASI imports: {:?}",
        component_imports(&out.module)
    );
}

fn count_code_bodies(bytes: &[u8]) -> usize {
    let mut count = 0usize;
    for payload in Parser::new(0).parse_all(bytes) {
        if let Payload::CodeSectionEntry(_) = payload.expect("valid wasm") {
            count += 1;
        }
    }
    count
}

#[test]
fn fixed_pool_rc_sets_exact_memory_maximum_and_prunes_dead_functions() {
    let src = r#"
effect Ops {
  fn used() -> Int
  fn unused(x: Int) -> Int
}

fn heavy(x: Int) -> Int {
  a = x * 3 + 7
  b = a * 5 + 11
  c = b * 13 + 17
  d = c * 19 + 23
  e = d * 29 + 31
  a + b + c + d + e
}

handler MyOps: Ops {
  fn used() { 1 }
  fn unused(x) { heavy(x) + heavy(x + 1) + heavy(x + 2) }
}

fn main() {
  _ = with MyOps {
    ops = use Ops
    ops.used()
  }
  _ = [1, 2, 3]
  ()
}
"#;
    let budget: u32 = 64 * 1024;
    let emb_cfg = RuntimeConfig::for_profile(RuntimeProfile::Embedded, RuntimeTarget::Wasm)
        .with_overrides(RuntimeOverrides {
            allocator: Some(AllocatorPolicy::FixedPoolRc { max_bytes: budget }),
            scheduler: None,
        });
    let out = to_output_with(
        src,
        WasmOptions {
            runtime: emb_cfg,
            ..WasmOptions::default()
        },
    );
    wasmparser::validate(&out.module).expect("valid wasm");
    let (min_pages, max_pages) = memory_limits(&out.module);
    let expected_max = (u64::from(out.layout.heap_base) + u64::from(budget))
        .div_ceil(u64::from(layout::PAGE))
        .max(min_pages);
    assert_eq!(
        max_pages,
        Some(expected_max),
        "FixedPoolRc must enforce exact page maximum"
    );

    let std_out = to_output_with(src, WasmOptions::default());
    let (_, std_max) = memory_limits(&std_out.module);
    assert_eq!(std_max, None, "Standard profile keeps unbounded memory");
    let emb_bodies = count_code_bodies(&out.module);
    let std_bodies = count_code_bodies(&std_out.module);
    assert!(
        emb_bodies < std_bodies,
        "Embedded pruned module should have fewer code bodies ({emb_bodies} vs {std_bodies})"
    );
    assert!(
        out.module.len() < std_out.module.len(),
        "Embedded pruned module ({}) should be smaller than Standard ({})",
        out.module.len(),
        std_out.module.len()
    );
}
