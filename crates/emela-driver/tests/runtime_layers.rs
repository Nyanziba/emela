//! End-to-end verification of the selectable 4-layer runtime architecture across BOTH
//! `--target asm` and `--target wasm`, plus `Pome.toml` (`[build].runtime` / `[build.runtime_options]`)
//! and `emela-cli` (`--runtime embedded|standard|server`).

use std::path::Path;
use std::process::Command;

use emela_codegen_asm::{compile_for_platform_with_runtime, platform::Platform};
use emela_driver::{
    AllocatorPolicy, CoreAsm, CoreWasm, HostCapability, Input, Lower, MemoryFiles, OsFs,
    RunOptions, RuntimeConfig, RuntimeOverrides, RuntimeProfile, RuntimeTarget, SchedulerPolicy,
    Target, check, project_runtime, run,
};

fn build_and_run_asm(
    name: &str,
    src: &str,
    runtime: RuntimeConfig,
) -> Result<(i32, String, String, Vec<u8>), String> {
    build_and_run_asm_opt(name, src, runtime, true)
}

fn build_and_run_asm_opt(
    name: &str,
    src: &str,
    runtime: RuntimeConfig,
    optimize: bool,
) -> Result<(i32, String, String, Vec<u8>), String> {
    let file = format!("/{name}.emel");
    let fs = MemoryFiles::new([(file.as_str(), src)]);
    let input = Input::resolve(&fs, Path::new(&file)).map_err(|e| format!("{e:?}"))?;
    let mut frontend = Lower::default()
        .with_target(Target::Asm)
        .with_optimize(optimize);
    let mut backend = CoreAsm::default()
        .with_optimize(optimize)
        .with_leak_check(true)
        .with_runtime(runtime);
    let tmp = tempfile::tempdir().expect("tempdir");
    let opts = RunOptions {
        out_dir: tmp.path().to_path_buf(),
        js_host: std::path::PathBuf::new(),
        args: Vec::new(),
        output: emela_driver::Output::Capture,
    };
    let (analysis, output) = run(&fs, &input, &mut frontend, &mut backend, &opts, |_, _| {});
    if analysis.has_errors() {
        return Err(analysis
            .diagnostics
            .iter()
            .map(|d| d.message.clone())
            .collect::<Vec<_>>()
            .join("\n"));
    }
    let out = output.expect("asm output");
    let exe_name = if cfg!(windows) { "main.exe" } else { "main" };
    let bin = std::fs::read(tmp.path().join(exe_name)).expect("read asm binary");
    Ok((
        out.code,
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        bin,
    ))
}

fn build_and_run_wasm(
    name: &str,
    src: &str,
    runtime: RuntimeConfig,
) -> Result<(i32, String, String, Vec<u8>), String> {
    build_and_run_wasm_opt(name, src, runtime, true)
}

fn build_and_run_wasm_opt(
    name: &str,
    src: &str,
    runtime: RuntimeConfig,
    optimize: bool,
) -> Result<(i32, String, String, Vec<u8>), String> {
    let file = format!("/{name}.emel");
    let fs = MemoryFiles::new([(file.as_str(), src)]);
    let input = Input::resolve(&fs, Path::new(&file)).map_err(|e| format!("{e:?}"))?;
    let mut frontend = Lower::default()
        .with_target(Target::Wasm)
        .with_optimize(optimize);
    let mut backend = CoreWasm::default()
        .with_optimize(optimize)
        .with_runtime(runtime);
    let tmp = tempfile::tempdir().expect("tempdir");
    let opts = RunOptions {
        out_dir: tmp.path().to_path_buf(),
        js_host: std::path::PathBuf::new(),
        args: Vec::new(),
        output: emela_driver::Output::Capture,
    };
    let (analysis, output) = run(&fs, &input, &mut frontend, &mut backend, &opts, |_, _| {});
    if analysis.has_errors() {
        return Err(analysis
            .diagnostics
            .iter()
            .map(|d| d.message.clone())
            .collect::<Vec<_>>()
            .join("\n"));
    }
    let out = output.expect("wasm output");
    let wasm = std::fs::read(tmp.path().join("main.wasm")).expect("read wasm binary");
    Ok((
        out.code,
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        wasm,
    ))
}

fn check_windows_iat_slots(exe: &[u8]) -> (Vec<String>, usize) {
    let iat_rva = u32::from_le_bytes(exe[0x128..0x12C].try_into().unwrap());
    let iat_size = u32::from_le_bytes(exe[0x12C..0x130].try_into().unwrap());
    let text_vsize = u32::from_le_bytes(exe[0x148 + 8..0x148 + 12].try_into().unwrap()) as usize;
    let text_vaddr = u32::from_le_bytes(exe[0x148 + 12..0x148 + 16].try_into().unwrap());
    let text_raw_off = u32::from_le_bytes(exe[0x148 + 20..0x148 + 24].try_into().unwrap()) as usize;
    let text = &exe[text_raw_off..text_raw_off + text_vsize];
    let mut called = Vec::new();
    let names = [
        "ExitProcess",
        "GetStdHandle",
        "WriteFile",
        "VirtualAlloc",
        "SetConsoleOutputCP",
        "VirtualFree",
        "GetCommandLineW",
        "GetLastError",
    ];
    for i in 0..text.len().saturating_sub(6) {
        if text[i] == 0xFF && text[i + 1] == 0x15 {
            let disp = i32::from_le_bytes(text[i + 2..i + 6].try_into().unwrap());
            let next_rva = text_vaddr as i64 + (i + 6) as i64;
            let target = (next_rva + disp as i64) as u32;
            if target >= iat_rva
                && target < iat_rva + iat_size
                && (target - iat_rva).is_multiple_of(8)
            {
                let idx = ((target - iat_rva) / 8) as usize;
                if let Some(name) = names.get(idx) {
                    called.push((*name).to_owned());
                }
            }
        }
    }
    (called, text_vsize)
}

#[test]
fn no_heap_allows_scalar_programs_and_rejects_heap_allocations_on_asm_and_wasm() {
    let scalar_src = r#"
enum Mode {
  Off
  On
}

fn step(m: Mode, x: Int) -> Int {
  m match {
    Off -> x
    On -> x * 3 + 1
  }
}

fn main() {
  r = loop go(i: 0, acc: 0) {
    if i >= 100 {
      acc
    } else {
      m = if i % 2 == 0 { Off } else { On }
      go(i + 1, acc + step(m, i))
    }
  }
  if r != 10000 {
    panic("wrong scalar result")
  }
}
"#;
    let asm_no_heap = RuntimeConfig::for_profile(RuntimeProfile::Embedded, RuntimeTarget::Asm)
        .with_overrides(RuntimeOverrides {
            allocator: Some(AllocatorPolicy::NoHeap),
            scheduler: None,
        });
    let asm_std = RuntimeConfig::for_profile(RuntimeProfile::Standard, RuntimeTarget::Asm);
    let (code, _, stderr, no_heap_bin) =
        build_and_run_asm_opt("scalar_no_heap", scalar_src, asm_no_heap, true)
            .expect("asm no_heap scalar");
    assert_eq!(code, 0, "stderr={stderr}");
    let (code_noopt, _, stderr_noopt, _) =
        build_and_run_asm_opt("scalar_no_heap_noopt", scalar_src, asm_no_heap, false)
            .expect("asm no_heap scalar no-opt");
    assert_eq!(code_noopt, 0, "no-opt stderr={stderr_noopt}");
    let (_, _, _, std_bin) =
        build_and_run_asm("scalar_std", scalar_src, asm_std).expect("asm std scalar");
    assert!(
        no_heap_bin.len() <= std_bin.len(),
        "expected no_heap binary ({}) <= standard binary ({})",
        no_heap_bin.len(),
        std_bin.len()
    );

    // Windows PE32+ static check: ZERO VirtualAlloc / VirtualFree IAT calls under NoHeap!
    let fs = MemoryFiles::new([("/win_scalar.emel", scalar_src)]);
    let input = Input::resolve(&fs, Path::new("/win_scalar.emel")).unwrap();
    let mut frontend = Lower::default()
        .with_target(Target::Asm)
        .with_optimize(true);
    let (analysis, core_mod) = check(&fs, &input, &mut frontend);
    assert!(!analysis.has_errors(), "{:?}", analysis.diagnostics);
    let win_out = compile_for_platform_with_runtime(
        &core_mod.unwrap(),
        &emela_codegen_asm::Entry::Main,
        Platform::WindowsX86_64,
        true,
        emela_lir::opt::Options::default(),
        false,
        asm_no_heap,
    )
    .expect("compile windows no_heap");
    let (called_iat, no_heap_text) = check_windows_iat_slots(&win_out.executable);
    assert!(
        !called_iat
            .iter()
            .any(|n| n == "VirtualAlloc" || n == "VirtualFree"),
        "NoHeap Windows PE32+ must not call VirtualAlloc/VirtualFree, got {called_iat:?}"
    );
    assert!(no_heap_text > 0);

    let wasm_no_heap = RuntimeConfig::for_profile(RuntimeProfile::Embedded, RuntimeTarget::Wasm)
        .with_overrides(RuntimeOverrides {
            allocator: Some(AllocatorPolicy::NoHeap),
            scheduler: None,
        });
    let (wcode, _, wstderr, _) =
        build_and_run_wasm_opt("scalar_no_heap", scalar_src, wasm_no_heap, true)
            .expect("wasm no_heap scalar");
    assert_eq!(wcode, 0, "wasm stderr={wstderr}");
    let (wcode_noopt, _, wstderr_noopt, _) =
        build_and_run_wasm_opt("scalar_no_heap_noopt", scalar_src, wasm_no_heap, false)
            .expect("wasm no_heap scalar no-opt");
    assert_eq!(wcode_noopt, 0, "wasm no-opt stderr={wstderr_noopt}");

    // Allocating programs MUST fail at compile time under NoHeap on BOTH asm and wasm.
    for (label, bad_src, expected) in [
        (
            "list_alloc",
            "fn main() {\n  _ = [1, 2, 3]\n  ()\n}\n",
            "list",
        ),
        (
            "str_append",
            "fn id(s: String) -> String { s }\nfn main() {\n  _ = String.append(id(\"a\"), id(\"b\"))\n  ()\n}\n",
            "StringAppend",
        ),
        (
            "closure_capture",
            "fn make_adder(k: Int) -> fn(Int) -> Int {\n  |x: Int| x + k\n}\nfn main() {\n  f = make_adder(7)\n  _ = f(1)\n  ()\n}\n",
            "capturing closure",
        ),
    ] {
        let aerr = build_and_run_asm_opt(label, bad_src, asm_no_heap, false)
            .expect_err(&format!("asm NoHeap must reject {label}"));
        assert!(
            aerr.contains("allocator `none`") && aerr.contains(expected),
            "asm {label}: {aerr}"
        );

        let werr = build_and_run_wasm_opt(label, bad_src, wasm_no_heap, false)
            .expect_err(&format!("wasm NoHeap must reject {label}"));
        assert!(
            werr.contains("allocator `none`") && werr.contains(expected),
            "wasm {label}: {werr}"
        );
    }
}

#[test]
fn fixed_pool_rc_recycles_within_64k_and_fails_deterministically_on_oom() {
    let recycle_src = r#"
fn runtime_iters() -> Int {
  _ = dbg("recycle")
  2000
}

fn make_list(n: Int) -> List[Int] {
  loop go(i: 0, acc: []) {
    if i >= n { acc } else { go(i + 1, [i, ..acc]) }
  }
}

fn sum_list(xs: List[Int], acc: Int) -> Int {
  xs match {
    [] -> acc
    [h, ..t] -> sum_list(t, acc + h)
  }
}

fn main() {
  # Allocates and immediately drops 2,000 lists (64 cons cells each, ~4 MiB churn)
  # inside a 64 KiB fixed pool: succeeds ONLY because Perceus RC recycles freed blocks.
  iters = runtime_iters()
  total = loop iter(k: 0, acc: 0) {
    if k >= iters {
      acc
    } else {
      xs = make_list(64)
      iter(k + 1, acc + sum_list(xs, 0))
    }
  }
  if total != 2000 * 2016 {
    panic("bad recycle sum")
  }
}
"#;
    let pool_64k = RuntimeOverrides {
        allocator: Some(AllocatorPolicy::FixedPoolRc {
            max_bytes: 64 * 1024,
        }),
        scheduler: None,
    };
    let asm_cfg = RuntimeConfig::for_profile(RuntimeProfile::Embedded, RuntimeTarget::Asm)
        .with_overrides(pool_64k);
    let (acode, _, astderr, _) = build_and_run_asm("fixed_pool_recycle", recycle_src, asm_cfg)
        .expect("asm fixed pool recycle");
    assert_eq!(acode, 0, "asm stderr={astderr}");
    assert!(
        astderr.contains("\"recycle\""),
        "expected runtime recycle marker, got: {astderr}"
    );

    let wasm_cfg = RuntimeConfig::for_profile(RuntimeProfile::Embedded, RuntimeTarget::Wasm)
        .with_overrides(pool_64k);
    let (wcode, _, wstderr, _) = build_and_run_wasm("fixed_pool_recycle", recycle_src, wasm_cfg)
        .expect("wasm fixed pool recycle");
    assert_eq!(wcode, 0, "wasm stderr={wstderr}");
    assert!(
        wstderr.contains("\"recycle\""),
        "expected runtime recycle marker, got: {wstderr}"
    );

    // Retaining 12,000 live list nodes in a 64 KiB fixed pool MUST deterministically OOM even with --opt.
    let oom_src = r#"
fn runtime_n() -> Int {
  _ = dbg("oom")
  12000
}

fn make_live(n: Int) -> List[Int] {
  loop go(i: 0, acc: []) {
    if i >= n { acc } else { go(i + 1, [i, ..acc]) }
  }
}

fn sum_list(xs: List[Int], acc: Int) -> Int {
  xs match {
    [] -> acc
    [h, ..t] -> sum_list(t, acc + h)
  }
}

fn main() {
  xs = make_live(runtime_n())
  if sum_list(xs, 0) < 0 {
    panic("unreachable")
  }
}
"#;
    let (acode, _, astderr, _) =
        build_and_run_asm("fixed_pool_oom", oom_src, asm_cfg).expect("asm fixed pool oom run");
    assert_eq!(acode, 101, "expected defect exit 101, stderr={astderr}");
    assert!(
        astderr.contains("\"oom\""),
        "expected runtime oom marker, got: {astderr}"
    );
    assert!(
        astderr.contains("fixed pool limit exceeded"),
        "expected fixed pool OOM message, got: {astderr}"
    );

    let (wcode, _, wstderr, _) =
        build_and_run_wasm("fixed_pool_oom", oom_src, wasm_cfg).expect("wasm fixed pool oom run");
    assert_ne!(wcode, 0, "expected wasm OOM failure");
    assert!(
        wstderr.contains("\"oom\""),
        "expected runtime oom marker, got: {wstderr}"
    );
    assert!(
        wstderr.contains("out of memory") || wstderr.contains("trap"),
        "expected wasm OOM diagnostics, got: {wstderr}"
    );
}

#[test]
fn scheduler_and_capability_layers_enforce_boundaries_on_asm_and_wasm() {
    let suspend_src = r#"
effect Ask {
  suspend fn next() -> Int
}

handler Fixed: Ask {
  fn next() { 42 }
}

fn main() {
  v = with Fixed {
    a <- Ask
    a.next()
  }
  if v != 42 {
    panic("bad suspend result")
  }
}
"#;
    let fiber_src = r#"
import Std.Task.{Tasks}

fn main() -> () uses { Async } {
  total = with s = Tasks() {
    a = s.start(|| 1)
    b = s.start(|| 2)
    a.join() + b.join()
  }
  if total != 3 {
    panic("bad fiber total")
  }
}
"#;
    let console_src = r#"
import Std.Console.{Console, SystemConsole}

fn main() {
  with SystemConsole {
    c <- Console
    c.print_line("hi")
  }
}
"#;
    let args_src = r#"
import Std.Process.{Args, SystemArgs}

fn main() {
  with SystemArgs {
    a <- Args
    _ = a.list()
    ()
  }
}
"#;

    let asm_emb = RuntimeConfig::for_profile(RuntimeProfile::Embedded, RuntimeTarget::Asm);
    let wasm_emb = RuntimeConfig::for_profile(RuntimeProfile::Embedded, RuntimeTarget::Wasm);
    let asm_std = RuntimeConfig::for_profile(RuntimeProfile::Standard, RuntimeTarget::Asm);
    let wasm_std = RuntimeConfig::for_profile(RuntimeProfile::Standard, RuntimeTarget::Wasm);
    let asm_direct = asm_std.with_overrides(RuntimeOverrides {
        allocator: None,
        scheduler: Some(SchedulerPolicy::DirectSuspend),
    });
    let wasm_direct = wasm_std.with_overrides(RuntimeOverrides {
        allocator: None,
        scheduler: Some(SchedulerPolicy::DirectSuspend),
    });

    // SchedulerPolicy::None rejects suspending code.
    assert!(
        build_and_run_asm("emb_suspend", suspend_src, asm_emb)
            .unwrap_err()
            .contains("scheduler `none`")
    );
    assert!(
        build_and_run_wasm("emb_suspend", suspend_src, wasm_emb)
            .unwrap_err()
            .contains("scheduler `none`")
    );

    // SchedulerPolicy::DirectSuspend runs single-strand suspend code and rejects Std.Task fibers.
    let (ac, _, ae, _) =
        build_and_run_asm("dir_suspend", suspend_src, asm_direct).expect("asm direct_suspend");
    assert_eq!(ac, 0, "asm stderr={ae}");
    let (wc, _, we, _) =
        build_and_run_wasm("dir_suspend", suspend_src, wasm_direct).expect("wasm direct_suspend");
    assert_eq!(wc, 0, "wasm stderr={we}");

    assert!(
        build_and_run_asm("dir_fiber", fiber_src, asm_direct)
            .unwrap_err()
            .contains("direct_suspend")
    );
    assert!(
        build_and_run_wasm("dir_fiber", fiber_src, wasm_direct)
            .unwrap_err()
            .contains("direct_suspend")
    );

    let attempt = r#"
import Std.Exit.{Exit}
fn main() { _ = Exit.attempt(|| panic("caught")) }
"#;
    for err in [
        build_and_run_asm("dir_attempt", attempt, asm_direct).unwrap_err(),
        build_and_run_wasm("dir_attempt", attempt, wasm_direct).unwrap_err(),
    ] {
        assert!(err.contains("direct_suspend"), "{err}");
    }

    // SchedulerPolicy::AsyncReactor accepts and runs Std.Task fibers on BOTH Asm and Wasm.
    let (afc, _, afe, _) =
        build_and_run_asm("std_fiber", fiber_src, asm_std).expect("asm async_reactor fiber");
    assert_eq!(afc, 0, "asm stderr={afe}");
    let (fc, _, fe, _) =
        build_and_run_wasm("std_fiber", fiber_src, wasm_std).expect("wasm async_reactor fiber");
    assert_eq!(fc, 0, "wasm stderr={fe}");

    // Layer 3 CapabilityLayer: Embedded forbids Std.Console / Std.Process.Args on both targets.
    assert!(!asm_emb.capabilities.allows(HostCapability::ProcessStdio));
    for (name, src, cap_name) in [
        ("emb_console", console_src, "process_stdio"),
        ("emb_args", args_src, "process_args"),
    ] {
        let ae = build_and_run_asm(name, src, asm_emb).expect_err("asm embedded must forbid cap");
        assert!(ae.contains(cap_name), "asm {name}: {ae}");
        let we =
            build_and_run_wasm(name, src, wasm_emb).expect_err("wasm embedded must forbid cap");
        assert!(we.contains(cap_name), "wasm {name}: {we}");
    }
}

#[test]
fn pome_toml_parses_runtime_profile_and_options() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::write(
        dir.path().join("Pome.toml"),
        "[pome]\nname = \"rt_cfg\"\nversion = \"0.1.0\"\nemela = \"0.29.2\"\n\n[build]\ntarget = \"asm\"\nruntime = \"embedded\"\n\n[build.runtime_options]\nallocator = \"fixed_pool_rc\"\npool_bytes = 131072\nscheduler = \"none\"\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("src/main.emel"), "fn main() {}\n").unwrap();

    let input = Input::resolve(&OsFs, dir.path()).expect("resolve project");
    let pr = project_runtime(&OsFs, &input).expect("parse project_runtime");
    assert_eq!(pr.profile, Some(RuntimeProfile::Embedded));
    assert_eq!(
        pr.overrides.allocator,
        Some(AllocatorPolicy::FixedPoolRc { max_bytes: 131072 })
    );
    assert_eq!(pr.overrides.scheduler, Some(SchedulerPolicy::None));
}

#[test]
fn cli_runtime_flag_and_pome_toml_validation() {
    let bin = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("target/debug/emela");
    if !bin.is_file() {
        eprintln!("skipping CLI runtime test: {} not built yet", bin.display());
        return;
    }

    // 1. Valid embedded build & run via CLI flag on both asm and wasm.
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::write(
        dir.path().join("Pome.toml"),
        "[pome]\nname = \"cli_rt\"\nversion = \"0.1.0\"\nemela = \"0.29.2\"\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("src/main.emel"), "fn main() {}\n").unwrap();

    for target in ["asm", "wasm"] {
        for rt in ["embedded", "standard", "server"] {
            let out = Command::new(&bin)
                .args(["run", "--target", target, "--runtime", rt])
                .current_dir(dir.path())
                .output()
                .expect("run emela cli");
            assert!(
                out.status.success(),
                "target={target} runtime={rt} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    // 2. Non-standard runtime on js is rejected cleanly with E2309.
    let out = Command::new(&bin)
        .args(["build", "--target", "js", "--runtime", "embedded"])
        .current_dir(dir.path())
        .output()
        .expect("run emela cli js");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("E2309"), "expected E2309, got: {stderr}");

    // 3. Invalid [build].runtime in Pome.toml is rejected by `emela check` with E2309.
    std::fs::write(
        dir.path().join("Pome.toml"),
        "[pome]\nname = \"cli_rt\"\nversion = \"0.1.0\"\nemela = \"0.29.2\"\n\n[build]\nruntime = \"bogus\"\n",
    )
    .unwrap();
    let out = Command::new(&bin)
        .args(["check"])
        .current_dir(dir.path())
        .output()
        .expect("run emela check");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("E2309"), "expected E2309, got: {stderr}");
}
