//! End-to-end verification of the Thumb-2 backend (STM32G473RC and the Cortex-M4 QEMU board):
//! static zero-cost effects, the demand-driven runtime, and the 4-layer embedded runtime
//! (`NoHeap` and `FixedPoolRc`).
//!
//! Programs run on `qemu-system-arm`; images are inspected with the GNU Arm binutils.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use emela_codegen_asm::container::elf32_arm;
use emela_codegen_asm::platform::Platform;
use emela_codegen_asm::{AsmOutput, Entry, compile_for_platform_with_runtime};
use emela_driver::{
    AllocatorPolicy, Analysis, Backend, BuildOutput, CoreJs, Input, Lower, OsFs, Output,
    OutputFile, RunOptions, RunOutput, Runner, RuntimeConfig, RuntimeOverrides, RuntimeProfile,
    RuntimeTarget, Target, build, run,
};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("emela-thumb2-{}-{n}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn find_tool(name: &str, fallbacks: &[&str]) -> Option<PathBuf> {
    if let Ok(out) = Command::new("which").arg(name).output()
        && out.status.success()
    {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    for fb in fallbacks {
        let p = PathBuf::from(fb);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn qemu_arm() -> Option<PathBuf> {
    find_tool("qemu-system-arm", &["/opt/homebrew/bin/qemu-system-arm"])
}

fn arm_tool(name: &str) -> Option<PathBuf> {
    let st = format!("/opt/ST/STM32CubeCLT_1.19.0/GNU-tools-for-STM32/bin/{name}");
    find_tool(name, &[&st])
}

fn js_host_available() -> bool {
    let host = emela_driver::js_host_program();
    Command::new(&host)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

struct CaptureThumb2 {
    platform: Platform,
    optimize: bool,
    runtime: RuntimeConfig,
    output: Option<AsmOutput>,
}

impl Backend<emela_core::Module> for CaptureThumb2 {
    fn emit(
        &mut self,
        module: &emela_core::Module,
        _: &Analysis,
    ) -> Result<BuildOutput, Vec<emela_driver::Diagnostic>> {
        let out = compile_for_platform_with_runtime(
            module,
            &Entry::Main,
            self.platform,
            self.optimize,
            emela_lir::opt::Options::default(),
            false,
            self.runtime,
        )
        .map_err(|errs| {
            errs.into_iter()
                .map(|e| emela_driver::Diagnostic::error(e.message))
                .collect::<Vec<_>>()
        })?;
        let name = out.executable_name;
        let bytes = out.executable.clone();
        self.output = Some(out);
        Ok(BuildOutput {
            files: vec![OutputFile::new(name, bytes)],
            entry: PathBuf::from(name),
        })
    }

    fn finish(
        &mut self,
        _out_dir: &Path,
        entry: PathBuf,
    ) -> Result<PathBuf, Vec<emela_driver::Diagnostic>> {
        Ok(entry)
    }

    fn runner(&self) -> Runner {
        Runner::Native
    }
}

fn standard() -> RuntimeConfig {
    RuntimeConfig::for_profile(RuntimeProfile::Standard, RuntimeTarget::Asm)
}

fn embedded(allocator: AllocatorPolicy) -> RuntimeConfig {
    RuntimeConfig::for_profile(RuntimeProfile::Embedded, RuntimeTarget::Asm).with_overrides(
        RuntimeOverrides {
            allocator: Some(allocator),
            scheduler: None,
        },
    )
}

/// Compiles `src`, or returns the diagnostic messages joined by newlines.
fn try_compile_thumb2(
    tag: &str,
    src: &str,
    experimental: &[&str],
    platform: Platform,
    optimize: bool,
    runtime: RuntimeConfig,
) -> Result<(AsmOutput, PathBuf, PathBuf), String> {
    let work = unique_dir(&format!("{tag}-{}", platform.name()));
    let src_path = work.join("main.emel");
    std::fs::write(&src_path, src).expect("write source");
    let mut input = Input::resolve(&OsFs, &src_path).expect("resolve input");
    input.experimental = experimental.iter().map(|s| (*s).to_owned()).collect();
    let out_dir = work.join("out");

    let mut frontend = Lower::default()
        .with_target(Target::Asm)
        .with_optimize(optimize);
    let mut backend = CaptureThumb2 {
        platform,
        optimize,
        runtime,
        output: None,
    };
    let (analysis, entry) = build(&OsFs, &input, &mut frontend, &mut backend, &out_dir);
    if analysis.has_errors() {
        let _ = std::fs::remove_dir_all(&work);
        return Err(analysis
            .diagnostics
            .iter()
            .map(|d| d.message.clone())
            .collect::<Vec<_>>()
            .join("\n"));
    }
    let out = backend.output.expect("AsmOutput captured");
    let path = entry.expect("output path");
    Ok((out, path, work))
}

fn compile_thumb2(
    tag: &str,
    src: &str,
    experimental: &[&str],
    platform: Platform,
    optimize: bool,
) -> (AsmOutput, PathBuf, PathBuf) {
    try_compile_thumb2(tag, src, experimental, platform, optimize, standard())
        .unwrap_or_else(|e| panic!("compile errors for {tag} ({}): {e}", platform.name()))
}

/// Compiles `src` for the Cortex-M4 QEMU board and runs it.
fn run_with_runtime(
    tag: &str,
    src: &str,
    optimize: bool,
    runtime: RuntimeConfig,
) -> (AsmOutput, i32, String) {
    let (out, elf, work) =
        try_compile_thumb2(tag, src, &[], Platform::CortexM4Qemu, optimize, runtime)
            .unwrap_or_else(|e| panic!("compile errors for {tag}: {e}"));
    let (code, log) = run_qemu_cortex_m4(&elf);
    let _ = std::fs::remove_dir_all(&work);
    println!(
        "[METRICS] {tag}: optimize={optimize} allocator={:?} code_bytes={} runtime_bytes={}",
        runtime.core.allocator, out.footprint.code_bytes, out.footprint.runtime_bytes
    );
    (out, code, log)
}

/// Disassembles the code of a flash image and asserts that every instruction decodes.
fn assert_disassembles(out: &AsmOutput, work: &Path) {
    let objdump = arm_tool("arm-none-eabi-objdump").expect("arm-none-eabi-objdump");
    let raw_bin = elf32_arm::extract_raw_flash_bin(&out.executable).expect("extract raw bin");
    // The code follows the 64-byte vector table.
    let code_bin = work.join("code.bin");
    std::fs::write(&code_bin, &raw_bin[64..out.footprint.code_bytes]).unwrap();
    let od = Command::new(&objdump)
        .args(["-D", "-b", "binary", "-m", "arm", "-M", "force-thumb"])
        .arg("--adjust-vma=0x08000040")
        .arg(&code_bin)
        .output()
        .expect("run objdump");
    assert!(od.status.success());
    let disasm = String::from_utf8_lossy(&od.stdout);
    assert!(
        !disasm.contains("UNDEFINED") && !disasm.contains("<undefined>"),
        "unexpected undefined Thumb-2 instruction:\n{disasm}"
    );
}

fn run_js_oracle(tag: &str, src: &str, experimental: &[&str]) -> i32 {
    let work = unique_dir(&format!("{tag}-js"));
    let src_path = work.join("main.emel");
    std::fs::write(&src_path, src).expect("write source");
    let mut input = Input::resolve(&OsFs, &src_path).expect("resolve input");
    input.experimental = experimental.iter().map(|s| (*s).to_owned()).collect();
    let out_dir = work.join("out");
    let opts = RunOptions {
        out_dir,
        js_host: emela_driver::js_host_program(),
        args: Vec::new(),
        output: Output::Capture,
    };
    let mut frontend = Lower::default().with_target(Target::Js).with_optimize(true);
    let (analysis, output) = run(&OsFs, &input, &mut frontend, &mut CoreJs, &opts, |_, _| {});
    let _ = std::fs::remove_dir_all(&work);
    assert!(
        !analysis.has_errors(),
        "JS oracle errors for {tag}: {:?}",
        analysis.diagnostics
    );
    match output {
        Some(RunOutput { code, .. }) => code,
        None => panic!("JS oracle did not run for {tag}"),
    }
}

fn run_qemu_cortex_m4(elf_path: &Path) -> (i32, String) {
    let qemu = qemu_arm().expect("qemu-system-arm required");
    let mut child = Command::new(&qemu)
        .args([
            "-M",
            "mps2-an386",
            "-nographic",
            "-monitor",
            "none",
            "-semihosting-config",
            "enable=on,target=native",
            "-kernel",
        ])
        .arg(elf_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn qemu-system-arm");

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait().expect("try_wait qemu") {
            Some(status) => {
                let out = child.wait_with_output().expect("wait_with_output qemu");
                let text = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                let code = status.code().unwrap_or(-1);
                return (code, text);
            }
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!(
                        "qemu-system-arm timed out after 5s on {}",
                        elf_path.display()
                    );
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

const STATIC_EFFECT_INT_SRC: &str = r#"
effect Sensor {
  fn read(i: Int) -> Int
}

handler Calibrated(gain: Int, bias: Int): Sensor {
  init(gain: Int, bias: Int) { Self(gain:, bias:) }
  fn read(i) { self.gain * i + self.bias }
}

handler Double: Sensor {
  fn read(i) {
    s <- Sensor
    s.read(i) * 2
  }
}

fn sum_sensor(n: Int, acc: Int) -> Int uses { Sensor } {
  if n == 0 {
    acc
  } else {
    s <- Sensor
    sum_sensor(n - 1, acc + s.read(n))
  }
}

fn main() -> Int {
  with Calibrated(3, 1) {
    with Double {
      sum_sensor(5, 0)
    }
  }
}
"#;

const STATIC_EFFECT_EXIT_SRC: &str = r#"
import Std.Process.{ExitCode, exit_code}

effect Sensor {
  fn read(i: Int) -> Int
}

handler Calibrated(gain: Int, bias: Int): Sensor {
  init(gain: Int, bias: Int) { Self(gain:, bias:) }
  fn read(i) { self.gain * i + self.bias }
}

handler Double: Sensor {
  fn read(i) {
    s <- Sensor
    s.read(i) * 2
  }
}

fn sum_sensor(n: Int, acc: Int) -> Int uses { Sensor } {
  if n == 0 {
    acc
  } else {
    s <- Sensor
    sum_sensor(n - 1, acc + s.read(n))
  }
}

fn main() -> ExitCode {
  total = with Calibrated(3, 1) {
    with Double {
      sum_sensor(5, 0)
    }
  }
  exit_code(total)
}
"#;

#[test]
fn thumb2_pure_arithmetic_tailcall_and_unsigned_match_js_oracle() {
    if qemu_arm().is_none() || !js_host_available() {
        eprintln!("skipping: qemu-system-arm or JS oracle missing");
        return;
    }
    let src = r#"
import Std.Process.{ExitCode, exit_code}

fn fib(n: Int) -> Int {
  if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}

fn sum_to(n: Int) -> Int {
  loop go(i: 1, acc: 0) {
    if i > n { acc } else { go(i + 1, acc + i) }
  }
}

fn main() -> ExitCode {
  int_min = -2147483647 - 1
  ok1 = if (int_min / -1) == int_min { 1 } else { 0 }
  ok2 = if (int_min % -1) == 0 { 1 } else { 0 }
  ok3 = if Int.shift_left(1, 32) == 0 { 1 } else { 0 }
  ok4 = if Int.shift_right(-1, 32) == -1 { 1 } else { 0 }
  ok5 = if Int.shift_right_unsigned(-1, 31) == 1 { 1 } else { 0 }
  a: UInt8 = 250
  b: UInt8 = 10
  ok6 = if UInt8.to_int(a + b) == 4 { 1 } else { 0 }
  u: UInt = 4000000000
  ok7 = if (u / 2) == 2000000000 { 1 } else { 0 }
  res = fib(10) + sum_to(10) + ok1 + ok2 + ok3 + ok4 + ok5 + ok6 + ok7
  exit_code(res)
}
"#;
    let js_code = run_js_oracle("arith", src, &["unsigned-int"]);
    let (out, elf_path, work) = compile_thumb2(
        "arith",
        src,
        &["unsigned-int"],
        Platform::CortexM4Qemu,
        true,
    );
    let (qemu_code, qemu_log) = run_qemu_cortex_m4(&elf_path);
    let _ = std::fs::remove_dir_all(&work);

    println!(
        "[METRICS] arith: code_bytes={} runtime_bytes={} elf_bytes={} footprint={:?}",
        out.footprint.code_bytes,
        out.footprint.runtime_bytes,
        out.executable.len(),
        out.footprint
    );
    assert!(!out.footprint.uses_dynamic_effects);
    assert!(!out.footprint.uses_suspension);
    assert_eq!(qemu_code, js_code, "QEMU log: {qemu_log}");
}

#[test]
fn thumb2_static_zero_cost_effects_have_zero_runtime_bytes() {
    if qemu_arm().is_none() {
        eprintln!("skipping: qemu-system-arm missing");
        return;
    }

    // 2a: Pure bare-metal entry returning Int (`sum_{i=1..5} 2*(3*i + 1) = 100`).
    let (out_qemu, elf_qemu, work_qemu) = compile_thumb2(
        "static-effect-int",
        STATIC_EFFECT_INT_SRC,
        &[],
        Platform::CortexM4Qemu,
        true,
    );
    let (code, log) = run_qemu_cortex_m4(&elf_qemu);
    let _ = std::fs::remove_dir_all(&work_qemu);

    println!(
        "[METRICS] static-effect-int (cortex-m4-qemu): code_bytes={} runtime_bytes={} elf_bytes={} footprint={:?}",
        out_qemu.footprint.code_bytes,
        out_qemu.footprint.runtime_bytes,
        out_qemu.executable.len(),
        out_qemu.footprint
    );
    assert_eq!(code, 100, "QEMU log: {log}");
    assert!(!out_qemu.footprint.needs_heap);
    assert!(!out_qemu.footprint.needs_defects);
    assert!(!out_qemu.footprint.needs_strings);
    assert!(!out_qemu.footprint.needs_arrays);
    assert!(!out_qemu.footprint.uses_dynamic_effects);
    assert!(!out_qemu.footprint.uses_suspension);
    assert_eq!(out_qemu.footprint.runtime_bytes, 0);

    // 2b: Same static-effect program returning ExitCode, checked against JS oracle.
    if js_host_available() {
        let js_code = run_js_oracle("static-effect-exit", STATIC_EFFECT_EXIT_SRC, &[]);
        let (out_exit, elf_exit, work_exit) = compile_thumb2(
            "static-effect-exit",
            STATIC_EFFECT_EXIT_SRC,
            &[],
            Platform::CortexM4Qemu,
            true,
        );
        let (qemu_code, qemu_log) = run_qemu_cortex_m4(&elf_exit);
        let _ = std::fs::remove_dir_all(&work_exit);

        println!(
            "[METRICS] static-effect-exit (cortex-m4-qemu): code_bytes={} runtime_bytes={} elf_bytes={} footprint={:?}",
            out_exit.footprint.code_bytes,
            out_exit.footprint.runtime_bytes,
            out_exit.executable.len(),
            out_exit.footprint
        );
        assert!(!out_exit.footprint.uses_dynamic_effects);
        assert!(!out_exit.footprint.uses_suspension);
        assert_eq!(js_code, 100);
        assert_eq!(qemu_code, js_code, "QEMU log: {qemu_log}");
    }
}

#[test]
fn thumb2_baremetal_defects_exit_101() {
    if qemu_arm().is_none() {
        eprintln!("skipping: qemu-system-arm missing");
        return;
    }
    let cases = [
        (
            "div-zero",
            r#"
import Std.Process.{ExitCode, exit_code}
fn boom(x: Int) -> Int { 10 / x }
fn main() -> ExitCode { exit_code(boom(0)) }
"#,
        ),
        (
            "neg-shift",
            r#"
import Std.Process.{ExitCode, exit_code}
fn boom(s: Int) -> Int { Int.shift_left(1, s) }
fn main() -> ExitCode { exit_code(boom(-1)) }
"#,
        ),
    ];
    for (tag, src) in cases {
        let (out, elf_path, work) = compile_thumb2(tag, src, &[], Platform::CortexM4Qemu, true);
        let (code, log) = run_qemu_cortex_m4(&elf_path);
        let _ = std::fs::remove_dir_all(&work);
        assert!(
            out.footprint.needs_defects,
            "{tag} should mark needs_defects"
        );
        assert_eq!(code, 101, "{tag} QEMU log: {log}");
    }
}

#[test]
fn thumb2_fused_byte_reads_match_js_oracle() {
    if qemu_arm().is_none() || !js_host_available() {
        eprintln!("skipping: qemu-system-arm or JS oracle missing");
        return;
    }
    let src = r#"
import Std.Bytes.{Bytes}
fn read(s: String) -> Int {
  bytes = Bytes.encode_utf8(s)
  loop go(i: -1, sum: 0) {
    if i > Bytes.size(bytes) { sum } else {
      go(i + 1, (sum * 7 + Bytes.get(bytes, i).or(17)) % 97)
    }
  }
}
fn main() {
  if read("aあ") != 94 || read("") != 39 { panic("bad byte or default") }
}
"#;
    let expected = run_js_oracle("fused-bytes", src, &[]);
    let (out, code, log) = run_with_runtime("fused-bytes", src, true, standard());
    assert_not_folded("fused-bytes", &out);
    assert!(!out.footprint.needs_heap);
    assert_eq!(code, expected, "{log}");
}

#[test]
fn thumb2_heap_adts_lists_arrays_closures_match_js_oracle() {
    if qemu_arm().is_none() || !js_host_available() {
        eprintln!("skipping: qemu-system-arm or JS oracle missing");
        return;
    }
    let src = r#"
import Std.Array
import Std.Process.{ExitCode, exit_code}

enum Boxed {
  Empty
  Pair(Int, Int)
}

fn apply_fn(f: fn(Int) -> Int, x: Int) -> Int { f(x) }

fn mk_list(n: Int) -> List[Int] {
  if n == 0 { [] } else { [n * 10, ..mk_list(n - 1)] }
}

fn main() -> ExitCode {
  p = Pair(4, 7)
  pv = p match {
    Empty -> 0
    Pair(x, y) -> x + y
  }
  k = 10
  ls = List.fold(List.map([1, 2, 3], |x| apply_fn(|y| y + k, x)), 0, |a, b| a + b)
  arr = Array.set(Array.from_list(mk_list(3)), 1, 50)
  sliced = Array.slice(arr, 0, 2)
  asum = Array.fold(sliced, 0, |a, b| a + b)
  # mk_list(3) = [30, 20, 10] -> set(1, 50) = [30, 50, 10] -> slice(0,2) = [30, 50] -> asum = 80
  refs = Array.repeat(mk_list(2), 3)
  sizes = Array.fold(refs, 0, |n, xs| n + List.length(xs))
  copied = Array.set(refs, 1, [])
  original = List.length(Array.get(refs, 1).or([]))
  empty = Array.size(Array.repeat(17, -3))
  units = Array.size(Array.set(Array.repeat((), 2), 0, ()))
  squares = Array.from_list(List.range(2, 6).map(|i| i * i))
  exit_code(pv + ls + asum + sizes + original + empty + units +
    List.length(Array.get(copied, 1).or([])) + Array.get(squares, 2).or(0))
}
"#;
    let js_code = run_js_oracle("heap", src, &[]);

    // Compile unoptimized so Array.from_list / set / slice / fold run on the SRAM pool.
    let (out_unopt, elf_unopt, work_unopt) =
        compile_thumb2("heap-unopt", src, &[], Platform::CortexM4Qemu, false);
    let (qemu_unopt_code, qemu_unopt_log) = run_qemu_cortex_m4(&elf_unopt);
    let _ = std::fs::remove_dir_all(&work_unopt);
    println!(
        "[METRICS] heap-unopt (cortex-m4-qemu): code_bytes={} runtime_bytes={} elf_bytes={} footprint={:?}",
        out_unopt.footprint.code_bytes,
        out_unopt.footprint.runtime_bytes,
        out_unopt.executable.len(),
        out_unopt.footprint
    );
    assert!(out_unopt.footprint.needs_heap);
    assert!(out_unopt.footprint.needs_arrays);
    assert!(!out_unopt.footprint.uses_dynamic_effects);
    assert!(!out_unopt.footprint.uses_suspension);
    assert_eq!(qemu_unopt_code, js_code, "QEMU unopt log: {qemu_unopt_log}");

    // Also verify optimized build matches JS oracle and tree-shakes unused array helpers.
    let (out_opt, elf_opt, work_opt) =
        compile_thumb2("heap-opt", src, &[], Platform::CortexM4Qemu, true);
    let (qemu_opt_code, qemu_opt_log) = run_qemu_cortex_m4(&elf_opt);
    let _ = std::fs::remove_dir_all(&work_opt);
    println!(
        "[METRICS] heap-opt (cortex-m4-qemu): code_bytes={} runtime_bytes={} elf_bytes={} footprint={:?}",
        out_opt.footprint.code_bytes,
        out_opt.footprint.runtime_bytes,
        out_opt.executable.len(),
        out_opt.footprint
    );
    assert!(!out_opt.footprint.uses_dynamic_effects);
    assert!(!out_opt.footprint.uses_suspension);
    assert_eq!(qemu_opt_code, js_code, "QEMU opt log: {qemu_opt_log}");
}

#[test]
fn stm32g473rc_standalone_elf32_and_disassembly() {
    let Some(readelf) = arm_tool("arm-none-eabi-readelf") else {
        eprintln!("skipping: arm-none-eabi-readelf missing");
        return;
    };

    let (out, elf_path, work) = compile_thumb2(
        "stm32-standalone",
        STATIC_EFFECT_INT_SRC,
        &[],
        Platform::Stm32G473Rc,
        true,
    );
    assert_eq!(out.footprint.runtime_bytes, 0);
    assert!(!out.footprint.needs_heap);
    assert!(!out.footprint.needs_defects);

    let re = Command::new(&readelf)
        .args(["-h", "-l"])
        .arg(&elf_path)
        .output()
        .expect("run readelf");
    assert!(re.status.success());
    let re_text = String::from_utf8_lossy(&re.stdout);
    assert!(re_text.contains("ELF32"), "{re_text}");
    assert!(re_text.contains("ARM"), "{re_text}");
    assert!(re_text.contains("Version5 EABI"), "{re_text}");
    assert!(re_text.contains("0x08000000"), "{re_text}");

    let raw_bin = elf32_arm::extract_raw_flash_bin(&out.executable).expect("extract raw bin");
    assert!(raw_bin.len() > 64);
    let msp = u32::from_le_bytes(raw_bin[0..4].try_into().unwrap());
    let reset = u32::from_le_bytes(raw_bin[4..8].try_into().unwrap());
    assert_eq!(
        msp, 0x2002_0000,
        "STM32G473RC initial MSP must be end of 128 KiB SRAM"
    );
    assert_eq!(reset & 1, 1, "Reset_Handler vector must have Thumb bit set");
    assert!((0x0800_0040..0x0804_0000).contains(&reset));

    assert_disassembles(&out, &work);
    println!(
        "[METRICS] stm32g473rc-standalone: code_bytes={} runtime_bytes={} flash_bin_bytes={} elf_bytes={}",
        out.footprint.code_bytes,
        out.footprint.runtime_bytes,
        raw_bin.len(),
        out.executable.len()
    );
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn stm32g473rc_obj_links_with_c_firmware_and_runs_on_qemu() {
    let Some(gcc) = arm_tool("arm-none-eabi-gcc") else {
        eprintln!("skipping: arm-none-eabi-gcc missing");
        return;
    };
    let readelf = arm_tool("arm-none-eabi-readelf").expect("readelf");
    let size_tool = arm_tool("arm-none-eabi-size").expect("size");
    let objcopy = arm_tool("arm-none-eabi-objcopy").expect("objcopy");

    let (out, obj_path, work) = compile_thumb2(
        "stm32-obj",
        STATIC_EFFECT_INT_SRC,
        &[],
        Platform::Stm32G473RcObj,
        true,
    );
    assert_eq!(out.executable_name, "main.o");
    assert_eq!(out.footprint.runtime_bytes, 0);
    assert!(!out.footprint.needs_heap);

    let ra = Command::new(&readelf)
        .args(["-A", "-s"])
        .arg(&obj_path)
        .output()
        .expect("readelf -A");
    assert!(ra.status.success());
    let ra_text = String::from_utf8_lossy(&ra.stdout);
    for needle in [
        "v7E-M",
        "Thumb-2",
        "VFPv4-D16",
        "VFP registers",
        "emela_main",
    ] {
        assert!(ra_text.contains(needle), "missing {needle} in:\n{ra_text}");
    }

    // 1. Link with STM32G473RC memory layout.
    let stm32_ld = work.join("stm32g473rc.ld");
    std::fs::write(
        &stm32_ld,
        r#"
ENTRY(Reset_Handler)
_estack = 0x20020000;
MEMORY {
  FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 256K
  RAM   (xrw) : ORIGIN = 0x20000000, LENGTH = 128K
}
SECTIONS {
  .isr_vector : { . = ALIGN(4); KEEP(*(.isr_vector)) . = ALIGN(4); } >FLASH
  .text : { . = ALIGN(4); *(.text*) *(.rodata*) . = ALIGN(4); } >FLASH
  .data : { *(.data*) } >RAM AT> FLASH
  .bss  : { *(.bss*) *(COMMON) } >RAM
}
"#,
    )
    .unwrap();
    let main_stm32_c = work.join("main_stm32.c");
    std::fs::write(
        &main_stm32_c,
        r#"
#include <stdint.h>
extern uint32_t _estack;
extern int32_t emela_main(void);
volatile int32_t g_result = 0;

void Reset_Handler(void) {
  g_result = emela_main();
  for (;;) { __asm__ volatile ("wfi"); }
}
void Default_Handler(void) { for (;;) {} }

__attribute__((section(".isr_vector")))
const uint32_t vector_table[16] = {
  (uint32_t)&_estack,
  (uint32_t)Reset_Handler,
  (uint32_t)Default_Handler, (uint32_t)Default_Handler,
  (uint32_t)Default_Handler, (uint32_t)Default_Handler,
  (uint32_t)Default_Handler, 0, 0, 0, 0,
  (uint32_t)Default_Handler, (uint32_t)Default_Handler,
  0, (uint32_t)Default_Handler, (uint32_t)Default_Handler,
};
"#,
    )
    .unwrap();
    let stm32_elf = work.join("hybrid_stm32.elf");
    let stm32_bin = work.join("hybrid_stm32.bin");
    let link_stm32 = Command::new(&gcc)
        .args([
            "-mcpu=cortex-m4",
            "-mfpu=fpv4-sp-d16",
            "-mfloat-abi=hard",
            "-mthumb",
            "--specs=nano.specs",
            "--specs=nosys.specs",
            "-nostdlib",
            "-O2",
            "-Wl,--gc-sections",
            "-T",
        ])
        .arg(&stm32_ld)
        .arg(&main_stm32_c)
        .arg(&obj_path)
        .args(["-o"])
        .arg(&stm32_elf)
        .output()
        .expect("link stm32 hybrid elf");
    assert!(
        link_stm32.status.success(),
        "STM32 C+Emela link failed:\n{}",
        String::from_utf8_lossy(&link_stm32.stderr)
    );
    let sz = Command::new(&size_tool).arg(&stm32_elf).output().unwrap();
    let sz_text = String::from_utf8_lossy(&sz.stdout);
    println!("[METRICS] stm32g473rc C+Emela size:\n{sz_text}");
    let oc = Command::new(&objcopy)
        .args(["-O", "binary"])
        .arg(&stm32_elf)
        .arg(&stm32_bin)
        .status()
        .unwrap();
    assert!(oc.success());
    assert!(std::fs::metadata(&stm32_bin).unwrap().len() > 64);

    // 2. Link with QEMU mps2-an386 C startup calling emela_main() and exiting via semihosting.
    if qemu_arm().is_some() {
        let qemu_ld = work.join("qemu.ld");
        std::fs::write(
            &qemu_ld,
            r#"
ENTRY(Reset_Handler)
_estack = 0x20020000;
MEMORY {
  FLASH (rx)  : ORIGIN = 0x00000000, LENGTH = 4M
  RAM   (xrw) : ORIGIN = 0x20000000, LENGTH = 128K
}
SECTIONS {
  .isr_vector : { . = ALIGN(4); KEEP(*(.isr_vector)) . = ALIGN(4); } >FLASH
  .text : { . = ALIGN(4); *(.text*) *(.rodata*) . = ALIGN(4); } >FLASH
  .data : { *(.data*) } >RAM AT> FLASH
  .bss  : { *(.bss*) *(COMMON) } >RAM
}
"#,
        )
        .unwrap();
        let main_qemu_c = work.join("main_qemu.c");
        std::fs::write(
            &main_qemu_c,
            r#"
#include <stdint.h>
extern uint32_t _estack;
extern int32_t emela_main(void);

static void semihost_exit(int32_t code) {
  uint32_t params[2] = { 0x20026u, (uint32_t)code };
  __asm__ volatile (
    "mov r0, #0x20\n"
    "mov r1, %0\n"
    "bkpt #0xAB\n"
    :
    : "r"(params)
    : "r0", "r1", "memory"
  );
  for (;;) { __asm__ volatile ("wfi"); }
}

void Reset_Handler(void) {
  int32_t v = emela_main();
  semihost_exit(v);
}
void Default_Handler(void) { semihost_exit(101); }

__attribute__((section(".isr_vector")))
const uint32_t vector_table[16] = {
  (uint32_t)&_estack,
  (uint32_t)Reset_Handler,
  (uint32_t)Default_Handler, (uint32_t)Default_Handler,
  (uint32_t)Default_Handler, (uint32_t)Default_Handler,
  (uint32_t)Default_Handler, 0, 0, 0, 0,
  (uint32_t)Default_Handler, (uint32_t)Default_Handler,
  0, (uint32_t)Default_Handler, (uint32_t)Default_Handler,
};
"#,
        )
        .unwrap();
        let qemu_elf = work.join("hybrid_qemu.elf");
        let link_qemu = Command::new(&gcc)
            .args([
                "-mcpu=cortex-m4",
                "-mfpu=fpv4-sp-d16",
                "-mfloat-abi=hard",
                "-mthumb",
                "--specs=nano.specs",
                "--specs=nosys.specs",
                "-nostdlib",
                "-O2",
                "-Wl,--gc-sections",
                "-T",
            ])
            .arg(&qemu_ld)
            .arg(&main_qemu_c)
            .arg(&obj_path)
            .args(["-o"])
            .arg(&qemu_elf)
            .output()
            .expect("link qemu hybrid elf");
        assert!(
            link_qemu.status.success(),
            "QEMU C+Emela link failed:\n{}",
            String::from_utf8_lossy(&link_qemu.stderr)
        );
        let (code, log) = run_qemu_cortex_m4(&qemu_elf);
        assert_eq!(code, 100, "Hybrid C+Emela QEMU log: {log}");
    }

    let _ = std::fs::remove_dir_all(&work);
}

const POOL_64K: AllocatorPolicy = AllocatorPolicy::FixedPoolRc { max_bytes: 65536 };

/// Iterations of the loops below: more than the compile-time evaluator has fuel for in a debug
/// build, so that the loop runs on the target instead of becoming a constant.
const LONG_LOOP: i64 = 3_000_000;

/// The exit code of [`SCALAR_SRC`].
fn scalar_expected() -> i32 {
    let step = |i: i64| if i % 2 == 0 { i } else { i * 3 + 1 };
    ((0..LONG_LOOP).fold(0, |acc, i| (acc + step(i)) % 1009) % 97) as i32
}

/// The exit code of [`STATELESS_EFFECT_SRC`].
fn stateless_effect_expected() -> i32 {
    ((1..=LONG_LOOP).fold(0, |acc, i| (acc + 2 * (3 * i + 1)) % 1009) % 97) as i32
}

/// Asserts that `out` holds the computation of the program, not only its result.
fn assert_not_folded(tag: &str, out: &AsmOutput) {
    let constant = "fn main() -> Int { 42 }\n";
    let (folded, ..) = run_with_runtime(
        "constant",
        constant,
        true,
        embedded(AllocatorPolicy::NoHeap),
    );
    assert!(
        !cfg!(debug_assertions) || out.footprint.code_bytes > folded.footprint.code_bytes,
        "{tag} was evaluated at compile time"
    );
}

const SCALAR_SRC: &str = r#"
enum Mode {
  Off
  On
}

fn step(m: Mode, x: Int) -> Int {
  m match {
    Off -> x
    On  -> x * 3 + 1
  }
}

fn main() -> Int {
  r = loop go(i: 0, acc: 0) {
    if i >= 3000000 {
      acc
    } else {
      m = if i % 2 == 0 { Off } else { On }
      go(i + 1, (acc + step(m, i)) % 1009)
    }
  }
  r % 97
}
"#;

/// Handlers without state, whose operations are known at compile time.
const STATELESS_EFFECT_SRC: &str = r#"
effect Sensor {
  fn read(i: Int) -> Int
}

handler Raw: Sensor {
  fn read(i) { 3 * i + 1 }
}

handler Double: Sensor {
  fn read(i) {
    s <- Sensor
    s.read(i) * 2
  }
}

fn sum_sensor(n: Int, acc: Int) -> Int uses { Sensor } {
  if n == 0 {
    acc
  } else {
    s <- Sensor
    sum_sensor(n - 1, (acc + s.read(n)) % 1009)
  }
}

fn main() -> Int {
  r = with Raw {
    with Double {
      sum_sensor(3000000, 0)
    }
  }
  r % 97
}
"#;

/// Allocates and releases far more than the pool holds. `round` mixes every size class: list
/// cells, nested ADTs, closures, strings, and arrays of scalars and of references.
const CHURN_BODY: &str = r#"
import Std.Array.{Array}

enum Tree {
  Leaf
  Node(Tree, Int, Tree)
}

type Tagged(name: String, items: Array[Int], next: Option[List[Int]])

fn insert(t: Tree, x: Int) -> Tree {
  t match {
    Leaf          -> Node(Leaf, x, Leaf)
    Node(l, y, r) -> if x < y { Node(insert(l, x), y, r) } else { Node(l, y, insert(r, x)) }
  }
}

fn sum_tree(t: Tree) -> Int {
  t match {
    Leaf          -> 0
    Node(l, y, r) -> sum_tree(l) + y + sum_tree(r)
  }
}

fn build_list(n: Int, seed: Int) -> List[Int] {
  loop go(i: 0, acc: []) {
    if i >= n { acc } else { go(i + 1, [(i * 7 + seed) % 31, ..acc]) }
  }
}

fn sum_list(xs: List[Int], acc: Int) -> Int {
  xs match {
    []       -> acc
    [h, ..t] -> sum_list(t, acc + h)
  }
}

fn adder(k: Int, name: String) -> fn(Int) -> Int {
  |x| x + k + String.byte_size(name)
}

fn round(seed: Int) -> Int {
  xs = build_list(20 + seed % 50, seed)
  tree = List.fold(xs, Leaf, |t, x| insert(t, x))
  a = Array.from_list(xs)
  shared = a
  b = Array.set(a, 3, 100)
  c = Array.set(b, 4, seed % 13)
  joined = Array.concat([shared, c, Array.slice(c, 2, 9)])
  back = Array.to_list(joined)
  label = "n".append(Int.to_string(seed)).append("-").append(Int.to_string(Array.size(joined)))
  names = Array.from_list([label, "x", label.append(label), "none"])
  names2 = Array.set(names, 1, "y".append(label))
  kept = Array.slice(names2, 1, 4)
  f = adder(seed % 5, label)
  tagged = Tagged(name: label, items: c, next: Some(back))
  tail = tagged.next match {
    Some(ys) -> sum_list(ys, 0)
    None     -> -1
  }
  text = Array.fold(kept, "", |s, t| s.append(t))
  picked = Array.get(tagged.items, 3) match {
    Some(v) -> v
    None    -> 0
  }
  old = Array.get(shared, 3) match {
    Some(v) -> v
    None    -> 0
  }
  sum_tree(tree) + tail + f(picked) + old + String.byte_size(text)
}

fn run_rounds(n: Int) -> Int {
  loop go(i: 0, acc: 0) {
    if i >= n { acc } else { go(i + 1, (acc * 31 + round(i)) % 1000003) }
  }
}
"#;

#[test]
fn embedded_no_heap_runs_scalar_programs() {
    if qemu_arm().is_none() {
        eprintln!("skipping: qemu-system-arm missing");
        return;
    }
    let no_heap = embedded(AllocatorPolicy::NoHeap);
    let (out, code, log) = run_with_runtime("no-heap-scalar", SCALAR_SRC, true, no_heap);
    assert_eq!(code, scalar_expected(), "QEMU log: {log}");
    assert!(!out.footprint.needs_heap, "{:?}", out.footprint);
    assert_eq!(out.footprint.runtime_bytes, 0);
    assert_not_folded("no-heap-scalar", &out);
    let (out, code, log) = run_with_runtime("no-heap-scalar-unopt", SCALAR_SRC, false, no_heap);
    assert_eq!(code, scalar_expected(), "QEMU log: {log}");
    assert!(!out.footprint.needs_heap);

    // The allocator layer costs nothing when a program does not allocate.
    let (pool, ..) = run_with_runtime("pool-scalar", SCALAR_SRC, true, embedded(POOL_64K));
    let (none, ..) = run_with_runtime("no-heap-scalar", SCALAR_SRC, true, no_heap);
    assert_eq!(pool.executable, none.executable);
}

#[test]
fn embedded_no_heap_runs_static_effect_programs() {
    if qemu_arm().is_none() {
        eprintln!("skipping: qemu-system-arm missing");
        return;
    }
    for allocator in [AllocatorPolicy::NoHeap, POOL_64K] {
        let (out, code, log) = run_with_runtime(
            "embedded-static-effect",
            STATELESS_EFFECT_SRC,
            true,
            embedded(allocator),
        );
        assert_eq!(code, stateless_effect_expected(), "QEMU log: {log}");
        assert!(!out.footprint.needs_heap, "{:?}", out.footprint);
        assert!(!out.footprint.uses_dynamic_effects);
        assert_eq!(out.footprint.runtime_bytes, 0);
        assert_not_folded("static-effect", &out);
    }
}

#[test]
fn embedded_no_heap_rejects_allocating_programs_at_compile_time() {
    let cases = [
        (
            "list",
            r#"
fn build(n: Int) -> List[Int] {
  loop go(i: 0, acc: []) {
    if i >= n { acc } else { go(i + 1, [i, ..acc]) }
  }
}

fn main() -> Int { List.length(build(10)) }
"#,
        ),
        (
            "string-append",
            r#"
fn label(n: Int) -> String { "n=".append(Int.to_string(n)) }

fn main() -> Int { if label(4) == "n=4" { 0 } else { 1 } }
"#,
        ),
        (
            "closure",
            r#"
fn adder(n: Int) -> fn(Int) -> Int { |x| x + n }

fn apply(f: fn(Int) -> Int, x: Int) -> Int { f(x) }

fn main() -> Int { apply(adder(3), 4) }
"#,
        ),
    ];
    for platform in [Platform::CortexM4Qemu, Platform::Stm32G473Rc] {
        for (tag, src) in cases {
            // Without the optimizer every allocation of the source survives to the backend.
            let err = try_compile_thumb2(
                tag,
                src,
                &[],
                platform,
                false,
                embedded(AllocatorPolicy::NoHeap),
            )
            .err()
            .unwrap_or_else(|| panic!("{tag} must be rejected on {}", platform.name()));
            assert!(
                err.contains("runtime allocator `none` forbids"),
                "{tag}: {err}"
            );
        }
    }
}

#[test]
fn embedded_fixed_pool_recycles_memory_within_its_budget() {
    if qemu_arm().is_none() || !js_host_available() {
        eprintln!("skipping: qemu-system-arm or JS oracle missing");
        return;
    }
    // The live set of one round is a few KiB. One leaked 16-byte block per round would already
    // exceed the 64 KiB budget.
    let rounds = 5000;
    let js_src = format!(
        "import Std.Process.{{ExitCode, exit_code}}\n{CHURN_BODY}\nfn main() -> ExitCode {{ exit_code(run_rounds(dbg({rounds})) % 97) }}\n"
    );
    let expected = run_js_oracle("churn", &js_src, &[]);
    let src = format!("{CHURN_BODY}\nfn main() -> Int {{ run_rounds(dbg({rounds})) % 97 }}\n");
    for optimize in [true, false] {
        for (tag, runtime) in [
            ("churn-pool", embedded(POOL_64K)),
            ("churn-perceus", embedded(AllocatorPolicy::PerceusRc)),
        ] {
            let (out, code, log) = run_with_runtime(tag, &src, optimize, runtime);
            assert_eq!(code, expected, "{tag} optimize={optimize} QEMU log: {log}");
            assert!(out.footprint.needs_heap);
            assert!(out.footprint.runtime_bytes > 0);
        }
    }
}

/// Words of 64 bits in tuples and constructors, optional references, and closures that capture them.
#[test]
fn embedded_fixed_pool_matches_js_oracle_on_mixed_layouts() {
    if qemu_arm().is_none() || !js_host_available() {
        eprintln!("skipping: qemu-system-arm or JS oracle missing");
        return;
    }
    let body = r#"
import Std.Array.{Array}

enum Shape {
  Dot
  Wide(Int, Int64, String)
  Pair(Shape, Shape)
}

fn weigh(s: Shape) -> Int {
  s match {
    Dot           -> 1
    Wide(a, b, t) -> a + Int64.to_int(b) + String.byte_size(t)
    Pair(l, r)    -> weigh(l) * 2 + weigh(r)
  }
}

fn triple(n: Int) -> (Int, Int64, Option[String]) {
  (n, Int64.from_int(n * 3), if n % 2 == 0 { Some("e".append(Int.to_string(n))) } else { None })
}

fn grow(n: Int, s: Shape) -> Shape {
  if n == 0 { s } else { grow(n - 1, if n % 3 == 0 { Pair(s, Dot) } else { Pair(Dot, s) }) }
}

fn pick(n: Int, a: fn(Int) -> Int, b: fn(Int) -> Int) -> fn(Int) -> Int {
  if n % 2 == 0 { a } else { b }
}

fn round(n: Int) -> Int {
  (a, b, c) = triple(n)
  s = grow(n % 7, Wide(a, b, "tail"))
  text = c match {
    Some(t) -> t
    None    -> "odd"
  }
  f = pick(n, |x| x + weigh(s), |x| x + Int64.to_int(b) + String.byte_size(text))
  shapes = Array.from_list([s, Dot, Pair(s, s)])
  moved = Array.set(Array.set(shapes, 0, Wide(1, 2, text)), 2, s)
  total = Array.fold(moved, 0, |acc, x| acc + weigh(x))
  before = Array.fold(shapes, 0, |acc, x| acc + weigh(x))
  (total + before + f(n)) % 100003
}

fn run_rounds(n: Int) -> Int {
  loop go(i: 0, acc: 0) {
    if i >= n { acc } else { go(i + 1, (acc * 31 + round(i)) % 1000003) }
  }
}
"#;
    let js_src = format!(
        "import Std.Process.{{ExitCode, exit_code}}\n{body}\nfn main() -> ExitCode {{ exit_code(run_rounds(dbg(5000)) % 97) }}\n"
    );
    let expected = run_js_oracle("mixed", &js_src, &[]);
    let src = format!("{body}\nfn main() -> Int {{ run_rounds(dbg(5000)) % 97 }}\n");
    for optimize in [true, false] {
        let (_, code, log) = run_with_runtime("mixed", &src, optimize, embedded(POOL_64K));
        assert_eq!(code, expected, "optimize={optimize} QEMU log: {log}");
    }
}

/// Fills the pool with small cells, releases them, then needs a block larger than any cell.
#[test]
fn embedded_fixed_pool_coalesces_released_blocks() {
    if qemu_arm().is_none() {
        eprintln!("skipping: qemu-system-arm missing");
        return;
    }
    let src = r#"
import Std.Array.{Array}

fn build(n: Int) -> List[Int] {
  loop go(i: 0, acc: []) {
    if i >= n { acc } else { go(i + 1, [i, ..acc]) }
  }
}

fn sum_list(xs: List[Int], acc: Int) -> Int {
  xs match {
    []       -> acc
    [h, ..t] -> sum_list(t, acc + h)
  }
}

fn grow(a: Array[Int], times: Int) -> Array[Int] {
  if times == 0 { a } else { grow(Array.concat([a, a]), times - 1) }
}

fn main() -> Int {
  loop go(i: 0, acc: 0) {
    if i >= 10 {
      acc
    } else {
      small = sum_list(build(dbg(3000)), 0)
      big = grow(Array.from_list([1, 2, 3, dbg(4)]), 10)
      last = Array.get(big, 4095) match {
        Some(v) -> v
        None    -> 0
      }
      ok = if small == 4498500 && last == 4 && Array.size(big) == 4096 { 1 } else { 0 }
      go(i + 1, acc + ok)
    }
  }
}
"#;
    for optimize in [true, false] {
        let (_, code, log) = run_with_runtime("coalesce", src, optimize, embedded(POOL_64K));
        assert_eq!(code, 10, "optimize={optimize} QEMU log: {log}");
    }
}

#[test]
fn embedded_fixed_pool_traps_when_the_budget_is_exceeded() {
    if qemu_arm().is_none() {
        eprintln!("skipping: qemu-system-arm missing");
        return;
    }
    // `n` live list cells of 16 bytes each. `dbg` keeps the length out of compile-time evaluation.
    let live = |n: usize| {
        format!(
            r#"
fn build(n: Int) -> List[Int] {{
  loop go(i: 0, acc: []) {{
    if i >= n {{ acc }} else {{ go(i + 1, [i, ..acc]) }}
  }}
}}

fn last(xs: List[Int], acc: Int) -> Int {{
  xs match {{
    []       -> acc
    [h, ..t] -> last(t, h)
  }}
}}

fn main() -> Int {{ last(build(dbg({n})), 1) + 7 }}
"#
        )
    };
    for optimize in [true, false] {
        let (_, code, log) =
            run_with_runtime("fits-64k", &live(4000), optimize, embedded(POOL_64K));
        assert_eq!(code, 7, "QEMU log: {log}");

        let over = live(5000);
        let first = run_with_runtime("over-64k", &over, optimize, embedded(POOL_64K));
        assert_eq!(first.1, 101, "QEMU log: {}", first.2);
        assert!(
            first.2.contains("fixed pool limit exceeded"),
            "QEMU log: {}",
            first.2
        );
        let again = run_with_runtime("over-64k", &over, optimize, embedded(POOL_64K));
        assert_eq!((first.1, first.2), (again.1, again.2));

        // The same live set fits the whole SRAM pool, which has its own limit.
        let sram = embedded(AllocatorPolicy::PerceusRc);
        let (_, code, log) = run_with_runtime("fits-sram", &over, optimize, sram);
        assert_eq!(code, 7, "QEMU log: {log}");
        let (_, code, log) = run_with_runtime("over-sram", &live(20000), optimize, sram);
        assert_eq!(code, 101, "QEMU log: {log}");
        assert!(log.contains("SRAM exhausted"), "QEMU log: {log}");

        // A budget above the SRAM of the chip is capped to the SRAM that is available.
        let huge = embedded(AllocatorPolicy::FixedPoolRc {
            max_bytes: 16 * 1024 * 1024,
        });
        let (_, code, log) = run_with_runtime("capped", &live(20000), optimize, huge);
        assert_eq!(code, 101, "QEMU log: {log}");
        assert!(log.contains("fixed pool limit exceeded"), "QEMU log: {log}");
    }
}

#[test]
fn embedded_rejects_host_capabilities_and_suspending_code() {
    let cases = [
        (
            "console",
            "process_stdio",
            r#"
import Std.Console.{Console, SystemConsole}

fn main() {
  with SystemConsole {
    c <- Console
    c.print_line("hi")
  }
}
"#,
        ),
        (
            "args",
            "process_args",
            r#"
import Std.Process.{Args, SystemArgs}

fn main() {
  with SystemArgs {
    a <- Args
    _ = a.list()
    ()
  }
}
"#,
        ),
        (
            "suspend",
            "scheduler `none` forbids suspending code",
            r#"
effect Ask {
  suspend fn next() -> Int
}

handler Fixed: Ask {
  fn next() { 42 }
}

fn main() -> Int {
  with Fixed {
    a <- Ask
    a.next()
  }
}
"#,
        ),
    ];
    for platform in [
        Platform::Stm32G473Rc,
        Platform::Stm32G473RcObj,
        Platform::CortexM4Qemu,
    ] {
        for allocator in [AllocatorPolicy::NoHeap, POOL_64K] {
            for (tag, needle, src) in cases {
                let err = try_compile_thumb2(tag, src, &[], platform, true, embedded(allocator))
                    .err()
                    .unwrap_or_else(|| panic!("{tag} must be rejected on {}", platform.name()));
                assert!(
                    err.contains(needle),
                    "{tag} on {} with {allocator:?}: {err}",
                    platform.name()
                );
            }
        }
    }
}

#[test]
fn stm32g473rc_heap_image_disassembles_and_reports_footprints() {
    if arm_tool("arm-none-eabi-objdump").is_none() {
        eprintln!("skipping: arm-none-eabi-objdump missing");
        return;
    }
    let churn = format!("{CHURN_BODY}\nfn main() -> Int {{ run_rounds(dbg(300)) % 97 }}\n");
    for (name, src, allocators) in [
        (
            "scalar",
            SCALAR_SRC,
            &[
                AllocatorPolicy::NoHeap,
                POOL_64K,
                AllocatorPolicy::PerceusRc,
            ][..],
        ),
        (
            "churn",
            churn.as_str(),
            &[POOL_64K, AllocatorPolicy::PerceusRc][..],
        ),
    ] {
        for &allocator in allocators {
            for optimize in [true, false] {
                let (out, _, work) = try_compile_thumb2(
                    name,
                    src,
                    &[],
                    Platform::Stm32G473Rc,
                    optimize,
                    embedded(allocator),
                )
                .unwrap_or_else(|e| panic!("{name}: {e}"));
                println!(
                    "[METRICS] stm32-{name} {allocator:?} optimize={optimize}: runtime_bytes={} code_bytes={} flash_bytes={}",
                    out.footprint.runtime_bytes,
                    out.footprint.code_bytes,
                    elf32_arm::extract_raw_flash_bin(&out.executable)
                        .expect("flash image")
                        .len()
                );
                assert_eq!(out.footprint.needs_heap, name == "churn");
                assert_disassembles(&out, &work);
                let _ = std::fs::remove_dir_all(&work);
            }
        }
    }
}
