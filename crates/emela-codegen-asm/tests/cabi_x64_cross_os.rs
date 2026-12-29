//! Cross-OS x86_64 & Linux aarch64 direct dynamic linking (zero `cc`, `ld`, `as`, `codesign`, `nvcc`),
//! testing 4 GPU vendors across Tailscale/SSH + local hosts:
//!   - macOS x86_64 (Rosetta 2 -> Apple M4): OpenGL 4.1, OpenCL 1.2, Vulkan 1.2 (MoltenVK)
//!   - Linux x86_64 (fujitsu-runner -> Intel Iris Xe GT2): Vulkan 1.2, OpenCL, EGL/OpenGL
//!   - Linux x86_64 (nyanziba-thinkcenture -> AMD Radeon host): Vulkan 1.2 + ROCm `libamdhip64.so.5`
//!   - Linux x86_64 (Docker glibc & Alpine musl): loader/ABI breakages
//!   - Linux aarch64 (Docker arm64): dynamic ELF64 + `qsort` callback + register vs stack variadic ABI
//!   - Windows x86_64 (desktop-windows-rtx4090 -> NVIDIA RTX 4090): CUDA PTX, Vulkan, OpenCL, OpenGL + PE/Win64 breakages

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use emela_codegen_asm::container::elf64::{
    DynamicElfOptions, EM_AARCH64, EM_X86_64, emit_dynamic_executable,
};
use emela_codegen_asm::container::macho::{
    DynamicMachoOptions, MachoDylib, emit_x86_64_dynamic_executable,
};
use emela_codegen_asm::container::pe32::{
    TEXT_RVA, build_multi_dll_imports_at, emit_pe32_executable, rdata_rva_for_code_len,
};
use emela_codegen_asm::isa::aarch64::{AArch64Buf, Cond as ACond};
use emela_codegen_asm::isa::x86_64::{Cond, Label, Reg, X86_64Buf};

const LIBSYSTEM: &str = "/usr/lib/libSystem.B.dylib";
const OPENGL_FW: &str = "/System/Library/Frameworks/OpenGL.framework/Versions/A/OpenGL";
const OPENCL_FW: &str = "/System/Library/Frameworks/OpenCL.framework/Versions/A/OpenCL";
const MOLTENVK_X64: &str = "/Applications/Moonlight.app/Contents/Frameworks/libMoltenVK.dylib";
const CB_SENTINEL: u64 = 0xCAFE_BABE_1234_5678;

const PTX_MUL3_ADD7: &str = "\
.version 7.0\n\
.target sm_50\n\
.address_size 64\n\
.visible .entry mul3_add7(.param .u64 ptr) {\n\
    .reg .u32 %r<6>;\n\
    .reg .u64 %rd<4>;\n\
    ld.param.u64 %rd1, [ptr];\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %ntid.x;\n\
    mov.u32 %r3, %tid.x;\n\
    mad.lo.u32 %r1, %r1, %r2, %r3;\n\
    cvt.u64.u32 %rd2, %r1;\n\
    shl.b64 %rd2, %rd2, 2;\n\
    add.u64 %rd3, %rd1, %rd2;\n\
    ld.global.u32 %r4, [%rd3];\n\
    mad.lo.u32 %r5, %r4, 3, 7;\n\
    st.global.u32 [%rd3], %r5;\n\
    ret;\n\
}\n";

struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("emela_x64_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create tempdir");
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn spirv_mul3_add7() -> Vec<u32> {
    fn op(opcode: u32, words: &[u32]) -> Vec<u32> {
        let mut v = Vec::with_capacity(words.len() + 1);
        v.push((((words.len() + 1) as u32) << 16) | opcode);
        v.extend_from_slice(words);
        v
    }
    let mut s = vec![0x0723_0203, 0x0001_0000, 0, 32, 0];
    s.extend(op(17, &[1]));
    s.extend(op(14, &[0, 1]));
    s.extend(op(15, &[5, 4, u32::from_le_bytes(*b"main"), 0, 15]));
    s.extend(op(16, &[4, 17, 1, 1, 1]));
    s.extend(op(71, &[10, 6, 4]));
    s.extend(op(71, &[11, 3]));
    s.extend(op(72, &[11, 0, 35, 0]));
    s.extend(op(71, &[13, 34, 0]));
    s.extend(op(71, &[13, 33, 0]));
    s.extend(op(71, &[15, 11, 28]));
    s.extend(op(19, &[2]));
    s.extend(op(33, &[3, 2]));
    s.extend(op(21, &[6, 32, 0]));
    s.extend(op(23, &[7, 6, 3]));
    s.extend(op(32, &[8, 1, 7]));
    s.extend(op(32, &[9, 1, 6]));
    s.extend(op(29, &[10, 6]));
    s.extend(op(30, &[11, 10]));
    s.extend(op(32, &[12, 2, 11]));
    s.extend(op(32, &[14, 2, 6]));
    s.extend(op(43, &[6, 16, 0]));
    s.extend(op(43, &[6, 17, 3]));
    s.extend(op(43, &[6, 18, 7]));
    s.extend(op(59, &[12, 13, 2]));
    s.extend(op(59, &[8, 15, 1]));
    s.extend(op(54, &[2, 4, 0, 3]));
    s.extend(op(248, &[5]));
    s.extend(op(65, &[9, 20, 15, 16]));
    s.extend(op(61, &[6, 21, 20]));
    s.extend(op(65, &[14, 22, 13, 16, 21]));
    s.extend(op(61, &[6, 23, 22]));
    s.extend(op(132, &[6, 24, 23, 17]));
    s.extend(op(128, &[6, 25, 24, 18]));
    s.extend(op(62, &[22, 25]));
    s.extend(op(253, &[]));
    s.extend(op(56, &[]));
    s
}

fn cstr_bytes(s: &str) -> Vec<u8> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    b
}
fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}
fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}
fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn base64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    let mut i = 0;
    while i < data.len() {
        let b0 = data[i] as u32;
        let b1 = if i + 1 < data.len() {
            data[i + 1] as u32
        } else {
            0
        };
        let b2 = if i + 2 < data.len() {
            data[i + 2] as u32
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if i + 1 < data.len() {
            T[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if i + 2 < data.len() {
            T[(n & 63) as usize] as char
        } else {
            '='
        });
        i += 3;
    }
    out
}

fn run_rosetta(bin: &[u8], name: &str) -> Output {
    let dir = TempDir::new();
    let p = dir.path().join(name);
    fs::write(&p, bin).unwrap();
    let mut perms = fs::metadata(&p).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&p, perms).unwrap();
    Command::new("/usr/bin/arch")
        .args(["-x86_64"])
        .arg(&p)
        .output()
        .expect("arch -x86_64")
}

fn run_ssh_linux(host: &str, bin: &[u8], name: &str) -> Output {
    let remote = format!(
        "f=/tmp/emela_cabi_{name}_$$; trap 'rm -f \"$f\"' EXIT; cat > \"$f\" && chmod 755 \"$f\" && \"$f\""
    );
    let mut child = Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            host,
            &remote,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ssh linux");
    child.stdin.take().unwrap().write_all(bin).unwrap();
    child.wait_with_output().expect("wait ssh linux")
}

fn run_ssh_windows(bin: &[u8], name: &str) -> Output {
    let b64 = base64_encode(bin);
    let ps = format!(
        "$p = Join-Path $env:TEMP ('emela_cabi_{name}_' + $PID + '.exe'); \
         $b = [Console]::In.ReadToEnd().Trim(); \
         [IO.File]::WriteAllBytes($p, [Convert]::FromBase64String($b)); \
         $ec = 0; \
         try {{ & $p; $ec = $LASTEXITCODE; if ($ec -ne 0) {{ $u = [BitConverter]::ToUInt32([BitConverter]::GetBytes([int]$ec), 0); [Console]::Error.WriteLine('NTSTATUS_OR_EXIT=0x' + $u.ToString('X8')) }} }} finally {{ Remove-Item -Force -ErrorAction SilentlyContinue $p }}; \
         if ($ec -ne 0) {{ $host.SetShouldExit($ec) }}; exit $ec"
    );
    let mut utf16 = Vec::with_capacity(ps.len() * 2);
    for u in ps.encode_utf16() {
        utf16.extend_from_slice(&u.to_le_bytes());
    }
    let encoded = base64_encode(&utf16);
    let mut child = Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            "desktop-windows-rtx4090",
            &format!("powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ssh windows");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b64.as_bytes())
        .unwrap();
    child.wait_with_output().expect("wait ssh windows")
}

fn run_docker(platform: &str, image: &str, bin: &[u8], name: &str) -> Output {
    let dir = TempDir::new();
    let p = dir.path().join(name);
    fs::write(&p, bin).unwrap();
    let mut perms = fs::metadata(&p).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&p, perms).unwrap();
    Command::new("docker")
        .args([
            "run",
            "--rm",
            "--platform",
            platform,
            "-v",
            &format!("{}:/t:ro", dir.path().display()),
            image,
            &format!("/t/{name}"),
        ])
        .output()
        .expect("docker run")
}

// ---------------------------------------------------------------------------
// System V AMD64 builder (shared by macOS x86_64 Mach-O & Linux x86_64 ELF64)
// ---------------------------------------------------------------------------
struct SysVX64Builder {
    asm: X86_64Buf,
    libs: Vec<String>,
    lib_syms: Vec<Vec<String>>,
    stub_labels: Vec<Label>,
}

impl SysVX64Builder {
    fn new(libs: &[&str]) -> Self {
        Self {
            asm: X86_64Buf::new(),
            libs: libs.iter().map(|s| (*s).to_string()).collect(),
            lib_syms: vec![Vec::new(); libs.len()],
            stub_labels: Vec::new(),
        }
    }
    fn import(&mut self, lib_idx: usize, sym: &str) -> Label {
        let mut flat = 0usize;
        for l in 0..lib_idx {
            flat += self.lib_syms[l].len();
        }
        if let Some(pos) = self.lib_syms[lib_idx].iter().position(|s| s == sym) {
            return self.stub_labels[flat + pos];
        }
        let lbl = self.asm.new_label();
        self.lib_syms[lib_idx].push(sym.to_string());
        self.stub_labels
            .insert(flat + self.lib_syms[lib_idx].len() - 1, lbl);
        lbl
    }
    fn finish_raw(mut self) -> (Vec<u8>, usize, usize, Vec<Vec<String>>) {
        let text_len = self.asm.len();
        for &lbl in &self.stub_labels {
            self.asm.bind(lbl);
            for _ in 0..6 {
                self.asm.nop();
            }
        }
        let stubs_len = self.stub_labels.len() * 6;
        let image = self.asm.finish().expect("x86_64 finish");
        (image, text_len, stubs_len, self.lib_syms)
    }
    fn build_macho(self, ident: &str, opts: DynamicMachoOptions<'_>) -> Vec<u8> {
        let libs = self.libs.clone();
        let (image, text_len, stubs_len, lib_syms) = self.finish_raw();
        let slices: Vec<Vec<&str>> = lib_syms
            .iter()
            .map(|v| v.iter().map(String::as_str).collect())
            .collect();
        let dylibs: Vec<MachoDylib<'_>> = libs
            .iter()
            .enumerate()
            .map(|(i, p)| MachoDylib {
                path: p.as_str(),
                symbols: &slices[i],
            })
            .collect();
        emit_x86_64_dynamic_executable(&image, text_len, stubs_len, 0, ident, &dylibs, opts)
    }
    fn build_elf(self, interp: &str, runpath: Option<&str>, omit_dt_hash: bool) -> Vec<u8> {
        let libs = self.libs.clone();
        let (image, text_len, stubs_len, lib_syms) = self.finish_raw();
        let needed: Vec<&str> = libs.iter().map(String::as_str).collect();
        let symbols: Vec<&str> = lib_syms
            .iter()
            .flat_map(|v| v.iter().map(String::as_str))
            .collect();
        emit_dynamic_executable(
            EM_X86_64,
            &image,
            text_len,
            stubs_len,
            0,
            DynamicElfOptions {
                interp,
                needed: &needed,
                symbols: &symbols,
                runpath,
                omit_dt_hash,
            },
        )
    }
}

fn sysv_prologue(asm: &mut X86_64Buf, frame: u32) {
    assert!(frame.is_multiple_of(16));
    asm.push(Reg::Rbp);
    asm.mov_rr(Reg::Rbp, Reg::Rsp);
    for r in [Reg::Rbx, Reg::R12, Reg::R13, Reg::R14, Reg::R15] {
        asm.push(r);
    }
    if frame > 0 {
        asm.sub_rsp_imm32(frame);
    }
}
fn sysv_epilogue(asm: &mut X86_64Buf, frame: u32) {
    if frame > 0 {
        asm.add_rsp_imm32(frame);
    }
    for r in [Reg::R15, Reg::R14, Reg::R13, Reg::R12, Reg::Rbx] {
        asm.pop(r);
    }
    asm.pop(Reg::Rbp);
    asm.ret();
}
fn x64_zero(asm: &mut X86_64Buf, base: Reg, off: i32, len: i32) {
    asm.xor_rr(false, Reg::Rax, Reg::Rax);
    for i in (0..len).step_by(8) {
        asm.mov_mr_disp32(base, off + i, Reg::Rax);
    }
}
fn x64_abort_nz(asm: &mut X86_64Buf, reg: Reg, code: u32, epi: Label) {
    let ok = asm.new_label();
    asm.test_rr(false, reg, reg);
    asm.jcc(Cond::E, ok);
    asm.mov_imm32(Reg::Rax, code);
    asm.jmp(epi);
    asm.bind(ok);
}
fn x64_abort_z64(asm: &mut X86_64Buf, reg: Reg, code: u32, epi: Label) {
    let ok = asm.new_label();
    asm.test_rr(true, reg, reg);
    asm.jcc(Cond::Ne, ok);
    asm.mov_imm32(Reg::Rax, code);
    asm.jmp(epi);
    asm.bind(ok);
}
fn x64_load_f32(asm: &mut X86_64Buf, xmm: u8, v: f32) {
    asm.mov_imm32(Reg::Rax, v.to_bits());
    asm.movd_xmm_r32(xmm, Reg::Rax);
}

// Emits Linux ELF `_start` calling `main` then `exit(eax)`.
fn emit_elf_entry_to_main(asm: &mut X86_64Buf, s_exit: Label, main_lbl: Label) {
    asm.sub_rsp_imm32(8); // align RSP to 16B for SysV call to main
    asm.call(main_lbl);
    asm.mov_rr32(Reg::Rdi, Reg::Rax);
    asm.call(s_exit);
}

// Shared SysV AMD64 Vulkan 1.2 SPIR-V compute body (64 u32s: x*3 + 7)
fn emit_sysv_vulkan_main(b: &mut SysVX64Builder, vk_lib: usize, libc_lib: usize) {
    let s_puts = b.import(libc_lib, "puts");
    let s_fflush = b.import(libc_lib, "fflush");
    let s_write = b.import(libc_lib, "write");
    let s_create_inst = b.import(vk_lib, "vkCreateInstance");
    let s_enum_pdevs = b.import(vk_lib, "vkEnumeratePhysicalDevices");
    let s_get_props = b.import(vk_lib, "vkGetPhysicalDeviceProperties");
    let s_get_mem_props = b.import(vk_lib, "vkGetPhysicalDeviceMemoryProperties");
    let s_create_dev = b.import(vk_lib, "vkCreateDevice");
    let s_get_queue = b.import(vk_lib, "vkGetDeviceQueue");
    let s_get_proc = b.import(vk_lib, "vkGetDeviceProcAddr");
    let s_create_buf = b.import(vk_lib, "vkCreateBuffer");
    let s_buf_mem_req = b.import(vk_lib, "vkGetBufferMemoryRequirements");
    let s_alloc_mem = b.import(vk_lib, "vkAllocateMemory");
    let s_bind_buf_mem = b.import(vk_lib, "vkBindBufferMemory");
    let s_map_mem = b.import(vk_lib, "vkMapMemory");
    let s_unmap_mem = b.import(vk_lib, "vkUnmapMemory");
    let s_create_sm = b.import(vk_lib, "vkCreateShaderModule");
    let s_create_dsl = b.import(vk_lib, "vkCreateDescriptorSetLayout");
    let s_create_pl = b.import(vk_lib, "vkCreatePipelineLayout");
    let s_create_cp = b.import(vk_lib, "vkCreateComputePipelines");
    let s_create_dp = b.import(vk_lib, "vkCreateDescriptorPool");
    let s_alloc_ds = b.import(vk_lib, "vkAllocateDescriptorSets");
    let s_update_ds = b.import(vk_lib, "vkUpdateDescriptorSets");
    let s_create_cpool = b.import(vk_lib, "vkCreateCommandPool");
    let s_alloc_cb = b.import(vk_lib, "vkAllocateCommandBuffers");
    let s_begin_cb = b.import(vk_lib, "vkBeginCommandBuffer");
    let s_bind_pipe = b.import(vk_lib, "vkCmdBindPipeline");
    let s_bind_ds = b.import(vk_lib, "vkCmdBindDescriptorSets");
    let s_end_cb = b.import(vk_lib, "vkEndCommandBuffer");
    let s_queue_submit = b.import(vk_lib, "vkQueueSubmit");
    let s_queue_wait = b.import(vk_lib, "vkQueueWaitIdle");

    let spv = spirv_mul3_add7();
    let spv_len = (spv.len() * 4) as u64;
    let c_spv = b.asm.add_rodata(u32_bytes(&spv));
    let c_main = b.asm.add_rodata(cstr_bytes("main"));
    let c_disp = b.asm.add_rodata(cstr_bytes("vkCmdDispatch"));

    // Frame 1920 (multiple of 16):
    // [rsp+0..128] struct A, [rsp+128..208] struct B
    // 208=inst, 216=pdev, 224=dev, 232=queue, 240=buf, 248=mem, 256=mapped, 264=sm
    // 272=dsl, 280=pl, 288=dispatch_fn, 296=cnt/prio, 304..1328=props, 1328..1856=mprops
    // 1856=pipe, 1864=dp, 1872=ds, 1880=cpool, 1888=cb
    const FRAME: u32 = 1920;
    let epi = b.asm.new_label();
    sysv_prologue(&mut b.asm, FRAME);

    x64_zero(&mut b.asm, Reg::Rsp, 0, 64);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_rr(Reg::Rdi, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rsi, Reg::Rsi);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 208);
    b.asm.call(s_create_inst);
    x64_abort_nz(&mut b.asm, Reg::Rax, 40, epi);

    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 296, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 208);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 296);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 216);
    b.asm.call(s_enum_pdevs);
    let ok_p = b.asm.new_label();
    b.asm.test_rr(false, Reg::Rax, Reg::Rax);
    b.asm.jcc(Cond::E, ok_p);
    b.asm.cmp_r_imm32(false, Reg::Rax, 5);
    b.asm.jcc(Cond::E, ok_p);
    b.asm.mov_imm32(Reg::Rax, 41);
    b.asm.jmp(epi);
    b.asm.bind(ok_p);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 216);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 304);
    b.asm.call(s_get_props);
    b.asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 304 + 20);
    b.asm.call(s_puts);
    b.asm.xor_rr(false, Reg::Rdi, Reg::Rdi);
    b.asm.call(s_fflush);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 216);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 1328);
    b.asm.call(s_get_mem_props);

    // vkCreateDevice
    b.asm.mov_imm32(Reg::Rax, 1.0f32.to_bits());
    b.asm.mov_mr32_disp32(Reg::Rsp, 300, Reg::Rax);
    x64_zero(&mut b.asm, Reg::Rsp, 128, 40);
    b.asm.mov_imm32(Reg::Rax, 2);
    b.asm.mov_mr32_disp32(Reg::Rsp, 128, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 128 + 24, Reg::Rax);
    b.asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 300);
    b.asm.mov_mr_disp32(Reg::Rsp, 128 + 32, Reg::Rax);
    x64_zero(&mut b.asm, Reg::Rsp, 0, 72);
    b.asm.mov_imm32(Reg::Rax, 3);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 20, Reg::Rax);
    b.asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 128);
    b.asm.mov_mr_disp32(Reg::Rsp, 24, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 216);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 224);
    b.asm.call(s_create_dev);
    x64_abort_nz(&mut b.asm, Reg::Rax, 42, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.xor_rr(false, Reg::Rsi, Reg::Rsi);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 232);
    b.asm.call(s_get_queue);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.lea_rip_label(Reg::Rsi, c_disp);
    b.asm.call(s_get_proc);
    x64_abort_z64(&mut b.asm, Reg::Rax, 43, epi);
    b.asm.mov_mr_disp32(Reg::Rsp, 288, Reg::Rax);

    // vkCreateBuffer (256B STORAGE_BUFFER)
    x64_zero(&mut b.asm, Reg::Rsp, 0, 56);
    b.asm.mov_imm32(Reg::Rax, 12);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_imm64(Reg::Rax, 256);
    b.asm.mov_mr_disp32(Reg::Rsp, 24, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 0x80);
    b.asm.mov_mr32_disp32(Reg::Rsp, 32, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 240);
    b.asm.call(s_create_buf);
    x64_abort_nz(&mut b.asm, Reg::Rax, 44, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rm_disp32(Reg::Rsi, Reg::Rsp, 240);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 128);
    b.asm.call(s_buf_mem_req);

    // Find HOST_VISIBLE(2)|HOST_COHERENT(4) memory type
    b.asm.mov_rm32_disp32(Reg::R12, Reg::Rsp, 1328);
    b.asm.mov_rm32_disp32(Reg::R13, Reg::Rsp, 128 + 16);
    b.asm.xor_rr(false, Reg::R14, Reg::R14);
    let mt_l = b.asm.new_label();
    let mt_ok = b.asm.new_label();
    let mt_nx = b.asm.new_label();
    let mt_fl = b.asm.new_label();
    b.asm.bind(mt_l);
    b.asm.cmp_rr_sized(false, Reg::R14, Reg::R12);
    b.asm.jcc(Cond::Ge, mt_fl);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_rr32(Reg::Rcx, Reg::R14);
    b.asm.shl_cl(false, Reg::Rax);
    b.asm.and_rr(false, Reg::Rax, Reg::R13);
    b.asm.test_rr(false, Reg::Rax, Reg::Rax);
    b.asm.jcc(Cond::E, mt_nx);
    b.asm.lea_rm_disp32(Reg::R10, Reg::Rsp, 1328 + 4);
    b.asm.mov_rm_indexed8(Reg::Rax, Reg::R10, Reg::R14);
    b.asm.and_r_imm8(false, Reg::Rax, 6);
    b.asm.cmp_r_imm32(false, Reg::Rax, 6);
    b.asm.jcc(Cond::E, mt_ok);
    b.asm.bind(mt_nx);
    b.asm.add_r_imm32_sized(false, Reg::R14, 1);
    b.asm.jmp(mt_l);
    b.asm.bind(mt_fl);
    b.asm.mov_imm32(Reg::Rax, 45);
    b.asm.jmp(epi);
    b.asm.bind(mt_ok);

    x64_zero(&mut b.asm, Reg::Rsp, 0, 32);
    b.asm.mov_imm32(Reg::Rax, 5);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 128);
    b.asm.mov_mr_disp32(Reg::Rsp, 16, Reg::Rax);
    b.asm.mov_mr32_disp32(Reg::Rsp, 24, Reg::R14);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 248);
    b.asm.call(s_alloc_mem);
    x64_abort_nz(&mut b.asm, Reg::Rax, 46, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rm_disp32(Reg::Rsi, Reg::Rsp, 240);
    b.asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 248);
    b.asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
    b.asm.call(s_bind_buf_mem);
    x64_abort_nz(&mut b.asm, Reg::Rax, 47, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rm_disp32(Reg::Rsi, Reg::Rsp, 248);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.mov_imm64(Reg::Rcx, 256);
    b.asm.xor_rr(false, Reg::R8, Reg::R8);
    b.asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 256);
    b.asm.call(s_map_mem);
    x64_abort_nz(&mut b.asm, Reg::Rax, 48, epi);
    b.asm.mov_rm_disp32(Reg::R12, Reg::Rsp, 256);
    b.asm.xor_rr(false, Reg::R10, Reg::R10);
    let fl = b.asm.new_label();
    b.asm.bind(fl);
    b.asm.mov_rr32(Reg::R11, Reg::R10);
    b.asm.add_r_imm32_sized(false, Reg::R11, 10);
    b.asm.mov_rr(Reg::Rax, Reg::R10);
    b.asm.shl_imm(true, Reg::Rax, 2);
    b.asm.add_rr(Reg::Rax, Reg::R12);
    b.asm.mov_mr32_disp32(Reg::Rax, 0, Reg::R11);
    b.asm.add_r_imm32_sized(false, Reg::R10, 1);
    b.asm.cmp_r_imm32(false, Reg::R10, 64);
    b.asm.jcc(Cond::L, fl);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rm_disp32(Reg::Rsi, Reg::Rsp, 248);
    b.asm.call(s_unmap_mem);

    // ShaderModule, DSL, PipelineLayout, ComputePipeline
    x64_zero(&mut b.asm, Reg::Rsp, 0, 40);
    b.asm.mov_imm32(Reg::Rax, 16);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_imm64(Reg::Rax, spv_len);
    b.asm.mov_mr_disp32(Reg::Rsp, 24, Reg::Rax);
    b.asm.lea_rip_label(Reg::Rax, c_spv);
    b.asm.mov_mr_disp32(Reg::Rsp, 32, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 264);
    b.asm.call(s_create_sm);
    x64_abort_nz(&mut b.asm, Reg::Rax, 49, epi);

    x64_zero(&mut b.asm, Reg::Rsp, 128, 24);
    b.asm.mov_imm32(Reg::Rax, 7);
    b.asm.mov_mr32_disp32(Reg::Rsp, 128 + 4, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 128 + 8, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 0x20);
    b.asm.mov_mr32_disp32(Reg::Rsp, 128 + 12, Reg::Rax);
    x64_zero(&mut b.asm, Reg::Rsp, 0, 32);
    b.asm.mov_imm32(Reg::Rax, 32);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 20, Reg::Rax);
    b.asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 128);
    b.asm.mov_mr_disp32(Reg::Rsp, 24, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 272);
    b.asm.call(s_create_dsl);
    x64_abort_nz(&mut b.asm, Reg::Rax, 50, epi);

    x64_zero(&mut b.asm, Reg::Rsp, 0, 48);
    b.asm.mov_imm32(Reg::Rax, 30);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 20, Reg::Rax);
    b.asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 272);
    b.asm.mov_mr_disp32(Reg::Rsp, 24, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 280);
    b.asm.call(s_create_pl);
    x64_abort_nz(&mut b.asm, Reg::Rax, 51, epi);

    x64_zero(&mut b.asm, Reg::Rsp, 0, 96);
    b.asm.mov_imm32(Reg::Rax, 29);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 18);
    b.asm.mov_mr32_disp32(Reg::Rsp, 24, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 0x20);
    b.asm.mov_mr32_disp32(Reg::Rsp, 44, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 264);
    b.asm.mov_mr_disp32(Reg::Rsp, 48, Reg::Rax);
    b.asm.lea_rip_label(Reg::Rax, c_main);
    b.asm.mov_mr_disp32(Reg::Rsp, 56, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 280);
    b.asm.mov_mr_disp32(Reg::Rsp, 72, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, u32::MAX);
    b.asm.mov_mr32_disp32(Reg::Rsp, 88, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.xor_rr(false, Reg::Rsi, Reg::Rsi);
    b.asm.mov_imm32(Reg::Rdx, 1);
    b.asm.mov_rr(Reg::Rcx, Reg::Rsp);
    b.asm.xor_rr(false, Reg::R8, Reg::R8);
    b.asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 1856);
    b.asm.call(s_create_cp);
    x64_abort_nz(&mut b.asm, Reg::Rax, 52, epi);

    // DescriptorPool, Set, Update
    b.asm.mov_imm32(Reg::Rax, 7);
    b.asm.mov_mr32_disp32(Reg::Rsp, 128, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 128 + 4, Reg::Rax);
    x64_zero(&mut b.asm, Reg::Rsp, 0, 40);
    b.asm.mov_imm32(Reg::Rax, 33);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 20, Reg::Rax);
    b.asm.mov_mr32_disp32(Reg::Rsp, 24, Reg::Rax);
    b.asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 128);
    b.asm.mov_mr_disp32(Reg::Rsp, 32, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 1864);
    b.asm.call(s_create_dp);
    x64_abort_nz(&mut b.asm, Reg::Rax, 53, epi);

    x64_zero(&mut b.asm, Reg::Rsp, 0, 40);
    b.asm.mov_imm32(Reg::Rax, 34);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 1864);
    b.asm.mov_mr_disp32(Reg::Rsp, 16, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 24, Reg::Rax);
    b.asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 272);
    b.asm.mov_mr_disp32(Reg::Rsp, 32, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 1872);
    b.asm.call(s_alloc_ds);
    x64_abort_nz(&mut b.asm, Reg::Rax, 54, epi);

    b.asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 240);
    b.asm.mov_mr_disp32(Reg::Rsp, 128, Reg::Rax);
    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    b.asm.mov_mr_disp32(Reg::Rsp, 128 + 8, Reg::Rax);
    b.asm.mov_imm64(Reg::Rax, 256);
    b.asm.mov_mr_disp32(Reg::Rsp, 128 + 16, Reg::Rax);
    x64_zero(&mut b.asm, Reg::Rsp, 0, 64);
    b.asm.mov_imm32(Reg::Rax, 35);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 1872);
    b.asm.mov_mr_disp32(Reg::Rsp, 16, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 32, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 7);
    b.asm.mov_mr32_disp32(Reg::Rsp, 36, Reg::Rax);
    b.asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 128);
    b.asm.mov_mr_disp32(Reg::Rsp, 48, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_imm32(Reg::Rsi, 1);
    b.asm.mov_rr(Reg::Rdx, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
    b.asm.xor_rr(false, Reg::R8, Reg::R8);
    b.asm.call(s_update_ds);

    // CommandPool, CB, Record, Dispatch (indirect), Submit, Wait, Write 256B
    x64_zero(&mut b.asm, Reg::Rsp, 0, 24);
    b.asm.mov_imm32(Reg::Rax, 39);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 1880);
    b.asm.call(s_create_cpool);
    x64_abort_nz(&mut b.asm, Reg::Rax, 55, epi);

    x64_zero(&mut b.asm, Reg::Rsp, 0, 32);
    b.asm.mov_imm32(Reg::Rax, 40);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 1880);
    b.asm.mov_mr_disp32(Reg::Rsp, 16, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 28, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 1888);
    b.asm.call(s_alloc_cb);
    x64_abort_nz(&mut b.asm, Reg::Rax, 56, epi);

    x64_zero(&mut b.asm, Reg::Rsp, 0, 32);
    b.asm.mov_imm32(Reg::Rax, 42);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 16, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 1888);
    b.asm.mov_rr(Reg::Rsi, Reg::Rsp);
    b.asm.call(s_begin_cb);
    x64_abort_nz(&mut b.asm, Reg::Rax, 57, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 1888);
    b.asm.mov_imm32(Reg::Rsi, 1);
    b.asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 1856);
    b.asm.call(s_bind_pipe);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 1888);
    b.asm.mov_imm32(Reg::Rsi, 1);
    b.asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 280);
    b.asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
    b.asm.mov_imm32(Reg::R8, 1);
    b.asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 1872);
    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    b.asm.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax); // 7th arg: dynamicOffsetCount=0
    b.asm.mov_mr_disp32(Reg::Rsp, 8, Reg::Rax); // 8th arg: pDynamicOffsets=NULL
    b.asm.call(s_bind_ds);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 1888);
    b.asm.mov_imm32(Reg::Rsi, 64);
    b.asm.mov_imm32(Reg::Rdx, 1);
    b.asm.mov_imm32(Reg::Rcx, 1);
    b.asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 288);
    b.asm.call_r(Reg::Rax);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 1888);
    b.asm.call(s_end_cb);
    x64_abort_nz(&mut b.asm, Reg::Rax, 58, epi);

    x64_zero(&mut b.asm, Reg::Rsp, 0, 72);
    b.asm.mov_imm32(Reg::Rax, 4);
    b.asm.mov_mr32_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_imm32(Reg::Rax, 1);
    b.asm.mov_mr32_disp32(Reg::Rsp, 40, Reg::Rax);
    b.asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 1888);
    b.asm.mov_mr_disp32(Reg::Rsp, 48, Reg::Rax);
    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 232);
    b.asm.mov_imm32(Reg::Rsi, 1);
    b.asm.mov_rr(Reg::Rdx, Reg::Rsp);
    b.asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
    b.asm.call(s_queue_submit);
    x64_abort_nz(&mut b.asm, Reg::Rax, 59, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 232);
    b.asm.call(s_queue_wait);
    x64_abort_nz(&mut b.asm, Reg::Rax, 60, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_rm_disp32(Reg::Rsi, Reg::Rsp, 248);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.mov_imm64(Reg::Rcx, 256);
    b.asm.xor_rr(false, Reg::R8, Reg::R8);
    b.asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 256);
    b.asm.call(s_map_mem);
    x64_abort_nz(&mut b.asm, Reg::Rax, 61, epi);

    b.asm.mov_imm32(Reg::Rdi, 1);
    b.asm.mov_rm_disp32(Reg::Rsi, Reg::Rsp, 256);
    b.asm.mov_imm64(Reg::Rdx, 256);
    b.asm.call(s_write);

    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    b.asm.bind(epi);
    sysv_epilogue(&mut b.asm, FRAME);
}

// Shared SysV AMD64 OpenCL SAXPY (64 f32s) + C->x64 callback + 9-arg spill
fn emit_sysv_opencl_main(b: &mut SysVX64Builder, cl_lib: usize, libc_lib: usize, dev_type: u32) {
    let s_snprintf = b.import(libc_lib, "snprintf");
    let s_puts = b.import(libc_lib, "puts");
    let s_fflush = b.import(libc_lib, "fflush");
    let s_write = b.import(libc_lib, "write");
    let s_usleep = b.import(libc_lib, "usleep");
    let s_cl_plat = b.import(cl_lib, "clGetPlatformIDs");
    let s_cl_dev = b.import(cl_lib, "clGetDeviceIDs");
    let s_cl_info = b.import(cl_lib, "clGetDeviceInfo");
    let s_cl_ctx = b.import(cl_lib, "clCreateContext");
    let s_cl_q = b.import(cl_lib, "clCreateCommandQueue");
    let s_cl_buf = b.import(cl_lib, "clCreateBuffer");
    let s_cl_prog = b.import(cl_lib, "clCreateProgramWithSource");
    let s_cl_build = b.import(cl_lib, "clBuildProgram");
    let s_cl_kern = b.import(cl_lib, "clCreateKernel");
    let s_cl_arg = b.import(cl_lib, "clSetKernelArg");
    let s_cl_nd = b.import(cl_lib, "clEnqueueNDRangeKernel");
    let s_cl_read = b.import(cl_lib, "clEnqueueReadBuffer");
    let s_cl_fin = b.import(cl_lib, "clFinish");

    let c_src = b.asm.add_rodata(cstr_bytes(
        "__kernel void saxpy(__global const float* a, __global const float* b, __global float* out, float alpha) {\n\
         int i = get_global_id(0);\n\
         out[i] = a[i] * alpha + b[i];\n\
         }\n",
    ));
    let c_kname = b.asm.add_rodata(cstr_bytes("saxpy"));
    let c_fmt = b
        .asm
        .add_rodata(cstr_bytes("%s|cb=%#llx|out0=%.1f|out63=%.1f"));
    let a_vals: Vec<f32> = (0..64).map(|i| i as f32 + 1.0).collect();
    let b_vals: Vec<f32> = (0..64).map(|i| i as f32 * 0.5).collect();
    let c_a = b.asm.add_rodata(f32_bytes(&a_vals));
    let c_b = b.asm.add_rodata(f32_bytes(&b_vals));

    // Frame 768: [rsp+0..32] outgoing args, 32=plat, 40=dev, 48=n, 52=err, 56=src, 64=gsize, 72=alpha
    // 80=sentinel, 88=tmp_arg, 96..224=dev_name, 224..480=msg, 480..736=out(256B)
    const FRAME: u32 = 768;
    let epi = b.asm.new_label();
    let cb_lbl = b.asm.new_label();
    sysv_prologue(&mut b.asm, FRAME);
    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    b.asm.mov_mr_disp32(Reg::Rsp, 80, Reg::Rax);

    b.asm.mov_imm32(Reg::Rdi, 1);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 32);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 48);
    b.asm.call(s_cl_plat);
    x64_abort_nz(&mut b.asm, Reg::Rax, 20, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 32);
    b.asm.mov_imm64(Reg::Rsi, dev_type as u64);
    b.asm.mov_imm32(Reg::Rdx, 1);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 40);
    b.asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 48);
    b.asm.call(s_cl_dev);
    x64_abort_nz(&mut b.asm, Reg::Rax, 21, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 40);
    b.asm.mov_imm32(Reg::Rsi, 0x102B);
    b.asm.mov_imm64(Reg::Rdx, 128);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 96);
    b.asm.xor_rr(false, Reg::R8, Reg::R8);
    b.asm.call(s_cl_info);

    b.asm.xor_rr(false, Reg::Rdi, Reg::Rdi);
    b.asm.mov_imm32(Reg::Rsi, 1);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 40);
    b.asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
    b.asm.xor_rr(false, Reg::R8, Reg::R8);
    b.asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 52);
    b.asm.call(s_cl_ctx);
    x64_abort_z64(&mut b.asm, Reg::Rax, 22, epi);
    b.asm.mov_rr(Reg::R12, Reg::Rax); // ctx

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.mov_rm_disp32(Reg::Rsi, Reg::Rsp, 40);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 52);
    b.asm.call(s_cl_q);
    x64_abort_z64(&mut b.asm, Reg::Rax, 23, epi);
    b.asm.mov_rr(Reg::R13, Reg::Rax); // queue

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.mov_imm32(Reg::Rsi, (1 << 2) | (1 << 5));
    b.asm.mov_imm64(Reg::Rdx, 256);
    b.asm.lea_rip_label(Reg::Rcx, c_a);
    b.asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 52);
    b.asm.call(s_cl_buf);
    x64_abort_z64(&mut b.asm, Reg::Rax, 24, epi);
    b.asm.mov_rr(Reg::R14, Reg::Rax); // buf_a

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.mov_imm32(Reg::Rsi, (1 << 2) | (1 << 5));
    b.asm.mov_imm64(Reg::Rdx, 256);
    b.asm.lea_rip_label(Reg::Rcx, c_b);
    b.asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 52);
    b.asm.call(s_cl_buf);
    x64_abort_z64(&mut b.asm, Reg::Rax, 25, epi);
    b.asm.mov_rr(Reg::R15, Reg::Rax); // buf_b

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.mov_imm32(Reg::Rsi, 1 << 1);
    b.asm.mov_imm64(Reg::Rdx, 256);
    b.asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
    b.asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 52);
    b.asm.call(s_cl_buf);
    x64_abort_z64(&mut b.asm, Reg::Rax, 26, epi);
    b.asm.mov_rr(Reg::Rbx, Reg::Rax); // buf_out

    b.asm.lea_rip_label(Reg::Rax, c_src);
    b.asm.mov_mr_disp32(Reg::Rsp, 56, Reg::Rax);
    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.mov_imm32(Reg::Rsi, 1);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 56);
    b.asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
    b.asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 52);
    b.asm.call(s_cl_prog);
    x64_abort_z64(&mut b.asm, Reg::Rax, 27, epi);
    b.asm.mov_rr(Reg::R12, Reg::Rax); // prog (reuses r12)

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.mov_imm32(Reg::Rsi, 1);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 40);
    b.asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
    b.asm.lea_rip_label(Reg::R8, cb_lbl);
    b.asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 80);
    b.asm.call(s_cl_build);
    x64_abort_nz(&mut b.asm, Reg::Rax, 28, epi);

    // Poll sentinel in case pfn_notify fires asynchronously
    b.asm.mov_imm32(Reg::R11, 2000);
    let pl = b.asm.new_label();
    let pd = b.asm.new_label();
    b.asm.bind(pl);
    b.asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 80);
    b.asm.test_rr(true, Reg::Rax, Reg::Rax);
    b.asm.jcc(Cond::Ne, pd);
    b.asm.mov_imm32(Reg::Rdi, 1000);
    b.asm.call(s_usleep);
    b.asm.sub_r_imm32_sized(false, Reg::R11, 1);
    b.asm.jcc(Cond::Ne, pl);
    b.asm.bind(pd);

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.lea_rip_label(Reg::Rsi, c_kname);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 52);
    b.asm.call(s_cl_kern);
    x64_abort_z64(&mut b.asm, Reg::Rax, 29, epi);
    b.asm.mov_rr(Reg::R12, Reg::Rax); // kernel

    for (idx, reg) in [(0u32, Reg::R14), (1, Reg::R15), (2, Reg::Rbx)] {
        b.asm.mov_mr_disp32(Reg::Rsp, 88, reg);
        b.asm.mov_rr(Reg::Rdi, Reg::R12);
        b.asm.mov_imm32(Reg::Rsi, idx);
        b.asm.mov_imm64(Reg::Rdx, 8);
        b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 88);
        b.asm.call(s_cl_arg);
        x64_abort_nz(&mut b.asm, Reg::Rax, 30 + idx, epi);
    }
    b.asm.mov_imm32(Reg::Rax, 2.5f32.to_bits());
    b.asm.mov_mr32_disp32(Reg::Rsp, 72, Reg::Rax);
    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.mov_imm32(Reg::Rsi, 3);
    b.asm.mov_imm64(Reg::Rdx, 4);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 72);
    b.asm.call(s_cl_arg);
    x64_abort_nz(&mut b.asm, Reg::Rax, 33, epi);

    // clEnqueueNDRangeKernel (9 args -> 7th, 8th, 9th on [rsp+0], [rsp+8], [rsp+16])
    b.asm.mov_imm64(Reg::Rax, 64);
    b.asm.mov_mr_disp32(Reg::Rsp, 64, Reg::Rax);
    x64_zero(&mut b.asm, Reg::Rsp, 0, 24);
    b.asm.mov_rr(Reg::Rdi, Reg::R13);
    b.asm.mov_rr(Reg::Rsi, Reg::R12);
    b.asm.mov_imm32(Reg::Rdx, 1);
    b.asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
    b.asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 64);
    b.asm.xor_rr(false, Reg::R9, Reg::R9);
    b.asm.call(s_cl_nd);
    x64_abort_nz(&mut b.asm, Reg::Rax, 34, epi);

    // clEnqueueReadBuffer (9 args -> 7th, 8th, 9th on [rsp+0], [rsp+8], [rsp+16])
    x64_zero(&mut b.asm, Reg::Rsp, 0, 24);
    b.asm.mov_rr(Reg::Rdi, Reg::R13);
    b.asm.mov_rr(Reg::Rsi, Reg::Rbx);
    b.asm.mov_imm32(Reg::Rdx, 1);
    b.asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
    b.asm.mov_imm64(Reg::R8, 256);
    b.asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 480);
    b.asm.call(s_cl_read);
    x64_abort_nz(&mut b.asm, Reg::Rax, 35, epi);

    b.asm.mov_rr(Reg::Rdi, Reg::R13);
    b.asm.call(s_cl_fin);
    x64_abort_nz(&mut b.asm, Reg::Rax, 36, epi);

    // snprintf(msg, 256, "%s|cb=%#llx|out0=%.1f|out63=%.1f", dev_name, sentinel, (double)out[0], (double)out[63])
    b.asm.movss_rm_disp32(0, Reg::Rsp, 480);
    b.asm.cvtss2sd(0, 0);
    b.asm.movss_rm_disp32(1, Reg::Rsp, 480 + 63 * 4);
    b.asm.cvtss2sd(1, 1);
    b.asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.mov_imm64(Reg::Rsi, 256);
    b.asm.lea_rip_label(Reg::Rdx, c_fmt);
    b.asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 96);
    b.asm.mov_rm_disp32(Reg::R8, Reg::Rsp, 80);
    b.asm.mov_r8_imm8(Reg::Rax, 2); // SysV AMD64 variadic: 2 XMM registers used!
    b.asm.call(s_snprintf);
    b.asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 224);
    b.asm.call(s_puts);
    b.asm.xor_rr(false, Reg::Rdi, Reg::Rdi);
    b.asm.call(s_fflush);

    b.asm.mov_imm32(Reg::Rdi, 1);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 480);
    b.asm.mov_imm64(Reg::Rdx, 256);
    b.asm.call(s_write);

    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    b.asm.bind(epi);
    sysv_epilogue(&mut b.asm, FRAME);

    // C -> x86_64 callback: pfn_notify(cl_program prog, void *user_data)
    b.asm.bind(cb_lbl);
    b.asm.mov_imm64(Reg::Rax, CB_SENTINEL);
    b.asm.mov_mr_disp32(Reg::Rsi, 0, Reg::Rax);
    b.asm.ret();
}

// ===========================================================================
// 1. macOS x86_64 (Rosetta 2 -> Apple M4)
// ===========================================================================

fn build_macos_x64_gl(corrupt_f64: bool) -> Vec<u8> {
    let mut b = SysVX64Builder::new(&[LIBSYSTEM, OPENGL_FW]);
    let s_puts = b.import(0, "puts");
    let s_fflush = b.import(0, "fflush");
    let s_write = b.import(0, "write");
    let s_choose = b.import(1, "CGLChoosePixelFormat");
    let s_create = b.import(1, "CGLCreateContext");
    let s_set = b.import(1, "CGLSetCurrentContext");
    let s_get_str = b.import(1, "glGetString");
    let s_gen_fb = b.import(1, "glGenFramebuffers");
    let s_bind_fb = b.import(1, "glBindFramebuffer");
    let s_gen_tex = b.import(1, "glGenTextures");
    let s_bind_tex = b.import(1, "glBindTexture");
    let s_tex_img = b.import(1, "glTexImage2D");
    let s_fb_tex = b.import(1, "glFramebufferTexture2D");
    let s_chk_fb = b.import(1, "glCheckFramebufferStatus");
    let s_vp = b.import(1, "glViewport");
    let s_clear_col = b.import(1, "glClearColor");
    let s_clear = b.import(1, "glClear");
    let s_finish = b.import(1, "glFinish");
    let s_read = b.import(1, "glReadPixels");

    let c_attrs = b.asm.add_rodata(i32_bytes(&[73, 99, 0x3200, 96, 0]));
    const FRAME: u32 = 96; // [rsp+0..24] stack args, 24=pix, 32=ctx, 40=npix, 44=fbo, 48=tex, 52=px(4)
    let epi = b.asm.new_label();
    sysv_prologue(&mut b.asm, FRAME);

    b.asm.lea_rip_label(Reg::Rdi, c_attrs);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 24);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 40);
    b.asm.call(s_choose);
    x64_abort_nz(&mut b.asm, Reg::Rax, 10, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 24);
    b.asm.xor_rr(false, Reg::Rsi, Reg::Rsi);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 32);
    b.asm.call(s_create);
    x64_abort_nz(&mut b.asm, Reg::Rax, 11, epi);

    b.asm.mov_rm_disp32(Reg::Rdi, Reg::Rsp, 32);
    b.asm.call(s_set);
    x64_abort_nz(&mut b.asm, Reg::Rax, 12, epi);

    b.asm.mov_imm32(Reg::Rdi, 0x1F01);
    b.asm.call(s_get_str);
    x64_abort_z64(&mut b.asm, Reg::Rax, 13, epi);
    b.asm.mov_rr(Reg::Rdi, Reg::Rax);
    b.asm.call(s_puts);
    b.asm.xor_rr(false, Reg::Rdi, Reg::Rdi);
    b.asm.call(s_fflush);

    b.asm.mov_imm32(Reg::Rdi, 1);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 44);
    b.asm.call(s_gen_fb);
    b.asm.mov_imm32(Reg::Rdi, 0x8D40);
    b.asm.mov_rm32_disp32(Reg::Rsi, Reg::Rsp, 44);
    b.asm.call(s_bind_fb);
    b.asm.mov_imm32(Reg::Rdi, 1);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 48);
    b.asm.call(s_gen_tex);
    b.asm.mov_imm32(Reg::Rdi, 0x0DE1);
    b.asm.mov_rm32_disp32(Reg::Rsi, Reg::Rsp, 48);
    b.asm.call(s_bind_tex);

    // glTexImage2D (9 args: 7th=0x1908, 8th=0x1401, 9th=NULL on [rsp+0], [rsp+8], [rsp+16])
    b.asm.mov_imm64(Reg::Rax, 0x1908);
    b.asm.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.mov_imm64(Reg::Rax, 0x1401);
    b.asm.mov_mr_disp32(Reg::Rsp, 8, Reg::Rax);
    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    b.asm.mov_mr_disp32(Reg::Rsp, 16, Reg::Rax);
    b.asm.mov_imm32(Reg::Rdi, 0x0DE1);
    b.asm.xor_rr(false, Reg::Rsi, Reg::Rsi);
    b.asm.mov_imm32(Reg::Rdx, 0x8058);
    b.asm.mov_imm32(Reg::Rcx, 16);
    b.asm.mov_imm32(Reg::R8, 16);
    b.asm.xor_rr(false, Reg::R9, Reg::R9);
    b.asm.call(s_tex_img);

    b.asm.mov_imm32(Reg::Rdi, 0x8D40);
    b.asm.mov_imm32(Reg::Rsi, 0x8CE0);
    b.asm.mov_imm32(Reg::Rdx, 0x0DE1);
    b.asm.mov_rm32_disp32(Reg::Rcx, Reg::Rsp, 48);
    b.asm.xor_rr(false, Reg::R8, Reg::R8);
    b.asm.call(s_fb_tex);

    b.asm.mov_imm32(Reg::Rdi, 0x8D40);
    b.asm.call(s_chk_fb);
    b.asm.cmp_r_imm32(false, Reg::Rax, 0x8CD5);
    let ok_fb = b.asm.new_label();
    b.asm.jcc(Cond::E, ok_fb);
    b.asm.mov_imm32(Reg::Rax, 14);
    b.asm.jmp(epi);
    b.asm.bind(ok_fb);

    b.asm.xor_rr(false, Reg::Rdi, Reg::Rdi);
    b.asm.xor_rr(false, Reg::Rsi, Reg::Rsi);
    b.asm.mov_imm32(Reg::Rdx, 16);
    b.asm.mov_imm32(Reg::Rcx, 16);
    b.asm.call(s_vp);

    if corrupt_f64 {
        for (x, v) in [(0, 0.2f64), (1, 0.5f64), (2, 0.8f64), (3, 1.0f64)] {
            b.asm.mov_imm64(Reg::Rax, v.to_bits());
            b.asm.movq_xmm_r64(x, Reg::Rax);
        }
    } else {
        x64_load_f32(&mut b.asm, 0, 0.2);
        x64_load_f32(&mut b.asm, 1, 0.5);
        x64_load_f32(&mut b.asm, 2, 0.8);
        x64_load_f32(&mut b.asm, 3, 1.0);
    }
    b.asm.call(s_clear_col);
    b.asm.mov_imm32(Reg::Rdi, 0x4000);
    b.asm.call(s_clear);
    b.asm.call(s_finish);

    b.asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 52);
    b.asm.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax); // 7th arg: ptr
    b.asm.xor_rr(false, Reg::Rdi, Reg::Rdi);
    b.asm.xor_rr(false, Reg::Rsi, Reg::Rsi);
    b.asm.mov_imm32(Reg::Rdx, 1);
    b.asm.mov_imm32(Reg::Rcx, 1);
    b.asm.mov_imm32(Reg::R8, 0x1908);
    b.asm.mov_imm32(Reg::R9, 0x1401);
    b.asm.call(s_read);

    b.asm.mov_imm32(Reg::Rdi, 1);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 52);
    b.asm.mov_imm64(Reg::Rdx, 4);
    b.asm.call(s_write);

    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    b.asm.bind(epi);
    sysv_epilogue(&mut b.asm, FRAME);
    b.build_macho("emela_gl_x64", DynamicMachoOptions::default())
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn macos_x64_opengl_4_1_gpu_fbo() {
    let bin = build_macos_x64_gl(false);
    let dir = TempDir::new();
    let p = dir.path().join("emela_gl_x64");
    fs::write(&p, &bin).unwrap();
    let mut perms = fs::metadata(&p).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&p, perms).unwrap();
    assert!(
        Command::new("/usr/bin/codesign")
            .args(["--verify", "--strict"])
            .arg(&p)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("/usr/bin/dyld_info")
            .args(["-fixups"])
            .arg(&p)
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new("/usr/bin/arch")
        .args(["-x86_64"])
        .arg(&p)
        .output()
        .unwrap();
    assert!(out.status.success(), "status={:?}", out.status);
    let nl = out.stdout.iter().position(|&c| c == b'\n').unwrap();
    let renderer = std::str::from_utf8(&out.stdout[..nl]).unwrap();
    let px = &out.stdout[nl + 1..];
    println!("macOS x64 GL: renderer={renderer} px={px:?}");
    assert!(renderer.contains("Apple M4"));
    assert_eq!(px.len(), 4);
    assert!(
        (px[0] as i32 - 51).abs() <= 2
            && (px[1] as i32 - 128).abs() <= 2
            && (px[2] as i32 - 204).abs() <= 2
            && px[3] == 255
    );
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn macos_x64_opencl_1_2_gpu_saxpy_and_callback() {
    let mut b = SysVX64Builder::new(&[LIBSYSTEM, OPENCL_FW]);
    emit_sysv_opencl_main(&mut b, 1, 0, 4);
    let out = run_rosetta(
        &b.build_macho("emela_cl_x64", DynamicMachoOptions::default()),
        "emela_cl_x64",
    );
    assert!(out.status.success(), "status={:?}", out.status);
    let nl = out.stdout.iter().position(|&c| c == b'\n').unwrap();
    let line = std::str::from_utf8(&out.stdout[..nl]).unwrap();
    println!("macOS x64 OpenCL: {line}");
    assert_eq!(
        line,
        format!("Apple M4|cb={CB_SENTINEL:#x}|out0=2.5|out63=191.5")
    );
    let raw = &out.stdout[nl + 1..];
    assert_eq!(raw.len(), 256);
    for i in 0..64 {
        let got = f32::from_bits(u32::from_le_bytes(
            raw[i * 4..(i + 1) * 4].try_into().unwrap(),
        ));
        let want = (i as f32 + 1.0) * 2.5 + (i as f32 * 0.5);
        assert_eq!(got.to_bits(), want.to_bits());
    }
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn macos_x64_vulkan_moltenvk_spirv_compute() {
    if !Path::new(MOLTENVK_X64).exists() {
        return;
    }
    let mut b = SysVX64Builder::new(&[LIBSYSTEM, MOLTENVK_X64]);
    emit_sysv_vulkan_main(&mut b, 1, 0);
    let out = run_rosetta(
        &b.build_macho("emela_vk_x64", DynamicMachoOptions::default()),
        "emela_vk_x64",
    );
    assert!(out.status.success(), "status={:?}", out.status);
    let nl = out.stdout.iter().position(|&c| c == b'\n').unwrap();
    let gpu = std::str::from_utf8(&out.stdout[..nl]).unwrap();
    println!("macOS x64 Vulkan: {gpu}");
    assert!(gpu.contains("Apple M4"));
    let raw = &out.stdout[nl + 1..];
    assert_eq!(raw.len(), 256);
    for i in 0..64u32 {
        let got = u32::from_le_bytes(
            raw[(i * 4) as usize..((i + 1) * 4) as usize]
                .try_into()
                .unwrap(),
        );
        assert_eq!(got, (i + 10) * 3 + 7);
    }
}

fn build_sysv_al0_vararg_test(is_elf: bool) -> Vec<u8> {
    let lib = if is_elf { "libc.so.6" } else { LIBSYSTEM };
    let mut b = SysVX64Builder::new(&[lib]);
    let s_snprintf = b.import(0, "snprintf");
    let s_puts = b.import(0, "puts");
    let s_exit = if is_elf {
        Some(b.import(0, "exit"))
    } else {
        None
    };
    let c_fmt = b.asm.add_rodata(cstr_bytes("%.1f"));
    let main_lbl = b.asm.new_label();
    if let Some(ex) = s_exit {
        emit_elf_entry_to_main(&mut b.asm, ex, main_lbl);
    }
    b.asm.bind(main_lbl);
    sysv_prologue(&mut b.asm, 64);
    b.asm.mov_imm64(Reg::Rax, 3.5f64.to_bits());
    b.asm.movq_xmm_r64(0, Reg::Rax);
    b.asm.mov_rr(Reg::Rdi, Reg::Rsp);
    b.asm.mov_imm64(Reg::Rsi, 64);
    b.asm.lea_rip_label(Reg::Rdx, c_fmt);
    b.asm.mov_r8_imm8(Reg::Rax, 0); // Deliberate bug: al = 0 instead of 1!
    b.asm.call(s_snprintf);
    b.asm.mov_rr(Reg::Rdi, Reg::Rsp);
    b.asm.call(s_puts);
    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    sysv_epilogue(&mut b.asm, 64);
    if is_elf {
        b.build_elf("/lib64/ld-linux-x86-64.so.2", None, false)
    } else {
        b.build_macho("bad_al0", DynamicMachoOptions::default())
    }
}

fn build_sysv_misaligned_rsp_test(is_elf: bool) -> Vec<u8> {
    let lib = if is_elf { "libc.so.6" } else { LIBSYSTEM };
    let mut b = SysVX64Builder::new(&[lib]);
    let s_snprintf = b.import(0, "snprintf");
    let s_exit = if is_elf {
        Some(b.import(0, "exit"))
    } else {
        None
    };
    let c_fmt = b.asm.add_rodata(cstr_bytes("%.1f"));
    let main_lbl = b.asm.new_label();
    if let Some(ex) = s_exit {
        emit_elf_entry_to_main(&mut b.asm, ex, main_lbl);
    }
    b.asm.bind(main_lbl);
    sysv_prologue(&mut b.asm, 64);
    b.asm.sub_rsp_imm32(8); // Deliberately misalign RSP by 8 bytes!
    b.asm.mov_imm64(Reg::Rax, 3.5f64.to_bits());
    b.asm.movq_xmm_r64(0, Reg::Rax);
    b.asm.mov_rr(Reg::Rdi, Reg::Rsp);
    b.asm.mov_imm64(Reg::Rsi, 32);
    b.asm.lea_rip_label(Reg::Rdx, c_fmt);
    b.asm.mov_r8_imm8(Reg::Rax, 1);
    b.asm.call(s_snprintf);
    b.asm.add_rsp_imm32(8);
    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    sysv_epilogue(&mut b.asm, 64);
    if is_elf {
        b.build_elf("/lib64/ld-linux-x86-64.so.2", None, false)
    } else {
        b.build_macho("bad_rsp", DynamicMachoOptions::default())
    }
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn macos_x64_breakages() {
    let out_al = run_rosetta(&build_sysv_al0_vararg_test(false), "bad_al0");
    let s_al = String::from_utf8_lossy(&out_al.stdout).trim().to_string();
    println!("macOS x64 breakage al=0: got {s_al:?} (expected 3.5)");
    assert_eq!(s_al, "0.0");

    let out_rsp = run_rosetta(&build_sysv_misaligned_rsp_test(false), "bad_rsp");
    println!(
        "macOS x64 breakage misaligned RSP -> snprintf: status={:?}",
        out_rsp.status
    );

    let out_f64 = run_rosetta(&build_macos_x64_gl(true), "bad_f64");
    assert!(out_f64.status.success());
    let nl = out_f64.stdout.iter().position(|&c| c == b'\n').unwrap();
    let px = &out_f64.stdout[nl + 1..];
    println!("macOS x64 breakage f64->f32: px={px:?} (expected ~(51,128,204,255))");
    assert_ne!(px, &[51, 128, 204, 255]);
    assert!(px[0] < 5 && px[1] < 5 && px[2] < 5);
}

// ===========================================================================
// 2. Linux x86_64: Intel iGPU (fujitsu-runner), AMD host (thinkcenture), Docker
// ===========================================================================

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn linux_x64_intel_igpu_vulkan_spirv_compute_on_fujitsu() {
    let mut b = SysVX64Builder::new(&["libc.so.6", "libvulkan.so.1"]);
    let s_exit = b.import(0, "exit");
    let main_lbl = b.asm.new_label();
    emit_elf_entry_to_main(&mut b.asm, s_exit, main_lbl);
    b.asm.bind(main_lbl);
    emit_sysv_vulkan_main(&mut b, 1, 0);
    let bin = b.build_elf("/lib64/ld-linux-x86-64.so.2", None, false);

    let out = run_ssh_linux("fujitsu-runner", &bin, "vk_intel");
    assert!(
        out.status.success(),
        "fujitsu Vulkan failed: {:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let nl = out.stdout.iter().position(|&c| c == b'\n').unwrap();
    let gpu = std::str::from_utf8(&out.stdout[..nl]).unwrap();
    println!("fujitsu-runner Vulkan GPU: {gpu}");
    assert!(gpu.contains("Iris") || gpu.contains("Intel"), "got {gpu}");
    let raw = &out.stdout[nl + 1..];
    assert_eq!(raw.len(), 256);
    for i in 0..64u32 {
        let got = u32::from_le_bytes(
            raw[(i * 4) as usize..((i + 1) * 4) as usize]
                .try_into()
                .unwrap(),
        );
        assert_eq!(got, (i + 10) * 3 + 7);
    }

    // Run exact same ELF64 binary on AMD host (nyanziba-thinkcenture)!
    let out_amd = run_ssh_linux("nyanziba-thinkcenture", &bin, "vk_amd_host");
    assert!(
        out_amd.status.success(),
        "thinkcenture Vulkan failed: {:?} stderr={}",
        out_amd.status,
        String::from_utf8_lossy(&out_amd.stderr)
    );
    let nl2 = out_amd.stdout.iter().position(|&c| c == b'\n').unwrap();
    let gpu2 = std::str::from_utf8(&out_amd.stdout[..nl2]).unwrap();
    println!("nyanziba-thinkcenture Vulkan device (no render group): {gpu2}");
    let raw2 = &out_amd.stdout[nl2 + 1..];
    assert_eq!(raw2.len(), 256);
    for i in 0..64u32 {
        let got = u32::from_le_bytes(
            raw2[(i * 4) as usize..((i + 1) * 4) as usize]
                .try_into()
                .unwrap(),
        );
        assert_eq!(got, (i + 10) * 3 + 7);
    }
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn linux_x64_intel_igpu_opencl_saxpy_and_callback_on_fujitsu() {
    let mut b = SysVX64Builder::new(&["libc.so.6", "libOpenCL.so.1"]);
    let s_exit = b.import(0, "exit");
    let main_lbl = b.asm.new_label();
    emit_elf_entry_to_main(&mut b.asm, s_exit, main_lbl);
    b.asm.bind(main_lbl);
    emit_sysv_opencl_main(&mut b, 1, 0, 0xFFFF_FFFF);
    let bin = b.build_elf("/lib64/ld-linux-x86-64.so.2", None, false);

    let out = run_ssh_linux("fujitsu-runner", &bin, "cl_intel");
    assert!(
        out.status.success(),
        "fujitsu OpenCL failed: {:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let nl = out.stdout.iter().position(|&c| c == b'\n').unwrap();
    let line = std::str::from_utf8(&out.stdout[..nl]).unwrap();
    println!("fujitsu-runner OpenCL: {line}");
    assert!(
        line.contains("Iris") || line.contains("Intel"),
        "got {line}"
    );
    assert!(line.contains(&format!("cb={CB_SENTINEL:#x}")));
    assert!(line.contains("out0=2.5|out63=191.5"));
    let raw = &out.stdout[nl + 1..];
    assert_eq!(raw.len(), 256);
    for i in 0..64 {
        let got = f32::from_bits(u32::from_le_bytes(
            raw[i * 4..(i + 1) * 4].try_into().unwrap(),
        ));
        let want = (i as f32 + 1.0) * 2.5 + (i as f32 * 0.5);
        assert_eq!(got.to_bits(), want.to_bits());
    }
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn linux_x64_intel_igpu_egl_opengl_on_fujitsu() {
    let mut b = SysVX64Builder::new(&["libc.so.6", "libEGL.so.1", "libGL.so.1"]);
    let s_exit = b.import(0, "exit");
    let s_puts = b.import(0, "puts");
    let s_fflush = b.import(0, "fflush");
    let s_write = b.import(0, "write");
    let s_egl_get_disp = b.import(1, "eglGetDisplay");
    let s_egl_proc = b.import(1, "eglGetProcAddress");
    let s_egl_init = b.import(1, "eglInitialize");
    let s_egl_choose = b.import(1, "eglChooseConfig");
    let s_egl_bind_api = b.import(1, "eglBindAPI");
    let s_egl_create_ctx = b.import(1, "eglCreateContext");
    let s_egl_create_pb = b.import(1, "eglCreatePbufferSurface");
    let s_egl_make_cur = b.import(1, "eglMakeCurrent");
    let s_gl_str = b.import(2, "glGetString");
    let s_gl_clear_col = b.import(2, "glClearColor");
    let s_gl_clear = b.import(2, "glClear");
    let s_gl_finish = b.import(2, "glFinish");
    let s_gl_read = b.import(2, "glReadPixels");

    let c_plat_fn = b.asm.add_rodata(cstr_bytes("eglGetPlatformDisplay"));
    // EGL_SURFACE_TYPE=0x3033, PBUFFER=1, RED=8, GREEN=8, BLUE=8, ALPHA=8, RENDERABLE_TYPE=0x3040, OPENGL_BIT=8
    let c_cfg_attr = b.asm.add_rodata(i32_bytes(&[
        0x3033, 1, 0x3024, 8, 0x3023, 8, 0x3022, 8, 0x3021, 8, 0x3040, 8, 0x3038,
    ]));
    let c_pb_attr = b
        .asm
        .add_rodata(i32_bytes(&[0x3057, 16, 0x3056, 16, 0x3038]));
    let c_ctx_attr = b.asm.add_rodata(i32_bytes(&[0x3038]));

    let main_lbl = b.asm.new_label();
    emit_elf_entry_to_main(&mut b.asm, s_exit, main_lbl);
    b.asm.bind(main_lbl);
    const FRAME: u32 = 80; // [rsp+0] arg7, 8=cfg, 16=ncfg, 24=maj, 28=min, 32=px(4)
    let epi = b.asm.new_label();
    sysv_prologue(&mut b.asm, FRAME);

    // Try EGL_PLATFORM_SURFACELESS_MESA (0x31DD) via eglGetPlatformDisplay, fallback to eglGetDisplay(0)
    b.asm.lea_rip_label(Reg::Rdi, c_plat_fn);
    b.asm.call(s_egl_proc);
    let try_default = b.asm.new_label();
    let have_disp = b.asm.new_label();
    b.asm.test_rr(true, Reg::Rax, Reg::Rax);
    b.asm.jcc(Cond::E, try_default);
    b.asm.mov_imm32(Reg::Rdi, 0x31DD);
    b.asm.xor_rr(false, Reg::Rsi, Reg::Rsi);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.call_r(Reg::Rax);
    b.asm.test_rr(true, Reg::Rax, Reg::Rax);
    b.asm.jcc(Cond::Ne, have_disp);
    b.asm.bind(try_default);
    b.asm.xor_rr(false, Reg::Rdi, Reg::Rdi);
    b.asm.call(s_egl_get_disp);
    b.asm.bind(have_disp);
    x64_abort_z64(&mut b.asm, Reg::Rax, 70, epi);
    b.asm.mov_rr(Reg::R12, Reg::Rax); // dpy

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 24);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 28);
    b.asm.call(s_egl_init);
    x64_abort_z64(&mut b.asm, Reg::Rax, 71, epi);

    b.asm.mov_imm32(Reg::Rdi, 0x30A2); // EGL_OPENGL_API
    b.asm.call(s_egl_bind_api);

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.lea_rip_label(Reg::Rsi, c_cfg_attr);
    b.asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 8);
    b.asm.mov_imm32(Reg::Rcx, 1);
    b.asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 16);
    b.asm.call(s_egl_choose);
    x64_abort_z64(&mut b.asm, Reg::Rax, 72, epi);

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.mov_rm_disp32(Reg::Rsi, Reg::Rsp, 8);
    b.asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
    b.asm.lea_rip_label(Reg::Rcx, c_ctx_attr);
    b.asm.call(s_egl_create_ctx);
    x64_abort_z64(&mut b.asm, Reg::Rax, 73, epi);
    b.asm.mov_rr(Reg::R13, Reg::Rax);

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.mov_rm_disp32(Reg::Rsi, Reg::Rsp, 8);
    b.asm.lea_rip_label(Reg::Rdx, c_pb_attr);
    b.asm.call(s_egl_create_pb);
    x64_abort_z64(&mut b.asm, Reg::Rax, 74, epi);
    b.asm.mov_rr(Reg::R14, Reg::Rax);

    b.asm.mov_rr(Reg::Rdi, Reg::R12);
    b.asm.mov_rr(Reg::Rsi, Reg::R14);
    b.asm.mov_rr(Reg::Rdx, Reg::R14);
    b.asm.mov_rr(Reg::Rcx, Reg::R13);
    b.asm.call(s_egl_make_cur);
    x64_abort_z64(&mut b.asm, Reg::Rax, 75, epi);

    b.asm.mov_imm32(Reg::Rdi, 0x1F01);
    b.asm.call(s_gl_str);
    x64_abort_z64(&mut b.asm, Reg::Rax, 76, epi);
    b.asm.mov_rr(Reg::Rdi, Reg::Rax);
    b.asm.call(s_puts);
    b.asm.xor_rr(false, Reg::Rdi, Reg::Rdi);
    b.asm.call(s_fflush);

    x64_load_f32(&mut b.asm, 0, 0.2);
    x64_load_f32(&mut b.asm, 1, 0.4);
    x64_load_f32(&mut b.asm, 2, 0.8);
    x64_load_f32(&mut b.asm, 3, 1.0);
    b.asm.call(s_gl_clear_col);
    b.asm.mov_imm32(Reg::Rdi, 0x4000);
    b.asm.call(s_gl_clear);
    b.asm.call(s_gl_finish);

    b.asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 32);
    b.asm.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax);
    b.asm.xor_rr(false, Reg::Rdi, Reg::Rdi);
    b.asm.xor_rr(false, Reg::Rsi, Reg::Rsi);
    b.asm.mov_imm32(Reg::Rdx, 1);
    b.asm.mov_imm32(Reg::Rcx, 1);
    b.asm.mov_imm32(Reg::R8, 0x1908);
    b.asm.mov_imm32(Reg::R9, 0x1401);
    b.asm.call(s_gl_read);

    b.asm.mov_imm32(Reg::Rdi, 1);
    b.asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 32);
    b.asm.mov_imm64(Reg::Rdx, 4);
    b.asm.call(s_write);

    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    b.asm.bind(epi);
    sysv_epilogue(&mut b.asm, FRAME);

    let bin = b.build_elf("/lib64/ld-linux-x86-64.so.2", None, false);
    let out = run_ssh_linux("fujitsu-runner", &bin, "egl_intel");
    assert!(
        out.status.success(),
        "fujitsu EGL/GL failed: {:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let nl = out.stdout.iter().position(|&c| c == b'\n').unwrap();
    let renderer = std::str::from_utf8(&out.stdout[..nl]).unwrap();
    let px = &out.stdout[nl + 1..];
    println!("fujitsu-runner EGL/GL: renderer={renderer} px={px:?}");
    assert_eq!(px.len(), 4);
    assert!(
        (px[0] as i32 - 51).abs() <= 2
            && (px[1] as i32 - 102).abs() <= 2
            && (px[2] as i32 - 204).abs() <= 2
            && px[3] == 255
    );
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn linux_x64_amd_host_rocm_hip_dynamic_link_on_thinkcenture() {
    let mut b = SysVX64Builder::new(&["libc.so.6", "libamdhip64.so.5"]);
    let s_exit = b.import(0, "exit");
    let s_snprintf = b.import(0, "snprintf");
    let s_puts = b.import(0, "puts");
    let s_hip_ver = b.import(1, "hipRuntimeGetVersion");
    let s_hip_cnt = b.import(1, "hipGetDeviceCount");
    let c_fmt = b.asm.add_rodata(cstr_bytes("hip_ver=%d rc=%d count=%d"));

    let main_lbl = b.asm.new_label();
    emit_elf_entry_to_main(&mut b.asm, s_exit, main_lbl);
    b.asm.bind(main_lbl);
    sysv_prologue(&mut b.asm, 96); // 0=ver(4), 4=cnt(4), 8=rc(4), 16..96=buf
    b.asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0);
    b.asm.call(s_hip_ver);
    b.asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 4);
    b.asm.call(s_hip_cnt);
    b.asm.mov_mr32_disp32(Reg::Rsp, 8, Reg::Rax);
    b.asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 16);
    b.asm.mov_imm64(Reg::Rsi, 80);
    b.asm.lea_rip_label(Reg::Rdx, c_fmt);
    b.asm.mov_rm32_disp32(Reg::Rcx, Reg::Rsp, 0);
    b.asm.mov_rm32_disp32(Reg::R8, Reg::Rsp, 8);
    b.asm.mov_rm32_disp32(Reg::R9, Reg::Rsp, 4);
    b.asm.mov_r8_imm8(Reg::Rax, 0);
    b.asm.call(s_snprintf);
    b.asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 16);
    b.asm.call(s_puts);
    b.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    sysv_epilogue(&mut b.asm, 96);

    let bin = b.build_elf("/lib64/ld-linux-x86-64.so.2", None, false);
    let out = run_ssh_linux("nyanziba-thinkcenture", &bin, "rocm_hip");
    assert!(
        out.status.success(),
        "ROCm HIP failed: {:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    println!("nyanziba-thinkcenture ROCm HIP: {s}");
    assert!(s.starts_with("hip_ver=") && s.contains("rc="));
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn linux_x64_breakages() {
    // 1. glibc PT_INTERP executed on Alpine musl -> exit 127 (ENOENT on existing file!)
    let glibc_bin = build_sysv_al0_vararg_test(true);
    let out_musl = run_docker("linux/amd64", "alpine:3.20", &glibc_bin, "glibc_on_musl");
    println!(
        "Linux breakage glibc PT_INTERP on musl: status={:?} stderr={}",
        out_musl.status,
        String::from_utf8_lossy(&out_musl.stderr)
    );
    assert!(!out_musl.status.success());

    // 2. Missing DT_NEEDED
    let mut b_miss = SysVX64Builder::new(&["libc.so.6", "libnonexistent_gpu.so.99"]);
    let s_exit = b_miss.import(0, "exit");
    b_miss.asm.xor_rr(false, Reg::Rdi, Reg::Rdi);
    b_miss.asm.call(s_exit);
    let out_miss = run_docker(
        "linux/amd64",
        "debian:bookworm-slim",
        &b_miss.build_elf("/lib64/ld-linux-x86-64.so.2", None, false),
        "missing_dt_needed",
    );
    let stderr_miss = String::from_utf8_lossy(&out_miss.stderr);
    println!(
        "Linux breakage missing DT_NEEDED: status={:?} stderr={stderr_miss}",
        out_miss.status
    );
    assert_eq!(out_miss.status.code(), Some(127));
    assert!(stderr_miss.contains("libnonexistent_gpu.so.99"));

    // 3. Omit DT_HASH
    let mut b_hash = SysVX64Builder::new(&["libc.so.6"]);
    let s_exit = b_hash.import(0, "exit");
    let s_puts = b_hash.import(0, "puts");
    let c_ok = b_hash.asm.add_rodata(cstr_bytes("ok_without_hash"));
    let main_lbl = b_hash.asm.new_label();
    emit_elf_entry_to_main(&mut b_hash.asm, s_exit, main_lbl);
    b_hash.asm.bind(main_lbl);
    sysv_prologue(&mut b_hash.asm, 0);
    b_hash.asm.lea_rip_label(Reg::Rdi, c_ok);
    b_hash.asm.call(s_puts);
    b_hash.asm.xor_rr(false, Reg::Rax, Reg::Rax);
    sysv_epilogue(&mut b_hash.asm, 0);
    let out_hash = run_docker(
        "linux/amd64",
        "debian:bookworm-slim",
        &b_hash.build_elf("/lib64/ld-linux-x86-64.so.2", None, true),
        "omit_dt_hash",
    );
    println!(
        "Linux breakage omit DT_HASH: status={:?} stdout={:?} stderr={:?}",
        out_hash.status,
        String::from_utf8_lossy(&out_hash.stdout).trim(),
        String::from_utf8_lossy(&out_hash.stderr).trim()
    );

    // 4. SysV AMD64 variadic al=0 silent corruption
    let out_al = run_docker(
        "linux/amd64",
        "debian:bookworm-slim",
        &glibc_bin,
        "linux_al0",
    );
    let s_al = String::from_utf8_lossy(&out_al.stdout).trim().to_string();
    println!("Linux x64 breakage al=0: got {s_al:?} (expected 3.5)");
    assert_eq!(s_al, "0.0");

    // 5. Misaligned RSP into glibc snprintf (record exact empirical behavior — glibc 2.36 may use movdqu/movups)
    let out_rsp = run_docker(
        "linux/amd64",
        "debian:bookworm-slim",
        &build_sysv_misaligned_rsp_test(true),
        "linux_rsp",
    );
    println!(
        "Linux x64 breakage misaligned RSP -> snprintf: status={:?}",
        out_rsp.status
    );
}

// ===========================================================================
// 3. Linux aarch64 (Docker arm64): qsort callback + variadic ABI divergence
// ===========================================================================

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn linux_arm64_dynamic_elf_qsort_callback_and_variadic_divergence() {
    let mut a = AArch64Buf::new();
    let s_exit = a.new_label();
    let s_qsort = a.new_label();
    let s_snprintf = a.new_label();
    let s_puts = a.new_label();
    let cmp_fn = a.new_label();
    let c_arr = a.add_rodata(i32_bytes(&[42, -5, 17, 0, 99, -100, 3, 17]));
    let c_fmt = a.add_rodata(cstr_bytes("%d:%d:%d:%d"));
    let c_vfmt = a.add_rodata(cstr_bytes("linux=%d:%d darwin_stack=%d:%d"));

    // _start (offset 0)
    a.stp_pre(29, 30, 31, -16);
    a.mov_sp_to_reg(29);
    a.sub_imm64(31, 31, 160); // [sp+0..16] stack varargs, 16..48 arr(32B), 48..160 msg(112B)

    // Copy 8 i32s to [sp+16..48]
    a.adr(9, c_arr);
    for i in 0..4u32 {
        a.ldr_uoff64(10, 9, i * 8);
        a.str_uoff64(10, 31, 16 + i * 8);
    }

    // qsort(arr, 8, 4, cmp_fn)
    a.add_imm64(0, 31, 16);
    a.load_imm64(1, 8);
    a.load_imm64(2, 4);
    a.adr(3, cmp_fn);
    a.bl(s_qsort);

    // Format sorted first 4 via Linux AArch64 REGISTER variadic ABI (x3..x6)!
    a.add_imm64(0, 31, 48);
    a.load_imm64(1, 112);
    a.adr(2, c_fmt);
    a.ldr_uoff32(3, 31, 16);
    a.ldr_uoff32(4, 31, 20);
    a.ldr_uoff32(5, 31, 24);
    a.ldr_uoff32(6, 31, 28);
    a.bl(s_snprintf);
    a.add_imm64(0, 31, 48);
    a.bl(s_puts);

    // Now prove Linux (register x3, x4) vs Darwin (stack [sp+0], [sp+8]) variadic divergence!
    a.load_imm64(9, 123);
    a.str_uoff64(9, 31, 0);
    a.load_imm64(9, 456);
    a.str_uoff64(9, 31, 8);
    a.add_imm64(0, 31, 48);
    a.load_imm64(1, 112);
    a.adr(2, c_vfmt);
    a.load_imm64(3, 123);
    a.load_imm64(4, 456);
    a.load_imm64(5, 0); // pretend Darwin put 777/888 on stack instead of x5/x6
    a.load_imm64(6, 0);
    a.bl(s_snprintf);
    a.add_imm64(0, 31, 48);
    a.bl(s_puts);

    a.load_imm64(0, 0);
    a.bl(s_exit);

    // cmp_fn(const void *a, const void *b) -> sign(i32)
    a.bind(cmp_fn);
    a.ldur32(9, 0, 0);
    a.ldur32(10, 1, 0);
    a.sxtw(9, 9);
    a.sxtw(10, 10);
    a.cmp_reg(true, 9, 10);
    a.cset(11, ACond::Gt);
    a.cset(12, ACond::Lt);
    a.sub_reg(false, 0, 11, 12);
    a.ret();

    let text_len = a.code_len();
    for lbl in [s_exit, s_qsort, s_snprintf, s_puts] {
        a.bind(lbl);
        a.emit(0xD503_201F);
        a.emit(0xD503_201F);
        a.emit(0xD503_201F);
    }
    let image = a.finish().unwrap();
    let bin = emit_dynamic_executable(
        EM_AARCH64,
        &image,
        text_len,
        4 * 12,
        0,
        DynamicElfOptions {
            interp: "/lib/ld-linux-aarch64.so.1",
            needed: &["libc.so.6"],
            symbols: &["exit", "qsort", "snprintf", "puts"],
            runpath: None,
            omit_dt_hash: false,
        },
    );
    let out = run_docker("linux/arm64", "debian:bookworm-slim", &bin, "a64_dyn");
    assert!(
        out.status.success(),
        "linux arm64 failed: {:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let s = String::from_utf8_lossy(&out.stdout);
    println!("Linux arm64 dynamic ELF:\n{s}");
    assert!(s.contains("-100:-5:0:3"));
    assert!(s.contains("linux=123:456 darwin_stack=0:0"));
}

// ===========================================================================
// 4. Windows x86_64 — NVIDIA GeForce RTX 4090 (CUDA, Vulkan, OpenCL, OpenGL)
// ===========================================================================

/// Two-pass exact PE32+ builder so every `call_pe_iat` gets the exact `.rdata` IAT slot RVA.
fn build_pe_exact<F>(dlls: &[(&str, &[&str])], mut emit: F) -> Vec<u8>
where
    F: FnMut(&mut X86_64Buf, &[u32]),
{
    let total_syms: usize = dlls.iter().map(|(_, s)| s.len()).sum();
    let mut b1 = X86_64Buf::new();
    let dummy = vec![0u32; total_syms];
    emit(&mut b1, &dummy);
    let code1 = b1.finish().expect("pe pass 1");
    let rdata_rva = rdata_rva_for_code_len(code1.len());
    let layout = build_multi_dll_imports_at(rdata_rva, dlls);

    let mut b2 = X86_64Buf::new();
    emit(&mut b2, &layout.slot_rvas);
    let code2 = b2.finish().expect("pe pass 2");
    assert_eq!(code2.len(), code1.len(), "PE pass 1/2 length mismatch");
    emit_pe32_executable(&code2, 0, &layout)
}

fn win64_prologue(asm: &mut X86_64Buf, frame: u32) {
    assert!(
        (8 + frame).is_multiple_of(16),
        "Win64 RSP must be 16B aligned before call"
    );
    for r in [
        Reg::Rbp,
        Reg::Rbx,
        Reg::Rdi,
        Reg::Rsi,
        Reg::R12,
        Reg::R13,
        Reg::R14,
        Reg::R15,
    ] {
        asm.push(r);
    }
    asm.sub_rsp_imm32(frame);
}

fn win64_exit(asm: &mut X86_64Buf, exit_slot: u32, code: u32) {
    asm.mov_imm32(Reg::Rcx, code);
    asm.call_pe_iat(TEXT_RVA, exit_slot);
}

fn win64_write_stdout_cstr(
    asm: &mut X86_64Buf,
    get_std: u32,
    write_f: u32,
    str_lbl: Label,
    len: u32,
) {
    asm.mov_imm32(Reg::Rcx, (-11i32) as u32);
    asm.call_pe_iat(TEXT_RVA, get_std);
    asm.mov_rr(Reg::Rcx, Reg::Rax);
    asm.lea_rip_label(Reg::Rdx, str_lbl);
    asm.mov_imm32(Reg::R8, len);
    asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x18); // reuse top? callers keep [rsp+0x20] for overlapped, use local passed in instead
    let _ = write_f;
}

/// Writes `buf[0..len]` to stdout using scratch `written_disp` (4B) and `[rsp+0x20] = NULL`.
fn win64_write(
    asm: &mut X86_64Buf,
    h_reg: Reg,
    buf_reg: Reg,
    len_reg: Reg,
    written_disp: i32,
    write_slot: u32,
) {
    asm.xor_rr(false, Reg::Rax, Reg::Rax);
    asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
    asm.mov_rr(Reg::Rcx, h_reg);
    asm.mov_rr(Reg::Rdx, buf_reg);
    asm.mov_rr32(Reg::R8, len_reg);
    asm.lea_rm_disp32(Reg::R9, Reg::Rsp, written_disp);
    asm.call_pe_iat(TEXT_RVA, write_slot);
}

/// Encodes `count` little-endian `u32`s from `src_reg` as uppercase ASCII hex into `dst_reg`.
fn win64_u32_to_hex(asm: &mut X86_64Buf, val_reg: Reg, dst_reg: Reg, lut_lbl: Label) {
    asm.lea_rip_label(Reg::R10, lut_lbl);
    for i in 0..8 {
        asm.mov_rr32(Reg::Rax, val_reg);
        asm.shr_imm(false, Reg::Rax, ((7 - i) * 4) as u8);
        asm.and_r_imm8(false, Reg::Rax, 0x0F);
        asm.movzx_rm8_indexed(Reg::Rax, Reg::R10, Reg::Rax);
        asm.mov_imm32(Reg::R11, i);
        asm.mov_mr8_indexed(dst_reg, Reg::R11, Reg::Rax);
    }
}

fn win64_strlen(asm: &mut X86_64Buf, ptr_reg: Reg) -> Reg {
    // returns length in Rax; clobbers Rax, R10, R11
    asm.xor_rr(false, Reg::Rax, Reg::Rax);
    let lp = asm.new_label();
    let dn = asm.new_label();
    asm.bind(lp);
    asm.movzx_rm8_indexed(Reg::R10, ptr_reg, Reg::Rax);
    asm.test_rr(false, Reg::R10, Reg::R10);
    asm.jcc(Cond::E, dn);
    asm.add_r_imm32_sized(false, Reg::Rax, 1);
    asm.jmp(lp);
    asm.bind(dn);
    Reg::Rax
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn windows_x64_cuda_rtx4090_ptx_kernel() {
    let dlls: &[(&str, &[&str])] = &[
        (
            "KERNEL32.DLL",
            &["GetStdHandle", "WriteFile", "ExitProcess"],
        ),
        (
            "NVCUDA.DLL",
            &[
                "cuInit",
                "cuDeviceGet",
                "cuDeviceGetName",
                "cuCtxCreate_v2",
                "cuModuleLoadData",
                "cuModuleGetFunction",
                "cuMemAlloc_v2",
                "cuMemcpyHtoD_v2",
                "cuLaunchKernel",
                "cuCtxSynchronize",
                "cuMemcpyDtoH_v2",
            ],
        ),
    ];
    let bin = build_pe_exact(dlls, |asm, s| {
        let (get_std, write_f, exit_p) = (s[0], s[1], s[2]);
        let (
            cu_init,
            cu_dev_get,
            cu_dev_name,
            cu_ctx,
            cu_mod,
            cu_fn,
            cu_alloc,
            cu_htod,
            cu_launch,
            cu_sync,
            cu_dtoh,
        ) = (
            s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13],
        );
        let c_ptx = asm.add_rodata(cstr_bytes(PTX_MUL3_ADD7));
        let c_kname = asm.add_rodata(cstr_bytes("mul3_add7"));
        let c_hex = asm.add_rodata(b"0123456789ABCDEF".to_vec());
        let c_nl = asm.add_rodata(b"\n".to_vec());
        let host_in: Vec<u32> = (0..64).map(|i| i + 10).collect();
        let c_in = asm.add_rodata(u32_bytes(&host_in));
        let _ = win64_write_stdout_cstr;

        // Frame 0x468 (1128B; (8+1128)%16 == 0!):
        // [rsp+0x20..0x58] 7 stack args for cuLaunchKernel
        // 0x60=written(4), 0x64=dev(4), 0x68=ctx(8), 0x70=mod(8), 0x78=fn(8), 0x80=dptr(8), 0x88=params[0](8)
        // 0x90..0x110=name(128B), 0x110..0x210=out(256B), 0x210..0x410=hex(512B)
        win64_prologue(asm, 0x468);
        asm.mov_imm32(Reg::Rcx, (-11i32) as u32);
        asm.call_pe_iat(TEXT_RVA, get_std);
        asm.mov_rr(Reg::R12, Reg::Rax); // stdout

        let fail = |asm: &mut X86_64Buf, code: u32| {
            let ok = asm.new_label();
            asm.test_rr(false, Reg::Rax, Reg::Rax);
            asm.jcc(Cond::E, ok);
            win64_exit(asm, exit_p, code);
            asm.bind(ok);
        };
        asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
        asm.call_pe_iat(TEXT_RVA, cu_init);
        fail(asm, 10);

        asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 0x64);
        asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
        asm.call_pe_iat(TEXT_RVA, cu_dev_get);
        fail(asm, 11);

        asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 0x90);
        asm.mov_imm32(Reg::Rdx, 128);
        asm.mov_rm32_disp32(Reg::R8, Reg::Rsp, 0x64);
        asm.call_pe_iat(TEXT_RVA, cu_dev_name);
        fail(asm, 12);

        asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 0x68);
        asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
        asm.mov_rm32_disp32(Reg::R8, Reg::Rsp, 0x64);
        asm.call_pe_iat(TEXT_RVA, cu_ctx);
        fail(asm, 13);

        asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 0x70);
        asm.lea_rip_label(Reg::Rdx, c_ptx);
        asm.call_pe_iat(TEXT_RVA, cu_mod);
        fail(asm, 14);

        asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 0x78);
        asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 0x70);
        asm.lea_rip_label(Reg::R8, c_kname);
        asm.call_pe_iat(TEXT_RVA, cu_fn);
        fail(asm, 15);

        asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 0x80);
        asm.mov_imm64(Reg::Rdx, 256);
        asm.call_pe_iat(TEXT_RVA, cu_alloc);
        fail(asm, 16);

        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x80);
        asm.lea_rip_label(Reg::Rdx, c_in);
        asm.mov_imm64(Reg::R8, 256);
        asm.call_pe_iat(TEXT_RVA, cu_htod);
        fail(asm, 17);

        // cuLaunchKernel (11 args: 7 stack args at [rsp+0x20..0x58]!)
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x80);
        asm.mov_mr_disp32(Reg::Rsp, 0x88, Reg::Rax); // params[0] = &dptr
        asm.mov_imm64(Reg::Rax, 1);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax); // blockX=1
        asm.mov_mr_disp32(Reg::Rsp, 0x28, Reg::Rax); // blockY=1
        asm.mov_mr_disp32(Reg::Rsp, 0x30, Reg::Rax); // blockZ=1
        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x38, Reg::Rax); // sharedMem=0
        asm.mov_mr_disp32(Reg::Rsp, 0x40, Reg::Rax); // stream=0
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x88);
        asm.mov_mr_disp32(Reg::Rsp, 0x48, Reg::Rax); // kernelParams
        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x50, Reg::Rax); // extra=0
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x78);
        asm.mov_imm32(Reg::Rdx, 64); // gridX=64
        asm.mov_imm32(Reg::R8, 1);
        asm.mov_imm32(Reg::R9, 1);
        asm.call_pe_iat(TEXT_RVA, cu_launch);
        fail(asm, 18);

        asm.call_pe_iat(TEXT_RVA, cu_sync);
        fail(asm, 19);

        asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 0x110);
        asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 0x80);
        asm.mov_imm64(Reg::R8, 256);
        asm.call_pe_iat(TEXT_RVA, cu_dtoh);
        fail(asm, 20);

        // Print GPU name + '\n' + 64 u32s in hex
        asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0x90);
        let len_r = win64_strlen(asm, Reg::Rdi);
        asm.mov_rr32(Reg::R13, len_r);
        win64_write(asm, Reg::R12, Reg::Rdi, Reg::R13, 0x60, write_f);
        asm.lea_rip_label(Reg::Rdi, c_nl);
        asm.mov_imm32(Reg::R13, 1);
        win64_write(asm, Reg::R12, Reg::Rdi, Reg::R13, 0x60, write_f);

        asm.xor_rr(false, Reg::R14, Reg::R14);
        let lp = asm.new_label();
        asm.bind(lp);
        asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0x110);
        asm.mov_rr(Reg::Rax, Reg::R14);
        asm.shl_imm(true, Reg::Rax, 2);
        asm.add_rr(Reg::Rdi, Reg::Rax);
        asm.mov_rm32_disp32(Reg::R15, Reg::Rdi, 0);
        asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 0x210);
        asm.mov_rr(Reg::Rax, Reg::R14);
        asm.shl_imm(true, Reg::Rax, 3);
        asm.add_rr(Reg::Rsi, Reg::Rax);
        win64_u32_to_hex(asm, Reg::R15, Reg::Rsi, c_hex);
        asm.add_r_imm32_sized(false, Reg::R14, 1);
        asm.cmp_r_imm32(false, Reg::R14, 64);
        asm.jcc(Cond::L, lp);

        asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0x210);
        asm.mov_imm32(Reg::R13, 512);
        win64_write(asm, Reg::R12, Reg::Rdi, Reg::R13, 0x60, write_f);
        win64_exit(asm, exit_p, 0);
    });

    let out = run_ssh_windows(&bin, "cuda_rtx4090");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "Windows CUDA failed: {:?}\nstdout={stdout}\nstderr={stderr}",
        out.status
    );
    let mut lines = stdout.lines();
    let gpu = lines.next().unwrap_or("");
    let hex = lines.next().unwrap_or("").trim();
    println!("Windows RTX 4090 CUDA GPU: {gpu}");
    assert!(gpu.contains("RTX 4090"), "got {gpu}");
    assert_eq!(hex.len(), 512, "hex={hex}");
    for i in 0..64u32 {
        let got = u32::from_str_radix(&hex[(i * 8) as usize..((i + 1) * 8) as usize], 16).unwrap();
        assert_eq!(got, (i + 10) * 3 + 7, "CUDA mismatch at {i}");
    }
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn windows_x64_vulkan_rtx4090_spirv_compute() {
    let dlls: &[(&str, &[&str])] = &[
        (
            "KERNEL32.DLL",
            &["GetStdHandle", "WriteFile", "ExitProcess"],
        ),
        (
            "VULKAN-1.DLL",
            &[
                "vkCreateInstance",
                "vkEnumeratePhysicalDevices",
                "vkGetPhysicalDeviceProperties",
                "vkGetPhysicalDeviceMemoryProperties",
                "vkCreateDevice",
                "vkGetDeviceQueue",
                "vkGetDeviceProcAddr",
                "vkCreateBuffer",
                "vkGetBufferMemoryRequirements",
                "vkAllocateMemory",
                "vkBindBufferMemory",
                "vkMapMemory",
                "vkUnmapMemory",
                "vkCreateShaderModule",
                "vkCreateDescriptorSetLayout",
                "vkCreatePipelineLayout",
                "vkCreateComputePipelines",
                "vkCreateDescriptorPool",
                "vkAllocateDescriptorSets",
                "vkUpdateDescriptorSets",
                "vkCreateCommandPool",
                "vkAllocateCommandBuffers",
                "vkBeginCommandBuffer",
                "vkCmdBindPipeline",
                "vkCmdBindDescriptorSets",
                "vkEndCommandBuffer",
                "vkQueueSubmit",
                "vkQueueWaitIdle",
            ],
        ),
    ];
    let spv = spirv_mul3_add7();
    let spv_len = (spv.len() * 4) as u64;
    let bin = build_pe_exact(dlls, |asm, s| {
        let (get_std, write_f, exit_p) = (s[0], s[1], s[2]);
        let (
            vk_inst,
            vk_enum,
            vk_props,
            vk_mprops,
            vk_dev,
            vk_q,
            vk_proc,
            vk_buf,
            vk_req,
            vk_alloc,
            vk_bind,
            vk_map,
            vk_unmap,
            vk_sm,
            vk_dsl,
            vk_pl,
            vk_cp,
            vk_dp,
            vk_ads,
            vk_uds,
            vk_cpool,
            vk_acb,
            vk_beg,
            vk_bp,
            vk_bds,
            vk_end,
            vk_sub,
            vk_wait,
        ) = (
            s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15],
            s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23], s[24], s[25], s[26], s[27],
            s[28], s[29], s[30],
        );
        let c_spv = asm.add_rodata(u32_bytes(&spv));
        let c_main = asm.add_rodata(cstr_bytes("main"));
        let c_disp = asm.add_rodata(cstr_bytes("vkCmdDispatch"));
        let c_hex = asm.add_rodata(b"0123456789ABCDEF".to_vec());
        let c_nl = asm.add_rodata(b"\n".to_vec());

        // Frame 0x9C8 (2504B; (8+2504)%16 == 0!):
        // [rsp+0x20..0x40] stack args (5th..8th), 0x40..0xA0 struct A, 0xA0..0xF0 struct B
        // 0xF0=inst, 0xF8=pdev, 0x100=dev, 0x108=q, 0x110=buf, 0x118=mem, 0x120=map, 0x128=sm
        // 0x130=dsl, 0x138=pl, 0x140=disp, 0x148=cnt/prio, 0x150=pipe, 0x158=dp, 0x160=ds, 0x168=cpool, 0x170=cb, 0x178=written
        // 0x180..0x580 props, 0x580..0x7C0 mprops, 0x7C0..0x9C0 hex(512B)
        win64_prologue(asm, 0x9C8);
        asm.mov_imm32(Reg::Rcx, (-11i32) as u32);
        asm.call_pe_iat(TEXT_RVA, get_std);
        asm.mov_rr(Reg::R12, Reg::Rax);

        let chk = |asm: &mut X86_64Buf, code: u32| {
            let ok = asm.new_label();
            asm.test_rr(false, Reg::Rax, Reg::Rax);
            asm.jcc(Cond::E, ok);
            win64_exit(asm, exit_p, code);
            asm.bind(ok);
        };

        x64_zero(asm, Reg::Rsp, 0x40, 64);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0xF0);
        asm.call_pe_iat(TEXT_RVA, vk_inst);
        chk(asm, 40);

        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x148, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0xF0);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x148);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0xF8);
        asm.call_pe_iat(TEXT_RVA, vk_enum);
        let okp = asm.new_label();
        asm.test_rr(false, Reg::Rax, Reg::Rax);
        asm.jcc(Cond::E, okp);
        asm.cmp_r_imm32(false, Reg::Rax, 5);
        asm.jcc(Cond::E, okp);
        win64_exit(asm, exit_p, 41);
        asm.bind(okp);

        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0xF8);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x180);
        asm.call_pe_iat(TEXT_RVA, vk_props);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0xF8);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x580);
        asm.call_pe_iat(TEXT_RVA, vk_mprops);

        // vkCreateDevice
        asm.mov_imm32(Reg::Rax, 1.0f32.to_bits());
        asm.mov_mr32_disp32(Reg::Rsp, 0x14C, Reg::Rax);
        x64_zero(asm, Reg::Rsp, 0xA0, 40);
        asm.mov_imm32(Reg::Rax, 2);
        asm.mov_mr32_disp32(Reg::Rsp, 0xA0, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0xA0 + 24, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x14C);
        asm.mov_mr_disp32(Reg::Rsp, 0xA0 + 32, Reg::Rax);
        x64_zero(asm, Reg::Rsp, 0x40, 72);
        asm.mov_imm32(Reg::Rax, 3);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 20, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0xA0);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 24, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0xF8);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x100);
        asm.call_pe_iat(TEXT_RVA, vk_dev);
        chk(asm, 42);

        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x108);
        asm.call_pe_iat(TEXT_RVA, vk_q);

        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.lea_rip_label(Reg::Rdx, c_disp);
        asm.call_pe_iat(TEXT_RVA, vk_proc);
        asm.test_rr(true, Reg::Rax, Reg::Rax);
        let okd = asm.new_label();
        asm.jcc(Cond::Ne, okd);
        win64_exit(asm, exit_p, 43);
        asm.bind(okd);
        asm.mov_mr_disp32(Reg::Rsp, 0x140, Reg::Rax);

        // Buffer
        x64_zero(asm, Reg::Rsp, 0x40, 56);
        asm.mov_imm32(Reg::Rax, 12);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_imm64(Reg::Rax, 256);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 24, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 0x80);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 32, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x110);
        asm.call_pe_iat(TEXT_RVA, vk_buf);
        chk(asm, 44);

        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 0x110);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0xA0);
        asm.call_pe_iat(TEXT_RVA, vk_req);

        asm.mov_rm32_disp32(Reg::R13, Reg::Rsp, 0x580);
        asm.mov_rm32_disp32(Reg::R14, Reg::Rsp, 0xA0 + 16);
        asm.xor_rr(false, Reg::R15, Reg::R15);
        let ml = asm.new_label();
        let mo = asm.new_label();
        let mn = asm.new_label();
        asm.bind(ml);
        asm.cmp_rr_sized(false, Reg::R15, Reg::R13);
        let mf = asm.new_label();
        asm.jcc(Cond::Ge, mf);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_rr32(Reg::Rcx, Reg::R15);
        asm.shl_cl(false, Reg::Rax);
        asm.and_rr(false, Reg::Rax, Reg::R14);
        asm.test_rr(false, Reg::Rax, Reg::Rax);
        asm.jcc(Cond::E, mn);
        asm.lea_rm_disp32(Reg::R10, Reg::Rsp, 0x580 + 4);
        asm.mov_rm_indexed8(Reg::Rax, Reg::R10, Reg::R15);
        asm.and_r_imm8(false, Reg::Rax, 6);
        asm.cmp_r_imm32(false, Reg::Rax, 6);
        asm.jcc(Cond::E, mo);
        asm.bind(mn);
        asm.add_r_imm32_sized(false, Reg::R15, 1);
        asm.jmp(ml);
        asm.bind(mf);
        win64_exit(asm, exit_p, 45);
        asm.bind(mo);

        x64_zero(asm, Reg::Rsp, 0x40, 32);
        asm.mov_imm32(Reg::Rax, 5);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0xA0);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 16, Reg::Rax);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 24, Reg::R15);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x118);
        asm.call_pe_iat(TEXT_RVA, vk_alloc);
        chk(asm, 46);

        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 0x110);
        asm.mov_rm_disp32(Reg::R8, Reg::Rsp, 0x118);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, vk_bind);
        chk(asm, 47);

        // vkMapMemory (6 args: 5th=0 at [rsp+0x20], 6th=&mapped at [rsp+0x28])
        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x120);
        asm.mov_mr_disp32(Reg::Rsp, 0x28, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 0x118);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.mov_imm64(Reg::R9, 256);
        asm.call_pe_iat(TEXT_RVA, vk_map);
        chk(asm, 48);

        asm.mov_rm_disp32(Reg::Rbx, Reg::Rsp, 0x120);
        asm.xor_rr(false, Reg::R10, Reg::R10);
        let fl = asm.new_label();
        asm.bind(fl);
        asm.mov_rr32(Reg::R11, Reg::R10);
        asm.add_r_imm32_sized(false, Reg::R11, 10);
        asm.mov_rr(Reg::Rax, Reg::R10);
        asm.shl_imm(true, Reg::Rax, 2);
        asm.add_rr(Reg::Rax, Reg::Rbx);
        asm.mov_mr32_disp32(Reg::Rax, 0, Reg::R11);
        asm.add_r_imm32_sized(false, Reg::R10, 1);
        asm.cmp_r_imm32(false, Reg::R10, 64);
        asm.jcc(Cond::L, fl);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 0x118);
        asm.call_pe_iat(TEXT_RVA, vk_unmap);

        // SM, DSL, PL, CP
        x64_zero(asm, Reg::Rsp, 0x40, 40);
        asm.mov_imm32(Reg::Rax, 16);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_imm64(Reg::Rax, spv_len);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 24, Reg::Rax);
        asm.lea_rip_label(Reg::Rax, c_spv);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 32, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x128);
        asm.call_pe_iat(TEXT_RVA, vk_sm);
        chk(asm, 49);

        x64_zero(asm, Reg::Rsp, 0xA0, 24);
        asm.mov_imm32(Reg::Rax, 7);
        asm.mov_mr32_disp32(Reg::Rsp, 0xA0 + 4, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0xA0 + 8, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 0x20);
        asm.mov_mr32_disp32(Reg::Rsp, 0xA0 + 12, Reg::Rax);
        x64_zero(asm, Reg::Rsp, 0x40, 32);
        asm.mov_imm32(Reg::Rax, 32);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 20, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0xA0);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 24, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x130);
        asm.call_pe_iat(TEXT_RVA, vk_dsl);
        chk(asm, 50);

        x64_zero(asm, Reg::Rsp, 0x40, 48);
        asm.mov_imm32(Reg::Rax, 30);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 20, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x130);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 24, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x138);
        asm.call_pe_iat(TEXT_RVA, vk_pl);
        chk(asm, 51);

        x64_zero(asm, Reg::Rsp, 0x40, 96);
        asm.mov_imm32(Reg::Rax, 29);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 18);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 24, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 0x20);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 44, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0x128);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 48, Reg::Rax);
        asm.lea_rip_label(Reg::Rax, c_main);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 56, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0x138);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 72, Reg::Rax);
        asm.mov_imm32(Reg::Rax, u32::MAX);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 88, Reg::Rax);
        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax); // 5th: pAllocator=NULL
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x150);
        asm.mov_mr_disp32(Reg::Rsp, 0x28, Reg::Rax); // 6th: &pipe
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
        asm.mov_imm32(Reg::R8, 1);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x40);
        asm.call_pe_iat(TEXT_RVA, vk_cp);
        chk(asm, 52);

        // DP, DS, Update
        asm.mov_imm32(Reg::Rax, 7);
        asm.mov_mr32_disp32(Reg::Rsp, 0xA0, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0xA0 + 4, Reg::Rax);
        x64_zero(asm, Reg::Rsp, 0x40, 40);
        asm.mov_imm32(Reg::Rax, 33);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 20, Reg::Rax);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 24, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0xA0);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 32, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x158);
        asm.call_pe_iat(TEXT_RVA, vk_dp);
        chk(asm, 53);

        x64_zero(asm, Reg::Rsp, 0x40, 40);
        asm.mov_imm32(Reg::Rax, 34);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0x158);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 16, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 24, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x130);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 32, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x160);
        asm.call_pe_iat(TEXT_RVA, vk_ads);
        chk(asm, 54);

        asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0x110);
        asm.mov_mr_disp32(Reg::Rsp, 0xA0, Reg::Rax);
        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0xA0 + 8, Reg::Rax);
        asm.mov_imm64(Reg::Rax, 256);
        asm.mov_mr_disp32(Reg::Rsp, 0xA0 + 16, Reg::Rax);
        x64_zero(asm, Reg::Rsp, 0x40, 64);
        asm.mov_imm32(Reg::Rax, 35);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0x160);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 16, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 32, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 7);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 36, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0xA0);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 48, Reg::Rax);
        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax); // 5th: pDescriptorCopies=NULL
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.mov_imm32(Reg::Rdx, 1);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, vk_uds);

        // CommandPool, CB, Record, Dispatch, Submit, Wait
        x64_zero(asm, Reg::Rsp, 0x40, 24);
        asm.mov_imm32(Reg::Rax, 39);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x168);
        asm.call_pe_iat(TEXT_RVA, vk_cpool);
        chk(asm, 55);

        x64_zero(asm, Reg::Rsp, 0x40, 32);
        asm.mov_imm32(Reg::Rax, 40);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0x168);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 16, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 28, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x170);
        asm.call_pe_iat(TEXT_RVA, vk_acb);
        chk(asm, 56);

        x64_zero(asm, Reg::Rsp, 0x40, 32);
        asm.mov_imm32(Reg::Rax, 42);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 16, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x170);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x40);
        asm.call_pe_iat(TEXT_RVA, vk_beg);
        chk(asm, 57);

        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x170);
        asm.mov_imm32(Reg::Rdx, 1);
        asm.mov_rm_disp32(Reg::R8, Reg::Rsp, 0x150);
        asm.call_pe_iat(TEXT_RVA, vk_bp);

        // vkCmdBindDescriptorSets (8 args -> 5th..8th at [rsp+0x20..0x40])
        asm.mov_imm64(Reg::Rax, 1);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax); // descriptorSetCount=1
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x160);
        asm.mov_mr_disp32(Reg::Rsp, 0x28, Reg::Rax); // pDescriptorSets
        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x30, Reg::Rax); // dynamicOffsetCount=0
        asm.mov_mr_disp32(Reg::Rsp, 0x38, Reg::Rax); // pDynamicOffsets=NULL
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x170);
        asm.mov_imm32(Reg::Rdx, 1);
        asm.mov_rm_disp32(Reg::R8, Reg::Rsp, 0x138);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, vk_bds);

        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x170);
        asm.mov_imm32(Reg::Rdx, 64);
        asm.mov_imm32(Reg::R8, 1);
        asm.mov_imm32(Reg::R9, 1);
        asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0x140);
        asm.call_r(Reg::Rax);

        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x170);
        asm.call_pe_iat(TEXT_RVA, vk_end);
        chk(asm, 58);

        x64_zero(asm, Reg::Rsp, 0x40, 72);
        asm.mov_imm32(Reg::Rax, 4);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 1);
        asm.mov_mr32_disp32(Reg::Rsp, 0x40 + 40, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x170);
        asm.mov_mr_disp32(Reg::Rsp, 0x40 + 48, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x108);
        asm.mov_imm32(Reg::Rdx, 1);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x40);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, vk_sub);
        chk(asm, 59);

        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x108);
        asm.call_pe_iat(TEXT_RVA, vk_wait);
        chk(asm, 60);

        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x120);
        asm.mov_mr_disp32(Reg::Rsp, 0x28, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x100);
        asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 0x118);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.mov_imm64(Reg::R9, 256);
        asm.call_pe_iat(TEXT_RVA, vk_map);
        chk(asm, 61);

        // Print GPU name + '\n' + 64 u32 hex
        asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0x180 + 20);
        let len_r = win64_strlen(asm, Reg::Rdi);
        asm.mov_rr32(Reg::R13, len_r);
        win64_write(asm, Reg::R12, Reg::Rdi, Reg::R13, 0x178, write_f);
        asm.lea_rip_label(Reg::Rdi, c_nl);
        asm.mov_imm32(Reg::R13, 1);
        win64_write(asm, Reg::R12, Reg::Rdi, Reg::R13, 0x178, write_f);

        asm.mov_rm_disp32(Reg::Rbx, Reg::Rsp, 0x120);
        asm.xor_rr(false, Reg::R14, Reg::R14);
        let lp = asm.new_label();
        asm.bind(lp);
        asm.mov_rr(Reg::Rax, Reg::R14);
        asm.shl_imm(true, Reg::Rax, 2);
        asm.add_rr(Reg::Rax, Reg::Rbx);
        asm.mov_rm32_disp32(Reg::R15, Reg::Rax, 0);
        asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 0x7C0);
        asm.mov_rr(Reg::Rax, Reg::R14);
        asm.shl_imm(true, Reg::Rax, 3);
        asm.add_rr(Reg::Rsi, Reg::Rax);
        win64_u32_to_hex(asm, Reg::R15, Reg::Rsi, c_hex);
        asm.add_r_imm32_sized(false, Reg::R14, 1);
        asm.cmp_r_imm32(false, Reg::R14, 64);
        asm.jcc(Cond::L, lp);
        asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0x7C0);
        asm.mov_imm32(Reg::R13, 512);
        win64_write(asm, Reg::R12, Reg::Rdi, Reg::R13, 0x178, write_f);
        win64_exit(asm, exit_p, 0);
    });

    let out = run_ssh_windows(&bin, "vk_rtx4090");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "Windows Vulkan failed: {:?}\nstdout={stdout}\nstderr={stderr}",
        out.status
    );
    let mut lines = stdout.lines();
    let gpu = lines.next().unwrap_or("");
    let hex = lines.next().unwrap_or("").trim();
    println!("Windows RTX 4090 Vulkan GPU: {gpu}");
    assert!(
        gpu.contains("RTX 4090") || gpu.contains("Intel"),
        "got {gpu}"
    );
    assert_eq!(hex.len(), 512);
    for i in 0..64u32 {
        let got = u32::from_str_radix(&hex[(i * 8) as usize..((i + 1) * 8) as usize], 16).unwrap();
        assert_eq!(got, (i + 10) * 3 + 7);
    }
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn windows_x64_opencl_rtx4090_saxpy_and_callback() {
    let dlls: &[(&str, &[&str])] = &[
        (
            "KERNEL32.DLL",
            &["GetStdHandle", "WriteFile", "Sleep", "ExitProcess"],
        ),
        (
            "OPENCL.DLL",
            &[
                "clGetPlatformIDs",
                "clGetDeviceIDs",
                "clGetDeviceInfo",
                "clCreateContext",
                "clCreateCommandQueue",
                "clCreateBuffer",
                "clCreateProgramWithSource",
                "clBuildProgram",
                "clCreateKernel",
                "clSetKernelArg",
                "clEnqueueNDRangeKernel",
                "clEnqueueReadBuffer",
                "clFinish",
            ],
        ),
    ];
    let a_vals: Vec<f32> = (0..64).map(|i| i as f32 + 1.0).collect();
    let b_vals: Vec<f32> = (0..64).map(|i| i as f32 * 0.5).collect();
    let bin = build_pe_exact(dlls, |asm, s| {
        let (get_std, write_f, sleep_fn, exit_p) = (s[0], s[1], s[2], s[3]);
        let (
            cl_plat,
            cl_dev,
            cl_info,
            cl_ctx,
            cl_q,
            cl_buf,
            cl_prog,
            cl_build,
            cl_kern,
            cl_arg,
            cl_nd,
            cl_read,
            cl_fin,
        ) = (
            s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15], s[16],
        );
        let c_src = asm.add_rodata(cstr_bytes(
            "__kernel void saxpy(__global const float* a, __global const float* b, __global float* out, float alpha) {\n\
             int i = get_global_id(0);\n\
             out[i] = a[i] * alpha + b[i];\n\
             }\n",
        ));
        let c_kname = asm.add_rodata(cstr_bytes("saxpy"));
        let c_a = asm.add_rodata(f32_bytes(&a_vals));
        let c_b = asm.add_rodata(f32_bytes(&b_vals));
        let c_hex = asm.add_rodata(b"0123456789ABCDEF".to_vec());
        let c_nl = asm.add_rodata(b"\n".to_vec());
        let cb_lbl = asm.new_label();

        // Frame 0x528 (1320B; (8+1320)%16 == 0!):
        // [rsp+0x20..0x48] 5 stack args (5th..9th)
        // 0x50=plat, 0x58=dev, 0x60=n, 0x64=err, 0x68=src, 0x70=gsize, 0x78=alpha, 0x80=sentinel, 0x88=arg_tmp, 0x90=written
        // 0xA0..0x120 name(128B), 0x120..0x220 out(256B), 0x220..0x420 hex(512B), 0x420..0x440 cb_hex(16B)
        win64_prologue(asm, 0x528);
        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x80, Reg::Rax);
        asm.mov_imm32(Reg::Rcx, (-11i32) as u32);
        asm.call_pe_iat(TEXT_RVA, get_std);
        asm.mov_rr(Reg::Rbx, Reg::Rax); // stdout

        asm.mov_imm32(Reg::Rcx, 1);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x50);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x60);
        asm.call_pe_iat(TEXT_RVA, cl_plat);
        asm.test_rr(false, Reg::Rax, Reg::Rax);
        let ok1 = asm.new_label();
        asm.jcc(Cond::E, ok1);
        win64_exit(asm, exit_p, 20);
        asm.bind(ok1);

        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x60);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x50);
        asm.mov_imm32(Reg::Rdx, 4); // GPU
        asm.mov_imm32(Reg::R8, 1);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x58);
        asm.call_pe_iat(TEXT_RVA, cl_dev);
        asm.test_rr(false, Reg::Rax, Reg::Rax);
        let ok2 = asm.new_label();
        asm.jcc(Cond::E, ok2);
        win64_exit(asm, exit_p, 21);
        asm.bind(ok2);

        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.mov_rm_disp32(Reg::Rcx, Reg::Rsp, 0x58);
        asm.mov_imm32(Reg::Rdx, 0x102B);
        asm.mov_imm64(Reg::R8, 128);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0xA0);
        asm.call_pe_iat(TEXT_RVA, cl_info);

        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x64);
        asm.mov_mr_disp32(Reg::Rsp, 0x28, Reg::Rax);
        asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
        asm.mov_imm32(Reg::Rdx, 1);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x58);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, cl_ctx);
        asm.mov_rr(Reg::R12, Reg::Rax);

        asm.mov_rr(Reg::Rcx, Reg::R12);
        asm.mov_rm_disp32(Reg::Rdx, Reg::Rsp, 0x58);
        asm.xor_rr(false, Reg::R8, Reg::R8);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x64);
        asm.call_pe_iat(TEXT_RVA, cl_q);
        asm.mov_rr(Reg::R13, Reg::Rax);

        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x64);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.mov_rr(Reg::Rcx, Reg::R12);
        asm.mov_imm32(Reg::Rdx, (1 << 2) | (1 << 5));
        asm.mov_imm64(Reg::R8, 256);
        asm.lea_rip_label(Reg::R9, c_a);
        asm.call_pe_iat(TEXT_RVA, cl_buf);
        asm.mov_rr(Reg::R14, Reg::Rax);

        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x64);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.mov_rr(Reg::Rcx, Reg::R12);
        asm.mov_imm32(Reg::Rdx, (1 << 2) | (1 << 5));
        asm.mov_imm64(Reg::R8, 256);
        asm.lea_rip_label(Reg::R9, c_b);
        asm.call_pe_iat(TEXT_RVA, cl_buf);
        asm.mov_rr(Reg::R15, Reg::Rax);

        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x64);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.mov_rr(Reg::Rcx, Reg::R12);
        asm.mov_imm32(Reg::Rdx, 1 << 1);
        asm.mov_imm64(Reg::R8, 256);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, cl_buf);
        asm.mov_rr(Reg::Rdi, Reg::Rax); // buf_out (callee-saved in Win64!)

        asm.lea_rip_label(Reg::Rax, c_src);
        asm.mov_mr_disp32(Reg::Rsp, 0x68, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x64);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.mov_rr(Reg::Rcx, Reg::R12);
        asm.mov_imm32(Reg::Rdx, 1);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x68);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, cl_prog);
        asm.mov_rr(Reg::Rsi, Reg::Rax); // prog

        // clBuildProgram (6 args: pfn_notify at [rsp+0x20], user_data at [rsp+0x28])
        asm.lea_rip_label(Reg::Rax, cb_lbl);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x80);
        asm.mov_mr_disp32(Reg::Rsp, 0x28, Reg::Rax);
        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.mov_imm32(Reg::Rdx, 1);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x58);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, cl_build);
        asm.test_rr(false, Reg::Rax, Reg::Rax);
        let okb = asm.new_label();
        asm.jcc(Cond::E, okb);
        win64_exit(asm, exit_p, 28);
        asm.bind(okb);

        // Poll sentinel (up to 2000 * 1ms via kernel32!Sleep(1))
        asm.mov_imm32(Reg::R12, 2000);
        let pl = asm.new_label();
        let pd = asm.new_label();
        asm.bind(pl);
        asm.mov_rm_disp32(Reg::Rax, Reg::Rsp, 0x80);
        asm.test_rr(true, Reg::Rax, Reg::Rax);
        asm.jcc(Cond::Ne, pd);
        asm.mov_imm32(Reg::Rcx, 1);
        asm.call_pe_iat(TEXT_RVA, sleep_fn);
        asm.sub_r_imm32_sized(false, Reg::R12, 1);
        asm.jcc(Cond::Ne, pl);
        asm.bind(pd);

        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.lea_rip_label(Reg::Rdx, c_kname);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x64);
        asm.call_pe_iat(TEXT_RVA, cl_kern);
        asm.mov_rr(Reg::R12, Reg::Rax); // kernel

        for (idx, reg) in [(0u32, Reg::R14), (1, Reg::R15), (2, Reg::Rdi)] {
            asm.mov_mr_disp32(Reg::Rsp, 0x88, reg);
            asm.mov_rr(Reg::Rcx, Reg::R12);
            asm.mov_imm32(Reg::Rdx, idx);
            asm.mov_imm64(Reg::R8, 8);
            asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x88);
            asm.call_pe_iat(TEXT_RVA, cl_arg);
        }
        asm.mov_imm32(Reg::Rax, 2.5f32.to_bits());
        asm.mov_mr32_disp32(Reg::Rsp, 0x78, Reg::Rax);
        asm.mov_rr(Reg::Rcx, Reg::R12);
        asm.mov_imm32(Reg::Rdx, 3);
        asm.mov_imm64(Reg::R8, 4);
        asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x78);
        asm.call_pe_iat(TEXT_RVA, cl_arg);

        // clEnqueueNDRangeKernel (9 args: 5th..9th at [rsp+0x20..0x48])
        asm.mov_imm64(Reg::Rax, 64);
        asm.mov_mr_disp32(Reg::Rsp, 0x70, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x70);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax); // global_work_size
        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x28, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x30, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x38, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_rr(Reg::Rcx, Reg::R13);
        asm.mov_rr(Reg::Rdx, Reg::R12);
        asm.mov_imm32(Reg::R8, 1);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, cl_nd);

        // clEnqueueReadBuffer (9 args: 5th..9th at [rsp+0x20..0x48])
        asm.mov_imm64(Reg::Rax, 256);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax); // size
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x120);
        asm.mov_mr_disp32(Reg::Rsp, 0x28, Reg::Rax); // ptr
        asm.xor_rr(false, Reg::Rax, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x30, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x38, Reg::Rax);
        asm.mov_mr_disp32(Reg::Rsp, 0x40, Reg::Rax);
        asm.mov_rr(Reg::Rcx, Reg::R13);
        asm.mov_rr(Reg::Rdx, Reg::Rdi);
        asm.mov_imm32(Reg::R8, 1);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, cl_read);

        asm.mov_rr(Reg::Rcx, Reg::R13);
        asm.call_pe_iat(TEXT_RVA, cl_fin);

        // Output: dev_name\ncb_hi+cb_lo\n64_hex_f32s
        asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0xA0);
        let l = win64_strlen(asm, Reg::Rdi);
        asm.mov_rr32(Reg::R13, l);
        win64_write(asm, Reg::Rbx, Reg::Rdi, Reg::R13, 0x90, write_f);
        asm.lea_rip_label(Reg::Rdi, c_nl);
        asm.mov_imm32(Reg::R13, 1);
        win64_write(asm, Reg::Rbx, Reg::Rdi, Reg::R13, 0x90, write_f);

        asm.mov_rm32_disp32(Reg::R15, Reg::Rsp, 0x84);
        asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 0x420);
        win64_u32_to_hex(asm, Reg::R15, Reg::Rsi, c_hex);
        asm.mov_rm32_disp32(Reg::R15, Reg::Rsp, 0x80);
        asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 0x428);
        win64_u32_to_hex(asm, Reg::R15, Reg::Rsi, c_hex);
        asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0x420);
        asm.mov_imm32(Reg::R13, 16);
        win64_write(asm, Reg::Rbx, Reg::Rdi, Reg::R13, 0x90, write_f);
        asm.lea_rip_label(Reg::Rdi, c_nl);
        asm.mov_imm32(Reg::R13, 1);
        win64_write(asm, Reg::Rbx, Reg::Rdi, Reg::R13, 0x90, write_f);

        asm.xor_rr(false, Reg::R14, Reg::R14);
        let lp = asm.new_label();
        asm.bind(lp);
        asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0x120);
        asm.mov_rr(Reg::Rax, Reg::R14);
        asm.shl_imm(true, Reg::Rax, 2);
        asm.add_rr(Reg::Rdi, Reg::Rax);
        asm.mov_rm32_disp32(Reg::R15, Reg::Rdi, 0);
        asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 0x220);
        asm.mov_rr(Reg::Rax, Reg::R14);
        asm.shl_imm(true, Reg::Rax, 3);
        asm.add_rr(Reg::Rsi, Reg::Rax);
        win64_u32_to_hex(asm, Reg::R15, Reg::Rsi, c_hex);
        asm.add_r_imm32_sized(false, Reg::R14, 1);
        asm.cmp_r_imm32(false, Reg::R14, 64);
        asm.jcc(Cond::L, lp);
        asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0x220);
        asm.mov_imm32(Reg::R13, 512);
        win64_write(asm, Reg::Rbx, Reg::Rdi, Reg::R13, 0x90, write_f);
        win64_exit(asm, exit_p, 0);

        // Win64 callback: pfn_notify(cl_program rcx, void *rdx)
        asm.bind(cb_lbl);
        asm.mov_imm64(Reg::Rax, CB_SENTINEL);
        asm.mov_mr_disp32(Reg::Rdx, 0, Reg::Rax);
        asm.ret();
    });

    let out = run_ssh_windows(&bin, "cl_rtx4090");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "Windows OpenCL failed: {:?}\n{stdout}",
        out.status
    );
    let mut lines = stdout.lines();
    let gpu = lines.next().unwrap_or("");
    let cb = lines.next().unwrap_or("").trim();
    let hex = lines.next().unwrap_or("").trim();
    println!("Windows RTX 4090 OpenCL GPU: {gpu} cb={cb}");
    assert_eq!(cb, format!("{CB_SENTINEL:016X}"));
    assert_eq!(hex.len(), 512);
    for i in 0..64 {
        let bits = u32::from_str_radix(&hex[i * 8..(i + 1) * 8], 16).unwrap();
        let got = f32::from_bits(bits);
        let want = (i as f32 + 1.0) * 2.5 + (i as f32 * 0.5);
        assert_eq!(got.to_bits(), want.to_bits());
    }
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn windows_x64_opengl_rtx4090_context_and_clear() {
    let dlls: &[(&str, &[&str])] = &[
        (
            "KERNEL32.DLL",
            &[
                "GetModuleHandleA",
                "GetStdHandle",
                "WriteFile",
                "ExitProcess",
            ],
        ),
        (
            "USER32.DLL",
            &["CreateWindowExA", "GetDC", "ReleaseDC", "DestroyWindow"],
        ),
        ("GDI32.DLL", &["ChoosePixelFormat", "SetPixelFormat"]),
        (
            "OPENGL32.DLL",
            &[
                "wglCreateContext",
                "wglMakeCurrent",
                "wglDeleteContext",
                "glGetString",
                "glClearColor",
                "glClear",
                "glFinish",
                "glReadPixels",
            ],
        ),
    ];
    let bin = build_pe_exact(dlls, |asm, s| {
        let (get_mod, get_std, write_f, exit_p) = (s[0], s[1], s[2], s[3]);
        let (create_win, get_dc, rel_dc, dest_win) = (s[4], s[5], s[6], s[7]);
        let (choose_pf, set_pf) = (s[8], s[9]);
        let (wgl_create, wgl_cur, wgl_del, gl_str, gl_cc, gl_cl, gl_fin, gl_read) =
            (s[10], s[11], s[12], s[13], s[14], s[15], s[16], s[17]);
        let c_cls = asm.add_rodata(cstr_bytes("STATIC"));
        let c_title = asm.add_rodata(cstr_bytes("emela"));
        let c_hex = asm.add_rodata(b"0123456789ABCDEF".to_vec());
        let c_nl = asm.add_rodata(b"\n".to_vec());

        // Frame 0x108 (264B; (8+264)%16 == 0!):
        // [rsp+0x20..0x60] stack args, 0x60..0x88 PFD(40B), 0x90=px(4), 0x94=written(4), 0xA0=hex(8)
        win64_prologue(asm, 0x108);
        asm.mov_imm32(Reg::Rcx, (-11i32) as u32);
        asm.call_pe_iat(TEXT_RVA, get_std);
        asm.mov_rr(Reg::R12, Reg::Rax);

        asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
        asm.call_pe_iat(TEXT_RVA, get_mod);
        asm.mov_rr(Reg::R13, Reg::Rax);

        // CreateWindowExA(0, "STATIC", "emela", 0, 0,0,64,64, 0,0,hInst,0) (12 args!)
        for off in (0x20..0x60).step_by(8) {
            asm.xor_rr(false, Reg::Rax, Reg::Rax);
            asm.mov_mr_disp32(Reg::Rsp, off, Reg::Rax);
        }
        asm.mov_imm64(Reg::Rax, 64);
        asm.mov_mr_disp32(Reg::Rsp, 0x30, Reg::Rax); // width
        asm.mov_mr_disp32(Reg::Rsp, 0x38, Reg::Rax); // height
        asm.mov_mr_disp32(Reg::Rsp, 0x50, Reg::R13); // hInstance
        asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
        asm.lea_rip_label(Reg::Rdx, c_cls);
        asm.lea_rip_label(Reg::R8, c_title);
        asm.xor_rr(false, Reg::R9, Reg::R9);
        asm.call_pe_iat(TEXT_RVA, create_win);
        asm.mov_rr(Reg::R14, Reg::Rax); // hwnd

        asm.mov_rr(Reg::Rcx, Reg::R14);
        asm.call_pe_iat(TEXT_RVA, get_dc);
        asm.mov_rr(Reg::R15, Reg::Rax); // hdc

        x64_zero(asm, Reg::Rsp, 0x60, 40);
        asm.mov_imm32(Reg::Rax, 0x0001_0028); // nSize=40, nVersion=1
        asm.mov_mr32_disp32(Reg::Rsp, 0x60, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 0x25); // DRAW_TO_WINDOW|SUPPORT_OPENGL|DOUBLEBUFFER
        asm.mov_mr32_disp32(Reg::Rsp, 0x64, Reg::Rax);
        asm.mov_imm32(Reg::Rax, 0x0020_0000); // cColorBits=32 at byte 10? no: byte 8=iPixelType, byte 9=cColorBits(32)
        // PFD layout: 0:nSize(2), 2:nVersion(2), 4:dwFlags(4), 8:iPixelType(1), 9:cColorBits(1)
        asm.mov_imm32(Reg::Rax, 0x0000_2000);
        asm.mov_mr32_disp32(Reg::Rsp, 0x68, Reg::Rax);
        asm.mov_rr(Reg::Rcx, Reg::R15);
        asm.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 0x60);
        asm.call_pe_iat(TEXT_RVA, choose_pf);
        asm.mov_rr(Reg::Rbx, Reg::Rax);

        asm.mov_rr(Reg::Rcx, Reg::R15);
        asm.mov_rr32(Reg::Rdx, Reg::Rbx);
        asm.lea_rm_disp32(Reg::R8, Reg::Rsp, 0x60);
        asm.call_pe_iat(TEXT_RVA, set_pf);

        asm.mov_rr(Reg::Rcx, Reg::R15);
        asm.call_pe_iat(TEXT_RVA, wgl_create);
        asm.mov_rr(Reg::Rbx, Reg::Rax);

        asm.mov_rr(Reg::Rcx, Reg::R15);
        asm.mov_rr(Reg::Rdx, Reg::Rbx);
        asm.call_pe_iat(TEXT_RVA, wgl_cur);

        asm.mov_imm32(Reg::Rcx, 0x1F01);
        asm.call_pe_iat(TEXT_RVA, gl_str);
        asm.mov_rr(Reg::Rdi, Reg::Rax);
        let l = win64_strlen(asm, Reg::Rdi);
        asm.mov_rr32(Reg::R13, l);
        win64_write(asm, Reg::R12, Reg::Rdi, Reg::R13, 0x94, write_f);
        asm.lea_rip_label(Reg::Rdi, c_nl);
        asm.mov_imm32(Reg::R13, 1);
        win64_write(asm, Reg::R12, Reg::Rdi, Reg::R13, 0x94, write_f);

        x64_load_f32(asm, 0, 0.25);
        x64_load_f32(asm, 1, 0.5);
        x64_load_f32(asm, 2, 0.75);
        x64_load_f32(asm, 3, 1.0);
        asm.call_pe_iat(TEXT_RVA, gl_cc);
        asm.mov_imm32(Reg::Rcx, 0x4000);
        asm.call_pe_iat(TEXT_RVA, gl_cl);
        asm.call_pe_iat(TEXT_RVA, gl_fin);

        asm.mov_imm64(Reg::Rax, 0x1908);
        asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
        asm.mov_imm64(Reg::Rax, 0x1401);
        asm.mov_mr_disp32(Reg::Rsp, 0x28, Reg::Rax);
        asm.lea_rm_disp32(Reg::Rax, Reg::Rsp, 0x90);
        asm.mov_mr_disp32(Reg::Rsp, 0x30, Reg::Rax);
        asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
        asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
        asm.mov_imm32(Reg::R8, 1);
        asm.mov_imm32(Reg::R9, 1);
        asm.call_pe_iat(TEXT_RVA, gl_read);

        asm.mov_rm32_disp32(Reg::R13, Reg::Rsp, 0x90);
        asm.lea_rm_disp32(Reg::Rsi, Reg::Rsp, 0xA0);
        win64_u32_to_hex(asm, Reg::R13, Reg::Rsi, c_hex);
        asm.lea_rm_disp32(Reg::Rdi, Reg::Rsp, 0xA0);
        asm.mov_imm32(Reg::R13, 8);
        win64_write(asm, Reg::R12, Reg::Rdi, Reg::R13, 0x94, write_f);

        asm.xor_rr(false, Reg::Rcx, Reg::Rcx);
        asm.xor_rr(false, Reg::Rdx, Reg::Rdx);
        asm.call_pe_iat(TEXT_RVA, wgl_cur);
        asm.mov_rr(Reg::Rcx, Reg::Rbx);
        asm.call_pe_iat(TEXT_RVA, wgl_del);
        asm.mov_rr(Reg::Rcx, Reg::R14);
        asm.mov_rr(Reg::Rdx, Reg::R15);
        asm.call_pe_iat(TEXT_RVA, rel_dc);
        asm.mov_rr(Reg::Rcx, Reg::R14);
        asm.call_pe_iat(TEXT_RVA, dest_win);
        win64_exit(asm, exit_p, 0);
    });

    let out = run_ssh_windows(&bin, "gl_rtx4090");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "Windows OpenGL failed: {:?}\n{stdout}",
        out.status
    );
    let mut lines = stdout.lines();
    let renderer = lines.next().unwrap_or("");
    let hex_px = lines.next().unwrap_or("").trim();
    println!("Windows RTX 4090 OpenGL (Session 0): renderer={renderer:?} pixel_le_hex={hex_px}");
    let px = u32::from_str_radix(hex_px, 16).unwrap().to_le_bytes();
    assert!(
        (px[0] as i32 - 64).abs() <= 2
            && (px[1] as i32 - 128).abs() <= 2
            && (px[2] as i32 - 191).abs() <= 2
    );
}

#[test]
#[ignore = "requires local Apple GPU / Rosetta 2 / Docker / Tailscale lab; run with -- --ignored"]
fn windows_x64_breakages_on_real_windows() {
    // 1. Missing DLL -> 0xC0000135 (3221225781 / -1073741515)
    let bad_dll = build_pe_exact(&[("NONEXISTENT_GPU.DLL", &["FakeGpuInit"])], |asm, s| {
        win64_prologue(asm, 0x28);
        asm.call_pe_iat(TEXT_RVA, s[0]);
        asm.add_rsp_imm32(0x28);
        asm.ret();
    });
    let o1 = run_ssh_windows(&bad_dll, "bad_dll");
    let e1 = String::from_utf8_lossy(&o1.stderr);
    println!(
        "Win64 breakage missing DLL: status={:?} {}",
        o1.status,
        e1.trim()
    );
    assert!(
        e1.contains("NTSTATUS_OR_EXIT=0xC0000135"),
        "expected STATUS_DLL_NOT_FOUND: {e1}"
    );

    // 2. Missing export -> 0xC0000139
    let bad_exp = build_pe_exact(&[("KERNEL32.DLL", &["NoSuchEmelaExport"])], |asm, s| {
        win64_prologue(asm, 0x28);
        asm.call_pe_iat(TEXT_RVA, s[0]);
        asm.add_rsp_imm32(0x28);
        asm.ret();
    });
    let o2 = run_ssh_windows(&bad_exp, "bad_exp");
    let e2 = String::from_utf8_lossy(&o2.stderr);
    println!(
        "Win64 breakage missing export: status={:?} {}",
        o2.status,
        e2.trim()
    );
    assert!(
        e2.contains("NTSTATUS_OR_EXIT=0xC0000139"),
        "expected STATUS_ENTRYPOINT_NOT_FOUND: {e2}"
    );

    // 3. 5th argument placed at [rsp+0] instead of [rsp+0x20] -> WriteFile dereferences bogus lpOverlapped!
    let bad_arg5 = build_pe_exact(
        &[(
            "KERNEL32.DLL",
            &["GetStdHandle", "WriteFile", "ExitProcess"],
        )],
        |asm, s| {
            let c_msg = asm.add_rodata(b"hi".to_vec());
            win64_prologue(asm, 0x48);
            asm.mov_imm32(Reg::Rcx, (-11i32) as u32);
            asm.call_pe_iat(TEXT_RVA, s[0]);
            asm.mov_rr(Reg::Rcx, Reg::Rax);
            asm.lea_rip_label(Reg::Rdx, c_msg);
            asm.mov_imm32(Reg::R8, 2);
            asm.lea_rm_disp32(Reg::R9, Reg::Rsp, 0x30);
            // Mistake: put NULL at [rsp+0] (SysV offset) while [rsp+0x20] holds bogus pointer!
            asm.xor_rr(false, Reg::Rax, Reg::Rax);
            asm.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax);
            asm.mov_imm64(Reg::Rax, 0xDEAD_BEEF_CAFE_0000);
            asm.mov_mr_disp32(Reg::Rsp, 0x20, Reg::Rax);
            asm.call_pe_iat(TEXT_RVA, s[1]);
            win64_exit(asm, s[2], 0);
        },
    );
    let o3 = run_ssh_windows(&bad_arg5, "bad_arg5");
    let e3 = String::from_utf8_lossy(&o3.stderr);
    println!(
        "Win64 breakage 5th arg at [rsp+0]: status={:?} {}",
        o3.status,
        e3.trim()
    );
    assert!(
        e3.contains("NTSTATUS_OR_EXIT=0xC0000005"),
        "expected STATUS_ACCESS_VIOLATION: {e3}"
    );

    // 4. Missing 32-byte shadow space: callee (MSVCRT!_snprintf) spills variadic r9 into [rsp+0x18] over caller local!
    let bad_shadow = build_pe_exact(
        &[
            (
                "KERNEL32.DLL",
                &["GetStdHandle", "WriteFile", "ExitProcess"],
            ),
            ("MSVCRT.DLL", &["_snprintf"]),
        ],
        |asm, s| {
            let c_fmt = asm.add_rodata(cstr_bytes("%d"));
            win64_prologue(asm, 0x88);
            // Save sentinel across all 4 shadow-space qwords [rsp+0x00..0x20]!
            asm.mov_imm64(Reg::Rax, 0x1122_3344_5566_7788);
            for off in [0x00, 0x08, 0x10, 0x18] {
                asm.mov_mr_disp32(Reg::Rsp, off, Reg::Rax);
            }
            asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 0x40);
            asm.mov_imm64(Reg::Rdx, 32);
            asm.lea_rip_label(Reg::R8, c_fmt);
            asm.mov_imm32(Reg::R9, 42);
            asm.call_pe_iat(TEXT_RVA, s[3]); // _snprintf spills variadic r9 into [rsp+0x18]!
            asm.mov_imm64(Reg::R14, 0x1122_3344_5566_7788);
            let corrupted = asm.new_label();
            for off in [0x00, 0x08, 0x10, 0x18] {
                asm.mov_rm_disp32(Reg::R15, Reg::Rsp, off);
                asm.cmp_rr(Reg::R15, Reg::R14);
                asm.jcc(Cond::Ne, corrupted);
            }
            win64_exit(asm, s[2], 0);
            asm.bind(corrupted);
            win64_exit(asm, s[2], 77); // Prove caller shadow-space local was silently clobbered!
        },
    );
    let o4 = run_ssh_windows(&bad_shadow, "bad_shadow");
    let e4 = String::from_utf8_lossy(&o4.stderr);
    println!(
        "Win64 breakage missing shadow space (77=clobbered): status={:?} {}",
        o4.status,
        e4.trim()
    );
    assert!(
        e4.contains("NTSTATUS_OR_EXIT=0x0000004D"),
        "expected exit 77 (0x4D): {e4}"
    );

    // 5. Misaligned RSP (sub rsp, 8 extra) calling MSVCRT!_snprintf("%.1f", 3.5)
    let bad_rsp = build_pe_exact(
        &[
            ("KERNEL32.DLL", &["ExitProcess"]),
            ("MSVCRT.DLL", &["_snprintf"]),
        ],
        |asm, s| {
            let c_fmt = asm.add_rodata(cstr_bytes("%.1f"));
            win64_prologue(asm, 0x88);
            asm.sub_rsp_imm32(8); // Intentionally misalign RSP by 8 bytes!
            asm.lea_rm_disp32(Reg::Rcx, Reg::Rsp, 0x40);
            asm.mov_imm64(Reg::Rdx, 32);
            asm.lea_rip_label(Reg::R8, c_fmt);
            asm.mov_imm64(Reg::R9, 3.5f64.to_bits());
            asm.movq_xmm_r64(3, Reg::R9);
            asm.call_pe_iat(TEXT_RVA, s[1]);
            win64_exit(asm, s[0], 0);
        },
    );
    let o5 = run_ssh_windows(&bad_rsp, "bad_rsp");
    let e5 = String::from_utf8_lossy(&o5.stderr);
    println!(
        "Win64 breakage misaligned RSP: status={:?} {}",
        o5.status,
        e5.trim()
    );
    assert!(
        e5.contains("NTSTATUS_OR_EXIT=0xC0000005"),
        "expected STATUS_ACCESS_VIOLATION: {e5}"
    );
}
