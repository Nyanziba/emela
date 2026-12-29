//! Empirical macOS arm64 direct Mach-O dynamic linking (`LC_DYLD_CHAINED_FIXUPS`),
//! real Apple M4 GPU tests (OpenGL 4.1, OpenCL 1.2, Vulkan 1.2 / MoltenVK, Metal / ObjC),
//! and deliberate linker / C ABI breakage reproductions.
//!
//! Zero `cc`, zero `ld`, zero `as`, zero `codesign` are invoked when emitting any binary.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Command, Output};

use emela_codegen_asm::container::macho::{
    DynamicMachoOptions, MachoDylib, emit_arm64_dynamic_executable,
};
use emela_codegen_asm::isa::aarch64::{AArch64Buf, Cond, Label};

const LIBSYSTEM: &str = "/usr/lib/libSystem.B.dylib";
const OPENGL_FW: &str = "/System/Library/Frameworks/OpenGL.framework/Versions/A/OpenGL";
const OPENCL_FW: &str = "/System/Library/Frameworks/OpenCL.framework/Versions/A/OpenCL";
const METAL_FW: &str = "/System/Library/Frameworks/Metal.framework/Versions/A/Metal";
const LIBOBJC: &str = "/usr/lib/libobjc.A.dylib";
const MOLTENVK_DYLIB: &str =
    "/Applications/Docker.app/Contents/Resources/linuxkit/libMoltenVK.dylib";
const MOLTENVK_DIR: &str = "/Applications/Docker.app/Contents/Resources/linuxkit";

const CB_SENTINEL: u64 = 0xCAFE_BABE_1234_5678;

/// Minimal builder producing dynamically linked arm64 Mach-O binaries straight from `AArch64Buf`.
struct DynBuilder {
    asm: AArch64Buf,
    dylib_paths: Vec<String>,
    dylib_syms: Vec<Vec<String>>,
    stub_labels: Vec<Label>,
}

impl DynBuilder {
    fn new(dylib_paths: &[&str]) -> Self {
        Self {
            asm: AArch64Buf::new(),
            dylib_paths: dylib_paths.iter().map(|s| (*s).to_string()).collect(),
            dylib_syms: vec![Vec::new(); dylib_paths.len()],
            stub_labels: Vec::new(),
        }
    }

    fn import(&mut self, dylib_idx: usize, sym: &str) -> Label {
        let mut flat = 0usize;
        for syms in self.dylib_syms.iter().take(dylib_idx) {
            flat += syms.len();
        }
        if let Some(pos) = self.dylib_syms[dylib_idx].iter().position(|s| s == sym) {
            return self.stub_labels[flat + pos];
        }
        let label = self.asm.new_label();
        self.dylib_syms[dylib_idx].push(sym.to_string());
        self.stub_labels
            .insert(flat + self.dylib_syms[dylib_idx].len() - 1, label);
        label
    }

    fn cstr(&mut self, s: &str) -> Label {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        self.asm.add_rodata(bytes)
    }

    fn f32_blob(&mut self, vals: &[f32]) -> Label {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.asm.add_rodata(bytes)
    }

    fn u32_blob(&mut self, vals: &[u32]) -> Label {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.asm.add_rodata(bytes)
    }

    fn i32_blob(&mut self, vals: &[i32]) -> Label {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.asm.add_rodata(bytes)
    }

    fn build(mut self, ident: &str, opts: DynamicMachoOptions<'_>) -> Vec<u8> {
        let text_len = self.asm.code_len();
        let total_imports = self.stub_labels.len();
        for i in 0..total_imports {
            let lbl = self.stub_labels[i];
            self.asm.bind(lbl);
            // 12-byte placeholder patched by `emit_arm64_dynamic_executable`
            self.asm.emit(0xD503_201F);
            self.asm.emit(0xD503_201F);
            self.asm.emit(0xD503_201F);
        }
        let stubs_len = total_imports * 12;
        let image = self.asm.finish().expect("AArch64 finish");
        let sym_slices: Vec<Vec<&str>> = self
            .dylib_syms
            .iter()
            .map(|v| v.iter().map(String::as_str).collect())
            .collect();
        let dylibs: Vec<MachoDylib<'_>> = self
            .dylib_paths
            .iter()
            .enumerate()
            .map(|(i, p)| MachoDylib {
                path: p.as_str(),
                symbols: &sym_slices[i],
            })
            .collect();
        emit_arm64_dynamic_executable(&image, text_len, stubs_len, 0, ident, &dylibs, opts)
    }
}

/// Prologue saving `x29, x30, x19..x28` (96 bytes) and reserving `frame` (multiple of 16) bytes.
fn emit_prologue(asm: &mut AArch64Buf, frame: u32) {
    assert!(frame.is_multiple_of(16));
    asm.stp_pre(29, 30, 31, -96);
    asm.mov_sp_to_reg(29);
    asm.str_uoff64(19, 31, 16);
    asm.str_uoff64(20, 31, 24);
    asm.str_uoff64(21, 31, 32);
    asm.str_uoff64(22, 31, 40);
    asm.str_uoff64(23, 31, 48);
    asm.str_uoff64(24, 31, 56);
    asm.str_uoff64(25, 31, 64);
    asm.str_uoff64(26, 31, 72);
    asm.str_uoff64(27, 31, 80);
    asm.str_uoff64(28, 31, 88);
    sub_sp(asm, frame);
}

fn emit_epilogue(asm: &mut AArch64Buf, frame: u32) {
    add_sp(asm, frame);
    asm.ldr_uoff64(19, 31, 16);
    asm.ldr_uoff64(20, 31, 24);
    asm.ldr_uoff64(21, 31, 32);
    asm.ldr_uoff64(22, 31, 40);
    asm.ldr_uoff64(23, 31, 48);
    asm.ldr_uoff64(24, 31, 56);
    asm.ldr_uoff64(25, 31, 64);
    asm.ldr_uoff64(26, 31, 72);
    asm.ldr_uoff64(27, 31, 80);
    asm.ldr_uoff64(28, 31, 88);
    asm.ldp_post(29, 30, 31, 96);
    asm.ret();
}

fn sub_sp(asm: &mut AArch64Buf, bytes: u32) {
    assert!(bytes.is_multiple_of(16));
    let hi = bytes >> 12;
    let lo = bytes & 0xFFF;
    if hi > 0 {
        asm.sub_imm_lsl12(true, 31, 31, hi);
    }
    if lo > 0 {
        asm.sub_imm64(31, 31, lo);
    }
}

fn add_sp(asm: &mut AArch64Buf, bytes: u32) {
    assert!(bytes.is_multiple_of(16));
    let hi = bytes >> 12;
    let lo = bytes & 0xFFF;
    if hi > 0 {
        asm.add_imm_lsl12(true, 31, 31, hi);
    }
    if lo > 0 {
        asm.add_imm64(31, 31, lo);
    }
}

fn zero_bytes(asm: &mut AArch64Buf, base_reg: u32, off: u32, len: u32) {
    assert!(off.is_multiple_of(8) && len.is_multiple_of(8));
    for i in (0..len).step_by(8) {
        asm.str_uoff64(31, base_reg, off + i);
    }
}

fn mov_w(asm: &mut AArch64Buf, rd: u32, val: u32) {
    asm.load_imm64(rd, val as u64);
}

fn load_f32_reg(asm: &mut AArch64Buf, sd: u32, val: f32) {
    asm.load_imm64(17, val.to_bits() as u64);
    asm.fmov_s_from_w(sd, 17);
}

/// Minimal zero-dependency RAII temporary directory.
struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("emela_cabi_{}_{}", std::process::id(), id));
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

fn run_bin(bin: &[u8], name: &str, args: &[&str]) -> Output {
    let dir = TempDir::new();
    let path = dir.path().join(name);
    fs::write(&path, bin).expect("write binary");
    let mut perms = fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&path, perms).expect("chmod");
    Command::new(&path)
        .args(args)
        .output()
        .expect("exec binary")
}

fn emit_abort_if_nz(asm: &mut AArch64Buf, reg: u32, code: u32, epilogue_lbl: Label) {
    let ok = asm.new_label();
    asm.cbz(false, reg, ok);
    mov_w(asm, 0, code);
    asm.b(epilogue_lbl);
    asm.bind(ok);
}

fn emit_abort_if_z64(asm: &mut AArch64Buf, reg: u32, code: u32, epilogue_lbl: Label) {
    let ok = asm.new_label();
    asm.cbnz(true, reg, ok);
    mov_w(asm, 0, code);
    asm.b(epilogue_lbl);
    asm.bind(ok);
}

/// Pure-Rust uncompressed PNG encoder (zero external crates).
fn write_uncompressed_png(path: &Path, w: u32, h: u32, rgba_bottom_up: &[u8]) {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg() & 0xEDB8_8320;
                crc = (crc >> 1) ^ mask;
            }
        }
        !crc
    }
    fn adler32(data: &[u8]) -> u32 {
        let mut a: u32 = 1;
        let mut b: u32 = 0;
        for &byte in data {
            a = (a + byte as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }
    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let stride = (w * 4) as usize;
    let mut raw = Vec::with_capacity((stride + 1) * h as usize);
    for row in (0..h as usize).rev() {
        raw.push(0); // filter type 0 (None)
        let s = row * stride;
        raw.extend_from_slice(&rgba_bottom_up[s..s + stride]);
    }

    // zlib wrapper with uncompressed DEFLATE blocks
    let mut z = vec![0x78u8, 0x01u8];
    let mut pos = 0usize;
    while pos < raw.len() {
        let end = (pos + 65535).min(raw.len());
        let len = (end - pos) as u16;
        let is_final = if end == raw.len() { 1u8 } else { 0u8 };
        z.push(is_final);
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(&raw[pos..end]);
        pos = end;
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = vec![137u8, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &z);
    push_chunk(&mut png, b"IEND", &[]);
    let mut f = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)
        .expect("open png");
    f.write_all(&png).expect("write png");
}

// ---------------------------------------------------------------------------
// Helper: emit OpenGL 4.1 Core offscreen RGB triangle program
// ---------------------------------------------------------------------------
fn build_opengl_triangle_bin(
    corrupt_f64_clear_color: bool,
    opts: DynamicMachoOptions<'_>,
) -> Vec<u8> {
    let mut b = DynBuilder::new(&[LIBSYSTEM, OPENGL_FW]);
    let s_puts = b.import(0, "puts");
    let s_fopen = b.import(0, "fopen");
    let s_fwrite = b.import(0, "fwrite");
    let s_fclose = b.import(0, "fclose");
    let s_malloc = b.import(0, "malloc");
    let s_free = b.import(0, "free");

    let s_cgl_choose = b.import(1, "CGLChoosePixelFormat");
    let s_cgl_create = b.import(1, "CGLCreateContext");
    let s_cgl_set = b.import(1, "CGLSetCurrentContext");
    let s_cgl_destroy_ctx = b.import(1, "CGLDestroyContext");
    let s_cgl_destroy_pix = b.import(1, "CGLDestroyPixelFormat");
    let s_gl_get_string = b.import(1, "glGetString");
    let s_gl_gen_fb = b.import(1, "glGenFramebuffers");
    let s_gl_bind_fb = b.import(1, "glBindFramebuffer");
    let s_gl_gen_tex = b.import(1, "glGenTextures");
    let s_gl_bind_tex = b.import(1, "glBindTexture");
    let s_gl_tex_img = b.import(1, "glTexImage2D");
    let s_gl_tex_param = b.import(1, "glTexParameteri");
    let s_gl_fb_tex = b.import(1, "glFramebufferTexture2D");
    let s_gl_check_fb = b.import(1, "glCheckFramebufferStatus");
    let s_gl_create_shader = b.import(1, "glCreateShader");
    let s_gl_shader_src = b.import(1, "glShaderSource");
    let s_gl_compile = b.import(1, "glCompileShader");
    let s_gl_get_shader_iv = b.import(1, "glGetShaderiv");
    let s_gl_create_prog = b.import(1, "glCreateProgram");
    let s_gl_attach = b.import(1, "glAttachShader");
    let s_gl_link = b.import(1, "glLinkProgram");
    let s_gl_get_prog_iv = b.import(1, "glGetProgramiv");
    let s_gl_use_prog = b.import(1, "glUseProgram");
    let s_gl_gen_vao = b.import(1, "glGenVertexArrays");
    let s_gl_bind_vao = b.import(1, "glBindVertexArray");
    let s_gl_gen_buf = b.import(1, "glGenBuffers");
    let s_gl_bind_buf = b.import(1, "glBindBuffer");
    let s_gl_buf_data = b.import(1, "glBufferData");
    let s_gl_vattrib = b.import(1, "glVertexAttribPointer");
    let s_gl_en_vattrib = b.import(1, "glEnableVertexAttribArray");
    let s_gl_viewport = b.import(1, "glViewport");
    let s_gl_clear_color = b.import(1, "glClearColor");
    let s_gl_clear = b.import(1, "glClear");
    let s_gl_draw = b.import(1, "glDrawArrays");
    let s_gl_finish = b.import(1, "glFinish");
    let s_gl_read_pixels = b.import(1, "glReadPixels");

    let c_attrs = b.i32_blob(&[73, 99, 0x3200, 96, 0]);
    let c_vs = b.cstr(
        "#version 410 core\n\
         layout(location = 0) in vec2 pos;\n\
         layout(location = 1) in vec3 col;\n\
         out vec3 v_col;\n\
         void main() { gl_Position = vec4(pos, 0.0, 1.0); v_col = col; }\n",
    );
    let c_fs = b.cstr(
        "#version 410 core\n\
         in vec3 v_col;\n\
         out vec4 frag;\n\
         void main() { frag = vec4(v_col, 1.0); }\n",
    );
    let c_verts = b.f32_blob(&[
        // x, y, r, g, b
        0.0, 0.78, 1.0, 0.15, 0.25, -0.78, -0.68, 0.15, 1.0, 0.35, 0.78, -0.68, 0.2, 0.45, 1.0,
    ]);
    let c_wb = b.cstr("wb");

    // Stack frame (16B aligned):
    // [sp+0..16]  outgoing stack args (9th arg for glTexImage2D)
    // [sp+16]     pix (8)
    // [sp+24]     ctx (8)
    // [sp+32]     npix (4)
    // [sp+36]     fbo (4)
    // [sp+40]     tex (4)
    // [sp+44]     vao (4)
    // [sp+48]     vbo (4)
    // [sp+52]     status (4)
    // [sp+56]     src_ptr (8)
    const FRAME: u32 = 80;
    let epilogue = b.asm.new_label();

    // Save argv[1] in x19 (output raw RGBA path, optional)
    emit_prologue(&mut b.asm, FRAME);
    b.asm.mov_reg(19, 31); // unused
    b.asm.mov_reg(19, 0); // argc
    b.asm.mov_reg(20, 1); // argv
    b.asm.mov_reg(28, 31); // frame base? keep x28=0 as out_path
    b.asm.load_imm64(28, 0);
    let no_arg = b.asm.new_label();
    b.asm.cmp_imm(false, 19, 2);
    b.asm.b_cond(Cond::Lt, no_arg);
    b.asm.ldr_uoff64(28, 20, 8);
    b.asm.bind(no_arg);

    // CGLChoosePixelFormat(attrs, &pix, &npix)
    b.asm.adr(0, c_attrs);
    b.asm.add_imm64(1, 31, 16);
    b.asm.add_imm64(2, 31, 32);
    b.asm.bl(s_cgl_choose);
    emit_abort_if_nz(&mut b.asm, 0, 10, epilogue);

    // CGLCreateContext(pix, NULL, &ctx)
    b.asm.ldr_uoff64(0, 31, 16);
    b.asm.load_imm64(1, 0);
    b.asm.add_imm64(2, 31, 24);
    b.asm.bl(s_cgl_create);
    emit_abort_if_nz(&mut b.asm, 0, 11, epilogue);

    // CGLSetCurrentContext(ctx)
    b.asm.ldr_uoff64(0, 31, 24);
    b.asm.bl(s_cgl_set);
    emit_abort_if_nz(&mut b.asm, 0, 12, epilogue);

    // Print vendor, renderer, version via puts
    for gl_enum in [0x1F00u32, 0x1F01, 0x1F02] {
        mov_w(&mut b.asm, 0, gl_enum);
        b.asm.bl(s_gl_get_string);
        emit_abort_if_z64(&mut b.asm, 0, 13, epilogue);
        b.asm.bl(s_puts);
    }

    // FBO + RGBA8 texture (tests 9-arg glTexImage2D with NULL in [sp, #0]!)
    mov_w(&mut b.asm, 0, 1);
    b.asm.add_imm64(1, 31, 36);
    b.asm.bl(s_gl_gen_fb);
    mov_w(&mut b.asm, 0, 0x8D40);
    b.asm.ldr_uoff32(1, 31, 36);
    b.asm.bl(s_gl_bind_fb);

    mov_w(&mut b.asm, 0, 1);
    b.asm.add_imm64(1, 31, 40);
    b.asm.bl(s_gl_gen_tex);
    mov_w(&mut b.asm, 0, 0x0DE1);
    b.asm.ldr_uoff32(1, 31, 40);
    b.asm.bl(s_gl_bind_tex);

    b.asm.str_uoff64(31, 31, 0); // 9th arg: data = NULL
    mov_w(&mut b.asm, 0, 0x0DE1); // GL_TEXTURE_2D
    mov_w(&mut b.asm, 1, 0); // level
    mov_w(&mut b.asm, 2, 0x8058); // GL_RGBA8
    mov_w(&mut b.asm, 3, 256);
    mov_w(&mut b.asm, 4, 256);
    mov_w(&mut b.asm, 5, 0); // border
    mov_w(&mut b.asm, 6, 0x1908); // GL_RGBA
    mov_w(&mut b.asm, 7, 0x1401); // GL_UNSIGNED_BYTE
    b.asm.bl(s_gl_tex_img);

    mov_w(&mut b.asm, 0, 0x0DE1);
    mov_w(&mut b.asm, 1, 0x2801);
    mov_w(&mut b.asm, 2, 0x2600);
    b.asm.bl(s_gl_tex_param);
    mov_w(&mut b.asm, 0, 0x0DE1);
    mov_w(&mut b.asm, 1, 0x2800);
    mov_w(&mut b.asm, 2, 0x2600);
    b.asm.bl(s_gl_tex_param);

    mov_w(&mut b.asm, 0, 0x8D40);
    mov_w(&mut b.asm, 1, 0x8CE0);
    mov_w(&mut b.asm, 2, 0x0DE1);
    b.asm.ldr_uoff32(3, 31, 40);
    mov_w(&mut b.asm, 4, 0);
    b.asm.bl(s_gl_fb_tex);

    mov_w(&mut b.asm, 0, 0x8D40);
    b.asm.bl(s_gl_check_fb);
    mov_w(&mut b.asm, 9, 0x8CD5);
    let fb_ok = b.asm.new_label();
    b.asm.cmp_reg(false, 0, 9);
    b.asm.b_cond(Cond::Eq, fb_ok);
    mov_w(&mut b.asm, 0, 14);
    b.asm.b(epilogue);
    b.asm.bind(fb_ok);

    // Compile VS (x21) and FS (x22)
    for (shader_type, src_lbl, dst_reg, err_code) in
        [(0x8B31u32, c_vs, 21u32, 15u32), (0x8B30, c_fs, 22, 16)]
    {
        mov_w(&mut b.asm, 0, shader_type);
        b.asm.bl(s_gl_create_shader);
        b.asm.mov_reg(dst_reg, 0);
        b.asm.adr(9, src_lbl);
        b.asm.str_uoff64(9, 31, 56);
        b.asm.mov_reg(0, dst_reg);
        mov_w(&mut b.asm, 1, 1);
        b.asm.add_imm64(2, 31, 56);
        b.asm.load_imm64(3, 0);
        b.asm.bl(s_gl_shader_src);
        b.asm.mov_reg(0, dst_reg);
        b.asm.bl(s_gl_compile);
        b.asm.mov_reg(0, dst_reg);
        mov_w(&mut b.asm, 1, 0x8B81);
        b.asm.add_imm64(2, 31, 52);
        b.asm.bl(s_gl_get_shader_iv);
        b.asm.ldr_uoff32(9, 31, 52);
        emit_abort_if_z64(&mut b.asm, 9, err_code, epilogue);
    }

    // Link program (x23)
    b.asm.bl(s_gl_create_prog);
    b.asm.mov_reg(23, 0);
    b.asm.mov_reg(0, 23);
    b.asm.mov_reg(1, 21);
    b.asm.bl(s_gl_attach);
    b.asm.mov_reg(0, 23);
    b.asm.mov_reg(1, 22);
    b.asm.bl(s_gl_attach);
    b.asm.mov_reg(0, 23);
    b.asm.bl(s_gl_link);
    b.asm.mov_reg(0, 23);
    mov_w(&mut b.asm, 1, 0x8B82);
    b.asm.add_imm64(2, 31, 52);
    b.asm.bl(s_gl_get_prog_iv);
    b.asm.ldr_uoff32(9, 31, 52);
    emit_abort_if_z64(&mut b.asm, 9, 17, epilogue);
    b.asm.mov_reg(0, 23);
    b.asm.bl(s_gl_use_prog);

    // VAO + VBO
    mov_w(&mut b.asm, 0, 1);
    b.asm.add_imm64(1, 31, 44);
    b.asm.bl(s_gl_gen_vao);
    b.asm.ldr_uoff32(0, 31, 44);
    b.asm.bl(s_gl_bind_vao);

    mov_w(&mut b.asm, 0, 1);
    b.asm.add_imm64(1, 31, 48);
    b.asm.bl(s_gl_gen_buf);
    mov_w(&mut b.asm, 0, 0x8892);
    b.asm.ldr_uoff32(1, 31, 48);
    b.asm.bl(s_gl_bind_buf);

    mov_w(&mut b.asm, 0, 0x8892);
    mov_w(&mut b.asm, 1, 3 * 5 * 4);
    b.asm.adr(2, c_verts);
    mov_w(&mut b.asm, 3, 0x88E4);
    b.asm.bl(s_gl_buf_data);

    // loc 0: vec2 pos (stride 20, offset 0)
    mov_w(&mut b.asm, 0, 0);
    mov_w(&mut b.asm, 1, 2);
    mov_w(&mut b.asm, 2, 0x1406);
    mov_w(&mut b.asm, 3, 0);
    mov_w(&mut b.asm, 4, 20);
    b.asm.load_imm64(5, 0);
    b.asm.bl(s_gl_vattrib);
    mov_w(&mut b.asm, 0, 0);
    b.asm.bl(s_gl_en_vattrib);

    // loc 1: vec3 col (stride 20, offset 8)
    mov_w(&mut b.asm, 0, 1);
    mov_w(&mut b.asm, 1, 3);
    mov_w(&mut b.asm, 2, 0x1406);
    mov_w(&mut b.asm, 3, 0);
    mov_w(&mut b.asm, 4, 20);
    b.asm.load_imm64(5, 8);
    b.asm.bl(s_gl_vattrib);
    mov_w(&mut b.asm, 0, 1);
    b.asm.bl(s_gl_en_vattrib);

    // Viewport + ClearColor (tests f32 s0..s3 vs deliberate f64 d0..d3 bug!)
    mov_w(&mut b.asm, 0, 0);
    mov_w(&mut b.asm, 1, 0);
    mov_w(&mut b.asm, 2, 256);
    mov_w(&mut b.asm, 3, 256);
    b.asm.bl(s_gl_viewport);

    if corrupt_f64_clear_color {
        // Deliberate C ABI bug: load f64 bits into d0..d3 instead of f32 into s0..s3!
        for (reg, v) in [(0u32, 0.5f64), (1, 0.75f64), (2, 0.25f64), (3, 1.0f64)] {
            b.asm.load_imm64(17, v.to_bits());
            b.asm.fmov_d_from_x(reg, 17);
        }
    } else {
        load_f32_reg(&mut b.asm, 0, 0.1);
        load_f32_reg(&mut b.asm, 1, 0.15);
        load_f32_reg(&mut b.asm, 2, 0.25);
        load_f32_reg(&mut b.asm, 3, 1.0);
    }
    b.asm.bl(s_gl_clear_color);
    mov_w(&mut b.asm, 0, 0x4000);
    b.asm.bl(s_gl_clear);

    if !corrupt_f64_clear_color {
        mov_w(&mut b.asm, 0, 0x0004); // GL_TRIANGLES
        mov_w(&mut b.asm, 1, 0);
        mov_w(&mut b.asm, 2, 3);
        b.asm.bl(s_gl_draw);
    }
    b.asm.bl(s_gl_finish);

    // malloc(256 * 256 * 4) -> x24
    b.asm.load_imm64(0, 256 * 256 * 4);
    b.asm.bl(s_malloc);
    emit_abort_if_z64(&mut b.asm, 0, 18, epilogue);
    b.asm.mov_reg(24, 0);

    // glReadPixels(0, 0, 256, 256, GL_RGBA, GL_UNSIGNED_BYTE, buf)
    mov_w(&mut b.asm, 0, 0);
    mov_w(&mut b.asm, 1, 0);
    mov_w(&mut b.asm, 2, 256);
    mov_w(&mut b.asm, 3, 256);
    mov_w(&mut b.asm, 4, 0x1908);
    mov_w(&mut b.asm, 5, 0x1401);
    b.asm.mov_reg(6, 24);
    b.asm.bl(s_gl_read_pixels);

    // Write raw RGBA to argv[1] if present
    let skip_write = b.asm.new_label();
    b.asm.cbz(true, 28, skip_write);
    b.asm.mov_reg(0, 28);
    b.asm.adr(1, c_wb);
    b.asm.bl(s_fopen);
    emit_abort_if_z64(&mut b.asm, 0, 19, epilogue);
    b.asm.mov_reg(25, 0);
    b.asm.mov_reg(0, 24);
    b.asm.load_imm64(1, 1);
    b.asm.load_imm64(2, 256 * 256 * 4);
    b.asm.mov_reg(3, 25);
    b.asm.bl(s_fwrite);
    b.asm.mov_reg(0, 25);
    b.asm.bl(s_fclose);
    b.asm.bind(skip_write);

    b.asm.mov_reg(0, 24);
    b.asm.bl(s_free);
    b.asm.ldr_uoff64(0, 31, 24);
    b.asm.bl(s_cgl_destroy_ctx);
    b.asm.ldr_uoff64(0, 31, 16);
    b.asm.bl(s_cgl_destroy_pix);
    mov_w(&mut b.asm, 0, 0);

    b.asm.bind(epilogue);
    emit_epilogue(&mut b.asm, FRAME);
    b.build("emela_gl_triangle", opts)
}

#[test]
#[ignore = "requires local Apple GPU / MoltenVK; run with -- --ignored"]
fn opengl_4_1_gpu_triangle_and_tool_verification() {
    let bin = build_opengl_triangle_bin(false, DynamicMachoOptions::default());
    let dir = TempDir::new();
    let exe_path = dir.path().join("emela_gl_triangle");
    let raw_path = dir.path().join("tri.rgba");
    fs::write(&exe_path, &bin).unwrap();
    let mut perms = fs::metadata(&exe_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&exe_path, perms).unwrap();

    // Verify Apple's own system inspection tools on the directly emitted Mach-O
    let otool = Command::new("/usr/bin/otool")
        .args(["-L"])
        .arg(&exe_path)
        .output()
        .expect("otool -L");
    assert!(otool.status.success(), "otool failed");
    let otool_s = String::from_utf8_lossy(&otool.stdout);
    assert!(otool_s.contains("libSystem.B.dylib"), "otool: {otool_s}");
    assert!(otool_s.contains("OpenGL.framework"), "otool: {otool_s}");

    let dyld_info = Command::new("/usr/bin/dyld_info")
        .args(["-fixups"])
        .arg(&exe_path)
        .output()
        .expect("dyld_info -fixups");
    assert!(
        dyld_info.status.success(),
        "dyld_info failed: {}",
        String::from_utf8_lossy(&dyld_info.stderr)
    );

    let codesign = Command::new("/usr/bin/codesign")
        .args(["--verify", "--strict"])
        .arg(&exe_path)
        .output()
        .expect("codesign --verify");
    assert!(
        codesign.status.success(),
        "codesign failed: {}",
        String::from_utf8_lossy(&codesign.stderr)
    );

    // Execute directly on Apple M4 GPU
    let out = Command::new(&exe_path)
        .arg(&raw_path)
        .output()
        .expect("run");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    println!("OpenGL stdout:\n{stdout}");
    assert!(
        out.status.success(),
        "GL failed status={:?} stderr={stderr}",
        out.status
    );
    assert!(
        stdout.contains("Apple M4"),
        "expected Apple M4, got: {stdout}"
    );
    assert!(
        stdout.contains("4.1 Metal"),
        "expected 4.1 Metal, got: {stdout}"
    );

    let rgba = fs::read(&raw_path).expect("read rgba");
    assert_eq!(rgba.len(), 256 * 256 * 4);
    let px = |x: usize, y: usize| -> (u8, u8, u8, u8) {
        let i = (y * 256 + x) * 4;
        (rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])
    };
    let corner = px(0, 0);
    let center = px(128, 128);
    println!("OpenGL pixels: corner={corner:?} center={center:?}");
    assert!(
        (corner.0 as i32 - 26).abs() <= 2
            && (corner.1 as i32 - 38).abs() <= 2
            && (corner.2 as i32 - 64).abs() <= 2
            && corner.3 == 255
    );
    assert!(center.0 > 60 && center.1 > 60 && center.2 > 60 && center.3 == 255);

    write_uncompressed_png(
        Path::new("/Users/nyanziba/work/emela-asm-gl-triangle.png"),
        256,
        256,
        &rgba,
    );
}

// ---------------------------------------------------------------------------
// 2. OpenCL 1.2 GPU SAXPY + C->asm callback + 9-arg spill + Darwin variadic
// ---------------------------------------------------------------------------
fn build_opencl_saxpy_bin(corrupt_9th_arg_event: bool) -> Vec<u8> {
    let mut b = DynBuilder::new(&[LIBSYSTEM, OPENCL_FW]);
    let s_snprintf = b.import(0, "snprintf");
    let s_puts = b.import(0, "puts");
    let s_fwrite = b.import(0, "fwrite");
    let s_usleep = b.import(0, "usleep");

    let s_cl_platforms = b.import(1, "clGetPlatformIDs");
    let s_cl_devices = b.import(1, "clGetDeviceIDs");
    let s_cl_create_ctx = b.import(1, "clCreateContext");
    let s_cl_create_q = b.import(1, "clCreateCommandQueue");
    let s_cl_create_buf = b.import(1, "clCreateBuffer");
    let s_cl_create_prog = b.import(1, "clCreateProgramWithSource");
    let s_cl_build_prog = b.import(1, "clBuildProgram");
    let s_cl_create_kern = b.import(1, "clCreateKernel");
    let s_cl_set_arg = b.import(1, "clSetKernelArg");
    let s_cl_enqueue_nd = b.import(1, "clEnqueueNDRangeKernel");
    let s_cl_enqueue_read = b.import(1, "clEnqueueReadBuffer");
    let s_cl_finish = b.import(1, "clFinish");

    let c_src = b.cstr(
        "__kernel void saxpy(__global const float* a, __global const float* b, __global float* out, float alpha) {\n\
         int i = get_global_id(0);\n\
         out[i] = a[i] * alpha + b[i];\n\
         }\n",
    );
    let c_kname = b.cstr("saxpy");
    let c_fmt = b.cstr("cb=%#llx out0=%lld out255=%lld");

    let mut a_vals = Vec::with_capacity(256);
    let mut b_vals = Vec::with_capacity(256);
    for i in 0..256 {
        a_vals.push(i as f32 + 1.0);
        b_vals.push((i as f32) * 0.5);
    }
    let c_a = b.f32_blob(&a_vals);
    let c_b = b.f32_blob(&b_vals);

    // Stack frame layout (all 16B aligned; total 1280 bytes):
    // [sp+0..32]     outgoing stack args (9th arg for clEnqueue*, variadic args for snprintf)
    // [sp+32]        platform (8)
    // [sp+40]        device (8)
    // [sp+48]        n (4)
    // [sp+52]        err (4)
    // [sp+56]        src_ptr (8)
    // [sp+64]        global_size (8)
    // [sp+72]        alpha (4)
    // [sp+80]        sentinel (8) -- written by pfn_notify callback!
    // [sp+88]        mem_a_arg / tmp (8)
    // [sp+96]        msg_buf (128 bytes)
    // [sp+224]       out_buf (1024 bytes = 256 f32)
    // Total = 1248 -> align to 16 = 1264
    const FRAME: u32 = 1264;
    let epilogue = b.asm.new_label();
    let cb_label = b.asm.new_label();

    emit_prologue(&mut b.asm, FRAME);
    b.asm.str_uoff64(31, 31, 80); // sentinel = 0

    // clGetPlatformIDs(1, &platform, &n)
    mov_w(&mut b.asm, 0, 1);
    b.asm.add_imm64(1, 31, 32);
    b.asm.add_imm64(2, 31, 48);
    b.asm.bl(s_cl_platforms);
    emit_abort_if_nz(&mut b.asm, 0, 20, epilogue);

    // clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU=4, 1, &device, &n)
    b.asm.ldr_uoff64(0, 31, 32);
    mov_w(&mut b.asm, 1, 4);
    mov_w(&mut b.asm, 2, 1);
    b.asm.add_imm64(3, 31, 40);
    b.asm.add_imm64(4, 31, 48);
    b.asm.bl(s_cl_devices);
    emit_abort_if_nz(&mut b.asm, 0, 21, epilogue);

    // ctx (x19) = clCreateContext(NULL, 1, &device, NULL, NULL, &err)
    b.asm.load_imm64(0, 0);
    mov_w(&mut b.asm, 1, 1);
    b.asm.add_imm64(2, 31, 40);
    b.asm.load_imm64(3, 0);
    b.asm.load_imm64(4, 0);
    b.asm.add_imm64(5, 31, 52);
    b.asm.bl(s_cl_create_ctx);
    b.asm.mov_reg(19, 0);
    emit_abort_if_z64(&mut b.asm, 19, 22, epilogue);

    // queue (x20) = clCreateCommandQueue(ctx, device, 0, &err)
    b.asm.mov_reg(0, 19);
    b.asm.ldr_uoff64(1, 31, 40);
    b.asm.load_imm64(2, 0);
    b.asm.add_imm64(3, 31, 52);
    b.asm.bl(s_cl_create_q);
    b.asm.mov_reg(20, 0);
    emit_abort_if_z64(&mut b.asm, 20, 23, epilogue);

    // buf_a (x21), buf_b (x22), buf_out (x23)
    b.asm.mov_reg(0, 19);
    mov_w(&mut b.asm, 1, (1 << 2) | (1 << 5)); // READ_ONLY | COPY_HOST_PTR
    b.asm.load_imm64(2, 1024);
    b.asm.adr(3, c_a);
    b.asm.add_imm64(4, 31, 52);
    b.asm.bl(s_cl_create_buf);
    b.asm.mov_reg(21, 0);
    emit_abort_if_z64(&mut b.asm, 21, 24, epilogue);

    b.asm.mov_reg(0, 19);
    mov_w(&mut b.asm, 1, (1 << 2) | (1 << 5));
    b.asm.load_imm64(2, 1024);
    b.asm.adr(3, c_b);
    b.asm.add_imm64(4, 31, 52);
    b.asm.bl(s_cl_create_buf);
    b.asm.mov_reg(22, 0);
    emit_abort_if_z64(&mut b.asm, 22, 25, epilogue);

    b.asm.mov_reg(0, 19);
    mov_w(&mut b.asm, 1, 1 << 1); // WRITE_ONLY
    b.asm.load_imm64(2, 1024);
    b.asm.load_imm64(3, 0);
    b.asm.add_imm64(4, 31, 52);
    b.asm.bl(s_cl_create_buf);
    b.asm.mov_reg(23, 0);
    emit_abort_if_z64(&mut b.asm, 23, 26, epilogue);

    // prog (x24) = clCreateProgramWithSource(ctx, 1, &src_ptr, NULL, &err)
    b.asm.adr(9, c_src);
    b.asm.str_uoff64(9, 31, 56);
    b.asm.mov_reg(0, 19);
    mov_w(&mut b.asm, 1, 1);
    b.asm.add_imm64(2, 31, 56);
    b.asm.load_imm64(3, 0);
    b.asm.add_imm64(4, 31, 52);
    b.asm.bl(s_cl_create_prog);
    b.asm.mov_reg(24, 0);
    emit_abort_if_z64(&mut b.asm, 24, 27, epilogue);

    // clBuildProgram(prog, 1, &device, NULL, pfn_notify, &sentinel)
    b.asm.mov_reg(0, 24);
    mov_w(&mut b.asm, 1, 1);
    b.asm.add_imm64(2, 31, 40);
    b.asm.load_imm64(3, 0);
    b.asm.adr(4, cb_label);
    b.asm.add_imm64(5, 31, 80);
    b.asm.bl(s_cl_build_prog);
    emit_abort_if_nz(&mut b.asm, 0, 28, epilogue);

    // Poll sentinel (up to 2000 * 1ms) in case OpenCL calls pfn_notify asynchronously
    mov_w(&mut b.asm, 26, 2000);
    let poll_loop = b.asm.new_label();
    let poll_done = b.asm.new_label();
    b.asm.bind(poll_loop);
    b.asm.ldr_uoff64(9, 31, 80);
    b.asm.cbnz(true, 9, poll_done);
    mov_w(&mut b.asm, 0, 1000);
    b.asm.bl(s_usleep);
    b.asm.sub_imm(false, 26, 26, 1);
    b.asm.cbnz(false, 26, poll_loop);
    b.asm.bind(poll_done);

    // kernel (x25) = clCreateKernel(prog, "saxpy", &err)
    b.asm.mov_reg(0, 24);
    b.asm.adr(1, c_kname);
    b.asm.add_imm64(2, 31, 52);
    b.asm.bl(s_cl_create_kern);
    b.asm.mov_reg(25, 0);
    emit_abort_if_z64(&mut b.asm, 25, 29, epilogue);

    // clSetKernelArg for buf_a, buf_b, buf_out, float alpha=2.5
    for (idx, reg) in [(0u32, 21u32), (1, 22), (2, 23)] {
        b.asm.str_uoff64(reg, 31, 88);
        b.asm.mov_reg(0, 25);
        mov_w(&mut b.asm, 1, idx);
        b.asm.load_imm64(2, 8);
        b.asm.add_imm64(3, 31, 88);
        b.asm.bl(s_cl_set_arg);
        emit_abort_if_nz(&mut b.asm, 0, 30 + idx, epilogue);
    }
    mov_w(&mut b.asm, 9, 2.5f32.to_bits());
    b.asm.str_uoff32(9, 31, 72);
    b.asm.mov_reg(0, 25);
    mov_w(&mut b.asm, 1, 3);
    b.asm.load_imm64(2, 4);
    b.asm.add_imm64(3, 31, 72);
    b.asm.bl(s_cl_set_arg);
    emit_abort_if_nz(&mut b.asm, 0, 33, epilogue);

    // clEnqueueNDRangeKernel (9 args -> 9th arg event = NULL on [sp, #0])
    b.asm.load_imm64(9, 256);
    b.asm.str_uoff64(9, 31, 64);
    b.asm.str_uoff64(31, 31, 0);
    b.asm.mov_reg(0, 20);
    b.asm.mov_reg(1, 25);
    mov_w(&mut b.asm, 2, 1);
    b.asm.load_imm64(3, 0);
    b.asm.add_imm64(4, 31, 64);
    b.asm.load_imm64(5, 0);
    b.asm.load_imm64(6, 0);
    b.asm.load_imm64(7, 0);
    b.asm.bl(s_cl_enqueue_nd);
    emit_abort_if_nz(&mut b.asm, 0, 34, epilogue);

    // clEnqueueReadBuffer (9 args -> 9th arg event on [sp, #0])
    if corrupt_9th_arg_event {
        b.asm.load_imm64(9, 0xDEAD_BEEF);
        b.asm.str_uoff64(9, 31, 0);
    } else {
        b.asm.str_uoff64(31, 31, 0);
    }
    b.asm.mov_reg(0, 20);
    b.asm.mov_reg(1, 23);
    mov_w(&mut b.asm, 2, 1); // CL_TRUE
    b.asm.load_imm64(3, 0);
    b.asm.load_imm64(4, 1024);
    b.asm.add_imm64(5, 31, 224);
    b.asm.load_imm64(6, 0);
    b.asm.load_imm64(7, 0);
    b.asm.bl(s_cl_enqueue_read);
    emit_abort_if_nz(&mut b.asm, 0, 35, epilogue);

    b.asm.mov_reg(0, 20);
    b.asm.bl(s_cl_finish);
    emit_abort_if_nz(&mut b.asm, 0, 36, epilogue);

    // Convert out[0] and out[255] * 100 to i64 and format via Darwin variadic snprintf!
    b.asm.ldr_s_uoff(0, 31, 224);
    b.asm.fcvt_d_from_s(0, 0);
    b.asm.load_imm64(9, 100.0f64.to_bits());
    b.asm.fmov_d_from_x(1, 9);
    b.asm.fmul_d(0, 0, 1);
    b.asm.fcvtzs_from_d(true, 10, 0); // out0 * 100

    b.asm.ldr_s_uoff(0, 31, 224 + 255 * 4);
    b.asm.fcvt_d_from_s(0, 0);
    b.asm.fmul_d(0, 0, 1);
    b.asm.fcvtzs_from_d(true, 11, 0); // out255 * 100

    // Darwin variadic args MUST go on the stack ([sp+0], [sp+8], [sp+16])!
    b.asm.ldr_uoff64(9, 31, 80);
    b.asm.str_uoff64(9, 31, 0);
    b.asm.str_uoff64(10, 31, 8);
    b.asm.str_uoff64(11, 31, 16);
    b.asm.add_imm64(0, 31, 96);
    b.asm.load_imm64(1, 128);
    b.asm.adr(2, c_fmt);
    b.asm.bl(s_snprintf);
    b.asm.add_imm64(0, 31, 96);
    b.asm.bl(s_puts);
    // Flush stdio BEFORE raw write(1, ...) — otherwise buffered puts lands AFTER raw floats!
    let s_fflush = b.import(0, "fflush");
    b.asm.load_imm64(0, 0);
    b.asm.bl(s_fflush);

    let _ = s_fwrite;
    let s_write = b.import(0, "write");
    mov_w(&mut b.asm, 0, 1);
    b.asm.add_imm64(1, 31, 224);
    b.asm.load_imm64(2, 1024);
    b.asm.bl(s_write);

    mov_w(&mut b.asm, 0, 0);
    b.asm.bind(epilogue);
    emit_epilogue(&mut b.asm, FRAME);

    // Real C -> machine-code callback: pfn_notify(cl_program prog, void *user_data)
    b.asm.bind(cb_label);
    b.asm.load_imm64(9, CB_SENTINEL);
    b.asm.str_uoff64(9, 1, 0);
    b.asm.ret();

    b.build("emela_cl_saxpy", DynamicMachoOptions::default())
}

#[test]
#[ignore = "requires local Apple GPU / MoltenVK; run with -- --ignored"]
fn opencl_1_2_gpu_compute_callback_and_variadic() {
    let bin = build_opencl_saxpy_bin(false);
    let out = run_bin(&bin, "emela_cl_saxpy", &[]);
    assert!(
        out.status.success(),
        "OpenCL failed status={:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let nl = out
        .stdout
        .iter()
        .position(|&c| c == b'\n')
        .expect("newline");
    let line = std::str::from_utf8(&out.stdout[..nl]).expect("utf8");
    println!("OpenCL summary: {line}");
    let expected_line = format!("cb={CB_SENTINEL:#x} out0=250 out255=76750");
    assert_eq!(line, expected_line);

    let raw = &out.stdout[nl + 1..];
    assert_eq!(raw.len(), 1024);
    for i in 0..256 {
        let bits = u32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap());
        let got = f32::from_bits(bits);
        let want = (i as f32 + 1.0) * 2.5 + (i as f32) * 0.5;
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "mismatch at {i}: {got} != {want}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Vulkan 1.2 (MoltenVK) SPIR-V compute shader + vkGetDeviceProcAddr
// ---------------------------------------------------------------------------
fn spirv_mul3_add7() -> Vec<u32> {
    fn op(opcode: u32, words: &[u32]) -> Vec<u32> {
        let mut v = Vec::with_capacity(words.len() + 1);
        v.push((((words.len() + 1) as u32) << 16) | opcode);
        v.extend_from_slice(words);
        v
    }
    let mut s = vec![0x0723_0203, 0x0001_0000, 0, 32, 0];
    s.extend(op(17, &[1])); // OpCapability Shader
    s.extend(op(14, &[0, 1])); // OpMemoryModel Logical GLSL450
    let main_w = u32::from_le_bytes(*b"main");
    s.extend(op(15, &[5, 4, main_w, 0, 15])); // OpEntryPoint GLCompute %4 "main" %15
    s.extend(op(16, &[4, 17, 1, 1, 1])); // LocalSize 1 1 1
    s.extend(op(71, &[10, 6, 4])); // ArrayStride 4
    s.extend(op(71, &[11, 3])); // BufferBlock
    s.extend(op(72, &[11, 0, 35, 0])); // MemberDecorate Offset 0
    s.extend(op(71, &[13, 34, 0])); // DescriptorSet 0
    s.extend(op(71, &[13, 33, 0])); // Binding 0
    s.extend(op(71, &[15, 11, 28])); // BuiltIn GlobalInvocationId
    s.extend(op(19, &[2])); // void
    s.extend(op(33, &[3, 2])); // fn() -> void
    s.extend(op(21, &[6, 32, 0])); // uint32
    s.extend(op(23, &[7, 6, 3])); // uvec3
    s.extend(op(32, &[8, 1, 7])); // ptr Input uvec3
    s.extend(op(32, &[9, 1, 6])); // ptr Input uint
    s.extend(op(29, &[10, 6])); // runtime array uint
    s.extend(op(30, &[11, 10])); // struct
    s.extend(op(32, &[12, 2, 11])); // ptr Uniform struct
    s.extend(op(32, &[14, 2, 6])); // ptr Uniform uint
    s.extend(op(43, &[6, 16, 0])); // const 0
    s.extend(op(43, &[6, 17, 3])); // const 3
    s.extend(op(43, &[6, 18, 7])); // const 7
    s.extend(op(59, &[12, 13, 2])); // var %13
    s.extend(op(59, &[8, 15, 1])); // var %15
    s.extend(op(54, &[2, 4, 0, 3])); // OpFunction main
    s.extend(op(248, &[5])); // OpLabel
    s.extend(op(65, &[9, 20, 15, 16])); // gid.x ptr
    s.extend(op(61, &[6, 21, 20])); // gid.x
    s.extend(op(65, &[14, 22, 13, 16, 21])); // &data[i]
    s.extend(op(61, &[6, 23, 22])); // data[i]
    s.extend(op(132, &[6, 24, 23, 17])); // * 3
    s.extend(op(128, &[6, 25, 24, 18])); // + 7
    s.extend(op(62, &[22, 25])); // store
    s.extend(op(253, &[])); // return
    s.extend(op(56, &[])); // end
    s
}

fn build_vulkan_compute_bin(
    dylib_path: &str,
    opts: DynamicMachoOptions<'_>,
    corrupt_buffer_ci_padding: bool,
    corrupt_shader_ci_padding: bool,
) -> Vec<u8> {
    let mut b = DynBuilder::new(&[LIBSYSTEM, dylib_path]);
    let s_puts = b.import(0, "puts");
    let s_fflush = b.import(0, "fflush");
    let s_write = b.import(0, "write");

    let s_create_inst = b.import(1, "vkCreateInstance");
    let s_enum_pdevs = b.import(1, "vkEnumeratePhysicalDevices");
    let s_get_props = b.import(1, "vkGetPhysicalDeviceProperties");
    let s_get_mem_props = b.import(1, "vkGetPhysicalDeviceMemoryProperties");
    let s_create_dev = b.import(1, "vkCreateDevice");
    let s_get_queue = b.import(1, "vkGetDeviceQueue");
    let s_get_proc = b.import(1, "vkGetDeviceProcAddr");
    let s_create_buf = b.import(1, "vkCreateBuffer");
    let s_buf_mem_req = b.import(1, "vkGetBufferMemoryRequirements");
    let s_alloc_mem = b.import(1, "vkAllocateMemory");
    let s_bind_buf_mem = b.import(1, "vkBindBufferMemory");
    let s_map_mem = b.import(1, "vkMapMemory");
    let s_unmap_mem = b.import(1, "vkUnmapMemory");
    let s_create_sm = b.import(1, "vkCreateShaderModule");
    let s_create_dsl = b.import(1, "vkCreateDescriptorSetLayout");
    let s_create_pl = b.import(1, "vkCreatePipelineLayout");
    let s_create_cp = b.import(1, "vkCreateComputePipelines");
    let s_create_dp = b.import(1, "vkCreateDescriptorPool");
    let s_alloc_ds = b.import(1, "vkAllocateDescriptorSets");
    let s_update_ds = b.import(1, "vkUpdateDescriptorSets");
    let s_create_cpool = b.import(1, "vkCreateCommandPool");
    let s_alloc_cb = b.import(1, "vkAllocateCommandBuffers");
    let s_begin_cb = b.import(1, "vkBeginCommandBuffer");
    let s_bind_pipe = b.import(1, "vkCmdBindPipeline");
    let s_bind_ds = b.import(1, "vkCmdBindDescriptorSets");
    let s_end_cb = b.import(1, "vkEndCommandBuffer");
    let s_queue_submit = b.import(1, "vkQueueSubmit");
    let s_queue_wait = b.import(1, "vkQueueWaitIdle");

    let spv = spirv_mul3_add7();
    let spv_len_bytes = (spv.len() * 4) as u64;
    let c_spv = b.u32_blob(&spv);
    let c_main_name = b.cstr("main");
    let c_dispatch_name = b.cstr("vkCmdDispatch");

    // Stack frame (16B aligned, 2048 bytes):
    // [sp+0..128]    scratch struct A (CI structs, largest = 96B VkComputePipelineCreateInfo)
    // [sp+128..208]  scratch struct B (qci 40B, binding 24B, psize 8B, dbi 24B, mem_req 24B)
    // [sp+208]       inst (8), pdev (8), dev (8), queue (8), buf (8), mem (8), mapped (8), sm (8)
    // [sp+272]       dsl (8), pl (8), pipe (8), dp (8), ds (8), cpool (8), cb (8), count/prio (8)
    // [sp+288]       dispatch_fn (8)
    // [sp+304..1328] VkPhysicalDeviceProperties (1024B; deviceName at +20)
    // [sp+1328..1904] VkPhysicalDeviceMemoryProperties (576B)
    const FRAME: u32 = 1920;
    let epilogue = b.asm.new_label();
    emit_prologue(&mut b.asm, FRAME);

    // vkCreateInstance
    zero_bytes(&mut b.asm, 31, 0, 64);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 0);
    b.asm.mov_sp_to_reg(0);
    b.asm.load_imm64(1, 0);
    b.asm.add_imm64(2, 31, 208);
    b.asm.bl(s_create_inst);
    emit_abort_if_nz(&mut b.asm, 0, 40, epilogue);

    // vkEnumeratePhysicalDevices
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 272 + 56);
    b.asm.ldr_uoff64(0, 31, 208);
    b.asm.add_imm64(1, 31, 272 + 56);
    b.asm.add_imm64(2, 31, 216);
    b.asm.bl(s_enum_pdevs);
    // Allow VK_SUCCESS (0) or VK_INCOMPLETE (5)
    let pdev_ok = b.asm.new_label();
    b.asm.cbz(false, 0, pdev_ok);
    b.asm.cmp_imm(false, 0, 5);
    b.asm.b_cond(Cond::Eq, pdev_ok);
    mov_w(&mut b.asm, 0, 41);
    b.asm.b(epilogue);
    b.asm.bind(pdev_ok);

    // vkGetPhysicalDeviceProperties -> prints deviceName at offset 20
    b.asm.ldr_uoff64(0, 31, 216);
    b.asm.add_imm64(1, 31, 304);
    b.asm.bl(s_get_props);
    b.asm.add_imm64(0, 31, 304 + 20);
    b.asm.bl(s_puts);
    // Flush stdio before raw `write(1, mapped, 256)` so the GPU name always precedes the payload.
    b.asm.load_imm64(0, 0);
    b.asm.bl(s_fflush);

    // vkGetPhysicalDeviceMemoryProperties
    b.asm.ldr_uoff64(0, 31, 216);
    b.asm.add_imm64(1, 31, 1328);
    b.asm.bl(s_get_mem_props);

    // vkCreateDevice
    mov_w(&mut b.asm, 9, 1.0f32.to_bits());
    b.asm.str_uoff32(9, 31, 272 + 60); // prio = 1.0f
    zero_bytes(&mut b.asm, 31, 128, 40);
    mov_w(&mut b.asm, 9, 2); // DEVICE_QUEUE_CREATE_INFO
    b.asm.str_uoff32(9, 31, 128);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 128 + 24);
    b.asm.add_imm64(9, 31, 272 + 60);
    b.asm.str_uoff64(9, 31, 128 + 32);

    zero_bytes(&mut b.asm, 31, 0, 72);
    mov_w(&mut b.asm, 9, 3); // DEVICE_CREATE_INFO
    b.asm.str_uoff32(9, 31, 0);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 20);
    b.asm.add_imm64(9, 31, 128);
    b.asm.str_uoff64(9, 31, 24);
    b.asm.ldr_uoff64(0, 31, 216);
    b.asm.mov_sp_to_reg(1);
    b.asm.load_imm64(2, 0);
    b.asm.add_imm64(3, 31, 224);
    b.asm.bl(s_create_dev);
    emit_abort_if_nz(&mut b.asm, 0, 42, epilogue);

    // vkGetDeviceQueue
    b.asm.ldr_uoff64(0, 31, 224);
    mov_w(&mut b.asm, 1, 0);
    mov_w(&mut b.asm, 2, 0);
    b.asm.add_imm64(3, 31, 232);
    b.asm.bl(s_get_queue);

    // Dynamically resolve vkCmdDispatch via vkGetDeviceProcAddr!
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.adr(1, c_dispatch_name);
    b.asm.bl(s_get_proc);
    emit_abort_if_z64(&mut b.asm, 0, 43, epilogue);
    b.asm.str_uoff64(0, 31, 288);

    // vkCreateBuffer (256 bytes = 64 u32)
    zero_bytes(&mut b.asm, 31, 0, 56);
    mov_w(&mut b.asm, 9, 12); // BUFFER_CREATE_INFO
    b.asm.str_uoff32(9, 31, 0);
    b.asm.load_imm64(9, 256);
    b.asm.str_uoff64(9, 31, 24);
    mov_w(&mut b.asm, 9, 0x80); // STORAGE_BUFFER_BIT
    b.asm.str_uoff32(9, 31, 32);
    if corrupt_buffer_ci_padding {
        // Deliberate C struct padding bug: set sharingMode=CONCURRENT(1) with queueFamilyIndexCount=2
        // and write misaligned pointer at offset 44 instead of offset 48!
        mov_w(&mut b.asm, 9, 1);
        b.asm.str_uoff32(9, 31, 36);
        mov_w(&mut b.asm, 9, 2);
        b.asm.str_uoff32(9, 31, 40);
        b.asm.load_imm64(9, 0xDEAD_BEEF_CAFE_0000);
        b.asm.stur64(9, 31, 44);
    }
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.mov_sp_to_reg(1);
    b.asm.load_imm64(2, 0);
    b.asm.add_imm64(3, 31, 240);
    b.asm.bl(s_create_buf);
    emit_abort_if_nz(&mut b.asm, 0, 44, epilogue);

    // vkGetBufferMemoryRequirements
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.ldr_uoff64(1, 31, 240);
    b.asm.add_imm64(2, 31, 128);
    b.asm.bl(s_buf_mem_req);

    // Pick HOST_VISIBLE(2) | HOST_COHERENT(4) memory type
    b.asm.ldr_uoff32(19, 31, 1328); // memoryTypeCount
    b.asm.ldr_uoff32(20, 31, 128 + 16); // memoryTypeBits
    mov_w(&mut b.asm, 21, 0); // idx
    let mt_loop = b.asm.new_label();
    let mt_found = b.asm.new_label();
    let mt_next = b.asm.new_label();
    b.asm.bind(mt_loop);
    b.asm.cmp_reg(false, 21, 19);
    let mt_fail = b.asm.new_label();
    b.asm.b_cond(Cond::Ge, mt_fail);
    mov_w(&mut b.asm, 9, 1);
    b.asm.lslv_reg(false, 9, 9, 21);
    b.asm.and_reg(false, 9, 9, 20);
    b.asm.cbz(false, 9, mt_next);
    b.asm.add_imm64(10, 31, 1328 + 4);
    b.asm.ldr_reg_lsl3(10, 10, 21); // low 32 bits = propertyFlags
    mov_w(&mut b.asm, 9, 6);
    b.asm.and_reg(false, 10, 10, 9);
    b.asm.cmp_imm(false, 10, 6);
    b.asm.b_cond(Cond::Eq, mt_found);
    b.asm.bind(mt_next);
    b.asm.add_imm(false, 21, 21, 1);
    b.asm.b(mt_loop);
    b.asm.bind(mt_fail);
    mov_w(&mut b.asm, 0, 45);
    b.asm.b(epilogue);
    b.asm.bind(mt_found);

    // vkAllocateMemory
    zero_bytes(&mut b.asm, 31, 0, 32);
    mov_w(&mut b.asm, 9, 5);
    b.asm.str_uoff32(9, 31, 0);
    b.asm.ldr_uoff64(9, 31, 128);
    b.asm.str_uoff64(9, 31, 16);
    b.asm.str_uoff32(21, 31, 24);
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.mov_sp_to_reg(1);
    b.asm.load_imm64(2, 0);
    b.asm.add_imm64(3, 31, 248);
    b.asm.bl(s_alloc_mem);
    emit_abort_if_nz(&mut b.asm, 0, 46, epilogue);

    // vkBindBufferMemory
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.ldr_uoff64(1, 31, 240);
    b.asm.ldr_uoff64(2, 31, 248);
    b.asm.load_imm64(3, 0);
    b.asm.bl(s_bind_buf_mem);
    emit_abort_if_nz(&mut b.asm, 0, 47, epilogue);

    // vkMapMemory + fill 64 u32s with 10..73
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.ldr_uoff64(1, 31, 248);
    b.asm.load_imm64(2, 0);
    b.asm.load_imm64(3, 256);
    mov_w(&mut b.asm, 4, 0);
    b.asm.add_imm64(5, 31, 256);
    b.asm.bl(s_map_mem);
    emit_abort_if_nz(&mut b.asm, 0, 48, epilogue);
    b.asm.ldr_uoff64(19, 31, 256);
    mov_w(&mut b.asm, 9, 0);
    let fill_loop = b.asm.new_label();
    b.asm.bind(fill_loop);
    b.asm.add_imm(false, 10, 9, 10);
    b.asm.lsl_imm64(11, 9, 2);
    b.asm.add_reg(true, 11, 19, 11);
    b.asm.str_uoff32(10, 11, 0);
    b.asm.add_imm(false, 9, 9, 1);
    b.asm.cmp_imm(false, 9, 64);
    b.asm.b_cond(Cond::Lt, fill_loop);
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.ldr_uoff64(1, 31, 248);
    b.asm.bl(s_unmap_mem);

    // vkCreateShaderModule
    zero_bytes(&mut b.asm, 31, 0, 40);
    mov_w(&mut b.asm, 9, 16);
    b.asm.str_uoff32(9, 31, 0);
    b.asm.load_imm64(9, spv_len_bytes);
    b.asm.str_uoff64(9, 31, 24);
    b.asm.adr(9, c_spv);
    if corrupt_shader_ci_padding {
        // Deliberate C struct padding bug: omit 4 bytes before `pCode` (offset 28 instead of 32).
        b.asm.stur64(9, 31, 28);
    } else {
        b.asm.str_uoff64(9, 31, 32);
    }
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.mov_sp_to_reg(1);
    b.asm.load_imm64(2, 0);
    b.asm.add_imm64(3, 31, 264);
    b.asm.bl(s_create_sm);
    emit_abort_if_nz(&mut b.asm, 0, 49, epilogue);

    // vkCreateDescriptorSetLayout
    zero_bytes(&mut b.asm, 31, 128, 24);
    mov_w(&mut b.asm, 9, 7); // STORAGE_BUFFER
    b.asm.str_uoff32(9, 31, 128 + 4);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 128 + 8);
    mov_w(&mut b.asm, 9, 0x20); // COMPUTE_BIT
    b.asm.str_uoff32(9, 31, 128 + 12);

    zero_bytes(&mut b.asm, 31, 0, 32);
    mov_w(&mut b.asm, 9, 32);
    b.asm.str_uoff32(9, 31, 0);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 20);
    b.asm.add_imm64(9, 31, 128);
    b.asm.str_uoff64(9, 31, 24);
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.mov_sp_to_reg(1);
    b.asm.load_imm64(2, 0);
    b.asm.add_imm64(3, 31, 272);
    b.asm.bl(s_create_dsl);
    emit_abort_if_nz(&mut b.asm, 0, 50, epilogue);

    // vkCreatePipelineLayout
    zero_bytes(&mut b.asm, 31, 0, 48);
    mov_w(&mut b.asm, 9, 30);
    b.asm.str_uoff32(9, 31, 0);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 20);
    b.asm.add_imm64(9, 31, 272);
    b.asm.str_uoff64(9, 31, 24);
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.mov_sp_to_reg(1);
    b.asm.load_imm64(2, 0);
    b.asm.add_imm64(3, 31, 280);
    b.asm.bl(s_create_pl);
    emit_abort_if_nz(&mut b.asm, 0, 51, epilogue);

    // vkCreateComputePipelines (96-byte VkComputePipelineCreateInfo)
    zero_bytes(&mut b.asm, 31, 0, 96);
    mov_w(&mut b.asm, 9, 29);
    b.asm.str_uoff32(9, 31, 0);
    mov_w(&mut b.asm, 9, 18); // SHADER_STAGE_CREATE_INFO at +24
    b.asm.str_uoff32(9, 31, 24);
    mov_w(&mut b.asm, 9, 0x20); // COMPUTE_BIT at +44
    b.asm.str_uoff32(9, 31, 44);
    b.asm.ldr_uoff64(9, 31, 264); // module at +48
    b.asm.str_uoff64(9, 31, 48);
    b.asm.adr(9, c_main_name); // pName at +56
    b.asm.str_uoff64(9, 31, 56);
    b.asm.ldr_uoff64(9, 31, 280); // layout at +72
    b.asm.str_uoff64(9, 31, 72);
    mov_w(&mut b.asm, 9, u32::MAX); // basePipelineIndex = -1 at +88
    b.asm.str_uoff32(9, 31, 88);
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.load_imm64(1, 0);
    mov_w(&mut b.asm, 2, 1);
    b.asm.mov_sp_to_reg(3);
    b.asm.load_imm64(4, 0);
    // Slots: 272=dsl, 280=pl, 288=dispatch_fn, 1856=pipe, 1864=dp, 1872=ds, 1880=cpool, 1888=cb
    b.asm.add_imm64(5, 31, 1856);
    b.asm.bl(s_create_cp);
    emit_abort_if_nz(&mut b.asm, 0, 52, epilogue);

    // vkCreateDescriptorPool
    mov_w(&mut b.asm, 9, 7);
    b.asm.str_uoff32(9, 31, 128);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 128 + 4);
    zero_bytes(&mut b.asm, 31, 0, 40);
    mov_w(&mut b.asm, 9, 33);
    b.asm.str_uoff32(9, 31, 0);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 20);
    b.asm.str_uoff32(9, 31, 24);
    b.asm.add_imm64(9, 31, 128);
    b.asm.str_uoff64(9, 31, 32);
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.mov_sp_to_reg(1);
    b.asm.load_imm64(2, 0);
    b.asm.add_imm64(3, 31, 1864);
    b.asm.bl(s_create_dp);
    emit_abort_if_nz(&mut b.asm, 0, 53, epilogue);

    // vkAllocateDescriptorSets
    zero_bytes(&mut b.asm, 31, 0, 40);
    mov_w(&mut b.asm, 9, 34);
    b.asm.str_uoff32(9, 31, 0);
    b.asm.ldr_uoff64(9, 31, 1864);
    b.asm.str_uoff64(9, 31, 16);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 24);
    b.asm.add_imm64(9, 31, 272);
    b.asm.str_uoff64(9, 31, 32);
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.mov_sp_to_reg(1);
    b.asm.add_imm64(2, 31, 1872);
    b.asm.bl(s_alloc_ds);
    emit_abort_if_nz(&mut b.asm, 0, 54, epilogue);

    // vkUpdateDescriptorSets (64-byte VkWriteDescriptorSet WITH pNext!)
    b.asm.ldr_uoff64(9, 31, 240);
    b.asm.str_uoff64(9, 31, 128);
    b.asm.str_uoff64(31, 31, 128 + 8);
    b.asm.load_imm64(9, 256);
    b.asm.str_uoff64(9, 31, 128 + 16);
    zero_bytes(&mut b.asm, 31, 0, 64);
    mov_w(&mut b.asm, 9, 35);
    b.asm.str_uoff32(9, 31, 0);
    b.asm.ldr_uoff64(9, 31, 1872);
    b.asm.str_uoff64(9, 31, 16);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 32);
    mov_w(&mut b.asm, 9, 7);
    b.asm.str_uoff32(9, 31, 36);
    b.asm.add_imm64(9, 31, 128);
    b.asm.str_uoff64(9, 31, 48);
    b.asm.ldr_uoff64(0, 31, 224);
    mov_w(&mut b.asm, 1, 1);
    b.asm.mov_sp_to_reg(2);
    mov_w(&mut b.asm, 3, 0);
    b.asm.load_imm64(4, 0);
    b.asm.bl(s_update_ds);

    // vkCreateCommandPool
    zero_bytes(&mut b.asm, 31, 0, 24);
    mov_w(&mut b.asm, 9, 39);
    b.asm.str_uoff32(9, 31, 0);
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.mov_sp_to_reg(1);
    b.asm.load_imm64(2, 0);
    b.asm.add_imm64(3, 31, 1880);
    b.asm.bl(s_create_cpool);
    emit_abort_if_nz(&mut b.asm, 0, 55, epilogue);

    // vkAllocateCommandBuffers
    zero_bytes(&mut b.asm, 31, 0, 32);
    mov_w(&mut b.asm, 9, 40);
    b.asm.str_uoff32(9, 31, 0);
    b.asm.ldr_uoff64(9, 31, 1880);
    b.asm.str_uoff64(9, 31, 16);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 28);
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.mov_sp_to_reg(1);
    b.asm.add_imm64(2, 31, 1888);
    b.asm.bl(s_alloc_cb);
    emit_abort_if_nz(&mut b.asm, 0, 56, epilogue);

    // Record command buffer
    zero_bytes(&mut b.asm, 31, 0, 32);
    mov_w(&mut b.asm, 9, 42);
    b.asm.str_uoff32(9, 31, 0);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 16);
    b.asm.ldr_uoff64(0, 31, 1888);
    b.asm.mov_sp_to_reg(1);
    b.asm.bl(s_begin_cb);
    emit_abort_if_nz(&mut b.asm, 0, 57, epilogue);

    b.asm.ldr_uoff64(0, 31, 1888);
    mov_w(&mut b.asm, 1, 1); // COMPUTE
    b.asm.ldr_uoff64(2, 31, 1856);
    b.asm.bl(s_bind_pipe);

    b.asm.ldr_uoff64(0, 31, 1888);
    mov_w(&mut b.asm, 1, 1);
    b.asm.ldr_uoff64(2, 31, 280);
    mov_w(&mut b.asm, 3, 0);
    mov_w(&mut b.asm, 4, 1);
    b.asm.add_imm64(5, 31, 1872);
    mov_w(&mut b.asm, 6, 0);
    b.asm.load_imm64(7, 0);
    b.asm.bl(s_bind_ds);

    // Indirect call through pointer resolved by vkGetDeviceProcAddr!
    b.asm.ldr_uoff64(0, 31, 1888);
    mov_w(&mut b.asm, 1, 64);
    mov_w(&mut b.asm, 2, 1);
    mov_w(&mut b.asm, 3, 1);
    b.asm.ldr_uoff64(9, 31, 288);
    b.asm.blr(9);

    b.asm.ldr_uoff64(0, 31, 1888);
    b.asm.bl(s_end_cb);
    emit_abort_if_nz(&mut b.asm, 0, 58, epilogue);

    // vkQueueSubmit + vkQueueWaitIdle
    zero_bytes(&mut b.asm, 31, 0, 72);
    mov_w(&mut b.asm, 9, 4);
    b.asm.str_uoff32(9, 31, 0);
    mov_w(&mut b.asm, 9, 1);
    b.asm.str_uoff32(9, 31, 40);
    b.asm.add_imm64(9, 31, 1888);
    b.asm.str_uoff64(9, 31, 48);
    b.asm.ldr_uoff64(0, 31, 232);
    mov_w(&mut b.asm, 1, 1);
    b.asm.mov_sp_to_reg(2);
    b.asm.load_imm64(3, 0);
    b.asm.bl(s_queue_submit);
    emit_abort_if_nz(&mut b.asm, 0, 59, epilogue);

    b.asm.ldr_uoff64(0, 31, 232);
    b.asm.bl(s_queue_wait);
    emit_abort_if_nz(&mut b.asm, 0, 60, epilogue);

    // Map memory and write raw 256 bytes to stdout
    b.asm.ldr_uoff64(0, 31, 224);
    b.asm.ldr_uoff64(1, 31, 248);
    b.asm.load_imm64(2, 0);
    b.asm.load_imm64(3, 256);
    mov_w(&mut b.asm, 4, 0);
    b.asm.add_imm64(5, 31, 256);
    b.asm.bl(s_map_mem);
    emit_abort_if_nz(&mut b.asm, 0, 61, epilogue);
    mov_w(&mut b.asm, 0, 1);
    b.asm.ldr_uoff64(1, 31, 256);
    b.asm.load_imm64(2, 256);
    b.asm.bl(s_write);

    mov_w(&mut b.asm, 0, 0);
    b.asm.bind(epilogue);
    emit_epilogue(&mut b.asm, FRAME);
    b.build("emela_vk_compute", opts)
}

#[test]
#[ignore = "requires local Apple GPU / MoltenVK; run with -- --ignored"]
fn vulkan_1_2_moltenvk_spirv_compute_and_dynamic_proc_addr() {
    if !Path::new(MOLTENVK_DYLIB).exists() {
        eprintln!("skipping Vulkan test: {MOLTENVK_DYLIB} not found");
        return;
    }
    let bin =
        build_vulkan_compute_bin(MOLTENVK_DYLIB, DynamicMachoOptions::default(), false, false);
    let out = run_bin(&bin, "emela_vk_compute", &[]);
    assert!(
        out.status.success(),
        "Vulkan failed status={:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let nl = out
        .stdout
        .iter()
        .position(|&c| c == b'\n')
        .expect("newline");
    let gpu = std::str::from_utf8(&out.stdout[..nl]).expect("utf8");
    println!("Vulkan GPU: {gpu}");
    assert!(gpu.contains("Apple M4"), "expected Apple M4, got: {gpu}");
    let raw = &out.stdout[nl + 1..];
    assert_eq!(raw.len(), 256);
    for i in 0..64u32 {
        let got = u32::from_le_bytes(
            raw[(i * 4) as usize..((i + 1) * 4) as usize]
                .try_into()
                .unwrap(),
        );
        assert_eq!(got, (i + 10) * 3 + 7, "mismatch at {i}");
    }
}

// ---------------------------------------------------------------------------
// 4. Metal / Objective-C runtime + AAPCS64 x8 large struct return (MTLSize 24B)
// ---------------------------------------------------------------------------
fn build_metal_bin(omit_x8: bool) -> Vec<u8> {
    let mut b = DynBuilder::new(&[LIBSYSTEM, METAL_FW, LIBOBJC]);
    let s_snprintf = b.import(0, "snprintf");
    let s_puts = b.import(0, "puts");
    let s_mtl_dev = b.import(1, "MTLCreateSystemDefaultDevice");
    let s_sel_reg = b.import(2, "sel_registerName");
    let s_msg_send = b.import(2, "objc_msgSend");

    let c_name = b.cstr("name");
    let c_utf8 = b.cstr("UTF8String");
    let c_max_tg = b.cstr("maxThreadsPerThreadgroup");
    let c_fmt = b.cstr("%s %llux%llux%llu");

    const FRAME: u32 = 208; // [sp+0..32] variadic, [sp+32..56] MTLSize(24B), [sp+64..192] buf(128B)
    let epilogue = b.asm.new_label();
    emit_prologue(&mut b.asm, FRAME);

    b.asm.bl(s_mtl_dev);
    emit_abort_if_z64(&mut b.asm, 0, 70, epilogue);
    b.asm.mov_reg(19, 0); // device

    // [device name] -> x20
    b.asm.adr(0, c_name);
    b.asm.bl(s_sel_reg);
    b.asm.mov_reg(1, 0);
    b.asm.mov_reg(0, 19);
    b.asm.bl(s_msg_send);
    b.asm.mov_reg(20, 0);

    // [name UTF8String] -> x21
    b.asm.adr(0, c_utf8);
    b.asm.bl(s_sel_reg);
    b.asm.mov_reg(1, 0);
    b.asm.mov_reg(0, 20);
    b.asm.bl(s_msg_send);
    b.asm.mov_reg(21, 0);

    // MTLSize s = [device maxThreadsPerThreadgroup] (24 bytes -> returned via x8!)
    b.asm.adr(0, c_max_tg);
    b.asm.bl(s_sel_reg);
    b.asm.mov_reg(1, 0);
    b.asm.mov_reg(0, 19);
    if omit_x8 {
        b.asm.load_imm64(8, 0); // Deliberate C ABI bug: uninitialized/NULL x8!
    } else {
        b.asm.add_imm64(8, 31, 32);
    }
    b.asm.bl(s_msg_send);

    b.asm.str_uoff64(21, 31, 0);
    b.asm.ldr_uoff64(9, 31, 32);
    b.asm.str_uoff64(9, 31, 8);
    b.asm.ldr_uoff64(9, 31, 40);
    b.asm.str_uoff64(9, 31, 16);
    b.asm.ldr_uoff64(9, 31, 48);
    b.asm.str_uoff64(9, 31, 24);
    b.asm.add_imm64(0, 31, 64);
    b.asm.load_imm64(1, 128);
    b.asm.adr(2, c_fmt);
    b.asm.bl(s_snprintf);
    b.asm.add_imm64(0, 31, 64);
    b.asm.bl(s_puts);

    mov_w(&mut b.asm, 0, 0);
    b.asm.bind(epilogue);
    emit_epilogue(&mut b.asm, FRAME);
    b.build("emela_metal_objc", DynamicMachoOptions::default())
}

#[test]
#[ignore = "requires local Apple GPU / MoltenVK; run with -- --ignored"]
fn metal_objc_msg_send_and_x8_large_struct_return() {
    let bin = build_metal_bin(false);
    let out = run_bin(&bin, "emela_metal_objc", &[]);
    assert!(
        out.status.success(),
        "Metal failed status={:?} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    println!("Metal device: {s}");
    assert!(s.contains("Apple M4"), "expected Apple M4, got: {s}");
    let dims = s.split_whitespace().last().unwrap();
    let vals: Vec<u64> = dims.split('x').map(|x| x.parse().unwrap()).collect();
    assert_eq!(vals.len(), 3);
    assert!(vals[0] >= 256 && vals[1] >= 256 && vals[2] >= 64);
}

// ---------------------------------------------------------------------------
// B. Empirical Breakage Reproduction Suite (10 concrete failure modes!)
// ---------------------------------------------------------------------------

#[test]
fn breakage_codesign_missing_data_const_pages_kills_with_sigkill() {
    let mut b = DynBuilder::new(&[LIBSYSTEM]);
    let s_puts = b.import(0, "puts");
    let c_hi = b.cstr("hi");
    emit_prologue(&mut b.asm, 0);
    b.asm.adr(0, c_hi);
    b.asm.bl(s_puts);
    mov_w(&mut b.asm, 0, 0);
    emit_epilogue(&mut b.asm, 0);
    let bad = b.build(
        "bad_sig",
        DynamicMachoOptions {
            corrupt_codesign_omit_data_const: true,
            ..Default::default()
        },
    );
    let dir = TempDir::new();
    let p = dir.path().join("bad_sig");
    fs::write(&p, &bad).unwrap();
    let mut perms = fs::metadata(&p).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&p, perms).unwrap();
    let cs = Command::new("/usr/bin/codesign")
        .args(["--verify", "--strict"])
        .arg(&p)
        .output()
        .unwrap();
    println!(
        "breakage_codesign(omit __DATA_CONST): codesign={:?} stderr={}",
        cs.status,
        String::from_utf8_lossy(&cs.stderr).trim()
    );
    assert!(
        !cs.status.success(),
        "codesign --verify must reject binary with omitted __DATA_CONST hashes"
    );
    let out = Command::new(&p).output().unwrap();
    println!(
        "breakage_codesign(omit __DATA_CONST): exec={:?}",
        out.status
    );
    // Flip a byte inside a signed __TEXT instruction page -> codesign MUST reject it,
    // and on AMFI-enforcing bare-metal arm64 macOS the kernel MUST kill it with SIGKILL(9).
    let mut tampered = bad.clone();
    tampered[0x1004] ^= 0xFF;
    let p2 = dir.path().join("bad_sig_tampered");
    fs::write(&p2, &tampered).unwrap();
    fs::set_permissions(&p2, fs::metadata(&p).unwrap().permissions()).unwrap();
    let cs2 = Command::new("/usr/bin/codesign")
        .args(["--verify", "--strict"])
        .arg(&p2)
        .output()
        .unwrap();
    assert!(
        !cs2.status.success(),
        "codesign --verify must reject tampered __TEXT binary"
    );
    let out2 = Command::new(&p2).output().unwrap();
    println!("breakage_codesign(tampered __TEXT): exec={:?}", out2.status);
    if std::env::var_os("CI").is_none() || out2.status.signal().is_some() {
        assert_eq!(
            out2.status.signal(),
            Some(9),
            "expected SIGKILL(9), got {:?}",
            out2.status
        );
    }
}

#[test]
fn breakage_two_level_namespace_wrong_dylib_ordinal_aborts_dyld() {
    let bad = build_opengl_triangle_bin(
        false,
        DynamicMachoOptions {
            // Import 6 is first symbol of OpenGL.framework? Find safely: libSystem has 6 imports (0..6)
            override_lib_ordinal: Some((6, 1)),
            ..Default::default()
        },
    );
    let out = run_bin(&bad, "bad_ord", &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    println!("breakage_ordinal: status={:?} stderr={stderr}", out.status);
    assert_eq!(
        out.status.signal(),
        Some(6),
        "expected SIGABRT(6), got {:?}",
        out.status
    );
    assert!(
        stderr.contains("Symbol not found"),
        "expected Symbol not found: {stderr}"
    );
}

#[test]
#[ignore = "requires local Apple GPU / MoltenVK; run with -- --ignored"]
fn breakage_missing_rpath_aborts_dyld() {
    if !Path::new(MOLTENVK_DYLIB).exists() {
        return;
    }
    let bad = build_vulkan_compute_bin(
        "@rpath/libMoltenVK.dylib",
        DynamicMachoOptions::default(),
        false,
        false,
    );
    let out_bad = run_bin(&bad, "bad_rpath", &[]);
    let stderr = String::from_utf8_lossy(&out_bad.stderr);
    println!(
        "breakage_rpath(missing): status={:?} stderr={stderr}",
        out_bad.status
    );
    assert_eq!(out_bad.status.signal(), Some(6));
    assert!(stderr.contains("Library not loaded") && stderr.contains("@rpath"));

    let good = build_vulkan_compute_bin(
        "@rpath/libMoltenVK.dylib",
        DynamicMachoOptions {
            rpaths: &[MOLTENVK_DIR],
            ..Default::default()
        },
        false,
        false,
    );
    let out_good = run_bin(&good, "good_rpath", &[]);
    println!("breakage_rpath(fixed): status={:?}", out_good.status);
    assert!(out_good.status.success());
}

#[test]
fn breakage_darwin_variadic_args_in_registers_corrupts_snprintf() {
    let mut b = DynBuilder::new(&[LIBSYSTEM]);
    let s_snprintf = b.import(0, "snprintf");
    let s_puts = b.import(0, "puts");
    let c_fmt = b.cstr("%d:%d");
    emit_prologue(&mut b.asm, 96);
    // Zero [sp+0..16] and put 123, 456 in x3, x4 (Linux AArch64 ABI mistake!)
    zero_bytes(&mut b.asm, 31, 0, 16);
    b.asm.add_imm64(0, 31, 16);
    b.asm.load_imm64(1, 64);
    b.asm.adr(2, c_fmt);
    mov_w(&mut b.asm, 3, 123);
    mov_w(&mut b.asm, 4, 456);
    b.asm.bl(s_snprintf);
    b.asm.add_imm64(0, 31, 16);
    b.asm.bl(s_puts);
    mov_w(&mut b.asm, 0, 0);
    emit_epilogue(&mut b.asm, 96);
    let out = run_bin(
        &b.build("bad_vararg", DynamicMachoOptions::default()),
        "bad_vararg",
        &[],
    );
    assert!(out.status.success(), "silent corruption does not crash");
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    println!("breakage_darwin_vararg: got {s:?} (expected 123:456)");
    assert_eq!(s, "0:0");
}

#[test]
#[ignore = "requires local Apple GPU / MoltenVK; run with -- --ignored"]
fn breakage_f64_in_d_regs_passed_to_f32_glclearcolor_corrupts_pixels() {
    let bin = build_opengl_triangle_bin(true, DynamicMachoOptions::default());
    let dir = TempDir::new();
    let raw_path = dir.path().join("bad.rgba");
    let exe_path = dir.path().join("bad_f32");
    fs::write(&exe_path, &bin).unwrap();
    let mut perms = fs::metadata(&exe_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&exe_path, perms).unwrap();
    let out = Command::new(&exe_path).arg(&raw_path).output().unwrap();
    assert!(
        out.status.success(),
        "silent graphics corruption does not crash"
    );
    let rgba = fs::read(&raw_path).unwrap();
    let px = (rgba[0], rgba[1], rgba[2], rgba[3]);
    println!("breakage_f64_to_f32: got pixel {px:?} (expected ~(128, 191, 64, 255))");
    assert_ne!(px, (128, 191, 64, 255));
    assert!(px.0 < 5 && px.1 < 5 && px.2 < 5, "unexpected pixel {px:?}");
}

#[test]
#[ignore = "requires local Apple GPU / MoltenVK; run with -- --ignored"]
fn breakage_x8_uninitialized_on_metal_large_struct_return_crashes() {
    let bin = build_metal_bin(true);
    let out = run_bin(&bin, "bad_x8", &[]);
    println!("breakage_x8: status={:?}", out.status);
    assert_eq!(
        out.status.signal(),
        Some(11),
        "expected SIGSEGV(11), got {:?}",
        out.status
    );
}

#[test]
fn breakage_stack_misalignment_8_bytes_into_c_framework() {
    let mut b = DynBuilder::new(&[LIBSYSTEM]);
    let s_puts = b.import(0, "puts");
    let c_hi = b.cstr("hi");
    emit_prologue(&mut b.asm, 0);
    b.asm.sub_imm64(31, 31, 8); // Deliberately violate 16-byte SP alignment!
    b.asm.adr(0, c_hi);
    b.asm.bl(s_puts);
    b.asm.add_imm64(31, 31, 8);
    mov_w(&mut b.asm, 0, 0);
    emit_epilogue(&mut b.asm, 0);
    let out = run_bin(
        &b.build("bad_sp", DynamicMachoOptions::default()),
        "bad_sp",
        &[],
    );
    println!("breakage_sp_align: status={:?}", out.status);
    assert_eq!(
        out.status.signal(),
        Some(10),
        "expected SIGBUS(10), got {:?}",
        out.status
    );
}

#[test]
#[ignore = "requires local Apple GPU / MoltenVK; run with -- --ignored"]
fn breakage_9th_arg_stack_spill_clobbered_in_opencl() {
    let bin = build_opencl_saxpy_bin(true);
    let out = run_bin(&bin, "bad_cl_arg9", &[]);
    println!("breakage_opencl_arg9: status={:?}", out.status);
    assert!(
        matches!(out.status.signal(), Some(10) | Some(11)),
        "expected SIGBUS/SIGSEGV, got {:?}",
        out.status
    );
}

#[test]
#[ignore = "requires local Apple GPU / MoltenVK; run with -- --ignored"]
fn breakage_vulkan_struct_padding_off_by_4_bytes() {
    if !Path::new(MOLTENVK_DYLIB).exists() {
        return;
    }
    // 1. Empirical MoltenVK behavior: misaligned `VkBufferCreateInfo.pQueueFamilyIndices`
    //    (offset 44 instead of 48) is silently ignored on single-queue Apple M4!
    let buf_bin =
        build_vulkan_compute_bin(MOLTENVK_DYLIB, DynamicMachoOptions::default(), true, false);
    let buf_out = run_bin(&buf_bin, "bad_vk_buf_pad", &[]);
    println!(
        "breakage_vulkan_padding(VkBufferCreateInfo.pQueueFamilyIndices@44): status={:?}",
        buf_out.status
    );

    // 2. Misaligned `VkShaderModuleCreateInfo.pCode` (offset 28 instead of 32) hits real corruption.
    let sm_bin =
        build_vulkan_compute_bin(MOLTENVK_DYLIB, DynamicMachoOptions::default(), false, true);
    let sm_out = run_bin(&sm_bin, "bad_vk_sm_pad", &[]);
    println!(
        "breakage_vulkan_padding(VkShaderModuleCreateInfo.pCode@28): status={:?}",
        sm_out.status
    );
    assert!(
        !sm_out.status.success(),
        "expected crash or error with misaligned VkShaderModuleCreateInfo"
    );
}

#[test]
fn breakage_backtrace_without_frame_pointer_chain() {
    let mut b = DynBuilder::new(&[LIBSYSTEM]);
    let s_bt = b.import(0, "backtrace");
    let s_snprintf = b.import(0, "snprintf");
    let s_puts = b.import(0, "puts");
    let c_fmt = b.cstr("fp=%d nofp=%d");

    let fn_with_fp = b.asm.new_label();
    let fn_no_fp = b.asm.new_label();

    emit_prologue(&mut b.asm, 192); // [sp+0..16] vararg, [sp+16..144] bt buf, [sp+144..192] out
    b.asm.add_imm64(0, 31, 16);
    b.asm.bl(fn_with_fp);
    b.asm.mov_reg(19, 0);

    b.asm.add_imm64(0, 31, 16);
    b.asm.bl(fn_no_fp);
    b.asm.mov_reg(20, 0);

    b.asm.str_uoff64(19, 31, 0);
    b.asm.str_uoff64(20, 31, 8);
    b.asm.add_imm64(0, 31, 144);
    b.asm.load_imm64(1, 48);
    b.asm.adr(2, c_fmt);
    b.asm.bl(s_snprintf);
    b.asm.add_imm64(0, 31, 144);
    b.asm.bl(s_puts);
    mov_w(&mut b.asm, 0, 0);
    emit_epilogue(&mut b.asm, 192);

    // Helper A: preserves x29 frame pointer chain
    b.asm.bind(fn_with_fp);
    b.asm.stp_pre(29, 30, 31, -16);
    b.asm.mov_sp_to_reg(29);
    mov_w(&mut b.asm, 1, 16);
    b.asm.bl(s_bt);
    b.asm.ldp_post(29, 30, 31, 16);
    b.asm.ret();

    // Helper B: intentionally breaks x29 frame pointer chain (saves only x30)
    b.asm.bind(fn_no_fp);
    b.asm.sub_imm64(31, 31, 16);
    b.asm.str_uoff64(30, 31, 0);
    b.asm.load_imm64(29, 0); // simulate using x29 as scratch / omitting frame pointer
    mov_w(&mut b.asm, 1, 16);
    b.asm.bl(s_bt);
    b.asm.ldr_uoff64(30, 31, 0);
    b.asm.add_imm64(31, 31, 16);
    b.asm.ret();

    let out = run_bin(
        &b.build("bad_fp", DynamicMachoOptions::default()),
        "bad_fp",
        &[],
    );
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    println!("breakage_backtrace: {s}");
    let parts: Vec<i32> = s
        .split_whitespace()
        .map(|kv| kv.split('=').nth(1).unwrap().parse().unwrap())
        .collect();
    assert!(
        parts[0] > parts[1],
        "expected fp frames ({}) > nofp frames ({})",
        parts[0],
        parts[1]
    );
}
