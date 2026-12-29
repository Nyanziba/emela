//! Internal OS, TCP socket, raw memory, and RC-backed scratch intrinsics (`__asm_rt_*`) for
//! AArch64 (`Platform::MacOsArm64` and `Platform::LinuxAarch64`).
//!
//! Strictly reachable only through compiler-owned trusted runtime compilation
//! (`compile_trusted_runtime_program`); user `@external(c, "__asm_rt_*")` declarations are
//! rejected with `E5001` by frontend reachability.

use super::AArch64Emitter;
use crate::isa::aarch64::Cond;
use crate::platform::Platform;
use crate::{AsmError, AsmErrorKind};

impl AArch64Emitter<'_> {
    fn emit_bsd_or_linux_syscall(&mut self, macos_nr: u16, linux_nr: u16) {
        match self.platform {
            Platform::MacOsArm64 => {
                self.buf.movz(16, macos_nr, 0);
                self.buf.svc(0x80);
                let ok = self.buf.new_label();
                self.buf.b_cond(Cond::Cc, ok);
                self.buf.neg_reg(true, 0, 0); // convert BSD +errno (CF=1) to -errno
                self.buf.bind(ok);
            }
            Platform::LinuxAarch64 => {
                self.buf.movz(8, linux_nr, 0);
                self.buf.svc(0);
            }
            Platform::LinuxX86_64
            | Platform::WindowsX86_64
            | Platform::Stm32G473Rc
            | Platform::CortexM4Qemu
            | Platform::Stm32G473RcObj => {
                unreachable!("AArch64 emitter only handles ARM64 platforms")
            }
        }
    }

    pub(super) fn emit_asm_rt_intrinsic(&mut self, name: &str) {
        match name {
            "__asm_rt_float_to_bits" | "__asm_rt_ptr_to_string" | "__asm_rt_string_to_ptr" => {
                // Internal ABI already passes Float bits / String ptr / Int64 in x0.
                self.buf.ret();
            }
            "__asm_rt_os_read" | "__asm_rt_tcp_read" => {
                // (x0 = i32 fd, x1 = buf_ptr, x2 = i32 len) -> i32 bytes_read or -errno
                self.buf.sxtw(0, 0);
                self.buf.sxtw(2, 2);
                self.emit_bsd_or_linux_syscall(3, 63);
                self.buf.ret();
            }
            "__asm_rt_os_write" => {
                // (x0 = i32 fd, x1 = buf_ptr, x2 = i32 len) -> i32 bytes_written or -errno
                self.buf.sxtw(0, 0);
                self.buf.sxtw(2, 2);
                self.emit_bsd_or_linux_syscall(4, 64);
                self.buf.ret();
            }
            "__asm_rt_tcp_write" => {
                // (x0 = i32 fd, x1 = buf_ptr, x2 = i32 len) -> i32 bytes_sent or -errno (no SIGPIPE)
                self.buf.sxtw(0, 0);
                self.buf.sxtw(2, 2);
                match self.platform {
                    Platform::MacOsArm64 => {
                        // Accepted sockets have SO_NOSIGPIPE set, so write() returns -EPIPE.
                        self.emit_bsd_or_linux_syscall(4, 64);
                    }
                    Platform::LinuxAarch64 => {
                        // sendto(fd, buf, len, MSG_NOSIGNAL=0x4000, NULL, 0) -> SYS_sendto(206)
                        self.buf.movz(3, 0x4000, 0);
                        self.buf.movz(4, 0, 0);
                        self.buf.movz(5, 0, 0);
                        self.emit_bsd_or_linux_syscall(133, 206);
                    }
                    Platform::LinuxX86_64
                    | Platform::WindowsX86_64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_os_close" | "__asm_rt_tcp_close" => {
                // (x0 = i32 fd) -> i32 0 or -errno
                self.buf.sxtw(0, 0);
                self.emit_bsd_or_linux_syscall(6, 57);
                self.buf.ret();
            }
            "__asm_rt_tcp_accept" => {
                // (x0 = i32 listen_fd) -> i32 client_fd or -errno
                match self.platform {
                    Platform::MacOsArm64 => {
                        self.buf.stp_pre(29, 30, 31, -16);
                        self.buf.stp_pre(19, 20, 31, -16);
                        self.buf.sub_imm64(31, 31, 16);
                        self.buf.sxtw(0, 0);
                        self.buf.movz(1, 0, 0);
                        self.buf.movz(2, 0, 0);
                        self.emit_bsd_or_linux_syscall(30, 202);
                        let done = self.buf.new_label();
                        self.buf.cmp_imm(true, 0, 0);
                        self.buf.b_cond(Cond::Lt, done);
                        self.buf.mov_reg(19, 0);
                        // setsockopt(fd, SOL_SOCKET=0xFFFF, SO_NOSIGPIPE=0x1022, &one, 4)
                        self.buf.movz(9, 1, 0);
                        self.buf.str_uoff64(9, 31, 0);
                        self.buf.mov_reg(0, 19);
                        self.buf.movz(1, 0xFFFF, 0);
                        self.buf.movz(2, 0x1022, 0);
                        self.buf.mov_sp_to_reg(3);
                        self.buf.movz(4, 4, 0);
                        self.emit_bsd_or_linux_syscall(105, 208);
                        self.buf.mov_reg(0, 19);
                        self.buf.bind(done);
                        self.buf.add_imm64(31, 31, 16);
                        self.buf.ldp_post(19, 20, 31, 16);
                        self.buf.ldp_post(29, 30, 31, 16);
                        self.buf.ret();
                    }
                    Platform::LinuxAarch64 => {
                        self.buf.sxtw(0, 0);
                        self.buf.movz(1, 0, 0);
                        self.buf.movz(2, 0, 0);
                        self.emit_bsd_or_linux_syscall(30, 202);
                        self.buf.ret();
                    }
                    Platform::LinuxX86_64
                    | Platform::WindowsX86_64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
            }
            "__asm_rt_tcp_listen" => {
                // (x0 = i32 port) -> i32 listen_fd or -errno (binds 127.0.0.1:port)
                // Stack (32B): [sp+0..16] = sockaddr_in, [sp+16..24] = int32(1) for SO_REUSEADDR.
                self.buf.stp_pre(29, 30, 31, -16);
                self.buf.stp_pre(19, 20, 31, -16);
                self.buf.sub_imm64(31, 31, 32);
                self.buf.sxtw(20, 0); // port
                let fail_no_close = self.buf.new_label();
                let fail_close = self.buf.new_label();
                let bad_port = self.buf.new_label();
                // Validate 0 <= port <= 65535; return -EINVAL (-22) if out of range.
                self.buf.cmp_imm(true, 20, 0);
                self.buf.b_cond(Cond::Lt, bad_port);
                self.buf.movz(9, 65535, 0);
                self.buf.cmp_reg(true, 20, 9);
                self.buf.b_cond(Cond::Gt, bad_port);
                // 1. socket(AF_INET=2, SOCK_STREAM=1, 0)
                self.buf.movz(0, 2, 0);
                self.buf.movz(1, 1, 0);
                self.buf.movz(2, 0, 0);
                self.emit_bsd_or_linux_syscall(97, 198);
                self.buf.cmp_imm(true, 0, 0);
                self.buf.b_cond(Cond::Lt, fail_no_close);
                self.buf.mov_reg(19, 0); // fd
                // 2. setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, 4)
                self.buf.movz(9, 1, 0);
                self.buf.str_uoff64(9, 31, 16);
                self.buf.mov_reg(0, 19);
                match self.platform {
                    Platform::MacOsArm64 => {
                        self.buf.movz(1, 0xFFFF, 0); // SOL_SOCKET
                        self.buf.movz(2, 0x0004, 0); // SO_REUSEADDR
                    }
                    Platform::LinuxAarch64 => {
                        self.buf.movz(1, 1, 0); // SOL_SOCKET
                        self.buf.movz(2, 2, 0); // SO_REUSEADDR
                    }
                    Platform::LinuxX86_64
                    | Platform::WindowsX86_64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
                self.buf.mov_sp_to_reg(3);
                self.buf.add_imm64(3, 3, 16);
                self.buf.movz(4, 4, 0);
                self.emit_bsd_or_linux_syscall(105, 208);
                // 3. Build sockaddr_in at [sp+0..16]: family_u16 | (htons(port) << 16) | (127.0.0.1 << 32)
                self.buf.and_u8_mask(9, 20); // port & 0xFF
                self.buf.lsl_imm64(9, 9, 8);
                self.buf.lsr_imm64(10, 20, 8);
                self.buf.and_u8_mask(10, 10);
                self.buf.orr_reg(true, 9, 9, 10); // htons(port)
                self.buf.lsl_imm64(9, 9, 16);
                let fam_word: u16 = match self.platform {
                    Platform::MacOsArm64 => 0x0210,   // sin_len=16, sin_family=AF_INET(2)
                    Platform::LinuxAarch64 => 0x0002, // sin_family=AF_INET(2)
                    Platform::LinuxX86_64
                    | Platform::WindowsX86_64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                };
                self.buf.movz(10, fam_word, 0);
                self.buf.orr_reg(true, 9, 9, 10);
                self.buf.movz(10, 0x007F, 2); // 127.0.0.1 in network byte order (0x0100_007F << 32)
                self.buf.movk(10, 0x0100, 3);
                self.buf.orr_reg(true, 9, 9, 10);
                self.buf.str_uoff64(9, 31, 0);
                self.buf.str_uoff64(31, 31, 8); // zero padding
                // 4. bind(fd, &addr, 16)
                self.buf.mov_reg(0, 19);
                self.buf.mov_sp_to_reg(1);
                self.buf.movz(2, 16, 0);
                self.emit_bsd_or_linux_syscall(104, 200);
                self.buf.cmp_imm(true, 0, 0);
                self.buf.b_cond(Cond::Lt, fail_close);
                // 5. listen(fd, 128)
                self.buf.mov_reg(0, 19);
                self.buf.movz(1, 128, 0);
                self.emit_bsd_or_linux_syscall(106, 201);
                self.buf.cmp_imm(true, 0, 0);
                self.buf.b_cond(Cond::Lt, fail_close);
                self.buf.mov_reg(0, 19);
                self.buf.add_imm64(31, 31, 32);
                self.buf.ldp_post(19, 20, 31, 16);
                self.buf.ldp_post(29, 30, 31, 16);
                self.buf.ret();

                self.buf.bind(bad_port);
                self.buf.movn(0, 21, 0); // -22 (-EINVAL)
                self.buf.b(fail_no_close);

                self.buf.bind(fail_close);
                self.buf.mov_reg(20, 0); // save -errno
                self.buf.mov_reg(0, 19);
                self.emit_bsd_or_linux_syscall(6, 57); // close(fd)
                self.buf.mov_reg(0, 20);
                self.buf.bind(fail_no_close);
                self.buf.add_imm64(31, 31, 32);
                self.buf.ldp_post(19, 20, 31, 16);
                self.buf.ldp_post(29, 30, 31, 16);
                self.buf.ret();
            }
            "__asm_rt_tcp_connect" => {
                // (x0 = i32 ipv4_be, x1 = i32 port) -> i32 client_fd or -errno
                self.buf.stp_pre(29, 30, 31, -16);
                self.buf.stp_pre(19, 20, 31, -16);
                self.buf.stp_pre(21, 22, 31, -16);
                self.buf.sub_imm64(31, 31, 16);
                self.buf.and_low_bits_mask(true, 21, 0, 32); // ipv4_be (zero-extended)
                self.buf.mov_reg(20, 1); // port
                let fail_no_close = self.buf.new_label();
                let fail_close = self.buf.new_label();
                self.buf.movz(0, 2, 0);
                self.buf.movz(1, 1, 0);
                self.buf.movz(2, 0, 0);
                self.emit_bsd_or_linux_syscall(97, 198);
                self.buf.cmp_imm(true, 0, 0);
                self.buf.b_cond(Cond::Lt, fail_no_close);
                self.buf.mov_reg(19, 0);
                // Build sockaddr_in: family_u16 | (htons(port) << 16) | (ipv4_be << 32)
                self.buf.and_u8_mask(9, 20);
                self.buf.lsl_imm64(9, 9, 8);
                self.buf.lsr_imm64(10, 20, 8);
                self.buf.and_u8_mask(10, 10);
                self.buf.orr_reg(true, 9, 9, 10);
                self.buf.lsl_imm64(9, 9, 16);
                let fam_word: u16 = match self.platform {
                    Platform::MacOsArm64 => 0x0210,
                    Platform::LinuxAarch64 => 0x0002,
                    Platform::LinuxX86_64
                    | Platform::WindowsX86_64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                };
                self.buf.movz(10, fam_word, 0);
                self.buf.orr_reg(true, 9, 9, 10);
                self.buf.lsl_imm64(10, 21, 32);
                self.buf.orr_reg(true, 9, 9, 10);
                self.buf.str_uoff64(9, 31, 0);
                self.buf.str_uoff64(31, 31, 8);
                self.buf.mov_reg(0, 19);
                self.buf.mov_sp_to_reg(1);
                self.buf.movz(2, 16, 0);
                self.emit_bsd_or_linux_syscall(98, 203);
                self.buf.cmp_imm(true, 0, 0);
                self.buf.b_cond(Cond::Lt, fail_close);
                self.buf.mov_reg(0, 19);
                self.buf.add_imm64(31, 31, 16);
                self.buf.ldp_post(21, 22, 31, 16);
                self.buf.ldp_post(19, 20, 31, 16);
                self.buf.ldp_post(29, 30, 31, 16);
                self.buf.ret();

                self.buf.bind(fail_close);
                self.buf.mov_reg(20, 0);
                self.buf.mov_reg(0, 19);
                self.emit_bsd_or_linux_syscall(6, 57);
                self.buf.mov_reg(0, 20);
                self.buf.bind(fail_no_close);
                self.buf.add_imm64(31, 31, 16);
                self.buf.ldp_post(21, 22, 31, 16);
                self.buf.ldp_post(19, 20, 31, 16);
                self.buf.ldp_post(29, 30, 31, 16);
                self.buf.ret();
            }
            "__asm_rt_mem_load64" => {
                self.buf.sxtw(1, 1);
                self.buf.add_reg(true, 9, 0, 1);
                self.buf.ldr_uoff64(0, 9, 0);
                self.buf.ret();
            }
            "__asm_rt_mem_store64" => {
                self.buf.sxtw(1, 1);
                self.buf.add_reg(true, 9, 0, 1);
                self.buf.str_uoff64(2, 9, 0);
                self.buf.ret();
            }
            "__asm_rt_mem_load8" => {
                self.buf.sxtw(1, 1);
                self.buf.ldrb_reg(0, 0, 1);
                self.buf.ret();
            }
            "__asm_rt_mem_store8" => {
                self.buf.sxtw(1, 1);
                self.buf.strb_reg(2, 0, 1);
                self.buf.ret();
            }
            "__asm_rt_alloc_string" => {
                // Allocates `[len: u64, bytes[len], 0]` as an RC-managed object (`rc = 1, desc = 0`)
                // via `_em_alloc` so ownership transfers cleanly into `__asm_rt_ptr_to_string`.
                self.buf.stp_pre(29, 30, 31, -16);
                self.buf.stp_pre(19, 20, 31, -16);
                self.buf.sxtw(19, 0);
                self.buf.add_imm64(0, 19, 9);
                self.buf.bl(self.alloc_helper);
                self.buf.str_uoff64(19, 0, 0);
                self.buf.add_reg(true, 9, 0, 19);
                self.buf.strb_uoff(31, 9, 8);
                self.buf.ldp_post(19, 20, 31, 16);
                self.buf.ldp_post(29, 30, 31, 16);
                self.buf.ret();
            }
            "__asm_rt_alloc_scratch" => {
                // Allocates a 2048-byte RC-managed scratch slab (`rc = 1, desc = 0`), reusing the
                // 2048-byte LIFO bin automatically via `_em_alloc`.
                self.buf.stp_pre(29, 30, 31, -16);
                self.buf.movz(0, 2048, 0);
                self.buf.bl(self.alloc_helper);
                self.buf.ldp_post(29, 30, 31, 16);
                self.buf.ret();
            }
            "__asm_rt_free_scratch" => {
                // Drops the RC-managed scratch slab back to the 2048-byte LIFO bin (live_count--).
                // Save x29/x30 because `emit_inline_drop` calls `bl free_helper`.
                self.buf.stp_pre(29, 30, 31, -16);
                self.emit_inline_drop(0);
                self.buf.ldp_post(29, 30, 31, 16);
                self.buf.ret();
            }
            _ => {
                self.errors.push(AsmError::new(
                    AsmErrorKind::Internal,
                    format!("unknown internal asm runtime intrinsic `{name}`"),
                ));
            }
        }
    }
}
