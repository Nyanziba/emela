//! Internal OS, TCP socket, Winsock2, raw memory, and RC-backed scratch intrinsics
//! (`__asm_rt_*`) for x86_64 (`Platform::LinuxX86_64` and `Platform::WindowsX86_64`).
//!
//! Strictly reachable only through compiler-owned trusted runtime compilation
//! (`compile_trusted_runtime_program`); user `@external(c, "__asm_rt_*")` declarations are
//! rejected with `E5001` by frontend reachability.

use super::x86_64::{
    IAT_ACCEPT, IAT_BIND, IAT_CLOSESOCKET, IAT_CONNECT, IAT_GET_STD_HANDLE, IAT_LISTEN, IAT_RECV,
    IAT_SEND, IAT_SETSOCKOPT, IAT_SOCKET, IAT_WRITE_FILE, IAT_WSA_STARTUP, X86Emitter,
};
use crate::isa::x86_64::{Cond, Reg};
use crate::platform::Platform;
use crate::{AsmError, AsmErrorKind};

impl X86Emitter<'_> {
    pub(super) fn emit_asm_rt_intrinsic(&mut self, name: &str) {
        match name {
            "__asm_rt_float_to_bits" | "__asm_rt_ptr_to_string" | "__asm_rt_string_to_ptr" => {
                self.buf.mov_rr(Reg::Rax, Reg::Rdi);
                self.buf.ret();
            }
            "__asm_rt_os_read" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.movsxd(Reg::Rdx, Reg::Rdx);
                        self.buf.mov_imm32(Reg::Rax, 0); // SYS_read
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        self.buf.mov_imm64(Reg::Rax, (-1i64) as u64);
                    }
                    Platform::MacOsArm64
                    | Platform::LinuxAarch64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_os_write" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.movsxd(Reg::Rdx, Reg::Rdx);
                        self.buf.mov_imm32(Reg::Rax, 1); // SYS_write
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        // Write to stdout (fd=1 -> -11) or stderr (fd=2 -> -12) via WriteFile.
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.push(Reg::Rbx);
                        self.buf.push(Reg::R12);
                        self.buf.push(Reg::R13);
                        self.buf.sub_rsp_imm32(56); // 32 shadow + 8 arg5 + 8 written + 8 pad (rsp%16==0)
                        self.buf.mov_rr32(Reg::Rbx, Reg::Rdi);
                        self.buf.mov_rr(Reg::R12, Reg::Rsi);
                        self.buf.mov_rr32(Reg::R13, Reg::Rdx);
                        let is_stderr = self.buf.new_label();
                        let have_std = self.buf.new_label();
                        let write_ok = self.buf.new_label();
                        self.buf.cmp_r_imm32(false, Reg::Rbx, 2);
                        self.buf.jcc(Cond::E, is_stderr);
                        self.buf.mov_imm32(Reg::Rcx, (-11i32) as u32); // STD_OUTPUT_HANDLE
                        self.buf.jmp(have_std);
                        self.buf.bind(is_stderr);
                        self.buf.mov_imm32(Reg::Rcx, (-12i32) as u32); // STD_ERROR_HANDLE
                        self.buf.bind(have_std);
                        self.emit_win_iat_call(IAT_GET_STD_HANDLE);
                        // Zero 8-byte `written` slot at [rsp+40] so 64-bit load yields u32 count.
                        self.buf.mov_imm32(Reg::Rcx, 0);
                        self.buf.mov_mr_disp32(Reg::Rsp, 40, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::Rsp, 32, Reg::Rcx); // lpOverlapped = NULL
                        self.buf.mov_rr(Reg::Rcx, Reg::Rax); // hFile
                        self.buf.mov_rr(Reg::Rdx, Reg::R12); // lpBuffer
                        self.buf.mov_rr32(Reg::R8, Reg::R13); // nNumberOfBytesToWrite
                        self.buf.lea_rm_disp32(Reg::R9, Reg::Rsp, 40); // lpNumberOfBytesWritten
                        self.emit_win_iat_call(IAT_WRITE_FILE);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, write_ok);
                        self.buf.mov_imm64(Reg::Rax, (-1i64) as u64);
                        let done = self.buf.new_label();
                        self.buf.jmp(done);
                        self.buf.bind(write_ok);
                        self.buf.mov_rm_disp32(Reg::Rax, Reg::Rsp, 40);
                        self.buf.bind(done);
                        self.buf.add_rsp_imm32(56);
                        self.buf.pop(Reg::R13);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                    }
                    Platform::MacOsArm64
                    | Platform::LinuxAarch64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_tcp_read" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.movsxd(Reg::Rdx, Reg::Rdx);
                        self.buf.mov_imm32(Reg::Rax, 0); // SYS_read
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        // recv(rcx=sock, rdx=buf, r8d=len, r9d=0)
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.sub_rsp_imm32(32);
                        self.buf.mov_rr32(Reg::R8, Reg::Rdx);
                        self.buf.mov_rr(Reg::Rdx, Reg::Rsi);
                        self.buf.mov_rr32(Reg::Rcx, Reg::Rdi);
                        self.buf.mov_imm32(Reg::R9, 0);
                        self.emit_win_iat_call(IAT_RECV);
                        self.buf.movsxd(Reg::Rax, Reg::Rax);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::Rbp);
                    }
                    Platform::MacOsArm64
                    | Platform::LinuxAarch64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_tcp_write" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        // sendto(fd, buf, len, MSG_NOSIGNAL=0x4000, NULL, 0) -> SYS_sendto(44)
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.movsxd(Reg::Rdx, Reg::Rdx);
                        self.buf.mov_imm32(Reg::R10, 0x4000);
                        self.buf.mov_imm32(Reg::R8, 0);
                        self.buf.mov_imm32(Reg::R9, 0);
                        self.buf.mov_imm32(Reg::Rax, 44);
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        // send(rcx=sock, rdx=buf, r8d=len, r9d=0) — Winsock never raises SIGPIPE.
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.sub_rsp_imm32(32);
                        self.buf.mov_rr32(Reg::R8, Reg::Rdx);
                        self.buf.mov_rr(Reg::Rdx, Reg::Rsi);
                        self.buf.mov_rr32(Reg::Rcx, Reg::Rdi);
                        self.buf.mov_imm32(Reg::R9, 0);
                        self.emit_win_iat_call(IAT_SEND);
                        self.buf.movsxd(Reg::Rax, Reg::Rax);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::Rbp);
                    }
                    Platform::MacOsArm64
                    | Platform::LinuxAarch64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_os_close" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.mov_imm32(Reg::Rax, 3); // SYS_close
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        self.buf.mov_imm32(Reg::Rax, 0);
                    }
                    Platform::MacOsArm64
                    | Platform::LinuxAarch64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_tcp_close" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.mov_imm32(Reg::Rax, 3); // SYS_close
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.sub_rsp_imm32(32);
                        self.buf.mov_rr32(Reg::Rcx, Reg::Rdi);
                        self.emit_win_iat_call(IAT_CLOSESOCKET);
                        self.buf.movsxd(Reg::Rax, Reg::Rax);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::Rbp);
                    }
                    Platform::MacOsArm64
                    | Platform::LinuxAarch64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_tcp_accept" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.movsxd(Reg::Rdi, Reg::Rdi);
                        self.buf.mov_imm32(Reg::Rsi, 0);
                        self.buf.mov_imm32(Reg::Rdx, 0);
                        self.buf.mov_imm32(Reg::Rax, 43); // SYS_accept
                        self.buf.syscall();
                    }
                    Platform::WindowsX86_64 => {
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.sub_rsp_imm32(32);
                        self.buf.mov_rr32(Reg::Rcx, Reg::Rdi);
                        self.buf.mov_imm32(Reg::Rdx, 0);
                        self.buf.mov_imm32(Reg::R8, 0);
                        self.emit_win_iat_call(IAT_ACCEPT);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::Rbp);
                    }
                    Platform::MacOsArm64
                    | Platform::LinuxAarch64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
                self.buf.ret();
            }
            "__asm_rt_tcp_listen" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.push(Reg::Rbx);
                        self.buf.push(Reg::R12);
                        self.buf.sub_rsp_imm32(32); // [rsp+0..16]=sockaddr_in, [rsp+16..24]=one
                        self.buf.movsxd(Reg::R12, Reg::Rdi); // port
                        let fail_no_close = self.buf.new_label();
                        let fail_close = self.buf.new_label();
                        let bad_port = self.buf.new_label();
                        // Validate 0 <= port <= 65535; return -EINVAL (-22) if out of range.
                        self.buf.test_rr(true, Reg::R12, Reg::R12);
                        self.buf.jcc(Cond::L, bad_port);
                        self.buf.cmp_r_imm32(true, Reg::R12, 65535);
                        self.buf.jcc(Cond::G, bad_port);
                        // 1. socket(AF_INET=2, SOCK_STREAM=1, 0)
                        self.buf.mov_imm32(Reg::Rdi, 2);
                        self.buf.mov_imm32(Reg::Rsi, 1);
                        self.buf.mov_imm32(Reg::Rdx, 0);
                        self.buf.mov_imm32(Reg::Rax, 41); // SYS_socket
                        self.buf.syscall();
                        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::L, fail_no_close);
                        self.buf.mov_rr(Reg::Rbx, Reg::Rax); // fd
                        // 2. setsockopt(fd, SOL_SOCKET=1, SO_REUSEADDR=2, &one, 4)
                        self.buf.mov_imm32(Reg::Rax, 1);
                        self.buf.mov_mr_disp32(Reg::Rsp, 16, Reg::Rax);
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rsi, 1);
                        self.buf.mov_imm32(Reg::Rdx, 2);
                        self.buf.lea_rm_disp32(Reg::R10, Reg::Rsp, 16);
                        self.buf.mov_imm32(Reg::R8, 4);
                        self.buf.mov_imm32(Reg::Rax, 54); // SYS_setsockopt
                        self.buf.syscall();
                        // 3. Build sockaddr_in at [rsp+0..16]: AF_INET(2) | htons(port)<<16 | 127.0.0.1<<32
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.and_u8_mask(Reg::Rax);
                        self.buf.shl_imm(true, Reg::Rax, 8);
                        self.buf.mov_rr(Reg::Rcx, Reg::R12);
                        self.buf.shr_imm(true, Reg::Rcx, 8);
                        self.buf.and_u8_mask(Reg::Rcx);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx); // htons(port)
                        self.buf.shl_imm(true, Reg::Rax, 16);
                        self.buf.mov_imm32(Reg::Rcx, 2); // AF_INET
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_imm64(Reg::Rcx, 0x0100_007Fu64 << 32); // 127.0.0.1
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax);
                        self.buf.mov_imm32(Reg::Rcx, 0);
                        self.buf.mov_mr_disp32(Reg::Rsp, 8, Reg::Rcx);
                        // 4. bind(fd, rsp, 16)
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_rr(Reg::Rsi, Reg::Rsp);
                        self.buf.mov_imm32(Reg::Rdx, 16);
                        self.buf.mov_imm32(Reg::Rax, 49); // SYS_bind
                        self.buf.syscall();
                        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::L, fail_close);
                        // 5. listen(fd, 128)
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rsi, 128);
                        self.buf.mov_imm32(Reg::Rax, 50); // SYS_listen
                        self.buf.syscall();
                        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::L, fail_close);
                        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();

                        self.buf.bind(bad_port);
                        self.buf.mov_imm64(Reg::Rax, (-22i64) as u64); // -EINVAL
                        self.buf.jmp(fail_no_close);

                        self.buf.bind(fail_close);
                        self.buf.mov_rr(Reg::R12, Reg::Rax);
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rax, 3); // SYS_close
                        self.buf.syscall();
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.bind(fail_no_close);
                        self.buf.add_rsp_imm32(32);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();
                    }
                    Platform::WindowsX86_64 => {
                        // Winsock2: WSAStartup(0x0202) -> socket -> setsockopt(SO_REUSEADDR) -> bind(127.0.0.1:port) -> listen
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.push(Reg::Rbx);
                        self.buf.push(Reg::R12);
                        // 496B (%16==0): [0..32]=shadow, [32..40]=arg5, [48..64]=sockaddr_in, [64..72]=one, [80..496]=WSADATA(416B)
                        self.buf.sub_rsp_imm32(496);
                        self.buf.movsxd(Reg::R12, Reg::Rdi); // port
                        let fail_no_close = self.buf.new_label();
                        let fail_close = self.buf.new_label();
                        let bad_port = self.buf.new_label();
                        self.buf.test_rr(true, Reg::R12, Reg::R12);
                        self.buf.jcc(Cond::L, bad_port);
                        self.buf.cmp_r_imm32(true, Reg::R12, 65535);
                        self.buf.jcc(Cond::G, bad_port);
                        // 1. WSAStartup(0x0202, &wsaData)
                        self.buf.mov_imm32(Reg::Rcx, 0x0202);
                        self.buf.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 80);
                        self.emit_win_iat_call(IAT_WSA_STARTUP);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, fail_no_close);
                        // 2. socket(AF_INET=2, SOCK_STREAM=1, IPPROTO_TCP=6)
                        self.buf.mov_imm32(Reg::Rcx, 2);
                        self.buf.mov_imm32(Reg::Rdx, 1);
                        self.buf.mov_imm32(Reg::R8, 6);
                        self.emit_win_iat_call(IAT_SOCKET);
                        self.buf.cmp_r_imm32(true, Reg::Rax, -1); // INVALID_SOCKET
                        self.buf.jcc(Cond::E, fail_no_close);
                        self.buf.mov_rr(Reg::Rbx, Reg::Rax); // sock
                        // 3. setsockopt(sock, SOL_SOCKET=0xFFFF, SO_REUSEADDR=4, &one, 4)
                        self.buf.mov_imm32(Reg::Rax, 1);
                        self.buf.mov_mr_disp32(Reg::Rsp, 64, Reg::Rax);
                        self.buf.mov_imm32(Reg::Rax, 4);
                        self.buf.mov_mr_disp32(Reg::Rsp, 32, Reg::Rax); // arg5: optlen = 4
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rdx, 0xFFFF);
                        self.buf.mov_imm32(Reg::R8, 0x0004);
                        self.buf.lea_rm_disp32(Reg::R9, Reg::Rsp, 64);
                        self.emit_win_iat_call(IAT_SETSOCKOPT);
                        // 4. Build sockaddr_in at [rsp+48..64]: AF_INET(2) | htons(port)<<16 | 127.0.0.1<<32
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.and_u8_mask(Reg::Rax);
                        self.buf.shl_imm(true, Reg::Rax, 8);
                        self.buf.mov_rr(Reg::Rcx, Reg::R12);
                        self.buf.shr_imm(true, Reg::Rcx, 8);
                        self.buf.and_u8_mask(Reg::Rcx);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.shl_imm(true, Reg::Rax, 16);
                        self.buf.mov_imm32(Reg::Rcx, 2);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_imm64(Reg::Rcx, 0x0100_007Fu64 << 32);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::Rsp, 48, Reg::Rax);
                        self.buf.mov_imm32(Reg::Rcx, 0);
                        self.buf.mov_mr_disp32(Reg::Rsp, 56, Reg::Rcx);
                        // 5. bind(sock, &addr, 16)
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.buf.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 48);
                        self.buf.mov_imm32(Reg::R8, 16);
                        self.emit_win_iat_call(IAT_BIND);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, fail_close);
                        // 6. listen(sock, 128)
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rdx, 128);
                        self.emit_win_iat_call(IAT_LISTEN);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, fail_close);
                        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
                        let done = self.buf.new_label();
                        self.buf.jmp(done);

                        self.buf.bind(bad_port);
                        self.buf.mov_imm64(Reg::Rax, (-22i64) as u64);
                        self.buf.jmp(done);

                        self.buf.bind(fail_close);
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.emit_win_iat_call(IAT_CLOSESOCKET);
                        self.buf.bind(fail_no_close);
                        self.buf.mov_imm64(Reg::Rax, (-1i64) as u64);
                        self.buf.bind(done);
                        self.buf.add_rsp_imm32(496);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();
                    }
                    Platform::MacOsArm64
                    | Platform::LinuxAarch64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
            }
            "__asm_rt_tcp_connect" => {
                match self.platform {
                    Platform::LinuxX86_64 => {
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.push(Reg::Rbx);
                        self.buf.push(Reg::R12);
                        self.buf.push(Reg::R13);
                        self.buf.sub_rsp_imm32(24); // [rsp+0..16]=sockaddr_in, rsp%16==0
                        self.buf.mov_rr32(Reg::R13, Reg::Rdi); // ipv4_be zero-extended
                        self.buf.mov_rr(Reg::R12, Reg::Rsi); // port
                        let fail_no_close = self.buf.new_label();
                        let fail_close = self.buf.new_label();
                        self.buf.mov_imm32(Reg::Rdi, 2);
                        self.buf.mov_imm32(Reg::Rsi, 1);
                        self.buf.mov_imm32(Reg::Rdx, 0);
                        self.buf.mov_imm32(Reg::Rax, 41); // SYS_socket
                        self.buf.syscall();
                        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::L, fail_no_close);
                        self.buf.mov_rr(Reg::Rbx, Reg::Rax);
                        // sockaddr_in: AF_INET(2) | (htons(port) << 16) | (ipv4_be << 32)
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.and_u8_mask(Reg::Rax);
                        self.buf.shl_imm(true, Reg::Rax, 8);
                        self.buf.mov_rr(Reg::Rcx, Reg::R12);
                        self.buf.shr_imm(true, Reg::Rcx, 8);
                        self.buf.and_u8_mask(Reg::Rcx);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.shl_imm(true, Reg::Rax, 16);
                        self.buf.mov_imm32(Reg::Rcx, 2);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_rr(Reg::Rcx, Reg::R13);
                        self.buf.shl_imm(true, Reg::Rcx, 32);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::Rsp, 0, Reg::Rax);
                        self.buf.mov_imm32(Reg::Rcx, 0);
                        self.buf.mov_mr_disp32(Reg::Rsp, 8, Reg::Rcx);
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_rr(Reg::Rsi, Reg::Rsp);
                        self.buf.mov_imm32(Reg::Rdx, 16);
                        self.buf.mov_imm32(Reg::Rax, 42); // SYS_connect
                        self.buf.syscall();
                        self.buf.test_rr(true, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::L, fail_close);
                        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
                        self.buf.add_rsp_imm32(24);
                        self.buf.pop(Reg::R13);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();

                        self.buf.bind(fail_close);
                        self.buf.mov_rr(Reg::R12, Reg::Rax);
                        self.buf.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.buf.mov_imm32(Reg::Rax, 3);
                        self.buf.syscall();
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.bind(fail_no_close);
                        self.buf.add_rsp_imm32(24);
                        self.buf.pop(Reg::R13);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();
                    }
                    Platform::WindowsX86_64 => {
                        // Winsock2: WSAStartup -> socket -> connect(ipv4_be, port)
                        self.buf.push(Reg::Rbp);
                        self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                        self.buf.push(Reg::Rbx);
                        self.buf.push(Reg::R12);
                        self.buf.push(Reg::R13);
                        // 3 pushes (rsp%16==8) + 488B (%16==8) => rsp%16==0! [48..64]=sockaddr_in, [72..488]=WSADATA
                        self.buf.sub_rsp_imm32(488);
                        self.buf.mov_rr32(Reg::R13, Reg::Rdi); // ipv4_be
                        self.buf.movsxd(Reg::R12, Reg::Rsi); // port
                        let fail_no_close = self.buf.new_label();
                        let fail_close = self.buf.new_label();
                        self.buf.mov_imm32(Reg::Rcx, 0x0202);
                        self.buf.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 72);
                        self.emit_win_iat_call(IAT_WSA_STARTUP);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, fail_no_close);
                        self.buf.mov_imm32(Reg::Rcx, 2);
                        self.buf.mov_imm32(Reg::Rdx, 1);
                        self.buf.mov_imm32(Reg::R8, 6);
                        self.emit_win_iat_call(IAT_SOCKET);
                        self.buf.cmp_r_imm32(true, Reg::Rax, -1);
                        self.buf.jcc(Cond::E, fail_no_close);
                        self.buf.mov_rr(Reg::Rbx, Reg::Rax);
                        self.buf.mov_rr(Reg::Rax, Reg::R12);
                        self.buf.and_u8_mask(Reg::Rax);
                        self.buf.shl_imm(true, Reg::Rax, 8);
                        self.buf.mov_rr(Reg::Rcx, Reg::R12);
                        self.buf.shr_imm(true, Reg::Rcx, 8);
                        self.buf.and_u8_mask(Reg::Rcx);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.shl_imm(true, Reg::Rax, 16);
                        self.buf.mov_imm32(Reg::Rcx, 2);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_rr(Reg::Rcx, Reg::R13);
                        self.buf.shl_imm(true, Reg::Rcx, 32);
                        self.buf.or_rr(true, Reg::Rax, Reg::Rcx);
                        self.buf.mov_mr_disp32(Reg::Rsp, 48, Reg::Rax);
                        self.buf.mov_imm32(Reg::Rcx, 0);
                        self.buf.mov_mr_disp32(Reg::Rsp, 56, Reg::Rcx);
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.buf.lea_rm_disp32(Reg::Rdx, Reg::Rsp, 48);
                        self.buf.mov_imm32(Reg::R8, 16);
                        self.emit_win_iat_call(IAT_CONNECT);
                        self.buf.test_rr(false, Reg::Rax, Reg::Rax);
                        self.buf.jcc(Cond::Ne, fail_close);
                        self.buf.mov_rr(Reg::Rax, Reg::Rbx);
                        let done = self.buf.new_label();
                        self.buf.jmp(done);

                        self.buf.bind(fail_close);
                        self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                        self.emit_win_iat_call(IAT_CLOSESOCKET);
                        self.buf.bind(fail_no_close);
                        self.buf.mov_imm64(Reg::Rax, (-1i64) as u64);
                        self.buf.bind(done);
                        self.buf.add_rsp_imm32(488);
                        self.buf.pop(Reg::R13);
                        self.buf.pop(Reg::R12);
                        self.buf.pop(Reg::Rbx);
                        self.buf.pop(Reg::Rbp);
                        self.buf.ret();
                    }
                    Platform::MacOsArm64
                    | Platform::LinuxAarch64
                    | Platform::Stm32G473Rc
                    | Platform::CortexM4Qemu
                    | Platform::Stm32G473RcObj => unreachable!(),
                }
            }
            "__asm_rt_mem_load64" => {
                self.buf.movsxd(Reg::Rsi, Reg::Rsi);
                self.buf.add_rr(Reg::Rdi, Reg::Rsi);
                self.buf.mov_rm_disp32(Reg::Rax, Reg::Rdi, 0);
                self.buf.ret();
            }
            "__asm_rt_mem_store64" => {
                self.buf.movsxd(Reg::Rsi, Reg::Rsi);
                self.buf.add_rr(Reg::Rdi, Reg::Rsi);
                self.buf.mov_mr_disp32(Reg::Rdi, 0, Reg::Rdx);
                self.buf.ret();
            }
            "__asm_rt_mem_load8" => {
                self.buf.movsxd(Reg::Rsi, Reg::Rsi);
                self.buf.movzx_rm8_indexed(Reg::Rax, Reg::Rdi, Reg::Rsi);
                self.buf.ret();
            }
            "__asm_rt_mem_store8" => {
                self.buf.movsxd(Reg::Rsi, Reg::Rsi);
                self.buf.mov_mr8_indexed(Reg::Rdi, Reg::Rsi, Reg::Rdx);
                self.buf.ret();
            }
            "__asm_rt_alloc_string" => {
                // Allocates `[len: u64, bytes[len], 0]` as an RC-managed object (`rc = 1, desc = 0`)
                // via `_em_alloc` so ownership transfers cleanly into `__asm_rt_ptr_to_string`.
                self.buf.push(Reg::Rbp);
                self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                self.buf.push(Reg::Rbx);
                self.buf.sub_rsp_imm32(8); // rsp%16==0
                self.buf.movsxd(Reg::Rbx, Reg::Rdi);
                self.buf.lea_rm_disp32(Reg::Rdi, Reg::Rbx, 9);
                self.buf.call(self.alloc_helper);
                self.buf.mov_mr_disp32(Reg::Rax, 0, Reg::Rbx);
                self.buf.mov_rr(Reg::Rcx, Reg::Rbx);
                self.buf.add_r_imm32(Reg::Rcx, 8);
                self.buf.mov_imm32(Reg::Rdx, 0);
                self.buf.mov_mr8_indexed(Reg::Rax, Reg::Rcx, Reg::Rdx);
                self.buf.add_rsp_imm32(8);
                self.buf.pop(Reg::Rbx);
                self.buf.pop(Reg::Rbp);
                self.buf.ret();
            }
            "__asm_rt_alloc_scratch" => {
                // Allocates a 2048-byte RC-managed scratch slab (`rc = 1, desc = 0`), reusing the
                // 2048-byte LIFO bin automatically via `_em_alloc`.
                self.buf.push(Reg::Rbp);
                self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                self.buf.mov_imm32(Reg::Rdi, 2048);
                self.buf.call(self.alloc_helper);
                self.buf.pop(Reg::Rbp);
                self.buf.ret();
            }
            "__asm_rt_free_scratch" => {
                // Drops the RC-managed scratch slab back to the 2048-byte LIFO bin (live_count--).
                // Maintain 16-byte stack alignment before calling `free_helper` (VirtualFree on Win64).
                self.buf.push(Reg::Rbp);
                self.buf.mov_rr(Reg::Rbp, Reg::Rsp);
                self.emit_inline_drop(Reg::Rdi);
                self.buf.pop(Reg::Rbp);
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
