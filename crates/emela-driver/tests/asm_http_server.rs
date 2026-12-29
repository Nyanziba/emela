//! End-to-end verification of the 100% pure-Emela self-hosted HTTP/1.1 server compiled directly
//! to standalone machine code (`--target asm`) over OS I/O & TCP socket intrinsics — zero C,
//! zero libc, zero external assembler/linker — with Perceus RC leak checking enabled.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Stdio};

use emela_codegen_asm::{
    RUNTIME_HTTP_SERVER_SRC, compile_trusted_runtime_program, platform::Platform,
};
use emela_driver::{Input, Lower, MemoryFiles, Target, check};

fn pick_ephemeral_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

fn http_get(port: u16, path: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to asm http server");
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).expect("write request");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read response");
    resp
}

#[test]
fn pure_emela_http_server_cross_compiles_and_serves_real_tcp_requests() {
    let port = pick_ephemeral_port();
    let src = RUNTIME_HTTP_SERVER_SRC.replace(
        "const SERVER_PORT: Int = 18765",
        &format!("const SERVER_PORT: Int = {port}"),
    );

    let fs = MemoryFiles::new([("/srv/http_server.emel", src.as_str())]);
    let input = Input::resolve(&fs, Path::new("/srv/http_server.emel")).expect("resolve server");
    let mut frontend = Lower::default()
        .with_target(Target::Native)
        .with_optimize(true);
    let (analysis, core_mod) = check(&fs, &input, &mut frontend);
    assert!(
        !analysis.has_errors(),
        "pure-Emela HTTP server check errors: {:?}",
        analysis.diagnostics
    );
    let core_mod = core_mod.expect("lowered core module");

    // 1. Cross-compile the pure-Emela HTTP/1.1 server to ALL 4 platforms directly to machine code
    //    with runtime Perceus RC leak checking enabled (`em_live == 0`, exit 99 on leak).
    for (plat, expected_magic) in [
        (Platform::MacOsArm64, &[0xCFu8, 0xFA, 0xED, 0xFE][..]),
        (Platform::LinuxAarch64, b"\x7FELF"),
        (Platform::LinuxX86_64, b"\x7FELF"),
        (Platform::WindowsX86_64, b"MZ"),
    ] {
        let out = compile_trusted_runtime_program(&core_mod, plat, true, true)
            .unwrap_or_else(|e| panic!("compile HTTP server for {}: {e:?}", plat.name()));
        assert!(
            out.executable.starts_with(expected_magic),
            "unexpected magic for {}",
            plat.name()
        );

        // 1b. Static PE32+ verification on Windows x86_64: ensure multi-DLL IDT imports BOTH
        //     `KERNEL32.DLL` and `WS2_32.DLL`, and EVERY `FF 15 disp32` call lands on a valid slot!
        if plat == Platform::WindowsX86_64 {
            let exe = &out.executable;
            assert!(
                exe.windows(12).any(|w| w == b"KERNEL32.DLL")
                    && exe.windows(10).any(|w| w == b"WS2_32.DLL"),
                "Windows HTTP server PE32+ must import both KERNEL32.DLL and WS2_32.DLL"
            );
            let iat_rva = u32::from_le_bytes(exe[0x128..0x12C].try_into().unwrap());
            let iat_size = u32::from_le_bytes(exe[0x12C..0x130].try_into().unwrap());
            // 8 KERNEL32 + 1 null + 10 WS2_32 + 1 null = 20 * 8 = 160 bytes
            assert_eq!(iat_size, 160, "unexpected multi-DLL IAT size");
            let text_vsize =
                u32::from_le_bytes(exe[0x148 + 8..0x148 + 12].try_into().unwrap()) as usize;
            let text_vaddr = u32::from_le_bytes(exe[0x148 + 12..0x148 + 16].try_into().unwrap());
            let text_raw_off =
                u32::from_le_bytes(exe[0x148 + 20..0x148 + 24].try_into().unwrap()) as usize;
            let text = &exe[text_raw_off..text_raw_off + text_vsize];
            let mut ws2_calls = 0usize;
            for i in 0..text.len().saturating_sub(6) {
                if text[i] == 0xFF && text[i + 1] == 0x15 {
                    let disp = i32::from_le_bytes(text[i + 2..i + 6].try_into().unwrap());
                    let next_rva = text_vaddr as i64 + (i + 6) as i64;
                    let target = (next_rva + disp as i64) as u32;
                    if target >= iat_rva
                        && target < iat_rva + iat_size
                        && (target - iat_rva).is_multiple_of(8)
                    {
                        let idx = (target - iat_rva) / 8;
                        assert_ne!(idx, 8, "IAT call must not target KERNEL32 null terminator");
                        assert_ne!(idx, 19, "IAT call must not target WS2_32 null terminator");
                        if idx >= 9 {
                            ws2_calls += 1;
                        }
                    }
                }
            }
            assert!(
                ws2_calls >= 6,
                "expected Winsock2 IAT calls in Windows HTTP server, got {ws2_calls}"
            );
        }

        // 2. On the host platform, actually RUN the standalone binary and send 4 real HTTP/1.1
        //    requests over loopback TCP, asserting exit 0 (no leaks!).
        if Some(plat) == Platform::host() {
            let tmp = tempfile::tempdir().expect("tempdir");
            let bin_name = if plat == Platform::WindowsX86_64 {
                "emela-http-server.exe"
            } else {
                "emela-http-server"
            };
            let bin_path = tmp.path().join(bin_name);
            std::fs::write(&bin_path, &out.executable).expect("write server binary");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
                    .expect("chmod +x");
            }

            let mut child = Command::new(&bin_path)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn standalone asm HTTP server");

            let stdout = child.stdout.take().expect("stdout");
            let mut reader = BufReader::new(stdout);
            let mut ready = String::new();
            reader.read_line(&mut ready).expect("read READY line");
            assert_eq!(ready.trim(), "READY", "server failed to signal READY");

            let r1 = http_get(port, "/health");
            assert!(
                r1.starts_with("HTTP/1.1 200 OK\r\n") && r1.ends_with("\r\n\r\nok"),
                "unexpected /health response: {r1:?}"
            );

            let r2 = http_get(port, "/fib20");
            assert!(
                r2.starts_with("HTTP/1.1 200 OK\r\n") && r2.ends_with("\r\n\r\nfib(20)=6765"),
                "unexpected /fib20 response: {r2:?}"
            );

            let r3 = http_get(port, "/runtime");
            assert!(
                r3.starts_with("HTTP/1.1 200 OK\r\n") && r3.ends_with("\r\n\r\npi=3.14 len=4"),
                "unexpected /runtime response: {r3:?}"
            );

            let r4 = http_get(port, "/missing");
            assert!(
                r4.starts_with("HTTP/1.1 404 Not Found\r\n")
                    && r4.ends_with("\r\n\r\nnot found: /missing"),
                "unexpected /missing response: {r4:?}"
            );

            let status = child.wait().expect("wait server exit");
            let mut stderr = String::new();
            if let Some(mut err_pipe) = child.stderr.take() {
                let _ = err_pipe.read_to_string(&mut stderr);
            }
            assert!(
                status.success(),
                "server exited abnormally: {status:?}\nstderr={stderr}"
            );
        }

        // 3. Optional Docker verification on macOS/Linux hosts for Linux x86_64 and Linux aarch64.
        let docker_arch = if plat == Platform::LinuxX86_64
            && std::env::var_os("EMELA_ASM_DOCKER_X64").is_some()
        {
            Some("linux/amd64")
        } else if plat == Platform::LinuxAarch64
            && std::env::var_os("EMELA_ASM_DOCKER_ARM64").is_some()
        {
            Some("linux/arm64")
        } else {
            None
        };
        if let Some(docker_arch) = docker_arch {
            let tmp = tempfile::tempdir().expect("tempdir");
            let bin_path = tmp.path().join("emela-http-server");
            std::fs::write(&bin_path, &out.executable).expect("write linux server binary");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
                    .expect("chmod +x");
            }
            let mount = format!("{}:/work:ro", tmp.path().display());
            let script = format!(
                r#"set -eu
/work/emela-http-server > /tmp/srv.out 2>/tmp/srv.err &
PID=$!
i=0
while [ ! -s /tmp/srv.out ] && [ $i -lt 50 ]; do
  usleep 20000 2>/dev/null || sleep 0.1
  i=$((i + 1))
done
grep -q "^READY$" /tmp/srv.out
R1=$(printf 'GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n' | nc 127.0.0.1 {port})
R2=$(printf 'GET /fib20 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n' | nc 127.0.0.1 {port})
R3=$(printf 'GET /runtime HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n' | nc 127.0.0.1 {port})
R4=$(printf 'GET /missing HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n' | nc 127.0.0.1 {port})
wait $PID
printf '%s\n---\n%s\n---\n%s\n---\n%s\n' "$R1" "$R2" "$R3" "$R4"
"#
            );
            let out = Command::new("docker")
                .args([
                    "run",
                    "--rm",
                    "--platform",
                    docker_arch,
                    "-v",
                    &mount,
                    "alpine:latest",
                    "/bin/sh",
                    "-c",
                    &script,
                ])
                .output()
                .unwrap_or_else(|e| panic!("run docker {docker_arch} http server: {e}"));
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "docker {docker_arch} HTTP server failed: status={:?}\nstdout={stdout}\nstderr={stderr}",
                out.status
            );
            assert!(
                stdout.contains("200 OK") && stdout.contains("\r\n\r\nok"),
                "{stdout}"
            );
            assert!(stdout.contains("fib(20)=6765"), "{stdout}");
            assert!(stdout.contains("pi=3.14 len=4"), "{stdout}");
            assert!(
                stdout.contains("404 Not Found") && stdout.contains("not found: /missing"),
                "{stdout}"
            );
        }
    }
}
