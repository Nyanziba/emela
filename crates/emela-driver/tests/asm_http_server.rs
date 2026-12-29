//! End-to-end verification of the 100% pure-Emela self-hosted HTTP/1.1 server compiled directly
//! to standalone machine code (`--target asm`) over OS I/O & TCP socket intrinsics — zero C,
//! zero libc, zero external assembler/linker.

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

    // 1. Cross-compile the pure-Emela HTTP/1.1 server to ALL 4 platforms directly to machine code!
    let runtimes = emela_driver::asm_runtimes();
    for (plat, expected_magic) in [
        (Platform::MacOsArm64, &[0xCFu8, 0xFA, 0xED, 0xFE][..]),
        (Platform::LinuxAarch64, b"\x7FELF"),
        (Platform::LinuxX86_64, b"\x7FELF"),
        (Platform::WindowsX86_64, b"MZ"),
    ] {
        let out = compile_trusted_runtime_program(
            &core_mod,
            plat,
            true,
            emela_codegen_asm::AsmRuntimes {
                float_to_string: runtimes.float_to_string,
                string: runtimes.string,
            },
        )
        .unwrap_or_else(|e| panic!("compile HTTP server for {}: {e:?}", plat.name()));
        assert!(
            out.executable.starts_with(expected_magic),
            "unexpected magic for {}",
            plat.name()
        );

        // 2. On Unix host platforms (macOS arm64 / Linux x86_64 / Linux aarch64), actually RUN
        //    the standalone binary and send 4 real HTTP/1.1 requests over loopback TCP!
        if Some(plat) == Platform::host()
            && matches!(
                plat,
                Platform::MacOsArm64 | Platform::LinuxAarch64 | Platform::LinuxX86_64
            )
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            let bin_path = tmp.path().join("emela-http-server");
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
            assert!(status.success(), "server exited abnormally: {status:?}");
        } else if plat == Platform::LinuxX86_64
            && std::env::var_os("EMELA_ASM_DOCKER_X64").is_some()
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            let bin_path = tmp.path().join("emela-http-server");
            std::fs::write(&bin_path, &out.executable).expect("write linux x64 server binary");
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
                    "linux/amd64",
                    "-v",
                    &mount,
                    "alpine:latest",
                    "/bin/sh",
                    "-c",
                    &script,
                ])
                .output()
                .expect("run docker linux/amd64 http server");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "docker x64 HTTP server failed: status={:?}\nstdout={stdout}\nstderr={stderr}",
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
