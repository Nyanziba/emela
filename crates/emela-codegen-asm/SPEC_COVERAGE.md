# `[target.asm]` Spec Coverage & Burndown Ledger

This ledger maps normative `emela-lang/spec` requirements to automated verification tests in
`crates/emela-codegen-asm/tests/main.rs` and `crates/emela-driver/tests/asm_parity.rs`.
Every `emela_lir` IR node and every `emela_core::Builtin` (127 variants) is matched exhaustively
(`#![deny(clippy::wildcard_enum_match_arm)]`), so adding any new IR or builtin construct fails
compilation until explicitly handled or tracked.

| Spec Section | Requirement | Verified By | macOS arm64 | Linux aarch64 | Linux x86_64 | Windows x86_64 |
|---|---|---|---|---|---|---|
| `[target.number]` | `Int` / `Int64` two's-complement wrap (`+`, `-`, `*`, unary `-`, bitops) | `asm_parity::parity_int32_wrapping_div_rem_and_bitops`, `asm_parity::parity_int64_wrapping_div_rem_and_shifts`, `asm_parity::proptest_int_ops_and_branches_match_js_oracle` | PASS | PASS | PASS | PASS |
| `[target.number]` | `UInt8` / `UInt` / `UInt64` modular wrap, unsigned `/` `%` cmp, shifts, decimal formatting | `asm_parity::parity_unsigned_types_arithmetic_and_shifts`, `backend::asm::tests::cross_compiles_real_emela_program_to_all_four_platforms` | PASS | PASS | PASS | PASS |
| `[target.number]` | Division / remainder by `0` -> defect (exit `101`) | `asm_parity::parity_defects_div_zero_negative_shift_and_float_overflow` | PASS | PASS | PASS | PASS |
| `[target.number]` | `INT_MIN / -1` wraps (`INT_MIN`), `INT_MIN % -1 == 0` (`Int` & `Int64`) | `asm_parity::parity_int32_wrapping_div_rem_and_bitops`, `asm_parity::parity_int64_wrapping_div_rem_and_shifts` | PASS | PASS | PASS | PASS |
| `[target.number]` | Shifts: `by < 0` -> defect (`101`), `by >= width` clamp | `asm_parity::parity_int32_shifts_and_clamping`, `asm_parity::parity_defects_div_zero_negative_shift_and_float_overflow`, `asm_parity::proptest_int_ops_and_branches_match_js_oracle` | PASS | PASS | PASS | PASS |
| `[target.number]` | `Float` IEEE 754 arithmetic, `NaN` 6-way cmp, `-0.0 == 0.0`, `±Inf` | `asm_parity::parity_float_ieee754_nan_inf_signed_zero_and_rounding`, `asm_parity::proptest_float_cmp_and_rounding_match_js_oracle` | PASS | PASS | PASS | PASS |
| `[target.number]` | `Float.floor` / `ceil` / `round` (ties-away) / `truncate` + exact i32 boundary & NaN/range defect | `asm_parity::parity_float_ieee754_nan_inf_signed_zero_and_rounding`, `asm_parity::parity_defects_div_zero_negative_shift_and_float_overflow`, `asm_parity::proptest_float_cmp_and_rounding_match_js_oracle` | PASS | PASS | PASS | PASS |
| `[target.tail-call]` | Constant-stack self-tail recursion (`loop`/`recur` 100k iters), tuples, bundled `Ord`/`Int`/`Float` core | `asm_parity::parity_control_flow_eval_order_exit_code_and_bundled_core_numeric` | PASS | PASS | PASS | PASS |
| `[dyn.order]` | Strict left-to-right argument & short-circuit evaluation | `asm_parity::parity_control_flow_eval_order_exit_code_and_bundled_core_numeric` | PASS | PASS | PASS | PASS |
| `[target.asm.output]` | `ExitCode(0..255)` exits `n`; unit `main` exits `0` | `asm_parity::parity_control_flow_eval_order_exit_code_and_bundled_core_numeric`, `ci-asm.yml` | PASS | PASS | PASS | PASS |
| `[target.asm.external]` | Unreachable `@external` allowed; reachable user `@external` -> `E5001` | `asm_parity::external_reachability_enforces_e5001_only_when_reachable` | PASS | PASS | PASS | PASS |
| `[cmd.doctor]` | `emela doctor --target asm` passes with `programs: []` | `emela_driver::command::doctor::process_tests::asm_target_passes_without_external_tools`, `ci-asm.yml` | PASS | PASS | PASS | PASS |
| `[target.asm]` | Bit-exact ISA encoding vs `clang` assembler (AArch64 & x86_64), no Darwin `x18`, Mach-O SHA-256 / ELF64 / PE32+ IAT | `emela_codegen_asm::clang_assembler_bit_exact_cross_check_aarch64_and_x86_64` (12 tests) + `ci-asm.yml` | PASS | PASS | PASS | PASS |
| `[data]` | Multi-field user `enum`, `type` records, recursive ADTs, tuples, immutable `List` (`map`/`fold`/`reverse`) | `asm_parity::parity_enums_records_recursive_trees_lists_and_closures`, `backend::asm::tests::cross_compiles_real_emela_program_to_all_four_platforms` | PASS | PASS | PASS | PASS |
| `[fn.closure]` | Capturing closures, currying, higher-order indirect calls (`blr` / `call r64`) | `asm_parity::parity_enums_records_recursive_trees_lists_and_closures` | PASS | PASS | PASS | PASS |
| `[data.array]` | `Std.Array` (`from_list`, `to_list`, `size`, `get`, `get_or`, `load_unchecked`, `set` + OOB defect, `slice` clamping, `concat`, `map_range`) | `asm_parity::parity_arrays_and_string_join`, `backend::asm::tests::cross_compiles_real_emela_program_to_all_four_platforms` | PASS | PASS | PASS | PASS |
| `[target.string]` | `String.append`, `String.concat` / `String.join`, `String.byte_size`, `Show` for `List` | `asm_parity::parity_arrays_and_string_join` | PASS | PASS | PASS | PASS |
| `[target.number]` | `Float.to_string` (pure-Emela self-hosted Dragon4 shortest round-trip, `.0` integral rule, `e+21`/`e-7`, subnormals, `-0.0`, `NaN`, `±Infinity`) | `asm_parity::parity_float_to_string_pure_emela_dragon4` + `proptest_float_cmp_and_rounding_match_js_oracle` | PASS | PASS | PASS | PASS |
| `[target.string]` | Pure-Emela self-hosted Unicode 17.0.0 `String.length` (UAX #29 grapheme clusters), `contains`, `starts_with`, `ends_with`, `trim`, `to_ascii_lowercase`, `to_ascii_uppercase` | `asm_parity::parity_string_unicode_and_self_hosted_runtime` | PASS | PASS | PASS | PASS |
| `[target.net]` | OS I/O & TCP socket intrinsics (`os_read`/`write`/`close`, `tcp_listen`/`accept`/`connect`/`read`/`write`/`close` via BSD/Linux syscalls & Win32 `WS2_32.DLL`) + pure-Emela standalone HTTP/1.1 server | `asm_http_server::pure_emela_http_server_cross_compiles_and_serves_real_tcp_requests` | PASS | PASS | PASS | PASS |
| `[dyn.error]` | Checked errors (`error`, `fails`, `fail`, `escape`, `IsError`/`AsError`, higher-order `{fails}` propagation, uncaught `error: <shown>` exit `1`, verified on `emela-ai/grid`) | `asm_parity::parity_checked_errors_fail_escape_and_uncaught` | PASS | PASS | PASS | PASS |
| `[dyn.suspend]` | `effect` / `handler` / `suspend fn` fiber runtime | Strict bidirectional `asm_parity::xfail_ledger_is_strict_and_bidirectional` (`XFAIL_CASES`) | XFAIL | XFAIL | XFAIL | XFAIL |
