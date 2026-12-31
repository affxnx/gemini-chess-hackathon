# Experiment Log

All wins, regressions, and baseline measurements are recorded honestly here.

| Entry | Date (UTC+5) | Phase | Change / Experiment | Backend / Build | Key Verified Metrics | Decision |
|---|---|---|---|---|---|---|
| 001 | 2027-01-01 | Phase 1 | Clean-room workspace, BMI2/Magic bitboards, Perft, 64B Lockless XOR TT + Win32 `VirtualAlloc`/`MEM_DECOMMIT` + `MapViewOfFile`, strict UCI (`AutoStopStability=0`), WASM SIMD128 wrapper | `x86_64-pc-windows-msvc` (`-C target-cpu=skylake`), default Magic fallback, `wasm32-unknown-unknown` (`+simd128`) | 12/12 tests pass on both Magic (`1.08s`) and Skylake BMI2 (`0.53s`); 5/5 Perft = `12,151,656` exact; Startpos D6 = `119,060,324` (`763.91 ms`, `155.86 MNPS`); Kiwipete D5 = `193,690,690` (`953.20 ms`, `203.20 MNPS`); Bootstrap alpha-beta 1T = `4.17 MNPS` (D8 in `1285 ms`); Idle Private RAM (`Hash=256 MB`) = `1.51 MiB`; Active = `258.17 MiB`; Post-decommit (`IdleDecommitSec=2`) = `1.56 MiB`; Priority = `BelowNormal`; PowerShell-piped `stop -> bestmove` = `7.720 ms` (includes reading 8 buffered `info` lines; verify sub-ms native timing in Phase 2); `uci.exe` = `350,208 B` (`342 KB`); `engine_wasm.wasm` = `246,549 B` (`241 KB`); `C:` free = `19.90 GiB` | KEEP (Phase 1 baseline locked) |
