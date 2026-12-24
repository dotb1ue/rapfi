# Contributing to Rapfi

For setup and gameplay, start with the [user guide](docs/User-Guide.md). For a bug report, include a short reproduction, the engine version, OS, build, rule, board size and relevant settings. A small [protocol transcript](docs/Protocol.md) is often enough to reproduce a search problem.

## Working on a change

[Build from source](docs/Building.md) and start with the smallest change that addresses the issue. Follow the surrounding style and [formatting rules](.clang-format). Keep unrelated refactoring and playing-strength changes in separate commits. Use a scoped subject such as `fix(protocol): reject invalid coordinates` and explain the reason for non-trivial changes in the body.

| Area | Start here |
| --- | --- |
| Board, move generation and rule handling | [game](Rapfi/game/) and [core](Rapfi/core/) |
| Evaluation and weight loading | [eval](Rapfi/eval/) |
| Alpha-beta, MCTS and worker management | [search](Rapfi/search/) |
| GUI commands and configuration | [command](Rapfi/command/) and [config.cpp](Rapfi/config.cpp) |
| Position storage and exchange | [database](Rapfi/database/) |
| Build options and CPU selection | [CMake](Rapfi/CMakeLists.txt) and [universal](Rapfi/universal/) |

Describe the intended behavior, how to reproduce the original problem and what you checked in the pull request. Update the relevant [reference](Readme.md#documentation) when a user-facing command, setting, file format or build procedure changes.

## Checking a change

Use the same configuration, weights and search limits on both revisions. State the compiler, CPU tier and thread count when reporting performance.

- **Alpha-beta.** Run `pbrain-rapfi bench` in a full build. Check both nodes and the final hash against the reference for those weights. A refactor should preserve them. If the search intentionally changes, explain the difference and record the new neural hash on a separate commit message line in the form `NNUE bench <8hex>`. Keep any classical hash on a different line.
- **MCTS.** The alpha-beta hash does not cover MCTS. Compare a fixed position and visit budget with one worker, including the root visit distribution. Test multiple workers separately for concurrency changes.
- **Portability.** For shared code, check a normal build and a single-thread build. Exercise the affected rules and platforms. Test WebAssembly locally when changing portable SIMD, Emscripten or command-module guards.
- **Performance.** Alternate baseline and candidate runs on fixed work. Check variation by running the same binary on both sides first. Verify the outputs before comparing timings. Speed measurements alone cannot establish Elo.

## CI and FishTest

> This section is intended for developers and maintainers. Users who only want to run Rapfi can skip it.

| Push to | Default behavior |
| --- | --- |
| `master` | Build and check Universal for Windows x64, Linux x64, Linux ARM64 and macOS (ARM64 + x64). Also check fixed AVX2 with GCC. |
| `test` | Build and pre-upload a Linux x64 Universal engine for FishTest. |
| `tune` | Use the same build and pre-upload, print tuning variables and never submit matches. |

Pre-uploading an engine does not start a match. For `master` and `test` pushes, put **one** match request at the end of the last commit title or on a separate line in its body. You can put `[avx2]` before or after the request. On `master` the request runs after release checks pass. Pull requests and manual runs never contact FishTest.

| Commit marker | Effect |
| --- | --- |
| `[fishtest]` | Request all four rules. |
| `[fishtest f15 f20]` | Request a subset of `f15` and `f20` (Freestyle), `s15` (Standard) and `r15` (Renju). Bare rule names have no effect. |
| `[avx2]` | Use fixed AVX2 for the FishTest engine only. Release downloads stay Universal. |
| `[skip fishtest]` | Keep CI checks and skip all FishTest uploads and matches, even if requested. |
| `[skip ci]` | [Skip GitHub push and PR workflows](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/skip-workflow-runs). Required checks may remain pending. |

For example, `[avx2] [fishtest s15 r15]` requests two fixed AVX2 matches. The automatic preset uses `10+0.1`, SPRT `0/5` and up to 25,000 games per rule. Set repository variables `FISHTEST_UNIVERSAL_BASELINE` and `FISHTEST_AVX2_BASELINE` to matching engine keys when comparing like builds. An unset key uses the server default for that rule. Check the baseline before interpreting Elo.

To verify without a match, run [Rapfi](.github/workflows/rapfi.yml) manually in GitHub Actions. [Universal checks](.github/workflows/universal.yml) also cross-compiles Android ARM64.
