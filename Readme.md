<div align="center">
  <img src="https://github.com/dhbloo/rapfi/blob/master/Logo.png?raw=true">
  <h3>Rapfi</h3>
  A free and powerful Gomoku/Renju engine.
  <br>
  <br>

  [Report bug](https://github.com/dhbloo/rapfi/issues/new)
  ·
  [Open a discussion](https://github.com/dhbloo/rapfi/discussions/new)
  ·
  [Discord](https://discord.gg/7kEpFCGdb5)
  ·
  [Gomocalc](https://gomocalc.com)
  <br>

  [![Build](https://img.shields.io/github/actions/workflow/status/dhbloo/rapfi/rapfi.yml?branch=master&style=for-the-badge&label=rapfi&logo=github)](https://github.com/dhbloo/rapfi/blob/master/.github/workflows/rapfi.yml)
  [![License](https://img.shields.io/github/license/dhbloo/rapfi?style=for-the-badge&label=license&color=success)](https://github.com/dhbloo/rapfi/blob/master/Copying.txt)
  <br>
  [![Release](https://img.shields.io/github/v/release/dhbloo/rapfi?style=for-the-badge&label=official%20release)](https://github.com/dhbloo/rapfi/releases/latest)
  [![Commits](https://img.shields.io/github/commits-since/dhbloo/rapfi/latest?style=for-the-badge)](https://github.com/dhbloo/rapfi/commits/master)
  <br>

</div>



## Overview

Rapfi is a free and powerful Gomoku/Renju (Five in a row) playing engine that analyzes Gomoku/Renju positions and computes the optimal moves. Rapfi engine uses advanced alpha-beta search algorithm with classical and NNUE (Efficiently Updateable Neural Network) evaluation, which achieves more precise evaluation with a significantly larger computation that benefits from the x86-64 vector instructions (such as SSE or AVX).

The engine itself does not contain a graphics user interface (GUI). In order to use it comfortably, you may need a compatible GUI to display the game positions and analysis results and make it easy to input moves. Compatible Gomoku/Renju GUIs include [piskvork](https://github.com/wind23/piskvork_renju), [qpiskvork](https://github.com/Joker2770/qpiskvork) and [Yixinboard](https://github.com/dhbloo/Yixin-Board). Yixinboard is mostly recommended at this moment as it supports the full analysis and database functionality.

You can download a pre-built package of the Rapfi engine and the Yixinboard GUI in the latest [release](https://github.com/dhbloo/rapfi/releases/latest).



## Project Structure

This repository contains the following files and several related subprojects:

+ [Readme.md](https://github.com/dhbloo/rapfi/blob/master/Readme.md), the file you are currently reading.
+ [Copying.txt](https://github.com/dhbloo/rapfi/blob/master/Copying.txt), a text file containing the GNU General Public License version 3.
+ [AUTHORS](https://github.com/dhbloo/rapfi/blob/master/AUTHORS), a text file with the list of authors for the Rapfi project.
+ [Rapfi](https://github.com/dhbloo/rapfi/tree/master/Rapfi), a subdirectory containing the full source code of the Rapfi Gomoku/Renju engine, including a CMakeList.txt that can be used to compile Rapfi with CMake.
+ [Gomocalc](https://github.com/dhbloo/gomoku-calculator/tree/master), a subproject containing the source code of the web application [Gomoku Calculator](https://gomocalc.com).
+ [Trainer](https://github.com/dhbloo/pytorch-nnue-trainer/tree/master), a subproject containing the source code for the NNUE training code.
+ [Networks](https://github.com/dhbloo/rapfi-networks/tree/main), a submodule containing the latest network weights and config file to be used with the Rapfi engine.



## Usage

To use Rapfi engine, first acquire the engine executable either by getting it from Github releases or compiling it yourself. After that, acquire the preset config file, as well as both classical and NNUE evaluation weights from [the network repo](https://github.com/dhbloo/rapfi-networks). Place all weight files and config file in the directory containing the Rapfi engine executable, then Rapfi will automatically find and load required files.

### Piskvork Protocol

When using the Rapfi engine, a user interface program or a match manager program communicates with the engine by sending commands and receiving results via a process pipe. The [Piskvork protocol](https://plastovicka.github.io/protocl2en.htm) describes a standard text-based protocol used to communicates with a Gomoku/Renju engine, which is the default protocol that Rapfi uses when started with no extra commands. Besides the basic protocol, Rapfi also supports the extra commands from the [Yixin-Board extension](https://github.com/accreator/Yixin-protocol/blob/master/protocol.pdf). In addition, Rapfi supports some custom command extensions which are listed in the [documentation](https://github.com/dhbloo/rapfi/wiki/Protocol).

For more information on the Piskvork protocol, please see the [wiki](https://github.com/dhbloo/rapfi/wiki/Protocol).



### Database Storage Options

The engine reads database settings from `config.toml`. Add these tables to an
existing configuration to select YixinDB storage:

```toml
[database]
type = "yixindb"
url = "rapfi.db"
enable_by_default = false

[database.yixindb]
compressed_save = true
compression_level = 3
save_on_close = true
num_backups_on_save = 1
ignore_corrupted = false

[database.maintenance]
default_threads = 0
max_threads = 16
```

Native range-segmented storage is opt-in and uses a new experimental file format.
Earlier experimental RDB files are not supported.

```toml
[database]
type = "rapfidb"
url = "rapfi.rdb"
enable_by_default = false

[database.rapfidb]
memory_mib = 512
```

`memory_mib` is an integer budget for native storage-owned memory, with a minimum
of 128 MiB. The budget excludes the OS file cache and mapped-file residency and
is not a process memory limit. The selected path names the manifest, with sibling
WAL, lock and segment files. Keep the whole family together.
Standalone commands select it with `--type rapfidb --rapfidb-memory-mib 512`.
These options also apply to the destination of `DBSPLIT` and source of `DBMERGE`.
The default standalone backend remains `yixindb`.

New native writes target 16 KiB pages and use HC3 compression when it reduces
their size. Existing raw and compressed segments remain readable; existing pages
adopt the current write policy only when re-encoded during touched-range rewrites.

For native storage, `DBFLUSH` and closing the storage synchronize accepted writes
to the WAL. Normal saves do not force a compaction. Automatic compaction runs as
needed under write pressure; standalone `DBCOMPACT` explicitly compacts pending
changes into the affected segments and checkpoints the covered WAL prefix.
`DBCOMPACT` reports an error for other backends. Native compaction uses one
background coordinator in multithreaded builds. It can rewrite independent
touched ranges concurrently, bounded by the maintenance thread allowance below
and its scratch-memory budget; the coordinator counts toward that allowance.
Single-threaded builds, WASM, and jobs touching only one range run serially.

Standalone conversion uses a fresh destination:

```text
pbrain-rapfi database --import-yxdb source.db --url converted.rdb
pbrain-rapfi database --export-yxdb exported.db --url converted.rdb
```

These flags explicitly select native conversion; `--type rapfidb` is optional.
Import accepts raw Legacy/V2 YXDB or Legacy/V2 YXDB in a single complete LZ4 frame
with a content checksum, and rejects trailing input. Ordinary YXDB opens accept
a wider range of input. Conversion preserves the first source occurrence of
each colored key. Foreign key order uses bounded external sorting with a
64 MiB sort budget plus codec scratch. Legacy text uses the configured
`database.legacy_file_code_page`. Export includes the complete committed WAL view
without opening the source as writable storage, repairing it, or compacting it.
The native source must be closed by other writers and retain its existing lock
sidecar. Standalone database tooling parses the configured database settings
without attaching its default storage.

Export writes YXDB V2 with LZ4 level 3 by default; existing
`--yixindb-compressed-save=false` and `--yixindb-compression-level` options select
raw output or another level. The destination and its sidecars must not already
exist; conversion has no overwrite option. Import and export are mutually
exclusive and cannot be combined with `--commands` or extra positional inputs.
Each conversion exits after reporting record counts, bytes and whether external
sorting was used.

`compression_level` accepts integers from 0 to 12. Levels 0-2 use fast LZ4;
levels 3-12 use LZ4HC, spending more CPU time to reduce file size. The default
is 3, preserving the original Rapfi compression choice. Level 0 is still
compressed; use `compressed_save = false` for uncompressed output. The level
does not affect reading existing files or model weights. Each opened storage
keeps its selected level until it is reopened.

`default_threads` and `max_threads` control database branch copy/delete maintenance
independently of search threads. Both accept nonnegative integers up to 2147483647.
For either setting, 0 means hardware concurrency, with a fallback of 1 when the
hardware count is unknown. Each operation captures the smaller resolved count;
the scheduler caps actual workers at hardware concurrency and can use fewer for
the available work. Single-threaded builds always use 1. The defaults request
hardware concurrency capped at 16. Set both to
0 to allow all hardware threads, or set `default_threads = 1` to run serially.
Config reloads retain an omitted thread setting's previous value.

The standalone `database` command accepts `--database-threads` and
`--database-max-threads` to override these maintenance settings for its command
session. For example, `pbrain-rapfi database --url rapfi.db --database-threads 4
--database-max-threads 8` permits up to 4 maintenance workers. Omitted overrides
use the loaded configuration. These flags apply to maintenance operations, rather
than the storage creation options for a nested `DBSPLIT` or `DBMERGE` command.

The standalone `database` command uses its own creation options:

| TOML option under `database.yixindb` | Command-line option | Default |
| --- | --- | --- |
| `compressed_save` | `--yixindb-compressed-save` | `true` |
| `compression_level` | `--yixindb-compression-level` | `3` |
| `save_on_close` | `--yixindb-save-on-close` | `true` |
| `num_backups_on_save` | `--yixindb-backup-on-save` (legacy boolean: zero or one backup) | `1` / `true` |
| `ignore_corrupted` | `--yixindb-ignore-corrupted` | `false` |

For example, `pbrain-rapfi database --url rapfi.db --yixindb-compression-level 0`
selects fast compression. Use `--yixindb-compressed-save=false` for uncompressed
output. The same creation options are accepted by `DBSPLIT` for its destination
and by `DBMERGE` for its source; specify the level separately for each opened
database. For paths with spaces, use double quotes, as in
`DBSPLIT --url "Books\opening branch.db"`. Backslashes inside these quotes
are literal. `DBMERGE` requires an existing source book or its recovery backup.
`DBSPLIT` and `DBSPLITPASS` save their destination before reporting success.
Run `pbrain-rapfi database --help` for the complete command-line help.

Database key identity includes the black/white stone split as well as coordinates
and side to move. Existing YXDB files remain readable; files in the older key
order are sorted during loading when necessary. Distinct colored positions are
preserved, while exact duplicates retain their first occurrence.

New YixinDB files and every actual YixinDB save use YXDB version 2. The first
metadata record declares `charset="UTF-8"` and `format_version=2`; data keys encode
the color split and side to move directly, using compact keys for ordinary
alternating positions. This preserves positions reached through multiple PASS
moves without encoding PASS history. Raw and LZ4 files use the same versioned
records, and compression remains at level 3 by default. Older binaries cannot
safely edit V2 files: strict readers reject the first typed data key, while
permissive readers may skip or misread records; an empty V2 file may still be
accepted as empty.

An existing legacy database upgrades to V2 when actual changes are saved by
`DBFLUSH` or, with `save_on_close=true`, when the storage closes. Read-only
sessions, no-op updates, and charset conversion during loading alone leave the
existing file unchanged. `DBFLUSH` on a clean existing file also leaves its bytes
unchanged, including an empty legacy file; it does not force a conversion.

Keep a separate copy of the original legacy file if it must remain editable by
older binaries. The configured `_bak<N>` rotation preserves only a bounded save
history; later saves can replace the original legacy backup. With backups disabled,
no rotated legacy copy is retained. To create a V2 copy while preserving the source,
choose a distinct destination path that does not yet exist and start:

```text
pbrain-rapfi database --url migrated.db --yixindb-save-on-close=false
```

Then enter these database commands:

```text
DBMERGE --url legacy.db --yixindb-save-on-close=false
DBFLUSH
QUIT
```

Check that the merge and flush succeed before using the destination. The source
remains unchanged; `--yixindb-save-on-close=false` applies to the source opened by
`DBMERGE` as well as to the destination in this example. A new destination is saved
in V2 even when the source is empty.

An ordinary save fails if the captured snapshot cannot be written losslessly.
This includes invalid key fields and text over 65,530 bytes. Validation or
serialization failure preserves the existing primary file and leaves changes
unsaved; correct or remove the offending record before retrying. A later publication
or sync failure can report failure after a complete V2 file has replaced the primary;
changes remain pending and a retry also writes V2. A successful save covers its
captured snapshot; writes arriving afterward remain pending.

`LABEL_NULL` is a structural scaffold with zero value, depth and bound and no text.
`LABEL_NONE` is an ordinary undetermined record with optional evaluation or comment
data. Writable `ALL`/`ALLT` queries register missing non-root positions as scaffolds;
board-text annotations live on an ordinary parent record and register a missing
child as a scaffold. Empty annotations do not create records. Completed searches
and payload-bearing writes use an ordinary label while preserving their payload.

Legacy null-label records with payload are normalized to `LABEL_NONE` in memory.
An explicit save persists this repair; merely opening and closing an otherwise
unchanged database preserves its original bytes. The next real edit follows the
normal modified-save path. This changes raw labels and their overwrite/search
treatment; it is not a behavior-neutral search refactor.

Failed saves report the cause, a plain-language result, then
`ERROR DATABASE SAVE FAILED result=... cause=... stage=...`.
Results are `unchanged` (this attempt did not replace the database file),
`restored` (a previous version was restored), `unconfirmed` (replacement occurred
but confirmation failed), or `uncertain` (the file state is unresolved). An
`unchanged` result does not imply that earlier attempts or other programs left
the file untouched. Causes are `record`, `file`, `memory`, or `internal`; the
stage remains a diagnostic detail. Recovery can report its own additional cause.
Do not treat a failed save as complete or delete unresolved `.tmp` and
`.replace.bak` files. Successful and no-op responses remain unchanged.

Record errors use the copyable CLI key when it represents the exact stored key.
Malformed or non-roundtrippable legacy keys retain their original numeric
identity. Neither form logs comment contents. `YXEDITTEXTDATABASE` also rejects
an oversized resulting UTF-8 record before mutation, including any retained board
text in the 65,530-byte limit. Board-text edits enforce the same combined limit
before changing the parent record or creating a child scaffold.

Standalone `KEYSET` and `BOARDSET` reject out-of-range numeric fields, oversized
text and null-label payloads before mutation. Use `label "(none)"` for an
undetermined record with text or numeric data. Key dimensions and combined
stone counts are checked before constructing the key; PASS color imbalances,
rectangular keys and supported legacy coordinate representations remain valid.

The standalone `PUTBOARD <rule> <width> <height> <history>` command accepts
coordinate history such as `h8i8`, PASS as `--` (for example `--h8` or `h8--`),
and `(empty)` to clear the history. Use one complete command per line, or separate
commands with `;` in `--commands`. `CURRENTBOARD` returns the same rule, dimensions
and history syntax. Duplicate coordinates, consecutive PASS moves and histories
exceeding the board's PASS capacity are rejected. Invalid input leaves the current
board and rule unchanged. These history extensions do not apply to DB key coordinate
lists or the opening/benchmark position parsers.

Database display queries include a legal PASS last, displayed as `-1,-1`. Renlib
exports preserve real PASS moves after an explicit synthetic root; ordinary-first
legacy libraries remain readable. Empty-root annotations are imported on the
empty position, while an unannotated synthetic root creates no database record.
PASS has no board-text coordinate. On import, recognized positional labels and
comments stay on the PASS position; other PASS node text is converted into a
positional comment, before the node comment, using the existing comment separator.
This annotation conversion is not a byte-identical Renlib text round-trip. The
`ignoreBoardText` and `ignoreComment` import settings still govern their respective
source annotations. Consecutive PASS moves are rejected.

Branch deletion and splitting retain their existing strict-alternation defaults.
The standalone database commands `DBDELETEALLPASS` and `DBSPLITPASS` explicitly
select PASS-inclusive structural maintenance; their protocol counterparts are
`YXDELETEDATABASEALLPASS` and `YXDBSPLITPASS`. They accept the same position and
destination syntax as the original commands. PASS-inclusive deletion also
accepts the existing label filters: `W`, `L`, `WL`, `WLD`, `NONWL`, `NONWLD`,
`WLNOSTEP`, and `WLINSTEP <step>`, each with an optional `RECURSIVE` suffix.
For example, `DBDELETEALLPASS WRECURSIVE` continues through non-W records,
while `DBDELETEALLPASS W` stops at them; `DBDELETEALLPASS WLINSTEPRECURSIVE 5`
uses the same step predicate as strict deletion.

This scope selects stored per-color stone supersets of a root symmetry,
irrespective of stone-count alternation or side to move. It includes the root's
opposite-side twin while keeping the root key itself. It does not reconstruct
legal move histories or enforce Renju terminal rules. Without a filter, connecting
positions need not be stored: candidate twins form one component, and an internal
PASS edge cannot protect that component. A surviving outside ordinary parent or
noncandidate twin protects it, with the root excluded as a protector. Splitting
still keeps existing destination records and copies the path to the root separately.

With a filter, traversal requires connected canonical stored ordinary/PASS keys.
Matching orphans, disconnected PASS cycles, and noncanonical or repeated-coordinate
records are retained, as are keys with out-of-board coordinates, unsupported counts,
or invalid side to move. The root is a virtual filter source even when not stored;
its PASS twin and ordinary children can both be reached directly. It never
protects a descendant. A nonmatching record stops its path (`NoDelete`), or passes
the filter onward with a `RECURSIVE` suffix (`NoDeleteRecursive`). An admissible
deletion passes an unfiltered cascade onward. A blocked deletion stays stopped.
An independent cascade can override either keep verdict.

For a true PASS pair, both entries can be deleted together only with an independent
incoming deletion and admissible outside-parent protection for both. Otherwise,
a retained recursive gateway can pass its filter across PASS and delete its twin
when that twin has no additional surviving parent. That deletion cannot feed back
through PASS to delete its own gateway. These examples assume no extra protectors
except where stated; A and B are opposite-side keys with identical colored stones:

| Incoming paths and verdicts | Result |
| --- | --- |
| Root reaches A=NoDeleteRecursive; PASS reaches B=DeleteRecursive | Keep A; delete B; reverse PASS does not delete A |
| Same, with B independently filter-reached through exactly one outside KeptRecursive gateway | Delete both; the outside gateway supplies an independent deletion seed |
| Outside input deletes A; B has no filter input | Delete both by cascade; do not call B's filter |
| Outside filters request DeleteRecursive for A and NoDelete for B | Delete both if B admits A's cascade |
| Root reaches A=NoDeleteRecursive; B=DeleteRecursive; B has one stopped outside parent | Keep both; the outside survivor blocks deletion |
| Root reaches A=NoDeleteRecursive; B=DeleteRecursive; B has two distinct outside KeptRecursive gateways | Keep both; neither outside gateway can exclude the other |
| Only B has an outside filter input and returns NoDelete | Keep both; A receives no filter call |
| Neither member has an outside filter or cascade input | Keep both; the PASS cycle creates no connectivity |

Filter callbacks run serially, once per filter-reached entry. Stone layers and
PASS components follow database key order. Within a component, outside-filter-reached
members are called BLACK first; after the joint-deletion decision, retained gateways
may cause a first call to their twin. A WHITE gateway is therefore called before
a newly reached BLACK twin. Cascade-only entries receive no callback unless a
retained gateway later reaches them with a filter. Each callback receives a temporary
record with captured label/value/depth/bound and empty text; changes are discarded.
Callback code must not retain that reference, mutate the same storage, or recursively
maintain it. Exceptions propagate; already applied deletions are not rolled back.

## Build from source

You can build Rapfi engine from source in an environment with [CMake](https://cmake.org/) installed. Rapfi can be compiled with common compilers with C++17 supports such as msvc, gcc and clang. With cmake and compiler installed and available from shell, Rapfi can be compiled with existing presets:

```bash
cd Rapfi
cmake --preset x64-clang-Native
cmake --build build/x64-clang-Native
```

The above preset builds Rapfi with multi-threading support and native instruction sets targeting x86-64(amd64) platforms. To build it for running on other CPUs with different capabilities, other presets can be chosen accordingly. You can list all available presets with the following command:

```bash
cd Rapfi
cmake --list-presets
```

You can also specify exact combination for instruction supports and other features through CMake options. To see description for all the CMake compile options, please refer to `CMakeLists.txt`. For example, to build Rapfi with only SSE and AVX2 support, use the following command:

```bash
mkdir -p Rapfi/build/x64-clang-AVX2 && cd Rapfi/build/x64-clang-AVX2
cmake ../.. -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release -DUSE_SSE=ON -DUSE_AVX2=ON -DUSE_AVX512=OFF -DUSE_BMI2=OFF -DUSE_VNNI=OFF
cmake --build .
```

To build Rapfi for the ARM64 platform with NEON support, use the following command:

```bash
mkdir -p Rapfi/build/arm64-clang-NEON && cd Rapfi/build/arm64-clang-NEON
cmake ../.. -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release -DUSE_NEON=ON -DUSE_NEON_DOTPROD=OFF
cmake --build .
```

It is recommended to use the Clang compiler, which is tested to provide the best speed across different compilers. When compiling for Windows, consider using one of **LLVM/Clang for Windows** / **Clang-CL for Visual Studio** / **MinGW-w64-Clang**, which compiles the engine binary with significantly higher speed than the builtin MSVC compiler in Visual Studio.

### Build a Universal executable

Use the following commands from `Rapfi/` with Ninja and an upstream Clang toolchain. Choose `arm64-clang-Universal` for ARM64.

```sh
cmake --preset x64-clang-Universal
cmake --build --preset x64-clang-Universal
build/x64-clang-Universal/pbrain-rapfi --cpu-info
```

A Universal executable selects one complete engine at startup. It checks CPU and OS support once, so search uses the same calls as a fixed build. Keep the configuration and weights alongside the executable.

Run `--cpu-info` to see which engines were built, which are available and which was selected. On each architecture the last supported tier in the table wins.

| Target | Tier | Requirements |
| --- | --- | --- |
| x86-64 | `base` | Baseline x86-64 |
| | `sse` | SSE3, SSSE3, SSE4.1, SSE4.2 and POPCNT |
| | `avx2` | `sse` plus AVX2, FMA and OS support for AVX state |
| | `avxvnni` | `avx2` plus AVX-VNNI |
| | `avx512` | `avx2` plus F16C, BMI2, AVX-512F, DQ, BW and OS support for AVX-512 state |
| | `avx512vnni` | `avx512` plus AVX-512VL and AVX-512 VNNI |
| ARM64 | `neon` | Baseline ARM64 |
| | `dotprod` | OS-reported integer dot product support |

The two VNNI extensions are independent. A CPU can run `avx512vnni` even if it lacks 256-bit AVX-VNNI.

Set `RAPFI_MAX_ISA` to limit selection. For example, `avx2` allows `avx2`, `sse` and `base`. An unavailable tier falls back to the highest supported tier below it. An unknown name is an error. Leave the variable unset for automatic selection.

WebAssembly uses separate modules selected by the host before instantiation.

Universal builds need the GNU-style Clang driver and matching LLVM development files on the build host. The build uses LLVM's C++ API to keep template definitions and startup code private to each engine. Put the matching tools on `PATH` or set `LLVM_CONFIG` and `HOST_CLANGXX` explicitly. Fixed and Native presets do not require this extra build tool. Use a fresh, single-configuration build directory without global ISA flags, LTO, sanitizers or ONNX.

- On Windows use MinGW Clang. For cross-builds set the target toolchain and processor in CMake and keep host LLVM separate.
- On macOS put Homebrew LLVM first on `PATH`. To ship both architectures build each separately with `CMAKE_OSX_ARCHITECTURES=arm64` or `x86_64`, then combine the executables with `lipo -create`.
- For Android use the NDK toolchain with the matching host LLVM major version. For example, use NDK r29 with LLVM 21. Android Release builds omit engine debug records because NDK and upstream LLVM encodings can differ.

```sh
cmake -G Ninja -S . -B build/android -DUSE_UNIVERSAL=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_static
cmake --build build/android
```

### Build for WebAssembly

To build Rapfi for WebAssembly, you need to have the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html) installed. After that, activate the Emscripten environment, and use the following commands to build Rapfi:

```bash
# Make sure you have activated the Emscripten environment
mkdir -p Rapfi/build/wasm-multi-simd128 && cd Rapfi/build/wasm-multi-simd128
emcmake cmake ../.. -DCMAKE_BUILD_TYPE=Release -DNO_COMMAND_MODULES=ON -DUSE_WASM_SIMD=ON -DUSE_WASM_SIMD_RELAXED=OFF
emmake cmake --build .
```

To target browsers with different WebAssembly SIMD support, you can turn on or turn off the `USE_WASM_SIMD` and `USE_WASM_SIMD_RELAXED` options. Additionally, you can turn on or turn off the `NO_MULTI_THREADING` option to disable multi-threading support in the WebAssembly build, which is required for browsers that do not support WebAssembly threads.

## CI and FishTest

> This section is intended for developers and maintainers. Users who only want to run Rapfi can skip it.

| Push to | Default behavior |
| --- | --- |
| `master` | Build and check Universal for Windows x64, Linux x64, Linux ARM64 and macOS (ARM64 + x64). Also check fixed AVX2 with GCC. |
| `test` | Build and pre-upload a Linux x64 Universal engine for FishTest. |
| `tune` | Use the same build and pre-upload, print tuning variables and never submit matches. |

Pre-uploading an engine does not start a match. For `master` and `test` pushes, put **one** match request at the end of the last commit title or on a separate line in its body. You can put `[avx2]` before or after the request. On `master` it runs after the release checks pass. Pull requests and manual runs never contact FishTest.

| Commit marker | Effect |
| --- | --- |
| `[fishtest]` | Request all four rules. |
| `[fishtest f15 f20]` | Request a subset of `f15` and `f20` (Freestyle), `s15` (Standard) and `r15` (Renju). Bare rule names have no effect. |
| `[avx2]` | Use fixed AVX2 for the FishTest engine only. Release downloads stay Universal. |
| `[skip fishtest]` | Keep CI checks and skip all FishTest uploads and matches, even if requested. |
| `[skip ci]` | [Skip GitHub push and PR workflows](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/skip-workflow-runs). Required checks may remain pending. |

For example, `[avx2] [fishtest s15 r15]` requests two fixed AVX2 matches. The automatic preset uses `10+0.1`, SPRT `0/5` and up to 25,000 games per rule. Set repository variables `FISHTEST_UNIVERSAL_BASELINE` and `FISHTEST_AVX2_BASELINE` to matching engine keys when comparing like builds. An unset key uses the server default for that rule. Check the baseline before interpreting Elo.

To verify without a match, run **Rapfi** in GitHub Actions. **Universal checks** also cross-compiles Android ARM64. For a changed search signature, put `NNUE bench <8hex>` on its own commit message line.

## Terms of use

### GNU General Public License version 3

Rapfi is free and distributed under the [**GNU General Public License version 3**](https://github.com/dhbloo/rapfi/blob/master/Copying.txt) (GPL v3). Essentially, this means you are free to do almost exactly what you want with the program, including distributing it among your friends, making it available for download from your website, selling it (either by itself or as part of some bigger software package), or using it as the starting point for a software project of your own.

The only real limitation is that whenever you distribute Rapfi in some way, you MUST always include the license and the full source code (or a pointer to where the source code can be found) to generate the exact binary you are distributing. If you make any changes to the source code, these changes must also be made available under GPL v3.
