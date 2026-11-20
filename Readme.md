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

`compression_level` accepts integers from 0 to 12. Levels 0-2 use fast LZ4;
levels 3-12 use LZ4HC, spending more CPU time to reduce file size. The default
is 3, preserving the original Rapfi compression choice. Level 0 is still
compressed; use `compressed_save = false` for uncompressed output. The level
does not affect reading existing files or model weights. Each opened storage
keeps its selected level until it is reopened.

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
database.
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

### Build for WebAssembly

To build Rapfi for WebAssembly, you need to have the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html) installed. After that, activate the Emscripten environment, and use the following commands to build Rapfi:

```bash
# Make sure you have activated the Emscripten environment
mkdir -p Rapfi/build/wasm-multi-simd128 && cd Rapfi/build/wasm-multi-simd128
emcmake cmake ../.. -DCMAKE_BUILD_TYPE=Release -DNO_COMMAND_MODULES=ON -DUSE_WASM_SIMD=ON -DUSE_WASM_SIMD_RELAXED=OFF
emmake cmake --build .
```

To target browsers with different WebAssembly SIMD support, you can turn on or turn off the `USE_WASM_SIMD` and `USE_WASM_SIMD_RELAXED` options. Additionally, you can turn on or turn off the `NO_MULTI_THREADING` option to disable multi-threading support in the WebAssembly build, which is required for browsers that do not support WebAssembly threads.

## Terms of use

### GNU General Public License version 3

Rapfi is free and distributed under the [**GNU General Public License version 3**](https://github.com/dhbloo/rapfi/blob/master/Copying.txt) (GPL v3). Essentially, this means you are free to do almost exactly what you want with the program, including distributing it among your friends, making it available for download from your website, selling it (either by itself or as part of some bigger software package), or using it as the starting point for a software project of your own.

The only real limitation is that whenever you distribute Rapfi in some way, you MUST always include the license and the full source code (or a pointer to where the source code can be found) to generate the exact binary you are distributing. If you make any changes to the source code, these changes must also be made available under GPL v3.
