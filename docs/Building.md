# Building Rapfi

Use a C++17 compiler and CMake. The [project](../Rapfi/CMakeLists.txt) requires CMake 3.18.2 or newer. Use **CMake 3.23+** for the supplied [presets](../Rapfi/CMakePresets.json). The Clang examples use Ninja.

## Pick a target

| Goal | Example preset |
| --- | --- |
| Run on this computer | `x64-clang-Native` or `arm64-clang-Native` |
| Distribute one binary to several CPUs of the same architecture | `x64-clang-Universal` or `arm64-clang-Universal` |
| Target a known CPU feature set | `x64-clang-AVX2` or `arm64-clang-NEON` |
| Build a single-threaded protocol engine without command modules | `x64-clang-AVX2-ST` |

From the repository root, fetch the matching weights and enter the engine directory. Run the remaining build commands from `Rapfi/`.

```sh
git submodule update --init Networks
cd Rapfi
cmake --list-presets
cmake --preset x64-clang-Native
cmake --build --preset x64-clang-Native
```

For another preset, replace the name in both commands. Native builds detect features on the build computer and can fail on older machines. Fixed and Native builds need no separate LLVM development package. For ONNX Runtime choose an ONNX preset such as `x64-clang-onnx-Native` and pass `-DORT_ROOTDIR=/path/to/onnxruntime` at configure time.

## Run the engine

The output is `pbrain-rapfi` (`pbrain-rapfi.exe` on Windows) in the preset's build directory. Copy these files into that directory for the sample setup.

| Source relative to `Rapfi/` | Files to copy |
| --- | --- |
| `../Networks/config-example/` | `config.toml` |
| `../Networks/classical/` | `model210901.bin` |
| `../Networks/mix9svq/` | All four `.bin.lz4` files |

Run the engine from that directory. In a full build, `./pbrain-rapfi bench` runs the alpha-beta benchmark. In any desktop protocol build, start without arguments and follow the [first exchange](Protocol.md#first-exchange). The configuration and weights stay external in Universal builds too.

## Build a Universal executable

Use upstream Clang with the GNU-style driver, matching LLVM development files and a single-configuration generator. On Windows use MinGW Clang. On macOS put Homebrew LLVM ahead of Apple Clang on `PATH`. Use a clean build directory without fixed ISA options, global architecture flags, LTO, AddressSanitizer or ONNX Runtime.

```sh
cmake --preset x64-clang-Universal
cmake --build --preset x64-clang-Universal
build/x64-clang-Universal/pbrain-rapfi --cpu-info
```

Rapfi selects a complete engine once at startup. In `--cpu-info`, `Built` lists the compiled variants, `Available` lists those supported by the CPU and OS, and `Selected` shows the one in use. By default the last available tier wins.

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

The two VNNI extensions are independent. A CPU can run `avx512vnni` without 256-bit AVX-VNNI. To diagnose a problem, set `RAPFI_MAX_ISA` to a tier name. For example, `avx2` allows `avx2`, `sse` or `base`. The engine falls back when the cap is unavailable and rejects unknown names. Unset the variable to restore automatic selection.

### Cross-compiling

The build runs a tool on the host to isolate each engine's LLVM code. Keep host tools separate from the target sysroot. Set `HOST_CLANGXX` and `LLVM_CONFIG` explicitly if discovery fails. Match the target Clang major version. See [Universal.cmake](../Rapfi/cmake/Universal.cmake).

- **macOS** builds each architecture in a separate directory. Configure with `CMAKE_OSX_ARCHITECTURES=arm64` and `x86_64` in turn, then combine the two executables with `lipo -create`. Each slice selects its own CPU tier.
- **Android ARM64** uses the NDK. The [Android workflow](../.github/workflows/universal.yml) pairs NDK r27d with host LLVM 18. The following example uses those tools on Linux.

```sh
cmake -G Ninja -S . -B build/android -DCMAKE_BUILD_TYPE=Release -DUSE_UNIVERSAL=ON \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_static \
  -DHOST_CLANGXX=/usr/bin/clang++-18 -DLLVM_CONFIG=/usr/bin/llvm-config-18
cmake --build build/android
```

## WebAssembly

Activate a recent [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html) and initialize `Networks` as above. WebAssembly uses separate modules selected by the host. The build preloads files listed in `../Networks/wasm_preloads.txt`.

```sh
emcmake cmake -S . -B build/wasm -DCMAKE_BUILD_TYPE=Release \
  -DNO_COMMAND_MODULES=ON -DUSE_WASM_SIMD=ON -DUSE_WASM_SIMD_RELAXED=OFF \
  -DUSE_SSE=OFF -DUSE_AVX2=OFF -DUSE_AVX512=OFF -DUSE_BMI2=OFF -DUSE_VNNI=OFF
emmake cmake --build build/wasm
```

Set `NO_MULTI_THREADING=ON` for a host without WebAssembly threads. Choose `USE_WASM_SIMD_RELAXED=ON` only for hosts with Relaxed SIMD. Turn both SIMD options off for a scalar build.
