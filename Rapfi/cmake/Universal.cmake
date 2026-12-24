# Build a host tool, even when the engines are cross-compiled. The tool works on
# bitcode before native code generation, independent of the target object format.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR MSVC OR EMSCRIPTEN OR CMAKE_CONFIGURATION_TYPES)
    message(FATAL_ERROR "Universal requires a single-config Clang build with the GNU driver")
endif()
if(rapfi_isa OR ENABLE_LTO OR CMAKE_INTERPROCEDURAL_OPTIMIZATION OR USE_ASAN OR USE_ORT_EVALUATOR)
    message(FATAL_ERROR "Universal requires a clean build without fixed ISA, LTO, ASan or ONNX options")
endif()

# A global ISA flag can make the dispatcher itself require an optional instruction.
string(TOUPPER "${CMAKE_BUILD_TYPE}" config)
foreach(lang C CXX)
    set(flags "${CMAKE_${lang}_FLAGS} ${CMAKE_${lang}_FLAGS_${config}}")
    if(flags MATCHES "(^| )-m(arch|cpu|avx|fma|sse|ssse|popcnt|bmi|aes|pclmul|lzcnt)")
        message(FATAL_ERROR "Remove global ISA flags from the Universal build: ${flags}")
    endif()
endforeach()

string(REGEX MATCH "^[0-9]+" llvm_major "${CMAKE_CXX_COMPILER_VERSION}")
# Cross toolchains can put an incomplete target llvm-config ahead of the host tools.
find_program(LLVM_CONFIG NAMES llvm-config-${llvm_major} llvm-config
             PATHS ENV PATH NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
execute_process(COMMAND "${LLVM_CONFIG}" --version OUTPUT_VARIABLE llvm_version)
if(NOT llvm_version MATCHES "^${llvm_major}[.]")
    message(FATAL_ERROR "Set LLVM_CONFIG to llvm-config for LLVM ${llvm_major}")
endif()
execute_process(COMMAND "${LLVM_CONFIG}" --cxxflags --ldflags --libs core linker ipo bitreader bitwriter
                        --system-libs OUTPUT_VARIABLE llvm_flags RESULT_VARIABLE result)
if(result)
    message(FATAL_ERROR "Could not query host LLVM build flags")
endif()
string(REPLACE "\n" " " llvm_flags "${llvm_flags}")
separate_arguments(llvm_flags NATIVE_COMMAND "${llvm_flags}")
find_program(HOST_CLANGXX NAMES clang++-${llvm_major} clang++
             PATHS ENV PATH NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
set(isolate "${CMAKE_CURRENT_BINARY_DIR}/rapfi-isolate")
if(CMAKE_HOST_WIN32)
    string(APPEND isolate ".exe")
endif()
add_custom_command(OUTPUT "${isolate}"
    COMMAND "${HOST_CLANGXX}" "${CMAKE_CURRENT_SOURCE_DIR}/universal/isolate.cpp"
            ${llvm_flags} -o "${isolate}"
    DEPENDS universal/isolate.cpp VERBATIM)
add_custom_target(rapfi_isolator DEPENDS "${isolate}")

function(rapfi_engine name)
    set(engine rapfi_${name})
    set(path "${CMAKE_CURRENT_BINARY_DIR}/${engine}")
    add_library(${engine}_ir OBJECT ${engine_sources})
    target_link_libraries(${engine}_ir PRIVATE rapfi_options)
    target_compile_options(${engine}_ir PRIVATE -emit-llvm)
    if(ANDROID)
        # The NDK enables debug info in Release. Its debug records can differ from host LLVM.
        target_compile_options(${engine}_ir PRIVATE $<$<CONFIG:Release>:-g0>)
    endif()
    rapfi_target_isa(${engine}_ir ${ARGN})

    file(GENERATE OUTPUT "${path}.list" CONTENT "$<JOIN:$<TARGET_OBJECTS:${engine}_ir>,\n>\n")
    add_custom_command(OUTPUT "${path}.bc"
        COMMAND "${isolate}" ${engine} "${path}.list" "${path}.bc"
        DEPENDS rapfi_isolator "${isolate}" "${path}.list" ${engine}_ir $<TARGET_OBJECTS:${engine}_ir>
        VERBATIM)

    # Use the target toolchain again so code generation inherits the ABI and sysroot.
    set_source_files_properties("${path}.bc" PROPERTIES LANGUAGE CXX
                                COMPILE_OPTIONS "-x;ir;-Wno-unused-command-line-argument")
    add_library(${engine} OBJECT "${path}.bc")
    rapfi_target_isa(${engine} ${ARGN})
    target_link_libraries(rapfi PRIVATE ${engine})
endfunction()

target_sources(rapfi PRIVATE universal/entry.cpp)
set(arch "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(arch "${CMAKE_OSX_ARCHITECTURES}")
endif()
string(TOLOWER "${arch}" arch)
if(arch MATCHES "^(aarch64|arm64)$" AND (APPLE OR WIN32 OR ANDROID OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
    rapfi_engine(neon NEON)
    rapfi_engine(dotprod NEON_DOTPROD)
elseif(arch MATCHES "^(x86_64|amd64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    rapfi_engine(base)
    rapfi_engine(sse SSE)
    rapfi_engine(avx2 SSE AVX2)
    rapfi_engine(avxvnni SSE AVX2 VNNI)
    rapfi_engine(avx512 SSE AVX2 AVX512)
    rapfi_engine(avx512vnni SSE AVX2 AVX512 VNNI)
else()
    message(FATAL_ERROR "Unsupported Universal target: ${CMAKE_SYSTEM_NAME} ${arch}")
endif()
if(WIN32)
    target_link_options(rapfi PRIVATE -static)
endif()
