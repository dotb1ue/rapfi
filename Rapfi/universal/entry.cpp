// The selector and all shared dependencies must run on the baseline CPU.
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct Engine
{
    const char *name;
    int (*run)(int, char **);
    bool available;
};

#if defined(__aarch64__)
    #if defined(__APPLE__)
        #include <sys/sysctl.h>
    #elif defined(_WIN32)
        #include <windows.h>
    #else
        #include <asm/hwcap.h>
        #include <sys/auxv.h>
    #endif

extern "C" int rapfi_neon(int, char **);
extern "C" int rapfi_dotprod(int, char **);

static bool hasDotProd()
{
    #if defined(__APPLE__)
    int    available = 0;
    size_t size      = sizeof(available);
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &available, &size, nullptr, 0) == 0
           && available;
    #elif defined(_WIN32)
    return IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE);
    #else
    return getauxval(AT_HWCAP) & HWCAP_ASIMDDP;
    #endif
}
#else
    #include <cpuid.h>

extern "C" int rapfi_base(int, char **);
extern "C" int rapfi_sse(int, char **);
extern "C" int rapfi_avx2(int, char **);
extern "C" int rapfi_avxvnni(int, char **);
extern "C" int rapfi_avx512(int, char **);
extern "C" int rapfi_avx512vnni(int, char **);

struct X86
{
    bool sse, avx2, avxvnni, avx512, avx512vnni;
};

static X86 detectX86()
{
    // The AVX builtins also check OS vector state. Older Clang lacks feature
    // strings for F16C and AVX-VNNI, so read the extension bits directly.
    unsigned a, b, c, d;
    X86      cpu {};
    if (!__get_cpuid(1, &a, &b, &c, &d))
        return cpu;

    constexpr unsigned sse = bit_SSE3 | bit_SSSE3 | bit_SSE41 | bit_SSE42 | bit_POPCNT;
    cpu.sse                = (c & sse) == sse;
    cpu.avx2               = cpu.sse && (c & bit_FMA) && __builtin_cpu_supports("avx2");
    const bool f16c        = c & bit_F16C;
    if (!cpu.avx2 || !__get_cpuid_count(7, 0, &a, &b, &c, &d))
        return cpu;

    constexpr unsigned wide = bit_AVX512DQ | bit_AVX512BW | bit_BMI2;
    cpu.avx512              = f16c && (b & wide) == wide && __builtin_cpu_supports("avx512f");
    cpu.avx512vnni          = cpu.avx512 && (b & bit_AVX512VL) && (c & bit_AVX512VNNI);
    if (a >= 1) {
        __cpuid_count(7, 1, a, b, c, d);
        cpu.avxvnni = a & bit_AVXVNNI;
    }
    return cpu;
}
#endif

int main(int argc, char **argv)
{
#if defined(__aarch64__)
    const Engine engines[] = {{"neon", rapfi_neon, true}, {"dotprod", rapfi_dotprod, hasDotProd()}};
#else
    const X86    cpu       = detectX86();
    const Engine engines[] = {{"base", rapfi_base, true},
                              {"sse", rapfi_sse, cpu.sse},
                              {"avx2", rapfi_avx2, cpu.avx2},
                              {"avxvnni", rapfi_avxvnni, cpu.avxvnni},
                              {"avx512", rapfi_avx512, cpu.avx512},
                              {"avx512vnni", rapfi_avx512vnni, cpu.avx512vnni}};
#endif

    // A cap limits the preference order. It never grants missing features.
    const char   *limit    = std::getenv("RAPFI_MAX_ISA");
    const Engine *selected = engines;
    bool          matched  = !limit;
    for (const Engine &engine : engines) {
        if (engine.available)
            selected = &engine;
        if (limit && !std::strcmp(limit, engine.name)) {
            matched = true;
            break;
        }
    }
    if (!matched) {
        std::fprintf(stderr, "Unknown RAPFI_MAX_ISA: %s\n", limit);
        return 1;
    }

    if (argc == 2 && !std::strcmp(argv[1], "--cpu-info")) {
        std::printf("Built:");
        for (const Engine &engine : engines)
            std::printf(" %s", engine.name);
        std::printf("\nAvailable:");
        for (const Engine &engine : engines)
            if (engine.available)
                std::printf(" %s", engine.name);
        std::printf("\nSelected: %s\nReason: %s\n",
                    selected->name,
                    limit ? "RAPFI_MAX_ISA" : "automatic");
        return 0;
    }
    return selected->run(argc, argv);
}
