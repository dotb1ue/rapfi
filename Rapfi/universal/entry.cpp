// The selector and all shared dependencies must run on the baseline CPU.
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct Engine
{
    const char *name;
    int (*run)(int, char **);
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

extern "C" int   rapfi_neon(int, char **);
extern "C" int   rapfi_dotprod(int, char **);
constexpr Engine baseline {"neon", rapfi_neon}, accelerated {"dotprod", rapfi_dotprod};

static bool supported()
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
extern "C" int   rapfi_base(int, char **);
extern "C" int   rapfi_avx2(int, char **);
constexpr Engine baseline {"base", rapfi_base}, accelerated {"avx2", rapfi_avx2};

static bool supported()
{
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")
           && __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("popcnt");
}
#endif

int main(int argc, char **argv)
{
    const char *limit  = std::getenv("RAPFI_MAX_ISA");
    const bool  capped = limit && std::strcmp(limit, baseline.name) == 0;
    if (limit && !capped && std::strcmp(limit, accelerated.name) != 0) {
        std::fprintf(stderr,
                     "Unknown RAPFI_MAX_ISA. Expected %s or %s.\n",
                     baseline.name,
                     accelerated.name);
        return 1;
    }

    const Engine &engine = !capped && supported() ? accelerated : baseline;
    if (argc == 2 && std::strcmp(argv[1], "--cpu-info") == 0) {
        std::printf("Built: %s %s\nSelected: %s\n", baseline.name, accelerated.name, engine.name);
        return 0;
    }
    return engine.run(argc, argv);
}
