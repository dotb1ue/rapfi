// The selector and all shared dependencies must run on the baseline CPU.
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" int rapfi_base(int, char **);
extern "C" int rapfi_avx2(int, char **);

int main(int argc, char **argv)
{
    const char *limit = std::getenv("RAPFI_MAX_ISA");
    if (limit && std::strcmp(limit, "base") != 0 && std::strcmp(limit, "avx2") != 0) {
        std::fprintf(stderr, "Unknown RAPFI_MAX_ISA. Expected base or avx2.\n");
        return 1;
    }

    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")
                      && __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("popcnt")
                      && (!limit || std::strcmp(limit, "base") != 0);
    if (argc == 2 && std::strcmp(argv[1], "--cpu-info") == 0) {
        std::printf("Built: base avx2\nSelected: %s\n", avx2 ? "avx2" : "base");
        return 0;
    }

    return avx2 ? rapfi_avx2(argc, argv) : rapfi_base(argc, argv);
}
