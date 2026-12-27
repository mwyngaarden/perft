// Runtime x86-64 CPU feature detection and ISA dispatch.
// Selects the fastest supported kernel at startup:
//   - AVX-512F+VL+BW + fast BMI2 PEXT (Intel Ice Lake+, AMD Zen 4+)
//   - AVX2 + fast BMI2 PEXT (Intel Haswell+, AMD Zen 3+)
//   - AVX2 + BMI1 + Magic (AMD Zen 1/2 / Excavator with slow microcoded PEXT)
//   - Generic x86-64 fallback
//
// Optional environment override for testing/benchmarking:
//   PERFT_ISA=generic | avx2 | pext | avx512

#include "perft.h"

#if defined(RUNTIME_DISPATCH)

#include <cstdlib>
#include <cstring>
#include <string_view>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

namespace perft {

#define DECLARE_ISA_NS(ns)                  \
    namespace ns {                          \
    int gen_legal(Pos& p, Move* out);       \
    int count_legal(const Pos& p);          \
    u64 perft(Pos& p, int depth);           \
    u64 perft_root(Pos& root, int depth);   \
    u64 divide(Pos& p, int depth);          \
    }

DECLARE_ISA_NS(isa_generic)
DECLARE_ISA_NS(isa_avx2)
DECLARE_ISA_NS(isa_avx2_pext)
DECLARE_ISA_NS(isa_avx512_pext)
#undef DECLARE_ISA_NS

namespace {

#if defined(__x86_64__) || defined(_M_X64)
u64 read_xcr0() {
    unsigned int eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<u64>(edx) << 32) | eax;
}

Isa detect_cpu_isa() {
    unsigned int max_leaf = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &max_leaf, &ebx, &ecx, &edx)) return Isa::Generic;

    char vendor[13]{};
    std::memcpy(vendor + 0, &ebx, 4);
    std::memcpy(vendor + 4, &edx, 4);
    std::memcpy(vendor + 8, &ecx, 4);
    const bool is_amd = (std::string_view(vendor, 12) == "AuthenticAMD");
    const bool is_hygon = (std::string_view(vendor, 12) == "HygonGenuine");

    unsigned int eax1 = 0, ebx1 = 0, ecx1 = 0, edx1 = 0;
    if (!__get_cpuid(1, &eax1, &ebx1, &ecx1, &edx1)) return Isa::Generic;

    const unsigned int base_fam = (eax1 >> 8) & 0xFu;
    const unsigned int ext_fam = (eax1 >> 20) & 0xFFu;
    const unsigned int family = (base_fam == 0xFu) ? (base_fam + ext_fam) : base_fam;

    const bool has_popcnt = (ecx1 & (1u << 23)) != 0;
    const bool has_osxsave = (ecx1 & (1u << 27)) != 0;
    const bool has_avx = (ecx1 & (1u << 28)) != 0;
    if (!has_popcnt || !has_osxsave || !has_avx || max_leaf < 7) return Isa::Generic;

    const u64 xcr0 = read_xcr0();
    const bool os_avx = (xcr0 & 0x6ULL) == 0x6ULL;
    const bool os_avx512 = (xcr0 & 0xE6ULL) == 0xE6ULL;
    if (!os_avx) return Isa::Generic;

    unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
    __get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7);

    const bool has_bmi1 = (ebx7 & (1u << 3)) != 0;
    const bool has_avx2 = (ebx7 & (1u << 5)) != 0;
    const bool has_bmi2 = (ebx7 & (1u << 8)) != 0;
    const bool has_avx512f = (ebx7 & (1u << 16)) != 0;
    const bool has_avx512bw = (ebx7 & (1u << 30)) != 0;
    const bool has_avx512vl = (ebx7 & (1u << 31)) != 0;

    unsigned int eax_ext = 0, ebx_ext = 0, ecx_ext = 0, edx_ext = 0;
    const bool has_lzcnt = __get_cpuid(0x80000001u, &eax_ext, &ebx_ext, &ecx_ext, &edx_ext) &&
                           ((ecx_ext & (1u << 5)) != 0);

    if (!has_avx2 || !has_bmi1 || !has_lzcnt) return Isa::Generic;

    // AMD pre-Zen 3 (Family 0x15 Excavator, 0x17 Zen 1/2) and Hygon (0x18)
    // implement PEXT in slow microcode; magic multiplication is faster there.
    const bool slow_pext = (is_amd && family < 0x19u) || is_hygon;
    const bool fast_pext = has_bmi2 && !slow_pext;

    if (fast_pext && os_avx512 && has_avx512f && has_avx512vl && has_avx512bw)
        return Isa::Avx512Pext;
    if (fast_pext)
        return Isa::Avx2Pext;
    return Isa::Avx2Magic;
}
#else
Isa detect_cpu_isa() { return Isa::Generic; }
#endif

Isa resolve_isa() {
    const Isa hw = detect_cpu_isa();
    if (const char* env = std::getenv("PERFT_ISA")) {
        const std::string_view s(env);
        if (s == "generic") return Isa::Generic;
        if (s == "avx2" && hw >= Isa::Avx2Magic) return Isa::Avx2Magic;
        if (s == "pext" && hw >= Isa::Avx2Pext) return Isa::Avx2Pext;
        if (s == "avx512" && hw >= Isa::Avx512Pext) return Isa::Avx512Pext;
    }
    return hw;
}

struct DispatchTable {
    int (*gen_legal)(Pos&, Move*);
    int (*count_legal)(const Pos&);
    u64 (*perft)(Pos&, int);
    u64 (*perft_root)(Pos&, int);
    u64 (*divide)(Pos&, int);
};

DispatchTable make_dispatch(Isa isa) {
    switch (isa) {
    case Isa::Avx512Pext:
        return {&isa_avx512_pext::gen_legal, &isa_avx512_pext::count_legal,
                &isa_avx512_pext::perft, &isa_avx512_pext::perft_root,
                &isa_avx512_pext::divide};
    case Isa::Avx2Pext:
        return {&isa_avx2_pext::gen_legal, &isa_avx2_pext::count_legal,
                &isa_avx2_pext::perft, &isa_avx2_pext::perft_root,
                &isa_avx2_pext::divide};
    case Isa::Avx2Magic:
        return {&isa_avx2::gen_legal, &isa_avx2::count_legal,
                &isa_avx2::perft, &isa_avx2::perft_root,
                &isa_avx2::divide};
    case Isa::Generic:
    default:
        return {&isa_generic::gen_legal, &isa_generic::count_legal,
                &isa_generic::perft, &isa_generic::perft_root,
                &isa_generic::divide};
    }
}

const DispatchTable& dispatch() {
    static const DispatchTable dt = make_dispatch(active_isa());
    return dt;
}

}  // namespace

Isa active_isa() {
    static const Isa isa = resolve_isa();
    return isa;
}

bool active_isa_uses_pext() {
    const Isa isa = active_isa();
    return isa == Isa::Avx2Pext || isa == Isa::Avx512Pext;
}

int gen_legal(Pos& p, Move* out) { return dispatch().gen_legal(p, out); }
int count_legal(const Pos& p) { return dispatch().count_legal(p); }
u64 perft(Pos& p, int depth) { return dispatch().perft(p, depth); }
u64 perft_root(Pos& root, int depth) { return dispatch().perft_root(root, depth); }
u64 divide(Pos& p, int depth) { return dispatch().divide(p, depth); }

}  // namespace perft

#endif  // RUNTIME_DISPATCH
