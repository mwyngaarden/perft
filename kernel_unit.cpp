// Single-ISA compilation unit for RUNTIME_DISPATCH builds.
// Compiled once per target ISA (generic, avx2, avx2_pext, avx512_pext) with
// PERFT_KERNEL_NS set to that ISA's namespace and appropriate -m* flags.

#ifndef PERFT_KERNEL_NS
#error "kernel_unit.cpp must be compiled with -DPERFT_KERNEL_NS=<namespace>"
#endif

#include "perft.h"
#include "movegen.cpp"
#include "search.cpp"
