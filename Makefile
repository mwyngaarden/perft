# Portable build of perft: C++23 with <format> (GCC 13+, or Clang with an equally
# recent standard library), for 64-bit targets (it uses unsigned __int128).
#
#   make                 build ./perft (perft.exe on Windows)
#   make test            run the built-in checks
#   make mingw           cross-compile perft.exe for Windows with MinGW-w64 (from Linux)
#   make pext            BMI2 variant using _pext_u64 (x86-64 CPUs with BMI2 only)
#   make hq              Hyperbola Quintessence sliding attacks (no magic tables)
#   make pgo             profile-guided build (GCC only)
#   make verify          checking build that recounts every depth-2 node by make/unmake
#   make test-pext, test-hq, pgo-pext, pgo-hq    the same for those variants
#   make NATIVE=1        add -march=native: faster, but the binary only runs on this CPU type
#   make clean
#
# Recipes use a POSIX shell with mkdir, rm and uname. Run make from Linux, macOS,
# a BSD, or a Windows shell such as MSYS2 (MinGW64), Cygwin or Git Bash.
# Plain cmd.exe cannot run these recipes; use the MSYS2 shell instead.
#
# Overrides: CXX=clang++, STD=-std=gnu++23, OPT="-O2", MINGW_CXX=x86_64-w64-mingw32-g++-posix

CXX     ?= c++
STD     ?= -std=c++23
WARN    := -Wall -Wextra -pedantic

# Host detection. Windows is recognised through the OS variable, which is set
# in cmd, MSYS2 and Cygwin alike. Win32 threads are used there, so -pthread is
# not needed.
UNAME_S := $(shell uname -s 2>/dev/null)
ifeq ($(OS),Windows_NT)
EXE     ?= .exe
PTHREAD :=
else
EXE     ?=
PTHREAD := -pthread
endif

# -fno-plt is an ELF (Linux) option only.
ifeq ($(UNAME_S),Linux)
NO_PLT  := -fno-plt
else
NO_PLT  :=
endif

# -fipa-pta (GCC only) proves non-aliasing across Pos, NullInfo, Move*, and global
# lookup tables, avoiding redundant reloads in the depth-2 hot loops.
ifeq ($(findstring clang,$(shell $(CXX) --version 2>/dev/null)),)
IPA_PTA := -fipa-pta
else
IPA_PTA :=
endif

# Generic x86-64 / ARM code by default, so the binary runs on any CPU of that
# architecture. NATIVE=1 tunes for the machine doing the build. On x86-64 the
# generic build still enables POPCNT (every x86-64 CPU since 2008 has it):
# without it std::popcount becomes a library call, which makes the program take
# roughly 40-50% longer.
# The target is read from the compiler, so cross builds get it right.
TARGET_ARCH := $(shell $(CXX) -dumpmachine 2>/dev/null)

# MinGW builds link statically, so the .exe runs without the MinGW runtime DLLs.
ifneq ($(findstring mingw,$(TARGET_ARCH)),)
STATIC  := -static
else
STATIC  :=
endif

ifneq ($(filter 1 yes,$(NATIVE)),)
NATIVE_BUILD := 1
ARCH    := -march=native -mtune=native
else ifneq ($(findstring x86_64,$(TARGET_ARCH)),)
ARCH    := -mpopcnt
DISPATCH_BUILD := 1
else
ARCH    :=
endif

OPT     ?= -O3 -flto=auto $(IPA_PTA) $(NO_PLT) -fomit-frame-pointer -DNDEBUG $(ARCH)

CXXFLAGS += $(STD) $(WARN) $(OPT) $(PTHREAD)
LDFLAGS  += $(OPT) $(PTHREAD) $(STATIC)

TARGET      := perft$(EXE)
PEXT_TARGET := perft-pext$(EXE)
HQ_TARGET   := perft-hq$(EXE)

# Sources, one object each. Header dependencies are tracked automatically (-MMD).
SRCS          := main.cpp board.cpp movegen.cpp search.cpp check.cpp
DISPATCH_BASE := main.cpp board.cpp check.cpp dispatch.cpp

OBJDIR      ?= build
PEXT_OBJDIR ?= build/pext
HQ_OBJDIR   ?= build/hq

ifdef DISPATCH_BUILD
DISP_FLAGS     := -DRUNTIME_DISPATCH
K_GEN_FLAGS    := -DRUNTIME_DISPATCH -DPERFT_KERNEL_NS=isa_generic
K_AVX2_FLAGS   := -DRUNTIME_DISPATCH -DPERFT_KERNEL_NS=isa_avx2 -mavx2 -mbmi -mlzcnt -mpopcnt
K_PEXT_FLAGS   := -DRUNTIME_DISPATCH -DPERFT_KERNEL_NS=isa_avx2_pext -DUSE_PEXT -mavx2 -mbmi -mbmi2 -mlzcnt -mpopcnt
K_AVX512_FLAGS := -DRUNTIME_DISPATCH -DPERFT_KERNEL_NS=isa_avx512_pext -DUSE_PEXT -mavx512f -mavx512vl -mavx512bw -mavx2 -mbmi -mbmi2 -mlzcnt -mpopcnt
OBJS := $(addprefix $(OBJDIR)/,$(DISPATCH_BASE:.cpp=.o)) \
        $(OBJDIR)/kernel_generic.o $(OBJDIR)/kernel_avx2.o \
        $(OBJDIR)/kernel_avx2_pext.o $(OBJDIR)/kernel_avx512_pext.o
else
DISP_FLAGS :=
OBJS := $(addprefix $(OBJDIR)/,$(SRCS:.cpp=.o))
endif

PEXT_OBJS   := $(addprefix $(PEXT_OBJDIR)/,$(SRCS:.cpp=.o))
HQ_OBJS     := $(addprefix $(HQ_OBJDIR)/,$(SRCS:.cpp=.o))

# PEXT build: sliding attacks index the tables with BMI2 _pext_u64 instead of
# magic multiplies. Needs a CPU with BMI2 (Intel Haswell+, AMD Excavator+ /
# Zen 3+ for fast PEXT; older AMD implements it in slow microcode). Every BMI2
# CPU is x86-64-v3 (POPCNT, LZCNT, BMI1, AVX2), so the build targets that
# level, or the build machine itself with NATIVE=1.
ifdef NATIVE_BUILD
PEXT_FLAGS := -DUSE_PEXT
else
PEXT_FLAGS := -DUSE_PEXT -march=x86-64-v3
endif

# Hyperbola Quintessence build: rook and bishop attacks are computed with a
# subtraction on each line and its byte-swapped mirror (plus a 512-byte rank
# table), instead of being looked up in the ~840 KiB magic tables. Portable:
# std::byteswap compiles to BSWAP on x86-64 and REV on ARM.
HQ_FLAGS := -DUSE_HQ

# Training workload for profile-guided optimisation. Override with e.g.
# `make pgo PGO_ARGS="--suite 5"`. The build also trains on plain, hashed and
# threaded runs across diverse positions so every hot path is profiled.
PGO_ARGS ?= --bench 5 -H 0

# Cross-compiler for `make mingw`.
MINGW_CXX ?= x86_64-w64-mingw32-g++

.PHONY: all test check pext test-pext hq test-hq verify pgo pgo-pext pgo-hq mingw clean

all: $(TARGET)

# Objects. The PEXT and HQ variants live in their own directories and get the extra flags.
ifdef DISPATCH_BUILD
$(OBJDIR)/%.o: %.cpp perft.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(DISP_FLAGS) -MMD -MP -c $< -o $@

$(OBJDIR)/kernel_generic.o: kernel_unit.cpp movegen.cpp search.cpp perft.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(K_GEN_FLAGS) -MMD -MP -c $< -o $@

$(OBJDIR)/kernel_avx2.o: kernel_unit.cpp movegen.cpp search.cpp perft.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(K_AVX2_FLAGS) -MMD -MP -c $< -o $@

$(OBJDIR)/kernel_avx2_pext.o: kernel_unit.cpp movegen.cpp search.cpp perft.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(K_PEXT_FLAGS) -MMD -MP -c $< -o $@

$(OBJDIR)/kernel_avx512_pext.o: kernel_unit.cpp movegen.cpp search.cpp perft.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(K_AVX512_FLAGS) -MMD -MP -c $< -o $@
else
$(OBJDIR)/%.o: %.cpp perft.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@
endif

$(PEXT_OBJDIR)/%.o: %.cpp perft.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(PEXT_FLAGS) -MMD -MP -c $< -o $@

$(HQ_OBJDIR)/%.o: %.cpp perft.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(HQ_FLAGS) -MMD -MP -c $< -o $@

-include $(OBJS:.o=.d) $(PEXT_OBJS:.o=.d) $(HQ_OBJS:.o=.d)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

# PEXT build of the same program, written to $(PEXT_TARGET).
pext: $(PEXT_TARGET)

$(PEXT_TARGET): $(PEXT_OBJS)
	$(CXX) $(CXXFLAGS) $(PEXT_FLAGS) -o $@ $^ $(LDFLAGS)

# Hyperbola Quintessence build of the same program, written to $(HQ_TARGET).
hq: $(HQ_TARGET)

$(HQ_TARGET): $(HQ_OBJS)
	$(CXX) $(CXXFLAGS) $(HQ_FLAGS) -o $@ $^ $(LDFLAGS)

# Cross-check build: every computed depth-2 count (null-move counting, deltas) is
# recomputed by make/unmake, and a mismatch aborts. Slow; for testing only.
VERIFY_OBJDIR ?= build/verify
VERIFY_OBJS   := $(addprefix $(VERIFY_OBJDIR)/,$(SRCS:.cpp=.o))

$(VERIFY_OBJDIR)/%.o: %.cpp perft.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -DVERIFY -MMD -MP -c $< -o $@

-include $(VERIFY_OBJS:.o=.d)

verify: perft-verify$(EXE)
	./perft-verify$(EXE) --suite 5 -H 0
	./perft-verify$(EXE) --suite 5 -H 64
	./perft-verify$(EXE) -F perft_bug_positions.txt -d 5 -H 0
	./perft-verify$(EXE) -F perft_positions.txt -d 5 -H 0

perft-verify$(EXE): $(VERIFY_OBJS)
	$(CXX) $(CXXFLAGS) -DVERIFY -o $@ $^ $(LDFLAGS)

# Windows cross-build from Linux. It runs a sub-make with its own compiler and
# object directories, so these objects never mix with the native ones. The
# .exe cannot run on Linux unless Wine is installed.
mingw:
	$(MAKE) CXX=$(MINGW_CXX) EXE=.exe PTHREAD= NO_PLT= \
	        OBJDIR=build/mingw PEXT_OBJDIR=build/mingw/pext HQ_OBJDIR=build/mingw/hq all

# Validation against known node counts (depth <= 4), with threads and hash.
define run_tests
./$(1) --suite 4
./$(1) --suite 3 -t 4 -H 16
./$(1) -F perft_positions.txt -d 4 -t 0
endef

test check: $(TARGET)
	$(call run_tests,$(TARGET))

test-pext: $(PEXT_TARGET)
	$(call run_tests,$(PEXT_TARGET))

test-hq: $(HQ_TARGET)
	$(call run_tests,$(HQ_TARGET))

# Profile-guided optimisation (GCC). Arguments to pgo_build:
#   1: final binary   2: extra compile flags   3: work directory
define pgo_build
rm -rf $(3)
mkdir -p $(3)
for s in $(SRCS); do \
  $(CXX) $(CXXFLAGS) $(2) -fprofile-generate -fprofile-update=atomic -c $$s -o $(3)/$${s%.cpp}.o || exit 1; \
done
$(CXX) $(CXXFLAGS) $(2) -fprofile-generate -o $(3)/perft_gen$(EXE) $(addprefix $(3)/,$(SRCS:.cpp=.o)) $(LDFLAGS)
./$(3)/perft_gen$(EXE) $(PGO_ARGS)
./$(3)/perft_gen$(EXE) --bench 5 -H 64
./$(3)/perft_gen$(EXE) --bench 5 -t 4 -H 64
./$(3)/perft_gen$(EXE) -d 6 -H 256
./$(3)/perft_gen$(EXE) -d 6 -t 4 -H 256
for s in $(SRCS); do \
  $(CXX) $(CXXFLAGS) $(2) -fprofile-use -fprofile-partial-training -Wno-missing-profile -c $$s -o $(3)/$${s%.cpp}.o || exit 1; \
done
$(CXX) $(CXXFLAGS) $(2) -fprofile-use -o $(1) $(addprefix $(3)/,$(SRCS:.cpp=.o)) $(LDFLAGS)
@echo "PGO build complete: ./$(1)"
endef

define pgo_build_dispatch
rm -rf $(2)
mkdir -p $(2)
for s in $(DISPATCH_BASE); do \
  $(CXX) $(CXXFLAGS) $(DISP_FLAGS) -fprofile-generate -fprofile-update=atomic -c $$s -o $(2)/$${s%.cpp}.o || exit 1; \
done
$(CXX) $(CXXFLAGS) $(K_GEN_FLAGS) -fprofile-generate -fprofile-update=atomic -c kernel_unit.cpp -o $(2)/kernel_generic.o
$(CXX) $(CXXFLAGS) $(K_AVX2_FLAGS) -fprofile-generate -fprofile-update=atomic -c kernel_unit.cpp -o $(2)/kernel_avx2.o
$(CXX) $(CXXFLAGS) $(K_PEXT_FLAGS) -fprofile-generate -fprofile-update=atomic -c kernel_unit.cpp -o $(2)/kernel_avx2_pext.o
$(CXX) $(CXXFLAGS) $(K_AVX512_FLAGS) -fprofile-generate -fprofile-update=atomic -c kernel_unit.cpp -o $(2)/kernel_avx512_pext.o
$(CXX) $(CXXFLAGS) -fprofile-generate -o $(2)/perft_gen$(EXE) $(addprefix $(2)/,$(DISPATCH_BASE:.cpp=.o) kernel_generic.o kernel_avx2.o kernel_avx2_pext.o kernel_avx512_pext.o) $(LDFLAGS)
./$(2)/perft_gen$(EXE) $(PGO_ARGS)
./$(2)/perft_gen$(EXE) --bench 5 -H 64
./$(2)/perft_gen$(EXE) --bench 5 -t 4 -H 64
./$(2)/perft_gen$(EXE) -d 6 -H 256
./$(2)/perft_gen$(EXE) -d 6 -t 4 -H 256
PERFT_ISA=generic ./$(2)/perft_gen$(EXE) --bench 5 -H 0
PERFT_ISA=generic ./$(2)/perft_gen$(EXE) --bench 5 -H 64
PERFT_ISA=avx2 ./$(2)/perft_gen$(EXE) --bench 5 -H 0
PERFT_ISA=avx2 ./$(2)/perft_gen$(EXE) --bench 5 -H 64
for s in $(DISPATCH_BASE); do \
  $(CXX) $(CXXFLAGS) $(DISP_FLAGS) -fprofile-use -fprofile-partial-training -Wno-missing-profile -c $$s -o $(2)/$${s%.cpp}.o || exit 1; \
done
$(CXX) $(CXXFLAGS) $(K_GEN_FLAGS) -fprofile-use -fprofile-partial-training -Wno-missing-profile -c kernel_unit.cpp -o $(2)/kernel_generic.o
$(CXX) $(CXXFLAGS) $(K_AVX2_FLAGS) -fprofile-use -fprofile-partial-training -Wno-missing-profile -c kernel_unit.cpp -o $(2)/kernel_avx2.o
$(CXX) $(CXXFLAGS) $(K_PEXT_FLAGS) -fprofile-use -fprofile-partial-training -Wno-missing-profile -c kernel_unit.cpp -o $(2)/kernel_avx2_pext.o
$(CXX) $(CXXFLAGS) $(K_AVX512_FLAGS) -fprofile-use -fprofile-partial-training -Wno-missing-profile -c kernel_unit.cpp -o $(2)/kernel_avx512_pext.o
$(CXX) $(CXXFLAGS) -fprofile-use -o $(1) $(addprefix $(2)/,$(DISPATCH_BASE:.cpp=.o) kernel_generic.o kernel_avx2.o kernel_avx2_pext.o kernel_avx512_pext.o) $(LDFLAGS)
@echo "PGO build complete: ./$(1)"
endef

# Each PGO build has its own work directory, so the variants never share profiles.
ifdef DISPATCH_BUILD
pgo:
	$(call pgo_build_dispatch,$(TARGET),$(OBJDIR)/pgo)
else
pgo:
	$(call pgo_build,$(TARGET),,$(OBJDIR)/pgo)
endif

# PGO-optimised PEXT build (needs a BMI2 CPU to run the training workload).
pgo-pext:
	$(call pgo_build,$(PEXT_TARGET),$(PEXT_FLAGS),$(PEXT_OBJDIR)/pgo)

# PGO-optimised Hyperbola Quintessence build.
pgo-hq:
	$(call pgo_build,$(HQ_TARGET),$(HQ_FLAGS),$(HQ_OBJDIR)/pgo)

clean:
	rm -rf build perft perft.exe perft-pext perft-pext.exe perft-hq perft-hq.exe perft-verify perft-verify.exe *.gcda
