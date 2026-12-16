# perft

A fast legal-move counter for checking chess move generators. It counts the leaf nodes of the move tree from a position to a given depth, which you can compare against published reference counts.

## Build

Requires a 64-bit target and a C++23 compiler whose standard library has `<format>`: GCC 13 or later, or Clang with an equally recent library.

```sh
make            # builds ./perft
make test       # runs the built-in checks
```

Other targets: `make pext` (BMI2 variant), `make hq` (Hyperbola Quintessence sliding attacks, no magic tables), `make pgo` (profile-guided, GCC), `make verify` (slow self-check of the counting shortcuts), `make mingw` (Windows cross-build, needs MinGW-w64 GCC 13 or later), `make NATIVE=1` (tune for this CPU).

For a faster binary on a CPU with fast BMI2 (Intel Haswell or later, AMD Zen 3 or later), build `make pext NATIVE=1`, or `make pgo-pext NATIVE=1` with GCC to add profile-guided optimisation.

## Usage

```sh
./perft                            # start position, depth 5
./perft -d 6 -f "FEN"              # any position, depth 6
./perft -t 8 -H 1024 -d 6          # 8 threads, 1 GiB transposition table
./perft -F perft_positions.txt -d 4  # check every FEN in a file against its counts
./perft -s -d 3                    # divide: node count per root move
./perft --suite 4                  # built-in known-good positions
./perft --bench 5 -H 0             # time the built-in positions
```

Run `./perft --help` for the full option list.

## Files

- `main.cpp`, `board.cpp`, `movegen.cpp`, `search.cpp`, `check.cpp` — the program
- `perft.h` — shared declarations and design notes
- `perft_positions.txt` — standard validation positions with reference counts
- `perft_bug_positions.txt` — positions that target easy-to-miss move rules

## License

MIT (see `LICENSE`).
