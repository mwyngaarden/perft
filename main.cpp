// perft - fast legal-move counter for validating chess move generators.
//
// Module map (shared declarations live in perft.h):
//   board.cpp    tables, Zobrist keys, magic/PEXT/HQ sliding attacks, FEN, unmake
//   movegen.cpp  legal move generation with pins and check masks
//   search.cpp   transposition table, perft (single and split across threads), divide
//   check.cpp    built-in suite, benchmark and position-file checks
//   main.cpp     command line and run-time settings
//
// Board:    bitboards. One u64 per (side, piece type), per-side and total occupancy.
//           A 64-entry mailbox mirrors the piece codes so the type on a square is a
//           single load.
// Attacks:  knight, king and pawn attacks from tables. Sliding attacks use magic
//           bitboards; the magics are fixed constants. Build with -DUSE_PEXT
//           (see `make pext`) to index the same tables with the BMI2 PEXT
//           instruction instead of multiply-and-shift magics, or with
//           -DUSE_HQ (`make hq`) to compute them by Hyperbola Quintessence,
//           which needs only a 512-byte rank table.
// Legality: checkers, pinned pieces and the check-evasion mask are computed once
//           per node. King moves are tested against attacks with the king lifted
//           off the board. En-passant captures are checked by make/unmake, or
//           in the count-only generator by testing the king's lines.
// Leaves:   depth-1 nodes are counted, not visited (bulk counting), by a
//           count-only generator that handles unpinned pawns set-wise. Enemy
//           attacks are only computed from pieces that can reach the king zone.
//           At depth 2, the opponent's replies are counted once with a null
//           move; our quiet moves that cannot change them reuse that count.
//           Moves away from the enemy king that only change the mobility of
//           its pawns and sliders, captures included, adjust it exactly. So do
//           some slider moves that only change where the enemy king can step.
//           The arrival halves of these adjustments are summed as sets.
//           These moves are filtered set-wise inside the generator, which
//           is instantiated per side to move.
// Hash:     Zobrist key maintained incrementally; lockless transposition
//           tables (size chosen with -H, backed by huge pages on Linux) cache
//           node counts: 4-way buckets for depth >= 3, and packed 8-byte
//           entries, eight per cache line, for depth 2. Children are probed
//           by their computed key before they are made.
// Threads:  work is split into three-ply tasks shared by N threads (-t).
//
// Usage:
//   perft                          startpos, depth 5
//   perft -d 6 -f "FEN"            any position, depth 6
//   perft -t 8 -H 1024 -d 6        8 threads, 1 GiB transposition table
//   perft -F positions.txt -d 6    check every FEN in a file against its counts
//   perft -s -d 3                  divide: per-root-move counts (for debugging)
//   perft --suite [DEPTH]          run built-in known-good positions (default 4)
//   perft --bench [DEPTH] -H 0     time built-in positions without the hash (default 5)

#include "perft.h"

#include <algorithm>
#include <charconv>
#include <new>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace perft {

namespace {

// Parses a leading integer, with an optional sign; 0 when there is no number.
long parse_long(std::string_view s) {
    if (!s.empty() && s.front() == '+') s.remove_prefix(1);
    long value = 0;
    std::from_chars(s.data(), s.data() + s.size(), value);
    return value;
}

bool starts_with_digit(std::string_view s) {
    return !s.empty() && s.front() >= '0' && s.front() <= '9';
}

void usage(std::string_view prog) {
    err("usage: {} [-f FEN] [-F FILE] [-d DEPTH] [-t THREADS] [-H MB] [-s]\n"
        "       [--suite [N]] [--bench [N]] [-h | --help]\n"
        "  -f FEN          position (default: start position)\n"
        "  -F FILE         check every position in FILE (lines: [name |] FEN [| d:count ...])\n"
        "  -d DEPTH        search depth; with -F, the maximum depth (default: 5)\n"
        "  -t THREADS      worker threads, 0 = all cores (default: 1)\n"
        "  -H MB           transposition table size in MiB, 0 = off (default: 64)\n"
        "  -s              divide: print node count per root move\n"
        "  --suite [N]     check built-in positions up to depth N (default: 4)\n"
        "  --bench [N]     time all built-in positions at depth N (default: 5)\n"
        "  -h, --help      show this help\n",
        prog);
}

int run(std::string_view prog, const std::vector<std::string_view>& args) {
    init_tables();

    std::string_view fen = STARTPOS;
    std::string_view file_path;
    int depth = 5, suite_depth = -1, bench_depth = -1;
    bool divide_mode = false;
    long threads = 1;
    long hash_mb = 64;

    for (std::size_t i = 0; i < args.size(); i++) {
        const std::string_view a = args[i];
        const bool has_next = i + 1 < args.size();
        if (a == "-f" && has_next) {
            fen = args[++i];
        } else if (a == "-F" && has_next) {
            file_path = args[++i];
        } else if (a == "-d" && has_next) {
            depth = static_cast<int>(parse_long(args[++i]));
        } else if (a == "-t" && has_next) {
            threads = parse_long(args[++i]);
        } else if (a == "-H" && has_next) {
            hash_mb = parse_long(args[++i]);
        } else if (a == "-s") {
            divide_mode = true;
        } else if (a == "--bench") {
            bench_depth = 5;
            if (has_next && starts_with_digit(args[i + 1]))
                bench_depth = static_cast<int>(parse_long(args[++i]));
        } else if (a == "--suite") {
            suite_depth = 4;
            if (has_next && starts_with_digit(args[i + 1]))
                suite_depth = static_cast<int>(parse_long(args[++i]));
        } else if (a == "-h" || a == "--help") {
            usage(prog);
            return 0;
        } else {
            usage(prog);
            return 2;
        }
    }

    if (threads < 0 || threads > MAX_THREADS) {
        errln("threads must be 0..{}", MAX_THREADS);
        return 2;
    }
    if (threads == 0) {
        threads = static_cast<long>(std::max(1u, std::thread::hardware_concurrency()));
        threads = std::min<long>(threads, MAX_THREADS);
    }
    if (hash_mb < 0 || hash_mb > 65536) {
        errln("hash size must be 0..65536 MiB");
        return 2;
    }
    g_threads = static_cast<int>(threads);
    g_hash_mb = static_cast<std::size_t>(hash_mb);

    if (!hash_init(g_hash_mb)) {
        errln("could not allocate {} MiB hash table", g_hash_mb);
        return 1;
    }

    if (suite_depth >= 0) return run_suite(suite_depth);
    if (bench_depth >= 0) return run_bench(bench_depth);

    if (depth < 0) {
        errln("depth must be >= 0");
        return 2;
    }

    if (!file_path.empty()) return run_file(std::string(file_path), depth);

    Pos pos;
    if (!parse_fen(pos, fen)) {
        errln("invalid FEN: {}", fen);
        return 2;
    }

    if (depth == 0) {
        outln("1");
        return 0;
    }

    if (divide_mode) {
        hash_clear();
        const u64 total = divide(pos, depth);
        outln("\nNodes searched: {}", total);
        hash_free();
        return 0;
    }

    // The table is fresh from hash_init (already zeroed), so no clear.
    const double t0 = now();
    const u64 nodes = perft_root(pos, depth);
    const double dt = now() - t0;
    outln("depth {}: {} nodes in {:.3f} s ({:.1f} Mnps) [threads={} hash={} MB]", depth,
                 nodes, dt, dt > 0 ? static_cast<double>(nodes) / dt / 1e6 : 0.0, g_threads,
                 g_hash_mb);
    hash_free();
    return 0;
}

}  // namespace

}  // namespace perft

int main(int argc, char** argv) {
    std::vector<std::string_view> args;
    for (int i = 1; i < argc; i++) args.emplace_back(argv[i]);
    try {
        return perft::run(argv[0], args);
    } catch (const std::bad_alloc&) {
        perft::errln("out of memory");
        return 1;
    }
}
