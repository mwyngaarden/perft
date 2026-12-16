// Validation and timing: the built-in reference suite (--suite, --bench) and
// position files with expected counts (-F).

#include "perft.h"

#include <array>
#include <charconv>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace perft {

namespace {

constexpr std::size_t MAX_EXPECT = 64;

// Nodes per second in millions; 0 when no time was measured.
double mnps(u64 nodes, double seconds) {
    return seconds > 0 ? static_cast<double>(nodes) / seconds / 1e6 : 0.0;
}

std::string_view trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t\r\n\f\v");
    if (first == std::string_view::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n\f\v");
    return s.substr(first, last - first + 1);
}

// ---------------------------------------------------------------------------
// Built-in suite
// ---------------------------------------------------------------------------

struct TestCase {
    std::string_view name;
    std::string_view fen;
    std::array<u64, 7> expect;   // index = depth; 0 = not checked
};

// Reference node counts from the Chess Programming Wiki.
constexpr std::array<TestCase, 7> SUITE{{
    {"startpos", STARTPOS,
     {0, 20, 400, 8902, 197281, 4865609, 119060324}},
    {"kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
     {0, 48, 2039, 97862, 4085603, 193690690, 8031647685ULL}},
    {"position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
     {0, 14, 191, 2812, 43238, 674624, 11030083}},
    {"position 4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
     {0, 6, 264, 9467, 422333, 15833292, 706045033}},
    {"position 4 mirrored", "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
     {0, 6, 264, 9467, 422333, 15833292, 706045033}},
    {"position 5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
     {0, 44, 1486, 62379, 2103487, 89941194, 0}},
    {"position 6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
     {0, 46, 2079, 89890, 3894594, 164075551, 6923051137ULL}},
}};

}  // namespace

int run_suite(int max_depth) {
    int failures = 0;
    u64 total_nodes = 0;
    double total_time = 0.0;

    outln("threads={} hash={} MB", g_threads, g_hash_mb);

    for (const TestCase& tc : SUITE) {
        Pos pos;
        if (!parse_fen(pos, tc.fen)) {
            errln("internal error: bad FEN for {}", tc.name);
            return 2;
        }
        outln("{}", tc.name);
        for (int d = 1; d <= max_depth && d <= 6; d++) {
            if (!tc.expect[d]) continue;
            hash_clear();
            const double t0 = now();
            const u64 got = perft_root(pos, d);
            const double dt = now() - t0;
            const bool ok = (got == tc.expect[d]);
            failures += !ok;
            total_nodes += got;
            total_time += dt;
            outln("  depth {}: {:>14}  {:8.3f} s  {:8.1f} Mnps  {}", d, got, dt,
                         mnps(got, dt), ok ? "PASS" : "FAIL");
            if (!ok) outln("           expected {}", tc.expect[d]);
        }
    }

    outln("\n{}: total {} nodes in {:.3f} s ({:.1f} Mnps)",
                 failures ? "FAILED" : "ALL PASSED", total_nodes, total_time,
                 mnps(total_nodes, total_time));
    return failures ? 1 : 0;
}

// Benchmark: every built-in position at one depth, on g_threads threads (one by
// default), with per-position and total times. Counts are still checked against the known values where they exist.
// Use -H 0 to measure move generation alone, without the transposition table.
int run_bench(int depth) {
    int failures = 0;
    u64 total_nodes = 0;
    double total_time = 0.0;

    outln("bench depth={} threads={} hash={} MB", depth, g_threads, g_hash_mb);
    for (const TestCase& tc : SUITE) {
        Pos pos;
        if (!parse_fen(pos, tc.fen)) return 2;
        hash_clear();
        const double t0 = now();
        const u64 got = perft_root(pos, depth);
        const double dt = now() - t0;
        const bool known = depth <= 6 && tc.expect[depth] != 0;
        const bool ok = !known || got == tc.expect[depth];
        failures += !ok;
        total_nodes += got;
        total_time += dt;
        outln("  {:<20} {:>14}  {:8.3f} s  {}", tc.name, got, dt,
                     ok ? (known ? "PASS" : "-") : "FAIL");
    }
    outln("total {} nodes in {:.3f} s ({:.1f} Mnps){}", total_nodes, total_time,
                 mnps(total_nodes, total_time), failures ? "  FAILED" : "");
    return failures ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Position files
// ---------------------------------------------------------------------------

namespace {

struct Expectation {
    int depth;
    u64 count;
};

// Parses "d:count d:count ...". Stops at the first bad token and returns false;
// the valid tokens before it are kept in out.
bool parse_counts(std::string_view s, std::vector<Expectation>& out) {
    while (true) {
        s = trim(s);
        if (s.empty()) return true;
        if (out.size() >= MAX_EXPECT) return false;

        const char* end = s.data() + s.size();
        int depth = 0;
        auto [p1, ec1] = std::from_chars(s.data(), end, depth);
        if (ec1 != std::errc{} || p1 == end || *p1 != ':' || depth < 1 || depth > 63) return false;

        u64 count = 0;
        auto [p2, ec2] = std::from_chars(p1 + 1, end, count);
        if (ec2 != std::errc{}) return false;

        out.push_back({depth, count});
        s.remove_prefix(static_cast<std::size_t>(p2 - s.data()));
    }
}

}  // namespace

// Run every position in a file. Accepted line forms (lines starting with '#'
// and blank lines are ignored):
//     name | FEN | 1:20 2:400 3:8902 ...
//     FEN | 1:20 2:400 3:8902 ...
//     FEN
// Each listed depth <= max_depth is computed and compared with its count.
// A FEN with no counts is simply computed at max_depth.
int run_file(const std::string& path, int max_depth) {
    std::ifstream in(path);
    if (!in) {
        errln("{}: cannot open file", path);
        return 2;
    }

    int lineno = 0, npos = 0, checks = 0, failures = 0, bad = 0;
    u64 total_nodes = 0;
    double total_time = 0.0;

    outln("threads={} hash={} MB file={} max depth={}", g_threads, g_hash_mb, path,
                 max_depth);

    std::string raw;
    while (std::getline(in, raw)) {
        lineno++;
        const std::string_view s = trim(raw);
        if (s.empty() || s.front() == '#') continue;

        // Split into up to three '|'-separated fields.
        std::string_view name, fen, counts;
        bool has_name = false;
        const auto b1 = s.find('|');
        if (b1 != std::string_view::npos) {
            const std::string_view rest = s.substr(b1 + 1);
            const auto b2 = rest.find('|');
            if (b2 != std::string_view::npos) {
                name = trim(s.substr(0, b1));
                fen = trim(rest.substr(0, b2));
                counts = trim(rest.substr(b2 + 1));
                has_name = true;
            } else {
                fen = trim(s.substr(0, b1));
                counts = trim(rest);
            }
        } else {
            fen = s;
        }

        Pos pos;
        if (!parse_fen(pos, fen)) {
            errln("{}:{}: invalid FEN: {}", path, lineno, fen);
            bad++;
            continue;
        }

        std::vector<Expectation> expect;
        expect.reserve(MAX_EXPECT);
        if (!parse_counts(counts, expect)) {
            errln("{}:{}: bad count token near '{}'", path, lineno, counts);
            bad++;
        }

        npos++;
        outln("{}", has_name ? name : fen);

        if (expect.empty()) {   // no expectations: just compute at max_depth
            hash_clear();
            const double t0 = now();
            const u64 got = perft_root(pos, max_depth);
            const double dt = now() - t0;
            total_nodes += got;
            total_time += dt;
            outln("  depth {}: {:>14}  {:8.3f} s", max_depth, got, dt);
            continue;
        }

        for (const Expectation& e : expect) {
            if (e.depth > max_depth) continue;
            hash_clear();
            const double t0 = now();
            const u64 got = perft_root(pos, e.depth);
            const double dt = now() - t0;
            const bool ok = (got == e.count);
            checks++;
            failures += !ok;
            total_nodes += got;
            total_time += dt;
            out("  depth {}: {:>14}  {:8.3f} s  {:8.1f} Mnps  {}", e.depth, got, dt,
                       mnps(got, dt), ok ? "PASS" : "FAIL");
            if (!ok) out("  (expected {})", e.count);
            outln("");
        }
    }

    outln("\n{} position(s), {} check(s), {} failure(s), {} bad line(s)", npos, checks,
                 failures, bad);
    outln("{}: total {} nodes in {:.3f} s ({:.1f} Mnps)",
                 (failures || bad) ? "FAILED" : "ALL PASSED", total_nodes, total_time,
                 mnps(total_nodes, total_time));
    return (failures || bad) ? 1 : 0;
}

}  // namespace perft
