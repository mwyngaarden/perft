#pragma once

// Shared declarations for every module.
//
//   board.cpp    tables, Zobrist keys, sliding attacks, FEN, unmake
//   movegen.cpp  legal move generation (pins, check masks, en passant)
//   search.cpp   transposition table, perft (single and split across threads), divide
//   check.cpp    built-in suite, benchmark and position-file checks
//   main.cpp     command line and run-time settings
//
// Output goes through the std::format helpers below, not <print>: GCC 13 (still
// the MinGW-w64 version in some distributions) lacks that header, and newer
// MinGW needs an extra library to link it.

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(USE_PEXT) && defined(USE_HQ)
#error "USE_PEXT and USE_HQ are alternative slider schemes: define at most one"
#endif

#if defined(USE_PEXT) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(USE_PEXT) && !defined(__BMI2__)
#error "USE_PEXT needs BMI2: compile with -mbmi2 (or -march=haswell / -march=native on a BMI2 CPU)"
#endif

namespace perft {

// ---------------------------------------------------------------------------
// Formatted output: out/outln to stdout, err/errln to stderr (ln adds a newline)
// ---------------------------------------------------------------------------

inline void write_text(std::FILE* f, const std::string& s) { std::fwrite(s.data(), 1, s.size(), f); }

template <class... Args>
void out(std::format_string<Args...> fmt, Args&&... args) {
    write_text(stdout, std::format(fmt, std::forward<Args>(args)...));
}
template <class... Args>
void outln(std::format_string<Args...> fmt, Args&&... args) {
    write_text(stdout, std::format(fmt, std::forward<Args>(args)...) + '\n');
}
template <class... Args>
void err(std::format_string<Args...> fmt, Args&&... args) {
    write_text(stderr, std::format(fmt, std::forward<Args>(args)...));
}
template <class... Args>
void errln(std::format_string<Args...> fmt, Args&&... args) {
    write_text(stderr, std::format(fmt, std::forward<Args>(args)...) + '\n');
}

// ---------------------------------------------------------------------------
// Run-time settings (set from the command line in main.cpp)
// ---------------------------------------------------------------------------

inline constexpr int MAX_THREADS = 256;
inline int g_threads = 1;             // worker threads (-t)
inline std::size_t g_hash_mb = 64;    // transposition table size in MiB (-H)

// ---------------------------------------------------------------------------
// Basic types, board constants and move encoding
// ---------------------------------------------------------------------------

using u64 = std::uint64_t;

enum Piece : int { EMPTY = 0, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum Side : int { WHITE = 0, BLACK = 1 };
enum CastleRight : int { CR_WK = 1, CR_WQ = 2, CR_BK = 4, CR_BQ = 8 };

inline constexpr int NO_EP = -1;
inline constexpr const char* STARTPOS =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

constexpr int piece_type(int pc) { return pc & 7; }
constexpr int make_piece(int type, int color) { return type | (color << 3); }
constexpr int piece_color(int pc) { return pc >> 3; }
constexpr int square(int file, int rank) { return (rank << 3) | file; }
constexpr int file_of(int sq) { return sq & 7; }
constexpr int rank_of(int sq) { return sq >> 3; }
constexpr u64 bit(int sq) { return u64{1} << sq; }

// A move packs from (bits 0-5), to (bits 6-11) and promotion (bits 12-13, N,B,R,Q = 0..3).
using Move = std::uint16_t;

constexpr int from_sq(Move m) { return m & 63; }
constexpr int to_sq(Move m) { return (m >> 6) & 63; }
constexpr int promo_index(Move m) { return m >> 12; }
constexpr Move encode_move(int from, int to, int promo_idx) {
    return static_cast<Move>(from | (to << 6) | (promo_idx << 12));
}

// Deterministic PRNG for the Zobrist keys (fixed seed) and the optional magic search.
constexpr u64 splitmix64(u64& s) {
    u64 z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// Precomputed tables (board.cpp)
// ---------------------------------------------------------------------------

inline std::array<std::uint8_t, 64> castle_mask{};
inline std::array<std::array<u64, 64>, 16> zob_piece{};
inline std::array<u64, 16> zob_castle{};
inline std::array<u64, 64> zob_ep{};
inline u64 zob_side = 0;

inline std::array<u64, 64> knight_att{}, king_att{};
inline std::array<std::array<u64, 64>, 2> pawn_att{};   // [attacking side][square]
inline std::array<std::array<u64, 64>, 64> between{};   // squares strictly between two aligned squares
inline std::array<std::array<u64, 64>, 64> line_through{};  // whole line through two aligned squares
inline std::array<std::array<u64, 64>, 64> beyond{};    // squares past the second one, seen from the first
inline std::array<u64, 64> rook_ray{}, bishop_ray{};      // attacks on an empty board

// King zones: squares from which a piece of that kind could attack, on an empty
// board, any square next to the king (plus c1/g1 or c8/g8 for a king on e1/e8,
// which castling needs). Occupancy only shortens rays, so pieces outside the
// zone never attack a square the king could step or castle to.
inline std::array<u64, 64> zone_knight{}, zone_bishop{}, zone_rook{};

// Fill every table. Must run before any board is used.
void init_tables();

// ---------------------------------------------------------------------------
// Sliding attacks (tables filled in board.cpp)
// ---------------------------------------------------------------------------

#if defined(USE_HQ)
// Hyperbola Quintessence (built with USE_HQ): no per-square attack tables.
// With o the blockers on one line through the slider (file, diagonal or
// anti-diagonal, slider excluded) and r the slider bit, o - r borrows through
// the empty squares above the slider up to the first blocker, so o ^ (o - r)
// is the ray upwards. The same on the byte-swapped (rank-mirrored) board gives
// the ray downwards. Byte swapping does not reverse a rank, so rank attacks
// come from a small table indexed by the six inner squares of the rank.
struct HqMasks {
    u64 file = 0, diag = 0, anti = 0;   // each line through the square, square excluded
};

inline std::array<HqMasks, 64> hq_mask{};
inline std::array<std::array<std::uint8_t, 64>, 8> rank_attacks{};  // [file][inner occupancy]

inline u64 hq_line(int sq, u64 occ, u64 mask) {
    u64 fwd = occ & mask;
    u64 rev = std::byteswap(fwd);
    fwd -= bit(sq);
    rev -= bit(sq ^ 56);                // byteswap(bit(sq))
    return (fwd ^ std::byteswap(rev)) & mask;
}

inline u64 hq_rank(int sq, u64 occ) {
    const int r8 = sq & 56;
    return u64{rank_attacks[file_of(sq)][(occ >> (r8 + 1)) & 63]} << r8;
}

inline u64 rook_att(int sq, u64 occ) {
    return hq_line(sq, occ, hq_mask[sq].file) | hq_rank(sq, occ);
}

inline u64 bishop_att(int sq, u64 occ) {
    const HqMasks& m = hq_mask[sq];
    return hq_line(sq, occ, m.diag) | hq_line(sq, occ, m.anti);
}
#else
// Each square has a mask of relevant blocker squares and a table of attack sets
// indexed by the blockers. The index is either a magic multiply-and-shift or,
// when built with USE_PEXT, a BMI2 PEXT gather of the masked occupancy.
#if defined(USE_PEXT)
struct Magic {
    u64 mask = 0;
    u64* attacks = nullptr;
};
#else
struct Magic {
    u64 mask = 0;
    u64 magic = 0;
    u64* attacks = nullptr;
    int shift = 0;
};
#endif

inline std::array<Magic, 64> rook_magic{}, bishop_magic{};

inline u64 slider_index(const Magic& m, u64 occ) {
#if defined(USE_PEXT)
    return _pext_u64(occ, m.mask);
#else
    return ((occ & m.mask) * m.magic) >> m.shift;
#endif
}

inline u64 rook_att(int sq, u64 occ) {
    const Magic& m = rook_magic[sq];
    return m.attacks[slider_index(m, occ)];
}

inline u64 bishop_att(int sq, u64 occ) {
    const Magic& m = bishop_magic[sq];
    return m.attacks[slider_index(m, occ)];
}
#endif

// ---------------------------------------------------------------------------
// Position: state, make/unmake, hash
// ---------------------------------------------------------------------------

// Board state: bitboards per (side, type), per-side and total occupancy, and a
// 64-entry mailbox so the piece on a square is a single load.
struct Pos {
    std::array<std::array<u64, 7>, 2> pieces{};  // [side][type]; index 0 unused
    std::array<u64, 2> occ{};                    // occupancy per side
    u64 all = 0;                                 // occupancy of both sides
    std::array<std::uint8_t, 64> board{};        // piece code per square, EMPTY if none
    int side = WHITE;                            // side to move
    int castle = 0;                              // CastleRight bitmask
    int ep = NO_EP;                              // en-passant target square, or NO_EP
    std::array<int, 2> ksq{NO_EP, NO_EP};        // king square per side
    u64 key = 0;                                 // Zobrist hash of the position
};

struct Undo {
    std::uint8_t captured = 0;
    std::uint8_t moved = 0;   // piece that stood on `from` before the move
    std::uint8_t castle = 0;
    int ep = NO_EP;
    u64 key = 0;
};

// Parse a FEN string into p. Returns false if the FEN is invalid.
bool parse_fen(Pos& p, std::string_view fen);

// Zobrist key of a position from scratch (used when parsing a FEN).
u64 hash_full(const Pos& p);

// Exact inverse of make_move; the Undo record supplies the rest.
void unmake_move(Pos& p, Move m, const Undo& u);

// Place a piece on an empty square without touching the hash.
inline void put_raw(Pos& p, int sq, int pc) {
    const int c = piece_color(pc);
    const u64 b = bit(sq);
    p.pieces[c][piece_type(pc)] |= b;
    p.occ[c] |= b;
    p.all |= b;
    p.board[sq] = static_cast<std::uint8_t>(pc);
}

// Toggle one piece from `from` to the empty square `to`, bitboards and mailbox.
inline void move_piece_bits(Pos& p, int c, int type, int from, int to) {
    const u64 fb = bit(from) | bit(to);
    p.pieces[c][type] ^= fb;
    p.occ[c] ^= fb;
    p.all ^= fb;
    p.board[from] = EMPTY;
    p.board[to] = static_cast<std::uint8_t>(make_piece(type, c));
}

// Make a legal move. Bitboards are updated with XOR toggles: a capture is
// removed from the enemy sets and our arrival on an occupied square leaves
// `all` unchanged, so `all` is only toggled for the empty-square case.
// Hashing == false drops the Zobrist work (used with -H 0).
template <bool Hashing>
[[gnu::always_inline]] inline void make_move_impl(Pos& p, Move m, Undo& u) {
    const int from = from_sq(m), to = to_sq(m), side = p.side, opp = side ^ 1;
    const int pc = p.board[from];
    const int type = piece_type(pc);
    const int cap = p.board[to];
    const int old_ep = p.ep;
    u64 k = p.key;

    u.captured = static_cast<std::uint8_t>(cap);
    u.moved = static_cast<std::uint8_t>(pc);
    u.castle = static_cast<std::uint8_t>(p.castle);
    u.ep = old_ep;
    u.key = p.key;

    k ^= zob_side;
    if (old_ep != NO_EP) k ^= zob_ep[old_ep];
    p.ep = NO_EP;

    if (cap) {   // enemy piece leaves; `all` keeps the bit for our arrival
        p.pieces[opp][piece_type(cap)] ^= bit(to);
        p.occ[opp] ^= bit(to);
        k ^= zob_piece[cap][to];
    }

    if (type == PAWN) {
        if (to == old_ep && cap == EMPTY && file_of(from) != file_of(to)) {
            const int cs = to + (side == WHITE ? -8 : 8);   // captured pawn
            p.pieces[opp][PAWN] ^= bit(cs);
            p.occ[opp] ^= bit(cs);
            p.all ^= bit(cs);
            p.board[cs] = EMPTY;
            k ^= zob_piece[make_piece(PAWN, opp)][cs];
        } else if (std::abs(to - from) == 16) {
            // Record the en-passant square only when an enemy pawn could use it,
            // so positions that differ by an unusable ep square share a hash key.
            const int ep = (from + to) >> 1;
            if (pawn_att[side][ep] & p.pieces[opp][PAWN]) {
                p.ep = ep;
                k ^= zob_ep[ep];
            }
        }
    } else if (type == KING) {
        p.ksq[side] = to;
        if (std::abs(to - from) == 2) {                     // castling
            const int rf = (to > from) ? from + 3 : from - 4;
            const int rt = (to > from) ? from + 1 : from - 1;
            move_piece_bits(p, side, ROOK, rf, rt);
            k ^= zob_piece[make_piece(ROOK, side)][rf] ^ zob_piece[make_piece(ROOK, side)][rt];
        }
    }

    const bool promo = (type == PAWN && rank_of(to) == (side == WHITE ? 7 : 0));
    const int newpc = promo ? make_piece(promo_index(m) + KNIGHT, side) : pc;
    const u64 bf = bit(from), bt = bit(to);
    p.pieces[side][type] ^= bf;
    p.pieces[side][piece_type(newpc)] ^= bt;
    p.occ[side] ^= bf | bt;
    p.all ^= bf;
    if (!cap) p.all ^= bt;                 // empty destination becomes occupied
    p.board[from] = EMPTY;
    p.board[to] = static_cast<std::uint8_t>(newpc);
    k ^= zob_piece[pc][from] ^ zob_piece[newpc][to];

    const int oldc = p.castle;
    p.castle &= castle_mask[from] & castle_mask[to];
    k ^= zob_castle[oldc] ^ zob_castle[p.castle];

    p.side = opp;
    if constexpr (Hashing) p.key = k;
}

// Zobrist key of the position after move m, without making it. Must match
// make_move_impl<true> exactly (the VERIFY build checks this).
template <int Us>
inline u64 child_key_t(const Pos& p, Move m, u64 base_key) {
    constexpr int side = Us, opp = Us ^ 1;
    const int from = from_sq(m), to = to_sq(m);
    const int pc = p.board[from], type = piece_type(pc), cap = p.board[to];
    u64 k = base_key;
    if (cap) k ^= zob_piece[cap][to];
    int newpc = pc;
    if (type == PAWN) {
        if (to == p.ep && cap == EMPTY && file_of(from) != file_of(to)) [[unlikely]] {
            k ^= zob_piece[make_piece(PAWN, opp)][to + (side == WHITE ? -8 : 8)];
        } else if (std::abs(to - from) == 16) {
            const int ep = (from + to) >> 1;
            if (pawn_att[side][ep] & p.pieces[opp][PAWN]) k ^= zob_ep[ep];
        }
        if (rank_of(to) == (side == WHITE ? 7 : 0)) [[unlikely]]
            newpc = make_piece(promo_index(m) + KNIGHT, side);
    } else if (type == KING && std::abs(to - from) == 2) [[unlikely]] {
        const int rf = (to > from) ? from + 3 : from - 4;
        const int rt = (to > from) ? from + 1 : from - 1;
        k ^= zob_piece[make_piece(ROOK, side)][rf] ^ zob_piece[make_piece(ROOK, side)][rt];
    }
    k ^= zob_piece[pc][from] ^ zob_piece[newpc][to];
    if (p.castle) {
        const int nc = p.castle & castle_mask[from] & castle_mask[to];
        if (nc != p.castle) k ^= zob_castle[p.castle] ^ zob_castle[nc];
    }
    return k;
}

inline u64 child_key(const Pos& p, Move m) {
    u64 bk = p.key ^ zob_side;
    if (p.ep != NO_EP) bk ^= zob_ep[p.ep];
    return p.side == WHITE ? child_key_t<WHITE>(p, m, bk) : child_key_t<BLACK>(p, m, bk);
}

[[gnu::always_inline]] inline void make_move(Pos& p, Move m, Undo& u) {
    make_move_impl<true>(p, m, u);
}

[[gnu::always_inline]] inline void make_move_nh(Pos& p, Move m, Undo& u) {
    make_move_impl<false>(p, m, u);
}

// ---------------------------------------------------------------------------
// Attacks and move generation (movegen.cpp)
// ---------------------------------------------------------------------------

// Pieces of side c that attack sq, given occupancy occ.
inline u64 attackers_to(const Pos& p, int sq, int c, u64 occ) {
    return (pawn_att[c ^ 1][sq] & p.pieces[c][PAWN]) |
           (knight_att[sq] & p.pieces[c][KNIGHT]) |
           (king_att[sq] & p.pieces[c][KING]) |
           (rook_att(sq, occ) & (p.pieces[c][ROOK] | p.pieces[c][QUEEN])) |
           (bishop_att(sq, occ) & (p.pieces[c][BISHOP] | p.pieces[c][QUEEN]));
}

inline bool in_check(const Pos& p, int side) {
    const int sq = p.ksq[side], opp = side ^ 1;
    const auto& en = p.pieces[opp];
    if ((pawn_att[side][sq] & en[PAWN]) | (knight_att[sq] & en[KNIGHT])) return true;
    const u64 eRQ = en[ROOK] | en[QUEEN];
    if ((eRQ & rook_ray[sq]) && (rook_att(sq, p.all) & eRQ)) return true;
    const u64 eBQ = en[BISHOP] | en[QUEEN];
    if ((eBQ & bishop_ray[sq]) && (bishop_att(sq, p.all) & eBQ)) return true;
    return false;
}

// Legal moves for the side to move. Written to out (which needs room for the
// maximum legal move count), or only counted when out is nullptr. p is restored
// before returning.
int gen_legal(Pos& p, Move* out);

// Null-move counting at a depth-2 node (built by null_info in search.cpp).
// A quiet move whose from and to squares avoid bad[piece type] leaves the
// opponent's reply count at `count`. One that avoids soft[piece type] (the
// king-related part of bad) changes it only through the mobility of the
// opponent's unpinned pawns and its sliders, by null_delta. A capture whose
// squares avoid soft, and whose target avoids cap_bad, changes it by
// null_capture_delta.
struct NullRay {
    u64 att;              // squares the slider reaches along this kind of line
    u64 mask;             // squares it may move to (not its own; pin line if pinned)
    u64 line;             // its pin line, or every square
    std::uint8_t sq;
    bool rook;            // rook lines, else bishop lines
    std::uint8_t count;   // popcount(att & mask)
};

// Squares where an arrival changes the moves of the opponent's free pawns.
struct NullPawns {
    u64 left, right;        // capture squares
    u64 one, two, one_dbl;  // pushes, double pushes, and pushes a double push passes
    u64 last;               // promotion rank
};

struct NullInfo {
    std::array<u64, 7> bad;    // per piece type (index 0 unused)
    std::array<u64, 7> soft;
    u64 count;                 // opponent's legal moves on the null board
    u64 upawns;                // opponent's unpinned pawns
    u64 pawn_sq;               // their push and capture squares
    u64 ray_sq;                // union of ray[].att
    u64 bray_sq;               // union of bishop ray[].att
    u64 rray_sq;               // union of rook ray[].att
    u64 their;                 // opponent's pieces
    u64 bsliders;              // its bishops and queens
    u64 rsliders;              // its rooks and queens
    u64 knights;               // its unpinned knights
    u64 cap_bad;               // squares where a capture is never settled
    int pawn_base;             // their pawn moves before our move
    u64 b1, r1;                // direct check rays from opp king (occ)
    u64 kb, kr;                // the opponent king's lines, through one of its own pieces
    u64 epinned;               // enemy pieces currently pinned to opp king
    u64 pin_sq;                // squares its pinned pawns depend on
    u64 ring;                  // its king ring
    u64 ring_occ;              // queenside castling b-square if relevant
    u64 kblock;                // squares blocking/discovering our sliders to opp king (checks/pins)
    u64 rblock;                // squares blocking/discovering our sliders to ring != oppK
    u64 king_att1;             // squares near opp king attacked >= 1 time by us (opp king lifted)
    u64 king_att2;             // squares near opp king attacked >= 2 times by us
    u64 king_safe;             // opp king's currently legal step squares
    u64 castle_k_mask;         // opp kingside castling attack-check squares if currently legal, else 0
    u64 castle_q_mask;         // opp queenside castling attack-check squares if currently legal, else 0
    int king_base;             // opp king's current legal moves (steps + castling)
    NullPawns pn;              // precomputed opponent unpinned pawn move sets
    int nb_rays;               // ray[0..nb_rays) are bishop rays, ray[nb_rays..nrays) are rook rays
    int nrays;
    std::array<NullRay, 32> ray;   // at most 2 per slider, 16 pieces
};

inline constexpr u64 FILE_A_BB = 0x0101010101010101ULL, FILE_H_BB = FILE_A_BB << 7;
inline constexpr u64 RANK_1_BB = 0xFFULL;

// Legal moves of side c's pawns pw (none pinned, king not in check), with
// occupancy occ and enemy pieces targets; a promotion counts four.
template <int C>
inline int pawn_moves_t(u64 pw, u64 occ, u64 targets) {
    u64 one, two, cl, cr;
    constexpr u64 last = (C == WHITE) ? (RANK_1_BB << 56) : RANK_1_BB;
    if constexpr (C == WHITE) {
        one = (pw << 8) & ~occ;
        two = ((one & (RANK_1_BB << 16)) << 8) & ~occ;
        cl = ((pw & ~FILE_A_BB) << 7) & targets;
        cr = ((pw & ~FILE_H_BB) << 9) & targets;
    } else {
        one = (pw >> 8) & ~occ;
        two = ((one & (RANK_1_BB << 40)) >> 8) & ~occ;
        cl = ((pw & ~FILE_A_BB) >> 9) & targets;
        cr = ((pw & ~FILE_H_BB) >> 7) & targets;
    }
    int n = std::popcount(one | two) + std::popcount(cl) + std::popcount(cr);
    if ((one | cl | cr) & last) [[unlikely]]
        n += 3 * (std::popcount(one & last) + std::popcount(cl & last) + std::popcount(cr & last));
    return n;
}

inline int pawn_moves(u64 pw, u64 occ, u64 targets, int c) {
    return c == WHITE ? pawn_moves_t<WHITE>(pw, occ, targets) : pawn_moves_t<BLACK>(pw, occ, targets);
}

// Change in the opponent's reply count from our quiet move between the two
// squares ft, which avoids soft. occ and ours are before the move; Opp is the
// opponent's colour.
template <int Opp>
[[gnu::noinline]] inline int null_delta(const NullInfo& ni, u64 occ, u64 ours, u64 ft) {
    int d = 0;
    const u64 occ2 = occ ^ ft;
    if (ft & ni.pawn_sq) d += pawn_moves_t<Opp>(ni.upawns, occ2, ours ^ ft) - ni.pawn_base;
    if (ft & ni.bray_sq) {
        for (int i = 0; i < ni.nb_rays; i++) {
            const NullRay& r = ni.ray[i];
            if (!(r.att & ft)) continue;
            d += std::popcount(bishop_att(r.sq, occ2) & r.mask) - r.count;
        }
    }
    if (ft & ni.rray_sq) {
        for (int i = ni.nb_rays; i < ni.nrays; i++) {
            const NullRay& r = ni.ray[i];
            if (!(r.att & ft)) continue;
            d += std::popcount(rook_att(r.sq, occ2) & r.mask) - r.count;
        }
    }
    return d;
}

// Effect of vacating f alone. Sets joint_q and joint_c to the targets of quiet
// moves and captures whose arrival may interact with it.
template <int Opp>
[[gnu::noinline]] inline int null_vacate(const NullInfo& ni, u64 occ, u64 ours, u64 bf, u64& joint_q, u64& joint_c) {
    int d = 0;
    const int f = std::countr_zero(bf);
    const u64 occ2 = occ ^ bf;
    u64 line = 0;
    if (bf & ni.bray_sq) {
        for (int i = 0; i < ni.nb_rays; i++) {
            const NullRay& r = ni.ray[i];
            if (!(r.att & bf)) continue;
            d += std::popcount(bishop_att(r.sq, occ2) & r.mask) - r.count;
            line |= line_through[r.sq][f];
        }
    }
    if (bf & ni.rray_sq) {
        for (int i = ni.nb_rays; i < ni.nrays; i++) {
            const NullRay& r = ni.ray[i];
            if (!(r.att & bf)) continue;
            d += std::popcount(rook_att(r.sq, occ2) & r.mask) - r.count;
            line |= line_through[r.sq][f];
        }
    }
    joint_q = joint_c = line;
    if (bf & ni.pawn_sq) {
        d += pawn_moves_t<Opp>(ni.upawns, occ2, ours ^ bf) - ni.pawn_base;
        const u64 file = FILE_A_BB << file_of(f);
        joint_q |= file;
        joint_c |= (file | ((file & ~FILE_A_BB) >> 1) | ((file & ~FILE_H_BB) << 1)) & ni.upawns;
    }
    return d;
}

// Summed effect of a quiet arrival on each square of set.
inline int null_arrive(const NullInfo& ni, const NullPawns& pn, u64 set) {
    int d = 0;
    if (set & ni.pawn_sq) {
        d += std::popcount(set & pn.left) + std::popcount(set & pn.right) - std::popcount(set & (pn.one | pn.two)) -
             std::popcount(set & pn.one_dbl);
        if (const u64 s = set & pn.last) [[unlikely]]
            d += 3 * (std::popcount(s & pn.left) + std::popcount(s & pn.right) - std::popcount(s & pn.one));
    }
    if (set & ni.bray_sq) {
        for (int i = 0; i < ni.nb_rays; i++) {
            const NullRay& r = ni.ray[i];
            u64 t = set & r.att;
            if (!t) continue;
            const u64 m = r.att & r.mask;
            const auto& bey = beyond[r.sq];
            for (; t; t &= t - 1) d -= std::popcount(m & bey[std::countr_zero(t)]);
        }
    }
    if (set & ni.rray_sq) {
        for (int i = ni.nb_rays; i < ni.nrays; i++) {
            const NullRay& r = ni.ray[i];
            u64 t = set & r.att;
            if (!t) continue;
            const u64 m = r.att & r.mask;
            const auto& bey = beyond[r.sq];
            for (; t; t &= t - 1) d -= std::popcount(m & bey[std::countr_zero(t)]);
        }
    }
    return d;
}

// The same for a capture on each square of set (none pinned, none beside the king).
template <int Opp>
inline int null_arrive_capture(const NullInfo& ni, const NullPawns& pn, u64 occ, u64 ours, u64 set) {
    int d = 0;
    if (set & ni.pawn_sq) {
        d += std::popcount(set & pn.left) + std::popcount(set & pn.right);
        if (const u64 s = set & pn.last) [[unlikely]]
            d += 3 * (std::popcount(s & pn.left) + std::popcount(s & pn.right));
    }
    if ((set & ni.bray_sq) || (set & ni.bsliders)) {
        for (int i = 0; i < ni.nb_rays; i++) {
            const NullRay& r = ni.ray[i];
            d += std::popcount(set & r.att & r.line);
            if (set & bit(r.sq)) d -= r.count;
        }
    }
    if ((set & ni.rray_sq) || (set & ni.rsliders)) {
        for (int i = ni.nb_rays; i < ni.nrays; i++) {
            const NullRay& r = ni.ray[i];
            d += std::popcount(set & r.att & r.line);
            if (set & bit(r.sq)) d -= r.count;
        }
    }
    if (const u64 pw = set & ni.upawns) d -= pawn_moves_t<Opp>(pw, occ, ours);
    if (ni.knights) {
        for (u64 t = set; t; t &= t - 1) {
            const int sq = std::countr_zero(t);
            const u64 k = knight_att[sq];
            d += std::popcount(k & ni.knights);
            if (bit(sq) & ni.knights) d -= std::popcount(k & ~ni.their);
        }
    }
    return d;
}

// Change in the opponent's reply count from our capture f -> t of an
// opponent piece of type xt (no promotion, no en passant).
template <int Opp>
[[gnu::noinline]] inline int null_capture_delta(const NullInfo& ni, u64 occ, u64 ours, u64 bf, u64 bt, int xt) {
    const u64 occ2 = occ ^ bf, their2 = ni.their ^ bt;
    int d = 0;
    if (ni.knights) {
        const u64 k = knight_att[std::countr_zero(bt)];
        d = std::popcount(k & ni.knights);
        if (xt == KNIGHT) d -= std::popcount(k & ~ni.their);
    }
    if (((bf | bt) & ni.pawn_sq) || (bt & ni.upawns))
        d += pawn_moves_t<Opp>(ni.upawns & ~bt, occ2, ours ^ bf ^ bt) - ni.pawn_base;
    const u64 fb = bf | bt;
    if ((fb & ni.bray_sq) || (bt & ni.bsliders)) {
        for (int i = 0; i < ni.nb_rays; i++) {
            const NullRay& r = ni.ray[i];
            if (bit(r.sq) == bt) {
                d -= r.count;
            } else if (r.att & fb) {
                d += std::popcount(bishop_att(r.sq, occ2) & ~their2 & r.line) - r.count;
            }
        }
    }
    if ((fb & ni.rray_sq) || (bt & ni.rsliders)) {
        for (int i = ni.nb_rays; i < ni.nrays; i++) {
            const NullRay& r = ni.ray[i];
            if (bit(r.sq) == bt) {
                d -= r.count;
            } else if (r.att & fb) {
                d += std::popcount(rook_att(r.sq, occ2) & ~their2 & r.line) - r.count;
            }
        }
    }
    return d;
}

// gen_legal for null-move counting: moves that NullInfo can settle are only
// counted, in quiet. Those that change the mobility of the opponent's pieces,
// captures included, also add their change to the reply count to delta. out
// receives the rest. Both totals are added to.
// Us must be the side to move, and it must not be in check.
template <int Us>
int gen_legal_null(Pos& p, Move* out, const NullInfo& ni, u64 pinned, u64& quiet, std::int64_t& delta);

// Number of legal moves for the side to move, without generating them.
// count_legal_t<Us> does the same when the side to move Us is known.
template <int Us>
int count_legal_t(const Pos& p);
int count_legal(const Pos& p);

// ---------------------------------------------------------------------------
// Transposition table (search.cpp)
// ---------------------------------------------------------------------------

// Node counts are cached for positions searched at depth >= TT_MIN_DEPTH: depth 2
// in a table of its own (Bucket2 below), deeper ones in lockless 4-way buckets.
// In both, a store replaces the entry with the smallest count.
inline constexpr int TT_MIN_DEPTH = 2;
inline constexpr u64 TT_NODE_MASK = (u64{1} << 56) - 1;

// Entry: b = depth << 56 | nodes, a = key ^ b.
struct HEntry {
    u64 a = 0;
    u64 b = 0;
};

// Four entries per bucket, one 64-byte cache line per probe.
inline constexpr int TT_SLOTS = 4;
struct alignas(64) Bucket {
    HEntry slot[TT_SLOTS];
};

inline Bucket* htable = nullptr;     // null when the table is disabled (-H 0)
inline std::size_t hbuckets = 0;     // number of buckets

// Depth-2 nodes, the most numerous by far, have a table of their own with
// 8-byte entries, eight per cache line: the low 40 bits of the key above
// (count + 1) in 24 bits. A depth-2 count is below 2^24 (at most 218^2), and
// (count + 1) keeps an empty slot from ever matching. The bucket index comes
// from the key's high bits, so index and entry together check most of the key:
// 40 bits plus log2(buckets), about 59 at the default size and all 64 from
// 2^24 buckets (1 GiB) up.
inline constexpr int TT2_SLOTS = 8;
inline constexpr u64 TT2_COUNT_MASK = (u64{1} << 24) - 1;
struct alignas(64) Bucket2 {
    u64 e[TT2_SLOTS];
};

inline Bucket2* htable2 = nullptr;
inline std::size_t hbuckets2 = 0;

// Share of the -H budget, in percent, given to the depth-2 table.
inline constexpr std::size_t TT2_SHARE = 75;

// Allocate tables of about mb MiB in all (0 disables them). Returns false on allocation failure.
bool hash_init(std::size_t mb);
void hash_clear();
void hash_free();

// Bucket index in [0, n) from the key's high bits (multiply-high).
inline std::size_t bucket_index(u64 key, std::size_t n) {
    __extension__ using u128 = unsigned __int128;
    return static_cast<std::size_t>((static_cast<u128>(key) * n) >> 64);
}

inline Bucket& bucket_for(u64 key) { return htable[bucket_index(key, hbuckets)]; }
inline Bucket2& bucket2_for(u64 key) { return htable2[bucket_index(key, hbuckets2)]; }

inline bool tt2_probe(u64 key, u64& nodes) {
    Bucket2& bk = bucket2_for(key);
    const u64 tag = key << 24;
#if defined(__AVX2__)
    const __m256i vtag = _mm256_set1_epi64x(static_cast<long long>(tag));
    const __m256i vmask = _mm256_set1_epi64x(static_cast<long long>(~TT2_COUNT_MASK));
    const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&bk.e[0]));
    const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&bk.e[4]));
    const __m256i m0 = _mm256_cmpeq_epi64(_mm256_and_si256(v0, vmask), vtag);
    const __m256i m1 = _mm256_cmpeq_epi64(_mm256_and_si256(v1, vmask), vtag);
    unsigned mask = static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(m0))) |
                    (static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(m1))) << 4);
    for (; mask; mask &= mask - 1) {
        const u64 v = std::atomic_ref<u64>(bk.e[std::countr_zero(mask)]).load(std::memory_order_relaxed);
        const u64 d = (v ^ tag) - 1;
        if (d < TT2_COUNT_MASK) {
            nodes = d;
            return true;
        }
    }
    return false;
#else
    for (u64& e : bk.e) {
        const u64 v = std::atomic_ref<u64>(e).load(std::memory_order_relaxed);
        const u64 d = (v ^ tag) - 1;
        if (d < TT2_COUNT_MASK) {
            nodes = d;
            return true;
        }
    }
    return false;
#endif
}

inline void tt2_store(u64 key, u64 nodes) {
    if (nodes >= TT2_COUNT_MASK) return;
    Bucket2& bk = bucket2_for(key);
    const u64 nc = nodes + 1;
    // Fill an empty slot if present, else replace the smallest entry if larger.
    int victim = 0;
    u64 least = ~u64{0};
    for (int i = 0; i < TT2_SLOTS; i++) {
        const u64 c = std::atomic_ref<u64>(bk.e[i]).load(std::memory_order_relaxed) & TT2_COUNT_MASK;
        if (c == 0) {
            victim = i;
            least = 0;
            break;
        }
        if (c < least) {
            least = c;
            victim = i;
        }
    }
    if (nc <= least) return;
    std::atomic_ref<u64>(bk.e[victim]).store((key << 24) | nc, std::memory_order_relaxed);
}

inline bool tt_probe(u64 key, int depth, u64& nodes) {
    Bucket& bk = bucket_for(key);
    for (HEntry& e : bk.slot) {
        const u64 b = std::atomic_ref<u64>(e.b).load(std::memory_order_relaxed);
        const u64 a = std::atomic_ref<u64>(e.a).load(std::memory_order_relaxed);
        if ((a ^ b) == key && static_cast<int>(b >> 56) == depth) {
            nodes = b & TT_NODE_MASK;
            return true;
        }
    }
    return false;
}

inline void tt_store(u64 key, int depth, u64 nodes) {
    if (nodes > TT_NODE_MASK) return;
    Bucket& bk = bucket_for(key);
    const u64 b = (static_cast<u64>(depth) << 56) | nodes;
    // Fill an empty slot if present, else replace the smallest subtree if larger.
    int victim = 0;
    u64 least = ~u64{0};
    for (int i = 0; i < TT_SLOTS; i++) {
        const u64 bi = std::atomic_ref<u64>(bk.slot[i].b).load(std::memory_order_relaxed);
        if (bi == 0) {
            victim = i;
            least = 0;
            break;
        }
        const u64 cnt = bi & TT_NODE_MASK;
        if (cnt < least) {
            least = cnt;
            victim = i;
        }
    }
    if (least && nodes <= least) return;
    std::atomic_ref<u64>(bk.slot[victim].b).store(b, std::memory_order_relaxed);
    std::atomic_ref<u64>(bk.slot[victim].a).store(key ^ b, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Perft (search.cpp)
// ---------------------------------------------------------------------------

// Single-threaded node count. Uses the transposition table when it is enabled.
u64 perft(Pos& p, int depth);

// Node count that uses up to g_threads threads for depth >= 4.
u64 perft_root(Pos& root, int depth);

// Print the node count under each root move ("divide") and return the total.
u64 divide(Pos& p, int depth);

// Monotonic time in seconds.
double now();

// ---------------------------------------------------------------------------
// Checks and reports (check.cpp)
// ---------------------------------------------------------------------------

// Check the built-in positions up to max_depth (--suite). Returns 0 if all pass.
int run_suite(int max_depth);

// Time all built-in positions at one depth (--bench). Returns 0 if counts pass.
int run_bench(int depth);

// Check every position in a file against its listed counts (-F). Returns 0 if all pass.
int run_file(const std::string& path, int max_depth);

}  // namespace perft
