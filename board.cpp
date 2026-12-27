// Board setup: leaper and line tables, Zobrist keys, sliding attack tables
// (magic, PEXT or Hyperbola Quintessence masks), FEN parsing, the position hash and unmake.

#include "perft.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>
#include <span>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace perft {

namespace {

#ifndef USE_HQ
// Total table sizes: sum of 2^bits over all squares (rook 102400, bishop 5248).
constexpr std::size_t ROOK_TABLE_SIZE = 102400;
constexpr std::size_t BISHOP_TABLE_SIZE = 5248;

std::array<u64, ROOK_TABLE_SIZE> rook_table{};
std::array<u64, BISHOP_TABLE_SIZE> bishop_table{};
#endif

using Dirs = std::array<std::array<int, 2>, 4>;

constexpr Dirs ROOK_DIRS{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}};
constexpr Dirs BISHOP_DIRS{{{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};

constexpr int sgn(int x) { return (x > 0) - (x < 0); }

void init_leapers() {
    constexpr std::array<std::array<int, 2>, 8> KN{{{1, 2}, {2, 1}, {2, -1}, {1, -2},
                                                    {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}}};
    constexpr std::array<std::array<int, 2>, 8> KG{{{1, 0}, {1, 1}, {0, 1}, {-1, 1},
                                                    {-1, 0}, {-1, -1}, {0, -1}, {1, -1}}};

    for (int s = 0; s < 64; s++) {
        const int f = file_of(s), r = rank_of(s);
        for (int i = 0; i < 8; i++) {
            const int nf = f + KN[i][0], nr = r + KN[i][1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) knight_att[s] |= bit(square(nf, nr));
            const int kf = f + KG[i][0], kr = r + KG[i][1];
            if (kf >= 0 && kf < 8 && kr >= 0 && kr < 8) king_att[s] |= bit(square(kf, kr));
        }
        for (int d = -1; d <= 1; d += 2) {
            const int pf = f + d;
            if (pf < 0 || pf > 7) continue;
            if (r < 7) pawn_att[WHITE][s] |= bit(square(pf, r + 1));
            if (r > 0) pawn_att[BLACK][s] |= bit(square(pf, r - 1));
        }
    }
}

void init_lines() {
    for (int a = 0; a < 64; a++) {
        for (int b = 0; b < 64; b++) {
            if (a == b) continue;
            const int df = file_of(b) - file_of(a), dr = rank_of(b) - rank_of(a);
            if (!(df == 0 || dr == 0 || std::abs(df) == std::abs(dr))) continue;

            const int sf = sgn(df), sr = sgn(dr);
            u64 btw = 0;
            for (int f = file_of(a) + sf, r = rank_of(a) + sr;
                 f != file_of(b) || r != rank_of(b); f += sf, r += sr)
                btw |= bit(square(f, r));
            between[a][b] = btw;

            u64 line = bit(a) | bit(b);
            for (int f = file_of(a) + sf, r = rank_of(a) + sr;
                 f >= 0 && f < 8 && r >= 0 && r < 8; f += sf, r += sr)
                line |= bit(square(f, r));
            for (int f = file_of(a) - sf, r = rank_of(a) - sr;
                 f >= 0 && f < 8 && r >= 0 && r < 8; f -= sf, r -= sr)
                line |= bit(square(f, r));
            line_through[a][b] = line;
            for (int f = file_of(b) + sf, r = rank_of(b) + sr;
                 f >= 0 && f < 8 && r >= 0 && r < 8; f += sf, r += sr)
                beyond[a][b] |= bit(square(f, r));
        }
    }
}

// Attacks found by walking each ray up to and including the first blocker.
u64 ray_attacks(int sq, u64 occ, const Dirs& dirs) {
    u64 a = 0;
    for (const auto& d : dirs) {
        int f = file_of(sq) + d[0], r = rank_of(sq) + d[1];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            const u64 b = bit(square(f, r));
            a |= b;
            if (occ & b) break;
            f += d[0];
            r += d[1];
        }
    }
    return a;
}

// Squares that can block a ray: every square of each ray except its last (edge) square.
[[maybe_unused]] u64 relevant_mask(int sq, const Dirs& dirs) {
    u64 m = 0;
    for (const auto& d : dirs) {
        int f = file_of(sq) + d[0], r = rank_of(sq) + d[1];
        while (f + d[0] >= 0 && f + d[0] < 8 && r + d[1] >= 0 && r + d[1] < 8) {
            m |= bit(square(f, r));
            f += d[0];
            r += d[1];
        }
    }
    return m;
}

#ifdef MAGIC_SEARCH
// Magic search. Not compiled by default: it is only needed to regenerate the
// ROOK_MAGICS and BISHOP_MAGICS constants below, which the normal build embeds.
// Nothing calls it: to use it, add a call that prints the magics found.
//
// Find a magic for every square of one piece type, filling `table` from `used`
// onwards. Candidates are random sparse numbers; a magic is accepted when all
// subsets of the mask hash to slots that either are empty or hold the same
// attack set. Returns the number of table entries used, or 0 on overflow.
[[maybe_unused]] std::size_t find_magics(std::array<Magic, 64>& mg, std::span<u64> table, const Dirs& dirs,
                        u64& rng) {
    static std::array<u64, 4096> occs{}, atts{}, vals{};
    static std::array<std::uint32_t, 4096> stamp{};
    std::uint32_t epoch = 0;
    std::size_t used = 0;

    for (int sq = 0; sq < 64; sq++) {
        const u64 mask = relevant_mask(sq, dirs);
        const int bits = std::popcount(mask);
        const std::size_t n = std::size_t{1} << bits;

        int cnt = 0;
        u64 occ = 0;
        do {                                    // enumerate subsets (Carry-Rippler)
            occs[cnt] = occ;
            atts[cnt] = ray_attacks(sq, occ, dirs);
            cnt++;
            occ = (occ - mask) & mask;
        } while (occ);

        if (used + n > table.size()) return 0;

        u64 magic;
        for (;;) {
            magic = splitmix64(rng) & splitmix64(rng) & splitmix64(rng);   // sparse
            if (std::popcount((mask * magic) & 0xFF00000000000000ULL) < 6) continue;

            epoch++;
            bool ok = true;
            for (int i = 0; i < cnt && ok; i++) {
                const u64 idx = ((occs[i] & mask) * magic) >> (64 - bits);
                if (stamp[idx] != epoch) {
                    stamp[idx] = epoch;
                    vals[idx] = atts[i];
                } else if (vals[idx] != atts[i]) {
                    ok = false;
                }
            }
            if (ok) break;
        }

        mg[sq].mask = mask;
        mg[sq].magic = magic;
        mg[sq].shift = 64 - bits;
        mg[sq].attacks = table.data() + used;
        for (int i = 0; i < cnt; i++)
            table[used + ((occs[i] & mask) * magic >> (64 - bits))] = atts[i];
        used += n;
    }
    return used;
}
#endif

#if defined(USE_HQ)
// Both directions of the line through sq with step (df, dr), sq itself excluded.
u64 line_mask(int sq, int df, int dr) {
    u64 m = 0;
    for (int s = -1; s <= 1; s += 2)
        for (int f = file_of(sq) + s * df, r = rank_of(sq) + s * dr;
             f >= 0 && f < 8 && r >= 0 && r < 8; f += s * df, r += s * dr)
            m |= bit(square(f, r));
    return m;
}

// Hyperbola Quintessence needs only the line masks and the first-rank table.
void init_magics() {
    for (int sq = 0; sq < 64; sq++) {
        hq_mask[sq].file = line_mask(sq, 0, 1);
        hq_mask[sq].diag = line_mask(sq, 1, 1);
        hq_mask[sq].anti = line_mask(sq, 1, -1);
    }
    for (int f = 0; f < 8; f++)
        for (u64 inner = 0; inner < 64; inner++)
            rank_attacks[f][inner] =
                static_cast<std::uint8_t>(ray_attacks(square(f, 0), inner << 1, ROOK_DIRS) & 0xFF);
}
#elif !defined(USE_PEXT)
constexpr std::array<u64, 64> ROOK_MAGICS = {
    0x8900104080002100ULL,     0x0940004010002008ULL,
    0x0600118088c02200ULL,     0x8100040822100100ULL,
    0x1001008008104020ULL,     0x4700040002082100ULL,
    0x8400082081040250ULL,     0x0a00004081002204ULL,
    0x0014800640002081ULL,     0x10d0400050002000ULL,
    0x0041802001100080ULL,     0x0090800800801001ULL,
    0xa804800800040082ULL,     0x0106001002000408ULL,
    0x100200b200480104ULL,     0x0a008001e8800300ULL,
    0xa088208000904000ULL,     0x0060404010002000ULL,
    0x0040820040220013ULL,     0x0208008010008008ULL,
    0x0008004004020040ULL,     0x2028808002000400ULL,
    0x24202c000a101108ULL,     0x0000020018408504ULL,
    0x000040048008802aULL,     0x0400500040002000ULL,
    0xac00200080801000ULL,     0x0240100080800800ULL,
    0x0102001200092004ULL,     0x0022002280040080ULL,
    0x0040021400211048ULL,     0x0000440200008041ULL,
    0x0010304000800080ULL,     0x0000400090802000ULL,
    0x2010040800202000ULL,     0x9400800804801000ULL,
    0x0401010511000800ULL,     0xca50800400800201ULL,
    0x0000314294001008ULL,     0x0109008102000044ULL,
    0x008000402000c000ULL,     0x0440100028002000ULL,
    0x0200200041010010ULL,     0x0080080010008080ULL,
    0x80800a00921a0020ULL,     0x0480044010080120ULL,
    0x0040011258040090ULL,     0x0120840040a20001ULL,
    0x0001002080004100ULL,     0x0004400920008880ULL,
    0x4802802000100280ULL,     0x0900100008008080ULL,
    0x8014080005001100ULL,     0x0802000280040080ULL,
    0x2030102108028400ULL,     0x014100008a104100ULL,
    0x0003044092002082ULL,     0x8202004080210012ULL,
    0x081450c200810822ULL,     0x832010406a000aa2ULL,
    0x0502001104200802ULL,     0x0031000400021829ULL,
    0x0002004820810402ULL,     0x8004088020440102ULL,
};

constexpr std::array<u64, 64> BISHOP_MAGICS = {
    0x8008080810a02200ULL,     0x2010610208820800ULL,
    0x8010010049100245ULL,     0x08c4404082000800ULL,
    0x88020210a4000000ULL,     0x0019100210000200ULL,
    0x0081080804040880ULL,     0x9088220804040302ULL,
    0x8425101110210040ULL,     0x4020902c08046140ULL,
    0x0800900122002004ULL,     0x2000020a06002001ULL,
    0x1c400c50c0000a49ULL,     0x020046030c604021ULL,
    0x090a0400c4104814ULL,     0x00008108a0900808ULL,
    0xc088004050012210ULL,     0x8021000248010d10ULL,
    0x0202021048004102ULL,     0x2008008082004002ULL,
    0x0401010490400400ULL,     0x0480804c10040100ULL,
    0x0002028101312080ULL,     0x09020d2044440408ULL,
    0x04020b01c0084800ULL,     0x0090100008010120ULL,
    0x0204300828104040ULL,     0x188c004010090140ULL,
    0x2444040080410041ULL,     0x0004010844100202ULL,
    0xa0220092040c0100ULL,     0x1c01104200240400ULL,
    0x00322004a0101100ULL,     0x0808110405910400ULL,
    0x0004022400120400ULL,     0x0101400820020200ULL,
    0x001b080200006200ULL,     0x800c140021441000ULL,
    0x0424042400805104ULL,     0x0820808480810400ULL,
    0x0800823040101030ULL,     0x1304420ea0001000ULL,
    0x40000a0082009000ULL,     0x8845982018000100ULL,
    0x004a202009065481ULL,     0x0044101040400200ULL,
    0x0102180840822b08ULL,     0x1082042400810020ULL,
    0x0002009008080820ULL,     0x0102038404038004ULL,
    0x0818004404441180ULL,     0x0488100210440100ULL,
    0x2000022002442440ULL,     0x3082920408082008ULL,
    0x00a0021041010800ULL,     0x0008081830802000ULL,
    0x0501008850080420ULL,     0x0000020a01040340ULL,
    0x0040044820841000ULL,     0x028041400104090aULL,
    0x0040110040050908ULL,     0x8870282020824080ULL,
    0xc008040882781202ULL,     0x0820024082240042ULL,
};

// Fill one piece type's attack tables from known magics (no search at startup).
void fill_magics(std::array<Magic, 64>& mg, std::span<u64> table, const Dirs& dirs,
                 const std::array<u64, 64>& magics) {
    std::size_t used = 0;
    for (int sq = 0; sq < 64; sq++) {
        const u64 mask = relevant_mask(sq, dirs);
        const int shift = 64 - std::popcount(mask);
        mg[sq].mask = mask;
        mg[sq].magic = magics[sq];
        mg[sq].shift = shift;
        mg[sq].attacks = table.data() + used;
        u64 occ = 0;
        do {                                    // every subset of the mask
            table[used + ((occ & mask) * magics[sq] >> shift)] = ray_attacks(sq, occ, dirs);
            occ = (occ - mask) & mask;
        } while (occ);
        used += std::size_t{1} << (64 - shift);
    }
}

void init_magics() {
    fill_magics(rook_magic, rook_table, ROOK_DIRS, ROOK_MAGICS);
    fill_magics(bishop_magic, bishop_table, BISHOP_DIRS, BISHOP_MAGICS);
}

#if defined(RUNTIME_DISPATCH)
// Software PEXT used once during startup table initialization so board.cpp
// does not need BMI2 instructions in a portable multi-ISA binary.
constexpr u64 pext_soft(u64 val, u64 mask) {
    u64 res = 0, out = 1;
    for (u64 m = mask; m; m &= m - 1, out <<= 1)
        if (val & (m & -m)) res |= out;
    return res;
}

void fill_pext(std::array<PextMagic, 64>& mg, std::span<u64> table, const Dirs& dirs) {
    std::size_t used = 0;
    for (int sq = 0; sq < 64; sq++) {
        const u64 mask = relevant_mask(sq, dirs);
        mg[sq].mask = mask;
        mg[sq].attacks = table.data() + used;
        u64 occ = 0;
        do {
            table[used + pext_soft(occ, mask)] = ray_attacks(sq, occ, dirs);
            occ = (occ - mask) & mask;
        } while (occ);
        used += std::size_t{1} << std::popcount(mask);
    }
}
#endif
#else
// PEXT variant: the table index is the occupancy bits under the mask, gathered
// into the low bits by _pext_u64. Each square still gets 2^popcount(mask)
// entries, so the table layout and sizes match the magic build.
void fill_pext(std::array<PextMagic, 64>& mg, std::span<u64> table, const Dirs& dirs) {
    std::size_t used = 0;
    for (int sq = 0; sq < 64; sq++) {
        const u64 mask = relevant_mask(sq, dirs);
        mg[sq].mask = mask;
        mg[sq].attacks = table.data() + used;
        u64 occ = 0;
        do {                                    // every subset of the mask
            table[used + _pext_u64(occ, mask)] = ray_attacks(sq, occ, dirs);
            occ = (occ - mask) & mask;
        } while (occ);
        used += std::size_t{1} << std::popcount(mask);
    }
}

void init_magics() {
    fill_pext(rook_pext, rook_table, ROOK_DIRS);
    fill_pext(bishop_pext, bishop_table, BISHOP_DIRS);
}
#endif

#if defined(__linux__)
constexpr std::size_t HUGE_PAGE = std::size_t{2} << 20;
#endif

template <class T>
T* table_alloc(std::size_t bytes) {
#if defined(__linux__)
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    if (bytes >= HUGE_PAGE) madvise(p, bytes, MADV_HUGEPAGE);
    // Pre-fault pages after MADV_HUGEPAGE so multi-threaded searches do not
    // serialize on kernel mmap_lock page faults during timed runs.
    auto* raw = static_cast<volatile char*>(p);
    for (std::size_t off = 0; off < bytes; off += 4096) raw[off] = 0;
    return static_cast<T*>(p);
#else
    void* p = ::operator new(bytes, std::align_val_t{64}, std::nothrow);
    if (p) std::memset(p, 0, bytes);
    return static_cast<T*>(p);
#endif
}

void table_free(void* p, std::size_t bytes) {
#if defined(__linux__)
    munmap(p, bytes);
#else
    (void)bytes;
    ::operator delete(p, std::align_val_t{64});
#endif
}

}  // namespace

bool hash_init(std::size_t mb) {
    hash_free();
    if (mb == 0) return true;

    const std::size_t bytes = mb << 20;
    const std::size_t n2 = std::max<std::size_t>(1, bytes / 100 * TT2_SHARE / sizeof(Bucket2));
    const std::size_t n1 = std::max<std::size_t>(1, (bytes - n2 * sizeof(Bucket2)) / sizeof(Bucket));
    htable = table_alloc<Bucket>(n1 * sizeof(Bucket));
    htable2 = table_alloc<Bucket2>(n2 * sizeof(Bucket2));
    hbuckets = n1;
    hbuckets2 = n2;
    if (!htable || !htable2) {
        hash_free();
        return false;
    }
    return true;
}

void hash_clear() {
    if (htable) std::memset(static_cast<void*>(htable), 0, hbuckets * sizeof(Bucket));
    if (htable2) std::memset(static_cast<void*>(htable2), 0, hbuckets2 * sizeof(Bucket2));
}

void hash_free() {
    if (htable) table_free(htable, hbuckets * sizeof(Bucket));
    if (htable2) table_free(htable2, hbuckets2 * sizeof(Bucket2));
    htable = nullptr;
    htable2 = nullptr;
    hbuckets = 0;
    hbuckets2 = 0;
}

double now() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void init_tables() {
    u64 seed = 0x0123456789ABCDEFULL;

    castle_mask.fill(0x0F);
    castle_mask[square(0, 0)] &= ~CR_WQ;                 // a1 rook
    castle_mask[square(4, 0)] &= ~(CR_WK | CR_WQ);       // e1 king
    castle_mask[square(7, 0)] &= ~CR_WK;                 // h1 rook
    castle_mask[square(0, 7)] &= ~CR_BQ;                 // a8 rook
    castle_mask[square(4, 7)] &= ~(CR_BK | CR_BQ);       // e8 king
    castle_mask[square(7, 7)] &= ~CR_BK;                 // h8 rook

    for (auto& row : zob_piece)
        for (auto& z : row) z = splitmix64(seed);
    zob_piece[EMPTY].fill(0);   // allows branchless k ^= zob_piece[cap][to]
    for (auto& z : zob_castle) z = splitmix64(seed);
    for (auto& z : zob_ep) z = splitmix64(seed);
    zob_side = splitmix64(seed);

    init_leapers();
    init_lines();
#if defined(RUNTIME_DISPATCH)
    if (active_isa_uses_pext()) {
        fill_pext(rook_pext, rook_table, ROOK_DIRS);
        fill_pext(bishop_pext, bishop_table, BISHOP_DIRS);
    } else {
        init_magics();
    }
#else
    init_magics();
#endif
    for (int s = 0; s < 64; s++) {
        rook_ray[s] = ray_attacks(s, 0, ROOK_DIRS);
        bishop_ray[s] = ray_attacks(s, 0, BISHOP_DIRS);
    }
    for (int k = 0; k < 64; k++) {
        u64 ring = king_att[k];
        if (k == square(4, 0)) ring |= bit(square(2, 0)) | bit(square(6, 0));
        if (k == square(4, 7)) ring |= bit(square(2, 7)) | bit(square(6, 7));
        for (u64 r = ring; r; r &= r - 1) {
            const int sq = std::countr_zero(r);
            zone_knight[k] |= knight_att[sq];
            zone_bishop[k] |= bishop_ray[sq];
            zone_rook[k] |= rook_ray[sq];
        }
    }
}

u64 hash_full(const Pos& p) {
    u64 k = 0;
    for (int sq = 0; sq < 64; sq++)
        if (p.board[sq]) k ^= zob_piece[p.board[sq]][sq];
    k ^= zob_castle[p.castle];
    if (p.ep != NO_EP) k ^= zob_ep[p.ep];
    if (p.side == BLACK) k ^= zob_side;
    return k;
}

void unmake_move(Pos& p, Move m, const Undo& u) {
    const int from = from_sq(m), to = to_sq(m);
    const int side = p.side ^ 1, opp = side ^ 1;        // side = colour that moved
    const int moved = u.moved, captured = u.captured;
    const int newpc = p.board[to];                      // promoted or original piece
    const u64 bf = bit(from), bt = bit(to);

    p.side = side;
    p.pieces[side][piece_type(newpc)] ^= bt;
    p.pieces[side][piece_type(moved)] ^= bf;
    p.occ[side] ^= bf | bt;
    p.all ^= bf;                                        // from becomes occupied
    p.all ^= bt;                                        // to is cleared; refilled below if captured
    p.board[to] = EMPTY;
    p.board[from] = static_cast<std::uint8_t>(moved);

    if (captured) {
        p.pieces[opp][piece_type(captured)] ^= bt;
        p.occ[opp] ^= bt;
        p.all ^= bt;
        p.board[to] = static_cast<std::uint8_t>(captured);
    }

    if (piece_type(moved) == KING) {
        p.ksq[side] = from;
        if (std::abs(to - from) == 2) {
            const int rf = (to > from) ? from + 3 : from - 4;
            const int rt = (to > from) ? from + 1 : from - 1;
            move_piece_bits(p, side, ROOK, rt, rf);
        }
    } else if (piece_type(moved) == PAWN && to == u.ep && file_of(from) != file_of(to) &&
               captured == EMPTY) {
        const int cs = to + (side == WHITE ? -8 : 8);
        p.pieces[opp][PAWN] ^= bit(cs);
        p.occ[opp] ^= bit(cs);
        p.all ^= bit(cs);
        p.board[cs] = static_cast<std::uint8_t>(make_piece(PAWN, opp));
    }

    p.castle = u.castle;
    p.ep = u.ep;
    p.key = u.key;
}

bool parse_fen(Pos& p, std::string_view fen) {
    // Reads past the end give '\0', so the scanner below mirrors the C-string logic.
    auto at = [&](std::size_t i) -> char { return i < fen.size() ? fen[i] : '\0'; };

    p = Pos{};
    p.ep = NO_EP;
    p.ksq = {NO_EP, NO_EP};

    std::size_t i = 0;
    int r = 7, f = 0;

    for (; at(i) && at(i) != ' '; i++) {
        const char c = at(i);
        if (c == '/') {
            if (f != 8 || r == 0) return false;
            r--;
            f = 0;
        } else if (c >= '1' && c <= '8') {
            f += c - '0';
            if (f > 8) return false;
        } else {
            const char lc = (c >= 'A' && c <= 'Z') ? static_cast<char>(c | 0x20) : c;
            const auto kind = std::string_view{"pnbrqk"}.find(lc);
            if (kind == std::string_view::npos || f > 7) return false;
            const int type = static_cast<int>(kind) + 1;
            const int color = (c >= 'a' && c <= 'z') ? BLACK : WHITE;
            if (type == PAWN && (r == 0 || r == 7)) return false;
            if (type == KING) {
                if (p.ksq[color] != NO_EP) return false;   // duplicate king
                p.ksq[color] = square(f, r);
            }
            put_raw(p, square(f, r), make_piece(type, color));
            f++;
        }
    }
    if (r != 0 || f != 8) return false;
    if (at(i) != ' ') return false;
    i++;

    if (at(i) == 'w') p.side = WHITE;
    else if (at(i) == 'b') p.side = BLACK;
    else return false;
    i++;

    while (at(i) == ' ') i++;
    if (at(i) == '-') {
        i++;
    } else {
        for (; at(i) && at(i) != ' '; i++) {
            switch (at(i)) {
            case 'K': p.castle |= CR_WK; break;
            case 'Q': p.castle |= CR_WQ; break;
            case 'k': p.castle |= CR_BK; break;
            case 'q': p.castle |= CR_BQ; break;
            default: return false;
            }
        }
    }

    while (at(i) == ' ') i++;
    if (at(i) == '-') {
        p.ep = NO_EP;
    } else if (at(i) >= 'a' && at(i) <= 'h' && at(i + 1) >= '1' && at(i + 1) <= '8') {
        p.ep = square(at(i) - 'a', at(i + 1) - '1');
    } else {
        return false;
    }

    if (p.ksq[WHITE] == NO_EP || p.ksq[BLACK] == NO_EP) return false;

    // Drop an en-passant square that no pawn of the side to move can capture on.
    if (p.ep != NO_EP && !(pawn_att[p.side ^ 1][p.ep] & p.pieces[p.side][PAWN])) p.ep = NO_EP;

    p.key = hash_full(p);
    return true;
}

}  // namespace perft
