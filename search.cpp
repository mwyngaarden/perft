// Node counting: the transposition table, single-threaded perft with bulk
// counting and leaf shortcuts, the multi-threaded split, and divide.

#include "perft.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <new>
#include <numeric>
#include <string>
#include <system_error>
#include <thread>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace perft {

// ---------------------------------------------------------------------------
// Transposition table
// ---------------------------------------------------------------------------

namespace {

// Large tables are backed by 2 MiB pages where the OS offers them: a probe is
// a random access, and with 4 KiB pages nearly every probe also misses the TLB.
#if defined(__linux__)
constexpr std::size_t HUGE_PAGE = std::size_t{2} << 20;
#endif

template <class T>
T* table_alloc(std::size_t bytes) {
#if defined(__linux__)
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    if (bytes >= HUGE_PAGE) madvise(p, bytes, MADV_HUGEPAGE);
    return static_cast<T*>(p);   // mmap memory is already zeroed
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

// ---------------------------------------------------------------------------
// Single-threaded perft
// ---------------------------------------------------------------------------

namespace {

// Legal replies after move m, counted without full make/unmake (no mailbox
// writes and no Zobrist hashing). Handles every legal move including castling,
// promotions and en passant. Flattened so count_legal_t is inlined here.
template <int Us>
[[gnu::flatten]] u64 count_after_quick(Pos& p, Move m) {
    constexpr int side = Us, opp = Us ^ 1;
    const int from = from_sq(m), to = to_sq(m);
    const int pc = p.board[from], type = piece_type(pc), cap = p.board[to];
    const int dist = std::abs(to - from);
    const u64 bf = bit(from), bt = bit(to);
    const int old_castle = p.castle, old_ep = p.ep, old_ksq = p.ksq[side];

    int dst_type = type;
    int ep_cs = -1;
    int rf = -1, rt = -1;

    if (type == PAWN) {
        if (rank_of(to) == (side == WHITE ? 7 : 0)) [[unlikely]] {
            dst_type = promo_index(m) + KNIGHT;
        } else if (to == old_ep && cap == EMPTY && file_of(from) != file_of(to)) [[unlikely]] {
            ep_cs = to + (side == WHITE ? -8 : 8);
            const u64 bcs = bit(ep_cs);
            p.pieces[opp][PAWN] ^= bcs;
            p.occ[opp] ^= bcs;
            p.all ^= bcs;
        }
    } else if (type == KING) {
        p.ksq[side] = to;
        if (dist == 2) [[unlikely]] {
            rf = (to > from) ? from + 3 : from - 4;
            rt = (to > from) ? from + 1 : from - 1;
            const u64 rfb = bit(rf) | bit(rt);
            p.pieces[side][ROOK] ^= rfb;
            p.occ[side] ^= rfb;
            p.all ^= rfb;
        }
    }

    p.pieces[side][type] ^= bf;
    p.pieces[side][dst_type] ^= bt;
    p.occ[side] ^= bf | bt;
    p.all ^= bf;
    if (cap) {
        p.pieces[opp][piece_type(cap)] ^= bt;
        p.occ[opp] ^= bt;                               // all keeps the bit for our arrival
    } else {
        p.all ^= bt;
    }
    p.castle = old_castle & castle_mask[from] & castle_mask[to];
    p.ep = NO_EP;
    if (type == PAWN && dist == 16 && (pawn_att[side][(from + to) >> 1] & p.pieces[opp][PAWN]))
        p.ep = (from + to) >> 1;
    p.side = opp;

    const u64 nodes = static_cast<u64>(count_legal_t<opp>(p));

    // Undo: every change above is an XOR toggle or a saved scalar.
    p.side = side;
    p.ep = old_ep;
    p.castle = old_castle;
    p.ksq[side] = old_ksq;
    p.pieces[side][dst_type] ^= bt;
    p.pieces[side][type] ^= bf;
    p.occ[side] ^= bf | bt;
    p.all ^= bf;
    if (cap) {
        p.pieces[opp][piece_type(cap)] ^= bt;
        p.occ[opp] ^= bt;
    } else {
        p.all ^= bt;
    }
    if (rf >= 0) [[unlikely]] {
        const u64 rfb = bit(rf) | bit(rt);
        p.pieces[side][ROOK] ^= rfb;
        p.occ[side] ^= rfb;
        p.all ^= rfb;
    } else if (ep_cs >= 0) [[unlikely]] {
        const u64 bcs = bit(ep_cs);
        p.pieces[opp][PAWN] ^= bcs;
        p.occ[opp] ^= bcs;
        p.all ^= bcs;
    }
    return nodes;
}

// Null-move counting at depth 2 (the idea is from MPerft and chessbit).
//
// Count the opponent's replies once on the "null" board (same position, the
// opponent to move, no en-passant square). A move of ours that cannot change
// the opponent's legal move set then contributes exactly that count, with no
// make and no leaf count. Everything else goes through count_after_quick or
// the full make.
//
// A move f->t is harmless when it is quiet (no capture, promotion, castling,
// en passant, or double push that gives the opponent an en-passant capture),
// and neither f nor t lies in the "bad" set for the moving piece type:
//   - squares the opponent's sliders attack (filling t cuts a ray, vacating f
//     extends one), its pawn capture squares (a capture appears or vanishes)
//     and the squares in front of its pawns (a push is blocked or unblocked);
//     these only change mobility and are settled by deltas, see below;
//   - the opponent king's ring (its square, the neighbours not held by its
//     own pieces and, with an unblocked castling right, the castling path):
//     a square there changes occupancy or which of our pieces stand next to it;
//   - squares between one of our sliders and a ring square it is aligned with
//     (a block or a discovered attack, check or pin);
//   - for a moving slider: squares on its own kind of line to a ring square,
//     with x-ray through one enemy piece from the king square (it starts or
//     stops attacking near the king, or pinning);
//   - for knights, pawns and kings: squares from which that piece type attacks
//     a ring square (it starts or stops attacking near the king).
// Squares an enemy knight attacks need no test: a quiet move there turns one
// of its quiet moves into a capture, or back, and the count stays.
//
// The side to move must not be in check: on the null board the opponent
// could then take our king, a move no legal child allows.
//
// Deltas: the first group of bad squares only changes how far the opponent's
// pawns and sliders can move. A quiet move that avoids every other group
// (NullInfo::soft) changes the reply count by exactly the change in the
// moves of the unpinned pawns and of the sliders whose rays reach f or t
// (null_delta). Pinned pawns' squares stay in soft; a pinned slider is
// recounted along its pin line, since a move away from the king cannot
// change the pin. Captures that avoid soft, and whose target avoids
// NullInfo::cap_bad, are settled the same way by null_capture_delta.
//
// The generator splits each delta into leaving f (null_vacate, once per piece)
// and arriving on t (null_arrive*, once for all moves), falling back to the
// joint functions where the two interact. A queen, rook or bishop move that
// also changes which squares the enemy king can step or castle to, without
// check or pin, is settled by recounting just the king's moves (settle_king).

template <int Us>
[[gnu::always_inline]] inline void null_info(const Pos& p, NullInfo& ni) {
    constexpr int side = Us, opp = Us ^ 1;
    const u64 occ = p.all, ours = p.occ[side], theirs = p.occ[opp];
    const auto& my = p.pieces[side];
    const auto& en = p.pieces[opp];
    const int K = p.ksq[opp];
    const u64 occ_nk = occ ^ bit(K);
    const u64 myBQ = my[BISHOP] | my[QUEEN], myRQ = my[ROOK] | my[QUEEN];

    // Enemy pieces pinned by our sliders (opp cannot be in check on a legal board).
    u64 epinned = 0;
    for (u64 sn = (myBQ & bishop_ray[K]) | (myRQ & rook_ray[K]); sn; sn &= sn - 1) {
        const u64 btw = between[K][std::countr_zero(sn)] & occ;
        if (btw && !(btw & (btw - 1))) epinned |= btw & theirs;
    }

    // King ring: the king square and the neighbours the king could step to or
    // capture on, plus unblocked castling squares.
    constexpr int obase = (opp == WHITE) ? 0 : 56;
    const int orights = p.castle & (opp == WHITE ? (CR_WK | CR_WQ) : (CR_BK | CR_BQ));
    u64 ring = (king_att[K] & ~theirs) | bit(K);
    u64 ring_occ = 0;
    if (orights) {
        if ((orights & (opp == WHITE ? CR_WK : CR_BK)) && !(theirs & (u64{0x60} << obase)))
            ring |= u64{0x60} << obase;
        if ((orights & (opp == WHITE ? CR_WQ : CR_BQ)) && !(theirs & (u64{0x0E} << obase))) {
            ring |= u64{0x0C} << obase;
            ring_occ |= u64{0x02} << obase;
        }
    }
    const u64 ring_nk = ring ^ bit(K);

    // Our attacks near the enemy king (with K lifted), tracking >=1 and >=2 attackers.
    // Skipped completely when ring_nk == 0 (opp king boxed in with no castling path).
    u64 att1 = 0, att2 = 0, king_safe = 0, ck_mask = 0, cq_mask = 0;
    int cnt = 0;
    if (ring_nk) {
        att1 = king_att[p.ksq[side]];
        auto add_att = [&](u64 a) {
            att2 |= att1 & a;
            att1 |= a;
        };
        const u64 my_pw = my[PAWN];
        if constexpr (side == WHITE) {
            add_att((my_pw & ~FILE_A_BB) << 7);
            add_att((my_pw & ~FILE_H_BB) << 9);
        } else {
            add_att((my_pw & ~FILE_A_BB) >> 9);
            add_att((my_pw & ~FILE_H_BB) >> 7);
        }
        for (u64 bb = my[KNIGHT] & zone_knight[K]; bb; bb &= bb - 1) add_att(knight_att[std::countr_zero(bb)]);
        // opp is not in check, so occ_nk == occ for all of our sliders.
        for (u64 bb = myRQ & zone_rook[K]; bb; bb &= bb - 1) add_att(rook_att(std::countr_zero(bb), occ));
        for (u64 bb = myBQ & zone_bishop[K]; bb; bb &= bb - 1) add_att(bishop_att(std::countr_zero(bb), occ));

        king_safe = king_att[K] & ~theirs & ~att1;
        cnt = std::popcount(king_safe);
        if (orights && K == obase + 4) {
            if ((orights & (opp == WHITE ? CR_WK : CR_BK)) && !(occ & (u64{0x60} << obase)) &&
                (en[ROOK] & bit(obase + 7)) && !(att1 & (u64{0x60} << obase))) {
                cnt++;
                ck_mask = u64{0x60} << obase;
            }
            if ((orights & (opp == WHITE ? CR_WQ : CR_BQ)) && !(occ & (u64{0x0E} << obase)) &&
                (en[ROOK] & bit(obase)) && !(att1 & (u64{0x0C} << obase))) {
                cnt++;
                cq_mask = u64{0x0C} << obase;
            }
        }
    }
    ni.king_att1 = att1;
    ni.king_att2 = att2;
    ni.king_safe = king_safe;
    ni.castle_k_mask = ck_mask;
    ni.castle_q_mask = cq_mask;
    ni.king_base = cnt;

    // Opponent's unpinned knights.
    const u64 ukn = en[KNIGHT] & ~epinned;
    ni.knights = ukn;
    for (u64 bb = ukn; bb; bb &= bb - 1) cnt += std::popcount(knight_att[std::countr_zero(bb)] & ~theirs);

    // Enemy slider reach, one entry per ray kind (a queen has two): bishop rays
    // [0..nb_rays), rook rays [nb_rays..nrays).
    u64 bray_sq = 0, rray_sq = 0;
    int nr = 0;
    for (u64 bb = en[BISHOP] | en[QUEEN]; bb; bb &= bb - 1) {
        const int sq = std::countr_zero(bb);
        const u64 att = bishop_att(sq, occ);
        const u64 line = (epinned & bit(sq)) ? line_through[K][sq] : ~u64{0};
        const u64 mask = ~theirs & line;
        const int c = std::popcount(att & mask);
        bray_sq |= att;
        cnt += c;
        ni.ray[nr++] = {att, mask, line, static_cast<std::uint8_t>(sq), false, static_cast<std::uint8_t>(c)};
    }
    ni.nb_rays = nr;
    for (u64 bb = en[ROOK] | en[QUEEN]; bb; bb &= bb - 1) {
        const int sq = std::countr_zero(bb);
        const u64 att = rook_att(sq, occ);
        const u64 line = (epinned & bit(sq)) ? line_through[K][sq] : ~u64{0};
        const u64 mask = ~theirs & line;
        const int c = std::popcount(att & mask);
        rray_sq |= att;
        cnt += c;
        ni.ray[nr++] = {att, mask, line, static_cast<std::uint8_t>(sq), true, static_cast<std::uint8_t>(c)};
    }
    const u64 occ_bad = bray_sq | rray_sq;
    ni.nrays = nr;
    ni.bray_sq = bray_sq;
    ni.rray_sq = rray_sq;
    ni.ray_sq = occ_bad;
    ni.their = theirs;
    ni.bsliders = en[BISHOP] | en[QUEEN];
    ni.rsliders = en[ROOK] | en[QUEEN];

    // Captures are never settled next to the king (it could take back), on a
    // pinned piece, or on a corner rook that still carries a castling right.
    ni.cap_bad = king_att[K] | epinned;
    if (orights) {
        if (orights & (opp == WHITE ? CR_WK : CR_BK)) ni.cap_bad |= bit(obase + 7);
        if (orights & (opp == WHITE ? CR_WQ : CR_BQ)) ni.cap_bad |= bit(obase);
    }

    // Opponent's unpinned pawns: moves, arrival info, and dependency squares in one pass.
    const u64 upawns = en[PAWN] & ~epinned;
    ni.upawns = upawns;
    u64 push1, one, two, pl, pr, last, free_sq;
    if constexpr (opp == WHITE) {
        push1 = upawns << 8;
        one = push1 & ~occ;
        const u64 push2 = (one & (RANK_1_BB << 16)) << 8;
        two = push2 & ~occ;
        pl = (upawns & ~FILE_A_BB) << 7;
        pr = (upawns & ~FILE_H_BB) << 9;
        last = RANK_1_BB << 56;
        free_sq = push1 | push2 | pl | pr;
        ni.pn = {pl, pr, one, two, two >> 8, last};
    } else {
        push1 = upawns >> 8;
        one = push1 & ~occ;
        const u64 push2 = (one & (RANK_1_BB << 40)) >> 8;
        two = push2 & ~occ;
        pl = (upawns & ~FILE_A_BB) >> 9;
        pr = (upawns & ~FILE_H_BB) >> 7;
        last = RANK_1_BB;
        free_sq = push1 | push2 | pl | pr;
        ni.pn = {pl, pr, one, two, two << 8, last};
    }
    ni.pawn_sq = free_sq;
    const u64 cl = pl & ours, cr = pr & ours;
    int pb = std::popcount(one | two) + std::popcount(cl) + std::popcount(cr);
    if ((one | cl | cr) & last) [[unlikely]]
        pb += 3 * (std::popcount(one & last) + std::popcount(cl & last) + std::popcount(cr & last));
    ni.pawn_base = pb;
    cnt += pb;

    // Opponent's pinned pawns (rare).
    u64 pin_sq = 0;
    if (const u64 ppw = en[PAWN] & epinned) [[unlikely]] {
        if constexpr (opp == WHITE) {
            const u64 p1 = ppw << 8;
            pin_sq = p1 | ((p1 & ~occ & (RANK_1_BB << 16)) << 8) | ((ppw & ~FILE_A_BB) << 7) | ((ppw & ~FILE_H_BB) << 9);
        } else {
            const u64 p1 = ppw >> 8;
            pin_sq = p1 | ((p1 & ~occ & (RANK_1_BB << 40)) >> 8) | ((ppw & ~FILE_A_BB) >> 9) | ((ppw & ~FILE_H_BB) >> 7);
        }
        constexpr int fwd = (opp == WHITE) ? 8 : -8;
        constexpr int srank = (opp == WHITE) ? 1 : 6;
        for (u64 bb = ppw; bb; bb &= bb - 1) {
            const int from = std::countr_zero(bb);
            const u64 line = line_through[K][from];
            const int to1 = from + fwd;
            if (line & bit(to1)) {
                if (!(occ & bit(to1))) {
                    cnt++;
                    if (rank_of(from) == srank && !(occ & bit(to1 + fwd))) cnt++;
                }
            } else {
                const u64 caps = pawn_att[opp][from] & ours & line;
                if (caps) cnt += (caps & last) ? 4 : 1;
            }
        }
    }
    ni.count = static_cast<u64>(cnt);

    // Set-wise pawn, king and knight dilations of ring (squares with >=2 attackers
    // cannot flip state on a single non-blocking move); slider rays only when needed.
    const u64 ring_soft = (ring_nk & ~att2) | bit(K);
    const u64 pa = (opp == WHITE) ? (((ring_soft & ~FILE_A_BB) << 7) | ((ring_soft & ~FILE_H_BB) << 9))
                                  : (((ring_soft & ~FILE_A_BB) >> 9) | ((ring_soft & ~FILE_H_BB) >> 7));
    u64 kg = ring_soft | ((ring_soft & ~FILE_A_BB) >> 1) | ((ring_soft & ~FILE_H_BB) << 1);
    kg |= (kg << 8) | (kg >> 8);
    u64 kn = 0;
    if (my[KNIGHT]) {
        const u64 l1 = (ring_soft >> 1) & ~FILE_H_BB;
        const u64 l2 = (ring_soft >> 2) & ~(FILE_H_BB | (FILE_H_BB >> 1));
        const u64 r1_s = (ring_soft << 1) & ~FILE_A_BB;
        const u64 r2_s = (ring_soft << 2) & ~(FILE_A_BB | (FILE_A_BB << 1));
        const u64 h1 = l1 | r1_s, h2 = l2 | r2_s;
        kn = (h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8);
    }

    u64 blines = 0, rlines = 0;
    ni.b1 = 0;
    ni.r1 = 0;
    ni.kb = 0;
    ni.kr = 0;
    ni.epinned = epinned;
    const u64 ring_nk_live = ring_nk & ~att2;
    if (myBQ) {
        const u64 b1 = bishop_att(K, occ);
        const u64 bx = b1 & theirs;
        ni.b1 = b1;
        ni.kb = bx ? (b1 | bishop_att(K, occ ^ bx)) : b1;
        blines = ni.kb;
        u64 rb = ring_nk_live;
        if (!my[QUEEN]) {
            constexpr u64 DARK_SQ = 0xAA55AA55AA55AA55ULL;
            if (!(my[BISHOP] & DARK_SQ)) rb &= ~DARK_SQ;
            else if (!(my[BISHOP] & ~DARK_SQ)) rb &= DARK_SQ;
        }
        for (u64 r = rb; r; r &= r - 1) blines |= bishop_att(std::countr_zero(r), occ);
    }
    if (myRQ) {
        const u64 r1 = rook_att(K, occ);
        const u64 rx = r1 & theirs;
        ni.r1 = r1;
        ni.kr = rx ? (r1 | rook_att(K, occ ^ rx)) : r1;
        rlines = ni.kr;
        for (u64 r = ring_nk_live; r; r &= r - 1) rlines |= rook_att(std::countr_zero(r), occ);
    }

    // Squares between one of our sliders and a ring square r it is aligned with:
    // split into kblock (r == K: checks/pins) and rblock (r != K: king-ring only).
    u64 kblock = 0, rblock = 0;
    auto add_block = [&](int x, u64 rs) {
        for (; rs; rs &= rs - 1) {
            const int r = std::countr_zero(rs);
            const u64 btw = between[x][r];
            const u64 b = btw & occ_nk;
            if (r == K) {
                if (!b) {
                    kblock |= btw;
                } else if (!(b & (b - 1))) {
                    kblock |= !(b & ours) ? btw : (b & ours);
                } else if (std::popcount(b) == 2 && (b & ours) && (b & theirs)) {
                    kblock |= b & ours;
                }
            } else {
                if (!b) {
                    rblock |= btw;
                } else if (!(b & (b - 1)) && (b & ours)) {
                    if (!(att2 & bit(r))) rblock |= b;
                }
            }
        }
    };
    for (u64 bb = myBQ; bb; bb &= bb - 1) {
        const int x = std::countr_zero(bb);
        if (const u64 rs = ring & bishop_ray[x]) add_block(x, rs);
    }
    for (u64 bb = myRQ; bb; bb &= bb - 1) {
        const int x = std::countr_zero(bb);
        if (const u64 rs = ring & rook_ray[x]) add_block(x, rs);
    }

    ni.pin_sq = pin_sq;
    ni.ring = ring;
    ni.ring_occ = ring_occ;
    ni.kblock = kblock;
    ni.rblock = rblock;

    const u64 common = ring | ring_occ | kblock | rblock | pin_sq;
    ni.soft[PAWN] = common | pa;
    ni.soft[KNIGHT] = common | kn;
    ni.soft[BISHOP] = common | blines;
    ni.soft[ROOK] = common | rlines;
    ni.soft[QUEEN] = common | blines | rlines;
    ni.soft[KING] = common | kg;
    const u64 mob = free_sq | occ_bad;
    for (int t = PAWN; t <= KING; t++) ni.bad[t] = ni.soft[t] | mob;
}


// Depth 2, Us to move: children are leaves. Settled moves share one null-move
// count, adjusted by their deltas; the rest are counted directly where possible.
template <int Us>
u64 perft2(Pos& p) {
    constexpr int opp = Us ^ 1;
    std::array<Move, 256> mv;
    u64 nodes = 0;
    int n;

    // Single pass for both in-check detection and our pinned pieces.
    const int myK = p.ksq[Us];
    const auto& en = p.pieces[opp];
    const u64 occ = p.all, ours = p.occ[Us];
    u64 chk = (pawn_att[Us][myK] & en[PAWN]) | (knight_att[myK] & en[KNIGHT]);
    u64 pinned = 0;
    if (!chk) {
        const u64 snipers = ((en[ROOK] | en[QUEEN]) & rook_ray[myK]) |
                            ((en[BISHOP] | en[QUEEN]) & bishop_ray[myK]);
        for (u64 sn = snipers; sn; sn &= sn - 1) {
            const u64 btw = between[myK][std::countr_zero(sn)] & occ;
            if (!btw) {
                chk = 1;
                break;
            }
            if (!(btw & (btw - 1))) pinned |= btw & ours;
        }
    }

    if (!chk) {
        NullInfo ni;
        null_info<Us>(p, ni);
        u64 quiet = 0;
        std::int64_t delta = 0;
        n = gen_legal_null<Us>(p, mv.data(), ni, pinned, quiet, delta);
        nodes = static_cast<u64>(static_cast<std::int64_t>(quiet * ni.count) + delta);
    } else {
        n = gen_legal(p, mv.data());
    }
    for (int i = 0; i < n; i++) nodes += count_after_quick<Us>(p, mv[i]);
#if defined(VERIFY)
    // Debug build: recount every child by make/unmake and compare.
    {
        Undo u;
        std::array<Move, 256> vm;
        const int vn = gen_legal(p, vm.data());
        u64 ref = 0;
        for (int i = 0; i < vn; i++) {
            make_move(p, vm[i], u);
            ref += static_cast<u64>(count_legal(p));
            unmake_move(p, vm[i], u);
        }
        if (ref != nodes) {
            errln("VERIFY: depth-2 count {} != {} (key {:016x})", nodes, ref, p.key);
            std::abort();
        }
    }
#endif
    return nodes;
}

// Node count below p, without probing or storing p itself: the caller has
// already probed. Children are probed here, and stored on a miss.
u64 perft_body(Pos& p, int depth) {
    if (depth == 1) return static_cast<u64>(count_legal(p));   // bulk count: leaves are not visited

    const bool hashing = htable != nullptr;           // keys are maintained only with the table
    std::array<Move, 256> mv;
    Undo u;
    u64 nodes = 0;

    if (depth == 2) {
        nodes = p.side == WHITE ? perft2<WHITE>(p) : perft2<BLACK>(p);
    } else if (hashing) {
        // Children probe the table before they are made: compute every child
        // key with a hoisted base key, prefetch in a sliding window, then make
        // only the misses.
        const int n = gen_legal(p, mv.data());
        const int cd = depth - 1;
        std::array<u64, 256> keys;
        u64 bk = p.key ^ zob_side;
        if (p.ep != NO_EP) bk ^= zob_ep[p.ep];
        if (p.side == WHITE) {
            for (int i = 0; i < n; i++) keys[i] = child_key_t<WHITE>(p, mv[i], bk);
        } else {
            for (int i = 0; i < n; i++) keys[i] = child_key_t<BLACK>(p, mv[i], bk);
        }
        constexpr int PF_DIST = 8;
        if (cd == 2) {
            const int pf_init = std::min(n, PF_DIST);
            for (int i = 0; i < pf_init; i++) __builtin_prefetch(&bucket2_for(keys[i]));
            for (int i = 0; i < n; i++) {
                if (i + PF_DIST < n) __builtin_prefetch(&bucket2_for(keys[i + PF_DIST]));
                u64 c;
                if (tt2_probe(keys[i], c)) {
                    nodes += c;
                    continue;
                }
#if defined(VERIFY)
                make_move(p, mv[i], u);
                if (p.key != keys[i]) {
                    errln("VERIFY: child_key {:016x} != {:016x}", keys[i], p.key);
                    std::abort();
                }
#else
                make_move_nh(p, mv[i], u);
#endif
                c = p.side == WHITE ? perft2<WHITE>(p) : perft2<BLACK>(p);
                tt2_store(keys[i], c);
                nodes += c;
                unmake_move(p, mv[i], u);
            }
        } else {
            const int pf_init = std::min(n, PF_DIST);
            for (int i = 0; i < pf_init; i++) __builtin_prefetch(&bucket_for(keys[i]));
            for (int i = 0; i < n; i++) {
                if (i + PF_DIST < n) __builtin_prefetch(&bucket_for(keys[i + PF_DIST]));
                u64 c;
                if (tt_probe(keys[i], cd, c)) {
                    nodes += c;
                    continue;
                }
#if defined(VERIFY)
                make_move(p, mv[i], u);
                if (p.key != keys[i]) {
                    errln("VERIFY: child_key {:016x} != {:016x}", keys[i], p.key);
                    std::abort();
                }
#else
                make_move_nh(p, mv[i], u);
                p.key = keys[i];
#endif
                c = perft_body(p, cd);
                tt_store(keys[i], cd, c);
                nodes += c;
                unmake_move(p, mv[i], u);
            }
        }
    } else {
        const int n = gen_legal(p, mv.data());
        if (depth == 3) {
            if (p.side == WHITE) {
                for (int i = 0; i < n; i++) {
                    make_move_nh(p, mv[i], u);
                    nodes += perft2<BLACK>(p);
                    unmake_move(p, mv[i], u);
                }
            } else {
                for (int i = 0; i < n; i++) {
                    make_move_nh(p, mv[i], u);
                    nodes += perft2<WHITE>(p);
                    unmake_move(p, mv[i], u);
                }
            }
        } else {
            for (int i = 0; i < n; i++) {
                make_move_nh(p, mv[i], u);
                nodes += perft_body(p, depth - 1);
                unmake_move(p, mv[i], u);
            }
        }
    }
    return nodes;
}

}  // namespace

u64 perft(Pos& p, int depth) {
    if (depth == 0) return 1;   // the position itself
    const bool use_tt = htable != nullptr && depth >= TT_MIN_DEPTH;
    u64 nodes;
    if (use_tt && (depth == 2 ? tt2_probe(p.key, nodes) : tt_probe(p.key, depth, nodes))) return nodes;
    nodes = perft_body(p, depth);
    if (use_tt) {
        if (depth == 2) tt2_store(p.key, nodes);
        else tt_store(p.key, depth, nodes);
    }
    return nodes;
}

// ---------------------------------------------------------------------------
// Multi-threaded perft
// ---------------------------------------------------------------------------

namespace {

// A 2-ply or 3-ply prefix task.
struct Task {
    std::array<Move, 3> m;
};

// Enumerate every legal 2-ply prefix as a task, or 3-ply when 2-ply has too
// few tasks for good load balance across g_threads. Restores p on return.
std::vector<Task> build_tasks(Pos& p, int depth, int& split_ply) {
    std::vector<Task> tasks;
    tasks.reserve(2048);
    std::array<Move, 256> mv1, mv2, mv3;
    Undo u1, u2;

    const int n1 = gen_legal(p, mv1.data());
    for (int i = 0; i < n1; i++) {
        make_move(p, mv1[i], u1);
        const int n2 = gen_legal(p, mv2.data());
        for (int j = 0; j < n2; j++) tasks.push_back(Task{{mv1[i], mv2[j], 0}});
        unmake_move(p, mv1[i], u1);
    }
    split_ply = 2;

    // Expand to 3 plies only when 2 plies don't provide enough tasks per thread.
    if (depth >= 5 && tasks.size() < static_cast<std::size_t>(g_threads) * 16) {
        std::vector<Task> tasks3;
        tasks3.reserve(tasks.size() * 32);
        for (const Task& t : tasks) {
            make_move(p, t.m[0], u1);
            make_move(p, t.m[1], u2);
            const int n3 = gen_legal(p, mv3.data());
            for (int k = 0; k < n3; k++) tasks3.push_back(Task{{t.m[0], t.m[1], mv3[k]}});
            unmake_move(p, t.m[1], u2);
            unmake_move(p, t.m[0], u1);
        }
        split_ply = 3;
        return tasks3;
    }
    return tasks;
}

struct Job {
    Pos root;
    const std::vector<Task>& tasks;
    int depth;
    int split_ply;
    std::atomic<std::size_t> next{0};   // shared work index
};

// Each worker takes tasks from the shared index until none remain.
u64 worker(Job& job) {
    Pos p = job.root;
    Undo u1, u2, u3;
    u64 sum = 0;
    const int rem_depth = job.depth - job.split_ply;

    if (job.split_ply == 2) {
        for (;;) {
            const std::size_t i = job.next.fetch_add(1, std::memory_order_relaxed);
            if (i >= job.tasks.size()) break;
            const Task& t = job.tasks[i];
            make_move(p, t.m[0], u1);
            make_move(p, t.m[1], u2);
            sum += perft(p, rem_depth);
            unmake_move(p, t.m[1], u2);
            unmake_move(p, t.m[0], u1);
        }
    } else {
        for (;;) {
            const std::size_t i = job.next.fetch_add(1, std::memory_order_relaxed);
            if (i >= job.tasks.size()) break;
            const Task& t = job.tasks[i];
            make_move(p, t.m[0], u1);
            make_move(p, t.m[1], u2);
            make_move(p, t.m[2], u3);
            sum += perft(p, rem_depth);
            unmake_move(p, t.m[2], u3);
            unmake_move(p, t.m[1], u2);
            unmake_move(p, t.m[0], u1);
        }
    }
    return sum;
}

}  // namespace

// Top-level perft: splits across g_threads when it pays off (depth >= 4).
u64 perft_root(Pos& root, int depth) {
    if (g_threads <= 1 || depth < 4) return perft(root, depth);

    int split_ply = 2;
    const std::vector<Task> tasks = build_tasks(root, depth, split_ply);
    if (tasks.empty()) return 0;

    Job job{root, tasks, depth, split_ply};
    const std::size_t nth = std::min<std::size_t>(static_cast<std::size_t>(g_threads), tasks.size());
    std::vector<u64> sums(nth, 0);

    std::vector<std::thread> pool;
    pool.reserve(nth - 1);
    for (std::size_t i = 1; i < nth; i++) {
        try {
            pool.emplace_back([&job, &sums, i] { sums[i] = worker(job); });
        } catch (const std::system_error&) {
            break;   // no thread available: the remaining tasks are done by the others
        }
    }

    sums[0] = worker(job);   // the calling thread works too
    for (auto& t : pool) t.join();

    return std::accumulate(sums.begin(), sums.end(), u64{0});
}

// ---------------------------------------------------------------------------
// Divide
// ---------------------------------------------------------------------------

namespace {

std::string move_str(Move m, bool promoted) {
    std::string s;
    s += static_cast<char>('a' + file_of(from_sq(m)));
    s += static_cast<char>('1' + rank_of(from_sq(m)));
    s += static_cast<char>('a' + file_of(to_sq(m)));
    s += static_cast<char>('1' + rank_of(to_sq(m)));
    if (promoted) s += "nbrq"[promo_index(m)];
    return s;
}

}  // namespace

// Per-root-move counts, single-threaded (uses the hash table when enabled).
u64 divide(Pos& p, int depth) {
    std::array<Move, 256> mv;
    Undo u;
    const int n = gen_legal(p, mv.data());
    u64 total = 0;

    for (int i = 0; i < n; i++) {
        const bool promoted = piece_type(p.board[from_sq(mv[i])]) == PAWN &&
                              rank_of(to_sq(mv[i])) == (p.side == WHITE ? 7 : 0);
        make_move(p, mv[i], u);
        const u64 cnt = (depth == 1) ? 1 : perft(p, depth - 1);
        total += cnt;
        outln("{}: {}", move_str(mv[i], promoted), cnt);
        unmake_move(p, mv[i], u);
    }
    return total;
}

double now() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

}  // namespace perft
