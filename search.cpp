// Node counting: the transposition table, single-threaded perft with bulk
// counting and leaf shortcuts, the multi-threaded split, and divide.

#include "perft.h"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <numeric>
#include <string>
#include <system_error>
#include <thread>

namespace perft {
#ifdef PERFT_KERNEL_NS
namespace PERFT_KERNEL_NS {
#endif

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

    // Enemy pieces pinned by our sliders, plus kblock and kblock_unpin in one pass
    // (opp cannot be in check on a legal board).
    u64 epinned = 0, kblock = 0, kblock_unpin = 0;
    for (u64 sn = (myBQ & bishop_ray[K]) | (myRQ & rook_ray[K]); sn; sn &= sn - 1) {
        const u64 btw = between[K][std::countr_zero(sn)];
        const u64 b = btw & occ;
        if (!(b & (b - 1))) {
            if (b & ours) kblock |= b;
            else {
                epinned |= b;
                kblock_unpin |= btw & ~occ;
            }
        } else if (std::popcount(b) == 2 && (b & ours) && (b & theirs)) {
            kblock |= b & ours;
        }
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

    // Our attacks near the enemy king (with K lifted), tracking >=1 and >=2 attackers,
    // plus which of our sliders attack ring_nk (to avoid redundant ray scans below).
    u64 att1 = 0, att2 = 0, king_safe = 0, ck_mask = 0, cq_mask = 0;
    u64 bq_ring_att = 0, rq_ring_att = 0;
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
        for (u64 bb = myRQ & zone_rook[K]; bb; bb &= bb - 1) {
            const int sq = std::countr_zero(bb);
            const u64 a = rook_att(sq, occ);
            add_att(a);
            if (a & ring_nk) rq_ring_att |= bit(sq);
        }
        for (u64 bb = myBQ & zone_bishop[K]; bb; bb &= bb - 1) {
            const int sq = std::countr_zero(bb);
            const u64 a = bishop_att(sq, occ);
            add_att(a);
            if (a & ring_nk) bq_ring_att |= bit(sq);
        }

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

    // Captures are never settled in the plain delta path next to the king (it
    // could take back) or on a corner rook that still carries a castling right.
    // Captures on epinned pieces (including pinned pawns) are settled directly;
    // captures next to the king are settled in settle_king_fast / settle_pawn_rem.
    u64 cap_hard = 0;
    if (orights) {
        if (orights & (opp == WHITE ? CR_WK : CR_BK)) cap_hard |= bit(obase + 7);
        if (orights & (opp == WHITE ? CR_WQ : CR_BQ)) cap_hard |= bit(obase);
    }
    ni.cap_hard = cap_hard;
    ni.cap_bad = king_att[K] | cap_hard;

    // Opponent's pawns (both unpinned and pinned): pinned pawns are split into
    // file-pinned (push only), left-diag-pinned (left capture only), and
    // right-diag-pinned (right capture only), so all opponent pawns are handled
    // uniformly set-wise.
    u64 pw_push = en[PAWN] & ~epinned;
    u64 pw_cl = pw_push, pw_cr = pw_push;
    if (const u64 ppw = en[PAWN] & epinned) [[unlikely]] {
        const int kf = file_of(K), kr = rank_of(K);
        for (u64 bb = ppw; bb; bb &= bb - 1) {
            const int psq = std::countr_zero(bb);
            const int df = file_of(psq) - kf, dr = rank_of(psq) - kr;
            const u64 pb = bit(psq);
            if (df == 0) pw_push |= pb;
            else if (dr != 0) {
                if constexpr (opp == WHITE) {
                    if (df == -dr) pw_cl |= pb;
                    else pw_cr |= pb;
                } else {
                    if (df == dr) pw_cl |= pb;
                    else pw_cr |= pb;
                }
            }
        }
    }
    ni.pw_push = pw_push;
    ni.pw_cl = pw_cl;
    ni.pw_cr = pw_cr;
    ni.pw_any = pw_push | pw_cl | pw_cr;

    u64 push1, one, two, pl, pr, last, free_sq;
    if constexpr (opp == WHITE) {
        push1 = pw_push << 8;
        one = push1 & ~occ;
        const u64 push2 = (one & (RANK_1_BB << 16)) << 8;
        two = push2 & ~occ;
        pl = (pw_cl & ~FILE_A_BB) << 7;
        pr = (pw_cr & ~FILE_H_BB) << 9;
        last = RANK_1_BB << 56;
        free_sq = push1 | push2 | pl | pr;
        ni.pn = {pl, pr, one, two, two >> 8, last};
    } else {
        push1 = pw_push >> 8;
        one = push1 & ~occ;
        const u64 push2 = (one & (RANK_1_BB << 40)) >> 8;
        two = push2 & ~occ;
        pl = (pw_cl & ~FILE_A_BB) >> 9;
        pr = (pw_cr & ~FILE_H_BB) >> 7;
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
    ni.count = static_cast<u64>(cnt);

    // Only safe king/castling squares need full arrival masks; singly-attacked
    // ring squares only need our pieces currently attacking them (adding another
    // attacker cannot flip an already-attacked square, and doubly-attacked
    // squares cannot flip on a single move).
    const u64 ring_safe = king_safe | ck_mask | cq_mask;
    const u64 ring_att1 = ring_nk & att1 & ~att2;
    const u64 ring_add = ring_safe | bit(K);
    auto pawn_to = [&](u64 s) -> u64 {
        return (opp == WHITE) ? (((s & ~FILE_A_BB) << 7) | ((s & ~FILE_H_BB) << 9))
                              : (((s & ~FILE_A_BB) >> 9) | ((s & ~FILE_H_BB) >> 7));
    };
    const u64 pa = pawn_to(ring_add) | (pawn_to(ring_att1) & my[PAWN]);
    u64 kg = ring_add | ((ring_add & ~FILE_A_BB) >> 1) | ((ring_add & ~FILE_H_BB) << 1);
    kg |= (kg << 8) | (kg >> 8);
    if (king_att[p.ksq[side]] & ring_att1) kg |= bit(p.ksq[side]);
    u64 kn = 0;
    if (my[KNIGHT]) {
        auto knight_dilate = [](u64 s) -> u64 {
            const u64 l1 = (s >> 1) & ~FILE_H_BB;
            const u64 l2 = (s >> 2) & ~(FILE_H_BB | (FILE_H_BB >> 1));
            const u64 r1_s = (s << 1) & ~FILE_A_BB;
            const u64 r2_s = (s << 2) & ~(FILE_A_BB | (FILE_A_BB << 1));
            const u64 h1 = l1 | r1_s, h2 = l2 | r2_s;
            return (h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8);
        };
        kn = knight_dilate(ring_add) | (knight_dilate(ring_att1) & my[KNIGHT]);
    }

    u64 blines = 0, rlines = 0;
    ni.b1 = 0;
    ni.r1 = 0;
    ni.kb = 0;
    ni.kr = 0;
    ni.epinned = epinned;
    if (myBQ) {
        const u64 b1 = bishop_att(K, occ);
        const u64 bx = b1 & theirs;
        ni.b1 = b1;
        ni.kb = bx ? (b1 | bishop_att(K, occ ^ bx)) : b1;
        blines = ni.kb | bq_ring_att;
        u64 rb = ring_safe;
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
        rlines = ni.kr | rq_ring_att;
        for (u64 r = ring_safe; r; r &= r - 1) rlines |= rook_att(std::countr_zero(r), occ);
    }

    // Squares between one of our sliders and a non-king ring square it is
    // aligned with (kblock / kblock_unpin for r == K were already computed above).
    // Note: `!b` (blocking an existing ray) must still record `btw` even when
    // `r` is in `att2`, because another attacker of `r` could move onto `btw`
    // and remove both attacks at once.
    u64 rblock = 0;
    if (ring_nk) {
        auto add_rblock = [&](int x, u64 rs) {
            for (; rs; rs &= rs - 1) {
                const int r = std::countr_zero(rs);
                const u64 btw = between[x][r];
                const u64 b = btw & occ_nk;
                if (!b) rblock |= btw;
                else if (!(b & (b - 1)) && (b & ours) && !(att2 & bit(r))) rblock |= b;
            }
        };
        for (u64 bb = myBQ & zone_bishop[K]; bb; bb &= bb - 1) {
            const int x = std::countr_zero(bb);
            if (const u64 rs = ring_nk & bishop_ray[x]) add_rblock(x, rs);
        }
        for (u64 bb = myRQ & zone_rook[K]; bb; bb &= bb - 1) {
            const int x = std::countr_zero(bb);
            if (const u64 rs = ring_nk & rook_ray[x]) add_rblock(x, rs);
        }
    }

    ni.ring = ring;
    ni.ring_occ = ring_occ;
    ni.kblock = kblock;
    ni.kblock_unpin = kblock_unpin;
    ni.rblock = rblock;

    const u64 common = ring | ring_occ | kblock | kblock_unpin | rblock;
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
// already probed. Children are probed in a first pass (maximizing DRAM MLP and
// keeping L1i hot on the probe loop), then only misses are made and searched.
template <int Us>
u64 perft_body_t(Pos& p, int depth) {
    constexpr int opp = Us ^ 1;
    if (depth == 1) return static_cast<u64>(count_legal_t<Us>(p));
    if (depth == 2) return perft2<Us>(p);

    const bool hashing = htable != nullptr;
    std::array<Move, 256> mv;
    Undo u;
    u64 nodes = 0;
    const int n = gen_legal(p, mv.data());

    if (hashing) {
        const int cd = depth - 1;
        std::array<u64, 256> keys;
        u64 bk = p.key ^ zob_side;
        if (p.ep != NO_EP) bk ^= zob_ep[p.ep];
        for (int i = 0; i < n; i++) keys[i] = child_key_t<Us>(p, mv[i], bk);

        constexpr int PF_DIST = 8;
        if (cd == 2) {
            std::array<Bucket2*, 256> bks;
            for (int i = 0; i < n; i++) bks[i] = &bucket2_for(keys[i]);
            const int pf_init = std::min(n, PF_DIST);
            for (int i = 0; i < pf_init; i++) __builtin_prefetch(bks[i]);
            for (int i = 0; i < n; i++) {
                if (i + PF_DIST < n) __builtin_prefetch(bks[i + PF_DIST]);
                u64 c;
                if (tt2_probe_bucket(*bks[i], keys[i], c)) {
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
                c = perft2<opp>(p);
                tt2_store_bucket(*bks[i], keys[i], c);
                nodes += c;
                unmake_move(p, mv[i], u);
            }
        } else {
            std::array<Bucket*, 256> bks;
            for (int i = 0; i < n; i++) bks[i] = &bucket_for(keys[i]);
            const int pf_init = std::min(n, PF_DIST);
            for (int i = 0; i < pf_init; i++) __builtin_prefetch(bks[i]);
            for (int i = 0; i < n; i++) {
                if (i + PF_DIST < n) __builtin_prefetch(bks[i + PF_DIST]);
                u64 c;
                if (tt_probe_bucket(*bks[i], keys[i], cd, c)) {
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
                c = perft_body_t<opp>(p, cd);
                tt_store_bucket(*bks[i], keys[i], cd, c);
                nodes += c;
                unmake_move(p, mv[i], u);
            }
        }
    } else if (depth == 3) {
        for (int i = 0; i < n; i++) {
            make_move_nh(p, mv[i], u);
            nodes += perft2<opp>(p);
            unmake_move(p, mv[i], u);
        }
    } else {
        for (int i = 0; i < n; i++) {
            make_move_nh(p, mv[i], u);
            nodes += perft_body_t<opp>(p, depth - 1);
            unmake_move(p, mv[i], u);
        }
    }
    return nodes;
}

u64 perft_body(Pos& p, int depth) {
    return p.side == WHITE ? perft_body_t<WHITE>(p, depth) : perft_body_t<BLACK>(p, depth);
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
    const std::vector<Task>* tasks = nullptr;
    int depth = 0;
    int split_ply = 2;
    alignas(64) std::atomic<std::size_t> next{0};   // shared work index (own cache line)
    alignas(64) std::atomic<u64> total{0};          // summed node count (own cache line)
};

// Each worker takes tasks from the shared index until none remain.
u64 worker(Job& job) {
    Pos p = job.root;
    const auto& tasks = *job.tasks;
    const std::size_t ntasks = tasks.size();
    Undo u1, u2, u3;
    u64 sum = 0;
    const int rem_depth = job.depth - job.split_ply;

    if (job.split_ply == 2) {
        for (;;) {
            const std::size_t i = job.next.fetch_add(1, std::memory_order_relaxed);
            if (i >= ntasks) break;
            const Task& t = tasks[i];
            make_move(p, t.m[0], u1);
            make_move(p, t.m[1], u2);
            sum += perft(p, rem_depth);
            unmake_move(p, t.m[1], u2);
            unmake_move(p, t.m[0], u1);
        }
    } else {
        for (;;) {
            const std::size_t i = job.next.fetch_add(1, std::memory_order_relaxed);
            if (i >= ntasks) break;
            const Task& t = tasks[i];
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

// Persistent worker thread pool: avoids OS thread creation/join overhead on
// every perft_root call (notably in --bench, --suite, -F, and shallow depths).
class ThreadPool {
public:
    ~ThreadPool() { shutdown(); }

    void run(Job& job, std::size_t nth) {
        if (nth <= 1) {
            job.total.store(worker(job), std::memory_order_relaxed);
            return;
        }
        const std::size_t want_workers = nth - 1;
        ensure_workers(want_workers);
        const std::size_t active = std::min(want_workers, threads_.size());
        if (active == 0) {
            job.total.store(worker(job), std::memory_order_relaxed);
            return;
        }

        active_workers_ = active;
        current_job_ = &job;
        remaining_.store(active, std::memory_order_relaxed);
        const u64 next_epoch = epoch_.load(std::memory_order_relaxed) + 1;
        epoch_.store(next_epoch, std::memory_order_release);
        epoch_.notify_all();

        const u64 main_sum = worker(job);
        job.total.fetch_add(main_sum, std::memory_order_relaxed);

        // Wait for all active workers to finish this job.
        for (;;) {
            const std::size_t rem = remaining_.load(std::memory_order_acquire);
            if (rem == 0) break;
            remaining_.wait(rem, std::memory_order_relaxed);
        }
        current_job_ = nullptr;
    }

private:
    void ensure_workers(std::size_t need) {
        const u64 init_epoch = epoch_.load(std::memory_order_relaxed);
        while (threads_.size() < need) {
            const std::size_t id = threads_.size();
            try {
                threads_.emplace_back([this, id, init_epoch] { loop(id, init_epoch); });
            } catch (const std::system_error&) {
                break;
            }
        }
    }

    void loop(std::size_t id, u64 seen) {
        for (;;) {
            epoch_.wait(seen, std::memory_order_acquire);
            seen = epoch_.load(std::memory_order_acquire);
            if (stop_.load(std::memory_order_relaxed)) return;
            if (id < active_workers_) {
                Job* j = current_job_;
                const u64 s = worker(*j);
                j->total.fetch_add(s, std::memory_order_relaxed);
                if (remaining_.fetch_sub(1, std::memory_order_release) == 1)
                    remaining_.notify_one();
            }
        }
    }

    void shutdown() {
        if (threads_.empty()) return;
        stop_.store(true, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        epoch_.notify_all();
        for (auto& t : threads_) t.join();
        threads_.clear();
    }

    std::vector<std::thread> threads_;
    Job* current_job_ = nullptr;
    std::size_t active_workers_ = 0;
    alignas(64) std::atomic<u64> epoch_{0};
    alignas(64) std::atomic<std::size_t> remaining_{0};
    std::atomic<bool> stop_{false};
};

ThreadPool& thread_pool() {
    static ThreadPool pool;
    return pool;
}

}  // namespace

// Top-level perft: splits across g_threads when it pays off (depth >= 4).
u64 perft_root(Pos& root, int depth) {
    if (g_threads <= 1 || depth < 4) return perft(root, depth);

    int split_ply = 2;
    const std::vector<Task> tasks = build_tasks(root, depth, split_ply);
    if (tasks.empty()) return 0;

    Job job;
    job.root = root;
    job.tasks = &tasks;
    job.depth = depth;
    job.split_ply = split_ply;
    const std::size_t nth = std::min<std::size_t>(static_cast<std::size_t>(g_threads), tasks.size());
    thread_pool().run(job, nth);
    return job.total.load(std::memory_order_relaxed);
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

#ifdef PERFT_KERNEL_NS
}  // namespace PERFT_KERNEL_NS
#endif

}  // namespace perft
