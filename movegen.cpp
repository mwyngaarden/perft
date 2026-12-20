// Legal move generation: checks and pins come from bitboards computed once per
// node. En passant can expose the king along a rank, so it is verified
// separately: by make/unmake in gen_impl, by the king's lines in count_legal_t.

#include "perft.h"

namespace perft {

namespace {

// Appends the four promotions (queen, rook, bishop, knight) when out is given;
// always advances the count.
int push_promos(Move* out, int n, int from, int to) {
    if (out) {
        out[n] = encode_move(from, to, 3);      // queen
        out[n + 1] = encode_move(from, to, 2);  // rook
        out[n + 2] = encode_move(from, to, 1);  // bishop
        out[n + 3] = encode_move(from, to, 0);  // knight
    }
    return n + 4;
}

constexpr u64 FILE_A = 0x0101010101010101ULL, FILE_H = FILE_A << 7;
constexpr u64 RANK_1 = 0xFFULL, RANK_3 = RANK_1 << 16, RANK_6 = RANK_1 << 40, RANK_8 = RANK_1 << 56;

// Knight and slider attacks by side c near enemy king k (pawns & king already handled).
template <int c>
inline u64 attacked_pieces_fast(const Pos& p, u64 occ, int k) {
    const auto& pc = p.pieces[c];
    u64 a = 0;
    for (u64 bb = pc[KNIGHT] & zone_knight[k]; bb; bb &= bb - 1) a |= knight_att[std::countr_zero(bb)];
    for (u64 bb = (pc[ROOK] | pc[QUEEN]) & zone_rook[k]; bb; bb &= bb - 1) a |= rook_att(std::countr_zero(bb), occ);
    for (u64 bb = (pc[BISHOP] | pc[QUEEN]) & zone_bishop[k]; bb; bb &= bb - 1) a |= bishop_att(std::countr_zero(bb), occ);
    return a;
}

// Squares attacked by side c with occupancy occ, exact near the enemy king k
// (callers read only those squares); pawns are done set-wise.
template <int c>
inline u64 attacked_fast(const Pos& p, u64 occ, int k) {
    const u64 pw = p.pieces[c][PAWN];
    u64 a = king_att[p.ksq[c]];
    a |= (c == WHITE) ? (((pw & ~FILE_A) << 7) | ((pw & ~FILE_H) << 9))
                      : (((pw & ~FILE_A) >> 9) | ((pw & ~FILE_H) >> 7));
    return a | attacked_pieces_fast<c>(p, occ, k);
}


// King steps and castling moves of side c (king on k, not in check) when the
// enemy attacks att and the occupancy is occ.
template <int c>
inline int king_moves(const Pos& p, int k, u64 att, u64 occ) {
    int n = std::popcount(king_att[k] & ~p.occ[c] & ~att);
    constexpr int base = (c == WHITE) ? 0 : 56;
    if (p.castle & (c == WHITE ? (CR_WK | CR_WQ) : (CR_BK | CR_BQ))) {
        if ((p.castle & (c == WHITE ? CR_WK : CR_BK)) && !((occ | att) & (u64{0x60} << base)) &&
            (p.pieces[c][ROOK] & bit(base + 7)))
            n++;
        if ((p.castle & (c == WHITE ? CR_WQ : CR_BQ)) && !(occ & (u64{0x0E} << base)) &&
            !(att & (u64{0x0C} << base)) && (p.pieces[c][ROOK] & bit(base)))
            n++;
    }
    return n;
}

// Piece attacks of type t from sq with occupancy o (opp king lifted).
template <int Us>
[[gnu::always_inline]] inline u64 piece_att_for_king(int t, int sq, u64 o) {
    if (t == KNIGHT) return knight_att[sq];
    if (t == BISHOP) return bishop_att(sq, o);
    if (t == ROOK) return rook_att(sq, o);
    if (t == QUEEN) return bishop_att(sq, o) | rook_att(sq, o);
    if (t == KING) return king_att[sq];
    return pawn_att[Us][sq];
}

// Lightweight attacked-squares near oppK after our piece of type t moves from -> to.
// Used when a move touches rblock (blocks or discovers a slider to a ring square != oppK).
template <int Us>
inline u64 attacked_after_move(const Pos& p, int t, u64 fb, u64 tb, int to, u64 occ2_nk, int oppK) {
    const auto& pc = p.pieces[Us];
    const u64 ft = fb | tb;
    const u64 pw = pc[PAWN];
    u64 a = king_att[(t == KING) ? to : p.ksq[Us]];
    a |= (Us == WHITE) ? (((pw & ~FILE_A) << 7) | ((pw & ~FILE_H) << 9))
                       : (((pw & ~FILE_A) >> 9) | ((pw & ~FILE_H) >> 7));
    const u64 kn = (t == KNIGHT) ? (pc[KNIGHT] ^ ft) : pc[KNIGHT];
    const u64 rq = (t == ROOK || t == QUEEN) ? ((pc[ROOK] | pc[QUEEN]) ^ ft) : (pc[ROOK] | pc[QUEEN]);
    const u64 bq = (t == BISHOP || t == QUEEN) ? ((pc[BISHOP] | pc[QUEEN]) ^ ft) : (pc[BISHOP] | pc[QUEEN]);
    for (u64 bb = kn & zone_knight[oppK]; bb; bb &= bb - 1) a |= knight_att[std::countr_zero(bb)];
    for (u64 bb = rq & zone_rook[oppK]; bb; bb &= bb - 1) a |= rook_att(std::countr_zero(bb), occ2_nk);
    for (u64 bb = bq & zone_bishop[oppK]; bb; bb &= bb - 1) a |= bishop_att(std::countr_zero(bb), occ2_nk);
    return a;
}

// Fast king-ring settling using precomputed king_att1 / king_att2 (no attack rebuild).
// Also settles:
//   - moves touching rblock (ring-only slider block/discovery, via lightweight attacked_after_move)
//   - sliders creating a new pin on a single enemy piece (kb\b1 or kr\r1)
//   - sliders breaking an existing pin on a single enemy piece (fb on kb/kr)
template <int Us>
[[gnu::noinline]] u64 settle_king_fast(const Pos& p, const NullInfo& ni, int t, int from, u64 att, u64 tg, std::int64_t& nd) {
    constexpr int opp = Us ^ 1;
    const int oppK = p.ksq[opp];
    const u64 fb = bit(from), occ = p.all, ours = p.occ[Us], theirs = p.occ[opp];
    const u64 occ_nk = occ ^ bit(oppK);
    const u64 hard = ni.kblock | ni.pin_sq | bit(oppK);
    if (fb & hard) return 0;

    u64 chk_pin = 0, real_chk = 0;
    if (t == KNIGHT) { chk_pin = real_chk = knight_att[oppK]; }
    else if (t == BISHOP) { chk_pin = ni.kb; real_chk = ni.b1; }
    else if (t == ROOK) { chk_pin = ni.kr; real_chk = ni.r1; }
    else if (t == QUEEN) { chk_pin = ni.kb | ni.kr; real_chk = ni.b1 | ni.r1; }

    const u64 ring_all = ni.ring | ni.ring_occ;
    const u64 soft_t = ni.soft[t];

    if (!(fb & chk_pin)) {
        const u64 valid = tg & ~(hard | real_chk) & ~(theirs & ni.cap_bad);
        if (!valid) return 0;

        // Moves that don't create a new pin vs moves that create a new pin (pin_targets).
        const u64 pin_targets = chk_pin ^ real_chk;
        const u64 k_nopin = valid & ~pin_targets;
        const u64 k_newpin = valid & pin_targets;

        // First: compute king-ring delta for all `valid` moves.
        if (fb & ni.rblock) {
            // Vacating from touches a ring-only slider ray: recompute king attacks cleanly.
            for (u64 m = valid; m; m &= m - 1) {
                const int to = std::countr_zero(m);
                const u64 tb = bit(to), occ2 = (occ ^ fb) | tb;
                const u64 a_new = attacked_after_move<Us>(p, t, fb, tb, to, occ2 ^ bit(oppK), oppK);
                nd += king_moves<opp>(p, oppK, a_new, occ2) - ni.king_base;
            }
        } else {
            const u64 k_rblk = valid & ni.rblock;
            const u64 k_clean = valid ^ k_rblk;
            if (k_clean) {
                if (!(fb & soft_t)) {
                    const u64 k_in = k_clean & ring_all;
                    const u64 k_out = k_clean ^ k_in;
                    if (k_out && (ni.king_safe | ni.castle_k_mask | ni.castle_q_mask)) {
                        const u64 o2 = occ_nk ^ fb;
                        for (u64 m = k_out; m; m &= m - 1) {
                            const u64 a_to = piece_att_for_king<Us>(t, std::countr_zero(m), o2);
                            nd -= std::popcount(a_to & ni.king_safe);
                            if (ni.castle_k_mask && (a_to & ni.castle_k_mask)) nd--;
                            if (ni.castle_q_mask && (a_to & ni.castle_q_mask)) nd--;
                        }
                    }
                    if (k_in) [[unlikely]] {
                        for (u64 m = k_in; m; m &= m - 1) {
                            const int to = std::countr_zero(m);
                            const u64 tb = bit(to), occ2 = (occ ^ fb) | tb;
                            const u64 a_to = piece_att_for_king<Us>(t, to, occ2 ^ bit(oppK));
                            nd += king_moves<opp>(p, oppK, ni.king_att1 | a_to, occ2) - ni.king_base;
                        }
                    }
                } else {
                    const u64 a_from = piece_att_for_king<Us>(t, from, occ_nk);
                    const u64 att_base = (ni.king_att1 & ~a_from) | ni.king_att2;
                    u64 near_mask = soft_t;
                    if (t == BISHOP) near_mask |= zone_bishop[oppK];
                    else if (t == ROOK) near_mask |= zone_rook[oppK];
                    else if (t == QUEEN) near_mask |= zone_bishop[oppK] | zone_rook[oppK];
                    const u64 k_far = k_clean & ~near_mask;
                    if (k_far) {
                        const int kd_far = king_moves<opp>(p, oppK, att_base, occ ^ fb) - ni.king_base;
                        nd += static_cast<std::int64_t>(kd_far) * std::popcount(k_far);
                    }
                    for (u64 m = k_clean & near_mask; m; m &= m - 1) {
                        const int to = std::countr_zero(m);
                        const u64 tb = bit(to), occ2 = (occ ^ fb) | tb;
                        const u64 a_to = piece_att_for_king<Us>(t, to, occ2 ^ bit(oppK));
                        nd += king_moves<opp>(p, oppK, att_base | a_to, occ2) - ni.king_base;
                    }
                }
            }
            for (u64 m = k_rblk; m; m &= m - 1) {
                const int to = std::countr_zero(m);
                const u64 tb = bit(to), occ2 = (occ ^ fb) | tb;
                const u64 a_new = attacked_after_move<Us>(p, t, fb, tb, to, occ2 ^ bit(oppK), oppK);
                nd += king_moves<opp>(p, oppK, a_new, occ2) - ni.king_base;
            }
        }

        // Second: subtract moves lost by newly pinned enemy piece P for each move in k_newpin.
        if (k_newpin) {
            const u64 occ_vf = occ ^ fb;
            for (u64 m = k_newpin; m; m &= m - 1) {
                const int to = std::countr_zero(m);
                const u64 pbit = between[oppK][to] & occ;
                if (ni.epinned & pbit) continue;  // already pinned along this line
                const int psq = std::countr_zero(pbit);
                const int pt = piece_type(p.board[psq]);
                const u64 tb = bit(to);
                const u64 pin_line = line_through[oppK][to];
                if (pt == KNIGHT) {
                    const u64 ka = knight_att[psq];
                    nd -= std::popcount(ka & ~theirs);
                    if ((theirs & tb) && (ka & tb)) nd--;
                } else if (pt == PAWN) {
                    const u64 occ2 = occ_vf | tb;
                    const u64 ours2 = ours ^ fb ^ tb;
                    constexpr int fwd = (opp == WHITE) ? 8 : -8;
                    constexpr int srank = (opp == WHITE) ? 1 : 6;
                    constexpr u64 last = (opp == WHITE) ? RANK_8 : RANK_1;
                    int p_pin = 0;
                    const int to1 = psq + fwd;
                    if (pin_line & bit(to1)) {
                        if (!(occ2 & bit(to1))) {
                            p_pin++;
                            if (rank_of(psq) == srank && !(occ2 & bit(to1 + fwd))) p_pin++;
                        }
                    } else {
                        const u64 caps = pawn_att[opp][psq] & ours2 & pin_line;
                        if (caps) p_pin = (caps & last) ? 4 : 1;
                    }
                    nd += p_pin - pawn_moves_t<opp>(pbit, occ2, ours2);
                } else {
                    const u64 extra = ((pt != ROOK ? bishop_att(psq, occ_vf) : 0) |
                                       (pt != BISHOP ? rook_att(psq, occ_vf) : 0)) & ~pin_line;
                    nd -= std::popcount(extra & ~theirs);
                }
            }
        }
        (void)k_nopin;
        return valid;
    }

    // Pin-breaking slider: fb is on kb/kr, so `from` pins a single enemy piece P to oppK.
    if (t >= BISHOP && t <= QUEEN) {
        const u64 pbit = between[oppK][from] & occ;
        const int psq = std::countr_zero(pbit);
        const u64 pin_line = line_through[oppK][from];
        const bool on_diag = (bishop_ray[oppK] & fb) != 0;
        const u64 other_chk = (t == QUEEN) ? (on_diag ? ni.kr : ni.kb) : 0;

        const u64 k_stay = tg & pin_line & ~(hard | other_chk) & ~(theirs & ni.cap_bad);
        const u64 k_off = tg & ~(hard | chk_pin | pin_line) & ~(theirs & ni.cap_bad);
        const u64 k = k_stay | k_off;
        if (!k) return 0;

        if (fb & ni.rblock) {
            for (u64 m = k; m; m &= m - 1) {
                const int to = std::countr_zero(m);
                const u64 tb = bit(to), occ2 = (occ ^ fb) | tb;
                const u64 a_new = attacked_after_move<Us>(p, t, fb, tb, to, occ2 ^ bit(oppK), oppK);
                nd += king_moves<opp>(p, oppK, a_new, occ2) - ni.king_base;
            }
        } else {
            const u64 k_rblk = k & ni.rblock;
            const u64 k_clean = k ^ k_rblk;
            if (k_clean) {
                const u64 a_from = piece_att_for_king<Us>(t, from, occ_nk);
                const u64 att_base = (ni.king_att1 & ~a_from) | ni.king_att2;
                u64 near_mask = soft_t;
                if (t == BISHOP) near_mask |= zone_bishop[oppK];
                else if (t == ROOK) near_mask |= zone_rook[oppK];
                else near_mask |= zone_bishop[oppK] | zone_rook[oppK];
                const u64 k_far = k_clean & ~near_mask;
                if (k_far) {
                    const int kd_far = king_moves<opp>(p, oppK, att_base, occ ^ fb) - ni.king_base;
                    nd += static_cast<std::int64_t>(kd_far) * std::popcount(k_far);
                }
                for (u64 m = k_clean & near_mask; m; m &= m - 1) {
                    const int to = std::countr_zero(m);
                    const u64 tb = bit(to), occ2 = (occ ^ fb) | tb;
                    const u64 a_to = piece_att_for_king<Us>(t, to, occ2 ^ bit(oppK));
                    nd += king_moves<opp>(p, oppK, att_base | a_to, occ2) - ni.king_base;
                }
            }
            for (u64 m = k_rblk; m; m &= m - 1) {
                const int to = std::countr_zero(m);
                const u64 tb = bit(to), occ2 = (occ ^ fb) | tb;
                const u64 a_new = attacked_after_move<Us>(p, t, fb, tb, to, occ2 ^ bit(oppK), oppK);
                nd += king_moves<opp>(p, oppK, a_new, occ2) - ni.king_base;
            }
        }

        if (k_off) {
            const auto& my = p.pieces[Us];
            const u64 same_sl = on_diag ? (my[BISHOP] | my[QUEEN]) : (my[ROOK] | my[QUEEN]);
            if (!(att & beyond[oppK][from] & same_sl)) {
                const int pt = piece_type(p.board[psq]);
                const int nk_off = std::popcount(k_off);
                if (pt == KNIGHT) {
                    const u64 ka = knight_att[psq];
                    nd += static_cast<std::int64_t>(std::popcount(ka & ~theirs)) * nk_off;
                    nd += std::popcount(k_off & theirs & ka);
                } else if (pt == PAWN) {
                    constexpr int fwd = (opp == WHITE) ? 8 : -8;
                    constexpr int srank = (opp == WHITE) ? 1 : 6;
                    constexpr u64 last = (opp == WHITE) ? RANK_8 : RANK_1;
                    int p_old = 0;
                    const int to1 = psq + fwd;
                    if (pin_line & bit(to1)) {
                        if (!(occ & bit(to1))) {
                            p_old++;
                            if (rank_of(psq) == srank && !(occ & bit(to1 + fwd))) p_old++;
                        }
                    } else {
                        const u64 caps = pawn_att[opp][psq] & ours & pin_line;
                        if (caps) p_old = (caps & last) ? 4 : 1;
                    }
                    const int p_new = pawn_moves_t<opp>(pbit, occ, ours);
                    nd += static_cast<std::int64_t>(p_new - p_old) * nk_off;
                } else {
                    const u64 extra = ((pt != ROOK ? bishop_att(psq, occ) : 0) |
                                       (pt != BISHOP ? rook_att(psq, occ) : 0)) & ~pin_line;
                    const u64 emask = extra & ~theirs;
                    nd += static_cast<std::int64_t>(std::popcount(emask)) * nk_off;
                    nd += std::popcount(k_off & theirs & extra);
                    for (u64 m = k_off & ~occ & extra; m; m &= m - 1)
                        nd -= std::popcount(emask & beyond[psq][std::countr_zero(m)]);
                }
            }
        }
        return k;
    }
    return 0;
}

template <int Us>
[[gnu::noinline]] int settle_pawn_rem(const Pos& p, const NullInfo& ni, Move* out, int n,
                                      u64 tg, int back, bool is_cap, u64& nq, std::int64_t& nd) {
    constexpr int opp = Us ^ 1;
    const int oppK = p.ksq[opp];
    const u64 occ = p.all, ours = p.occ[Us];
    const u64 hard_p = ni.kblock | ni.rblock | ni.pin_sq | bit(oppK) | pawn_att[opp][oppK];
    const u64 dep = ni.pawn_sq | ni.ray_sq;
    for (; tg; tg &= tg - 1) {
        const int to = std::countr_zero(tg);
        const int from = to - back;
        const u64 fb = bit(from), tb = bit(to);
        if (!(fb & hard_p) && !(tb & (is_cap ? (hard_p | ni.cap_bad) : hard_p))) {
            const u64 att_base = (ni.king_att1 & ~pawn_att[Us][from]) | ni.king_att2;
            const u64 occ2 = is_cap ? (occ ^ fb) : (occ ^ fb ^ tb);
            nd += king_moves<opp>(p, oppK, att_base | pawn_att[Us][to], occ2) - ni.king_base;
            if (is_cap) nd += null_capture_delta<opp>(ni, occ, ours, fb, tb, piece_type(p.board[to]));
            else if ((fb | tb) & dep) nd += null_delta<opp>(ni, occ, ours, fb | tb);
            nq++;
        } else {
            out[n++] = encode_move(from, to, 0);
        }
    }
    return n;
}

template <int Us>
[[gnu::noinline]] int settle_promos_cold(const Pos& p, const NullInfo& ni, Move* out, int n,
                                         u64 tg, int back, bool is_cap, u64& nq, std::int64_t& nd) {
    constexpr int opp = Us ^ 1;
    const int oppK = p.ksq[opp];
    const u64 occ = p.all, ours = p.occ[Us];
    const u64 soft_p = ni.soft[PAWN];
    const u64 hard_pr = ni.kblock | ni.rblock | ni.pin_sq | ni.ring | ni.ring_occ;
    const u64 dep = ni.pawn_sq | ni.ray_sq;
    const u64 occ_nk_opp = occ ^ bit(oppK);
    const u64 zB = bishop_ray[oppK] | zone_bishop[oppK];
    const u64 zR = rook_ray[oppK] | zone_rook[oppK];
    const u64 zN = knight_att[oppK] | zone_knight[oppK];
    const u64 zAll = zB | zR | zN;
    const u64 ks_any = ni.king_safe | ni.castle_k_mask | ni.castle_q_mask;
    for (; tg; tg &= tg - 1) {
        const int to = std::countr_zero(tg);
        const int from = to - back;
        const u64 fb = bit(from), tb = bit(to);
        if ((fb & soft_p) || (tb & hard_pr) || (is_cap && (tb & ni.cap_bad))) {
            n = push_promos(out, n, from, to);
            continue;
        }
        const int md = is_cap
                           ? null_capture_delta<opp>(ni, occ, ours, fb, tb, piece_type(p.board[to]))
                           : (((fb | tb) & dep) ? null_delta<opp>(ni, occ, ours, fb | tb) : 0);
        if (!(tb & zAll)) {
            nq += 4;
            nd += 4 * md;
            continue;
        }
        const u64 o2 = occ_nk_opp ^ fb;
        const int pts[4] = {QUEEN, ROOK, BISHOP, KNIGHT};
        const u64 zones[4] = {zB | zR, zR, zB, zN};
        const u64 krays[4] = {bishop_ray[oppK] | rook_ray[oppK], rook_ray[oppK], bishop_ray[oppK], knight_att[oppK]};
        for (int i = 0; i < 4; i++) {
            if (!(tb & zones[i])) {
                nq++;
                nd += md;
            } else if (!(tb & krays[i])) {
                int kd = 0;
                if (ks_any) {
                    const u64 a_to = piece_att_for_king<Us>(pts[i], to, o2);
                    kd = -std::popcount(a_to & ni.king_safe);
                    if (ni.castle_k_mask && (a_to & ni.castle_k_mask)) kd--;
                    if (ni.castle_q_mask && (a_to & ni.castle_q_mask)) kd--;
                }
                nq++;
                nd += md + kd;
            } else {
                out[n++] = encode_move(from, to, 3 - i);
            }
        }
    }
    return n;
}

template <int Us>
[[gnu::noinline]] int settle_ep2_cold(const Pos& p, const NullInfo& ni, Move* out, int n,
                                      u64 two_keep, int b1, int b2, u64& nq, std::int64_t& nd) {
    constexpr int opp = Us ^ 1;
    const int oppK = p.ksq[opp];
    const u64 occ = p.all, ours = p.occ[Us];
    const u64 soft = ni.soft[PAWN], dep = ni.pawn_sq | ni.ray_sq;
    const u64 myRQ = p.pieces[Us][ROOK] | p.pieces[Us][QUEEN];
    const u64 myBQ = p.pieces[Us][BISHOP] | p.pieces[Us][QUEEN];
    for (; two_keep; two_keep &= two_keep - 1) {
        const int to = std::countr_zero(two_keep);
        const int from = to - b2;
        const u64 fb = bit(from), tb = bit(to);
        if (!((fb | tb) & soft)) {
            nq++;
            if ((fb | tb) & dep) nd += null_delta<opp>(ni, occ, ours, fb | tb);
            const int ep = to - b1;
            const u64 occ2 = occ ^ fb ^ tb;
            for (u64 eps = pawn_att[Us][ep] & p.pieces[opp][PAWN]; eps; eps &= eps - 1) {
                const u64 occ_ep = occ2 ^ (eps & -eps) ^ tb ^ bit(ep);
                if (!(rook_att(oppK, occ_ep) & myRQ) && !(bishop_att(oppK, occ_ep) & myBQ)) nd++;
            }
        } else {
            out[n++] = encode_move(from, to, 0);
        }
    }
    return n;
}

}  // namespace

// Legal move generator. With Filter, quiet moves and captures that null-move
// counting can settle (see NullInfo) are counted in quiet instead of written
// to out, and their changes to the reply count summed in delta. Promotions,
// castling, en passant and double pushes that hand the opponent an en-passant
// capture are always written.
template <bool Filter, int Us>
int gen_impl(Pos& p, Move* out, const NullInfo* ni, u64 pre_pinned, u64* quiet, std::int64_t* delta) {
    constexpr int side = Us, opp = Us ^ 1;
    const int K = p.ksq[side];
    const u64 ours = p.occ[side], theirs = p.occ[opp], occ = p.all;
    const u64 occ_nk = occ ^ bit(K);            // occupancy with our king lifted
    int n = 0;

    // Filter: settled moves and the sum of their deltas, kept in locals (the
    // stores through quiet and delta could alias ni) and added once at the end.
    [[maybe_unused]] u64 nq = 0;
    [[maybe_unused]] std::int64_t nd = 0;

    // Filter: arrivals still to be summed, as sets: a square reached by k
    // settled moves is in the sets of the binary digits of k. At most 16 moves
    // reach one square (8 along lines, 8 knights), so five digits suffice.
    [[maybe_unused]] std::array<u64, 5> arrive_q{}, arrive_c{};
    [[maybe_unused]] u64 any_q = 0, any_c = 0;
    [[maybe_unused]] auto add_set = [](std::array<u64, 5>& a, u64& any, u64 s) {
        any |= s;
        for (int i = 0; s; i++) {
            const u64 carry = a[i] & s;
            a[i] ^= s;
            s = carry;
        }
    };

    // Filter: settle what it can of the targets tg (quiet moves and captures)
    // of a piece of type t on from, and remove those from tg.
    [[maybe_unused]] auto settle = [&](int t, int from, u64 att, u64& tg) {
        const u64 fb = bit(from);
        u64 q = tg & ~occ;
        if (!(fb & ni->bad[t])) {
            const u64 h = q & ~ni->bad[t];
            nq += std::popcount(h);
            tg ^= h;
            q ^= h;
        }
        u64 d = 0, c = 0;
        if (!(fb & ni->soft[t])) {
            d = q & ~ni->soft[t];
            c = tg & theirs & ~ni->soft[t] & ~ni->cap_bad;
            tg ^= d | c;
        }
        if (tg) {
            const u64 hard = ni->kblock | ni->pin_sq | bit(p.ksq[opp]);
            if (!(fb & hard)) {
                const u64 k = settle_king_fast<Us>(p, *ni, t, from, att, tg, nd);
                tg ^= k;
                d |= k & ~occ;
                c |= k & theirs;
            }
        }
        if (!(d | c)) return;
        nq += std::popcount(d) + std::popcount(c);
        if (fb & (ni->pawn_sq | ni->ray_sq)) {
            u64 jq, jc;
            const int df = null_vacate<opp>(*ni, occ, ours, fb, jq, jc);
            for (u64 j = d & jq; j; j &= j - 1) nd += null_delta<opp>(*ni, occ, ours, fb | (j & -j));
            for (u64 j = c & jc; j; j &= j - 1) {
                const int to = std::countr_zero(j);
                nd += null_capture_delta<opp>(*ni, occ, ours, fb, bit(to), piece_type(p.board[to]));
            }
            d &= ~jq;
            c &= ~jc;
            nd += df * (std::popcount(d) + std::popcount(c));
        }
        add_set(arrive_q, any_q, d);
        add_set(arrive_c, any_c, c);
    };

    // With Filter the side to move is not in check (gen_legal_null requires it).
    const u64 checkers = Filter ? 0 : attackers_to(p, K, opp, occ);
    const int nchk = Filter ? 0 : std::popcount(checkers);

    // Enemy-controlled squares with our king lifted: king steps and castling
    // paths. Built only when a king step or castling is possible at all.
    // With Filter, Us is not in check, so ni->ray_sq already equals all enemy
    // slider attacks with our king lifted (zero slider lookups needed!).
    const int kbase = (side == WHITE) ? 0 : 56;
    const bool can_castle_k = (K == kbase + 4) && (p.castle & (side == WHITE ? CR_WK : CR_BK)) &&
                              !(occ & (bit(kbase + 5) | bit(kbase + 6)));
    const bool can_castle_q = (K == kbase + 4) && (p.castle & (side == WHITE ? CR_WQ : CR_BQ)) &&
                              !(occ & (bit(kbase + 1) | bit(kbase + 2) | bit(kbase + 3)));
    u64 attacked = 0;
    if ((king_att[K] & ~ours) || can_castle_k || can_castle_q) {
        if constexpr (Filter) {
            const u64 epw = p.pieces[opp][PAWN];
            attacked = ni->ray_sq | king_att[p.ksq[opp]] |
                       ((opp == WHITE) ? (((epw & ~FILE_A) << 7) | ((epw & ~FILE_H) << 9))
                                       : (((epw & ~FILE_A) >> 9) | ((epw & ~FILE_H) >> 7)));
            for (u64 bb = p.pieces[opp][KNIGHT] & zone_knight[K]; bb; bb &= bb - 1)
                attacked |= knight_att[std::countr_zero(bb)];
        } else {
            attacked = attacked_fast<opp>(p, occ_nk, K);
        }
    }

    u64 kt = king_att[K] & ~ours & ~attacked;
    if constexpr (Filter) {
        if (kt) settle(KING, K, king_att[K], kt);
    }
    for (; kt; kt &= kt - 1) {
        if (out) out[n] = encode_move(K, std::countr_zero(kt), 0);
        n++;
    }

    if (nchk < 2) {   // a double check can only be answered by the king
        // Pinned pieces: precomputed in Filter mode, otherwise computed here.
        u64 pinned = pre_pinned;
        if constexpr (!Filter) {
            const u64 snipers = ((p.pieces[opp][ROOK] | p.pieces[opp][QUEEN]) & rook_ray[K]) |
                                ((p.pieces[opp][BISHOP] | p.pieces[opp][QUEEN]) & bishop_ray[K]);
            for (u64 sn = snipers; sn; sn &= sn - 1) {
                const int s = std::countr_zero(sn);
                const u64 btw = between[K][s] & occ;
                if (btw && !(btw & (btw - 1)) && (btw & ours)) pinned |= btw;
            }
        }

        // Squares that resolve a single check: the checker or a blocker.
        u64 mask = ~u64{0};
        if (nchk == 1) mask = checkers | between[K][std::countr_zero(checkers)];

        // Knights, bishops, rooks, queens (single compact loop for L1i locality).
        const u64 tgt_all = ~ours & mask;
        for (int t = KNIGHT; t <= QUEEN; t++) {
            u64 bb = (t == KNIGHT) ? (p.pieces[side][KNIGHT] & ~pinned) : p.pieces[side][t];
            for (; bb; bb &= bb - 1) {
                const int from = std::countr_zero(bb);
                u64 att;
                if (t == KNIGHT) att = knight_att[from];
                else if (t == BISHOP) att = bishop_att(from, occ);
                else if (t == ROOK) att = rook_att(from, occ);
                else att = rook_att(from, occ) | bishop_att(from, occ);

                u64 tg = att & tgt_all;
                if (pinned & bit(from)) tg &= line_through[K][from];
                if constexpr (Filter) {
                    if (tg) settle(t, from, att, tg);
                }
                if (!out) {
                    n += std::popcount(tg);
                    continue;
                }
                for (; tg; tg &= tg - 1)
                    out[n++] = encode_move(from, std::countr_zero(tg), 0);
            }
        }

        // Pawns (en passant handled below).
        const int fwd = (side == WHITE) ? 8 : -8;
        const int start_rank = (side == WHITE) ? 1 : 6;
        const int promo_rank = (side == WHITE) ? 7 : 0;
        u64 pawn_loop = p.pieces[side][PAWN];
        if constexpr (Filter) {
            if (!nchk) {
                // Unpinned pawns set-wise; pinned ones go through the loop below.
                // A pawn move is written as a target set shifted back by `back`
                // to its from square.
                auto fw = [&](u64 b, int s) { return side == WHITE ? b << s : b >> s; };
                const u64 upw = pawn_loop & ~pinned;
                pawn_loop &= pinned;
                const u64 last = (side == WHITE) ? RANK_8 : RANK_1;
                const u64 third = (side == WHITE) ? RANK_3 : RANK_6;
                u64 one = fw(upw, 8) & ~occ;
                u64 two = fw(one & third, 8) & ~occ;
                const u64 promo1 = one & last;
                one ^= promo1;

                // A double push past an enemy pawn's capture square sets an
                // en-passant square: never settled.
                const u64 ep_pw = p.pieces[opp][PAWN];
                const u64 ep_att = (opp == WHITE) ? (((ep_pw & ~FILE_A) << 7) | ((ep_pw & ~FILE_H) << 9))
                                                  : (((ep_pw & ~FILE_A) >> 9) | ((ep_pw & ~FILE_H) >> 7));
                const u64 two_keep = two & fw(ep_att, 8);
                two ^= two_keep;

                // Harmless pushes: neither square in bad. Then deltas: neither in soft.
                const u64 bad = ni->bad[PAWN], soft = ni->soft[PAWN];
                const u64 dep = ni->pawn_sq | ni->ray_sq;
                const u64 h1 = one & ~bad & ~fw(bad, 8), h2 = two & ~bad & ~fw(bad, 16);
                nq += std::popcount(h1) + std::popcount(h2);
                one ^= h1;
                two ^= h2;
                const int b1 = (side == WHITE) ? 8 : -8, b2 = 2 * b1;
                const u64 s1 = one & ~soft & ~fw(soft, 8), s2 = two & ~soft & ~fw(soft, 16);
                nq += std::popcount(s1) + std::popcount(s2);
                // Pawns whose own square matters go one by one, the rest as sets.
                add_set(arrive_q, any_q, s1 & ~fw(dep, 8));
                add_set(arrive_q, any_q, s2 & ~fw(dep, 16));
                for (u64 d = s1 & fw(dep, 8); d; d &= d - 1) {
                    const int to = std::countr_zero(d);
                    nd += null_delta<opp>(*ni, occ, ours, bit(to) | bit(to - b1));
                }
                for (u64 d = s2 & fw(dep, 16); d; d &= d - 1) {
                    const int to = std::countr_zero(d);
                    nd += null_delta<opp>(*ni, occ, ours, bit(to) | bit(to - b2));
                }
                if (const u64 r1 = one ^ s1) n = settle_pawn_rem<Us>(p, *ni, out, n, r1, b1, false, nq, nd);
                if (const u64 r2 = two ^ s2) n = settle_pawn_rem<Us>(p, *ni, out, n, r2, b2, false, nq, nd);
                if (two_keep) [[unlikely]] n = settle_ep2_cold<Us>(p, *ni, out, n, two_keep, b1, b2, nq, nd);
                if (promo1) [[unlikely]] n = settle_promos_cold<Us>(p, *ni, out, n, promo1, b1, false, nq, nd);

                // Captures: settled by delta when neither square is in soft
                // and the target avoids cap_bad.
                const int sl = (side == WHITE) ? 7 : 9, sr = (side == WHITE) ? 9 : 7;
                const u64 cl = fw(upw & ~FILE_A, sl) & theirs;
                const u64 cr = fw(upw & ~FILE_H, sr) & theirs;
                const int bl = (side == WHITE) ? 7 : -9, br = (side == WHITE) ? 9 : -7;
                const u64 cbad = soft | ni->cap_bad | last;
                const u64 dl = cl & ~cbad & ~fw(soft, sl), dr = cr & ~cbad & ~fw(soft, sr);
                nq += std::popcount(dl) + std::popcount(dr);
                add_set(arrive_c, any_c, dl & ~fw(dep, sl));
                add_set(arrive_c, any_c, dr & ~fw(dep, sr));
                for (u64 d = dl & fw(dep, sl); d; d &= d - 1) {
                    const int to = std::countr_zero(d);
                    nd += null_capture_delta<opp>(*ni, occ, ours, bit(to - bl), bit(to), piece_type(p.board[to]));
                }
                for (u64 d = dr & fw(dep, sr); d; d &= d - 1) {
                    const int to = std::countr_zero(d);
                    nd += null_capture_delta<opp>(*ni, occ, ours, bit(to - br), bit(to), piece_type(p.board[to]));
                }
                if (const u64 rcl = cl & ~last & ~dl) n = settle_pawn_rem<Us>(p, *ni, out, n, rcl, bl, true, nq, nd);
                if (const u64 rcr = cr & ~last & ~dr) n = settle_pawn_rem<Us>(p, *ni, out, n, rcr, br, true, nq, nd);
                if (const u64 pcl = cl & last) [[unlikely]] n = settle_promos_cold<Us>(p, *ni, out, n, pcl, bl, true, nq, nd);
                if (const u64 pcr = cr & last) [[unlikely]] n = settle_promos_cold<Us>(p, *ni, out, n, pcr, br, true, nq, nd);
            }
        }
        for (u64 pb = pawn_loop; pb; pb &= pb - 1) {
            const int from = std::countr_zero(pb);
            const u64 allowed = mask & ((pinned & bit(from)) ? line_through[K][from] : ~u64{0});
            const int one = from + fwd;

            if (!(occ & bit(one))) {
                // Non-promoting pushes, as a target set.
                u64 pushes = 0;
                if ((allowed & bit(one)) && rank_of(one) != promo_rank) pushes |= bit(one);
                const int two = one + fwd;
                const bool dbl = rank_of(from) == start_rank && !(occ & bit(two)) && (allowed & bit(two));
                if (dbl) pushes |= bit(two);
                if ((allowed & bit(one)) && rank_of(one) == promo_rank) n = push_promos(out, n, from, one);
                for (; pushes; pushes &= pushes - 1) {
                    if (out) out[n] = encode_move(from, std::countr_zero(pushes), 0);
                    n++;
                }
            }

            for (u64 caps = pawn_att[side][from] & theirs & allowed; caps; caps &= caps - 1) {
                const int to = std::countr_zero(caps);
                if (rank_of(to) == promo_rank) {
                    n = push_promos(out, n, from, to);
                } else {
                    if (out) out[n] = encode_move(from, to, 0);
                    n++;
                }
            }
        }

        // Castling: king on its home square, path empty, not through check.
        if (nchk == 0) {
            const int base = (side == WHITE) ? 0 : 56;
            const u64 rook_home = p.pieces[side][ROOK];
            if (K == base + 4) {
                if ((p.castle & (side == WHITE ? CR_WK : CR_BK)) &&
                    !(occ & (bit(base + 5) | bit(base + 6))) &&
                    (rook_home & bit(base + 7)) &&
                    !(attacked & (bit(base + 5) | bit(base + 6)))) {
                    if constexpr (Filter) {
                        const u64 ft = u64{0xF0} << base;
                        if (!(ft & (ni->soft[ROOK] | ni->soft[KING]))) {
                            nq++;
                            if (ft & (ni->pawn_sq | ni->ray_sq)) nd += null_delta<opp>(*ni, occ, ours, ft);
                        } else {
                            out[n++] = encode_move(K, base + 6, 0);
                        }
                    } else {
                        if (out) out[n] = encode_move(K, base + 6, 0);
                        n++;
                    }
                }

                if ((p.castle & (side == WHITE ? CR_WQ : CR_BQ)) &&
                    !(occ & (bit(base + 1) | bit(base + 2) | bit(base + 3))) &&
                    (rook_home & bit(base)) &&
                    !(attacked & (bit(base + 3) | bit(base + 2)))) {
                    if constexpr (Filter) {
                        const u64 ft = u64{0x1D} << base;
                        if (!(ft & (ni->soft[ROOK] | ni->soft[KING]))) {
                            nq++;
                            if (ft & (ni->pawn_sq | ni->ray_sq)) nd += null_delta<opp>(*ni, occ, ours, ft);
                        } else {
                            out[n++] = encode_move(K, base + 2, 0);
                        }
                    } else {
                        if (out) out[n] = encode_move(K, base + 2, 0);
                        n++;
                    }
                }
            }
        }
    }

    // En passant: rare, and may expose the king along a rank, so verify the king's lines directly.
    if (p.ep != NO_EP) [[unlikely]] {
        const auto& en = p.pieces[opp];
        const int cs = p.ep + (side == WHITE ? -8 : 8);
        const u64 leapers = (knight_att[K] & en[KNIGHT]) | (pawn_att[side][K] & (en[PAWN] & ~bit(cs)));
        if (!leapers) {
            const u64 eRQ = en[ROOK] | en[QUEEN], eBQ = en[BISHOP] | en[QUEEN];
            for (u64 eps = pawn_att[opp][p.ep] & p.pieces[side][PAWN]; eps; eps &= eps - 1) {
                const int from = std::countr_zero(eps);
                const u64 occ2 = occ ^ bit(from) ^ bit(cs) ^ bit(p.ep);
                if (!(rook_att(K, occ2) & eRQ) && !(bishop_att(K, occ2) & eBQ)) {
                    if (out) out[n] = encode_move(from, p.ep, 0);
                    n++;
                }
            }
        }
    }
    if constexpr (Filter) {
        if (any_q | any_c) {
            const NullPawns& pn = ni->pn;
            for (int i = 0; any_q && i < 5; i++)
                if (arrive_q[i]) nd += null_arrive(*ni, pn, arrive_q[i]) * (1 << i);
            for (int i = 0; any_c && i < 5; i++)
                if (arrive_c[i]) nd += null_arrive_capture<opp>(*ni, pn, occ, ours, arrive_c[i]) * (1 << i);
        }
        *quiet += nq;
        *delta += nd;
    }
    return n;
}

int gen_legal(Pos& p, Move* out) {
    return p.side == WHITE ? gen_impl<false, WHITE>(p, out, nullptr, 0, nullptr, nullptr)
                           : gen_impl<false, BLACK>(p, out, nullptr, 0, nullptr, nullptr);
}

template <int Us>
int gen_legal_null(Pos& p, Move* out, const NullInfo& ni, u64 pinned, u64& quiet, std::int64_t& delta) {
#if defined(VERIFY)
    if (in_check(p, Us)) {
        errln("VERIFY: gen_legal_null called in check (key {:016x})", p.key);
        std::abort();
    }
#endif
    return gen_impl<true, Us>(p, out, &ni, pinned, &quiet, &delta);
}

template int gen_legal_null<WHITE>(Pos&, Move*, const NullInfo&, u64, u64&, std::int64_t&);
template int gen_legal_null<BLACK>(Pos&, Move*, const NullInfo&, u64, u64&, std::int64_t&);


template <int Us>
int count_legal_t(const Pos& p) {
    constexpr int side = Us, opp = Us ^ 1;
    const int K = p.ksq[side];
    const u64 ours = p.occ[side], theirs = p.occ[opp], occ = p.all;
    const auto& my = p.pieces[side];
    const auto& en = p.pieces[opp];
    const u64 eRQ = en[ROOK] | en[QUEEN], eBQ = en[BISHOP] | en[QUEEN];

    // Checkers and pins in one pass over the enemy sliders aligned with the king.
    u64 checkers = (knight_att[K] & en[KNIGHT]) | (pawn_att[side][K] & en[PAWN]);
    u64 pinned = 0;
    for (u64 sn = (eRQ & rook_ray[K]) | (eBQ & bishop_ray[K]); sn; sn &= sn - 1) {
        const int s = std::countr_zero(sn);
        const u64 btw = between[K][s] & occ;
        if (!btw) checkers |= bit(s);
        else if (!(btw & (btw - 1))) pinned |= btw & ours;
    }

    constexpr int base = (side == WHITE) ? 0 : 56;
    const int rights = p.castle & (side == WHITE ? (CR_WK | CR_WQ) : (CR_BK | CR_BQ));
    const bool can_ck = !checkers && (rights & (side == WHITE ? CR_WK : CR_BK)) && K == base + 4 &&
                        !(occ & (u64{0x60} << base)) && (my[ROOK] & bit(base + 7));
    const bool can_cq = !checkers && (rights & (side == WHITE ? CR_WQ : CR_BQ)) && K == base + 4 &&
                        !(occ & (u64{0x0E} << base)) && (my[ROOK] & bit(base));
    const u64 kt = king_att[K] & ~ours;
    const u64 epw = en[PAWN];
    const u64 epatt = king_att[p.ksq[opp]] |
                      ((opp == WHITE) ? (((epw & ~FILE_A) << 7) | ((epw & ~FILE_H) << 9))
                                      : (((epw & ~FILE_A) >> 9) | ((epw & ~FILE_H) >> 7)));
    const u64 kpre = kt & ~epatt;
    u64 attacked = epatt;
    int n = 0;
    if (can_ck || can_cq) {
        attacked |= attacked_pieces_fast<opp>(p, occ ^ bit(K), K);
        n = std::popcount(kpre & ~attacked);
    } else if (kpre) {
        const u64 kpre2 = kpre & (kpre - 1);
        if (!kpre2 || !(kpre2 & (kpre2 - 1))) {
            // 1 or 2 candidate king squares: test directly with knight & ray pre-filters.
            const u64 occ_nk = occ ^ bit(K);
            const u64 eN = en[KNIGHT];
            for (u64 m = kpre; m; m &= m - 1) {
                const int s = std::countr_zero(m);
                if (!(knight_att[s] & eN) &&
                    !((eRQ & rook_ray[s]) && (rook_att(s, occ_nk) & eRQ)) &&
                    !((eBQ & bishop_ray[s]) && (bishop_att(s, occ_nk) & eBQ)))
                    n++;
            }
        } else {
            attacked |= attacked_pieces_fast<opp>(p, occ ^ bit(K), K);
            n = std::popcount(kpre & ~attacked);
        }
    }

    if (checkers & (checkers - 1)) return n;        // double check: king moves only

    const u64 bq = my[BISHOP] | my[QUEEN], rq = my[ROOK] | my[QUEEN];
    const u64 pw = my[PAWN] & ~pinned;
    constexpr u64 last = (side == WHITE) ? RANK_8 : RANK_1;

    if (checkers) {
        // Single check: only unpinned pieces reaching checkers | between can answer.
        const int chk_sq = std::countr_zero(checkers);
        const u64 btw = between[K][chk_sq];
        if (!btw) {
            // Contact, knight or pawn check: only captures of chk_sq (plus possible EP).
            const u64 up = ~pinned;
            const u64 ukn = my[KNIGHT] & up;
            if (ukn) n += std::popcount(knight_att[chk_sq] & ukn);
            const u64 ubq = bq & up;
            if (ubq & bishop_ray[chk_sq]) n += std::popcount(bishop_att(chk_sq, occ) & ubq);
            const u64 urq = rq & up;
            if (urq & rook_ray[chk_sq]) n += std::popcount(rook_att(chk_sq, occ) & urq);
            const u64 pcaps = pawn_att[opp][chk_sq] & pw;
            if (pcaps) n += std::popcount(pcaps) * ((checkers & last) ? 4 : 1);
        } else {
            const u64 mask = checkers | btw;
            for (u64 bb = my[KNIGHT] & ~pinned; bb; bb &= bb - 1)
                n += std::popcount(knight_att[std::countr_zero(bb)] & mask);
            for (u64 bb = bq & ~pinned; bb; bb &= bb - 1) {
                const int sq = std::countr_zero(bb);
                if (bishop_ray[sq] & mask) n += std::popcount(bishop_att(sq, occ) & mask);
            }
            for (u64 bb = rq & ~pinned; bb; bb &= bb - 1) {
                const int sq = std::countr_zero(bb);
                if (rook_ray[sq] & mask) n += std::popcount(rook_att(sq, occ) & mask);
            }
            u64 one, two;
            if constexpr (side == WHITE) {
                one = (pw << 8) & ~occ;
                two = ((one & RANK_3) << 8) & ~occ;
            } else {
                one = (pw >> 8) & ~occ;
                two = ((one & RANK_6) >> 8) & ~occ;
            }
            one &= btw;
            two &= btw;
            const u64 pcaps = pawn_att[opp][chk_sq] & pw;
            n += std::popcount(one | two) + std::popcount(pcaps);
            if (one & last) n += 3 * std::popcount(one & last);
            if (pcaps && (checkers & last)) n += 3 * std::popcount(pcaps);
        }
    } else {
        const u64 tgt = ~ours;
        // Unpinned pieces.
        for (u64 bb = my[KNIGHT] & ~pinned; bb; bb &= bb - 1)
            n += std::popcount(knight_att[std::countr_zero(bb)] & tgt);
        for (u64 bb = bq & ~pinned; bb; bb &= bb - 1)
            n += std::popcount(bishop_att(std::countr_zero(bb), occ) & tgt);
        for (u64 bb = rq & ~pinned; bb; bb &= bb - 1)
            n += std::popcount(rook_att(std::countr_zero(bb), occ) & tgt);

        // Unpinned pawns, set-wise.
        u64 one, two, cl, cr;
        if constexpr (side == WHITE) {
            one = (pw << 8) & ~occ;
            two = ((one & RANK_3) << 8) & ~occ;
            cl = ((pw & ~FILE_A) << 7) & theirs;
            cr = ((pw & ~FILE_H) << 9) & theirs;
        } else {
            one = (pw >> 8) & ~occ;
            two = ((one & RANK_6) >> 8) & ~occ;
            cl = ((pw & ~FILE_A) >> 9) & theirs;
            cr = ((pw & ~FILE_H) >> 7) & theirs;
        }
        n += std::popcount(one | two) + std::popcount(cl) + std::popcount(cr);
        if ((one | cl | cr) & last) [[unlikely]]
            n += 3 * (std::popcount(one & last) + std::popcount(cl & last) + std::popcount(cr & last));

        if (pinned) {
            for (u64 bb = bq & pinned; bb; bb &= bb - 1) {
                const int from = std::countr_zero(bb);
                n += std::popcount(bishop_att(from, occ) & tgt & line_through[K][from]);
            }
            for (u64 bb = rq & pinned; bb; bb &= bb - 1) {
                const int from = std::countr_zero(bb);
                n += std::popcount(rook_att(from, occ) & tgt & line_through[K][from]);
            }
            constexpr int fwd = (side == WHITE) ? 8 : -8;
            for (u64 bb = my[PAWN] & pinned; bb; bb &= bb - 1) {
                const int from = std::countr_zero(bb);
                const u64 line = line_through[K][from];
                const int to1 = from + fwd;
                if (line & bit(to1)) {                  // pinned on its file: pushes only
                    if (!(occ & bit(to1))) {
                        n++;
                        if (rank_of(from) == (side == WHITE ? 1 : 6) && !(occ & bit(to1 + fwd))) n++;
                    }
                } else {
                    const u64 caps = pawn_att[side][from] & theirs & line;
                    if (caps) n += (caps & last) ? 4 : 1;
                }
            }
        }

        if (can_ck && !(attacked & (u64{0x60} << base))) n++;
        if (can_cq && !(attacked & (u64{0x0C} << base))) n++;
    }

    // En passant: test the king's lines with both pawns lifted and ours on the target.
    if (p.ep != NO_EP) [[unlikely]] {
        const int cs = p.ep + (side == WHITE ? -8 : 8);
        const u64 leapers = (knight_att[K] & en[KNIGHT]) | (pawn_att[side][K] & en[PAWN] & ~bit(cs));
        if (!leapers) {
            for (u64 eps = pawn_att[opp][p.ep] & my[PAWN]; eps; eps &= eps - 1) {
                const u64 occ2 = occ ^ (eps & -eps) ^ bit(cs) ^ bit(p.ep);
                if (!(rook_att(K, occ2) & eRQ) && !(bishop_att(K, occ2) & eBQ)) n++;
            }
        }
    }
    return n;
}

template int count_legal_t<WHITE>(const Pos&);
template int count_legal_t<BLACK>(const Pos&);

int count_legal(const Pos& p) {
    return p.side == WHITE ? count_legal_t<WHITE>(p) : count_legal_t<BLACK>(p);
}

}  // namespace perft
