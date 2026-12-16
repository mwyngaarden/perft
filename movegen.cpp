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

// Squares attacked by side c with occupancy occ, exact near the enemy king k
// (callers read only those squares); pawns are done set-wise.
template <int c>
inline u64 attacked_fast(const Pos& p, u64 occ, int k) {
    const auto& pc = p.pieces[c];
    const u64 pw = pc[PAWN];
    u64 a = king_att[p.ksq[c]];
    a |= (c == WHITE) ? (((pw & ~FILE_A) << 7) | ((pw & ~FILE_H) << 9))
                      : (((pw & ~FILE_A) >> 9) | ((pw & ~FILE_H) >> 7));
    for (u64 bb = pc[KNIGHT] & zone_knight[k]; bb; bb &= bb - 1) a |= knight_att[std::countr_zero(bb)];
    for (u64 bb = (pc[ROOK] | pc[QUEEN]) & zone_rook[k]; bb; bb &= bb - 1) a |= rook_att(std::countr_zero(bb), occ);
    for (u64 bb = (pc[BISHOP] | pc[QUEEN]) & zone_bishop[k]; bb; bb &= bb - 1) a |= bishop_att(std::countr_zero(bb), occ);
    return a;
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

// Null-move counting for a slider of type t on from: those of the targets tg
// that neither check nor pin and change no other attack on the king ring. They
// change only mobility, which is the caller's to count, and the king's own
// moves, whose change is added to nd. Returns 0 when too few to be worth it.
template <int Us>
[[gnu::noinline]] u64 settle_king(const Pos& p, const NullInfo& ni, int t, int from, u64 tg, std::int64_t& nd) {
    constexpr int opp = Us ^ 1;
    const int K = p.ksq[opp];
    const u64 fb = bit(from), occ = p.all, ours = p.occ[Us], theirs = p.occ[opp];
    const u64 hard = bit(K) | ni.pin_sq | (t != ROOK ? ni.kb : 0) | (t != BISHOP ? ni.kr : 0);
    if (fb & hard) return 0;
    u64 k = tg & ~hard & ~(theirs & ni.cap_bad);
    if (std::popcount(k) < 3) return 0;

    // The other sliders: ring squares they attack, and the squares where our
    // move could change that or a pin (as in null_info).
    u64 block = 0, att = 0;
    const u64 occ_nk = occ ^ bit(K);
    auto add = [&](int x, u64 rs) {
        for (; rs; rs &= rs - 1) {
            const int r = std::countr_zero(rs);
            const u64 btw = between[x][r], b = btw & occ_nk;
            if (!b) {
                block |= btw;
                att |= bit(r);
            } else if (!(b & (b - 1))) {
                block |= (r == K && !(b & ours)) ? btw : (b & ours);
            } else if (r == K && std::popcount(b) == 2 && (b & ours) && (b & theirs)) {
                block |= b & ours;
            }
        }
    };
    const auto& my = p.pieces[Us];
    for (u64 bb = (my[BISHOP] | my[QUEEN]) & ~fb; bb; bb &= bb - 1) {
        const int x = std::countr_zero(bb);
        add(x, ni.ring & bishop_ray[x]);
    }
    for (u64 bb = (my[ROOK] | my[QUEEN]) & ~fb; bb; bb &= bb - 1) {
        const int x = std::countr_zero(bb);
        add(x, ni.ring & rook_ray[x]);
    }
    k &= ~block;
    if ((fb & block) || std::popcount(k) < 3) return 0;

    const u64 pw = p.pieces[Us][PAWN];
    att |= king_att[p.ksq[Us]];
    att |= (Us == WHITE) ? (((pw & ~FILE_A) << 7) | ((pw & ~FILE_H) << 9))
                         : (((pw & ~FILE_A) >> 9) | ((pw & ~FILE_H) >> 7));
    for (u64 bb = p.pieces[Us][KNIGHT] & zone_knight[K]; bb; bb &= bb - 1) att |= knight_att[std::countr_zero(bb)];

    auto slide = [&](int sq, u64 o) {
        o ^= bit(K);
        return (t != ROOK ? bishop_att(sq, o) : 0) | (t != BISHOP ? rook_att(sq, o) : 0);
    };
    const int base = king_moves<opp>(p, K, att | slide(from, occ), occ);
    for (u64 m = k; m; m &= m - 1) {
        const int to = std::countr_zero(m);
        const u64 tb = bit(to), occ2 = (occ ^ fb) | tb;
        nd += king_moves<opp>(p, K, att | slide(to, occ2), occ2) - base;
    }
    return k;
}

}  // namespace

// Legal move generator. With Filter, quiet moves and captures that null-move
// counting can settle (see NullInfo) are counted in quiet instead of written
// to out, and their changes to the reply count summed in delta. Promotions,
// castling, en passant and double pushes that hand the opponent an en-passant
// capture are always written.
template <bool Filter, int Us>
int gen_impl(Pos& p, Move* out, const NullInfo* ni, u64* quiet, std::int64_t* delta) {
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
    [[maybe_unused]] auto settle = [&](int t, int from, u64& tg) {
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
        if (t >= BISHOP && t <= QUEEN && std::popcount(tg) >= 3) {
            // Not for a slider already on a line of their king.
            const u64 lines = (t != ROOK ? ni->kb : 0) | (t != BISHOP ? ni->kr : 0);
            if (!(fb & lines)) {
                const u64 k = settle_king<Us>(p, *ni, t, from, tg, nd);
                tg ^= k;
                d |= k & ~occ;
                c |= k & theirs;
            }
        }
        if (!(d | c)) return;
        nq += std::popcount(d) + std::popcount(c);
        if (fb & (ni->pawn_sq | ni->ray_sq)) {
            u64 jq, jc;
            const int df = null_vacate(*ni, occ, ours, opp, fb, jq, jc);
            for (u64 j = d & jq; j; j &= j - 1) nd += null_delta(*ni, occ, ours, opp, fb | (j & -j));
            for (u64 j = c & jc; j; j &= j - 1) {
                const int to = std::countr_zero(j);
                nd += null_capture_delta(*ni, occ, ours, opp, fb, bit(to), piece_type(p.board[to]));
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
    // paths. Built only when a king step or castling is possible at all, since
    // many nodes (e.g. a king boxed in by its own pawns) need neither.
    const int kbase = (side == WHITE) ? 0 : 56;
    const bool can_castle_k = (K == kbase + 4) && (p.castle & (side == WHITE ? CR_WK : CR_BK)) &&
                              !(occ & (bit(kbase + 5) | bit(kbase + 6)));
    const bool can_castle_q = (K == kbase + 4) && (p.castle & (side == WHITE ? CR_WQ : CR_BQ)) &&
                              !(occ & (bit(kbase + 1) | bit(kbase + 2) | bit(kbase + 3)));
    const u64 attacked = ((king_att[K] & ~ours) || can_castle_k || can_castle_q)
                             ? attacked_fast<opp>(p, occ_nk, K)
                             : 0;

    u64 kt = king_att[K] & ~ours & ~attacked;
    if constexpr (Filter) {
        if (!nchk) settle(KING, K, kt);
    }
    for (; kt; kt &= kt - 1) {
        if (out) out[n] = encode_move(K, std::countr_zero(kt), 0);
        n++;
    }

    if (nchk < 2) {   // a double check can only be answered by the king
        // Pinned pieces: a single blocker on a line from the king to an enemy slider.
        u64 pinned = 0;
        const u64 snipers = ((p.pieces[opp][ROOK] | p.pieces[opp][QUEEN]) & rook_ray[K]) |
                            ((p.pieces[opp][BISHOP] | p.pieces[opp][QUEEN]) & bishop_ray[K]);
        for (u64 sn = snipers; sn; sn &= sn - 1) {
            const int s = std::countr_zero(sn);
            const u64 btw = between[K][s] & occ;
            if (btw && !(btw & (btw - 1)) && (btw & ours)) pinned |= btw;
        }

        // Squares that resolve a single check: the checker or a blocker.
        u64 mask = ~u64{0};
        if (nchk == 1) mask = checkers | between[K][std::countr_zero(checkers)];

        // Knights, bishops, rooks, queens.
        for (int t = KNIGHT; t <= QUEEN; t++) {
            for (u64 bb = p.pieces[side][t]; bb; bb &= bb - 1) {
                const int from = std::countr_zero(bb);
                u64 att;
                if (t == KNIGHT) att = knight_att[from];
                else if (t == BISHOP) att = bishop_att(from, occ);
                else if (t == ROOK) att = rook_att(from, occ);
                else att = rook_att(from, occ) | bishop_att(from, occ);

                u64 tg = att & ~ours & mask;
                if (pinned & bit(from)) tg &= line_through[K][from];
                if constexpr (Filter) {
                    if (!nchk) settle(t, from, tg);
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
                auto emit = [&](u64 tg, int back) {
                    for (; tg; tg &= tg - 1) {
                        const int to = std::countr_zero(tg);
                        out[n++] = encode_move(to - back, to, 0);
                    }
                };
                auto emit_promos = [&](u64 tg, int back) {
                    for (; tg; tg &= tg - 1) {
                        const int to = std::countr_zero(tg);
                        n = push_promos(out, n, to - back, to);
                    }
                };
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
                const u64 h1 = one & ~bad & ~fw(bad, 8), h2 = two & ~bad & ~fw(bad, 16);
                nq += std::popcount(h1) + std::popcount(h2);
                one ^= h1;
                two ^= h2;
                const int b1 = (side == WHITE) ? 8 : -8, b2 = 2 * b1;
                const u64 s1 = one & ~soft & ~fw(soft, 8), s2 = two & ~soft & ~fw(soft, 16);
                nq += std::popcount(s1) + std::popcount(s2);
                // Pawns whose own square matters go one by one, the rest as sets.
                const u64 dep = ni->pawn_sq | ni->ray_sq;
                add_set(arrive_q, any_q, s1 & ~fw(dep, 8));
                add_set(arrive_q, any_q, s2 & ~fw(dep, 16));
                for (u64 d = s1 & fw(dep, 8); d; d &= d - 1) {
                    const int to = std::countr_zero(d);
                    nd += null_delta(*ni, occ, ours, opp, bit(to) | bit(to - b1));
                }
                for (u64 d = s2 & fw(dep, 16); d; d &= d - 1) {
                    const int to = std::countr_zero(d);
                    nd += null_delta(*ni, occ, ours, opp, bit(to) | bit(to - b2));
                }
                emit(one ^ s1, b1);
                emit((two ^ s2) | two_keep, b2);
                emit_promos(promo1, b1);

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
                    nd += null_capture_delta(*ni, occ, ours, opp, bit(to - bl), bit(to), piece_type(p.board[to]));
                }
                for (u64 d = dr & fw(dep, sr); d; d &= d - 1) {
                    const int to = std::countr_zero(d);
                    nd += null_capture_delta(*ni, occ, ours, opp, bit(to - br), bit(to), piece_type(p.board[to]));
                }
                emit(cl & ~last & ~dl, bl);
                emit(cr & ~last & ~dr, br);
                emit_promos(cl & last, bl);
                emit_promos(cr & last, br);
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
                    if (out) out[n] = encode_move(K, base + 6, 0);
                    n++;
                }

                if ((p.castle & (side == WHITE ? CR_WQ : CR_BQ)) &&
                    !(occ & (bit(base + 1) | bit(base + 2) | bit(base + 3))) &&
                    (rook_home & bit(base)) &&
                    !(attacked & (bit(base + 3) | bit(base + 2)))) {
                    if (out) out[n] = encode_move(K, base + 2, 0);
                    n++;
                }
            }
        }
    }

    // En passant: rare, and may expose the king along a rank, so verify by make.
    if (p.ep != NO_EP) {
        for (u64 eps = pawn_att[opp][p.ep] & p.pieces[side][PAWN]; eps; eps &= eps - 1) {
            const int from = std::countr_zero(eps);
            const Move m = encode_move(from, p.ep, 0);
            Undo u;
            make_move(p, m, u);
            const bool legal = !in_check(p, side);
            unmake_move(p, m, u);
            if (legal) {
                if (out) out[n] = m;
                n++;
            }
        }
    }
    if constexpr (Filter) {
        if (any_q | any_c) {
            NullPawns pn{};
            if ((any_q | any_c) & ni->pawn_sq) pn = null_pawns(ni->upawns, occ, opp);
            for (int i = 0; any_q && i < 5; i++)
                if (arrive_q[i]) nd += null_arrive(*ni, pn, arrive_q[i]) * (1 << i);
            for (int i = 0; any_c && i < 5; i++)
                if (arrive_c[i]) nd += null_arrive_capture(*ni, pn, occ, ours, opp, arrive_c[i]) * (1 << i);
        }
        *quiet += nq;
        *delta += nd;
    }
    return n;
}

int gen_legal(Pos& p, Move* out) {
    return p.side == WHITE ? gen_impl<false, WHITE>(p, out, nullptr, nullptr, nullptr)
                           : gen_impl<false, BLACK>(p, out, nullptr, nullptr, nullptr);
}

template <int Us>
int gen_legal_null(Pos& p, Move* out, const NullInfo& ni, u64& quiet, std::int64_t& delta) {
#if defined(VERIFY)
    if (in_check(p, Us)) {
        errln("VERIFY: gen_legal_null called in check (key {:016x})", p.key);
        std::abort();
    }
#endif
    return gen_impl<true, Us>(p, out, &ni, &quiet, &delta);
}

template int gen_legal_null<WHITE>(Pos&, Move*, const NullInfo&, u64&, std::int64_t&);
template int gen_legal_null<BLACK>(Pos&, Move*, const NullInfo&, u64&, std::int64_t&);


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

    const int rights = p.castle & (side == WHITE ? (CR_WK | CR_WQ) : (CR_BK | CR_BQ));
    const u64 kt = king_att[K] & ~ours;
    const u64 attacked = (kt || rights) ? attacked_fast<opp>(p, occ ^ bit(K), K) : 0;
    int n = std::popcount(kt & ~attacked);

    if (checkers & (checkers - 1)) return n;        // double check: king moves only

    u64 mask = ~u64{0};
    if (checkers) mask = checkers | between[K][std::countr_zero(checkers)];
    const u64 tgt = ~ours & mask;
    const u64 bq = my[BISHOP] | my[QUEEN], rq = my[ROOK] | my[QUEEN];

    // Unpinned pieces. (A pinned piece can never answer a check.)
    for (u64 bb = my[KNIGHT] & ~pinned; bb; bb &= bb - 1)
        n += std::popcount(knight_att[std::countr_zero(bb)] & tgt);
    for (u64 bb = bq & ~pinned; bb; bb &= bb - 1)
        n += std::popcount(bishop_att(std::countr_zero(bb), occ) & tgt);
    for (u64 bb = rq & ~pinned; bb; bb &= bb - 1)
        n += std::popcount(rook_att(std::countr_zero(bb), occ) & tgt);

    // Unpinned pawns, set-wise.
    const u64 pw = my[PAWN] & ~pinned;
    u64 one, two, cl, cr, last;
    if (side == WHITE) {
        one = (pw << 8) & ~occ;
        two = ((one & RANK_3) << 8) & ~occ;
        cl = (pw & ~FILE_A) << 7;
        cr = (pw & ~FILE_H) << 9;
        last = RANK_8;
    } else {
        one = (pw >> 8) & ~occ;
        two = ((one & RANK_6) >> 8) & ~occ;
        cl = (pw & ~FILE_A) >> 9;
        cr = (pw & ~FILE_H) >> 7;
        last = RANK_1;
    }
    one &= mask;
    two &= mask;
    cl &= theirs & mask;
    cr &= theirs & mask;
    n += std::popcount(one | two) + std::popcount(cl) + std::popcount(cr);   // one, two: different ranks
    if ((one | cl | cr) & last)
        n += 3 * (std::popcount(one & last) + std::popcount(cl & last) + std::popcount(cr & last));

    if (!checkers) {
        if (pinned) {
            for (u64 bb = bq & pinned; bb; bb &= bb - 1) {
                const int from = std::countr_zero(bb);
                n += std::popcount(bishop_att(from, occ) & tgt & line_through[K][from]);
            }
            for (u64 bb = rq & pinned; bb; bb &= bb - 1) {
                const int from = std::countr_zero(bb);
                n += std::popcount(rook_att(from, occ) & tgt & line_through[K][from]);
            }
            const int fwd = (side == WHITE) ? 8 : -8;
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

        if (rights) {
            const int base = (side == WHITE) ? 0 : 56;
            if (K == base + 4) {
                if ((rights & (CR_WK | CR_BK)) && !(occ & (u64{0x60} << base)) &&
                    (my[ROOK] & bit(base + 7)) && !(attacked & (u64{0x60} << base)))
                    n++;
                if ((rights & (CR_WQ | CR_BQ)) && !(occ & (u64{0x0E} << base)) &&
                    (my[ROOK] & bit(base)) && !(attacked & (u64{0x0C} << base)))
                    n++;
            }
        }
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
