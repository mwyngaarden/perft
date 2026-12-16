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

// Legal replies after move m, counted without make/unmake. Only the bitboards,
// king square, castling rights, ep square and side that count_legal reads are
// touched, and all of them are restored. Returns -1 for moves that need the
// full make: promotions, castling and en passant. Flattened, so the leaf count
// is inlined here and works on the toggled bitboards without a call; that
// measured about 4% faster over the --bench suite.
template <int Us>
[[gnu::flatten]] std::int64_t count_after_quick(Pos& p, Move m) {
    constexpr int side = Us, opp = Us ^ 1;
    const int from = from_sq(m), to = to_sq(m);
    const int pc = p.board[from], type = piece_type(pc), cap = p.board[to];
    const int dist = std::abs(to - from);

    if (type == PAWN) {
        if (rank_of(to) == (side == WHITE ? 7 : 0) || to == p.ep) return -1;
    } else if (type == KING && dist == 2) {
        return -1;                                      // castling
    }

    const u64 bf = bit(from), bt = bit(to);
    const int old_castle = p.castle, old_ep = p.ep, old_ksq = p.ksq[side];

    p.pieces[side][type] ^= bf | bt;
    p.occ[side] ^= bf | bt;
    p.all ^= bf;
    if (cap) {
        p.pieces[opp][piece_type(cap)] ^= bt;
        p.occ[opp] ^= bt;                               // all keeps the bit for our arrival
    } else {
        p.all ^= bt;
    }
    if (type == KING) p.ksq[side] = to;
    p.castle = old_castle & castle_mask[from] & castle_mask[to];
    p.ep = NO_EP;
    if (type == PAWN && dist == 16 && (pawn_att[side][(from + to) >> 1] & p.pieces[opp][PAWN]))
        p.ep = (from + to) >> 1;
    p.side = opp;

    const std::int64_t nodes = count_legal_t<opp>(p);

    // Undo: every change above is an XOR toggle or a saved scalar.
    p.side = side;
    p.ep = old_ep;
    p.castle = old_castle;
    p.ksq[side] = old_ksq;
    p.pieces[side][type] ^= bf | bt;
    p.occ[side] ^= bf | bt;
    p.all ^= bf;
    if (cap) {
        p.pieces[opp][piece_type(cap)] ^= bt;
        p.occ[opp] ^= bt;
    } else {
        p.all ^= bt;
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
[[gnu::always_inline]] inline void null_info(Pos& p, NullInfo& ni) {
    constexpr int side = Us, opp = Us ^ 1;
    const u64 occ = p.all;
    const auto& en = p.pieces[opp];
    const int K = p.ksq[opp];

    // Opponent's reply count with us passing.
    const int old_ep = p.ep;
    p.side = opp;
    p.ep = NO_EP;
    ni.count = static_cast<u64>(count_legal_t<opp>(p));
    p.side = side;
    p.ep = old_ep;

    // Enemy pieces pinned by our sliders.
    const auto& my = p.pieces[side];
    u64 epinned = 0;
    const u64 snipers = ((my[BISHOP] | my[QUEEN]) & bishop_ray[K]) | ((my[ROOK] | my[QUEEN]) & rook_ray[K]);
    for (u64 sn = snipers; sn; sn &= sn - 1) {
        const u64 btw = between[K][std::countr_zero(sn)] & occ;
        if (btw && !(btw & (btw - 1))) epinned |= btw & p.occ[opp];
    }

    // Enemy slider reach, one entry per ray kind (a queen has two). Each keeps
    // the move count along that kind, so a change of occupancy on its rays can
    // be recounted exactly; a pinned slider only moves along its pin line.
    u64 occ_bad = 0;
    int nr = 0;
    auto add_ray = [&](int sq, bool rook) {
        const u64 att = rook ? rook_att(sq, occ) : bishop_att(sq, occ);
        const u64 line = (epinned & bit(sq)) ? line_through[K][sq] : ~u64{0};
        const u64 mask = ~p.occ[opp] & line;
        occ_bad |= att;
        ni.ray[nr++] = {att, mask, line, static_cast<std::uint8_t>(sq), rook,
                        static_cast<std::uint8_t>(std::popcount(att & mask))};
    };
    for (u64 bb = en[BISHOP] | en[QUEEN]; bb; bb &= bb - 1) add_ray(std::countr_zero(bb), false);
    for (u64 bb = en[ROOK] | en[QUEEN]; bb; bb &= bb - 1) add_ray(std::countr_zero(bb), true);
    ni.nrays = nr;
    ni.ray_sq = occ_bad;
    ni.their = p.occ[opp];
    ni.sliders = en[BISHOP] | en[ROOK] | en[QUEEN];
    ni.knights = en[KNIGHT] & ~epinned;

    // Captures are never settled next to the king (it could take back), on a
    // pinned piece, or on a corner rook that still carries a castling right.
    ni.cap_bad = king_att[K] | epinned;
    {
        const int base = (opp == WHITE) ? 0 : 56;
        if (p.castle & (opp == WHITE ? CR_WK : CR_BK)) ni.cap_bad |= bit(base + 7);
        if (p.castle & (opp == WHITE ? CR_WQ : CR_BQ)) ni.cap_bad |= bit(base);
    }

    // Squares in front of and diagonally ahead of enemy pawns.
    auto pawn_squares = [&](u64 pw) {
        if (opp == WHITE) {
            const u64 push1 = pw << 8;
            return push1 | ((push1 & ~occ & (RANK_1_BB << 16)) << 8) |
                   ((pw & ~FILE_A_BB) << 7) | ((pw & ~FILE_H_BB) << 9);
        }
        const u64 push1 = pw >> 8;
        return push1 | ((push1 & ~occ & (RANK_1_BB << 40)) >> 8) |
               ((pw & ~FILE_A_BB) >> 9) | ((pw & ~FILE_H_BB) >> 7);
    };
    const u64 upawns = en[PAWN] & ~epinned;
    const u64 pin_sq = pawn_squares(en[PAWN] & epinned), free_sq = pawn_squares(upawns);
    ni.upawns = upawns;
    ni.pawn_sq = free_sq;
    ni.pawn_base = pawn_moves(upawns, occ, p.occ[side], opp);

    // King ring: the king square and the neighbours the king could step to or
    // capture on. A neighbour holding one of its own pieces is left out: a
    // quiet move of ours can neither enter nor leave it, and whether we attack
    // it does not matter. With a castling right whose path holds none of its
    // own pieces (those would block castling whatever we play), add the squares
    // the king crosses, and for queenside b1/b8, which only has to be empty.
    u64 ring = (king_att[K] & ~p.occ[opp]) | bit(K);
    u64 ring_occ = 0;
    {
        const int base = (opp == WHITE) ? 0 : 56;
        const u64 own = p.occ[opp];
        if ((p.castle & (opp == WHITE ? CR_WK : CR_BK)) && !(own & (u64{0x60} << base)))
            ring |= u64{0x60} << base;
        if ((p.castle & (opp == WHITE ? CR_WQ : CR_BQ)) && !(own & (u64{0x0E} << base))) {
            ring |= u64{0x0C} << base;
            ring_occ |= u64{0x02} << base;
        }
    }

    // Our sliders' lines onto the ring. A slider's own reach counts only for
    // its type; the squares between any of our sliders and a ring square it is
    // aligned with count for every piece (blocking or discovering).
    u64 blines = 0, rlines = 0, kn = 0, kg = 0, pa = 0;
    for (u64 r = ring; r; r &= r - 1) {
        const int sq = std::countr_zero(r);
        blines |= bishop_att(sq, occ);
        rlines |= rook_att(sq, occ);
        kn |= knight_att[sq];
        kg |= king_att[sq];
        pa |= pawn_att[opp][sq];   // squares from which our pawns attack sq
    }
    // One x-ray level through enemy pieces from the king: pins made or broken.
    const u64 b1 = bishop_att(K, occ), r1 = rook_att(K, occ);
    ni.kb = b1 | bishop_att(K, occ ^ (b1 & p.occ[opp]));
    ni.kr = r1 | rook_att(K, occ ^ (r1 & p.occ[opp]));
    blines |= ni.kb;
    rlines |= ni.kr;

    // Squares between one of our sliders and a ring square r it is aligned
    // with, where a quiet move can change whether it attacks r (the king
    // lifted, as for king steps) or pins a piece to the king:
    //   - an open line: any square on it (a block);
    //   - one blocker of ours: that square (a discovery);
    //   - r = K with one enemy blocker (a pin): any square (a second blocker);
    //   - r = K with one blocker of each side: ours (a pin is made).
    // Other lines stay closed whatever one quiet move does.
    u64 block = 0;
    const u64 occ_nk = occ ^ bit(K), ours = p.occ[side];
    auto add_block = [&](int x, u64 rs) {
        for (; rs; rs &= rs - 1) {
            const int r = std::countr_zero(rs);
            const u64 btw = between[x][r];
            const u64 b = btw & occ_nk;
            if (!b) {
                block |= btw;
            } else if (!(b & (b - 1))) {
                block |= (r == K && !(b & ours)) ? btw : (b & ours);
            } else if (r == K && std::popcount(b) == 2 && (b & ours) && (b & p.occ[opp])) {
                block |= b & ours;
            }
        }
    };
    for (u64 bb = my[BISHOP] | my[QUEEN]; bb; bb &= bb - 1) {
        const int x = std::countr_zero(bb);
        add_block(x, ring & bishop_ray[x]);
    }
    for (u64 bb = my[ROOK] | my[QUEEN]; bb; bb &= bb - 1) {
        const int x = std::countr_zero(bb);
        add_block(x, ring & rook_ray[x]);
    }

    ni.pin_sq = pin_sq;
    ni.ring = ring;

    const u64 common = ring | ring_occ | block | pin_sq;
    ni.soft[PAWN] = common | pa;
    ni.soft[KNIGHT] = common | kn;
    ni.soft[BISHOP] = common | blines;
    ni.soft[ROOK] = common | rlines;
    ni.soft[QUEEN] = common | blines | rlines;
    ni.soft[KING] = common | kg;
    for (int t = PAWN; t <= KING; t++) ni.bad[t] = ni.soft[t] | free_sq | occ_bad;
}


// Depth 2, Us to move: children are leaves. Settled moves share one null-move
// count, adjusted by their deltas; the rest are counted directly where possible.
template <int Us>
u64 perft2(Pos& p, bool hashing) {
    std::array<Move, 256> mv;
    Undo u;
    u64 nodes = 0;
    int n;
    if (!in_check(p, Us)) {
        NullInfo ni;
        null_info<Us>(p, ni);
        u64 quiet = 0;
        std::int64_t delta = 0;
        n = gen_legal_null<Us>(p, mv.data(), ni, quiet, delta);
        nodes = static_cast<u64>(static_cast<std::int64_t>(quiet * ni.count) + delta);
    } else {
        n = gen_legal(p, mv.data());
    }
    for (int i = 0; i < n; i++) {
        const std::int64_t c = count_after_quick<Us>(p, mv[i]);
        if (c >= 0) {
            nodes += static_cast<u64>(c);
        } else {
            if (hashing) make_move(p, mv[i], u);
            else make_move_nh(p, mv[i], u);
            nodes += static_cast<u64>(count_legal_t<Us ^ 1>(p));
            unmake_move(p, mv[i], u);
        }
    }
#if defined(VERIFY)
    // Debug build: recount every child by make/unmake and compare.
    {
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
        nodes = p.side == WHITE ? perft2<WHITE>(p, hashing) : perft2<BLACK>(p, hashing);
    } else if (hashing) {
        // Children probe the table before they are made: compute every child
        // key, prefetch all their buckets, then make only the misses.
        const int n = gen_legal(p, mv.data());
        const int cd = depth - 1;
        std::array<u64, 256> keys;
        for (int i = 0; i < n; i++) {
            keys[i] = child_key(p, mv[i]);
            if (cd == 2) __builtin_prefetch(&bucket2_for(keys[i]));
            else __builtin_prefetch(&bucket_for(keys[i]));
        }
        for (int i = 0; i < n; i++) {
            u64 c;
            if (cd == 2 ? tt2_probe(keys[i], c) : tt_probe(keys[i], cd, c)) {
                nodes += c;
                continue;
            }
            make_move(p, mv[i], u);
#if defined(VERIFY)
            if (p.key != keys[i]) {
                errln("VERIFY: child_key {:016x} != {:016x}", keys[i], p.key);
                std::abort();
            }
#endif
            c = perft_body(p, cd);
            if (cd == 2) tt2_store(keys[i], c);
            else tt_store(keys[i], cd, c);
            nodes += c;
            unmake_move(p, mv[i], u);
        }
    } else {
        const int n = gen_legal(p, mv.data());
        for (int i = 0; i < n; i++) {
            make_move_nh(p, mv[i], u);
            nodes += perft_body(p, depth - 1);
            unmake_move(p, mv[i], u);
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

// A three-ply prefix: root move, reply, reply.
struct Task {
    std::array<Move, 3> m;
};

// Enumerate every legal three-ply prefix as a task. Restores p on return.
// Three plies (not two) give enough tasks that threads finish at similar times.
std::vector<Task> build_tasks(Pos& p) {
    std::vector<Task> tasks;
    tasks.reserve(4096);
    std::array<Move, 256> mv1, mv2, mv3;
    Undo u1, u2;

    const int n1 = gen_legal(p, mv1.data());
    for (int i = 0; i < n1; i++) {
        make_move(p, mv1[i], u1);
        const int n2 = gen_legal(p, mv2.data());
        for (int j = 0; j < n2; j++) {
            make_move(p, mv2[j], u2);
            const int n3 = gen_legal(p, mv3.data());
            for (int k = 0; k < n3; k++) tasks.push_back(Task{{mv1[i], mv2[j], mv3[k]}});
            unmake_move(p, mv2[j], u2);
        }
        unmake_move(p, mv1[i], u1);
    }
    return tasks;
}

struct Job {
    Pos root;
    const std::vector<Task>& tasks;
    int depth;
    std::atomic<std::size_t> next{0};   // shared work index
};

// Each worker takes tasks from the shared index until none remain.
u64 worker(Job& job) {
    Pos p = job.root;
    Undo u1, u2, u3;
    u64 sum = 0;

    for (;;) {
        const std::size_t i = job.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= job.tasks.size()) break;
        const Task& t = job.tasks[i];
        make_move(p, t.m[0], u1);
        make_move(p, t.m[1], u2);
        make_move(p, t.m[2], u3);
        sum += perft(p, job.depth - 3);
        unmake_move(p, t.m[2], u3);
        unmake_move(p, t.m[1], u2);
        unmake_move(p, t.m[0], u1);
    }
    return sum;
}

}  // namespace

// Top-level perft: splits across g_threads when it pays off (depth >= 4).
u64 perft_root(Pos& root, int depth) {
    if (g_threads <= 1 || depth < 4) return perft(root, depth);

    const std::vector<Task> tasks = build_tasks(root);
    if (tasks.empty()) return 0;

    Job job{root, tasks, depth};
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
