// JORO 3.4-nnue, output buckets (king zones x phase): nets with scheme 1 in the header; scheme 0 nets (net1) still load.
// JORO 3.4-nnue (single file with the network inside): build with  -DEVALFILE=\"nets/net1.nnue\"  (GCC/Clang, Linux) and the
//   network is part of the executable and loaded at start; the EvalFile option (default <internal>) can still load another file.
// JORO 3.4-nnue: NNUE evaluation (768 -> HID x2 -> 1, CReLU/SCReLU, lazy incremental accumulators) + self-play data generation.
//   UCI options EvalFile <path> / UseNNUE; without a network (or UseNNUE false) the hand-crafted evaluation of JORO 3.3 is used
//   and the search is identical to 3.3. Commands: 'datagen ...' (also ./joro datagen ... on the command line), 'nnue ...'.
//   The hand-crafted attack terms (attackAdv) still drive the sacrifice-aware pruning / king-first ordering of the search.
//   Build for speed: g++ -std=c++17 -O3 -march=native -pthread -o joro JOROv5.cpp   (-DNNUE_H=256 for another hidden size,
//   -DNNUE_CHECK compares every incremental accumulator with a full refresh).
// JORO 3.3-qhunt: QUEEN HUNT, played for the KING. The CM method (A + B + C) applied to the enemy queen:
//   B : the queen is threatened (capturing her wins material).   A : she has no safe square.
//   C : no other move saves her (capture of the attacker, interposition, defence, counter-check).
//   F_QHUNT (eval)    : a hunted queen scores mostly for what it does to HER KING: if no safe square lets her keep guarding it
//                       and our men are already near that king, the king is weak.
//   F_QHUNT (ordering): quiet moves that safely attack the enemy queen are searched earlier.
//   UCI 'qh [N]'      : A/B/C report, then KING FIRST (mate search), then the df-pn solver proves a queen win in <= N moves.
//   -DNO_QHUNT removes the eval and ordering parts (same search as JORO 3.2).
// JORO 3.2-kfirst: KING ATTACK FIRST. When JORO creates an advantage, the attack on the enemy king (king danger, mating net,
// cage, hunt, condition C, files, batteries, absent defenders, stuck king) comes first; the small advantages come after.
//   F_KFE (eval)    : while an attack is on the board the small terms (mobility, double squares, outposts, files, bishop pair,
//                     pawn structure, weak pawns) are scaled down (to KF_CUT % off at full attack) and the net king attack
//                     gets KF_BOOST % extra.
//   F_KFO (ordering): safe checks and quiet moves that bring a NEW piece onto the king zone are searched before other quiets.
//   F_KFL (pruning, ON since v3, -DNO_KFL switches it off) : those moves are reduced less by LMR, and safe checks are not pruned by the late-move / futility rules.
//   -DNO_KFIRST removes all of it (same search as JORO 3.1); -DNO_KFE -DNO_KFO remove one; -DWITH_KFL adds the third.
//   The five new weights are TUNE[16..20], so they can be SPSA-tuned with the others.
// JORO 3.1: JORO 3.0 + SPSA-tuned advantage weights (six of the sixteen runtime weights in TUNE[] moved; the rest stay at the JORO 3.0 value).
//   THR_T 126 (threat), THR_L 128 (loose piece), TRAP 73, PIN 122, THR_OPP 131 (threats made by the other side), KA_DEF 79.
//   Measured against JORO 3.0 (self-play, 5000 nodes/move, 1920 games): +8 Elo, 95% interval -6..+21 -> a small, NOT proven gain.
//   TUNE[] holds every weight (percent, 100 = JORO 3.0) and can be tuned again with SPSA; see spsa.cpp.
// JORO 3.0: merge of JOROv24 (1.9-pos) and JOROv29 (2.3-eff) into one clean file. JOROv29 already contains everything of JOROv24;
// this version also removes every term whose default weight is 0 (compiled out unless a -DWITH_xxx switch is given):
//   F_STR (strong-square attackers), F_CONN (connected rooks, CONN_W), F_EFFX (move effect, EFFX_G), F_DIAG (strong diagonal)
//   and the ATK_Q extra weight (ATK_Q - 4 = 0). The default engine plays exactly as JOROv29 (same bench node counts).
// JORO 2.3-eff: advantage over material. Material is only one advantage among many; what wins is the advantage the position holds.
//   F_COMP : compensation. The side that is behind in material gets credit for its dynamic advantage (king attack, pressure,
//            threats, pins, trapped men): the more it is behind, the more that advantage counts (COMP_Q quarters, 0 = off).
//   F_SACP : sacrifice-aware pruning. When the side to move holds a king attack (attackAdv >= SAC_T), moves that land next
//            to the enemy king are not pruned by SEE / futility / late-move rules: a sacrifice there is an attack, not a blunder.
//   'adv' now prints the material balance and the compensation too. -DNO_COMP -DNO_SACP switch each off.
// JORO 2.2-kat: the advantage hunter now puts the KING ATTACK first (F_KAT): does JORO have the advantage against the enemy king?
//   kingAtk(): pressure on the open / half-open files around the enemy king (rook + queen on the h-file ...), diagonal batteries
//   aimed at it, and defenders that cannot come back (queen gone to grab a rook on a1 ...). The generic piece-threat terms
//   (hanging piece, trapped piece) fade out when the side that owns those pieces has an attack on our king (a sacrifice is not
//   a mistake when the attack pays): gate 128 - kd. THR_STM_Q / THR_OPP_Q (quarters) weight the threats made by the side to
//   move (qsearch already sees its captures) and by the other side. 'adv' prints the king-attack report. -DNO_KAT removes it.
// JORO 2.1-adv: JORO 2.0-bring + 'advantage hunter' (F_ADV): see and exploit every advantage on the board.
//   opponent piece   : F_THR threats + loose pieces, trapped pieces (attacked, no safe square); F_PIN pins to king / queen
//   opponent position: F_WEAKP backward + loose enemy pawns (and our own connected pawns)
//   opponent plan    : F_PPK passed pawns: king proximity, free path, blockade, rook behind the passer
//   JORO position    : F_CONV converting an advantage (mop-up against a bare king, unstoppable passer in pawn endings)
//   opponent move    : F_TEMPO side-to-move initiative; F_RECAP recapture extension; F_PP7 pawn-on-7th extension (PV only)
//   Every term has a switch (-DNO_ADV removes all; NO_THR NO_TRAP NO_PIN NO_WEAKP NO_PPK NO_CONV NO_TEMPO NO_RECAP NO_PP7).
//   UCI debug: 'adv' prints the advantage report of both sides, 'eval' prints the static evaluation.
// JORO 2.0-bring: JORO 1.9-pos + 'bring all the pieces into the game': F_REINF (second-wave attackers; -DNO_REINF removes it; REINF_W weight).
// JORO 1.9-pos: JORO 1.8-hunt + king danger refinement F_CHK (a safe check beside the king must be guarded, condition C)
// (-DNO_CHK removes it).
// JORO 1.8-hunt: JORO 1.7-cage (JOROv20) + hunt: a check that leaves the king a cage of at most HUNT_N squares, whose walls are
// guarded twice at least HUNT_SOL times, is extended one more ply when at most HUNT_MAXD plies remain (F_HUNT; -DNO_HUNT removes it).
// JORO 1.7-cage: JORO 1.7 + cage (enemy king region walled by our own control, F_CAGE; -DNO_CAGE removes it).
// JORO 1.7: JORO 1.6 (JOROv15) made faster, same evaluation terms: attack sets are computed once per evaluation and shared by the
// mating net, king danger and positional terms (~10% faster per node), and pawn structure is cached by pawn bitboards
// (thread-local; NO_PHASH disables it). Passed-pawn bonus is now summed before the endgame scaling (tiny rounding change).
// JORO 1.6: JORO 1.5 (JOROv14) + anti-king-safe (king danger: attackers on the enemy king zone, weak zone squares,
// safe checking squares) and the old mating-net bonus reduced to one third (it overlapped with the new terms and
// cost Elo at full strength). Switches: F_KD (king danger), MN_DIV (mating-net divisor), NO_MN (no mating net).
#define F_KD
#ifndef NO_QHUNT
#define F_QHUNT
#endif
#ifndef QH_W
#define QH_W 100       // weight of the queen-hunt term, percent
#endif
#ifndef QH_ORD
#define QH_ORD 6000    // ordering bonus for a safe quiet attack on the enemy queen
#endif
#ifndef QH_GAIN
#define QH_GAIN 200    // net material the solver must win for a hunt to count
#endif
#ifndef NO_KFIRST
#ifndef NO_KFE
#define F_KFE
#endif
#ifndef NO_KFO
#define F_KFO
#endif
#ifndef NO_KFL        // on since v3: finds quiet sacrifices such as 1.Ne6 much sooner; -DNO_KFL switches it off
#define F_KFL
#endif
#endif
#ifndef KF_T
#define KF_T (TUNE[16])        // king-attack value (cp) from which the small advantages start to fade
#endif
#ifndef KF_R
#define KF_R 120       // ... and reach their minimum KF_R cp later
#endif
#ifndef KF_CUT
#define KF_CUT (TUNE[17])      // percent removed from the small terms at full attack
#endif
#ifndef KF_BOOST
#define KF_BOOST (TUNE[18])    // percent extra on the net king attack
#endif
#ifndef NO_CAGE
#define F_CAGE
#endif
#ifndef NO_REINF
#define F_REINF
#endif
#ifndef NO_CHK
#define F_CHK
#endif
#ifndef NO_HUNT
#define F_HUNT
#endif
#ifndef NO_ADV
#define F_ADV
#ifndef NO_KAT
#define F_KAT
#ifndef NO_COMP
#define F_COMP
#endif
// F_KSAC (king sacrifice): the main search never SEE-prunes a "losing" capture that lands next to the enemy king,
//   even before an attack exists (F_SACP only protects moves once attackAdv >= SAC_T, so the FIRST sacrifice that
//   opens the king was thrown away: e.g. 1.Nd4 cxd4 2.Bxh7+ was never seen). -DNO_KSAC switches it off.
#ifndef NO_KSAC
#define F_KSAC
#endif
// F_MATEVERIFY (v4): a mate score of the alpha-beta search is only a claim (pruning on the defender's side can make a mate
//   look shorter than it is, or not exist). It is proven with the df-pn solver (every defender reply is tried) before it is
//   reported or ends the search; unproven claims are reported as "cp 3000" and the search goes on. -DNO_MATEVERIFY: off.
#ifndef NO_MATEVERIFY
#define F_MATEVERIFY
#endif
#ifndef KSAC_PLY
#define KSAC_PLY 8        // F_KSAC only this close to the root (ply); deeper the normal pruning applies
#endif
#ifndef NO_SACP
#define F_SACP
#endif
#ifndef COMP_Q
#define COMP_Q 2
#endif
#ifndef SAC_T
#define SAC_T (TUNE[13])
#endif
#endif
#ifndef THR_STM_Q
#define THR_STM_Q 4
#endif
#ifndef THR_OPP_Q
#define THR_OPP_Q 4
#endif
#ifndef NO_THR
#define F_THR
#endif
#ifndef NO_TRAP
#define F_TRAP
#endif
#ifndef NO_PIN
#define F_PIN
#endif
#ifndef NO_WEAKP
#define F_WEAKP
#endif
#ifndef NO_PPK
#define F_PPK
#endif
#ifndef NO_CONV
#define F_CONV
#endif
#ifndef NO_TEMPO
#define F_TEMPO
#endif
#ifndef NO_RECAP
#define F_RECAP
#endif
#ifndef NO_PP7
#define F_PP7
#endif
#endif
#define MN_DIV 3
#ifndef MN_DIV
#define MN_DIV 1
#endif
#ifndef KS_DIV
#define KS_DIV 1
#endif
// JORO 1.5: JORO 1.4 (JOROv13) + double-square control (squares in the enemy half hit twice and not guarded by enemy pawns).
// Positional terms: mobility, outposts (strong squares), open files, bishop pair, king shelter, pawn structure, double squares.
// Each term has a switch (NO_xxx disables it).
#define F_DBL
#ifndef NO_MOB
#define F_MOB
#endif
#ifndef NO_BP
#define F_BP
#endif
#ifndef NO_OUT
#define F_OUT
#endif
#ifndef NO_FILE
#define F_FILE
#endif
#ifndef NO_KS
#define F_KS
#endif
#ifndef NO_PAWN
#define F_PAWN
#endif
// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 JORO authors
//
// JORO - single-file UCI chess engine (search + the JORO checkmate search).
//
// Contents : bitboards + magic bitboards, legal move generation (perft-verified), Zobrist hashing,
//            SEE, transposition table, iterative deepening PVS with aspiration windows, quiescence,
//            null move, reverse futility, LMR, late move pruning, killers + history, staged move picker,
//            temporary hand-crafted evaluation (material + piece-square tables).
//
// Build    : g++ -std=c++17 -O3 -march=native -pthread -o joro JORO.cpp
// Run      : ./joro            (speaks UCI; works in Cute Chess / Arena / any UCI GUI)
// Extras   : go perft N | go mate N | cm | qh [N] | bench [depth] | d | adv | eval | setoption name <Hash|Clear Hash|Threads|Move Overhead|Ponder> [value X]

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// SPSA-tunable weights. 0 THR_T 1 THR_L 2 TRAP 3 PIN 4 PASS 5 KA_FILE 6 KA_BATT 7 KA_DEF 8 KA_CENT 9 COMP 10 THR_STM 11 THR_OPP
//                      12 TEMPO 13 SAC_T 14 KD_DIV 15 KD_CAP   (0..12 and 9..11 are percent, 100 = default)
//                      16 KF_T 17 KF_CUT 18 KF_BOOST 19 KF_ORD_CHK/100 20 KF_ORD_JOIN/100
static int TUNE[21] = {126, 128, 73, 122, 100, 100, 100, 79, 100, 100, 100, 131, 100, 60, 16, 260, 40, 50, 20, 160, 60};

// ============================== board ==============================
// JORO - board.h : bitboard position, move encoding, legal move generation

namespace joro {

using U64 = uint64_t;
using Move = uint16_t;

enum Color { WHITE, BLACK };
enum Piece { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE };

// Move = from(6) | to(6)<<6 | flag(4)<<12
enum MoveFlag {
    QUIET = 0, DOUBLE_PUSH = 1, KING_CASTLE = 2, QUEEN_CASTLE = 3,
    CAPTURE = 4, EP = 5,
    PROMO_N = 8, PROMO_B = 9, PROMO_R = 10, PROMO_Q = 11  // |4 => promo-capture
};

inline int  moveFrom(Move m)  { return m & 63; }
inline int  moveTo(Move m)    { return (m >> 6) & 63; }
inline int  moveFlag(Move m)  { return m >> 12; }
inline Move makeMove(int f, int t, int fl) { return Move(f | (t << 6) | (fl << 12)); }
inline bool isCapture(Move m) { return moveFlag(m) & 4; }
inline bool isPromo(Move m)   { return moveFlag(m) & 8; }

struct MoveList {
    Move m[256];
    int n = 0;
    void add(Move mv) { m[n++] = mv; }
};

enum { CR_WK = 1, CR_WQ = 2, CR_BK = 4, CR_BQ = 8 };

struct Undo { int captured, castle, ep, halfmove; U64 key; };

struct Position {
    U64 pieces[2][6];
    U64 occ[2];
    uint8_t board[64];   // piece type or NO_PIECE
    int stm;
    int castle;
    int ep;              // en-passant target square or -1
    int halfmove, fullmove;
    U64 key;             // Zobrist hash (incremental)

    void clear();
    bool setFen(const std::string& fen);
    std::string fen() const;
    void setStart();

    U64 all() const { return occ[0] | occ[1]; }
    int kingSq(int c) const { return __builtin_ctzll(pieces[c][KING]); }

    bool attacked(int sq, int by) const;
    bool inCheck() const { return attacked(kingSq(stm), stm ^ 1); }

    void make(Move m, Undo& u);        // assumes pseudo-legal
    void make(Move m);                 // convenience (no undo)
    void unmake(Move m, const Undo& u);
    void makeNull(Undo& u);
    void unmakeNull(const Undo& u);
    void computeKey();
    void genPseudo(MoveList& out, bool capsOnly = false) const;
    // Staged generation: caps = captures + all promotions, quiets = non-promo quiet moves + castling.
    void genMoves(MoveList& out, bool caps, bool quiets) const;
    // True iff m would be produced by genPseudo() in this position (safe for untrusted TT/killer moves).
    bool isPseudoLegal(Move m) const;
    // After make(): true if the side that just moved did not leave its king in check.
    bool moverSafe() const { return !attacked(kingSq(stm ^ 1), stm); }
    void genLegal(MoveList& out) const;

    U64 attackersTo(int sq, U64 occupied) const;
    // Static exchange evaluation: true if the capture sequence on m's target square gains >= threshold.
    bool see(Move m, int threshold) const;

    Move parseMove(const std::string& s) const;   // 0 if illegal / invalid

    void put(int c, int pt, int sq);
    void remove(int c, int pt, int sq);
};

void initTables();
std::string moveToStr(Move m);
U64 perft(Position& p, int depth);

}  // namespace joro


// ============================== eval (interface) ====================
// JORO - eval.h : evaluation interface. Search only talks to evaluate();
// a NNUE backend will later replace the body of evaluate() (no HCE mixing).

namespace joro {
constexpr int PIECE_VALUE[6] = {100, 320, 330, 500, 900, 0};
// Score in centipawns from the side-to-move's point of view.
int evaluate(const Position& pos);
int attackAdv(const Position& pos, int c);   // king-attack advantage of side c (danger + pressure + mating net), for the search
}


// ============================== NNUE (inference) ====================
// JORO - nnue.h : efficiently updatable neural network evaluation.
//
// Architecture : 768 inputs -> HID (accumulator, one per perspective) -> activation -> 1 output.
//   input feature = (piece colour relative to the perspective) x (piece type) x (square, flipped for Black), no king buckets.
//   The two accumulators are concatenated as [side to move | other side] and multiplied by the output weights.
// Activation   : act 0 = CReLU  clamp(x, 0, QA)       act 1 = SCReLU  clamp(x, 0, QA)^2
// Quantisation : accumulator and l0 weights in units of 1/QA, l1 weights in units of 1/QB, l1 bias in units of 1/(QA*QB).
//   CReLU : out = sum(crelu(a) * w) + bias                       SCReLU : out = sum(screlu(a) * w) / QA + bias
//   centipawns = out * SCALE / (QA * QB)          (the trainer must use  sigmoid(cp / SCALE)  as the win probability)
// Output buckets: the output layer has one set of weights per bucket (scheme in the header; 0 = a single set).
//   scheme 1 "king zones x phase": 27 buckets = (zone of the king of the side to move, 3) x (zone of the other king, 3) x (phase, 3).
//   zone  = file of the king: 0 long (a-c), 1 centre (d-e), 2 short (f-h)  -> opposite castling, same side, uncastled kings...
//   phase = knights+bishops+rooks+queens of both sides: 0 when >= 10, 1 when 5..9, 2 when <= 4.
//   bucket = (zone_us * 3 + zone_them) * 3 + phase.   The trainer (train_nnue.py, bucket_of) uses exactly the same function.
// File format  : little endian. Header 8 x uint32 { 'JNUE', version = 1, HID, act, QA, QB, SCALE, scheme }, then
//   int16 l0w[768][HID]   (feature-major: feature * HID + i)      int16 l0b[HID]
//   int16 l1w[NB][2 * HID]  (per bucket: first HID = side to move, next HID = other side)      int32 l1b[NB]      (NB = 1 or 27)
// The hidden size is a compile-time constant (-DNNUE_H=256 ...) so that the loops vectorise.

namespace joro {
namespace nn {

#ifndef NNUE_H
#define NNUE_H 128
#endif
constexpr int HID = NNUE_H;
constexpr int NFEAT = 768;
constexpr uint32_t MAGIC = 0x45554E4Au;   // bytes 'J' 'N' 'U' 'E'
constexpr uint32_t VERSION = 1;
constexpr int NB_KINGPHASE = 27;     // buckets of scheme 1
constexpr int NB_MAX = NB_KINGPHASE;

struct Net {
    alignas(64) int16_t l0w[NFEAT * HID];
    alignas(64) int16_t l0b[HID];
    alignas(64) int16_t l1w[NB_MAX * 2 * HID];
    int32_t l1b[NB_MAX] = {};
    int qa = 255, qb = 64, scale = 400, act = 0, scheme = 0, nb = 1;
};

struct Acc { alignas(64) int16_t v[2][HID]; };   // [perspective][i]

// What a move changed, recorded right after Position::make() so the accumulator can be updated later (lazily).
struct Rec {
    int8_t kind = 1;                    // 0 = null move (accumulator unchanged), 1 = normal move
    int8_t us = 0, moved = 0, placed = 0, cap = 0;
    int8_t from = 0, to = 0, capSq = -1, rookFrom = -1, rookTo = -1;
};

inline Net* netp = nullptr;             // loaded network (shared, read-only while searching)
inline bool enabled = true;             // UCI "UseNNUE"
inline std::string netInfo;

inline bool active() { return netp != nullptr && enabled; }

inline int featIdx(int persp, int c, int pt, int sq) {
    return (c != persp ? 384 : 0) + pt * 64 + (persp == WHITE ? sq : (sq ^ 56));
}
inline const int16_t* W(int f) { return netp->l0w + (size_t)f * HID; }

inline void refresh(const Position& pos, Acc& a) {
    for (int p = 0; p < 2; p++) std::memcpy(a.v[p], netp->l0b, sizeof(int16_t) * HID);
    for (int c = 0; c < 2; c++)
        for (int pt = 0; pt < 6; pt++) {
            U64 b = pos.pieces[c][pt];
            while (b) {
                const int sq = __builtin_ctzll(b); b &= b - 1;
                for (int p = 0; p < 2; p++) {
                    const int16_t* w = W(featIdx(p, c, pt, sq));
                    int16_t* d = a.v[p];
                    for (int i = 0; i < HID; i++) d[i] = (int16_t)(d[i] + w[i]);
                }
            }
        }
}

// dst = src with the move r applied (fused: one pass over the accumulator per perspective).
inline void update(Acc& dst, const Acc& src, const Rec& r) {
    for (int p = 0; p < 2; p++) {
        int16_t* __restrict d = dst.v[p];
        const int16_t* __restrict s = src.v[p];
        const int16_t* a0 = W(featIdx(p, r.us, r.placed, r.to));
        const int16_t* s0 = W(featIdx(p, r.us, r.moved, r.from));
        if (r.rookFrom >= 0) {            // castling: king and rook move
            const int16_t* a1 = W(featIdx(p, r.us, ROOK, r.rookTo));
            const int16_t* s1 = W(featIdx(p, r.us, ROOK, r.rookFrom));
            for (int i = 0; i < HID; i++) d[i] = (int16_t)(s[i] + a0[i] + a1[i] - s0[i] - s1[i]);
        } else if (r.capSq >= 0) {        // capture (also en passant and promotion-capture)
            const int16_t* s1 = W(featIdx(p, r.us ^ 1, r.cap, r.capSq));
            for (int i = 0; i < HID; i++) d[i] = (int16_t)(s[i] + a0[i] - s0[i] - s1[i]);
        } else {
            for (int i = 0; i < HID; i++) d[i] = (int16_t)(s[i] + a0[i] - s0[i]);
        }
    }
}

// Output bucket of a position (see the description at the top of this module).
inline int bucketOf(const Position& pos) {
    if (netp->scheme == 0) return 0;
    const int us = pos.stm, them = us ^ 1;
    const int fu = __builtin_ctzll(pos.pieces[us][KING]) & 7;
    const int ft = __builtin_ctzll(pos.pieces[them][KING]) & 7;
    const int zu = (fu >= 3) + (fu >= 5), zt = (ft >= 3) + (ft >= 5);
    int npm = 0;
    for (int c = 0; c < 2; c++)
        for (int pt = KNIGHT; pt <= QUEEN; pt++) npm += __builtin_popcountll(pos.pieces[c][pt]);
    const int ph = 2 - (npm >= 5) - (npm >= 10);
    return (zu * 3 + zt) * 3 + ph;
}

// Network output in centipawns from the point of view of the side to move.
inline int output(const Acc& a, int stm, int bucket) {
    const int16_t* us = a.v[stm];
    const int16_t* th = a.v[stm ^ 1];
    const int16_t* w = netp->l1w + (size_t)bucket * 2 * HID;
    const int qa = netp->qa;
    int64_t sum = 0;
    if (netp->act == 0) {
        int32_t s = 0;
        for (int i = 0; i < HID; i++) {
            int x = us[i], y = th[i];
            x = x < 0 ? 0 : (x > qa ? qa : x);
            y = y < 0 ? 0 : (y > qa ? qa : y);
            s += x * w[i] + y * w[HID + i];
        }
        sum = s;
    } else {
        for (int i = 0; i < HID; i++) {
            int x = us[i], y = th[i];
            x = x < 0 ? 0 : (x > qa ? qa : x);
            y = y < 0 ? 0 : (y > qa ? qa : y);
            sum += (int64_t)(x * (int)w[i]) * x + (int64_t)(y * (int)w[HID + i]) * y;
        }
        sum /= qa;
    }
    sum += netp->l1b[bucket];
    int64_t cp = sum * netp->scale / ((int64_t)qa * netp->qb);
    return (int)std::max<int64_t>(-30000, std::min<int64_t>(30000, cp));
}

// Evaluation without an accumulator stack (slow, used outside the search and for checking).
inline int evalScratch(const Position& pos) {
    Acc a;
    refresh(pos, a);
    return output(a, pos.stm, bucketOf(pos));
}

inline void unload() { delete netp; netp = nullptr; netInfo.clear(); }

// Loads a network from memory (layout described at the top of this module); `name` is only used in messages.
inline bool loadMem(const unsigned char* data, size_t size, const std::string& name, std::string& msg) {
    uint32_t h[8];
    if (size < sizeof h) { msg = "file too short"; return false; }
    std::memcpy(h, data, sizeof h);
    if (h[0] != MAGIC) { msg = "not a JORO network (bad magic)"; return false; }
    if (h[1] != VERSION) { msg = "unsupported network version " + std::to_string(h[1]); return false; }
    if ((int)h[2] != HID) {
        msg = "network hidden size " + std::to_string(h[2]) + " but this build uses " + std::to_string(HID) +
              " (compile with -DNNUE_H=" + std::to_string(h[2]) + ")";
        return false;
    }
    if (h[3] > 1 || (int)h[4] < 1 || (int)h[4] > 32767 || (int)h[5] < 1 || (int)h[6] < 1) { msg = "bad header values"; return false; }
    if (h[7] > 1) { msg = "unknown output bucket scheme " + std::to_string(h[7]) + " (this build knows 0 and 1)"; return false; }
    const int nb = h[7] == 0 ? 1 : NB_KINGPHASE;
    const size_t expect = sizeof h + 2 * ((size_t)NFEAT * HID + HID + (size_t)nb * 2 * HID) + 4 * (size_t)nb;
    if (size != expect) { msg = "wrong file size " + std::to_string(size) + " (expected " + std::to_string(expect) + ")"; return false; }
    std::unique_ptr<Net> n(new Net);
    n->act = (int)h[3]; n->qa = (int)h[4]; n->qb = (int)h[5]; n->scale = (int)h[6]; n->scheme = (int)h[7]; n->nb = nb;
    const unsigned char* p = data + sizeof h;
    std::memcpy(n->l0w, p, sizeof(int16_t) * NFEAT * HID); p += sizeof(int16_t) * NFEAT * HID;
    std::memcpy(n->l0b, p, sizeof(int16_t) * HID);         p += sizeof(int16_t) * HID;
    std::memcpy(n->l1w, p, sizeof(int16_t) * nb * 2 * HID); p += sizeof(int16_t) * nb * 2 * HID;
    std::memcpy(n->l1b, p, sizeof(int32_t) * nb);
    delete netp;
    netp = n.release();
    netInfo = name + " (hidden " + std::to_string(HID) + ", " + (netp->act ? "SCReLU" : "CReLU") + ", QA " +
              std::to_string(netp->qa) + ", QB " + std::to_string(netp->qb) + ", scale " + std::to_string(netp->scale) +
              (netp->scheme ? ", output buckets: king zones x phase (27))" : ", single output)");
    msg = netInfo;
    return true;
}

inline bool load(const std::string& path, std::string& msg) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { msg = "cannot open " + path; return false; }
    const std::streamoff size = f.tellg();
    f.seekg(0);
    std::vector<unsigned char> buf((size_t)size);
    f.read((char*)buf.data(), size);
    if (!f) { msg = "read error"; return false; }
    return loadMem(buf.data(), buf.size(), path, msg);
}

// Embedded network: compile with  -DEVALFILE=\"path/to/net.nnue\"  (path relative to the directory the compiler runs in,
// or absolute). The file is put in the executable by the assembler (.incbin), so the engine is a single file.
#ifdef EVALFILE
#if !defined(__linux__) || !defined(__GNUC__)
#error "EVALFILE (embedded network) is implemented for GCC/Clang on Linux; elsewhere use the EvalFile UCI option"
#endif
__asm__(".section .rodata\n"
        ".balign 64\n"
        ".global joro_net_begin\n"
        "joro_net_begin:\n"
        ".incbin \"" EVALFILE "\"\n"
        ".global joro_net_end\n"
        "joro_net_end:\n"
        ".byte 0\n"
        ".previous\n");
extern "C" const unsigned char joro_net_begin[];
extern "C" const unsigned char joro_net_end[];
constexpr bool HAS_EMBEDDED = true;
inline bool loadEmbedded(std::string& msg) {
    return loadMem(joro_net_begin, (size_t)(joro_net_end - joro_net_begin), "embedded " EVALFILE, msg);
}
#else
constexpr bool HAS_EMBEDDED = false;
inline bool loadEmbedded(std::string& msg) { msg = "this build has no embedded network"; return false; }
#endif

// Random network with small weights: only for testing the plumbing (incremental update, file format, speed).
inline bool writeRandom(const std::string& path, uint64_t seed, int act, int scheme = 0) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const int nb = scheme == 0 ? 1 : NB_KINGPHASE;
    const uint32_t h[8] = {MAGIC, VERSION, (uint32_t)HID, (uint32_t)act, 255, 64, 400, (uint32_t)scheme};
    f.write((const char*)h, sizeof h);
    uint64_t s = seed;
    auto rnd = [&](int range) {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return (int)(z % (uint64_t)(2 * range + 1)) - range;
    };
    std::vector<int16_t> w0((size_t)NFEAT * HID), b0(HID), w1((size_t)nb * 2 * HID);
    for (auto& x : w0) x = (int16_t)rnd(40);
    for (auto& x : b0) x = (int16_t)rnd(20);
    for (auto& x : w1) x = (int16_t)rnd(30);
    std::vector<int32_t> b1(nb);
    for (auto& x : b1) x = rnd(2000);
    f.write((const char*)w0.data(), w0.size() * 2);
    f.write((const char*)b0.data(), b0.size() * 2);
    f.write((const char*)w1.data(), w1.size() * 2);
    f.write((const char*)b1.data(), b1.size() * 4);
    return (bool)f;
}

}  // namespace nn
}  // namespace joro


// ============================== JORO checkmate (interface) =========
// JORO specification: CM = A + B + C, with the defender to move.
//   B : the king is in check (only the attacking side can bring this about).
//   A : the king has no escape square (covered by attacker pieces, or blocked by its own pieces).
//   C : the check cannot be answered otherwise: no capture of the checker, no interposition
//       (against a double check only a king move helps).
// The solver is a depth-limited df-pn (proof-number search). The attacker needs ONE move that
// works, the defender must be refuted on EVERY reply; the fewer replies A and C leave to the
// defender, the sooner a line is examined. Preparation (quiet) moves and removing a blocker or a
// defender are ordinary moves of the tree.
namespace joro {

struct CMInfo {
    U64 checkers = 0;        // B: attacker pieces giving check
    U64 escapes = 0;         // legal king destinations (A holds when empty)
    U64 ownBlocked = 0;      // squares next to the king occupied by the defender's own pieces
    U64 covered = 0;         // other squares next to the king that the attacker controls
    int captures = 0;        // legal non-king captures of a checker
    int blocks = 0;          // legal interpositions
    bool A() const { return escapes == 0; }
    bool B() const { return checkers != 0; }
    bool C() const { return captures == 0 && blocks == 0; }
    bool mate() const { return A() && B() && C(); }
};
CMInfo analyzeCM(const Position& pos);   // the side to move is the defender

// Queen hunt: the same A, B, C, with the queen in the place of the king.
struct QHInfo {
    int queen = -1;          // square of the hunted queen (-1: no queen)
    U64 attackers = 0;       // B: enemy men whose capture of the queen wins material
    U64 escapes = 0;         // safe queen destinations (A holds when empty)
    U64 ownBlocked = 0;      // own pieces closing her lines
    U64 covered = 0;         // squares she reaches but where she would be lost
    U64 leavesKing = 0;      // safe squares from which she no longer guards her king
    int captures = 0;        // moves that save her by taking an attacker
    int blocks = 0;          // other saving moves (interposition, defence, counter-check)
    bool A() const { return queen >= 0 && escapes == 0; }
    bool B() const { return attackers != 0; }
    bool C() const { return captures == 0 && blocks == 0; }
    bool trapped() const { return A() && B() && C(); }
};
QHInfo analyzeQH(const Position& pos);   // the side to move owns the hunted queen

struct CMResult {
    bool found = false;
    std::vector<Move> pv;    // attacker move first, ends with the mating move
    U64 nodes = 0;
    int plies = 0;             // proven bound: the mate takes at most this many plies against any defence
    int movesToMate() const { return (plies + 1) / 2; }
};

class CMSolver {
public:
    // Looks for a forced mate by the side to move in at most maxMoves moves.
    // history: Zobrist keys of the game, last = current position. abort() is polled regularly.
    CMResult solve(const Position& root, int maxMoves, U64 nodeLimit,
                   const std::vector<U64>& history, const std::function<bool()>& abort);
private:
    struct Entry { U64 key = 0; uint32_t pn = 1, dn = 1; int16_t dist = 0; };
    static constexpr uint32_t INFPN = 1u << 30;
    static constexpr size_t SIZE = 1u << 20;
    std::vector<Entry> table;
    std::vector<U64> path;
    Position pos;
    U64 nodes = 0, limit = 0, generation = 0;
public:
    enum Goal { KING, QUEEN_HUNT };
    Goal goal = KING;              // QUEEN_HUNT: prove that the enemy queen is won (a mate also counts)
    bool complete = true;          // false: skip the unfiltered pass (fast, may miss mates that need a quiet move)
    int quietReplies = 3;          // quiet move kept when it leaves the defender at most this many replies
private:
    bool checksOnly = false, stop = false, qfilter = false;
    const std::function<bool()>* abortFn = nullptr;

    int matBase = 0;                               // attacker's material balance at the root (queen hunt)
    static int balance(const Position& pos, int c);
    Move queenWin(Position& p) const;              // a legal queen capture that leaves us QH_GAIN ahead, or 0

    // A-progress: squares next to the enemy king that are free (not its own piece) and not covered by `c`.
    static int holes(const Position& pos, int c);
    U64 slotKey(U64 key, int depth) const;
    bool lookup(U64 key, int depth, Entry& out) const;
    void save(U64 key, int depth, uint32_t pn, uint32_t dn, int dist);
    void mid(int depth, bool orNode, uint32_t thPn, uint32_t thDn);
    bool prove(int depth);
    void extractPv(int depth, std::vector<Move>& pv);
};

}  // namespace joro


// ============================== search (interface) ==================
// JORO - search.h : iterative deepening PVS with TT, qsearch, null move, LMR.

namespace joro {

constexpr int MAX_PLY = 128;
constexpr int MATE = 32000;
constexpr int MATE_BOUND = MATE - 300;

struct Limits {
    int depth = 64;
    long long movetime = 0, wtime = 0, btime = 0, winc = 0, binc = 0;
    int movestogo = 0;
    long long nodes = 0;
    bool infinite = false;
    bool ponder = false;
    int mate = 0;                       // "go mate N": run only the checkmate solver
    bool timed() const { return movetime > 0 || wtime != 0 || btime != 0; }
};

// What a TT slot stores besides the key: 8 bytes, packed into one 64-bit word.
struct TTData {
    Move move;
    int16_t score;
    int16_t eval;       // static eval (VALUE_NONE if unknown / in check)
    int8_t depth;       // 0 = quiescence entry
    uint8_t genFlag;    // generation(5) << 3 | pv(1) << 2 | bound(2)
};
static_assert(sizeof(TTData) == 8, "TTData must pack into one 64-bit word");

// Lockless slot (XOR trick): keyx = key ^ data. If two threads interleave their writes the
// check keyx ^ data == key fails and the slot simply reads as a miss. 16 bytes; 4 slots = one 64-byte bucket.
struct TTEntry {
    std::atomic<U64> keyx{0};
    std::atomic<U64> data{0};
};

// Transposition table shared by all search threads.
struct TT {
    std::vector<TTEntry> table;
    U64 mask = 0;
    uint8_t generation = 0;   // 5 bits, bumped once per search by the main thread only

    void resize(size_t mb);
    void clear();
    void prefetch(U64 key) const { __builtin_prefetch(&table[key & mask & ~3ULL]); }
    TTEntry* probe(U64 key, TTData& out, bool& hit);      // returns the slot to store into (hit or victim)
    void store(TTEntry* e, U64 key, Move m, int score, int eval, int depth, int flag, bool pv, int ply);
    int hashfull() const;
};

class Searcher {
    friend struct MovePicker;
public:
    // owner = true allocates the default 64 MB table; helper threads (owner = false) share the main one.
    explicit Searcher(bool owner = true);
    void setHashMB(size_t mb);
    void setThreads(int n);                 // Lazy SMP: n-1 helper threads search the same root, sharing the TT
    int threads() const { return 1 + (int)helpers.size(); }
    void newGame();
    // keys: Zobrist keys of the game so far, last element = current position.
    Move think(Position& pos, const Limits& lim, std::vector<U64> keys);

    std::atomic<bool> stopFlag{false};
    std::atomic<bool> pondering{false};   // "go ponder": clocks are ignored until "ponderhit"
    int moveOverhead = 10;                // ms reserved per move for GUI/engine latency (UCI "Move Overhead")
    int seldepth = 0;                     // deepest ply reached (incl. qsearch) in the current iteration
    Move ponderMove = 0;                  // 2nd PV move of the last accepted iteration
    bool quiet = false;
    U64 nodes = 0;
    int lastScore = 0;   // score (cp, side-to-move view) of the last completed iteration
    U64 totalNodes() const;               // own nodes + (periodically published) nodes of the helper threads

private:
    TT ownTT;
    CMSolver cm;
    // Background mate hunter: runs on its own thread beside the normal search and never takes time from it.
    // It only ever stops the search when it has PROVEN a forced mate (exact solver), then that line is played.
    CMSolver bgCM;
    std::atomic<bool> cmHit{false}, cmStop{false};
    std::vector<Move> cmPv;
    int cmPlies = 0;
public:
    bool cmBackground = true;                // UCI "MateThread"
    // mate verification (F_MATEVERIFY): cache of the last claim, and the time already spent on proofs
    bool vValid = false, vOk = false;
    int vScore = 0;
    Move vBest = 0;
    CMResult vRes;
    long long vSpent = 0;
    bool verifyMate(Position& pos, int score, Move best, CMResult& out);
private:
    bool runCM(Position& pos, const Limits& lim, Move& best);
    TT* tt = &ownTT;                         // helpers point at the main searcher's table
    std::vector<std::unique_ptr<Searcher>> helpers;
    std::atomic<bool> helpersStop{false};    // main -> helpers: stop searching
    const std::atomic<bool>* extStop = nullptr;   // (helpers) points at the main searcher's helpersStop
    std::atomic<U64> nodesPub{0};            // nodes, published every 2048 nodes for totalNodes()
    int helperId = 0;                        // 0 = main thread
    int staticEval[MAX_PLY + 4];       // static eval per ply (VALUE_NONE when in check / unknown)
    Move killers[MAX_PLY][2];
    int history[2][64][64];
    std::vector<int16_t> contHist;           // [prevPiece][prevTo][piece][to]: continuation history (1 and 2 plies back)
    int16_t captHist[6][64][6];              // [piece][to][victim]
    int movedPiece[MAX_PLY + 4];             // piece type moved at each ply (6 = null move / none)
    int movedTo[MAX_PLY + 4];
    // Correction history: learns how far the static eval tends to be from the search result for a given
    // pawn structure / material balance, and shifts the eval accordingly. Grain: 1/32 cp.
    static constexpr int CORR_SIZE = 16384, CORR_GRAIN = 32;
    int16_t corrPawn[2][CORR_SIZE];
    int16_t corrMat[2][CORR_SIZE];
    int corrIndexPawn(const Position& pos) const;
    int corrIndexMat(const Position& pos) const;
    int correctedEval(const Position& pos, int raw) const;
    void updateCorrection(const Position& pos, int depth, int diff);
    U64 rootNodes[4096];                     // nodes spent per root move in the current iteration (time management)
    Move pv[MAX_PLY][MAX_PLY];
    int pvLen[MAX_PLY];
    int lmr[64][64];
    std::vector<U64> keys;
    bool stopped = false;
    long long softMs = 0, hardMs = 0, maxNodes = 0;
    std::chrono::steady_clock::time_point t0;

    int hashfull() const { return tt->hashfull(); }
    void clearState();                       // history + killers
    void prepareHelper(const std::vector<U64>& k, int id, const std::atomic<bool>* stop);
    Move iterate(Position& pos, int maxDepth, bool isMain, bool timed, Move best);
    long long elapsedMs() const;
    void checkTime();
    bool isRepetition(const Position& pos) const;
    bool isDraw(const Position& pos) const;
    int cutoffCnt[MAX_PLY + 4] = {};
    int rootDepth = 0;                       // depth of the current iteration (limits extensions)
    int nmpMinPly = 0;                       // null move disabled below this ply during verification
    int scoreMove(const Position& pos, Move m, Move ttMove, int ply) const;
    int search(Position& pos, int depth, int alpha, int beta, int ply, bool nullOk, bool cutNode, Move excluded = 0);
    int quietScore(const Position& pos, Move m, int ply) const;
    int capScore(const Position& pos, Move m) const;
    void updateQuiet(const Position& pos, int ply, Move m, int bonus);
    void updateCapt(const Position& pos, Move m, int bonus);
    void updatePrior(const Position& pos, int ply, int bonus);
    int movedFrom[MAX_PLY + 4] = {};
    bool movedQuiet[MAX_PLY + 4] = {};
    int qsearch(Position& pos, int alpha, int beta, int ply);
    // NNUE: accumulator stack (one per ply), updated lazily from the moves recorded by nnPush
    nn::Acc nnAcc[MAX_PLY + 4];
    nn::Rec nnRec[MAX_PLY + 4];
    bool nnDirty[MAX_PLY + 4] = {};
    void nnRoot(const Position& pos);
    void nnPush(int ply, const Position& after, Move m, const Undo& u);
    void nnNull(int ply);
    void nnEnsure(int ply);
    int evalPos(const Position& pos, int ply);
};

}  // namespace joro


// ============================== board (implementation) ==============
namespace joro {

static U64 knightAtt[64], kingAtt[64], pawnAtt[2][64];
static int castleMask[64];
static U64 zPiece[2][6][64], zCastle[16], zEp[64], zSide;

static inline U64 bit(int sq) { return 1ULL << sq; }

// Classical ray attacks (correctness first; magic bitboards come later).
static U64 slide(int sq, U64 occ, const int dr[4], const int df[4]) {
    U64 a = 0;
    for (int d = 0; d < 4; d++) {
        int r = sq / 8 + dr[d], f = sq % 8 + df[d];
        while (r >= 0 && r < 8 && f >= 0 && f < 8) {
            int s = r * 8 + f;
            a |= bit(s);
            if (occ & bit(s)) break;
            r += dr[d]; f += df[d];
        }
    }
    return a;
}
static const int RDR[4] = {1, -1, 0, 0}, RDF[4] = {0, 0, 1, -1};
static const int BDR[4] = {1, 1, -1, -1}, BDF[4] = {1, -1, 1, -1};

// ---- Magic bitboards (magics are searched at startup with a fixed seed) ----
struct Magic { U64 mask, magic; U64* att; int shift; };
static Magic rookM[64], bishopM[64];
static U64 rookTable[102400], bishopTable[5248];

static U64 rngState = 0x9E3779B97F4A7C15ULL;
static U64 rnd() {
    rngState ^= rngState >> 12; rngState ^= rngState << 25; rngState ^= rngState >> 27;
    return rngState * 2685821657736338717ULL;
}

static void initMagics(bool rook) {
    Magic* M = rook ? rookM : bishopM;
    U64* table = rook ? rookTable : bishopTable;
    const int* dr = rook ? RDR : BDR;
    const int* df = rook ? RDF : BDF;
    static U64 occs[4096], refs[4096];
    static int epoch[4096];
    int attempt = 0, offset = 0;
    for (int sq = 0; sq < 64; sq++) {
        int r = sq / 8, f = sq % 8;
        U64 edges = ((0xFFULL | (0xFFULL << 56)) & ~(0xFFULL << (8 * r))) |
                    ((0x0101010101010101ULL | (0x0101010101010101ULL << 7)) & ~(0x0101010101010101ULL << f));
        U64 mask = slide(sq, 0, dr, df) & ~edges;
        int bits = __builtin_popcountll(mask), size = 1 << bits;
        int n = 0; U64 sub = 0;
        do { occs[n] = sub; refs[n] = slide(sq, sub, dr, df); n++; sub = (sub - mask) & mask; } while (sub);
        M[sq].mask = mask; M[sq].shift = 64 - bits; M[sq].att = table + offset; offset += size;
        for (;;) {
            U64 m = rnd() & rnd() & rnd();
            if (__builtin_popcountll((mask * m) >> 56) < 6) continue;
            attempt++;
            bool ok = true;
            for (int i = 0; i < n && ok; i++) {
                int idx = int((occs[i] * m) >> M[sq].shift);
                if (epoch[idx] != attempt) { epoch[idx] = attempt; M[sq].att[idx] = refs[i]; }
                else if (M[sq].att[idx] != refs[i]) ok = false;
            }
            if (ok) { M[sq].magic = m; break; }
        }
    }
}

static inline U64 rookAtt(int sq, U64 occ) {
    const Magic& m = rookM[sq];
    return m.att[((occ & m.mask) * m.magic) >> m.shift];
}
static inline U64 bishopAtt(int sq, U64 occ) {
    const Magic& m = bishopM[sq];
    return m.att[((occ & m.mask) * m.magic) >> m.shift];
}

void initTables() {
    static bool done = false;
    if (done) return;
    done = true;
    static const int kn[8][2] = {{1,2},{2,1},{-1,2},{-2,1},{1,-2},{2,-1},{-1,-2},{-2,-1}};
    for (int s = 0; s < 64; s++) {
        int r = s / 8, f = s % 8;
        knightAtt[s] = kingAtt[s] = pawnAtt[0][s] = pawnAtt[1][s] = 0;
        for (auto& k : kn) {
            int nr = r + k[0], nf = f + k[1];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) knightAtt[s] |= bit(nr * 8 + nf);
        }
        for (int dr = -1; dr <= 1; dr++)
            for (int df = -1; df <= 1; df++) {
                if (!dr && !df) continue;
                int nr = r + dr, nf = f + df;
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kingAtt[s] |= bit(nr * 8 + nf);
            }
        for (int df = -1; df <= 1; df += 2) {
            if (f + df < 0 || f + df > 7) continue;
            if (r < 7) pawnAtt[WHITE][s] |= bit((r + 1) * 8 + f + df);
            if (r > 0) pawnAtt[BLACK][s] |= bit((r - 1) * 8 + f + df);
        }
        castleMask[s] = 15;
    }
    castleMask[4]  &= ~(CR_WK | CR_WQ);
    castleMask[0]  &= ~CR_WQ;
    castleMask[7]  &= ~CR_WK;
    castleMask[60] &= ~(CR_BK | CR_BQ);
    castleMask[56] &= ~CR_BQ;
    castleMask[63] &= ~CR_BK;
    initMagics(true);
    initMagics(false);
    for (int c = 0; c < 2; c++) for (int p = 0; p < 6; p++) for (int q = 0; q < 64; q++) zPiece[c][p][q] = rnd();
    for (int i = 0; i < 16; i++) zCastle[i] = rnd();
    for (int i = 0; i < 64; i++) zEp[i] = rnd();
    zSide = rnd();
}

void Position::clear() {
    for (int c = 0; c < 2; c++) {
        occ[c] = 0;
        for (int p = 0; p < 6; p++) pieces[c][p] = 0;
    }
    for (int i = 0; i < 64; i++) board[i] = NO_PIECE;
    stm = WHITE; castle = 0; ep = -1; halfmove = 0; fullmove = 1; key = 0;
}

void Position::put(int c, int pt, int sq) {
    pieces[c][pt] |= bit(sq); occ[c] |= bit(sq); board[sq] = (uint8_t)pt; key ^= zPiece[c][pt][sq];
}
void Position::remove(int c, int pt, int sq) {
    pieces[c][pt] &= ~bit(sq); occ[c] &= ~bit(sq); board[sq] = NO_PIECE; key ^= zPiece[c][pt][sq];
}

bool Position::setFen(const std::string& fen) {
    clear();
    std::istringstream ss(fen);
    std::string bd, side, cr, eps;
    if (!(ss >> bd >> side >> cr >> eps)) return false;
    int r = 7, f = 0;
    for (char ch : bd) {
        if (ch == '/') { r--; f = 0; continue; }
        if (isdigit((unsigned char)ch)) { f += ch - '0'; continue; }
        int c = isupper((unsigned char)ch) ? WHITE : BLACK;
        int pt;
        switch (tolower(ch)) {
            case 'p': pt = PAWN; break;   case 'n': pt = KNIGHT; break;
            case 'b': pt = BISHOP; break; case 'r': pt = ROOK; break;
            case 'q': pt = QUEEN; break;  case 'k': pt = KING; break;
            default: return false;
        }
        if (r < 0 || f > 7) return false;
        put(c, pt, r * 8 + f);
        f++;
    }
    // Exactly one king per side (more than one would break kingSq()).
    if (!pieces[WHITE][KING] || !pieces[BLACK][KING]) return false;
    if ((pieces[WHITE][KING] & (pieces[WHITE][KING] - 1)) || (pieces[BLACK][KING] & (pieces[BLACK][KING] - 1))) return false;
    stm = (side == "b") ? BLACK : WHITE;
    // The side NOT to move must not be in check, otherwise its king could be "captured" and kingSq() would read an empty board.
    if (attacked(kingSq(stm ^ 1), stm)) return false;
    for (char ch : cr) {
        if (ch == 'K') castle |= CR_WK;
        if (ch == 'Q') castle |= CR_WQ;
        if (ch == 'k') castle |= CR_BK;
        if (ch == 'q') castle |= CR_BQ;
    }
    if (eps != "-" && eps.size() == 2) ep = (eps[1] - '1') * 8 + (eps[0] - 'a');
    if (!(ss >> halfmove)) halfmove = 0;
    if (!(ss >> fullmove)) fullmove = 1;
    computeKey();
    return true;
}

void Position::computeKey() {
    key = 0;
    for (int c = 0; c < 2; c++)
        for (int p = 0; p < 6; p++) {
            U64 b = pieces[c][p];
            while (b) { key ^= zPiece[c][p][__builtin_ctzll(b)]; b &= b - 1; }
        }
    key ^= zCastle[castle];
    if (ep >= 0) key ^= zEp[ep];
    if (stm == BLACK) key ^= zSide;
}

void Position::makeNull(Undo& u) {
    u.ep = ep; u.key = key; u.halfmove = halfmove;
    if (ep >= 0) key ^= zEp[ep];
    ep = -1; key ^= zSide; stm ^= 1; halfmove++;
}
void Position::unmakeNull(const Undo& u) {
    stm ^= 1; ep = u.ep; key = u.key; halfmove = u.halfmove;
}

void Position::setStart() {
    setFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

std::string Position::fen() const {
    static const char* sym = "pnbrqk";
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int e = 0;
        for (int f = 0; f < 8; f++) {
            int sq = r * 8 + f, pt = board[sq];
            if (pt == NO_PIECE) { e++; continue; }
            if (e) { s += char('0' + e); e = 0; }
            char ch = sym[pt];
            if (occ[WHITE] & bit(sq)) ch = (char)toupper(ch);
            s += ch;
        }
        if (e) s += char('0' + e);
        if (r) s += '/';
    }
    s += stm == WHITE ? " w " : " b ";
    if (!castle) s += "-";
    else {
        if (castle & CR_WK) s += 'K';
        if (castle & CR_WQ) s += 'Q';
        if (castle & CR_BK) s += 'k';
        if (castle & CR_BQ) s += 'q';
    }
    s += " ";
    if (ep < 0) s += "-";
    else { s += char('a' + ep % 8); s += char('1' + ep / 8); }
    s += " " + std::to_string(halfmove) + " " + std::to_string(fullmove);
    return s;
}

bool Position::attacked(int sq, int by) const {
    U64 a = all();
    if (pawnAtt[by ^ 1][sq] & pieces[by][PAWN]) return true;
    if (knightAtt[sq] & pieces[by][KNIGHT]) return true;
    if (kingAtt[sq] & pieces[by][KING]) return true;
    if (bishopAtt(sq, a) & (pieces[by][BISHOP] | pieces[by][QUEEN])) return true;
    if (rookAtt(sq, a) & (pieces[by][ROOK] | pieces[by][QUEEN])) return true;
    return false;
}

U64 Position::attackersTo(int sq, U64 occupied) const {
    return (pawnAtt[BLACK][sq] & pieces[WHITE][PAWN]) | (pawnAtt[WHITE][sq] & pieces[BLACK][PAWN]) |
           (knightAtt[sq] & (pieces[WHITE][KNIGHT] | pieces[BLACK][KNIGHT])) |
           (kingAtt[sq] & (pieces[WHITE][KING] | pieces[BLACK][KING])) |
           (bishopAtt(sq, occupied) & (pieces[WHITE][BISHOP] | pieces[BLACK][BISHOP] | pieces[WHITE][QUEEN] | pieces[BLACK][QUEEN])) |
           (rookAtt(sq, occupied) & (pieces[WHITE][ROOK] | pieces[BLACK][ROOK] | pieces[WHITE][QUEEN] | pieces[BLACK][QUEEN]));
}

bool Position::see(Move m, int threshold) const {
    static const int V[7] = {100, 320, 330, 500, 900, 20000, 0};
    int fl = moveFlag(m);
    if ((fl & 8) || fl == EP || fl == KING_CASTLE || fl == QUEEN_CASTLE) return 0 >= threshold;
    int from = moveFrom(m), to = moveTo(m);
    int swap = V[board[to]] - threshold;
    if (swap < 0) return false;
    swap = V[board[from]] - swap;
    if (swap <= 0) return true;

    U64 occupied = all() ^ bit(from) ^ bit(to);
    U64 bq = pieces[WHITE][BISHOP] | pieces[BLACK][BISHOP] | pieces[WHITE][QUEEN] | pieces[BLACK][QUEEN];
    U64 rq = pieces[WHITE][ROOK] | pieces[BLACK][ROOK] | pieces[WHITE][QUEEN] | pieces[BLACK][QUEEN];
    U64 attackers = attackersTo(to, occupied);
    int side = stm, res = 1;
    for (;;) {
        side ^= 1;
        attackers &= occupied;
        U64 mine = attackers & occ[side];
        if (!mine) break;
        res ^= 1;
        U64 bb;
        if ((bb = mine & pieces[side][PAWN])) {
            if ((swap = V[PAWN] - swap) < res) break;
            occupied ^= bb & -bb;
            attackers |= bishopAtt(to, occupied) & bq;
        } else if ((bb = mine & pieces[side][KNIGHT])) {
            if ((swap = V[KNIGHT] - swap) < res) break;
            occupied ^= bb & -bb;
        } else if ((bb = mine & pieces[side][BISHOP])) {
            if ((swap = V[BISHOP] - swap) < res) break;
            occupied ^= bb & -bb;
            attackers |= bishopAtt(to, occupied) & bq;
        } else if ((bb = mine & pieces[side][ROOK])) {
            if ((swap = V[ROOK] - swap) < res) break;
            occupied ^= bb & -bb;
            attackers |= rookAtt(to, occupied) & rq;
        } else if ((bb = mine & pieces[side][QUEEN])) {
            if ((swap = V[QUEEN] - swap) < res) break;
            occupied ^= bb & -bb;
            attackers |= (bishopAtt(to, occupied) & bq) | (rookAtt(to, occupied) & rq);
        } else {  // king: capture only if the other side has no attackers left
            return (attackers & occ[side ^ 1]) ? (res ^ 1) != 0 : res != 0;
        }
    }
    return res != 0;
}

void Position::make(Move m, Undo& u) {
    int from = moveFrom(m), to = moveTo(m), fl = moveFlag(m);
    int us = stm, them = us ^ 1;
    int pt = board[from];
    u.castle = castle; u.ep = ep; u.halfmove = halfmove; u.key = key;
    if (ep >= 0) key ^= zEp[ep];
    key ^= zCastle[castle];
    u.captured = fl == EP ? (int)PAWN : (fl & 4) ? (int)board[to] : (int)NO_PIECE;
    ep = -1;
    halfmove++;
    if (pt == PAWN || (fl & 4)) halfmove = 0;

    if (fl == EP) remove(them, PAWN, us == WHITE ? to - 8 : to + 8);
    else if (fl & 4) remove(them, board[to], to);

    remove(us, pt, from);
    put(us, (fl & 8) ? (fl & 3) + 1 : pt, to);

    if (fl == DOUBLE_PUSH) ep = us == WHITE ? from + 8 : from - 8;
    if (fl == KING_CASTLE)  { remove(us, ROOK, to + 1); put(us, ROOK, to - 1); }
    if (fl == QUEEN_CASTLE) { remove(us, ROOK, to - 2); put(us, ROOK, to + 1); }

    castle &= castleMask[from] & castleMask[to];
    key ^= zCastle[castle];
    if (ep >= 0) key ^= zEp[ep];
    key ^= zSide;
    if (us == BLACK) fullmove++;
    stm = them;
}

void Position::make(Move m) { Undo u; make(m, u); }

void Position::unmake(Move m, const Undo& u) {
    stm ^= 1;
    int us = stm, them = us ^ 1;
    int from = moveFrom(m), to = moveTo(m), fl = moveFlag(m);
    int pt = (fl & 8) ? (int)PAWN : (int)board[to];
    remove(us, board[to], to);
    put(us, pt, from);
    if (fl == KING_CASTLE)  { remove(us, ROOK, to - 1); put(us, ROOK, to + 1); }
    if (fl == QUEEN_CASTLE) { remove(us, ROOK, to + 1); put(us, ROOK, to - 2); }
    if (fl == EP) put(them, PAWN, us == WHITE ? to - 8 : to + 8);
    else if (fl & 4) put(them, u.captured, to);
    castle = u.castle; ep = u.ep; halfmove = u.halfmove; key = u.key;
    if (us == BLACK) fullmove--;
}

void Position::genPseudo(MoveList& out, bool capsOnly) const { genMoves(out, true, !capsOnly); }

void Position::genMoves(MoveList& out, bool caps, bool quiets) const {
    const int us = stm, them = us ^ 1;
    const U64 occAll = all(), mine = occ[us], theirs = occ[them];
    const int dir = us == WHITE ? 8 : -8;
    const int startRank = us == WHITE ? 1 : 6;
    const int promoRank = us == WHITE ? 7 : 0;

    // Pawns
    U64 pw = pieces[us][PAWN];
    while (pw) {
        int sq = __builtin_ctzll(pw); pw &= pw - 1;
        int one = sq + dir;
        if (!(occAll & bit(one))) {
            if (one / 8 == promoRank) {
                if (caps) for (int p = PROMO_Q; p >= PROMO_N; p--) out.add(makeMove(sq, one, p));
            } else if (quiets) {
                out.add(makeMove(sq, one, QUIET));
                if (sq / 8 == startRank && !(occAll & bit(one + dir)))
                    out.add(makeMove(sq, one + dir, DOUBLE_PUSH));
            }
        }
        if (caps) {
            U64 cp = pawnAtt[us][sq] & theirs;
            while (cp) {
                int to = __builtin_ctzll(cp); cp &= cp - 1;
                if (to / 8 == promoRank) {
                    for (int p = PROMO_Q; p >= PROMO_N; p--) out.add(makeMove(sq, to, p | 4));
                } else out.add(makeMove(sq, to, CAPTURE));
            }
            if (ep >= 0 && (pawnAtt[us][sq] & bit(ep))) out.add(makeMove(sq, ep, EP));
        }
    }

    const U64 mask = (caps ? theirs : 0) | (quiets ? ~occAll : 0);
    auto genFrom = [&](int pt, auto attFn) {
        U64 bb = pieces[us][pt];
        while (bb) {
            int sq = __builtin_ctzll(bb); bb &= bb - 1;
            U64 t = attFn(sq) & ~mine & mask;
            while (t) {
                int to = __builtin_ctzll(t); t &= t - 1;
                out.add(makeMove(sq, to, (theirs & bit(to)) ? CAPTURE : QUIET));
            }
        }
    };
    genFrom(KNIGHT, [&](int s) { return knightAtt[s]; });
    genFrom(BISHOP, [&](int s) { return bishopAtt(s, occAll); });
    genFrom(ROOK,   [&](int s) { return rookAtt(s, occAll); });
    genFrom(QUEEN,  [&](int s) { return bishopAtt(s, occAll) | rookAtt(s, occAll); });
    genFrom(KING,   [&](int s) { return kingAtt[s]; });

    if (!quiets) return;

    // Castling
    int base = us == WHITE ? 0 : 56;
    int ks = us == WHITE ? CR_WK : CR_BK, qs = us == WHITE ? CR_WQ : CR_BQ;
    if (board[base + 4] == KING && (mine & bit(base + 4))) {
        if ((castle & ks) && !(occAll & (bit(base + 5) | bit(base + 6))) &&
            !attacked(base + 4, them) && !attacked(base + 5, them) && !attacked(base + 6, them))
            out.add(makeMove(base + 4, base + 6, KING_CASTLE));
        if ((castle & qs) && !(occAll & (bit(base + 1) | bit(base + 2) | bit(base + 3))) &&
            !attacked(base + 4, them) && !attacked(base + 3, them) && !attacked(base + 2, them))
            out.add(makeMove(base + 4, base + 2, QUEEN_CASTLE));
    }
}

bool Position::isPseudoLegal(Move m) const {
    const int from = moveFrom(m), to = moveTo(m), fl = moveFlag(m);
    const int us = stm, them = us ^ 1;
    if (from == to) return false;
    const int pt = board[from];
    if (pt == NO_PIECE || !(occ[us] & bit(from))) return false;
    if (occ[us] & bit(to)) return false;
    const U64 occAll = all();
    const bool isCap = (occ[them] & bit(to)) != 0;

    if (pt == PAWN) {
        const int dir = us == WHITE ? 8 : -8;
        const int startRank = us == WHITE ? 1 : 6;
        const int promoRank = us == WHITE ? 7 : 0;
        if (fl == EP)
            return ep >= 0 && to == ep && (pawnAtt[us][from] & bit(to)) && !(occAll & bit(to));
        if (fl == KING_CASTLE || fl == QUEEN_CASTLE || fl == 6 || fl == 7) return false;
        const bool promoFlag = (fl & 8) != 0;
        if (promoFlag != (to / 8 == promoRank)) return false;
        if (fl & 4) return isCap && (pawnAtt[us][from] & bit(to));
        if (isCap) return false;
        if (fl == DOUBLE_PUSH)
            return from / 8 == startRank && to == from + 2 * dir && !(occAll & bit(from + dir)) && !(occAll & bit(to));
        // QUIET or quiet promotion
        return to == from + dir && !(occAll & bit(to));
    }

    if (fl & 8) return false;
    if (fl == EP || fl == DOUBLE_PUSH) return false;
    if (fl == KING_CASTLE || fl == QUEEN_CASTLE) {
        if (pt != KING) return false;
        int base = us == WHITE ? 0 : 56;
        if (from != base + 4) return false;
        if (fl == KING_CASTLE)
            return to == base + 6 && (castle & (us == WHITE ? CR_WK : CR_BK)) &&
                   !(occAll & (bit(base + 5) | bit(base + 6))) &&
                   !attacked(base + 4, them) && !attacked(base + 5, them) && !attacked(base + 6, them);
        return to == base + 2 && (castle & (us == WHITE ? CR_WQ : CR_BQ)) &&
               !(occAll & (bit(base + 1) | bit(base + 2) | bit(base + 3))) &&
               !attacked(base + 4, them) && !attacked(base + 3, them) && !attacked(base + 2, them);
    }
    if ((fl == CAPTURE) != isCap) return false;
    if (fl != QUIET && fl != CAPTURE) return false;
    U64 att;
    switch (pt) {
        case KNIGHT: att = knightAtt[from]; break;
        case BISHOP: att = bishopAtt(from, occAll); break;
        case ROOK:   att = rookAtt(from, occAll); break;
        case QUEEN:  att = bishopAtt(from, occAll) | rookAtt(from, occAll); break;
        default:     att = kingAtt[from]; break;
    }
    return (att & bit(to)) != 0;
}

void Position::genLegal(MoveList& out) const {
    MoveList pseudo;
    genPseudo(pseudo);
    Position c = *this;   // single scratch copy; make/unmake per move
    for (int i = 0; i < pseudo.n; i++) {
        Undo u;
        c.make(pseudo.m[i], u);
        if (!c.attacked(c.kingSq(stm), c.stm)) out.add(pseudo.m[i]);
        c.unmake(pseudo.m[i], u);
    }
}

std::string moveToStr(Move m) {
    std::string s;
    s += char('a' + moveFrom(m) % 8); s += char('1' + moveFrom(m) / 8);
    s += char('a' + moveTo(m) % 8);   s += char('1' + moveTo(m) / 8);
    if (isPromo(m)) s += "nbrq"[moveFlag(m) & 3];
    return s;
}

Move Position::parseMove(const std::string& s) const {
    MoveList ml;
    genLegal(ml);
    for (int i = 0; i < ml.n; i++)
        if (moveToStr(ml.m[i]) == s) return ml.m[i];
    return 0;
}

U64 perft(Position& p, int depth) {
    if (depth == 0) return 1;
    MoveList ml;
    p.genLegal(ml);
    if (depth == 1) return ml.n;
    U64 n = 0;
    for (int i = 0; i < ml.n; i++) {
        Undo u;
        p.make(ml.m[i], u);
        n += perft(p, depth - 1);
        p.unmake(ml.m[i], u);
    }
    return n;
}

}  // namespace joro


// ============================== eval (implementation) ===============
// Temporary hand-crafted baseline (Michniewski "simplified evaluation"):
// material + piece-square tables. Exists only to give the search something to
// run on and to set a baseline; it is to be replaced by NNUE.

namespace joro {

static const int PST[6][64] = {
{ // pawn (rank 8 first)
  0, 0, 0, 0, 0, 0, 0, 0,
 50,50,50,50,50,50,50,50,
 10,10,20,30,30,20,10,10,
  5, 5,10,25,25,10, 5, 5,
  0, 0, 0,20,20, 0, 0, 0,
  5,-5,-10,0, 0,-10,-5, 5,
  5,10,10,-20,-20,10,10, 5,
  0, 0, 0, 0, 0, 0, 0, 0},
{ // knight
-50,-40,-30,-30,-30,-30,-40,-50,
-40,-20,  0,  0,  0,  0,-20,-40,
-30,  0, 10, 15, 15, 10,  0,-30,
-30,  5, 15, 20, 20, 15,  5,-30,
-30,  0, 15, 20, 20, 15,  0,-30,
-30,  5, 10, 15, 15, 10,  5,-30,
-40,-20,  0,  5,  5,  0,-20,-40,
-50,-40,-30,-30,-30,-30,-40,-50},
{ // bishop
-20,-10,-10,-10,-10,-10,-10,-20,
-10,  0,  0,  0,  0,  0,  0,-10,
-10,  0,  5, 10, 10,  5,  0,-10,
-10,  5,  5, 10, 10,  5,  5,-10,
-10,  0, 10, 10, 10, 10,  0,-10,
-10, 10, 10, 10, 10, 10, 10,-10,
-10,  5,  0,  0,  0,  0,  5,-10,
-20,-10,-10,-10,-10,-10,-10,-20},
{ // rook
  0,  0,  0,  0,  0,  0,  0,  0,
  5, 10, 10, 10, 10, 10, 10,  5,
 -5,  0,  0,  0,  0,  0,  0, -5,
 -5,  0,  0,  0,  0,  0,  0, -5,
 -5,  0,  0,  0,  0,  0,  0, -5,
 -5,  0,  0,  0,  0,  0,  0, -5,
 -5,  0,  0,  0,  0,  0,  0, -5,
  0,  0,  0,  5,  5,  0,  0,  0},
{ // queen
-20,-10,-10, -5, -5,-10,-10,-20,
-10,  0,  0,  0,  0,  0,  0,-10,
-10,  0,  5,  5,  5,  5,  0,-10,
 -5,  0,  5,  5,  5,  5,  0, -5,
  0,  0,  5,  5,  5,  5,  0, -5,
-10,  5,  5,  5,  5,  5,  0,-10,
-10,  0,  5,  0,  0,  0,  0,-10,
-20,-10,-10, -5, -5,-10,-10,-20},
{ // king middlegame
-30,-40,-40,-50,-50,-40,-40,-30,
-30,-40,-40,-50,-50,-40,-40,-30,
-30,-40,-40,-50,-50,-40,-40,-30,
-30,-40,-40,-50,-50,-40,-40,-30,
-20,-30,-30,-40,-40,-30,-30,-20,
-10,-20,-20,-20,-20,-20,-20,-10,
 20, 20,  0,  0,  0,  0, 20, 20,
 20, 30, 10,  0,  0, 10, 30, 20}};

static const int KING_EG[64] = {
-50,-40,-30,-20,-20,-30,-40,-50,
-30,-20,-10,  0,  0,-10,-20,-30,
-30,-10, 20, 30, 30, 20,-10,-30,
-30,-10, 30, 40, 40, 30,-10,-30,
-30,-10, 30, 40, 40, 30,-10,-30,
-30,-10, 20, 30, 30, 20,-10,-30,
-30,-30,  0,  0,  0,  0,-30,-30,
-50,-30,-30,-30,-30,-30,-30,-50};

// JORO mating net: how close is side `c` to condition A against the enemy king?
// A is complete when no king square is both free and uncovered. Every square the enemy king
// could still use (not blocked by its own pieces, not controlled by `c`) is an open hole; the
// more attacking weight sits on the king zone and the fewer holes remain, the higher the score.
// Attack sets of every N/B/R/Q, computed once per evaluation and shared by the mating net, king danger and positional terms.
struct EvAtt {
    struct E { int pt, sq; U64 a; };
    E e[2][16];
    int n[2];
};
static inline void buildAtt(const Position& p, EvAtt& A) {
    const U64 occ = p.all();
    for (int c = 0; c < 2; c++) {
        int k = 0;
        for (int pt = KNIGHT; pt <= QUEEN; pt++) {
            U64 b = p.pieces[c][pt];
            while (b) {
                const int sq = __builtin_ctzll(b); b &= b - 1;
                U64 a;
                switch (pt) {
                    case KNIGHT: a = knightAtt[sq]; break;
                    case BISHOP: a = bishopAtt(sq, occ); break;
                    case ROOK:   a = rookAtt(sq, occ); break;
                    default:     a = bishopAtt(sq, occ) | rookAtt(sq, occ); break;
                }
                if (k < 16) A.e[c][k++] = {pt, sq, a};
            }
        }
        A.n[c] = k;
    }
}

static int matingNet(const Position& p, int c, const EvAtt& A) {
    const int e = c ^ 1, ek = p.kingSq(e);
    const U64 zone = kingAtt[ek] | bit(ek);
    const U64 occ = p.all();
    static const int W[6] = {0, 2, 2, 3, 5, 0};
    int weight = 0, heavy = 0;
    for (int i = 0; i < A.n[c]; i++) {
        const int pt = A.e[c][i].pt;
        const int hits = __builtin_popcountll(A.e[c][i].a & zone);
        if (hits) { weight += W[pt] * (1 + hits); heavy += pt >= ROOK; }
    }
    if (weight < 6) return 0;                          // a lone piece builds no net
    const U64 occNoKing = occ & ~bit(ek);              // the king must not hide behind itself
    int holes = 0;
    U64 cand = kingAtt[ek] & ~p.occ[e];
    while (cand) {
        int sq = __builtin_ctzll(cand); cand &= cand - 1;
        if (!(p.attackersTo(sq, occNoKing) & p.occ[c])) holes++;
    }
    static const int NET[9] = {40, 26, 16, 10, 6, 4, 3, 2, 2};
    int bonus = weight * NET[holes] / 7;
    if (holes == 0 && heavy) bonus += 25;              // A holds: only B (a check) is missing
    return std::min(bonus, 450) / MN_DIV;
}


// ---- JORO positional terms (strong squares / files / diagonals, king shelter, pawn structure) ----
struct EvMasks {
    U64 file[8], adj[8], ahead[2][64], span[2][64];   // ahead[c][sq]: squares in front of sq (toward promotion) on its file;
    EvMasks() {                                      // span[c][sq]: adjacent files, ranks strictly in front of sq (enemy pawn control zone)
        for (int f = 0; f < 8; f++) { file[f] = 0; for (int r = 0; r < 8; r++) file[f] |= bit(r * 8 + f); }
        for (int f = 0; f < 8; f++) adj[f] = (f > 0 ? file[f - 1] : 0) | (f < 7 ? file[f + 1] : 0);
        for (int sq = 0; sq < 64; sq++) {
            const int r = sq / 8, f = sq % 8;
            ahead[0][sq] = ahead[1][sq] = span[0][sq] = span[1][sq] = 0;
            for (int rr = 0; rr < 8; rr++) {
                const U64 rowF = bit(rr * 8 + f);
                const U64 rowA = ((f > 0) ? bit(rr * 8 + f - 1) : 0) | ((f < 7) ? bit(rr * 8 + f + 1) : 0);
                if (rr > r) { ahead[WHITE][sq] |= rowF; span[WHITE][sq] |= rowA; }
                if (rr < r) { ahead[BLACK][sq] |= rowF; span[BLACK][sq] |= rowA; }
            }
        }
    }
};
static const EvMasks EM;

static inline U64 pawnAttSet(U64 pawns, int c) {
    const U64 notA = ~EM.file[0], notH = ~EM.file[7];
    return c == WHITE ? (((pawns << 7) & notH) | ((pawns << 9) & notA))
                      : (((pawns >> 7) & notA) | ((pawns >> 9) & notH));
}


#ifdef F_PAWN
// Pawn structure (passed / isolated / doubled) depends on the pawns only, so it is cached by the two pawn bitboards.
static void pawnSide(U64 myP, U64 thP, int c, int& base, int& pass) {
    static const int PASS[8] = {0, 4, 8, 16, 32, 56, 90, 0};
    U64 b = myP;
    base = 0; pass = 0;
#ifdef F_WEAKP
    const U64 supp = pawnAttSet(myP, c), enemyPawnAtt = pawnAttSet(thP, c ^ 1);
    static const int CB[8] = {0, 0, 2, 3, 5, 8, 12, 0};
#endif
    while (b) {
        int sq = __builtin_ctzll(b); b &= b - 1;
        const int f = sq % 8, rel = c == WHITE ? sq / 8 : 7 - sq / 8;
        if (!(thP & (EM.ahead[c][sq] | EM.span[c][sq]))) pass += PASS[rel];
        if (!(myP & EM.adj[f])) base -= 9;                    // isolated
        if (myP & EM.ahead[c][sq]) base -= 8;                 // doubled (counted on the rear pawn)
#ifdef F_WEAKP
        {
            const int r = sq / 8;
            if (myP & EM.adj[f]) {
                // backward: no friendly pawn beside or behind it, and an enemy pawn holds its stop square
                const U64 behind = c == WHITE ? (EM.adj[f] & ((1ULL << (8 * (r + 1))) - 1)) : (EM.adj[f] & ~((1ULL << (8 * r)) - 1));
                const int stop = c == WHITE ? sq + 8 : sq - 8;
                if (!(myP & behind) && (enemyPawnAtt & bit(stop))) {
                    base -= 8;
                    if (!(thP & EM.ahead[c][sq])) base -= 6;     // half-open file: a target for the enemy rooks
                }
            }
            if (supp & bit(sq)) base += CB[rel];                 // supported by a pawn
            else if (myP & EM.adj[f] & (0xFFULL << (8 * r))) base += CB[rel] / 2;   // phalanx
        }
#endif
    }
}
struct PawnEntry { U64 w = 0, b = 1; int16_t base = 0, pass = 0; };
static int pawnPart(const Position& p, int phase, int& structure) {
    const U64 w = p.pieces[WHITE][PAWN], bk = p.pieces[BLACK][PAWN];
    int base, pass;
#ifndef NO_PHASH
    static thread_local PawnEntry table[1 << 14];
    PawnEntry& e = table[((w * 0x9E3779B97F4A7C15ULL) ^ (bk * 0xC2B2AE3D27D4EB4FULL)) >> 50];
    if (e.w != w || e.b != bk) {
        int bw, pw, bb, pb;
        pawnSide(w, bk, WHITE, bw, pw); pawnSide(bk, w, BLACK, bb, pb);
        e.w = w; e.b = bk; e.base = (int16_t)(bw - bb); e.pass = (int16_t)(pw - pb);
    }
    base = e.base; pass = e.pass;
#else
    int bw, pw, bb, pb;
    pawnSide(w, bk, WHITE, bw, pw); pawnSide(bk, w, BLACK, bb, pb);
    base = bw - bb; pass = pw - pb;
#endif
    structure = base;
    return base + pass * (24 + (24 - phase)) / 24;
}
#endif

// Positional score of side c minus nothing: caller subtracts. Returns centipawns (phase-blended inside).
static int posTerms(const Position& p, int c, int phase, U64 theirPawnAtt, const EvAtt& A, int& petty) {
    const int e = c ^ 1;
    const U64 own = p.occ[c];
    const U64 myP = p.pieces[c][PAWN], thP = p.pieces[e][PAWN];
    const int mg = phase, eg = 24 - phase;           // phase 24 = opening
    int sc = 0;
    const int ksq = p.kingSq(e);
    (void)ksq;
#ifdef F_MOB
    {
        const U64 area = ~own & ~theirPawnAtt;
        U64 att1 = 0, att2 = 0;
        static const int MW[6] = {0, 4, 4, 2, 1, 0}, MB[6] = {0, 4, 6, 6, 11, 0};
        for (int i = 0; i < A.n[c]; i++) {
            const int pt = A.e[c][i].pt;
            const U64 att = A.e[c][i].a;
            sc += MW[pt] * (__builtin_popcountll(att & area) - MB[pt]);
#ifdef F_DBL
            att2 |= att1 & att; att1 |= att;
#endif
        }
#ifdef F_DBL
        {   // double square: squares in the enemy half that two of our pieces hit and no enemy pawn guards
            const U64 enemyHalf = c == WHITE ? 0xFFFFFFFF00000000ULL : 0x00000000FFFFFFFFULL;
            sc += 3 * __builtin_popcountll(att2 & enemyHalf & ~theirPawnAtt);
        }
#endif
    }
#endif
#ifdef F_BP
    if (__builtin_popcountll(p.pieces[c][BISHOP]) >= 2) sc += (22 * mg + 40 * eg) / 24;
#endif
#ifdef F_OUT
    {
        const U64 supported = pawnAttSet(myP, c);
        for (int pt = KNIGHT; pt <= BISHOP; pt++) {
            U64 b = p.pieces[c][pt];
            while (b) {
                int sq = __builtin_ctzll(b); b &= b - 1;
                const int rel = c == WHITE ? sq / 8 : 7 - sq / 8;
                if (rel < 3 || rel > 5) continue;
                if (thP & EM.span[c][sq]) continue;          // an enemy pawn can still chase it away
                int v = pt == KNIGHT ? 26 : 12;
                if (supported & bit(sq)) v += pt == KNIGHT ? 18 : 10;
                sc += v;
            }
        }
    }
#endif
#ifdef F_FILE
    {
        U64 b = p.pieces[c][ROOK] | p.pieces[c][QUEEN];
        while (b) {
            int sq = __builtin_ctzll(b); b &= b - 1;
            const bool isR = p.board[sq] == ROOK;
            const U64 fm = EM.file[sq % 8];
            if (!(fm & myP)) sc += (!(fm & thP) ? 20 : 10) / (isR ? 1 : 2);
            const int rel = c == WHITE ? sq / 8 : 7 - sq / 8;
            if (isR && rel == 6) sc += 12;
        }
    }
#endif
    petty = sc;          // everything so far is a small advantage; the shelter below is part of the king attack
#ifdef F_KS
    {   // shelter of the side's own king: missing pawn cover and open files next to it (matters while heavy pieces remain)
        const int k = p.kingSq(c), kf = k % 8, kr = c == WHITE ? k / 8 : 7 - k / 8;
        int pen = 0;
        if (kr <= 2) {
            for (int f = std::max(0, kf - 1); f <= std::min(7, kf + 1); f++) {
                const U64 col = EM.file[f] & myP;
                if (!col) { pen += 18; if (!(EM.file[f] & thP)) pen += 8; }
                else {
                    const int pr = c == WHITE ? __builtin_ctzll(col) / 8 : 7 - (63 - __builtin_clzll(col)) / 8;
                    pen += std::max(0, pr - kr - 1) * 6;      // pawn far from the king: weaker cover
                    if (pr <= kr) pen += 10;
                }
            }
        } else pen += 20;                                       // king walked up the board
        const int heavy = __builtin_popcountll(p.pieces[e][QUEEN]) * 2 + __builtin_popcountll(p.pieces[e][ROOK]);
        sc -= pen * std::min(heavy + 1, 4) * mg / (96 * KS_DIV);
    }
#endif
    return sc;
}


#ifdef F_KD
#ifndef KD_DIV
#define KD_DIV (TUNE[14])
#endif
#ifndef KD_CAP
#define KD_CAP (TUNE[15])
#endif
#ifdef F_CAGE
#ifndef CG_W
#define CG_W 8
#endif
// JORO cage ("drive the king into the zone, then close the door"): the region the enemy king can still roam when only
// c's own control (every square c attacks, incl. its king) is a wall; the enemy's own pieces are NOT counted as walls,
// so a self-made pawn shell earns nothing - only squares c really commands do. The smaller the region, the closer the
// king is to a cell it cannot leave. Scaled by the attack weight already sitting on the king zone.
static int cageBonus(const Position& p, int c, U64 att, int wt) {
    const int ek = p.kingSq(c ^ 1);
    const U64 wall = att | kingAtt[p.kingSq(c)];
    U64 R = bit(ek), frontier = R;
    for (int it = 0; it < 4; it++) {
        U64 nx = 0, f = frontier;
        while (f) { const int q = __builtin_ctzll(f); f &= f - 1; nx |= kingAtt[q]; }
        nx &= ~R & ~wall;
        if (!nx) break;
        R |= nx; frontier = nx;
        if (__builtin_popcountll(R) > 8) return 0;
    }
    static const int CAGE[9] = {0, 40, 30, 22, 16, 11, 7, 4, 2};
    return CAGE[__builtin_popcountll(R)] * std::min(wt, 12) / 12 * CG_W / 8;
}
#endif
#ifdef F_HUNT
#ifndef HUNT_N
#define HUNT_N 3
#endif
#ifndef HUNT_D
#define HUNT_D 2
#endif
#ifndef HUNT_MAXD
#define HUNT_MAXD 5       // extend only when little depth is left
#endif
#ifndef HUNT_SOL
#define HUNT_SOL 1        // minimum number of wall squares guarded twice (cover)
#endif
// JORO hunt: the side to move is in check. If the checking side's own control already walls its king into a region of at
// most HUNT_N squares (flood fill, the king's own pieces do not count as walls), the king is being driven into a cell:
// follow the hunt one ply further.
static bool huntCage(const Position& p) {
    const int e = p.stm, c = e ^ 1, ek = p.kingSq(e);
    const U64 occ = p.all() & ~bit(ek);                 // the king does not shield the squares behind it
    U64 wall = pawnAttSet(p.pieces[c][PAWN], c) | kingAtt[p.kingSq(c)], dbl = 0;
    for (int pt = KNIGHT; pt <= QUEEN; pt++) {
        U64 b = p.pieces[c][pt];
        while (b) {
            const int sq = __builtin_ctzll(b); b &= b - 1;
            U64 a;
            switch (pt) {
                case KNIGHT: a = knightAtt[sq]; break;
                case BISHOP: a = bishopAtt(sq, occ); break;
                case ROOK:   a = rookAtt(sq, occ); break;
                default:     a = bishopAtt(sq, occ) | rookAtt(sq, occ); break;
            }
            dbl |= wall & a; wall |= a;
        }
    }
#ifdef HUNT_REAL
    wall |= p.occ[e] & ~bit(ek);
#endif
    U64 R = bit(ek), frontier = R;
    for (int it = 0; it < HUNT_N; it++) {
        U64 nx = 0, f = frontier;
        while (f) { const int q = __builtin_ctzll(f); f &= f - 1; nx |= kingAtt[q]; }
        nx &= ~R & ~wall;
        if (!nx) break;
        R |= nx; frontier = nx;
        if (__builtin_popcountll(R) > HUNT_N) return false;
    }
#if HUNT_SOL > 0
    U64 B = 0, g = R;                                    // cover: walls around the cage must be held twice
    while (g) { const int q = __builtin_ctzll(g); g &= g - 1; B |= kingAtt[q]; }
    B &= ~R;
    if (__builtin_popcountll(B & dbl) < HUNT_SOL) return false;
#endif
    return true;
}
#endif
// Anti-king-safe: how exposed is the enemy king to side c? Attackers on its zone, zone squares c hits that the defence
// cannot cover (weak squares), and safe checking squares c can reach. The bonus grows quadratically with the danger.
static int kingDanger(const Position& p, int c, int phase, const EvAtt& A) {
    const int e = c ^ 1, ek = p.kingSq(e);
    if (!p.pieces[c][QUEEN] && __builtin_popcountll(p.pieces[c][ROOK] | p.pieces[c][KNIGHT] | p.pieces[c][BISHOP]) < 2) return 0;
    const U64 occ = p.all(), own = p.occ[c];
    const U64 zone = kingAtt[ek] | bit(ek);
    U64 reach[6] = {0, 0, 0, 0, 0, 0}, att = pawnAttSet(p.pieces[c][PAWN], c);
    int cnt = 0, wt = 0;
    static const int AW[6] = {0, 2, 2, 3, 5, 0};
#ifdef F_REINF
    // "Bring all the pieces into the game": men that do not hit the king zone yet but already aim at the ring around it
    // are the second wave and add to the attack units.
    int rf = 0;
    const U64 zone2 = [&] { U64 w = ((zone << 1) & ~0x0101010101010101ULL) | ((zone >> 1) & ~0x8080808080808080ULL) | zone; return w | (w << 8) | (w >> 8); }();
#ifndef REINF_W
#define REINF_W 1
#endif
#endif
#ifdef F_CHK
    U64 sup1 = att | kingAtt[p.kingSq(c)], dbl = 0;     // dbl: squares guarded by two of our men
#endif
    for (int i = 0; i < A.n[c]; i++) {
        const int pt = A.e[c][i].pt;
        const U64 a = A.e[c][i].a;
        reach[pt] |= a; att |= a;
#ifdef F_CHK
        dbl |= sup1 & a; sup1 |= a;
#endif
#ifdef F_REINF
        if (!(a & zone) && (a & zone2)) rf += AW[pt];   // second wave: aims at the ring two squares from the king
#endif
        if (a & zone) {
            cnt++; wt += AW[pt];
        }
    }
    if (cnt < 2) return 0;
    // enemy defence map without its king
    U64 def = pawnAttSet(p.pieces[e][PAWN], e);
    for (int i = 0; i < A.n[e]; i++) def |= A.e[e][i].a;
    const int weak = __builtin_popcountll(zone & att & ~def);
    U64 safe = ~own & ~def;
#ifdef F_CHK
    safe &= ~kingAtt[ek] | dbl;           // condition C: a check beside the king must be guarded, or the king takes the checker
#endif
    int chk = 0;
    chk += 3 * __builtin_popcountll(reach[KNIGHT] & knightAtt[ek] & safe);
    chk += 2 * __builtin_popcountll(reach[BISHOP] & bishopAtt(ek, occ) & safe);
    chk += 4 * __builtin_popcountll(reach[ROOK] & rookAtt(ek, occ) & safe);
    chk += 5 * __builtin_popcountll(reach[QUEEN] & (bishopAtt(ek, occ) | rookAtt(ek, occ)) & safe);
    int units = cnt * wt + 7 * weak + 3 * chk;
#ifdef F_REINF
    units += REINF_W * rf;
#endif
    if (!p.pieces[c][QUEEN]) units = units * 2 / 3;
    int kd = std::min(units * units / KD_DIV, KD_CAP) * phase / 24;
#ifdef F_CAGE
    kd += cageBonus(p, c, att, wt) * phase / 24;
#endif
    return kd;
}
#endif


// Does a queen standing on sq still guard the king on ksq? (near it, or covering two squares of its zone)
static inline bool queenGuards(int sq, int ksq, U64 occ) {
    if (std::max(std::abs(sq / 8 - ksq / 8), std::abs(sq % 8 - ksq % 8)) <= 2) return true;
    return __builtin_popcountll((bishopAtt(sq, occ) | rookAtt(sq, occ)) & (kingAtt[ksq] | bit(ksq))) >= 2;
}

#ifdef F_ADV
// ---- JORO advantage hunter: see every advantage on the board and score it for the side that can exploit it ----
static inline U64 betweenBB(int a, int b) {
    const U64 ba = bit(a), bb = bit(b);
    if (rookAtt(a, 0) & bb) return rookAtt(a, bb) & rookAtt(b, ba);
    if (bishopAtt(a, 0) & bb) return bishopAtt(a, bb) & bishopAtt(b, ba);
    return 0;
}
static inline int kingDist(int a, int b) { return std::max(std::abs(a / 8 - b / 8), std::abs(a % 8 - b % 8)); }

enum { ADV_THR, ADV_TRAP, ADV_PIN, ADV_WEAK, ADV_PASS, ADV_CONV, ADV_HUNT, ADV_N };


#ifdef F_KAT
enum { KA_FILE, KA_BATT, KA_DEF, KA_CENT, KA_N };
// King-attack advantage of side c against the enemy king: file pressure, diagonal batteries, absent defenders.
static int kingAtk(const Position& p, int c, int phase, const EvAtt& A, int* parts) {
    const int e = c ^ 1, ek = p.kingSq(e), kf = ek % 8;
    int part[KA_N] = {0, 0, 0, 0};
    if (p.pieces[c][QUEEN] || __builtin_popcountll(p.pieces[c][ROOK] | p.pieces[c][KNIGHT] | p.pieces[c][BISHOP]) >= 2) {
        const U64 occ = p.all();
        const U64 zone = kingAtt[ek] | bit(ek);
        const U64 w = ((zone << 1) & ~0x0101010101010101ULL) | ((zone >> 1) & ~0x8080808080808080ULL) | zone;
        const U64 zone2 = w | (w << 8) | (w >> 8);
        const U64 myP = p.pieces[c][PAWN], thP = p.pieces[e][PAWN];
        static const int AW[6] = {0, 2, 2, 3, 5, 0};
        // 1. files around the enemy king that our rooks / queen can use (no pawn of ours in the way): open h-file ...
        const U64 heavy = p.pieces[c][ROOK] | p.pieces[c][QUEEN];
        for (int f = std::max(0, kf - 1); f <= std::min(7, kf + 1); f++) {
            const U64 fm = EM.file[f];
            if (fm & myP) continue;
            const U64 onFile = heavy & fm, xo = occ & ~onFile;     // x-ray through our own heavy pieces: a battery
            int n = 0;
            U64 h = onFile;
            while (h) { const int sq = __builtin_ctzll(h); h &= h - 1; if (rookAtt(sq, xo) & fm & zone) n++; }
            if (n) part[KA_FILE] += ((fm & thP) ? 8 : 16) * (n >= 2 ? 2 : 1);
        }
        // 2. diagonal batteries: queen + bishop (or queen behind bishop) lined up on the king zone
        for (int i = 0; i < A.n[c]; i++) {
            const int pt = A.e[c][i].pt, sq = A.e[c][i].sq;
            if (pt != BISHOP && pt != QUEEN) continue;
            if (A.e[c][i].a & zone) continue;
            const U64 xo = occ & ~(p.pieces[c][BISHOP] | p.pieces[c][QUEEN]);
            if (bishopAtt(sq, xo) & zone) part[KA_BATT] += 2 * AW[pt];
        }
        // 3. defenders: our men aiming at the king's ring against the enemy men that can cover it
        int atk = 0, dfn = 0;
        for (int i = 0; i < A.n[c]; i++) if (A.e[c][i].a & zone2) atk += AW[A.e[c][i].pt];
        for (int i = 0; i < A.n[e]; i++) if (A.e[e][i].a & zone2) dfn += AW[A.e[e][i].pt];
        if (atk >= 5) part[KA_DEF] = std::min(8, std::max(0, atk - dfn)) * 5;
        // 4. an enemy king that lost the right to castle and still stands in the middle: it cannot hide, every open line is a danger
        {
            const int rel = e == WHITE ? ek / 8 : 7 - ek / 8;
            const int rights = e == WHITE ? (p.castle & (CR_WK | CR_WQ)) : (p.castle & (CR_BK | CR_BQ));
            if (kf >= 3 && kf <= 5 && rel <= 1 && !rights) {
                int open = 0;
                for (int f = kf - 1; f <= kf + 1; f++) if (!(EM.file[f] & thP)) open += (EM.file[f] & myP) ? 1 : 2;
                part[KA_CENT] = 22 + 5 * open;
                if (!p.pieces[c][QUEEN]) part[KA_CENT] /= 2;
            }
        }
        part[KA_CENT] = part[KA_CENT] * phase / 24 * TUNE[8] / 100;
        part[KA_FILE] = std::min(part[KA_FILE], 60) * phase / 24 * TUNE[5] / 100;
        part[KA_BATT] = std::min(part[KA_BATT], 30) * phase / 24 * TUNE[6] / 100;
        part[KA_DEF]  = part[KA_DEF] * phase / 24 * TUNE[7] / 100;
    }
    int total = 0;
    for (int i = 0; i < KA_N; i++) { total += part[i]; if (parts) parts[i] = part[i]; }
    return total;
}
#endif

// Advantages that side c can exploit against side e = c^1. parts (optional) receives the per-family values.
static int advTerms(const Position& p, int c, int phase, const EvAtt& A, int kdTheirs, int* parts) {
    const int e = c ^ 1, ek = p.kingSq(e), ck = p.kingSq(c);
    const U64 occ = p.all();
    const U64 myP = p.pieces[c][PAWN], thP = p.pieces[e][PAWN];
    const int eg = 24 - phase;
    int part[ADV_N] = {};

    // our attack maps: by pawns, by minors, by rooks, by everything (king included)
    const U64 pa = pawnAttSet(myP, c);
    U64 minorA = 0, rookA = 0, allA = pa | kingAtt[ck];
    for (int i = 0; i < A.n[c]; i++) {
        const int pt = A.e[c][i].pt; const U64 a = A.e[c][i].a;
        if (pt == KNIGHT || pt == BISHOP) minorA |= a; else if (pt == ROOK) rookA |= a;
        allA |= a;
    }
    // enemy defence: d1 = defended at least once, d2 = defended at least twice (pawns, pieces, king)
    U64 d1 = pawnAttSet(thP, e), d2 = 0;
    d2 |= d1 & kingAtt[ek]; d1 |= kingAtt[ek];
    for (int i = 0; i < A.n[e]; i++) { d2 |= d1 & A.e[e][i].a; d1 |= A.e[e][i].a; }

    int thrT = 0, thrL = 0;
#if defined(F_THR) || defined(F_TRAP)
    // ---- opponent pieces: attacked by something cheaper, loose, or trapped ----
    for (int i = 0; i < A.n[e]; i++) {
        const int pt = A.e[e][i].pt, sq = A.e[e][i].sq;
        const U64 b = bit(sq);
        int v = 0;
#ifdef F_THR
        static const int TP[6] = {0, 24, 24, 34, 40, 0};     // attacked by a pawn
        static const int TM[6] = {0, 0, 0, 20, 28, 0};       // rook / queen attacked by a minor
        static const int LS[6] = {0, 10, 10, 14, 18, 0};     // loose: attacked and not defended
        int vt = 0, vl = 0;
        if (pa & b) vt += TP[pt];
        else if (pt >= ROOK && (minorA & b)) vt += TM[pt];
        else if (pt == QUEEN && (rookA & b)) vt += 22;
        if ((allA & b) && !(d1 & b)) vl += LS[pt];
        v = vt + vl;
        thrT += vt; thrL += vl;
#endif
#ifdef F_TRAP
        if (v || ((allA & b) && pt != KNIGHT)) {
            // trapped: no square to go to that is free of cheaper attackers or of an undefended attacker
            static const int TV[6] = {0, 30, 30, 36, 44, 0};
            U64 lesser = pa;
            if (pt >= ROOK) lesser |= minorA;
            if (pt == QUEEN) lesser |= rookA;
            const U64 safe = A.e[e][i].a & ~p.occ[e] & ~lesser & ~(allA & ~d2);
            if (!safe && (allA & b) && ((lesser & b) || !(d1 & b))) part[ADV_TRAP] += TV[pt];
        }
#endif
    }
#endif
#ifdef F_THR
    part[ADV_THR] = thrT * TUNE[0] / 100 + thrL * TUNE[1] / 100;
#endif

#ifdef F_PIN
    // ---- opponent pieces pinned to their king (absolute) or to their queen (relative) ----
    {
        static const int PK[6] = {4, 20, 14, 14, 22, 0}, PQ[6] = {2, 8, 8, 10, 0, 0};
        const U64 sliderB = p.pieces[c][BISHOP] | p.pieces[c][QUEEN], sliderR = p.pieces[c][ROOK] | p.pieces[c][QUEEN];
        for (int pass = 0; pass < 2; pass++) {
            int target = ek;
            if (pass == 1) { if (!p.pieces[e][QUEEN]) break; target = __builtin_ctzll(p.pieces[e][QUEEN]); }
            U64 sn = (bishopAtt(target, 0) & sliderB) | (rookAtt(target, 0) & sliderR);
            while (sn) {
                const int s = __builtin_ctzll(sn); sn &= sn - 1;
                const U64 bt = betweenBB(target, s) & occ;
                if (!bt || (bt & (bt - 1)) || !(bt & p.occ[e])) continue;
                const int pt = p.board[__builtin_ctzll(bt)];
                if (pass == 1 && pt >= QUEEN) continue;
                part[ADV_PIN] += pass == 0 ? PK[pt] : PQ[pt];
                if (pass == 0 && ((pa & bt) || !(d1 & bt))) part[ADV_PIN] += 12;   // pinned and hit by a pawn / not defended
            }
        }
    }
#endif

#ifdef F_WEAKP
    // ---- opponent position: enemy pawns we hit that nothing defends ----
    part[ADV_WEAK] += 6 * std::min(3, __builtin_popcountll(thP & allA & ~d1));
#endif

#ifdef F_PPK
    // ---- opponent plan / our plan: passed pawns. King proximity, free path, blockade, rook behind ----
    {
        static const int KW[8] = {0, 0, 0, 1, 2, 4, 6, 0}, FP[8] = {0, 0, 0, 3, 5, 8, 12, 0};
        U64 b = myP;
        while (b) {
            const int sq = __builtin_ctzll(b); b &= b - 1;
            if (thP & (EM.ahead[c][sq] | EM.span[c][sq])) continue;          // not a passed pawn
            const int rel = c == WHITE ? sq / 8 : 7 - sq / 8;
            if (rel < 3) continue;
            const int stop = c == WHITE ? sq + 8 : sq - 8;
            part[ADV_PASS] += (5 * kingDist(ek, stop) - 2 * kingDist(ck, stop)) * KW[rel] * eg / 48;
            if (!(occ & EM.ahead[c][sq])) part[ADV_PASS] += FP[rel];
            else if (p.occ[e] & bit(stop)) part[ADV_PASS] -= 2 + 2 * rel;   // blockaded by an enemy piece
            U64 rk = p.pieces[c][ROOK] & EM.ahead[e][sq];                    // our rook behind the passer
            while (rk) {
                const int r = __builtin_ctzll(rk); rk &= rk - 1;
                if (!(betweenBB(r, sq) & occ)) { part[ADV_PASS] += 8 + eg / 2; break; }
            }
        }
    }
#endif

#ifdef F_CONV
    // ---- JORO position: convert the advantage ----
    {
        int matC = 0, matE = 0;
        for (int pt = KNIGHT; pt <= QUEEN; pt++) {
            matC += PIECE_VALUE[pt] * __builtin_popcountll(p.pieces[c][pt]);
            matE += PIECE_VALUE[pt] * __builtin_popcountll(p.pieces[e][pt]);
        }
        if (!thP && matE <= 500 && matC - matE >= 400) {
            // mop-up: drive the bare / nearly bare king to the edge and bring our king next to it
            const int f = ek % 8, r = ek / 8;
            const int cd = std::max(3 - f, f - 4) + std::max(3 - r, r - 4);           // 0 centre .. 6 corner
            const int kd = std::abs(ek / 8 - ck / 8) + std::abs(ek % 8 - ck % 8);     // 2 .. 14
            part[ADV_CONV] += 12 * cd + 4 * (14 - kd);
        }
        if (!matC && !matE && myP) {
            // pawn ending: a passed pawn the enemy king cannot reach (rule of the square) is as good as a queen
            U64 b = myP;
            while (b) {
                const int sq = __builtin_ctzll(b); b &= b - 1;
                if ((thP & (EM.ahead[c][sq] | EM.span[c][sq])) || (occ & EM.ahead[c][sq])) continue;
                const int rel = c == WHITE ? sq / 8 : 7 - sq / 8;
                const int d = 7 - rel - (rel == 1 ? 1 : 0);
                const int promo = (c == WHITE ? 56 : 0) + sq % 8;
                if (kingDist(ek, promo) > d + (p.stm == c ? 0 : 1)) part[ADV_CONV] += 150 + 25 * rel;
            }
        }
    }
#endif
#ifdef F_QHUNT
    // ---- queen hunt: A = her safe squares, B = she is threatened; the pay-off is measured on HER king ----
    if (p.pieces[e][QUEEN]) {
        const U64 lesser = pa | minorA | rookA;
        const U64 zone = kingAtt[ek] | bit(ek);
        const U64 w = ((zone << 1) & ~0x0101010101010101ULL) | ((zone >> 1) & ~0x8080808080808080ULL) | zone;
        const U64 zone2 = w | (w << 8) | (w >> 8);
        static const int AW[6] = {0, 2, 2, 3, 5, 0};
        int units = 0;                                   // our attacking weight already near that king
        for (int i = 0; i < A.n[c]; i++) if (A.e[c][i].a & zone2) units += AW[A.e[c][i].pt];
        for (int i = 0; i < A.n[e]; i++) {
            if (A.e[e][i].pt != QUEEN) continue;
            const int sq = A.e[e][i].sq;
            const U64 b = bit(sq);
            const bool hit = (lesser & b) || ((allA & b) && !(d1 & b));
            U64 esc = A.e[e][i].a & ~p.occ[e] & ~lesser & ~(allA & ~d2);
            const int n = __builtin_popcountll(esc);
            if (n > 3) continue;                         // she still runs freely
            static const int HIT[4] = {30, 22, 14, 8}, NET[4] = {12, 8, 4, 0};
            part[ADV_HUNT] += hit ? HIT[n] : NET[n];
            if (units >= 4 && (hit || n <= 1)) {         // KING WEAKNESS: can she flee and still defend?
                bool keeps = false;
                while (esc && !keeps) { const int s = __builtin_ctzll(esc); esc &= esc - 1; keeps = queenGuards(s, ek, occ ^ b); }
                if (!keeps) part[ADV_HUNT] += std::min(units, 12) * (hit ? 5 : 2);
            }
        }
        part[ADV_HUNT] = part[ADV_HUNT] * QH_W / 100;
    }
#endif
#ifdef F_KAT
    {   // a piece we hit is no gain when its owner is attacking our king: the owner may be sacrificing it on purpose
        const int gate = std::max(0, 128 - kdTheirs), q = p.stm == c ? TUNE[10] : TUNE[11];
        part[ADV_THR] = part[ADV_THR] * gate / 128 * q / 100;
        part[ADV_TRAP] = part[ADV_TRAP] * gate / 128;
        part[ADV_HUNT] = part[ADV_HUNT] * gate / 128;      // if their attack on our king is stronger, do not chase the queen
    }
#endif
    part[ADV_TRAP] = part[ADV_TRAP] * TUNE[2] / 100;
    part[ADV_PIN]  = part[ADV_PIN]  * TUNE[3] / 100;
    part[ADV_PASS] = part[ADV_PASS] * TUNE[4] / 100;
    int total = 0;
    for (int i = 0; i < ADV_N; i++) { total += part[i]; if (parts) parts[i] = part[i]; }
    return total;
}
#endif

// how far the strongest king attack on the board has gone: 0 (none) .. KF_R (full)
static inline int kfUrgency(int w, int b) { return std::min(std::max(std::max(w, b) - KF_T, 0), KF_R); }

static int evaluateHCE(const Position& p) {
    EvAtt A;
    buildAtt(p, A);
    int score[2] = {0, 0};
    int phase = 0;
    int mat[2] = {0, 0};
    int kmg[2] = {0, 0}, keg[2] = {0, 0};
    static const int phaseW[6] = {0, 1, 1, 2, 4, 0};
    for (int c = 0; c < 2; c++) {
        for (int pt = 0; pt < 5; pt++) {
            U64 b = p.pieces[c][pt];
            while (b) {
                int sq = __builtin_ctzll(b); b &= b - 1;
                int idx = c == WHITE ? sq ^ 56 : sq;
                score[c] += PIECE_VALUE[pt] + PST[pt][idx];
                mat[c] += PIECE_VALUE[pt];
                phase += phaseW[pt];
            }
        }
        int ksq = p.kingSq(c);
        int idx = c == WHITE ? ksq ^ 56 : ksq;
        kmg[c] = PST[KING][idx];
        keg[c] = KING_EG[idx];
    }
    if (phase > 24) phase = 24;
    for (int c = 0; c < 2; c++) score[c] += (kmg[c] * phase + keg[c] * (24 - phase)) / 24;
    int petty[2] = {0, 0};     // small advantages (white, black)
    int mnv[2] = {0, 0};
#ifndef NO_MN  // JORO mating net
    mnv[WHITE] = matingNet(p, WHITE, A);
    mnv[BLACK] = matingNet(p, BLACK, A);
    score[WHITE] += mnv[WHITE];
    score[BLACK] += mnv[BLACK];
#endif
#if defined(F_MOB) || defined(F_BP) || defined(F_OUT) || defined(F_FILE) || defined(F_KS)
    {
        const U64 wpa = pawnAttSet(p.pieces[WHITE][PAWN], WHITE), bpa = pawnAttSet(p.pieces[BLACK][PAWN], BLACK);
        score[WHITE] += posTerms(p, WHITE, phase, bpa, A, petty[WHITE]);
        score[BLACK] += posTerms(p, BLACK, phase, wpa, A, petty[BLACK]);
    }
#endif
    int kdv[2] = {0, 0};
#ifdef F_KD
    kdv[WHITE] = kingDanger(p, WHITE, phase, A);
    kdv[BLACK] = kingDanger(p, BLACK, phase, A);
    score[WHITE] += kdv[WHITE];
    score[BLACK] += kdv[BLACK];
#endif
#ifdef F_KAT
    {
        const int ka = kingAtk(p, WHITE, phase, A, nullptr), kb = kingAtk(p, BLACK, phase, A, nullptr);
        score[WHITE] += ka; score[BLACK] += kb; kdv[WHITE] += ka; kdv[BLACK] += kb;
    }
#endif
#ifdef F_PAWN
    {
        int structure = 0;
        score[WHITE] += pawnPart(p, phase, structure);
        petty[WHITE] += structure;          // already white minus black
    }
#endif
#ifdef F_ADV
    {
        int pw[ADV_N], pb[ADV_N];
        score[WHITE] += advTerms(p, WHITE, phase, A, kdv[BLACK], pw);
        score[BLACK] += advTerms(p, BLACK, phase, A, kdv[WHITE], pb);
        petty[WHITE] += pw[ADV_WEAK]; petty[BLACK] += pb[ADV_WEAK];
#if defined(F_COMP) && COMP_Q > 0
        // Compensation: material is one advantage among many. Whoever is behind in material is credited with the dynamic
        // advantage it holds (attack on the king, pressure, threats, pins, trapped men), more the further behind it is.
        const int dyn[2] = {kdv[WHITE] + mnv[WHITE] + pw[ADV_THR] + pw[ADV_TRAP] + pw[ADV_PIN] + pw[ADV_HUNT],
                            kdv[BLACK] + mnv[BLACK] + pb[ADV_THR] + pb[ADV_TRAP] + pb[ADV_PIN] + pb[ADV_HUNT]};
        for (int c = 0; c < 2; c++) {
            const int behind = mat[c ^ 1] - mat[c], net = dyn[c] - dyn[c ^ 1];
            if (behind >= 100 && net > 0) score[c] += std::min(behind / 2, net * 2 * TUNE[9] / 400);
        }
#endif
    }
#endif
#ifdef F_KFE
    {   // king attack first, small advantages after
        const int ka[2] = {kdv[WHITE] + mnv[WHITE], kdv[BLACK] + mnv[BLACK]};
        const int u = kfUrgency(ka[WHITE], ka[BLACK]);
        for (int c = 0; c < 2; c++) {
            score[c] -= petty[c] * KF_CUT * u / (KF_R * 100);
            score[c] += std::max(0, ka[c] - ka[c ^ 1]) * KF_BOOST / 100;
        }
    }
#endif
    int s = score[WHITE] - score[BLACK];
#ifdef F_TEMPO
    return (p.stm == WHITE ? s : -s) + (4 + 8 * phase / 24) * TUNE[12] / 100;      // the side to move keeps the initiative
#else
    return p.stm == WHITE ? s : -s;
#endif
}

// 'adv' / 'eval' debug report: what advantages does JORO see for each side?
int evaluate(const Position& p) {
    if (nn::active()) return nn::evalScratch(p);
    return evaluateHCE(p);
}

void evalReport(const Position& p) {
    EvAtt A;
    buildAtt(p, A);
    int phase = 0;
    static const int phaseW[6] = {0, 1, 1, 2, 4, 0};
    for (int c = 0; c < 2; c++) for (int pt = 0; pt < 5; pt++) phase += phaseW[pt] * __builtin_popcountll(p.pieces[c][pt]);
    if (phase > 24) phase = 24;
#ifdef F_ADV
    static const char* names[ADV_N] = {"threats/loose", "trapped", "pins", "weak pawns", "passers", "convert", "queen hunt"};
    int w[ADV_N], b[ADV_N];
    int kw = 0, kb = 0;
    kw = kingDanger(p, WHITE, phase, A); kb = kingDanger(p, BLACK, phase, A);
#ifdef F_KAT
    int ka[KA_N], kbb[KA_N];
    kw += kingAtk(p, WHITE, phase, A, ka); kb += kingAtk(p, BLACK, phase, A, kbb);
    std::cout << "KING ATTACK          white   black\n";
    std::cout << "  danger+pressure   " << kingDanger(p, WHITE, phase, A) << "\t" << kingDanger(p, BLACK, phase, A) << "\n";
    std::cout << "  mating net        " << matingNet(p, WHITE, A) << "\t" << matingNet(p, BLACK, A) << "\n";
    std::cout << "  open files        " << ka[KA_FILE] << "\t" << kbb[KA_FILE] << "\n";
    std::cout << "  batteries         " << ka[KA_BATT] << "\t" << kbb[KA_BATT] << "\n";
    std::cout << "  absent defenders  " << ka[KA_DEF] << "\t" << kbb[KA_DEF] << "\n";
    std::cout << "  king stuck centre " << ka[KA_CENT] << "\t" << kbb[KA_CENT] << "\n";
#endif
    const int tw = advTerms(p, WHITE, phase, A, kb, w), tb = advTerms(p, BLACK, phase, A, kw, b);
    std::cout << "advantage            white   black\n";
    for (int i = 0; i < ADV_N; i++) std::cout << "  " << names[i] << std::string(18 - std::strlen(names[i]), ' ') << w[i] << "\t" << b[i] << "\n";
    std::cout << "  total             " << tw << "\t" << tb << "\n";
#else
    std::cout << "advantage hunter is off (-DNO_ADV)\n";
#endif
    {
        int mw = 0, mb = 0;
        for (int pt = 0; pt < 5; pt++) { mw += PIECE_VALUE[pt] * __builtin_popcountll(p.pieces[WHITE][pt]); mb += PIECE_VALUE[pt] * __builtin_popcountll(p.pieces[BLACK][pt]); }
        std::cout << "material             " << mw << "\t" << mb << "   (balance " << mw - mb << ")\n";
    }
#ifdef F_KFE
    {
        const int u = kfUrgency(attackAdv(p, WHITE), attackAdv(p, BLACK));
        std::cout << "king attack first    small advantages count " << 100 - KF_CUT * u / KF_R << " %\n";
    }
#endif
    std::cout << "phase " << phase << "/24, static eval (side to move) " << evaluateHCE(p) << " cp (hand-crafted)" << std::endl;
    if (nn::netp) std::cout << "NNUE eval (side to move) " << nn::evalScratch(p) << " cp" << (nn::enabled ? "  [in use]" : "  [UseNNUE false]") << std::endl;
}

// King-attack advantage of side c, for the search (sacrifice-aware pruning): danger + pressure + mating net.
int attackAdv(const Position& p, int c) {
    EvAtt A;
    buildAtt(p, A);
    int phase = 0;
    static const int phaseW[6] = {0, 1, 1, 2, 4, 0};
    for (int k = 0; k < 2; k++) for (int pt = 0; pt < 5; pt++) phase += phaseW[pt] * __builtin_popcountll(p.pieces[k][pt]);
    if (
