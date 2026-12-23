// JORO v9 = v8 + the positional evaluation of JORO 3.4-pos (F_POS2, F_PAWN2) as its hand-crafted eval (-DNO_POS2: the old one).
//   It is used without a network, and mixed into the network by 'HCE Weight' (datagen / match: 'hce N').
// JORO v8 KING FOCUS: middlegame king-attack bonus on top of the evaluation (NNUE or hand-crafted), see kingFocus().
//   UCI 'King Focus' (0 = default = JOROv7, try 20), 'Focus Opposite / Centre / Same'. 'eval' prints the parts.
//   ./joro match games N nodes N focus A base B evalfile F seed S    (datagen also accepts 'focus N' and 'hce N'); UCI 'HCE Weight' 0..100 mixes in the hand-crafted eval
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
#ifndef NO_POS2
#define F_POS2
#ifndef NO_P2_PAWN
#define F_PAWN2
#endif
#ifndef P2_MOB_W
#define P2_MOB_W 100
#endif
#ifndef P2_OUT_W
#define P2_OUT_W 100
#endif
#ifndef P2_BISH_W
#define P2_BISH_W 100
#endif
#ifndef P2_ROOK_W
#define P2_ROOK_W 100
#endif
#ifndef P2_SPACE_W
#define P2_SPACE_W 100
#endif
#ifndef P2_SHEL_W
#define P2_SHEL_W 100
#endif
#ifdef NO_P2_MOB
#undef P2_MOB_W
#define P2_MOB_W 0
#endif
#ifdef NO_P2_SPACE
#undef P2_SPACE_W
#define P2_SPACE_W 0
#endif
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

// KING FOCUS (v8): middlegame attack score added on top of the NNUE evaluation.
struct FocusCfg {
    int hce      = 0;     // hybrid eval: percent of the hand-crafted eval mixed into the NNUE eval
    int weight   = 0;     // overall strength in percent; 0 = off (JOROv7 behaviour), try 20
    int opposite = 150;   // long castle against short castle
    int centre   = 135;   // castled king against a king in the centre
    int same     = 100;   // same wing, or both in the centre
    int exposed  = 70;    // our king in the centre, theirs castled
    int minAtk   = 40;    // below this there is no attack potential: no bonus at all
    int reserve  = 4;     // cp per own piece kept on the board while attacking
    int storm    = 0;     // cp per rank of a pawn storm (opposite castling, queen on); off: not shown to help
};
struct FocusSide { int atk = 0, shield = 0, defend = 0, storm = 0, mult = 100, value = 0; };
int kingFocus(const Position& pos, const FocusCfg& cfg, FocusSide* info = nullptr);   // side to move's view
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
public:
    FocusCfg focus;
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
#ifdef F_PAWN2
// Pawn structure with a middlegame and an endgame value (the cache keeps both, the phase blend is done in pawnPart).
// Passed pawns keep the JORO 3.3 table (x1 in the middlegame, x2 in the endgame); new: protected / connected passers, candidate passers,
// isolated pawn on a file nobody blocks, and isolated / doubled / backward pawns weigh more in the endgame.
static void pawnSide(U64 myP, U64 thP, int c, int& bmg, int& beg, int& pmg, int& peg) {
    static const int PASS[8] = {0, 4, 8, 16, 32, 56, 90, 0};
    static const int CB[8] = {0, 0, 2, 3, 5, 8, 12, 0};
    const U64 supp = pawnAttSet(myP, c), enemyPawnAtt = pawnAttSet(thP, c ^ 1);
    bmg = beg = pmg = peg = 0;
    U64 b = myP;
    while (b) {
        const int sq = __builtin_ctzll(b); b &= b - 1;
        const int f = sq % 8, r = sq / 8, rel = c == WHITE ? r : 7 - r;
        const bool passed = !(thP & (EM.ahead[c][sq] | EM.span[c][sq]));
        const bool unopposed = !(thP & EM.ahead[c][sq]);
        const bool neighbours = (myP & EM.adj[f]) != 0;
        if (passed) {
            const int v = PASS[rel];
            pmg += v; peg += 2 * v;
            if ((supp & bit(sq)) || (myP & EM.adj[f] & (0xFFULL << (8 * r)))) { pmg += v / 6; peg += v / 3; }   // protected / connected passer
        } else if (rel >= 3 && unopposed) {
            const int sentries = __builtin_popcountll(thP & EM.span[c][sq]);
            const int helpers = __builtin_popcountll(myP & EM.adj[f] & ~EM.span[c][sq]);
            if (helpers >= sentries) { pmg += PASS[rel] / 4; peg += PASS[rel] / 2; }                          // candidate passer
        }
        if (!neighbours) { bmg -= 8; beg -= 12; if (unopposed) { bmg -= 5; beg -= 7; } }                      // isolated
        if (myP & EM.ahead[c][sq]) { bmg -= 8; beg -= 14; }                                                    // doubled (rear pawn)
        if (neighbours) {
            // backward: no friendly pawn beside or behind it, and an enemy pawn holds its stop square
            const U64 behind = c == WHITE ? (EM.adj[f] & ((1ULL << (8 * (r + 1))) - 1)) : (EM.adj[f] & ~((1ULL << (8 * r)) - 1));
            const int stop = c == WHITE ? sq + 8 : sq - 8;
            if (!(myP & behind) && (enemyPawnAtt & bit(stop))) {
                bmg -= 8; beg -= 10;
                if (unopposed) { bmg -= 6; beg -= 8; }                                                         // half-open file: a target for rooks
            }
        }
        if (supp & bit(sq)) { bmg += CB[rel]; beg += CB[rel]; }                                                // supported by a pawn
        else if (myP & EM.adj[f] & (0xFFULL << (8 * r))) { bmg += CB[rel] / 2; beg += CB[rel] / 2; }           // phalanx
    }
}
struct PawnEntry { U64 w = 0, b = 1; int16_t bmg = 0, beg = 0, pmg = 0, peg = 0; };
static int pawnPart(const Position& p, int phase, int& structure) {
    const U64 w = p.pieces[WHITE][PAWN], bk = p.pieces[BLACK][PAWN];
    int bmg, beg, pmg, peg;
#ifndef NO_PHASH
    static thread_local PawnEntry table[1 << 14];
    PawnEntry& e = table[((w * 0x9E3779B97F4A7C15ULL) ^ (bk * 0xC2B2AE3D27D4EB4FULL)) >> 50];
    if (e.w != w || e.b != bk) {
        int a1, a2, a3, a4, b1, b2, b3, b4;
        pawnSide(w, bk, WHITE, a1, a2, a3, a4); pawnSide(bk, w, BLACK, b1, b2, b3, b4);
        e.w = w; e.b = bk;
        e.bmg = (int16_t)(a1 - b1); e.beg = (int16_t)(a2 - b2); e.pmg = (int16_t)(a3 - b3); e.peg = (int16_t)(a4 - b4);
    }
    bmg = e.bmg; beg = e.beg; pmg = e.pmg; peg = e.peg;
#else
    int a1, a2, a3, a4, b1, b2, b3, b4;
    pawnSide(w, bk, WHITE, a1, a2, a3, a4); pawnSide(bk, w, BLACK, b1, b2, b3, b4);
    bmg = a1 - b1; beg = a2 - b2; pmg = a3 - b3; peg = a4 - b4;
#endif
    const int eg = 24 - phase;
    structure = (bmg * phase + beg * eg) / 24;
    return structure + (pmg * phase + peg * eg) / 24;
}
#else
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
#endif

#ifdef F_POS2
// ======================= JORO 3.4 positional terms =======================
// Every family keeps a middlegame value (pm) and an endgame value (pe); posTerms blends them with the game phase and applies
// the family weight (percent). Returns the score of side c (the caller subtracts the other side). 'petty' = the small advantages
// (everything but the king shelter), which fade when a king attack is on the board (F_KFE).
enum { PT_MOB, PT_DBL, PT_MINOR, PT_OUT, PT_BISH, PT_ROOK, PT_SPACE, PT_SHELTER, PT_N };

// safe-mobility tables, indexed by the number of safe squares the piece reaches (zero point about the usual mobility of the piece)
static const int MN_MG[] = {-28, -17, -8, -2, 2, 6, 9, 11, 12};
static const int MN_EG[] = {-34, -22, -11, -4, 1, 5, 8, 10, 11};
static const int MB_MG[] = {-32, -24, -16, -10, -5, 0, 4, 8, 11, 14, 16, 18, 19, 20};
static const int MB_EG[] = {-38, -28, -19, -12, -6, 0, 5, 10, 14, 17, 19, 21, 22, 23};
static const int MR_MG[] = {-18, -13, -9, -6, -4, -2, 0, 2, 4, 6, 7, 8, 9, 10, 11};
static const int MR_EG[] = {-28, -20, -13, -8, -4, 0, 4, 8, 12, 15, 18, 20, 22, 24, 25};
static const int MQ_MG[] = {-14, -12, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6};
static const int MQ_EG[] = {-24, -20, -16, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 17, 17, 18, 18};
static_assert(sizeof(MN_MG) == 9 * sizeof(int) && sizeof(MN_EG) == 9 * sizeof(int), "knight table");
static_assert(sizeof(MB_MG) == 14 * sizeof(int) && sizeof(MB_EG) == 14 * sizeof(int), "bishop table");
static_assert(sizeof(MR_MG) == 15 * sizeof(int) && sizeof(MR_EG) == 15 * sizeof(int), "rook table");
static_assert(sizeof(MQ_MG) == 28 * sizeof(int) && sizeof(MQ_EG) == 28 * sizeof(int), "queen table");

static const U64 LIGHT_SQ = 0x55AA55AA55AA55AAULL;
static const U64 CENTER4 = (1ULL << 27) | (1ULL << 28) | (1ULL << 35) | (1ULL << 36);

static inline int relRank(int c, int sq) { return c == WHITE ? sq / 8 : 7 - sq / 8; }

// Squares on c's relative ranks 4..6 that no enemy pawn can ever attack again (an enemy pawn on an adjacent file in front of the
// square can still advance and chase a piece away): attacks of the enemy pawns, filled toward c's side of the board.
static inline U64 outpostMask(U64 thP, int c) {
    U64 x = pawnAttSet(thP, c ^ 1);
    if (c == WHITE) { x |= x >> 8; x |= x >> 16; x |= x >> 32; }
    else            { x |= x << 8; x |= x << 16; x |= x << 32; }
    const U64 ranks = c == WHITE ? 0x0000FFFFFF000000ULL : 0x000000FFFFFF0000ULL;
    return ranks & ~x;
}

static int posTerms(const Position& p, int c, int phase, U64 theirPawnAtt, const EvAtt& A, int& petty, int* parts = nullptr) {
    const int e = c ^ 1;
    const U64 occ = p.all();
    const U64 myP = p.pieces[c][PAWN], thP = p.pieces[e][PAWN], allP = myP | thP;
    const int mg = phase, eg = 24 - phase;           // phase 24 = opening
    const int ksqC = p.kingSq(c), ksqE = p.kingSq(e);
    const int ekRel = relRank(c, ksqE);
    int pm[PT_N] = {}, pe[PT_N] = {};

    // squares an enemy minor / rook hits: a rook (queen) that goes there is not really mobile
    U64 enMinor = 0, enRook = 0;
    for (int i = 0; i < A.n[e]; i++) {
        const int pt = A.e[e][i].pt;
        if (pt == KNIGHT || pt == BISHOP) enMinor |= A.e[e][i].a; else if (pt == ROOK) enRook |= A.e[e][i].a;
    }
    const U64 areaBase = ~(myP | bit(ksqC) | p.pieces[c][QUEEN]) & ~theirPawnAtt;
    const U64 supported = pawnAttSet(myP, c), outAny = outpostMask(thP, c);
    const U64 blockedMine = c == WHITE ? (((myP << 8) & occ) >> 8) : (((myP >> 8) & occ) << 8);
    const U64 seventh = 0xFFULL << (8 * (c == WHITE ? 6 : 1));          // c's 7th rank: where the enemy pawns start
    const bool enKnight = p.pieces[e][KNIGHT] != 0;
    const bool enBishL = (p.pieces[e][BISHOP] & LIGHT_SQ) != 0, enBishD = (p.pieces[e][BISHOP] & ~LIGHT_SQ) != 0;
    const int myCastle = p.castle & (c == WHITE ? (CR_WK | CR_WQ) : (CR_BK | CR_BQ));
    U64 att1 = 0, att2 = 0;

    for (int i = 0; i < A.n[c]; i++) {
        const int pt = A.e[c][i].pt, sq = A.e[c][i].sq;
        const U64 att = A.e[c][i].a, b = bit(sq);
        att2 |= att1 & att; att1 |= att;
        const int rel = relRank(c, sq), f = sq & 7;

        // ---- mobility on safe squares ----
        U64 a2 = att, area = areaBase;
        if (pt == BISHOP) { if (p.pieces[c][QUEEN]) a2 = bishopAtt(sq, occ & ~p.pieces[c][QUEEN]); }
        else if (pt == ROOK) {
            const U64 rq = p.pieces[c][ROOK] | p.pieces[c][QUEEN];
            if (rq & (rq - 1)) a2 = rookAtt(sq, occ & ~rq);                  // another own rook / queen: x-ray through it
            area &= ~enMinor;
        }
        else if (pt == QUEEN) area &= ~(enMinor | enRook);
        int cnt = __builtin_popcountll(a2 & area);
        switch (pt) {
            case KNIGHT: cnt = std::min(cnt, 8);  pm[PT_MOB] += MN_MG[cnt]; pe[PT_MOB] += MN_EG[cnt]; break;
            case BISHOP: cnt = std::min(cnt, 13); pm[PT_MOB] += MB_MG[cnt]; pe[PT_MOB] += MB_EG[cnt]; break;
            case ROOK:   cnt = std::min(cnt, 14); pm[PT_MOB] += MR_MG[cnt]; pe[PT_MOB] += MR_EG[cnt]; break;
            default:     cnt = std::min(cnt, 27); pm[PT_MOB] += MQ_MG[cnt]; pe[PT_MOB] += MQ_EG[cnt]; break;
        }

        if (pt == KNIGHT || pt == BISHOP) {
            // ---- outposts ----
            if (outAny & b) {
                int v;
                if (pt == KNIGHT) { v = (f >= 2 && f <= 5) ? 30 : 20; if (supported & b) v += 18; }
                else              { v = 12; if (supported & b) v += 10; }
                const bool light = (b & LIGHT_SQ) != 0;
                if (!(enKnight || (light ? enBishL : enBishD))) v += v / 2;      // nothing can trade it off
                pm[PT_OUT] += v; pe[PT_OUT] += v * 2 / 3;
            } else if (pt == KNIGHT && (knightAtt[sq] & outAny & supported & ~p.occ[c])) {
                pm[PT_OUT] += 8; pe[PT_OUT] += 4;                                // can reach a supported outpost
            }
            // ---- minor piece shielded by its own pawn ----
            if (rel >= 1 && rel <= 3 && (myP & bit(c == WHITE ? sq + 8 : sq - 8))) { pm[PT_MINOR] += 6; pe[PT_MINOR] += 1; }
            if (pt == BISHOP) {
                const U64 same = (b & LIGHT_SQ) ? LIGHT_SQ : ~LIGHT_SQ;
                const int bad = std::min(24, __builtin_popcountll(myP & same) * (1 + __builtin_popcountll(blockedMine & same)));
                pm[PT_BISH] -= bad; pe[PT_BISH] -= bad * 3 / 2;                  // bad bishop
                if (__builtin_popcountll(bishopAtt(sq, allP) & CENTER4) >= 2) { pm[PT_BISH] += 16; pe[PT_BISH] += 6; }   // long diagonal
            }
        } else if (pt == ROOK || pt == QUEEN) {
            const U64 fm = EM.file[f];
            const bool isR = pt == ROOK;
            if (!(fm & myP)) {
                const bool open = !(fm & thP);
                if (isR) {
                    pm[PT_ROOK] += open ? 24 : 12; pe[PT_ROOK] += open ? 14 : 6;
                    if (!open && !(thP & EM.adj[f])) { pm[PT_ROOK] += 8; pe[PT_ROOK] += 8; }    // it faces an isolated pawn
                } else { pm[PT_ROOK] += open ? 8 : 4; pe[PT_ROOK] += open ? 6 : 3; }
            }
            if (isR) {
                if (fm & p.pieces[e][QUEEN]) { pm[PT_ROOK] += 5; pe[PT_ROOK] += 5; }
                if (rel == 6 && (ekRel == 7 || (thP & seventh))) {                              // 7th rank with something to hit
                    pm[PT_ROOK] += 10 + (ekRel == 7 ? 6 : 0); pe[PT_ROOK] += 16 + ((thP & seventh) ? 4 : 0);
                }
                if (cnt <= 3 && rel <= 1 && relRank(c, ksqC) <= 1) {                            // trapped behind its own king
                    const int kf = ksqC & 7;
                    if (kf < 4 ? f < kf : f > kf) { const int m = myCastle ? 1 : 2; pm[PT_ROOK] -= 26 * m; pe[PT_ROOK] -= 8 * m; }
                }
            }
        }
    }
    // ---- bishop pair: worth more when the board opens up ----
    if (__builtin_popcountll(p.pieces[c][BISHOP]) >= 2) {
        const int ex = std::max(0, std::min(8, (16 - __builtin_popcountll(allP)) / 2));
        pm[PT_BISH] += 22 + ex; pe[PT_BISH] += 40 + ex;
    }
    // ---- double squares: squares in the enemy half that two of our pieces hit and no enemy pawn guards ----
    {
        const U64 enemyHalf = c == WHITE ? 0xFFFFFFFF00000000ULL : 0x00000000FFFFFFFFULL;
        pm[PT_DBL] = pe[PT_DBL] = 3 * __builtin_popcountll(att2 & enemyHalf & ~theirPawnAtt);
    }
    // ---- space: safe squares in the centre of our half (and behind our pawns), counted more with more pieces on the board ----
    {
        const U64 spMask = c == WHITE ? 0x3C3C3C00ULL : 0x003C3C3C00000000ULL;
        U64 behind = myP;
        if (c == WHITE) { behind |= behind >> 8; behind |= behind >> 16; } else { behind |= behind << 8; behind |= behind << 16; }
        const U64 safe = spMask & ~myP & ~theirPawnAtt;
        const int n = __builtin_popcountll(safe) + __builtin_popcountll(behind & safe);
        const int npc = __builtin_popcountll(p.occ[c]) - __builtin_popcountll(myP) - 1;     // own men that are neither pawns nor the king
        pm[PT_SPACE] = n * npc * npc / 20;
    }
    // ---- king shelter + pawn storm ----
    {
        auto shelter = [&](int kf, int kr) {
            if (kr > 2) return 20;                                                  // king walked up the board
            static const int STORM[8] = {0, 24, 14, 8, 4, 2, 0, 0};
            int pen = 0;
            for (int ff = std::max(0, kf - 1); ff <= std::min(7, kf + 1); ff++) {
                const U64 col = EM.file[ff] & myP, ecol = EM.file[ff] & thP;
                int ownRel = -1;
                if (!col) { pen += 18; if (!ecol) pen += 8; }
                else {
                    ownRel = c == WHITE ? __builtin_ctzll(col) / 8 : 7 - (63 - __builtin_clzll(col)) / 8;
                    pen += std::max(0, ownRel - kr - 1) * 6;                        // pawn far from the king: weaker cover
                    if (ownRel <= kr) pen += 10;
                }
                if (ecol) {                                                         // enemy pawn marching at the king
                    const int er = c == WHITE ? __builtin_ctzll(ecol) / 8 : 7 - (63 - __builtin_clzll(ecol)) / 8;
                    const int d = er - kr;
                    if (d >= 1 && d <= 5) pen += (ownRel >= 0 && er == ownRel + 1) ? STORM[d] / 3 : STORM[d];
                }
            }
            return pen;
        };
        const int kf = ksqC & 7, kr = relRank(c, ksqC);
        int pen = shelter(kf, kr);
        if (myCastle && kr == 0 && kf == 4) {                                       // can still castle: the castled squares count too
            if (myCastle & (c == WHITE ? CR_WK : CR_BK)) pen = std::min(pen, shelter(6, 0) + 6);
            if (myCastle & (c == WHITE ? CR_WQ : CR_BQ)) pen = std::min(pen, shelter(1, 0) + 10);
        }
        const int heavy = __builtin_popcountll(p.pieces[e][QUEEN]) * 2 + __builtin_popcountll(p.pieces[e][ROOK]);
        pm[PT_SHELTER] = -(pen * std::min(heavy + 1, 4) / 4) / KS_DIV;
    }

    static const int W[PT_N] = {P2_MOB_W, 100, P2_OUT_W, P2_OUT_W, P2_BISH_W, P2_ROOK_W, P2_SPACE_W, P2_SHEL_W};
    int sc = 0;
    for (int k = 0; k < PT_N; k++) {
        if (k == PT_SHELTER) petty = sc;            // everything so far is a small advantage; the shelter is part of the king attack
        const int v = (pm[k] * mg + pe[k] * eg) / 24 * W[k] / 100;
        if (parts) parts[k] = v;
        sc += v;
    }
    return sc;
}
#else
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
#endif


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
#ifdef F_POS2
    {
        static const char* pn[PT_N] = {"mobility", "double squares", "minors behind pawn", "outposts", "bishops", "rooks / queens", "space", "king shelter+storm"};
        const U64 wpa = pawnAttSet(p.pieces[WHITE][PAWN], WHITE), bpa = pawnAttSet(p.pieces[BLACK][PAWN], BLACK);
        int pw[PT_N], pb[PT_N], dummy = 0;
        const int tw = posTerms(p, WHITE, phase, bpa, A, dummy, pw), tb = posTerms(p, BLACK, phase, wpa, A, dummy, pb);
        std::cout << "POSITION             white   black\n";
        for (int i = 0; i < PT_N; i++) std::cout << "  " << pn[i] << std::string(20 - std::strlen(pn[i]), ' ') << pw[i] << "\t" << pb[i] << "\n";
#ifdef F_PAWN
        int st = 0; const int pp = pawnPart(p, phase, st);
        std::cout << "  pawn structure    " << st << "\t(white minus black), with passers " << pp << "\n";
#endif
        std::cout << "  total (no pawns)  " << tw << "\t" << tb << "\n";
    }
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
    if (phase > 24) phase = 24;
    int v = 0;
#ifdef F_KD
    v += kingDanger(p, c, phase, A);
#endif
#ifdef F_KAT
    v += kingAtk(p, c, phase, A, nullptr);
#endif
#ifndef NO_MN
    v += matingNet(p, c, A);
#endif
    return v;
}

// The bonus exists only while there is a real attack. It rewards: danger and pressure on the enemy king, a broken pawn
// shield, more attackers than defenders (so trading a defender is good and trading an attacker is bad), and keeping
// reserves (so trades that have nothing to do with the attack are slightly bad).
int kingFocus(const Position& p, const FocusCfg& cfg, FocusSide* info) {
    if (cfg.weight <= 0) return 0;
    static const int phaseW[6] = {0, 1, 1, 2, 4, 0};
    static const int AW[6] = {0, 2, 2, 3, 5, 0};
    int phase = 0;
    for (int k = 0; k < 2; k++) for (int pt = KNIGHT; pt <= QUEEN; pt++) phase += phaseW[pt] * __builtin_popcountll(p.pieces[k][pt]);
    if (phase < 10) return 0;                       // middlegame only
    if (phase > 24) phase = 24;
    EvAtt A;
    buildAtt(p, A);
    int v[2] = {0, 0};
    for (int c = 0; c < 2; c++) {
        const int e = c ^ 1, ek = p.kingSq(e), kf = ek % 8;
        const U64 zone = kingAtt[ek] | bit(ek);
        const U64 w = ((zone << 1) & ~0x0101010101010101ULL) | ((zone >> 1) & ~0x8080808080808080ULL) | zone;
        const U64 zone2 = w | (w << 8) | (w >> 8);
        int attackers = 0, atkW = 0, defW = 0;
        for (int i = 0; i < A.n[c]; i++) if (A.e[c][i].a & zone2) { attackers++; atkW += AW[A.e[c][i].pt]; }
        const int ck = p.kingSq(c) % 8;
        const int zu = (ck >= 3) + (ck >= 5), zt = (kf >= 3) + (kf >= 5);     // 0 long, 1 centre, 2 short
        const int mult = std::abs(zu - zt) == 2 ? cfg.opposite : zu == zt ? cfg.same : zt == 1 ? cfg.centre : cfg.exposed;
        int storm = 0;                              // potential before the pieces arrive
        if (std::abs(zu - zt) == 2 && p.pieces[c][QUEEN])
            for (int f = std::max(0, kf - 1); f <= std::min(7, kf + 1); f++) {
                const U64 b = p.pieces[c][PAWN] & EM.file[f];
                if (!b) continue;
                const int r = c == WHITE ? (63 - __builtin_clzll(b)) / 8 : 7 - __builtin_ctzll(b) / 8;
                storm += cfg.storm * std::max(0, std::min(r, 5) - 2);
            }
        if (info) { info[c].mult = mult; info[c].storm = storm; }
        v[c] = storm;
        if (attackers < 2) continue;
        for (int i = 0; i < A.n[e]; i++) {          // defenders: enemy pieces standing by their king or covering it
            const int sq = A.e[e][i].sq;
            if (std::max(std::abs(sq / 8 - ek / 8), std::abs(sq % 8 - kf)) <= 2 || (A.e[e][i].a & zone)) defW += AW[A.e[e][i].pt];
        }
        int shield = 0;
        const int rel = e == WHITE ? ek / 8 : 7 - ek / 8;
        if ((kf <= 2 || kf >= 5) && rel <= 1) {     // castled king: how much of its pawn cover is gone?
            const int dir = e == WHITE ? 1 : -1;
            for (int f = std::max(0, kf - 1); f <= std::min(7, kf + 1); f++) {
                U64 front = 0;
                for (int d = 1; d <= 2; d++) front |= bit((ek / 8 + dir * d) * 8 + f);
                if (!(front & p.pieces[e][PAWN])) shield += (EM.file[f] & p.pieces[e][PAWN]) ? 12 : 20;
            }
        }
        int zoneHits = 0;                           // kingDanger is 0 below two men on the zone: skip the work
        for (int i = 0; i < A.n[c]; i++) zoneHits += (A.e[c][i].a & zone) != 0;
        const int atk = (zoneHits >= 2 ? kingDanger(p, c, phase, A) : 0) + kingAtk(p, c, phase, A, nullptr);
        const int defend = std::max(-4, std::min(10, atkW - defW)) * 6;
        const int s = std::max(0, std::min(atk + shield + defend - cfg.minAtk, 300));
        const int pieces = A.n[c];
        v[c] += s * mult / 100 + cfg.reserve * pieces * std::min(s, 60) / 60;
        if (info) info[c] = {atk, shield, defend, storm, mult, v[c]};
    }
    int diff = (v[WHITE] - v[BLACK]) * cfg.weight / 100 * std::min(phase, 18) / 18;
    diff = std::max(-250, std::min(250, diff));
    return p.stm == WHITE ? diff : -diff;
}

}  // namespace joro


// ============================== JORO checkmate (implementation) ====
namespace joro {

CMInfo analyzeCM(const Position& pos) {
    CMInfo r;
    const int us = pos.stm, them = us ^ 1, k = pos.kingSq(us);
    r.checkers = pos.attackersTo(k, pos.all()) & pos.occ[them];
    r.ownBlocked = kingAtt[k] & pos.occ[us];
    MoveList ml;
    pos.genLegal(ml);
    for (int i = 0; i < ml.n; i++) {
        const Move m = ml.m[i];
        const int from = moveFrom(m), to = moveTo(m), fl = moveFlag(m);
        if (from == k) {
            if (fl != KING_CASTLE && fl != QUEEN_CASTLE) r.escapes |= bit(to);
        } else if (r.checkers) {
            const int victim = fl == EP ? (us == WHITE ? to - 8 : to + 8) : to;
            if (isCapture(m) && (r.checkers & bit(victim))) r.captures++;
            else r.blocks++;
        }
    }
    r.covered = kingAtt[k] & ~r.ownBlocked & ~r.escapes;
    return r;
}

// Men of the side to move whose capture of the queen on qsq is legal and wins material.
static U64 queenThreats(Position& p, int qsq) {
    U64 cand = p.attackersTo(qsq, p.all()) & p.occ[p.stm], out = 0;
    while (cand) {
        const int sq = __builtin_ctzll(cand); cand &= cand - 1;
        const Move m = makeMove(sq, qsq, CAPTURE);
        if (!p.see(m, 100)) continue;
        Undo u;
        p.make(m, u);
        if (p.moverSafe()) out |= bit(sq);
        p.unmake(m, u);
    }
    return out;
}
static U64 queenEscapes(const Position& p, int qsq, const MoveList& ml) {
    U64 out = 0;
    for (int i = 0; i < ml.n; i++)
        if (moveFrom(ml.m[i]) == qsq && p.see(ml.m[i], 0)) out |= bit(moveTo(ml.m[i]));
    return out;
}
// Threats against the queen on qsq when her owner is to move (what the attacker would do if nothing changed).
static U64 queenThreatsNow(const Position& p, int qsq) {
    Position t = p;
    Undo u;
    t.makeNull(u);
    return queenThreats(t, qsq);
}

QHInfo analyzeQH(const Position& pos) {
    QHInfo r;
    const int us = pos.stm, k = pos.kingSq(us);
    U64 queens = pos.pieces[us][QUEEN];
    if (!queens) return r;
    r.queen = __builtin_ctzll(queens);
    for (; queens; queens &= queens - 1) {                  // with several queens, take a threatened one
        const int q = __builtin_ctzll(queens);
        if (queenThreatsNow(pos, q)) { r.queen = q; break; }
    }
    const int q = r.queen;
    r.attackers = queenThreatsNow(pos, q);
    MoveList ml;
    pos.genLegal(ml);
    r.escapes = queenEscapes(pos, q, ml);
    const U64 lines = bishopAtt(q, pos.all()) | rookAtt(q, pos.all());
    r.ownBlocked = lines & pos.occ[us];
    r.covered = lines & ~pos.occ[us] & ~r.escapes;
    for (U64 b = r.escapes; b; b &= b - 1) {
        const int s = __builtin_ctzll(b);
        if (!queenGuards(s, k, pos.all() & ~bit(q))) r.leavesKing |= bit(s);
    }
    if (r.attackers) {
        Position t = pos;
        for (int i = 0; i < ml.n; i++) {
            const Move m = ml.m[i];
            if (moveFrom(m) == q) continue;
            Undo u;
            t.make(m, u);
            if (!queenThreats(t, q)) {
                if (isCapture(m) && (r.attackers & bit(moveTo(m)))) r.captures++;
                else r.blocks++;
            }
            t.unmake(m, u);
        }
    }
    return r;
}

int CMSolver::balance(const Position& pos, int c) {
    int v = 0;
    for (int pt = PAWN; pt <= QUEEN; pt++)
        v += PIECE_VALUE[pt] * (__builtin_popcountll(pos.pieces[c][pt]) - __builtin_popcountll(pos.pieces[c ^ 1][pt]));
    return v;
}

Move CMSolver::queenWin(Position& p) const {
    const int us = p.stm;
    if (!p.pieces[us ^ 1][QUEEN]) return 0;
    const int need = std::max(100, QH_GAIN - (balance(p, us) - matBase));
    MoveList ml;
    p.genMoves(ml, true, false);
    for (int i = 0; i < ml.n; i++) {
        const Move m = ml.m[i];
        if (!isCapture(m) || moveFlag(m) == EP || p.board[moveTo(m)] != QUEEN) continue;
        if (!isPromo(m) && !p.see(m, need)) continue;
        Undo u;
        p.make(m, u);
        const bool legal = p.moverSafe();
        p.unmake(m, u);
        if (legal) return m;
    }
    return 0;
}

int CMSolver::holes(const Position& pos, int c) {
    const int ek = pos.kingSq(c ^ 1);
    const U64 occNoKing = pos.all() & ~bit(ek);
    int n = 0;
    U64 cand = kingAtt[ek] & ~pos.occ[c ^ 1];
    while (cand) {
        const int sq = __builtin_ctzll(cand); cand &= cand - 1;
        if (!(pos.attackersTo(sq, occNoKing) & pos.occ[c])) n++;
    }
    return n;
}

U64 CMSolver::slotKey(U64 key, int depth) const {
    // Remaining depth is part of the key, so the search graph has no cycles.
    return key ^ ((generation * 1024 + (U64)(depth * 4 + checksOnly * 2 + qfilter + 1)) * 0x9E3779B97F4A7C15ULL);
}

bool CMSolver::lookup(U64 key, int depth, Entry& out) const {
    const U64 k = slotKey(key, depth);
    const Entry& e = table[k & (SIZE - 1)];
    if (e.key != k) return false;
    out = e;
    return true;
}

void CMSolver::save(U64 key, int depth, uint32_t pn, uint32_t dn, int dist) {
    const U64 k = slotKey(key, depth);
    table[k & (SIZE - 1)] = Entry{k, pn, dn, (int16_t)dist};
}

// One df-pn node. depth = plies left; orNode = the attacker is to move.
void CMSolver::mid(int depth, bool orNode, uint32_t thPn, uint32_t thDn) {
    nodes++;
    if (nodes >= limit || ((nodes & 7) == 0 && (*abortFn)())) stop = true;
    if (stop) return;
    const U64 key = pos.key;

    const bool hunt = goal == QUEEN_HUNT;
    if (hunt && orNode && queenWin(pos)) { save(key, depth, 0, INFPN, 1); return; }
    // A-progress for the hunt: how many safe squares the enemy queen has before our move
    int escBefore = 0;
    if (hunt && orNode && depth >= 5 && !pos.inCheck() && pos.pieces[pos.stm ^ 1][QUEEN]) {
        Position t = pos;
        Undo u;
        t.makeNull(u);
        MoveList ql;
        t.genLegal(ql);
        for (U64 b = t.pieces[t.stm][QUEEN]; b; b &= b - 1)
            escBefore += __builtin_popcountll(queenEscapes(t, __builtin_ctzll(b), ql));
    }

    struct Child { Move m; U64 key; uint32_t pn, dn; int dist; };
    Child ch[256];
    int n = 0;
    MoveList ml;
    pos.genLegal(ml);
    const int holesBefore = (orNode && !checksOnly && depth > 2) ? holes(pos, pos.stm) : 0;

    for (int i = 0; i < ml.n; i++) {
        const Move m = ml.m[i];
        Undo u;
        pos.make(m, u);
        const bool check = pos.inCheck();
        if (orNode && !check && (checksOnly || depth == 1)) { pos.unmake(m, u); continue; }
        // Queen hunt: a move without check must be a capture, threaten the queen (B) or take squares from her (A).
        if (hunt && orNode && !check && !isCapture(m) && !isPromo(m)) {
            bool useful = false;
            for (U64 b = pos.pieces[pos.stm][QUEEN]; b && !useful; b &= b - 1)
                useful = queenThreatsNow(pos, __builtin_ctzll(b)) != 0;
            if (!useful && depth >= 5) {
                MoveList ql;
                pos.genLegal(ql);
                int esc = 0;
                for (U64 b = pos.pieces[pos.stm][QUEEN]; b; b &= b - 1)
                    esc += __builtin_popcountll(queenEscapes(pos, __builtin_ctzll(b), ql));
                useful = esc < escBefore;
            }
            if (!useful) { pos.unmake(m, u); continue; }
        }
        if (qfilter)
        {
        // A quiet attacking move is only worth a branch when it makes progress on condition A:
        // it closes a free king square, or leaves the defender almost no reply, or wins material.
        if (orNode && !check && depth > 2 && !isCapture(m) && !isPromo(m)) {
            MoveList rr;
            pos.genLegal(rr);
            if (rr.n > quietReplies && holes(pos, pos.stm ^ 1) >= holesBefore) { pos.unmake(m, u); continue; }
        }
        }
        Child c{m, pos.key, 1, 1, 0};
        const bool repeated = std::find(path.begin(), path.end(), pos.key) != path.end();
        Entry e;
        if (repeated) { c.pn = INFPN; c.dn = 0; }
        else if (lookup(pos.key, depth - 1, e)) { c.pn = e.pn; c.dn = e.dn; c.dist = e.dist; }
        else if (orNode) {
            // The defender is to move: evaluate A, B, C through its legal replies.
            MoveList replies;
            pos.genLegal(replies);
            if (replies.n == 0) {                       // checkmate, or stalemate
                c.pn = check ? 0 : INFPN;
                c.dn = check ? INFPN : 0;
            } else if (depth - 1 == 0 || pos.halfmove >= 100) {
                c.pn = INFPN; c.dn = 0;
            } else {
                c.pn = (uint32_t)replies.n + (check ? 0 : 4);   // fewer defences = closer to mate
                if (hunt && !check && pos.pieces[pos.stm][QUEEN]) {     // fewer queen squares = closer to the catch
                    const int q = __builtin_ctzll(pos.pieces[pos.stm][QUEEN]);
                    c.pn = 1 + __builtin_popcountll(queenEscapes(pos, q, replies)) + (queenThreatsNow(pos, q) ? 0 : 6);
                }
            }
        } else if (depth - 1 == 0 || pos.halfmove >= 100) {
            c.pn = INFPN; c.dn = 0;
        } else if (hunt && !orNode && queenWin(pos)) {
            c.pn = 0; c.dn = INFPN; c.dist = 1;
        }
        pos.unmake(m, u);
        ch[n++] = c;
        if (orNode && c.pn == 0) break;                 // one mating move is enough
    }

    if (n == 0) {
        // OR node without candidate moves: no mate. AND node without moves: mated or stalemated.
        const bool mated = !orNode && pos.inCheck();
        save(key, depth, mated ? 0 : INFPN, mated ? INFPN : 0, 0);
        return;
    }

    path.push_back(key);
    for (;;) {
        U64 sum = 0;
        uint32_t best = INFPN + 1, second = INFPN;
        int bi = 0, shortest = 1 << 14, longest = 0;
        for (int i = 0; i < n; i++) {
            const uint32_t a = orNode ? ch[i].pn : ch[i].dn;   // minimised at this node
            const uint32_t b = orNode ? ch[i].dn : ch[i].pn;   // summed at this node
            sum += b;
            if (a < best) { second = std::min(best, INFPN); best = a; bi = i; }
            else if (a < second) second = a;
            if (ch[i].pn == 0) { shortest = std::min(shortest, ch[i].dist); longest = std::max(longest, ch[i].dist); }
        }
        const uint32_t total = (uint32_t)std::min<U64>(sum, INFPN);
        const uint32_t mn = std::min(best, INFPN);
        const uint32_t pn = orNode ? mn : total, dn = orNode ? total : mn;
        const int dist = pn == 0 ? 1 + (orNode ? shortest : longest) : 0;
        save(key, depth, pn, dn, dist);
        if (stop || pn == 0 || dn == 0 || pn >= thPn || dn >= thDn) break;

        Child& c = ch[bi];
        const uint32_t grown = (uint32_t)std::min<U64>((U64)second + second / 4 + 1, INFPN);   // 1+epsilon
        uint32_t cPn, cDn;
        if (orNode) {
            cPn = std::min(thPn, grown);
            cDn = (uint32_t)std::min<U64>((U64)thDn - dn + c.dn, INFPN);
        } else {
            cDn = std::min(thDn, grown);
            cPn = (uint32_t)std::min<U64>((U64)thPn - pn + c.pn, INFPN);
        }
        Undo u;
        pos.make(c.m, u);
        mid(depth - 1, !orNode, cPn, cDn);
        Entry e;
        if (lookup(pos.key, depth - 1, e)) { c.pn = e.pn; c.dn = e.dn; c.dist = e.dist; }
        pos.unmake(c.m, u);
    }
    path.pop_back();
}

bool CMSolver::prove(int depth) {
    const U64 rootKey = pos.key;
    mid(depth, true, INFPN, INFPN);
    Entry e;
    return lookup(rootKey, depth, e) && e.pn == 0;
}

// Follows proven entries: the attacker takes the shortest mate, the defender the longest defence.
void CMSolver::extractPv(int depth, std::vector<Move>& pv) {
    pv.clear();
    std::vector<std::pair<Move, Undo>> done;
    for (bool orNode = true; depth > 0; depth--, orNode = !orNode) {
        MoveList ml;
        pos.genLegal(ml);
        if (goal == QUEEN_HUNT && orNode) {
            if (const Move w = queenWin(pos)) { pv.push_back(w); break; }
        }
        Move pick = 0;
        int pickDist = orNode ? 1 << 14 : -1;
        for (int i = 0; i < ml.n; i++) {
            Undo u;
            pos.make(ml.m[i], u);
            Entry e;
            bool proven = lookup(pos.key, depth - 1, e) && e.pn == 0;
            if (!proven && !orNode) {                   // the entry was overwritten: prove this reply again
                stop = false;
                limit = nodes + 200000;
                mid(depth - 1, true, INFPN, INFPN);
                proven = lookup(pos.key, depth - 1, e) && e.pn == 0;
            }
            int dist = proven ? e.dist : 0;
            if (!proven && orNode && pos.inCheck()) {   // an immediate mate may not be stored
                MoveList r;
                pos.genLegal(r);
                proven = r.n == 0;
            }
            pos.unmake(ml.m[i], u);
            if (proven && (orNode ? dist < pickDist : dist > pickDist)) { pick = ml.m[i]; pickDist = dist; }
        }
        if (!pick) break;
        Undo u;
        pos.make(pick, u);
        done.push_back({pick, u});
        pv.push_back(pick);
    }
    for (size_t i = done.size(); i-- > 0;) pos.unmake(done[i].first, done[i].second);
}

CMResult CMSolver::solve(const Position& root, int maxMoves, U64 nodeLimit,
                         const std::vector<U64>& history, const std::function<bool()>& abort) {
    CMResult res;
    if (table.empty()) table.resize(SIZE);
    generation++;                             // old entries stop matching: no need to clear the table
    pos = root;
    nodes = 0;
    stop = false;
    abortFn = &abort;
    maxMoves = std::max(1, std::min(maxMoves, 32));

    // Positions already played count as repetitions (the current one is added by the search itself).
    matBase = balance(root, root.stm);
    std::vector<U64> past(history.begin(), history.empty() ? history.end() : history.end() - 1);

    auto attempt = [&](bool checks, int moves, U64 budget) {
        checksOnly = checks;
        stop = false;
        limit = nodes + budget;
        path = past;
        const U64 rootKey = pos.key;
        if (!prove(2 * moves - 1)) return false;
        Entry top;
        lookup(rootKey, 2 * moves - 1, top);
        std::vector<Move> line;
        extractPv(2 * moves - 1, line);
        if (line.empty() || line.size() % 2 == 0) return false;
        Position end = pos;                               // never report a line that does not end in mate
        for (size_t i = 0; i + 1 < line.size(); i++) end.make(line[i]);
        const Move last = line.back();
        const bool tookQueen = goal == QUEEN_HUNT && isCapture(last) && end.board[moveTo(last)] == QUEEN;
        end.make(last);
        if (!tookQueen && !analyzeCM(end).mate()) return false;
        res.found = true;
        res.pv = line;
        res.plies = std::max((int)top.dist, (int)line.size());
        return true;
    };
    auto left = [&] { return nodes < nodeLimit ? nodeLimit - nodes : 0; };

    // Stage 1: checks only. Cheap, reaches long mates.
    if (goal == KING) attempt(true, std::min(maxMoves, 16), std::min<U64>(nodeLimit / 4, 200000));
    // Stage 2: every attacking move (preparation, removing blockers/defenders), shortest first.
    const int upper = res.found ? std::min(maxMoves, res.movesToMate() - 1) : maxMoves;
    // Stage 2a: preparation moves only when they make progress on condition A (fast, not complete).
    // Stage 2b: every attacking move (complete). Limits tried: 1,2,3,4,5 then doubling, ending on `upper`.
    for (int pass = 0; pass < (complete && goal == KING ? 2 : 1) && !res.found; pass++) {
        qfilter = goal == KING && pass == 0;
        for (int m = 1; m <= upper && left() > 0 && !abort();) {
            if (attempt(false, m, left()) || m == upper) break;
            m = std::min(upper, m < 5 ? m + 1 : m * 2);
        }
    }
    qfilter = false;
    res.nodes = nodes;
    return res;
}

}  // namespace joro


// ============================== search (implementation) =============
namespace joro {

enum { TT_EXACT = 0, TT_LOWER = 1, TT_UPPER = 2 };
static const int INF = 32001;
static const int VALUE_NONE = 32002;
   // fits int16_t, outside the score range

static inline int toTT(int s, int ply) {
    if (s >= MATE_BOUND) return s + ply;
    if (s <= -MATE_BOUND) return s - ply;
    return s;
}
static inline int fromTT(int s, int ply) {
    if (s >= MATE_BOUND) return s - ply;
    if (s <= -MATE_BOUND) return s + ply;
    return s;
}

static inline U64 packTT(const TTData& d) { U64 u; std::memcpy(&u, &d, sizeof u); return u; }
static inline TTData unpackTT(U64 u) { TTData d; std::memcpy(&d, &u, sizeof d); return d; }

// ---- Transposition table: 4-way buckets, generation aging, depth-preferred replacement, lockless ----
void TT::resize(size_t mb) {
    size_t entries = mb * 1024 * 1024 / sizeof(TTEntry);
    size_t n = 1;
    while (n * 2 <= entries) n *= 2;
    if (n < 4) n = 4;
    std::vector<TTEntry> fresh(n);
    table.swap(fresh);
    mask = n - 1;
    generation = 0;
}

void TT::clear() {
    for (TTEntry& x : table) {
        x.keyx.store(0, std::memory_order_relaxed);
        x.data.store(0, std::memory_order_relaxed);
    }
    generation = 0;
}

TTEntry* TT::probe(U64 key, TTData& out, bool& hit) {
    TTEntry* b = &table[key & mask & ~3ULL];
    for (int i = 0; i < 4; i++) {
        U64 d = b[i].data.load(std::memory_order_relaxed);
        U64 kx = b[i].keyx.load(std::memory_order_relaxed);
        if ((kx ^ d) == key) { out = unpackTT(d); hit = true; return &b[i]; }
    }
    hit = false;
    auto value = [&](const TTEntry& x) {
        U64 d = x.data.load(std::memory_order_relaxed), kx = x.keyx.load(std::memory_order_relaxed);
        if (kx == 0 && d == 0) return -100000;                // empty slot: always first victim
        TTData t = unpackTT(d);
        int age = (generation - (t.genFlag >> 3)) & 31;
        return (int)t.depth - 8 * age;                        // shallow + old = cheap to lose
    };
    TTEntry* r = &b[0];
    for (int i = 1; i < 4; i++)
        if (value(b[i]) < value(*r)) r = &b[i];
    return r;
}

void TT::store(TTEntry* e, U64 key, Move m, int score, int eval, int depth, int flag, bool pv, int ply) {
    U64 d0 = e->data.load(std::memory_order_relaxed), kx0 = e->keyx.load(std::memory_order_relaxed);
    const bool same = (kx0 ^ d0) == key;
    TTData cur = unpackTT(d0), nd = cur;
    const bool moveChanged = m || !same;
    if (moveChanged) nd.move = m;                             // never erase a known move with "no move"
    int age = (generation - (cur.genFlag >> 3)) & 31;
    bool overwrite = flag == TT_EXACT || !same || depth + 2 * pv > cur.depth - 4 || age;
    if (overwrite) {
        nd.score = (int16_t)toTT(score, ply);
        nd.eval = (int16_t)eval;
        nd.depth = (int8_t)std::min(depth, 127);
        nd.genFlag = (uint8_t)((generation << 3) | (pv << 2) | flag);
    } else if (!moveChanged) {
        return;                                               // nothing to write
    }
    U64 d1 = packTT(nd);
    e->data.store(d1, std::memory_order_relaxed);
    e->keyx.store(key ^ d1, std::memory_order_relaxed);
}

// Per-mille fill of the current generation, sampled over the first 1000 entries (UCI "hashfull").
int TT::hashfull() const {
    size_t n = std::min<size_t>(1000, table.size());
    if (n == 0) return 0;
    size_t cnt = 0;
    for (size_t i = 0; i < n; i++) {
        U64 d = table[i].data.load(std::memory_order_relaxed), kx = table[i].keyx.load(std::memory_order_relaxed);
        if ((kx | d) != 0 && (unpackTT(d).genFlag >> 3) == generation) cnt++;
    }
    return (int)(cnt * 1000 / n);
}

Searcher::Searcher(bool owner) {
    for (int d = 0; d < 64; d++)
        for (int i = 0; i < 64; i++)
            lmr[d][i] = (d > 0 && i > 0) ? int(0.75 + std::log(double(d)) * std::log(double(i)) / 2.25) : 0;
    if (owner) setHashMB(64);
    newGame();
}

void Searcher::setHashMB(size_t mb) { tt->resize(mb); }

void Searcher::clearState() {
    std::memset(history, 0, sizeof(history));
    std::memset(killers, 0, sizeof(killers));
    contHist.assign(6 * 64 * 6 * 64, 0);
    std::memset(captHist, 0, sizeof(captHist));
    std::memset(corrPawn, 0, sizeof(corrPawn));
    std::memset(corrMat, 0, sizeof(corrMat));
    for (int i = 0; i < MAX_PLY + 4; i++) { movedPiece[i] = 6; movedTo[i] = 0; }
}

int Searcher::corrIndexPawn(const Position& pos) const {
    U64 h = pos.pieces[0][PAWN] * 0x9E3779B97F4A7C15ULL ^ pos.pieces[1][PAWN] * 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ULL;
    return (int)(h >> 50) & (CORR_SIZE - 1);
}

int Searcher::corrIndexMat(const Position& pos) const {
    U64 k = 0;
    for (int c = 0; c < 2; c++)
        for (int pt = 0; pt < 5; pt++) k = k * 11 + (U64)__builtin_popcountll(pos.pieces[c][pt]);
    k *= 0x9E3779B97F4A7C15ULL; k ^= k >> 31;
    return (int)(k >> 50) & (CORR_SIZE - 1);
}

// ---- NNUE glue: one accumulator per ply, updated lazily. make() only records what the move changed (nnPush);
// the accumulator is built from the nearest clean ancestor when a node really needs an evaluation (nnEnsure).
void Searcher::nnRoot(const Position& pos) {
    if (!nn::active()) return;
    nn::refresh(pos, nnAcc[0]);
    nnDirty[0] = false;
}

void Searcher::nnPush(int ply, const Position& after, Move m, const Undo& u) {
    if (!nn::active()) return;
    nn::Rec& r = nnRec[ply + 1];
    const int from = moveFrom(m), to = moveTo(m), fl = moveFlag(m);
    r.kind = 1;
    r.us = (int8_t)(after.stm ^ 1);
    r.placed = (int8_t)after.board[to];
    r.moved = (int8_t)(isPromo(m) ? (int)PAWN : (int)after.board[to]);
    r.from = (int8_t)from; r.to = (int8_t)to;
    r.capSq = -1; r.cap = 0; r.rookFrom = -1; r.rookTo = -1;
    if (fl == EP) { r.cap = (int8_t)PAWN; r.capSq = (int8_t)(r.us == WHITE ? to - 8 : to + 8); }
    else if (fl & 4) { r.cap = (int8_t)u.captured; r.capSq = (int8_t)to; }
    if (fl == KING_CASTLE)  { r.rookFrom = (int8_t)(to + 1); r.rookTo = (int8_t)(to - 1); }
    if (fl == QUEEN_CASTLE) { r.rookFrom = (int8_t)(to - 2); r.rookTo = (int8_t)(to + 1); }
    nnDirty[ply + 1] = true;
}

void Searcher::nnNull(int ply) {
    if (!nn::active()) return;
    nnRec[ply + 1].kind = 0;
    nnDirty[ply + 1] = true;
}

void Searcher::nnEnsure(int ply) {
    int j = ply;
    while (nnDirty[j]) j--;               // nnDirty[0] is always false after nnRoot()
    for (int k = j + 1; k <= ply; k++) {
        if (nnRec[k].kind == 0) std::memcpy(&nnAcc[k], &nnAcc[k - 1], sizeof(nn::Acc));
        else nn::update(nnAcc[k], nnAcc[k - 1], nnRec[k]);
        nnDirty[k] = false;
    }
}

int Searcher::evalPos(const Position& pos, int ply) {
    if (!nn::active()) return evaluate(pos) + kingFocus(pos, focus);
    nnEnsure(ply);
#ifdef NNUE_CHECK
    {
        nn::Acc ref;
        nn::refresh(pos, ref);
        if (std::memcmp(ref.v, nnAcc[ply].v, sizeof ref.v) != 0) {
            std::cerr << "NNUE accumulator mismatch at ply " << ply << " fen " << pos.fen() << std::endl;
            std::abort();
        }
    }
#endif
    int v = nn::output(nnAcc[ply], pos.stm, nn::bucketOf(pos));
    if (focus.hce > 0) v = (v * (100 - focus.hce) + evaluateHCE(pos) * focus.hce) / 100;
    return v + kingFocus(pos, focus);
}

int Searcher::correctedEval(const Position& pos, int raw) const {
    int c = (corrPawn[pos.stm][corrIndexPawn(pos)] + corrMat[pos.stm][corrIndexMat(pos)]) / (2 * CORR_GRAIN);
    return std::max(-MATE_BOUND + 1, std::min(MATE_BOUND - 1, raw + c));
}

void Searcher::updateCorrection(const Position& pos, int depth, int diff) {
    const int target = std::max(-160, std::min(160, diff)) * CORR_GRAIN;
    const int w = std::min(depth + 1, 16);
    int16_t& a = corrPawn[pos.stm][corrIndexPawn(pos)];
    int16_t& b = corrMat[pos.stm][corrIndexMat(pos)];
    a = (int16_t)((a * (256 - w) + target * w) / 256);
    b = (int16_t)((b * (256 - w) + target * w) / 256);
}

static inline int contIdx(int pp, int pt, int pc, int to) { return ((pp * 64 + pt) * 6 + pc) * 64 + to; }

int Searcher::quietScore(const Position& pos, Move m, int ply) const {
    const int from = moveFrom(m), to = moveTo(m), pc = pos.board[from];
    int s = history[pos.stm][from][to];
    if (ply >= 1 && movedPiece[ply - 1] < 6) s += contHist[contIdx(movedPiece[ply - 1], movedTo[ply - 1], pc, to)];
    if (ply >= 2 && movedPiece[ply - 2] < 6) s += contHist[contIdx(movedPiece[ply - 2], movedTo[ply - 2], pc, to)];
    return s;
}

int Searcher::capScore(const Position& pos, Move m) const {
    const int victim = moveFlag(m) == EP ? (int)PAWN : (int)pos.board[moveTo(m)];
    return PIECE_VALUE[victim] * 8 + captHist[pos.board[moveFrom(m)]][moveTo(m)][victim] / 8 - (int)pos.board[moveFrom(m)];
}

void Searcher::updateQuiet(const Position& pos, int ply, Move m, int bonus) {
    const int from = moveFrom(m), to = moveTo(m), pc = pos.board[from];
    int& h = history[pos.stm][from][to];
    h += bonus - h * std::abs(bonus) / 16384;
    for (int k = 1; k <= 2; k++) {
        if (ply >= k && movedPiece[ply - k] < 6) {
            int16_t& c = contHist[contIdx(movedPiece[ply - k], movedTo[ply - k], pc, to)];
            c = (int16_t)(c + bonus - c * std::abs(bonus) / 16384);
        }
    }
}

// History bonus for the quiet move played one ply earlier (by the side not to move now).
void Searcher::updatePrior(const Position& pos, int ply, int bonus) {
    const int to = movedTo[ply - 1], pc = movedPiece[ply - 1];
    int& h = history[pos.stm ^ 1][movedFrom[ply - 1]][to];
    h += bonus - h * bonus / 16384;
    if (ply >= 2 && movedPiece[ply - 2] < 6) {
        int16_t& c = contHist[contIdx(movedPiece[ply - 2], movedTo[ply - 2], pc, to)];
        c = (int16_t)(c + bonus - c * bonus / 16384);
    }
}

void Searcher::updateCapt(const Position& pos, Move m, int bonus) {
    const int victim = moveFlag(m) == EP ? (int)PAWN : (int)pos.board[moveTo(m)];
    int16_t& c = captHist[pos.board[moveFrom(m)]][moveTo(m)][victim];
    c = (int16_t)(c + bonus - c * std::abs(bonus) / 16384);
}

void Searcher::newGame() {
    tt->clear();
    clearState();
    for (auto& h : helpers) h->clearState();
}

void Searcher::setThreads(int n) {
    n = std::max(1, std::min(n, 64));
    helpers.clear();
    for (int i = 1; i < n; i++) {
        helpers.push_back(std::make_unique<Searcher>(false));
        helpers.back()->tt = tt;
        helpers.back()->quiet = true;
    }
}

U64 Searcher::totalNodes() const {
    U64 n = nodes;
    for (const auto& h : helpers) n += h->nodesPub.load(std::memory_order_relaxed);
    return n;
}

long long Searcher::elapsedMs() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
}

void Searcher::checkTime() {
    nodesPub.store(nodes, std::memory_order_relaxed);
    if (stopFlag.load()) stopped = true;
    if (cmHit.load(std::memory_order_relaxed)) stopped = true;   // the mate hunter proved a mate
    if (extStop && extStop->load(std::memory_order_relaxed)) stopped = true;   // helper: main thread says stop
    if (maxNodes > 0 && (long long)totalNodes() >= maxNodes) stopped = true;
    if (pondering.load()) return;                       // pondering: only "stop"/nodes can end it
    if (hardMs > 0 && elapsedMs() >= hardMs) stopped = true;
}

// Draw by 50-move rule (unless the side to move is mated), dead material or repetition.
bool Searcher::isDraw(const Position& pos) const {
    if (pos.halfmove >= 100) {
        if (!pos.inCheck()) return true;
        MoveList ml;
        pos.genLegal(ml);
        return ml.n > 0;
    }
    U64 heavy = 0, minors = 0;
    for (int c = 0; c < 2; c++) {
        heavy |= pos.pieces[c][PAWN] | pos.pieces[c][ROOK] | pos.pieces[c][QUEEN];
        minors |= pos.pieces[c][KNIGHT] | pos.pieces[c][BISHOP];
    }
    if (!heavy && !(minors & (minors - 1))) return true;   // K vs K, K+minor vs K
    return isRepetition(pos);
}

bool Searcher::isRepetition(const Position& pos) const {
    int n = (int)keys.size();
    int lim = std::max(0, n - 1 - pos.halfmove);
    for (int i = n - 3; i >= lim; i -= 2)
        if (keys[i] == pos.key) return true;
    return false;
}

int Searcher::scoreMove(const Position& pos, Move m, Move ttMove, int ply) const {
    if (m == ttMove) return 1000000;
    int fl = moveFlag(m);
    if (isCapture(m) || isPromo(m)) {
        int s = 100000;
        if (isCapture(m)) {
            s += capScore(pos, m);
            if (!isPromo(m) && !pos.see(m, 0)) s -= 250000;   // losing capture: after quiets
        }
        if (isPromo(m)) s += (fl & 3) == 3 ? 8000 : -50000;
        return s;
    }
    if (m == killers[ply][0]) return 90000;
    if (m == killers[ply][1]) return 80000;
    return quietScore(pos, m, ply);
}

#if defined(F_KFO) || defined(F_KFL)
// What does a quiet move do against the enemy king? Built once per node, asked per move (direct checks only).
struct KingAim {
    enum { NONE, JOIN, CHECK };
    U64 ring, chk[6], occ;
    bool armed;                       // enough material left to attack with
    explicit KingAim(const Position& p) {
        const int c = p.stm, e = c ^ 1, ek = p.kingSq(e);
        occ = p.all();
        ring = kingAtt[ek] | bit(ek);
        chk[PAWN] = pawnAtt[e][ek];
        chk[KNIGHT] = knightAtt[ek];
        chk[BISHOP] = bishopAtt(ek, occ);
        chk[ROOK] = rookAtt(ek, occ);
        chk[QUEEN] = chk[BISHOP] | chk[ROOK];
        chk[KING] = 0;
#ifdef F_QHUNT
        for (int pt = 0; pt < 4; pt++) hunt[pt] = 0;
        for (U64 b = p.pieces[e][QUEEN]; b; b &= b - 1) {
            const int q = __builtin_ctzll(b);
            hunt[PAWN] |= pawnAtt[e][q];
            hunt[KNIGHT] |= knightAtt[q];
            hunt[BISHOP] |= bishopAtt(q, occ);
            hunt[ROOK] |= rookAtt(q, occ);
        }
#endif
        armed = p.pieces[c][QUEEN] || __builtin_popcountll(p.pieces[c][ROOK] | p.pieces[c][KNIGHT] | p.pieces[c][BISHOP]) >= 2;
    }
#ifdef F_QHUNT
    U64 hunt[4];                      // squares from which a pawn / minor / rook attacks the enemy queen
    bool hunts(const Position& p, Move m) const {
        const int pt = p.board[moveFrom(m)];
        return pt <= ROOK && (hunt[pt] & bit(moveTo(m))) && p.see(m, 0);
    }
#endif
    static U64 attacks(int pt, int sq, U64 o) {
        switch (pt) {
            case KNIGHT: return knightAtt[sq];
            case BISHOP: return bishopAtt(sq, o);
            case ROOK:   return rookAtt(sq, o);
            case QUEEN:  return bishopAtt(sq, o) | rookAtt(sq, o);
            default:     return 0;
        }
    }
    // CHECK: gives check without losing material.  JOIN: a piece that did not hit the king zone now does (safely).
    int kind(const Position& p, Move m) const {
        if (!armed) return NONE;
        const int from = moveFrom(m), to = moveTo(m), pt = p.board[from];
        if (chk[pt] & bit(to)) return p.see(m, 0) ? CHECK : NONE;
        if (!(attacks(pt, to, occ ^ bit(from)) & ring) || (attacks(pt, from, occ) & ring)) return NONE;
        return p.see(m, 0) ? JOIN : NONE;
    }
};
#endif
#ifndef KF_ORD_CHK
#define KF_ORD_CHK (TUNE[19] * 100)     // ordering bonus on the history scale (about +-49000)
#endif
#ifndef KF_ORD_JOIN
#define KF_ORD_JOIN (TUNE[20] * 100)
#endif

// Staged move picker: TT move, good captures (SEE>=0, queen promos), killers, quiets (history),
// then losing captures / underpromotions. Quiets are only generated if reached.
struct MovePicker {
    enum Stage { TT, GEN_CAPS, GOOD_CAPS, KILLER1, KILLER2, GEN_QUIETS, QUIETS, BAD_CAPS, DONE };
    const Position& pos;
    const Searcher& S;
    int ply;
    Move tt, k0, k1;
    Stage stage = TT;
    Move good[256]; int gs[256]; int ng = 0, ig = 0;
    Move bad[256];  int bs[256]; int nb = 0, ib = 0;
    Move qm[256];   int qs[256]; int nq = 0, iq = 0;

    MovePicker(const Position& p, const Searcher& s, Move ttMove, int ply_)
        : pos(p), S(s), ply(ply_), tt(ttMove), k0(s.killers[ply_][0]), k1(s.killers[ply_][1]) {}

    static Move pickBest(Move* m, int* sc, int n, int& i) {
        if (i >= n) return 0;
        int bi = i;
        for (int j = i + 1; j < n; j++) if (sc[j] > sc[bi]) bi = j;
        std::swap(m[i], m[bi]); std::swap(sc[i], sc[bi]);
        return m[i++];
    }
    bool validKiller(Move k) const {
        return k && k != tt && !isCapture(k) && !isPromo(k) && pos.isPseudoLegal(k);
    }

    Move next() {
        for (;;) {
            switch (stage) {
            case TT:
                stage = GEN_CAPS;
                if (tt && pos.isPseudoLegal(tt)) return tt;
                tt = 0;
                break;
            case GEN_CAPS: {
                MoveList ml;
                pos.genMoves(ml, true, false);
                for (int i = 0; i < ml.n; i++) {
                    Move m = ml.m[i];
                    if (m == tt) continue;
                    int fl = moveFlag(m);
                    int s = 0;
                    if (isCapture(m)) s = S.capScore(pos, m);
                    bool isGood;
                    if (isPromo(m)) isGood = (fl & 3) == 3;
                    else isGood = pos.see(m, 0);
                    if (isPromo(m) && isGood) s += 8000;
                    if (isGood) { good[ng] = m; gs[ng++] = s; }
                    else        { bad[nb] = m;  bs[nb++] = s; }
                }
                stage = GOOD_CAPS;
                break;
            }
            case GOOD_CAPS: {
                Move m = pickBest(good, gs, ng, ig);
                if (m) return m;
                stage = KILLER1;
                break;
            }
            case KILLER1:
                stage = KILLER2;
                if (validKiller(k0)) return k0;
                break;
            case KILLER2:
                stage = GEN_QUIETS;
                if (k1 != k0 && validKiller(k1)) return k1;
                break;
            case GEN_QUIETS: {
                MoveList ml;
                pos.genMoves(ml, false, true);
#ifdef F_KFO
                const KingAim aim(pos);
#endif
                for (int i = 0; i < ml.n; i++) {
                    Move m = ml.m[i];
                    if (m == tt || m == k0 || m == k1) continue;
                    qm[nq] = m;
                    qs[nq] = S.quietScore(pos, m, ply);
#ifdef F_KFO
                    const int k = aim.kind(pos, m);
                    if (k) qs[nq] += k == KingAim::CHECK ? KF_ORD_CHK : KF_ORD_JOIN;
#ifdef F_QHUNT
                    if (aim.hunts(pos, m)) qs[nq] += QH_ORD;
#endif
#endif
                    nq++;
                }
                stage = QUIETS;
                break;
            }
            case QUIETS: {
                Move m = pickBest(qm, qs, nq, iq);
                if (m) return m;
                stage = BAD_CAPS;
                break;
            }
            case BAD_CAPS: {
                Move m = pickBest(bad, bs, nb, ib);
                if (m) return m;
                stage = DONE;
                break;
            }
            case DONE: return 0;
            }
        }
    }
};

int Searcher::qsearch(Position& pos, int alpha, int beta, int ply) {
    nodes++;
    if (ply > seldepth) seldepth = ply;
    if ((nodes & 2047) == 0 || (maxNodes > 0 && (long long)nodes >= maxNodes)) checkTime();
    if (stopped) return 0;
    if (isDraw(pos)) return 0;
    if (ply >= MAX_PLY - 1) return evalPos(pos, ply);

    const bool pvNode = beta - alpha > 1;
    const bool inCheck = pos.inCheck();
    const int origAlpha = alpha;

    // TT probe: any stored depth (>= 0) is at least as deep as a qsearch.
    bool ttHit;
    TTData td;
    TTEntry* e = tt->probe(pos.key, td, ttHit);
    Move ttMove = 0;
    int ttEval = VALUE_NONE;
    if (ttHit) {
        ttMove = td.move;
        ttEval = td.eval;
        int s = fromTT(td.score, ply), fl = td.genFlag & 3;
        if (!pvNode && (fl == TT_EXACT || (fl == TT_LOWER && s >= beta) || (fl == TT_UPPER && s <= alpha)))
            return s;
    }

    int best, eval = VALUE_NONE, rawEval = VALUE_NONE;
    int qAtk = -1000000;              // king-attack advantage of the side to move, computed lazily (F_SACP)
    if (!inCheck) {
        rawEval = ttEval != VALUE_NONE ? ttEval : evalPos(pos, ply);
        eval = correctedEval(pos, rawEval);
        best = eval;
        if (ttHit) {   // the TT score is a better stand-pat estimate when its bound points the right way
            const int s = fromTT(td.score, ply), fl = td.genFlag & 3;
            if (std::abs(s) < MATE_BOUND && (fl == TT_EXACT || (fl == TT_LOWER && s > best) || (fl == TT_UPPER && s < best))) best = s;
        }
        if (best >= beta) {
            if (!ttHit) tt->store(e, pos.key, 0, best, rawEval, 0, TT_LOWER, false, ply);
            return best;
        }
        if (best > alpha) alpha = best;
    } else best = -MATE + ply;

    MoveList ml;
    pos.genPseudo(ml, !inCheck);
    int legal = 0;
    Move bestMove = 0;

    int sc[256];
    for (int i = 0; i < ml.n; i++) sc[i] = scoreMove(pos, ml.m[i], ttMove, ply);

    for (int i = 0; i < ml.n; i++) {
        int bi = i;
        for (int j = i + 1; j < ml.n; j++) if (sc[j] > sc[bi]) bi = j;
        std::swap(ml.m[i], ml.m[bi]); std::swap(sc[i], sc[bi]);
        Move m = ml.m[i];
        bool tactical = isCapture(m) || ((moveFlag(m) & 8) && (moveFlag(m) & 3) == 3);
        if (!inCheck && !tactical) continue;
        if (best > -MATE_BOUND) {
            if (inCheck && !tactical && legal > 0) continue;                       // enough quiet evasions
            if (!inCheck && !isPromo(m) && eval + 150 <= alpha && !pos.see(m, 1)) { best = std::max(best, eval + 150); continue; }
        }
        if (!inCheck && isCapture(m) && !isPromo(m)) {
            int victim = moveFlag(m) == EP ? (int)PAWN : (int)pos.board[moveTo(m)];
            if (best + PIECE_VALUE[victim] + 200 < alpha) continue;  // delta pruning
            if (!pos.see(m, 0)) {                                     // losing capture ...
                bool sacCap = false;
#ifdef F_SACP
                // ... unless it lands next to the enemy king while we hold a king attack: then it opens the king up
                const int ek = pos.kingSq(pos.stm ^ 1), to = moveTo(m);
                if (std::max(std::abs(to / 8 - ek / 8), std::abs(to % 8 - ek % 8)) <= 1) {
                    if (qAtk == -1000000) qAtk = attackAdv(pos, pos.stm);
                    sacCap = qAtk >= SAC_T;
                }
#endif
                if (!sacCap) continue;
            }
        }
        Undo u;
        pos.make(m, u);
        if (!pos.moverSafe()) { pos.unmake(m, u); continue; }
        legal++;
        nnPush(ply, pos, m, u);
        keys.push_back(pos.key);
        movedPiece[ply] = pos.board[moveTo(m)]; movedTo[ply] = moveTo(m);
        int score = -qsearch(pos, -beta, -alpha, ply + 1);
        keys.pop_back();
        pos.unmake(m, u);
        if (stopped) return 0;
        if (score > best) {
            best = score;
            if (score > alpha) {
                bestMove = m;
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }
    if (inCheck && legal == 0) return -MATE + ply;

    // Only fill empty/victim slots here: a qsearch result must not overwrite a (possibly deeper) main-search entry.
    if (!ttHit) {
        int flag = best >= beta ? TT_LOWER : (best > origAlpha ? TT_EXACT : TT_UPPER);
        tt->store(e, pos.key, flag == TT_UPPER ? 0 : bestMove, best, rawEval, 0, flag, pvNode || (ttHit && (td.genFlag & 4)), ply);
    }
    return best;
}

int Searcher::search(Position& pos, int depth, int alpha, int beta, int ply, bool nullOk, bool cutNode, Move excluded) {
    pvLen[ply] = ply;
    if (ply > seldepth) seldepth = ply;
    staticEval[ply] = VALUE_NONE;   // must be reset first: early returns / in-check nodes leave it unknown
    if (stopped) return 0;
    nodes++;
    if ((nodes & 2047) == 0 || (maxNodes > 0 && (long long)nodes >= maxNodes)) checkTime();
    if (stopped) return 0;

    const bool pvNode = beta - alpha > 1;
    const bool rootNode = ply == 0;
    if (ply > 0 && isDraw(pos)) return 0;
    if (ply >= MAX_PLY - 1) return evalPos(pos, ply);

    const bool inCheck = pos.inCheck();
    if (inCheck && ply < 2 * rootDepth) {            // limit: perpetual checks must not extend forever
        depth++;
#ifdef F_HUNT
        if (depth >= HUNT_D && depth <= HUNT_MAXD && huntCage(pos)) depth++;
#endif
    }
    if (depth <= 0) return qsearch(pos, alpha, beta, ply);

    // Mate distance pruning
    alpha = std::max(alpha, -MATE + ply);
    beta = std::min(beta, MATE - ply - 1);
    if (alpha >= beta) return alpha;

    // Transposition table (copy everything we need: children may recycle this slot).
    // During a singular-extension verification search (excluded != 0) the entry describes the full node, so ignore it.
    bool ttHit;
    TTData td;
    TTEntry* e = tt->probe(pos.key, td, ttHit);
    if (excluded) ttHit = false;
    Move ttMove = 0;
    bool ttPv = pvNode;
    int ttEval = VALUE_NONE, ttScore = VALUE_NONE, ttFlag = TT_UPPER, ttDepth = 0;
    if (ttHit) {
        ttMove = td.move;
        ttEval = td.eval;
        ttScore = fromTT(td.score, ply);
        ttFlag = td.genFlag & 3;
        ttDepth = td.depth;
        if (td.genFlag & 4) ttPv = true;
        if (ply > 0 && ttDepth >= depth && !pvNode) {
            if (ttFlag == TT_EXACT || (ttFlag == TT_LOWER && ttScore >= beta) || (ttFlag == TT_UPPER && ttScore <= alpha)) {
                return ttScore;
            }
        }
    }

    // Static eval (cached in the TT when available) and the "improving" flag.
    // pruneEval: the static eval refined by the TT score when its bound points the right way.
    int eval = VALUE_NONE, rawEval = VALUE_NONE, pruneEval = VALUE_NONE;
    bool improving = false;
    int atkNode = -1000000;           // king-attack advantage of the side to move, computed lazily (F_SACP)
    if (!inCheck) {
        rawEval = ttEval != VALUE_NONE ? ttEval : evalPos(pos, ply);
        eval = correctedEval(pos, rawEval);
        staticEval[ply] = eval;
        pruneEval = eval;
        if (ttScore != VALUE_NONE && std::abs(ttScore) < MATE_BOUND &&
            (ttFlag == TT_EXACT || (ttFlag == TT_LOWER && ttScore > eval) || (ttFlag == TT_UPPER && ttScore < eval)))
            pruneEval = ttScore;
        if (ply >= 2 && staticEval[ply - 2] != VALUE_NONE) improving = eval > staticEval[ply - 2];
        else if (ply >= 4 && staticEval[ply - 4] != VALUE_NONE) improving = eval > staticEval[ply - 4];
    }

    // Internal iterative reduction: no TT move means poor ordering here; search shallower and let the TT learn it.
    if (depth >= 4 && !ttMove && !excluded) depth--;

    if (!pvNode && !inCheck) {
        // Razoring: hopeless at low depth -> verify with qsearch
        if (depth <= 3 && !excluded && std::abs(alpha) < MATE_BOUND && pruneEval + 260 * depth < alpha) {
            int v = qsearch(pos, alpha - 1, alpha, ply);
            if (stopped) return 0;
            if (v < alpha) return v;
        }
        // Reverse futility pruning (smaller margin when improving)
        if (depth <= 7 && !excluded && pruneEval - 90 * (depth - improving) >= beta && std::abs(beta) < MATE_BOUND)
            return (pruneEval + beta) / 2;
        // Null move pruning
        const int us = pos.stm;
        bool nonPawn = pos.pieces[us][KNIGHT] | pos.pieces[us][BISHOP] | pos.pieces[us][ROOK] | pos.pieces[us][QUEEN];
        if (nullOk && !excluded && depth >= 3 && ply >= nmpMinPly && pruneEval >= beta && nonPawn &&
            !(ttHit && ttFlag == TT_UPPER && ttScore < beta)) {
            int R = 3 + depth / 4 + std::min((pruneEval - beta) / 200, 3);
            Undo u;
            pos.makeNull(u);
            nnNull(ply);
            keys.push_back(pos.key);
            movedPiece[ply] = 6; movedTo[ply] = 0; movedQuiet[ply] = false;
            int score = -search(pos, depth - 1 - R, -beta, -beta + 1, ply + 1, false, !cutNode);
            keys.pop_back();
            pos.unmakeNull(u);
            if (stopped) return 0;
            if (score >= beta) {
                if (score >= MATE_BOUND) score = beta;
                if (depth < 12 || nmpMinPly) return score;
                nmpMinPly = ply + 3 * (depth - 1 - R) / 4;      // verify with a real reduced search, no null move
                const int v = search(pos, depth - 1 - R, beta - 1, beta, ply, false, false);
                nmpMinPly = 0;
                staticEval[ply] = eval;
                pvLen[ply] = ply;
                if (stopped) return 0;
                if (v >= beta) return score;
            }
        }
        // ProbCut: a good capture that already beats beta by a margin at reduced depth very likely cuts here too
        const int probBeta = beta + 190 - 50 * improving;
        if (depth >= 5 && !excluded && std::abs(beta) < MATE_BOUND &&
            !(ttHit && ttDepth >= depth - 3 && ttScore != VALUE_NONE && ttScore < probBeta)) {
            MoveList cl;
            pos.genMoves(cl, true, false);
            for (int i = 0; i < cl.n; i++) {
                Move m = cl.m[i];
                if (isPromo(m) && (moveFlag(m) & 3) != 3) continue;
                if (!isCapture(m) && !isPromo(m)) continue;
                if (!pos.see(m, probBeta - eval)) continue;
                const int pc = pos.board[moveFrom(m)], to = moveTo(m);
                Undo u;
                pos.make(m, u);
                if (!pos.moverSafe()) { pos.unmake(m, u); continue; }
                nnPush(ply, pos, m, u);
                keys.push_back(pos.key);
                movedPiece[ply] = pc; movedTo[ply] = to; movedQuiet[ply] = false;
                int sc = -qsearch(pos, -probBeta, -probBeta + 1, ply + 1);
                if (sc >= probBeta && !stopped)
                    sc = -search(pos, depth - 4, -probBeta, -probBeta + 1, ply + 1, true, !cutNode);
                keys.pop_back();
                pos.unmake(m, u);
                if (stopped) return 0;
                if (sc >= probBeta) {
                    tt->store(e, pos.key, m, sc, rawEval, depth - 3, TT_LOWER, false, ply);
                    return sc;
                }
            }
        }
    }

    cutoffCnt[ply + 2] = 0;
#ifdef F_KFL
    const KingAim aimNode(pos);
#endif
    MovePicker mp(pos, *this, ttMove, ply);

    int best = -INF;
    Move bestMove = 0;
    const int origAlpha = alpha;
    Move quiets[64], caps[32];
    int nq = 0, nc = 0;
    int moveCount = 0;   // legal moves actually searched

    for (Move m; (m = mp.next()) != 0;) {
        if (m == excluded) continue;
        const bool quietMove = !isCapture(m) && !isPromo(m);

        const int mFrom = moveFrom(m), mTo = moveTo(m);
        const int mPiece = pos.board[mFrom];
        const int hist = quietMove ? quietScore(pos, m, ply) : 0;
        const int cHist = isCapture(m) && !isPromo(m)
            ? captHist[mPiece][mTo][moveFlag(m) == EP ? (int)PAWN : (int)pos.board[mTo]] : 0;

#ifdef F_SACP
        // Sacrifice-aware pruning: with a king attack in hand, a move that lands next to the enemy king is not pruned
        // by the late-move / futility / SEE rules below (a sacrifice there is an attack, not a blunder).
        bool sacMove = false;
        if (!pvNode && !inCheck && moveCount > 0 && best > -MATE_BOUND &&
            std::max(std::abs(mTo / 8 - pos.kingSq(pos.stm ^ 1) / 8), std::abs(mTo % 8 - pos.kingSq(pos.stm ^ 1) % 8)) <= 2) {
            if (atkNode == -1000000) atkNode = attackAdv(pos, pos.stm);
            sacMove = atkNode >= SAC_T;
        }
#else
        const bool sacMove = false;
#endif
#ifdef F_KFL
        const int kAim = quietMove && moveCount > 0 ? aimNode.kind(pos, m) : (int)KingAim::NONE;   // the first move is never pruned or reduced
#endif
        // Late move pruning
        if (!pvNode && !inCheck && quietMove && depth <= 4 && best > -MATE_BOUND && !sacMove &&
            moveCount >= (improving ? 4 + depth * depth : 3 + depth * depth / 2)
#ifdef F_KFL
            && kAim != KingAim::CHECK
#endif
            ) continue;

        // Futility / history / SEE pruning (never before the first legal move, so mate/stalemate stay exact)
        if (!pvNode && !inCheck && moveCount > 0 && best > -MATE_BOUND && !sacMove) {
            if (quietMove) {
                int lmrD = std::max(0, depth - lmr[std::min(depth, 63)][std::min(moveCount + 1, 63)]);
#ifdef F_KFL
                if (depth <= 5 && kAim != KingAim::CHECK && pruneEval + 100 + 90 * lmrD <= alpha) continue;
#else
                if (depth <= 5 && pruneEval + 100 + 90 * lmrD <= alpha) continue;
#endif
                if (depth <= 4 && hist < -4000 * depth) continue;
                if (depth <= 8 && !pos.see(m, -30 * lmrD * lmrD)) continue;
            }
            else if (isCapture(m) && !isPromo(m) && depth <= 6 && !pos.see(m, -90 * depth)) {
#ifdef F_KSAC
                const int ek = pos.kingSq(pos.stm ^ 1);
                if (ply > KSAC_PLY || std::max(std::abs(mTo / 8 - ek / 8), std::abs(mTo % 8 - ek % 8)) > 1) continue;
#else
                continue;
#endif
            }
        }

        // Singular extension: if the TT move is much better than every alternative, extend it;
        // if even the alternatives (excluding it) beat beta, cut (multi-cut); if the TT move fails high anyway, reduce it.
        int extension = 0;
        if (!rootNode && !excluded && ply < 2 * rootDepth && m == ttMove && depth >= 8 && ttHit && ttDepth >= depth - 3 &&
            ttFlag != TT_UPPER && std::abs(ttScore) < MATE_BOUND) {
            const int sBeta = ttScore - 2 * depth;
            const int savedEval = staticEval[ply];
            int sc = search(pos, (depth - 1) / 2, sBeta - 1, sBeta, ply, false, cutNode, m);
            staticEval[ply] = savedEval;
            pvLen[ply] = ply;
            if (stopped) return 0;
            if (sc < sBeta) extension = 1;
            else if (sBeta >= beta) return sBeta;
            else if (ttScore >= beta) extension = -1;
        }
#ifdef F_RECAP
        // The opponent just captured on mTo: recapturing it (a safe exchange) is the natural reply, follow it one ply further on the PV.
        if (!extension && pvNode && !rootNode && !excluded && ply < 2 * rootDepth && isCapture(m) && !isPromo(m) &&
            movedPiece[ply - 1] < 6 && !movedQuiet[ply - 1] && mTo == movedTo[ply - 1] && pos.see(m, 0)) extension = 1;
#endif
#ifdef F_PP7
        // A safe pawn push to the seventh rank is a threat to promote: look one ply further on the PV.
        if (!extension && pvNode && !rootNode && !excluded && ply < 2 * rootDepth && quietMove && mPiece == PAWN &&
            (pos.stm == WHITE ? mTo / 8 : 7 - mTo / 8) >= 6 && pos.see(m, 0)) extension = 1;
#endif

        Undo u;
        pos.make(m, u);
        if (!pos.moverSafe()) { pos.unmake(m, u); continue; }   // illegal
        moveCount++;
        nnPush(ply, pos, m, u);
        tt->prefetch(pos.key);
        keys.push_back(pos.key);
        movedPiece[ply] = mPiece; movedTo[ply] = mTo;
        movedFrom[ply] = mFrom; movedQuiet[ply] = quietMove;
        const U64 nodesBefore = nodes;
        const int newDepth = depth - 1 + extension;
        const bool givesCheck = pos.inCheck();
        int score;
        if (moveCount == 1) {
            score = -search(pos, newDepth, -beta, -alpha, ply + 1, true, pvNode ? false : !cutNode);
        } else {
            int r = 0;
            if (depth >= 3 && moveCount >= 4 && !inCheck) {
                const bool lmrCap = !quietMove && isCapture(m) && !isPromo(m);   // (losing captures arrive last, so this mostly hits those)
                if (quietMove || lmrCap) {
                    r = lmr[std::min(depth, 63)][std::min(moveCount, 63)];
                    if (pvNode) r--;
                    if (!improving) r++;
                    if (cutNode) r += 2;
                    if (quietMove && ttMove && isCapture(ttMove)) r++;       // TT move is a capture: quiets are less likely best
                    if (quietMove) r -= std::max(-2, std::min(2, hist / 5000));   // good history -> reduce less
                    if (givesCheck) r--;
#ifdef F_KFL
                    if (kAim != KingAim::NONE) r--;                          // building the king attack: look deeper
#endif
                    if (ttPv) r--;                                           // node was on a principal variation before
                    if (cutoffCnt[ply + 1] > 3) r++;                         // children keep failing high
                    if (lmrCap) r -= 1 + std::max(-1, std::min(1, cHist / 5000));
                    r = std::max(0, std::min(r, newDepth - 1));
                }
            }
            score = -search(pos, newDepth - r, -alpha - 1, -alpha, ply + 1, true, true);
            if (score > alpha && r > 0) {
                // The reduced search beat alpha by a wide margin: the reduction probably hid something, so
                // re-search a ply deeper than usual. (No "doShallower": it measured negative.)
                int nd = newDepth + (score > best + 60 + 2 * newDepth ? 1 : 0);
                score = -search(pos, nd, -alpha - 1, -alpha, ply + 1, true, !cutNode);
            }
            if (score > alpha && score < beta) score = -search(pos, newDepth, -beta, -alpha, ply + 1, true, false);
        }
        keys.pop_back();
        pos.unmake(m, u);
        if (stopped) return 0;
        if (rootNode) rootNodes[mFrom * 64 + mTo] += nodes - nodesBefore;

        if (score > best) {
            best = score;
            bestMove = m;
            if (score > alpha) {
                alpha = score;
                pv[ply][ply] = m;
                for (int k = ply + 1; k < pvLen[ply + 1]; k++) pv[ply][k] = pv[ply + 1][k];
                pvLen[ply] = std::max(ply + 1, pvLen[ply + 1]);
                if (alpha >= beta) {
                    cutoffCnt[ply]++;
                    const int bonus = std::min(150 * depth - 80, 1600);
                    if (quietMove) {
                        if (killers[ply][0] != m) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
                        updateQuiet(pos, ply, m, bonus);
                        for (int k = 0; k < nq; k++) updateQuiet(pos, ply, quiets[k], -bonus);
                    } else if (isCapture(m) && !isPromo(m)) {
                        updateCapt(pos, m, bonus);
                    }
                    for (int k = 0; k < nc; k++) updateCapt(pos, caps[k], -bonus);
                    break;
                }
            }
        }
        if (quietMove) { if (nq < 64) quiets[nq++] = m; }
        else if (isCapture(m) && !isPromo(m) && nc < 32) caps[nc++] = m;
    }
    if (moveCount == 0) return excluded ? alpha : (inCheck ? -MATE + ply : 0);
    // Soften fail-high scores from non-PV nodes: shallow fail-highs tend to overshoot.
    if (!pvNode && best >= beta && std::abs(best) < MATE_BOUND && std::abs(beta) < MATE_BOUND)
        best = (best * depth + beta) / (depth + 1);

    if (excluded) return best;   // verification search: never write to the TT
    // Nothing here raised alpha: the opponent's quiet move that led to this node was a good one.
    if (alpha == origAlpha && depth >= 3 && ply >= 1 && movedPiece[ply - 1] < 6 && movedQuiet[ply - 1])
        updatePrior(pos, ply, std::min(100 * depth - 80, 1200));
    int flag = best >= beta ? TT_LOWER : (alpha > origAlpha ? TT_EXACT : TT_UPPER);
    // A fail-low "best move" is just the least-bad guess: don't store it, so a missing TT move still means "unknown" (IIR).
    // Learn from this node: the search result is a better estimate of the true value than the static eval.
    if (!inCheck && std::abs(best) < MATE_BOUND && (!bestMove || (!isCapture(bestMove) && !isPromo(bestMove))) &&
        !(flag == TT_LOWER && best <= eval) && !(flag == TT_UPPER && best >= eval))
        updateCorrection(pos, depth, best - eval);
    tt->store(e, pos.key, flag == TT_UPPER ? 0 : bestMove, best, rawEval, depth, flag, ttPv, ply);
    return best;
}

// Tries the checkmate solver first. Returns true when a forced mate was found (best/ponderMove set).
bool Searcher::runCM(Position& pos, const Limits& lim, Move& best) {
    // Only reached through "go mate N": no time budget of its own, it stops on "stop" or the hard limit.
    const bool only = true;
    const U64 nodeLimit = (U64)-1 >> 1;
    const std::function<bool()> abort = [&] {
        return stopFlag.load() || (hardMs > 0 && elapsedMs() >= hardMs);
    };
    const CMResult r = cm.solve(pos, only ? lim.mate : 16, nodeLimit, keys, abort);
    nodes = only ? r.nodes : 0;
    if (!r.found) return false;
    best = r.pv[0];
    ponderMove = r.pv.size() > 1 ? r.pv[1] : 0;
    lastScore = MATE - r.plies;
    if (!quiet) {
        const long long ms = elapsedMs();
        std::cout << "info depth " << r.plies << " score mate " << r.movesToMate() << " nodes " << r.nodes
                  << " nps " << (ms > 0 ? r.nodes * 1000 / ms : r.nodes) << " time " << ms << " pv";
        for (Move m : r.pv) std::cout << " " << moveToStr(m);
        std::cout << std::endl;
    }
    return true;
}

// Proves a mate claim of the main search. Returns true and fills `out` (a legal line that ends in mate, plies = proven bound).
bool Searcher::verifyMate(Position& pos, int score, Move best, CMResult& out) {
    if (vValid && vScore == score && vBest == best) { out = vRes; return vOk; }
    const int claimed = (MATE - score + 1) / 2;
    // an unproven claim costs at most 1/8 of the move time (10 s when analysing); at most twice that per search
    const long long budget = softMs > 0 ? std::max<long long>(300, softMs / 8) : 10000;
    if (vSpent > 2 * budget) return false;                       // already spent enough time on proofs in this search
    const long long t1 = elapsedMs();
    const std::function<bool()> abort = [&] {
        return stopFlag.load() || (hardMs > 0 && elapsedMs() >= hardMs) || elapsedMs() - t1 >= budget;
    };
    const CMResult r = cm.solve(pos, std::min(32, claimed + 4), 8000000, keys, abort);
    vSpent += elapsedMs() - t1;
    vValid = true; vScore = score; vBest = best; vRes = r;
    vOk = r.found && !r.pv.empty();
    if (!vOk && !quiet)
        std::cout << "info string mate in " << claimed << " not proven (" << r.nodes << " nodes): reported as cp" << std::endl;
    out = r;
    return vOk;
}

Move Searcher::think(Position& pos, const Limits& lim, std::vector<U64> k) {
    keys = std::move(k);
    if (keys.empty()) keys.push_back(pos.key);
    stopped = false;
    nodes = 0;
    lastScore = 0;
    t0 = std::chrono::steady_clock::now();
    tt->generation = (tt->generation + 1) & 31;   // only the main thread ages the shared table
    ponderMove = 0;
    vValid = false; vSpent = 0;
    std::memset(killers, 0, sizeof(killers));
    for (auto& a : history) for (auto& b : a) for (int& c : b) c /= 2;

    // Time management
    softMs = hardMs = 0;
    maxNodes = lim.nodes;
    if (lim.movetime > 0) {
        hardMs = std::max(1LL, lim.movetime - moveOverhead);   // fixed movetime: use all of it (no early stop at 60%)
    } else if (!lim.infinite && (lim.wtime != 0 || lim.btime != 0)) {
        long long left = std::max(1LL, (pos.stm == WHITE ? lim.wtime : lim.btime) - moveOverhead);
        long long inc = pos.stm == WHITE ? lim.winc : lim.binc;
        int mtg = lim.movestogo > 0 ? std::min(lim.movestogo, 40) : 30;
        long long alloc = left / mtg + inc * 3 / 4;
        softMs = std::max(1LL, std::min(alloc, left * 4 / 10));
        hardMs = std::max(1LL, std::min(alloc * 4, left * 6 / 10));
    }

    MoveList root;
    pos.genLegal(root);
    if (root.n == 0) {
        lastScore = pos.inCheck() ? -MATE : 0;
        if (!quiet) std::cout << "info depth 0 score " << (pos.inCheck() ? "mate 0" : "cp 0") << std::endl;
        return 0;
    }
    Move best = root.m[0];
    if (root.n == 1 && lim.timed()) return best;

    if (lim.mate > 0) {                      // the solver runs only on an explicit "go mate N"; never during normal play
        Move m = 0;
        if (runCM(pos, lim, m)) return m;
        if (lim.mate > 0) {
            if (!quiet) std::cout << "info string no mate in " << lim.mate << " found" << std::endl;
            // fall through: still answer with a sensible move from a normal search
        }
    }

    int maxDepth = std::min(lim.depth, MAX_PLY - 2);
    if (lim.mate > 0) maxDepth = std::min(maxDepth, 8);

    // Lazy SMP: helpers search the same root with staggered depths; they share nothing but the TT.
    helpersStop = false;
    std::vector<std::thread> pool;
    for (size_t i = 0; i < helpers.size(); i++) {
        Searcher& h = *helpers[i];
        h.prepareHelper(keys, (int)i + 1, &helpersStop);
        h.focus = focus;
        pool.emplace_back([&h, p = pos, maxDepth]() mutable { h.iterate(p, maxDepth, false, false, 0); });
    }
    cmHit = false;
    cmStop = false;
    std::thread cmThread;
    if (cmBackground && (lim.timed() || lim.infinite) && maxNodes == 0 && lim.mate == 0) {
        cmThread = std::thread([this, p = pos, k = keys]() {
            const std::function<bool()> ab = [this] { return cmStop.load() || stopFlag.load(); };
            const CMResult r = bgCM.solve(p, 12, 4000000, k, ab);
            if (r.found && !cmStop.load()) { cmPv = r.pv; cmPlies = r.plies; cmHit = true; }
        });
    }
    best = iterate(pos, maxDepth, true, lim.timed(), best);
    cmStop = true;
    if (cmThread.joinable()) cmThread.join();
    helpersStop = true;
    for (auto& t : pool) t.join();
    if (cmHit.load() && !cmPv.empty()) {
        best = cmPv[0];
        ponderMove = cmPv.size() > 1 ? cmPv[1] : 0;
        lastScore = MATE - cmPlies;
        if (!quiet) {
            std::cout << "info depth " << cmPlies << " score mate " << (cmPlies + 1) / 2 << " nodes " << nodes << " time " << elapsedMs() << " pv";
            for (Move m : cmPv) std::cout << " " << moveToStr(m);
            std::cout << std::endl;
        }
    }
    return best;
}

void Searcher::prepareHelper(const std::vector<U64>& k, int id, const std::atomic<bool>* stop) {
    keys = k;
    helperId = id;
    extStop = stop;
    stopped = false;
    nodes = 0;
    nodesPub.store(0, std::memory_order_relaxed);
    softMs = hardMs = maxNodes = 0;       // helpers never watch the clock: the main thread stops them
    pondering = false;
    quiet = true;
    std::memset(killers, 0, sizeof(killers));
    for (auto& a : history) for (auto& b : a) for (int& c : b) c /= 2;
}

// Iterative deepening with aspiration windows. The main thread also prints info and manages time;
// helpers (isMain == false) skip some depths so that the threads spread over different depths.
Move Searcher::iterate(Position& pos, int maxDepth, bool isMain, bool timed, Move best) {
    static const int skipSize[20] = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
    static const int skipPhase[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};
    int score = 0;
    Move prevBest = 0;
    int stableIters = 0;
    nnRoot(pos);
    for (int d = 1; d <= maxDepth; d++) {
        if (!isMain) {
            const int i = (helperId - 1) % 20;
            if (((d + skipPhase[i]) / skipSize[i]) % 2) continue;
        }
        int alpha = -INF, beta = INF, delta = 14, failHigh = 0;
        if (d >= 5) { alpha = std::max(score - delta, -INF); beta = std::min(score + delta, INF); }
        int s2;
        seldepth = 0;
        rootDepth = d;
        nmpMinPly = 0;
        std::memset(rootNodes, 0, sizeof(rootNodes));
        for (;;) {
            s2 = search(pos, std::max(1, d - failHigh), alpha, beta, 0, true, false);
            if (stopped) break;
            if (s2 <= alpha) failHigh = 0;
            else if (s2 >= beta && std::abs(s2) < MATE_BOUND) failHigh = std::min(failHigh + 1, 3);
            if (s2 >= beta && pvLen[0] > 0) { best = pv[0][0]; ponderMove = pvLen[0] > 1 ? pv[0][1] : 0; }
            if (s2 <= alpha) { beta = (alpha + beta) / 2; alpha = std::max(s2 - delta, -INF); }
            else if (s2 >= beta) beta = std::min(s2 + delta, INF);
            else break;
            delta += delta / 2;
            if (delta > 800) { alpha = -INF; beta = INF; }
        }
        if (stopped) {
            // Interrupted iteration: a root move that already beat alpha was searched completely, so keep it.
            if (pvLen[0] > 0) { best = pv[0][0]; ponderMove = pvLen[0] > 1 ? pv[0][1] : 0; }
            break;
        }
        const int prevScore = score;
        score = s2;
        lastScore = score;
        if (pvLen[0] > 0) { best = pv[0][0]; ponderMove = pvLen[0] > 1 ? pv[0][1] : 0; }
        if (!isMain) continue;

        CMResult vr;
        bool mateProven = false;
#ifdef F_MATEVERIFY
        if (score >= MATE_BOUND && verifyMate(pos, score, best, vr)) {
            mateProven = true;
            best = vr.pv[0];
            ponderMove = vr.pv.size() > 1 ? vr.pv[1] : 0;
            score = MATE - vr.plies;
            lastScore = score;
        }
        const bool unproven = score >= MATE_BOUND && !mateProven;
#else
        const bool unproven = false;
#endif
        if (!quiet) {
            long long ms = elapsedMs();
            U64 total = totalNodes();
            std::cout << "info depth " << d << " seldepth " << seldepth << " multipv 1 score ";
            if (unproven) std::cout << "cp 3000";
            else if (std::abs(score) >= MATE_BOUND) {
                int plies = MATE - std::abs(score);
                int mv = (plies + 1) / 2;
                std::cout << "mate " << (score > 0 ? mv : -mv);
            } else std::cout << "cp " << score;
            std::cout << " nodes " << total << " nps " << (ms > 0 ? total * 1000 / ms : total)
                      << " hashfull " << hashfull() << " time " << ms << " pv";
            if (mateProven) for (Move m : vr.pv) std::cout << " " << moveToStr(m);
            else for (int i = 0; i < pvLen[0]; i++) std::cout << " " << moveToStr(pv[0][i]);
            std::cout << std::endl;
        }
        // Time management: normally stop at ~60% of the soft budget; think longer (never shorter) when the
        // search looks unsettled: a new best move, or a score that fell compared with the previous iteration.
        if (pvLen[0] > 0) {
            if (best == prevBest) stableIters++; else stableIters = 0;
            prevBest = best;
        }
        if (!pondering.load() && softMs > 0) {
            int scale = 100;
            if (d >= 8) {
                U64 tot = 0;
                for (int i = 0; i < 4096; i++) tot += rootNodes[i];
                if (tot > 0 && best) {
                    int frac = (int)(rootNodes[moveFrom(best) * 64 + moveTo(best)] * 100 / tot);
                    scale = scale * (160 - frac) / 100;   // best move dominates the tree -> stop sooner; otherwise think longer
                    scale = std::max(60, std::min(scale, 140));
                }
            }
            if (d >= 6) {
                if (stableIters == 0) scale += 30;
                if (prevScore - score >= 25) scale += 25;
                if (prevScore - score >= 60) scale += 25;
            }
            if (elapsedMs() * 100 > softMs * 60 * scale / 100) break;
        }
#ifdef F_MATEVERIFY
        // Stop early only for a proven mate, or when we are mated in at most 3 moves; an unproven claim keeps the search going.
        if (d >= 4 && timed && ((score >= MATE_BOUND && mateProven) || (score <= -MATE_BOUND && MATE + score <= 6))) break;
#else
        if (std::abs(score) >= MATE_BOUND && d >= 4 && timed) break;
#endif
    }
    return best;
}

}  // namespace joro


// ============================== UCI main ============================
// JORO - main.cpp : UCI loop (+ perft, bench). Search runs in its own thread so "stop" works.

using namespace joro;

static void divide(Position& p, int depth) {
    MoveList ml;
    p.genLegal(ml);
    U64 total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ml.n; i++) {
        Undo u;
        p.make(ml.m[i], u);
        U64 n = depth > 1 ? perft(p, depth - 1) : 1;
        p.unmake(ml.m[i], u);
        total += n;
        std::cout << moveToStr(ml.m[i]) << ": " << n << "\n";
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "\nNodes: " << total << "  time: " << (long long)ms << " ms  nps: "
              << (ms > 0 ? (long long)(total / ms * 1000) : 0) << std::endl;
}

// 'qh [N]': queen hunt report. The king comes first: a forced mate is looked for before the queen.
static void cmdQueenHunt(const Position& pos, const std::vector<U64>& keys, int moves) {
    auto list = [](U64 b) {
        std::string out;
        while (b) { int q = __builtin_ctzll(b); b &= b - 1; out += ' '; out += char('a' + q % 8); out += char('1' + q / 8); }
        return out.empty() ? std::string(" -") : out;
    };
    const QHInfo q = analyzeQH(pos);
    if (q.queen < 0) std::cout << "side to move has no queen\n";
    else std::cout << "queen of the side to move:" << list(1ULL << q.queen)
                   << "\nA (no safe square): " << (q.A() ? "yes" : "no") << "\n  safe squares:" << list(q.escapes)
                   << "\n  of which leave her king:" << list(q.leavesKing) << "\n  blocked by own pieces:" << list(q.ownBlocked)
                   << "\n  covered:" << list(q.covered)
                   << "\nB (threatened): " << (q.B() ? "yes" : "no") << "\n  attackers:" << list(q.attackers)
                   << "\nC (nothing saves her): " << (q.B() ? (q.C() ? "yes" : "no") : "-")
                   << "\n  captures: " << q.captures << "  other defences: " << q.blocks
                   << "\nQUEEN TRAPPED: " << (q.trapped() ? "yes" : "no") << std::endl;

    const std::function<bool()> never = [] { return false; };
    const int us = pos.stm;
    auto line = [&](const std::vector<Move>& pv) { for (Move m : pv) std::cout << ' ' << moveToStr(m); };
    CMSolver king;
    const CMResult k = king.solve(pos, moves, 300000, keys, never);
    if (k.found) { std::cout << "KING FIRST: mate in " << k.movesToMate() << ":"; line(k.pv); std::cout << std::endl; return; }
    if (!pos.pieces[us ^ 1][QUEEN]) { std::cout << "no enemy queen to hunt" << std::endl; return; }
    CMSolver hunt;
    hunt.goal = CMSolver::QUEEN_HUNT;
    const CMResult r = hunt.solve(pos, moves, 2000000, keys, never);
    if (!r.found) { std::cout << "no forced queen win in " << moves << " moves (" << r.nodes << " nodes)" << std::endl; return; }
    std::cout << "QUEEN HUNT: won in " << r.movesToMate() << ":"; line(r.pv);
    std::cout << "  (" << r.nodes << " nodes)\nking attack along the line: " << attackAdv(pos, us);
    Position p = pos;
    for (Move m : r.pv) { p.make(m); std::cout << " -> " << attackAdv(p, us); }
    std::cout << std::endl;
}

static void cmdPosition(Position& p, std::vector<U64>& keys, std::istringstream& is) {
    std::string tok, fen;
    is >> tok;
    if (tok == "startpos") {
        p.setStart();
        is >> tok;
    } else if (tok == "fen") {
        while (is >> tok && tok != "moves") fen += tok + " ";
        if (!p.setFen(fen)) p.setStart();
    }
    keys.clear();
    keys.push_back(p.key);
    if (tok == "moves") {
        while (is >> tok) {
            Move m = p.parseMove(tok);
            if (!m) break;
            p.make(m);
            keys.push_back(p.key);
        }
    }
}

static void bench(Searcher& s, int depth) {
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "2rq1rk1/pp1bppbp/3p1np1/8/2PNP3/2N1BP2/PP1Q2PP/2KR1B1R w - - 0 12"};
    s.quiet = true;
    U64 total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const char* f : fens) {
        Position p;
        p.setFen(f);
        s.newGame();
        Limits lim; lim.depth = depth;
        s.think(p, lim, {p.key});
        total += s.nodes;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    s.quiet = false;
    std::cout << "Nodes: " << total << "  time: " << (long long)ms << " ms  nps: "
              << (ms > 0 ? (long long)(total / ms * 1000) : 0) << std::endl;
}

// ============================== data generation / NNUE tools ========
// datagen games N nodes N threads N seed N out PREFIX randply N hash MB evalfile FILE openmax CP
//   Self-play with a fixed node budget per move (exact: the node limit is checked on every node).
//   Each game starts with `randply` random plies; the game is dropped when the first search says the opening is unbalanced.
//   Written to PREFIX.<seed>.<thread>.txt, one position per line:  FEN | score | result
//   score = centipawns and result = 1.0 / 0.5 / 0.0 (White wins / draw / Black wins), both from White's point of view.
//   Quiet positions only: side to move not in check, best move is not a capture or promotion, no mate score.
//   With "evalfile" the labels come from that network instead of the hand-crafted evaluation (iterative training).
// Command line:  ./joro datagen games 10000 nodes 5000 threads 4 seed 1 out data
namespace {

struct DGRng {
    U64 s;
    U64 next() {
        U64 z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    int below(int n) { return (int)(next() % (U64)n); }
};

struct DGOpts {
    long long games = 1000, nodes = 5000;
    int threads = 1, randply = 8, hash = 16, openMax = 500;
    int focus = 0, base = 0;          // King Focus strength (datagen: labels; match: A = focus, B = base)
    long long movetime = 0;           // match only: > 0 replaces the node budget
    int hce = 0;                      // HCE Weight (datagen: labels; match: engine A)
    long long anodes = 0;             // match only: node budget of A (to charge its speed cost); 0 = nodes
    U64 seed = 1;
    std::string out = "data";
    int winAdj = 2000, winAdjPlies = 5;        // |score| >= 2000 cp for 5 plies in a row ends the game
    int drawAdj = 8, drawAdjPlies = 10, drawAdjMinPly = 80;   // |score| <= 8 cp for 10 plies after ply 80 is a draw
};

bool dgInsufficient(const Position& p) {
    U64 heavy = 0, minors = 0;
    for (int c = 0; c < 2; c++) {
        heavy |= p.pieces[c][PAWN] | p.pieces[c][ROOK] | p.pieces[c][QUEEN];
        minors |= p.pieces[c][KNIGHT] | p.pieces[c][BISHOP];
    }
    return !heavy && !(minors & (minors - 1));
}

bool dgThreefold(const std::vector<U64>& keys, const Position& p) {
    const int n = (int)keys.size();
    const int lim = std::max(0, n - 1 - p.halfmove);
    int cnt = 0;
    for (int i = n - 3; i >= lim; i -= 2) if (keys[i] == p.key) cnt++;
    return cnt >= 2;
}

// Plays one game. Returns the number of positions recorded, or -1 when the game is dropped.
int dgPlayGame(Searcher& s, DGRng& rng, const DGOpts& o, std::vector<std::pair<std::string, int>>& rec, double& result) {
    Position pos;
    pos.setStart();
    std::vector<U64> keys{pos.key};
    s.newGame();
    for (int i = 0; i < o.randply; i++) {
        MoveList ml;
        pos.genLegal(ml);
        if (ml.n == 0) return -1;
        pos.make(ml.m[rng.below(ml.n)]);
        keys.push_back(pos.key);
    }
    {
        MoveList ml;
        pos.genLegal(ml);
        if (ml.n == 0) return -1;
        Limits lim; lim.nodes = o.nodes; lim.depth = 64;
        s.think(pos, lim, keys);
        if (std::abs(s.lastScore) > o.openMax) return -1;
    }
    int winW = 0, winB = 0, drawCnt = 0;
    for (int ply = o.randply;; ply++) {
        MoveList ml;
        pos.genLegal(ml);
        if (ml.n == 0) { result = pos.inCheck() ? (pos.stm == WHITE ? 0.0 : 1.0) : 0.5; break; }
        if (pos.halfmove >= 100 || dgInsufficient(pos) || dgThreefold(keys, pos) || ply >= 500) { result = 0.5; break; }
        Limits lim; lim.nodes = o.nodes; lim.depth = 64;
        const bool check = pos.inCheck();
        const Move best = s.think(pos, lim, keys);
        const int sc = s.lastScore;                        // side to move's point of view
        if (!best) { result = 0.5; break; }
        if (sc >= MATE_BOUND)  { result = pos.stm == WHITE ? 1.0 : 0.0; break; }
        if (sc <= -MATE_BOUND) { result = pos.stm == WHITE ? 0.0 : 1.0; break; }
        const int white = pos.stm == WHITE ? sc : -sc;
        if (!check && !isCapture(best) && !isPromo(best)) rec.emplace_back(pos.fen(), white);
        if (white >= o.winAdj) { winW++; winB = 0; } else if (white <= -o.winAdj) { winB++; winW = 0; } else winW = winB = 0;
        if (winW >= o.winAdjPlies) { result = 1.0; break; }
        if (winB >= o.winAdjPlies) { result = 0.0; break; }
        if (ply >= o.drawAdjMinPly && std::abs(white) <= o.drawAdj) drawCnt++; else drawCnt = 0;
        if (drawCnt >= o.drawAdjPlies) { result = 0.5; break; }
        pos.make(best);
        keys.push_back(pos.key);
    }
    return (int)rec.size();
}

}  // namespace

static int runDatagen(std::istringstream& is) {
    DGOpts o;
    std::string key, evalFile;
    while (is >> key) {
        if (key == "games") is >> o.games;
        else if (key == "nodes") is >> o.nodes;
        else if (key == "threads") is >> o.threads;
        else if (key == "seed") is >> o.seed;
        else if (key == "out") is >> o.out;
        else if (key == "randply") is >> o.randply;
        else if (key == "hash") is >> o.hash;
        else if (key == "openmax") is >> o.openMax;
        else if (key == "hce") is >> o.hce;
        else if (key == "focus") is >> o.focus;
        else if (key == "evalfile") is >> evalFile;
        else { std::cerr << "datagen: unknown option '" << key << "'" << std::endl; return 1; }
    }
    o.threads = std::max(1, std::min(o.threads, 256));
    o.nodes = std::max(100LL, o.nodes);
    if (!evalFile.empty()) {
        std::string msg;
        if (!nn::load(evalFile, msg)) { std::cerr << "datagen: NNUE load failed: " << msg << std::endl; return 1; }
        std::cout << "labels from NNUE: " << msg << std::endl;
    } else if (nn::active()) {
        std::cout << "labels from the embedded NNUE: " << nn::netInfo << std::endl;
    } else {
        std::cout << "labels from the hand-crafted evaluation" << std::endl;
    }
    std::cout << "datagen: " << o.games << " games, " << o.nodes << " nodes/move, " << o.threads << " thread(s), seed " << o.seed
              << ", output " << o.out << ".<seed>.<thread>.txt" << std::endl;
    std::atomic<long long> claimed{0}, done{0}, dropped{0}, positions{0};
    std::mutex coutMutex;
    auto t0 = std::chrono::steady_clock::now();
    auto worker = [&](int tid) {
        auto s = std::make_unique<Searcher>(false);
        s->setHashMB((size_t)o.hash);
        s->quiet = true;
        s->cmBackground = false;
        s->focus.weight = o.focus;            // default 0: clean labels
        s->focus.hce = o.hce;                 // hybrid labels: the net learns the mix and pays no speed cost later
        std::ofstream f(o.out + "." + std::to_string(o.seed) + "." + std::to_string(tid) + ".txt", std::ios::app);
        std::vector<std::pair<std::string, int>> rec;
        for (;;) {
            const long long g = claimed.fetch_add(1);
            if (g >= o.games) break;
            DGRng rng{o.seed * 0x9E3779B97F4A7C15ULL ^ (U64)(g + 1) * 0xD1B54A32D192ED03ULL};
            rec.clear();
            double result = 0.5;
            const int n = dgPlayGame(*s, rng, o, rec, result);
            if (n < 0) { dropped++; }
            else {
                const char* r = result > 0.75 ? "1.0" : (result < 0.25 ? "0.0" : "0.5");
                for (const auto& e : rec) f << e.first << " | " << e.second << " | " << r << "\n";
                f.flush();
                positions += n;
            }
            const long long d = ++done;
            if (d % 50 == 0 || d == o.games) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::lock_guard<std::mutex> lk(coutMutex);
                std::cout << "games " << d << "/" << o.games << "  dropped " << dropped.load() << "  positions " << positions.load()
                          << "  " << (long long)(positions.load() / std::max(sec, 1e-3)) << " pos/s" << std::endl;
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < o.threads; t++) pool.emplace_back(worker, t);
    for (auto& t : pool) t.join();
    std::cout << "datagen done: " << positions.load() << " positions from " << (o.games - dropped.load()) << " games ("
              << dropped.load() << " dropped)" << std::endl;
    return 0;
}

// match games N nodes N [movetime MS] threads N focus A base B evalfile FILE seed N
//   Engine A (King Focus = A) against engine B (King Focus = B), same binary and network. Every random opening is played
//   twice with colours swapped. Also counts the games in which a side stayed two pawns or more down for 8+ plies.
static int runMatch(std::istringstream& is) {
    DGOpts o;
    o.games = 400; o.nodes = 10000; o.focus = 0;
    std::string key, evalFile;
    while (is >> key) {
        if (key == "games") is >> o.games;
        else if (key == "nodes") is >> o.nodes;
        else if (key == "movetime") is >> o.movetime;
        else if (key == "anodes") is >> o.anodes;
        else if (key == "hce") is >> o.hce;
        else if (key == "threads") is >> o.threads;
        else if (key == "focus") is >> o.focus;
        else if (key == "base") is >> o.base;
        else if (key == "seed") is >> o.seed;
        else if (key == "hash") is >> o.hash;
        else if (key == "evalfile") is >> evalFile;
        else { std::cerr << "match: unknown option '" << key << "'" << std::endl; return 1; }
    }
    if (!evalFile.empty()) {
        std::string msg;
        if (!nn::load(evalFile, msg)) { std::cerr << "match: NNUE load failed: " << msg << std::endl; return 1; }
    }
    const long long pairs = std::max(1LL, o.games / 2);
    std::atomic<long long> claimed{0};
    std::mutex m;
    long long W = 0, D = 0, L = 0, down[2][3] = {{0, 0, 0}, {0, 0, 0}};   // [engine][lost, drew, won]
    double sum = 0, sum2 = 0; long long np = 0;
    auto worker = [&]() {
        std::unique_ptr<Searcher> eng[2];
        for (int i = 0; i < 2; i++) {
            eng[i] = std::make_unique<Searcher>(false);
            eng[i]->setHashMB((size_t)o.hash);
            eng[i]->quiet = true; eng[i]->cmBackground = false;
            eng[i]->focus.weight = i == 0 ? o.focus : o.base;
            eng[i]->focus.hce = i == 0 ? o.hce : 0;
        }
        for (;;) {
            const long long g = claimed.fetch_add(1);
            if (g >= pairs) break;
            DGRng rng{o.seed * 0x9E3779B97F4A7C15ULL ^ (U64)(g + 1) * 0xD1B54A32D192ED03ULL};
            Position start; std::vector<U64> startKeys;
            for (int tries = 0; tries < 100; tries++) {     // balanced random opening, judged without the focus term
                start.setStart(); startKeys.assign(1, start.key);
                bool ok = true;
                for (int i = 0; i < o.randply && ok; i++) {
                    MoveList ml; start.genLegal(ml);
                    if (ml.n == 0) { ok = false; break; }
                    start.make(ml.m[rng.below(ml.n)]); startKeys.push_back(start.key);
                }
                if (!ok) continue;
                Limits lim; lim.nodes = 20000; lim.depth = 64;
                eng[1]->newGame(); const int w = eng[1]->focus.weight; eng[1]->focus.weight = 0;
                eng[1]->think(start, lim, startKeys); eng[1]->focus.weight = w;
                if (std::abs(eng[1]->lastScore) <= 150) break;
            }
            double pairScore = 0;
            for (int aColor = 0; aColor < 2; aColor++) {
                Position pos = start; std::vector<U64> keys = startKeys;
                eng[0]->newGame(); eng[1]->newGame();
                int winW = 0, winB = 0, drawCnt = 0, run[2] = {0, 0}; bool was[2] = {false, false};
                double result = 0.5;                        // White's view
                for (int ply = o.randply;; ply++) {
                    MoveList ml; pos.genLegal(ml);
                    if (ml.n == 0) { result = pos.inCheck() ? (pos.stm == WHITE ? 0.0 : 1.0) : 0.5; break; }
                    if (pos.halfmove >= 100 || dgInsufficient(pos) || dgThreefold(keys, pos) || ply >= 400) break;
                    int mat = 0;
                    for (int pt = 0; pt < 5; pt++) mat += PIECE_VALUE[pt] * (__builtin_popcountll(pos.pieces[WHITE][pt]) - __builtin_popcountll(pos.pieces[BLACK][pt]));
                    for (int c = 0; c < 2; c++) {
                        run[c] = (c == WHITE ? -mat : mat) >= 180 ? run[c] + 1 : 0;
                        if (run[c] >= 8) was[c] = true;
                    }
                    Searcher& s = *eng[pos.stm == aColor ? 0 : 1];
                    Limits lim; lim.depth = 64;
                    if (o.movetime > 0) lim.movetime = o.movetime; else lim.nodes = (pos.stm == aColor && o.anodes > 0) ? o.anodes : o.nodes;
                    const Move best = s.think(pos, lim, keys);
                    if (!best) break;
                    const int sc = s.lastScore, white = pos.stm == WHITE ? sc : -sc;
                    if (std::abs(sc) >= MATE_BOUND) { result = white > 0 ? 1.0 : 0.0; break; }
                    if (white >= 2000) { winW++; winB = 0; } else if (white <= -2000) { winB++; winW = 0; } else winW = winB = 0;
                    if (winW >= 6) { result = 1.0; break; }
                    if (winB >= 6) { result = 0.0; break; }
                    if (ply >= 80 && std::abs(white) <= 8) drawCnt++; else drawCnt = 0;
                    if (drawCnt >= 12) break;
                    pos.make(best); keys.push_back(pos.key);
                }
                const double a = aColor == WHITE ? result : 1.0 - result;
                pairScore += a;
                std::lock_guard<std::mutex> lk(m);
                if (a > 0.75) W++; else if (a < 0.25) L++; else D++;
                for (int e = 0; e < 2; e++) {
                    const int c = e == 0 ? aColor : aColor ^ 1;
                    const double r = e == 0 ? a : 1.0 - a;
                    if (was[c]) down[e][r > 0.75 ? 2 : (r < 0.25 ? 0 : 1)]++;
                }
            }
            std::lock_guard<std::mutex> lk(m);
            const double x = pairScore / 2; sum += x; sum2 += x * x; np++;
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < std::max(1, o.threads); t++) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    std::cout << "A(hce " << o.hce << ", focus " << o.focus << ") vs B(focus " << o.base << "): +" << W << " =" << D << " -" << L
              << "  pairs " << np << " sum " << sum << " sum2 " << sum2
              << "\ndown>=2 pawns (lost/drew/won)  A: " << down[0][0] << "/" << down[0][1] << "/" << down[0][2]
              << "  B: " << down[1][0] << "/" << down[1][1] << "/" << down[1][2] << std::endl;
    const double mean = sum / np, se = std::sqrt(std::max(0.0, sum2 / np - mean * mean) / np);
    auto elo = [](double p) { p = std::min(0.999, std::max(0.001, p)); return -400.0 * std::log10(1.0 / p - 1.0); };
    std::cout << "Elo A-B " << elo(mean) << "  (95% " << elo(mean - 1.96 * se) << " .. " << elo(mean + 1.96 * se) << ")" << std::endl;
    return 0;
}

// nnue randnet FILE [SEED] [ACT] [SCHEME] | nnue load FILE | nnue unload | nnue info | nnue eval
static void nnueCmd(std::istringstream& is) {
    std::string sub;
    is >> sub;
    if (sub == "randnet") {
        std::string file; unsigned long long seed = 1; int act = 0, scheme = 0;
        is >> file >> seed >> act >> scheme;
        std::cout << (nn::writeRandom(file, seed, act ? 1 : 0, scheme ? 1 : 0) ? "wrote random test network " + file : std::string("cannot write ") + file) << std::endl;
    } else if (sub == "load") {
        std::string file, msg;
        is >> file;
        std::cout << (nn::load(file, msg) ? "NNUE loaded: " : "NNUE load failed: ") << msg << std::endl;
    } else if (sub == "unload") {
        nn::unload();
        std::cout << "NNUE unloaded (hand-crafted evaluation)" << std::endl;
    } else {
        std::cout << "NNUE hidden size " << nn::HID << " (compile-time), network: "
                  << (nn::netp ? nn::netInfo : std::string("none")) << ", UseNNUE " << (nn::enabled ? "true" : "false") << std::endl;
    }
}

// The default network: the embedded one when this binary has it, none (hand-crafted evaluation) otherwise.
static void nnLoadDefault(bool announce) {
    std::string msg;
    if (nn::HAS_EMBEDDED) {
        if (nn::loadEmbedded(msg)) { if (announce) std::cout << "info string NNUE loaded: " << msg << std::endl; }
        else std::cout << "info string embedded NNUE failed: " << msg << " (hand-crafted evaluation is used)" << std::endl;
    } else {
        nn::unload();
        if (announce) std::cout << "info string NNUE unloaded, hand-crafted evaluation" << std::endl;
    }
}

int main(int argc, char** argv) {
    initTables();
    nnLoadDefault(false);
    if (argc > 1) {   // command line mode: ./joro datagen ... | ./joro nnue ...
        std::string cl;
        for (int i = 1; i < argc; i++) cl += std::string(argv[i]) + " ";
        std::istringstream cis(cl);
        std::string c;
        cis >> c;
        if (c == "datagen") return runDatagen(cis);
        if (c == "match") return runMatch(cis);
        if (c == "nnue") { nnueCmd(cis); return 0; }
        std::cerr << "usage: joro [datagen ... | nnue ...]   (no arguments: UCI)" << std::endl;
        return 1;
    }
    Position pos;
    pos.setStart();
    std::vector<U64> keys{pos.key};
    Searcher searcher;
    std::thread worker;
    auto stopSearch = [&] {
        searcher.stopFlag = true;
        if (worker.joinable()) worker.join();
        searcher.pondering = false;
    };
    auto lower = [](std::string x) { for (char& c : x) c = (char)std::tolower((unsigned char)c); return x; };
    bool goInfinite = false;

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        std::string cmd;
        is >> cmd;
        if (cmd == "uci") {
            std::cout << "id name JORO 3.4-nnue\nid author JORO team\n"
                      << "option name Hash type spin default 64 min 1 max 4096\n"
                      << "option name Clear Hash type button\n"
                      << "option name Move Overhead type spin default 10 min 0 max 5000\n"
                      << "option name Threads type spin default 1 min 1 max 64\n"
                      << "option name Ponder type check default false\n"
                      << "option name MateThread type check default true\n"
                      << "option name EvalFile type string default " << (nn::HAS_EMBEDDED ? "<internal>" : "<empty>") << "\n"
                      << "option name UseNNUE type check default true\n"
                      << "option name King Focus type spin default 0 min 0 max 200\n"
                      << "option name Focus Opposite type spin default 150 min 0 max 300\n"
                      << "option name Focus Centre type spin default 135 min 0 max 300\n"
                      << "option name Focus Same type spin default 100 min 0 max 300\n"
                      << "option name Focus Storm type spin default 0 min 0 max 50\n"
                      << "option name HCE Weight type spin default 0 min 0 max 100\n"
                      << (nn::netp ? "info string NNUE: " + nn::netInfo + "\n" : std::string())
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            // "setoption name <words...> [value <words...>]" -- option names may contain spaces, match case-insensitively
            std::string t, name, val;
            is >> t;
            while (is >> t && t != "value") name += (name.empty() ? "" : " ") + t;
            std::getline(is >> std::ws, val);
            name = lower(name);
            long long n = 0;
            try { n = std::stoll(val); } catch (...) {}
            if (name == "matethread") { stopSearch(); searcher.cmBackground = lower(val) == "true"; }
            else if (name == "evalfile") {
                stopSearch();
                while (!val.empty() && std::isspace((unsigned char)val.back())) val.pop_back();
                std::string msg;
                if (val.empty() || val == "<empty>" || val == "<internal>") nnLoadDefault(true);
                else if (nn::load(val, msg)) std::cout << "info string NNUE loaded: " << msg << std::endl;
                else std::cout << "info string NNUE load failed: " << msg << std::endl;
                searcher.newGame();
            }
            else if (name == "hce weight") { stopSearch(); searcher.focus.hce = (int)std::max(0LL, std::min(n, 100LL)); searcher.newGame(); }
            else if (name == "king focus" || name == "focus opposite" || name == "focus centre" || name == "focus same" || name == "focus storm") {
                stopSearch();
                int& t = name == "king focus" ? searcher.focus.weight : name == "focus opposite" ? searcher.focus.opposite
                       : name == "focus centre" ? searcher.focus.centre : name == "focus storm" ? searcher.focus.storm : searcher.focus.same;
                t = (int)std::max(0LL, std::min(n, 300LL));
                searcher.newGame();
            }
            else if (name == "usennue") { stopSearch(); nn::enabled = lower(val) == "true"; searcher.newGame(); }
            else if (name == "hash") { stopSearch(); searcher.setHashMB((size_t)std::max(1LL, std::min(n, 4096LL))); }
            else if (name == "clear hash") { stopSearch(); searcher.newGame(); }
            else if (name == "threads") { stopSearch(); searcher.setThreads((int)std::max(1LL, std::min(n, 64LL))); }
            else if (name == "move overhead") { searcher.moveOverhead = (int)std::max(0LL, std::min(n, 5000LL)); }
            // "Ponder" (check) needs no action: pondering is driven by "go ponder" / "ponderhit".
        } else if (cmd == "ucinewgame") {
            stopSearch();
            pos.setStart();
            keys.assign(1, pos.key);
            searcher.newGame();
        } else if (cmd == "position") {
            stopSearch();
            cmdPosition(pos, keys, is);
        } else if (cmd == "go") {
            stopSearch();
            Limits lim;
            lim.depth = 64;
            bool isPerft = false; int pd = 0;
            std::string t;
            while (is >> t) {
                if (t == "perft") { isPerft = true; is >> pd; }
                else if (t == "depth") is >> lim.depth;
                else if (t == "mate") is >> lim.mate;
                else if (t == "movetime") is >> lim.movetime;
                else if (t == "wtime") is >> lim.wtime;
                else if (t == "btime") is >> lim.btime;
                else if (t == "winc") is >> lim.winc;
                else if (t == "binc") is >> lim.binc;
                else if (t == "movestogo") is >> lim.movestogo;
                else if (t == "nodes") is >> lim.nodes;
                else if (t == "infinite") lim.infinite = true;
                else if (t == "ponder") lim.ponder = true;
            }
            if (isPerft) { divide(pos, pd); continue; }
            searcher.stopFlag = false;
            searcher.pondering = lim.ponder;
            goInfinite = lim.infinite;
            worker = std::thread([&searcher, p = pos, k = keys, lim]() mutable {
                Move m = searcher.think(p, lim, k);
                // UCI: after "go infinite" / "go ponder" the bestmove must wait for "stop" / "ponderhit".
                while (!searcher.stopFlag.load() && (lim.infinite || searcher.pondering.load()))
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                std::string out = "bestmove " + (m ? moveToStr(m) : std::string("0000"));
                if (m && searcher.ponderMove) out += " ponder " + moveToStr(searcher.ponderMove);
                std::cout << out << std::endl;
            });
        } else if (cmd == "ponderhit") {
            searcher.pondering = false;   // the opponent played the expected move: switch to a normal timed search
        } else if (cmd == "stop") {
            stopSearch();
        } else if (cmd == "bench") {
            int d = 9; is >> d;
            stopSearch();
            searcher.stopFlag = false;
            bench(searcher, d);
        } else if (cmd == "datagen") {
            stopSearch();
            runDatagen(is);
        } else if (cmd == "nnue") {
            stopSearch();
            nnueCmd(is);
        } else if (cmd == "cm") {
            // A/B/C report for the side to move.
            const CMInfo c = analyzeCM(pos);
            auto list = [](U64 b) {
                std::string out;
                while (b) { int q = __builtin_ctzll(b); b &= b - 1; out += ' '; out += char('a' + q % 8); out += char('1' + q / 8); }
                return out.empty() ? std::string(" -") : out;
            };
            std::cout << "A (no escape square): " << (c.A() ? "yes" : "no")
                      << "\n  escapes:" << list(c.escapes) << "\n  blocked by own pieces:" << list(c.ownBlocked)
                      << "\n  covered or unavailable:" << list(c.covered)
                      << "\nB (check): " << (c.B() ? "yes" : "no") << "\n  checkers:" << list(c.checkers)
                      << "\nC (no capture, no block): " << (c.C() ? "yes" : "no")
                      << "\n  captures: " << c.captures << "  blocks: " << c.blocks
                      << "\nCHECKMATE: " << (c.mate() ? "yes" : "no") << std::endl;
        } else if (cmd == "qh") {
            int n = 4; is >> n;
            stopSearch();
            cmdQueenHunt(pos, keys, std::max(1, std::min(n, 8)));
        } else if (cmd == "adv" || cmd == "eval") {
            evalReport(pos);
            {
                FocusSide fs[2]; FocusCfg c = searcher.focus; if (c.weight <= 0) c.weight = 100;
                const int b = kingFocus(pos, c, fs);
                std::cout << "KING FOCUS (at " << c.weight << " %)   white   black\n"
                          << "  attack on the king   " << fs[0].atk << "\t" << fs[1].atk << "\n"
                          << "  broken shield        " << fs[0].shield << "\t" << fs[1].shield << "\n"
                          << "  attackers-defenders  " << fs[0].defend << "\t" << fs[1].defend << "\n"
                          << "  pawn storm           " << fs[0].storm << "\t" << fs[1].storm << "\n"
                          << "  castle factor %      " << fs[0].mult << "\t" << fs[1].mult << "\n"
                          << "  bonus (side to move) " << b << (searcher.focus.weight <= 0 ? "  [off]" : "") << std::endl;
            }
        } else if (cmd == "d") {
            std::cout << pos.fen() << std::endl;
        } else if (cmd == "quit") {
            stopSearch();
            break;
        }
    }
    // stdin closed: let a finite search finish (handy for scripted runs), but stop an endless one.
    if (goInfinite || searcher.pondering.load()) searcher.stopFlag = true;
    if (worker.joinable()) worker.join();
    return 0;
}
