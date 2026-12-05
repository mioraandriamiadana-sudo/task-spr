// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 JORO authors
//
// JORO - single-file UCI chess engine (search only; the JORO specification is not implemented yet).
//
// Contents : bitboards + magic bitboards, legal move generation (perft-verified), Zobrist hashing,
//            SEE, transposition table, iterative deepening PVS with aspiration windows, quiescence,
//            null move, reverse futility, LMR, late move pruning, killers + history, staged move picker,
//            temporary hand-crafted evaluation (material + piece-square tables).
//
// Build    : g++ -std=c++17 -O2 -pthread -o joro JORO.cpp
// Run      : ./joro            (speaks UCI; works in Cute Chess / Arena / any UCI GUI)
// Extras   : go perft N | bench [depth] | d | setoption name <Hash|Clear Hash|Threads|Move Overhead|Ponder> [value X]

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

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
}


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
    bool timed() const { return movetime > 0 || wtime > 0 || btime > 0; }
};

// What a TT slot stores besides the key: 8 bytes, packed into one 64-bit word.
struct TTData {
    Move move;
    int16_t score;
    int16_t eval;       // static eval (VALUE_NONE if unknown / in check)
    int8_t depth;       // 0 = quiescence entry
    uint8_t genFlag;    // generation << 2 | bound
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
    uint8_t generation = 0;   // 6 bits, bumped once per search by the main thread only

    void resize(size_t mb);
    void clear();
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
    int16_t corrNonPawn[2][2][CORR_SIZE];   // [side to move][colour of the pieces hashed]
    int corrIndexNonPawn(const Position& pos, int colour) const;
    int corrIndexPawn(const Position& pos) const;
    int corrIndexMat(const Position& pos) const;
    std::vector<int16_t> corrCont;           // [side to move][prev move (piece,to)][move before it (piece,to)]
    int corrContIndex(const Position& pos, int ply) const;   // -1 when the last two moves are not both real moves
    int correctedEval(const Position& pos, int ply, int raw) const;
    void updateCorrection(const Position& pos, int ply, int depth, int diff);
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
    int scoreMove(const Position& pos, Move m, Move ttMove, int ply) const;
    int search(Position& pos, int depth, int alpha, int beta, int ply, bool nullOk, bool cutNode, Move excluded = 0);
    int quietScore(const Position& pos, Move m, int ply) const;
    int capScore(const Position& pos, Move m) const;
    void updateQuiet(const Position& pos, int ply, Move m, int bonus);
    void updateCapt(const Position& pos, Move m, int bonus);
    int qsearch(Position& pos, int alpha, int beta, int ply);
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

int evaluate(const Position& p) {
    int score[2] = {0, 0};
    int phase = 0;
    int kmg[2] = {0, 0}, keg[2] = {0, 0};
    static const int phaseW[6] = {0, 1, 1, 2, 4, 0};
    for (int c = 0; c < 2; c++) {
        for (int pt = 0; pt < 5; pt++) {
            U64 b = p.pieces[c][pt];
            while (b) {
                int sq = __builtin_ctzll(b); b &= b - 1;
                int idx = c == WHITE ? sq ^ 56 : sq;
                score[c] += PIECE_VALUE[pt] + PST[pt][idx];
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
    int s = score[WHITE] - score[BLACK];
    return p.stm == WHITE ? s : -s;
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
        int age = (generation - (t.genFlag >> 2)) & 63;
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
    int age = (generation - (cur.genFlag >> 2)) & 63;
    bool overwrite = flag == TT_EXACT || !same || depth + 2 * pv > cur.depth - 4 || age;
    if (overwrite) {
        nd.score = (int16_t)toTT(score, ply);
        nd.eval = (int16_t)eval;
        nd.depth = (int8_t)std::min(depth, 127);
        nd.genFlag = (uint8_t)((generation << 2) | flag);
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
        if ((kx | d) != 0 && (unpackTT(d).genFlag >> 2) == generation) cnt++;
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
    std::memset(corrNonPawn, 0, sizeof(corrNonPawn));
    corrCont.assign(2 * 384 * 384, 0);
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

int Searcher::corrIndexNonPawn(const Position& pos, int colour) const {
    static const U64 K[5] = {0x9E3779B97F4A7C15ULL, 0xC2B2AE3D27D4EB4FULL, 0x165667B19E3779F9ULL, 0xD6E8FEB86659FD93ULL, 0xFF51AFD7ED558CCDULL};
    U64 h = 0;
    for (int pt = 1; pt < 6; pt++) h ^= pos.pieces[colour][pt] * K[pt - 1];
    h ^= h >> 32; h *= 0xBF58476D1CE4E5B9ULL; h ^= h >> 29;
    return (int)(h >> 50) & (CORR_SIZE - 1);
}

int Searcher::corrContIndex(const Position& pos, int ply) const {
    if (ply < 2 || movedPiece[ply - 1] > 5 || movedPiece[ply - 2] > 5) return -1;
    return (pos.stm * 384 + movedPiece[ply - 1] * 64 + movedTo[ply - 1]) * 384 + movedPiece[ply - 2] * 64 + movedTo[ply - 2];
}

int Searcher::correctedEval(const Position& pos, int ply, int raw) const {
    int c = (corrPawn[pos.stm][corrIndexPawn(pos)] + corrMat[pos.stm][corrIndexMat(pos)] +
             corrNonPawn[pos.stm][0][corrIndexNonPawn(pos, 0)] + corrNonPawn[pos.stm][1][corrIndexNonPawn(pos, 1)] +
             (corrContIndex(pos, ply) >= 0 ? corrCont[corrContIndex(pos, ply)] : 0)) / (4 * CORR_GRAIN);
    return std::max(-MATE_BOUND + 1, std::min(MATE_BOUND - 1, raw + c));
}

void Searcher::updateCorrection(const Position& pos, int ply, int depth, int diff) {
    const int target = std::max(-160, std::min(160, diff)) * CORR_GRAIN;
    const int w = std::min(depth + 1, 16);
    int16_t& a = corrPawn[pos.stm][corrIndexPawn(pos)];
    int16_t& b = corrMat[pos.stm][corrIndexMat(pos)];
    a = (int16_t)((a * (256 - w) + target * w) / 256);
    b = (int16_t)((b * (256 - w) + target * w) / 256);
    if (int ci = corrContIndex(pos, ply); ci >= 0) {
        int16_t& c = corrCont[ci];
        c = (int16_t)((c * (256 - w) + target * w) / 256);
    }
    for (int col = 0; col < 2; col++) {
        int16_t& n = corrNonPawn[pos.stm][col][corrIndexNonPawn(pos, col)];
        n = (int16_t)((n * (256 - w) + target * w) / 256);
    }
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
    if (extStop && extStop->load(std::memory_order_relaxed)) stopped = true;   // helper: main thread says stop
    if (maxNodes > 0 && (long long)totalNodes() >= maxNodes) stopped = true;
    if (pondering.load()) return;                       // pondering: only "stop"/nodes can end it
    if (hardMs > 0 && elapsedMs() >= hardMs) stopped = true;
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
                for (int i = 0; i < ml.n; i++) {
                    Move m = ml.m[i];
                    if (m == tt || m == k0 || m == k1) continue;
                    qm[nq] = m;
                    qs[nq++] = S.quietScore(pos, m, ply);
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
    if ((nodes & 2047) == 0) checkTime();
    if (stopped) return 0;
    if (ply >= MAX_PLY - 1) return evaluate(pos);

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
    if (!inCheck) {
        rawEval = ttEval != VALUE_NONE ? ttEval : evaluate(pos);
        eval = correctedEval(pos, ply, rawEval);
        best = eval;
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
        if (!inCheck && isCapture(m) && !isPromo(m)) {
            int victim = moveFlag(m) == EP ? (int)PAWN : (int)pos.board[moveTo(m)];
            if (best + PIECE_VALUE[victim] + 200 < alpha) continue;  // delta pruning
            if (!pos.see(m, 0)) continue;                             // losing capture
        }
        Undo u;
        movedPiece[ply] = pos.board[moveFrom(m)]; movedTo[ply] = moveTo(m);   // so deeper nodes see the real previous move
        pos.make(m, u);
        if (!pos.moverSafe()) { pos.unmake(m, u); continue; }
        legal++;
        int score = -qsearch(pos, -beta, -alpha, ply + 1);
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
        tt->store(e, pos.key, flag == TT_UPPER ? 0 : bestMove, best, rawEval, 0, flag, pvNode, ply);
    }
    return best;
}

int Searcher::search(Position& pos, int depth, int alpha, int beta, int ply, bool nullOk, bool cutNode, Move excluded) {
    pvLen[ply] = ply;
    if (ply > seldepth) seldepth = ply;
    staticEval[ply] = VALUE_NONE;   // must be reset first: early returns / in-check nodes leave it unknown
    if (stopped) return 0;
    nodes++;
    if ((nodes & 2047) == 0) checkTime();
    if (stopped) return 0;

    const bool pvNode = beta - alpha > 1;
    const bool rootNode = ply == 0;
    if (ply > 0 && (pos.halfmove >= 100 || isRepetition(pos))) return 0;
    if (ply >= MAX_PLY - 1) return evaluate(pos);

    const bool inCheck = pos.inCheck();
    if (inCheck) depth++;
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
    int ttEval = VALUE_NONE, ttScore = VALUE_NONE, ttFlag = TT_UPPER, ttDepth = 0;
    if (ttHit) {
        ttMove = td.move;
        ttEval = td.eval;
        ttScore = fromTT(td.score, ply);
        ttFlag = td.genFlag & 3;
        ttDepth = td.depth;
        if (ply > 0 && ttDepth >= depth && !pvNode) {
            if (ttFlag == TT_EXACT || (ttFlag == TT_LOWER && ttScore >= beta) || (ttFlag == TT_UPPER && ttScore <= alpha))
                return ttScore;
        }
    }

    // Static eval (cached in the TT when available) and the "improving" flag.
    // pruneEval: the static eval refined by the TT score when its bound points the right way.
    int eval = VALUE_NONE, rawEval = VALUE_NONE, pruneEval = VALUE_NONE;
    bool improving = false;
    if (!inCheck) {
        rawEval = ttEval != VALUE_NONE ? ttEval : evaluate(pos);
        eval = correctedEval(pos, ply, rawEval);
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
        if (nullOk && !excluded && depth >= 3 && pruneEval >= beta && nonPawn &&
            !(ttHit && ttFlag == TT_UPPER && ttScore < beta)) {
            int R = 3 + depth / 4 + std::min((pruneEval - beta) / 200, 3);
            Undo u;
            pos.makeNull(u);
            keys.push_back(pos.key);
            movedPiece[ply] = 6; movedTo[ply] = 0;
            int score = -search(pos, depth - 1 - R, -beta, -beta + 1, ply + 1, false, !cutNode);
            keys.pop_back();
            pos.unmakeNull(u);
            if (stopped) return 0;
            if (score >= beta) return score >= MATE_BOUND ? beta : score;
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
                keys.push_back(pos.key);
                movedPiece[ply] = pc; movedTo[ply] = to;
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

        // Late move pruning
        if (!pvNode && !inCheck && quietMove && depth <= 4 && best > -MATE_BOUND &&
            moveCount >= (improving ? 4 + depth * depth : 3 + depth * depth / 2)) continue;

        // Futility / history / SEE pruning (never before the first legal move, so mate/stalemate stay exact)
        if (!pvNode && !inCheck && moveCount > 0 && best > -MATE_BOUND) {
            if (quietMove) {
                int lmrD = std::max(0, depth - lmr[std::min(depth, 63)][std::min(moveCount + 1, 63)]);
                if (depth <= 5 && pruneEval + 100 + 90 * lmrD <= alpha) continue;
                if (depth <= 4 && hist < -4000 * depth) continue;
                if (depth <= 8 && !pos.see(m, -30 * lmrD * lmrD)) continue;
            }
            else if (isCapture(m) && !isPromo(m) && depth <= 6 && !pos.see(m, -90 * depth)) continue;
        }

        // Singular extension: if the TT move is much better than every alternative, extend it;
        // if even the alternatives (excluding it) beat beta, cut (multi-cut); if the TT move fails high anyway, reduce it.
        int extension = 0;
        if (!rootNode && !excluded && m == ttMove && depth >= 8 && ttHit && ttDepth >= depth - 3 &&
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

        Undo u;
        pos.make(m, u);
        if (!pos.moverSafe()) { pos.unmake(m, u); continue; }   // illegal
        moveCount++;
        keys.push_back(pos.key);
        movedPiece[ply] = mPiece; movedTo[ply] = mTo;
        const U64 nodesBefore = nodes;
        const int newDepth = depth - 1 + extension;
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
                    if (lmrCap) r--;                                         // captures: be gentler than for quiets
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

    if (excluded) return best;   // verification search: never write to the TT
    int flag = best >= beta ? TT_LOWER : (alpha > origAlpha ? TT_EXACT : TT_UPPER);
    // A fail-low "best move" is just the least-bad guess: don't store it, so a missing TT move still means "unknown" (IIR).
    // Learn from this node: the search result is a better estimate of the true value than the static eval.
    if (!inCheck && std::abs(best) < MATE_BOUND && (!bestMove || (!isCapture(bestMove) && !isPromo(bestMove))) &&
        !(flag == TT_LOWER && best <= eval) && !(flag == TT_UPPER && best >= eval))
        updateCorrection(pos, ply, depth, best - eval);
    tt->store(e, pos.key, flag == TT_UPPER ? 0 : bestMove, best, rawEval, depth, flag, pvNode, ply);
    return best;
}

Move Searcher::think(Position& pos, const Limits& lim, std::vector<U64> k) {
    keys = std::move(k);
    if (keys.empty()) keys.push_back(pos.key);
    stopped = false;
    nodes = 0;
    lastScore = 0;
    t0 = std::chrono::steady_clock::now();
    tt->generation = (tt->generation + 1) & 63;   // only the main thread ages the shared table
    ponderMove = 0;
    std::memset(killers, 0, sizeof(killers));
    for (auto& a : history) for (auto& b : a) for (int& c : b) c /= 2;

    // Time management
    softMs = hardMs = 0;
    maxNodes = lim.nodes;
    if (lim.movetime > 0) {
        hardMs = std::max(1LL, lim.movetime - moveOverhead);   // fixed movetime: use all of it (no early stop at 60%)
    } else if (!lim.infinite && (lim.wtime > 0 || lim.btime > 0)) {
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

    int maxDepth = std::min(lim.depth, MAX_PLY - 2);

    // Lazy SMP: helpers search the same root with staggered depths; they share nothing but the TT.
    helpersStop = false;
    std::vector<std::thread> pool;
    for (size_t i = 0; i < helpers.size(); i++) {
        Searcher& h = *helpers[i];
        h.prepareHelper(keys, (int)i + 1, &helpersStop);
        pool.emplace_back([&h, p = pos, maxDepth]() mutable { h.iterate(p, maxDepth, false, false, 0); });
    }
    best = iterate(pos, maxDepth, true, lim.timed(), best);
    helpersStop = true;
    for (auto& t : pool) t.join();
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
    for (int d = 1; d <= maxDepth; d++) {
        if (!isMain) {
            const int i = (helperId - 1) % 20;
            if (((d + skipPhase[i]) / skipSize[i]) % 2) continue;
        }
        int alpha = -INF, beta = INF, delta = 25;
        if (d >= 5) { alpha = std::max(score - delta, -INF); beta = std::min(score + delta, INF); }
        int s2;
        seldepth = 0;
        std::memset(rootNodes, 0, sizeof(rootNodes));
        for (;;) {
            s2 = search(pos, d, alpha, beta, 0, true, false);
            if (stopped) break;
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

        if (!quiet) {
            long long ms = elapsedMs();
            U64 total = totalNodes();
            std::cout << "info depth " << d << " seldepth " << seldepth << " multipv 1 score ";
            if (std::abs(score) >= MATE_BOUND) {
                int plies = MATE - std::abs(score);
                int mv = (plies + 1) / 2;
                std::cout << "mate " << (score > 0 ? mv : -mv);
            } else std::cout << "cp " << score;
            std::cout << " nodes " << total << " nps " << (ms > 0 ? total * 1000 / ms : total)
                      << " hashfull " << hashfull() << " time " << ms << " pv";
            for (int i = 0; i < pvLen[0]; i++) std::cout << " " << moveToStr(pv[0][i]);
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
        if (std::abs(score) >= MATE_BOUND && d >= 4 && timed) break;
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

int main() {
    initTables();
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
            std::cout << "id name JORO 0.7\nid author JORO team\n"
                      << "option name Hash type spin default 64 min 1 max 4096\n"
                      << "option name Clear Hash type button\n"
                      << "option name Move Overhead type spin default 10 min 0 max 5000\n"
                      << "option name Threads type spin default 1 min 1 max 64\n"
                      << "option name Ponder type check default false\n"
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
            if (name == "hash") { stopSearch(); searcher.setHashMB((size_t)std::max(1LL, std::min(n, 4096LL))); }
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
