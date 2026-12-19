#!/usr/bin/env python3
"""JORO vs Leela Chess Zero match runner (used by .github/workflows/match.yml).

Outputs in --out:
  games.pgn, results.json, summary.png, game_01.png, game_02.png, ...
Per-game rating (estimated) comes from average centipawn loss (ACPL) of each side, judged by lc0 at a fixed node count:
  rating ~= 3100 * exp(-0.01 * ACPL)   (rough fit, clamped to 400..3200). It is an estimate, not an official rating.
"""
import argparse, json, math, os, random, re, sys, time, datetime
import chess, chess.engine, chess.pgn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OPP = "Leela"            # opponent label (set in main)
RMODE = "acpl"           # "acpl" or "ccrl"
ANCHOR = 0               # opponent CCRL rating (ccrl mode)

OPENINGS = {
    "italian": [
        "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",
        "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6",
        "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6",
    ],
    "sicilian": [
        "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6",
        "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6",
        "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5",
    ],
    "queens_gambit": [
        "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",
        "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6",
        "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6",
    ],
    "kings_gambit": [
        "e2e4 e7e5 f2f4 e5f4 g1f3 g7g5",
        "e2e4 e7e5 f2f4 e5f4 g1f3 d7d6",
        "e2e4 e7e5 f2f4 f8c5 g1f3 d7d6",
    ],
    "french": [
        "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",
        "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4",
        "e2e4 e7e6 d2d4 d7d5 b1d2 g8f6",
    ],
    "startpos": [""],
}
OPENINGS["random"] = [l for k, v in OPENINGS.items() if k != "startpos" for l in v]


def book_line(opening, rng):
    line = rng.choice(OPENINGS[opening])
    board = chess.Board()
    moves = []
    for u in line.split():
        mv = chess.Move.from_uci(u)
        assert mv in board.legal_moves, f"illegal book move {u} in '{line}'"
        board.push(mv)
        moves.append(mv)
    return moves


def open_engine(path, name, options):
    eng = chess.engine.SimpleEngine.popen_uci(path)
    cfg = {k: v for k, v in options.items() if k in eng.options}
    skipped = [k for k in options if k not in eng.options]
    if cfg:
        eng.configure(cfg)
    print(f"[{name}] {eng.id.get('name')} options set: {cfg}  (not supported: {skipped})", flush=True)
    return eng


def parse_tc(s):
    m = re.fullmatch(r"movetime:(\d+)", s)
    if m:
        return ("movetime", int(m.group(1)) / 1000.0, 0.0)
    m = re.fullmatch(r"(?:blitz|rapid)\s+(\d+(?:\.\d+)?)min\+(\d+(?:\.\d+)?)", s.strip())   # e.g. "blitz 3min+0"
    if m:
        return ("tc", 60 * float(m.group(1)), float(m.group(2)))
    m = re.fullmatch(r"tc:(\d+(?:\.\d+)?)\+(\d+(?:\.\d+)?)", s)
    if m:
        return ("tc", float(m.group(1)), float(m.group(2)))
    raise SystemExit(f"bad time control: {s}")


def play_game(idx, joro, leela, joro_white, book, tc, max_plies=500):
    board = chess.Board()
    for mv in book:
        board.push(mv)
    kind, a, b = tc
    clocks = {chess.WHITE: a, chess.BLACK: a} if kind == "tc" else None
    players = {chess.WHITE: joro if joro_white else leela, chess.BLACK: leela if joro_white else joro}
    token = object()
    reason = None
    result = None
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        eng = players[board.turn]
        if kind == "movetime":
            lim = chess.engine.Limit(time=a)
        else:
            lim = chess.engine.Limit(white_clock=max(clocks[chess.WHITE], 0.05), black_clock=max(clocks[chess.BLACK], 0.05),
                                     white_inc=b, black_inc=b)
        t = time.perf_counter()
        try:
            r = eng.play(board, lim, game=(idx, token))
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as ex:
            reason = f"engine failure ({ex})"
            result = "0-1" if board.turn == chess.WHITE else "1-0"
            break
        dt = time.perf_counter() - t
        if r.move is None or r.move not in board.legal_moves:
            reason = "illegal move"
            result = "0-1" if board.turn == chess.WHITE else "1-0"
            break
        if clocks is not None:
            clocks[board.turn] -= dt
            if clocks[board.turn] < 0:
                reason = "lost on time"
                result = "0-1" if board.turn == chess.WHITE else "1-0"
                break
            clocks[board.turn] += b
        board.push(r.move)
    if result is None:
        if board.is_game_over(claim_draw=True):
            result = board.result(claim_draw=True)
            reason = reason or ("checkmate" if board.is_checkmate() else "draw/other")
        else:
            result, reason = "1/2-1/2", "max plies"
    return board, result, reason


def judge_game(judge, moves, nodes):
    """white-pov centipawn eval after each ply (index 0 = start). Mate -> +-1000."""
    board = chess.Board()
    evals = []
    for i in range(len(moves) + 1):
        if board.is_checkmate():
            ev = -1000 if board.turn == chess.WHITE else 1000
        elif board.is_game_over(claim_draw=True):
            ev = 0
        else:
            info = judge.analyse(board, chess.engine.Limit(nodes=nodes))
            ev = info["score"].white().score(mate_score=1000)
        evals.append(max(-1000, min(1000, ev)))
        if i < len(moves):
            board.push(moves[i])
    return evals


def acpl_and_rating(evals, first_ply, joro_white):
    loss = {chess.WHITE: [], chess.BLACK: []}
    for i in range(first_ply, len(evals) - 1):
        white_moves = (i % 2 == 0)
        d = evals[i] - evals[i + 1] if white_moves else evals[i + 1] - evals[i]
        loss[chess.WHITE if white_moves else chess.BLACK].append(min(max(d, 0), 500))
    out = {}
    for col in (chess.WHITE, chess.BLACK):
        l = loss[col]
        acpl = sum(l) / len(l) if l else 0.0
        out[col] = (acpl, int(max(400, min(3200, 3100 * math.exp(-0.01 * acpl)))))
    j, l = (chess.WHITE, chess.BLACK) if joro_white else (chess.BLACK, chess.WHITE)
    return out[j], out[l]


def elo_diff(score, n):
    s = (score * n + 0.5) / (n + 1)
    return -400 * math.log10(1 / s - 1)


def plot_game(path, g):
    ev = [e / 100 for e in g["evals"]]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(0, color="gray", lw=0.8)
    ax.fill_between(range(len(ev)), ev, 0, where=[e >= 0 for e in ev], color="#e8e8e8", step="mid")
    ax.fill_between(range(len(ev)), ev, 0, where=[e < 0 for e in ev], color="#444444", alpha=0.6, step="mid")
    ax.plot(range(len(ev)), ev, color="#1f77b4", lw=1.4)
    if g["book_plies"]:
        ax.axvline(g["book_plies"], color="orange", ls="--", lw=1)
        ax.text(g["book_plies"], 9.4, " end of book", color="orange", fontsize=8)
    ax.set_ylim(-10, 10)
    ax.set_xlabel("ply")
    ax.set_ylabel("eval (pawns, white pov, judged by lc0)")
    w, b = ("JORO", OPP) if g["joro_white"] else (OPP, "JORO")
    ax.set_title(f"Game {g['n']}: {w} (white) vs {b} (black)   {g['result']}  [{g['reason']}]   {g['opening']}", fontsize=10)
    if RMODE == "ccrl":
        txt = (f"JORO : performance {g['joro_rating']} (CCRL scale)   ACPL {g['joro_acpl']:.1f}\n"
               f"{OPP}: CCRL {g['leela_rating']} (anchor)   ACPL {g['leela_acpl']:.1f}")
    else:
        txt = (f"JORO : ACPL {g['joro_acpl']:.1f}   est. rating {g['joro_rating']}\n"
               f"{OPP}: ACPL {g['leela_acpl']:.1f}   est. rating {g['leela_rating']}")
    ax.text(0.02, 0.04, txt, transform=ax.transAxes, fontsize=9, family="monospace",
            bbox=dict(boxstyle="round", fc="white", ec="gray"))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(path, games, tcname):
    n = len(games)
    xs = list(range(1, n + 1))
    cum, pts, elo = [], 0.0, []
    for i, g in enumerate(games, 1):
        pts += g["joro_score"]
        cum.append(100 * pts / i)
        elo.append(elo_diff(pts / i, i))
    fig, axs = plt.subplots(3, 1, figsize=(10, 11))
    ax = axs[0]
    cols = ["#2ca02c" if g["joro_score"] == 1 else ("#d62728" if g["joro_score"] == 0 else "#999999") for g in games]
    ax.bar(xs, [g["joro_rating"] for g in games], width=0.38, color=cols, label="JORO (green win / grey draw / red loss)")
    ax.bar([x + 0.4 for x in xs], [g["leela_rating"] for g in games], width=0.38, color="#1f77b4", label=OPP)
    ax.set_title("Rating per game: " + ("performance on the CCRL scale (opponent = CCRL anchor)" if RMODE == "ccrl" else "estimated from ACPL"))
    ax.set_xlabel("game"); ax.set_ylabel("rating"); ax.legend(fontsize=8)
    axs[1].plot(xs, cum, marker="o"); axs[1].axhline(50, color="gray", lw=0.8)
    axs[1].set_ylim(0, 100); axs[1].set_title("JORO cumulative score %"); axs[1].set_xlabel("game")
    if RMODE == "ccrl":
        axs[2].plot(xs, [ANCHOR + e for e in elo], marker="o", color="#9467bd"); axs[2].axhline(ANCHOR, color="gray", lw=0.8)
        axs[2].set_title(f"JORO running rating on the CCRL scale (anchor {OPP} = {ANCHOR}, rough)")
    else:
        axs[2].plot(xs, elo, marker="o", color="#9467bd"); axs[2].axhline(0, color="gray", lw=0.8)
        axs[2].set_title(f"JORO Elo difference vs {OPP} (running, rough)")
    axs[2].set_xlabel("game")
    w = sum(1 for g in games if g["joro_score"] == 1); d = sum(1 for g in games if g["joro_score"] == 0.5); l = n - w - d
    fig.suptitle(f"JORO vs {OPP} | {tcname} | +{w} ={d} -{l} ({100 * pts / n:.1f}%)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joro", required=True)
    ap.add_argument("--opponent", default="leela", choices=["leela", "stockfish"])
    ap.add_argument("--lc0", default="")
    ap.add_argument("--weights", default="")
    ap.add_argument("--stockfish", default="")
    ap.add_argument("--rating-mode", default="acpl", choices=["acpl", "ccrl"])
    ap.add_argument("--opp-ccrl", type=int, default=0, help="CCRL rating of the opponent (ccrl mode); 0 = built-in guess")
    ap.add_argument("--opening", default="random", choices=list(OPENINGS.keys()))
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--tc", default="movetime:1000")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--backend", default="blas")
    ap.add_argument("--judge-nodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seed = a.seed or int(time.time())
    print("seed", seed, flush=True)
    tc = parse_tc(a.tc)

    global OPP, RMODE, ANCHOR
    RMODE = a.rating_mode
    joro = open_engine(a.joro, "JORO", {"Hash": a.hash, "Threads": a.threads, "Move Overhead": 50, "Ponder": False})
    if a.opponent == "stockfish":
        OPP = "Stockfish 19"
        ANCHOR = a.opp_ccrl or 3650
        leela = open_engine(a.stockfish, "Stockfish", {"Hash": a.hash, "Threads": a.threads, "Move Overhead": 100, "Ponder": False})
        judge = open_engine(a.stockfish, "Judge", {"Hash": 64, "Threads": a.threads})   # judge = Stockfish (same engine as the opponent)
    else:
        OPP = "Leela"
        ANCHOR = a.opp_ccrl or 3500
        leela_opts = {"WeightsFile": a.weights, "Threads": a.threads, "Backend": a.backend, "MoveOverheadMs": 100,
                      "Move Overhead": 100, "Ponder": False}
        leela = open_engine(a.lc0, "Leela", leela_opts)
        judge = open_engine(a.lc0, "Judge", {"WeightsFile": a.weights, "Threads": a.threads, "Backend": a.backend})
    if RMODE == "ccrl":
        print(f"rating mode CCRL: anchor {OPP} = {ANCHOR} (single game performance = anchor + 400*(2*score-1))", flush=True)

    games, pgn_games = [], []
    for idx in range(a.games):
        pair = idx // 2
        rng = random.Random(seed * 1000 + pair)
        book = book_line(a.opening, rng)          # both colours get the same line
        joro_white = idx % 2 == 0
        board, result, reason = play_game(idx, joro, leela, joro_white, book, tc)
        moves = list(board.move_stack)
        evals = judge_game(judge, moves, a.judge_nodes)
        (j_acpl, j_rt), (l_acpl, l_rt) = acpl_and_rating(evals, len(book), joro_white)
        joro_score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
        if not joro_white:
            joro_score = 1.0 - joro_score
        if RMODE == "ccrl":      # performance on the CCRL scale: the opponent is the anchor
            j_rt = ANCHOR + int(round(400 * (2 * joro_score - 1)))
            l_rt = ANCHOR
        name = " ".join(book_san(book)) if book else "start position"
        g = dict(n=idx + 1, joro_white=joro_white, result=result, reason=reason, plies=len(moves), book_plies=len(book),
                 opening=name, evals=evals, joro_acpl=j_acpl, joro_rating=j_rt, leela_acpl=l_acpl, leela_rating=l_rt,
                 joro_score=joro_score)
        games.append(g)
        plot_game(os.path.join(a.out, f"game_{idx + 1:02d}.png"), g)
        pg = chess.pgn.Game.from_board(board)
        pg.headers.update({"Event": "JORO vs Leela", "Round": str(idx + 1), "Result": result, "Termination": reason,
                           "White": "JORO" if joro_white else OPP,
                           "Black": OPP if joro_white else "JORO",
                           "TimeControl": a.tc, "Date": datetime.date.today().strftime("%Y.%m.%d")})
        with open(os.path.join(a.out, "games.pgn"), "a") as f:
            print(pg, file=f, end="\n\n")
        print(f"game {idx + 1}/{a.games}: {'JORO' if joro_white else OPP} white  {result} ({reason}) "
              f"JORO {j_rt} (ACPL {j_acpl:.1f})  {OPP} {l_rt} (ACPL {l_acpl:.1f})", flush=True)
        plot_summary(os.path.join(a.out, "summary.png"), games, a.tc)
        with open(os.path.join(a.out, "results.json"), "w") as f:
            json.dump(dict(seed=seed, opening=a.opening, tc=a.tc, games=[{k: v for k, v in x.items() if k != "evals"} for x in games]), f, indent=1)

    for e in (joro, leela, judge):
        try:
            e.quit()
        except Exception:
            pass
    w = sum(1 for g in games if g["joro_score"] == 1); d = sum(1 for g in games if g["joro_score"] == 0.5); l = len(games) - w - d
    s = (w + d / 2) / len(games)
    basis = (f"CCRL scale, anchor {OPP} = {ANCHOR} (JORO column = performance of that game)" if RMODE == "ccrl"
             else "estimated from ACPL")
    lines = [f"## JORO vs {OPP}", f"Opening: **{a.opening}**, time: **{a.tc}**, games: **{len(games)}**",
             f"Score JORO: **+{w} ={d} -{l}** ({100 * s:.1f}%), Elo diff about {elo_diff(s, len(games)):+.0f}",
             f"Rating basis: {basis}", "",
             f"| # | JORO colour | result | JORO rating | {OPP} rating | JORO ACPL | {OPP} ACPL |", "|--|--|--|--|--|--|--|"]
    for g in games:
        lines.append(f"| {g['n']} | {'white' if g['joro_white'] else 'black'} | {g['result']} | {g['joro_rating']} | {g['leela_rating']} | "
                     f"{g['joro_acpl']:.1f} | {g['leela_acpl']:.1f} |")
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a") as f:
            f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def book_san(book):
    b = chess.Board()
    out = []
    for m in book:
        out.append(b.san(m))
        b.push(m)
    return out


if __name__ == "__main__":
    main()
