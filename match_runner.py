#!/usr/bin/env python3
"""JORO vs Leela / Stockfish match runner (used by .github/workflows/match.yml).

No post-game analysis and no game rating: the games are played, then the results are drawn.
Outputs in --out: games.pgn, results.json, summary.png, game_01.png, game_02.png, ...
game_NN.png shows the evaluation each engine reported while it was playing (free: it comes from the search itself).
"""
import argparse, json, math, os, random, re, time, datetime
import chess, chess.engine, chess.pgn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OPENINGS = {
    "italian": ["e2e4 e7e5 g1f3 b8c6 f1c4 f8c5", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6", "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"],
    "sicilian": ["e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6",
                 "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5"],
    "queens_gambit": ["d2d4 d7d5 c2c4 e7e6 b1c3 g8f6", "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6"],
    "kings_gambit": ["e2e4 e7e5 f2f4 e5f4 g1f3 g7g5", "e2e4 e7e5 f2f4 e5f4 g1f3 d7d6", "e2e4 e7e5 f2f4 f8c5 g1f3 d7d6"],
    "french": ["e2e4 e7e6 d2d4 d7d5 b1c3 g8f6", "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4", "e2e4 e7e6 d2d4 d7d5 b1d2 g8f6"],
    "startpos": [""],
}
OPENINGS["random"] = [l for k, v in OPENINGS.items() if k != "startpos" for l in v]


def book_line(opening, rng):
    board, moves = chess.Board(), []
    for u in rng.choice(OPENINGS[opening]).split():
        mv = chess.Move.from_uci(u)
        assert mv in board.legal_moves, f"illegal book move {u}"
        board.push(mv)
        moves.append(mv)
    return moves


def book_san(book):
    b, out = chess.Board(), []
    for m in book:
        out.append(b.san(m))
        b.push(m)
    return out


def open_engine(path, name, options):
    eng = chess.engine.SimpleEngine.popen_uci(path)
    cfg = {k: v for k, v in options.items() if k in eng.options}
    if cfg:
        eng.configure(cfg)
    print(f"[{name}] {eng.id.get('name')} options set: {cfg}", flush=True)
    return eng


def parse_tc(s):
    m = re.fullmatch(r"(?:blitz|rapid)\s+(\d+(?:\.\d+)?)min\+(\d+(?:\.\d+)?)", s.strip())   # e.g. "blitz 3min+0"
    if m:
        return ("tc", 60 * float(m.group(1)), float(m.group(2)))
    m = re.fullmatch(r"tc:(\d+(?:\.\d+)?)\+(\d+(?:\.\d+)?)", s)
    if m:
        return ("tc", float(m.group(1)), float(m.group(2)))
    m = re.fullmatch(r"movetime:(\d+)", s)
    if m:
        return ("movetime", int(m.group(1)) / 1000.0, 0.0)
    raise SystemExit(f"bad time control: {s}")


def play_game(idx, joro, opp, joro_white, book, tc, max_plies=500):
    board = chess.Board()
    for mv in book:
        board.push(mv)
    kind, a, b = tc
    clocks = {chess.WHITE: a, chess.BLACK: a} if kind == "tc" else None
    players = {chess.WHITE: joro if joro_white else opp, chess.BLACK: opp if joro_white else joro}
    evals = {"joro": {}, "opp": {}}          # ply -> white-pov centipawns reported by the engine that moved
    token = object()
    reason = result = None
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        eng = players[board.turn]
        if kind == "movetime":
            lim = chess.engine.Limit(time=a)
        else:
            lim = chess.engine.Limit(white_clock=max(clocks[chess.WHITE], 0.05), black_clock=max(clocks[chess.BLACK], 0.05),
                                     white_inc=b, black_inc=b)
        t = time.perf_counter()
        try:
            r = eng.play(board, lim, game=(idx, token), info=chess.engine.INFO_SCORE)
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as ex:
            reason, result = f"engine failure ({ex})", "0-1" if board.turn == chess.WHITE else "1-0"
            break
        dt = time.perf_counter() - t
        if r.move is None or r.move not in board.legal_moves:
            reason, result = "illegal move", "0-1" if board.turn == chess.WHITE else "1-0"
            break
        if clocks is not None:
            clocks[board.turn] -= dt
            if clocks[board.turn] < 0:
                reason, result = "lost on time", "0-1" if board.turn == chess.WHITE else "1-0"
                break
            clocks[board.turn] += b
        sc = r.info.get("score")
        if sc is not None:
            who = "joro" if eng is joro else "opp"
            evals[who][board.ply()] = max(-1000, min(1000, sc.white().score(mate_score=1000)))
        board.push(r.move)
    if result is None:
        if board.is_game_over(claim_draw=True):
            result = board.result(claim_draw=True)
            reason = "checkmate" if board.is_checkmate() else "draw/other"
        else:
            result, reason = "1/2-1/2", "max plies"
    return board, result, reason, evals


def elo_diff(score, n):
    s = (score * n + 0.5) / (n + 1)
    return -400 * math.log10(1 / s - 1)


def plot_game(path, g, opp):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(0, color="gray", lw=0.8)
    for key, label, col in (("joro", "JORO", "#d62728"), (("opp"), opp, "#1f77b4")):
        pts = sorted(g["evals"][key].items())
        if pts:
            ax.plot([p for p, _ in pts], [e / 100 for _, e in pts], color=col, lw=1.4, marker=".", ms=3, label=f"{label} (own eval)")
    if g["book_plies"]:
        ax.axvline(g["book_plies"], color="orange", ls="--", lw=1)
    ax.set_ylim(-10, 10)
    ax.set_xlabel("ply")
    ax.set_ylabel("eval in pawns, white pov")
    ax.legend(loc="upper left", fontsize=8)
    w, b = ("JORO", opp) if g["joro_white"] else (opp, "JORO")
    ax.set_title(f"Game {g['n']}: {w} (white) vs {b} (black)   {g['result']}  [{g['reason']}]   {g['plies']} plies\n{g['opening']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(path, games, tcname, opp):
    n = len(games)
    xs = list(range(1, n + 1))
    cum, elo, pts = [], [], 0.0
    for i, g in enumerate(games, 1):
        pts += g["joro_score"]
        cum.append(100 * pts / i)
        elo.append(elo_diff(pts / i, i))
    fig, axs = plt.subplots(3, 1, figsize=(10, 10))
    cols = ["#2ca02c" if g["joro_score"] == 1 else ("#d62728" if g["joro_score"] == 0 else "#999999") for g in games]
    axs[0].bar(xs, [g["joro_score"] for g in games], color=cols)
    axs[0].set_ylim(0, 1.05); axs[0].set_yticks([0, 0.5, 1]); axs[0].set_title("JORO result per game (green win / grey draw / red loss)")
    axs[1].plot(xs, cum, marker="o"); axs[1].axhline(50, color="gray", lw=0.8); axs[1].set_ylim(0, 100)
    axs[1].set_title("JORO cumulative score %")
    axs[2].plot(xs, elo, marker="o", color="#9467bd"); axs[2].axhline(0, color="gray", lw=0.8)
    axs[2].set_title(f"JORO Elo difference vs {opp} (running, rough)")
    axs[2].set_xlabel("game")
    w = sum(1 for g in games if g["joro_score"] == 1); d = sum(1 for g in games if g["joro_score"] == 0.5); l = n - w - d
    fig.suptitle(f"JORO vs {opp} | {tcname} | +{w} ={d} -{l} ({100 * pts / n:.1f}%)", fontsize=12)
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
    ap.add_argument("--opening", default="random", choices=list(OPENINGS.keys()))
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--tc", default="blitz 3min+0")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--backend", default="blas")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seed = a.seed or int(time.time())
    print("seed", seed, flush=True)
    tc = parse_tc(a.tc)

    joro = open_engine(a.joro, "JORO", {"Hash": a.hash, "Threads": a.threads, "Move Overhead": 50, "Ponder": False})
    if a.opponent == "stockfish":
        opp_name = "Stockfish 19"
        opp = open_engine(a.stockfish, "Stockfish", {"Hash": a.hash, "Threads": a.threads, "Move Overhead": 100, "Ponder": False})
    else:
        opp_name = "Leela"
        opp = open_engine(a.lc0, "Leela", {"WeightsFile": a.weights, "Threads": a.threads, "Backend": a.backend,
                                           "MoveOverheadMs": 100, "Move Overhead": 100, "Ponder": False})

    games = []
    for idx in range(a.games):
        rng = random.Random(seed * 1000 + idx // 2)
        book = book_line(a.opening, rng)          # both colours get the same line
        joro_white = idx % 2 == 0
        board, result, reason, evals = play_game(idx, joro, opp, joro_white, book, tc)
        score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
        if not joro_white:
            score = 1.0 - score
        g = dict(n=idx + 1, joro_white=joro_white, result=result, reason=reason, plies=len(board.move_stack),
                 book_plies=len(book), opening=" ".join(book_san(book)) or "start position", evals=evals, joro_score=score)
        games.append(g)
        plot_game(os.path.join(a.out, f"game_{idx + 1:02d}.png"), g, opp_name)
        pg = chess.pgn.Game.from_board(board)
        pg.headers.update({"Event": f"JORO vs {opp_name}", "Round": str(idx + 1), "Result": result, "Termination": reason,
                           "White": "JORO" if joro_white else opp_name, "Black": opp_name if joro_white else "JORO",
                           "TimeControl": a.tc, "Date": datetime.date.today().strftime("%Y.%m.%d")})
        with open(os.path.join(a.out, "games.pgn"), "a") as f:
            print(pg, file=f, end="\n\n")
        print(f"game {idx + 1}/{a.games}: {'JORO' if joro_white else opp_name} white  {result} ({reason})", flush=True)
        plot_summary(os.path.join(a.out, "summary.png"), games, a.tc, opp_name)
        with open(os.path.join(a.out, "results.json"), "w") as f:
            json.dump(dict(seed=seed, opponent=opp_name, opening=a.opening, tc=a.tc,
                           games=[{k: v for k, v in x.items() if k != "evals"} for x in games]), f, indent=1)

    for e in (joro, opp):
        try:
            e.quit()
        except Exception:
            pass
    n = len(games)
    w = sum(1 for g in games if g["joro_score"] == 1); d = sum(1 for g in games if g["joro_score"] == 0.5); l = n - w - d
    s = (w + d / 2) / n
    lines = [f"## JORO vs {opp_name}", f"Opening: **{a.opening}**, time: **{a.tc}**, games: **{n}**",
             f"Score JORO: **+{w} ={d} -{l}** ({100 * s:.1f}%), Elo diff about {elo_diff(s, n):+.0f}", "",
             "| # | JORO colour | result | end | plies |", "|--|--|--|--|--|"]
    for g in games:
        lines.append(f"| {g['n']} | {'white' if g['joro_white'] else 'black'} | {g['result']} | {g['reason']} | {g['plies']} |")
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a") as f:
            f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
