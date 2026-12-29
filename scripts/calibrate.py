#!/usr/bin/env python3
"""JORO vs Stockfish limited with UCI_Elo. `play` runs one level, `report` combines the levels."""
import argparse, concurrent.futures as cf, glob, json, math, os, random, threading, time
import chess, chess.engine

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["play", "report"])
ap.add_argument("--engine", default="./joro")
ap.add_argument("--stockfish", default="/usr/games/stockfish")
ap.add_argument("--net", default="nets/net7.nnue")
ap.add_argument("--book", default="books/opening.epd")
ap.add_argument("--level", type=int, default=2800)
ap.add_argument("--games", type=int, default=200)
ap.add_argument("--tc", default="10+0.1")
ap.add_argument("--concurrency", type=int, default=os.cpu_count())
a = ap.parse_args()

def elo(s):
    s = min(max(s, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / s - 1)

def stats(w, d, l):
    """score, Elo difference and 95 % margin"""
    n = w + d + l
    s = (w + d / 2) / n
    var = (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * s ** 2) / n
    half = 1.96 * math.sqrt(max(var, 1 / n ** 2) / n)
    return s, elo(s), (elo(s + half) - elo(s - half)) / 2

if a.mode == "report":
    rows = sorted((json.load(open(f)) for f in glob.glob("results/**/*.json", recursive=True)), key=lambda r: r["level"])
    if not rows:
        raise SystemExit("no results found")
    print("| Stockfish UCI_Elo | +W =D -L | Score | JORO Elo |\n|---|---|---|---|")
    total = weight = 0
    for r in rows:
        s, diff, err = stats(r["w"], r["d"], r["l"])
        if r["level"] == 0:      # full strength has no rating to anchor to: show the gap only
            print(f"| full strength | +{r['w']} ={r['d']} -{r['l']} | {100 * s:.1f}% | gap {diff:+.0f} |")
            continue
        usable = 0.1 <= s <= 0.9
        print(f"| {r['level']} | +{r['w']} ={r['d']} -{r['l']} | {100 * s:.1f}% | {r['level'] + diff:.0f} ± {err:.0f}{'' if usable else ' (not used)'} |")
        if usable:
            total += (r["level"] + diff) / err ** 2
            weight += 1 / err ** 2
    if weight:
        print(f"\n**Estimate: {total / weight:.0f} ± {weight ** -0.5:.0f}** (statistical error only)")
    else:
        print("\nEvery level was too one-sided: choose other levels.")
    raise SystemExit

BASE, INC = map(float, a.tc.split("+"))
BOOK = [l.replace(" exact", "").strip() for l in open(a.book) if l.strip() and not l.rstrip().endswith(" exact")]
random.seed(a.level)
local = threading.local()
opened = []

def engines():
    if not hasattr(local, "e"):
        joro = chess.engine.SimpleEngine.popen_uci(a.engine, timeout=60)
        joro.configure({"EvalFile": a.net, "Hash": 32})
        sf = chess.engine.SimpleEngine.popen_uci(a.stockfish, timeout=60)
        opt = sf.options["UCI_Elo"]
        sf.configure({"Hash": 32, "Threads": 1})
        if a.level:          # level 0 = Stockfish at full strength
            if not opt.min <= a.level <= opt.max:
                raise SystemExit(f"level {a.level} is outside {opt.min}..{opt.max}")
            sf.configure({"UCI_LimitStrength": True, "UCI_Elo": a.level})
        local.e = (joro, sf)
        opened.extend(local.e)
    return local.e

def game(job):
    fen, joro_white = job
    joro, sf = engines()
    b = chess.Board(fen)
    clock = {True: BASE, False: BASE}
    token = object()
    while not b.is_game_over(claim_draw=True) and b.ply() < 500:
        side = b.turn
        e = joro if side == joro_white else sf
        limit = chess.engine.Limit(white_clock=clock[True], black_clock=clock[False], white_inc=INC, black_inc=INC)
        t = time.perf_counter()
        r = e.play(b, limit, game=token)
        clock[side] -= time.perf_counter() - t
        if clock[side] < -0.1 or r.move is None:
            return 0 if side == joro_white else 1
        clock[side] += INC
        b.push(r.move)
    result = b.result(claim_draw=True)
    if result not in ("1-0", "0-1"):
        return 0.5
    return 1 if (result == "1-0") == joro_white else 0

jobs = []
for _ in range(a.games // 2):
    fen = random.choice(BOOK)
    jobs += [(fen, True), (fen, False)]
w = d = l = 0
os.makedirs("results", exist_ok=True)
with cf.ThreadPoolExecutor(a.concurrency) as pool:
    for i, x in enumerate(pool.map(game, jobs), 1):
        w, d, l = w + (x == 1), d + (x == 0.5), l + (x == 0)
        json.dump({"level": a.level, "w": w, "d": d, "l": l}, open(f"results/{a.level}.json", "w"))
        if i % 20 == 0 or i == len(jobs):
            print(f"level {a.level}: {i}/{len(jobs)}  +{w} ={d} -{l}", flush=True)
for e in opened:
    e.quit()
