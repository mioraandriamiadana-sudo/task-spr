#!/usr/bin/env python3
"""SPSA tuning of the JORO search constants: theta+ plays theta- in game pairs (same opening, colours swapped)."""
import argparse, json, os, random, threading, time
import chess, chess.engine

ap = argparse.ArgumentParser()
ap.add_argument("--engine", default="./joro")
ap.add_argument("--net", default="nets/net7.nnue")
ap.add_argument("--book", default="books/opening.epd")
ap.add_argument("--state", default="spsa_state.json")
ap.add_argument("--minutes", type=float, default=320)
ap.add_argument("--tc", default="5+0.05", help="seconds + increment")
ap.add_argument("--concurrency", type=int, default=os.cpu_count())
ap.add_argument("--iterations", type=int, default=20000, help="planned game pairs over all runs")
a = ap.parse_args()
BASE, INC = map(float, a.tc.split("+"))
BOOK = [l.replace(" exact", "").strip() for l in open(a.book) if l.strip() and not l.rstrip().endswith(" exact")]

def start_engine():
    e = chess.engine.SimpleEngine.popen_uci(a.engine, timeout=60)
    e.configure({"EvalFile": a.net, "Hash": 16})
    return e

probe = start_engine()
# name -> (default, min, max): every spin option of the engine that belongs to the search
SKIP = {"Hash", "Move Overhead", "Threads"}
PARAMS = {n: (o.default, o.min, o.max) for n, o in probe.options.items() if o.type == "spin" and n not in SKIP}
probe.quit()

if os.path.exists(a.state):
    st = json.load(open(a.state))
else:
    st = {"iter": 0, "theta": {n: float(p[0]) for n, p in PARAMS.items()}}

C_END = {n: max(1.0, (hi - lo) / 20) for n, (_, lo, hi) in PARAMS.items()}   # perturbation at the last iteration
R_END, ALPHA, GAMMA = 0.002, 0.602, 0.101
N = a.iterations
A = 0.1 * N

def clamp(n, v):
    return int(round(max(PARAMS[n][1], min(PARAMS[n][2], v))))

def opening(judge):
    """a book position plus 4 random plies that stay balanced"""
    while True:
        b = chess.Board(random.choice(BOOK))
        for _ in range(4):
            if b.is_game_over():
                break
            b.push(random.choice(list(b.legal_moves)))
        if b.is_game_over():
            continue
        s = judge.analyse(b, chess.engine.Limit(nodes=20000))["score"].relative.score(mate_score=10000)
        if abs(s) <= 120:
            return b

def play(fen, engines, options):
    """returns the result from White's point of view: 1, 0 or -1; engines and options are (white, black)"""
    b = chess.Board(fen)
    clock = [BASE, BASE]
    game = object()
    decided = drawn = 0
    last_sign = 0
    while not (b.is_game_over() or b.is_repetition(3) or b.is_fifty_moves()):
        i = 0 if b.turn else 1
        limit = chess.engine.Limit(white_clock=clock[0], black_clock=clock[1], white_inc=INC, black_inc=INC)
        t = time.perf_counter()
        r = engines[i].play(b, limit, game=game, info=chess.engine.INFO_SCORE, options=options[i])
        clock[i] -= time.perf_counter() - t
        if clock[i] < -0.05 or r.move is None:
            return -1 if b.turn else 1
        clock[i] += INC
        score = r.info.get("score")
        if score is not None:
            w = score.white().score(mate_score=10000)
            sign = (w > 1000) - (w < -1000)
            decided = decided + 1 if sign and sign == last_sign else (1 if sign else 0)
            last_sign = sign
            drawn = drawn + 1 if abs(w) <= 10 and b.ply() >= 80 else 0
        b.push(r.move)
        if decided >= 6:
            return last_sign
        if drawn >= 12:
            return 0
    return {"1-0": 1, "0-1": -1}.get(b.result(), 0)

lock = threading.Lock()
stop = time.time() + a.minutes * 60
next_iter = st["iter"]

def save():
    with open(a.state + ".tmp", "w") as f:
        json.dump(st, f, indent=1)
    os.replace(a.state + ".tmp", a.state)

def worker():
    global next_iter
    engines = None
    while time.time() < stop:
        with lock:
            if next_iter >= N:
                break
            next_iter += 1
            k = next_iter
            theta = dict(st["theta"])
        try:
            if engines is None:
                engines = [start_engine(), start_engine()]
            c = {n: C_END[n] * (N / k) ** GAMMA for n in PARAMS}
            d = {n: random.choice((-1, 1)) for n in PARAMS}
            plus = {n: clamp(n, theta[n] + c[n] * d[n]) for n in PARAMS}
            minus = {n: clamp(n, theta[n] - c[n] * d[n]) for n in PARAMS}
            fen = opening(engines[0]).fen()
            result = play(fen, (engines[0], engines[1]), (plus, minus))
            result -= play(fen, (engines[1], engines[0]), (minus, plus))
        except Exception as ex:
            print("game pair failed:", repr(ex), flush=True)
            for e in engines or []:
                e.close()
            engines = None
            continue
        with lock:
            for n in PARAMS:
                a_end = R_END * C_END[n] ** 2
                ak = a_end * ((A + N) / (A + k)) ** ALPHA
                v = st["theta"][n] + ak / c[n] * result * d[n]
                st["theta"][n] = max(PARAMS[n][1], min(PARAMS[n][2], v))
            st["iter"] += 1
            if st["iter"] % 20 == 0:
                save()
            if st["iter"] % 200 == 0:
                print(f"pairs {st['iter']}: " + " ".join(f"{n}={v:.1f}" for n, v in st["theta"].items()), flush=True)
    for e in engines or []:
        e.quit()

threads = [threading.Thread(target=worker) for _ in range(a.concurrency)]
for t in threads:
    t.start()
for t in threads:
    t.join()
save()
print(f"\ntotal game pairs: {st['iter']} / {N}")
for n, v in st["theta"].items():
    print(f"  {n:14} {PARAMS[n][0]:6} -> {round(v)}")
