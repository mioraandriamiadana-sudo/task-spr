#!/usr/bin/env python3
"""SPSA tuning of JORO's search parameters, in synchronous rounds so that many GitHub runners can work together.

One round = one SPSA step for everybody:
  - every shard draws its own random +-1 vector (delta), plays `pairs` game pairs "engine with theta + c*delta" against
    "engine with theta - c*delta" (fastchess, same binary, only the UCI options differ) and reports wins / losses / draws;
  - `aggregate` adds up the shards:  theta_i += R_k * c_k,i * sum_over_shards( (wins - losses) * delta_i ),
    with the usual SPSA gain sequences (fishtest conventions: c_k = c_end * (N/k)^gamma, R_k = r_end * (k/N)^(2 gamma) * ((A+N)/(A+k))^alpha,
    k = games played so far, N = games planned, A = 0.1 N, alpha = 0.602, gamma = 0.101).

  python spsa.py init      --engine ./joro --rounds 40 --games-per-round 1000 [--r-end 0.002] --out state.json
  python spsa.py play      --state state.json --shard 3 --engine ./joro --fastchess ./fastchess --net nets/net3.nnue --book book.epd --out result_3.json
  python spsa.py aggregate --state state.json --results 'results/result_*.json' --out state_next.json
  python spsa.py simulate  (a toy problem, to check the update rule)
"""
import argparse
import glob
import json
import math
import os
import random
import re
import subprocess
import sys

ALPHA, GAMMA = 0.602, 0.101


def engine_params(engine):
    out = subprocess.run([engine], input="spsa\nquit\n", capture_output=True, text=True).stdout
    meta = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 7:
            continue
        name, _, d, lo, hi, c, r = parts
        meta[name] = dict(default=int(d), lo=int(lo), hi=int(hi), c=float(c), r=float(r))
    if not meta:
        sys.exit("the engine printed no parameters for 'spsa' (is it JOROv8.cpp or newer?)")
    return meta


def new_state(meta, rounds, games_per_round, r_end=None):
    for m in meta.values():
        if r_end is not None:
            m["r"] = r_end
    return dict(round=0, games_done=0, total_games=int(rounds * games_per_round), rounds=int(rounds),
                theta={n: float(m["default"]) for n, m in meta.items()}, meta=meta, history=[])


def schedule(state, name):
    """(c_k, R_k) of one parameter at the current point of the run."""
    m = state["meta"][name]
    n_tot = max(1, state["total_games"])
    k = state["games_done"] + 1
    a_ = 0.1 * n_tot
    ck = max(1.0, m["c"] * (n_tot / k) ** GAMMA)
    rk = m["r"] * (k / n_tot) ** (2 * GAMMA) * ((a_ + n_tot) / (a_ + k)) ** ALPHA
    return ck, rk


def draw_delta(state, shard, seed):
    rng = random.Random(f"{seed}-{state['round']}-{shard}")
    return {n: rng.choice((-1, 1)) for n in state["theta"]}


def perturbed(state, delta):
    plus, minus, cks = {}, {}, {}
    for n, th in state["theta"].items():
        m = state["meta"][n]
        ck, _ = schedule(state, n)
        cks[n] = ck
        clamp = lambda v: int(max(m["lo"], min(m["hi"], round(v))))
        plus[n] = clamp(th + ck * delta[n])
        minus[n] = clamp(th - ck * delta[n])
    return plus, minus, cks


def apply_results(state, results):
    """results: list of dicts with wins, losses, draws, delta. Returns the new state (the old one is not modified)."""
    st = json.loads(json.dumps(state))
    games = sum(r["wins"] + r["losses"] + r["draws"] for r in results)
    for n in st["theta"]:
        m = st["meta"][n]
        ck, rk = schedule(state, n)
        step = sum((r["wins"] - r["losses"]) * r["delta"][n] for r in results)
        st["theta"][n] = max(m["lo"], min(m["hi"], state["theta"][n] + rk * ck * step))
    wins, losses = sum(r["wins"] for r in results), sum(r["losses"] for r in results)
    st["round"] += 1
    st["games_done"] += games
    st["history"] = (st["history"] + [dict(round=st["round"], games=games, plus_score=(wins + 0.5 * (games - wins - losses)) / max(1, games))])[-30:]
    return st


# ------------------------------------------------------------------------------------------------ commands
def cmd_init(a):
    meta = engine_params(a.engine)
    st = new_state(meta, a.rounds, a.games_per_round, a.r_end)
    json.dump(st, open(a.out, "w"), indent=1)
    print(f"state: {len(meta)} parameters, {a.rounds} rounds, {st['total_games']} games planned -> {a.out}")


def parse_games(text):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    hits = re.findall(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)", text)
    if not hits:
        return None
    g, w, l, d = (int(x) for x in hits[-1])
    return dict(games=g, wins=w, losses=l, draws=d)


def cmd_play(a):
    st = json.load(open(a.state))
    delta = draw_delta(st, a.shard, a.seed)
    plus, minus, cks = perturbed(st, delta)
    cmd = [a.fastchess]
    for name, vals in (("plus", plus), ("minus", minus)):
        cmd += ["-engine", f"cmd={os.path.abspath(a.engine)}", f"name={name}"] + [f"option.{n}={v}" for n, v in vals.items()]
    cmd += ["-each", "proto=uci", f"tc={a.tc}", f"option.Hash={a.hash}", f"option.UseNNUE=true"]
    if a.net:
        cmd += [f"option.EvalFile={os.path.abspath(a.net)}"]
    cmd += ["-openings", f"file={a.book}", "format=epd", "order=random",
            "-draw", "movenumber=34", "movecount=8", "score=10", "-resign", "movecount=3", "score=600",
            "-rounds", str(a.pairs), "-games", "2", "-repeat", "-concurrency", str(a.concurrency), "-recover",
            "-srand", str(abs(hash((a.seed, st["round"], a.shard))) % (2 ** 31)), "-ratinginterval", "10", "-report", "penta=false"]
    print("shard", a.shard, "round", st["round"] + 1, "| perturbed parameters:", sum(1 for n in plus if plus[n] != minus[n]), "of", len(plus), flush=True)
    log = os.path.splitext(a.out)[0] + ".log"
    with open(log, "w") as f:
        try:
            subprocess.run(["timeout", "-s", "INT", str(int(a.minutes * 60))] + cmd, stdout=f, stderr=subprocess.STDOUT)
        except FileNotFoundError:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    res = parse_games(open(log, errors="ignore").read())
    if res is None:
        sys.exit("no result in the fastchess log " + log)
    out = dict(shard=a.shard, round=st["round"] + 1, delta=delta, plus=plus, minus=minus, ck=cks, **res)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"shard {a.shard}: +{res['wins']} -{res['losses']} ={res['draws']} (plus engine)", flush=True)


def cmd_aggregate(a):
    st = json.load(open(a.state))
    results = [json.load(open(f)) for f in sorted(glob.glob(a.results))]
    results = [r for r in results if r.get("round") == st["round"] + 1 and r["wins"] + r["losses"] + r["draws"] > 0]
    if not results:
        sys.exit("no shard result for this round")
    new = apply_results(st, results)
    w, l, d = (sum(r[k] for r in results) for k in ("wins", "losses", "draws"))
    g = w + l + d
    lines = [f"### SPSA round {new['round']}/{st['rounds']}   ({len(results)} shards, {g} games, plus engine {100 * (w + 0.5 * d) / g:.1f} %, "
             f"{new['games_done']}/{st['total_games']} games in total)", "",
             "| parameter | start | before | after | change | c_k |", "|---|---|---|---|---|---|"]
    for n in st["theta"]:
        ck, _ = schedule(st, n)
        m = st["meta"][n]
        lines.append(f"| {n} | {m['default']} | {st['theta'][n]:.1f} | {new['theta'][n]:.1f} | {new['theta'][n] - st['theta'][n]:+.2f} | {ck:.1f} |")
    done = new["round"] >= st["rounds"]
    if done:
        lines += ["", "**Tuning finished.** Final values (use them as `test_opts` of the sprt workflow):", "", "```",
                  " ".join(f"{n}={int(round(v))}" for n, v in new["theta"].items()), "```"]
    text = "\n".join(lines)
    json.dump(new, open(a.out, "w"), indent=1)
    with open(a.out + ".done", "w") as f:
        f.write("1" if done else "0")
    if a.summary:
        with open(a.summary, "a") as f:
            f.write(text + "\n")
    print(text)


def cmd_simulate(a):
    """Toy problem: each parameter has a hidden best value, being off by its whole range costs `loss` Elo.
    Games are drawn from the Elo difference of the two perturbed settings (40 % draws): checks the update rule and the step sizes."""
    rng = random.Random(a.seed)
    names = [f"P{i}" for i in range(12)]
    meta = {n: dict(default=100, lo=0, hi=200, c=10.0, r=a.r_end) for n in names}
    best = {n: 100 + rng.choice((-1, 1)) * rng.uniform(15, 45) for n in names}
    st = new_state(meta, a.rounds, a.shards * a.pairs * 2, None)

    def elo(vals):
        return -a.loss * sum(((vals[n] - best[n]) / 200.0) ** 2 for n in names) * 25.0

    start = elo({n: st["theta"][n] for n in names})
    print(f"toy problem: {len(names)} parameters, Elo at the start {start:.1f} (the best setting is 0)")
    for rnd in range(a.rounds):
        results = []
        for s in range(a.shards):
            delta = draw_delta(st, s, a.seed)
            plus, minus, _ = perturbed(st, delta)
            diff = elo(plus) - elo(minus)
            pw = 1 / (1 + 10 ** (-diff / 400))
            w = l = d = 0
            for _ in range(a.pairs * 2):
                if rng.random() < 0.4:
                    d += 1
                elif rng.random() < pw:
                    w += 1
                else:
                    l += 1
            results.append(dict(wins=w, losses=l, draws=d, delta=delta))
        st = apply_results(st, results)
        if (rnd + 1) % max(1, a.rounds // 8) == 0 or rnd == a.rounds - 1:
            print(f"round {rnd + 1:3d}/{a.rounds}  games {st['games_done']:6d}  Elo {elo(st['theta']):7.2f}")
    return start, elo(st["theta"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--engine", required=True)
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--games-per-round", type=int, default=1000)
    p.add_argument("--r-end", type=float, default=None)
    p.add_argument("--out", default="state.json")
    p = sub.add_parser("play")
    p.add_argument("--state", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--fastchess", required=True)
    p.add_argument("--net", default="")
    p.add_argument("--book", required=True)
    p.add_argument("--tc", default="5+0.05")
    p.add_argument("--pairs", type=int, default=25)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--hash", type=int, default=16)
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    p = sub.add_parser("aggregate")
    p.add_argument("--state", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--summary", default="")
    p = sub.add_parser("simulate")
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--shards", type=int, default=20)
    p.add_argument("--pairs", type=int, default=25)
    p.add_argument("--r-end", type=float, default=0.002)
    p.add_argument("--loss", type=float, default=3.0, help="scale of the toy problem (about 20 Elo lost at the start)")
    p.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    {"init": cmd_init, "play": cmd_play, "aggregate": cmd_aggregate, "simulate": cmd_simulate}[a.cmd](a)


if __name__ == "__main__":
    main()
