#!/usr/bin/env python3
"""Shared SPRT over several fastchess shards.
  run    : runs fastchess for one shard; publishes its pentanomial counts and stops when the SUM of all shards decides.
  report : merges the result.json files of all shards.
Shards talk through the asset NAMES of a temporary release (one API call reads them all)."""
import argparse, glob, json, math, os, re, signal, subprocess, sys, time

PTNML = re.compile(r"Ptnml\(0-2\): \[(\d+), (\d+), (\d+), (\d+), (\d+)\]")
BAD = re.compile(r"on time|illegal|disconnect|stall|crash|lost connection", re.I)
UPPER, LOWER = math.log(0.95 / 0.05), math.log(0.05 / 0.95)      # alpha = beta = 0.05
MIN_PAIRS = 100

def stats(c, elo0, elo1, model):
    """LLR (GSPRT approximation on game pairs), Elo and its 95 % margin"""
    n = sum(c)
    if n == 0:
        return 0.0, 0.0, float("inf")
    reg = [x or 1e-3 for x in c]
    p = [x / sum(reg) for x in reg]
    pts = [0, .25, .5, .75, 1]
    mean = sum(a * b for a, b in zip(p, pts))
    var = sum(a * (b - mean) ** 2 for a, b in zip(p, pts))
    if model == "normalized":
        k = math.sqrt(2 * var) * math.log(10) / 800
        s0, s1 = 0.5 + elo0 * k, 0.5 + elo1 * k
    else:
        s0, s1 = (1 / (1 + 10 ** (-e / 400)) for e in (elo0, elo1))
    llr = n * (s1 - s0) * (2 * mean - s0 - s1) / (2 * var)
    elo = lambda s: -400 * math.log10(1 / min(max(s, 1e-6), 1 - 1e-6) - 1)
    half = 1.96 * math.sqrt(var / n)
    return llr, elo(mean), (elo(mean + half) - elo(mean - half)) / 2

def decide(c, a):
    if sum(c) < MIN_PAIRS:
        return None
    llr = stats(c, a.elo0, a.elo1, a.model)[0]
    return "H1" if llr >= UPPER else "H0" if llr <= LOWER else None

def add(lists):
    return [sum(v) for v in zip([0] * 5, *lists)]

def line(c, a):
    llr, elo, err = stats(c, a.elo0, a.elo1, a.model)
    return f"pairs {sum(c)}  ptnml {c}  Elo {elo:+.1f} +/- {err:.1f}  LLR {llr:+.2f} ({LOWER:.2f} .. {UPPER:.2f})"

# ------------------------------------------------------------------ sharing
REPO, TAG = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("SPRT_TAG")

def gh(*args):
    return subprocess.run(["gh", *args], capture_output=True, text=True)

def assets():
    r = gh("api", f"repos/{REPO}/releases/tags/{TAG}", "--jq", ".assets[].name")
    return r.stdout.split() if r.returncode == 0 else None

def upload(name):
    with open(name, "w") as f:
        f.write("x\n")
    ok = gh("release", "upload", TAG, name, "--repo", REPO, "--clobber").returncode == 0
    os.remove(name)
    return ok

class Share:
    def __init__(self, shard):
        self.shard, self.name = shard, None

    def publish(self, c):
        name = f"s{self.shard}_" + "_".join(map(str, c)) + ".txt"
        if name != self.name and upload(name):
            if self.name:
                gh("release", "delete-asset", TAG, self.name, "--repo", REPO, "--yes")
            self.name = name

    def read(self, own):
        """(total counts of all shards, decision already taken by some shard)"""
        best, decision = {self.shard: own}, None
        for n in assets() or []:
            m = re.fullmatch(r"s(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)\.txt", n)
            if m and int(m[1]) != self.shard:
                c = [int(x) for x in m.groups()[1:]]
                if sum(c) >= sum(best.get(int(m[1]), [0])):
                    best[int(m[1])] = c
            d = re.fullmatch(r"decision_(H[01])\.txt", n)
            if d:
                decision = d[1]
        return add(best.values()), decision

# ------------------------------------------------------------------ one shard
def counts_from(path):
    try:
        found = PTNML.findall(open(path, errors="replace").read())
    except FileNotFoundError:
        found = []
    return [int(x) for x in found[-1]] if found else [0] * 5

def stop(proc):
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(90)
    except subprocess.TimeoutExpired:
        proc.kill()

def run(a, cmd):
    share = Share(a.shard) if REPO and TAG else None
    interval = a.interval or max(180, 30 * a.shards)    # keeps the shards far below the GitHub API limit
    log = open(a.log, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    end = time.time() + a.minutes * 60
    check = time.time() + interval * (1 + a.shard / max(a.shards, 1))
    decision = None
    while proc.poll() is None:
        time.sleep(2)
        if time.time() >= end:
            print("time limit reached", flush=True)
            stop(proc)
        elif time.time() >= check:
            check = time.time() + interval
            own = counts_from(a.log)
            total = own
            if share:
                share.publish(own)
                total, decision = share.read(own)
            print("all shards: " + line(total, a), flush=True)
            if not decision:
                decision = decide(total, a)
                if decision and share:
                    upload(f"decision_{decision}.txt")
            if decision:
                print(f"decided: {decision} accepted, stopping", flush=True)
                stop(proc)
    own = counts_from(a.log)
    if share:
        share.publish(own)
    games = [l for l in open(a.log, errors="replace") if l.startswith("Finished game")]
    json.dump({"shard": a.shard, "counts": own, "decision": decision, "games": len(games),
               "bad": sum(bool(BAD.search(l)) for l in games)}, open(a.result, "w"))
    print(f"shard {a.shard}: fastchess exit {proc.returncode}, " + line(own, a))
    if not sum(own):
        print("".join(open(a.log, errors="replace").readlines()[-30:]))
        sys.exit("no finished game pair: see the log above")

# ------------------------------------------------------------------ merge
def report(a):
    rows = sorted((json.load(open(f)) for f in glob.glob(f"{a.dir}/**/result.json", recursive=True)), key=lambda r: r["shard"])
    if not rows:
        sys.exit("no shard results found")
    total = add(r["counts"] for r in rows)
    llr, elo, err = stats(total, a.elo0, a.elo1, a.model)
    early = next((r["decision"] for r in rows if r["decision"]), None)
    verdict = early or decide(total, a)
    text = {"H1": f"**PASSED** (H1 accepted: Elo >= {a.elo1:g} is supported)",
            "H0": f"**FAILED** (H0 accepted: the change does not reach Elo {a.elo1:g})",
            None: "**NOT DECIDED** (run again with more minutes or shards)"}[verdict]
    n = sum(total)
    points = sum(x * i / 2 for i, x in enumerate(total))
    print(f"### SPRT [{a.elo0:g}, {a.elo1:g}] ({a.model}), {len(rows)} shard(s)\n\n{text}\n")
    print(f"| Games | Score | Elo | LLR |\n|---|---|---|---|\n| {2 * n} | {100 * points / max(2 * n, 1):.2f}% | {elo:+.1f} ± {err:.1f} | {llr:+.2f} ({LOWER:.2f} .. {UPPER:.2f}) |\n")
    print(f"Ptnml(0-2): {total}\n")
    print(f"Games ended by time forfeit / illegal move / crash: **{sum(r['bad'] for r in rows)}** of {sum(r['games'] for r in rows)}")

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["run", "report"])
ap.add_argument("--elo0", type=float, default=0)
ap.add_argument("--elo1", type=float, default=5)
ap.add_argument("--model", default="logistic", choices=["logistic", "normalized"])
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--shards", type=int, default=1)
ap.add_argument("--minutes", type=float, default=330)
ap.add_argument("--interval", type=float, default=0)
ap.add_argument("--log", default="sprt.log")
ap.add_argument("--result", default="result.json")
ap.add_argument("--dir", default="results")
argv = sys.argv[1:]
cmd = argv[argv.index("--") + 1:] if "--" in argv else []
a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
run(a, cmd) if a.mode == "run" else report(a)
