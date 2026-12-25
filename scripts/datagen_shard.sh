#!/usr/bin/env bash
# One data-generation shard for JORO (used by .github/workflows/datagen.yml, can also be run by hand).
#   build  ->  datagen on all cores for a time limit  ->  clean  ->  split into <=800 MB chunks  ->  zstd
# Every setting is an environment variable (defaults in brackets):
#   SRC [JOROv7.cpp]  NNUE_H [128]  NODES [5000]  MINUTES [300] (or TIME_LIMIT, e.g. 20s)  RANDPLY [8]  HASH [16] (MB per thread)
#   SEED_BASE [run number * 1000 + 1] + SHARD [0] = seed (or give SEED directly)   THREADS [nproc]
#   NET [] network that labels the positions AND plays the games (path or URL; empty = hand-crafted evaluation)
#   HCE [0] percent of the hand-crafted evaluation mixed into the network's evaluation (0-100; needs NET and JOROv9)
#   PREFIX [jorodata], OUT [out]
#   BOOK [] opening file (one FEN per line), BOOKPCT [50] percent of games from it, BOOKPLY [4] random plies after it
#   EXACTPCT [10] percent of games from the book's ' exact' positions (middlegame tactics)
#   EXACTPLIES [8] first plies of those games searched with EXACTNODES [100000] nodes (0 = off)
set -euo pipefail

SRC="${SRC:-JOROv7.cpp}"
NNUE_H="${NNUE_H:-128}"
NODES="${NODES:-5000}"
MINUTES="${MINUTES:-300}"
LIMIT="${TIME_LIMIT:-${MINUTES}m}"
RANDPLY="${RANDPLY:-8}"
HASH="${HASH:-16}"
SEED_BASE="${SEED_BASE:-$(( ${GITHUB_RUN_NUMBER:-0} * 1000 + 1 ))}"   # a new run must not repeat the seeds of an older one
SEED="${SEED:-$(( SEED_BASE + ${SHARD:-0} ))}"
THREADS="${THREADS:-$(nproc)}"
NET="${NET:-}"
HCE="${HCE:-0}"
PREFIX="${PREFIX:-jorodata}"
OUT="${OUT:-out}"
BOOK="${BOOK:-}"
BOOKPCT="${BOOKPCT:-50}"
BOOKPLY="${BOOKPLY:-4}"
EXACTPCT="${EXACTPCT:-10}"
EXACTPLIES="${EXACTPLIES:-8}"
EXACTNODES="${EXACTNODES:-100000}"

[[ "$HCE" =~ ^[0-9]+$ ]] && (( 10#$HCE <= 100 )) || { echo "HCE must be a whole number from 0 to 100 (got '$HCE')"; exit 1; }
HCE=$(( 10#$HCE ))
if (( HCE > 0 )) && [[ -z "$NET" ]]; then echo "HCE=$HCE mixes into a network: set NET (or HCE=0)"; exit 1; fi

echo "== build $SRC (hidden size $NNUE_H)"
g++ -std=c++17 -O3 -march=native -pthread -DNNUE_H="$NNUE_H" -o joro "$SRC"
printf 'bench 9\nquit\n' | ./joro | tail -1

EVAL_ARGS=()
if [[ -n "$NET" ]]; then
  if [[ "$NET" =~ ^https?:// ]]; then
    curl -fL --retry 3 -sS -o net.nnue "$NET"
    NETFILE=net.nnue
  else
    [[ -f "$NET" ]] || { echo "network file '$NET' not found"; exit 1; }
    NETFILE="$NET"
  fi
  printf 'nnue load %s\nquit\n' "$NETFILE" | ./joro | tee net_load.txt
  grep -q "NNUE loaded" net_load.txt || { echo "this build cannot load the network (check nnue_h)"; exit 1; }
  EVAL_ARGS=(evalfile "$NETFILE")
  if (( HCE > 0 )); then EVAL_ARGS+=(hce "$HCE"); fi
fi

BOOK_ARGS=()
if [[ -n "$BOOK" ]]; then
  [[ -f "$BOOK" ]] || { echo "opening book '$BOOK' not found"; exit 1; }
  BOOK_ARGS=(book "$BOOK" bookpct "$BOOKPCT" bookply "$BOOKPLY" exactpct "$EXACTPCT" exactplies "$EXACTPLIES" exactnodes "$EXACTNODES")
fi

echo "== datagen: seed $SEED, $THREADS thread(s), $NODES nodes/move, HCE $HCE %, limit $LIMIT"
rm -f data.*.txt datagen.log
rc=0
timeout "$LIMIT" ./joro datagen games 1000000000 nodes "$NODES" threads "$THREADS" seed "$SEED" \
    out data randply "$RANDPLY" hash "$HASH" ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"} ${BOOK_ARGS[@]+"${BOOK_ARGS[@]}"} > datagen.log 2>&1 || rc=$?
tail -n 3 datagen.log
# 124 = stopped by the time limit (normal), 143 = SIGTERM
if [[ $rc -ne 0 && $rc -ne 124 && $rc -ne 143 ]]; then echo "datagen failed (exit $rc)"; exit "$rc"; fi

echo "== clean up and compress"
for f in data.*.txt; do [[ -f "$f" ]] && sed -i '$ d' "$f"; done   # the kill may have cut the last line of each file
cat data.*.txt > all.txt
rm -f data.*.txt
if [[ ! -s all.txt ]]; then echo "no positions were generated"; exit 1; fi
mkdir -p "$OUT"
awk -F' \\| ' '{ c[$3]++; n++ } END { printf "positions %d  white %.1f%%  draw %.1f%%  black %.1f%%\n", n, 100*c["1.0"]/n, 100*c["0.5"]/n, 100*c["0.0"]/n }' all.txt \
  | tee "$OUT/${PREFIX}_s${SEED}.stats"
echo "labels: ${NET:-hand-crafted evaluation}, HCE mix $HCE %, nodes $NODES, randply $RANDPLY, book ${BOOK:-none} (openings $BOOKPCT %, exact $EXACTPCT %, first $EXACTPLIES plies at $EXACTNODES nodes)" | tee -a "$OUT/${PREFIX}_s${SEED}.stats"
split -C 800M -d -a 3 --additional-suffix=.txt all.txt "$OUT/${PREFIX}_s${SEED}_"
rm -f all.txt
if ! command -v zstd >/dev/null; then
  if command -v sudo >/dev/null; then sudo apt-get install -y zstd >/dev/null; else apt-get install -y zstd >/dev/null; fi
fi
zstd -T0 -6 -q --rm "$OUT/${PREFIX}_s${SEED}_"[0-9][0-9][0-9].txt
ls -l "$OUT"
