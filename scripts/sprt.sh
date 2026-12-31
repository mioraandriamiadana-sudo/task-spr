#!/usr/bin/env bash
# One SPRT shard of JORO with fastchess. Used by .github/workflows/sprt.yml, can also be run by hand (one shard).
# The test side is SRC + NET, the base side is BASE_SRC + BASE_NET (so two engine versions OR two networks can be compared).
# Settings (environment variables, defaults in brackets):
#   SRC [JOROv7.cpp]   BASE_SRC [] (empty = same as SRC)   NNUE_H [256]   BASE_NNUE_H [] (empty = same as NNUE_H)
#   NET [nets/net7.nnue] (path or URL)   BASE_NET [] (empty = NET if BASE_SRC differs, else hand-crafted evaluation)
#   TC [8+0.08]   ELO0 [0]   ELO1 [5]   MODEL [logistic]   MINUTES [330]   HASH [16]   CONCURRENCY [nproc]
#   SHARD [0]   SHARDS [1]   SPRT_TAG [] (release the shards share their counts in; empty = no sharing)
#   BOOK_URL [UHO_4060_v4.epd.zip]   FASTCHESS_TAG [v1.8.3-alpha]   FASTCHESS_BIN [] (skip the build)
#   OUT [sprt_out]   ROUNDS [100000]   TEST_OPTS [] extra UCI options of the TEST side, e.g. "RfpMargin=100"
set -euo pipefail

SRC="${SRC:-JOROv7.cpp}"
BASE_SRC="${BASE_SRC:-$SRC}"
NNUE_H="${NNUE_H:-256}"
BASE_NNUE_H="${BASE_NNUE_H:-$NNUE_H}"
NET="${NET:-nets/net7.nnue}"
BASE_NET="${BASE_NET:-}"
if [[ -z "$BASE_NET" ]] && ! cmp -s "$SRC" "$BASE_SRC"; then BASE_NET="$NET"; fi
TC="${TC:-8+0.08}"
ELO0="${ELO0:-0}"
ELO1="${ELO1:-5}"
MODEL="${MODEL:-logistic}"
MINUTES="${MINUTES:-330}"
HASH="${HASH:-16}"
CONCURRENCY="${CONCURRENCY:-$(nproc)}"
ROUNDS="${ROUNDS:-100000}"
SHARD="${SHARD:-0}"
SHARDS="${SHARDS:-1}"
BOOK_URL="${BOOK_URL:-https://raw.githubusercontent.com/official-stockfish/books/master/UHO_4060_v4.epd.zip}"
FASTCHESS_TAG="${FASTCHESS_TAG:-v1.8.3-alpha}"
OUT="${OUT:-sprt_out}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

fetch() {   # fetch SOURCE DEST : URL or file
  if [[ "$1" =~ ^https?:// ]]; then curl -fL --retry 3 -sS -o "$2" "$1"; else cp "$1" "$2"; fi
}
build() { g++ -std=c++17 -O3 -march=native -pthread -DNNUE_H="$2" -o "$3" "$1"; }   # SOURCE HIDDEN_SIZE OUTPUT
loads() {   # ENGINE NETWORK
  printf 'nnue load %s\nquit\n' "$2" | "$1" > "$OUT/load.txt" || true
  grep -q "NNUE loaded" "$OUT/load.txt" || { cat "$OUT/load.txt"; echo "$1 cannot load $2 (check nnue_h)"; exit 1; }
}

echo "== test engine $SRC (hidden $NNUE_H), base engine $BASE_SRC (hidden $BASE_NNUE_H)"
build "$SRC" "$NNUE_H" "$OUT/joro"
BASE_BIN="$OUT/joro"
if ! cmp -s "$SRC" "$BASE_SRC" || [[ "$BASE_NNUE_H" != "$NNUE_H" ]]; then
  BASE_BIN="$OUT/joro_base"
  build "$BASE_SRC" "$BASE_NNUE_H" "$BASE_BIN"
fi

echo "== networks: test $NET, base ${BASE_NET:-hand-crafted evaluation}"
fetch "$NET" "$OUT/test.nnue"
loads "$OUT/joro" "$OUT/test.nnue"
TEST_ARGS=()
for kv in ${TEST_OPTS:-}; do TEST_ARGS+=("option.$kv"); done
BASE_ARGS=(option.UseNNUE=false)
if [[ -n "$BASE_NET" ]]; then
  fetch "$BASE_NET" "$OUT/base.nnue"
  loads "$BASE_BIN" "$OUT/base.nnue"
  BASE_ARGS=(option.EvalFile="$OUT/base.nnue" option.UseNNUE=true)
  if [[ "$BASE_BIN" == "$OUT/joro" && -z "${TEST_OPTS:-}" ]] && cmp -s "$OUT/test.nnue" "$OUT/base.nnue"; then
    echo "ERROR: both sides are the same engine with the same network: set base_source or base_net"
    exit 1
  fi
fi

echo "== fastchess $FASTCHESS_TAG"
if [[ -n "${FASTCHESS_BIN:-}" ]]; then
  FC="$FASTCHESS_BIN"
else
  git clone -q --depth 1 --branch "$FASTCHESS_TAG" https://github.com/Disservin/fastchess "$OUT/fastchess_src"
  make -C "$OUT/fastchess_src" -j"$(nproc)" >/dev/null
  FC="$OUT/fastchess_src/fastchess"
fi
"$FC" --version | head -1

echo "== opening book"
curl -fL --retry 3 -sS -o "$OUT/book.zip" "$BOOK_URL"
unzip -o -q "$OUT/book.zip" -d "$OUT"
BOOK="$(ls "$OUT"/*.epd | head -1)"

SEED=$(( ${GITHUB_RUN_ID:-1} * 100 + SHARD ))       # every shard plays other openings
echo "== shard $SHARD of $SHARDS: tc $TC, SPRT [$ELO0, $ELO1] ($MODEL), concurrency $CONCURRENCY, $MINUTES min, seed $SEED"
python3 -u "$HERE/sprt_share.py" run --elo0 "$ELO0" --elo1 "$ELO1" --model "$MODEL" --minutes "$MINUTES" \
  --shard "$SHARD" --shards "$SHARDS" --log "$OUT/sprt.log" --result "$OUT/result.json" -- \
  "$FC" \
  -engine cmd="$OUT/joro" name=NEW option.EvalFile="$OUT/test.nnue" option.UseNNUE=true ${TEST_ARGS[@]+"${TEST_ARGS[@]}"} \
  -engine cmd="$BASE_BIN" name=BASE "${BASE_ARGS[@]}" \
  -each proto=uci tc="$TC" option.Hash="$HASH" \
  -openings file="$BOOK" format=epd order=random \
  -draw movenumber=34 movecount=8 score=10 -resign movecount=3 score=600 \
  -rounds "$ROUNDS" -repeat -concurrency "$CONCURRENCY" -recover -srand "$SEED" \
  -ratinginterval 10 -report penta=true -pgnout file="$OUT/games.pgn"
