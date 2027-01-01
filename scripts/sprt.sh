#!/usr/bin/env bash
# SPRT of a JORO network against the hand-crafted evaluation (or against another network), with fastchess.
# Used by .github/workflows/sprt.yml, can also be run by hand. Both sides are built from the same source; a second binary is built only if BASE_NNUE_H differs from NNUE_H:
#   test side : EvalFile = NET , UseNNUE true
#   base side : UseNNUE false  (hand-crafted evaluation)     or   EvalFile = BASE_NET , UseNNUE true
# Settings (environment variables, defaults in brackets):
#   NET [nets/net1.nnue] (path or URL)   BASE_NET [] (path or URL, empty = hand-crafted)   SRC [JOROv7.cpp]   NNUE_H [128]
#   BASE_NNUE_H [] (hidden size of BASE_NET, empty = detected from the network)
#   TC [8+0.08]   ELO0 [0]   ELO1 [5]   MODEL [logistic]   MINUTES [330]   HASH [16]   CONCURRENCY [nproc]
#   BOOK_URL [UHO_4060_v4.epd.zip of official-stockfish/books]   FASTCHESS_TAG [v1.8.3-alpha]   FASTCHESS_BIN [] (skip the build)
#   OUT [sprt_out]   TIME_LIMIT [] (overrides MINUTES, e.g. 90s)   ROUNDS [100000]
#   TEST_OPTS [] extra UCI options of the TEST side only, e.g. "RfpMargin=100 FutBase=110" (needs JOROv8.cpp or newer): tests a tuned parameter set
set -euo pipefail

NET="${NET:-nets/net1.nnue}"
BASE_NET="${BASE_NET:-}"
SRC="${SRC:-JOROv7.cpp}"
NNUE_H="${NNUE_H:-128}"
BASE_NNUE_H="${BASE_NNUE_H:-}"
TC="${TC:-8+0.08}"
ELO0="${ELO0:-0}"
ELO1="${ELO1:-5}"
MODEL="${MODEL:-logistic}"
MINUTES="${MINUTES:-330}"
LIMIT="${TIME_LIMIT:-${MINUTES}m}"
HASH="${HASH:-16}"
CONCURRENCY="${CONCURRENCY:-$(nproc)}"
ROUNDS="${ROUNDS:-100000}"
BOOK_URL="${BOOK_URL:-https://raw.githubusercontent.com/official-stockfish/books/master/UHO_4060_v4.epd.zip}"
FASTCHESS_TAG="${FASTCHESS_TAG:-v1.8.3-alpha}"
OUT="${OUT:-sprt_out}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

fetch() {   # fetch SOURCE DEST : URL or file
  if [[ "$1" =~ ^https?:// ]]; then curl -fL --retry 3 -sS -o "$2" "$1"; else cp "$1" "$2"; fi
}

echo "== engine ($SRC, hidden size $NNUE_H)"
build() { g++ -std=c++17 -O3 -march=native -pthread -DNNUE_H="$1" -o "$2" "$SRC"; }   # build HIDDEN_SIZE OUTPUT
build "$NNUE_H" "$OUT/joro"
BASE_BIN="$OUT/joro"

echo "== networks"
fetch "$NET" "$OUT/test.nnue"
printf 'nnue load %s\nquit\n' "$OUT/test.nnue" | "$OUT/joro" | tee "$OUT/load_test.txt"
grep -q "NNUE loaded" "$OUT/load_test.txt" || { echo "the test network cannot be loaded by this build (check nnue_h)"; exit 1; }
TEST_ARGS=()
for kv in ${TEST_OPTS:-}; do TEST_ARGS+=("option.$kv"); done
BASE_ARGS=(option.UseNNUE=false)
BASE_NAME="HCE"
if [[ -n "$BASE_NET" ]]; then
  fetch "$BASE_NET" "$OUT/base.nnue"
  if [[ -z "$BASE_NNUE_H" ]]; then   # a size mismatch is reported as "network hidden size N but ..."
    probe="$(printf 'nnue load %s\nquit\n' "$OUT/base.nnue" | "$OUT/joro" || true)"
    BASE_NNUE_H="$(sed -n 's/.*network hidden size \([0-9][0-9]*\) but.*/\1/p' <<<"$probe" | head -n 1)"
    BASE_NNUE_H="${BASE_NNUE_H:-$NNUE_H}"
  fi
  if [[ "$BASE_NNUE_H" != "$NNUE_H" ]]; then
    echo "== baseline engine (hidden size $BASE_NNUE_H)"
    BASE_BIN="$OUT/joro_base"
    build "$BASE_NNUE_H" "$BASE_BIN"
  fi
  printf 'nnue load %s\nquit\n' "$OUT/base.nnue" | "$BASE_BIN" | tee "$OUT/load_base.txt"
  grep -q "NNUE loaded" "$OUT/load_base.txt" || { echo "the baseline network cannot be loaded by this build (check base_nnue_h)"; exit 1; }
  BASE_ARGS=(option.EvalFile="$OUT/base.nnue" option.UseNNUE=true)
  BASE_NAME="base-net"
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
echo "book: $BOOK ($(wc -l < "$BOOK") positions)"

echo "== match: NNUE vs $BASE_NAME, tc $TC, SPRT [$ELO0, $ELO1] ($MODEL), concurrency $CONCURRENCY, limit $LIMIT"
rc=0
timeout -s INT "$LIMIT" "$FC" \
  -engine cmd="$OUT/joro" name=NNUE option.EvalFile="$OUT/test.nnue" option.UseNNUE=true ${TEST_ARGS[@]+"${TEST_ARGS[@]}"} \
  -engine cmd="$BASE_BIN" name="$BASE_NAME" "${BASE_ARGS[@]}" \
  -each proto=uci tc="$TC" option.Hash="$HASH" \
  -openings file="$BOOK" format=epd order=random \
  -draw movenumber=34 movecount=8 score=10 -resign movecount=3 score=600 \
  -sprt elo0="$ELO0" elo1="$ELO1" alpha=0.05 beta=0.05 model="$MODEL" \
  -rounds "$ROUNDS" -repeat -concurrency "$CONCURRENCY" -recover -srand "${GITHUB_RUN_ID:-1}" \
  -ratinginterval 10 -report penta=true -pgnout file="$OUT/games.pgn" \
  2>&1 | tee "$OUT/sprt.log" || rc=$?
echo "fastchess exit code: $rc (124 = time limit)"

# the last rating report, for the job summary
sed 's/\x1b\[[0-9;]*m//g' "$OUT/sprt.log" > "$OUT/sprt_clean.log"
mapfile -t DASH < <(grep -n "^--------------" "$OUT/sprt_clean.log" | cut -d: -f1 || true)
{
  echo "### SPRT: network vs $BASE_NAME (tc $TC, bounds [$ELO0, $ELO1], $MODEL)"
  echo '```'
  if (( ${#DASH[@]} >= 2 )); then
    sed -n "${DASH[${#DASH[@]}-2]},${DASH[${#DASH[@]}-1]}p" "$OUT/sprt_clean.log"
  else
    echo "no rating report yet (fewer than 10 games were finished)"
  fi
  grep -i -E "sprt.*(accepted|completed)|H0 was|H1 was" "$OUT/sprt_clean.log" | tail -n 2 || true
  echo '```'
  # how the games ended: time forfeits, illegal moves or crashes would make the result meaningless
  echo "Game endings:"
  echo '```'
  grep "^Finished game" "$OUT/sprt_clean.log" | sed -E 's/^[^{]*\{(.*)\}.*$/\1/' | sed -E 's/^(White|Black) /side /' | sort | uniq -c | sort -rn || true
  echo '```'
  BAD=$(grep "^Finished game" "$OUT/sprt_clean.log" | grep -i -c -E "on time|illegal|disconnect|stall|crash|lost connection" || true)
  TOT=$(grep -c "^Finished game" "$OUT/sprt_clean.log" || true)
  echo "Games ended by time forfeit / illegal move / crash: **${BAD:-0}** of ${TOT:-0}"
} | tee "$OUT/summary.md"
[[ -n "${GITHUB_STEP_SUMMARY:-}" ]] && cat "$OUT/summary.md" >> "$GITHUB_STEP_SUMMARY"
true