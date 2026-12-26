#!/usr/bin/env bash
# Quick check of an engine change: the working tree's engine (A) plays a baseline build (B, default: the last commit),
# each in its own process over the engine protocol, colours alternating, games in parallel. About 1-2 minutes; a rough
# signal, not a measurement (run more games, or the character tournament, once the optimisations are in).
#
#   tools/engine_check.sh                         100 games, 100k iterations a move, plain search, 1 thread each
#   tools/engine_check.sh --time 500              equal time a move instead (for speed-ups)
#   tools/engine_check.sh --network frank         with Frank's policy network
#   tools/engine_check.sh --baseline <git ref> --games 80 --iterations 50000 --threads 2
#
# Equal iterations tests changes that make each iteration smarter (tree reuse, better selection); equal time tests
# changes that make iterations faster. The baseline is built once per commit and cached in ~/.cache/uttt-baseline/.
set -euo pipefail
cd "$(dirname "$0")/.."
REF=HEAD GAMES=100 BUDGET=(--iterations 100000) THREADS=1 NETWORK=
while [ $# -gt 0 ]; do
  case "$1" in
    --baseline) REF="$2"; shift 2 ;;
    --games) GAMES="$2"; shift 2 ;;
    --iterations) BUDGET=(--iterations "$2"); shift 2 ;;
    --time) BUDGET=(--time-ms "$2"); shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --network) NETWORK="$2"; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
SHA=$(git rev-parse --short "$REF")
BASE="${XDG_CACHE_HOME:-$HOME/.cache}/uttt-baseline/$SHA"
if [ ! -x "$BASE/uttt-cli" ]; then
  echo "building the baseline engine from $REF ($SHA)..."
  rm -rf "$BASE/src" && mkdir -p "$BASE/src"
  git archive "$SHA" engine | tar -x -C "$BASE/src"
  (cd "$BASE/src/engine" && cargo build --release -q -p uttt-cli --target-dir "$BASE/target")
  cp "$BASE/target/release/uttt-cli" "$BASE/uttt-cli"
fi
echo "building the working tree's engine..."
(cd engine && cargo build --release -q -p uttt-cli)
POLICY=()
[ -n "$NETWORK" ] && POLICY=(--policy "$PWD/data/models/$NETWORK/policyNetwork.uttn")
JOBS=$(( $(nproc) / THREADS )); [ "$JOBS" -lt 1 ] && JOBS=1
echo "A = working tree, B = $REF ($SHA)"
engine/target/release/uttt-cli versus --a engine/target/release/uttt-cli --b "$BASE/uttt-cli" \
  --games "$GAMES" "${BUDGET[@]}" --threads "$THREADS" --jobs "$JOBS" "${POLICY[@]}"
