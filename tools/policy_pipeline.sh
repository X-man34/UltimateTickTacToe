#!/usr/bin/env bash
# Overnight policy-network pipeline (Rust engine): self-play -> train several network shapes -> time-based evaluation.
#
#   tools/policy_pipeline.sh                       about 8 hours on this machine: ~4000 games of 500k iterations a move, 5 variants, 100 eval games each
#   tools/policy_pipeline.sh --hours 4 --name r5   a shorter run with a name of your choice
#   tools/policy_pipeline.sh --smoke               the whole pipeline in a few minutes (checks that everything works)
#   tools/pipeline... --skip-selfplay --name r5    train and evaluate again on the games already in data/selfplay/r5
#
# 1. Self-play: the engine with Frank's policy network (and tree reuse) plays itself, ITERATIONS a move, one thread a game,
#    all cores busy. Games go to data/selfplay/NAME/ (one .utg file each, ~110 KB). No new game starts once the self-play
#    share of the time budget is used, so training and evaluation always get their time.
# 2. Training: the variants below, in parallel, on those games (tools/train/train.py).
# 3. Evaluation: every variant plays Frank at equal time a move (EVAL_MS, one thread each, same machine), 100 games.
#    A bigger network is slower per call, so this measures what matters: strength for the time.
# Results and logs: data/models/NAME/ (pipeline.log, one directory per variant with train.log and policyNetwork.uttn,
# results.txt, command.txt with the exact commands; each variant's train.py adds its own). The console shows one line per stage and progress every few minutes; logs stay around a megabyte.
#
# Nothing is replaced automatically: if a variant beats Frank clearly, copy it into data/models/ and the website yourself.
set -euo pipefail
INVOCATION="$0 $*"
cd "$(dirname "$0")/.."

NAME="policy-$(date +%Y%m%d-%H%M)"
HOURS=8
GAMES=4000
ITERATIONS=500000
EVAL_GAMES=100
EVAL_MS=500
EPOCHS=200
JOBS=$(nproc)
SKIP_SELFPLAY=0
SMOKE=0
# name:conv-channels:hidden-layers (conv 0 = no convolution, a plain MLP)
VARIANTS=("base:16:256" "small:8:128" "wide:32:512" "deep:16:256,256" "mlp:0:512,256")

while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --hours) HOURS="$2"; shift 2 ;;
    --games) GAMES="$2"; shift 2 ;;
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --eval-games) EVAL_GAMES="$2"; shift 2 ;;
    --eval-ms) EVAL_MS="$2"; shift 2 ;;
    --skip-selfplay) SKIP_SELFPLAY=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
if [ "$SMOKE" -eq 1 ]; then
  NAME="smoke-$(date +%H%M%S)" GAMES=32 ITERATIONS=2000 EVAL_GAMES=8 EVAL_MS=100 EPOCHS=3 HOURS=1
fi

DATA="data/selfplay/$NAME"
OUT="data/models/$NAME"
mkdir -p "$OUT"
LOG="$OUT/pipeline.log"
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
git diff --quiet HEAD 2>/dev/null || COMMIT="$COMMIT+changes"
# how this run was made, so any model can be made again (appended: a re-run with --skip-selfplay adds its own lines)
record() { local dir=$1; shift; printf '%s\n' "$*" >> "$dir/command.txt"; }
record "$OUT" "# $(date '+%Y-%m-%d %H:%M'), commit $COMMIT, in $PWD"
record "$OUT" "$INVOCATION"
FRANK="$PWD/data/models/frank/policyNetwork.uttn"
CLI="engine/target/release/uttt-cli"
START=$(date +%s)
# the time budget: evaluation and training get their share first, self-play the rest
EVAL_MIN=$(( ${#VARIANTS[@]} * (EVAL_GAMES * 75 * EVAL_MS / 1000 / JOBS + 60) / 60 + 2 ))
TRAIN_MIN=$(( SMOKE ? 2 : 50 ))
SELFPLAY_MIN=$(( HOURS * 60 - EVAL_MIN - TRAIN_MIN ))

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
elapsed() { local s=$(( $(date +%s) - START )); printf '%d:%02d' $((s / 3600)) $((s / 60 % 60)); }

# Python with PyTorch: $PYTHON, the venv used so far on this machine, or uv
if [ -n "${PYTHON:-}" ]; then PY=("$PYTHON")
elif [ -x "$HOME/.cache/uttt-venv-pypi/bin/python" ]; then PY=("$HOME/.cache/uttt-venv-pypi/bin/python")
else PY=(env UV_PROJECT_ENVIRONMENT="$HOME/.cache/uttt-venv" uv run --no-dev --project "$PWD/tools/train" python); fi

say "=== $NAME: ${HOURS} h budget on $JOBS cores (self-play at most $SELFPLAY_MIN min, training ~$TRAIN_MIN, evaluation ~$EVAL_MIN) ==="
say "building the engine"
(cd engine && cargo build --release -q -p uttt-cli) 2>&1 | tee -a "$LOG"

# --- 1. self-play --------------------------------------------------------------------------------------------------------
if [ "$SKIP_SELFPLAY" -eq 0 ]; then
  say "1/3 self-play: $GAMES games, $ITERATIONS iterations a move with Frank's network -> $DATA"
  # the engine prints ~50 progress lines; all of them go to the log, every 5th to the console
  SELFPLAY=("$CLI" selfplay --out "$DATA" --games "$GAMES" --iterations "$ITERATIONS" --policy "$FRANK" --jobs "$JOBS" --minutes "$SELFPLAY_MIN")
  mkdir -p "$DATA"
  record "$DATA" "# $(date '+%Y-%m-%d %H:%M'), commit $COMMIT, by $INVOCATION"
  record "$DATA" "${SELFPLAY[*]}"
  "${SELFPLAY[@]}" 2>&1 | tee -a "$LOG" | awk 'NR % 5 == 1 || /done:/ { print "    " $0; fflush() }'
  say "self-play finished after $(elapsed): $(ls "$DATA" | grep -c '^game_') games, $(du -sh "$DATA" | cut -f1)"
fi
ls "$DATA"/game_*.utg >/dev/null 2>&1 || { say "no games in $DATA"; exit 1; }

# --- 2. training ---------------------------------------------------------------------------------------------------------
THREADS=$(( JOBS / ${#VARIANTS[@]} )); [ "$THREADS" -lt 1 ] && THREADS=1
say "2/3 training ${#VARIANTS[@]} variants in parallel ($THREADS threads each)"
PIDS=()
for v in "${VARIANTS[@]}"; do
  IFS=: read -r vname conv hidden <<<"$v"
  mkdir -p "$OUT/$vname"
  ( cd tools/train && "${PY[@]}" train.py "../../$DATA" "../../$OUT/$vname" --conv "$conv" --hidden "$hidden" \
      --epochs "$EPOCHS" --lr 0.002 --wd 0.1 --schedule plateau --min-delta 0.0005 --patience 12 --threads "$THREADS" \
      > "../../$OUT/$vname/train.log" 2>&1 ) &
  PIDS+=($!)
done
for i in "${!PIDS[@]}"; do
  IFS=: read -r vname _ _ <<<"${VARIANTS[$i]}"
  if wait "${PIDS[$i]}"; then
    say "  $vname: $(grep -E '^policy:' "$OUT/$vname/train.log" | sed 's/ (uniform.*)//')"
  else
    say "  $vname: TRAINING FAILED, see $OUT/$vname/train.log"; tail -5 "$OUT/$vname/train.log" | tee -a "$LOG"
  fi
done
say "training finished after $(elapsed)"

# --- 3. evaluation -------------------------------------------------------------------------------------------------------
say "3/3 evaluation: each variant against Frank, $EVAL_MS ms a move, 1 thread each, $EVAL_GAMES games"
RESULTS="$OUT/results.txt"
printf '%-7s %-7s %-9s %9s %7s   %s\n' variant conv hidden val-loss top-1 "score against Frank (draws count half)" > "$RESULTS"
for v in "${VARIANTS[@]}"; do
  IFS=: read -r vname conv hidden <<<"$v"
  net="$PWD/$OUT/$vname/policyNetwork.uttn"
  [ -f "$net" ] || { say "  $vname: no network, skipped"; continue; }
  line=$("$CLI" versus --a "$CLI" --b "$CLI" --games "$EVAL_GAMES" --time-ms "$EVAL_MS" --threads 1 --jobs "$JOBS" \
    --a-extra "{\"policy\":\"$net\"}" --b-extra "{\"policy\":\"$FRANK\"}" 2>>"$LOG" | grep '^A:' || echo "A: evaluation failed")
  loss=$(sed -n 's/^policy: validation cross entropy \([0-9.]*\).*/\1/p' "$OUT/$vname/train.log")
  top1=$(sed -n 's/.*top-1 agreement \([0-9.]*\).*/\1/p' "$OUT/$vname/train.log")
  printf '%-7s %-7s %-9s %9s %7s   %s\n' "$vname" "$conv" "$hidden" "${loss:--}" "${top1:--}" "${line#A: }" >> "$RESULTS"
  say "  $vname vs Frank: ${line#A: }"
done
say "=== done after $(elapsed). Results ($RESULTS):"
tee -a "$LOG" < "$RESULTS"
