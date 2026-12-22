#!/usr/bin/env bash
# One command from "nothing" to "networks and a strength report":
#   1. self-play: the engine plays itself and saves games      -> data/selfplay/<name>/
#   2. training: PyTorch trains the policy network (the value network too with --with-value)    -> data/models/<name>/
#   3. evaluation: engine + networks play plain search           -> data/models/<name>/eval.txt
# See TRAINING.md for what each step does and how to read the results.
#
# Usage: tools/pipeline.sh [options]        (tools/pipeline.sh --help)
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: tools/pipeline.sh [options]

  --name NAME          name of this run; data goes to data/selfplay/NAME and models to data/models/NAME
                       (default: run-<date>-<time>). If the data directory already exists the new games are ADDED to it.
  --minutes N          how long to generate games for (default 30)
  --seconds S          search time per move while generating, may be fractional (default 0.4)
  --parallel N         games played at the same time, one thread each (default: number of cores - 2)
  --sampled-plies N    the first N moves of every game are sampled instead of the best move, for variety (default 8)
  --epochs N           most training epochs per network (default 60)
  --lr X               training learning rate (default 0.0005)
  --wd X               weight decay (default 0.3; the networks overfit quickly on small data)
  --with-value         also train and evaluate the value network (off: only the policy network has been shown to help)
  --eval-games N       games per variant against plain search (default 16, 0 to skip the evaluation)
  --eval-seconds S     seconds per move in the evaluation matches (default 1)
  --eval-threads N     threads per engine in the evaluation matches (default 4)
  --skip-generate      train on the data already in data/selfplay/NAME
  --skip-train         only generate (and evaluate nothing)
  --help               this text

Environment: WIN_JAVA_HOME  JDK 22 for Windows when running under WSL (default C:\Program Files\Java\jdk-22)
             UV_PROJECT_ENVIRONMENT  where uv keeps the Python environment (defaults to ~/.cache/uttt-venv on /mnt paths)
USAGE
}

NAME="run-$(date +%Y%m%d-%H%M)"
MINUTES=30
SECONDS_PER_MOVE=0.4
PARALLEL=$(( $(nproc 2>/dev/null || echo 4) - 2 ))
[ "$PARALLEL" -lt 1 ] && PARALLEL=1
SAMPLED=8
EPOCHS=60
LR=0.0005
WD=0.3
WITH_VALUE=0
EVAL_GAMES=16
EVAL_SECONDS=1
EVAL_THREADS=4
SKIP_GENERATE=0
SKIP_TRAIN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --minutes) MINUTES="$2"; shift 2 ;;
    --seconds) SECONDS_PER_MOVE="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --sampled-plies) SAMPLED="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --wd) WD="$2"; shift 2 ;;
    --with-value) WITH_VALUE=1; shift ;;
    --eval-games) EVAL_GAMES="$2"; shift 2 ;;
    --eval-seconds) EVAL_SECONDS="$2"; shift 2 ;;
    --eval-threads) EVAL_THREADS="$2"; shift 2 ;;
    --skip-generate) SKIP_GENERATE=1; shift ;;
    --skip-train) SKIP_TRAIN=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "unknown option $1"; usage; exit 1 ;;
  esac
done

cd "$(dirname "$0")/.."
DATA="data/selfplay/$NAME"
MODELS="data/models/$NAME"
mkdir -p build

# --- running gradle: natively when the JDK is new enough, through Windows when this is WSL with an old Linux JDK -------
java_major() { java -version 2>&1 | sed -n '1s/.*"\([0-9]*\).*/\1/p'; }
gradle() {
  if command -v java >/dev/null 2>&1 && [ "$(java_major)" -ge 22 ] 2>/dev/null; then
    ./gradlew "$@"
  elif command -v cmd.exe >/dev/null 2>&1; then
    # cmd.exe mangles quotes passed from WSL, so the command is written to a batch file and run from there
    local bat="build/_pipeline_gradle.bat"
    local line="" a
    for a in "$@"; do                      # arguments with spaces (--args=...) need their quotes back
      case "$a" in --args=*) line="$line --args=\"${a#--args=}\"" ;; *) line="$line $a" ;; esac
    done
    printf '@echo off\r\nset "JAVA_HOME=%s"\r\ncall gradlew.bat%s\r\n' "${WIN_JAVA_HOME:-C:\\Program Files\\Java\\jdk-22}" "$line" > "$bat"
    cmd.exe /c "$(wslpath -w "$bat")"
  else
    echo "Need JDK 22+ (java -version) or WSL with a Windows JDK 22" >&2; exit 1
  fi
}

# --- python environment ---------------------------------------------------------------------------------------------
if [ -z "${UV_PROJECT_ENVIRONMENT:-}" ] && [[ "$PWD" == /mnt/* ]]; then
  export UV_PROJECT_ENVIRONMENT="$HOME/.cache/uttt-venv"   # a venv on the Windows drive is very slow
fi
command -v uv >/dev/null 2>&1 || export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || { echo "uv is needed to train (https://docs.astral.sh/uv/)" >&2; exit 1; }

echo "=== run '$NAME' ==="

# --- 1. self-play ----------------------------------------------------------------------------------------------------
if [ "$SKIP_GENERATE" -eq 0 ]; then
  FIRST=1
  if [ -d "$DATA" ] && ls "$DATA"/game_*.utg >/dev/null 2>&1; then
    FIRST=$(( $(ls "$DATA" | sed -n 's/^game_\([0-9]*\)\.utg$/\1/p' | sort -n | tail -1) + 1 ))
    echo "adding to the $(ls "$DATA"/game_*.utg | wc -l) games already in $DATA (next game id $FIRST)"
  fi
  echo "--- 1/3 self-play for $MINUTES minutes: $PARALLEL games at a time, ${SECONDS_PER_MOVE}s per move ---"
  # the generator stops starting games after the given minutes and finishes the ones in progress
  gradle selfPlay "--args=$DATA 1000000 $SECONDS_PER_MOVE $PARALLEL $SAMPLED $FIRST $MINUTES" -q
  echo "games now in $DATA: $(ls "$DATA"/game_*.utg 2>/dev/null | wc -l)"
fi

[ "$SKIP_TRAIN" -eq 1 ] && { echo "done (training skipped)"; exit 0; }
ls "$DATA"/game_*.utg >/dev/null 2>&1 || { echo "no games in $DATA" >&2; exit 1; }

# --- 2. training -----------------------------------------------------------------------------------------------------
echo "--- 2/3 training ---"
( cd tools/train && uv run train.py "../../$DATA" "../../$MODELS" --epochs "$EPOCHS" --lr "$LR" --wd "$WD" $([ "$WITH_VALUE" -eq 1 ] && echo --with-value --q-weight 1.0) ) | tee "$MODELS.train.log" || exit 1
mv "$MODELS.train.log" "$MODELS/train.log"

# --- 3. evaluation ---------------------------------------------------------------------------------------------------
if [ "$EVAL_GAMES" -gt 0 ]; then
  echo "--- 3/3 evaluation: $EVAL_GAMES games per variant against plain search, ${EVAL_SECONDS}s per move ---"
  VARIANTS=policy
  [ "$WITH_VALUE" -eq 1 ] && VARIANTS=both,value,policy
  gradle engineMatch "--args=$EVAL_GAMES $EVAL_SECONDS $EVAL_THREADS plain $MODELS/evaluator.zip $VARIANTS" -q 2>&1 | tee "$MODELS/eval.txt"
  echo
  echo "Summary (new engine - plain engine; more wins than losses means the networks help):"
  grep "Result" "$MODELS/eval.txt" || true
fi
echo "=== done. Models: $MODELS  (load $MODELS/evaluator.zip in a Custom player or EngineMatch) ==="
