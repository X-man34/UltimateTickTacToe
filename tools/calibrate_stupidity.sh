#!/usr/bin/env bash
# Measures what the stupidity slider means: a plain-search bot (20k iterations a move) at stupidity 0, 10, ... 100 plays the
# same bot at 0, GAMES games per level (default 160, colours alternate, draws count half). Writes
# web/src/lib/stupidity-calibration.json, which the opponent maker uses to label the slider ("about N% against full
# strength"). About 4 minutes on 16 cores.
#
# The constants being calibrated are at the top of engine/uttt-mcts/src/stupidity.rs. After changing them, also check that
# the characters keep their strength (see CLAUDE.md, "Website opponents").
set -euo pipefail
cd "$(dirname "$0")/.."
GAMES=${1:-160}
(cd engine && cargo build -q --release -p uttt-cli)
engine/target/release/uttt-cli tournament tools/calibration/stupidity-sweep.json --against full --games "$GAMES" \
  --out web/src/lib/stupidity-calibration.json
