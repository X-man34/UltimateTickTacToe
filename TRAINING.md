# Training the neural networks

How the engine's networks are made, how to run the pipeline, how to read what it produces, and how to put a better network
into the game. (CLAUDE.md has the short version; `engine/FORMATS.md` the file formats.)

## The idea in two minutes

The engine plays by **Monte Carlo Tree Search**: it tries many lines of play and keeps statistics on which move works out
best. A **policy network** makes it smarter: for every position it says which moves look promising (a probability for each of
the 81 cells), so the search looks at those first. A value network (a guess of who is winning, instead of playing quick random
games to the end) exists too, but has never beaten plain playouts; the pipeline trains only policy networks.

The best policy network is **eugene** (trained on the 4,000 games of the first overnight run); it guides Nova. **frank** (2,883
games) guides Frank and generates the self-play data; **bob**, the oldest, guides Ada. Eugene is a different kind of network,
a *route* policy (see "Route networks" below); bob and frank look at the board as a picture.

The loop that improves a network:

```
 1. SELF-PLAY               2. TRAINING                     3. EVALUATION
 the engine with frank  ->  PyTorch learns to predict  ->  each new network plays frank,
 plays itself and saves     where the search spent its      same time a move, same machine
 every position             effort, in several shapes
 data/selfplay/<name>/      data/models/<name>/<variant>/   data/models/<name>/results.txt
```

1. **Self-play** (`uttt-cli selfplay`, Rust). For every position it saves: the position, how the search spread its visits over
   the moves (what the policy network learns to predict), how the game ended, and what the search thought of the position.
   The first 8 moves of each game are drawn in proportion to the visits, so games differ. The search uses frank, so the data
   comes from a stronger player than the network was trained on: that is how each round can improve on the last.
2. **Training** (`tools/train/train.py`, PyTorch). 15% of the *games* are held back to check the network on positions it has
   not seen; every position is shown in a random one of the 8 board symmetries. The best epoch is kept.
3. **Evaluation** (`uttt-cli versus`). Each new network plays frank, both with the same engine, the same think time a move
   and one thread each. A bigger network is slower per call, so equal *time* measures what counts: strength for the time.

## Running it

```
tools/policy_pipeline.sh --smoke                     # the whole pipeline in under a minute: check that everything works
nohup tools/policy_pipeline.sh --name overnight1 > overnight1.out 2>&1 &   # the real run, about 8 hours
tail -f overnight1.out                               # watch it (Ctrl+C stops watching, not the run)
tools/policy_pipeline.sh --name overnight1 --skip-selfplay   # train and evaluate again on the same games
tools/policy_pipeline.sh --help                      # all options
```

Defaults (tuned for this 16-core machine and an 8 hour night):

| Setting | Default | Meaning |
|---|---|---|
| `--hours` | 8 | the time budget; self-play gets what training (~50 min) and evaluation (~25 min) leave |
| `--games` | 4000 | self-play games (fewer if the time runs out first; a game in progress is always finished) |
| `--iterations` | 500000 | search per self-play move (5x what quick engine checks use; 16 games of half that took 78 s) |
| `--eval-games` | 100 | games per variant against frank |
| `--eval-ms` | 500 | time a move in the evaluation |

The variants trained (edit `VARIANTS` at the top of the script to change them):

| Name | Convolution channels | Hidden layers | Notes |
|---|---|---|---|
| `base` | 16 | 256 | frank's shape, retrained on the new data |
| `small` | 8 | 128 | a quarter of the weights: faster calls, less capacity |
| `wide` | 32 | 512 | four times the weights: more capacity, slower calls |
| `deep` | 16 | 256, 256 | one more hidden layer |
| `mlp` | none | 512, 256 | no convolution: the 324 inputs go straight into dense layers |

All use the training settings that won the earlier sweep: learning rate 0.002, weight decay 0.1, halving the learning rate when
the validation loss stalls, stopping after 12 epochs without improvement.

Python: the script uses `$PYTHON` if set, else `~/.cache/uttt-venv-pypi/bin/python` (PyPI PyTorch; on this machine the
PyTorch CPU index is unreachable), else `uv run` with `tools/train`'s project. Self-play needs no Python.

Provenance: every directory the pipeline or a trainer writes gets a `command.txt` with the exact command, the commit (marked
`+changes` if the working tree differed) and the time, so any model can be made again.

Data: a game of ~70 positions is about 110 KB; 4000 games are about 450 MB (git-ignored under `data/selfplay/`). Logs stay small:
`pipeline.log` plus one `train.log` per variant, a few hundred lines each.

What the first real run (`overnight1`) found: none of the five shapes separated from Frank (46 to 52%), so a bigger or
different network of this kind is not the lever. The route network below, trained on the same games, was.

## Route networks (Eugene)

A route policy does not read the board as a picture. For every legal move it computes 96 features that a player would look at:
lines and threats in the board the move is played in (its *source*) and in the board it sends the opponent to (its
*destination*, possibly a closed board, which means a free choice), immediate wins and blocks, open boards, possible returns.
One small network scores every move from its features (Eugene: hidden layers of 32 and 16), and a softmax over the legal moves
gives the policy. Rotating or mirroring the board gives the same features, so the network needs no symmetry augmentation and
has few weights (Eugene's file is 15 KB, Frank's 1.4 MB). Optional rounds of message passing between the nine boards
(`--rounds 1` to `4`) let it look further; Eugene uses none.

```
cd tools/train
$PYTHON train_route.py ../../data/selfplay/overnight1 ../../data/models/<name> --threads 8     # Eugene's shape is the default
$PYTHON policy_match.py ../../data/models/<name>/policyNetwork.uttn ../../data/models/<name>/matches --blocks 3
```

- The features are computed by the Rust code (`engine/uttt-nn/src/route/features.rs`); the trainer gets them through a pipe
  (`engine/uttt-nn/examples/policy_data.rs`), so training and the engine cannot disagree. After training, `train_route.py`
  checks that Rust predicts what PyTorch does.
- `policy_match.py` plays 100-game blocks against Frank at the overnight time control (0.5 s a move, one thread), with fresh
  seeds per block; `--prior-delay` and `--policy-c` try search settings for the candidate only.
- Results: 69%, 66% and 60.5% against Frank. The 69% belongs to the checkpoint that was picked as the best, so it flatters;
  the two fresh blocks are the honest measure.
- Eugene's exact training options were not recorded; `train_route.py` now writes them to `command.txt` in its output directory.
- Format: `.uttn` version 2 (`engine/FORMATS.md`). Only the Rust engine and the website load it, not the Java app.

## Reading the results

`data/models/<name>/results.txt`, one line per variant:

```
variant conv    hidden     val-loss   top-1   score against Frank (draws count half)
base    16      256          1.7700   0.445   31 wins, 18 losses, 51 draws: 56% ± 6% (95%) -> A is stronger
```

- **val-loss**: the validation cross entropy, how surprised the network is by where the search spent its effort on positions
  it never saw. Lower is better; `train.log` also prints what uniform guessing over the playable cells would score. Only compare
  losses of networks trained on the **same** games.
- **top-1**: how often the network's favourite move is the search's most visited one.
- **score against Frank**: what counts. Above 50% with the whole ± range above 50% ("A is stronger") means the variant beats
  frank at equal time; "no clear difference" means more games are needed (100 games give about ± 6%).

A lower loss usually, but not always, means a stronger player: a big network that predicts better can still lose at equal
time because each call is slower. Trust the games.

## Putting a better network into the game

When a variant clearly beats frank:

1. **Confirm** with more games and another think time, e.g.
   `engine/target/release/uttt-cli versus --a engine/target/release/uttt-cli --b engine/target/release/uttt-cli --games 200 --time-ms 1000 --a-extra '{"policy":"<new>.uttn"}' --b-extra '{"policy":"data/models/frank/policyNetwork.uttn"}'`.
2. **Name it** and keep it: `data/models/<newname>/policyNetwork.uttn` (plus its `train.log` and `results.txt`).
3. **Website:** add it to `web/public/networks/networks.json` (the build copies `data/models/<name>/policyNetwork.uttn`), give
   it a search method in the opponent maker (`BASES` in `web/src/lib/opponents.ts`) and, if it replaces frank, point the
   characters that use frank (Frank, Nova) at it in `web/src/lib/presets.json`.
   For a route network also set the character's search settings (Nova uses `policyC` 3.5, `rolloutHeuristic` 0.75,
   `growingExploration` 1.0, `maxNodes` 8M in `presets.json`).
4. **Re-tune and re-check:** revisit the prior delay (`prior_delay` in `engine/uttt-mcts/src/search.rs`, see TODO.md), then
   re-match the characters so their difficulty stays where it is (TODO.md, "Stronger and faster engine") and re-run
   `uttt-cli tournament web/src/lib/presets.json --pairs all`.
5. **Java desktop app** (while it exists): it loads networks from evaluator zips in
   `src/main/resources/.../networks/` (`tools/train/uttt_model.py write_evaluator_zip` makes one).
6. **Next round:** self-play with the new network (`--policy` in `uttt-cli selfplay`; the pipeline uses frank, change `FRANK`
   at its top) and repeat.

## Where things live

| What | Where |
|---|---|
| Self-play | `engine/uttt-cli/src/selfplay.rs` (`uttt-cli selfplay --help`) |
| The pipeline | `tools/policy_pipeline.sh` |
| Formats: network input, `.uttn`, `.utg` | `engine/FORMATS.md` |
| Network model and training | `tools/train/uttt_model.py`, `tools/train/train.py`, `tools/train/uttt_data.py` |
| Route networks (Eugene) | `tools/train/train_route.py`, `route_model.py`, `policy_match.py`; `engine/uttt-nn/src/route/` |
| Inference in the engine | `engine/uttt-nn/` |
| Matches between engines or settings | `uttt-cli versus`, `tools/engine_check.sh`, `uttt-cli tournament` |

## Rules worth knowing

- Networks always see the board **from the point of view of the player to move**. Build network input only with the encoder
  (`uttt-core`'s `encode`, Java `BoardEncoder`).
- Rust, Java and Python must agree on the symmetries and the weight layout; the golden tests fail if they drift
  (`engine/FORMATS.md` lists them). If you change how networks are exported, re-run `tools/train/make_golden.py`.
- Split training data by game, never by position.

## The older Java pipeline

`tools/pipeline.sh` does the same loop with the Java engine (plain-search self-play through `./gradlew selfPlay`, Java
`EngineMatch` evaluation). It needs a working Gradle build and is superseded by `tools/policy_pipeline.sh`; it goes when the
Java app is retired.
