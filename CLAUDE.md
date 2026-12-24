# CLAUDE.md

Ultimate Tic Tac Toe: a JavaFX desktop game with a multithreaded Monte Carlo Tree Search (MCTS) opponent, optionally guided by Deeplearning4j value/policy networks. Also holds the tooling used to generate training data, train the networks, and benchmark engines.

## Rules

- **When you fix a bug, add a test that fails without the fix and passes with it**, in the same change, so the bug cannot quietly come back. Name the test after the behaviour that was broken and say in a comment what went wrong. If a bug truly cannot be covered by an automated test (for example, it only shows in the JavaFX UI), say so explicitly in your summary instead of skipping it silently.

## Build / run / test

- Needs **JDK 22+** (`sourceCompatibility = '22'`). Check `java -version`; the WSL default may be older.
- Run the game: `./gradlew run` (Windows: `gradlew.bat run`). Main class is `Launcher`, which starts the JavaFX `UltimateTickTackToe` app.
- Tests: `./gradlew test` (JUnit 5). Some ML tests load networks and can be slow.
- Installer: `build-installer.sh` / `build-installer.bat` (jpackage, cannot cross-compile; see README).
- Strength check, the real test of an engine change: `./gradlew engineMatch --args="4 1 4 legacy"` (games, seconds/move, threads, `legacy`|`new`). Plays the current engine against `LegacyMCTSEvaluator`, a frozen snapshot of the pre-fix engine in `src/test/.../benchmark/legacy/`. Colours alternate each game.
- `./gradlew puzzleDebug` prints the search's score for each move in a known position; use it to check score signs.
- **Network workflow now (Rust):** `tools/policy_pipeline.sh` (self-play with Frank through `uttt-cli selfplay`, then five network shapes trained in parallel, then each against Frank at equal time; ~8 h; `--smoke` runs it in under a minute; `--help`). Results in `data/models/<name>/results.txt`. Needs a Python with PyTorch: `$PYTHON`, `~/.cache/uttt-venv-pypi` (PyPI torch, used on this machine because the PyTorch CPU index is unreachable here) or `uv`.
- **Older Java workflow:** `tools/pipeline.sh` (self-play -> PyTorch training of the policy net -> `engineMatch` evaluation, results under `data/models/<name>/`; options with `--help`; re-running with the same `--name` adds games). Human-readable guide: `TRAINING.md`. The steps by hand: `./gradlew selfPlay --args="data/selfplay/run1 360 1 20"` (outDir, games, seconds/move (fractions ok), parallel games, sampled plies, first game id, max minutes), then train in PyTorch: `cd tools/train && UV_PROJECT_ENVIRONMENT=~/.cache/uttt-venv uv run train.py ../../data/selfplay/run1 ../../data/models/run1` (writes `valueNetwork.uttn`, `policyNetwork.uttn`, `evaluator.zip`; the venv lives outside the repo because the repo is on /mnt/c). Check a result with `engineMatch --args="20 1 4 plain <evaluator.zip>"`. `./gradlew inferenceBenchmark` times inference and search speed.
- No native ML dependencies: inference is plain Java (`FastNetwork`), training is the Python project in `tools/train/` (needs `uv`; first run downloads PyTorch, CPU build).

## Layout (`src/main/java/com/hottes/caleb/ultimateticktacktoe/`)

- `BoardState`, `SubBoardState`: game rules and state (the 9x9 board).
- `gameindependant/`: `GameState`/`GameAction` abstractions, `MCTSEvaluator` (the engine, ~1000 lines), `EvaluatorConfiguration` (record; saves/loads as a zip with JSON plus embedded networks), `mcts/NodeData` (per-node stats, proven win/loss).
- `generictree/`: tree and node classes backing MCTS.
- `machinelearning/`: the network pipeline, see "Neural networks" below.
- `ui/`: menu, game screen, player configuration (EASY/MEDIUM/HARD/Custom).
- `Resources.java` (and a second one in `machinelearning/`): constants, images, bundled networks in `src/main/resources/...`.
- Top-level data: `tools/train/` (PyTorch trainer), `data/` (training data, models, game logs; large), `docs/` (generated javadoc), `build/` (gitignored-size build output, several GB).

## MCTS engine conventions (read before changing `MCTSEvaluator`)

- Every node's score is from the view of the player **to move in that node**. Backpropagation negates per level (negamax); a parent negates a child's average before comparing. Scores are win = 1, loss = -1, draw = 0. Sign bugs here were the point of the `fix-mcts` branch.
- Threads share the tree: node stats update under per-node locks, and in-flight paths carry virtual loss. Keep new shared state thread-safe.
- Proven outcomes propagate up the tree (`updateProofFromChildren`) and are weighted by `PROVEN_SCORE_WEIGHT`.
- Rollouts use a take-the-win / block-the-loss heuristic 90% of the time. A policy network adds priors; a value network can replace rollouts.
- Stupidity (the weakness slider, 0-100) is implemented in `mcts/Stupidity.java` (sampling + margin + tactical guard), uncalibrated there. The Rust copy (`engine/uttt-mcts/src/stupidity.rs`) is calibrated: the score against full strength falls about linearly from 50% at 0 to 0% at 100 (`tools/calibrate_stupidity.sh` writes `web/src/lib/stupidity-calibration.json`, which labels the slider), and in a proven-lost position a stupid bot plays like full strength. Changing those constants changes the website characters: re-match their stupidity so their score against themselves at 0 stays the same, then re-run the tournament.
- Judge changes with `engineMatch`, not just unit tests.

## Neural networks

- `BoardEncoder` is the only place a position becomes network input (shape `[n, 9, 3, 3, 4]`; channels: mine / theirs / empty / playable sub board). It describes the board from the point of view of the **player to move**, because the search never inverts its tree states. Training data and inference must both go through it; never build network input anywhere else.
- Value net: one number in [-1, 1] for the player to move, replaces rollouts. Policy net: softmax over the 81 cells, used as search priors. Both are small (`tools/train/uttt_model.py`).
- `SelfPlayGenerator` writes one `game_<id>.utg` per game (raw little-endian, layout in `TrainingData`; git-ignored under `data/selfplay/`). `TrainingData` (Java) and `tools/train/uttt_data.py` read them; the trainer splits train/validation **by game** and shows each position under a random one of the 8 board symmetries. `tools/train/symmetries.json` is Java's symmetry table (`SymmetryGoldenTest` keeps it in sync).
- Networks that ship with the game live in `src/main/resources/.../networks/` (`networks.json` index + evaluator zips, loaded by `BundledNetworks`) and show up in each player's "Opponent" menu next to EASY/MEDIUM/HARD. `bob` = the policy-only net from `data/models/bob` (formerly `run2b`, 2,007 games); `frank` = the policy-only net from `data/models/frank` (2,883 games: `run2` + `run-20261222-1603`, `--lr 0.002 --wd 0.1 --schedule plateau`), 2-0-6 against bob. To add one: train, copy `data/models/<name>/evaluator.zip` there, add a line to the index (a zip carries its own search settings, see `tools/train/uttt_model.py write_evaluator_zip`).
- Inference is `FastNetwork` (plain Java, thread-safe, ~25 us per call): networks are `.uttn` files (format in its javadoc), and `EvaluatorConfiguration` zips hold `evaluatorConfig.json` plus `value.uttn`/`policy.uttn`. `FastNetworkGoldenTest` checks that Java reproduces PyTorch outputs (fixtures from `tools/train/make_golden.py`). `forward` returns a reusable buffer: use only the first `outputSize()` entries.
- `MCTSEvaluator` refuses a network that does not fit the encoding (constructor throws), gives each search thread its own copy of a network, and reports runtime network failures on stderr and in `getNetworkFailures()`.
- Data in `data/series1*` came from the pre-fix engine and old trainers; treat it as obsolete. The old DL4J-zip evaluators and bundled networks were deleted and no longer load.
- CPU only; the networks are far too small for a GPU to matter.

## Rust engine (`engine/`, the web port, see TODO.md "Port to a web app")

- Cargo workspace: `uttt-core` (rules on bitboards, `encode`, symmetries), `uttt-nn` (`.uttn` inference), `uttt-mcts` (lock-free multithreaded search, solver, stupidity), `uttt-cli` (JSON-lines engine protocol + `bench`). `cargo test` in `engine/` runs everything (~15 s; the test profile is optimised). Toolchain: stable Rust via rustup.
- Same conventions as the Java engine (scores from the player to move, negamax, win/draw/loss 1/0/-1, virtual loss, proven outcomes, 90% win/block rollouts, PUCT with `policy_c` 2.5). Differences: no locks (atomics, CAS expansion), nodes hold no board (replayed from the root), a proof found while expanding is passed up (the Java solver does not), a single-threaded search with a seed is reproducible, and the core never reads a clock (stop flag / iteration limit) so it runs in WebAssembly.
- Parity with Java is tested, not assumed: `src/test/resources/golden/rules.json` (written by the Java `RulesGoldenTest`) is replayed by `uttt-core`; the PyTorch golden networks by `uttt-nn`; `uttt-mcts/tests/puzzles.json` (600 win-in-one / win-in-two / lost / defend positions, `cargo run --release -p uttt-mcts --example make_puzzles`) is checked against an independent brute-force solver.
- Website opponents: the characters in `web/src/lib/presets.json` (Pip Beginner ... Nova Master) are defined by an iteration budget (same strength on every device; `maxSeconds` caps slow ones), base network and stupidity. After changing them, re-validate with `engine/target/release/uttt-cli tournament web/src/lib/presets.json --games 20 --out web/src/lib/presets-validation.json` (each character must score >= 60% against the one before it; single-threaded seeded games, so reproducible; ~30 min on 16 cores, mostly Nova).
- Tree reuse: `Search::advance_to(board)` makes a position up to two moves below the root the new root, keeping its subtree (iteration limits count new work); once the node pool is half full the tree is trimmed to the live subtree (`Search::compact`). The protocol session and the browser `Engine` reuse automatically when the next request continues the game with the same settings (`"reuse": false` turns it off; answers say `"reused"`).
- **Judge every engine change with `tools/engine_check.sh`** (about 80 s): the working tree's engine plays the last commit's build (cached in `~/.cache/uttt-baseline/`) over the protocol, 100 games at 100k iterations a move by default; `--time MS` for speed-ups, `--network frank`, `--baseline REF`, `--games N`. A rough signal; the careful measurement and re-matching the characters come after a batch of optimisations. Tree reuse measured 60% ± 6% (plain) and 57% ± 4% (Frank, 20k iterations, 200 games) against no reuse.
- Rust vs Java: `cargo build --release -p uttt-cli`, then `engineMatch --args="4 3 2 rust"` (or `rust:<policy.uttn>`); the binary path defaults to `engine/target/release/uttt-cli`, override with `-Duttt.cli=...`. `uttt-cli bench [s] [threads...]` times the search.

## Gotchas

- Line endings: `.gitattributes` has `* text=auto`; `*.sh` and `gradlew` must stay LF, `*.bat` CRLF. If `git status` ever shows most files modified again, check `git diff --ignore-space-at-eol --stat` before committing.
- `data/` is mostly untracked and large (old logs, `series1*`, `selfplay/`). Avoid grepping or listing it blindly.
- Status of the networks: only the **policy net** helps. `run2` (2,007 self-play games, 107k positions, 0.4 s/move, trained with `--lr 0.0005 --wd 0.3`) beats plain search at 1 s/move, 4 threads: 15 wins, 1 loss, 24 draws in 40 games. The value net (even trained on the search's own value) still loses clearly (3-13 alone, 4-10 with the policy), so the pipeline trains only the policy net unless `--with-value`. Next levers: more data (re-run the pipeline with the same `--name`), a larger or deeper policy net, tuning `POLICY_EXPLORATION_C`.
- README links `MCTS_ANALYSIS.md`, which does not exist in the repo.
- Method names carry historical typos (`preformSearch`, `preformIteration`, `UltimateTickTackToe` vs `UltimateTickTacToe`); match the existing spelling when calling them.
- Branches: `main` is the base; `fix-mcts` is the current work. `implementML` was merged earlier.
