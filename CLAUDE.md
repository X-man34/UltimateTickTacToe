# CLAUDE.md

Ultimate Tic Tac Toe: a JavaFX desktop game with a multithreaded Monte Carlo Tree Search (MCTS) opponent, optionally guided by Deeplearning4j value/policy networks. Also holds the tooling used to generate training data, train the networks, and benchmark engines.

## Build / run / test

- Needs **JDK 22+** (`sourceCompatibility = '22'`). Check `java -version`; the WSL default may be older.
- Run the game: `./gradlew run` (Windows: `gradlew.bat run`). Main class is `Launcher`, which starts the JavaFX `UltimateTickTackToe` app.
- Tests: `./gradlew test` (JUnit 5). Some ML tests load networks and can be slow.
- Installer: `build-installer.sh` / `build-installer.bat` (jpackage, cannot cross-compile; see README).
- Strength check, the real test of an engine change: `./gradlew engineMatch --args="4 1 4 legacy"` (games, seconds/move, threads, `legacy`|`new`). Plays the current engine against `LegacyMCTSEvaluator`, a frozen snapshot of the pre-fix engine in `src/test/.../benchmark/legacy/`. Colours alternate each game.
- `./gradlew puzzleDebug` prints the search's score for each move in a known position; use it to check score signs.
- `build.gradle` pins nd4j/javacpp natives to the host platform (`-PjavacppPlatform=...` to override). Don't switch to `nd4j-native-platform`; it pulls ~1.2 GB of binaries.

## Layout (`src/main/java/com/hottes/caleb/ultimateticktacktoe/`)

- `BoardState`, `SubBoardState`: game rules and state (the 9x9 board).
- `gameindependant/`: `GameState`/`GameAction` abstractions, `MCTSEvaluator` (the engine, ~1000 lines), `EvaluatorConfiguration` (record; saves/loads as a zip with JSON plus embedded networks), `mcts/NodeData` (per-node stats, proven win/loss).
- `generictree/`: tree and node classes backing MCTS.
- `machinelearning/`: training data creation, value/policy network trainers, benchmarker, simulation helpers. Mostly standalone `main` programs.
- `ui/`: menu, game screen, player configuration (EASY/MEDIUM/HARD/Custom).
- `Resources.java` (and a second one in `machinelearning/`): constants, images, bundled networks in `src/main/resources/...`.
- Top-level data: `evaluators/` (prebuilt configs), `data/` (training data, models, game logs; large), `docs/` (generated javadoc), `build/` (gitignored-size build output, several GB).

## MCTS engine conventions (read before changing `MCTSEvaluator`)

- Every node's score is from the view of the player **to move in that node**. Backpropagation negates per level (negamax); a parent negates a child's average before comparing. Scores are win = 1, loss = -1, draw = 0. Sign bugs here were the point of the `fix-mcts` branch.
- Threads share the tree: node stats update under per-node locks, and in-flight paths carry virtual loss. Keep new shared state thread-safe.
- Proven outcomes propagate up the tree (`updateProofFromChildren`) and are weighted by `PROVEN_SCORE_WEIGHT`.
- Rollouts use a take-the-win / block-the-loss heuristic 90% of the time. A policy network adds priors; a value network can replace rollouts.
- Judge changes with `engineMatch`, not just unit tests.

## Gotchas

- Working tree line endings: `git status` shows nearly every tracked file as modified, but the diff is whitespace/CRLF-only (`git diff --ignore-space-at-eol --stat` is empty). Don't commit that noise; fix the autocrlf/`.gitattributes` situation first. `*.sh` and `gradlew` must stay LF, `*.bat` CRLF.
- `data/` has ~2000 tracked files (logs, training data). Avoid grepping or listing it blindly.
- README links `MCTS_ANALYSIS.md`, which does not exist in the repo.
- Method names carry historical typos (`preformSearch`, `preformIteration`, `UltimateTickTackToe` vs `UltimateTickTacToe`); match the existing spelling when calling them.
- Branches: `main` is the base; `fix-mcts` is the current work. `implementML` was merged earlier.
