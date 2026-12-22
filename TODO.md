# TODO

## Calibrate the stupidity slider

**Where we are.** A bot's stupidity (0 to 100) is implemented in `gameindependant/mcts/Stupidity.java`: the bot draws its
move from the search results with a temperature and a margin that both grow with the slider; up to 75 it always plays a
proven win and never a proven loss; above 75 it also plays plain random moves (up to 60% of the moves at 100). All the
constants (`MAX_MARGIN`, `MIN/MAX_TEMPERATURE`, `GUARD_LIMIT`, `MAX_RANDOM_MOVE_CHANCE`, `MIN_VISIT_SHARE`) are educated
guesses. Nothing says what "stupidity 40" means in playing strength, and **the EASY (70) and MEDIUM (15) presets were
chosen for the old behaviour (a flat chance of a random move), so they are probably not easy or medium any more.**

**Goal.** Make the slider mean something: strength should fall smoothly and monotonically with it, and a given value should
read as roughly "wins X% of games against the same bot at 0".

**Plan.**
1. *Measurement tool.* Give `EngineMatch` a way to set the stupidity of the engine under test (a `stupidity=N` option next
   to the evaluator arguments), with the opponent being the same engine at stupidity 0 and the same time per move.
2. *Sweep.* Play at slider = 0, 10, 20, ... 100, at least 40 games per point (colours alternate; draws count half). Use a
   short, fixed time per move (1 s, 4 threads) and run the points in parallel processes, as with the network matches. Write
   the results to a table (`data/stupidity-calibration.csv`).
3. *Fit.* Plot score against slider. We want a curve that is monotone, starts near 50% at 0 and bottoms out near what a
   random-ish bot scores at 100. Adjust the constants (margin and temperature first, the random chance last) until the curve is
   close to linear in the slider, or at least has no flat stretches and no cliffs (there may be one at `GUARD_LIMIT`, where
   tactical protection switches off).
4. *Check the feel.* Play the bot by hand at 25, 50, 75: the mistakes should look like a weaker player's, not like
   blunders in one move. If 75 is too brutal, move `GUARD_LIMIT` up.
5. *Re-measure the presets.* Pick slider values for EASY and MEDIUM from the calibrated curve (e.g. EASY ~ 15-25% wins against
   HARD, MEDIUM ~ 40%) and update `Resources`.
6. *Show it.* Label the slider in the custom options with the estimated strength ("about N% against full strength"), taken
   from the fitted table.
7. *Guard against drift.* Keep the sweep as a script (`tools/calibrate_stupidity.sh`, modelled on `tools/pipeline.sh`) and
   add one cheap unit test that the win rate at 75 is clearly below the win rate at 25 on a fixed seed.

**Things to try if a plain slider is not enough** (from the brainstorm, not built): scale the thinking time or iteration cap
with the slider so easy bots also answer fast; a depth limit so the bot cannot see traps beyond N moves; a weaker rollout
heuristic (the 90% take-the-win/block rule); at most N deliberate mistakes per game; the policy network without search at the
lowest levels; adaptive difficulty from the human's results.

## Custom opponent options (found in the analysis, not fixed yet)

- The **C value** spinner is built but never shown, and its default is 2.0 while every preset uses 1.4, so a custom bot
  silently explores more than HARD. Show it and default it to `Resources.DEFAULT_UCB_C`.
- The **Iterations** end condition (radio button and spinner) is never shown and never read. Make it work or remove it.
- **Allow Force Play** is stored in the configuration but nothing reads it. Wire it up or remove it.

## Speed

Numbers to start from (24 cores, this repo as of the policy-net work): plain search about 105k iterations/s on 4 threads and
about 350k on 24 (only about 55% scaling efficiency); a `FastNetwork` call is about 25 us (value) / 35 us (policy);
traversal time per iteration grows from about 3 us to over 12 us as the tree gets big. `./gradlew inferenceBenchmark` and
`engineMatch` are the yardsticks; profile with JFR before guessing.

**Inference**
- Cheaper network shapes: a sparse-input first layer (the 324 inputs are mostly zero) measured at about 3 us in a scratch test;
  a policy net that is smaller but trained on more data. Check the strength cost with `engineMatch`, not just the loss.
- Use the JDK Vector API (`jdk.incubator.vector`) for the dense layers, or int8/float16 weights, if the plain loops stop being
  fast enough.
- Encode once per expanded node, and reuse the state built in `preformIteration` instead of rebuilding it from the BitSet
  (about 1.6 us each).
- Cache evaluations by position (a transposition table keyed by a Zobrist hash) so the same position reached by different move
  orders is evaluated once.
- Batch evaluations across threads (collect leaves under virtual loss, evaluate several at once). Pointless for the current
  tiny net on CPU, essential if a bigger net or a GPU/server is ever used.

**Search**
- **Reuse the tree between moves.** Every move builds a fresh `MCTSEvaluator`; keeping the subtree under the move that was
  played (and the opponent's reply) would carry thousands of visits across for free.
- Thread scaling: per-node locks and one shared tree stop scaling well (24 threads gives about 3.3x of 4). Options: lock-free
  or atomic statistics, root parallelism with merged results, less allocation per iteration (the `path` list, `BoardState`
  clones), a compact array-based node layout for cache friendliness.
- Faster rollouts: bitboard sub-boards and a table-driven win check instead of object-heavy state copies.
- More early exits: stop at once when only one legal move exists, and stop when the best move can no longer change (its visit
  lead is bigger than the iterations left).
- Make easy bots reply fast: scale the thinking time with the stupidity setting (see above).

**Training and data generation**
- Self-play currently uses plain search only; generating games with the latest policy net would give stronger data (needs a
  `--model` option on `SelfPlayGenerator` and `pipeline.sh`, and an `engineMatch` check that each round actually improves).
- Training augmentation is done in NumPy loops per epoch; vectorise or pre-compute it if data grows by 10x.
- The data files are one per game; fine up to tens of thousands, consider packing into shards beyond that.

## Port to a web app

Goal: play in a browser with no install. The pieces are the rules, the search, the network inference and the UI; the JavaFX UI
cannot be reused, everything else can in some form.

- **Options for the engine** (pick one; the modularisation below makes this easier):
  1. *Rewrite the core in Rust (or C++) and compile to WebAssembly*, used by both the web app and the Java app (via JNI/Panama)
     and by the training pipeline for fast self-play. Biggest effort, best speed, one engine everywhere.
  2. *Compile the Java engine to JS/WASM* (TeaVM, or GraalVM/CheerpJ). Least rewriting, but the multithreaded tree search
     does not map onto browser threads easily and the generated code is large.
  3. *Run the Java engine on a server* behind a WebSocket/HTTP API and keep the browser a thin client. Simple and fast to
     build, but needs hosting, costs CPU per player and adds latency.
- **Threads in the browser:** Web Workers only; a shared tree needs `SharedArrayBuffer`, which needs the page to be served with
  cross-origin isolation headers (COOP/COEP). Fallback: root parallelism (each worker searches its own tree, results merged).
- **Networks:** `.uttn` is a tiny binary format and `FastNetwork` is about 300 lines, so inference ports directly to TypeScript or
  Rust; the golden fixtures (`src/test/resources/golden`) become the cross-language test for the third implementation.
- **UI:** HTML/CSS or canvas with TypeScript (React/Svelte); static hosting (GitHub Pages) if the engine runs client side.
- **Opponent list:** the bundled-network index (`networks.json`) is already a plain file a web client can fetch.
- **Open question:** how strong must the web bot be? A single-thread WASM engine at one second per move is far weaker than 24
  desktop threads; the stupidity calibration (above) and a "thinking time" slider matter more there.

## Modularise and refactor

Today one Gradle project holds the rules, the search, the ML code, the training tooling and the JavaFX app, and the
`gameindependant` package is only half game independent (the evaluator still casts to `BoardState` in many places). Splitting
it makes the web port, the pipeline and testing easier.

- **Target layout** (Gradle multi-project, dependencies point down only):
  - `core`: the game rules (`BoardState`, `SubBoardState`, actions, `BoardEncoder`). No UI, no ML libraries.
  - `engine`: MCTS, `FastNetwork` inference, `Stupidity`, `EvaluatorConfiguration`, bundled-network loading. Depends on `core`.
  - `selfplay` (data generation): `SelfPlayGenerator`, `TrainingData` and the game-file format. Depends on `engine`.
  - `training`: the Python project (`tools/train`) and `tools/pipeline.sh`; talks to the rest only through files (`.utg` games in,
    `.uttn` networks out). Could live in its own repository.
  - `app-desktop`: the JavaFX UI. Depends on `engine`. Later `app-web` next to it.
  - `bench`: `EngineMatch`, `InferenceBenchmark`, the legacy engine snapshot (test-scoped today).
- **Make the file formats specs, not code.** Write short language-neutral documents for the encoding (`BoardEncoder`), `.utg`
  and `.uttn` (they are only described in Java javadoc now), version them, and keep the golden tests as the proof every
  implementation must pass.
- **A stable engine interface**, for example a small command-line / JSON-lines protocol (position in, best move and statistics
  out), so the desktop app, the web server, self-play and `EngineMatch` all drive the engine the same way, and other engines
  can be dropped in for matches.
- **Decide what "game independent" means.** Either finish the abstraction (`GameState`/`GameAction` all the way through the
  evaluator) or drop it and make the engine honestly Ultimate-Tic-Tac-Toe-specific, which is simpler and faster.
- **Clean-ups to do on the way:** the historical typos in method names (`preformSearch`, `preformIteration`,
  `UltimateTickTackToe`), the unused `controlsfx` dependency, `module-info`/package structure, the half-dead options listed
  under "Custom opponent options", and `docs/` (generated javadoc that is checked in).
- **Order of work** (each step keeps the build and tests green): extract `core` first (pure move, no behaviour change), then split
  `engine`, then lift the data/ML code into `selfplay`, then write the format specs and the engine protocol. The web port
  starts after the engine protocol exists.

## UI improvements

- **Opponent menu:** show a description and an estimated strength next to each opponent (bob, EASY, MEDIUM, HARD); remember the
  last choices between runs.
- **Custom options:** finish the three broken ones (C value, Iterations, Allow Force Play) and label stupidity with its
  calibrated strength.
- **Engine statistics panel:** a live view while the computer thinks (iterations, depth, win-probability bar, the top moves with
  their visit counts), plus a "show best move" hint and an analysis mode. The numbers already exist in the log.
- **Thinking indicator and responsiveness:** a progress bar or countdown while the bot thinks, make sure the UI never freezes
  during a search, and a clear Stop / "play now" button.
- **Board clarity:** highlight the last move and the sub-boards the next move must go in, a clearer won/drawn marker on
  sub-boards, a move list with notation, undo/redo that also works against the bot.
- **Games:** save and load games, replay a saved game or a self-play log, a bot-vs-bot viewer, simple win/loss statistics per
  opponent, time controls.
- **Look and feel:** HiDPI and resizable layout, light/dark and colour-blind friendly themes, keyboard control, optional sound.
