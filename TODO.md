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

**Decided** (not started): the game becomes its own Netlify site on a subdomain of the main website. The engine runs on the
player's own machine (no engine server) and can use every core. Engine in **Rust compiled to WebAssembly**, UI in
**Svelte 5 + TypeScript + Vite**. The JavaFX app and the Java tools are **retired eventually**: the Java engine stays as the
reference opponent until the Rust engine is at least as strong. Netlify can send custom headers, so the page can be
cross-origin isolated, which is what shared-memory threads (`SharedArrayBuffer`) need.

**Architecture**

```
 Browser tab
 ┌──────────────────────────┐   postMessage    ┌──────────────────────────────────────────────┐
 │ main thread: Svelte UI   │ ───────────────► │ engine worker: owns the wasm module          │
 │ board, menus, live stats │ ◄─────────────── │  rayon pool (wasm-bindgen-rayon) = N workers │
 └──────────────────────────┘  stats ~5/s,     │  all sharing ONE WebAssembly.Memory (SAB):   │
                               best move       │  one search tree, lock-free atomics          │
                                               └──────────────────────────────────────────────┘
```
- The UI never runs engine code (the main thread may not block on `Atomics.wait`), so the page never freezes.
- Threads: default `navigator.hardwareConcurrency - 1`, a slider up to all cores ("max out my CPU").
- Not isolated (very old browser, or headers missing): a second, single-threaded wasm build is loaded and the UI says so.

**Repository layout** (one repository, next to the Java code)
- `engine/`, a Cargo workspace:
  - `uttt-core`: the rules on bitboards (9-bit masks per sub-board and player, a 512-entry win table, the forced-board
    rule, draws exactly as in `BoardState`), move generation, copy-make, the 8 symmetries, and `encode()`, a port of
    `BoardEncoder` (same `[cell*4+channel]` layout, from the mover's point of view).
  - `uttt-nn`: `.uttn` reader and forward pass, a port of `FastNetwork`.
  - `uttt-mcts`: the search, with the conventions of `MCTSEvaluator` (score from the player to move, negamax back
    propagation, win 1 / loss -1 / draw 0, virtual loss, MCTS-solver with `PROVEN_SCORE_WEIGHT`, 90% win/block rollouts,
    PUCT with policy priors and `POLICY_EXPLORATION_C`, optional value net) and a port of `Stupidity`. The tree is a
    preallocated node arena with atomic fields (visits, score as fixed-point i64, virtual loss, proven state, child range);
    expansion is claimed with a compare-and-swap; an atomic bump allocator with a memory cap (when full, stop expanding and
    keep searching). Stopping is a shared atomic flag, so the core needs no clock.
  - `uttt-wasm`: the wasm-bindgen API: `Engine.new(config, policyBytes?, valueBytes?)`, `setPosition(moves)`,
    `search(threads)` / `stop()`, `stats()` (iterations, depth, root value, top moves with visits and value), `bestMove()`.
    Nightly Rust pinned in its `rust-toolchain.toml` (`+atomics,+bulk-memory`, `-Z build-std`), plus a non-threaded build
    for the fallback.
  - `uttt-cli`: a native binary: a JSON-lines engine protocol (position in, best move and statistics out), `selfplay`
    writing the existing `.utg` format (so `tools/train` is unchanged), and `bench` (iterations/s per thread count).
- `web/`, the Svelte + Vite app: `src/engine/` (the worker and a typed message protocol), `src/lib/` (board, opponent
  picker, settings with the threads slider, thinking panel with live stats, move list, undo/redo), `public/networks/`
  (`networks.json` and per network `config.json` + `policy.uttn`, generated from the evaluator zips by a small script so
  the browser never unpacks zips), and `public/_headers` with
  `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.
- Deployment: GitHub Actions builds both wasm variants and the web app and runs `netlify deploy --prod` (Netlify's own build
  image is a poor fit for nightly Rust with build-std). The networks ship with the app (about 1.4 MB each). Use R2 only if
  files get large; its objects then need CORS and `Cross-Origin-Resource-Policy: cross-origin`.

**Keeping the two engines honest** (parity before Java is retired)
- Rules: a test-scoped Java generator (reusing `RandomGames.java`) writes random game traces (per move: the legal moves,
  the evaluation, the sub-board states and the `BoardEncoder` output) as JSON under `src/test/resources/golden/`; Rust
  tests replay them, the same idea as `FastNetworkGoldenTest`.
- Networks: a Rust test against the existing `src/test/resources/golden/{golden.json,policy.uttn,value.uttn}`.
- Symmetries: `tools/train/symmetries.json`.
- `.utg`: games written by Rust must load in `tools/train/uttt_data.py` and in Java `TrainingData`.
- Strength: a `ProcessEngine` move chooser in `EngineMatch` drives `uttt-cli` over the JSON-lines protocol, so Rust plays
  Java (plain and with the policy net) at equal time and threads. Retire Java only when Rust scores at least even over
  40+ games.

**Possible improvement found while testing:** the solver plays whichever forced win it proved first, not the shortest (a generated puzzle had a win in two, the engine chose a proved win in three). Storing the proof depth and preferring the fastest win (and the slowest loss) would look less like dawdling to a human.

**Java first** (a small, separate change, not done: the Rust solver has the fix instead): fix the suspected solver gap at `MCTSEvaluator.java:391` (a node settled while
being expanded does not pass its proof on to its ancestors), with a failing test first, and judge it with `engineMatch`.
The port then copies the corrected behaviour.

**Phases** (each ends green and usable)
1. Toolchains (stable + nightly Rust, `wasm32-unknown-unknown`, `rust-src`); the `engine/` workspace; `uttt-core` with
   the Java fixture generator and the parity tests.
2. `uttt-nn` and its golden tests.
3. `uttt-mcts` native and multithreaded; `uttt-cli` with the protocol and `bench`; `ProcessEngine` in `EngineMatch`; tune
   until Rust is at least as strong as Java.
4. `uttt-wasm` (threaded and fallback), the engine worker and a minimal Svelte board against the bot; `_headers`; a
   Netlify preview deploy; the threads slider.
5. The full UI: EASY/MEDIUM/HARD presets and the bundled networks, Custom, stupidity, live stats, stop / play now, last
   move and active boards highlighted, undo/redo (see "UI improvements").
6. Self-play moves to `uttt-cli` and `tools/pipeline.sh` is updated; then the JavaFX app and the Java tools are retired
   (a separate decision).

**Checks**
- `cargo test` (parity fixtures, golden networks, solver tests ported from `MCTSEvaluatorTest`); `uttt-cli bench` shows
  iterations/s growing with the thread count.
- `engineMatch` Rust against Java, 40 games, equal settings.
- Playwright in `web/`: `crossOriginIsolated === true`, the bot returns a legal move with N threads, the UI stays
  responsive during a search, and the fallback works with the headers off.
- The Netlify preview checked in Chrome, Firefox and Safari, with CPU use reaching N cores during a search.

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
