# TODO

What is left. The web version (Rust engine in `engine/`, Svelte app in `web/`) works and is tested; see CLAUDE.md "Rust engine"
and `web/README.md` for what exists. The Java desktop app still works but is to be retired.

## Ship the website

- **First deploy.** `.github/workflows/web.yml` builds, tests and runs `netlify deploy`, but has never run. Add the repository
  secrets `NETLIFY_AUTH_TOKEN` and `NETLIFY_SITE_ID`, push, and fix whatever the first run finds. Point the subdomain at the
  Netlify site.
- **Other browsers and devices.** Only headless Chrome is tested. Check Firefox, Safari (desktop and iPhone) and an Android
  phone: cross-origin isolation, the threaded engine, the single-threaded fallback, and that a 1 GB shared memory reservation is
  accepted (lower `--max-memory` in `engine/uttt-wasm/build.sh` if not).
- **Mobile layout.** The board and sidebar wrap, but nothing was designed for a phone: touch targets, the tooltip on cards (no
  hover on touch), the game over banner on a small screen.
- **Before pushing:** the commits since `e142a16` were made as `me <me@localhost.localdomain>` (the machine's git identity);
  amend the author if they should be yours.

## Stronger and faster engine

Judge each change with `tools/engine_check.sh` (equal iterations for smarter iterations, `--time` for speed-ups); re-match
the characters (`web/src/lib/presets.json`) once a batch is done, since smarter iterations make every character stronger:
each character on the new engine against its old settings on the old engine (`uttt-cli versus --a-extra/--b-extra`, the old
build is cached in `~/.cache/uttt-baseline/<commit>/`), aiming at 50%.

**Done** (numbers worth keeping):
- *Tree reuse* between moves, with trimming once the node pool is half full: 60% +- 6% against no reuse (plain, 100k
  iterations, 100 games), 57% +- 4% with Frank. A re-root with compaction of a 6.6M-node tree took 275 ms natively, so
  compaction runs only when needed.
- *Delayed priors* (`prior_delay`, default 32): the policy network is asked once a node has 32 visits, not at expansion.
  Search speed with Frank, one thread: 84k iterations/s at delay 0, 183k at 8, 211k at 16, 234k at 32, 262k at 64. At equal
  time against delay 0 (0.5 s a move, 100 games): 54% (8), 56% (16), 61% (32), 58% (64), 62% (128). Per iteration it is
  weaker: the new engine with Frank needs ~1.2x the iterations of the old one to match it (plain search only ~0.6x).
- *Characters re-matched* after both: Pip 180, Rosie 1,200, Milo 11,000, Ada 120,000, Frank 480,000, Nova 3,000,000 (raised from 1,800,000 after the ladder below, untested)
  iterations (was 300 / 2,000 / 15,000 / 100,000 / 400,000 / 1,500,000). Checked against their old selves: 51, 51, 49, 48%;
  Frank and Nova follow the network factor (see `web/src/lib/presets-validation.json` for the ladder).

**Still to do**, roughly in order of value:
- **Revisit `prior_delay` after retraining the policy network.** The delay was tuned for Frank; a better (or bigger, or
  differently shaped) network may deserve to be asked earlier or later. Re-run the sweep (0, 8, 16, 32, 64, 128 at equal time
  with `tools/engine_check.sh --network <name> --time 500`).
- **Node memory in the browser:** measure how often `treeFull` happens (the browser caps the tree at 8M nodes; 8 s of Nova
  analysis at ~1.3M iterations/s can fill it). If it does: expand a node on its k-th visit instead of the 2nd, or trim more
  eagerly.
- **Prefer the shortest win and the slowest loss.** The solver plays whichever forced win it proved first (a puzzle with a win
  in two got a proved win in three). Store the proof depth in the node (there is spare room in its 32 bytes); prefer the
  fastest win and the slowest loss; show "X wins in 3" on the evaluation bar.
- **Early exits:** move at once when only one move is legal; stop when the best move can no longer be overtaken (its visit lead
  is bigger than the iterations left).
- **Network inference:** the first dense layer (1,296 x 256 weights, 1.3 MB) makes a call memory-bound: AVX2 only took it from
  25 to 19.5 us. Smaller weights (f16 or int8 with a scale per output) cut the memory traffic; wasm SIMD (`+simd128`) helps the
  browser, where the loops are scalar today. A cache of evaluations by position is an option.
- **Thread scaling:** 16 threads give 7.4x one thread natively (1.87M iterations/s). Every thread updates the same nodes near
  the root each iteration; accumulate those updates per thread and flush in batches, tune virtual loss, or fall back to root
  parallelism. Goal 11-12x.
- **Search tuning:** first-play urgency (an unvisited move counts as 0 in PUCT; "a bit worse than the parent" is the usual
  fix), and tournaments for `policy_c` (2.5), C (1.4) and the playout heuristic (90%).
- **Separate Nova from Frank more clearly** (6 wins, 1 loss, 13 draws in 20 games before the re-match, 5-2-13 = 57.5% after it,
  below the 60% bar: probably stronger, not proven). Nova's budget is now 3,000,000 (was 1,800,000); re-run the ladder to
  confirm (`uttt-cli tournament web/src/lib/presets.json --games 20`), with more games for this pair if it is still close.

## Training and self-play (phase 6 of the port)

Self-play now runs in Rust (`uttt-cli selfplay`, `.utg` files the trainer reads) and `tools/policy_pipeline.sh` is the
overnight pipeline: self-play with Frank (500k iterations a move, ~4000 games, tree reuse), five network shapes trained in
parallel (`base` 16/256, `small` 8/128, `wide` 32/512, `deep` 16/256,256, `mlp` no convolution 512,256), each evaluated
against Frank at equal time (0.5 s a move, 100 games). `--smoke` runs it all in under a minute. Measured here: 16 games of
250k iterations a move took 78 s on 16 cores (with other work running); 15 of 16 were draws, which is normal at this level.

- **After the overnight run:** if a variant beats Frank clearly, confirm with more games (and at other think times), then make
  it the new network: `data/models/<name>/`, `web/public/networks/networks.json`, the characters that use Frank, and the
  Java bundled `frank.zip` if the desktop app is still around. Then revisit `prior_delay` (above) and re-match the characters.
- **Value network:** it lost before (trained on plain-search data). With much stronger self-play data it may be worth another
  try (`train.py --with-value`, and a `value` in the engine requests).
- **Iterate:** self-play with the new network, train, evaluate; a new network replaces the old one only if it wins.
- `tools/pipeline.sh` (the Java pipeline) is superseded; remove it with the Java app.
- Training augmentation is NumPy loops per epoch; vectorise if the data grows 10x. One file per game is fine up to tens of
  thousands of games; pack into shards beyond that.
- **File formats as specs:** the network input (`uttt-core` docs), `.uttn` (`uttt-nn` docs) and `.utg` (`uttt-cli`
  `selfplay.rs` and Java `TrainingData`) deserve short language-neutral documents; the golden tests are the proof.

## Retire the Java app

Self-play now runs in Rust, so this can start: remove the JavaFX app, the Java engine and tools (`EngineMatch`, `SelfPlayGenerator`), Gradle, and
the checked-in `docs/` javadoc; keep the golden fixtures the Rust tests use (`src/test/resources/golden/`, move them under
`engine/`). Until then, the Java desktop app's known problems (not worth fixing now): the custom C value spinner is hidden and
defaults to 2.0, the Iterations end condition and Allow Force Play do nothing, Undo does nothing, and the build needs plugin
versions this machine could not download (javafx-plugin 0.0.13, jlink 2.25.0).

## Website features

- **Thinking indicator:** a countdown or progress ring for the bot's think time.
- **Move list:** the moves of the game with names; click one to look at that position; redo as well as undo.
- **Hint and analysis against bots:** "what would Nova play here?" for the player, and the move verdicts of two-player
  analysis also in games against a bot.
- **Games:** save and share a game (as text or a link), replay it, a bot-vs-bot viewer, win/loss record per opponent.
- **Look and feel:** a colour-blind friendly palette (red/green X and O), keyboard control, optional sound.
- **Tune the analysis verdicts:** the thresholds (0.08 / 0.2 / 0.4) are guesses; adjust after some games.
