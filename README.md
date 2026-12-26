# Ultimate Tic Tac Toe

[Ultimate Tic Tac Toe](https://en.wikipedia.org/wiki/Ultimate_tic-tac-toe) against a Monte Carlo Tree Search (MCTS) engine
guided by small neural networks. The game is a website: the engine is written in Rust, compiled to WebAssembly and runs on
the player's own machine, using as many CPU cores as they allow. There is no game server. An older JavaFX desktop version is
still in the repository and will be retired.

## The game

Ultimate Tic Tac Toe is played on a 3x3 grid of 3x3 boards. Winning a small board claims that cell of the big board, and the
cell you play in decides which small board your opponent must play in next. If that board is already decided, they may play
anywhere. Win three small boards in a row to win the game.

## Features

- **Six opponents, Pip (Beginner) to Nova (Master).** Each is defined by a number of search iterations, so a character is
  equally strong on every device. A tournament checks that every character beats each weaker one
  (`web/src/lib/presets-validation.json`).

  | Character | Difficulty | Search |
  |---|---|---|
  | Pip, Rosie, Milo | Beginner, Easy, Medium | plain search, made weaker with the calibrated stupidity setting |
  | Ada | Hard | guided by the `bob` network |
  | Frank | Expert | guided by the `frank` network |
  | Nova | Master | guided by `eugene`, the strongest network, with the largest budget |

- **An opponent maker:** pick a network, the think time or iterations, the threads and how weak it should play.
- **Play a friend** on the same device, optionally with live move analysis by Nova.
- **An evaluation bar**, with a crown for a proven forced win; undo, "play now" and a progress ring while the bot thinks.
- Dark and light themes; works on phones.

## Running the website locally

Needs Node 22, Rust via rustup (stable and nightly, with `rust-src` and the `wasm32-unknown-unknown` target) and
`wasm-bindgen-cli` at the version in `engine/Cargo.lock` (`engine/uttt-wasm/build.sh` says which if it is missing).

```
cd web
npm ci
npm run engine      # builds the engine for the browser (threaded and single-threaded)
npm run dev         # http://localhost:5173
```

`web/README.md` describes the app's structure. The site is deployed to Netlify by `.github/workflows/web.yml`.

## Testing

```
cd web && npm run test:all    # engine tests, browser engine build, type check, site build, browser tests
```

The pieces on their own: `cargo test` in `engine/` (about 15 s), `npm run check`, and `npm run e2e` after `npm run build`
(it plays real moves in headless Chromium, threaded and single-threaded). The Python trainer has its own tests:
`python -m pytest` in `tools/train/`. CI runs everything except the Python tests on every push to `main` and on pull requests.

## The engine and its tools

`engine/` is a Cargo workspace:

- `uttt-core`: the rules on bitboards, network input encoding, symmetries.
- `uttt-nn`: network inference (`.uttn` files).
- `uttt-mcts`: the multithreaded, lock-free search with a solver for proven wins and losses.
- `uttt-wasm`: the browser build.
- `uttt-cli`: a command line engine (`engine`, a JSON-lines protocol), plus `bench`, `tournament`, `versus` and `selfplay`.

Build with `cargo build --release -p uttt-cli`, then run `engine/target/release/uttt-cli` for its commands.
`tools/engine_check.sh` plays the working tree's engine against the last commit's, the quick check for any engine change.
File formats: `engine/FORMATS.md`.

## Training the networks

Self-play with the Rust engine, PyTorch training and evaluation against the current best network run overnight with
`tools/policy_pipeline.sh`. [TRAINING.md](TRAINING.md) explains the whole loop, the network types and how to put a new network
into the game.

## Repository layout

```
web/                 the website (Svelte 5, TypeScript, Vite)
engine/              the Rust engine (see above)
tools/               pipeline and check scripts; tools/train/ is the PyTorch trainer
data/models/         the trained networks (bob, frank, eugene) and run results; data/selfplay/ holds games (not in git)
src/, build.gradle   the Java desktop app, and the Java tests whose golden fixtures the Rust tests also use
docs/                generated javadoc of the Java app
TODO.md              what is left to do
CLAUDE.md            notes for working on the code with Claude Code (conventions, commands, gotchas)
```

## The Java desktop app

The original version: a JavaFX app with its own Java MCTS engine and EASY/MEDIUM/HARD/Custom opponents. It still works but is
no longer developed, and it cannot load the newest network type (`eugene`).

Needs **JDK 22 or newer**. Windows, Linux or macOS.

```
./gradlew run        # play (gradlew.bat run on Windows)
./gradlew test       # the Java tests
```

### Building an installer

```
build-installer.bat          REM Windows: .exe (default), or pass msi
./build-installer.sh         # Linux: .deb (default), or pass rpm
                             # macOS: .dmg (default), or pass pkg
```

Both scripts run `installDist -x test`, then `jpackage`, writing the result to `build/jpackage/`. They find the JDK and the
packaging tools and fail with a clear message if something is missing; set `JAVA_HOME` to pick a specific JDK. The output
bundles a Java runtime (roughly 300-340 MB). `jpackage` cannot cross-compile: build a Windows installer on Windows, a `.deb`
on Linux, a `.dmg` on macOS. Extra tools per host:

| Host    | Package types | Also needs                                                                         |
| ------- | ------------- | ---------------------------------------------------------------------------------- |
| Windows | `exe`, `msi`  | [WiX Toolset v3](https://wixtoolset.org/) (`winget install WiXToolset.WiXToolset`) |
| Linux   | `deb`         | `dpkg-deb` and `fakeroot`                                                          |
| Linux   | `rpm`         | `rpmbuild`                                                                         |
| macOS   | `dmg`, `pkg`  | Xcode command line tools                                                           |

## License

See [LICENSE](LICENSE).
