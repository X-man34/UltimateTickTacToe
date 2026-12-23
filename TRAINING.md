# Training the neural networks

This is the guide to making the engine's neural networks: how the pieces fit, how to run everything with one command, and
how to tell whether the result is any good. (`CLAUDE.md` has the short version for working on the code.)

## The idea in two minutes

The engine plays by **Monte Carlo Tree Search (MCTS)**: it tries thousands of lines of play and keeps statistics on which
first move works out best. Two things in that search can be replaced by a neural network:

| Network | What it replaces | What it answers |
|---|---|---|
| **Value network** | the random "rollout" that plays a position out to the end to see who wins | "How good is this position for the player to move?" A number from -1 (lost) to +1 (won) |
| **Policy network** | trying all moves equally at first | "Which moves look promising?" A probability for each of the 81 cells |

**Current status: only the policy network helps.** Trained on about 2,000 self-play games it beat plain search (7 wins,
0 losses, 9 draws in 16 games at 1 s per move). The value network, even trained on the search's own opinion of positions, still
loses clearly to plain rollouts, so the pipeline trains only the policy network unless you pass `--with-value`.

The networks only help if they make the search **stronger for the same thinking time**. A network call costs time that
the search could have spent on more rollouts, so a network has to be *good* as well as *fast*. Inference is plain Java
(`FastNetwork`, about 25 microseconds per call, so a value-network search runs about as many iterations per second as plain
search). Whether the networks are good enough is what the evaluation step measures.

## The pipeline

```
 1. SELF-PLAY            2. TRAINING                3. EVALUATION
 engine plays itself  -> PyTorch learns from  ->    engine + networks play
 and saves every         those games                 plain search; count wins
 position                
 data/selfplay/<name>/   data/models/<name>/         data/models/<name>/eval.txt
```

1. **Self-play** (Java, `SelfPlayGenerator`). The plain engine plays against itself with a short thinking time. For every
   position it saves: the position, how the search spread its effort over the moves (becomes the policy target), how the game
   finally ended (value target 1), and what the search itself thought of the position (value target 2, less noisy than a
   single game result). The first 8 moves of each game are chosen randomly in proportion to the search effort, so the games
   do not all look alike.
2. **Training** (Python, `tools/train/train.py`). Trains the policy network (and the value network with `--with-value`). 15% of the *games* (not
   positions, because positions from one game look alike) are held back to check the networks on data they have not seen.
   Every position is shown in a random one of the 8 board symmetries (rotations and mirrors), which multiplies the data by 8.
   It keeps the weights of the best epoch.
3. **Evaluation** (Java, `EngineMatch`). The engine with the networks plays plain search, alternating colours. By default it tests the policy
   network only (with `--with-value`: both networks, only the value network, only the policy network). This is the only measure
   that really matters.

## Running it

```
tools/pipeline.sh                      # 30 minutes of self-play, then train, then a 16 games-per-variant evaluation
tools/pipeline.sh --minutes 60 --name big   # a longer run with a name you choose
tools/pipeline.sh --name big --minutes 30   # run it again later: the NEW games are ADDED to data/selfplay/big
tools/pipeline.sh --name big --skip-generate --epochs 100   # retrain on the data you already have
tools/pipeline.sh --help               # all options
```

It works on Linux, macOS and WSL. You need JDK 22 (under WSL with only an older Linux JDK it uses a Windows JDK, see
`WIN_JAVA_HOME`) and [`uv`](https://docs.astral.sh/uv/). The first training run downloads PyTorch (CPU build, a few hundred MB).
Do not run other heavy things at the same time: self-play and the evaluation matches use all the cores, and a busy machine
makes the evaluation unfair to whichever side is slower.

Options you are most likely to touch:

| Option | Default | Meaning |
|---|---|---|
| `--minutes` | 30 | how long self-play runs (a finished game is always completed first) |
| `--seconds` | 0.4 | thinking time per move during self-play. Shorter = more games but noisier labels |
| `--lr`, `--wd` | 0.0005, 0.3 | learning rate and weight decay. A high weight decay keeps the network from memorising the games |
| `--with-value` | off | also train and evaluate the value network |
| `--epochs` | 60 | training stops earlier if the held-out score stops improving |
| `--eval-games` | 16 | games per variant. Few games means a lot of luck, 16 is only a rough signal |

## What you get

In `data/models/<name>/`:

* `policyNetwork.uttn` (and `valueNetwork.uttn` with `--with-value`): the networks (`.uttn` is a small binary format, described in `FastNetwork.java`)
* `evaluator.zip`: an engine configuration with the network(s) inside. `EngineMatch` loads it; the game's *Custom* player
  can use it too
* `train.log`: the training numbers; `eval.txt`: the match results

## Reading the results

**Training log**

(The `value:` lines only appear with `--with-value`.)

* `value: validation MSE ... (predicting the training mean: ...)`: the first number must be clearly lower than the second. If it
  is not, the network learned nothing about positions it has not seen. Lower is better; 0 is perfect, about 0.4 is "no idea".
* `sign accuracy on decided games`: how often the network gets the winner right. 50% is a coin flip.
* `correlation with the search value`: how closely the network agrees with the search's own opinion. Near 0 is useless.
* `policy: validation cross entropy ... (uniform over playable cells: ...)`: must be below the second number, which is what
  you get by guessing every playable move equally likely.
* `top-1 agreement`: how often the network's favourite move is the move the search liked most (chance is about 17-20%).

**Evaluation**: `Result: new engine 9 - plain engine 5 (2 draws)` is wins for the engine with networks, wins for plain search
and draws. With 16 games the noise is large, so treat anything within a few games of even as "no difference" and
re-run with `--eval-games 40` before believing a small edge. If the networks do not win, the usual cure is **more data** (run
the pipeline again with the same `--name`) rather than a different setting.

## Putting a network into the game

The game lists every network in `src/main/resources/com/hottes/caleb/ultimateticktacktoe/networks/` as an opponent in the
"Opponent" menu of a computer player, after EASY, MEDIUM and HARD. The first one is **bob**, the policy-only network from
`data/models/bob`; the second is **frank** (`data/models/frank`, trained on more games, unbeaten by bob in 8 games). To add another: copy its `evaluator.zip` into that folder and add an entry (`name`, `file`,
`description`) to `networks.json` there. The zip carries the search settings the opponent plays with (thinking time,
threads); `write_evaluator_zip` in `tools/train/uttt_model.py` sets them. Bob thinks for 10 seconds with all cores, like HARD.

## Where things live

| What | Where |
|---|---|
| Self-play generator | `src/main/java/.../machinelearning/SelfPlayGenerator.java` |
| Game file format (`game_<id>.utg`) | `TrainingData.java`, mirrored in `tools/train/uttt_data.py` |
| Board -> numbers | `BoardEncoder.java` (the only place input is built) |
| Network model and training | `tools/train/uttt_model.py`, `tools/train/train.py` |
| Java inference | `FastNetwork.java` |
| Strength matches | `src/test/.../benchmark/EngineMatch.java` (`./gradlew engineMatch`) |
| Speed numbers | `./gradlew inferenceBenchmark` |

## Rules worth knowing

* The networks always see the board **from the point of view of the player to move**. Never build network input anywhere but
  `BoardEncoder`.
* Java and Python must agree on the board symmetries and the weight layout. `SymmetryGoldenTest` and `FastNetworkGoldenTest`
  fail if they drift apart; if you change the network shape in Python, re-run `tools/train/make_golden.py` to update the test
  fixtures (see its docstring).
* Old data (`data/selfplay/run1*`) and models are kept for reference; version-1 game files (no search value) still load.
