# Eugene vs Frank at 750 ms

Both matches ran 150 games from the empty board, with 750 ms per move, one
search thread per side, and 24 games running concurrently. Eugene played 75 games
as each color. Both matches used the same game seed range. Draws count as half
a point. Frank used the original weights and default search settings in both
matches.

Eugene used `policyC=3.5` and `rolloutHeuristic=0.75` in both matches. The first
match used the last build with `growingExploration=1.0`. The second used the
project build after removing that heuristic. Both builds used the same Eugene
weights and default `priorDelay=32` and `maxNodes=16777216` settings.

## Game results

| Eugene settings | W–L–D | Score | Approx. 95% margin | As X, W–L–D and score | As O, W–L–D and score | Mean game length |
|---|---:|---:|---:|---:|---:|---:|
| All three settings | 66–7–77 | 69.67% | ±4.63 pp | 46–0–29, 80.67% | 20–7–48, 58.67% | 54.7 plies |
| After heuristic removal | 51–13–86 | 62.67% | ±4.83 pp | 39–0–36, 76.00% | 12–13–50, 49.33% | 56.3 plies |

Eugene scored **7.00 percentage points lower** after removal, with an approximate
95% margin of ±5.94 points for the difference across matched game numbers.
Same-seed runs can explore different trees, and timed search can vary from run
to run.

## Search work

Iterations/sec divides all new MCTS iterations by the measured time spent
answering search requests. This includes setup and reply preparation time
reported by the engine. Both sides can stop before 750 ms when the solver proves
an outcome. Tree reuse carries prior work forward, and the totals count each
iteration once. The median is calculated across games.

| Match | Side | Moves | Iterations | Engine seconds | Iterations/sec | Median game iterations/sec | Iterations/move | ms/move |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All three settings | Eugene | 4,119 | 1,274,670,057 | 2,465.9 | 516,911 | 492,245 | 309,461 | 598.7 |
| All three settings | Frank | 4,088 | 1,351,798,352 | 2,524.4 | 535,494 | 462,281 | 330,675 | 617.5 |
| After heuristic removal | Eugene | 4,231 | 1,610,362,489 | 2,590.9 | 621,534 | 592,916 | 380,610 | 612.4 |
| After heuristic removal | Frank | 4,214 | 1,396,949,664 | 2,625.1 | 532,150 | 503,299 | 331,502 | 622.9 |

Removing visit-based exploration raised Eugene's iterations/sec by 20.2%.
Frank's changed by 0.6% between matches.

The raw JSON files contain each game’s moves, result, side assignment, search
time and iterations, along with the engine and policy hashes and exact commands.
