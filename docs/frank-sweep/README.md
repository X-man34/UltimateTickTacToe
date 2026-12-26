# Frank search parameter sweep

Both sides loaded the original Frank policy. Side B used the overnight defaults:
`c=1.4`, `policyC=2.5`, `priorDelay=32`, `rolloutHeuristic=0.90`,
and `maxNodes=16777216`. Every matchup started from the empty board and ran
100 games, 500 ms per move and one search thread per side. Each side played
50 games as X. Up to 24 independent games ran at once. A draw is worth half a point.

## Confirmation on fresh seeds

| Change from defaults | Games | W–L–D | Score | Approx. 95% margin |
|---|---:|---:|---:|---:|
| `policyC=3.5`, `rolloutHeuristic=0.75` | 400 | 82–57–261 | 53.1% | ±2.9 pp |
| `policyC=5` | 400 | 78–67–255 | 51.4% | ±3.0 pp |
| `maxNodes=4194304` | 400 | 68–64–268 | 50.5% | ±2.8 pp |

The combined settings scored 51%, 54.5%, 54.5%, and 52.5% in the four
confirmation blocks. The approximate margins are unadjusted for multiple comparisons.

`policyC=3.5` had the highest single screening score at 57.5%. Earlier policy
consultation and pool sizes of 1M nodes or larger produced scores near 50%.
Limits of 128K and 256K nodes scored 22% and 30% respectively. Default Frank
against itself scored 52.5%. The UCB control used `c=0.7` and scored 49%.
Policy-guided selection uses `policyC`, so plain UCB `c` has no effect here.

`scores.csv` lists every block and its settings. `matches.zip` contains the
original runner JSON, including game seeds, moves, colors, timing, and hashes
of the engine binary and Frank weights. The first move of game N uses seed
`1000 * N` and each subsequent move increments the seed by one.

To replay a block, use the A and B arguments from its report with
`uttt-cli versus --games 100 --time-ms 500 --threads 1 --jobs 24 --game-offset N`.
Timed searches can vary between runs even when the seed stays fixed.
