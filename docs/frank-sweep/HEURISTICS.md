# Frank search heuristics

Both sides used Frank's policy. Each block ran 100 games with 500 ms per move,
one search thread per side, 50 starts per color, and 24 simultaneous games.
Scores give half a point for a draw. The baseline used the overnight defaults
except in the direct comparison identified below.

| Finalist | Games | Wins–losses–draws | Score |
|---|---:|---:|---:|
| Growing exploration plus tuned Frank settings | 300 | 72–40–188 | 55.3% ± 3.4 pp |
| Growing exploration plus overnight defaults | 300 | 72–43–185 | 54.8% ± 3.5 pp |
| Tuned Frank settings alone | 300 | 63–40–197 | 53.8% ± 3.3 pp |
| Tactical prior reduction plus tuned Frank settings | 400 | 88–60–252 | 53.5% ± 3.0 pp |
| 2% uniform prior mixture | 400 | 62–79–259 | 47.9% ± 2.9 pp |

The tuned settings are `policyC=3.5` and `rolloutHeuristic=0.75`. Compared
directly with tuned Frank, adding growing exploration scored **50.6% ± 3.0 pp**
over 400 games (79–74–247). Its incremental benefit in that configuration
remains uncertain. Margins are approximate 95% intervals for each match set,
with no adjustment for testing multiple candidates.

The experimental build accepted `"growingExploration": 1.0` and used
`policyC + growingExploration * ln(1 + parentVisits / 1024)` for PUCT.
This setting was removed from the project after the trials. The
[Eugene comparison](../eugene-750/README.md) records games with both builds.

## Other candidates

- Initialize an unvisited move's value from its parent's mean with a reduction of
  0, 0.1, 0.25, or 0.5. These scored 48–51.5% in screening.
- Change the number of visits before expanding a leaf. Immediate expansion
  scored 51.5%. Waiting 2, 4, or 8 visits scored 46.5%, 48.5%, and 42.5%.
- Rollouts that avoid allowing an immediate global or local win scored 42% and 49%.
  Avoiding already disproved root moves when choosing the move to play scored 48.5%.
- Raise Frank's policy probabilities to powers of 0.65, 1.25, 1.6, or 2.1, or
  mix them with 2%, 12%, or 30% uniform priors. These scored 44–52% in screening.
- Multiply priors by 0.05 for moves that allow an immediate global win for the
  opponent. This scored 49.5% on the overnight settings and 52.5% on tuned settings
  before confirmation.

The `heuristics`, `priors`, and `direct` subdirectories contain the exact match
settings and original results. The archived prototype source records the
experimental implementations. The fastest search settings for Eugene may
differ because this sweep used Frank throughout.

## Release verification

The project release build, with the tuned settings and
`growingExploration=1.0`, scored **56.5%** in a fresh 100-game match against
the previous release and default Frank settings (27 wins, 14 losses, 59 draws).
The exact result is in the `release` subdirectory.

All 200 Rust tests passed. Both browser engine builds were regenerated. A
single-threaded WebAssembly smoke test loaded Nova's Eugene policy and played
a legal move.
