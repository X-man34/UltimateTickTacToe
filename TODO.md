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
