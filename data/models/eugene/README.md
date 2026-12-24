# Eugene

Nova's policy network. A shared move scorer with 96 features and hidden layers of 32
and 16 units, trained on the 4,000 games in `data/selfplay/overnight1` using the same
600-game holdout as the overnight run.

The selected checkpoint reached 69% against Frank with 43 wins, 5 losses and 52 draws.
It scored 66% and 60.5% in two more 100-game matches with fresh seeds and the same
weights. All three used 500 ms per move, one search thread, and default search settings.
Draws count as half a point. The model is UTTN v2 and uses the Rust engine, including
its WebAssembly build.
