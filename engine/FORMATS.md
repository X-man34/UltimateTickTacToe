# Formats

The data formats shared by the engine (Rust, `engine/`), the trainer (Python, `tools/train/`), the website (`web/`) and the
older Java code. Each section says where the code lives and which tests prove that every implementation agrees; if you write a
new implementation, those tests (and their fixtures) are the contract.

All binary numbers are **little endian**; floats are IEEE 754 32-bit.

## Cells, moves and positions

- A **cell** is `major * 9 + minor`, 0 to 80. `major = major_row * 3 + major_col` picks the sub board, `minor = minor_row * 3 +
  minor_col` the cell inside it (rows and columns 0 to 2, top left first). A **move** is the cell it is played in.
- On the plain 9x9 grid, the cell at grid row `r`, column `c` (0 to 8) is `((r / 3) * 3 + c / 3) * 9 + (r % 3) * 3 + c % 3`.
- A move in cell `minor` of its sub board sends the opponent to sub board `minor`; if that sub board is decided (won, or full
  without a line) the opponent may play in every undecided sub board. X (player one) moves first.
- A **position snapshot** (engine protocol, parity fixtures): per sub board a 9-bit mask of X's cells and one of O's (bit =
  `minor`), a 9-bit mask of the sub boards open to the player to move (bit = `major`), and who is to move.
- Code: `engine/uttt-core/src/board.rs`, Java `BoardState`. Tests: `uttt-core/tests/golden.rs` replays
  `src/test/resources/golden/rules.json` (written by the Java `RulesGoldenTest`).

## Network input (the encoding)

324 floats, 4 per cell: cell `c` owns `[4c, 4c + 4)`.

| channel | 1.0 when |
|---|---|
| 0 | the **player to move** has a piece on the cell |
| 1 | the opponent has a piece on the cell |
| 2 | the cell is empty |
| 3 | the cell's sub board is one the player to move may play in |

Everything else is 0. Exactly one of channels 0-2 is set for every cell. Pieces are described from the point of view of the
player to move, whichever colour that is, so a position and its colour-swapped twin encode identically; there is no "whose
turn" input. As a tensor: `[9 sub boards][3 rows][3 columns][4 channels]` (channels last).

Code: `uttt-core/src/encode.rs`, Java `BoardEncoder`, Python reads it as-is. Tests: the golden rules fixture carries the Java
encoding of every position (one hex digit per cell, bit k = channel k).

## Symmetries

Turning or mirroring the whole 9x9 grid gives an equivalent game. There are 8: symmetry `s` mirrors the columns first if
`s >= 4` (`c -> 8 - c`), then turns clockwise `s % 4` quarter turns (`(r, c) -> (c, 8 - r)` each). Symmetry 0 is the identity;
1, 2, 3 are quarter, half and three-quarter turns; 4 is the left-right mirror; 5-7 are the mirror followed by 1-3 turns. A
symmetry moves a cell's four input channels together, and a policy's weight with its cell.

Table: `tools/train/symmetries.json` (`table[s][cell]` = where the cell goes). Code: `uttt-core/src/symmetry.rs`, Java
`BoardEncoder`. Tests: `SymmetryGoldenTest` (Java against the JSON), `uttt-core/tests/symmetry.rs`.

## `.uttn` version 1 (Rust and Java)

| field | type |
|---|---|
| magic | 4 bytes `UTTN` |
| version | i32, 1 |
| output function | i32: 0 identity, 1 tanh (a value), 2 softmax (a policy) |
| flatten order | i32: 0 channels last, 1 channels first (PyTorch) |
| convolution channels `C` | i32, 0 for none, at most 65,536 |
| if `C > 0`: convolution weights | f32 `[C][4][3][3]` (out channel, in channel, kernel row, kernel column) |
| if `C > 0`: convolution biases | f32 `[C]` |
| dense layers `L` | i32, 1 to 64 |
| each dense layer: inputs, outputs | i32, i32 (outputs at most 65,536; inputs x outputs at most 50,000,000) |
| each dense layer: weights | f32 `[inputs][outputs]` (row major: one input's weights are next to each other) |
| each dense layer: biases | f32 `[outputs]` |

Nothing may follow the last layer. What it computes, from the 324 inputs:

1. With a convolution: for every sub board on its own, a 3x3 convolution over its 3x3 cells with zero padding (so the output is
   again 3x3 per sub board), `C` output channels, bias, ReLU. The result is flattened either channels last,
   `[sub board][row][column][channel]`, or channels first, `[channel][sub board][row][column]`; the first dense layer then has
   `81 * C` inputs. Without a convolution the 324 inputs are used as they are.
2. Every dense layer but the last: `out[o] = bias[o] + sum_i in[i] * weights[i][o]`, then ReLU.
3. The last dense layer the same without ReLU, then the output function: tanh of each output, or softmax over all outputs.

A value network has one output (for the player to move, -1 to 1); a policy network 81 (a distribution over cells; the engine
renormalises it over the legal moves).

Code: written by `tools/train/uttt_model.py` (`export_uttn`), read by `engine/uttt-nn/src/lib.rs` and the Java `FastNetwork`.
Tests: `src/test/resources/golden/{golden.json,value.uttn,policy.uttn}` (made by `tools/train/make_golden.py`: seeded networks
and PyTorch's outputs on real positions) must be reproduced to 1e-5 by Rust (`uttt-nn/tests/files.rs`) and Java
(`FastNetworkGoldenTest`).

## `.uttn` version 2 (Rust route policies)

The board input and 81 output indices are unchanged. Each legal move gets a logit from the same network. For cell
`9*i + j`, the source is board `i` and the destination is board `j`. The destination may be closed, giving the opponent
free choice. Features include line counts, immediate wins and blocks, open boards and possible return moves, all
from the current player's perspective. The model has no fixed orientation. Rotating the board rotates the policy.

| Field | Type |
|---|---|
| magic, version | 4 bytes `UTTN`, i32 2 |
| message passing rounds R | i32, 0 to 4 |
| logit multiplier | f32, positive and finite |
| number of affine layers | i32, 1 to 16 |
| each layer | i32 inputs and outputs (1 to 512), f32 weights [inputs][outputs], f32 biases [outputs] |

All parameters must be finite, consecutive shapes must match the operations below and no trailing bytes are allowed.
The training code folds input standardization and batch normalization into the weights and biases.
`uttt-nn/src/route/features.rs` defines the order and values of every feature. Both inference and
`uttt-nn/examples/policy_data.rs` (the trainer's binary pipe) use that implementation.

With R = 0 the first layer takes a move's 96 features directly. Hidden layers use ReLU and the final layer is linear
with one output. Apply softmax to the scaled logits of legal moves only, returning zero for illegal cells.

With R > 0 each position also has 9 nodes (48 features per board) and 81 directed edges (16 features per cell).
Each round applies three affine layers in file order.

1. Map each current node to two C-dimensional vectors, source and destination (C up to 32).
2. Map each edge to C values. For edge (i,j), add the source vector of i and destination vector of j and apply ReLU.
3. Concatenate each current node with its outgoing mean, outgoing maximum and incoming mean, in that order. All
   reductions use nine edges, including the diagonal. Map to a state of up to 64 values and apply ReLU. Append this
   state to the **original** 48 node features to get the node for the next round.

One final node projection produces two vectors of the first hidden layer's width (up to 64 each). The remaining
layers form the same move scorer as for R = 0, with at least one hidden layer. Add the source and destination
projections to the first move layer's result **before** its ReLU. A training-only search-value head is never exported.

## `.utg`: one self-play game

One file per game, `game_<id>.utg`; the id groups positions by game (training and validation are split by game, since the
positions of one game look alike).

| field | type |
|---|---|
| magic | i32 `0x47545455` (the bytes `UTTG`) |
| version | i32: 1 or 2 |
| n, the number of positions | i32 |
| inputs | f32 `[n][324]`, the network input of each position |
| policies | f32 `[n][81]`, per cell the share of the search's visits its move got; sums to 1; 0 for cells that cannot be played |
| values | f32 `[n]`, how the game ended for the player to move in that position: 1 won, 0 drawn, -1 lost |
| search values (version 2 only) | f32 `[n]`, what the search thought of the position, for the player to move, -1 to 1 |

Positions are in the order they were played, so consecutive values alternate in sign. Readers treat a version 1 file's search
values as equal to its values. Writers should write a temporary file and rename it, so a crash never leaves half a game.

Code: written by `engine/uttt-cli/src/selfplay.rs` (and the Java `SelfPlayGenerator`), read by `tools/train/uttt_data.py` and
the Java `TrainingData`. Tests: `uttt-cli/tests/selfplay.rs`; the Python reader is exercised by every training run.

## Engine protocol

One JSON object per line in, one per line out (`uttt-cli engine`). Documented in full at the top of
`engine/uttt-cli/src/lib.rs`; tests in `engine/uttt-cli/tests/protocol.rs`.
