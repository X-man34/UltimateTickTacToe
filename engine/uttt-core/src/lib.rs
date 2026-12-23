//! The rules of Ultimate Tic Tac Toe, the network input encoding and the board symmetries.
//!
//! This is the Rust twin of `BoardState`, `SubBoardState` and `BoardEncoder` in the Java code. It must play exactly the same
//! game: `tests/golden.rs` replays the games in `src/test/resources/golden/rules.json` (written by the Java
//! `RulesGoldenTest`) and checks every position.
//!
//! # Indexing
//! A cell is `major * 9 + minor`, where `major = major_row * 3 + major_col` picks the sub board and
//! `minor = minor_row * 3 + minor_col` the cell inside it. This is the Java `Resources.getIndex` order, and the index a policy
//! network output uses for that move.

mod board;
mod encode;
mod symmetry;

pub use board::{has_line, Board, IllegalMove, InvalidBoard, Move, MoveList, Outcome, Player, ALL_BOARDS, LINES};
pub use encode::{CHANNELS, INPUT_SIZE};
pub use symmetry::{inverse_symmetry, permute_cell, permute_input, permute_policy, CELL_PERMUTATIONS, SYMMETRIES};

/// Number of cells on the whole board, and the size of a policy output.
pub const CELLS: usize = 81;
