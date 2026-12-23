//! Positions shared by the search tests, written as pictures so they can be checked by eye.
#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::Arc;

use uttt_core::{Board, Move, Player};
use uttt_mcts::{Search, SearchConfig};
use uttt_nn::Network;

/// a position from a 9x9 picture: nine rows of nine cells, `X`, `O` or `.`; spaces and `|` are ignored
pub fn board(rows: [&str; 9], active_board: usize, to_move: Player) -> Board {
    let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
    for (row, text) in rows.iter().enumerate() {
        let cells: Vec<char> = text.chars().filter(|c| !c.is_whitespace() && *c != '|').collect();
        assert_eq!(cells.len(), 9, "row {row}");
        for (col, c) in cells.into_iter().enumerate() {
            let (major, minor) = ((row / 3) * 3 + col / 3, (row % 3) * 3 + col % 3);
            match c {
                'X' => x[major] |= 1 << minor,
                'O' => o[major] |= 1 << minor,
                '.' => {}
                other => panic!("unexpected {other:?}"),
            }
        }
    }
    Board::from_parts(x, o, 1 << active_board, to_move).expect("valid test position")
}

/// the Java `winInOne`: X owns sub boards (0,0) and (1,0) and wins the game by completing the left column of sub board
/// (2,0) with its cell (1,0)
pub fn win_in_one() -> Board {
    board(
        [
            "XXX ... ...",
            "... ... ...",
            "... ... ...",
            "XXX ... ...",
            "... ... ...",
            "... ... ...",
            "XOX ... ...",
            ".O. ... ...",
            "XXO ... ...",
        ],
        6,
        Player::One,
    )
}

/// the winning move of [`win_in_one`]: sub board 6, cell 3
pub const WIN_IN_ONE_MOVE: usize = 6 * 9 + 3;

/// the Java `forceOPlaySoXCanWin`: X to move in sub board (1,2). Cell (0,2) there sends O to the top right sub board,
/// where both of O's moves hand X a win: one sends X to the drawn sub board (1) so X may play anywhere, the other sends
/// X to the bottom left sub board; either way X completes the middle column there and with it the left column of sub
/// boards.
pub fn force_o_so_x_wins() -> Board {
    board(
        [
            "XXX XOX O.O",
            "... XOO OXO",
            "... OXX .XX",
            "XXX OOO ...",
            "... ... ...",
            "... ... XX.",
            ".XO ... ...",
            ".XO ... ...",
            "... ... ...",
        ],
        5,
        Player::One,
    )
}

/// the winning move of [`force_o_so_x_wins`]: sub board 5, cell 2
pub const FORCING_MOVE: usize = 5 * 9 + 2;

pub fn plain(seed: u64) -> SearchConfig {
    SearchConfig { seed, ..SearchConfig::default() }
}

pub fn single_threaded(board: Board, config: SearchConfig, iterations: u64) -> Search {
    let search = Search::new(board, config, None, None).unwrap();
    let mut worker = search.worker();
    search.run_worker(&mut worker, Some(iterations));
    search
}

pub fn repo_file(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(relative)
}

pub fn network(relative: &str) -> Arc<Network> {
    Arc::new(Network::read(&std::fs::read(repo_file(relative)).unwrap()).unwrap())
}

pub fn frank() -> Arc<Network> {
    network("data/models/frank/policyNetwork.uttn")
}

pub fn bob_value() -> Arc<Network> {
    network("data/models/bob/valueNetwork.uttn")
}

pub fn mv(cell: usize) -> Move {
    Move::new(cell)
}
