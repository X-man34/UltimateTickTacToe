//! Helpers shared by the integration tests: a seeded random number generator, a deliberately naive second
//! implementation of the rules to test the bitboard one against, and a way to write positions as 9x9 pictures.
#![allow(dead_code)]

use uttt_core::{Board, Move, Outcome, Player};

/// SplitMix64: tiny, seeded, good enough to pick random moves reproducibly.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// a number in `0..n`
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// plays uniformly random legal moves to the end. Returns the moves and every position, the empty board first.
pub fn random_game(rng: &mut Rng) -> (Vec<Move>, Vec<Board>) {
    let mut board = Board::new();
    let mut moves = Vec::new();
    let mut positions = vec![board];
    while !board.is_over() {
        let legal = board.legal_moves();
        let m = legal[rng.below(legal.len())];
        board.play(m);
        moves.push(m);
        positions.push(board);
    }
    (moves, positions)
}

/// The rules written the slow, obvious way, following the Java `BoardState` and `SubBoardState` line by line: a 9x9
/// array of markers (1, -1, 0), the brute force tic tac toe evaluation, and the activity update of `preformAction`.
/// Nothing is shared with the bitboard implementation, so agreement between the two means something.
#[derive(Clone)]
pub struct NaiveBoard {
    /// `cells[major][minor]`: 1 for X, -1 for O, 0 empty
    pub cells: [[i8; 9]; 9],
    pub active: [bool; 9],
    pub x_to_move: bool,
}

/// the evaluation of the Java code: 1 X won, -1 O won, 2 drawn, 0 in progress
pub const IN_PROGRESS: i8 = 0;
pub const DRAWN: i8 = 2;

impl NaiveBoard {
    pub fn new() -> NaiveBoard {
        NaiveBoard { cells: [[0; 9]; 9], active: [true; 9], x_to_move: true }
    }

    /// `getTicTacToeEvaluationBruteForce`: rows and columns, then the diagonals, then full or not.
    pub fn evaluate_grid(g: &[i8; 9]) -> i8 {
        let at = |r: usize, c: usize| g[r * 3 + c];
        for i in 0..3 {
            if at(i, 0) != 0 && at(i, 0) == at(i, 1) && at(i, 1) == at(i, 2) {
                return at(i, 0);
            }
            if at(0, i) != 0 && at(0, i) == at(1, i) && at(1, i) == at(2, i) {
                return at(0, i);
            }
        }
        if at(0, 0) != 0 && at(0, 0) == at(1, 1) && at(1, 1) == at(2, 2) {
            return at(0, 0);
        }
        if at(0, 2) != 0 && at(0, 2) == at(1, 1) && at(1, 1) == at(2, 0) {
            return at(0, 2);
        }
        if g.iter().all(|&c| c != 0) {
            DRAWN
        } else {
            IN_PROGRESS
        }
    }

    pub fn sub_board(&self, major: usize) -> i8 {
        Self::evaluate_grid(&self.cells[major])
    }

    /// `getUltimateEvaluation`: only lines of sub boards won by the same player count; drawn ones break a line.
    pub fn evaluate(&self) -> i8 {
        let major: Vec<i8> = (0..9).map(|m| self.sub_board(m)).collect();
        let lines = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];
        for line in lines {
            let first = major[line[0]];
            if (first == 1 || first == -1) && line.iter().all(|&i| major[i] == first) {
                return first;
            }
        }
        if major.iter().all(|&e| e != IN_PROGRESS) {
            DRAWN
        } else {
            IN_PROGRESS
        }
    }

    /// `getActions`: every empty cell of every active sub board, sub boards in order, cells in order.
    pub fn actions(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for major in 0..9 {
            if self.active[major] {
                for minor in 0..9 {
                    if self.cells[major][minor] == 0 {
                        out.push(major * 9 + minor);
                    }
                }
            }
        }
        out
    }

    /// `preformAction`
    pub fn play(&mut self, cell: usize) {
        let (major, minor) = (cell / 9, cell % 9);
        assert!(self.active[major] && self.cells[major][minor] == 0, "naive board: illegal move {cell}");
        self.cells[major][minor] = if self.x_to_move { 1 } else { -1 };
        self.x_to_move = !self.x_to_move;
        self.active = [false; 9];
        if self.sub_board(minor) != IN_PROGRESS {
            for m in 0..9 {
                self.active[m] = self.sub_board(m) == IN_PROGRESS;
            }
        } else {
            self.active[minor] = true;
        }
    }
}

/// the naive evaluation code for an outcome
pub fn code(outcome: Outcome) -> i8 {
    match outcome {
        Outcome::InProgress => IN_PROGRESS,
        Outcome::Win(Player::One) => 1,
        Outcome::Win(Player::Two) => -1,
        Outcome::Draw => DRAWN,
    }
}

/// the pieces of a position drawn as a 9x9 picture: nine rows of nine cells, `X`, `O` or `.`, spaces and `|` ignored.
/// Returns the X and O masks per sub board.
pub fn pieces_from_picture(rows: [&str; 9]) -> ([u16; 9], [u16; 9]) {
    let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
    for (row, text) in rows.iter().enumerate() {
        let cells: Vec<char> = text.chars().filter(|c| !c.is_whitespace() && *c != '|').collect();
        assert_eq!(cells.len(), 9, "row {row} needs nine cells: {text:?}");
        for (col, c) in cells.into_iter().enumerate() {
            let (major, minor) = ((row / 3) * 3 + col / 3, (row % 3) * 3 + col % 3);
            match c {
                'X' | 'x' => x[major] |= 1 << minor,
                'O' | 'o' => o[major] |= 1 << minor,
                '.' => {}
                other => panic!("unexpected {other:?} in row {row}"),
            }
        }
    }
    (x, o)
}

/// a position from a picture, with the given sub boards active and player to move.
pub fn board_from_picture(rows: [&str; 9], active: u16, to_move: Player) -> Board {
    let (x, o) = pieces_from_picture(rows);
    Board::from_parts(x, o, active, to_move).expect("test position must be valid")
}

/// every sub board that is not decided yet (worked out with the naive evaluation)
pub fn all_open(x: &[u16; 9], o: &[u16; 9]) -> u16 {
    let mut open = 0;
    for major in 0..9 {
        let grid: [i8; 9] = std::array::from_fn(|minor| {
            if x[major] & (1 << minor) != 0 {
                1
            } else if o[major] & (1 << minor) != 0 {
                -1
            } else {
                0
            }
        });
        if NaiveBoard::evaluate_grid(&grid) == IN_PROGRESS {
            open |= 1 << major;
        }
    }
    open
}

/// the cell index of a square of the 9x9 grid
pub fn cell_at(row: usize, col: usize) -> usize {
    ((row / 3) * 3 + col / 3) * 9 + (row % 3) * 3 + col % 3
}

pub fn grid_row(cell: usize) -> usize {
    (cell / 9 / 3) * 3 + (cell % 9) / 3
}

pub fn grid_col(cell: usize) -> usize {
    (cell / 9 % 3) * 3 + (cell % 9) % 3
}
