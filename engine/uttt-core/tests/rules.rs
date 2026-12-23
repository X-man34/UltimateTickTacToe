//! The rules case by case: the Rust counterpart of the Java `SubBoardStateTest`, `BoardStateTest` and `GameStateTest`,
//! plus the edge cases of sending, drawing and finishing a game.

mod common;

use common::{all_open, board_from_picture};
use uttt_core::{Board, IllegalMove, Move, Outcome, Player, ALL_BOARDS, LINES};

/// a sub board with the given X and O cells and every other sub board empty
fn single_sub_board(major: usize, x_cells: u16, o_cells: u16) -> Board {
    let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
    x[major] = x_cells;
    o[major] = o_cells;
    Board::from_parts(x, o, all_open(&x, &o), Player::One).unwrap()
}

fn mask(cells: &[usize]) -> u16 {
    cells.iter().fold(0, |m, &c| m | (1 << c))
}

// ---------------------------------------------------------------------------------------------------- sub boards

#[test]
fn an_empty_sub_board_is_in_progress() {
    let board = Board::new();
    for major in 0..9 {
        assert_eq!(board.sub_board(major), Outcome::InProgress);
    }
}

#[test]
fn every_line_wins_a_sub_board_for_either_player() {
    for major in [0, 4, 8] {
        for line in LINES {
            assert_eq!(single_sub_board(major, line, 0).sub_board(major), Outcome::Win(Player::One), "X line {line:#011b}");
            assert_eq!(single_sub_board(major, 0, line).sub_board(major), Outcome::Win(Player::Two), "O line {line:#011b}");
        }
    }
}

#[test]
fn a_line_wins_even_when_the_opponent_has_pieces_on_the_sub_board() {
    // X: top row; O: two cells of the middle row
    let board = single_sub_board(2, mask(&[0, 1, 2]), mask(&[3, 4]));
    assert_eq!(board.sub_board(2), Outcome::Win(Player::One));
}

#[test]
fn a_sub_board_without_a_line_is_in_progress_until_full() {
    // the Java case {1,0,1},{0,-1,0},{1,0,0}: three X corners and an O centre, no line
    let board = single_sub_board(0, mask(&[0, 2, 6]), mask(&[4]));
    assert_eq!(board.sub_board(0), Outcome::InProgress);
    // two in a row is not a line
    assert_eq!(single_sub_board(0, mask(&[0, 1]), 0).sub_board(0), Outcome::InProgress);
    assert_eq!(single_sub_board(0, mask(&[0, 4]), mask(&[8])).sub_board(0), Outcome::InProgress);
}

#[test]
fn a_full_sub_board_without_a_line_is_drawn() {
    // X O X / X O O / O X X
    let board = single_sub_board(5, mask(&[0, 2, 3, 7, 8]), mask(&[1, 4, 5, 6]));
    assert_eq!(board.sub_board(5), Outcome::Draw);
    assert_eq!(board.decided_boards(), 1 << 5);
    assert!(!board.is_active(5), "a drawn sub board cannot be played in");
}

#[test]
fn a_full_sub_board_with_a_line_is_won_not_drawn() {
    // X X X / O X O / O X O
    let board = single_sub_board(1, mask(&[0, 1, 2, 4, 7]), mask(&[3, 5, 6, 8]));
    assert_eq!(board.sub_board(1), Outcome::Win(Player::One));
}

// ---------------------------------------------------------------------------------------------------- the whole game

/// sub boards `x_won` won by X with their top row, `o_won` won by O, `drawn` full without a line
fn major_board(x_won: &[usize], o_won: &[usize], drawn: &[usize], to_move: Player) -> Board {
    let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
    for &m in x_won {
        x[m] = mask(&[0, 1, 2]);
    }
    for &m in o_won {
        o[m] = mask(&[0, 1, 2]);
    }
    for &m in drawn {
        x[m] = mask(&[0, 2, 3, 7, 8]);
        o[m] = mask(&[1, 4, 5, 6]);
    }
    let open = all_open(&x, &o);
    Board::from_parts(x, o, open, to_move).unwrap()
}

fn line_cells(line: u16) -> Vec<usize> {
    (0..9).filter(|i| line & (1 << i) != 0).collect()
}

#[test]
fn an_empty_board_is_in_progress_with_player_one_to_move() {
    let board = Board::new();
    assert_eq!(board.outcome(), Outcome::InProgress);
    assert_eq!(board.to_move(), Player::One);
    assert_eq!(board.active_boards(), ALL_BOARDS);
    assert_eq!(Board::default(), board);
}

#[test]
fn every_line_of_won_sub_boards_wins_the_game_for_either_player() {
    for line in LINES {
        let cells = line_cells(line);
        let x = major_board(&cells, &[], &[], Player::Two);
        assert_eq!(x.outcome(), Outcome::Win(Player::One), "X owns {cells:?}");
        assert!(x.is_over());
        assert!(x.legal_moves().is_empty(), "no moves after the game is won");
        let o = major_board(&[], &cells, &[], Player::One);
        assert_eq!(o.outcome(), Outcome::Win(Player::Two), "O owns {cells:?}");
    }
}

#[test]
fn drawn_sub_boards_never_complete_a_line() {
    // three drawn sub boards in the top row: they belong to nobody
    let board = major_board(&[], &[], &[0, 1, 2], Player::One);
    assert_eq!(board.outcome(), Outcome::InProgress);
    // two X wins and a draw in one line do not make a line either
    let board = major_board(&[0, 1], &[], &[2], Player::One);
    assert_eq!(board.outcome(), Outcome::InProgress);
    let board = major_board(&[0, 4], &[], &[8], Player::One);
    assert_eq!(board.outcome(), Outcome::InProgress);
}

#[test]
fn a_line_of_mixed_owners_does_not_win() {
    let board = major_board(&[0, 1], &[2], &[], Player::One);
    assert_eq!(board.outcome(), Outcome::InProgress);
}

#[test]
fn the_game_is_drawn_once_every_sub_board_is_decided_without_a_line() {
    // X: 0 4 6, O: 1 3 7, drawn: 2 5 8 (a whole column of draws)
    let board = major_board(&[0, 4, 6], &[1, 3, 7], &[2, 5, 8], Player::One);
    assert_eq!(board.outcome(), Outcome::Draw);
    assert_eq!(board.decided_boards(), ALL_BOARDS);
    assert_eq!(board.active_boards(), 0);
    assert!(board.legal_moves().is_empty());
}

#[test]
fn a_line_wins_even_when_every_sub_board_is_decided() {
    let board = major_board(&[0, 1, 2], &[3, 4], &[5, 6, 7, 8], Player::Two);
    assert_eq!(board.outcome(), Outcome::Win(Player::One));
}

#[test]
fn the_game_goes_on_while_any_sub_board_is_undecided_and_nobody_has_a_line() {
    let board = major_board(&[0, 4], &[1, 3, 7], &[2, 5, 8], Player::One);
    assert_eq!(board.outcome(), Outcome::InProgress);
    assert_eq!(board.active_boards(), 1 << 6, "only sub board 6 is left");
}

// ---------------------------------------------------------------------------------------------------- moves

#[test]
fn move_coordinates_round_trip() {
    for cell in 0..81 {
        let m = Move::new(cell);
        assert_eq!(m.cell(), cell);
        assert_eq!(m.major() * 9 + m.minor(), cell);
        let (major, minor) = (m.major(), m.minor());
        assert_eq!(Move::from_coords(major / 3, major % 3, minor / 3, minor % 3), m);
    }
    // sub board (0,2), inside (1,0): cell 2 * 9 + 3
    assert_eq!(Move::from_coords(0, 2, 1, 0).cell(), 21);
}

#[test]
#[should_panic(expected = "off the board")]
fn a_move_beyond_the_board_is_refused() {
    Move::new(81);
}

#[test]
#[should_panic(expected = "0 to 2")]
fn coordinates_beyond_the_grid_are_refused() {
    Move::from_coords(0, 3, 0, 0);
}

#[test]
fn players_alternate() {
    assert_eq!(Player::One.other(), Player::Two);
    assert_eq!(Player::Two.other(), Player::One);
    let mut board = Board::new();
    for (i, cell) in [40, 36, 0, 1, 9].into_iter().enumerate() {
        let expected = if i % 2 == 0 { Player::One } else { Player::Two };
        assert_eq!(board.to_move(), expected);
        board.play(Move::new(cell));
        assert_eq!(board.cell(cell), Some(expected));
    }
}

#[test]
fn every_first_move_sends_the_opponent_to_the_matching_sub_board() {
    for cell in 0..81 {
        let mut board = Board::new();
        board.play(Move::new(cell));
        assert_eq!(board.active_boards(), 1 << (cell % 9), "after cell {cell}");
        assert_eq!(board.legal_moves().len(), if cell / 9 == cell % 9 { 8 } else { 9 }, "after cell {cell}");
        assert!(board.legal_moves().iter().all(|m| m.major() == cell % 9));
    }
}

#[test]
fn legal_moves_are_the_empty_cells_of_the_active_sub_board_in_order() {
    // the Java getActions test: sub board (1,0) with its corners and centre taken, the rest free
    let board = board_from_picture(
        [
            "... ... ...",
            "... ... ...",
            "... ... ...",
            "X.O ... ...",
            ".X. ... ...",
            "O.. ... ...",
            "... ... ...",
            "... ... ...",
            "... ... ...",
        ],
        1 << 3,
        Player::One,
    );
    let cells: Vec<usize> = board.legal_moves().iter().map(|m| m.cell()).collect();
    assert_eq!(cells, vec![28, 30, 32, 34, 35]);
}

#[test]
fn a_move_is_legal_only_on_an_empty_cell_of_an_active_sub_board() {
    // the Java isLegal test: a few pieces on the board, sub board 4 active
    let board = board_from_picture(
        [
            "... ... ..X",
            "... ... ...",
            "... ... O..",
            "... .O. ...",
            "... X.. ...",
            "... ... ...",
            "... ... ...",
            "... ... ...",
            "... ... ...",
        ],
        1 << 4,
        Player::One,
    );
    assert!(board.is_legal(Move::from_coords(1, 1, 1, 1)), "empty centre of the active sub board");
    assert!(!board.is_legal(Move::from_coords(1, 1, 0, 1)), "occupied");
    assert!(!board.is_legal(Move::from_coords(1, 1, 1, 0)), "occupied");
    assert!(!board.is_legal(Move::from_coords(0, 2, 1, 1)), "sub board not active");
    let board = Board::from_parts(x_pieces(&board), o_pieces(&board), 1 << 2, Player::Two).unwrap();
    assert!(board.is_legal(Move::from_coords(0, 2, 1, 1)), "now sub board (0,2) is the active one");
    assert!(!board.is_legal(Move::from_coords(0, 2, 2, 0)), "occupied by O");
}

fn x_pieces(board: &Board) -> [u16; 9] {
    std::array::from_fn(|m| board.pieces(Player::One, m))
}

fn o_pieces(board: &Board) -> [u16; 9] {
    std::array::from_fn(|m| board.pieces(Player::Two, m))
}

#[test]
fn winning_a_sub_board_and_being_sent_to_it_opens_every_undecided_sub_board() {
    // X has cells 1 and 7 of the centre sub board; playing its centre (cell 4) wins it and sends O to sub board 4,
    // which is now decided, so O may play in any other sub board.
    let (mut x, o) = ([0u16; 9], [0u16; 9]);
    x[4] = mask(&[1, 7]);
    let mut board = Board::from_parts(x, o, 1 << 4, Player::One).unwrap();
    board.play(Move::new(4 * 9 + 4));
    assert_eq!(board.sub_board(4), Outcome::Win(Player::One));
    assert_eq!(board.active_boards(), ALL_BOARDS & !(1 << 4));
    assert_eq!(board.legal_moves().len(), 8 * 9);
}

#[test]
fn being_sent_to_a_drawn_sub_board_opens_every_undecided_sub_board() {
    let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
    x[2] = mask(&[0, 2, 3, 7, 8]);
    o[2] = mask(&[1, 4, 5, 6]);
    let mut board = Board::from_parts(x, o, 1 << 6, Player::One).unwrap();
    board.play(Move::new(6 * 9 + 2)); // cell 2 of sub board 6 sends O to the drawn sub board 2
    assert_eq!(board.active_boards(), ALL_BOARDS & !(1 << 2));
}

#[test]
fn filling_the_last_cell_without_a_line_draws_the_sub_board() {
    // sub board 0: X O X / X O O / O X . and X to play the last cell (8): no line for X, so it is drawn
    let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
    x[0] = mask(&[0, 2, 3, 7]);
    o[0] = mask(&[1, 4, 5, 6]);
    let mut board = Board::from_parts(x, o, 1, Player::One).unwrap();
    board.play(Move::new(8));
    assert_eq!(board.sub_board(0), Outcome::Draw);
    assert_eq!(board.active_boards(), 1 << 8, "sent to sub board 8, which is open");
}

#[test]
fn the_move_that_completes_a_line_of_sub_boards_ends_the_game() {
    // X owns sub boards 0 and 1 and needs sub board 2; it has cells 0 and 1 there and plays cell 2
    let (mut x, o) = ([0u16; 9], [0u16; 9]);
    x[0] = mask(&[0, 1, 2]);
    x[1] = mask(&[0, 1, 2]);
    x[2] = mask(&[0, 1]);
    let mut board = Board::from_parts(x, o, 1 << 2, Player::One).unwrap();
    assert_eq!(board.outcome(), Outcome::InProgress);
    board.play(Move::new(2 * 9 + 2));
    assert_eq!(board.outcome(), Outcome::Win(Player::One));
    assert!(board.legal_moves().is_empty());
    assert!(!board.open_cells().is_empty(), "cells stay open, the game is simply over");
}

#[test]
fn a_finished_game_refuses_every_move() {
    let board = major_board(&[0, 1, 2], &[], &[], Player::Two);
    for cell in 0..81 {
        let mut copy = board;
        assert_eq!(copy.try_play(Move::new(cell)), Err(IllegalMove(Move::new(cell))));
        assert_eq!(copy, board);
    }
}

#[test]
#[should_panic(expected = "may not be played")]
fn play_panics_on_an_illegal_move() {
    let mut board = Board::new();
    board.play(Move::new(40));
    board.play(Move::new(0));
}

#[test]
fn an_illegal_move_leaves_the_board_unchanged() {
    let mut board = Board::new();
    board.play(Move::new(40));
    let before = board;
    for cell in 0..81 {
        if !board.is_legal(Move::new(cell)) {
            assert!(board.try_play(Move::new(cell)).is_err());
            assert_eq!(board, before, "cell {cell}");
        }
    }
}

#[test]
fn from_moves_replays_a_game_and_names_the_first_illegal_move() {
    let moves: Vec<Move> = [40, 36, 0, 1, 9].into_iter().map(Move::new).collect();
    let mut manual = Board::new();
    for &m in &moves {
        manual.play(m);
    }
    assert_eq!(Board::from_moves(&moves).unwrap(), manual);
    // X's centre move sends O to sub board 4: cell 41 (sub board 4, cell 5) is fine, cell 0 (sub board 0) is not
    assert!(Board::from_moves(&[Move::new(40), Move::new(41)]).is_ok());
    let bad = [Move::new(40), Move::new(0)];
    assert_eq!(Board::from_moves(&bad), Err(IllegalMove(Move::new(0))));
}

#[test]
fn a_copy_is_independent_of_the_original() {
    let mut original = Board::new();
    original.play(Move::new(40));
    let mut copy = original;
    copy.play(Move::new(36));
    assert_eq!(original.cell(36), None);
    assert_eq!(copy.cell(36), Some(Player::Two));
    assert_ne!(original, copy);
}

// ---------------------------------------------------------------------------------------------------- from_parts

#[test]
fn from_parts_refuses_impossible_positions() {
    let empty = [0u16; 9];
    let mut overlap = [0u16; 9];
    overlap[0] = 1;
    assert!(Board::from_parts(overlap, overlap, ALL_BOARDS, Player::One).is_err(), "two pieces on one cell");

    let mut too_wide = [0u16; 9];
    too_wide[3] = 1 << 9;
    assert!(Board::from_parts(too_wide, empty, ALL_BOARDS, Player::One).is_err(), "a tenth cell");
    assert!(Board::from_parts(empty, empty, 1 << 9, Player::One).is_err(), "a tenth sub board");

    let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
    x[0] = LINES[0];
    o[0] = LINES[1];
    assert!(Board::from_parts(x, o, ALL_BOARDS & !1, Player::One).is_err(), "both players have a line in one sub board");

    let (mut x, o) = ([0u16; 9], [0u16; 9]);
    x[0] = LINES[0];
    assert!(Board::from_parts(x, o, ALL_BOARDS, Player::One).is_err(), "a won sub board cannot be active");
    assert!(Board::from_parts(x, o, ALL_BOARDS & !1, Player::One).is_ok());

    assert!(Board::from_parts(empty, empty, 0, Player::One).is_err(), "an unfinished game needs an open sub board");

    let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
    x[0..3].fill(LINES[0]); // X owns the top row of sub boards
    o[3..6].fill(LINES[0]); // and O the middle row
    let err = Board::from_parts(x, o, 0, Player::One).unwrap_err();
    assert!(err.to_string().contains("both players"), "{err}");
}

#[test]
fn from_parts_accepts_a_finished_game_with_no_active_sub_board() {
    let (mut x, o) = ([0u16; 9], [0u16; 9]);
    for m in [2, 4, 6] {
        x[m] = LINES[6];
    }
    let board = Board::from_parts(x, o, 0, Player::Two).unwrap();
    assert_eq!(board.outcome(), Outcome::Win(Player::One));
}

#[test]
fn debug_output_draws_the_board() {
    let mut board = Board::new();
    board.play(Move::new(40));
    let text = format!("{board:?}");
    assert!(text.contains("Two to move"), "{text}");
    assert!(text.contains('X'), "{text}");
    assert_eq!(text.matches('*').count(), 8, "the eight empty cells of the active centre sub board:\n{text}");
}
