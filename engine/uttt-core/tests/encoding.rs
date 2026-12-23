//! The network input: the Rust counterpart of the Java `BoardEncoderTest`, plus checks over many random positions.

mod common;

use common::{board_from_picture, random_game, Rng};
use uttt_core::{Board, Move, Player, CELLS, CHANNELS, INPUT_SIZE};

fn channels(enc: &[f32; INPUT_SIZE], cell: usize) -> [f32; CHANNELS] {
    enc[cell * CHANNELS..(cell + 1) * CHANNELS].try_into().unwrap()
}

fn random_positions(seed: u64, games: usize) -> Vec<Board> {
    let mut rng = Rng::new(seed);
    (0..games).flat_map(|_| random_game(&mut rng).1).collect()
}

#[test]
fn the_input_has_the_size_the_networks_expect() {
    assert_eq!(INPUT_SIZE, 324);
    assert_eq!(CHANNELS, 4);
    assert_eq!(Board::new().encode().len(), INPUT_SIZE);
}

#[test]
fn the_empty_board_has_every_cell_empty_and_every_sub_board_active() {
    let enc = Board::new().encode();
    for cell in 0..CELLS {
        assert_eq!(channels(&enc, cell), [0.0, 0.0, 1.0, 1.0], "cell {cell}");
    }
}

#[test]
fn every_cell_is_exactly_one_of_mine_theirs_or_empty() {
    for board in random_positions(10, 200) {
        let enc = board.encode();
        for cell in 0..CELLS {
            let c = channels(&enc, cell);
            assert_eq!(c[0] + c[1] + c[2], 1.0, "cell {cell}\n{board:?}");
            assert!(c.iter().all(|&v| v == 0.0 || v == 1.0));
        }
    }
}

#[test]
fn pieces_are_described_from_the_point_of_view_of_the_player_to_move() {
    for board in random_positions(11, 200) {
        let enc = board.encode();
        let me = board.to_move();
        for cell in 0..CELLS {
            let expected = match board.cell(cell) {
                Some(p) if p == me => 0,
                Some(_) => 1,
                None => 2,
            };
            assert_eq!(channels(&enc, cell)[expected], 1.0, "cell {cell}\n{board:?}");
        }
    }
}

#[test]
fn a_position_and_its_colour_swapped_twin_encode_the_same() {
    for board in random_positions(12, 200) {
        let x = std::array::from_fn(|m| board.pieces(Player::One, m));
        let o = std::array::from_fn(|m| board.pieces(Player::Two, m));
        let twin = Board::from_parts(o, x, board.active_boards(), board.to_move().other()).unwrap();
        assert_eq!(twin.encode(), board.encode(), "{board:?}");
    }
}

#[test]
fn the_activity_channel_matches_the_active_sub_boards_for_all_nine_cells() {
    for board in random_positions(13, 200) {
        let enc = board.encode();
        for cell in 0..CELLS {
            let expected = if board.is_active(cell / 9) { 1.0 } else { 0.0 };
            assert_eq!(channels(&enc, cell)[3], expected, "cell {cell}\n{board:?}");
        }
    }
}

#[test]
fn empty_cells_in_playable_sub_boards_are_exactly_the_legal_moves() {
    // including the positions where the player may play anywhere because the sub board they were sent to is decided
    for board in random_positions(14, 300).into_iter().filter(|b| !b.is_over()) {
        let enc = board.encode();
        let from_encoding: Vec<usize> = (0..CELLS).filter(|&c| channels(&enc, c)[2] == 1.0 && channels(&enc, c)[3] == 1.0).collect();
        let legal: Vec<usize> = board.legal_moves().iter().map(|m| m.cell()).collect();
        assert_eq!(from_encoding, legal, "{board:?}");
    }
}

#[test]
fn a_won_sub_board_shows_its_winning_line_and_nothing_else_of_the_winner_there() {
    let board = board_from_picture(
        [
            "XXX ... ...",
            "O.O ... ...",
            "... ... ...",
            "... ... ...",
            "... ... ...",
            "... ... ...",
            "... ... ...",
            "... ... ...",
            "... ... ...",
        ],
        0b1_1111_1110,
        Player::Two,
    );
    let enc = board.encode();
    // O to move: X's line is "theirs", O's two pieces are "mine", and sub board 0 is closed
    for minor in 0..3 {
        assert_eq!(channels(&enc, minor), [0.0, 1.0, 0.0, 0.0]);
    }
    assert_eq!(channels(&enc, 3), [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(channels(&enc, 4), [0.0, 0.0, 1.0, 0.0]);
    assert_eq!(channels(&enc, 5), [1.0, 0.0, 0.0, 0.0]);
    for minor in 6..9 {
        assert_eq!(channels(&enc, minor), [0.0, 0.0, 1.0, 0.0]);
    }
}

#[test]
fn encode_into_overwrites_whatever_was_in_the_buffer_and_leaves_the_rest_alone() {
    let mut board = Board::new();
    board.play(Move::new(40));
    let mut buffer = vec![7.0f32; INPUT_SIZE + 5];
    board.encode_into(&mut buffer);
    assert_eq!(&buffer[..INPUT_SIZE], &board.encode()[..]);
    assert_eq!(&buffer[INPUT_SIZE..], &[7.0; 5], "numbers past the input are not touched");
}

#[test]
#[should_panic]
fn encode_into_refuses_a_buffer_that_is_too_short() {
    Board::new().encode_into(&mut [0.0; INPUT_SIZE - 1]);
}

#[test]
fn the_encoding_tells_positions_apart() {
    // different positions (same player to move) must not collide, or the network could not tell them apart
    let boards = random_positions(15, 100);
    let mut seen = std::collections::HashMap::new();
    for board in boards {
        let key: Vec<u8> = board.encode().iter().map(|&v| v as u8).collect();
        if let Some(other) = seen.insert(key, board) {
            // equal encodings are only allowed for positions that are the same up to colours (see the twin test)
            let same_pieces = (0..CELLS).all(|c| other.cell(c).map(|p| p == other.to_move()) == board.cell(c).map(|p| p == board.to_move()));
            assert!(same_pieces && other.active_boards() == board.active_boards(), "{other:?}\n{board:?}");
        }
    }
}
