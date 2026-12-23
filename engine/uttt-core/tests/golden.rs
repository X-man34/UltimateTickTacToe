//! Checks that this crate plays exactly the game the Java code plays.
//!
//! * `src/test/resources/golden/rules.json` (written by the Java `RulesGoldenTest`): seeded random games with, for every
//!   position, the side to move, the result, the sub board states, the active sub boards, the legal moves and the
//!   `BoardEncoder` output.
//! * `tools/train/symmetries.json`: the symmetry table the Java encoder and the Python trainer use.

use std::path::PathBuf;

use serde_json::Value;
use uttt_core::{permute_cell, Board, Move, Outcome, Player, CELLS, CHANNELS, SYMMETRIES};

fn repo_file(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(relative)
}

fn read_json(relative: &str) -> Value {
    let path = repo_file(relative);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn symbol(outcome: Outcome) -> char {
    match outcome {
        Outcome::InProgress => '-',
        Outcome::Win(Player::One) => 'x',
        Outcome::Win(Player::Two) => 'o',
        Outcome::Draw => 'd',
    }
}

fn encoding_hex(board: &Board) -> String {
    let enc = board.encode();
    (0..CELLS)
        .map(|c| {
            let digit = (0..CHANNELS).fold(0u32, |d, ch| d | (u32::from(enc[c * CHANNELS + ch] != 0.0) << ch));
            char::from_digit(digit, 16).unwrap()
        })
        .collect()
}

#[test]
fn every_position_of_the_java_games_matches() {
    let golden = read_json("src/test/resources/golden/rules.json");
    let games = golden["games"].as_array().unwrap();
    assert!(!games.is_empty());
    let mut positions_checked = 0;
    for (g, game) in games.iter().enumerate() {
        let moves: Vec<Move> = game["moves"].as_array().unwrap().iter().map(|m| Move::new(m.as_u64().unwrap() as usize)).collect();
        let positions = game["positions"].as_array().unwrap();
        assert_eq!(positions.len(), moves.len() + 1, "game {g}");
        let mut board = Board::new();
        for (ply, expected) in positions.iter().enumerate() {
            let at = format!("game {g}, ply {ply}\n{board:?}");
            let to_move = if board.to_move() == Player::One { "x" } else { "o" };
            assert_eq!(expected["toMove"], to_move, "{at}");
            assert_eq!(expected["result"].as_str().unwrap(), symbol(board.outcome()).to_string(), "{at}");
            let sub: String = (0..9)
                .map(|major| match board.sub_board(major) {
                    Outcome::InProgress => '.',
                    other => symbol(other),
                })
                .collect();
            assert_eq!(expected["sub"].as_str().unwrap(), sub, "{at}");
            assert_eq!(expected["active"].as_u64().unwrap(), u64::from(board.active_boards()), "{at}");
            // Java lists the open cells of the active sub boards even in a finished game
            let legal: Vec<u64> = board.open_cells().iter().map(|m| m.cell() as u64).collect();
            let java_legal: Vec<u64> = expected["legal"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
            assert_eq!(java_legal, legal, "{at}");
            if !board.is_over() {
                assert_eq!(board.legal_moves().as_slice(), board.open_cells().as_slice(), "{at}");
            }
            assert_eq!(expected["enc"].as_str().unwrap(), encoding_hex(&board), "{at}");
            positions_checked += 1;
            if ply < moves.len() {
                board.try_play(moves[ply]).unwrap_or_else(|e| panic!("{at}: {e}"));
            }
        }
        assert!(board.is_over(), "game {g} should have ended");
    }
    assert!(positions_checked > 1000, "only {positions_checked} positions in the fixture");
}

#[test]
fn the_golden_games_include_every_kind_of_ending() {
    let golden = read_json("src/test/resources/golden/rules.json");
    let endings: Vec<String> = golden["games"]
        .as_array()
        .unwrap()
        .iter()
        .map(|game| game["positions"].as_array().unwrap().last().unwrap()["result"].as_str().unwrap().to_string())
        .collect();
    for kind in ["x", "o", "d"] {
        assert!(endings.iter().any(|e| e == kind), "no game ending in {kind}; the fixture needs more games");
    }
}

#[test]
fn symmetry_table_matches_the_one_java_and_python_use() {
    let table = read_json("tools/train/symmetries.json");
    let table = table.as_array().unwrap();
    assert_eq!(table.len(), SYMMETRIES);
    for (s, row) in table.iter().enumerate() {
        for (c, target) in row.as_array().unwrap().iter().enumerate() {
            assert_eq!(permute_cell(s, c) as u64, target.as_u64().unwrap(), "symmetry {s}, cell {c}");
        }
    }
}
