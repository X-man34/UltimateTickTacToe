//! Writes `tests/puzzles.json`: tactical positions found in seeded games and classified by the brute-force solver in
//! `tests/brute.rs` (which does not use the search). Run: `cargo run --release -p uttt-mcts --example make_puzzles`.
//!
//! Kinds:
//! * `win1`: the player to move can win at once; `answers` are the winning moves.
//! * `win2`: no win at once, but a move forces a win next turn whatever the reply; `answers` are those moves.
//! * `lost2`: every move of the player to move lets the opponent win at once.
//! * `defend`: no win at once, and some but not all moves let the opponent win at once; `answers` are the safe moves.

#[path = "../tests/brute.rs"]
mod brute;

use std::collections::HashSet;
use std::fmt::Write;

use uttt_core::{Board, Move, Player};
use uttt_mcts::rollout::rollout_move;
use uttt_mcts::Rng;

const PER_KIND: usize = 150;

fn snapshot(board: &Board) -> (Vec<u16>, Vec<u16>, u16, char) {
    let x = (0..9).map(|m| board.pieces(Player::One, m)).collect();
    let o = (0..9).map(|m| board.pieces(Player::Two, m)).collect();
    (x, o, board.active_boards(), if board.to_move() == Player::One { 'x' } else { 'o' })
}

fn line(kind: &str, board: &Board, answers: &[Move]) -> String {
    let (x, o, active, to_move) = snapshot(board);
    let cells: Vec<usize> = answers.iter().map(|m| m.cell()).collect();
    format!(r#"{{"kind":"{kind}","x":{x:?},"o":{o:?},"active":{active},"toMove":"{to_move}","answers":{cells:?}}}"#)
}

fn main() {
    let mut rng = Rng::new(20261223);
    let mut seen = HashSet::new();
    let mut found: [Vec<String>; 4] = Default::default();
    let kinds = ["win1", "win2", "lost2", "defend"];
    let mut games = 0;
    while found.iter().any(|f| f.len() < PER_KIND) {
        games += 1;
        // half the games fully random, half with the playout heuristic, which makes more realistic tactics
        let heuristic = if games % 2 == 0 { 0.0 } else { 0.9 };
        let mut board = Board::new();
        while !board.is_over() {
            if seen.insert(snapshot(&board)) {
                let wins = brute::wins_now(&board);
                let (kind, answers) = if !wins.is_empty() {
                    (0, wins)
                } else if brute::every_reply_loses_in_one(&board) {
                    (2, Vec::new())
                } else {
                    let forced = brute::forced_wins_in_two(&board);
                    if !forced.is_empty() {
                        (1, forced)
                    } else {
                        let safe = brute::safe_moves(&board);
                        if !safe.is_empty() && safe.len() < board.legal_moves().len() {
                            (3, safe)
                        } else {
                            (usize::MAX, Vec::new())
                        }
                    }
                };
                if kind != usize::MAX && found[kind].len() < PER_KIND {
                    found[kind].push(line(kinds[kind], &board, &answers));
                }
            }
            let moves = board.legal_moves();
            let m = rollout_move(&board, &moves, heuristic, &mut rng);
            board.play(m);
        }
    }
    let mut out = String::from("[\n");
    let all: Vec<&String> = found.iter().flatten().collect();
    for (i, l) in all.iter().enumerate() {
        let _ = writeln!(out, "{l}{}", if i + 1 < all.len() { "," } else { "" });
    }
    out.push_str("]\n");
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/puzzles.json");
    std::fs::write(path, out).unwrap();
    println!("{games} games; {}", kinds.iter().zip(&found).map(|(k, f)| format!("{k}: {}", f.len())).collect::<Vec<_>>().join(", "));
}
