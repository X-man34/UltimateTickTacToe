//! A brute-force tactics solver built only on the rules (`uttt-core`), sharing nothing with the search. It is what the
//! puzzle fixture is made with and checked against.
#![allow(dead_code)]

use uttt_core::{Board, Move, Outcome};

/// the moves that win the game on the spot for the player to move
pub fn wins_now(board: &Board) -> Vec<Move> {
    let me = board.to_move();
    board
        .legal_moves()
        .iter()
        .copied()
        .filter(|&m| {
            let mut after = *board;
            after.play(m);
            after.outcome() == Outcome::Win(me)
        })
        .collect()
}

/// true if every reply of the player to move lets the opponent win on the spot (and there is at least one reply, and
/// no reply ends the game itself)
pub fn every_reply_loses_in_one(board: &Board) -> bool {
    let replies = board.legal_moves();
    !replies.is_empty()
        && replies.iter().all(|&r| {
            let mut after = *board;
            after.play(r);
            !after.is_over() && !wins_now(&after).is_empty()
        })
}

/// the moves that force a win in two moves of the player to move (move, any reply, winning move), not counting moves
/// that win at once
pub fn forced_wins_in_two(board: &Board) -> Vec<Move> {
    board
        .legal_moves()
        .iter()
        .copied()
        .filter(|&m| {
            let mut after = *board;
            after.play(m);
            !after.is_over() && every_reply_loses_in_one(&after)
        })
        .collect()
}

/// the moves after which the opponent cannot win on the spot (a move that wins at once is safe too)
pub fn safe_moves(board: &Board) -> Vec<Move> {
    let me = board.to_move();
    board
        .legal_moves()
        .iter()
        .copied()
        .filter(|&m| {
            let mut after = *board;
            after.play(m);
            after.outcome() == Outcome::Win(me) || (!after.is_over() && wins_now(&after).is_empty())
        })
        .collect()
}

/// true if the player to move can force a win within `moves` of their own moves (1 = win at once), whatever the
/// opponent does. Plain minimax, exponential: keep `moves` small.
pub fn forced_win_within(board: &Board, moves: u32) -> bool {
    if moves == 0 {
        return false;
    }
    let me = board.to_move();
    board.legal_moves().iter().any(|&m| move_forces_win_within(board, m, moves, me))
}

/// true if playing `m` forces a win for the player to move within `moves` of their own moves (counting `m`)
pub fn move_forces_win_within(board: &Board, m: Move, moves: u32, me: uttt_core::Player) -> bool {
    let mut after = *board;
    after.play(m);
    match after.outcome() {
        Outcome::Win(p) => p == me,
        Outcome::Draw => false,
        Outcome::InProgress => {
            moves > 1
                && after.legal_moves().iter().all(|&r| {
                    let mut reply = after;
                    reply.play(r);
                    match reply.outcome() {
                        Outcome::InProgress => forced_win_within(&reply, moves - 1),
                        _ => false, // the opponent won or drew
                    }
                })
        }
    }
}
