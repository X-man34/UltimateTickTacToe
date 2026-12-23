//! Playouts: the position is played to the end and the result tells the search how good it was.

use uttt_core::{has_line, Board, Move, MoveList, Outcome};

use crate::Rng;

/// plays the position to the end with [`rollout_move`] and returns the result for the player to move at the start:
/// 1 won, -1 lost, 0 drawn.
pub fn rollout(board: &Board, heuristic: f64, rng: &mut Rng) -> f64 {
    let mover = board.to_move();
    let mut board = *board;
    while !board.is_over() {
        let moves = board.legal_moves();
        let m = rollout_move(&board, &moves, heuristic, rng);
        board.play(m);
    }
    match board.outcome() {
        Outcome::Win(p) if p == mover => 1.0,
        Outcome::Win(_) => -1.0,
        _ => 0.0,
    }
}

/// The playout policy of the Java engine. With probability `heuristic`: win the game if a move does, else win a sub
/// board, else stop the opponent from winning a sub board; otherwise (and when none of those exist) a random move.
/// Winning the game outranks winning just any sub board: a playout that ignores the move that ends the game throws won
/// positions away, and a search fed by such playouts reports forced wins as bad moves.
pub fn rollout_move(board: &Board, moves: &MoveList, heuristic: f64, rng: &mut Rng) -> Move {
    if moves.len() == 1 {
        return moves[0];
    }
    if rng.unit() < heuristic {
        let me = board.to_move();
        let them = me.other();
        let my_boards = board.won_boards(me);
        let mut sub_board_win = None;
        let mut block = None;
        for &m in moves.iter() {
            let (major, bit) = (m.major(), 1u16 << m.minor());
            if has_line(board.pieces(me, major) | bit) {
                if has_line(my_boards | (1 << major)) {
                    return m;
                }
                sub_board_win.get_or_insert(m);
            } else if block.is_none() && has_line(board.pieces(them, major) | bit) {
                block = Some(m);
            }
        }
        if let Some(m) = sub_board_win.or(block) {
            return m;
        }
    }
    moves[rng.below(moves.len())]
}

#[cfg(test)]
mod tests {
    use super::*;
    use uttt_core::Player;

    fn mask(cells: &[usize]) -> u16 {
        cells.iter().fold(0, |m, &c| m | (1 << c))
    }

    #[test]
    fn it_takes_the_game_winning_move_over_a_sub_board_win_that_comes_first() {
        // X owns sub boards 0 and 4 and has cells 0 and 1 of sub board 8: cell 2 there wins the game (the diagonal).
        // Earlier in move order, cell 2 of sub board 2 would only win that sub board, and cell 2 of sub board 3 blocks O.
        let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
        x[0] = mask(&[0, 1, 2]);
        x[4] = mask(&[0, 1, 2]);
        x[2] = mask(&[0, 1]);
        x[8] = mask(&[0, 1]);
        o[3] = mask(&[0, 1]);
        o[5] = mask(&[0, 1, 3, 4]);
        let board = Board::from_parts(x, o, 0x1FF & !(1 | 1 << 4), Player::One).unwrap();
        let moves = board.legal_moves();
        let mut rng = Rng::new(1);
        for _ in 0..50 {
            assert_eq!(rollout_move(&board, &moves, 1.0, &mut rng), Move::new(8 * 9 + 2));
        }
    }

    #[test]
    fn it_prefers_a_sub_board_win_to_a_block() {
        // only sub board 4 is open: X can win it with cell 2, O threatens cell 5; winning comes first
        let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
        x[4] = mask(&[0, 1]);
        o[4] = mask(&[3, 4]);
        let board = Board::from_parts(x, o, 1 << 4, Player::One).unwrap();
        let mut rng = Rng::new(2);
        assert_eq!(rollout_move(&board, &board.legal_moves(), 1.0, &mut rng), Move::new(4 * 9 + 2));
        // without a win of its own, X blocks O's middle row
        let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
        x[4] = mask(&[0, 8]);
        o[4] = mask(&[3, 4]);
        let board = Board::from_parts(x, o, 1 << 4, Player::One).unwrap();
        assert_eq!(rollout_move(&board, &board.legal_moves(), 1.0, &mut rng), Move::new(4 * 9 + 5));
    }

    #[test]
    fn without_the_heuristic_moves_are_uniformly_random() {
        let (mut x, mut o) = ([0u16; 9], [0u16; 9]);
        x[4] = mask(&[0, 1]);
        o[4] = mask(&[3, 4]);
        let board = Board::from_parts(x, o, 1 << 4, Player::One).unwrap();
        let moves = board.legal_moves();
        let mut rng = Rng::new(3);
        let mut counts = [0u32; 81];
        for _ in 0..5000 {
            counts[rollout_move(&board, &moves, 0.0, &mut rng).cell()] += 1;
        }
        for m in moves.iter() {
            assert!(counts[m.cell()] > 800 && counts[m.cell()] < 1200, "{counts:?}");
        }
    }

    #[test]
    fn a_rollout_reports_the_result_for_the_player_who_started() {
        // X can win the game at once; with the heuristic always on, X's playout wins
        let (mut x, o) = ([0u16; 9], [0u16; 9]);
        x[0] = mask(&[0, 1, 2]);
        x[1] = mask(&[0, 1, 2]);
        x[2] = mask(&[0, 1]);
        let board = Board::from_parts(x, o, 1 << 2, Player::One).unwrap();
        let mut rng = Rng::new(4);
        assert_eq!(rollout(&board, 1.0, &mut rng), 1.0);
        // the same position with O to move: a win for X is a loss for the player who started
        let mut o_board = board;
        o_board = Board::from_parts(std::array::from_fn(|m| o_board.pieces(Player::One, m)), o, 1 << 2, Player::Two).unwrap();
        let mut results = std::collections::HashSet::new();
        for _ in 0..200 {
            results.insert(rollout(&o_board, 0.0, &mut rng) as i8);
        }
        assert!(results.contains(&-1), "X wins some random playouts, which is -1 for O: {results:?}");
    }

    #[test]
    fn rollouts_from_the_start_favour_neither_side_much_and_always_finish() {
        let mut rng = Rng::new(5);
        let total: f64 = (0..2000).map(|_| rollout(&Board::new(), 0.9, &mut rng)).sum();
        assert!(total.abs() < 400.0, "{total}");
    }
}
