//! Thousands of random games, every position checked twice over: against a naive second implementation of the rules
//! (written the way the Java code does it, see `common::NaiveBoard`) and against invariants that must hold in any
//! reachable position. The Java suite checks hand-picked positions; this checks about 150,000.

mod common;

use common::{code, random_game, NaiveBoard, Rng, IN_PROGRESS};
use uttt_core::{Board, Move, Outcome, Player, ALL_BOARDS};

const GAMES: usize = 3000;

#[test]
fn the_bitboards_agree_with_the_naive_rules_in_every_position() {
    let mut rng = Rng::new(1);
    let mut positions = 0;
    for game in 0..GAMES {
        let (moves, boards) = random_game(&mut rng);
        let mut naive = NaiveBoard::new();
        for (ply, board) in boards.iter().enumerate() {
            let at = format!("game {game}, ply {ply}\n{board:?}");
            assert_eq!(board.to_move() == Player::One, naive.x_to_move, "{at}");
            assert_eq!(code(board.outcome()), naive.evaluate(), "{at}");
            for major in 0..9 {
                assert_eq!(code(board.sub_board(major)), naive.sub_board(major), "sub board {major}, {at}");
                assert_eq!(board.is_active(major), naive.active[major], "activity of sub board {major}, {at}");
            }
            let open: Vec<usize> = board.open_cells().iter().map(|m| m.cell()).collect();
            assert_eq!(open, naive.actions(), "{at}");
            for cell in 0..81 {
                let expected = match naive.cells[cell / 9][cell % 9] {
                    1 => Some(Player::One),
                    -1 => Some(Player::Two),
                    _ => None,
                };
                assert_eq!(board.cell(cell), expected, "cell {cell}, {at}");
            }
            if ply < moves.len() {
                naive.play(moves[ply].cell());
            }
            positions += 1;
        }
    }
    assert!(positions > 100_000, "{positions} positions");
}

#[test]
fn invariants_hold_in_every_position() {
    let mut rng = Rng::new(2);
    for game in 0..GAMES {
        let (moves, boards) = random_game(&mut rng);
        assert!(moves.len() <= 81, "game {game} is {} moves long", moves.len());
        assert!(boards.last().unwrap().is_over(), "game {game} did not end");
        for (ply, board) in boards.iter().enumerate() {
            let at = format!("game {game}, ply {ply}\n{board:?}");
            let x: u32 = (0..9).map(|m| board.pieces(Player::One, m).count_ones()).sum();
            let o: u32 = (0..9).map(|m| board.pieces(Player::Two, m).count_ones()).sum();
            assert_eq!((x + o) as usize, ply, "one piece per move, {at}");
            assert_eq!(i64::from(x) - i64::from(o), if board.to_move() == Player::One { 0 } else { 1 }, "X moves first, {at}");
            for major in 0..9 {
                assert_eq!(board.pieces(Player::One, major) & board.pieces(Player::Two, major), 0, "{at}");
            }
            let decided = board.decided_boards();
            assert_eq!(board.active_boards() & decided, 0, "a decided sub board is never active, {at}");
            assert_eq!(board.won_boards(Player::One) & board.won_boards(Player::Two), 0, "{at}");
            let legal = board.legal_moves();
            if board.is_over() {
                assert!(legal.is_empty(), "{at}");
                assert_eq!(ply, moves.len(), "the game ends exactly once, {at}");
            } else {
                assert!(!legal.is_empty(), "an unfinished game always has a move, {at}");
                assert_ne!(board.active_boards(), 0, "{at}");
                assert_ne!(decided, ALL_BOARDS, "{at}");
                // the active sub boards are one sub board, or every undecided one
                let active = board.active_boards();
                assert!(active.count_ones() == 1 || active == ALL_BOARDS & !decided, "{at}");
                for cell in 0..81 {
                    let m = Move::new(cell);
                    assert_eq!(board.is_legal(m), legal.iter().any(|&l| l == m), "cell {cell}, {at}");
                }
                assert!(legal.as_slice().windows(2).all(|w| w[0] < w[1]), "moves in ascending order, {at}");
            }
        }
    }
}

#[test]
fn after_a_move_the_opponent_plays_where_it_was_sent_unless_that_sub_board_is_decided() {
    let mut rng = Rng::new(3);
    let mut sent_to_decided = 0;
    for _ in 0..GAMES {
        let (moves, boards) = random_game(&mut rng);
        for (ply, m) in moves.iter().enumerate() {
            let after = boards[ply + 1];
            if after.is_over() {
                continue;
            }
            let target = m.minor();
            if after.decided_boards() & (1 << target) != 0 {
                assert_eq!(after.active_boards(), ALL_BOARDS & !after.decided_boards());
                sent_to_decided += 1;
            } else {
                assert_eq!(after.active_boards(), 1 << target);
            }
        }
    }
    assert!(sent_to_decided > 1000, "random games should often send to decided sub boards ({sent_to_decided})");
}

#[test]
fn illegal_moves_never_change_a_position() {
    let mut rng = Rng::new(4);
    for _ in 0..300 {
        let (_, boards) = random_game(&mut rng);
        for board in &boards {
            for cell in 0..81 {
                let m = Move::new(cell);
                if !board.legal_moves().iter().any(|&l| l == m) {
                    let mut copy = *board;
                    assert!(copy.try_play(m).is_err());
                    assert_eq!(copy, *board);
                }
            }
        }
    }
}

#[test]
fn a_position_rebuilt_from_its_parts_is_the_same_position() {
    let mut rng = Rng::new(5);
    for _ in 0..1000 {
        let (_, boards) = random_game(&mut rng);
        for board in &boards {
            let x = std::array::from_fn(|m| board.pieces(Player::One, m));
            let o = std::array::from_fn(|m| board.pieces(Player::Two, m));
            let rebuilt = Board::from_parts(x, o, board.active_boards(), board.to_move()).unwrap();
            assert_eq!(rebuilt, *board, "{board:?}");
        }
    }
}

#[test]
fn replaying_the_moves_gives_the_same_positions() {
    let mut rng = Rng::new(6);
    for _ in 0..500 {
        let (moves, boards) = random_game(&mut rng);
        for ply in 0..=moves.len() {
            assert_eq!(Board::from_moves(&moves[..ply]).unwrap(), boards[ply]);
        }
    }
}

#[test]
fn every_kind_of_ending_happens_and_both_players_win_sometimes() {
    let mut rng = Rng::new(7);
    let (mut x, mut o, mut draws) = (0, 0, 0);
    for _ in 0..GAMES {
        let (_, boards) = random_game(&mut rng);
        match boards.last().unwrap().outcome() {
            Outcome::Win(Player::One) => x += 1,
            Outcome::Win(Player::Two) => o += 1,
            Outcome::Draw => draws += 1,
            Outcome::InProgress => panic!("unfinished game"),
        }
    }
    assert!(x > 0 && o > 0 && draws > 0, "X {x}, O {o}, draws {draws}");
    assert!(x > o, "moving first is an advantage even in random games: X {x}, O {o}");
}

#[test]
fn the_same_seed_gives_the_same_games() {
    let a: Vec<Vec<Move>> = (0..20).scan(Rng::new(8), |rng, _| Some(random_game(rng).0)).collect();
    let b: Vec<Vec<Move>> = (0..20).scan(Rng::new(8), |rng, _| Some(random_game(rng).0)).collect();
    assert_eq!(a, b);
}

#[test]
fn the_naive_reference_itself_agrees_with_hand_worked_sub_boards() {
    // guards the reference: if it were wrong, agreeing with it would mean nothing
    assert_eq!(NaiveBoard::evaluate_grid(&[0; 9]), IN_PROGRESS);
    assert_eq!(NaiveBoard::evaluate_grid(&[1, 1, 1, 0, 0, 0, 0, 0, 0]), 1);
    assert_eq!(NaiveBoard::evaluate_grid(&[-1, 0, 0, 0, -1, 0, 0, 0, -1]), -1);
    assert_eq!(NaiveBoard::evaluate_grid(&[0, 0, 1, 0, 1, 0, 1, 0, 0]), 1);
    assert_eq!(NaiveBoard::evaluate_grid(&[1, -1, 1, 1, -1, -1, -1, 1, 1]), common::DRAWN);
    assert_eq!(NaiveBoard::evaluate_grid(&[1, 0, 1, 0, -1, 0, 1, 0, 0]), IN_PROGRESS);
}
