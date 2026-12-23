//! The search from the outside: the Java `MCTSEvaluatorTest` puzzles and behaviour, plus what the Rust engine adds.

mod common;

use std::time::{Duration, Instant};

use common::*;
use uttt_core::{Board, Move, Player};
use uttt_mcts::{Search, SearchConfig, SearchError};

#[test]
fn a_win_in_one_is_known_before_the_first_iteration() {
    let search = Search::new(win_in_one(), plain(1), None, None).unwrap();
    assert!(search.is_settled(), "the root's children are created settled, and the root must hear about it");
    assert_eq!(search.best_move(), mv(WIN_IN_ONE_MOVE));
    assert_eq!(search.stats().proven, Some(1));
}

#[test]
fn a_search_stops_at_once_when_the_outcome_is_proven() {
    // the Java aSearchStopsEarlyOnceTheOutcomeIsProven: 10 seconds were asked for
    let search = Search::new(win_in_one(), plain(2), None, None).unwrap();
    let start = Instant::now();
    search.run(4, Some(Duration::from_secs(10)), None);
    assert!(start.elapsed() < Duration::from_secs(1), "took {:?}", start.elapsed());
    assert_eq!(search.best_move(), mv(WIN_IN_ONE_MOVE));
}

#[test]
fn it_finds_the_move_that_forces_the_opponent_to_hand_over_the_win() {
    // the Java forceOPlaySoXCanWin puzzle, single threaded and reproducible
    let search = single_threaded(force_o_so_x_wins(), plain(3), 30_000);
    assert_eq!(search.best_move(), mv(FORCING_MOVE), "{:?}", search.stats().children);
}

#[test]
fn the_forced_win_is_proved_not_just_guessed() {
    // X moves, O has two replies, each lets X win at once: a win in three moves. The Java engine never proved this,
    // because a node settled while being expanded did not pass its proof on to its parent.
    let board = force_o_so_x_wins();
    let search = Search::new(board, plain(4), None, None).unwrap();
    assert!(!search.is_settled(), "no move wins on the spot");
    let mut worker = search.worker();
    search.run_worker(&mut worker, Some(1_000_000));
    assert!(search.is_settled(), "the search should prove the win and stop");
    assert!(search.iterations() < 100_000, "it should prove it quickly, took {}", search.iterations());
    let stats = search.stats();
    assert_eq!(stats.proven, Some(1));
    let forcing = stats.children.iter().find(|c| c.mv == mv(FORCING_MOVE)).unwrap();
    assert_eq!(forcing.proven, Some(1));
    assert_eq!(search.best_move(), mv(FORCING_MOVE));
}

#[test]
fn the_loser_of_a_forced_win_knows_it_is_lost_and_still_plays_a_legal_move() {
    let mut board = force_o_so_x_wins();
    board.play(mv(FORCING_MOVE)); // O to move, both replies lose
    let search = single_threaded(board, plain(5), 200_000);
    assert_eq!(search.stats().proven, Some(-1));
    assert!(search.stats().children.iter().all(|c| c.proven == Some(-1)));
    assert!(board.is_legal(search.best_move()));
}

#[test]
fn the_puzzle_is_solved_with_eight_threads_too() {
    let search = Search::new(force_o_so_x_wins(), plain(6), None, None).unwrap();
    search.run(8, Some(Duration::from_secs(5)), None);
    assert!(search.is_settled());
    assert_eq!(search.best_move(), mv(FORCING_MOVE));
}

#[test]
fn a_single_threaded_search_with_a_seed_is_reproducible() {
    let a = single_threaded(Board::new(), plain(7), 20_000).stats();
    let b = single_threaded(Board::new(), plain(7), 20_000).stats();
    assert_eq!(a, b);
    let c = single_threaded(Board::new(), plain(8), 20_000).stats();
    assert_ne!(a.children, c.children, "a different seed gives a different search");
}

#[test]
fn the_iteration_limit_is_exact_with_one_thread_and_a_floor_with_many() {
    assert_eq!(single_threaded(Board::new(), plain(9), 1234).iterations(), 1234);
    let search = Search::new(Board::new(), plain(10), None, None).unwrap();
    search.run(8, None, Some(5_000));
    assert!((5_000..5_000 + 8).contains(&search.iterations()), "{}", search.iterations());
}

#[test]
fn a_time_limit_is_kept() {
    let search = Search::new(Board::new(), plain(11), None, None).unwrap();
    let start = Instant::now();
    search.run(4, Some(Duration::from_millis(300)), None);
    let took = start.elapsed();
    assert!(took >= Duration::from_millis(300) && took < Duration::from_millis(600), "{took:?}");
    assert!(search.iterations() > 1000);
}

#[test]
fn stop_ends_a_search_run_on_other_threads() {
    let search = Search::new(Board::new(), plain(12), None, None).unwrap();
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..4)
            .map(|_| {
                s.spawn(|| {
                    let mut w = search.worker();
                    search.run_worker(&mut w, None);
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(100));
        search.stop();
        let start = Instant::now();
        for w in workers {
            w.join().unwrap();
        }
        assert!(start.elapsed() < Duration::from_millis(200));
    });
    assert!(search.iterations() > 0);
}

#[test]
fn the_statistics_add_up() {
    let search = single_threaded(Board::new(), plain(13), 10_000);
    let stats = search.stats();
    assert_eq!(stats.iterations, 10_000);
    assert_eq!(stats.root_visits, 10_000);
    assert_eq!(stats.children.len(), 81);
    assert_eq!(stats.children.iter().map(|c| u64::from(c.visits)).sum::<u64>(), 10_000);
    assert!(stats.children.iter().all(|c| (-1.0..=1.0).contains(&c.value)));
    assert!(stats.max_depth >= 3);
    assert!(stats.nodes > 81 && stats.nodes <= stats.node_capacity);
    assert!(!stats.tree_full);
    assert!(stats.children.iter().all(|c| c.prior.is_none()), "no policy network, no priors");
    // the principal variation is a legal line that starts with the most visited move
    let most_visited = stats.children.iter().max_by_key(|c| c.visits).unwrap().mv;
    assert_eq!(stats.principal_variation.first(), Some(&most_visited));
    assert!(Board::from_moves(&stats.principal_variation).is_ok());
    assert_eq!(search.best_move(), most_visited);
}

#[test]
fn the_root_value_has_the_sign_of_the_player_to_move() {
    // the sign conventions: X to move with a forced win looks good for X, and the same position with O to move (after
    // X's winning move) looks bad for O
    let winning = single_threaded(force_o_so_x_wins(), plain(14), 5_000).stats();
    assert!(winning.root_value > 0.3, "{}", winning.root_value);
    let mut board = force_o_so_x_wins();
    board.play(mv(FORCING_MOVE));
    let losing = single_threaded(board, plain(15), 5_000).stats();
    assert!(losing.root_value < -0.3, "{}", losing.root_value);
}

#[test]
fn a_full_tree_keeps_searching_and_still_answers() {
    // the pool is rounded up to one chunk (65,536 nodes); 200,000 iterations need far more than that
    let config = SearchConfig { max_nodes: 100, ..plain(16) };
    let search = Search::new(Board::new(), config, None, None).unwrap();
    search.run(4, None, Some(200_000));
    let stats = search.stats();
    assert_eq!(stats.node_capacity, 65_536);
    assert!(stats.tree_full, "{} nodes of {}", stats.nodes, stats.node_capacity);
    assert!(stats.iterations >= 200_000, "the search goes on after the tree is full");
    assert!(Board::new().is_legal(search.best_move()));
}

#[test]
fn a_finished_game_cannot_be_searched() {
    let mut board = win_in_one();
    board.play(mv(WIN_IN_ONE_MOVE));
    assert_eq!(Search::new(board, plain(17), None, None).err(), Some(SearchError::GameOver));
}

#[test]
fn the_search_always_answers_with_a_legal_move() {
    let mut rng = uttt_mcts::Rng::new(18);
    for game in 0..100 {
        let mut board = Board::new();
        let plies = rng.below(60);
        for _ in 0..plies {
            if board.is_over() {
                break;
            }
            let moves = board.legal_moves();
            board.play(moves[rng.below(moves.len())]);
        }
        if board.is_over() {
            continue;
        }
        let search = single_threaded(board, plain(game), 300);
        let m = search.best_move();
        assert!(board.is_legal(m), "game {game}: {m:?} is not legal in\n{board:?}");
    }
}

#[test]
fn it_takes_an_immediate_sub_board_win_for_o_as_well() {
    // a colour check: O to move, O can win the game at once in sub board 4
    let board = board(
        [
            "OOO ... ...",
            "... ... ...",
            "... ... ...",
            "... OO. ...",
            "... X.X ...",
            "... ..X ...",
            "... ... OOO",
            "... ... ...",
            "... ... X.X",
        ],
        4,
        Player::Two,
    );
    let search = Search::new(board, plain(19), None, None).unwrap();
    assert!(search.is_settled());
    assert_eq!(search.best_move(), Move::from_coords(1, 1, 0, 2));
}

#[test]
fn the_bot_plays_a_whole_game_against_itself() {
    let mut board = Board::new();
    let mut plies = 0;
    while !board.is_over() {
        let search = Search::new(board, plain(plies), None, None).unwrap();
        search.run(4, None, Some(2_000));
        let m = search.best_move();
        board.play(m);
        plies += 1;
    }
    assert!(plies <= 81);
}

/// plays the search (a few thousand iterations a move) against uniformly random moves; returns the search's wins
fn wins_against_random(games: u64, iterations: u64) -> u64 {
    let mut rng = uttt_mcts::Rng::new(99);
    let mut wins = 0;
    for game in 0..games {
        let search_plays = if game % 2 == 0 { Player::One } else { Player::Two };
        let mut board = Board::new();
        while !board.is_over() {
            let m = if board.to_move() == search_plays {
                single_threaded(board, plain(game * 1000 + u64::from(board.legal_moves().len() as u8)), iterations).best_move()
            } else {
                let moves = board.legal_moves();
                moves[rng.below(moves.len())]
            };
            board.play(m);
        }
        wins += u64::from(board.outcome() == uttt_core::Outcome::Win(search_plays));
    }
    wins
}

/// the strength smoke test: the sign conventions, selection and back propagation can all be subtly wrong while every
/// tactic is still proved, because the solver does not need the averages. Playing strength needs them.
#[test]
fn a_short_search_beats_a_random_player_nearly_every_game() {
    let wins = wins_against_random(12, 2_000);
    assert!(wins >= 11, "the search won only {wins} of 12 games against random moves");
}
