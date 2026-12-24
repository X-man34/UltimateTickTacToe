//! The weakness slider: the Rust counterpart of the Java `StupidityTest`.

mod common;

use std::collections::HashMap;

use common::*;
use uttt_core::Move;
use uttt_mcts::stupidity::{choose, MoveStat};
use uttt_mcts::{Rng, Search, SearchConfig};

const BEST: usize = 0;
const CLOSE: usize = 1;
const BAD: usize = 2;
const LOST: usize = 3;
const WON: usize = 4;
const GUESS: usize = 5;

fn stat(cell: usize, visits: u32, value: f64, proven_win: bool, proven_loss: bool) -> MoveStat {
    MoveStat { mv: Move::new(cell), visits, value, proven_win, proven_loss }
}

/// "no choice" (the caller then plays its normal best move) is counted under this key, as the Java test counts null
const NO_CHOICE: usize = usize::MAX;

fn play(moves: &[MoveStat], stupidity: u32, times: usize) -> HashMap<usize, usize> {
    let mut rng = Rng::new(42);
    let mut counts = HashMap::new();
    for _ in 0..times {
        let key = choose(moves, stupidity, &mut rng).map_or(NO_CHOICE, |m| m.cell());
        *counts.entry(key).or_default() += 1;
    }
    counts
}

fn ordinary_position() -> Vec<MoveStat> {
    // CLOSE is 0.05 below the best: inside the margin from about stupidity 20 on (the calibrated margin is 0.096 at 50)
    vec![stat(BEST, 1000, 0.8, false, false), stat(CLOSE, 600, 0.75, false, false), stat(BAD, 200, 0.2, false, false), stat(LOST, 50, -1.0, false, true)]
}

#[test]
fn a_proven_win_is_always_played_while_the_guard_is_on() {
    let moves = [stat(BEST, 1000, 0.8, false, false), stat(WON, 3, 1.0, true, false)];
    for stupidity in [1, 30, 75] {
        assert_eq!(play(&moves, stupidity, 500), HashMap::from([(WON, 500)]), "stupidity {stupidity}");
    }
}

#[test]
fn a_proven_loss_is_never_played_while_another_move_exists() {
    for stupidity in [1, 30, 60, 75] {
        assert!(!play(&ordinary_position(), stupidity, 3000).contains_key(&LOST), "stupidity {stupidity}");
    }
}

#[test]
fn when_every_move_loses_it_leaves_the_choice_to_the_full_strength_search() {
    // below the guard: no random pick among losses; the caller plays its best move, the one that resists longest
    let moves = [stat(LOST, 10, -1.0, false, true), stat(BAD, 10, -1.0, false, true)];
    assert_eq!(choose(&moves, 50, &mut Rng::new(1)), None);
    // and a searching bot in a lost position still moves
    let mut board = force_o_so_x_wins();
    board.play(mv(FORCING_MOVE));
    let search = single_threaded(board, SearchConfig { stupidity: 50, ..plain(3) }, 200_000);
    assert_eq!(search.stats().proven, Some(-1));
    assert_eq!(search.choose_move(&mut Rng::new(4)), search.best_move());
}

#[test]
fn no_moves_no_answer() {
    assert_eq!(choose(&[], 50, &mut Rng::new(1)), None);
}

#[test]
fn a_move_outside_the_margin_is_never_chosen_but_one_inside_sometimes_is() {
    // at 50 the margin is about 0.1: 0.75 is within it of 0.8, 0.2 is not
    let counts = play(&ordinary_position(), 50, 5000);
    assert!(!counts.contains_key(&BAD), "{counts:?}");
    assert!(counts.get(&CLOSE).copied().unwrap_or(0) > 0, "{counts:?}");
    assert!(counts[&BEST] > 0);
}

#[test]
fn the_higher_the_slider_the_less_often_the_best_move_is_played() {
    let best: Vec<usize> = [5, 25, 50, 75].iter().map(|&s| play(&ordinary_position(), s, 6000).get(&BEST).copied().unwrap_or(0)).collect();
    assert!(best[0] as f64 > 0.9 * 6000.0, "a nearly clever bot plays the best move almost always: {best:?}");
    assert!(best.windows(2).all(|w| w[1] < w[0]), "the best move's share should fall with the slider: {best:?}");
}

#[test]
fn a_move_the_search_hardly_looked_at_is_not_trusted_even_if_it_looks_great() {
    let moves = [stat(BEST, 1000, 0.5, false, false), stat(GUESS, 1, 0.99, false, false)];
    let counts = play(&moves, 40, 2000);
    assert!(!counts.contains_key(&GUESS), "{counts:?}");
    // like the Java version, the lucky guess still sets the bar, so nothing qualifies and the caller's best move is played
    assert_eq!(counts, HashMap::from([(NO_CHOICE, 2000)]));
}

#[test]
fn at_the_top_of_the_slider_the_guard_is_off_and_plain_random_moves_happen() {
    let counts = play(&ordinary_position(), 100, 4000);
    assert!(counts.get(&LOST).copied().unwrap_or(0) > 0, "{counts:?}");
    assert!(counts.get(&BAD).copied().unwrap_or(0) > 0, "{counts:?}");
}

#[test]
fn the_slider_is_clamped_at_100() {
    let (a, b) = (play(&ordinary_position(), 100, 2000), play(&ordinary_position(), 250, 2000));
    assert_eq!(a, b);
}

#[test]
fn a_searching_bot_with_moderate_stupidity_still_takes_a_forced_win() {
    for seed in 0..5 {
        let config = SearchConfig { stupidity: 60, ..plain(seed) };
        let search = Search::new(win_in_one(), config, None, None).unwrap();
        search.run(2, Some(std::time::Duration::from_secs(10)), None);
        let mut rng = Rng::new(seed);
        assert_eq!(search.choose_move(&mut rng), mv(WIN_IN_ONE_MOVE));
    }
}

#[test]
fn a_stupid_bot_sometimes_plays_something_other_than_the_best_move() {
    let search = single_threaded(uttt_core::Board::new(), SearchConfig { stupidity: 70, ..plain(7) }, 20_000);
    let best = search.best_move();
    let mut rng = Rng::new(8);
    let choices: Vec<Move> = (0..200).map(|_| search.choose_move(&mut rng)).collect();
    assert!(choices.iter().any(|&m| m != best), "stupidity 70 should vary its move");
    assert!(choices.iter().all(|&m| uttt_core::Board::new().is_legal(m)));
    let clever = single_threaded(uttt_core::Board::new(), plain(7), 20_000);
    assert!((0..50).all(|_| clever.choose_move(&mut rng) == clever.best_move()), "stupidity 0 always plays the best move");
}
