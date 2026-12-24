//! 600 generated tactical puzzles (`tests/puzzles.json`, made by `examples/make_puzzles.rs` with the brute-force solver in
//! `tests/brute.rs`). The search must not just like the right move, it must prove the outcome.

mod brute;
mod common;

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use uttt_core::{Board, Move, Player};
use uttt_mcts::{Search, SearchConfig};
use uttt_nn::Network;

struct Puzzle {
    kind: String,
    board: Board,
    answers: Vec<Move>,
}

fn puzzles() -> Vec<Puzzle> {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/puzzles.json")).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    json.as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let masks = |key: &str| -> [u16; 9] {
                let v: Vec<u16> = p[key].as_array().unwrap().iter().map(|m| m.as_u64().unwrap() as u16).collect();
                v.try_into().unwrap()
            };
            let to_move = if p["toMove"] == "x" { Player::One } else { Player::Two };
            let board = Board::from_parts(masks("x"), masks("o"), p["active"].as_u64().unwrap() as u16, to_move).unwrap();
            let answers = p["answers"].as_array().unwrap().iter().map(|m| Move::new(m.as_u64().unwrap() as usize)).collect();
            Puzzle { kind: p["kind"].as_str().unwrap().to_string(), board, answers }
        })
        .collect()
}

fn of_kind(kind: &str) -> Vec<Puzzle> {
    puzzles().into_iter().filter(|p| p.kind == kind).collect()
}

fn config(seed: u64) -> SearchConfig {
    SearchConfig { seed, ..SearchConfig::default() }
}

/// runs a single threaded search until it settles the root or does `limit` iterations
fn solve(board: Board, seed: u64, limit: u64, policy: Option<Arc<Network>>, value: Option<Arc<Network>>) -> Search {
    let search = Search::new(board, config(seed), policy, value).unwrap();
    let mut worker = search.worker();
    search.run_worker(&mut worker, Some(limit));
    search
}

/// the search must play a move it has proved to win. That is one of the puzzle's wins in two, or (the solver proves
/// whatever forced win it meets first, not the shortest) a longer forced win, which the brute-force solver confirms.
fn assert_plays_a_forced_win(search: &Search, p: &Puzzle, what: &str) {
    let best = search.best_move();
    let child = search.stats().children.into_iter().find(|c| c.mv == best).unwrap();
    assert_eq!(child.proven, Some(1), "{what}: {best:?} is not a proved win\n{:?}", p.board);
    assert!(
        p.answers.contains(&best) || brute::move_forces_win_within(&p.board, best, 3, p.board.to_move()),
        "{what}: {best:?} does not force a win within three moves\n{:?}",
        p.board
    );
}

#[test]
fn the_fixture_has_every_kind_and_agrees_with_the_brute_force_solver() {
    let all = puzzles();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for (i, p) in all.iter().enumerate() {
        *counts.entry(p.kind.as_str()).or_default() += 1;
        let b = &p.board;
        assert!(!b.is_over(), "puzzle {i}");
        match p.kind.as_str() {
            "win1" => assert_eq!(p.answers, brute::wins_now(b), "puzzle {i}"),
            "win2" => {
                assert!(brute::wins_now(b).is_empty(), "puzzle {i}");
                assert_eq!(p.answers, brute::forced_wins_in_two(b), "puzzle {i}");
                assert!(!p.answers.is_empty());
            }
            "lost2" => assert!(brute::wins_now(b).is_empty() && brute::every_reply_loses_in_one(b), "puzzle {i}"),
            "defend" => {
                assert!(brute::wins_now(b).is_empty(), "puzzle {i}");
                assert_eq!(p.answers, brute::safe_moves(b), "puzzle {i}");
                assert!(!p.answers.is_empty() && p.answers.len() < b.legal_moves().len(), "puzzle {i}");
            }
            other => panic!("unknown kind {other}"),
        }
    }
    for kind in ["win1", "win2", "lost2", "defend"] {
        assert!(counts.get(kind).copied().unwrap_or(0) >= 100, "{counts:?}");
    }
    let x_to_move = all.iter().filter(|p| p.board.to_move() == Player::One).count();
    assert!(x_to_move > 100 && x_to_move < all.len() - 100, "both colours should be to move in many puzzles");
}

#[test]
fn every_win_in_one_is_known_before_the_search_starts() {
    for (i, p) in of_kind("win1").iter().enumerate() {
        let search = Search::new(p.board, config(i as u64), None, None).unwrap();
        assert!(search.is_settled(), "win1 puzzle {i}\n{:?}", p.board);
        assert!(p.answers.contains(&search.best_move()), "win1 puzzle {i}");
    }
}

#[test]
fn every_win_in_two_is_proved_and_played() {
    let mut needed = Vec::new();
    for (i, p) in of_kind("win2").iter().enumerate() {
        let search = solve(p.board, i as u64, 500_000, None, None);
        let stats = search.stats();
        assert_eq!(stats.proven, Some(1), "win2 puzzle {i}: not proved after {} iterations\n{:?}", stats.iterations, p.board);
        assert_plays_a_forced_win(&search, p, &format!("win2 puzzle {i}"));
        needed.push(stats.iterations);
    }
    needed.sort_unstable();
    eprintln!("iterations to prove a win in two: median {}, worst {}", needed[needed.len() / 2], needed.last().unwrap());
}

#[test]
fn every_position_lost_in_two_is_proved_lost() {
    for (i, p) in of_kind("lost2").iter().enumerate() {
        let search = solve(p.board, i as u64, 500_000, None, None);
        assert_eq!(search.stats().proven, Some(-1), "lost2 puzzle {i}\n{:?}", p.board);
        assert!(p.board.is_legal(search.best_move()), "lost2 puzzle {i}: it still has to move");
    }
}

#[test]
fn the_search_never_hands_the_opponent_a_win_in_one_when_it_can_avoid_it() {
    for (i, p) in of_kind("defend").iter().enumerate() {
        let search = solve(p.board, i as u64, 20_000, None, None);
        let best = search.best_move();
        assert!(p.answers.contains(&best), "defend puzzle {i}: {best:?} lets the opponent win; safe: {:?}\n{:?}", p.answers, p.board);
    }
}

#[test]
fn wins_in_two_are_proved_by_eight_threads_sharing_the_tree() {
    for (i, p) in of_kind("win2").iter().enumerate().step_by(3) {
        let search = Search::new(p.board, config(i as u64), None, None).unwrap();
        search.run(8, Some(std::time::Duration::from_secs(20)), None);
        assert_eq!(search.stats().proven, Some(1), "win2 puzzle {i}");
        assert_plays_a_forced_win(&search, p, &format!("win2 puzzle {i}, 8 threads"));
    }
}

#[test]
fn with_bob_and_frank_the_tactics_are_still_proved() {
    let (policy, value) = (common::frank(), common::bob_value());
    for (i, p) in of_kind("win2").iter().enumerate().step_by(5) {
        let search = solve(p.board, i as u64, 500_000, Some(policy.clone()), Some(value.clone()));
        assert_eq!(search.stats().proven, Some(1), "win2 puzzle {i} with networks");
        assert_plays_a_forced_win(&search, p, &format!("win2 puzzle {i} with networks"));
    }
    for (i, p) in of_kind("defend").iter().enumerate().step_by(5) {
        let search = solve(p.board, i as u64, 20_000, Some(policy.clone()), Some(value.clone()));
        assert!(p.answers.contains(&search.best_move()), "defend puzzle {i} with networks");
    }
}

/// the calibrated stupidity makes a bot weaker by picking lesser moves, not by blundering: up to the guard (80) it never
/// plays a move that lets the opponent win at once when a safe move exists (the "defend" puzzles), however often it is
/// asked
#[test]
fn a_stupid_bot_still_never_hands_over_a_win_in_one() {
    for stupidity in [25, 50, 75] {
        let mut bad = 0;
        let mut asked = 0;
        for (i, p) in of_kind("defend").iter().enumerate().step_by(2) {
            let config = SearchConfig { stupidity, ..config(i as u64) };
            let search = Search::new(p.board, config, None, None).unwrap();
            let mut worker = search.worker();
            search.run_worker(&mut worker, Some(10_000));
            let mut rng = uttt_mcts::Rng::new(i as u64);
            for _ in 0..20 {
                asked += 1;
                if !p.answers.contains(&search.choose_move(&mut rng)) {
                    bad += 1;
                }
            }
        }
        assert_eq!(bad, 0, "stupidity {stupidity}: {bad} of {asked} choices handed the opponent a win in one");
    }
}
