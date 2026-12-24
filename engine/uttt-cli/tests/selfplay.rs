//! Self-play data: the `.utg` files the trainer reads.

use std::path::PathBuf;
use std::time::Duration;

use uttt_cli::selfplay::{next_id, read_game, run, SelfPlay};
use uttt_core::{CELLS, CHANNELS, INPUT_SIZE};
use uttt_mcts::SearchConfig;

fn options(out: PathBuf, games: u32, first_id: u64) -> SelfPlay {
    SelfPlay {
        out,
        games,
        first_id,
        iterations: Some(500),
        time: None,
        threads: 1,
        jobs: 2,
        policy: None,
        sampled_plies: 8,
        max_time: None,
        seed: 3,
        config: SearchConfig::default(),
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("uttt-selfplay-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn games_are_written_in_the_format_the_trainer_reads() {
    let dir = temp_dir("format");
    let summary = run(&options(dir.clone(), 3, 1), &|_, _| {}).unwrap();
    assert_eq!(summary.games, 3);
    assert_eq!(summary.x_wins + summary.o_wins + summary.draws, 3);
    let mut positions = 0;
    for id in 1..=3 {
        let (n, floats) = read_game(&dir.join(format!("game_{id}.utg"))).unwrap();
        positions += n as u64;
        let (inputs, rest) = floats.split_at(n * INPUT_SIZE);
        let (policies, rest) = rest.split_at(n * CELLS);
        let (values, search_values) = rest.split_at(n);
        for i in 0..n {
            let input = &inputs[i * INPUT_SIZE..(i + 1) * INPUT_SIZE];
            let policy = &policies[i * CELLS..(i + 1) * CELLS];
            let total: f32 = policy.iter().sum();
            assert!((total - 1.0).abs() < 1e-4, "game {id} position {i}: policy sums to {total}");
            for cell in 0..CELLS {
                let playable = input[cell * CHANNELS + 2] == 1.0 && input[cell * CHANNELS + 3] == 1.0;
                assert!(policy[cell] == 0.0 || playable, "game {id} position {i}: weight on a cell that cannot be played");
            }
            assert!([-1.0, 0.0, 1.0].contains(&values[i]));
            assert!((-1.0..=1.0).contains(&search_values[i]));
            if i > 0 {
                assert_eq!(values[i], -values[i - 1], "the result flips with the player to move");
            }
        }
        assert!(n > 10);
    }
    assert_eq!(positions, summary.positions);
    assert_eq!(next_id(&dir), 4, "a later run continues with the next id");
    assert!(std::fs::read_dir(&dir).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".tmp")), "no temporary files left");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_same_seed_gives_the_same_games_and_a_time_limit_stops_new_games() {
    let (a, b) = (temp_dir("seed-a"), temp_dir("seed-b"));
    run(&options(a.clone(), 2, 1), &|_, _| {}).unwrap();
    run(&options(b.clone(), 2, 1), &|_, _| {}).unwrap();
    for id in 1..=2 {
        let name = format!("game_{id}.utg");
        assert_eq!(std::fs::read(a.join(&name)).unwrap(), std::fs::read(b.join(&name)).unwrap());
    }
    let c = temp_dir("limit");
    let summary = run(&SelfPlay { max_time: Some(Duration::ZERO), ..options(c.clone(), 50, 1) }, &|_, _| {}).unwrap();
    assert_eq!(summary.games, 0, "no game starts after the time is up");
    for d in [a, b] {
        std::fs::remove_dir_all(d).unwrap();
    }
    let _ = std::fs::remove_dir_all(c);
}
