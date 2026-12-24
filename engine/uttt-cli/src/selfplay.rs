//! Self-play: the engine plays itself and writes every game as training data, in the `.utg` format the trainer reads
//! (`tools/train/uttt_data.py`, the Java `TrainingData`): magic "UTTG", i32 version 2, i32 n, then f32 inputs[n][324],
//! policy[n][81], value[n], searchValue[n], little endian, one file per game.
//!
//! For every position: the encoded position, how the search spread its visits over the moves (the policy target), how
//! the game ended for the player to move (1, 0, -1) and what the search thought of the position (-1 to 1, for the player
//! to move). The first `sampled_plies` moves of a game are drawn in proportion to the visits, so games differ; after that
//! the search's best move is played. One search is kept through the whole game (tree reuse).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

use uttt_core::{Board, Outcome, Player, CELLS, INPUT_SIZE};
use uttt_mcts::{Rng, Search, SearchConfig};
use uttt_nn::Network;

const MAGIC: i32 = 0x4754_5455; // "UTTG" read as a little-endian int
const VERSION: i32 = 2;

#[derive(Clone)]
pub struct SelfPlay {
    pub out: PathBuf,
    pub games: u32,
    /// the id of the first game file (`game_<id>.utg`); the next ones follow
    pub first_id: u64,
    pub iterations: Option<u64>,
    pub time: Option<Duration>,
    /// threads per game
    pub threads: usize,
    /// games played at the same time
    pub jobs: usize,
    pub policy: Option<Arc<Network>>,
    pub sampled_plies: u32,
    /// no new game is started after this much time (games in progress are finished)
    pub max_time: Option<Duration>,
    pub seed: u64,
    pub config: SearchConfig,
}

/// one position of a game, before the result is known
struct Record {
    input: [f32; INPUT_SIZE],
    policy: [f32; CELLS],
    mover: Player,
    search_value: f32,
}

/// plays one game; returns its positions with their targets, and the outcome
fn play_game(opts: &SelfPlay, seed: u64) -> (Vec<Record>, Outcome) {
    let mut board = Board::new();
    let mut rng = Rng::new(seed);
    let mut records = Vec::new();
    let mut search: Option<Search> = None;
    let mut ply = 0u32;
    while !board.is_over() {
        let reusable = search.as_mut().is_some_and(|s| s.advance_to(&board) && uttt_mcts::has_room(s));
        if !reusable {
            let config = SearchConfig { seed: seed.wrapping_mul(1000).wrapping_add(u64::from(ply)), ..opts.config.clone() };
            search = Some(Search::new(board, config, opts.policy.clone(), None).expect("the game is not over"));
        }
        let s = search.as_ref().unwrap();
        if opts.threads <= 1 && opts.time.is_none() {
            // one thread and an iteration budget: reproducible from the seed
            let mut worker = s.worker();
            s.run_worker(&mut worker, opts.iterations);
        } else {
            s.run(opts.threads, opts.time, opts.iterations);
        }
        let stats = s.stats();
        // the policy target: the share of the visits each move got (even if the search proved the result early)
        let mut policy = [0.0f32; CELLS];
        let total: u32 = stats.children.iter().map(|c| c.visits).sum();
        for c in &stats.children {
            policy[c.mv.cell()] = if total > 0 { c.visits as f32 / total as f32 } else { 1.0 / stats.children.len() as f32 };
        }
        // the search's value: a proved result, or the children's average weighted by visits
        let search_value = match stats.proven {
            Some(p) => f32::from(p),
            None if total > 0 => (stats.children.iter().map(|c| f64::from(c.visits) * c.value).sum::<f64>() / f64::from(total)) as f32,
            None => 0.0,
        };
        records.push(Record { input: board.encode(), policy, mover: board.to_move(), search_value });
        let m = if ply < opts.sampled_plies && total > 0 {
            let mut target = rng.below(total as usize) as u32;
            stats.children.iter().find(|c| {
                if target < c.visits {
                    true
                } else {
                    target -= c.visits;
                    false
                }
            }).map(|c| c.mv).unwrap_or_else(|| s.best_move())
        } else {
            s.best_move()
        };
        board.play(m);
        ply += 1;
    }
    (records, board.outcome())
}

/// writes a game file atomically (a temporary file renamed into place, so a crash never leaves half a game)
fn write_game(dir: &Path, id: u64, records: &[Record], outcome: Outcome) -> std::io::Result<()> {
    let n = records.len();
    let mut bytes = Vec::with_capacity(12 + 4 * n * (INPUT_SIZE + CELLS + 2));
    for v in [MAGIC, VERSION, n as i32] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut floats = |values: &mut dyn Iterator<Item = f32>| {
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    };
    floats(&mut records.iter().flat_map(|r| r.input));
    floats(&mut records.iter().flat_map(|r| r.policy));
    floats(&mut records.iter().map(|r| match outcome {
        Outcome::Win(p) if p == r.mover => 1.0,
        Outcome::Win(_) => -1.0,
        _ => 0.0,
    }));
    floats(&mut records.iter().map(|r| r.search_value));
    let tmp = dir.join(format!(".game_{id}.utg.tmp"));
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, dir.join(format!("game_{id}.utg")))
}

/// what a run produced
#[derive(Clone, Copy, Debug, Default)]
pub struct Summary {
    pub games: u32,
    pub positions: u64,
    pub x_wins: u32,
    pub o_wins: u32,
    pub draws: u32,
}

/// plays the games, `jobs` at a time; `progress` hears about every finished game
pub fn run(opts: &SelfPlay, progress: &(dyn Fn(&Summary, Duration) + Sync)) -> std::io::Result<Summary> {
    std::fs::create_dir_all(&opts.out)?;
    let start = Instant::now();
    let next = AtomicU32::new(0);
    let (positions, x_wins, o_wins, draws, done) =
        (AtomicU64::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
    let error = std::sync::Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..opts.jobs.max(1) {
            scope.spawn(|| loop {
                if opts.max_time.is_some_and(|t| start.elapsed() >= t) {
                    break;
                }
                let game = next.fetch_add(1, Relaxed);
                if game >= opts.games {
                    break;
                }
                let id = opts.first_id + u64::from(game);
                let (records, outcome) = play_game(opts, opts.seed ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                if let Err(e) = write_game(&opts.out, id, &records, outcome) {
                    *error.lock().unwrap() = Some(e);
                    break;
                }
                positions.fetch_add(records.len() as u64, Relaxed);
                match outcome {
                    Outcome::Win(Player::One) => x_wins.fetch_add(1, Relaxed),
                    Outcome::Win(Player::Two) => o_wins.fetch_add(1, Relaxed),
                    _ => draws.fetch_add(1, Relaxed),
                };
                done.fetch_add(1, Relaxed);
                let summary = Summary {
                    games: done.load(Relaxed),
                    positions: positions.load(Relaxed),
                    x_wins: x_wins.load(Relaxed),
                    o_wins: o_wins.load(Relaxed),
                    draws: draws.load(Relaxed),
                };
                progress(&summary, start.elapsed());
            });
        }
    });
    if let Some(e) = error.into_inner().unwrap() {
        return Err(e);
    }
    Ok(Summary {
        games: done.into_inner(),
        positions: positions.into_inner(),
        x_wins: x_wins.into_inner(),
        o_wins: o_wins.into_inner(),
        draws: draws.into_inner(),
    })
}

/// the next free game id in a directory (one more than the largest `game_<id>.utg`), so runs can add to earlier data
pub fn next_id(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok()?.file_name().to_str()?.strip_prefix("game_")?.strip_suffix(".utg")?.parse::<u64>().ok())
                .max()
                .map_or(1, |m| m + 1)
        })
        .unwrap_or(1)
}

/// for tests: reads a game file back (inputs, policies, values, search values)
pub fn read_game(path: &Path) -> std::io::Result<(usize, Vec<f32>)> {
    let bytes = std::fs::read(path)?;
    let int = |at: usize| i32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    assert_eq!(int(0), MAGIC);
    assert_eq!(int(4), VERSION);
    let n = int(8) as usize;
    let floats = bytes[12..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
    assert_eq!(floats.len(), n * (INPUT_SIZE + CELLS + 2));
    Ok((n, floats))
}
