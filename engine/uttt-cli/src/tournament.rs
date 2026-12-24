//! Plays opponents against each other to check that they are ordered by strength: `uttt-cli tournament <presets.json>`.
//!
//! Every search runs on one thread with a fixed iteration budget (of new iterations: each side reuses its tree between
//! moves, as the real engine does) and a seed, so results do not depend on the machine and any game can be replayed; the
//! games themselves run in parallel on all cores.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use uttt_core::{Board, Outcome, Player};
use uttt_mcts::{Rng, Search, SearchConfig};
use uttt_nn::Network;

/// one opponent as the tournament plays it
#[derive(Clone)]
pub struct Contender {
    pub id: String,
    pub name: String,
    pub iterations: u64,
    pub config: SearchConfig,
    pub policy: Option<Arc<Network>>,
}

/// reads the presets file of the website; `models` holds `<base>/policyNetwork.uttn` for the network bases
pub fn load_presets(file: &Path, models: &Path) -> Result<Vec<Contender>, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let json: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    let list = json["presets"].as_array().ok_or("the file needs a presets list")?;
    let mut networks: std::collections::HashMap<String, Arc<Network>> = Default::default();
    list.iter()
        .map(|p| {
            let id = p["id"].as_str().ok_or("a preset needs an id")?.to_string();
            let base = p["base"].as_str().unwrap_or("plain");
            let policy = if base == "plain" {
                None
            } else {
                if !networks.contains_key(base) {
                    let path = models.join(base).join("policyNetwork.uttn");
                    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                    networks.insert(base.to_string(), Arc::new(Network::read(&bytes).map_err(|e| e.to_string())?));
                }
                Some(networks[base].clone())
            };
            let config = crate::search_config(p)?;
            Ok(Contender {
                name: p["name"].as_str().unwrap_or(&id).to_string(),
                id,
                iterations: p["iterations"].as_u64().ok_or("a preset needs iterations")?,
                config,
                policy,
            })
        })
        .collect()
}

/// plays one game; returns the result for `a`: 1 won, 0 drawn, -1 lost
pub fn play_game(a: &Contender, b: &Contender, a_plays_x: bool, seed: u64) -> i32 {
    let mut board = Board::new();
    let mut rng = Rng::new(seed);
    let mut ply = 0u64;
    // each side keeps its search between its moves (tree reuse), as the engine does in the browser and the protocol
    let mut searches: [Option<Search>; 2] = [None, None];
    while !board.is_over() {
        let x_to_move = board.to_move() == Player::One;
        let a_to_move = x_to_move == a_plays_x;
        let who = if a_to_move { a } else { b };
        let slot = &mut searches[usize::from(!a_to_move)];
        let reusable = slot.as_mut().is_some_and(|s| s.advance_to(&board) && uttt_mcts::has_room(s));
        if !reusable {
            let config = SearchConfig { seed: seed.wrapping_mul(1000).wrapping_add(ply), ..who.config.clone() };
            *slot = Some(Search::new(board, config, who.policy.clone(), None).expect("the game is not over"));
        }
        let search = slot.as_ref().unwrap();
        let mut worker = search.worker();
        search.run_worker(&mut worker, Some(who.iterations));
        board.play(search.choose_move(&mut rng));
        ply += 1;
    }
    match board.outcome() {
        Outcome::Win(p) if (p == Player::One) == a_plays_x => 1,
        Outcome::Win(_) => -1,
        _ => 0,
    }
}

/// the result of one pairing, from the point of view of `stronger` (the later one in the list)
#[derive(Clone, Debug, Default)]
pub struct PairResult {
    pub stronger: String,
    pub weaker: String,
    pub wins: u32,
    pub losses: u32,
    pub draws: u32,
}

impl PairResult {
    /// the stronger side's score, draws counting half
    pub fn score(&self) -> f64 {
        let games = self.wins + self.losses + self.draws;
        if games == 0 { 0.0 } else { (f64::from(self.wins) + 0.5 * f64::from(self.draws)) / f64::from(games) }
    }

    pub fn to_json(&self) -> Value {
        json!({"stronger": self.stronger, "weaker": self.weaker, "wins": self.wins, "losses": self.losses, "draws": self.draws, "score": self.score()})
    }
}

/// plays `games` games for each pair (colours alternate), on `jobs` threads; `progress` is told about every finished game
pub fn run(pairs: &[(Contender, Contender)], games: u32, jobs: usize, progress: &(dyn Fn(usize, usize) + Sync)) -> Vec<PairResult> {
    // the most expensive games first (by search budget), so the long ones do not start last and leave cores idle at the end
    let mut tasks: Vec<(usize, u32)> = (0..pairs.len()).flat_map(|p| (0..games).map(move |g| (p, g))).collect();
    let cost = |p: usize| pairs[p].0.iterations + pairs[p].1.iterations;
    tasks.sort_by_key(|&(p, g)| (std::cmp::Reverse(cost(p)), p, g));
    let results = Mutex::new(
        pairs.iter().map(|(s, w)| PairResult { stronger: s.id.clone(), weaker: w.id.clone(), ..Default::default() }).collect::<Vec<_>>(),
    );
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..jobs.max(1) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(&(pair, game)) = tasks.get(i) else { break };
                let (stronger, weaker) = &pairs[pair];
                let seed = 0x5EED_0000 + (pair as u64) * 10_000 + u64::from(game);
                let result = play_game(stronger, weaker, game % 2 == 0, seed);
                {
                    let mut r = results.lock().unwrap();
                    match result {
                        1 => r[pair].wins += 1,
                        -1 => r[pair].losses += 1,
                        _ => r[pair].draws += 1,
                    }
                }
                progress(done.fetch_add(1, Relaxed) + 1, tasks.len());
            });
        }
    });
    results.into_inner().unwrap()
}
