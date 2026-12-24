//! The engine for the browser.
//!
//! A page runs this in a dedicated Web Worker (never on the main thread, which must not block). The worker's JavaScript:
//! 1. (threaded build only) `await initThreadPool(n)`: starts `n` more Web Workers sharing this module's memory;
//! 2. `new Engine()`, optionally `setPolicy(bytes)` / `setValue(bytes)` with `.uttn` files;
//! 3. `start(request, threads)` with a request in the `uttt-cli` protocol format (a `position` snapshot or `moves`, and
//!    optionally `c`, `policyC`, `stupidity`, `seed`, `maxNodes`, `iterations`); in the threaded build the search now runs
//!    on `threads` pool threads and `start` returns at once;
//! 4. while it runs: `stats()` for the UI, `step(n)` to run iterations on the worker itself (this is the whole search in
//!    the single-threaded build), `stop()` when the time is up or the user says so; `running()` turns false when all
//!    search threads have finished (also when the outcome is proved);
//! 5. `bestMove()`: the move to play (stupidity applied), and `stats()` for the final numbers.
//!
//! The time limit is kept by the JavaScript side: the engine core never reads a clock.

use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Arc;

use serde_json::{json, Value};
use uttt_mcts::{Rng, Search, Worker};
use uttt_nn::Network;
use wasm_bindgen::prelude::*;

#[cfg(feature = "threads")]
pub use wasm_bindgen_rayon::init_thread_pool;

/// One engine: networks that stay loaded, and the current search.
#[wasm_bindgen]
pub struct Engine {
    policy: Option<Arc<Network>>,
    value: Option<Arc<Network>>,
    search: Option<Arc<Search>>,
    /// the worker state of the calling thread, for `step`
    local: Option<Worker>,
    /// search threads still running
    active: Arc<AtomicUsize>,
    max_iterations: Option<u64>,
    rng: Rng,
    /// what the current search was made with, and whether it continues the one before
    last_signature: String,
    reused: bool,
}

impl Default for Engine {
    fn default() -> Self {
        Engine::new()
    }
}

#[wasm_bindgen]
impl Engine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Engine {
        Engine { policy: None, value: None, search: None, local: None, active: Arc::new(AtomicUsize::new(0)), max_iterations: None, rng: Rng::new(1), last_signature: String::new(), reused: false }
    }

    /// true if this build searches with shared-memory threads
    pub fn threaded() -> bool {
        cfg!(feature = "threads")
    }

    /// loads a policy network (`.uttn` bytes), or removes it with `undefined`
    #[wasm_bindgen(js_name = setPolicy)]
    pub fn set_policy(&mut self, bytes: Option<Vec<u8>>) -> Result<(), JsError> {
        self.policy = bytes.map(|b| Network::read(&b).map(Arc::new)).transpose().map_err(|e| JsError::new(&e.to_string()))?;
        Ok(())
    }

    /// loads a value network (`.uttn` bytes), or removes it with `undefined`
    #[wasm_bindgen(js_name = setValue)]
    pub fn set_value(&mut self, bytes: Option<Vec<u8>>) -> Result<(), JsError> {
        self.value = bytes.map(|b| Network::read(&b).map(Arc::new)).transpose().map_err(|e| JsError::new(&e.to_string()))?;
        Ok(())
    }

    /// starts searching the position of `request` (see the module docs). Any previous search is stopped first. If the
    /// previous search has finished, used the same settings and networks, and the position follows from it within two
    /// moves, it is continued (tree reuse: what it found below this position is kept, the rest trimmed).
    pub fn start(&mut self, request: &str, threads: usize) -> Result<(), JsError> {
        self.stop();
        let request: Value = serde_json::from_str(request).map_err(|e| JsError::new(&format!("not JSON: {e}")))?;
        let board = uttt_cli::position(&request).map_err(|e| JsError::new(&e))?;
        let config = uttt_cli::search_config(&request).map_err(|e| JsError::new(&e))?;
        self.max_iterations = uttt_cli::opt_u64(&request, "iterations").map_err(|e| JsError::new(&e))?;
        self.rng = Rng::new(config.seed ^ 0xC0FFEE);
        let signature = self.signature(&config);
        self.reused = false;
        let mut search = None;
        if let Some(mut previous) = self.search.take() {
            // reusable only once every search thread has let go of it
            if self.active.load(SeqCst) == 0 && self.last_signature == signature {
                if let Some(previous) = Arc::get_mut(&mut previous) {
                    if previous.advance_to(&board) && uttt_mcts::has_room(previous) {
                        self.reused = true;
                    }
                }
            }
            if self.reused {
                search = Some(previous);
            }
        }
        let search = match search {
            Some(search) => search,
            None => Arc::new(Search::new(board, config, self.policy.clone(), self.value.clone()).map_err(|e| JsError::new(&e.to_string()))?),
        };
        self.last_signature = signature;
        self.local = Some(search.worker());
        self.search = Some(search.clone());
        self.spawn(search, threads);
        Ok(())
    }

    /// the settings and networks a search was made with (the seed left out): a search is only reused for the same ones
    fn signature(&self, config: &uttt_mcts::SearchConfig) -> String {
        let id = |n: &Option<Arc<Network>>| n.as_ref().map(|n| Arc::as_ptr(n) as usize);
        format!("{:?}|{:?}|{:?}", uttt_mcts::SearchConfig { seed: 0, ..config.clone() }, id(&self.policy), id(&self.value))
    }

    #[cfg(feature = "threads")]
    fn spawn(&self, search: Arc<Search>, threads: usize) {
        for _ in 0..threads {
            let (search, active, max) = (search.clone(), self.active.clone(), self.max_iterations);
            active.fetch_add(1, SeqCst);
            rayon::spawn(move || {
                let mut worker = search.worker();
                search.run_worker(&mut worker, max);
                // let go of the search before saying so, or the next start could find it still shared and not reuse it
                drop(worker);
                drop(search);
                active.fetch_sub(1, SeqCst);
            });
        }
    }

    #[cfg(not(feature = "threads"))]
    fn spawn(&self, _search: Arc<Search>, _threads: usize) {}

    /// runs up to `iterations` iterations on the calling thread; returns false once the search has nothing left to do
    /// (stopped, proved, or at its iteration limit)
    pub fn step(&mut self, iterations: u32) -> bool {
        let (Some(search), Some(worker)) = (&self.search, self.local.as_mut()) else { return false };
        let limit = Some(self.max_iterations.map_or(search.iterations() + u64::from(iterations), |max| max.min(search.iterations() + u64::from(iterations))));
        search.run_worker(worker, limit);
        !(search.is_settled() || self.max_iterations.is_some_and(|max| search.iterations() >= max))
    }

    /// asks all search threads to finish
    pub fn stop(&self) {
        if let Some(search) = &self.search {
            search.stop();
        }
    }

    /// true while search threads are still working (always false in the single-threaded build)
    pub fn running(&self) -> bool {
        self.active.load(SeqCst) > 0
    }

    /// the search statistics as JSON (the `uttt-cli` answer format without `move`), `null` before the first search
    pub fn stats(&self) -> String {
        match &self.search {
            Some(search) => {
                let mut stats = uttt_cli::stats_json(&search.stats());
                stats["settled"] = json!(search.is_settled());
                stats["reused"] = json!(self.reused);
                stats.to_string()
            }
            None => "null".into(),
        }
    }

    /// the move to play (cell index, stupidity applied), or -1 without a search
    #[wasm_bindgen(js_name = bestMove)]
    pub fn best_move(&mut self) -> i32 {
        match &self.search {
            Some(search) => search.choose_move(&mut self.rng).cell() as i32,
            None => -1,
        }
    }
}

/// A game for the page: the rules of `uttt-core`, so the browser never re-implements them.
#[wasm_bindgen]
pub struct Game {
    /// every position so far, the start first
    history: Vec<uttt_core::Board>,
    moves: Vec<u8>,
}

impl Default for Game {
    fn default() -> Self {
        Game::new()
    }
}

#[wasm_bindgen]
impl Game {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Game {
        Game { history: vec![uttt_core::Board::new()], moves: Vec::new() }
    }

    fn board(&self) -> &uttt_core::Board {
        self.history.last().expect("there is always a position")
    }

    /// plays a cell (0-80) for the player to move; false (and nothing changes) if it is not legal
    pub fn play(&mut self, cell: u32) -> bool {
        if cell >= 81 {
            return false;
        }
        let mut next = *self.board();
        if next.try_play(uttt_core::Move::new(cell as usize)).is_err() {
            return false;
        }
        self.history.push(next);
        self.moves.push(cell as u8);
        true
    }

    /// takes back the last move; false at the start
    pub fn undo(&mut self) -> bool {
        if self.moves.pop().is_some() {
            self.history.pop();
            true
        } else {
            false
        }
    }

    /// the 81 cells: 0 empty, 1 X, 2 O
    pub fn cells(&self) -> Vec<u8> {
        (0..81).map(|c| match self.board().cell(c) {
            None => 0,
            Some(uttt_core::Player::One) => 1,
            Some(uttt_core::Player::Two) => 2,
        }).collect()
    }

    /// the 9 sub boards: 0 open, 1 won by X, 2 won by O, 3 drawn
    #[wasm_bindgen(js_name = subBoards)]
    pub fn sub_boards(&self) -> Vec<u8> {
        (0..9).map(|m| outcome_code(self.board().sub_board(m))).collect()
    }

    /// the sub boards the player to move may play in, as a bit mask
    pub fn active(&self) -> u16 {
        self.board().active_boards()
    }

    /// the legal cells, ascending (none once the game is over)
    pub fn legal(&self) -> Vec<u8> {
        self.board().legal_moves().iter().map(|m| m.cell() as u8).collect()
    }

    /// 1 if X is to move, 2 if O
    #[wasm_bindgen(js_name = toMove)]
    pub fn to_move(&self) -> u8 {
        if self.board().to_move() == uttt_core::Player::One { 1 } else { 2 }
    }

    /// 0 in progress, 1 X won, 2 O won, 3 drawn
    pub fn outcome(&self) -> u8 {
        outcome_code(self.board().outcome())
    }

    /// the moves played so far
    pub fn moves(&self) -> Vec<u8> {
        self.moves.clone()
    }

    /// the request `moves` field for the engine: the moves so far as JSON
    #[wasm_bindgen(js_name = movesJson)]
    pub fn moves_json(&self) -> String {
        json!(self.moves).to_string()
    }
}

fn outcome_code(outcome: uttt_core::Outcome) -> u8 {
    match outcome {
        uttt_core::Outcome::InProgress => 0,
        uttt_core::Outcome::Win(uttt_core::Player::One) => 1,
        uttt_core::Outcome::Win(uttt_core::Player::Two) => 2,
        uttt_core::Outcome::Draw => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// native check of the single-threaded path; the browser paths are tested with the built module
    #[test]
    fn a_stepped_search_finds_the_forced_win() {
        let mut engine = Engine::new();
        let request = r#"{"position": {"x": [7, 397, 400, 7, 0, 192, 18, 0, 0], "o": [0, 114, 45, 0, 7, 0, 36, 0, 0], "active": 32, "toMove": "x"}, "seed": 1}"#;
        engine.start(request, 4).unwrap_or_else(|_| panic!("start"));
        let mut steps = 0;
        while engine.step(1000) {
            steps += 1;
            assert!(steps < 1000, "should be proved long before a million iterations");
        }
        assert_eq!(engine.best_move(), 47);
        let stats: Value = serde_json::from_str(&engine.stats()).unwrap();
        assert_eq!(stats["proven"], 1);
        assert_eq!(stats["settled"], true);
        assert!(!engine.running());
    }

    #[test]
    fn an_iteration_limit_ends_the_stepping() {
        let mut engine = Engine::new();
        engine.start(r#"{"moves": [], "iterations": 2500}"#, 1).unwrap_or_else(|_| panic!("start"));
        while engine.step(1000) {}
        let stats: Value = serde_json::from_str(&engine.stats()).unwrap();
        assert_eq!(stats["iterations"], 2500);
        assert!((0..81).contains(&engine.best_move()));
    }

    #[test]
    fn a_game_plays_legal_moves_refuses_others_and_undoes() {
        let mut game = Game::new();
        assert_eq!(game.legal().len(), 81);
        assert_eq!(game.to_move(), 1);
        assert!(game.play(40));
        assert!(!game.play(0), "O was sent to sub board 4");
        assert!(!game.play(81));
        assert_eq!(game.active(), 1 << 4);
        assert_eq!(game.cells()[40], 1);
        assert_eq!(game.to_move(), 2);
        assert_eq!(game.moves_json(), "[40]");
        assert!(game.undo());
        assert!(!game.undo());
        assert_eq!(game.cells()[40], 0);
        assert_eq!(game.outcome(), 0);
    }

    #[test]
    fn a_game_reports_won_sub_boards_and_the_end() {
        let mut game = Game::new();
        // X takes cells 3, 4, 5 of sub board 0; O answers in cell 0 of the sub board it is sent to
        for cell in [3, 27, 4, 36, 5] {
            assert!(game.play(cell));
        }
        assert_eq!(game.sub_boards()[0], 1);
        // random play to the end always finishes with an outcome and no legal moves
        let mut rng = Rng::new(3);
        while game.outcome() == 0 {
            let legal = game.legal();
            assert!(game.play(u32::from(legal[rng.below(legal.len())])));
        }
        assert!(game.legal().is_empty());
    }

    #[test]
    fn the_next_search_continues_the_last_when_the_game_goes_on() {
        let mut engine = Engine::new();
        engine.start(r#"{"moves": [], "iterations": 20000, "seed": 1}"#, 1).unwrap_or_else(|_| panic!("start"));
        while engine.step(5000) {}
        let first: Value = serde_json::from_str(&engine.stats()).unwrap();
        assert_eq!(first["reused"], false);
        let (mine, reply) = (first["pv"][0].as_u64().unwrap(), first["pv"][1].as_u64().unwrap());
        engine.start(&format!(r#"{{"moves": [{mine}, {reply}], "iterations": 3000, "seed": 2}}"#), 1).unwrap_or_else(|_| panic!("start"));
        while engine.step(1000) {}
        let second: Value = serde_json::from_str(&engine.stats()).unwrap();
        assert_eq!(second["reused"], true, "{second}");
        assert_eq!(second["iterations"], 3000);
        let visits: u64 = second["children"].as_array().unwrap().iter().map(|c| c["visits"].as_u64().unwrap()).sum();
        assert!(visits > 3000, "the visits found before are kept ({visits})");
        // other settings: a fresh search
        engine.start(&format!(r#"{{"moves": [{mine}, {reply}], "iterations": 100, "stupidity": 20}}"#), 1).unwrap_or_else(|_| panic!("start"));
        let third: Value = serde_json::from_str(&engine.stats()).unwrap();
        assert_eq!(third["reused"], false);
    }

    #[test]
    fn without_a_search_there_is_no_move() {
        let mut engine = Engine::new();
        assert_eq!(engine.best_move(), -1);
        assert_eq!(engine.stats(), "null");
        assert!(!engine.step(10));
    }
}
