//! The engine protocol: one JSON object per line in, one per line out. It is how other programs (the Java `EngineMatch`,
//! later self-play scripts) drive the Rust engine.
//!
//! # Request
//! ```json
//! {"position": {"x": [9 masks], "o": [9 masks], "active": mask, "toMove": "x"},
//!  "timeMs": 3000, "threads": 16, "policy": "data/models/frank/policyNetwork.uttn"}
//! ```
//! * the position: either `position` (a snapshot: per sub board the cells of X and of O as 9-bit masks over
//!   `row * 3 + col`, the sub boards open to the player to move, and who that is) or `moves` (cell indices from the start)
//! * the budget: `timeMs` and/or `iterations` (at least one); the search also stops when the outcome is proved
//! * optional: `threads` (default 1), `c`, `policyC`, `growingExploration` (default 0), `rolloutHeuristic` (0-1),
//!   `stupidity` (0-100), `seed`, `maxNodes`,
//!   `policy` and `value`, `reuse` (default true: continue the previous search when this position follows from it)
//!   (paths of `.uttn` files, loaded once and kept), `id` (echoed back)
//!
//! # Answer
//! ```json
//! {"move": 47, "iterations": 123456, "depth": 17, "rootValue": 0.21, "proven": null, "nodes": 234567, "treeFull": false,
//!  "ms": 3001, "pv": [47, 20, 13], "children": [{"move": 45, "visits": 10, "value": -0.1, "proven": null, "prior": 0.02}]}
//! ```
//! `proven` is 1 (won), 0 (drawn), -1 (lost) or null, for the player to move (root) or making the move (children);
//! `rootValue` and the children's `value` are average results from those same points of view. `reused` says whether the
//! previous request's search was continued (its tree kept); `iterations` counts only this request's work. On a bad request the answer
//! is `{"error": "..."}` (with the `id` if there was one).

#[cfg(not(target_arch = "wasm32"))]
pub mod selfplay;
#[cfg(not(target_arch = "wasm32"))]
pub mod tournament;

#[cfg(not(target_arch = "wasm32"))]
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use uttt_core::{Board, Move, Player};
#[cfg(not(target_arch = "wasm32"))]
use uttt_mcts::{Rng, Search};
use uttt_mcts::{SearchConfig, SearchStats};
#[cfg(not(target_arch = "wasm32"))]
use uttt_nn::Network;

/// What a session keeps between requests: the networks (read once per path) and the last search, which the next request
/// reuses when it continues the same game with the same settings (tree reuse).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct Networks {
    networks: HashMap<String, Arc<Network>>,
    last: Option<LastSearch>,
}

#[cfg(not(target_arch = "wasm32"))]
struct LastSearch {
    /// the settings and networks it was made with (the seed left out)
    signature: String,
    search: Search,
}

#[cfg(not(target_arch = "wasm32"))]
impl Networks {
    fn get(&mut self, path: &str) -> Result<Arc<Network>, String> {
        if let Some(net) = self.networks.get(path) {
            return Ok(net.clone());
        }
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
        let net = Arc::new(Network::read(&bytes).map_err(|e| format!("{path}: {e}"))?);
        self.networks.insert(path.to_string(), net.clone());
        Ok(net)
    }
}

/// answers one request line
#[cfg(not(target_arch = "wasm32"))]
pub fn handle(line: &str, networks: &mut Networks) -> String {
    let request: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return json!({ "error": format!("not JSON: {e}") }).to_string(),
    };
    let mut answer = match answer(&request, networks) {
        Ok(a) => a,
        Err(e) => json!({ "error": e }),
    };
    if let Some(id) = request.get("id") {
        answer["id"] = id.clone();
    }
    answer.to_string()
}

#[cfg(not(target_arch = "wasm32"))]
fn answer(request: &Value, session: &mut Networks) -> Result<Value, String> {
    let board = position(request)?;
    let time = opt_u64(request, "timeMs")?.map(Duration::from_millis);
    let iterations = opt_u64(request, "iterations")?;
    if time.is_none() && iterations.is_none() {
        return Err("give timeMs or iterations".into());
    }
    let threads = opt_u64(request, "threads")?.unwrap_or(1).clamp(1, 1024) as usize;
    let config = search_config(request)?;
    let reuse = match field(request, "reuse") {
        None => true,
        Some(v) => v.as_bool().ok_or("reuse must be true or false")?,
    };
    let policy_path = opt_str(request, "policy")?;
    let value_path = opt_str(request, "value")?;
    let policy = policy_path.map(|p| session.get(p)).transpose()?;
    let value = value_path.map(|p| session.get(p)).transpose()?;
    let signature = format!("{:?}|{policy_path:?}|{value_path:?}", SearchConfig { seed: 0, ..config.clone() });
    let start = Instant::now();
    // tree reuse: the last search continues if this position follows from it within two moves, with the same settings
    // (advancing trims the tree to what is still reachable); a live tree that alone fills most of the pool starts over
    let mut kept = None;
    if let Some(mut last) = session.last.take() {
        if reuse && last.signature == signature && last.search.advance_to(&board) && uttt_mcts::has_room(&last.search) {
            kept = Some(last.search);
        }
    }
    let reused = kept.is_some();
    let search = match kept {
        Some(search) => search,
        None => Search::new(board, config.clone(), policy, value).map_err(|e| e.to_string())?,
    };
    search.run(threads, time, iterations);
    let mv = search.choose_move(&mut Rng::new(config.seed ^ 0xC0FFEE));
    let mut answer = stats_json(&search.stats());
    answer["move"] = json!(mv.cell());
    answer["ms"] = json!(start.elapsed().as_millis() as u64);
    answer["reused"] = json!(reused);
    if reuse {
        session.last = Some(LastSearch { signature, search });
    }
    Ok(answer)
}

/// the search settings of a request (`c`, `policyC`, `rolloutHeuristic`, `maxNodes`, `stupidity`, `seed`), defaults for
/// the rest
pub fn search_config(request: &Value) -> Result<SearchConfig, String> {
    let defaults = SearchConfig::default();
    Ok(SearchConfig {
        c: opt_f64(request, "c")?.unwrap_or(defaults.c),
        policy_c: opt_f64(request, "policyC")?.unwrap_or(defaults.policy_c),
        rollout_heuristic: opt_f64(request, "rolloutHeuristic")?.map_or(defaults.rollout_heuristic, |r| r.clamp(0.0, 1.0)),
        max_nodes: opt_u64(request, "maxNodes")?.map_or(defaults.max_nodes, |n| n as usize),
        stupidity: opt_u64(request, "stupidity")?.unwrap_or(0).min(100) as u32,
        seed: opt_u64(request, "seed")?.unwrap_or(defaults.seed),
        growing_exploration: opt_f64(request, "growingExploration")?.unwrap_or(defaults.growing_exploration).max(0.0),
        prior_delay: opt_u64(request, "priorDelay")?.map_or(defaults.prior_delay, |d| d.min(u64::from(u32::MAX)) as u32),
    })
}

/// the statistics part of an answer (everything but `move` and `ms`)
pub fn stats_json(stats: &SearchStats) -> Value {
    let proven = |p: Option<i8>| p.map_or(Value::Null, |p| json!(p));
    let children: Vec<Value> = stats
        .children
        .iter()
        .map(|c| json!({ "move": c.mv.cell(), "visits": c.visits, "value": c.value, "proven": proven(c.proven), "prior": c.prior }))
        .collect();
    json!({
        "iterations": stats.iterations,
        "depth": stats.max_depth,
        "rootValue": stats.root_value,
        "proven": proven(stats.proven),
        "nodes": stats.nodes,
        "treeFull": stats.tree_full,
        "pv": stats.principal_variation.iter().map(|m| m.cell()).collect::<Vec<_>>(),
        "children": children,
    })
}

/// the position of a request: `moves` or a `position` snapshot
pub fn position(request: &Value) -> Result<Board, String> {
    if let Some(moves) = request.get("moves") {
        let cells = moves.as_array().ok_or("moves must be a list of cells")?;
        let mut list = Vec::with_capacity(cells.len());
        for c in cells {
            let cell = c.as_u64().filter(|&c| c < 81).ok_or("a move is a cell index 0 to 80")?;
            list.push(Move::new(cell as usize));
        }
        return Board::from_moves(&list).map_err(|e| e.to_string());
    }
    let p = request.get("position").and_then(Value::as_object).ok_or("give a position or moves")?;
    let masks = |key: &str| -> Result<[u16; 9], String> {
        let list = p.get(key).and_then(Value::as_array).ok_or(format!("position.{key} must be a list of 9 masks"))?;
        let v: Vec<u16> = list.iter().map(|m| m.as_u64().filter(|&m| m < 512).map(|m| m as u16)).collect::<Option<_>>().ok_or(format!("position.{key}: masks are 0 to 511"))?;
        v.try_into().map_err(|_| format!("position.{key} must have 9 masks"))
    };
    let active = p.get("active").and_then(Value::as_u64).filter(|&a| a < 512).ok_or("position.active must be a mask 0 to 511")?;
    let to_move = match p.get("toMove").and_then(Value::as_str) {
        Some("x") => Player::One,
        Some("o") => Player::Two,
        _ => return Err("position.toMove must be \"x\" or \"o\"".into()),
    };
    Board::from_parts(masks("x")?, masks("o")?, active as u16, to_move).map_err(|e| e.to_string())
}

fn field<'a>(request: &'a Value, key: &str) -> Option<&'a Value> {
    request.as_object().and_then(|o: &Map<String, Value>| o.get(key)).filter(|v| !v.is_null())
}

/// an optional whole-number field
pub fn opt_u64(request: &Value, key: &str) -> Result<Option<u64>, String> {
    field(request, key).map(|v| v.as_u64().ok_or(format!("{key} must be a whole number"))).transpose()
}

fn opt_f64(request: &Value, key: &str) -> Result<Option<f64>, String> {
    field(request, key).map(|v| v.as_f64().ok_or(format!("{key} must be a number"))).transpose()
}

/// an optional string field
pub fn opt_str<'a>(request: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    field(request, key).map(|v| v.as_str().ok_or(format!("{key} must be a string"))).transpose()
}
