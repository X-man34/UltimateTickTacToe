//! The engine protocol, through the library and through the real binary.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use serde_json::{json, Value};
use uttt_cli::{handle, Networks};

fn ask(request: Value) -> Value {
    serde_json::from_str(&handle(&request.to_string(), &mut Networks::default())).unwrap()
}

/// the Java forceOPlaySoXCanWin puzzle as a snapshot: X to move in sub board 5, cell 47 wins by force
fn puzzle() -> Value {
    json!({"x": [7, 397, 400, 7, 0, 192, 18, 0, 0], "o": [0, 114, 45, 0, 7, 0, 36, 0, 0], "active": 32, "toMove": "x"})
}

#[test]
fn it_answers_a_position_with_a_move_and_statistics() {
    let a = ask(json!({"position": puzzle(), "iterations": 200000, "seed": 1}));
    assert_eq!(a["move"], 47, "{a}");
    assert_eq!(a["proven"], 1);
    assert!(a["iterations"].as_u64().unwrap() > 0);
    assert!(a["children"].as_array().unwrap().iter().any(|c| c["move"] == 47 && c["proven"] == 1));
    assert_eq!(a["pv"][0], 47);
    assert!(a.get("error").is_none());
}

#[test]
fn it_answers_a_list_of_moves_and_echoes_the_id() {
    let a = ask(json!({"moves": [40, 36], "iterations": 500, "threads": 2, "id": "abc"}));
    assert_eq!(a["id"], "abc");
    let m = a["move"].as_u64().unwrap();
    assert!((0..9).contains(&m), "X was sent to sub board 0: {a}");
    assert_eq!(a["children"].as_array().unwrap().len(), 9);
}

#[test]
fn a_time_limit_is_respected() {
    let a = ask(json!({"moves": [], "timeMs": 200, "threads": 2}));
    let ms = a["ms"].as_u64().unwrap();
    assert!((200..500).contains(&ms), "{ms} ms");
}

#[test]
fn networks_are_loaded_from_paths_and_give_priors() {
    let frank = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/models/frank/policyNetwork.uttn");
    let value = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/models/bob/valueNetwork.uttn");
    let mut networks = Networks::default();
    for _ in 0..2 {
        let request = json!({"moves": [], "iterations": 300, "policy": frank, "value": value});
        let a: Value = serde_json::from_str(&handle(&request.to_string(), &mut networks)).unwrap();
        let total: f64 = a["children"].as_array().unwrap().iter().map(|c| c["prior"].as_f64().unwrap()).sum();
        assert!((total - 1.0).abs() < 1e-4, "{a}");
    }
}

#[test]
fn bad_requests_get_an_explanation_not_a_crash() {
    let cases = [
        ("not json", "not JSON"),
        (r#"{"moves": [40, 0], "iterations": 10}"#, "may not be played"),
        (r#"{"moves": [99], "iterations": 10}"#, "cell index"),
        (r#"{"moves": [40]}"#, "timeMs or iterations"),
        (r#"{"iterations": 10}"#, "position or moves"),
        (r#"{"position": {"x": [1,0,0,0,0,0,0,0,0], "o": [1,0,0,0,0,0,0,0,0], "active": 511, "toMove": "x"}, "iterations": 10}"#, "two pieces"),
        (r#"{"position": {"x": [0,0,0,0,0,0,0,0], "o": [0,0,0,0,0,0,0,0,0], "active": 511, "toMove": "x"}, "iterations": 10}"#, "9 masks"),
        (r#"{"position": {"x": [0,0,0,0,0,0,0,0,0], "o": [0,0,0,0,0,0,0,0,0], "active": 511, "toMove": "z"}, "iterations": 10}"#, "toMove"),
        (r#"{"moves": [], "iterations": "many"}"#, "whole number"),
        (r#"{"moves": [], "iterations": 10, "policy": "/no/such/file.uttn"}"#, "cannot read"),
        (r#"{"moves": [], "iterations": 10, "value": "/no/such/file.uttn", "id": 7}"#, "cannot read"),
    ];
    for (request, expected) in cases {
        let a: Value = serde_json::from_str(&handle(request, &mut Networks::default())).unwrap();
        let error = a["error"].as_str().unwrap_or_else(|| panic!("no error for {request}: {a}"));
        assert!(error.contains(expected), "{request}: {error}");
    }
    let a: Value = serde_json::from_str(&handle(cases[10].0, &mut Networks::default())).unwrap();
    assert_eq!(a["id"], 7, "errors echo the id too");
}

#[test]
fn a_finished_game_is_refused() {
    // X owns sub boards 0, 3 and 6 (the left column): the top rows of 0 and 3 and the left column (cells 0, 3, 6) of 6
    let a = ask(json!({"position": {"x": [7, 0, 0, 7, 0, 0, 1 | 8 | 64, 0, 0], "o": [0, 0, 0, 0, 0, 0, 2 | 16, 0, 0], "active": 0, "toMove": "o"}, "iterations": 10}));
    assert!(a["error"].as_str().unwrap().contains("over"), "{a}");
}

#[test]
fn the_binary_keeps_answering_line_after_line() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_uttt-cli"))
        .arg("engine")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    for (i, request) in [json!({"moves": [], "iterations": 200, "id": 1}), json!("garbage"), json!({"position": puzzle(), "iterations": 100000, "id": 3})].iter().enumerate() {
        writeln!(stdin, "{request}").unwrap();
        let a: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
        match i {
            0 => assert_eq!(a["id"], 1),
            1 => assert!(a["error"].is_string()),
            _ => assert_eq!(a["move"], 47),
        }
    }
    drop(stdin);
    assert!(child.wait().unwrap().success(), "the engine ends cleanly when its input closes");
}

#[test]
fn search_settings_are_read_from_the_request() {
    let request = json!({"c": 2.0, "policyC": 1.5, "rolloutHeuristic": 0.5, "maxNodes": 1000, "stupidity": 30, "seed": 9});
    let config = uttt_cli::search_config(&request).unwrap();
    assert_eq!((config.c, config.policy_c, config.rollout_heuristic, config.max_nodes, config.stupidity, config.seed), (2.0, 1.5, 0.5, 1000, 30, 9));
    let clamped = uttt_cli::search_config(&json!({"rolloutHeuristic": 7, "stupidity": 400})).unwrap();
    assert_eq!((clamped.rollout_heuristic, clamped.stupidity), (1.0, 100));
    assert_eq!(uttt_cli::search_config(&json!({})).unwrap(), uttt_mcts::SearchConfig::default());
}

#[test]
fn a_session_reuses_its_search_when_the_game_goes_on() {
    let mut session = Networks::default();
    let mut ask_in = |request: Value| -> Value { serde_json::from_str(&handle(&request.to_string(), &mut session)).unwrap() };
    let first = ask_in(json!({"moves": [], "iterations": 20000, "seed": 1}));
    assert_eq!(first["reused"], false, "nothing to reuse yet");
    let mine = first["move"].as_u64().unwrap();
    // the opponent replies with the move the search expected most, then the engine is asked again
    let reply = first["pv"][1].as_u64().unwrap();
    let second = ask_in(json!({"moves": [mine, reply], "iterations": 5000, "seed": 2}));
    assert_eq!(second["reused"], true, "{second}");
    assert_eq!(second["iterations"], 5000, "the budget counts new work");
    let carried: u64 = second["children"].as_array().unwrap().iter().map(|c| c["visits"].as_u64().unwrap()).sum();
    assert!(carried > 5000, "the visits found earlier are still there ({carried})");
    // different settings, reuse switched off, or a new game: a fresh search
    let third = ask_in(json!({"moves": [mine, reply], "iterations": 1000, "stupidity": 30}));
    assert_eq!(third["reused"], false, "different settings");
    let fourth = ask_in(json!({"moves": [mine, reply], "iterations": 1000, "stupidity": 30, "reuse": false}));
    assert_eq!(fourth["reused"], false, "reuse switched off");
    let fifth = ask_in(json!({"moves": [], "iterations": 1000, "stupidity": 30}));
    assert_eq!(fifth["reused"], false, "a new game: the start is not in the tree any more");
}

#[test]
fn growing_exploration_is_opt_in_and_changes_policy_search() {
    let frank = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/models/frank/policyNetwork.uttn");
    let mut request = json!({"moves": [40], "iterations": 12000, "seed": 73, "threads": 1, "policy": frank});
    let baseline = ask(request.clone());
    assert!(baseline["error"].is_null());
    request["growingExploration"] = json!(0);
    let disabled = ask(request.clone());
    assert_eq!(baseline["children"], disabled["children"]);
    request["growingExploration"] = json!(1.0);
    let tuned = ask(request);
    assert!(tuned["error"].is_null());
    assert_eq!(baseline["iterations"], tuned["iterations"]);
    assert_ne!(baseline["children"], tuned["children"]);
}
