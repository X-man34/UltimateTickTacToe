//! The tournament that validates the website's characters (`uttt-cli tournament web/src/lib/presets.json`): the presets
//! load, games are reproducible, and the cheap end of the ladder is ordered. The full validation is too slow for a test;
//! its last results are in web/src/lib/presets-validation.json.

use std::path::PathBuf;

use uttt_cli::tournament::{load_presets, play_game, run, Contender};

fn repo(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(relative)
}

fn presets() -> Vec<Contender> {
    load_presets(&repo("web/src/lib/presets.json"), &repo("data/models")).unwrap()
}

#[test]
fn the_website_presets_load_and_get_stronger_down_the_list() {
    let all = presets();
    let ids: Vec<&str> = all.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, ["pip", "rosie", "milo", "ada", "frank", "nova"]);
    for pair in all.windows(2) {
        let (weaker, stronger) = (&pair[0], &pair[1]);
        assert!(stronger.iterations >= weaker.iterations, "{} searches less than {}", stronger.id, weaker.id);
        assert!(stronger.config.stupidity <= weaker.config.stupidity, "{} is more stupid than {}", stronger.id, weaker.id);
    }
    assert!(all.iter().filter(|c| c.policy.is_some()).count() >= 3, "the top characters use a network");
    let nova = &all[5];
    let eugene = std::fs::read(repo("data/models/eugene/policyNetwork.uttn")).unwrap();
    assert_eq!(nova.policy.as_ref().unwrap().to_bytes(), eugene);
    assert_eq!(nova.config.policy_c, 3.5);
    assert_eq!(nova.config.rollout_heuristic, 0.75);
    assert_eq!(nova.config.growing_exploration, 1.0);
    assert_eq!(nova.config.max_nodes, 8_000_000);
    assert!(all[..5].iter().all(|c| c.config.growing_exploration == 0.0));
}

#[test]
fn a_game_with_the_same_seed_is_the_same_game() {
    let all = presets();
    let (rosie, pip) = (&all[1], &all[0]);
    let results: Vec<i32> = (0..3).map(|_| play_game(rosie, pip, true, 77)).collect();
    assert!(results.windows(2).all(|w| w[0] == w[1]), "{results:?}");
}

#[test]
fn the_stronger_side_plays_both_colours_and_milo_beats_pip() {
    let all = presets();
    let pairs = vec![(all[2].clone(), all[0].clone())];
    let results = run(&pairs, 10, 4, &|_, _| {});
    let r = &results[0];
    assert_eq!(r.wins + r.losses + r.draws, 10);
    assert!(r.score() >= 0.8, "Milo should crush Pip: {r:?}");
}

/// the calibrated slider, cheaply: against the same bot at full strength, stupidity 75 scores clearly below stupidity 25.
/// The full curve is measured by tools/calibrate_stupidity.sh (web/src/lib/stupidity-calibration.json).
#[test]
fn more_stupidity_means_a_weaker_bot() {
    let bot = |id: &str, stupidity: u32| Contender {
        id: id.into(),
        name: id.into(),
        iterations: 3_000,
        config: uttt_mcts::SearchConfig { stupidity, ..Default::default() },
        policy: None,
    };
    let full = bot("full", 0);
    let pairs = vec![(bot("s25", 25), full.clone()), (bot("s75", 75), full)];
    let results = run(&pairs, 40, 8, &|_, _| {});
    let (s25, s75) = (results[0].score(), results[1].score());
    assert!(s25 - s75 >= 0.15, "stupidity 25 scored {s25:.2}, stupidity 75 {s75:.2}");
}
