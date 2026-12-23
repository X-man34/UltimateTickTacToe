//! Searching with networks: the Java `MCTSEvaluatorNetworkTest`, with bob's value network and frank's policy network.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::*;
use uttt_core::{Board, CELLS};
use uttt_mcts::{Search, SearchError};
use uttt_nn::{Dense, FlattenOrder, Network, OutputFunction};

fn tiny(outputs: usize) -> Arc<Network> {
    Arc::new(
        Network::new(OutputFunction::Identity, FlattenOrder::ChannelsLast, None, vec![Dense::new(vec![0.0; 324 * outputs], vec![0.0; outputs])])
            .unwrap(),
    )
}

#[test]
fn a_value_network_with_the_wrong_number_of_outputs_is_refused_at_once() {
    let err = Search::new(Board::new(), plain(1), None, Some(tiny(2))).err();
    assert_eq!(err, Some(SearchError::ValueNetworkShape(2)));
}

#[test]
fn a_policy_network_that_does_not_answer_for_every_cell_is_refused_at_once() {
    let err = Search::new(Board::new(), plain(2), Some(tiny(80)), None).err();
    assert_eq!(err, Some(SearchError::PolicyNetworkShape(80)));
    assert!(err.unwrap().to_string().contains("81"));
}

fn search_and_check(threads: usize) {
    let search = Search::new(Board::new(), plain(3), Some(frank()), Some(bob_value())).unwrap();
    search.run(threads, Some(Duration::from_millis(300)), Some(20_000));
    let stats = search.stats();
    assert!(stats.iterations > 100);
    let priors: Vec<f32> = stats.children.iter().map(|c| c.prior.expect("a policy network gives priors")).collect();
    let total: f32 = priors.iter().sum();
    assert!((total - 1.0).abs() < 1e-4, "priors over the legal moves add up to 1: {total}");
    assert!(priors.iter().all(|&p| p >= 0.0));
    assert!(Board::new().is_legal(search.best_move()));
}

#[test]
fn networks_work_in_a_single_threaded_search() {
    search_and_check(1);
}

#[test]
fn networks_work_when_eight_threads_search_at_once() {
    search_and_check(8);
}

#[test]
fn each_move_gets_the_networks_probability_for_its_cell() {
    // after one move only the nine cells of one sub board are legal: each prior is the network's output for that cell,
    // renormalised over the legal cells
    let mut board = Board::new();
    board.play(uttt_core::Move::new(40));
    let net = frank();
    let mut scratch = net.scratch();
    let raw: Vec<f32> = net.forward(&board.encode(), &mut scratch).to_vec();
    let search = Search::new(board, plain(4), Some(net), None).unwrap();
    let children = search.stats().children;
    let legal_total: f32 = children.iter().map(|c| raw[c.mv.cell()]).sum();
    for c in &children {
        let expected = raw[c.mv.cell()] / legal_total;
        assert!((c.prior.unwrap() - expected).abs() < 1e-6, "cell {}: {} vs {expected}", c.mv.cell(), c.prior.unwrap());
    }
}

/// a policy network that puts almost all its weight on one cell, whatever the position
fn favouring(cell: usize) -> Arc<Network> {
    let mut bias = vec![0.0; CELLS];
    bias[cell] = 8.0; // about 97% after the softmax over 81 cells
    Arc::new(Network::new(OutputFunction::Softmax, FlattenOrder::ChannelsLast, None, vec![Dense::new(vec![0.0; 324 * CELLS], bias)]).unwrap())
}

#[test]
fn puct_spends_the_visits_where_the_policy_points() {
    let favourite = 9 * 3 + 7; // a quiet opening move
    let with = Search::new(Board::new(), plain(5), Some(favouring(favourite)), None).unwrap();
    let mut w = with.worker();
    with.run_worker(&mut w, Some(3_000));
    let stats = with.stats();
    let top = stats.children.iter().max_by_key(|c| c.visits).unwrap();
    assert_eq!(top.mv.cell(), favourite);
    assert!(f64::from(top.visits) > 0.3 * f64::from(stats.root_visits), "{} of {}", top.visits, stats.root_visits);
    let without = single_threaded(Board::new(), plain(5), 3_000).stats();
    let share = f64::from(without.children.iter().find(|c| c.mv.cell() == favourite).unwrap().visits) / 3_000.0;
    assert!(share < 0.1, "plain UCB has no reason to favour it: {share}");
}

#[test]
fn with_a_value_network_the_search_still_proves_tactics() {
    // the value network replaces playouts, but finished games are still settled by the rules
    let search = Search::new(force_o_so_x_wins(), plain(5), Some(frank()), Some(bob_value())).unwrap();
    let mut worker = search.worker();
    search.run_worker(&mut worker, Some(200_000));
    assert!(search.is_settled());
    assert_eq!(search.best_move(), mv(FORCING_MOVE));
}

#[test]
fn a_search_with_networks_is_reproducible_with_one_thread() {
    let run = || {
        let search = Search::new(Board::new(), plain(6), Some(frank()), Some(bob_value())).unwrap();
        let mut worker = search.worker();
        search.run_worker(&mut worker, Some(2_000));
        search.stats()
    };
    assert_eq!(run(), run());
}
