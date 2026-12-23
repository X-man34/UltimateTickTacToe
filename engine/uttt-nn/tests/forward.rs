//! The forward pass against a naive double precision reference: the Rust counterpart of the Java `FastNetworkTest`.

mod common;

use common::{largest_difference, policy_weights, positions, reference, value_weights, weights, Rng, Weights};
use uttt_core::{Board, CELLS, INPUT_SIZE};
use uttt_nn::{Convolution, Dense, FlattenOrder, Network, OutputFunction};

#[test]
fn the_value_network_gives_the_same_answers_as_the_reference() {
    let w = value_weights(1);
    let net = w.build();
    assert_eq!(net.output_size(), 1);
    let boards = positions(8, 2);
    assert!(largest_difference(&w, &net, &boards) < 1e-4);
    let values: Vec<f64> = boards.iter().map(|b| reference(&w, &b.encode())[0]).collect();
    let spread = values.iter().copied().fold(f64::MIN, f64::max) - values.iter().copied().fold(f64::MAX, f64::min);
    assert!(spread > 0.2, "the positions should give clearly different answers, otherwise this proves little ({spread})");
    assert!(values.iter().all(|v| (-1.0..=1.0).contains(v)));
}

#[test]
fn the_policy_network_gives_the_same_answers_as_the_reference_and_a_distribution() {
    let w = policy_weights(3);
    let net = w.build();
    assert_eq!(net.output_size(), CELLS);
    assert!(largest_difference(&w, &net, &positions(8, 4)) < 1e-4);
    let mut scratch = net.scratch();
    for board in positions(2, 5) {
        let out = net.forward(&board.encode(), &mut scratch);
        let sum: f32 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "a policy is a distribution ({sum})");
        assert!(out.iter().all(|&p| (0.0..=1.0).contains(&p)));
    }
}

/// a PyTorch-trained network flattens the convolution output channel by channel. The same network with the first dense
/// layer's weights reordered must give the same answers.
#[test]
fn the_channels_first_order_gives_the_same_answers_with_reordered_weights() {
    let last = value_weights(8);
    let c = last.conv.as_ref().unwrap().bias.len();
    let outputs = last.layers[0].outputs();
    let mut reordered = vec![0.0; last.layers[0].weights.len()];
    for cell in 0..81 {
        for channel in 0..c {
            let from = (cell * c + channel) * outputs;
            let to = (channel * 81 + cell) * outputs;
            reordered[to..to + outputs].copy_from_slice(&last.layers[0].weights[from..from + outputs]);
        }
    }
    let mut first = last.clone();
    first.flatten = FlattenOrder::ChannelsFirst;
    first.layers[0].weights = reordered;
    let (net_last, net_first) = (last.build(), first.build());
    let (mut s1, mut s2) = (net_last.scratch(), net_first.scratch());
    for board in positions(3, 9) {
        let x = board.encode();
        let (a, b) = (net_last.forward(&x, &mut s1)[0], net_first.forward(&x, &mut s2)[0]);
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
    assert!(largest_difference(&first, &net_first, &positions(2, 10)) < 1e-4, "and it matches the reference in that order");
}

#[test]
fn both_flatten_orders_match_the_reference_for_policies_too() {
    for flatten in [FlattenOrder::ChannelsLast, FlattenOrder::ChannelsFirst] {
        let w = weights(OutputFunction::Softmax, flatten, 4, &[24], 81, 30);
        assert!(largest_difference(&w, &w.build(), &positions(4, 31)) < 1e-5, "{flatten:?}");
    }
}

#[test]
fn a_network_without_convolution_is_just_dense_layers() {
    // one dense layer, identity output: output 0 adds half of every input, output 1 counts the activity entries
    let mut weights = vec![0.0; INPUT_SIZE * 2];
    for i in 0..INPUT_SIZE {
        weights[i * 2] = 0.5;
        weights[i * 2 + 1] = if i % 4 == 3 { 1.0 } else { 0.0 };
    }
    let net = Network::new(OutputFunction::Identity, FlattenOrder::ChannelsLast, None, vec![Dense::new(weights, vec![1.0, -2.0])]).unwrap();
    let x = Board::new().encode();
    let sum: f32 = x.iter().sum();
    let mut scratch = net.scratch();
    let out = net.forward(&x, &mut scratch);
    assert_eq!(out.len(), 2);
    assert!((out[0] - (1.0 + 0.5 * sum)).abs() < 1e-4);
    assert!((out[1] - (-2.0 + 81.0)).abs() < 1e-4, "the empty board has 81 cells whose sub board is playable");
}

#[test]
fn hidden_layers_are_rectified_and_the_output_is_squashed() {
    // 324 -> 2 (relu) -> 1 (tanh): the first hidden unit is positive, the second negative and must be cut to 0
    let mut w1 = vec![0.0; INPUT_SIZE * 2];
    for i in 0..INPUT_SIZE {
        w1[i * 2] = 0.01;
        w1[i * 2 + 1] = -0.01;
    }
    let net = Network::new(
        OutputFunction::Tanh,
        FlattenOrder::ChannelsLast,
        None,
        vec![Dense::new(w1, vec![0.0, 0.0]), Dense::new(vec![1.0, 1.0], vec![0.0])],
    )
    .unwrap();
    let x = Board::new().encode();
    let sum: f32 = x.iter().sum();
    let mut scratch = net.scratch();
    let got = net.forward(&x, &mut scratch)[0];
    assert!((got - (0.01 * sum).tanh()).abs() < 1e-5, "{got}");
}

#[test]
fn a_convolution_only_sees_its_own_sub_board() {
    // a single 1-channel convolution whose kernel only looks at the "mine" channel, summed by one dense unit: a piece of
    // the player to move adds as many taps as its cell has neighbours-or-itself inside its sub board, never more
    let mut conv = vec![0.0; 4 * 9];
    conv[..9].fill(1.0); // [out 0][in 0][row][col]: all nine taps of the "mine" channel
    let net = Network::new(
        OutputFunction::Identity,
        FlattenOrder::ChannelsLast,
        Some(Convolution { weights: conv, bias: vec![0.0] }),
        vec![Dense::new(vec![1.0; 81], vec![0.0])],
    )
    .unwrap();
    let mut scratch = net.scratch();
    // X in a corner of sub board 0, O answers in sub board 0 (where it was sent), X to move again: the X piece is "mine"
    let board = Board::from_moves(&[uttt_core::Move::new(0), uttt_core::Move::new(1)]).unwrap();
    // the corner cell is inside 4 windows (itself and 3 neighbours) of its own sub board
    assert_eq!(net.forward(&board.encode(), &mut scratch)[0], 4.0);
    let board = Board::from_moves(&[uttt_core::Move::new(4), uttt_core::Move::new(36)]).unwrap();
    assert_eq!(net.forward(&board.encode(), &mut scratch)[0], 9.0, "the centre is inside all nine windows");
    // a piece in the corner of sub board 0 next to sub board 1 must not leak into sub board 1
    let board = Board::from_moves(&[uttt_core::Move::new(2), uttt_core::Move::new(18)]).unwrap();
    assert_eq!(net.forward(&board.encode(), &mut scratch)[0], 4.0);
}

#[test]
fn the_answer_is_exactly_output_size_long_and_repeats_exactly() {
    let net = policy_weights(40).build();
    let mut scratch = net.scratch();
    for board in positions(2, 41) {
        let x = board.encode();
        let first: Vec<f32> = net.forward(&x, &mut scratch).to_vec();
        assert_eq!(first.len(), net.output_size());
        assert_eq!(net.forward(&x, &mut scratch), &first[..], "same input, same bits");
    }
}

#[test]
fn a_scratch_can_be_reused_by_networks_of_the_same_shape_and_a_bigger_one_works_for_smaller_networks() {
    let big = policy_weights(42).build();
    let small = weights(OutputFunction::Tanh, FlattenOrder::ChannelsLast, 4, &[8], 1, 43).build();
    let mut scratch = big.scratch();
    let x = Board::new().encode();
    let mut own = small.scratch();
    let expected = small.forward(&x, &mut own)[0];
    assert_eq!(small.forward(&x, &mut scratch)[0], expected);
}

#[test]
#[should_panic(expected = "smaller network")]
fn a_scratch_that_is_too_small_is_refused() {
    let big = policy_weights(44).build();
    let small = weights(OutputFunction::Tanh, FlattenOrder::ChannelsLast, 0, &[8], 1, 45).build();
    let mut scratch = small.scratch();
    big.forward(&Board::new().encode(), &mut scratch);
}

#[test]
fn networks_that_do_not_add_up_are_refused() {
    let tanh = |layers: Vec<Dense>| Network::new(OutputFunction::Tanh, FlattenOrder::ChannelsLast, None, layers);
    assert!(tanh(vec![]).is_err(), "no layers");
    assert!(tanh(vec![Dense::new(vec![0.0; INPUT_SIZE + 1], vec![0.0])]).is_err(), "weights that do not fit the inputs");
    assert!(tanh(vec![Dense::new(vec![0.0; INPUT_SIZE], vec![0.0, 0.0])]).is_err(), "a bias that does not fit");
    assert!(tanh(vec![Dense::new(vec![], vec![])]).is_err(), "a layer with no outputs");
    let bad_conv = Some(Convolution { weights: vec![0.0; 3], bias: vec![0.0; 4] });
    assert!(Network::new(OutputFunction::Tanh, FlattenOrder::ChannelsLast, bad_conv, vec![Dense::new(vec![0.0; 81 * 4], vec![0.0])]).is_err(), "convolution weights");
    let empty_conv = Some(Convolution { weights: vec![], bias: vec![] });
    assert!(Network::new(OutputFunction::Tanh, FlattenOrder::ChannelsLast, empty_conv, vec![Dense::new(vec![0.0; INPUT_SIZE], vec![0.0])]).is_err(), "zero channels");
    let conv = Some(Convolution { weights: vec![0.0; 4 * 36], bias: vec![0.0; 4] });
    assert!(Network::new(OutputFunction::Tanh, FlattenOrder::ChannelsLast, conv.clone(), vec![Dense::new(vec![0.0; INPUT_SIZE], vec![0.0])]).is_ok(), "4 channels * 81 = 324 inputs");
    assert!(Network::new(OutputFunction::Tanh, FlattenOrder::ChannelsLast, conv, vec![Dense::new(vec![0.0; 81], vec![0.0])]).is_err(), "the first layer must take the convolution output");
}

/// the search shares one network between all its threads; every thread must get exactly the answer it gets alone
#[test]
fn many_threads_can_use_one_network_at_the_same_time() {
    let net = policy_weights(14).build();
    let inputs: Vec<[f32; INPUT_SIZE]> = positions(6, 15).iter().map(|b| b.encode()).collect();
    let mut scratch = net.scratch();
    let expected: Vec<Vec<f32>> = inputs.iter().map(|x| net.forward(x, &mut scratch).to_vec()).collect();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..8)
            .map(|t| {
                let (net, inputs, expected) = (&net, &inputs, &expected);
                s.spawn(move || {
                    let mut scratch = net.scratch();
                    let mut wrong = 0;
                    for round in 0..200 {
                        let i = (t * 13 + round * 7) % inputs.len();
                        if net.forward(&inputs[i], &mut scratch) != &expected[i][..] {
                            wrong += 1;
                        }
                    }
                    wrong
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), 0, "a thread got a different answer than the single threaded one");
        }
    });
}

#[test]
fn a_network_is_send_and_sync() {
    fn shareable<T: Send + Sync>() {}
    shareable::<Network>();
}

#[test]
fn softmax_stays_finite_for_huge_logits() {
    // identity-free check of the max subtraction: logits of +-1000 must not overflow to NaN
    let mut weights = vec![0.0; INPUT_SIZE * 3];
    weights[2 * 3] = 1000.0; // input 2 (cell 0 empty) pushes output 0 up
    weights[2 * 3 + 1] = -1000.0;
    let net = Network::new(OutputFunction::Softmax, FlattenOrder::ChannelsLast, None, vec![Dense::new(weights, vec![0.0; 3])]).unwrap();
    let mut scratch = net.scratch();
    let out = net.forward(&Board::new().encode(), &mut scratch);
    assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
    assert!((out[0] - 1.0).abs() < 1e-6 && out[1] == 0.0);
}

#[test]
fn random_shapes_match_the_reference() {
    // a sweep over shapes the trainer could produce: with and without convolution, 1 to 3 hidden layers
    let mut rng = Rng::new(50);
    let boards = positions(3, 51);
    for case in 0..12 {
        let conv = [0, 2, 5][case % 3];
        let hidden: Vec<usize> = (0..1 + case % 3).map(|_| 4 + rng.below(40)).collect();
        let output = if case % 2 == 0 { OutputFunction::Softmax } else { OutputFunction::Tanh };
        let outputs = if output == OutputFunction::Softmax { 81 } else { 1 };
        let flatten = if case % 4 < 2 { FlattenOrder::ChannelsLast } else { FlattenOrder::ChannelsFirst };
        let w: Weights = weights(output, flatten, conv, &hidden, outputs, 100 + case as u64);
        let diff = largest_difference(&w, &w.build(), &boards);
        assert!(diff < 1e-4, "case {case}: conv {conv}, hidden {hidden:?}: {diff}");
    }
}
