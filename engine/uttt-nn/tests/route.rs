mod common;
use common::{positions, Rng};
use uttt_core::{permute_cell, Board, Move, Outcome, CELLS, SYMMETRIES};
use uttt_nn::route::{Position, MOVE_FEATURES};
use uttt_nn::{Network, NetworkError, OutputFunction};

fn rows(board: &Board) -> Vec<(usize, [u8; MOVE_FEATURES])> {
    let mut result = Vec::new();
    Position::new(&board.encode()).moves(|i, f| result.push((i, f)));
    result
}

#[test]
fn every_move_has_the_same_features_under_all_symmetries() {
    for board in positions(3, 12) {
        let original = rows(&board);
        let indices: Vec<_> = original.iter().map(|(i, _)| *i).collect();
        assert_eq!(indices, board.legal_moves().iter().map(|m| m.cell()).collect::<Vec<_>>());
        for s in 0..SYMMETRIES {
            let other = rows(&board.permuted(s));
            for &(i, features) in &original {
                assert!(other.contains(&(permute_cell(s, i), features)));
            }
        }
    }
}

#[test]
fn local_wins_free_choice_and_immediate_replies_agree_with_play() {
    let mut examples = [0; 3];
    for board in positions(20, 42) {
        let player = board.to_move();
        for (cell, features) in rows(&board) {
            let mut after = board;
            let mv = Move::new(cell);
            after.play(mv);
            let won = after.sub_board(mv.major()) == Outcome::Win(player);
            assert_eq!(features[0] != 0, won);
            assert_eq!(features[7] != 0, after.sub_board(mv.major()) != Outcome::InProgress);
            let free = after.sub_board(mv.minor()) != Outcome::InProgress;
            assert_eq!(features[53] != 0, free);
            if after.is_over() { continue; }
            let loses_next = after.legal_moves().iter().any(|&reply| {
                let mut end = after;
                end.play(reply);
                end.outcome() == Outcome::Win(player.other())
            });
            assert_eq!(features[55] != 0, loses_next);
            examples[0] += usize::from(won);
            examples[1] += usize::from(free);
            examples[2] += usize::from(loses_next);
        }
    }
    assert!(examples.iter().all(|&n| n > 0));
}

fn example_file() -> Vec<u8> {
    let mut file = b"UTTN".to_vec();
    let mut rng = Rng::new(23);
    let sizes = [MOVE_FEATURES, 32, 16, 1];
    for v in [2, 0, 1.25f32.to_bits() as i32, 3] {
        file.extend(v.to_le_bytes());
    }
    for widths in sizes.windows(2) {
        let (a, b) = (widths[0], widths[1]);
        file.extend((a as i32).to_le_bytes());
        file.extend((b as i32).to_le_bytes());
        for _ in 0..(a + 1) * b {
            file.extend(((0.06 * rng.gaussian()) as f32).to_le_bytes());
        }
    }
    file
}

#[test]
fn policy_round_trip_and_legal_softmax_match_a_scalar_forward_pass() {
    let file = example_file();
    let net = Network::read(&file).unwrap();
    assert_eq!(net.to_bytes(), file);
    assert_eq!(net.output_function(), OutputFunction::Softmax);
    assert_eq!(net.output_size(), CELLS);
    let mut scratch = net.scratch();
    for board in positions(2, 13) {
        let mut expected = [0.; CELLS];
        for (cell, features) in rows(&board) {
            let mut x = features.map(f64::from).to_vec();
            for layer in net.layers() {
                x = layer.bias.iter().enumerate().map(|(j, &bias)| {
                    let mut value = f64::from(bias);
                    for (i, &v) in x.iter().enumerate() {
                        value += v * f64::from(layer.weights[i * layer.outputs() + j]);
                    }
                    if layer.outputs() == 1 { value } else { value.max(0.0) }
                }).collect();
            }
            expected[cell] = (x[0] * 1.25).exp();
        }
        let sum = expected.iter().sum::<f64>();
        let got = net.forward(&board.encode(), &mut scratch);
        assert!((got.iter().sum::<f32>() - 1.).abs() < 1e-5);
        for (&actual, value) in got.iter().zip(expected) {
            if value == 0.0 { assert_eq!(actual, 0.); }
            assert!((f64::from(actual) - value / sum).abs() < 1e-5);
        }
    }
}

#[test]
fn route_format_rejects_invalid_dimensions_truncation_and_nonfinite_parameters() {
    let file = example_file();
    for at in [8, 16, 20, 24, 28, file.len() - 1] {
        assert_eq!(Network::read(&file[..at]).unwrap_err(), NetworkError::Truncated);
    }
    for (at, value) in [(8, u32::MAX), (12, 0), (12, f32::NAN.to_bits()), (16, 0), (20, 95),
                        (24, u32::MAX), (28, f32::INFINITY.to_bits())] {
        let mut bad = file.clone();
        bad[at..at + 4].copy_from_slice(&value.to_le_bytes());
        assert!(matches!(Network::read(&bad), Err(NetworkError::Invalid(_))));
    }
    let mut extra = file;
    extra.push(0);
    assert_eq!(Network::read(&extra).unwrap_err(), NetworkError::TrailingData);
}
