//! The `.uttn` file format, the PyTorch golden fixtures, and the real networks of the game (bob and frank).

mod common;

use common::{policy_weights, positions, repo_file, value_weights, Rng};
use uttt_core::{Board, Move, CELLS, INPUT_SIZE};
use uttt_nn::{Dense, FlattenOrder, Network, NetworkError, OutputFunction};

fn read_file(relative: &str) -> Vec<u8> {
    let path = repo_file(relative);
    std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------------------------------- format

#[test]
fn the_file_format_round_trips_byte_for_byte() {
    let original = policy_weights(10).build();
    let bytes = original.to_bytes();
    let copy = Network::read(&bytes).unwrap();
    assert_eq!(copy.to_bytes(), bytes, "writing what was read must give the same bytes");
    let (mut a, mut b) = (original.scratch(), copy.scratch());
    for board in positions(2, 11) {
        let x = board.encode();
        assert_eq!(original.forward(&x, &mut a), copy.forward(&x, &mut b));
    }
}

#[test]
fn the_header_is_little_endian_and_readable_by_other_programs() {
    let net = Network::new(OutputFunction::Tanh, FlattenOrder::ChannelsLast, None, vec![Dense::new(vec![0.0; INPUT_SIZE], vec![0.5])]).unwrap();
    let bytes = net.to_bytes();
    let int = |at: usize| i32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    assert_eq!(&bytes[..4], b"UTTN");
    assert_eq!(int(4), 1, "version");
    assert_eq!(int(8), 1, "output function tanh");
    assert_eq!(int(12), 0, "flatten order");
    assert_eq!(int(16), 0, "convolution channels");
    assert_eq!(int(20), 1, "dense layers");
    assert_eq!(int(24), INPUT_SIZE as i32);
    assert_eq!(int(28), 1);
    assert_eq!(f32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap()), 0.5, "the last number is the last bias");
    assert_eq!(bytes.len(), 32 + 4 * (INPUT_SIZE + 1));
}

#[test]
fn broken_files_are_refused_with_an_explanation() {
    let good = value_weights(12).build().to_bytes();

    let mut bad_magic = good.clone();
    bad_magic[0] = b'X';
    let err = Network::read(&bad_magic).unwrap_err();
    assert_eq!(err, NetworkError::NotANetwork);
    assert!(err.to_string().contains("UTTN"));

    let mut bad_version = good.clone();
    bad_version[4] = 9;
    let err = Network::read(&bad_version).unwrap_err();
    assert_eq!(err, NetworkError::UnsupportedVersion(9));
    assert!(err.to_string().contains("version"));

    assert_eq!(Network::read(&good[..good.len() - 10]).unwrap_err(), NetworkError::Truncated);
    assert_eq!(Network::read(&[]).unwrap_err(), NetworkError::Truncated);

    let mut trailing = good.clone();
    trailing.extend_from_slice(&[0; 4]);
    let err = Network::read(&trailing).unwrap_err();
    assert_eq!(err, NetworkError::TrailingData);
    assert!(err.to_string().contains("unexpected"));

    let mut huge = good.clone();
    huge[16..20].copy_from_slice(&(1i32 << 30).to_le_bytes()); // convolution channels
    assert!(matches!(Network::read(&huge), Err(NetworkError::Invalid(_))));

    let mut negative = good.clone();
    negative[16..20].copy_from_slice(&(-1i32).to_le_bytes());
    assert!(matches!(Network::read(&negative), Err(NetworkError::Invalid(_))));

    let mut bad_output = good.clone();
    bad_output[8..12].copy_from_slice(&7i32.to_le_bytes());
    assert!(Network::read(&bad_output).unwrap_err().to_string().contains("output function"));

    let mut bad_flatten = good;
    bad_flatten[12..16].copy_from_slice(&5i32.to_le_bytes());
    assert!(Network::read(&bad_flatten).unwrap_err().to_string().contains("flatten"));
}

#[test]
fn a_layer_that_does_not_follow_from_the_previous_one_is_refused() {
    let mut bytes = Network::new(OutputFunction::Tanh, FlattenOrder::ChannelsLast, None, vec![Dense::new(vec![0.0; INPUT_SIZE], vec![0.5])])
        .unwrap()
        .to_bytes();
    bytes[24..28].copy_from_slice(&100i32.to_le_bytes()); // the layer claims 100 inputs instead of 324
    let err = Network::read(&bytes).unwrap_err();
    assert!(err.to_string().contains("should take 324"), "{err}");
}

/// what the Java reader cannot promise: damaged files of any kind give an error, never a crash or a huge allocation
#[test]
fn corrupted_files_never_crash_the_reader() {
    let good = value_weights(13).build().to_bytes();
    let mut rng = Rng::new(14);
    for _ in 0..3000 {
        let mut bytes = good.clone();
        match rng.below(3) {
            0 => {
                // flip a few bytes, mostly in the header where the sizes are
                for _ in 0..1 + rng.below(4) {
                    let at = if rng.below(2) == 0 { rng.below(40) } else { rng.below(bytes.len()) };
                    bytes[at] = rng.next_u64() as u8;
                }
            }
            1 => bytes.truncate(rng.below(bytes.len())),
            _ => bytes = (0..rng.below(64)).map(|_| rng.next_u64() as u8).collect(),
        }
        if let Ok(net) = Network::read(&bytes) {
            // a damaged float is still a valid file; it must still evaluate without panicking
            let mut scratch = net.scratch();
            let _ = net.forward(&Board::new().encode(), &mut scratch);
        }
    }
}

// ---------------------------------------------------------------------------------------------------- PyTorch

/// networks exported by PyTorch (tools/train/make_golden.py) must give PyTorch's numbers; the Java FastNetworkGoldenTest
/// checks the same fixtures
fn check_golden(name: &str) {
    let golden: serde_json::Value = serde_json::from_slice(&read_file("src/test/resources/golden/golden.json")).unwrap();
    let net = Network::read(&read_file(&format!("src/test/resources/golden/{name}.uttn"))).unwrap();
    let inputs = golden["inputs"].as_array().unwrap();
    let expected = golden[name].as_array().unwrap();
    assert!(inputs.len() >= 20);
    let mut scratch = net.scratch();
    let (mut min, mut max) = (f64::MAX, f64::MIN);
    for (i, row) in inputs.iter().enumerate() {
        let x: Vec<f32> = row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let x: [f32; INPUT_SIZE] = x.try_into().unwrap();
        let got = net.forward(&x, &mut scratch);
        let want = expected[i].as_array().unwrap();
        assert_eq!(want.len(), got.len());
        for (j, w) in want.iter().enumerate() {
            let w = w.as_f64().unwrap();
            assert!((f64::from(got[j]) - w).abs() < 1e-5, "{name} position {i} output {j}: {} vs {w}", got[j]);
            min = min.min(w);
            max = max.max(w);
        }
    }
    assert!(max - min > 1e-2, "the fixture outputs are all alike, so the check proves nothing");
}

#[test]
fn a_value_network_from_pytorch_gives_pytorchs_numbers() {
    check_golden("value");
}

#[test]
fn a_policy_network_from_pytorch_gives_pytorchs_numbers() {
    check_golden("policy");
}

// ---------------------------------------------------------------------------------------------------- bob and frank

fn policy_on_legal_moves(net: &Network, board: &Board) -> Vec<(Move, f32)> {
    let mut scratch = net.scratch();
    let out = net.forward(&board.encode(), &mut scratch);
    board.legal_moves().iter().map(|&m| (m, out[m.cell()])).collect()
}

#[test]
fn the_game_networks_load_and_have_the_expected_shapes() {
    for (file, outputs, function) in [
        ("data/models/bob/policyNetwork.uttn", CELLS, OutputFunction::Softmax),
        ("data/models/bob/valueNetwork.uttn", 1, OutputFunction::Tanh),
        ("data/models/frank/policyNetwork.uttn", CELLS, OutputFunction::Softmax),
    ] {
        let bytes = read_file(file);
        let net = Network::read(&bytes).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(net.output_size(), outputs, "{file}");
        assert_eq!(net.output_function(), function, "{file}");
        assert_eq!(net.flatten_order(), FlattenOrder::ChannelsFirst, "{file}: trained with PyTorch");
        assert_eq!(net.conv_channels(), 16, "{file}");
        assert_eq!(net.to_bytes(), bytes, "{file}: writing it again gives the same file");
    }
}

#[test]
fn the_game_networks_give_sane_answers_in_real_positions() {
    let bob = Network::read(&read_file("data/models/bob/policyNetwork.uttn")).unwrap();
    let frank = Network::read(&read_file("data/models/frank/policyNetwork.uttn")).unwrap();
    let value = Network::read(&read_file("data/models/bob/valueNetwork.uttn")).unwrap();
    let mut scratch = value.scratch();
    for board in positions(20, 60) {
        for net in [&bob, &frank] {
            let priors = policy_on_legal_moves(net, &board);
            assert!(priors.iter().all(|(_, p)| p.is_finite() && *p >= 0.0));
            let legal_mass: f32 = priors.iter().map(|(_, p)| p).sum();
            assert!(legal_mass > 0.0 && legal_mass <= 1.0 + 1e-5);
        }
        let v = value.forward(&board.encode(), &mut scratch)[0];
        assert!((-1.0..=1.0).contains(&v) && v.is_finite());
    }
}

#[test]
fn frank_takes_a_sub_board_win_that_is_on_offer() {
    // X to move in sub board 4 holding cells 3 and 4: cell 5 completes the middle row. A policy trained on search visits
    // should put that move among its favourites.
    let board = common_board_with_win();
    let frank = Network::read(&read_file("data/models/frank/policyNetwork.uttn")).unwrap();
    let mut priors = policy_on_legal_moves(&frank, &board);
    priors.sort_by(|a, b| b.1.total_cmp(&a.1));
    let rank = priors.iter().position(|(m, _)| m.cell() == 4 * 9 + 5).unwrap();
    assert!(rank < 3, "the winning move is ranked {rank}: {priors:?}");
}

fn common_board_with_win() -> Board {
    // X takes cells 3 and 4 of sub board 4; O's last move, cell 4 of sub board 5, sends X back to sub board 4
    let cells = [4 * 9 + 3, 3 * 9 + 4, 4 * 9 + 4, 4 * 9 + 1, 9 + 5, 5 * 9 + 4];
    let board = Board::from_moves(&cells.map(Move::new)).unwrap();
    assert_eq!(board.active_boards(), 1 << 4);
    board
}
