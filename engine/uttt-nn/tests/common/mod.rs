//! Helpers for the network tests: seeded random networks of the trainer's shapes, random game positions, and a
//! deliberately naive forward pass in double precision (the twin of the Java `TestNetworks.reference`).
#![allow(dead_code)]

use std::path::PathBuf;

use uttt_core::{Board, INPUT_SIZE};
use uttt_nn::{Convolution, Dense, FlattenOrder, Network, OutputFunction};

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// uniform in (0, 1]
    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }

    /// standard normal (Box-Muller)
    pub fn gaussian(&mut self) -> f64 {
        (-2.0 * self.unit().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.unit()).cos()
    }
}

/// the weights of a network, in the layouts `Network::new` takes
#[derive(Clone)]
pub struct Weights {
    pub output: OutputFunction,
    pub flatten: FlattenOrder,
    pub conv: Option<Convolution>,
    pub layers: Vec<Dense>,
}

impl Weights {
    pub fn build(&self) -> Network {
        Network::new(self.output, self.flatten, self.conv.clone(), self.layers.clone()).unwrap()
    }
}

fn gaussian_vec(rng: &mut Rng, n: usize, scale: f64) -> Vec<f32> {
    (0..n).map(|_| (rng.gaussian() * scale) as f32).collect()
}

/// random weights large enough for the outputs to differ clearly between positions, so a layout mistake cannot hide
pub fn weights(output: OutputFunction, flatten: FlattenOrder, conv_channels: usize, hidden: &[usize], outputs: usize, seed: u64) -> Weights {
    let mut rng = Rng::new(seed);
    let conv = (conv_channels > 0).then(|| Convolution {
        weights: gaussian_vec(&mut rng, conv_channels * 4 * 9, 0.4),
        bias: gaussian_vec(&mut rng, conv_channels, 0.1),
    });
    let mut sizes = vec![if conv_channels > 0 { conv_channels * 81 } else { INPUT_SIZE }];
    sizes.extend_from_slice(hidden);
    sizes.push(outputs);
    let layers = sizes
        .windows(2)
        .map(|w| Dense::new(gaussian_vec(&mut rng, w[0] * w[1], 1.5 / (w[0] as f64).sqrt()), gaussian_vec(&mut rng, w[1], 0.1)))
        .collect();
    Weights { output, flatten, conv, layers }
}

/// the shape of the trainer's value network (tools/train/uttt_model.py uses channels first; both orders are tested)
pub fn value_weights(seed: u64) -> Weights {
    weights(OutputFunction::Tanh, FlattenOrder::ChannelsLast, 16, &[128, 64], 1, seed)
}

/// the shape of the trainer's policy network
pub fn policy_weights(seed: u64) -> Weights {
    weights(OutputFunction::Softmax, FlattenOrder::ChannelsLast, 16, &[256], 81, seed)
}

/// every position of a few random games
pub fn positions(games: usize, seed: u64) -> Vec<Board> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    for _ in 0..games {
        let mut board = Board::new();
        while !board.is_over() {
            out.push(board);
            let moves = board.legal_moves();
            board.play(moves[rng.below(moves.len())]);
        }
    }
    out
}

/// the plain, slow forward pass: every number from its definition, in double precision
pub fn reference(w: &Weights, x: &[f32; INPUT_SIZE]) -> Vec<f64> {
    let mut h: Vec<f64> = match &w.conv {
        Some(conv) => {
            let c = conv.bias.len();
            let mut h = vec![0.0; 81 * c];
            for sub in 0..9 {
                for row in 0..3i32 {
                    for col in 0..3i32 {
                        let cell = sub * 9 + (row * 3 + col) as usize;
                        for oc in 0..c {
                            let mut sum = f64::from(conv.bias[oc]);
                            for input in 0..4 {
                                for kr in 0..3i32 {
                                    for kc in 0..3i32 {
                                        let (r, cc) = (row + kr - 1, col + kc - 1);
                                        if !(0..3).contains(&r) || !(0..3).contains(&cc) {
                                            continue;
                                        }
                                        let weight = conv.weights[((oc * 4 + input) * 3 + kr as usize) * 3 + kc as usize];
                                        sum += f64::from(weight) * f64::from(x[(sub * 9 + (r * 3 + cc) as usize) * 4 + input]);
                                    }
                                }
                            }
                            let at = match w.flatten {
                                FlattenOrder::ChannelsLast => cell * c + oc,
                                FlattenOrder::ChannelsFirst => oc * 81 + cell,
                            };
                            h[at] = sum.max(0.0);
                        }
                    }
                }
            }
            h
        }
        None => x.iter().map(|&v| f64::from(v)).collect(),
    };
    for (layer_index, layer) in w.layers.iter().enumerate() {
        let out = layer.bias.len();
        let mut next = vec![0.0; out];
        for (o, n) in next.iter_mut().enumerate() {
            let mut sum = f64::from(layer.bias[o]);
            for (i, &hi) in h.iter().enumerate() {
                sum += hi * f64::from(layer.weights[i * out + o]);
            }
            *n = if layer_index + 1 < w.layers.len() { sum.max(0.0) } else { sum };
        }
        h = next;
    }
    match w.output {
        OutputFunction::Identity => {}
        OutputFunction::Tanh => h.iter_mut().for_each(|v| *v = v.tanh()),
        OutputFunction::Softmax => {
            let max = h.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            h.iter_mut().for_each(|v| *v = (*v - max).exp());
            let total: f64 = h.iter().sum();
            h.iter_mut().for_each(|v| *v /= total);
        }
    }
    h
}

/// the largest difference between the network and the reference over the positions
pub fn largest_difference(w: &Weights, net: &Network, boards: &[Board]) -> f64 {
    let mut scratch = net.scratch();
    let mut largest: f64 = 0.0;
    for board in boards {
        let x = board.encode();
        let expected = reference(w, &x);
        let actual = net.forward(&x, &mut scratch);
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(&expected) {
            largest = largest.max((f64::from(*a) - e).abs());
        }
    }
    largest
}

pub fn repo_file(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(relative)
}
