//! Times one forward pass of a network on real positions: `cargo run --release -p uttt-nn --example forward_speed [file.uttn]`
//! (default: frank's policy network). The Java FastNetwork needs about 25 us (value) / 35 us (policy) per call.

use std::time::Instant;

use uttt_core::Board;
use uttt_nn::Network;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/models/frank/policyNetwork.uttn").into());
    let net = Network::read(&std::fs::read(&path).expect("cannot read the network")).expect("not a network");
    // positions from a fixed game, so the sparsity of the input is realistic
    let mut board = Board::new();
    let mut inputs = Vec::new();
    let mut pick = 7usize;
    while !board.is_over() {
        inputs.push(board.encode());
        let moves = board.legal_moves();
        pick = (pick * 31 + 17) % 1000;
        board.play(moves[pick % moves.len()]);
    }
    let mut scratch = net.scratch();
    let mut checksum = 0.0f32;
    for x in &inputs {
        checksum += net.forward(x, &mut scratch)[0];
    }
    let calls = 200_000;
    let start = Instant::now();
    for i in 0..calls {
        checksum += net.forward(&inputs[i % inputs.len()], &mut scratch)[0];
    }
    let micros = start.elapsed().as_secs_f64() * 1e6 / calls as f64;
    println!("{path}: {} outputs, {micros:.2} us per call (checksum {checksum})", net.output_size());
}
