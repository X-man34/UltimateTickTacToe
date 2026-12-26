//! Binary pipe used by tools/train/train_route.py. Input is a sequence of Board::encode
//! vectors packed as bytes (0 or 1). Output order is position, then legal cell number.
//! "graph" emits 9 node and 81 edge vectors per position.
//! "predict FILE" emits all 81 probabilities in cell order for cross-language checks.

use std::io::{self, BufRead, BufWriter, Read, Write};
use uttt_core::INPUT_SIZE;
use uttt_nn::{route::{Position, EDGE_FEATURES, NODE_FEATURES}, Network};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut model = match args.as_slice() {
        [action] if action == "features" || action == "graph" => None,
        [action, path] if action == "predict" => {
            let net = Network::read(&std::fs::read(path)?)?;
            if net.output_size() != 81 {
                return Err("expected a policy".into());
            }
            let scratch = net.scratch();
            Some((net, scratch))
        }
        _ => return Err("usage: policy_data features | graph | predict FILE".into()),
    };
    let mut input = io::stdin().lock();
    let mut output = BufWriter::new(io::stdout().lock());
    let mut bytes = [0_u8; INPUT_SIZE];
    while !input.fill_buf()?.is_empty() {
        input.read_exact(&mut bytes)?;
        let x = bytes.map(f32::from);
        if let Some((net, scratch)) = model.as_mut() {
            for &p in net.forward(&x, scratch) {
                output.write_all(&p.to_le_bytes())?;
            }
        } else if args[0] == "graph" {
            let mut nodes = [[0; NODE_FEATURES]; 9];
            let mut edges = [[0; EDGE_FEATURES]; 81];
            Position::new(&x).graph(|i, f| nodes[i] = f, |i, f| edges[i] = f);
            output.write_all(nodes.as_flattened())?;
            output.write_all(edges.as_flattened())?;
        } else {
            let mut result = Ok(());
            Position::new(&x).moves(|_, row| {
                if result.is_ok() {
                    result = output.write_all(&row);
                }
            });
            result?;
        }
    }
    output.flush()?;
    Ok(())
}
