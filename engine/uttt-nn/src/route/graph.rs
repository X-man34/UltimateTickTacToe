//! One node per sub-board, one edge per cell. Each round combines incoming and
//! outgoing messages. The two projections of the final nodes are added to the
//! first layer of the move scorer, before its ReLU.

use super::{affine, Dense, NetworkError, Position, EDGE_FEATURES, MOVE_FEATURES, NODE_FEATURES};

const MAX_CHANNELS: usize = 32;
const MAX_STATE: usize = 64;
const MAX_HIDDEN: usize = 64;
const MAX_INPUT: usize = NODE_FEATURES + MAX_STATE + 3 * MAX_CHANNELS;
pub(super) type Projections = [[f32; 2 * MAX_HIDDEN]; 9];

/// Each round has three matrices, followed by a final node projection and
/// the ordinary per-move MLP. Check every boundary before accepting the file.
pub(super) fn validate(rounds: usize, layers: &[Dense], inputs: &[usize]) -> Result<usize, NetworkError> {
    if rounds == 0 {
        return Ok(0);
    }
    let start = 3 * rounds;
    if layers.len() < start + 3 {
        return Err(NetworkError::Invalid("missing graph layers".into()));
    }
    let mut width = NODE_FEATURES;
    for i in (0..start).step_by(3) {
        let channels = layers[i + 1].outputs();
        let state = layers[i + 2].outputs();
        if channels > MAX_CHANNELS || state > MAX_STATE || layers[i].outputs() != 2 * channels
            || inputs[i..i + 3] != [width, EDGE_FEATURES, width + 3 * channels]
        {
            return Err(NetworkError::Invalid(format!("bad graph dimensions at layer {i}")));
        }
        width = NODE_FEATURES + state;
    }
    let hidden = layers[start + 1].outputs();
    if inputs[start] != width || layers[start].outputs() != 2 * hidden || hidden > MAX_HIDDEN
        || inputs[start + 1] != MOVE_FEATURES
    {
        return Err(NetworkError::Invalid("bad graph projection".into()));
    }
    Ok(start + 1)
}

pub(super) fn project(position: &Position, layers: &[Dense]) -> Projections {
    let mut nodes = [[0.; MAX_INPUT]; 9];
    let mut edges = [[0.; EDGE_FEATURES]; 81];
    position.graph(
        |i, row| nodes[i][..NODE_FEATURES].copy_from_slice(&row.map(f32::from)),
        |i, row| edges[i] = row.map(f32::from),
    );

    let mut width = NODE_FEATURES;
    for step in layers.chunks_exact(3) {
        let channels = step[1].outputs();
        let mut pairs = [[0.; MAX_CHANNELS * 2]; 9];
        batch(&nodes, width, &step[0], &mut pairs, false);
        let mut messages = [[0.; MAX_CHANNELS]; 81];
        batch(&edges, EDGE_FEATURES, &step[1], &mut messages, false);
        // Accumulate the outgoing mean, outgoing max and incoming mean at each node.
        let mut sent = [[0.; MAX_CHANNELS]; 9];
        let mut peak = [[0_f32; MAX_CHANNELS]; 9];
        let mut received = [[0.; MAX_CHANNELS]; 9];
        for i in 0..9 {
            for j in 0..9 {
                let message = &messages[i * 9 + j];
                for k in 0..channels {
                    let value = (message[k] + pairs[i][k] + pairs[j][channels + k]).max(0.);
                    sent[i][k] += value;
                    peak[i][k] = peak[i][k].max(value);
                    received[j][k] += value;
                }
            }
        }
        let state = step[2].outputs();
        for i in 0..9 {
            for k in 0..channels {
                nodes[i][width + k] = sent[i][k] / 9.;
                nodes[i][width + channels + k] = peak[i][k];
                nodes[i][width + 2 * channels + k] = received[i][k] / 9.;
            }
        }
        let mut updates = [[0.; MAX_STATE]; 9];
        batch(&nodes, width + 3 * channels, &step[2], &mut updates, true);
        for (node, update) in nodes.iter_mut().zip(&updates) {
            node[NODE_FEATURES..NODE_FEATURES + state].copy_from_slice(&update[..state]);
        }
        width = NODE_FEATURES + state;
    }
    let projection = layers.last().unwrap();
    let mut projected = [[0.; 2 * MAX_HIDDEN]; 9];
    batch(&nodes, width, projection, &mut projected, false);
    projected
}

/// Apply the same layer to all nine nodes or all 81 edges. Stay on the search
/// thread and reuse each loaded vector of weights for nine independent sums.
fn batch<const I: usize, const O: usize>(
    input: &[[f32; I]], width: usize, layer: &Dense, out: &mut [[f32; O]], relu: bool,
) {
    let n = layer.outputs();
    #[cfg(target_arch = "x86_64")]
    if n.is_multiple_of(8) && std::is_x86_feature_detected!("avx2") {
        // SAFETY: CPU capability checked here. The kernel checks all slice sizes.
        return unsafe { nine_rows(input, width, layer, out, relu) };
    }
    for (x, y) in input.iter().zip(out) {
        affine(&x[..width], layer, &mut y[..n], relu);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nine_rows<const I: usize, const O: usize>(
    input: &[[f32; I]], width: usize, layer: &Dense, out: &mut [[f32; O]], relu: bool,
) {
    use std::arch::x86_64::*;
    let n = layer.outputs();
    assert!(width <= I && n <= O && n.is_multiple_of(8));
    assert!(input.len() == out.len() && input.len().is_multiple_of(9));
    for (rows, target) in input.chunks_exact(9).zip(out.chunks_exact_mut(9)) {
        for k in (0..n).step_by(8) {
            // SAFETY: k + 8 <= n, the length of the bias and each weight row.
            let mut sums = [unsafe { _mm256_loadu_ps(layer.bias.as_ptr().add(k)) }; 9];
            for (i, row) in layer.weights.chunks_exact(n).take(width).enumerate() {
                let w = unsafe { _mm256_loadu_ps(row.as_ptr().add(k)) };
                for a in 0..9 {
                    let x = _mm256_set1_ps(rows[a][i]);
                    sums[a] = _mm256_add_ps(sums[a], _mm256_mul_ps(x, w));
                }
            }
            for a in 0..9 {
                let y = if relu { _mm256_max_ps(sums[a], _mm256_setzero_ps()) } else { sums[a] };
                // SAFETY: each target is exclusively borrowed, with k + 8 <= n <= O.
                unsafe { _mm256_storeu_ps(target[a].as_mut_ptr().add(k), y) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nine_board_projection_preserves_the_scalar_order_and_tail_padding() {
        let mut input = [[0.; 48]; 81];
        for (i, x) in input.as_flattened_mut().iter_mut().enumerate() {
            *x = ((i * 23 % 31) as f32 - 15.) / 13.;
        }
        for n in [7, 8, 16, 32, 64, 128] {
            let weights = (0..48 * n).map(|i| ((i * 37 % 43) as f32 - 21.) / 31.).collect();
            let layer = Dense::new(weights, vec![0.123; n]);
            for relu in [false, true] {
                let mut out = [[-1.; 128]; 81];
                batch(&input, 48, &layer, &mut out, relu);
                for (x, y) in input.iter().zip(out) {
                    let mut expected = [-1.; 128];
                    crate::dense(x, &layer, &mut expected[..n], relu);
                    assert_eq!(expected, y);
                }
            }
        }
    }
}
