//! A shared policy scorer over legal source board → destination board pairs.
//!
//! A learned logit for each legal move replaces the 81 independent output weights
//! in a version 1 policy. The features are computed once, here, for both training
//! and inference. See `engine/FORMATS.md` for the binary layout.

mod features;
mod graph;
pub use features::{Position, EDGE_FEATURES, MOVE_FEATURES, NODE_FEATURES};

use super::{dense, Dense, FlattenOrder, Network, NetworkError, OutputFunction, Reader, Scratch};
use std::io::{self, Write};
use uttt_core::{CELLS, INPUT_SIZE};

pub(super) const VERSION: i32 = 2;

#[derive(Clone, Debug)]
pub(super) struct Config {
    scale: f32,
    rounds: usize,
}

pub(super) fn read(r: &mut Reader<'_>) -> Result<Network, NetworkError> {
    let rounds = r.count("message passing rounds", 4)?;
    let scale = f32::from_bits(r.i32()? as u32);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(NetworkError::Invalid("policy scale must be finite and positive".into()));
    }
    let count = r.count("policy layers", 16)?;
    if count == 0 {
        return Err(NetworkError::Invalid("missing policy layers".into()));
    }
    let mut layers = Vec::with_capacity(count);
    let mut layer_inputs = Vec::with_capacity(count);
    let mut max_width = MOVE_FEATURES;
    for index in 0..count {
        let inputs = r.count("policy inputs", 512)?;
        let outputs = r.count("policy outputs", 512)?;
        if inputs == 0 || outputs == 0 || (index == count - 1 && outputs != 1) {
            return Err(NetworkError::Invalid(format!("bad policy layer {index}: {inputs} x {outputs}")));
        }
        let weights = r.floats(inputs * outputs)?;
        let bias = r.floats(outputs)?;
        if !weights.iter().chain(&bias).all(|x| x.is_finite()) {
            return Err(NetworkError::Invalid("non-finite policy parameter".into()));
        }
        layers.push(Dense::new(weights, bias));
        layer_inputs.push(inputs);
        max_width = max_width.max(outputs);
    }
    let start = graph::validate(rounds, &layers, &layer_inputs)?;
    let mut width = MOVE_FEATURES;
    for i in start..layers.len() {
        if layer_inputs[i] != width {
            return Err(NetworkError::Invalid(format!("policy layer {i} should have {width} inputs")));
        }
        width = layers[i].outputs();
    }
    if r.at != r.bytes.len() {
        return Err(NetworkError::TrailingData);
    }
    Ok(Network {
        route: Some(Config { scale, rounds }),
        output_function: OutputFunction::Softmax,
        flatten_order: FlattenOrder::ChannelsLast,
        conv: None,
        conv_weights_by_tap: Vec::new(),
        conv_channels: 0,
        layers,
        layer_inputs,
        max_width,
    })
}

impl Config {
    pub(super) fn write(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&(self.rounds as i32).to_le_bytes())?;
        out.write_all(&self.scale.to_le_bytes())
    }

    pub(super) fn forward<'s>(
        &self,
        layers: &[Dense],
        input: &[f32; INPUT_SIZE],
        scratch: &'s mut Scratch,
    ) -> &'s [f32] {
        let Scratch { conv, first, second } = scratch;
        let scores = &mut conv[..CELLS];
        scores.fill(0.);
        let mut cells = [0u8; CELLS];
        let mut count = 0;
        let position = Position::new(input);
        let start = if self.rounds == 0 { 0 } else { 3 * self.rounds + 1 };
        let (graph_layers, layers) = layers.split_at(start);
        let context = (self.rounds > 0).then(|| graph::project(&position, graph_layers));
        let mut best = f32::NEG_INFINITY;
        position.moves(|cell, features| {
            let (mut a, mut b) = (&mut first[..], &mut second[..]);
            a[..MOVE_FEATURES].copy_from_slice(&features.map(f32::from));
            let mut width = MOVE_FEATURES;
            for (i, layer) in layers.iter().enumerate() {
                let out = &mut b[..layer.outputs()];
                if let Some(nodes) = context.as_ref().filter(|_| i == 0) {
                    affine(&a[..width], layer, out, false);
                    for (k, y) in out.iter_mut().enumerate() {
                        *y = (*y + nodes[cell / 9][k] + nodes[cell % 9][k + layer.outputs()]).max(0.);
                    }
                } else {
                    affine(&a[..width], layer, out, i + 1 < layers.len());
                }
                std::mem::swap(&mut a, &mut b);
                width = layer.outputs();
            }
            scores[cell] = a[0];
            cells[count] = cell as u8;
            count += 1;
            best = best.max(a[0]);
        });
        // Only exponentiate legal logits. If no moves were emitted leave every prior zero.
        if !best.is_finite() {
            scores.fill(0.0);
            return scores;
        }
        let mut sum = 0.0;
        for &cell in &cells[..count] {
            let value = &mut scores[cell as usize];
            *value = ((*value - best) * self.scale).exp();
            sum += *value;
        }
        for &cell in &cells[..count] {
            let value = &mut scores[cell as usize];
            *value /= sum;
        }
        scores
    }
}

// Small matrix-vector products dominate inference here. Keep each output vector in registers
// over all input rows. The portable path also handles arbitrary layer widths.
#[inline(never)]
fn affine(input: &[f32], layer: &Dense, out: &mut [f32], relu: bool) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: avx2 was checked above. The kernel checks slice lengths before any load or store.
        unsafe {
            match out.len() {
                8 => return avx2::<1>(input, layer, out, relu),
                16 => return avx2::<2>(input, layer, out, relu),
                32 => return avx2::<4>(input, layer, out, relu),
                64 => return avx2::<8>(input, layer, out, relu),
                128 => return avx2::<16>(input, layer, out, relu),
                _ => {}
            }
        }
    }
    dense(input, layer, out, relu);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2<const N: usize>(input: &[f32], layer: &Dense, out: &mut [f32], relu: bool) {
    use std::arch::x86_64::*;
    assert_eq!(layer.bias.len(), N * 8);
    assert_eq!(out.len(), N * 8);
    let mut sums = [_mm256_setzero_ps(); N];
    for (sum, values) in sums.iter_mut().zip(layer.bias.chunks_exact(8)) {
        // SAFETY: each chunk contains exactly eight f32 values. Alignment is not required.
        *sum = unsafe { _mm256_loadu_ps(values.as_ptr()) };
    }
    for (&x, row) in input.iter().zip(layer.weights.chunks_exact(N * 8)) {
        if N >= 16 && x == 0.0 { continue; }
        let a = _mm256_set1_ps(x);
        for (sum, values) in sums.iter_mut().zip(row.chunks_exact(8)) {
            // SAFETY: as for bias above. Separate multiply and add match the scalar implementation.
            let w = unsafe { _mm256_loadu_ps(values.as_ptr()) };
            *sum = _mm256_add_ps(*sum, _mm256_mul_ps(a, w));
        }
    }
    for (sum, values) in sums.into_iter().zip(out.chunks_exact_mut(8)) {
        let y = if relu { _mm256_max_ps(sum, _mm256_setzero_ps()) } else { sum };
        // SAFETY: this chunk has room for eight f32 values and is exclusively borrowed.
        unsafe { _mm256_storeu_ps(values.as_mut_ptr(), y) };
    }
}
