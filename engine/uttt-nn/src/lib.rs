//! The value and policy networks in plain Rust, the twin of the Java `FastNetwork`.
//!
//! # What a version 1 network computes
//! The input is the encoding of [`uttt_core::Board::encode`]: for each of the 9 sub boards 3x3 cells with 4 channels.
//! 1. optionally a convolution that looks at each sub board on its own: a 3x3 window over its cells (zero padding, so the
//!    output is again 3x3 per sub board), `conv_channels` output channels, ReLU;
//! 2. dense layers with ReLU; the convolution output is flattened in front of the first one in the [`FlattenOrder`] of
//!    the file (PyTorch uses channels first), or without a convolution the 324 inputs are used as they are;
//! 3. a last dense layer and the [`OutputFunction`]: tanh for a value, softmax for a policy.
//!
//! # Threads
//! A [`Network`] never changes after it is built, so one instance can be shared (`&Network`, or an `Arc`) by every search
//! thread. The working memory lives in a [`Scratch`] that each thread owns; [`Network::forward`] returns its answer in that
//! scratch.
//!
//! # File format (`.uttn`)
//! All numbers little endian, floats 32 bit: the bytes `UTTN`, i32 version (1), i32 output function, i32 flatten order, i32
//! number of convolution channels (0 for none), then with a convolution its weights `[out][in=4][row 3][col 3]` and biases
//! `[out]`, then i32 number of dense layers and for each: i32 inputs, i32 outputs, weights `[in][out]` (row major) and
//! biases `[out]`. Written by `tools/train/uttt_model.py` and the Java `FastNetwork`.
//! Version 2 policies use the same board encoding but share one scorer across legal moves.
//! See [`route`] for their feature layout and inference.

pub mod route;

use std::fmt;
use std::io::{self, Write};

use uttt_core::{CHANNELS, INPUT_SIZE};

const MAGIC: &[u8; 4] = b"UTTN";
const VERSION: i32 = 1;
const SUB_BOARDS: usize = 9;
const CELLS_PER_SUB_BOARD: usize = 9;
const CELLS: usize = SUB_BOARDS * CELLS_PER_SUB_BOARD;
/// the most outputs a layer (or convolution channels) may have, as in the Java reader
pub const MAX_LAYER_SIZE: usize = 1 << 16;
/// the most weights a dense layer may have, as in the Java reader
pub const MAX_WEIGHTS: usize = 50_000_000;
/// the most dense layers a file may have, as in the Java reader
pub const MAX_LAYERS: usize = 64;

/// What is applied to the last layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFunction {
    /// the numbers as they are
    Identity = 0,
    /// a single number squeezed into -1..1, for a value
    Tanh = 1,
    /// a distribution adding up to 1, for a policy
    Softmax = 2,
}

impl OutputFunction {
    fn from_code(code: i32) -> Option<OutputFunction> {
        match code {
            0 => Some(OutputFunction::Identity),
            1 => Some(OutputFunction::Tanh),
            2 => Some(OutputFunction::Softmax),
            _ => None,
        }
    }
}

/// How the convolution output is flattened in front of the first dense layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlattenOrder {
    /// `[sub board][row][col][channel]`, the order it is computed in
    ChannelsLast = 0,
    /// `[channel][sub board][row][col]`, what PyTorch does
    ChannelsFirst = 1,
}

impl FlattenOrder {
    fn from_code(code: i32) -> Option<FlattenOrder> {
        match code {
            0 => Some(FlattenOrder::ChannelsLast),
            1 => Some(FlattenOrder::ChannelsFirst),
            _ => None,
        }
    }
}

/// Why a network could not be built or read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetworkError {
    /// the data does not start with `UTTN`
    NotANetwork,
    /// a format version this code does not know
    UnsupportedVersion(i32),
    /// the data ends before the network does
    Truncated,
    /// there are bytes after the last layer
    TrailingData,
    /// the numbers do not describe a network that fits together
    Invalid(String),
}

impl fmt::Display for NetworkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NetworkError::NotANetwork => write!(f, "not a network file (it should start with UTTN)"),
            NetworkError::UnsupportedVersion(v) => {
                write!(f, "network file version {v} is not supported, expected {VERSION} or {}", route::VERSION)
            }
            NetworkError::Truncated => write!(f, "the network file ends too early"),
            NetworkError::TrailingData => write!(f, "unexpected data after the last layer"),
            NetworkError::Invalid(why) => write!(f, "invalid network: {why}"),
        }
    }
}

impl std::error::Error for NetworkError {}

/// One dense layer: `weights[i * outputs + o]` connects input `i` to output `o`.
#[derive(Clone, Debug, PartialEq)]
pub struct Dense {
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Dense {
    pub fn new(weights: Vec<f32>, bias: Vec<f32>) -> Dense {
        Dense { weights, bias }
    }

    pub fn outputs(&self) -> usize {
        self.bias.len()
    }
}

/// The convolution: `weights[((out * 4 + in) * 3 + row) * 3 + col]` (the file and PyTorch order), `bias[out]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Convolution {
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

/// The working memory of [`Network::forward`]; one per thread. Made by [`Network::scratch`].
#[derive(Clone, Debug)]
pub struct Scratch {
    conv: Vec<f32>,
    first: Vec<f32>,
    second: Vec<f32>,
}

/// A network, ready to evaluate positions. See the crate documentation.
#[derive(Clone, Debug)]
pub struct Network {
    route: Option<route::Config>,
    output_function: OutputFunction,
    flatten_order: FlattenOrder,
    /// as given (file order), kept so the network can be written out again
    conv: Option<Convolution>,
    /// `[kernel row][kernel col][in channel][out channel]`, so the innermost loop runs over neighbours in memory
    conv_weights_by_tap: Vec<f32>,
    conv_channels: usize,
    layers: Vec<Dense>,
    /// inputs of each dense layer
    layer_inputs: Vec<usize>,
    max_width: usize,
}

impl Network {
    /// builds a network from its weights, checking that everything fits together.
    pub fn new(
        output_function: OutputFunction,
        flatten_order: FlattenOrder,
        conv: Option<Convolution>,
        layers: Vec<Dense>,
    ) -> Result<Network, NetworkError> {
        if layers.is_empty() {
            return Err(NetworkError::Invalid("a network needs at least one dense layer".into()));
        }
        if layers.len() > MAX_LAYERS {
            return Err(NetworkError::Invalid(format!("{} dense layers, at most {MAX_LAYERS} are allowed", layers.len())));
        }
        let mut width = INPUT_SIZE;
        let mut conv_channels = 0;
        let mut conv_weights_by_tap = Vec::new();
        if let Some(c) = &conv {
            conv_channels = c.bias.len();
            if conv_channels == 0 || conv_channels > MAX_LAYER_SIZE {
                return Err(NetworkError::Invalid(format!("bad number of convolution channels {conv_channels}")));
            }
            let expected = conv_channels * CHANNELS * CELLS_PER_SUB_BOARD;
            if c.weights.len() != expected {
                return Err(NetworkError::Invalid(format!(
                    "the convolution needs {expected} weights for {conv_channels} channels, not {}",
                    c.weights.len()
                )));
            }
            conv_weights_by_tap = vec![0.0; expected];
            for out in 0..conv_channels {
                for input in 0..CHANNELS {
                    for row in 0..3 {
                        for col in 0..3 {
                            conv_weights_by_tap[((row * 3 + col) * CHANNELS + input) * conv_channels + out] =
                                c.weights[((out * CHANNELS + input) * 3 + row) * 3 + col];
                        }
                    }
                }
            }
            width = CELLS * conv_channels;
        }
        let mut max_width = width;
        let mut layer_inputs = Vec::with_capacity(layers.len());
        for (i, layer) in layers.iter().enumerate() {
            let outputs = layer.outputs();
            if outputs == 0 || outputs > MAX_LAYER_SIZE {
                return Err(NetworkError::Invalid(format!("dense layer {i} has {outputs} outputs")));
            }
            if layer.weights.len() != width * outputs {
                return Err(NetworkError::Invalid(format!(
                    "dense layer {i} takes {width} inputs to {outputs} outputs, so it needs {} weights, not {}",
                    width * outputs,
                    layer.weights.len()
                )));
            }
            layer_inputs.push(width);
            width = outputs;
            max_width = max_width.max(outputs);
        }
        Ok(Network {
            route: None,
            output_function,
            flatten_order,
            conv,
            conv_weights_by_tap,
            conv_channels,
            layers,
            layer_inputs,
            max_width,
        })
    }

    /// reads a `.uttn` file from its bytes.
    pub fn read(bytes: &[u8]) -> Result<Network, NetworkError> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(4)? != MAGIC {
            return Err(NetworkError::NotANetwork);
        }
        let version = r.i32()?;
        if version == route::VERSION {
            return route::read(&mut r);
        }
        if version != VERSION {
            return Err(NetworkError::UnsupportedVersion(version));
        }
        let output_code = r.i32()?;
        let output_function = OutputFunction::from_code(output_code)
            .ok_or_else(|| NetworkError::Invalid(format!("unknown output function {output_code}")))?;
        let flatten_code = r.i32()?;
        let flatten_order = FlattenOrder::from_code(flatten_code)
            .ok_or_else(|| NetworkError::Invalid(format!("unknown flatten order {flatten_code}")))?;
        let conv_channels = r.count("convolution channels", MAX_LAYER_SIZE)?;
        let conv = if conv_channels > 0 {
            let weights = r.floats(conv_channels * CHANNELS * CELLS_PER_SUB_BOARD)?;
            let bias = r.floats(conv_channels)?;
            Some(Convolution { weights, bias })
        } else {
            None
        };
        let layer_count = r.count("dense layers", MAX_LAYERS)?;
        if layer_count == 0 {
            return Err(NetworkError::Invalid("a network needs at least one dense layer".into()));
        }
        let mut expected_inputs = if conv_channels > 0 { CELLS * conv_channels } else { INPUT_SIZE };
        let mut layers = Vec::with_capacity(layer_count);
        for i in 0..layer_count {
            let inputs = r.count("layer inputs", MAX_WEIGHTS)?;
            let outputs = r.count("layer outputs", MAX_LAYER_SIZE)?;
            if inputs != expected_inputs || outputs == 0 || inputs * outputs > MAX_WEIGHTS {
                return Err(NetworkError::Invalid(format!(
                    "dense layer {i} is {inputs} x {outputs} but should take {expected_inputs} inputs"
                )));
            }
            let weights = r.floats(inputs * outputs)?;
            let bias = r.floats(outputs)?;
            layers.push(Dense { weights, bias });
            expected_inputs = outputs;
        }
        if r.at != bytes.len() {
            return Err(NetworkError::TrailingData);
        }
        Network::new(output_function, flatten_order, conv, layers)
    }

    /// writes the network in the `.uttn` format.
    pub fn write(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(MAGIC)?;
        if let Some(config) = &self.route {
            config.write(out)?;
        } else {
            for v in [VERSION, self.output_function as i32, self.flatten_order as i32, self.conv_channels as i32] {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        if let Some(c) = &self.conv {
            write_floats(out, &c.weights)?;
            write_floats(out, &c.bias)?;
        }
        out.write_all(&(self.layers.len() as i32).to_le_bytes())?;
        for (layer, &inputs) in self.layers.iter().zip(&self.layer_inputs) {
            out.write_all(&(inputs as i32).to_le_bytes())?;
            out.write_all(&(layer.outputs() as i32).to_le_bytes())?;
            write_floats(out, &layer.weights)?;
            write_floats(out, &layer.bias)?;
        }
        Ok(())
    }

    /// the network as `.uttn` bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write(&mut out).expect("writing to a Vec cannot fail");
        out
    }

    /// how many numbers [`Network::forward`] returns: 1 for a value network, 81 for a policy network.
    pub fn output_size(&self) -> usize {
        if self.route.is_some() {
            return CELLS;
        }
        self.layers.last().expect("a network has layers").outputs()
    }

    pub fn output_function(&self) -> OutputFunction {
        self.output_function
    }

    pub fn flatten_order(&self) -> FlattenOrder {
        self.flatten_order
    }

    /// the number of convolution channels, 0 without a convolution
    pub fn conv_channels(&self) -> usize {
        self.conv_channels
    }

    pub fn layers(&self) -> &[Dense] {
        &self.layers
    }

    /// working memory for [`Network::forward`]; make one per thread and keep reusing it.
    pub fn scratch(&self) -> Scratch {
        Scratch {
            conv: vec![0.0; CELLS * self.conv_channels.max(1)],
            first: vec![0.0; self.max_width],
            second: vec![0.0; self.max_width],
        }
    }

    /// evaluates one encoded position. The answer (exactly [`Network::output_size`] numbers) lives in `scratch` until its
    /// next use.
    ///
    /// # Panics
    /// if `scratch` was made by a network of a different shape.
    pub fn forward<'s>(&self, input: &[f32; INPUT_SIZE], scratch: &'s mut Scratch) -> &'s [f32] {
        assert!(
            scratch.first.len() >= self.max_width && scratch.conv.len() >= CELLS * self.conv_channels,
            "this scratch belongs to a smaller network; make one with Network::scratch"
        );
        if let Some(config) = &self.route {
            return config.forward(&self.layers, input, scratch);
        }
        let Scratch { conv, first, second } = scratch;
        // where the current activations are, and how many there are
        #[derive(Clone, Copy)]
        enum Buf {
            Input,
            Conv,
            First,
            Second,
        }
        let (mut at, mut width) = (Buf::Input, INPUT_SIZE);
        if self.conv_channels > 0 {
            self.convolve(input, conv);
            let c = self.conv_channels;
            width = CELLS * c;
            at = match self.flatten_order {
                FlattenOrder::ChannelsLast => Buf::Conv,
                FlattenOrder::ChannelsFirst => {
                    for cell in 0..CELLS {
                        for channel in 0..c {
                            first[channel * CELLS + cell] = conv[cell * c + channel];
                        }
                    }
                    Buf::First
                }
            };
        }
        // the activations move between the two buffers, layer by layer
        let last = self.layers.len() - 1;
        for (i, layer) in self.layers.iter().enumerate() {
            let (outputs, relu) = (layer.outputs(), i < last);
            at = match at {
                Buf::Input => {
                    dense(&input[..width], layer, &mut first[..outputs], relu);
                    Buf::First
                }
                Buf::Conv => {
                    dense(&conv[..width], layer, &mut first[..outputs], relu);
                    Buf::First
                }
                Buf::First => {
                    dense(&first[..width], layer, &mut second[..outputs], relu);
                    Buf::Second
                }
                Buf::Second => {
                    dense(&second[..width], layer, &mut first[..outputs], relu);
                    Buf::First
                }
            };
            width = outputs;
        }
        let size = self.output_size();
        let out = match at {
            Buf::First => &mut first[..size],
            Buf::Second => &mut second[..size],
            Buf::Input | Buf::Conv => unreachable!("a network has at least one dense layer"),
        };
        match self.output_function {
            OutputFunction::Identity => {}
            OutputFunction::Tanh => {
                for v in out.iter_mut() {
                    *v = f64::from(*v).tanh() as f32;
                }
            }
            OutputFunction::Softmax => {
                let max = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for v in out.iter_mut() {
                    *v = f64::from(*v - max).exp() as f32;
                    sum += *v;
                }
                for v in out.iter_mut() {
                    *v /= sum;
                }
            }
        }
        out
    }

    /// the convolution of every sub board with the 3x3 kernel, zero padded, ReLU. Most inputs are zero, so they are skipped.
    fn convolve(&self, input: &[f32; INPUT_SIZE], out: &mut [f32]) {
        let c = self.conv_channels;
        let bias = &self.conv.as_ref().expect("a convolution").bias;
        for sub in 0..SUB_BOARDS {
            for row in 0..3 {
                for col in 0..3 {
                    let base = ((sub * 3 + row) * 3 + col) * c;
                    let cell = &mut out[base..base + c];
                    cell.copy_from_slice(bias);
                    for kr in 0..3 {
                        let r = row + kr;
                        if r == 0 || r > 3 {
                            continue; // r - 1 is off the sub board
                        }
                        for kc in 0..3 {
                            let cc = col + kc;
                            if cc == 0 || cc > 3 {
                                continue;
                            }
                            let input_base = ((sub * 3 + r - 1) * 3 + cc - 1) * CHANNELS;
                            let weight_base = (kr * 3 + kc) * CHANNELS * c;
                            for channel in 0..CHANNELS {
                                let value = input[input_base + channel];
                                if value == 0.0 {
                                    continue;
                                }
                                let w = &self.conv_weights_by_tap[weight_base + channel * c..weight_base + (channel + 1) * c];
                                for (o, &weight) in cell.iter_mut().zip(w) {
                                    *o += value * weight;
                                }
                            }
                        }
                    }
                    for o in cell.iter_mut() {
                        if *o < 0.0 {
                            *o = 0.0;
                        }
                    }
                }
            }
        }
    }
}

fn dense(input: &[f32], layer: &Dense, out: &mut [f32], relu: bool) {
    let outputs = out.len();
    out.copy_from_slice(&layer.bias);
    for (i, &value) in input.iter().enumerate() {
        if value == 0.0 {
            continue;
        }
        let row = &layer.weights[i * outputs..(i + 1) * outputs];
        for (o, &w) in out.iter_mut().zip(row) {
            *o += value * w;
        }
    }
    if relu {
        for o in out.iter_mut() {
            if *o < 0.0 {
                *o = 0.0;
            }
        }
    }
}

fn write_floats(out: &mut impl Write, values: &[f32]) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    out.write_all(&bytes)
}

/// reads little endian numbers from a byte slice, checking every length against what is actually there before
/// allocating, so a corrupt file cannot ask for gigabytes.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], NetworkError> {
        let end = self.at.checked_add(n).ok_or(NetworkError::Truncated)?;
        let slice = self.bytes.get(self.at..end).ok_or(NetworkError::Truncated)?;
        self.at = end;
        Ok(slice)
    }

    fn i32(&mut self) -> Result<i32, NetworkError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    /// a count that must be 0..=max
    fn count(&mut self, what: &str, max: usize) -> Result<usize, NetworkError> {
        let v = self.i32()?;
        if v < 0 || v as usize > max {
            return Err(NetworkError::Invalid(format!("bad number of {what} {v}")));
        }
        Ok(v as usize)
    }

    fn floats(&mut self, n: usize) -> Result<Vec<f32>, NetworkError> {
        let bytes = self.take(n.checked_mul(4).ok_or(NetworkError::Truncated)?)?;
        Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }
}
