package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Arrays;

/**
 * A small neural network that evaluates a position in plain Java.
 * <p>
 * A search asks for one evaluation per leaf, thousands of times per second, from several threads. The networks are tiny
 * (about 200 000 multiply-adds), so what a general purpose library spends its time on is not the arithmetic but the work around every call.
 * Measured on this project, a DL4J forward pass for one position took about 280 microseconds and did not get faster with
 * more threads, while this class takes about 40 microseconds and scales with the number of threads.
 * <p>
 * <b>What it computes.</b> The input is the encoding of {@link BoardEncoder}: for each of the 9 sub boards 3x3 cells
 * with 4 channels. Then
 * <ol>
 *   <li>optionally a convolution that looks at each sub board on its own: a 3x3 window over the cells of the sub board
 *   (zero padding, so the output is again 3x3 per sub board), {@code convOut} output channels, ReLU;</li>
 *   <li>any number of dense layers with ReLU, the output of the convolution being flattened in front of the first one
 *   (see {@link #CHANNELS_FIRST}) or, without a convolution, the 324 input numbers used as they are;</li>
 *   <li>a last dense layer followed by the output function: {@link #TANH} for a value, {@link #SOFTMAX} for a policy.</li>
 * </ol>
 * <b>Threads.</b> The weights never change, and every thread works in buffers of its own, so one instance can be shared by
 * all the threads of a search. The array returned by {@link #forward} belongs to the calling thread and is overwritten by
 * its next call.
 * <p>
 * <b>File format</b> ({@code .uttn}, all numbers little endian, see {@link #write} and {@link #read}): the bytes "UTTN",
 * int version (1), int output function, int flatten order, int convOut (0 for no convolution), then if there is a
 * convolution its weights {@code [out][in=4][row 3][col 3]} and biases {@code [out]}, then int number of dense layers and for
 * each one int in, int out, weights {@code [in][out]} (row major, so the weights of one input are next to each other) and
 * biases {@code [out]}. Floats are 32 bit.
 */
public final class FastNetwork {

    /**
     * the output function that squeezes a single number into -1 to 1, for a value.
     */
    public static final int TANH = 1;
    /**
     * the output function that turns the numbers into a distribution that adds up to 1, for a policy.
     */
    public static final int SOFTMAX = 2;
    /**
     * the output is left as it is.
     */
    public static final int IDENTITY = 0;
    /**
     * the convolution output is flattened as {@code [sub board][row][col][channel]}, the order it is computed in.
     */
    public static final int CHANNELS_LAST = 0;
    /**
     * the convolution output is flattened as {@code [channel][sub board][row][col]}, which is what PyTorch does.
     */
    public static final int CHANNELS_FIRST = 1;

    private static final byte[] MAGIC = {'U', 'T', 'T', 'N'};
    private static final int VERSION = 1;
    private static final int SUB_BOARDS = BoardEncoder.MAJOR_BOARDS;
    private static final int CELLS_PER_SUB_BOARD = BoardEncoder.BOARD_SIZE * BoardEncoder.BOARD_SIZE;
    private static final int CHANNELS = BoardEncoder.CHANNELS;
    private static final int MAX_LAYER_SIZE = 1 << 16;
    private static final long MAX_WEIGHTS = 50_000_000L;

    private final int outputFunction;
    private final int flattenOrder;
    private final int convOut;
    /**
     * {@code [kernel row][kernel col][in channel][out channel]}, ordered so that the loop over out channels is a loop over neighbours in memory.
     */
    private final float[] convWeights;
    private final float[] convBias;
    private final float[][] denseWeights;
    private final float[][] denseBias;
    private final int[] denseIn;
    private final int[] denseOut;
    private final int maxWidth;
    /**
     * the same weights in the order of the file, kept so that the network can be written out again.
     */
    private final float[] convWeightsAsStored;

    private final ThreadLocal<Scratch> scratch = ThreadLocal.withInitial(Scratch::new);

    private final class Scratch {
        final float[] conv = new float[SUB_BOARDS * CELLS_PER_SUB_BOARD * Math.max(1, convOut)];
        final float[] first = new float[maxWidth];
        final float[] second = new float[maxWidth];
    }

    /**
     * builds a network from weights. Everything is copied and checked, so the arrays can be reused by the caller.
     *
     * @param outputFunction {@link #TANH}, {@link #SOFTMAX} or {@link #IDENTITY}
     * @param flattenOrder   {@link #CHANNELS_LAST} or {@link #CHANNELS_FIRST}, only matters with a convolution
     * @param convOut        number of convolution channels, 0 for a network without one
     * @param convWeights    {@code [out][in=4][row 3][col 3]}, null without a convolution
     * @param convBias       {@code [out]}, null without a convolution
     * @param denseWeights   for each dense layer {@code [in][out]} row major
     * @param denseBias      for each dense layer {@code [out]}
     */
    public FastNetwork(int outputFunction, int flattenOrder, int convOut, float[] convWeights, float[] convBias,
                       float[][] denseWeights, float[][] denseBias) {
        if (outputFunction != TANH && outputFunction != SOFTMAX && outputFunction != IDENTITY) {
            throw new IllegalArgumentException("unknown output function " + outputFunction);
        }
        if (flattenOrder != CHANNELS_LAST && flattenOrder != CHANNELS_FIRST) {
            throw new IllegalArgumentException("unknown flatten order " + flattenOrder);
        }
        if (convOut < 0 || convOut > MAX_LAYER_SIZE) {
            throw new IllegalArgumentException("bad number of convolution channels " + convOut);
        }
        if (denseWeights.length == 0 || denseWeights.length != denseBias.length) {
            throw new IllegalArgumentException("a network needs at least one dense layer, with a bias for each");
        }
        this.outputFunction = outputFunction;
        this.flattenOrder = flattenOrder;
        this.convOut = convOut;
        int width = BoardEncoder.INPUT_SIZE;
        if (convOut > 0) {
            int expected = convOut * CHANNELS * CELLS_PER_SUB_BOARD;
            if (convWeights == null || convWeights.length != expected || convBias == null || convBias.length != convOut) {
                throw new IllegalArgumentException("the convolution needs " + expected + " weights and " + convOut + " biases");
            }
            this.convWeightsAsStored = convWeights.clone();
            this.convWeights = new float[expected];
            for (int out = 0; out < convOut; out++) {
                for (int in = 0; in < CHANNELS; in++) {
                    for (int row = 0; row < BoardEncoder.BOARD_SIZE; row++) {
                        for (int col = 0; col < BoardEncoder.BOARD_SIZE; col++) {
                            this.convWeights[((row * BoardEncoder.BOARD_SIZE + col) * CHANNELS + in) * convOut + out]
                                    = convWeights[((out * CHANNELS + in) * BoardEncoder.BOARD_SIZE + row) * BoardEncoder.BOARD_SIZE + col];
                        }
                    }
                }
            }
            this.convBias = convBias.clone();
            width = SUB_BOARDS * CELLS_PER_SUB_BOARD * convOut;
        } else {
            this.convWeights = null;
            this.convBias = null;
            this.convWeightsAsStored = null;
        }
        int layers = denseWeights.length;
        this.denseWeights = new float[layers][];
        this.denseBias = new float[layers][];
        this.denseIn = new int[layers];
        this.denseOut = new int[layers];
        int widest = Math.max(width, convOut > 0 ? width : 0);
        for (int layer = 0; layer < layers; layer++) {
            int in = width;
            if (denseWeights[layer].length % in != 0) {
                throw new IllegalArgumentException("dense layer " + layer + " has " + denseWeights[layer].length
                        + " weights, which is not a multiple of its " + in + " inputs");
            }
            int out = denseWeights[layer].length / in;
            if (out < 1 || out > MAX_LAYER_SIZE || denseBias[layer].length != out) {
                throw new IllegalArgumentException("dense layer " + layer + " does not fit: " + in + " inputs, " + out
                        + " outputs, " + denseBias[layer].length + " biases");
            }
            this.denseWeights[layer] = denseWeights[layer].clone();
            this.denseBias[layer] = denseBias[layer].clone();
            this.denseIn[layer] = in;
            this.denseOut[layer] = out;
            widest = Math.max(widest, out);
            width = out;
        }
        this.maxWidth = widest;
    }

    /**
     * @return how many numbers {@link #forward} returns
     */
    public int outputSize() {
        return denseOut[denseOut.length - 1];
    }

    /**
     * evaluates one encoded position.
     *
     * @param encoded the {@link BoardEncoder#INPUT_SIZE} numbers of {@link BoardEncoder#encode}
     * @return the output of the network in its first {@link #outputSize()} entries (the array itself can be longer, it is a
     * reusable buffer, so never use its length). The array is owned by the calling thread and is
     * overwritten by its next call to this method, copy it if you need to keep it.
     */
    public float[] forward(float[] encoded) {
        if (encoded.length != BoardEncoder.INPUT_SIZE) {
            throw new IllegalArgumentException("expected " + BoardEncoder.INPUT_SIZE + " numbers but got " + encoded.length);
        }
        Scratch s = scratch.get();
        float[] source;
        if (convOut > 0) {
            convolve(encoded, s.conv);
            if (flattenOrder == CHANNELS_FIRST) {
                int cells = SUB_BOARDS * CELLS_PER_SUB_BOARD;
                for (int cell = 0; cell < cells; cell++) {
                    for (int channel = 0; channel < convOut; channel++) {
                        s.first[channel * cells + cell] = s.conv[cell * convOut + channel];
                    }
                }
                source = s.first;
            } else {
                source = s.conv;
            }
        } else {
            source = encoded;
        }
        float[] target = (source == s.first) ? s.second : s.first;
        int last = denseWeights.length - 1;
        for (int layer = 0; layer <= last; layer++) {
            dense(source, denseWeights[layer], denseBias[layer], denseIn[layer], denseOut[layer], target, layer < last);
            source = target;
            target = (source == s.first) ? s.second : s.first;
        }
        int size = denseOut[last];
        if (outputFunction == TANH) {
            for (int i = 0; i < size; i++) {
                source[i] = (float) Math.tanh(source[i]);
            }
        } else if (outputFunction == SOFTMAX) {
            float max = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < size; i++) {
                max = Math.max(max, source[i]);
            }
            float sum = 0;
            for (int i = 0; i < size; i++) {
                source[i] = (float) Math.exp(source[i] - max);
                sum += source[i];
            }
            for (int i = 0; i < size; i++) {
                source[i] /= sum;
            }
        }
        return source;
    }

    /**
     * the convolution of every sub board with the 3x3 kernel, zero padded, ReLU. The inputs are mostly zero (every cell has
     * exactly one of three channels set, and so on), so the zeros are skipped.
     */
    private void convolve(float[] encoded, float[] out) {
        int size = BoardEncoder.BOARD_SIZE;
        for (int subBoard = 0; subBoard < SUB_BOARDS; subBoard++) {
            for (int row = 0; row < size; row++) {
                for (int col = 0; col < size; col++) {
                    int base = ((subBoard * size + row) * size + col) * convOut;
                    System.arraycopy(convBias, 0, out, base, convOut);
                    for (int kernelRow = 0; kernelRow < size; kernelRow++) {
                        int r = row + kernelRow - 1;
                        if (r < 0 || r >= size) {
                            continue;
                        }
                        for (int kernelCol = 0; kernelCol < size; kernelCol++) {
                            int c = col + kernelCol - 1;
                            if (c < 0 || c >= size) {
                                continue;
                            }
                            int inputBase = ((subBoard * size + r) * size + c) * CHANNELS;
                            int weightBase = (kernelRow * size + kernelCol) * CHANNELS * convOut;
                            for (int channel = 0; channel < CHANNELS; channel++) {
                                float value = encoded[inputBase + channel];
                                if (value == 0f) {
                                    continue;
                                }
                                int w = weightBase + channel * convOut;
                                for (int o = 0; o < convOut; o++) {
                                    out[base + o] += value * convWeights[w + o];
                                }
                            }
                        }
                    }
                    for (int o = 0; o < convOut; o++) {
                        if (out[base + o] < 0) {
                            out[base + o] = 0;
                        }
                    }
                }
            }
        }
    }

    private static void dense(float[] in, float[] weights, float[] bias, int inputs, int outputs, float[] out, boolean relu) {
        System.arraycopy(bias, 0, out, 0, outputs);
        for (int i = 0; i < inputs; i++) {
            float value = in[i];
            if (value == 0f) {
                continue;
            }
            int row = i * outputs;
            for (int o = 0; o < outputs; o++) {
                out[o] += value * weights[row + o];
            }
        }
        if (relu) {
            for (int o = 0; o < outputs; o++) {
                if (out[o] < 0) {
                    out[o] = 0;
                }
            }
        }
    }

    /**
     * writes the network in the format described in the class comment.
     */
    public void write(OutputStream stream) throws IOException {
        DataOutputStream out = new DataOutputStream(stream);
        out.write(MAGIC);
        writeInt(out, VERSION);
        writeInt(out, outputFunction);
        writeInt(out, flattenOrder);
        writeInt(out, convOut);
        if (convOut > 0) {
            writeFloats(out, convWeightsAsStored);
            writeFloats(out, convBias);
        }
        writeInt(out, denseWeights.length);
        for (int layer = 0; layer < denseWeights.length; layer++) {
            writeInt(out, denseIn[layer]);
            writeInt(out, denseOut[layer]);
            writeFloats(out, denseWeights[layer]);
            writeFloats(out, denseBias[layer]);
        }
        out.flush();
    }

    /**
     * reads a network written by {@link #write} or by the training scripts.
     *
     * @throws IOException if the data is not a network of this format, is cut short or does not add up
     */
    public static FastNetwork read(InputStream stream) throws IOException {
        DataInputStream in = new DataInputStream(stream);
        byte[] magic = new byte[4];
        in.readFully(magic);
        if (!Arrays.equals(magic, MAGIC)) {
            throw new IOException("not a network file (it should start with UTTN)");
        }
        int version = readInt(in);
        if (version != VERSION) {
            throw new IOException("network file version " + version + " is not supported, expected " + VERSION);
        }
        int outputFunction = readInt(in);
        int flattenOrder = readInt(in);
        int convOut = readInt(in);
        if (convOut < 0 || convOut > MAX_LAYER_SIZE) {
            throw new IOException("bad number of convolution channels " + convOut);
        }
        float[] convWeights = null;
        float[] convBias = null;
        if (convOut > 0) {
            convWeights = readFloats(in, convOut * CHANNELS * CELLS_PER_SUB_BOARD);
            convBias = readFloats(in, convOut);
        }
        int layers = readInt(in);
        if (layers < 1 || layers > 64) {
            throw new IOException("bad number of dense layers " + layers);
        }
        float[][] weights = new float[layers][];
        float[][] biases = new float[layers][];
        int expectedIn = (convOut > 0) ? SUB_BOARDS * CELLS_PER_SUB_BOARD * convOut : BoardEncoder.INPUT_SIZE;
        for (int layer = 0; layer < layers; layer++) {
            int inputs = readInt(in);
            int outputs = readInt(in);
            if (inputs != expectedIn || outputs < 1 || outputs > MAX_LAYER_SIZE || (long) inputs * outputs > MAX_WEIGHTS) {
                throw new IOException("dense layer " + layer + " is " + inputs + " x " + outputs + " but should take " + expectedIn + " inputs");
            }
            weights[layer] = readFloats(in, inputs * outputs);
            biases[layer] = readFloats(in, outputs);
            expectedIn = outputs;
        }
        if (in.read() != -1) {
            throw new IOException("unexpected data after the last layer");
        }
        try {
            return new FastNetwork(outputFunction, flattenOrder, convOut, convWeights, convBias, weights, biases);
        } catch (IllegalArgumentException e) {
            throw new IOException(e.getMessage(), e);
        }
    }

    private static void writeInt(DataOutputStream out, int value) throws IOException {
        out.writeInt(Integer.reverseBytes(value));
    }

    private static int readInt(DataInputStream in) throws IOException {
        return Integer.reverseBytes(in.readInt());
    }

    private static void writeFloats(DataOutputStream out, float[] values) throws IOException {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        buffer.asFloatBuffer().put(values);
        out.write(buffer.array());
    }

    private static float[] readFloats(DataInputStream in, int count) throws IOException {
        byte[] bytes = new byte[count * 4];
        in.readFully(bytes);
        float[] values = new float[count];
        FloatBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        buffer.get(values);
        return values;
    }
}
