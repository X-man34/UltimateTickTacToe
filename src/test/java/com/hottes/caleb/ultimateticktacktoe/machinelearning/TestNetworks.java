package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import java.util.Random;

/**
 * Seeded random networks of the shapes the trainer produces (see tools/train/uttt_model.py), and a deliberately naive
 * implementation of the forward pass to check {@link FastNetwork} against. The weights are large enough for the outputs to
 * differ clearly from position to position, otherwise a mistake in the weight layout could hide.
 */
public final class TestNetworks {

    public static final int CONV_OUT = 16;

    private TestNetworks() {
    }

    /**
     * the weights of a network, in the layouts {@link FastNetwork}'s constructor takes.
     */
    public record Weights(int outputFunction, int flattenOrder, int convOut, float[] convWeights, float[] convBias,
                   float[][] denseWeights, float[][] denseBias) {

        public FastNetwork build() {
            return new FastNetwork(outputFunction, flattenOrder, convOut, convWeights, convBias, denseWeights, denseBias);
        }
    }

    public static Weights weights(int outputFunction, int flattenOrder, int convOut, int[] hidden, int outputs, long seed) {
        Random random = new Random(seed);
        float[] convWeights = gaussian(random, convOut * 4 * 9, 0.4);
        float[] convBias = gaussian(random, convOut, 0.1);
        int width = convOut > 0 ? convOut * 81 : BoardEncoder.INPUT_SIZE;
        int[] sizes = new int[hidden.length + 2];
        sizes[0] = width;
        System.arraycopy(hidden, 0, sizes, 1, hidden.length);
        sizes[sizes.length - 1] = outputs;
        float[][] w = new float[sizes.length - 1][];
        float[][] b = new float[sizes.length - 1][];
        for (int layer = 0; layer < w.length; layer++) {
            w[layer] = gaussian(random, sizes[layer] * sizes[layer + 1], 1.5 / Math.sqrt(sizes[layer]));
            b[layer] = gaussian(random, sizes[layer + 1], 0.1);
        }
        return new Weights(outputFunction, flattenOrder, convOut, convOut > 0 ? convWeights : null, convOut > 0 ? convBias : null, w, b);
    }

    public static Weights valueWeights(long seed) {
        return weights(FastNetwork.TANH, FastNetwork.CHANNELS_LAST, CONV_OUT, new int[]{128, 64}, 1, seed);
    }

    public static Weights policyWeights(long seed) {
        return weights(FastNetwork.SOFTMAX, FastNetwork.CHANNELS_LAST, CONV_OUT, new int[]{256}, BoardEncoder.CELLS, seed);
    }

    public static FastNetwork value(long seed) {
        return valueWeights(seed).build();
    }

    public static FastNetwork policy(long seed) {
        return policyWeights(seed).build();
    }

    private static float[] gaussian(Random random, int count, double scale) {
        float[] out = new float[count];
        for (int i = 0; i < count; i++) {
            out[i] = (float) (random.nextGaussian() * scale);
        }
        return out;
    }

    /**
     * the plain, slow forward pass: every number is computed from its definition, in double precision.
     */
    public static double[] reference(Weights w, float[] x) {
        double[] h;
        if (w.convOut() > 0) {
            int cells = 81;
            h = new double[cells * w.convOut()];
            for (int sub = 0; sub < 9; sub++) {
                for (int row = 0; row < 3; row++) {
                    for (int col = 0; col < 3; col++) {
                        int cell = sub * 9 + row * 3 + col;
                        for (int oc = 0; oc < w.convOut(); oc++) {
                            double sum = w.convBias()[oc];
                            for (int in = 0; in < 4; in++) {
                                for (int kr = 0; kr < 3; kr++) {
                                    for (int kc = 0; kc < 3; kc++) {
                                        int r = row + kr - 1;
                                        int c = col + kc - 1;
                                        if (r < 0 || r > 2 || c < 0 || c > 2) {
                                            continue;
                                        }
                                        sum += w.convWeights()[((oc * 4 + in) * 3 + kr) * 3 + kc] * x[(sub * 9 + r * 3 + c) * 4 + in];
                                    }
                                }
                            }
                            int at = w.flattenOrder() == FastNetwork.CHANNELS_LAST ? cell * w.convOut() + oc : oc * cells + cell;
                            h[at] = Math.max(0, sum);
                        }
                    }
                }
            }
        } else {
            h = new double[x.length];
            for (int i = 0; i < x.length; i++) {
                h[i] = x[i];
            }
        }
        for (int layer = 0; layer < w.denseWeights().length; layer++) {
            int out = w.denseBias()[layer].length;
            double[] next = new double[out];
            for (int o = 0; o < out; o++) {
                double sum = w.denseBias()[layer][o];
                for (int i = 0; i < h.length; i++) {
                    sum += h[i] * w.denseWeights()[layer][i * out + o];
                }
                next[o] = layer < w.denseWeights().length - 1 ? Math.max(0, sum) : sum;
            }
            h = next;
        }
        if (w.outputFunction() == FastNetwork.TANH) {
            for (int i = 0; i < h.length; i++) {
                h[i] = Math.tanh(h[i]);
            }
        } else if (w.outputFunction() == FastNetwork.SOFTMAX) {
            double max = Double.NEGATIVE_INFINITY;
            for (double v : h) {
                max = Math.max(max, v);
            }
            double total = 0;
            for (int i = 0; i < h.length; i++) {
                h[i] = Math.exp(h[i] - max);
                total += h[i];
            }
            for (int i = 0; i < h.length; i++) {
                h[i] /= total;
            }
        }
        return h;
    }
}
