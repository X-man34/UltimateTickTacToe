package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link FastNetwork} has to compute exactly what the trainer's network computes. These tests check it against a naive,
 * independent implementation of the same network ({@link TestNetworks#reference}); {@link FastNetworkGoldenTest} checks
 * it against PyTorch itself.
 */
class FastNetworkTest {

    private static List<BoardState> positions(int games, long seed) {
        Random random = new Random(seed);
        List<BoardState> out = new ArrayList<>();
        for (int g = 0; g < games; g++) {
            BoardState state = new BoardState(3);
            for (UltimateTickTacToeGameAction move : RandomGames.randomGame(random)) {
                out.add(state.getClone());
                state.preformAction(move);
            }
        }
        return out;
    }

    private static double largestDifference(TestNetworks.Weights weights, FastNetwork fast, List<BoardState> states) {
        double largest = 0;
        for (BoardState state : states) {
            float[] encoded = BoardEncoder.encode(state);
            double[] expected = TestNetworks.reference(weights, encoded);
            float[] actual = fast.forward(encoded);
            for (int i = 0; i < expected.length; i++) {
                largest = Math.max(largest, Math.abs(expected[i] - actual[i]));
            }
        }
        return largest;
    }

    @Test
    void theValueNetworkGivesTheSameAnswersAsTheReference() {
        TestNetworks.Weights weights = TestNetworks.valueWeights(1);
        FastNetwork fast = weights.build();
        List<BoardState> states = positions(8, 2);
        assertTrue(largestDifference(weights, fast, states) < 1e-4);
        double smallest = 1, largest = -1;
        for (BoardState state : states) {
            double v = TestNetworks.reference(weights, BoardEncoder.encode(state))[0];
            smallest = Math.min(smallest, v);
            largest = Math.max(largest, v);
        }
        assertTrue(largest - smallest > 0.2, "the test positions should give clearly different answers, otherwise it proves little");
    }

    @Test
    void thePolicyNetworkGivesTheSameAnswersAsTheReference() {
        TestNetworks.Weights weights = TestNetworks.policyWeights(3);
        FastNetwork fast = weights.build();
        assertEquals(BoardEncoder.CELLS, fast.outputSize());
        assertTrue(largestDifference(weights, fast, positions(8, 4)) < 1e-4);
        for (BoardState state : positions(2, 5)) {
            float sum = 0;
            float[] out = fast.forward(BoardEncoder.encode(state));
            for (int i = 0; i < BoardEncoder.CELLS; i++) {
                sum += out[i];
            }
            assertEquals(1f, sum, 1e-4, "a policy is a distribution");
        }
    }

    /**
     * a network trained with PyTorch flattens the output of the convolution channel by channel instead of cell by cell.
     * The same network with the weights of the first dense layer reordered must give the same answers.
     */
    @Test
    void theChannelsFirstFlattenOrderGivesTheSameAnswersWithReorderedWeights() {
        TestNetworks.Weights last = TestNetworks.valueWeights(8);
        int convOut = last.convOut();
        int outputs = last.denseBias()[0].length;
        float[][] reordered = last.denseWeights().clone();
        reordered[0] = new float[last.denseWeights()[0].length];
        for (int cell = 0; cell < 81; cell++) {
            for (int channel = 0; channel < convOut; channel++) {
                System.arraycopy(last.denseWeights()[0], (cell * convOut + channel) * outputs,
                        reordered[0], (channel * 81 + cell) * outputs, outputs);
            }
        }
        TestNetworks.Weights first = new TestNetworks.Weights(last.outputFunction(), FastNetwork.CHANNELS_FIRST, convOut,
                last.convWeights(), last.convBias(), reordered, last.denseBias());
        FastNetwork channelsLast = last.build();
        FastNetwork channelsFirst = first.build();
        for (BoardState state : positions(3, 9)) {
            float[] encoded = BoardEncoder.encode(state);
            assertEquals(channelsLast.forward(encoded)[0], channelsFirst.forward(encoded)[0], 1e-4);
        }
        assertTrue(largestDifference(first, channelsFirst, positions(2, 10)) < 1e-4, "and it matches the reference in that order");
    }

    @Test
    void aNetworkWithoutConvolutionIsJustDenseLayers() {
        //one dense layer, identity output: the output is bias + sum of weight * input, easy to work out by hand
        float[] weights = new float[BoardEncoder.INPUT_SIZE * 2];
        for (int i = 0; i < BoardEncoder.INPUT_SIZE; i++) {
            weights[i * 2] = 0.5f;//output 0 adds half of every input
            weights[i * 2 + 1] = (i % 4 == 3) ? 1f : 0f;//output 1 counts the sub board activity entries
        }
        FastNetwork network = new FastNetwork(FastNetwork.IDENTITY, FastNetwork.CHANNELS_LAST, 0, null, null,
                new float[][]{weights}, new float[][]{{1f, -2f}});
        float[] encoded = BoardEncoder.encode(new BoardState(3));
        float sum = 0;
        for (float v : encoded) {
            sum += v;
        }
        float[] out = network.forward(encoded);
        assertEquals(1f + 0.5f * sum, out[0], 1e-4);
        assertEquals(-2f + 81f, out[1], 1e-4, "the empty board has 81 cells whose sub board is playable");
    }

    @Test
    void hiddenLayersAreRectifiedAndTheOutputIsSquashed() {
        //324 -> 2 (relu) -> 1 (tanh): first hidden unit is positive, second negative and must be cut to 0
        float[] w1 = new float[BoardEncoder.INPUT_SIZE * 2];
        for (int i = 0; i < BoardEncoder.INPUT_SIZE; i++) {
            w1[i * 2] = 0.01f;
            w1[i * 2 + 1] = -0.01f;
        }
        FastNetwork network = new FastNetwork(FastNetwork.TANH, FastNetwork.CHANNELS_LAST, 0, null, null,
                new float[][]{w1, {1f, 1f}}, new float[][]{{0f, 0f}, {0f}});
        float[] encoded = BoardEncoder.encode(new BoardState(3));
        float sum = 0;
        for (float v : encoded) {
            sum += v;
        }
        assertEquals((float) Math.tanh(0.01f * sum), network.forward(encoded)[0], 1e-5);
    }

    @Test
    void theFileFormatRoundTrips() throws IOException {
        FastNetwork original = TestNetworks.policy(10);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        original.write(bytes);
        FastNetwork copy = FastNetwork.read(new ByteArrayInputStream(bytes.toByteArray()));
        ByteArrayOutputStream again = new ByteArrayOutputStream();
        copy.write(again);
        assertArrayEquals(bytes.toByteArray(), again.toByteArray(), "writing what was read must give the same bytes");
        for (BoardState state : positions(2, 11)) {
            float[] encoded = BoardEncoder.encode(state);
            assertArrayEquals(original.forward(encoded).clone(), copy.forward(encoded), 0f);
        }
    }

    @Test
    void theFileFormatIsLittleEndianWithAHeaderThatCanBeReadByOtherPrograms() throws IOException {
        FastNetwork network = new FastNetwork(FastNetwork.TANH, FastNetwork.CHANNELS_LAST, 0, null, null,
                new float[][]{new float[BoardEncoder.INPUT_SIZE]}, new float[][]{{0.5f}});
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        network.write(bytes);
        ByteBuffer buffer = ByteBuffer.wrap(bytes.toByteArray()).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals('U', buffer.get(0));
        assertEquals('T', buffer.get(1));
        assertEquals('T', buffer.get(2));
        assertEquals('N', buffer.get(3));
        assertEquals(1, buffer.getInt(4), "version");
        assertEquals(FastNetwork.TANH, buffer.getInt(8), "output function");
        assertEquals(FastNetwork.CHANNELS_LAST, buffer.getInt(12), "flatten order");
        assertEquals(0, buffer.getInt(16), "convolution channels");
        assertEquals(1, buffer.getInt(20), "dense layers");
        assertEquals(BoardEncoder.INPUT_SIZE, buffer.getInt(24));
        assertEquals(1, buffer.getInt(28));
        assertEquals(0.5f, buffer.getFloat(bytes.size() - 4), 0f, "the last number of the file is the last bias");
    }

    @Test
    void brokenFilesAreRefusedWithAnExplanation() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TestNetworks.value(12).write(bytes);
        byte[] good = bytes.toByteArray();

        byte[] badMagic = good.clone();
        badMagic[0] = 'X';
        assertTrue(assertThrows(IOException.class, () -> FastNetwork.read(new ByteArrayInputStream(badMagic))).getMessage().contains("UTTN"));

        byte[] badVersion = good.clone();
        badVersion[4] = 9;
        assertTrue(assertThrows(IOException.class, () -> FastNetwork.read(new ByteArrayInputStream(badVersion))).getMessage().contains("version"));

        byte[] truncated = java.util.Arrays.copyOf(good, good.length - 10);
        assertThrows(IOException.class, () -> FastNetwork.read(new ByteArrayInputStream(truncated)));

        byte[] trailing = java.util.Arrays.copyOf(good, good.length + 4);
        assertTrue(assertThrows(IOException.class, () -> FastNetwork.read(new ByteArrayInputStream(trailing))).getMessage().contains("unexpected"));

        byte[] hugeLayer = good.clone();
        ByteBuffer.wrap(hugeLayer).order(ByteOrder.LITTLE_ENDIAN).putInt(16, 1 << 30);//convolution channels
        assertThrows(IOException.class, () -> FastNetwork.read(new ByteArrayInputStream(hugeLayer)));
    }

    @Test
    void networksThatDoNotAddUpAreRefused() {
        assertThrows(IllegalArgumentException.class, () -> new FastNetwork(FastNetwork.TANH, FastNetwork.CHANNELS_LAST, 0, null, null,
                new float[][]{new float[BoardEncoder.INPUT_SIZE + 1]}, new float[][]{{0f}}), "weights that are not a multiple of the inputs");
        assertThrows(IllegalArgumentException.class, () -> new FastNetwork(FastNetwork.TANH, FastNetwork.CHANNELS_LAST, 0, null, null,
                new float[][]{new float[BoardEncoder.INPUT_SIZE]}, new float[][]{{0f, 0f}}), "a bias that does not fit");
        assertThrows(IllegalArgumentException.class, () -> new FastNetwork(7, FastNetwork.CHANNELS_LAST, 0, null, null,
                new float[][]{new float[BoardEncoder.INPUT_SIZE]}, new float[][]{{0f}}), "an unknown output function");
        assertThrows(IllegalArgumentException.class, () -> new FastNetwork(FastNetwork.TANH, FastNetwork.CHANNELS_LAST, 4, new float[3], new float[4],
                new float[][]{new float[81 * 4]}, new float[][]{{0f}}), "the wrong number of convolution weights");
    }

    @Test
    void aPositionOfTheWrongSizeIsRefused() {
        FastNetwork network = TestNetworks.value(13);
        assertThrows(IllegalArgumentException.class, () -> network.forward(new float[10]));
    }

    /**
     * the search shares one network between all its threads. Every thread must get the answer it would get alone.
     */
    @Test
    void manyThreadsCanUseOneNetworkAtTheSameTime() throws Exception {
        FastNetwork network = TestNetworks.policy(14);
        List<BoardState> states = positions(6, 15);
        float[][] encoded = new float[states.size()][];
        float[][] expected = new float[states.size()][];
        for (int i = 0; i < encoded.length; i++) {
            encoded[i] = BoardEncoder.encode(states.get(i));
            expected[i] = network.forward(encoded[i]).clone();
        }
        ExecutorService executor = Executors.newFixedThreadPool(8);
        try {
            List<Future<Integer>> results = new ArrayList<>();
            for (int t = 0; t < 8; t++) {
                final int offset = t * 13;
                results.add(executor.submit(() -> {
                    int wrong = 0;
                    for (int round = 0; round < 200; round++) {
                        int i = (offset + round * 7) % encoded.length;
                        float[] out = network.forward(encoded[i]);
                        if (!java.util.Arrays.equals(out, expected[i])) {
                            wrong++;
                        }
                    }
                    return wrong;
                }));
            }
            for (Future<Integer> result : results) {
                assertEquals(0, result.get(), "a thread got an answer that differs from the single threaded one");
            }
        } finally {
            executor.shutdownNow();
        }
    }

    @Test
    void encodingIntoABufferGivesTheSameNumbersAndClearsWhatWasThere() {
        float[] buffer = new float[BoardEncoder.INPUT_SIZE + 5];
        java.util.Arrays.fill(buffer, 7f);
        for (BoardState state : positions(2, 16)) {
            BoardEncoder.encodeInto(state, buffer);
            assertArrayEquals(BoardEncoder.encode(state), java.util.Arrays.copyOf(buffer, BoardEncoder.INPUT_SIZE), 0f);
        }
        assertThrows(IllegalArgumentException.class, () -> BoardEncoder.encodeInto(new BoardState(3), new float[10]));
    }
}
