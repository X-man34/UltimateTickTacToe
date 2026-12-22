package com.hottes.caleb.ultimateticktacktoe.benchmark;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.EvaluatorConfiguration;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.GameAction;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.MCTSEvaluator;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.BoardEncoder;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.TestNetworks;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.FastNetwork;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;

import java.io.File;
import java.io.OutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Times the pieces of a network guided search, to show where the time goes and to check that a change made it faster.
 * <p>
 * Usage: {@code InferenceBenchmark [evaluatorZip] [threads]}. Without a zip the networks are freshly initialised ones of
 * the shape tools/train/uttt_model.py builds, which costs the same to run as trained ones. The threads (default 4) are
 * what the search iteration numbers are measured with.
 */
public final class InferenceBenchmark {

    private static final PrintStream CONSOLE = System.out;
    private static final PrintStream QUIET = new PrintStream(OutputStream.nullOutputStream());

    private InferenceBenchmark() {
    }

    private interface Task {
        double run(int i);
    }

    private static void time(String name, int runs, Task task) {
        double sink = 0;
        for (int i = 0; i < Math.min(runs, 3000); i++) {
            sink += task.run(i);//warm up the JIT
        }
        long start = System.nanoTime();
        for (int i = 0; i < runs; i++) {
            sink += task.run(i);
        }
        double micros = (System.nanoTime() - start) / 1000.0 / runs;
        CONSOLE.printf("%-58s %9.2f us%s%n", name, micros, (sink == 42.4242) ? " " : "");
    }

    public static void main(String[] args) throws Exception {
        int threads = (args.length > 1) ? Integer.parseInt(args[1]) : 4;
        FastNetwork fastValue;
        FastNetwork fastPolicy;
        if (args.length > 0) {
            EvaluatorConfiguration saved = EvaluatorConfiguration.getInstance(new File(args[0]));
            fastValue = saved.valueNetwork().orElseThrow();
            fastPolicy = saved.policyNetwork().orElseThrow();
        } else {
            fastValue = TestNetworks.value(1);
            fastPolicy = TestNetworks.policy(2);
        }

        Random random = new Random(1);
        List<BoardState> positions = new ArrayList<>();
        for (int g = 0; g < 60; g++) {
            BoardState state = new BoardState(3);
            while (state.getEvaluation() == BoardState.Evaluation.IN_PROGRESS.label) {
                positions.add(state.getClone());
                List<GameAction> actions = state.getActions();
                UltimateTickTacToeGameAction move = (UltimateTickTacToeGameAction) actions.get(random.nextInt(actions.size()));
                move.setMarker(state.isPlayerOneTurn() ? 1 : -1);
                state.preformAction(move);
            }
        }
        int n = positions.size();
        float[] buffer = new float[BoardEncoder.INPUT_SIZE];

        CONSOLE.println("--- one evaluation, one thread ---");
        time("encode a position into a reused buffer", 200000, i -> {
            BoardEncoder.encodeInto(positions.get(i % n), buffer);
            return buffer[5];
        });
        time("FastNetwork value network (encode + forward)", 20000, i -> {
            BoardEncoder.encodeInto(positions.get(i % n), buffer);
            return fastValue.forward(buffer)[0];
        });
        time("FastNetwork policy network (encode + forward)", 20000, i -> {
            BoardEncoder.encodeInto(positions.get(i % n), buffer);
            return fastPolicy.forward(buffer)[3];
        });

        CONSOLE.println("--- evaluations per second in total, value network ---");
        for (int t : new int[]{1, 4, 8}) {
            CONSOLE.printf("%d thread(s): %9.0f%n", t, evaluationsPerSecond(t, positions, fastValue));
        }

        CONSOLE.println("--- search iterations per second (" + threads + " threads, 1 second searches, start position) ---");
        Optional<FastNetwork> none = Optional.empty();
        searchSpeed("plain rollouts", threads, none, none);
        searchSpeed("value network", threads, Optional.of(fastValue), none);
        searchSpeed("policy network", threads, none, Optional.of(fastPolicy));
        searchSpeed("value and policy network", threads, Optional.of(fastValue), Optional.of(fastPolicy));
        System.exit(0);
    }

    private static double evaluationsPerSecond(int threads, List<BoardState> positions, FastNetwork fast) throws Exception {
        ExecutorService executor = Executors.newFixedThreadPool(threads);
        long end = System.nanoTime() + 1_500_000_000L;
        List<Future<Long>> results = new ArrayList<>();
        for (int t = 0; t < threads; t++) {
            final int id = t;
            results.add(executor.submit(() -> {
                float[] buffer = new float[BoardEncoder.INPUT_SIZE];
                int i = id * 97;
                long count = 0;
                while (System.nanoTime() < end) {
                    for (int k = 0; k < 10; k++) {
                        BoardState state = positions.get((i++) % positions.size());
                        BoardEncoder.encodeInto(state, buffer);
                        fast.forward(buffer);
                        count++;
                    }
                }
                return count;
            }));
        }
        long total = 0;
        for (Future<Long> result : results) {
            total += result.get();
        }
        executor.shutdown();
        return total / 1.5;
    }

    private static void searchSpeed(String name, int threads, Optional<FastNetwork> value, Optional<FastNetwork> policy) {
        EvaluatorConfiguration configuration = new EvaluatorConfiguration(1.4, 1000, 1, threads, 0, false, false, value, policy);
        long iterations = 0;
        for (int repeat = 0; repeat < 3; repeat++) {
            MCTSEvaluator evaluator = new MCTSEvaluator(new BoardState(3), configuration);
            evaluator.log = false;
            evaluator.logger = QUIET;
            try {
                evaluator.preformSearch();
            } finally {
                System.setOut(CONSOLE);
            }
            iterations += evaluator.getCompletedTasks();
        }
        CONSOLE.printf("%-28s %9d iterations per second%n", name, iterations / 3);
    }
}
