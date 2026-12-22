package com.hottes.caleb.ultimateticktacktoe.gameindependant;

import com.hottes.caleb.ultimateticktacktoe.machinelearning.FastNetwork;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.TestNetworks;
import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.BoardEncoder;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class EvaluatorConfigurationTest {

    @TempDir
    File dir;

    private static EvaluatorConfiguration sample(FastNetwork value, FastNetwork policy) {
        return new EvaluatorConfiguration(1.25, 321, 7, 3, 11, true, false, Optional.of(value), Optional.of(policy));
    }

    @Test
    void aSavedEvaluatorComesBackWithTheSameSettingsAndNetworks() throws Exception {
        FastNetwork value = TestNetworks.value(1);
        FastNetwork policy = TestNetworks.policy(2);
        File file = new File(dir, "evaluator.zip");
        sample(value, policy).saveEvaluator(file.getPath());

        EvaluatorConfiguration loaded = EvaluatorConfiguration.getInstance(file);
        assertEquals(1.25, loaded.cValue());
        assertEquals(321, loaded.maxRolloutDepth());
        assertEquals(7, loaded.computeTime());
        assertEquals(3, loaded.threads());
        assertEquals(11, loaded.stupidity());
        assertTrue(loaded.allowForcePlay());
        float[] input = BoardEncoder.encode(new BoardState(3));
        assertArrayEquals(java.util.Arrays.copyOf(value.forward(input), 1), java.util.Arrays.copyOf(loaded.valueNetwork().orElseThrow().forward(input), 1), 1e-6f);
        assertArrayEquals(java.util.Arrays.copyOf(policy.forward(input), 81), java.util.Arrays.copyOf(loaded.policyNetwork().orElseThrow().forward(input), 81), 1e-6f);
    }

    /**
     * saving and loading used to share one scratch directory, so whichever call finished first deleted the files of the
     * others. Several searches or processes loading evaluators at the same time is normal (see the engine match).
     */
    @Test
    void evaluatorsCanBeSavedAndLoadedAtTheSameTime() throws Exception {
        FastNetwork value = TestNetworks.value(1);
        FastNetwork policy = TestNetworks.policy(2);
        ExecutorService executor = Executors.newFixedThreadPool(6);
        try {
            for (int round = 0; round < 3; round++) {
                List<Future<Boolean>> results = new ArrayList<>();
                for (int i = 0; i < 6; i++) {
                    File file = new File(dir, "evaluator" + round + "_" + i + ".zip");
                    Callable<Boolean> task = () -> {
                        sample(value, policy).saveEvaluator(file.getPath());
                        return EvaluatorConfiguration.getInstance(file).policyNetwork().isPresent();
                    };
                    results.add(executor.submit(task));
                }
                for (Future<Boolean> result : results) {
                    assertTrue(result.get());
                }
            }
        } finally {
            executor.shutdownNow();
        }
    }

    @Test
    void anEvaluatorZipWrittenByThePythonTrainerLoads() throws Exception {
        //tools/train/uttt_model.py write_evaluator_zip: evaluatorConfig.json plus value.uttn and policy.uttn
        File file = new File(dir, "fromPython.zip");
        try (var zip = new java.util.zip.ZipOutputStream(new java.io.FileOutputStream(file))) {
            zip.putNextEntry(new java.util.zip.ZipEntry("evaluatorConfig.json"));
            zip.write("{\"UCB_C\": 1.4, \"ComputeTime\": 5, \"Threads\": 4, \"NeuralNets\": [\"value\", \"policy\"]}".getBytes());
            for (String name : new String[]{"value", "policy"}) {
                zip.putNextEntry(new java.util.zip.ZipEntry(name + ".uttn"));
                try (var in = getClass().getResourceAsStream("/golden/" + name + ".uttn")) {
                    zip.write(in.readAllBytes());
                }
            }
        }
        EvaluatorConfiguration loaded = EvaluatorConfiguration.getInstance(file);
        assertEquals(1, loaded.valueNetwork().orElseThrow().outputSize());
        assertEquals(81, loaded.policyNetwork().orElseThrow().outputSize());
    }
}
