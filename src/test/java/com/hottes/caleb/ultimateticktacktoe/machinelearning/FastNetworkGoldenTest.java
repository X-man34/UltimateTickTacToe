package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Networks trained and exported by PyTorch must give the same numbers in Java. The fixtures in
 * {@code src/test/resources/golden} come from {@code tools/train/make_golden.py}: seeded small networks and what PyTorch
 * outputs for real positions. A mismatch means the weight layout or flatten order of the two sides disagree.
 */
class FastNetworkGoldenTest {

    private static byte[] resource(String name) throws IOException {
        try (InputStream in = FastNetworkGoldenTest.class.getResourceAsStream("/golden/" + name)) {
            return in.readAllBytes();
        }
    }

    private static void check(String name) throws IOException {
        JSONObject golden = new JSONObject(new String(resource("golden.json"), StandardCharsets.UTF_8));
        FastNetwork net = FastNetwork.read(new java.io.ByteArrayInputStream(resource(name + ".uttn")));
        JSONArray inputs = golden.getJSONArray("inputs");
        JSONArray expected = golden.getJSONArray(name);
        assertTrue(inputs.length() >= 20);
        double min = Double.MAX_VALUE, max = -Double.MAX_VALUE;
        for (int i = 0; i < inputs.length(); i++) {
            JSONArray row = inputs.getJSONArray(i);
            float[] x = new float[row.length()];
            for (int j = 0; j < x.length; j++) x[j] = (float) row.getDouble(j);
            float[] actual = net.forward(x);
            JSONArray want = expected.getJSONArray(i);
            assertEquals(want.length(), net.outputSize());
            for (int j = 0; j < net.outputSize(); j++) {
                assertEquals(want.getDouble(j), actual[j], 1e-5, name + " position " + i + " output " + j);
                min = Math.min(min, want.getDouble(j));
                max = Math.max(max, want.getDouble(j));
            }
        }
        assertTrue(max - min > 1e-2, "the fixture outputs are all alike, so the check proves nothing");
    }

    @Test
    void valueNetworkFromPyTorchGivesTheSameNumbers() throws IOException {
        check("value");
    }

    @Test
    void policyNetworkFromPyTorchGivesTheSameNumbers() throws IOException {
        check("policy");
    }
}
