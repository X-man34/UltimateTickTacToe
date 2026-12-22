package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The Python trainer applies the board symmetries to the training data, so it needs exactly the table Java uses.
 * {@code tools/train/symmetries.json} is that table; this test fails when it drifts from {@link BoardEncoder}.
 * Regenerate it with {@code main} (prints the JSON).
 */
class SymmetryGoldenTest {

    static String json() {
        StringBuilder sb = new StringBuilder("[\n");
        for (int s = 0; s < BoardEncoder.SYMMETRIES; s++) {
            sb.append("  [");
            for (int c = 0; c < BoardEncoder.CELLS; c++) {
                sb.append(BoardEncoder.permuteCell(s, c)).append(c + 1 < BoardEncoder.CELLS ? "," : "");
            }
            sb.append(s + 1 < BoardEncoder.SYMMETRIES ? "],\n" : "]\n");
        }
        return sb.append("]\n").toString();
    }

    @Test
    void pythonSymmetryTableMatchesJava() throws IOException {
        assertEquals(json(), Files.readString(Path.of("tools/train/symmetries.json")).replace("\r\n", "\n"));
    }

    public static void main(String[] args) {
        System.out.print(json());
    }
}
