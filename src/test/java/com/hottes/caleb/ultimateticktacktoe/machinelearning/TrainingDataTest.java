package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.machinelearning.SelfPlayGenerator.Game;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.File;
import java.io.IOException;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TrainingDataTest {

    @TempDir
    File dir;

    private Game saveGames(int count) throws IOException {
        Game last = null;
        for (int id = 1; id <= count; id++) {
            last = SelfPlayGenerator.playGame(SelfPlayGenerator.randomSearch(new Random(id)), 100, new Random(id));
            TrainingData.saveGame(dir, id, last.examples());
        }
        return last;
    }

    @Test
    void whatIsSavedIsWhatIsLoaded() throws IOException {
        Game last = saveGames(3);
        TrainingData data = TrainingData.load(dir);
        assertEquals(3, data.gameCount());
        int offset = data.size() - last.examples().size();
        for (int i = 0; i < last.examples().size(); i++) {
            assertArrayEquals(last.examples().get(i).input(), data.input(offset + i));
            assertArrayEquals(last.examples().get(i).policy(), data.policy(offset + i), 1e-6f);
            assertEquals(last.examples().get(i).value(), data.value(offset + i), 0);
            assertEquals(3, data.gameId(offset + i));
        }
    }

    @Test
    void gameFilesUseTheDocumentedLittleEndianLayout() throws IOException {
        Game game = saveGames(1);
        int n = game.examples().size();
        java.nio.ByteBuffer b = java.nio.ByteBuffer.wrap(java.nio.file.Files.readAllBytes(new File(dir, "game_1.utg").toPath()))
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        assertEquals('U' | 'T' << 8 | 'T' << 16 | 'G' << 24, b.getInt());
        assertEquals(2, b.getInt());
        assertEquals(n, b.getInt());
        assertEquals(12 + 4 * n * (BoardEncoder.INPUT_SIZE + BoardEncoder.CELLS + 2), b.capacity());
        assertEquals(game.examples().get(0).input()[0], b.getFloat(12), 0);//Python reads the same offsets
    }

    @Test
    void aTruncatedOrForeignFileIsRefused() throws IOException {
        saveGames(1);
        File file = new File(dir, "game_1.utg");
        byte[] bytes = java.nio.file.Files.readAllBytes(file.toPath());
        java.nio.file.Files.write(file.toPath(), java.util.Arrays.copyOf(bytes, bytes.length - 4));
        assertThrows(IOException.class, () -> TrainingData.load(dir));
        java.nio.file.Files.write(file.toPath(), new byte[64]);
        assertThrows(IOException.class, () -> TrainingData.load(dir));
    }

    @Test
    void anEmptyDirectoryIsAnError() {
        assertThrows(IOException.class, () -> TrainingData.load(dir));
    }

    @Test
    void validationGamesAreHeldOutWholeSoNoGameIsOnBothSides() throws IOException {
        saveGames(12);
        TrainingData data = TrainingData.load(dir);
        TrainingData[] split = data.splitByGame(0.25, 1);
        assertEquals(data.size(), split[0].size() + split[1].size());
        Set<Integer> trainGames = new HashSet<>();
        Set<Integer> validationGames = new HashSet<>();
        for (int i = 0; i < split[0].size(); i++) {
            trainGames.add(split[0].gameId(i));
        }
        for (int i = 0; i < split[1].size(); i++) {
            validationGames.add(split[1].gameId(i));
        }
        assertEquals(3, validationGames.size());
        assertTrue(trainGames.stream().noneMatch(validationGames::contains), "a game appears in both training and validation");
        assertEquals(12, trainGames.size() + validationGames.size());
    }

    @Test
    void theSplitIsRepeatableForASeed() throws IOException {
        saveGames(8);
        TrainingData data = TrainingData.load(dir);
        assertEquals(data.splitByGame(0.25, 4)[1].size(), data.splitByGame(0.25, 4)[1].size());
    }

    @Test
    void splittingNeedsAtLeastTwoGames() throws IOException {
        saveGames(1);
        TrainingData data = TrainingData.load(dir);
        assertThrows(IllegalArgumentException.class, () -> data.splitByGame(0.5, 1));
    }

    @Test
    void searchValuesAreSavedAndLoaded() throws IOException {
        Game last = saveGames(2);
        TrainingData data = TrainingData.load(dir);
        int offset = data.size() - last.examples().size();
        for (int i = 0; i < last.examples().size(); i++) {
            assertEquals(last.examples().get(i).searchValue(), data.searchValue(offset + i), 0);
        }
    }

    @Test
    void versionOneFilesStillLoadWithTheGameResultAsSearchValue() throws IOException {
        Game game = SelfPlayGenerator.playGame(SelfPlayGenerator.randomSearch(new Random(3)), 100, new Random(3));
        int n = game.examples().size();
        java.nio.ByteBuffer b = java.nio.ByteBuffer.allocate(12 + 4 * n * (BoardEncoder.INPUT_SIZE + BoardEncoder.CELLS + 1))
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        b.putInt('U' | 'T' << 8 | 'T' << 16 | 'G' << 24).putInt(1).putInt(n);
        game.examples().forEach(e -> {
            for (float f : e.input()) b.putFloat(f);
        });
        game.examples().forEach(e -> {
            for (float f : e.policy()) b.putFloat(f);
        });
        game.examples().forEach(e -> b.putFloat(e.value()));
        java.nio.file.Files.write(new File(dir, "game_1.utg").toPath(), b.array());
        TrainingData data = TrainingData.load(dir);
        assertEquals(n, data.size());
        for (int i = 0; i < n; i++) {
            assertEquals(game.examples().get(i).value(), data.searchValue(i), 0);
        }
    }
}
