package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Random;
import java.util.TreeSet;

/**
 * Positions with the two things a network learns from them, kept together with the game they came from.
 * <p>
 * On disk every game is one file, {@code game_<id>.utg}, a plain little-endian binary that Python reads with numpy:
 * magic "UTTG", int32 version (1), int32 n, then float32 {@code inputs[n][324]} (see {@link BoardEncoder}),
 * float32 {@code policy[n][81]} (how the search distributed its effort over the cells) and float32 {@code value[n]}
 * (how the game ended for the player to move: 1 win, 0 draw, -1 loss) and, from version 2 on, float32
 * {@code searchValue[n]} (what the search itself made of the position, from the same point of view: a much less noisy
 * estimate than the single game result). Version 1 files have no search values, they are read with the game result in
 * their place. One file per game means data can be added a game
 * at a time, by several processes, and a crash never corrupts what is already there.
 * <p>
 * The game of every position is remembered because positions of one game look alike: splitting into training and
 * validation data has to be done by game, or the validation score is flattered by positions the network has all but
 * seen.
 */
public final class TrainingData {

    public static final int LABEL_SIZE = 1 + BoardEncoder.CELLS;
    private static final String PREFIX = "game_";
    private static final String SUFFIX = ".utg";
    private static final int MAGIC = 0x47545455;//"UTTG" read as a little-endian int
    private static final int VERSION = 2;

    /**
     * one position of a game.
     *
     * @param input  see {@link BoardEncoder#encode}
     * @param policy a distribution over the {@link BoardEncoder#CELLS} cells
     * @param value  the final result from the point of view of the player to move
     * @param searchValue what the search thought of the position at the time, same point of view, -1 to 1
     */
    public record Example(float[] input, float[] policy, float value, float searchValue) {
    }

    private final float[][] inputs;
    private final float[][] policies;
    private final float[] values;
    private final float[] searchValues;
    private final int[] gameIds;

    public TrainingData(float[][] inputs, float[][] policies, float[] values, float[] searchValues, int[] gameIds) {
        if (inputs.length != policies.length || inputs.length != values.length || inputs.length != gameIds.length
                || inputs.length != searchValues.length) {
            throw new IllegalArgumentException("all arrays need the same length");
        }
        this.inputs = inputs;
        this.policies = policies;
        this.values = values;
        this.searchValues = searchValues;
        this.gameIds = gameIds;
    }

    public int size() {
        return inputs.length;
    }

    public float[] input(int i) {
        return inputs[i];
    }

    public float[] policy(int i) {
        return policies[i];
    }

    public float value(int i) {
        return values[i];
    }

    public float searchValue(int i) {
        return searchValues[i];
    }

    public int gameId(int i) {
        return gameIds[i];
    }

    public int gameCount() {
        TreeSet<Integer> games = new TreeSet<>();
        for (int id : gameIds) {
            games.add(id);
        }
        return games.size();
    }

    /**
     * writes one game to {@code dir/game_<id>.bin}. The file only appears once it is complete.
     */
    public static void saveGame(File dir, int gameId, List<Example> examples) throws IOException {
        if (examples.isEmpty()) {
            throw new IllegalArgumentException("a game without positions has nothing to save");
        }
        if (!dir.isDirectory() && !dir.mkdirs()) {
            throw new IOException("could not create " + dir);
        }
        File target = new File(dir, PREFIX + gameId + SUFFIX);
        File temp = new File(dir, PREFIX + gameId + ".tmp");
        int n = examples.size();
        ByteBuffer buffer = ByteBuffer.allocate(12 + 4 * n * (BoardEncoder.INPUT_SIZE + BoardEncoder.CELLS + 2)).order(ByteOrder.LITTLE_ENDIAN);
        buffer.putInt(MAGIC).putInt(VERSION).putInt(n);
        for (Example e : examples) {
            checkLength(e.input().length, BoardEncoder.INPUT_SIZE, "input");
            for (float f : e.input()) buffer.putFloat(f);
        }
        for (Example e : examples) {
            checkLength(e.policy().length, BoardEncoder.CELLS, "policy");
            for (float f : e.policy()) buffer.putFloat(f);
        }
        for (Example e : examples) buffer.putFloat(e.value());
        for (Example e : examples) buffer.putFloat(e.searchValue());
        try (OutputStream out = new BufferedOutputStream(Files.newOutputStream(temp.toPath()))) {
            out.write(buffer.array());
        }
        Files.move(temp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING);
    }

    private static void readFloats(ByteBuffer buffer, float[] into) {
        for (int i = 0; i < into.length; i++) into[i] = buffer.getFloat();
    }

    private static void checkLength(int actual, int expected, String what) {
        if (actual != expected) {
            throw new IllegalArgumentException(what + " has " + actual + " numbers, expected " + expected);
        }
    }

    /**
     * reads every game in a directory.
     *
     * @throws IOException if the directory has no games or one of them cannot be read
     */
    public static TrainingData load(File dir) throws IOException {
        File[] files = dir.listFiles((d, name) -> name.startsWith(PREFIX) && name.endsWith(SUFFIX));
        if (files == null || files.length == 0) {
            throw new IOException("no " + PREFIX + "*" + SUFFIX + " files in " + dir);
        }
        Arrays.sort(files, Comparator.comparing(File::getName));
        List<float[]> inputs = new ArrayList<>();
        List<float[]> policies = new ArrayList<>();
        List<Float> values = new ArrayList<>();
        List<Float> searchValues = new ArrayList<>();
        List<Integer> gameIds = new ArrayList<>();
        for (File file : files) {
            int gameId = Integer.parseInt(file.getName().substring(PREFIX.length(), file.getName().length() - SUFFIX.length()));
            byte[] bytes = Files.readAllBytes(file.toPath());
            ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
            if (bytes.length < 12 || buffer.getInt() != MAGIC) {
                throw new IOException(file + " is not a game file");
            }
            int version = buffer.getInt();
            if (version != 1 && version != VERSION) {
                throw new IOException(file + " has version " + version + ", expected 1 or " + VERSION);
            }
            int rows = buffer.getInt();
            int perRow = BoardEncoder.INPUT_SIZE + BoardEncoder.CELLS + (version == 1 ? 1 : 2);
            if (rows < 1 || bytes.length != 12L + 4L * rows * perRow) {
                throw new IOException(file + " has the wrong size for " + rows + " positions");
            }
            float[][] features = new float[rows][BoardEncoder.INPUT_SIZE];
            float[][] policy = new float[rows][BoardEncoder.CELLS];
            for (float[] row : features) readFloats(buffer, row);
            for (float[] row : policy) readFloats(buffer, row);
            float[] gameValues = new float[rows];
            for (int i = 0; i < rows; i++) {
                gameValues[i] = buffer.getFloat();
            }
            for (int i = 0; i < rows; i++) {
                inputs.add(features[i]);
                policies.add(policy[i]);
                values.add(gameValues[i]);
                searchValues.add(version == 1 ? gameValues[i] : buffer.getFloat());
                gameIds.add(gameId);
            }
        }
        float[] valueArray = new float[values.size()];
        float[] searchArray = new float[values.size()];
        int[] idArray = new int[values.size()];
        for (int i = 0; i < valueArray.length; i++) {
            valueArray[i] = values.get(i);
            searchArray[i] = searchValues.get(i);
            idArray[i] = gameIds.get(i);
        }
        return new TrainingData(inputs.toArray(new float[0][]), policies.toArray(new float[0][]), valueArray, searchArray, idArray);
    }

    /**
     * the positions at the given indices.
     */
    public TrainingData subset(int[] indices) {
        float[][] in = new float[indices.length][];
        float[][] pol = new float[indices.length][];
        float[] val = new float[indices.length];
        float[] search = new float[indices.length];
        int[] ids = new int[indices.length];
        for (int i = 0; i < indices.length; i++) {
            in[i] = inputs[indices[i]];
            pol[i] = policies[indices[i]];
            val[i] = values[indices[i]];
            search[i] = searchValues[indices[i]];
            ids[i] = gameIds[indices[i]];
        }
        return new TrainingData(in, pol, val, search, ids);
    }

    /**
     * splits into training and validation data so that all the positions of a game end up on the same side.
     *
     * @param validationFraction roughly how much of the games go to validation, at least one game does
     * @param seed               makes the split repeatable
     * @return {training, validation}
     */
    public TrainingData[] splitByGame(double validationFraction, long seed) {
        List<Integer> games = new ArrayList<>(new TreeSet<>(Arrays.stream(gameIds).boxed().toList()));
        if (games.size() < 2) {
            throw new IllegalArgumentException("need at least two games to split into training and validation data");
        }
        java.util.Collections.shuffle(games, new Random(seed));
        int validationGames = Math.max(1, Math.min(games.size() - 1, (int) Math.round(games.size() * validationFraction)));
        java.util.Set<Integer> validation = new java.util.HashSet<>(games.subList(0, validationGames));
        List<Integer> trainIndices = new ArrayList<>();
        List<Integer> validationIndices = new ArrayList<>();
        for (int i = 0; i < size(); i++) {
            (validation.contains(gameIds[i]) ? validationIndices : trainIndices).add(i);
        }
        return new TrainingData[]{subset(trainIndices.stream().mapToInt(Integer::intValue).toArray()),
                subset(validationIndices.stream().mapToInt(Integer::intValue).toArray())};
    }
}
