package com.hottes.caleb.ultimateticktacktoe.benchmark;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.Resources;
import com.hottes.caleb.ultimateticktacktoe.benchmark.legacy.LegacyMCTSEvaluator;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.EvaluatorConfiguration;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.MCTSEvaluator;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;

import java.io.OutputStream;
import java.io.PrintStream;
import java.util.Optional;

/**
 * Plays the current engine against another engine and prints the score. This is how the search is checked for actual
 * playing strength, since "the tests pass" says very little about whether a bot plays well.
 * <p>
 * By default the opponent is {@link LegacyMCTSEvaluator}, a snapshot of the engine as it was before the fixes, so the
 * two can be compared directly. Colours are swapped every game because moving first is worth something in this game.
 * <p>
 * Usage: {@code EngineMatch [games] [secondsPerMove] [threads] [opponent] [evaluatorZip] [networks]} where opponent is
 * {@code legacy} (default), {@code plain} (the current engine without networks), {@code new} for a self play sanity
 * check, a network opponent: the name of a bundled network (e.g. {@code bob}) or the path of an evaluator zip, played
 * with its networks but this match's time and threads, or the Rust engine: {@code rust} (plain) or
 * {@code rust:<policy.uttn>} (with a policy network), same time and threads (see {@link RustEngine}). With an evaluator zip (written by tools/train/train.py) the engine under test searches with the networks in it;
 * {@code networks} picks {@code both} (default), {@code value} or {@code policy} of them, or a comma separated list
 * such as {@code both,value,policy}, in which case every variant plays its own match at the same time.
 */
public final class EngineMatch {

    /**
     * the real console, kept because the evaluators redirect {@link System#out} to their own log stream.
     */
    private static final PrintStream CONSOLE = System.out;
    private static final PrintStream QUIET = new PrintStream(OutputStream.nullOutputStream());

    private EngineMatch() {
    }

    public static void main(String[] args) throws Exception {
        int games = (args.length > 0) ? Integer.parseInt(args[0]) : 4;
        int secondsPerMove = (args.length > 1) ? Integer.parseInt(args[1]) : 1;
        int threads = (args.length > 2) ? Integer.parseInt(args[2]) : 4;
        String opponent = (args.length > 3) ? args[3] : "legacy";

        EvaluatorConfiguration config = new EvaluatorConfiguration(Resources.DEFAULT_UCB_C, 1000, secondsPerMove,
                threads, 0, false, false, Optional.empty(), Optional.empty());
        //one match per variant of the networks, all played at the same time
        java.util.List<String> variants = new java.util.ArrayList<>();
        java.util.Map<String, EvaluatorConfiguration> engines = new java.util.LinkedHashMap<>();
        if (args.length > 4) {
            EvaluatorConfiguration saved = EvaluatorConfiguration.getInstance(new java.io.File(args[4]));
            for (String networks : ((args.length > 5) ? args[5] : "both").split(",")) {
                variants.add(networks);
                engines.put(networks, new EvaluatorConfiguration(config.cValue(), config.maxRolloutDepth(), secondsPerMove, threads, 0,
                        false, false, networks.equals("policy") ? Optional.empty() : saved.valueNetwork(),
                        networks.equals("value") ? Optional.empty() : saved.policyNetwork()));
            }
        } else {
            variants.add("plain");
            engines.put("plain", config);
        }
        EvaluatorConfiguration opponentConfig = opponentConfiguration(opponent, config);
        CONSOLE.printf("Playing %d games, %ds per move, %d threads, new engine vs %s engine, variants %s%n",
                games, secondsPerMove, threads, opponent, variants);
        java.util.List<Thread> matches = new java.util.ArrayList<>();
        for (String variant : variants) {
            Thread thread = new Thread(() -> runMatch(variant, variants.size() > 1, engines.get(variant), opponentConfig, opponent, games), "match-" + variant);
            thread.start();
            matches.add(thread);
        }
        for (Thread thread : matches) {
            thread.join();
        }
    }

    /**
     * the settings the opponent searches with. {@code legacy}, {@code plain} and {@code new} use the plain settings of
     * the match. Anything else names a network opponent, either a bundled one (e.g. {@code bob}) or an evaluator zip file:
     * it gets that opponent's networks but the match's time and threads, so that only the networks differ.
     */
    static EvaluatorConfiguration opponentConfiguration(String opponent, EvaluatorConfiguration plain) throws java.io.IOException {
        if (opponent.equalsIgnoreCase("legacy") || opponent.equalsIgnoreCase("plain") || opponent.equalsIgnoreCase("new")
                || isRust(opponent)) {
            return plain;
        }
        EvaluatorConfiguration saved = null;
        for (com.hottes.caleb.ultimateticktacktoe.machinelearning.BundledNetworks.Entry entry
                : com.hottes.caleb.ultimateticktacktoe.machinelearning.BundledNetworks.list()) {
            if (entry.name().equalsIgnoreCase(opponent)) {
                saved = entry.configuration();
            }
        }
        if (saved == null) {
            java.io.File file = new java.io.File(opponent);
            if (!file.isFile()) {
                throw new IllegalArgumentException("Unknown opponent '" + opponent
                        + "': use legacy, plain, new, a bundled network name or an evaluator zip");
            }
            saved = EvaluatorConfiguration.getInstance(file);
        }
        return new EvaluatorConfiguration(plain.cValue(), plain.maxRolloutDepth(), plain.computeTime(), plain.threads(), 0,
                false, false, saved.valueNetwork(), saved.policyNetwork());
    }

    private static void runMatch(String label, boolean prefix, EvaluatorConfiguration testConfig, EvaluatorConfiguration config,
                                 String opponent, int games) {
        String tag = prefix ? "[" + label + "] " : "";
        CONSOLE.println(tag + "engine under test searches with: value network " + testConfig.valueNetwork().isPresent()
                + ", policy network " + testConfig.policyNetwork().isPresent());
        MoveChooser current = state -> {
            MCTSEvaluator evaluator = new MCTSEvaluator(state, testConfig);
            evaluator.log = false;
            evaluator.dispalyDialogAfterSearch = false;
            evaluator.logger = QUIET;
            try {
                return (UltimateTickTacToeGameAction) evaluator.preformSearch();
            } finally {
                System.setOut(CONSOLE);
            }
        };
        MoveChooser plain = state -> {
            MCTSEvaluator evaluator = new MCTSEvaluator(state, config);
            evaluator.log = false;
            evaluator.dispalyDialogAfterSearch = false;
            evaluator.logger = QUIET;
            try {
                return (UltimateTickTacToeGameAction) evaluator.preformSearch();
            } finally {
                System.setOut(CONSOLE);
            }
        };
        RustEngine rust = null;
        if (isRust(opponent)) {
            try {
                rust = new RustEngine(opponent.contains(":") ? opponent.substring(opponent.indexOf(':') + 1) : null,
                        config.computeTime() * 1000L, config.threads());
            } catch (java.io.IOException e) {
                throw new java.io.UncheckedIOException("Could not start the Rust engine (build it with cargo build --release in engine/)", e);
            }
        }
        MoveChooser challenger = (rust != null) ? rust : opponent.equalsIgnoreCase("new") ? current
                : !opponent.equalsIgnoreCase("legacy") ? plain : state -> {
            LegacyMCTSEvaluator evaluator = new LegacyMCTSEvaluator(state, config);
            evaluator.log = false;
            evaluator.dispalyDialogAfterSearch = false;
            evaluator.logger = QUIET;
            return (UltimateTickTacToeGameAction) evaluator.preformSearch();
        };

        int newWins = 0;
        int opponentWins = 0;
        int draws = 0;
        for (int game = 1; game <= games; game++) {
            boolean newEngineIsPlayerOne = (game % 2) == 1;
            MoveChooser playerOne = newEngineIsPlayerOne ? current : challenger;
            MoveChooser playerTwo = newEngineIsPlayerOne ? challenger : current;
            long startTime = System.currentTimeMillis();
            double result = playGame(playerOne, playerTwo);
            double resultForNewEngine = newEngineIsPlayerOne ? result : -result;
            String outcome;
            if (resultForNewEngine > 0) {
                newWins++;
                outcome = "new engine won";
            } else if (resultForNewEngine < 0) {
                opponentWins++;
                outcome = opponent + " engine won";
            } else {
                draws++;
                outcome = "draw";
            }
            CONSOLE.printf("%sGame %d (new engine plays %s): %s  [%.1fs]%n", tag, game, newEngineIsPlayerOne ? "X" : "O",
                    outcome, (System.currentTimeMillis() - startTime) / 1000.0);
        }
        CONSOLE.printf("%n%sResult: new engine %d - %s engine %d  (%d draws)%n", tag, newWins, opponent, opponentWins, draws);
        if (rust != null) {
            rust.close();
        }
    }

    private static boolean isRust(String opponent) {
        return opponent.equalsIgnoreCase("rust") || opponent.toLowerCase(java.util.Locale.ROOT).startsWith("rust:");
    }

    /**
     * The Rust engine ({@code engine/uttt-cli}) as an opponent, driven over its JSON-lines protocol: one process per match,
     * one request per move with the position as a snapshot. The binary is {@code engine/target/release/uttt-cli} unless the
     * system property {@code uttt.cli} names another.
     */
    static final class RustEngine implements MoveChooser, AutoCloseable {
        private final Process process;
        private final java.io.BufferedWriter toEngine;
        private final java.io.BufferedReader fromEngine;
        private final String policy;
        private final long timeMs;
        private final int threads;
        private long seed = 1;

        RustEngine(String policy, long timeMs, int threads) throws java.io.IOException {
            String cli = System.getProperty("uttt.cli", "engine/target/release/uttt-cli");
            process = new ProcessBuilder(cli, "engine").redirectError(ProcessBuilder.Redirect.INHERIT).start();
            toEngine = new java.io.BufferedWriter(new java.io.OutputStreamWriter(process.getOutputStream(), java.nio.charset.StandardCharsets.UTF_8));
            fromEngine = new java.io.BufferedReader(new java.io.InputStreamReader(process.getInputStream(), java.nio.charset.StandardCharsets.UTF_8));
            this.policy = policy;
            this.timeMs = timeMs;
            this.threads = threads;
        }

        /**
         * the position as the protocol's snapshot: per sub board the cells of X (marker 1) and O (-1) as bit masks over
         * row * 3 + col, the sub boards open to play, and who is to move
         */
        static org.json.JSONObject snapshot(BoardState state) {
            int[] x = new int[9];
            int[] o = new int[9];
            int active = 0;
            for (int major = 0; major < 9; major++) {
                var sub = state.getMinorBoardAt(major / 3, major % 3);
                for (int minor = 0; minor < 9; minor++) {
                    double marker = sub.itemAt(minor / 3, minor % 3);
                    if (marker == 1) {
                        x[major] |= 1 << minor;
                    } else if (marker == -1) {
                        o[major] |= 1 << minor;
                    }
                }
                active |= sub.isActive() ? 1 << major : 0;
            }
            return new org.json.JSONObject().put("x", x).put("o", o).put("active", active)
                    .put("toMove", state.isPlayerOneTurn() ? "x" : "o");
        }

        @Override
        public UltimateTickTacToeGameAction chooseMove(BoardState state) {
            org.json.JSONObject request = new org.json.JSONObject().put("position", snapshot(state))
                    .put("timeMs", timeMs).put("threads", threads).put("seed", seed++);
            if (policy != null) {
                request.put("policy", policy);
            }
            try {
                toEngine.write(request.toString());
                toEngine.newLine();
                toEngine.flush();
                String line = fromEngine.readLine();
                if (line == null) {
                    throw new IllegalStateException("the Rust engine stopped answering");
                }
                org.json.JSONObject answer = new org.json.JSONObject(line);
                if (answer.has("error")) {
                    throw new IllegalStateException("the Rust engine refused the position: " + answer.getString("error"));
                }
                return com.hottes.caleb.ultimateticktacktoe.machinelearning.Resources.getActionFromFlatIndex(answer.getInt("move"), 1, 3);
            } catch (java.io.IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
        }

        @Override
        public void close() {
            process.destroy();
        }
    }

    /**
     * plays a single game to the end.
     *
     * @param playerOne the engine playing X
     * @param playerTwo the engine playing O
     * @return 1 if X won, -1 if O won and 0 for a draw. A player that proposes an illegal move loses.
     */
    private static double playGame(MoveChooser playerOne, MoveChooser playerTwo) {
        BoardState state = new BoardState(Resources.BOARD_SIZE);
        while (true) {
            //the engines always look at the board as if they were player one, so hand them an inverted copy when it
            //is player two's turn.
            BoardState stateToEvaluate = state.getClone();
            if (!state.isPlayerOneTurn()) {
                stateToEvaluate.invertState();
            }
            boolean playerOneToMove = state.isPlayerOneTurn();
            UltimateTickTacToeGameAction action = (playerOneToMove ? playerOne : playerTwo).chooseMove(stateToEvaluate);
            if (action == null) {
                CONSOLE.println("A player returned no move, counting it as a loss for them");
                return playerOneToMove ? -1 : 1;
            }
            action.setMarker(playerOneToMove ? 1 : -1);
            if (!state.isMoveLegal(action)) {
                CONSOLE.println("A player proposed the illegal move " + action + ", counting it as a loss for them");
                return playerOneToMove ? -1 : 1;
            }
            state.preformAction(action);
            double evaluation = state.getEvaluation();
            if (evaluation != BoardState.Evaluation.IN_PROGRESS.label) {
                if (evaluation == BoardState.Evaluation.PLAYER_ONE_WIN.label) {
                    return 1;
                }
                return (evaluation == BoardState.Evaluation.PLAYER_TWO_WIN.label) ? -1 : 0;
            }
        }
    }

    /**
     * anything that can pick a move for the player to move, so different engines can be pitted against each other.
     */
    @FunctionalInterface
    interface MoveChooser {
        /**
         * @param state the position to move in, always arranged so that the player to move is player one
         * @return the move to play
         */
        UltimateTickTacToeGameAction chooseMove(BoardState state);
    }
}
