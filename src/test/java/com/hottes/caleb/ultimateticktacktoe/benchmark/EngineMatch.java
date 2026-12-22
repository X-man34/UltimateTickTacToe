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
 * {@code legacy} (default), {@code plain} (the current engine without networks) or {@code new} for a self play sanity
 * check. With an evaluator zip (written by tools/train/train.py) the engine under test searches with the networks in it;
 * {@code networks} picks {@code both} (default), {@code value} or {@code policy} of them.
 */
public final class EngineMatch {

    /**
     * the real console, kept because the evaluators redirect {@link System#out} to their own log stream.
     */
    private static final PrintStream CONSOLE = System.out;
    private static final PrintStream QUIET = new PrintStream(OutputStream.nullOutputStream());

    private EngineMatch() {
    }

    public static void main(String[] args) throws java.io.IOException {
        int games = (args.length > 0) ? Integer.parseInt(args[0]) : 4;
        int secondsPerMove = (args.length > 1) ? Integer.parseInt(args[1]) : 1;
        int threads = (args.length > 2) ? Integer.parseInt(args[2]) : 4;
        String opponent = (args.length > 3) ? args[3] : "legacy";

        EvaluatorConfiguration config = new EvaluatorConfiguration(Resources.DEFAULT_UCB_C, 1000, secondsPerMove,
                threads, 0, false, false, Optional.empty(), Optional.empty());
        EvaluatorConfiguration engineUnderTest = config;
        if (args.length > 4) {
            EvaluatorConfiguration saved = EvaluatorConfiguration.getInstance(new java.io.File(args[4]));
            String networks = (args.length > 5) ? args[5] : "both";
            engineUnderTest = new EvaluatorConfiguration(config.cValue(), config.maxRolloutDepth(), secondsPerMove, threads, 0,
                    false, false, networks.equals("policy") ? Optional.empty() : saved.valueNetwork(),
                    networks.equals("value") ? Optional.empty() : saved.policyNetwork());
            CONSOLE.println("engine under test searches with: value network " + engineUnderTest.valueNetwork().isPresent()
                    + ", policy network " + engineUnderTest.policyNetwork().isPresent());
        }
        EvaluatorConfiguration testConfig = engineUnderTest;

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
        MoveChooser challenger = opponent.equalsIgnoreCase("new") ? current
                : opponent.equalsIgnoreCase("plain") ? plain : state -> {
            LegacyMCTSEvaluator evaluator = new LegacyMCTSEvaluator(state, config);
            evaluator.log = false;
            evaluator.dispalyDialogAfterSearch = false;
            evaluator.logger = QUIET;
            return (UltimateTickTacToeGameAction) evaluator.preformSearch();
        };

        CONSOLE.printf("Playing %d games, %ds per move, %d threads, new engine vs %s engine%n",
                games, secondsPerMove, threads, opponent);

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
            CONSOLE.printf("Game %d (new engine plays %s): %s  [%.1fs]%n", game, newEngineIsPlayerOne ? "X" : "O",
                    outcome, (System.currentTimeMillis() - startTime) / 1000.0);
        }
        CONSOLE.printf("%nResult: new engine %d - %s engine %d  (%d draws)%n", newWins, opponent, opponentWins, draws);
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
