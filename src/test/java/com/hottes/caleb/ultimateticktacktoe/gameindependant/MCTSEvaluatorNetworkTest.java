package com.hottes.caleb.ultimateticktacktoe.gameindependant;

import com.hottes.caleb.ultimateticktacktoe.machinelearning.FastNetwork;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.TestNetworks;
import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;
import org.junit.jupiter.api.Test;

import java.io.OutputStream;
import java.io.PrintStream;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * how the search treats neural networks: a network that does not fit has to be refused loudly, and one that does fit has to
 * work from several threads at once.
 */
class MCTSEvaluatorNetworkTest {

    private static final PrintStream QUIET = new PrintStream(OutputStream.nullOutputStream());
    private static final PrintStream CONSOLE = System.out;

    private static EvaluatorConfiguration configuration(int threads, Optional<FastNetwork> value, Optional<FastNetwork> policy) {
        return new EvaluatorConfiguration(1.4, 1000, 1, threads, 0, false, false, value, policy);
    }

    private static FastNetwork valueNet() {
        return TestNetworks.value(1);
    }

    private static FastNetwork policyNet() {
        return TestNetworks.policy(2);
    }

    @Test
    void aValueNetworkThatAnswersWithTheWrongNumberOfValuesIsRefusedAtOnce() {
        var error = assertThrows(IllegalArgumentException.class,
                () -> new MCTSEvaluator(new BoardState(3), configuration(1, Optional.of(policyNet()), Optional.empty())));//81 numbers, not 1
        assertTrue(error.getMessage().contains("value"), error.getMessage());
    }

    @Test
    void aPolicyNetworkThatDoesNotAnswerForEveryCellIsRefusedAtOnce() {
        var error = assertThrows(IllegalArgumentException.class,
                () -> new MCTSEvaluator(new BoardState(3), configuration(1, Optional.empty(),
                        Optional.of(valueNet()))));//answers with one number, not 81
        assertTrue(error.getMessage().contains("policy"), error.getMessage());
    }

    private static void searchAndCheck(int threads) {
        FastNetwork value = valueNet();
        FastNetwork policy = policyNet();
        BoardState state = new BoardState(3);
        state.preformAction(new UltimateTickTacToeGameAction(1, 1, 2, 0, 1));//so that player two is to move
        BoardState view = state.getClone();
        view.invertState();
        MCTSEvaluator evaluator = new MCTSEvaluator(view, configuration(threads, Optional.of(value), Optional.of(policy)));
        evaluator.log = false;
        evaluator.logger = QUIET;
        GameAction move;
        try {
            move = evaluator.preformSearch();
        } finally {
            System.setOut(CONSOLE);
        }
        assertNotNull(move);
        assertTrue(view.isMoveLegal(new UltimateTickTacToeGameAction(((UltimateTickTacToeGameAction) move).getMajorRow(),
                ((UltimateTickTacToeGameAction) move).getMajorCol(), move.y, move.x, 1)));
        assertEquals(java.util.List.of(), evaluator.getNetworkFailures(), "the networks must have been used without problems");
        assertTrue(evaluator.getPositionsSearched() > 0);
    }

    @Test
    void networksWorkInASingleThreadedSearch() {
        searchAndCheck(1);
    }

    @Test
    void networksWorkWhenEightThreadsSearchAtOnce() {
        searchAndCheck(8);
    }
}
