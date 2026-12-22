package com.hottes.caleb.ultimateticktacktoe.gameindependant;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.mcts.Stupidity;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.mcts.Stupidity.MoveStat;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;
import org.junit.jupiter.api.Test;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class StupidityTest {

    private static final UltimateTickTacToeGameAction BEST = new UltimateTickTacToeGameAction(0, 0, 0, 0, 1);
    private static final UltimateTickTacToeGameAction CLOSE = new UltimateTickTacToeGameAction(0, 0, 0, 1, 1);
    private static final UltimateTickTacToeGameAction BAD = new UltimateTickTacToeGameAction(0, 0, 0, 2, 1);
    private static final UltimateTickTacToeGameAction LOST = new UltimateTickTacToeGameAction(0, 0, 1, 0, 1);
    private static final UltimateTickTacToeGameAction WON = new UltimateTickTacToeGameAction(0, 0, 1, 1, 1);
    private static final UltimateTickTacToeGameAction GUESS = new UltimateTickTacToeGameAction(0, 0, 1, 2, 1);

    private static Map<GameAction, Integer> play(List<MoveStat> moves, int stupidity, int times) {
        Random random = new Random(42);
        Map<GameAction, Integer> counts = new HashMap<>();
        for (int i = 0; i < times; i++) {
            counts.merge(Stupidity.choose(moves, stupidity, random), 1, Integer::sum);
        }
        return counts;
    }

    private static List<MoveStat> ordinaryPosition() {
        return List.of(
                new MoveStat(BEST, 1000, 0.8, false, false),
                new MoveStat(CLOSE, 600, 0.7, false, false),
                new MoveStat(BAD, 200, 0.2, false, false),
                new MoveStat(LOST, 50, -1, false, true));
    }

    @Test
    void aProvenWinIsAlwaysPlayedWhileTheGuardIsOn() {
        List<MoveStat> moves = List.of(new MoveStat(BEST, 1000, 0.8, false, false), new MoveStat(WON, 3, 1, true, false));
        for (int stupidity : new int[]{1, 30, 75}) {
            assertEquals(Map.of(WON, 500), play(moves, stupidity, 500), "stupidity " + stupidity);
        }
    }

    @Test
    void aProvenLossIsNeverPlayedWhileAnotherMoveExists() {
        for (int stupidity : new int[]{1, 30, 60, 75}) {
            assertTrue(!play(ordinaryPosition(), stupidity, 3000).containsKey(LOST), "stupidity " + stupidity);
        }
    }

    @Test
    void whenEveryMoveLosesItStillPlaysSomething() {
        List<MoveStat> moves = List.of(new MoveStat(LOST, 10, -1, false, true), new MoveStat(BAD, 10, -1, false, true));
        assertNotNull(Stupidity.choose(moves, 50, new Random(1)));
    }

    @Test
    void aMoveOutsideTheMarginIsNeverChosenButOneInsideSometimesIs() {
        //at 50 the margin is 0.25: 0.7 is within it of 0.8, 0.2 is not
        Map<GameAction, Integer> counts = play(ordinaryPosition(), 50, 5000);
        assertTrue(!counts.containsKey(BAD), "a move 0.6 worse than the best must not be played, " + counts);
        assertTrue(counts.getOrDefault(CLOSE, 0) > 0, "a move within the margin should be played now and then, " + counts);
        assertTrue(counts.get(BEST) > 0);
    }

    @Test
    void theHigherTheSliderTheLessOftenTheBestMoveIsPlayed() {
        int[] best = new int[4];
        int[] levels = {5, 25, 50, 75};
        for (int i = 0; i < levels.length; i++) {
            best[i] = play(ordinaryPosition(), levels[i], 6000).getOrDefault(BEST, 0);
        }
        assertTrue(best[0] > 0.9 * 6000, "a nearly clever bot plays the best move almost always: " + best[0]);
        for (int i = 1; i < best.length; i++) {
            assertTrue(best[i] < best[i - 1], "best move share should fall with the slider: " + java.util.Arrays.toString(best));
        }
    }

    @Test
    void aMoveThatTheSearchHardlyLookedAtIsNotTrustedEvenIfItLooksGreat() {
        List<MoveStat> moves = List.of(new MoveStat(BEST, 1000, 0.5, false, false), new MoveStat(GUESS, 1, 0.99, false, false));
        //without the visit requirement a single lucky playout would make GUESS the bot's favourite
        assertTrue(!play(moves, 40, 2000).containsKey(GUESS));
    }

    @Test
    void atTheTopOfTheSliderTheGuardIsOffAndPlainRandomMovesHappen() {
        Map<GameAction, Integer> counts = play(ordinaryPosition(), 100, 4000);
        assertTrue(counts.getOrDefault(LOST, 0) > 0, "a proven loss can be played up there: " + counts);
        assertTrue(counts.getOrDefault(BAD, 0) > 0, counts.toString());
    }

    /**
     * the evaluator has to feed the policy with what the search found. In a position where one move wins on the spot a bot
     * of moderate stupidity must find it every time, with the search ending as soon as it is proven.
     */
    @Test
    void aSearchingBotWithModerateStupidityStillTakesAForcedWin() {
        for (int i = 0; i < 5; i++) {
            BoardState state = MCTSEvaluatorTestPositions.winInOne();
            MCTSEvaluator evaluator = new MCTSEvaluator(state, new EvaluatorConfiguration(1.4, 1000, 10, 2, 60, false, false, Optional.empty(), Optional.empty()));
            evaluator.log = false;
            evaluator.dispalyDialogAfterSearch = false;
            assertEquals(new UltimateTickTacToeGameAction(2, 0, 1, 0, 1), evaluator.preformSearch());
        }
    }
}
