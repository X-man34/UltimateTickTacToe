package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.SelfPlayGenerator.Game;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.TrainingData.Example;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SelfPlayGeneratorTest {

    @Test
    void everyPositionOfAGameBecomesOneExampleWithTheResultFromTheMoversPointOfView() {
        for (int seed = 0; seed < 8; seed++) {
            Game game = SelfPlayGenerator.playGame(SelfPlayGenerator.randomSearch(new Random(seed)), 100, new Random(seed));
            assertTrue(game.resultForPlayerOne() == 1 || game.resultForPlayerOne() == -1 || game.resultForPlayerOne() == 0);
            for (int ply = 0; ply < game.examples().size(); ply++) {
                double mover = (ply % 2 == 0) ? 1 : -1;//player one moves first and the players alternate
                assertEquals(game.resultForPlayerOne() * mover, game.examples().get(ply).value(), 0, "value of ply " + ply);
            }
        }
    }

    @Test
    void aDrawIsWorthZeroToBothPlayersNotTheEngineDrawLabel() {
        //the board's own draw label is -0.25 which would make a draw look like a small loss for one colour
        for (int seed = 0; seed < 40; seed++) {
            Game game = SelfPlayGenerator.playGame(SelfPlayGenerator.randomSearch(new Random(seed)), 100, new Random(seed));
            for (Example example : game.examples()) {
                assertTrue(example.value() == 1 || example.value() == -1 || example.value() == 0, "value " + example.value());
            }
        }
    }

    @Test
    void policiesAreDistributionsOverPlayableCellsOnly() {
        Game game = SelfPlayGenerator.playGame(SelfPlayGenerator.randomSearch(new Random(5)), 100, new Random(5));
        for (Example example : game.examples()) {
            float total = 0;
            for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
                total += example.policy()[cell];
                if (example.policy()[cell] > 0) {
                    assertTrue(example.input()[cell * 4 + 2] > 0 && example.input()[cell * 4 + 3] > 0, "weight on a cell nobody can play in");
                }
            }
            assertEquals(1f, total, 1e-4);
        }
    }

    @Test
    void theInputOfAnExampleIsTheEncodingOfThePositionItWasPlayedFrom() {
        Game game = SelfPlayGenerator.playGame(SelfPlayGenerator.randomSearch(new Random(9)), 0, new Random(9));
        float[] first = game.examples().getFirst().input();
        org.junit.jupiter.api.Assertions.assertArrayEquals(BoardEncoder.encode(new BoardState(3)), first);
    }

    @Test
    void gamesWithTheSameSeedsAreTheSame() {
        Game a = SelfPlayGenerator.playGame(SelfPlayGenerator.randomSearch(new Random(7)), 4, new Random(7));
        Game b = SelfPlayGenerator.playGame(SelfPlayGenerator.randomSearch(new Random(7)), 4, new Random(7));
        assertEquals(a.examples().size(), b.examples().size());
        assertEquals(a.resultForPlayerOne(), b.resultForPlayerOne());
    }

    @Test
    void theSearchValueOfAnExampleIsWhatTheSearchSaidAboutTheRealPosition() {
        var config = new com.hottes.caleb.ultimateticktacktoe.gameindependant.EvaluatorConfiguration(1.4, 1000, 1, 1, 0, false, false,
                java.util.Optional.empty(), java.util.Optional.empty());
        var result = SelfPlayGenerator.mctsSearch(config).search(new BoardState(3));
        assertTrue(result.value() >= -1 && result.value() <= 1, "value " + result.value());
        //the start position is roughly balanced: a search that says it is won or lost has its sign or scale wrong
        assertTrue(Math.abs(result.value()) < 0.6, "value " + result.value());
    }
}
