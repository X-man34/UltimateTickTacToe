package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.SubBoardState;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.GameAction;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BoardEncoderTest {

    private static int channelOf(float[] encoded, int cell) {
        for (int channel = 0; channel < 3; channel++) {
            if (encoded[cell * 4 + channel] == 1) {
                return channel;
            }
        }
        return -1;
    }

    @Test
    void emptyBoardHasEverythingEmptyAndEverySubBoardActive() {
        float[] encoded = BoardEncoder.encode(new BoardState(3));
        assertEquals(BoardEncoder.INPUT_SIZE, encoded.length);
        for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
            assertEquals(2, channelOf(encoded, cell), "cell " + cell + " should be empty");
            assertEquals(1, encoded[cell * 4 + 3], "cell " + cell + " should be in an active sub board");
        }
    }

    @Test
    void everyCellIsExactlyOneOfMineTheirsOrEmpty() {
        Random random = new Random(1);
        for (int game = 0; game < 5; game++) {
            BoardState state = new BoardState(3);
            for (UltimateTickTacToeGameAction move : RandomGames.randomGame(random)) {
                state.preformAction(move);
                float[] encoded = BoardEncoder.encode(state);
                for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
                    assertEquals(1, encoded[cell * 4] + encoded[cell * 4 + 1] + encoded[cell * 4 + 2], 0);
                }
            }
        }
    }

    @Test
    void piecesAreDescribedFromThePointOfViewOfThePlayerToMove() {
        BoardState state = new BoardState(3);
        UltimateTickTacToeGameAction move = new UltimateTickTacToeGameAction(1, 1, 1, 1, 1);
        state.preformAction(move);//player one played, so player two is to move
        int cell = Resources.getIndex(1, 1, 1, 1, 3);
        float[] encoded = BoardEncoder.encode(state);
        assertEquals(1, channelOf(encoded, cell), "the piece belongs to the opponent of the player to move");
        //only the sub board the move sent the opponent to is playable
        for (int c = 0; c < BoardEncoder.CELLS; c++) {
            assertEquals((c / 9 == 4) ? 1 : 0, encoded[c * 4 + 3], "activity of cell " + c);
        }
    }

    @Test
    void aPositionAndItsColourSwappedTwinEncodeTheSame() {
        Random random = new Random(2);
        for (int game = 0; game < 10; game++) {
            BoardState state = new BoardState(3);
            for (UltimateTickTacToeGameAction move : RandomGames.randomGame(random)) {
                state.preformAction(move);
                BoardState twin = state.getClone();
                twin.invertState();//swaps the colours and whose turn it is
                assertArrayEquals(BoardEncoder.encode(state), BoardEncoder.encode(twin));
            }
        }
    }

    @Test
    void symmetriesArePermutationsAndTheFirstIsTheIdentity() {
        Set<List<Integer>> seen = new HashSet<>();
        for (int symmetry = 0; symmetry < BoardEncoder.SYMMETRIES; symmetry++) {
            Integer[] targets = new Integer[BoardEncoder.CELLS];
            for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
                targets[cell] = BoardEncoder.permuteCell(symmetry, cell);
                if (symmetry == 0) {
                    assertEquals(cell, targets[cell]);
                }
            }
            assertEquals(BoardEncoder.CELLS, new HashSet<>(Arrays.asList(targets)).size(), "symmetry " + symmetry + " is not a bijection");
            assertTrue(seen.add(Arrays.asList(targets)), "symmetry " + symmetry + " repeats an earlier one");
        }
    }

    @Test
    void permutingAPolicyKeepsItsTotalAndMovesEachWeightWithItsCell() {
        float[] policy = new float[BoardEncoder.CELLS];
        policy[Resources.getIndex(0, 0, 0, 1, 3)] = 0.75f;
        policy[Resources.getIndex(2, 1, 1, 1, 3)] = 0.25f;
        for (int symmetry = 0; symmetry < BoardEncoder.SYMMETRIES; symmetry++) {
            float[] moved = BoardEncoder.permutePolicy(policy, symmetry);
            float total = 0;
            for (float p : moved) {
                total += p;
            }
            assertEquals(1f, total, 1e-6);
            assertEquals(0.75f, moved[BoardEncoder.permuteCell(symmetry, Resources.getIndex(0, 0, 0, 1, 3))], 0);
        }
    }

    /**
     * the symmetries are only worth using if they are real symmetries of the game: playing the turned moves on a fresh
     * board has to give the turned position, with the turned set of legal moves.
     */
    @Test
    void symmetriesAreSymmetriesOfTheRulesNotJustOfTheEncoding() {
        Random random = new Random(3);
        for (int game = 0; game < 6; game++) {
            List<UltimateTickTacToeGameAction> moves = RandomGames.randomGame(random);
            for (int symmetry = 0; symmetry < BoardEncoder.SYMMETRIES; symmetry++) {
                BoardState original = new BoardState(3);
                BoardState turned = new BoardState(3);
                for (UltimateTickTacToeGameAction move : moves) {
                    original.preformAction(move);
                    UltimateTickTacToeGameAction turnedMove = RandomGames.transform(move, symmetry);
                    assertTrue(turned.isMoveLegal(turnedMove), "turned move " + turnedMove + " should be legal (symmetry " + symmetry + ")");
                    turned.preformAction(turnedMove);

                    assertArrayEquals(BoardEncoder.permuteInput(BoardEncoder.encode(original), symmetry), BoardEncoder.encode(turned),
                            "position differs after the symmetry " + symmetry);
                    assertEquals(original.getEvaluation(), turned.getEvaluation(), "the result must not depend on the symmetry");
                    if (original.getEvaluation() == BoardState.Evaluation.IN_PROGRESS.label) {
                        Set<Integer> expected = new HashSet<>();
                        for (GameAction action : original.getActions()) {
                            UltimateTickTacToeGameAction a = (UltimateTickTacToeGameAction) action;
                            expected.add(BoardEncoder.permuteCell(symmetry, Resources.getIndex(a.getMajorRow(), a.getMajorCol(), a.y, a.x, 3)));
                        }
                        Set<Integer> actual = new HashSet<>();
                        for (GameAction action : turned.getActions()) {
                            UltimateTickTacToeGameAction a = (UltimateTickTacToeGameAction) action;
                            actual.add(Resources.getIndex(a.getMajorRow(), a.getMajorCol(), a.y, a.x, 3));
                        }
                        assertEquals(expected, actual, "legal moves differ after the symmetry " + symmetry);
                    }
                }
            }
        }
    }

    /**
     * the encoding says where the player to move may play with its "playable sub board" channel. That has to be exactly
     * what the rules allow, including when the player may play anywhere because the sub board they were sent to is decided.
     */
    @Test
    void emptyCellsInPlayableSubBoardsAreExactlyTheLegalMoves() {
        Random random = new Random(11);
        int positionsWithSeveralButNotAllSubBoardsPlayable = 0;
        for (int game = 0; game < 25; game++) {
            BoardState state = new BoardState(3);
            for (UltimateTickTacToeGameAction move : RandomGames.randomGame(random)) {
                state.preformAction(move);
                if (state.getEvaluation() != BoardState.Evaluation.IN_PROGRESS.label) {
                    break;
                }
                float[] encoded = BoardEncoder.encode(state);
                Set<Integer> playable = new HashSet<>();
                Set<Integer> activeSubBoards = new HashSet<>();
                for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
                    if (encoded[cell * 4 + 2] == 1 && encoded[cell * 4 + 3] == 1) {
                        playable.add(cell);
                    }
                    if (encoded[cell * 4 + 3] == 1) {
                        activeSubBoards.add(cell / 9);
                    }
                }
                Set<Integer> legal = new HashSet<>();
                for (GameAction action : state.getActions()) {
                    UltimateTickTacToeGameAction a = (UltimateTickTacToeGameAction) action;
                    legal.add(Resources.getIndex(a.getMajorRow(), a.getMajorCol(), a.y, a.x, 3));
                }
                assertEquals(legal, playable, "playable cells differ from the legal moves in\n" + state);
                if (activeSubBoards.size() > 1 && activeSubBoards.size() < 9) {
                    positionsWithSeveralButNotAllSubBoardsPlayable++;
                }
            }
        }
        assertTrue(positionsWithSeveralButNotAllSubBoardsPlayable > 0, "the games never reached a 'play anywhere' position, so this test proved little");
    }

    @Test
    void theActivityChannelIsTheSameForAllNineCellsOfASubBoard() {
        Random random = new Random(12);
        BoardState state = new BoardState(3);
        for (UltimateTickTacToeGameAction move : RandomGames.randomGame(random)) {
            state.preformAction(move);
            float[] encoded = BoardEncoder.encode(state);
            for (int subBoard = 0; subBoard < 9; subBoard++) {
                for (int minor = 1; minor < 9; minor++) {
                    assertEquals(encoded[subBoard * 9 * 4 + 3], encoded[(subBoard * 9 + minor) * 4 + 3], 0);
                }
            }
        }
    }

    @Test
    void permutingTwiceWithInverseSymmetriesGivesBackARealPosition() {
        Random random = new Random(13);
        BoardState state = new BoardState(3);
        for (UltimateTickTacToeGameAction move : RandomGames.randomGame(random)) {
            state.preformAction(move);
            float[] encoded = BoardEncoder.encode(state);
            //a half turn and a mirror are their own inverses
            assertArrayEquals(encoded, BoardEncoder.permuteInput(BoardEncoder.permuteInput(encoded, 2), 2));
            assertArrayEquals(encoded, BoardEncoder.permuteInput(BoardEncoder.permuteInput(encoded, 4), 4));
            assertArrayEquals(encoded, BoardEncoder.permuteInput(BoardEncoder.permuteInput(encoded, 1), 3));
        }
    }

    @Test
    void aWonSubBoardIsVisibleAsItsWinningLineAndTheRestOfItsCellsAreEmpty() {
        SubBoardState[][] boards = new SubBoardState[3][3];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                boards[r][c] = new SubBoardState(3, true);
            }
        }
        boards[0][0] = new SubBoardState(new double[][]{{1, 1, 1}, {0, -1, 0}, {0, 0, -1}}, false, 3);
        BoardState state = new BoardState(boards, 3);
        state.setPlayerOneTurn(true);
        float[] encoded = BoardEncoder.encode(state);
        for (int minCol = 0; minCol < 3; minCol++) {
            assertEquals(0, channelOf(encoded, Resources.getIndex(0, 0, 0, minCol, 3)), "the winning line belongs to the player to move");
        }
        assertEquals(1, channelOf(encoded, Resources.getIndex(0, 0, 1, 1, 3)), "the opponent's pieces");
        assertEquals(2, channelOf(encoded, Resources.getIndex(0, 0, 2, 0, 3)));
        assertEquals(0, encoded[Resources.getIndex(0, 0, 2, 0, 3) * 4 + 3], "a decided sub board is not playable");
        assertEquals(1, encoded[Resources.getIndex(1, 1, 0, 0, 3) * 4 + 3]);

        state.setPlayerOneTurn(false);//the same pieces seen by the other player
        float[] other = BoardEncoder.encode(state);
        for (int minCol = 0; minCol < 3; minCol++) {
            assertEquals(1, channelOf(other, Resources.getIndex(0, 0, 0, minCol, 3)), "now the line belongs to the opponent");
        }
    }
}
