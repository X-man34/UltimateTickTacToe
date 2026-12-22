package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * checks the table behind {@link BoardEncoder#permuteCell} against the geometry it is supposed to describe, using
 * coordinates on the plain 9x9 grid of cells, which are easy to work out by hand.
 * <p>
 * Symmetry 0 is the identity, 1, 2 and 3 are clockwise quarter, half and three quarter turns, 4 is a left-right mirror,
 * and 5, 6 and 7 are that mirror followed by 1, 2 and 3 quarter turns.
 */
class SymmetryTableTest {

    private static int gridRow(int cell) {
        int major = cell / 9;
        int minor = cell % 9;
        return (major / 3) * 3 + minor / 3;
    }

    private static int gridCol(int cell) {
        int major = cell / 9;
        int minor = cell % 9;
        return (major % 3) * 3 + minor % 3;
    }

    private static int cellAt(int row, int col) {
        return Resources.getIndex(row / 3, col / 3, row % 3, col % 3, 3);
    }

    private static int[] table(int symmetry) {
        int[] table = new int[BoardEncoder.CELLS];
        for (int cell = 0; cell < table.length; cell++) {
            table[cell] = BoardEncoder.permuteCell(symmetry, cell);
        }
        return table;
    }

    private static int[] compose(int[] first, int[] second) {
        int[] out = new int[first.length];
        for (int i = 0; i < out.length; i++) {
            out[i] = second[first[i]];
        }
        return out;
    }

    @Test
    void theIndexHelpersAgreeWithTheEncodersCellNumbering() {
        for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
            assertEquals(cell, cellAt(gridRow(cell), gridCol(cell)));
        }
        //spot checks worked out by hand: sub board (0,2), inside (1,0) is the 9x9 grid cell (1, 6)
        assertEquals(1, gridRow(Resources.getIndex(0, 2, 1, 0, 3)));
        assertEquals(6, gridCol(Resources.getIndex(0, 2, 1, 0, 3)));
    }

    @Test
    void symmetryOneIsAClockwiseQuarterTurnOfTheWholeGrid() {
        for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
            int row = gridRow(cell);
            int col = gridCol(cell);
            //clockwise: what was the top row becomes the right column
            assertEquals(cellAt(col, 8 - row), BoardEncoder.permuteCell(1, cell), "cell at grid (" + row + "," + col + ")");
        }
        //the top left corner of the board ends up in the top right corner
        assertEquals(cellAt(0, 8), BoardEncoder.permuteCell(1, cellAt(0, 0)));
    }

    @Test
    void symmetryTwoIsAHalfTurnAndThreeIsThreeQuartersOfATurn() {
        for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
            int row = gridRow(cell);
            int col = gridCol(cell);
            assertEquals(cellAt(8 - row, 8 - col), BoardEncoder.permuteCell(2, cell));
            assertEquals(cellAt(8 - col, row), BoardEncoder.permuteCell(3, cell), "three quarters clockwise is one quarter anticlockwise");
        }
    }

    @Test
    void symmetryFourIsALeftRightMirror() {
        for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
            assertEquals(cellAt(gridRow(cell), 8 - gridCol(cell)), BoardEncoder.permuteCell(4, cell));
        }
    }

    @Test
    void symmetriesFiveToSevenAreTheMirrorFollowedByTurns() {
        for (int turns = 1; turns <= 3; turns++) {
            assertArrayEquals(compose(table(4), table(turns)), table(4 + turns), "symmetry " + (4 + turns) + " = mirror, then " + turns + " turn(s)");
        }
    }

    @Test
    void handWorkedExamplesFromTheDocumentation() {
        int cell = Resources.getIndex(0, 0, 0, 1, 3);//grid (0,1)
        assertEquals(Resources.getIndex(0, 2, 1, 2, 3), BoardEncoder.permuteCell(1, cell), "one turn: (0,1) -> (1,8)");
        assertEquals(Resources.getIndex(0, 2, 0, 1, 3), BoardEncoder.permuteCell(4, cell), "mirror: (0,1) -> (0,7)");
        assertEquals(Resources.getIndex(2, 2, 1, 2, 3), BoardEncoder.permuteCell(5, cell), "mirror then a turn: (0,7) -> (7,8)");
    }

    @Test
    void turningFourTimesOrMirroringTwiceChangesNothing() {
        int[] identity = table(0);
        assertArrayEquals(identity, compose(compose(table(1), table(1)), compose(table(1), table(1))));
        assertArrayEquals(identity, compose(table(4), table(4)));
        assertArrayEquals(table(2), compose(table(1), table(1)));
        assertArrayEquals(table(3), compose(compose(table(1), table(1)), table(1)));
    }

    @Test
    void anyTwoSymmetriesTogetherAreAnotherSymmetryAndEveryOneCanBeUndone() {
        Set<String> all = new HashSet<>();
        for (int s = 0; s < BoardEncoder.SYMMETRIES; s++) {
            all.add(Arrays.toString(table(s)));
        }
        assertEquals(8, all.size());
        for (int a = 0; a < BoardEncoder.SYMMETRIES; a++) {
            boolean undone = false;
            for (int b = 0; b < BoardEncoder.SYMMETRIES; b++) {
                assertTrue(all.contains(Arrays.toString(compose(table(a), table(b)))), "symmetry " + a + " then " + b + " is not one of the eight");
                undone |= Arrays.equals(compose(table(a), table(b)), table(0));
            }
            assertTrue(undone, "symmetry " + a + " has no inverse");
        }
    }

    @Test
    void theCentreIsFixedAndCornersStayCorners() {
        int centre = cellAt(4, 4);
        int[][] corners = {{0, 0}, {0, 8}, {8, 0}, {8, 8}};
        Set<Integer> cornerCells = new HashSet<>();
        for (int[] corner : corners) {
            cornerCells.add(cellAt(corner[0], corner[1]));
        }
        for (int s = 0; s < BoardEncoder.SYMMETRIES; s++) {
            assertEquals(centre, BoardEncoder.permuteCell(s, centre), "symmetry " + s + " must not move the centre");
            for (int corner : cornerCells) {
                assertTrue(cornerCells.contains(BoardEncoder.permuteCell(s, corner)), "symmetry " + s + " moved a corner off the corners");
            }
        }
    }

    @Test
    void cellsOfOneSubBoardStayTogetherInOneSubBoard() {
        for (int s = 0; s < BoardEncoder.SYMMETRIES; s++) {
            for (int subBoard = 0; subBoard < 9; subBoard++) {
                Set<Integer> destinations = new HashSet<>();
                for (int minor = 0; minor < 9; minor++) {
                    destinations.add(BoardEncoder.permuteCell(s, subBoard * 9 + minor) / 9);
                }
                assertEquals(1, destinations.size(), "symmetry " + s + " tore sub board " + subBoard + " apart");
            }
        }
    }

    /**
     * the rule of the game is that playing a cell sends the opponent to the sub board at the cell's position inside its own
     * sub board. This is the property that makes the symmetries real symmetries of the game: the destination of a turned
     * move has to be the turned destination of the original move.
     */
    @Test
    void theSendToRuleSurvivesEverySymmetry() {
        for (int s = 0; s < BoardEncoder.SYMMETRIES; s++) {
            int[] whereSubBoardsGo = new int[9];
            for (int subBoard = 0; subBoard < 9; subBoard++) {
                whereSubBoardsGo[subBoard] = BoardEncoder.permuteCell(s, subBoard * 9) / 9;
            }
            for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
                int sendsTo = cell % 9;//the sub board this move sends the opponent to
                int turnedCell = BoardEncoder.permuteCell(s, cell);
                assertEquals(whereSubBoardsGo[sendsTo], turnedCell % 9, "symmetry " + s + ", cell " + cell);
            }
        }
    }

    @Test
    void permutingAnEncodedPositionMovesAllFourChannelsOfACellTogether() {
        float[] encoded = new float[BoardEncoder.INPUT_SIZE];
        for (int i = 0; i < encoded.length; i++) {
            encoded[i] = i;//every value is different, so any mix up shows
        }
        for (int s = 0; s < BoardEncoder.SYMMETRIES; s++) {
            float[] moved = BoardEncoder.permuteInput(encoded, s);
            for (int cell = 0; cell < BoardEncoder.CELLS; cell++) {
                int target = BoardEncoder.permuteCell(s, cell);
                for (int channel = 0; channel < BoardEncoder.CHANNELS; channel++) {
                    assertEquals(encoded[cell * 4 + channel], moved[target * 4 + channel], 0);
                }
            }
        }
    }

    @Test
    void undoingASymmetryGivesBackTheOriginalPositionAndPolicy() {
        float[] encoded = new float[BoardEncoder.INPUT_SIZE];
        float[] policy = new float[BoardEncoder.CELLS];
        for (int i = 0; i < encoded.length; i++) {
            encoded[i] = i;
        }
        for (int i = 0; i < policy.length; i++) {
            policy[i] = i;
        }
        for (int s = 0; s < BoardEncoder.SYMMETRIES; s++) {
            int[] forward = table(s);
            int inverse = -1;
            for (int t = 0; t < BoardEncoder.SYMMETRIES; t++) {
                if (Arrays.equals(compose(forward, table(t)), table(0))) {
                    inverse = t;
                }
            }
            assertArrayEquals(encoded, BoardEncoder.permuteInput(BoardEncoder.permuteInput(encoded, s), inverse));
            assertArrayEquals(policy, BoardEncoder.permutePolicy(BoardEncoder.permutePolicy(policy, s), inverse));
        }
    }
}
