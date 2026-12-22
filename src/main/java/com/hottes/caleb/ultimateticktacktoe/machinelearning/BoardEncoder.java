package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.BoardState;

/**
 * The one and only place that turns a {@link BoardState} into network input. Training data generation, training and
 * the search all go through here, so what a network was trained on is by construction what it is shown in a game.
 * <p>
 * <b>Layout.</b> A position becomes a tensor of shape {@code [major board (9), minor row (3), minor col (3), channel (4)]}
 * (a batch of them is {@code [n, 9, 3, 3, 4]}, channels last). Flattened, the cell {@code c} (the same index
 * {@link Resources#getIndex} gives, and the index a policy output uses for that move) owns the four numbers
 * {@code [4c, 4c + 4)}.
 * <ul>
 *   <li>channel 0: the player to move has a piece here</li>
 *   <li>channel 1: the opponent has a piece here</li>
 *   <li>channel 2: the cell is empty</li>
 *   <li>channel 3: the sub board this cell belongs to is one the player to move may play in</li>
 * </ul>
 * <b>Perspective.</b> The pieces are always described from the point of view of the player to move, whichever colour
 * that is, so a position and its colour swapped twin encode identically. The matching value target is "how good is
 * this for the player to move" and a policy target is a distribution over the moves the player to move has.
 * <p>
 * <b>Symmetry.</b> Turning or mirroring the whole 9x9 board gives an equivalent game (the rule that a move sends the
 * opponent to the sub board matching the cell it was played in is preserved), so the eight symmetries can be used to
 * multiply the training data. {@link #permuteInput} and {@link #permutePolicy} apply them.
 */
public final class BoardEncoder {

    public static final int BOARD_SIZE = 3;
    public static final int MAJOR_BOARDS = BOARD_SIZE * BOARD_SIZE;
    public static final int CELLS = MAJOR_BOARDS * BOARD_SIZE * BOARD_SIZE;
    public static final int CHANNELS = 4;
    public static final int INPUT_SIZE = CELLS * CHANNELS;
    public static final int SYMMETRIES = 8;
    /**
     * for symmetry s, cell c moves to cell {@code CELL_PERMUTATIONS[s][c]}. Symmetry 0 is the identity.
     */
    private static final int[][] CELL_PERMUTATIONS = new int[SYMMETRIES][CELLS];

    static {
        int side = BOARD_SIZE * BOARD_SIZE;
        for (int majRow = 0; majRow < BOARD_SIZE; majRow++) {
            for (int majCol = 0; majCol < BOARD_SIZE; majCol++) {
                for (int minRow = 0; minRow < BOARD_SIZE; minRow++) {
                    for (int minCol = 0; minCol < BOARD_SIZE; minCol++) {
                        int cell = Resources.getIndex(majRow, majCol, minRow, minCol, BOARD_SIZE);
                        //position on the 9x9 grid of cells
                        int row = majRow * BOARD_SIZE + minRow;
                        int col = majCol * BOARD_SIZE + minCol;
                        for (int symmetry = 0; symmetry < SYMMETRIES; symmetry++) {
                            int r = row;
                            int c = col;
                            if (symmetry >= 4) {//mirror first, then turn
                                c = side - 1 - c;
                            }
                            for (int turns = symmetry % 4; turns > 0; turns--) {//quarter turns
                                int newRow = c;
                                int newCol = side - 1 - r;
                                r = newRow;
                                c = newCol;
                            }
                            int target = Resources.getIndex(r / BOARD_SIZE, c / BOARD_SIZE, r % BOARD_SIZE, c % BOARD_SIZE, BOARD_SIZE);
                            CELL_PERMUTATIONS[symmetry][cell] = target;
                        }
                    }
                }
            }
        }
    }

    private BoardEncoder() {
    }

    /**
     * encodes a position from the point of view of the player to move.
     *
     * @param state the position, either colour may be to move
     * @return {@link #INPUT_SIZE} numbers, see the class comment for the layout
     */
    public static float[] encode(BoardState state) {
        float[] out = new float[INPUT_SIZE];
        encodeInto(state, out);
        return out;
    }

    /**
     * the same as {@link #encode} but into an array the caller owns, so a search can encode millions of positions without
     * allocating. The array is cleared first.
     *
     * @param out at least {@link #INPUT_SIZE} long
     */
    public static void encodeInto(BoardState state, float[] out) {
        if (state.getBoardSize() != BOARD_SIZE) {
            throw new IllegalArgumentException("only boards of size " + BOARD_SIZE + " can be encoded");
        }
        if (out.length < INPUT_SIZE) {
            throw new IllegalArgumentException("the output array needs room for " + INPUT_SIZE + " numbers");
        }
        java.util.Arrays.fill(out, 0, INPUT_SIZE, 0f);
        double mover = state.isPlayerOneTurn() ? 1 : -1;
        for (int majRow = 0; majRow < BOARD_SIZE; majRow++) {
            for (int majCol = 0; majCol < BOARD_SIZE; majCol++) {
                var subBoard = state.getMinorBoardAt(majRow, majCol);
                float active = subBoard.isActive() ? 1 : 0;
                for (int minRow = 0; minRow < BOARD_SIZE; minRow++) {
                    for (int minCol = 0; minCol < BOARD_SIZE; minCol++) {
                        int base = Resources.getIndex(majRow, majCol, minRow, minCol, BOARD_SIZE) * CHANNELS;
                        double piece = subBoard.itemAt(minRow, minCol) * mover;
                        if (piece > 0) {
                            out[base] = 1;
                        } else if (piece < 0) {
                            out[base + 1] = 1;
                        } else {
                            out[base + 2] = 1;
                        }
                        out[base + 3] = active;
                    }
                }
            }
        }
    }

    /**
     * the cell a cell is moved to by a symmetry of the board.
     *
     * @param symmetry 0 (identity) to 7
     * @param cell     a cell index as given by {@link Resources#getIndex}
     */
    public static int permuteCell(int symmetry, int cell) {
        return CELL_PERMUTATIONS[symmetry][cell];
    }

    /**
     * applies a symmetry of the board to an encoded position.
     */
    public static float[] permuteInput(float[] encoded, int symmetry) {
        float[] out = new float[INPUT_SIZE];
        int[] permutation = CELL_PERMUTATIONS[symmetry];
        for (int cell = 0; cell < CELLS; cell++) {
            System.arraycopy(encoded, cell * CHANNELS, out, permutation[cell] * CHANNELS, CHANNELS);
        }
        return out;
    }

    /**
     * applies a symmetry of the board to a per move quantity such as a policy target.
     */
    public static float[] permutePolicy(float[] policy, int symmetry) {
        float[] out = new float[CELLS];
        int[] permutation = CELL_PERMUTATIONS[symmetry];
        for (int cell = 0; cell < CELLS; cell++) {
            out[permutation[cell]] = policy[cell];
        }
        return out;
    }
}
