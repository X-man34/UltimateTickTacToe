package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;

/**
 * Index arithmetic between board coordinates and the flat cell numbers networks and training data use.
 */
public class Resources {



    public static int getActivityIndex(int majRow, int majCol, int boardSize) {
        return getIndex(boardSize - 1, boardSize - 1, boardSize - 1, boardSize - 1, boardSize) + 1 + (majRow * boardSize) + majCol;
    }

    /**
     * takes in information about a ultimate tick tac toe square and converts it to a linear index.
     * this is so the entire board can be represented as a linear array for vectorization.
     * this is for machine learning
     *
     * @param majRow      the index of the major row
     * @param majCol      the index of the major column
     * @param minRow      the index of the minor row
     * @param minCol the index of the minor column
     * @return the linear index of this spot.
     */
    public static int getIndex(int majRow, int majCol, int minRow, int minCol, int boardSize) {
        int majorIndex = majRow * boardSize + majCol;
        int minorIndex = minRow * boardSize + minCol;
        return majorIndex * boardSize * boardSize + minorIndex;
    }


    public static UltimateTickTacToeGameAction getActionFromFlatIndex(int flatIndex, double marker, int boardSize) {
        if (flatIndex < 0 || flatIndex >= Math.pow(boardSize, 4)) {
            return null;
        }
        int majorIndex = Math.floorDiv(flatIndex, boardSize * boardSize);
        int majRow = Math.floorDiv(majorIndex, boardSize);
        int majCol = majorIndex % boardSize;
        int minorIndex = flatIndex - (majorIndex * boardSize * boardSize);
        int minRow = Math.floorDiv(minorIndex, boardSize);
        int minCol = minorIndex % boardSize;
        return new UltimateTickTacToeGameAction(majRow,majCol,minRow,minCol,marker);
    }
}
