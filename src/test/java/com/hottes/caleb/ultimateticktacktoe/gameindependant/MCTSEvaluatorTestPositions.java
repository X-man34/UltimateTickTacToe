package com.hottes.caleb.ultimateticktacktoe.gameindependant;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.SubBoardState;

/**
 * positions shared by the search tests.
 */
final class MCTSEvaluatorTestPositions {

    private MCTSEvaluatorTestPositions() {
    }

    /**
     * player one to move and wins at once by playing sub board (2, 0), row 1, column 0, which completes the first column of sub boards.
     */
    static BoardState winInOne() {
        SubBoardState oneWin = new SubBoardState(new double[][]{{1, 1, 1}, {0, 0, 0}, {0, 0, 0}}, false, 3);
        SubBoardState empty = new SubBoardState(new double[][]{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, false, 3);
        SubBoardState inProgress = new SubBoardState(new double[][]{{1, -1, 1}, {0, -1, 0}, {1, 1, -1}}, true, 3);
        BoardState state = new BoardState(new SubBoardState[][]{
                {oneWin, empty, empty},
                {oneWin, empty, empty},
                {inProgress, empty, empty}},
                3);
        state.setPlayerOneTurn(true);
        state.setAllBoardsActivity(false);
        state.setBoardActive(2, 0);
        return state;
    }
}
