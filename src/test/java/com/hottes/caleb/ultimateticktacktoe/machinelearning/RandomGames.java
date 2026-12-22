package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.GameAction;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * helpers for tests that need legal games without running a search.
 */
final class RandomGames {

    private RandomGames() {
    }

    /**
     * plays uniformly random legal moves until the game ends.
     *
     * @return the moves in order, each carrying the marker of the player who made it
     */
    static List<UltimateTickTacToeGameAction> randomGame(Random random) {
        BoardState state = new BoardState(3);
        List<UltimateTickTacToeGameAction> moves = new ArrayList<>();
        while (state.getEvaluation() == BoardState.Evaluation.IN_PROGRESS.label) {
            List<GameAction> actions = state.getActions();
            UltimateTickTacToeGameAction pick = (UltimateTickTacToeGameAction) actions.get(random.nextInt(actions.size()));
            pick.setMarker(state.isPlayerOneTurn() ? 1 : -1);
            state.preformAction(pick);
            moves.add(pick);
        }
        return moves;
    }

    /**
     * the same move seen after the board was turned or mirrored with the given symmetry.
     */
    static UltimateTickTacToeGameAction transform(UltimateTickTacToeGameAction move, int symmetry) {
        int cell = Resources.getIndex(move.getMajorRow(), move.getMajorCol(), move.y, move.x, 3);
        return Resources.getActionFromFlatIndex(BoardEncoder.permuteCell(symmetry, cell), move.getMarker(), 3);
    }
}
