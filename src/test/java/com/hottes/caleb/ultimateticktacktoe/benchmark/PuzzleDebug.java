package com.hottes.caleb.ultimateticktacktoe.benchmark;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.Resources;
import com.hottes.caleb.ultimateticktacktoe.SubBoardState;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.EvaluatorConfiguration;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.MCTSEvaluator;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.mcts.NodeData;
import com.hottes.caleb.ultimateticktacktoe.generictree.GenericTreeNode;

import java.io.OutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Optional;

/**
 * Prints what the search thinks of every move in a known puzzle position, which is the quickest way to see whether the
 * scores in the tree have the sign they are supposed to have.
 */
public final class PuzzleDebug {

    private static final PrintStream CONSOLE = System.out;

    private PuzzleDebug() {
    }

    public static void main(String[] args) {
        int seconds = (args.length > 0) ? Integer.parseInt(args[0]) : 1;
        int threads = (args.length > 1) ? Integer.parseInt(args[1]) : 1;
        String puzzle = (args.length > 2) ? args[2] : "forcedWin";
        BoardState state = puzzle.equals("mateInOne") ? mateInOnePuzzle() : forcedWinPuzzle();
        if (puzzle.equals("afterWin")) {
            //play the winning move and hand the resulting position to the engine as if it were the opponent, so we
            //can see whether the engine understands that the opponent is lost there.
            state.preformAction(new com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction(1, 2, 0, 2, 1));
            state.invertState();
            CONSOLE.println(state);
            CONSOLE.println("legal replies: " + state.getActions());
        }
        if (puzzle.equals("rolloutStats")) {
            //the position the search keeps misjudging, with absolute markers, exactly as the node inside the tree
            //holds it: X has just played the winning move so it is O's turn.
            state.preformAction(new com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction(1, 2, 0, 2, 1));
            CONSOLE.println("player one to move: " + state.isPlayerOneTurn());
            BoardState roundTripped = new BoardState(state.getBitSet());
            CONSOLE.println("bit set round trip equal: " + roundTripped.equals(state)
                    + " turn preserved: " + (roundTripped.isPlayerOneTurn() == state.isPlayerOneTurn())
                    + " same legal moves: " + roundTripped.getActions().equals(state.getActions()));
            CONSOLE.println(roundTripped);
            state = roundTripped;
            double sum = 0;
            int samples = 300;
            for (int i = 0; i < samples; i++) {
                MCTSEvaluator single = new MCTSEvaluator(state, new EvaluatorConfiguration(Resources.DEFAULT_UCB_C,
                        1000, 1, 1, 0, false, false, Optional.empty(), Optional.empty()));
                single.log = false;
                single.logger = new PrintStream(OutputStream.nullOutputStream());
                single.preformIteration(single.tree.getRoot());
                NodeData root = single.tree.getRoot().getData();
                sum += root.getTotalScore();
            }
            CONSOLE.printf("mean single playout score for the player to move (O, should be close to -1): %.3f%n", sum / samples);
            return;
        }
        MCTSEvaluator evaluator = new MCTSEvaluator(state, new EvaluatorConfiguration(Resources.DEFAULT_UCB_C, 1000,
                seconds, threads, 0, false, false, Optional.empty(), Optional.empty()));
        evaluator.log = false;
        evaluator.logger = new PrintStream(OutputStream.nullOutputStream());
        evaluator.dispalyDialogAfterSearch = false;
        long start = System.currentTimeMillis();
        CONSOLE.println("chosen move: " + evaluator.preformSearch());
        CONSOLE.println("expected   : " + (puzzle.equals("mateInOne") ? "Action{majR=2, majC=0, minR=1, minC=0, marker=1.0}"
                : "Action{majR=1, majC=2, minR=0, minC=2, marker=1.0}"));
        CONSOLE.println("iterations : " + evaluator.getCompletedTasks() + " in " + (System.currentTimeMillis() - start) + " ms");
        NodeData rootData = evaluator.tree.getRoot().getData();
        CONSOLE.printf("root: visits=%d value=%.3f%n", rootData.getNumVisits(),
                rootData.getTotalScore() / Math.max(1, rootData.getNumVisits()));
        List<GenericTreeNode<NodeData>> children = new ArrayList<>(evaluator.tree.getRoot().getChildren());
        children.sort(Comparator.comparingInt((GenericTreeNode<NodeData> child) -> child.getData().getNumVisits()).reversed());
        for (GenericTreeNode<NodeData> child : children) {
            NodeData data = child.getData();
            //a child's score is kept from the opponent's point of view, so negate it to read it as "good for us"
            CONSOLE.printf("  %-60s visits=%-8d valueForUs=%.3f%n", data.getActionTaken(), data.getNumVisits(),
                    -data.getTotalScore() / Math.max(1, data.getNumVisits()));
        }
        //dig into the move that is supposed to be a forced win to see what the search did with it
        for (GenericTreeNode<NodeData> child : children) {
            if (String.valueOf(child.getData().getActionTaken()).contains("majR=1, majC=2, minR=0, minC=2")) {
                NodeData data = child.getData();
                CONSOLE.printf("%nforced win child: visits=%d scoreForOpponent=%.3f children=%d%n", data.getNumVisits(),
                        data.getTotalScore() / Math.max(1, data.getNumVisits()), child.getNumberOfChildren());
                CONSOLE.println("its state (player one to move: " + data.getGameState().isPlayerOneTurn() + "):");
                CONSOLE.println(data.getGameState());
                for (GenericTreeNode<NodeData> grandChild : child.getChildren()) {
                    NodeData grandData = grandChild.getData();
                    CONSOLE.printf("    %-60s visits=%-8d valueForOpponent=%.3f children=%d%n", grandData.getActionTaken(),
                            grandData.getNumVisits(), -grandData.getTotalScore() / Math.max(1, grandData.getNumVisits()),
                            grandChild.getNumberOfChildren());
                }
            }
        }
    }

    /**
     * the position from MCTSEvaluatorTest#oneMoveToWin, where X wins the game outright by winning the active sub
     * board, so the winning move has to come back with a value of 1.
     */
    static BoardState mateInOnePuzzle() {
        SubBoardState oneWin = new SubBoardState(new double[][]{{1, 1, 1}, {0, 0, 0}, {0, 0, 0}}, false, 3);
        SubBoardState empty = new SubBoardState(new double[][]{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, false, 3);
        SubBoardState inProgress = new SubBoardState(new double[][]{{1, -1, 1}, {0, -1, 0}, {1, 1, -1}}, true, 3);
        BoardState testState = new BoardState(new SubBoardState[][]{
                {new SubBoardState(oneWin.getStateAsCopy(), false, 3), new SubBoardState(empty.getStateAsCopy(), false, 3), new SubBoardState(empty.getStateAsCopy(), false, 3)},
                {new SubBoardState(oneWin.getStateAsCopy(), false, 3), new SubBoardState(empty.getStateAsCopy(), false, 3), new SubBoardState(empty.getStateAsCopy(), false, 3)},
                {inProgress, new SubBoardState(empty.getStateAsCopy(), false, 3), new SubBoardState(empty.getStateAsCopy(), false, 3)}},
                3);
        testState.setPlayerOneTurn(true);
        testState.setAllBoardsActivity(false);
        testState.setBoardActive(2, 0);
        return testState;
    }

    /**
     * the position from MCTSEvaluatorTest#forceOPlaySoXCanWin, where X has a forced win by playing (0,2) in the active
     * board, which forces O to hand X the sub board it needs.
     */
    static BoardState forcedWinPuzzle() {
        SubBoardState oneWin = new SubBoardState(new double[][]{{1, 1, 1}, {0, 0, 0}, {0, 0, 0}}, false, 3);
        SubBoardState twoWin = new SubBoardState(new double[][]{{-1, -1, -1}, {0, 0, 0}, {0, 0, 0}}, false, 3);
        SubBoardState empty = new SubBoardState(new double[][]{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, false, 3);
        SubBoardState draw = new SubBoardState(new double[][]{{1, -1, 1}, {1, -1, -1}, {-1, 1, 1}}, false, 3);
        SubBoardState topRight = new SubBoardState(new double[][]{{-1, 0, -1}, {-1, 1, -1}, {0, 1, 1}}, false, 3);
        SubBoardState activeBoard = new SubBoardState(new double[][]{{0, 0, 0}, {0, 0, 0}, {1, 1, 0}}, false, 3);
        SubBoardState bottomLeft = new SubBoardState(new double[][]{{0, 1, -1}, {0, 1, -1}, {0, 0, 0}}, false, 3);
        BoardState testState = new BoardState(new SubBoardState[][]{
                {new SubBoardState(oneWin.getStateAsCopy(), false, 3), draw, topRight},
                {new SubBoardState(oneWin.getStateAsCopy(), false, 3), twoWin, activeBoard},
                {bottomLeft, new SubBoardState(empty.getStateAsCopy(), false, 3), new SubBoardState(empty.getStateAsCopy(), false, 3)}},
                3);
        testState.setAllBoardsActivity(false);
        testState.setBoardActive(1, 2);
        testState.setPlayerOneTurn(true);
        return testState;
    }
}
