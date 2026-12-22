package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.Resources;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.EvaluatorConfiguration;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.GameAction;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.MCTSEvaluator;
import com.hottes.caleb.ultimateticktacktoe.generictree.GenericTreeNode;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.mcts.NodeData;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.TrainingData.Example;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;

import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Creates training data by letting the search play against itself.
 * <p>
 * Every position of a game becomes an {@link Example}: the encoded position, the way the search spread its visits over
 * the moves (the policy target, a better move distribution than any single move) and how the game ended for the player
 * who was to move and what the search itself made of the position (the value targets). To keep the games varied the first few moves are sampled from the search's visit
 * distribution instead of always playing the most visited move.
 * <p>
 * Usage: {@code SelfPlayGenerator <outDir> <games> <secondsPerMove, may be fractional> [parallelGames] [sampledPlies] [firstGameId] [maxMinutes]}.
 * After {@code maxMinutes} no new game is started and the ones in progress are finished.
 * Every game is searched on a single thread, so {@code parallelGames} is what uses up the cores.
 */
public final class SelfPlayGenerator {

    private static final PrintStream CONSOLE = System.out;
    private static final PrintStream QUIET = new PrintStream(OutputStream.nullOutputStream());

    private SelfPlayGenerator() {
    }

    /**
     * what a player says about a position.
     *
     * @param policy a distribution over the cells, zero for moves that are not legal
     * @param best   the move to play when not sampling
     * @param value  what the search makes of the position for the player to move, -1 to 1
     */
    public record SearchResult(float[] policy, UltimateTickTacToeGameAction best, double value) {
    }

    /**
     * anything that can look at a position and come back with a policy and a move.
     */
    @FunctionalInterface
    public interface MoveSearch {
        /**
         * @param state the position to move in, arranged so that the player to move is player one
         */
        SearchResult search(BoardState state);
    }

    /**
     * a finished game.
     *
     * @param examples           one per position
     * @param resultForPlayerOne 1 if player one won, -1 if player two won, 0 for a draw
     */
    public record Game(List<Example> examples, double resultForPlayerOne) {
    }

    /**
     * the real thing: a Monte Carlo tree search whose visit counts become the policy.
     */
    public static MoveSearch mctsSearch(EvaluatorConfiguration configuration) {
        return mctsSearch(configuration, configuration.computeTime() * 1000L);
    }

    /**
     * as {@link #mctsSearch(EvaluatorConfiguration)} with a search time given in milliseconds.
     */
    public static MoveSearch mctsSearch(EvaluatorConfiguration configuration, long millis) {
        return state -> {
            MCTSEvaluator evaluator = new MCTSEvaluator(state, configuration);
            evaluator.computeTimeMillis = millis;
            evaluator.log = false;
            evaluator.dispalyDialogAfterSearch = false;
            evaluator.logger = QUIET;
            UltimateTickTacToeGameAction best;
            try {
                best = (UltimateTickTacToeGameAction) evaluator.preformSearch();
            } finally {
                System.setOut(CONSOLE);//the search points System.out at its logger
            }
            float[] policy = new float[BoardEncoder.CELLS];
            double total = 0;
            List<GenericTreeNode<NodeData>> children = evaluator.tree.getRoot().getChildren();
            for (GenericTreeNode<NodeData> child : children) {
                UltimateTickTacToeGameAction action = (UltimateTickTacToeGameAction) child.getData().getActionTaken();
                int visits = child.getData().getNumVisits();
                policy[cellOf(action)] = visits;
                total += visits;
            }
            for (GenericTreeNode<NodeData> child : children) {
                int cell = cellOf((UltimateTickTacToeGameAction) child.getData().getActionTaken());
                policy[cell] = (float) ((total > 0) ? policy[cell] / total : 1.0 / children.size());
            }
            NodeData root = evaluator.tree.getRoot().getData();
            double value;
            if (root.isProven()) {
                value = root.getProvenScore();
            } else {
                //every child's score is from the point of view of the player to move in the child, the opposite one
                double score = 0;
                int visits = 0;
                for (GenericTreeNode<NodeData> child : children) {
                    score += child.getData().getTotalScore();
                    visits += child.getData().getNumVisits();
                }
                value = (visits > 0) ? -score / visits : 0;
            }
            return new SearchResult(policy, best, Math.max(-1, Math.min(1, value)));
        };
    }

    /**
     * a player that picks uniformly among the legal moves. Not strong, but instant, which is what tests need.
     */
    public static MoveSearch randomSearch(Random random) {
        return state -> {
            List<GameAction> actions = state.getActions();
            float[] policy = new float[BoardEncoder.CELLS];
            for (GameAction action : actions) {
                policy[cellOf((UltimateTickTacToeGameAction) action)] = 1f / actions.size();
            }
            UltimateTickTacToeGameAction pick = (UltimateTickTacToeGameAction) actions.get(random.nextInt(actions.size()));
            return new SearchResult(policy, pick, 0);
        };
    }

    static int cellOf(UltimateTickTacToeGameAction action) {
        return com.hottes.caleb.ultimateticktacktoe.machinelearning.Resources.getIndex(action.getMajorRow(),
                action.getMajorCol(), action.y, action.x, BoardEncoder.BOARD_SIZE);
    }

    /**
     * plays one game from the start position.
     *
     * @param search       decides every move, for both players
     * @param sampledPlies how many of the first moves are drawn from the policy instead of being the best move
     * @param random       the source of randomness for the sampling
     */
    public static Game playGame(MoveSearch search, int sampledPlies, Random random) {
        BoardState state = new BoardState(BoardEncoder.BOARD_SIZE);
        List<float[]> inputs = new ArrayList<>();
        List<float[]> policies = new ArrayList<>();
        List<Double> movers = new ArrayList<>();
        List<Double> searchValues = new ArrayList<>();
        double result;
        for (int ply = 0; ; ply++) {
            boolean playerOne = state.isPlayerOneTurn();
            double marker = playerOne ? 1 : -1;
            BoardState view = state.getClone();
            if (!playerOne) {
                view.invertState();//the search always looks at the board as if it were player one's turn
            }
            SearchResult found = search.search(view);
            inputs.add(BoardEncoder.encode(state));
            policies.add(found.policy());
            movers.add(marker);
            searchValues.add(found.value());

            UltimateTickTacToeGameAction action;
            if (ply < sampledPlies) {
                action = actionFromCell(sample(found.policy(), random), marker);
            } else {
                action = new UltimateTickTacToeGameAction(found.best().getMajorRow(), found.best().getMajorCol(),
                        found.best().y, found.best().x, marker);
            }
            if (!state.isMoveLegal(action)) {
                throw new IllegalStateException("the search proposed an illegal move " + action + " in\n" + state);
            }
            state.preformAction(action);
            double evaluation = state.getEvaluation();
            if (evaluation != BoardState.Evaluation.IN_PROGRESS.label) {
                result = (evaluation == BoardState.Evaluation.PLAYER_ONE_WIN.label) ? 1
                        : (evaluation == BoardState.Evaluation.PLAYER_TWO_WIN.label) ? -1 : 0;//a draw is worth 0 to both
                break;
            }
        }
        List<Example> examples = new ArrayList<>(inputs.size());
        for (int i = 0; i < inputs.size(); i++) {
            examples.add(new Example(inputs.get(i), policies.get(i), (float) (result * movers.get(i)), searchValues.get(i).floatValue()));
        }
        return new Game(examples, result);
    }

    private static UltimateTickTacToeGameAction actionFromCell(int cell, double marker) {
        return com.hottes.caleb.ultimateticktacktoe.machinelearning.Resources.getActionFromFlatIndex(cell, marker, BoardEncoder.BOARD_SIZE);
    }

    private static int sample(float[] distribution, Random random) {
        double total = 0;
        for (float p : distribution) {
            total += p;
        }
        double target = random.nextDouble() * total;
        int last = 0;
        for (int i = 0; i < distribution.length; i++) {
            if (distribution[i] > 0) {
                last = i;
                target -= distribution[i];
                if (target <= 0) {
                    return i;
                }
            }
        }
        return last;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            CONSOLE.println("usage: SelfPlayGenerator <outDir> <games> <secondsPerMove, may be fractional> [parallelGames=4] [sampledPlies=6] [firstGameId=1] [maxMinutes]");
            return;
        }
        File outDir = new File(args[0]);
        int games = Integer.parseInt(args[1]);
        double seconds = Double.parseDouble(args[2]);
        int parallel = (args.length > 3) ? Integer.parseInt(args[3]) : 4;
        int sampledPlies = (args.length > 4) ? Integer.parseInt(args[4]) : 6;
        int firstId = (args.length > 5) ? Integer.parseInt(args[5]) : 1;
        double maxMinutes = (args.length > 6) ? Double.parseDouble(args[6]) : Double.POSITIVE_INFINITY;
        long stopStarting = Double.isInfinite(maxMinutes) ? Long.MAX_VALUE : System.currentTimeMillis() + Math.round(maxMinutes * 60_000);

        EvaluatorConfiguration configuration = new EvaluatorConfiguration(Resources.DEFAULT_UCB_C, 1000, Math.max(1, (int) seconds), 1, 0,
                false, false, Optional.empty(), Optional.empty());
        MoveSearch search = mctsSearch(configuration, Math.round(seconds * 1000));
        AtomicInteger finished = new AtomicInteger();
        AtomicInteger positions = new AtomicInteger();
        long start = System.currentTimeMillis();
        ExecutorService executor = Executors.newFixedThreadPool(parallel);
        for (int g = 0; g < games; g++) {
            int gameId = firstId + g;
            executor.submit(() -> {
                if (System.currentTimeMillis() > stopStarting) {
                    return;//out of time: games that have not started are skipped, the ones running finish
                }
                try {
                    Game game = playGame(search, sampledPlies, new Random(gameId * 7919L + System.nanoTime()));
                    TrainingData.saveGame(outDir, gameId, game.examples());
                    int done = finished.incrementAndGet();
                    int total = positions.addAndGet(game.examples().size());
                    CONSOLE.printf("game %d saved: %d positions, result %+.0f  [%d/%d games, %d positions, %.0fs]%n", gameId,
                            game.examples().size(), game.resultForPlayerOne(), done, games, total,
                            (System.currentTimeMillis() - start) / 1000.0);
                } catch (IOException | RuntimeException e) {
                    CONSOLE.println("game " + gameId + " failed: " + e);
                    e.printStackTrace(CONSOLE);
                }
            });
        }
        executor.shutdown();
        executor.awaitTermination(7, TimeUnit.DAYS);
        CONSOLE.println("done: " + finished.get() + " games, " + positions.get() + " positions in " + outDir.getAbsolutePath());
    }
}
