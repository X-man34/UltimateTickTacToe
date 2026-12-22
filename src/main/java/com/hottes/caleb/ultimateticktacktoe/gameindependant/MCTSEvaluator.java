package com.hottes.caleb.ultimateticktacktoe.gameindependant;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.BoardEncoder;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.FastNetwork;
import com.hottes.caleb.ultimateticktacktoe.Resources;
import com.hottes.caleb.ultimateticktacktoe.SubBoardState;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.mcts.BitSetBasedUTTTNodeData;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.mcts.NodeData;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.mcts.Stupidity;
import com.hottes.caleb.ultimateticktacktoe.generictree.GenericTree;
import com.hottes.caleb.ultimateticktacktoe.generictree.GenericTreeNode;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;
import javafx.application.Platform;
import javafx.scene.control.*;

import java.io.*;
import java.text.DecimalFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.Random;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.atomic.AtomicLong;

import static com.hottes.caleb.ultimateticktacktoe.machinelearning.Resources.getIndex;

/**
 * a MCTS evalutor takes in a inital state and returns the best move for
 * whichever player is denoted by the marker 1.
 * whatever is creating the evaluator needs to take care that the markers mean
 * the right thing.
 * <p>
 * <b>Score conventions.</b> Every node stores its score from the point of view of the player who is to move in that
 * node. A playout result is therefore added to the tree with alternating signs (plain negamax) and a parent has to
 * negate a child's average score before comparing it, which {@link MCTSEvaluator#getUCB1(GenericTreeNode)} does. The
 * scores handed to the tree are always win = 1, loss = -1, draw = 0, so a drawn game is worth exactly the same to
 * both players.
 * <p>
 * <b>Threading.</b> The search runs a fixed set of worker threads, each of which loops over full iterations until the
 * time budget runs out. The nodes are shared, their statistics are updated under their own lock, and every node on the
 * path of an in flight iteration carries a virtual loss so the threads fan out over the tree instead of all walking
 * the same branch.
 */
public class MCTSEvaluator {
    /**
     * how strongly a policy network prior pulls the search towards a move. Only used when a policy network is
     * configured.
     */
    private static final double POLICY_EXPLORATION_C = 2.5;
    /**
     * how often a rollout plays the best obvious move instead of a uniformly random one. Rollouts that at least take a
     * free win and block an immediate loss evaluate a position far better than completely random ones, while leaving
     * enough noise for the averages to stay meaningful.
     */
    private static final double ROLLOUT_HEURISTIC_PROBABILITY = 0.9;
    /**
     * how much a settled outcome outweighs an estimated one during selection. Big enough to beat any average plus
     * exploration bonus, finite so that a node whose children are all lost still has something to choose.
     */
    private static final double PROVEN_SCORE_WEIGHT = 1e6;

    public final long maxRolloutDepth;// make sure rollouts don't get stuck in infinite loop
    public final int THREADS;
    public final int STUPIDITY;
    public final boolean allowForcePlay;
    private final boolean useMaxCPU;
    private final int computeTime;
    /**
     * how long a search runs, in milliseconds. Starts as the configuration's whole seconds; can be set to something finer
     * (self-play wants short searches) before searching.
     */
    public volatile long computeTimeMillis;
    public double C = 2;

    public static Random rand = new Random();
    public final GenericTree<NodeData> tree = new GenericTree<>();
    private final GameState initalState;
    public PrintStream logger = System.out;
    public boolean dispalyDialogAfterSearch = false;
    public boolean log = true;
    private volatile List<Thread> workers = new ArrayList<>();
    private final AtomicLong completedIterations = new AtomicLong();
    private volatile boolean searching = false;
    private int maxDepth = 0;
    private long positionsSearched = 0;
    private long childCreationRaceConditions = 0;
    private long traversalTimeSum = 0;
    private int traversalCount;

    private final List<String> warnings = Collections.synchronizedList(new ArrayList<>());
    /**
     * problems with the neural networks. Unlike {@link #warnings} these are not cleared when a search starts.
     */
    private final List<String> networkFailures = Collections.synchronizedList(new ArrayList<>());
    private volatile boolean valueNetworkFailed = false;
    private volatile boolean policyNetworkFailed = false;
    /**
     * The networks as the search runs them: plain Java, immutable and safe to share between all the search threads
     * (see {@link FastNetwork}), null when there is no such network. A general purpose library needed about 280
     * microseconds per position, which was most of the cost of a search iteration.
     */
    private final FastNetwork fastValueNetwork;
    private final FastNetwork fastPolicyNetwork;
    /**
     * where a search thread encodes the position it is about to evaluate, so that nothing is allocated per evaluation.
     */
    private static final ThreadLocal<float[]> ENCODE_BUFFER = ThreadLocal.withInitial(() -> new float[BoardEncoder.INPUT_SIZE]);

    public MCTSEvaluator(GameState initalState) {
        this(initalState, Resources.DEFAULT_EVALUATOR_CONFIGURATION);
    }

    public MCTSEvaluator(GameState initalState, EvaluatorConfiguration configuration) {
        tree.setRoot(new GenericTreeNode<>(new NodeData(1, 0, initalState, null)));

        C = configuration.cValue();
        this.THREADS = configuration.threads();
        this.STUPIDITY = configuration.stupidity();
        this.allowForcePlay = configuration.allowForcePlay();
        this.maxRolloutDepth = configuration.maxRolloutDepth();
        this.initalState = initalState;
        computeTime = configuration.computeTime();
        computeTimeMillis = computeTime * 1000L;
        useMaxCPU = configuration.maxMyCPU();
        //fail now, loudly, if a network does not fit the input the search feeds it, instead of discovering it on
        //every node of every search and quietly playing without it.
        fastValueNetwork = configuration.valueNetwork().map(network -> checkNetwork(network, "value", 1)).orElse(null);
        fastPolicyNetwork = configuration.policyNetwork().map(network -> checkNetwork(network, "policy", BoardEncoder.CELLS)).orElse(null);
        addChildren(tree.getRoot());
        //a move that wins on the spot (or a position where every move is already settled) is known before any search: the
        //children are created settled, and nothing would ever tell the root about it otherwise, so the search used to
        //keep visiting the settled child for the whole time budget.
        updateProofFromChildren(tree.getRoot());

    }

    /**
     * checks that a network returns the number of values the search needs.
     *
     * @throws IllegalArgumentException if it does not
     */
    private static FastNetwork checkNetwork(FastNetwork network, String name, int expectedOutputs) {
        if (network.outputSize() != expectedOutputs) {
            throw new IllegalArgumentException("The " + name + " network returns " + network.outputSize() + " values but "
                    + expectedOutputs + " are needed");
        }
        return network;
    }

    /**
     * a problem with a network while searching. It is printed to the error stream, kept for
     * {@link #getNetworkFailures()}, and the network is switched off for the rest of this evaluator so that the same
     * failure is not repeated at every node. The search carries on without it.
     */
    private void reportNetworkFailure(String what, Exception e) {
        String message = "Failed to use " + what + " network, searching without it: " + e;
        if (networkFailures.size() < 20) {
            networkFailures.add(message);
        }
        System.err.println(message);
    }

    /**
     * @return the problems the neural networks caused during searches with this evaluator, empty if they worked.
     */
    public List<String> getNetworkFailures() {
        synchronized (networkFailures) {
            return new ArrayList<>(networkFailures);
        }
    }

    /**
     * runs the search until the configured time budget is used up and returns the move the search liked best.
     *
     * @return the best move found for the player to move in the initial state
     */
    public GameAction preformSearch() {

        System.setOut(logger);
        int threadCount = useMaxCPU ? Runtime.getRuntime().availableProcessors() : Math.max(1, THREADS);
        if (threadCount <= 1) {
            return singleThreadedSearch();
        }
        warnings.clear();
        resetSearchStatistics();
        searching = true;

        long deadline = System.currentTimeMillis() + computeTimeMillis;
        //one worker per thread, each running iterations back to back until the deadline. There is no point in
        //handing out work in batches through an executor: every iteration is an independent unit of work on a shared
        //tree, so a queue of tasks only adds book keeping (and the old 100 000 iteration batches meant a task
        //practically never finished, which made the iteration counter and the whole "keep the pool fed" logic lie).
        List<Thread> startedWorkers = new ArrayList<>(threadCount);
        for (int i = 0; i < threadCount; i++) {
            Thread worker = new Thread(() -> runIterationsUntil(deadline), "mcts-worker-" + i);
            worker.setDaemon(true);
            startedWorkers.add(worker);
        }
        workers = startedWorkers;
        startedWorkers.forEach(Thread::start);

        boolean interrupted = false;
        for (Thread worker : startedWorkers) {
            try {
                worker.join();
            } catch (InterruptedException e) {
                //somebody wants us to stop thinking, so tell the workers to wrap up and play what we have.
                interrupted = true;
                searching = false;
                startedWorkers.forEach(Thread::interrupt);
            }
        }
        searching = false;
        workers = new ArrayList<>();
        if (interrupted) {
            logger.println("Ending search becuase thread is interrupted. ");
            Thread.currentThread().interrupt();
        }

        if (log) {
            logSearchStatistics(threadCount);
        }

        if (dispalyDialogAfterSearch) {
            Platform.runLater(this::displayDialog);
        }
        return getCurrentBestMove();
    }

    /**
     * the loop every search worker runs.
     *
     * @param deadline the wall clock time to stop at
     */
    private void runIterationsUntil(long deadline) {
        long iterations = 0;
        while (searching && (System.currentTimeMillis() < deadline)) {
            if (Thread.currentThread().isInterrupted()) {
                return;
            }
            if (rootIsSettled()) {
                searching = false;//every thread notices on its next look at the flag
                return;
            }
            //check the clock every so often instead of every iteration, an iteration is short and
            //currentTimeMillis is not free.
            for (int i = 0; (i < Resources.MULTTHREADED_BATCH_SIZE) && searching; i++) {
                preformIteration(tree.getRoot());
                iterations++;
                if (iterations >= Resources.EVALUATION_ITERATION_HARD_LIMIT) {
                    return;
                }
            }
        }
    }

    /**
     * true once the search has proven the outcome of the position it was asked about (a forced win, or a loss or draw
     * whatever is played). More iterations could only add visits to nodes whose value is already known, which is what the
     * end of a game used to spend the whole time budget on, so the search stops here.
     */
    private boolean rootIsSettled() {
        return tree.getRoot().getData().isProven();
    }

    private GameAction singleThreadedSearch() {
        warnings.clear();
        resetSearchStatistics();
        searching = true;
        long startTime = System.currentTimeMillis();
        int iterations = 0;
        while (searching) {
            preformIteration(tree.getRoot());
            iterations += 1;
            if (rootIsSettled()) {
                searching = false;
            } else if ((System.currentTimeMillis() - startTime) >= computeTimeMillis) {// convert from s to ms
                searching = false;
            } else if (iterations >= Resources.EVALUATION_ITERATION_HARD_LIMIT) {
                searching = false;
            }

        }
        if (log) {
            System.out.println("Determined best move using: " + iterations + " iterations");
            double avgTraversalTime = (double) traversalTimeSum / traversalCount;
            System.out.println("Average traversal time: " + avgTraversalTime + " ms");
            System.out.println("Searched as far ahead as: " + maxDepth + " moves");
            System.out.println("Searched: " + positionsSearched + " states");
            if (!warnings.isEmpty()) {
                System.out.println("Warnings while preforming search: " + warnings);
            }

        }

        if (dispalyDialogAfterSearch) {
            Platform.runLater(this::displayDialog);
        }
        return getCurrentBestMove();
    }

    private void resetSearchStatistics() {
        completedIterations.set(0);
        maxDepth = 0;
        positionsSearched = 0;
        childCreationRaceConditions = 0;
        traversalCount = 0;
        traversalTimeSum = 0;
    }

    private void logSearchStatistics(int threadCount) {
        System.out.println("Determined best move using: " + getCompletedTasks() + " iterations on " + threadCount + " threads");
        System.out.println("Searched as far ahead as: " + maxDepth + " moves");
        double avgTraversalTime = (double) traversalTimeSum / traversalCount;
        System.out.println("Average traversal time: " + avgTraversalTime + " ms");
        System.out.println("Searched: " + positionsSearched + " states");
        System.out.println("Detected: " + childCreationRaceConditions + " node expansion race conditions");
        if (!warnings.isEmpty()) {
            System.out.println("Warnings while preforming search: " + warnings);
        }
    }

    /**
     * Implements the monte carlo tree search algorithm and preforms an iteration on
     * a node
     * typically the node passes is the root node, however in multithreaded contexts
     * each of the inital children may be explored seperatly
     * <p>
     * An iteration is the usual four phases: walk down the tree picking the most promising child, expand the leaf that
     * is reached, evaluate the new state with a rollout (or the value network), and back propagate the result up the
     * path that was taken. The score of a playout belongs to the player who is to move in the node it was played from,
     * so it flips sign on every step back up towards the root.
     *
     * @see <a href="https://www.youtube.com/watch?v=UXW2yZndl7U">Really good MCTS
     *      exlpanation</a>
     */
    public void preformIteration(GenericTreeNode<NodeData> currentNode) {
        long traversalStart = System.currentTimeMillis();
        //the path is remembered so the result can be back propagated and the virtual losses released again.
        ArrayList<GenericTreeNode<NodeData>> path = new ArrayList<>();
        path.add(currentNode);
        currentNode.getData().addVirtualLoss();

        // traverse tree to leaf node using UCB1 algorithm
        while (currentNode.hasChildren()) {
            GenericTreeNode<NodeData> bestChild = getBestChild(currentNode);
            if (bestChild == null) {
                //the node lost its children under us, nothing sensible left to do with this path.
                break;
            }
            currentNode = bestChild;
            currentNode.getData().addVirtualLoss();
            path.add(currentNode);
        }
        setMaxDepth(path.size() - 1);
        recordTraversalStats(System.currentTimeMillis() - traversalStart);

        //score of the playout for the player who is to move in the node it was played from.
        double scoreForLeaf;
        //expansion. Only one thread may expand a given node, and a node is only expanded once it has been visited.
        synchronized (currentNode) {
            if (currentNode.getData().isProven()) {
                //the outcome of this node is already settled, playing it out again would only add noise.
                backPropagate(path, currentNode.getData().getProvenScore());
                completedIterations.incrementAndGet();
                return;
            }
            GameState leafState = currentNode.getData().getGameState();
            double evaluation = currentNode.getData().getCachedEvaluation(leafState);
            if (evaluation != BoardState.Evaluation.IN_PROGRESS.label) {
                //terminal state, there is nothing to play out. The static evaluation is from player one's point of
                //view, convert it to the point of view of the player to move here.
                scoreForLeaf = scoreFor(evaluation, leafState);
                currentNode.getData().setProvenScore(scoreForLeaf);
                propagateProof(currentNode);
            } else if (currentNode.getData().getNumVisits() == 0) {
                // this node has not been visited yet, so preform a rollout and
                scoreForLeaf = evaluateEndPoint(leafState);
            } else {
                // this node has been visited but has no children yet, so determine what all its
                // children are (if any) and roll one of them out
                if (!currentNode.hasChildren()) {
                    addChildren(currentNode, leafState);
                    if (currentNode.hasChildren()) {
                        incrementPositionsSearched();
                        //expanding may well have settled this node: if one of the new children is a lost position for
                        //the opponent then this node is a win, and that is worth knowing right now rather than after a
                        //few thousand playouts have averaged it away.
                        updateProofFromChildren(currentNode);
                    }
                }
                if (currentNode.getData().isProven()) {
                    scoreForLeaf = currentNode.getData().getProvenScore();
                } else if (currentNode.hasChildren()) {
                    //pick a random child instead of always the first one, otherwise the order the action generator
                    //happens to return moves in biases which part of the board gets explored first.
                    List<GenericTreeNode<NodeData>> children = currentNode.getChildren();
                    GenericTreeNode<NodeData> childToRollOut = children.get(ThreadLocalRandom.current().nextInt(children.size()));
                    childToRollOut.getData().addVirtualLoss();
                    path.add(childToRollOut);
                    currentNode = childToRollOut;
                    NodeData childData = currentNode.getData();
                    scoreForLeaf = childData.isProven() ? childData.getProvenScore()
                            : evaluateEndPoint(childData.getGameState());
                } else {
                    // then we must have reached a terminal state because we tried to expand and got nothing
                    scoreForLeaf = scoreFor(currentNode.getData().getCachedEvaluation(), currentNode.getData().getGameState());
                    currentNode.getData().setProvenScore(scoreForLeaf);
                    propagateProof(currentNode);
                }
            }
        }

        backPropagate(path, scoreForLeaf);
        completedIterations.incrementAndGet();
    }

    /**
     * walks the path back to the root, booking the result of the playout against every node on it and releasing the
     * virtual losses that were taken on the way down.
     * <p>
     * Each node keeps its score from the point of view of the player who is to move in it, and that player alternates
     * with every step, so the sign of the score flips with every step as well. Getting this wrong is not a small
     * inaccuracy: it makes the search hand the opponent's wins to itself on every other level of the tree.
     *
     * @param path       the nodes that were visited, root first
     * @param leafScore  the playout result from the point of view of the player to move in the last node of the path
     */
    private void backPropagate(List<GenericTreeNode<NodeData>> path, double leafScore) {
        double score = leafScore;
        for (int i = path.size() - 1; i >= 0; i--) {
            path.get(i).getData().recordResult(score);
            score = -score;
        }
    }

    /**
     * Works out whether the outcome of a node follows from the outcomes of its children and, if it does, records it
     * and carries the conclusion further up the tree.
     * <p>
     * This is the monte carlo tree search solver idea, and it is what lets the search see tactics. Plain MCTS judges a
     * move by the average of its playouts, so a position where exactly one of thirty replies wins and the rest lose
     * looks like a bad position until a great many playouts have gone through the one good reply. Reasoning about it
     * instead of averaging it settles such a position in a single visit:
     * <ul>
     *   <li>if any child is a loss for the player to move in that child, this node is a win</li>
     *   <li>if every child is a win for the player to move in it, this node is a loss</li>
     *   <li>if every child is settled, this node takes the best of them, which may be a draw</li>
     * </ul>
     *
     * @param node the node whose children may have settled it
     * @return true if this call settled the node
     */
    private boolean updateProofFromChildren(GenericTreeNode<NodeData> node) {
        if (node.getData().isProven()) {
            return false;
        }
        List<GenericTreeNode<NodeData>> children = node.getChildren();
        if (children.isEmpty()) {
            return false;
        }
        double bestKnownScore = Double.NEGATIVE_INFINITY;
        boolean allChildrenProven = true;
        for (GenericTreeNode<NodeData> child : children) {
            NodeData childData = child.getData();
            if (!childData.isProven()) {
                allChildrenProven = false;
                continue;
            }
            //a child's score is from the opponent's point of view, so negate it to read it from ours.
            bestKnownScore = Math.max(bestKnownScore, -childData.getProvenScore());
        }
        if (bestKnownScore == 1) {
            //one settled win is enough, whatever the other children do.
            node.getData().setProvenScore(1);
            return true;
        }
        if (allChildrenProven) {
            node.getData().setProvenScore(bestKnownScore);
            return true;
        }
        return false;
    }

    /**
     * carries a freshly settled outcome up towards the root for as long as it keeps settling ancestors.
     *
     * @param node the node that was just settled
     */
    private void propagateProof(GenericTreeNode<NodeData> node) {
        GenericTreeNode<NodeData> parent = node.getParent();
        while (parent != null) {
            boolean changed;
            synchronized (parent) {
                changed = updateProofFromChildren(parent);
            }
            if (!changed) {
                return;
            }
            parent = parent.getParent();
        }
    }

    /**
     * converts a static evaluation, which is always from player one's point of view, into the point of view of the
     * player who is to move in the given state. A draw is worth 0 to both players.
     *
     * @param evaluation the static evaluation of the state
     * @param state      the state the evaluation belongs to
     * @return the score of that evaluation for the player to move
     */
    private static double scoreFor(double evaluation, GameState state) {
        return normalizeEvaluation(evaluation) * (state.isPlayerOneTurn() ? 1 : -1);
    }

    /**
     * maps a game evaluation onto the win/draw/loss scale the search works with. {@link BoardState.Evaluation#DRAW}
     * is {@code -0.25}, which would make a draw a small win for player two and a small loss for player one; in the
     * search a draw has to be worth the same to both players or the bot will happily walk into drawn positions when
     * playing as player two.
     *
     * @param evaluation the static evaluation
     * @return 1 for a player one win, -1 for a player two win and 0 for a draw or an unfinished game
     */
    private static double normalizeEvaluation(double evaluation) {
        if (evaluation == BoardState.Evaluation.PLAYER_ONE_WIN.label) {
            return 1;
        }
        if (evaluation == BoardState.Evaluation.PLAYER_TWO_WIN.label) {
            return -1;
        }
        return 0;
    }

    /**
     * picks the child to walk into. If a policy network is configured its priors are folded into the selection
     * formula, otherwise plain UCB1 decides.
     *
     * @param currentNode the parent to consider
     * @return the child to explore, or null if the node has no children
     */
    private GenericTreeNode<NodeData> getBestChild(GenericTreeNode<NodeData> currentNode) {
        return getBestChildViaUCB(currentNode);
    }

    /**
     * This method uses the output from the policy network to determine which legal
     * action to explore.
     * it does this by treating the output from the neural network as a probability
     * mass function and choosing a random move accordingly.
     * before using the pmf illegal moves are set to 0 and the data is scaled.
     *
     * @return the action the policy network sampled
     */
    public UltimateTickTacToeGameAction getChildToExploreFromPolicyNetworkOutput(float[] output,
            BoardState currentState, int boardSize) {
        // make all illegal moves 0
        double[] pmf = new double[boardSize * boardSize * boardSize * boardSize];
        double sum = 0;
        for (int majorRow = 0; majorRow < boardSize; majorRow++) {
            for (int minorRow = 0; minorRow < boardSize; minorRow++) {
                for (int majorCol = 0; majorCol < boardSize; majorCol++) {
                    for (int minorCol = 0; minorCol < boardSize; minorCol++) {
                        UltimateTickTacToeGameAction actionHere = new UltimateTickTacToeGameAction(majorRow, majorCol,
                                minorRow, minorCol, currentState.isPlayerOneTurn() ? 1 : -1);
                        if (currentState.isLegal(actionHere)) {
                            int index = getIndex(majorRow, majorCol, minorRow, minorCol, boardSize);
                            pmf[index] = output[index];
                            sum += pmf[index];
                        }
                    }
                }
            }
        }
        // normalize so its a valid pmf
        if (sum > 0) {
            for (int i = 0; i < pmf.length; i++) {
                pmf[i] /= sum;
            }
        }
        UltimateTickTacToeGameAction action = sum > 0 ? getActionFromPMF(pmf, currentState.isPlayerOneTurn() ? 1 : -1) : null;
        if (action == null || !currentState.isLegal(action)) {
            System.out.println("Defaulting to first legal action");
            return (UltimateTickTacToeGameAction) currentState.getActions().getFirst();
        } else {
            return action;
        }

    }

    private UltimateTickTacToeGameAction getActionFromPMF(double[] pmf, double marker) {
        double[] cumulativeDistribution = new double[pmf.length];
        cumulativeDistribution[0] = pmf[0];
        for (int i = 1; i < pmf.length; i++) {
            cumulativeDistribution[i] = cumulativeDistribution[i - 1] + pmf[i];
        }
        double rand = Math.abs(Math.random() - .000001);// if it ever is 1 then it could return illegal values
        // binary search for value
        int low = 0;
        int high = cumulativeDistribution.length - 1;

        while (low <= high) {
            int mid = (low + high) / 2;
            if (rand < cumulativeDistribution[mid]) {
                high = mid - 1;
            } else {
                low = mid + 1;
            }
        }
        return com.hottes.caleb.ultimateticktacktoe.machinelearning.Resources.getActionFromFlatIndex(low, marker, 3);
    }

    /**
     * uses the upper confidence bound function to determine what the best child is.
     *
     * @param currentNode the parent to consider
     * @return the best child
     * @see MCTSEvaluator#getUCB1(GenericTreeNode)
     */
    private GenericTreeNode<NodeData> getBestChildViaUCB(GenericTreeNode<NodeData> currentNode) {
        double bestUCB1 = Double.NEGATIVE_INFINITY;
        GenericTreeNode<NodeData> bestChild = null;// will not produce null pointer because of context if algorithm is
                                                   // implemented correctly.

        List<GenericTreeNode<NodeData>> children = currentNode.getChildren();
        int parentVisits = Math.max(1, currentNode.getData().getEffectiveVisits());
        double logParentVisits = Math.log(parentVisits);
        for (int i = 0; i < children.size(); i++) {
            GenericTreeNode<NodeData> child = children.get(i);
            double newUCB = getUCB1(child, logParentVisits, parentVisits);
            if (newUCB > bestUCB1) {
                bestChild = child;
                bestUCB1 = newUCB;
            }

        }
        return bestChild;
    }

    /**
     * when confronted with a set of nodes to choose from, whichever node maximizes
     * this function is the node that should be investigated.
     * this formula is the average evalulation of this state over each time it has
     * been visited plus c * sqrt(ln(parentVisits)/visits)
     * this formula is designed to strike a balance between exploration of
     * uninvestigated moves and further examining moves that have already shown good
     * potential.
     * That balance is determined through the C value
     * <p>
     * The average is negated because a node's score is kept from the point of view of the player to move in it, which
     * is the opponent of the player who is choosing here. A move that is great for the opponent is a terrible choice.
     * <p>
     * for preformance reasons this method assumes that the supplied node has a
     * parent and that the parent node has been visited a positive number of times.
     *
     * @param node the node we are considering
     * @return a double representing how interesting this node is.
     */
    double getUCB1(GenericTreeNode<NodeData> node) {
        GenericTreeNode<NodeData> parent = node.getParent();
        int parentVisits = (parent == null) ? 1 : Math.max(1, parent.getData().getEffectiveVisits());
        return getUCB1(node, Math.log(parentVisits), parentVisits);
    }

    private double getUCB1(GenericTreeNode<NodeData> node, double logParentVisits, int parentVisits) {
        NodeData data = node.getData();
        if (data.isProven()) {
            //a settled child needs no exploring: a proved win for us is the only move worth looking at and a proved
            //loss is never worth looking at. Large finite numbers rather than infinities so that a node all of whose
            //children are lost still picks something instead of falling over.
            return -data.getProvenScore() * PROVEN_SCORE_WEIGHT;
        }
        int visits = data.getEffectiveVisits();
        double prior = data.getPrior();
        if (prior >= 0) {
            //PUCT: a policy network prior decides where to look first instead of the visit starved node winning by
            //default, which also keeps us from having to try every single one of the 81 opening moves once.
            double exploitation = (visits <= 0) ? 0 : (-data.getEffectiveScore() / visits);
            return exploitation + (POLICY_EXPLORATION_C * prior * Math.sqrt(parentVisits) / (1 + visits));
        }
        if (visits <= 0) {// >= as opposed to == in case somehow this node has a negative value
                          // this would prevent a negative in the square root function.
            return Double.POSITIVE_INFINITY;// we can't divide by zero and this is the intended behaviour
        }
        return (-data.getEffectiveScore() / visits)
                + (C * Math.sqrt(logParentVisits / visits));

    }

    /**
     * expands the given node. the game actions generated
     *
     * @param parent the node to expand
     */
    private void addChildren(GenericTreeNode<NodeData> parent) {
        addChildren(parent, parent.getData().getGameState());
    }

    /**
     * expands the given node.
     *
     * @param parent      the node to expand
     * @param parentState the state of that node, passed in because rebuilding it from the stored bit set is not free
     *                    and the caller usually has it already
     */
    private void addChildren(GenericTreeNode<NodeData> parent, GameState parentState) {
        // multithreading can cause this method to be called even when it parent already
        // has children.
        if (parent.hasChildren()) {
            incrementChildCreationRaceConditions();
            return;
        }
        if (parent.getData().getCachedEvaluation(parentState) != BoardState.Evaluation.IN_PROGRESS.label) {
            // then this is a terminal state. The actions function will return actions if
            // there are empty squares regarless of whether or not we are in a terminal
            // state.
            return;
        }
        double marker = parentState.isPlayerOneTurn() ? 1 : -1;
        ArrayList<GameAction> actions = parentState.getActions();
        ArrayList<GenericTreeNode<NodeData>> newChildren = new ArrayList<>(actions.size());
        for (GameAction action : actions) {
            action.setMarker(marker);
            GameState childState = parentState.simulateAction(action, false);
            NodeData childData = new BitSetBasedUTTTNodeData(0, 0, childState, action);
            //we have the state right here, so evaluate it now: it saves rebuilding it from its bit set later and it
            //tells us straight away whether this move ends the game.
            double childEvaluation = childState.getEvaluation();
            childData.setCachedEvaluation(childEvaluation);
            if (childEvaluation != BoardState.Evaluation.IN_PROGRESS.label) {
                childData.setProvenScore(scoreFor(childEvaluation, childState));
            }
            newChildren.add(new GenericTreeNode<>(childData));
        }
        if ((fastPolicyNetwork != null) && (parentState instanceof BoardState)) {
            applyPolicyPriors(newChildren, (BoardState) parentState);
        }
        parent.setChildren(newChildren);
    }

    /**
     * asks the policy network what it thinks of the position once and stores the probability of each legal move on the
     * child that plays it. That is one forward pass per expanded node, instead of the one per node per iteration the
     * search used to do while sampling a move from the network on every single step down the tree (which also threw
     * the visit statistics away, so the search never converged on anything).
     *
     * @param children the freshly created children
     * @param state    the state that was expanded
     */
    private void applyPolicyPriors(List<GenericTreeNode<NodeData>> children, BoardState state) {
        if (policyNetworkFailed) {
            return;
        }
        try {
            float[] buffer = ENCODE_BUFFER.get();
            BoardEncoder.encodeInto(state, buffer);
            float[] output = fastPolicyNetwork.forward(buffer);//belongs to this thread until its next evaluation
            int boardSize = state.getBoardSize();
            double sum = 0;
            double[] priors = new double[children.size()];
            for (int i = 0; i < children.size(); i++) {
                UltimateTickTacToeGameAction action = (UltimateTickTacToeGameAction) children.get(i).getData().getActionTaken();
                double prior = output[getIndex(action.getMajorRow(), action.getMajorCol(), action.y, action.x, boardSize)];
                priors[i] = Math.max(prior, 0);
                sum += priors[i];
            }
            for (int i = 0; i < children.size(); i++) {
                //a uniform prior if the network gave us nothing usable, so the search still works.
                children.get(i).getData().setPrior((sum > 0) ? (priors[i] / sum) : (1.0 / children.size()));
            }
        } catch (Exception e) {
            policyNetworkFailed = true;
            reportNetworkFailure("policy", e);
        }
    }

    /**
     * this method is called when MCTS has visited a new node and wants an
     * evaluation of it. traditionally this is preformed by a random rollout but
     * this function
     * will attempt to load a value network and use it. If anything goes wrong the
     * default behavior is a random rollout
     *
     * @param currentState the state to evaluate
     * @return the evaluation of that state from the point of view of the player to move in it
     */
    private double evaluateEndPoint(GameState currentState) {
        if ((fastValueNetwork != null) && !valueNetworkFailed && (currentState instanceof BoardState)) {
            try {
                //BoardEncoder describes the position from the point of view of the player to move, whichever colour
                //that is (the tree does not invert its states), and the network was trained to answer from that same
                //point of view, so its answer is exactly what the tree wants.
                float[] buffer = ENCODE_BUFFER.get();
                BoardEncoder.encodeInto((BoardState) currentState, buffer);
                double prediction = fastValueNetwork.forward(buffer)[0];
                return Math.max(-1, Math.min(1, prediction));
            } catch (Exception e) {
                valueNetworkFailed = true;
                reportNetworkFailure("value", e);
                return preformRollout(currentState);
            }

        } else {
            return preformRollout(currentState);
        }

    }

    /**
     * Preforms a playout of a game. The game is played until the state becomes terminal, then the result is returned
     * from the point of view of the player who was to move in the state the playout started from.
     * <p>
     * The moves are not completely random: most of the time the playout takes a win if there is one on the board and
     * blocks the opponent from taking one, because a playout that throws away won positions says very little about how
     * good the position it started from actually was.
     *
     * @param currentState the game state
     * @return 1 if the player to move in {@code currentState} won the playout, -1 if they lost and 0 for a draw
     */
    private double preformRollout(GameState currentState) {
        boolean rootIsPlayerOne = currentState.isPlayerOneTurn();
        if (!(currentState instanceof BoardState)) {
            return genericRollout(currentState);
        }
        //work on one mutable copy instead of allocating a whole new board for every move of the playout.
        BoardState state = ((BoardState) currentState).getClone();
        double evaluation = state.getEvaluation();
        long turns = 0;
        while ((evaluation == BoardState.Evaluation.IN_PROGRESS.label) && (turns < maxRolloutDepth)) {
            ArrayList<GameAction> actions = state.getActions();
            if (actions.isEmpty()) {
                // then we have reached a terminal state
                break;
            }
            GameAction action = chooseRolloutAction(state, actions);
            action.setMarker(state.isPlayerOneTurn() ? 1 : -1);
            state.preformAction(action);
            evaluation = state.getEvaluation();
            turns++;

        }
        return normalizeEvaluation(evaluation) * (rootIsPlayerOne ? 1 : -1);
    }

    /**
     * the old fully random playout, kept for game states that are not ultimate tick tack toe boards.
     */
    private double genericRollout(GameState currentState) {
        boolean rootIsPlayerOne = currentState.isPlayerOneTurn();
        double evaluation = currentState.getEvaluation();
        long turns = 0;
        while ((evaluation == 0) && (turns < maxRolloutDepth)) {
            ArrayList<GameAction> actions = currentState.getActions();// the marker on these actions is always 1
            if (actions.isEmpty()) {
                break;
            }
            GameAction action = actions.get(ThreadLocalRandom.current().nextInt(actions.size()));
            action.setMarker(currentState.isPlayerOneTurn() ? 1 : -1);
            currentState = currentState.simulateAction(action, false);
            evaluation = currentState.getEvaluation();
            turns++;
        }
        return normalizeEvaluation(evaluation) * (rootIsPlayerOne ? 1 : -1);
    }

    /**
     * the playout policy, in order of preference: win the game, win a sub board, stop the opponent from winning a sub
     * board, play randomly. Every now and then it plays randomly anyway so the playouts stay varied.
     * <p>
     * Winning the game has to outrank winning just any sub board. A playout that grabs the first sub board it can get
     * while ignoring the one that would end the game right now throws away won positions, and a search fed by such
     * playouts reports forced wins as bad moves.
     *
     * @param state   the state to move in
     * @param actions the legal moves
     * @return the move to play
     */
    private GameAction chooseRolloutAction(BoardState state, ArrayList<GameAction> actions) {
        if (actions.size() == 1) {
            return actions.getFirst();
        }
        if (ThreadLocalRandom.current().nextDouble() < ROLLOUT_HEURISTIC_PROBABILITY) {
            double me = state.isPlayerOneTurn() ? 1 : -1;
            GameAction subBoardWinningAction = null;
            GameAction blockingAction = null;
            //only built when it is actually needed, most positions have no sub board win available at all.
            double[][] majorBoard = null;
            for (GameAction action : actions) {
                UltimateTickTacToeGameAction utttAction = (UltimateTickTacToeGameAction) action;
                SubBoardState subBoard = state.getMinorBoardAt(utttAction.getMajorRow(), utttAction.getMajorCol());
                if (completesLine(subBoard, utttAction.y, utttAction.x, me)) {
                    if (majorBoard == null) {
                        majorBoard = getMajorBoardSnapshot(state);
                    }
                    if (winsTheGame(majorBoard, utttAction.getMajorRow(), utttAction.getMajorCol(), me)) {
                        return action;
                    }
                    if (subBoardWinningAction == null) {
                        subBoardWinningAction = action;
                    }
                } else if ((blockingAction == null) && completesLine(subBoard, utttAction.y, utttAction.x, -me)) {
                    blockingAction = action;
                }
            }
            if (subBoardWinningAction != null) {
                return subBoardWinningAction;
            }
            if (blockingAction != null) {
                return blockingAction;
            }
        }
        return actions.get(ThreadLocalRandom.current().nextInt(actions.size()));
    }

    /**
     * @param state the board
     * @return the evaluations of all the sub boards, ie the major board
     */
    private static double[][] getMajorBoardSnapshot(BoardState state) {
        int boardSize = state.getBoardSize();
        double[][] majorBoard = new double[boardSize][boardSize];
        for (int row = 0; row < boardSize; row++) {
            for (int col = 0; col < boardSize; col++) {
                majorBoard[row][col] = state.getMinorBoardAt(row, col).getEvaluation();
            }
        }
        return majorBoard;
    }

    /**
     * checks whether claiming a cell of the major board ends the game.
     *
     * @param majorBoard the current major board, left unchanged
     * @param majorRow   the row of the sub board that would be claimed
     * @param majorCol   the column of the sub board that would be claimed
     * @param marker     the player claiming it
     * @return true if that claims a line of the major board
     */
    private static boolean winsTheGame(double[][] majorBoard, int majorRow, int majorCol, double marker) {
        double previous = majorBoard[majorRow][majorCol];
        majorBoard[majorRow][majorCol] = marker;
        boolean won = BoardState.getUltimateEvaluation(majorBoard) == marker;
        majorBoard[majorRow][majorCol] = previous;
        return won;
    }

    /**
     * checks whether putting the given marker on the given empty square finishes a line on that sub board.
     *
     * @param subBoard the sub board
     * @param row      the row of the square
     * @param col      the column of the square
     * @param marker   the marker that would be placed
     * @return true if that move wins the sub board
     */
    private static boolean completesLine(SubBoardState subBoard, int row, int col, double marker) {
        int size = subBoard.getRows();
        boolean rowComplete = true;
        for (int c = 0; c < size; c++) {
            if ((c != col) && (subBoard.itemAt(row, c) != marker)) {
                rowComplete = false;
                break;
            }
        }
        if (rowComplete) {
            return true;
        }
        boolean colComplete = true;
        for (int r = 0; r < size; r++) {
            if ((r != row) && (subBoard.itemAt(r, col) != marker)) {
                colComplete = false;
                break;
            }
        }
        if (colComplete) {
            return true;
        }
        if (row == col) {
            boolean diagonalComplete = true;
            for (int i = 0; i < size; i++) {
                if ((i != row) && (subBoard.itemAt(i, i) != marker)) {
                    diagonalComplete = false;
                    break;
                }
            }
            if (diagonalComplete) {
                return true;
            }
        }
        if ((row + col) == (size - 1)) {
            for (int i = 0; i < size; i++) {
                if ((i != row) && (subBoard.itemAt(i, size - 1 - i) != marker)) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    /**
     * Looks through the root's children and returns the action taken to reach the
     * most visited child, which is the move the search is most confident in.
     * <p>
     * The stupidity setting makes the bot play a plausible but not best move now and then, see {@link Stupidity}. That is
     * what the easier difficulty presets use to give a human a chance.
     *
     * @return the current estimation for the best move to take.
     */
    public GameAction getCurrentBestMove() {
        List<GenericTreeNode<NodeData>> children = tree.getRoot().getChildren();
        if (children.isEmpty()) {
            return null;
        }
        if (STUPIDITY > 0) {
            List<Stupidity.MoveStat> stats = new ArrayList<>(children.size());
            for (GenericTreeNode<NodeData> child : children) {
                NodeData data = child.getData();
                int visits = data.getNumVisits();
                //a child's score is from the opponent's point of view, so what the move is worth to us is the opposite
                double value = data.isProven() ? -data.getProvenScore() : ((visits > 0) ? -data.getTotalScore() / visits : -1);
                stats.add(new Stupidity.MoveStat(data.getActionTaken(), visits, value,
                        data.isProven() && (data.getProvenScore() == -1), data.isProven() && (data.getProvenScore() == 1)));
            }
            GameAction weakMove = Stupidity.choose(stats, STUPIDITY, rand);
            if (weakMove != null) {
                return weakMove;
            }
        }
        //if the search proved a win somewhere, play it, no matter how the visit counts came out.
        for (GenericTreeNode<NodeData> child : children) {
            if (child.getData().isProven() && (child.getData().getProvenScore() == -1)) {
                return child.getData().getActionTaken();
            }
        }
        //when the whole position is settled the search stops early, so visit counts say little: pick by proven value first
        //(a drawn move is better than a lost one), and by visits only among moves that are equally good.
        boolean rootSettled = tree.getRoot().getData().isProven();
        double bestProven = Double.NEGATIVE_INFINITY;
        if (rootSettled) {
            for (GenericTreeNode<NodeData> child : children) {
                if (child.getData().isProven()) {
                    bestProven = Math.max(bestProven, -child.getData().getProvenScore());
                }
            }
        }
        double bestVisits = Double.NEGATIVE_INFINITY;
        double bestScore = Double.NEGATIVE_INFINITY;
        GameAction bestAction = null;
        for (GenericTreeNode<NodeData> child : children) {
            if (rootSettled && (bestProven > Double.NEGATIVE_INFINITY)
                    && !(child.getData().isProven() && (-child.getData().getProvenScore() == bestProven))) {
                continue;//a move that is known to be worse than the best one the search found
            }
            int visits = child.getData().getNumVisits();
            //a child's score is from the opponent's point of view, so the one we like best is the one they like least.
            double score = (visits > 0) ? (-child.getData().getTotalScore() / visits) : Double.NEGATIVE_INFINITY;
            if ((visits > bestVisits) || ((visits == bestVisits) && (score > bestScore))) {
                bestAction = child.getData().getActionTaken();
                bestVisits = visits;
                bestScore = score;
            }

        }

        return bestAction;
    }

    @Override
    public String toString() {
        return getNodeString(tree.getRoot(), 0, new DecimalFormat("#.#"));
    }

    // recursive method to get string representation of tree
    private static String getNodeString(GenericTreeNode<NodeData> node, int depth, DecimalFormat format) {
        StringBuilder builder = new StringBuilder();
        // add stuff for this node.

        if (depth > 0) {
            builder.repeat(' ', (depth - 1) * 4);
            builder.append("|---");
        }
        builder.append("Node{t=").append(node.getData().getTotalScore()).append(",n=")
                .append(node.getData().getNumVisits()).append(",v=")
                .append(format.format(node.getData().getTotalScore() / node.getData().getNumVisits())).append(",c=")
                .append(node.getNumberOfChildren()).append(",").append(node.getData().getActionTaken()).append("}\n");
        for (GenericTreeNode<NodeData> child : node.getChildren()) {
            if (child.getData().getNumVisits() > 0) {
                // builder.repeat(' ', depth * 4).append("|\n");
                builder.append(getNodeString(child, depth + 1, format));
            }

        }
        return builder.toString();

    }

    public void displayDialog() {
        DecimalFormat format = new DecimalFormat("#.#");
        Dialog<String> dialog = new Dialog<>();
        TreeView<String> treeView = new TreeView<>();
        TreeItem<String> rootItem = new TreeItem<>();
        rootItem.setValue(tree.getRoot().getData().getTreeString(format, tree.getRoot().getNumberOfChildren()));
        treeView.setRoot(rootItem);
        for (GenericTreeNode<NodeData> child : tree.getRoot().getChildren()) {
            addNode(treeView.getRoot(), child, format);
        }
        dialog.getDialogPane().setContent(treeView);
        dialog.setResizable(true);
        dialog.getDialogPane().getButtonTypes().addAll(ButtonType.OK, ButtonType.CANCEL);
        dialog.showAndWait();

    }

    private void addNode(TreeItem<String> parent, GenericTreeNode<NodeData> child, DecimalFormat format) {
        TreeItem<String> newItem = new TreeItem<>(child.getData().getTreeString(format, child.getNumberOfChildren()));
        parent.getChildren().add(newItem);
        for (GenericTreeNode<NodeData> grandChild : child.getChildren()) {
            if (grandChild.getData().getNumVisits() > 0) {
                addNode(newItem, grandChild, format);
            }

        }
    }

    /**
     * stops the search early and plays whatever the best move is right now.
     */
    public void forcePlay() {
        searching = false;
        workers.forEach(Thread::interrupt);
    }

    /**
     * @return roughly how many iterations the last search managed
     */
    public long getCompletedTasks() {
        return completedIterations.get();
    }

    public synchronized long getChildCreationRaceConditions() {
        return childCreationRaceConditions;
    }

    public synchronized long getPositionsSearched() {
        return positionsSearched;
    }

    private synchronized void setMaxDepth(int depth) {
        if (depth > maxDepth) {
            maxDepth = depth;
        }
    }

    private synchronized void incrementPositionsSearched() {
        positionsSearched++;
    }

    private synchronized void incrementChildCreationRaceConditions() {
        childCreationRaceConditions++;
    }

    private synchronized void recordTraversalStats(long time) {
        traversalTimeSum += time;
        traversalCount++;
    }

    public enum EndCondition {
        TIME,
        ITERATIONS
    }
}
