package com.hottes.caleb.ultimateticktacktoe.gameindependant.mcts;

import com.hottes.caleb.ultimateticktacktoe.gameindependant.GameAction;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.GameState;

import java.text.DecimalFormat;
import java.util.BitSet;

/**
 * The statistics monte carlo tree search keeps for a single node of the search tree.
 * <p>
 * The score stored here is always from the point of view of the player who is <b>to move in this node</b>. That makes
 * back propagation a plain negamax: the same rollout result is added with alternating signs as it travels up the tree,
 * and a parent picking between its children has to negate the child's average score (see
 * {@link com.hottes.caleb.ultimateticktacktoe.gameindependant.MCTSEvaluator#getUCB1}).
 * <p>
 * Every mutation of the statistics is synchronized on this object and the fields are volatile, so several search
 * threads can share a node without losing updates. Reads outside of the lock may be very slightly stale, which is
 * fine for a bandit formula but lost updates are not, since they corrupt the visit counts the final move is picked
 * from.
 * <p>
 * The class also tracks a <i>virtual loss</i>. While a thread is busy evaluating a node, every node on the path to it
 * is given a pretend lost playout. That makes the path look bad to the other threads so they spread out over the tree
 * instead of all piling onto the same branch, and it is removed again during back propagation.
 */
public class NodeData {

    protected final GameAction actionTaken;
    protected final String hash;
    protected final BitSet bitSet;
    private final GameState gameState;
    protected volatile int numVisits;
    protected volatile double totalScore;
    private volatile int virtualLosses;
    /**
     * the prior probability a policy network assigned to the move leading into this node, or a negative number when
     * no policy network was used.
     */
    private volatile double prior = -1;
    /**
     * cache of the static evaluation of this state, evaluating is not free and the answer never changes.
     */
    private volatile double cachedEvaluation = Double.NaN;
    /**
     * the game theoretic value of this node, from the point of view of the player to move in it, once the search has
     * actually proved it (1 won, 0 drawn, -1 lost). {@link Double#NaN} while it is still just an estimate.
     */
    private volatile double provenScore = Double.NaN;

    public NodeData(int numVisits, double totalScore, GameState state, GameAction action) {
        this.gameState = state;
        this.numVisits = numVisits;
        this.totalScore = totalScore;
        this.actionTaken = action;
        hash = null;
        bitSet = null;
    }

    protected NodeData(int numVisits, double totalScore, GameAction action, String hash) {
        this.gameState = null;
        this.numVisits = numVisits;
        this.totalScore = totalScore;
        this.actionTaken = action;
        this.hash = hash;
        bitSet = null;
    }

    protected NodeData(int numVisits, double totalScore, GameAction action, BitSet data) {
        this.gameState = null;
        this.numVisits = numVisits;
        this.totalScore = totalScore;
        this.actionTaken = action;
        this.hash = null;
        bitSet = data;
    }

    public int getNumVisits() {
        return numVisits;
    }

    public void incrementNumVisits() {
        recordResult(0);
    }

    public double getTotalScore() {
        return totalScore;
    }

    public void changeTotalScore(double delta) {
        synchronized (this) {
            totalScore += delta;
        }
    }

    /**
     * books one finished playout against this node and releases the virtual loss that was taken for it.
     *
     * @param score the result of the playout from the point of view of the player to move in this node
     */
    public synchronized void recordResult(double score) {
        numVisits++;
        totalScore += score;
        if (virtualLosses > 0) {
            virtualLosses--;
        }
    }

    /**
     * marks this node as being worked on, pretending the player to move here lost a playout.
     */
    public synchronized void addVirtualLoss() {
        virtualLosses++;
    }

    /**
     * releases a virtual loss without booking a result, used when an iteration is abandoned part way through.
     */
    public synchronized void removeVirtualLoss() {
        if (virtualLosses > 0) {
            virtualLosses--;
        }
    }

    /**
     * @return the visit count including the playouts other threads are still busy with
     */
    public int getEffectiveVisits() {
        return numVisits + virtualLosses;
    }

    /**
     * a virtual loss is a loss for the player to move in this node, and this score is kept from that player's point of
     * view, so each of them counts as +1... a win for the opponent. That is what makes the node unattractive to the
     * parent, which negates this value.
     *
     * @return the total score including the pessimistic guesses for the playouts still in flight
     */
    public double getEffectiveScore() {
        return totalScore + virtualLosses;
    }

    public double getPrior() {
        return prior;
    }

    public void setPrior(double prior) {
        this.prior = prior;
    }

    /**
     * @return the static evaluation of this node's state, computed at most once
     */
    public double getCachedEvaluation() {
        return getCachedEvaluation(null);
    }

    /**
     * @param state the state of this node if the caller already has it, rebuilding it from the stored bit set is not
     *              free. May be null.
     * @return the static evaluation of this node's state, computed at most once
     */
    public double getCachedEvaluation(GameState state) {
        double evaluation = cachedEvaluation;
        if (Double.isNaN(evaluation)) {
            evaluation = ((state == null) ? getGameState() : state).getEvaluation();
            cachedEvaluation = evaluation;
        }
        return evaluation;
    }

    /**
     * lets a caller that has just built the state hand in its evaluation, saving this node from rebuilding the state
     * from its bit set later on just to evaluate it again.
     *
     * @param evaluation the static evaluation of this node's state
     */
    public void setCachedEvaluation(double evaluation) {
        this.cachedEvaluation = evaluation;
    }

    /**
     * @return true if the outcome of this node is settled and no amount of further searching can change it
     */
    public boolean isProven() {
        return !Double.isNaN(provenScore);
    }

    /**
     * @return the proved value of this node from the point of view of the player to move in it, or NaN if unknown
     */
    public double getProvenScore() {
        return provenScore;
    }

    public void setProvenScore(double provenScore) {
        this.provenScore = provenScore;
    }

    public GameState getGameState() {
        return gameState;
    }


    public GameAction getActionTaken() {
        return actionTaken;
    }


    @Override
    public String toString() {
        return "Node{" + "numVisits=" + numVisits + ", totalScore=" + totalScore + gameState.toString() +
                "actionTaken=" + actionTaken + '}';
    }

    public String getTreeString(DecimalFormat format, int numChildren) {
        return "Node{n=" + numVisits + ",t=" + totalScore + ",v=" + format.format(totalScore / numVisits) + ",c=" + numChildren + "," + actionTaken + " , is player: " + (getGameState().isPlayerOneTurn() ? " 1" : "-1") + " turn}";
    }
}
