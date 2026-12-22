package com.hottes.caleb.ultimateticktacktoe.gameindependant.mcts;

import com.hottes.caleb.ultimateticktacktoe.gameindependant.GameAction;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * How a deliberately weakened bot picks its move, from what the search found about each of the moves it could play.
 * <p>
 * The slider runs from 0 (always the best move, this class is not consulted) to 100. It combines three things:
 * <ol>
 *   <li><b>Sampling.</b> Instead of the most visited move the bot draws one with probability proportional to
 *       {@code exp(value / T)}, so it usually still plays well and when it does not it plays a plausible second or third
 *       choice rather than a random one. {@code T} grows with the slider.</li>
 *   <li><b>A margin.</b> Only moves whose value is within a margin of the best one can be drawn, and the margin grows
 *       with the slider. So it can only make mistakes of a limited size, and a good move is never given up for a
 *       terrible one by bad luck. Moves the search hardly looked at are not eligible: their value is guesswork.</li>
 *   <li><b>Tactical awareness.</b> Up to {@link #GUARD_LIMIT} on the slider the bot always plays a win it has proven and
 *       never plays a move it has proven to lose (which includes walking into a win in one for the opponent) as long as
 *       there is another move. Above that the guard goes and the bot starts to throw in plain random moves, more of
 *       them the higher the slider.</li>
 * </ol>
 * The constants are guesses that have not been calibrated against actual playing strength, see TODO.md.
 */
public final class Stupidity {

    /**
     * above this slider position (0 to 1) the bot no longer takes proven wins and avoids proven losses.
     */
    public static final double GUARD_LIMIT = 0.75;
    /**
     * the largest margin, in value (-1 to 1), a move can be worse than the best one and still be played. At the top of the slider.
     */
    public static final double MAX_MARGIN = 0.5;
    /**
     * the temperature of the sampling at the bottom and the top of the slider.
     */
    public static final double MIN_TEMPERATURE = 0.02;
    public static final double MAX_TEMPERATURE = 0.52;
    /**
     * the chance of a completely random move at the very top of the slider (it rises from 0 at {@link #GUARD_LIMIT}).
     */
    public static final double MAX_RANDOM_MOVE_CHANCE = 0.6;
    /**
     * a move needs at least this share of the visits of the most visited move to be eligible.
     */
    public static final double MIN_VISIT_SHARE = 0.05;

    private Stupidity() {
    }

    /**
     * what the search knows about one of the moves.
     *
     * @param action     the move
     * @param visits     how many times the search tried it
     * @param value      how good it is for the player making it, -1 to 1
     * @param provenWin  the search has proven that this move wins
     * @param provenLoss the search has proven that this move loses
     */
    public record MoveStat(GameAction action, int visits, double value, boolean provenWin, boolean provenLoss) {
    }

    /**
     * @param moves     what the search found, one entry per legal move
     * @param stupidity the slider, 0 to 100
     * @param random    where the luck comes from
     * @return the move to play, or null if there is nothing to choose from
     */
    public static GameAction choose(List<MoveStat> moves, int stupidity, Random random) {
        if (moves.isEmpty()) {
            return null;
        }
        double s = Math.max(0, Math.min(100, stupidity)) / 100.0;
        if (s > GUARD_LIMIT) {
            double randomChance = (s - GUARD_LIMIT) / (1 - GUARD_LIMIT) * MAX_RANDOM_MOVE_CHANCE;
            if (random.nextDouble() < randomChance) {
                return moves.get(random.nextInt(moves.size())).action();
            }
        } else {
            MoveStat win = null;
            for (MoveStat move : moves) {
                if (move.provenWin() && ((win == null) || (move.visits() > win.visits()))) {
                    win = move;
                }
            }
            if (win != null) {
                return win.action();
            }
        }

        List<MoveStat> candidates = new ArrayList<>();
        for (MoveStat move : moves) {
            if ((s > GUARD_LIMIT) || !move.provenLoss()) {
                candidates.add(move);
            }
        }
        if (candidates.isEmpty()) {
            candidates = moves;//every move loses, so none is worse than another to avoid
        }
        double bestValue = Double.NEGATIVE_INFINITY;
        int mostVisits = 0;
        for (MoveStat move : candidates) {
            bestValue = Math.max(bestValue, move.value());
            mostVisits = Math.max(mostVisits, move.visits());
        }
        double margin = s * MAX_MARGIN;
        double temperature = MIN_TEMPERATURE + s * (MAX_TEMPERATURE - MIN_TEMPERATURE);
        List<MoveStat> eligible = new ArrayList<>();
        List<Double> weights = new ArrayList<>();
        double total = 0;
        for (MoveStat move : candidates) {
            boolean seenEnough = move.visits() >= Math.max(1, MIN_VISIT_SHARE * mostVisits) || move.provenWin();
            if (seenEnough && (move.value() >= bestValue - margin)) {
                double weight = Math.exp((move.value() - bestValue) / temperature);
                eligible.add(move);
                weights.add(weight);
                total += weight;
            }
        }
        if (eligible.isEmpty()) {
            return null;//nothing qualifies, let the caller play its normal best move
        }
        double target = random.nextDouble() * total;
        for (int i = 0; i < eligible.size(); i++) {
            target -= weights.get(i);
            if (target <= 0) {
                return eligible.get(i).action();
            }
        }
        return eligible.getLast().action();
    }
}
