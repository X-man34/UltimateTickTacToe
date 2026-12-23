package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.GameAction;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The rules as Java plays them, written down so that another implementation (the Rust engine in {@code engine/}) can be
 * checked against them move by move. {@code src/test/resources/golden/rules.json} holds seeded random games and, for every
 * position in them (before each move and the final one):
 * <ul>
 *   <li>{@code toMove}: {@code x} (player one) or {@code o}</li>
 *   <li>{@code result}: {@code -} in progress, {@code x} or {@code o} won, {@code d} drawn</li>
 *   <li>{@code sub}: nine characters, the sub boards in {@link Resources#getIndex} order: {@code .} open, {@code x}/{@code o}
 *       won, {@code d} drawn</li>
 *   <li>{@code active}: the sub boards the player to move may play in, a bit mask (bit = major row * 3 + major column)</li>
 *   <li>{@code legal}: the cells {@link BoardState#getActions()} lists, as cell indices, in Java's order</li>
 *   <li>{@code enc}: the {@link BoardEncoder} output, one hex digit per cell, bit k = channel k</li>
 * </ul>
 * This test fails when the file no longer matches what Java does. Regenerate it with {@code main} (prints the JSON).
 */
class RulesGoldenTest {

    static final long SEED = 20261223L;
    static final int GAMES = 40;
    static final Path FILE = Path.of("src/test/resources/golden/rules.json");

    static String json() {
        Random random = new Random(SEED);
        StringBuilder sb = new StringBuilder("{\"seed\":").append(SEED).append(",\"games\":[\n");
        for (int g = 0; g < GAMES; g++) {
            List<UltimateTickTacToeGameAction> moves = RandomGames.randomGame(random);
            BoardState state = new BoardState(3);
            sb.append("{\"moves\":[");
            for (int i = 0; i < moves.size(); i++) {
                sb.append(i > 0 ? "," : "").append(cell(moves.get(i)));
            }
            sb.append("],\"positions\":[\n");
            for (int ply = 0; ; ply++) {
                sb.append(position(state));
                if (ply == moves.size()) {
                    break;
                }
                state.preformAction(moves.get(ply));
                sb.append(",\n");
            }
            sb.append("\n]}").append(g + 1 < GAMES ? ",\n" : "\n");
        }
        return sb.append("]}\n").toString();
    }

    private static int cell(UltimateTickTacToeGameAction move) {
        return Resources.getIndex(move.getMajorRow(), move.getMajorCol(), move.y, move.x, 3);
    }

    private static String position(BoardState state) {
        StringBuilder sb = new StringBuilder("{\"toMove\":\"").append(state.isPlayerOneTurn() ? "x" : "o");
        sb.append("\",\"result\":\"").append(symbol(state.getEvaluation())).append("\",\"sub\":\"");
        int active = 0;
        for (int major = 0; major < 9; major++) {
            var subBoard = state.getMinorBoardAt(major / 3, major % 3);
            sb.append(subBoard.getEvaluation() == BoardState.Evaluation.IN_PROGRESS.label ? "." : symbol(subBoard.getEvaluation()));
            active |= subBoard.isActive() ? 1 << major : 0;
        }
        sb.append("\",\"active\":").append(active).append(",\"legal\":[");
        List<GameAction> actions = state.getActions();
        for (int i = 0; i < actions.size(); i++) {
            sb.append(i > 0 ? "," : "").append(cell((UltimateTickTacToeGameAction) actions.get(i)));
        }
        sb.append("],\"enc\":\"");
        float[] encoded = BoardEncoder.encode(state);
        for (int c = 0; c < BoardEncoder.CELLS; c++) {
            int digit = 0;
            for (int channel = 0; channel < BoardEncoder.CHANNELS; channel++) {
                digit |= (encoded[c * BoardEncoder.CHANNELS + channel] != 0) ? 1 << channel : 0;
            }
            sb.append(Integer.toHexString(digit));
        }
        return sb.append("\"}").toString();
    }

    private static String symbol(double evaluation) {
        if (evaluation == BoardState.Evaluation.PLAYER_ONE_WIN.label) {
            return "x";
        }
        if (evaluation == BoardState.Evaluation.PLAYER_TWO_WIN.label) {
            return "o";
        }
        return evaluation == BoardState.Evaluation.DRAW.label ? "d" : "-";
    }

    @Test
    void rulesFixtureMatchesJava() throws IOException {
        assertEquals(json(), Files.readString(FILE).replace("\r\n", "\n"));
    }

    public static void main(String[] args) {
        System.out.print(json());
    }
}
