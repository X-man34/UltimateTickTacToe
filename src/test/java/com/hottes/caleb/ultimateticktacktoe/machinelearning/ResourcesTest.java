package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

class ResourcesTest {

    @Test
    void testGetActionFromFlatIndex() {
        int boardSize = 3;
        for (int majorRow = 0; majorRow < boardSize; majorRow++) {
            for (int minorRow = 0; minorRow < boardSize; minorRow++) {
                for (int majorCol = 0; majorCol < boardSize; majorCol++) {
                    for (int minorCol = 0; minorCol < boardSize; minorCol++) {
                        UltimateTickTacToeGameAction actionHere = new UltimateTickTacToeGameAction(majorRow, majorCol, minorRow, minorCol, 1);
                        UltimateTickTacToeGameAction newAction = Resources.getActionFromFlatIndex(Resources.getIndex(majorRow, majorCol, minorRow, minorCol, boardSize), 1, boardSize);
                        assertEquals(actionHere, newAction, "Game Action at: " + actionHere + " was not brought back from flat index correctly");
                    }
                }
            }
        }
    }

    @Test
    void flatIndexOutsideTheBoardGivesNoAction() {
        assertNull(Resources.getActionFromFlatIndex(-1, 1, 3));
        assertNull(Resources.getActionFromFlatIndex(81, 1, 3));
    }
}
