package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.EvaluatorConfiguration;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.MCTSEvaluator;
import com.hottes.caleb.ultimateticktacktoe.machinelearning.simulation.StateDatum;
import com.hottes.caleb.ultimateticktacktoe.ui.GameController;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class ValueNetworkTrainerTest {

    @Test
    void getBoardTensor() {
        BoardState testState = GameController.getTestState();
        MCTSEvaluator evaluator = new MCTSEvaluator(testState, new EvaluatorConfiguration(2, 1000, 1, 1, 0, false, false, Optional.empty(), Optional.empty()));
        evaluator.dispalyDialogAfterSearch = false;
        evaluator.log = false;
        evaluator.preformSearch();
        StateDatum datum = new StateDatum(testState, evaluator.tree.getRoot(), true, 3);
        double[][][][] testTensor = ValueNetworkTrainer.getBoardTensor(datum.valueNetworkInput);
        double[][][] xChannel = new double[][][]{
                //maj row 0
                    {{1,1,1},//col 0
                     {0,0,0},
                     {0,0,0}},

                    {{1,1,1},//col 1
                    {0,0,0},
                    {0,0,0}},

                    {{0,0,0},//col2
                    {0,0,0},
                    {0,1,1}},

                    {{1,1,1},//col 0
                    {0,0,0},
                    {0,0,0}},
            //maj row 1
                    {{0,0,0},//col 1
                    {0,0,0},
                    {0,0,0}},

                    {{0,0,0},//col 2
                    {0,0,0},
                    {1,1,0}},
                //maj row 2
                    {{0,1,0},//col 0
                     {0,1,0},
                     {0,0,0}},

                    {{0,0,0},//col 1
                     {0,0,0},
                     {0,0,0}},

                    {{0,0,0},//col 2
                     {0,0,0},
                     {0,0,0}}
                };


        double[][][] oChannel = new double[][][]{
                //maj row 0
                        {{0,0,0},//col 0
                                {0,0,0},
                                {0,0,0}},

                        {{0,0,0},//col 1
                                {0,0,0},
                                {0,0,0}},

                        {{1,0,1},//col2
                                {1,0,1},
                                {0,0,0}},
                //maj row 1
                        {{0,0,0},//col 0
                                {0,0,0},
                                {0,0,0}},

                        {{1,1,1},//col 1
                                {0,0,0},
                                {0,0,0}},

                        {{0,0,0},//col 2
                                {0,0,0},
                                {0,0,0}},
                //maj row 2
                        {{0,0,0},//col 0
                                {0,0,0},
                                {0,0,0}},

                        {{0,0,0},//col 1
                                {0,0,0},
                                {0,0,0}},

                        {{0,0,0},//col 2
                                {0,0,0},
                                {0,0,0}}
        };


        double[][][] emptyChannel = new double[][][]{
                //maj row 0
                        {{0,0,0},//col 0
                                {1,1,1},
                                {1,1,1}},

                        {{0,0,0},//col 1
                                {1,1,1},
                                {1,1,1}},

                        {{0,1,0},//col2
                                {0,1,0},
                                {1,0,0}},
                //maj row 1
                        {{0,0,0},//col 0
                                {1,1,1},
                                {1,1,1}},

                        {{0,0,0},//col 1
                                {1,1,1},
                                {1,1,1}},

                        {{1,1,1},//col 2
                                {1,1,1},
                                {0,0,1}},
                //maj row 2
                        {{1,0,1},//col 0
                                {1,0,1},
                                {1,1,1}},

                        {{1,1,1},//col 1
                                {1,1,1},
                                {1,1,1}},

                        {{1,1,1},//col 2
                                {1,1,1},
                                {1,1,1}}
        };

        double[][][] activityChannel = new double[][][]{
                //maj row 0
                        {{0,0,0},//col 0
                                {0,0,0},
                                {0,0,0}},

                        {{0,0,0},//col 1
                                {0,0,0},
                                {0,0,0}},

                        {{0,0,0},//col 2
                                {0,0,0},
                                {0,0,0}},
                //maj row 1
                        {{0,0,0},//col 0
                                {0,0,0},
                                {0,0,0}},

                        {{0,0,0},//col 1
                                {0,0,0},
                                {0,0,0}},

                        {{1,1,1},//col 2
                                {1,1,1},
                                {1,1,1}},
                //maj row 2
                        {{0,0,0},//col 0
                                {0,0,0},
                                {0,0,0}},

                        {{0,0,0},//col 1
                                {0,0,0},
                                {0,0,0}},

                        {{0,0,0},//col 2
                                {0,0,0},
                                {0,0,0}}
        };

        //the channel is the last index of the tensor, not the first: the network is configured with the NDHWC data
        //format (see ValueNetworkTrainer), so a data point is indexed [major board, minor row, minor col, channel].
        //The expectations above are written out channel by channel because that is readable, so line them up here
        //rather than comparing a [channel][board][row][col] array against a [board][row][col][channel] one.
        double[][][][] expectedChannels = new double[][][][]{xChannel, oChannel, emptyChannel, activityChannel};
        String[] channelNames = new String[]{"X", "O", "Emptyness", "Activity"};
        int boardSize = 3;
        for (int channel = 0; channel < expectedChannels.length; channel++) {
            for (int board = 0; board < boardSize * boardSize; board++) {
                for (int minorRow = 0; minorRow < boardSize; minorRow++) {
                    for (int minorCol = 0; minorCol < boardSize; minorCol++) {
                        assertEquals(expectedChannels[channel][board][minorRow][minorCol],
                                testTensor[board][minorRow][minorCol][channel],
                                channelNames[channel] + " channel wrong for major board " + board + ", minor square ("
                                        + minorRow + ", " + minorCol + "). Whole tensor:\n"
                                        + Arrays.deepToString(testTensor));
                    }
                }
            }
        }

    }
}