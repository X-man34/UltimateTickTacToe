package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.google.gson.stream.JsonToken;
import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.SubBoardState;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.EvaluatorConfiguration;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.MCTSEvaluator;
import com.hottes.caleb.ultimateticktacktoe.ui.GameController;
import com.hottes.caleb.ultimateticktacktoe.ui.UltimateTickTacToeGameAction;
import com.opencsv.CSVIterator;
import com.opencsv.CSVReader;
import com.opencsv.CSVWriter;
import com.opencsv.exceptions.CsvValidationException;
import javafx.util.Pair;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.api.DataSetPreProcessor;
import org.nd4j.linalg.dataset.api.preprocessor.DataNormalization;
import org.nd4j.linalg.dataset.api.preprocessor.NormalizerMinMaxScaler;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;

import static com.hottes.caleb.ultimateticktacktoe.machinelearning.Resources.getIndex;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class ResourcesTest {

    protected final SubBoardState oneWin = new SubBoardState(new double[][]{
            {1,1,1},
            {0,0,0},
            {0,0,0}},
            false, 3);

    protected final SubBoardState twoWin = new SubBoardState(new double[][]{
            {-1,-1,-1},
            {0,0,0},
            {0,0,0}},
            false, 3);

    protected final SubBoardState empty = new SubBoardState(new double[][]{
            {0,0,0},
            {0,0,0},
            {0,0,0}},
            false, 3);

    protected final SubBoardState inProgress = new SubBoardState(new double[][]{
            {1,-1,1},
            {0,-1,0},
            {1,1,-1}},
            true, 3);

    protected final SubBoardState draw = new SubBoardState(new double[][]{
            {1,-1,1},
            {1,-1,-1},
            {-1,1,1}},
            false, 3);


    @Test
    @Disabled
    void getValueNetworkInputV1_0() {

        BoardState testState = GameController.getTestState();
        //System.out.println(Resources.getValueNetworkInputV1_0(testState));
        try {
            MultiLayerNetwork network = MultiLayerNetwork.load(new File(com.hottes.caleb.ultimateticktacktoe.Resources.class.getResource("valueNetworkV1_0.zip").getPath()), true);
            network.init();
            System.out.println(testState);
            System.out.println(network.output(Resources.getValueNetworkInputV1(testState)).getDouble(0, 0));

        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

    /**
     * renders a handful of board states to images, writes the label file next to them and checks that the iterator
     * reads them back in the shape the policy network expects.
     * <p>
     * This used to point at a directory on one developer's F: drive, so it could only ever fail for everybody else.
     * The test now creates the data it needs in a temporary directory, which also makes it an actual test of
     * {@link Resources#getImageForAI(BoardState, int)} and {@link ImageRegressionDataSetIterator}.
     */
    @Test
    void testGetImageForAI() throws IOException {
        int scaleFactor = 1;
        int numImages = 4;
        int labelSize = 81;
        Path imageDir = Files.createTempDirectory("policyNetworkInputImages");
        try {
            BoardState state = new BoardState(new SubBoardState[][]{
                    {new SubBoardState(oneWin.getStateAsCopy(), false, 3), new SubBoardState(draw.getStateAsCopy(), false, 3), new SubBoardState(empty.getStateAsCopy(), true, 3)},
                    {new SubBoardState(twoWin.getStateAsCopy(), false, 3), new SubBoardState(inProgress.getStateAsCopy(), true, 3), new SubBoardState(empty.getStateAsCopy(), true, 3)},
                    {new SubBoardState(empty.getStateAsCopy(), true, 3), new SubBoardState(empty.getStateAsCopy(), true, 3), new SubBoardState(empty.getStateAsCopy(), true, 3)}},
                    3);
            int imageSize = -1;
            try (CSVWriter labelWriter = new CSVWriter(new FileWriter(new File(imageDir.toFile(), "labels.csv")))) {
                String[] header = new String[labelSize + 1];
                header[0] = "ID";
                for (int column = 1; column <= labelSize; column++) {
                    header[column] = "X" + column;
                }
                labelWriter.writeNext(header);
                for (int image = 0; image < numImages; image++) {
                    BufferedImage rendered = Resources.getImageForAI(state, scaleFactor);
                    imageSize = rendered.getWidth();
                    assertEquals(rendered.getWidth(), rendered.getHeight(), "The rendered board should be square");
                    ImageIO.write(rendered, "PNG", new File(imageDir.toFile(), image + ".png"));
                    String[] row = new String[labelSize + 1];
                    row[0] = String.valueOf(image);
                    for (int column = 1; column <= labelSize; column++) {
                        row[column] = String.valueOf(1.0 / labelSize);
                    }
                    labelWriter.writeNext(row);
                }
            }

            DataSetPreProcessor preProcessor = toPreProcess -> {
                DataNormalization normalizer = new NormalizerMinMaxScaler();
                normalizer.fit(toPreProcess);
                normalizer.transform(toPreProcess);
            };
            ImageRegressionDataSetIterator iter = new ImageRegressionDataSetIterator(imageSize, imageSize, 3,
                    imageDir.toFile(), numImages, "png");
            iter.setPreProcessor(preProcessor);
            DataSet dataset = iter.next(numImages);

            assertArrayEquals(new long[]{numImages, 3, imageSize, imageSize}, dataset.getFeatures().shape(),
                    "Loaded images do not have the shape the network expects");
            assertArrayEquals(new long[]{numImages, labelSize}, dataset.getLabels().shape(),
                    "Loaded labels do not have the shape the network expects");
        } finally {
            File[] leftOvers = imageDir.toFile().listFiles();
            if (leftOvers != null) {
                for (File leftOver : leftOvers) {
                    leftOver.delete();
                }
            }
            imageDir.toFile().delete();
        }

    }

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

}