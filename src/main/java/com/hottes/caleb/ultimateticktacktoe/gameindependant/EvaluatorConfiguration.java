package com.hottes.caleb.ultimateticktacktoe.gameindependant;

import com.hottes.caleb.ultimateticktacktoe.machinelearning.FastNetwork;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.*;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Optional;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

public record EvaluatorConfiguration(double cValue, long maxRolloutDepth, int computeTime, int threads, int stupidity,
                                     boolean allowForcePlay, boolean maxMyCPU, Optional<FastNetwork> valueNetwork, Optional<FastNetwork> policyNetwork) {

    private static final String EVALUATOR_CONFIG_NAME = "evaluatorConfig.json";
    private static final String VALUE_NETWORK_NAME = "value";
    private static final String POLICY_NETWORK_NAME = "policy";
    @Override
    public String toString() {
        return "EvaluatorConfiguration{" +
                "cValue=" + cValue +
                ", maxRolloutDepth=" + maxRolloutDepth +
                ", computeTime=" + computeTime +
                ", threads=" + threads +
                ", stupidity=" + stupidity +
                ", allowForcePlay=" + allowForcePlay +
                ", maxMyCPU=" + maxMyCPU +
                ", valueNetwork=" + (valueNetwork.isPresent() ? "present" : "not present") +
                ", policyNetwork=" + (policyNetwork.isPresent() ? "present" : "not present") +
                '}';
    }

    /**
     * Save the data nessacary to reconstruct this evaluator into a zip file.
     * The zip file will have in it a json file which is used to deserialize the evaluator object as well as any saved models necessary
     * @param filepath the file of where the evaluator should be saved
     */
    public void saveEvaluator(String filepath) {
        //every call works in a directory of its own: a shared one is cleared by whichever call finishes first, which
        //breaks any other save or load that is running at the same time.
        File tempDirectory = null;
        try {
            tempDirectory = java.nio.file.Files.createTempDirectory("ultimateTickTackToe").toFile();
            final String TEMP_DIR = tempDirectory.getAbsolutePath() + File.separator;
            JSONObject output = new JSONObject();
            output.put("UCB_C", cValue);
            output.put("MaxRolloutDepth", maxRolloutDepth);
            output.put("ComputeTime", computeTime);
            output.put("Threads", threads);
            output.put("Stupidity", stupidity);
            output.put("AllowForcePlay", allowForcePlay);
            output.put("MaxTheCPU", maxMyCPU);
            JSONArray neuralNets = new JSONArray();
            ArrayList<File> filesToZip = new ArrayList<>();
            if (valueNetwork.isPresent()) {
                File valueNetworkFile = new File(TEMP_DIR + VALUE_NETWORK_NAME + ".uttn");
                try (OutputStream out = new FileOutputStream(valueNetworkFile)) {
                    valueNetwork.get().write(out);
                }
                filesToZip.add(valueNetworkFile);
                neuralNets.put(VALUE_NETWORK_NAME);
            }
            if (policyNetwork.isPresent()) {
                File policyNetworkFile = new File(TEMP_DIR + POLICY_NETWORK_NAME + ".uttn");
                try (OutputStream out = new FileOutputStream(policyNetworkFile)) {
                    policyNetwork.get().write(out);
                }
                filesToZip.add(policyNetworkFile);
                neuralNets.put(POLICY_NETWORK_NAME);
            }
            //could also save the policy network when thats made.

            output.put("NeuralNets", neuralNets);
            String jsonConfigFileTempOut = TEMP_DIR + EVALUATOR_CONFIG_NAME;
            PrintStream jsonOut = new PrintStream(jsonConfigFileTempOut);
            jsonOut.println(output.toString(5));
            jsonOut.close();
            filesToZip.add(new File(jsonConfigFileTempOut));

            ZipOutputStream zipOut = new ZipOutputStream(new FileOutputStream(filepath));


            for (File fileToZip : filesToZip) {
                FileInputStream fis = new FileInputStream(fileToZip);
                ZipEntry zipEntry = new ZipEntry(fileToZip.getName());
                zipOut.putNextEntry(zipEntry);

                byte[] bytes = new byte[1024];
                int length;
                while((length = fis.read(bytes)) >= 0) {
                    zipOut.write(bytes, 0, length);
                }
                fis.close();
            }

            zipOut.close();

        } catch (IOException e) {
            throw new java.io.UncheckedIOException("Could not save the evaluator to " + filepath, e);
        } finally {
            deleteTempDir(tempDirectory);
        }


    }

    /**
     * removes the scratch directory this class unpacks into. A directory has to be empty before it can be deleted,
     * which the old single delete call quietly ignored, leaving the files behind for the next load to pick up.
     */
    private static void deleteTempDir(File tempDir) {
        if (tempDir == null) {
            return;
        }
        File[] leftOvers = tempDir.listFiles();
        if (leftOvers != null) {
            for (File leftOver : leftOvers) {
                leftOver.delete();
            }
        }
        tempDir.delete();
    }

    private static FastNetwork readNetwork(String path) throws IOException {
        File file = new File(path);
        if (!file.isFile()) {
            throw new IOException("This evaluator file has no " + file.getName() + ". Evaluators saved with the old DL4J "
                    + "networks (network zips inside) are obsolete and cannot be loaded, retrain with tools/train.");
        }
        try (InputStream in = new BufferedInputStream(new FileInputStream(file))) {
            return FastNetwork.read(in);
        }
    }

    /**
     * loads an evaluator from a stream, for evaluators that live inside the application's resources and so are not files.
     */
    public static EvaluatorConfiguration getInstance(InputStream saveZip) throws IOException {
        File copy = java.nio.file.Files.createTempFile("ultimateTickTackToe", ".zip").toFile();
        try {
            java.nio.file.Files.copy(saveZip, copy.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            return getInstance(copy);
        } finally {
            copy.delete();
        }
    }

    public static EvaluatorConfiguration getInstance(File saveZipFile) throws IOException {
        File tempDirectory = java.nio.file.Files.createTempDirectory("ultimateTickTackToe").toFile();
        try {
            return getInstance(saveZipFile, tempDirectory);
        } finally {
            deleteTempDir(tempDirectory);
        }
    }

    private static EvaluatorConfiguration getInstance(File saveZipFile, File tempDirectory) throws IOException {
        final String TEMP_DIR = tempDirectory.getAbsolutePath() + File.separator;
        //unzip the file
        ZipInputStream zipInputStream = new ZipInputStream(new FileInputStream(saveZipFile));
        ZipEntry zipEntry;
        while ((zipEntry = zipInputStream.getNextEntry()) != null) {
            File newFile = new File(TEMP_DIR, zipEntry.getName());
            if (!newFile.getCanonicalPath().startsWith(tempDirectory.getCanonicalPath() + File.separator)) {
                throw new IOException("Refusing to unpack " + zipEntry.getName() + " outside of the scratch directory");
            }

            // Create directories for subdirectories in zip
            if (zipEntry.isDirectory()) {
                newFile.mkdirs();
            } else {
                // Make sure the parent directory exists
                new File(newFile.getParent()).mkdirs();

                try (FileOutputStream fos = new FileOutputStream(newFile)) {
                    int len;
                    byte[] buffer = new byte[1024];
                    while ((len = zipInputStream.read(buffer)) > 0) {
                        fos.write(buffer, 0, len);
                    }
                }
            }
            zipInputStream.closeEntry();



        }
        //read the json and create the evaluator config
        FileInputStream jsonIN = new FileInputStream(TEMP_DIR + EVALUATOR_CONFIG_NAME);
        JSONObject jsonObject = new JSONObject(new String(jsonIN.readAllBytes()));
        jsonIN.close();
        JSONArray neuralNets = jsonObject.optJSONArray("NeuralNets", new JSONArray());
        Optional<FastNetwork> valueNetwork = Optional.empty();
        Optional<FastNetwork> policyNetwork = Optional.empty();
        //try and load any neural networks that were specified
        for (int i = 0; i < neuralNets.length(); i++) {
            String networkName = neuralNets.getString(i);

            //arrow labels, the old colon labels fell through, so loading a config that only had a value network in
            //it also loaded that same value network as the policy network.
            switch (networkName) {
                case VALUE_NETWORK_NAME ->
                        valueNetwork = Optional.of(readNetwork(TEMP_DIR + networkName + ".uttn"));
                case POLICY_NETWORK_NAME ->
                        policyNetwork = Optional.of(readNetwork(TEMP_DIR + networkName + ".uttn"));
                default -> System.out.println("Ignoring unknown neural network in evaluator config: " + networkName);
            }
        }
        zipInputStream.close();

        return new EvaluatorConfiguration(jsonObject.optDouble("UCB_C", 2),
                jsonObject.optInt("MaxRolloutDepth", 1000),
                jsonObject.optInt("ComputeTime", 30),
                jsonObject.optInt("Threads", 2),
                jsonObject.optInt("Stupidity", 0),
                jsonObject.optBoolean("AllowForcePlay", false),
                jsonObject.optBoolean("MaxTheCPU", false),
                valueNetwork,
                policyNetwork);
    }
}
