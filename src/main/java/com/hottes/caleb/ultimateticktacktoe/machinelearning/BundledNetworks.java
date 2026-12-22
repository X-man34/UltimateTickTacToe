package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.gameindependant.EvaluatorConfiguration;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;

/**
 * The networks that ship inside the application, so the game can offer them as opponents.
 * <p>
 * They are listed in {@code networks/networks.json} next to the resources: an array of {@code {name, file, description}}
 * where {@code file} is an evaluator zip in the same folder (as written by {@code tools/train/train.py}, which also carries
 * the search settings the opponent plays with). To add an opponent, drop its zip into that folder and add a line to the
 * index. An entry that cannot be loaded is reported on stderr and left out, so one bad file cannot take the menu down.
 */
public final class BundledNetworks {

    private static final String FOLDER = "/com/hottes/caleb/ultimateticktacktoe/networks/";

    private BundledNetworks() {
    }

    /**
     * a network opponent.
     *
     * @param name          what the player picks in the menu
     * @param description   a sentence about it
     * @param configuration the engine settings, networks included
     */
    public record Entry(String name, String description, EvaluatorConfiguration configuration) {
        @Override
        public String toString() {
            return name;
        }
    }

    /**
     * @return every network that ships with the game and loads, in the order of the index
     */
    public static List<Entry> list() {
        List<Entry> entries = new ArrayList<>();
        JSONArray index;
        try (InputStream in = BundledNetworks.class.getResourceAsStream(FOLDER + "networks.json")) {
            if (in == null) {
                return entries;
            }
            index = new JSONArray(new String(in.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8));
        } catch (IOException | RuntimeException e) {
            System.err.println("Could not read the list of bundled networks: " + e);
            return entries;
        }
        for (int i = 0; i < index.length(); i++) {
            JSONObject item = index.getJSONObject(i);
            String name = item.optString("name", "");
            String file = item.optString("file", "");
            try (InputStream zip = BundledNetworks.class.getResourceAsStream(FOLDER + file)) {
                if (name.isBlank() || zip == null) {
                    throw new IOException("entry " + i + " needs a name and an existing file");
                }
                entries.add(new Entry(name, item.optString("description", ""), EvaluatorConfiguration.getInstance(zip)));
            } catch (IOException | RuntimeException e) {
                System.err.println("Skipping bundled network '" + name + "' (" + file + "): " + e);
            }
        }
        return entries;
    }
}
