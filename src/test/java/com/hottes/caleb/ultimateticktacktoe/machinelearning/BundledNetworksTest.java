package com.hottes.caleb.ultimateticktacktoe.machinelearning;

import com.hottes.caleb.ultimateticktacktoe.BoardState;
import com.hottes.caleb.ultimateticktacktoe.gameindependant.MCTSEvaluator;
import org.json.JSONArray;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BundledNetworksTest {

    @Test
    void bobIsListedAsAPolicyOnlyOpponent() {
        List<BundledNetworks.Entry> networks = BundledNetworks.list();
        BundledNetworks.Entry bob = networks.stream().filter(e -> e.name().equals("bob")).findFirst().orElseThrow();
        assertTrue(bob.configuration().policyNetwork().isPresent(), "bob guides the search with a policy network");
        assertTrue(bob.configuration().valueNetwork().isEmpty(), "bob has no value network");
    }

    @Test
    void frankIsListedAsAPolicyOnlyOpponentAfterBob() {
        List<BundledNetworks.Entry> networks = BundledNetworks.list();
        assertEquals(List.of("bob", "frank"), networks.stream().map(BundledNetworks.Entry::name).toList());
        BundledNetworks.Entry frank = networks.get(1);
        assertTrue(frank.configuration().policyNetwork().isPresent(), "frank guides the search with a policy network");
        assertTrue(frank.configuration().valueNetwork().isEmpty(), "frank has no value network");
        assertEquals(10, frank.configuration().computeTime(), "frank thinks as long as bob and HARD");
    }

    /**
     * the menu only shows entries that load, so a typo in the index or a missing zip would make a network vanish from
     * the game without anyone noticing. Every line of the index must therefore produce an entry.
     */
    @Test
    void everyNetworkInTheIndexLoads() throws IOException {
        JSONArray index;
        try (InputStream in = BundledNetworks.class.getResourceAsStream("/com/hottes/caleb/ultimateticktacktoe/networks/networks.json")) {
            index = new JSONArray(new String(in.readAllBytes()));
        }
        assertEquals(index.length(), BundledNetworks.list().size());
    }

    @Test
    void aBundledNetworkCanSearch() {
        BundledNetworks.Entry bob = BundledNetworks.list().get(0);
        MCTSEvaluator evaluator = new MCTSEvaluator(new BoardState(3), bob.configuration());
        assertEquals(java.util.List.of(), evaluator.getNetworkFailures());
    }
}
