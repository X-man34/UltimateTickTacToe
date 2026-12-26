"""Small tests of route targets and exported affine maps. No fitting or game generation."""

import numpy as np
import torch
from torch.nn import functional as F

import route_model as model
from train_route import played_targets


def test_played_moves_only_replace_eligible_training_rows():
    # Only occupancy transitions matter. Pairing the last row of a game with
    # the first of another would invent an extra move and could leak validation data.
    cells = np.zeros((14, 81, 4), np.float32)
    cells[:, :, 3] = 1
    for i in range(14):
        cells[i, i:, 2] = 1
    p = np.zeros((14, 81), np.float32)
    p[:, 80] = 1
    q = np.array([1] * 8 + [0, 1, -1, 0.4, 1, 0])
    ids = np.array([1] * 13 + [2])

    targets = played_targets(cells, p, q, ids, ids == 1, 0.75)
    expected = p.copy()
    expected[[8, 9], [8, 9]] = 0.75
    expected[[8, 9], 80] = 0.25
    np.testing.assert_equal(targets, expected)
    np.testing.assert_equal(played_targets(cells, p, q, ids, ids == 2, 1), p)
    assert np.all(p[:, 80] == 1)


@torch.no_grad()
def test_batch_norm_and_input_scaling_fold_into_exported_graph():
    torch.manual_seed(42)
    graph = model.GraphPolicy([32, 16], 2, 8, 16).eval()
    # Use non-identity statistics so applying the shift more than once cannot pass.
    for layer in graph.modules():
        if isinstance(layer, model.BatchNorm):
            layer.running_mean.uniform_(-1, 1)
            layer.running_var.uniform_(0.3, 2)
            layer.bias.uniform_(-1, 1)
    raw = [torch.rand(9, model.MOVE), torch.rand(1, 9, model.NODE), torch.rand(1, 9, 9, model.EDGE)]
    stats = [(torch.rand(t.size(-1)), torch.rand(t.size(-1)) + 0.5) for t in raw]
    x = [(t - mean) / std for t, (mean, std) in zip(raw, stats)]
    cell = torch.arange(9) * 9 + torch.arange(8, -1, -1)
    expected, _ = graph(*x, torch.zeros_like(cell), cell)

    layers = iter(graph.export(stats))
    moves, nodes, edges = raw
    h = nodes
    for _ in graph.steps:
        src, dst = F.linear(h, *next(layers)).chunk(2, -1)
        m = F.relu(F.linear(edges, *next(layers)) + src.unsqueeze(2) + dst.unsqueeze(1))
        pooled = torch.cat([h, m.mean(2), m.amax(2), m.mean(1)], -1)
        h = torch.cat([nodes, F.relu(F.linear(pooled, *next(layers)))], -1)
    src, dst = F.linear(h, *next(layers)).chunk(2, -1)
    first = F.relu(F.linear(moves, *next(layers)) + src[0, cell // 9] + dst[0, cell % 9])
    second = F.relu(F.linear(first, *next(layers)))
    actual = F.linear(second, *next(layers)).squeeze(-1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
