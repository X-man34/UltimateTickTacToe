"""Shared per-move policy networks and the UTTN v2 exporter.

Only training uses normalization and the optional auxiliary prediction of the
search value. At inference the engine needs affine maps, ReLUs and a softmax.
"""

import struct

import torch
from torch import nn
from torch.nn import functional as F

MOVE, NODE, EDGE = 96, 48, 16


def normalized(x, sample):
    """Use only training rows for statistics. Bound the gain of rare features."""
    std, mean = torch.std_mean(x[sample].float().reshape(-1, x.shape[-1]), dim=0)
    std = std.clamp(min=0.33)
    return (x.float() - mean) / std, (mean, std)


def _fold(bn):
    gain = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
    return gain, bn.bias - gain * bn.running_mean


def _affine(layer, stats=None, bn=None):
    """Fold the input standardization and/or output batch norm into W and b."""
    w, b = layer.weight, layer.bias
    if stats is not None:
        mean, std = stats
        w = w / std
        b = b - w @ mean
    if bn is not None:
        gain, shift = _fold(bn)
        w, b = w * gain[:, None], b * gain + shift
    return w, b


def _pair(node, edge, bn, node_stats, edge_stats):
    # BN is applied to source + destination + edge. Add its shift exactly once.
    gain, shift = _fold(bn)
    w, b = _affine(node, node_stats)
    y, z = _affine(edge, edge_stats)
    return (w * gain.repeat(2)[:, None], b * gain.repeat(2)), (y * gain[:, None], z * gain + shift)


def _extend(stats, width):
    # Appended activations are already in the right units.
    mean, std = stats
    return torch.cat([mean, torch.zeros(width)]), torch.cat([std, torch.ones(width)])


class Scorer(nn.Module):
    """One MLP for all legal moves. The number of input rows varies by position."""

    def __init__(self, hidden):
        super().__init__()
        widths = [MOVE, *hidden, 1]
        self.layers = nn.ModuleList(nn.Linear(i, j) for i, j in zip(widths, widths[1:]))

    def forward(self, moves):
        for layer in self.layers[:-1]:
            moves = F.relu(layer(moves))
        return self.layers[-1](moves).squeeze(-1)

    def export(self, stats):
        return [_affine(layer, stats[0] if i == 0 else None) for i, layer in enumerate(self.layers)]


class BatchNorm(nn.BatchNorm1d):
    def forward(self, x):
        return super().forward(x.reshape(-1, x.size(-1))).reshape_as(x)


class Message(nn.Module):
    def __init__(self, inputs, channels, state):
        super().__init__()
        self.node = nn.Linear(inputs, channels * 2)
        self.edge = nn.Linear(EDGE, channels)
        self.bn = BatchNorm(channels)
        self.combine = nn.Linear(inputs + channels * 3, state)
        self.out = BatchNorm(state)

    def forward(self, nodes, edges):
        src, dst = self.node(nodes).chunk(2, -1)
        m = F.relu(self.bn(self.edge(edges) + src.unsqueeze(2) + dst.unsqueeze(1)))
        # The opponent can choose any reply. Preserve the maximum as well as the means.
        pooled = torch.cat([nodes, m.mean(2), m.amax(2), m.mean(1)], -1)
        return F.relu(self.out(self.combine(pooled)))

    def export(self, node_stats, edge_stats):
        return [
            *_pair(self.node, self.edge, self.bn, node_stats, edge_stats),
            _affine(self.combine, _extend(node_stats, self.bn.num_features * 3), self.out),
        ]


class GraphPolicy(nn.Module):
    """Message passing on the nine boards, followed by a shared move scorer."""

    def __init__(self, hidden, rounds, channels, state):
        super().__init__()
        h, k = hidden
        self.steps = nn.ModuleList(Message(NODE if i == 0 else NODE + state, channels, state) for i in range(rounds))
        self.node = nn.Linear(NODE + state, 2 * h)
        self.action = nn.Linear(MOVE, h)
        self.bn = BatchNorm(h)
        self.dense = nn.Linear(h, k)
        self.hidden = BatchNorm(k)
        self.logit = nn.Linear(k, 1)
        self.aux = nn.Sequential(nn.Linear(state, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, moves, nodes, edges, position, cell):
        x = nodes
        for step in self.steps:
            state = step(x, edges)
            x = torch.cat([nodes, state], -1)
        src, dst = self.node(x).chunk(2, -1)
        h = self.action(moves)
        h = h + src.flatten(0, 1).index_select(0, 9 * position + cell // 9)
        h = h + dst.flatten(0, 1).index_select(0, 9 * position + cell % 9)
        h = F.relu(self.bn(h))
        h = F.relu(self.hidden(self.dense(h)))
        return self.logit(h).squeeze(-1), self.aux(state.mean(1)).squeeze(-1)

    def export(self, stats):
        moves, nodes, edges = stats
        layers = []
        current = nodes
        for step in self.steps:
            layers.extend(step.export(current, edges))
            current = _extend(nodes, step.combine.out_features)
        layers.extend(_pair(self.node, self.action, self.bn, current, moves))
        layers.extend([_affine(self.dense, bn=self.hidden), _affine(self.logit)])
        return layers


@torch.no_grad()
def export(net, stats, scale, path):
    net.eval()
    rounds = len(net.steps) if isinstance(net, GraphPolicy) else 0
    layers = net.export(stats)
    with path.open("wb") as out:
        out.write(struct.pack("<4siifi", b"UTTN", 2, rounds, scale, len(layers)))
        for w, b in layers:
            out.write(struct.pack("<ii", w.size(1), w.size(0)))
            out.write(w.T.contiguous().numpy().astype("<f4").tobytes())
            out.write(b.numpy().astype("<f4").tobytes())
