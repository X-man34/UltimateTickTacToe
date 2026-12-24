"""The networks, and their export to the .uttn format read by FastNetwork.java."""
import struct

import numpy as np
import torch
from torch import nn

TANH, SOFTMAX = 1, 2
CHANNELS_FIRST = 1


class Net(nn.Module):
    """conv 1x3x3 (per sub board, same padding, ReLU) -> dense ReLU layers -> linear output (tanh/softmax applied outside).
    With conv_out=0 there is no convolution: the 324 inputs go straight into the dense layers (a plain MLP)."""

    def __init__(self, hidden, outputs, conv_out=16):
        super().__init__()
        self.conv = nn.Conv3d(4, conv_out, kernel_size=(1, 3, 3), padding=(0, 1, 1)) if conv_out > 0 else None
        sizes = [conv_out * 81 if conv_out > 0 else 324, *hidden, outputs]
        self.dense = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))

    def forward(self, x):  # x [n, 324], index cell*4+channel, cell = sub board*9 + row*3 + col
        n = x.shape[0]
        if self.conv is not None:
            h = x.view(n, 81, 4).permute(0, 2, 1).reshape(n, 4, 9, 3, 3)
            h = torch.relu(self.conv(h)).reshape(n, -1)  # [channel][sub][row][col]: channels first
        else:
            h = x  # the encoding order the engine reads without a convolution
        for layer in self.dense[:-1]:
            h = torch.relu(layer(h))
        return self.dense[-1](h)


def value_net():
    return Net([128, 64], 1)


def policy_net(hidden=(256,), conv_out=16):
    """the policy network: by default (frank's shape) a 16-channel convolution and one hidden layer of 256"""
    return Net(list(hidden), 81, conv_out=conv_out)


def export_uttn(net, output_function, path):
    out = bytearray(b"UTTN")
    conv_out = net.conv.out_channels if net.conv is not None else 0
    out += struct.pack("<iiii", 1, output_function, CHANNELS_FIRST, conv_out)
    if net.conv is not None:
        out += net.conv.weight.detach().cpu().numpy().reshape(conv_out, 4, 3, 3).astype("<f4").tobytes()
        out += net.conv.bias.detach().cpu().numpy().astype("<f4").tobytes()
    out += struct.pack("<i", len(net.dense))
    for layer in net.dense:
        w = layer.weight.detach().cpu().numpy().T  # torch stores [out, in]; the file wants [in][out]
        out += struct.pack("<ii", w.shape[0], w.shape[1])
        out += np.ascontiguousarray(w).astype("<f4").tobytes()
        out += layer.bias.detach().cpu().numpy().astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(out)


def write_evaluator_zip(directory, path, with_value=True, ucb_c=1.4, compute_time=5, threads=4):
    """packs valueNetwork.uttn and policyNetwork.uttn from a directory into an evaluator zip the game and EngineMatch load"""
    import json
    import zipfile
    from pathlib import Path

    directory = Path(directory)
    config = {"UCB_C": ucb_c, "MaxRolloutDepth": 1000, "ComputeTime": compute_time, "Threads": threads, "Stupidity": 0,
              "AllowForcePlay": False, "MaxTheCPU": False, "NeuralNets": (["value"] if with_value else []) + ["policy"]}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("evaluatorConfig.json", json.dumps(config, indent=5))
        if with_value:
            z.write(directory / "valueNetwork.uttn", "value.uttn")
        z.write(directory / "policyNetwork.uttn", "policy.uttn")
