"""Writes the cross-language fixtures: small seeded networks as .uttn plus the outputs PyTorch gives on real positions.
FastNetworkGoldenTest checks that Java reproduces them.

    uv run make_golden.py <gamesDir> <outDir>
"""
import json
import sys
from pathlib import Path

import torch

import uttt_data as data
import uttt_model as model


def main():
    games, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    x, _, _, _ = data.load_dir(games)
    x = x[::max(1, len(x) // 24)][:24]
    torch.manual_seed(7)
    cases = {}
    for name, net, fn in [("value", model.Net([16, 8], 1, conv_out=4), model.TANH),
                          ("policy", model.Net([24], 81, conv_out=4), model.SOFTMAX)]:
        with torch.no_grad():
            for p in net.parameters():
                p.mul_(3)  # larger weights, so outputs are not all close to the same number
            logits = net(torch.from_numpy(x))
            y = torch.tanh(logits) if fn == model.TANH else torch.softmax(logits, dim=1)
        model.export_uttn(net, fn, out / f"{name}.uttn")
        cases[name] = y.numpy().tolist()
    (out / "golden.json").write_text(json.dumps({"inputs": x.tolist(), **cases}))


if __name__ == "__main__":
    main()
