"""Trains the value and policy networks on self-play games and writes valueNetwork.uttn / policyNetwork.uttn.

    uv run train.py <gamesDir> <outDir> [--epochs 60] [--patience 8] [--device cpu|cuda]
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import uttt_data as data
import uttt_model as model


def playable_mask(x):
    """cells where the sub board is playable and empty (channels 2 and 3 of the input)"""
    v = x.reshape(len(x), 81, 4)
    return (v[:, :, 2] * v[:, :, 3]) > 0


def augmented(x, p, rng):
    """each position under a random one of the 8 symmetries"""
    x2, p2 = x.copy(), p.copy()
    s = rng.integers(0, 8, len(x))
    for k in range(8):
        idx = np.where(s == k)[0]
        if k and len(idx):
            x2[idx] = data.permute_cells(x[idx], k, 4)
            p2[idx] = data.permute_cells(p[idx], k, 1)
    return x2, p2


def batches(n, size, rng):
    order = rng.permutation(n)
    for i in range(0, n, size):
        yield order[i : i + size]


def fit(net, loss_fn, metric_fn, train, val, args, device, rng, name):
    """Adam with mini-batches; keeps the weights of the best validation epoch. Returns (best_score, best_epoch)."""
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    best, best_epoch, best_state = float("inf"), 0, copy.deepcopy(net.state_dict())
    for epoch in range(1, args.epochs + 1):
        x, t = train[0], train[1]
        x, t = augmented(x, t, rng) if name == "policy" else augmented_value(x, t, rng)
        net.train()
        for b in batches(len(x), args.batch, rng):
            xb = torch.from_numpy(x[b]).to(device)
            tb = torch.from_numpy(t[b]).to(device)
            opt.zero_grad()
            loss_fn(net(xb), tb, xb).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            score = metric_fn(net, val, device)
        print(f"  {name} epoch {epoch}: validation {score:.4f}")
        if score < best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(net.state_dict())
        elif epoch - best_epoch >= args.patience:
            break
    net.load_state_dict(best_state)
    return best, best_epoch


def augmented_value(x, v, rng):
    x2, _ = augmented(x, np.zeros((len(x), 81), np.float32), rng)
    return x2, v


def value_loss(out, target, _x):
    return F.mse_loss(torch.tanh(out).squeeze(1), target)


def policy_loss(out, target, _x):
    return -(target * F.log_softmax(out, dim=1)).sum(1).mean()


def value_metric(net, val, device):
    x, v = torch.from_numpy(val[0]).to(device), torch.from_numpy(val[1]).to(device)
    return F.mse_loss(torch.tanh(net(x)).squeeze(1), v).item()


def policy_metric(net, val, device):
    x, p = torch.from_numpy(val[0]).to(device), torch.from_numpy(val[1]).to(device)
    return policy_loss(net(x), p, x).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    x, p, v, ids = data.load_dir(args.games)
    is_val = data.split_by_game(ids, 0.15, args.seed)
    print(f"{len(x)} positions from {len(np.unique(ids))} games, {is_val.sum()} validation positions")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    base = float(np.mean((v[is_val] - v[~is_val].mean()) ** 2))
    vnet = model.value_net()
    score, epoch = fit(vnet, value_loss, value_metric, (x[~is_val], v[~is_val]), (x[is_val], v[is_val]), args, device, rng, "value")
    with torch.no_grad():
        pred = torch.tanh(vnet(torch.from_numpy(x[is_val]).to(device))).squeeze(1).cpu().numpy()
    sign = float(np.mean((pred > 0) == (v[is_val] > 0)))
    print(f"value: validation MSE {score:.4f} (predicting the training mean: {base:.4f}), best epoch {epoch}, sign accuracy {sign:.3f}")
    model.export_uttn(vnet.cpu(), model.TANH, out / "valueNetwork.uttn")

    mask = playable_mask(x[is_val])
    uniform = float(np.mean(np.log(mask.sum(1).clip(1))))
    pnet = model.policy_net()
    score, epoch = fit(pnet, policy_loss, policy_metric, (x[~is_val], p[~is_val]), (x[is_val], p[is_val]), args, device, rng, "policy")
    with torch.no_grad():
        logits = pnet(torch.from_numpy(x[is_val]).to(device)).cpu().numpy()
    logits[~mask] = -np.inf
    top = float(np.mean(p[is_val][np.arange(mask.shape[0]), logits.argmax(1)] >= p[is_val].max(1) - 1e-6))
    print(f"policy: validation cross entropy {score:.4f} (uniform over playable cells: {uniform:.4f}), best epoch {epoch}, top-1 agreement {top:.3f}")
    model.export_uttn(pnet.cpu(), model.SOFTMAX, out / "policyNetwork.uttn")
    model.write_evaluator_zip(out, out / "evaluator.zip")
    print(f"wrote {out}/valueNetwork.uttn and policyNetwork.uttn, evaluator.zip in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
