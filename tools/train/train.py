"""Trains the policy network (and with --with-value the value network) on self-play games and writes policyNetwork.uttn
(valueNetwork.uttn) and evaluator.zip.

    uv run train.py <gamesDir> <outDir> [--epochs 60] [--patience 8] [--device cpu|cuda] [--with-value]
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import provenance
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
    """AdamW with mini-batches; keeps the weights of the best validation epoch. Returns (best_score, best_epoch).

    Stops after --patience epochs without an improvement of more than --min-delta. --schedule plateau halves the learning
    rate after --plateau-patience such epochs, --schedule cosine decays it to zero over --epochs; both let the last epochs
    settle instead of bouncing around at the full rate."""
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = None
    if args.schedule == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=args.plateau_patience,
                                                           threshold=args.min_delta, threshold_mode="abs")
    elif args.schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_epoch, best_state = float("inf"), 0, copy.deepcopy(net.state_dict())
    for epoch in range(1, args.epochs + 1):
        x, t = train[0], train[1]
        x, t = augmented(x, t, rng) if name == "policy" else augmented_value(x, t, rng)
        net.train()
        train_loss, seen = 0.0, 0
        for b in batches(len(x), args.batch, rng):
            xb = torch.from_numpy(x[b]).to(device)
            tb = torch.from_numpy(t[b]).to(device)
            opt.zero_grad()
            loss = loss_fn(net(xb), tb, xb)
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(b)
            seen += len(b)
        net.eval()
        with torch.no_grad():
            score = metric_fn(net, val, device)
        lr = opt.param_groups[0]["lr"]
        print(f"  {name} epoch {epoch}: validation {score:.4f}  train {train_loss / seen:.4f}  lr {lr:.2e}")
        if sched is not None:
            sched.step(score) if args.schedule == "plateau" else sched.step()
        if score < best - args.min_delta:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(net.state_dict())
        elif score < best:
            best, best_state = score, copy.deepcopy(net.state_dict())  # keep the better weights, but no patience reset
        if epoch - best_epoch >= args.patience:
            break
    net.load_state_dict(best_state)
    return best, best_epoch


def augmented_value(x, v, rng):
    x2, _ = augmented(x, np.zeros((len(x), 81), np.float32), rng)
    return x2, v


def value_loss(out, target, _x):
    return F.mse_loss(torch.tanh(out).squeeze(1), target)


def masked_log_softmax(out, x):
    """log-probabilities over the playable cells only: the engine renormalises over its legal moves anyway, so the network
    should not spend capacity (or loss) on cells nobody can play"""
    v = x.view(len(x), 81, 4)
    playable = (v[:, :, 2] * v[:, :, 3]) > 0
    return F.log_softmax(out.masked_fill(~playable, -1e9), dim=1)


def policy_loss(out, target, x):
    return -(target * masked_log_softmax(out, x)).sum(1).mean()


def value_metric(net, val, device):
    x, v = torch.from_numpy(val[0]).to(device), torch.from_numpy(val[1]).to(device)
    return F.mse_loss(torch.tanh(net(x)).squeeze(1), v).item()  # val[1] is the training target mix


def policy_metric(net, val, device):
    x, p = torch.from_numpy(val[0]).to(device), torch.from_numpy(val[1]).to(device)
    return policy_loss(net(x), p, x).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--min-delta", type=float, default=0.0,
                    help="an epoch only counts as an improvement (for --patience) if it beats the best by more than this")
    ap.add_argument("--schedule", choices=["none", "plateau", "cosine"], default="none", help="learning rate schedule")
    ap.add_argument("--plateau-patience", type=int, default=3,
                    help="with --schedule plateau: epochs without improvement before the learning rate is halved")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch's default)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01, help="weight decay (AdamW)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--q-weight", type=float, default=0.5,
                    help="value target = (1 - w) * game result + w * the search's value of the position")
    ap.add_argument("--hidden", default="256", help="policy network hidden layer sizes, comma separated (e.g. 512,256)")
    ap.add_argument("--conv", type=int, default=16, help="policy network convolution channels; 0 = no convolution (a plain MLP)")
    ap.add_argument("--with-value", action="store_true",
                    help="also train the value network (off by default: only the policy network has been shown to help)")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    x, p, z, q, ids = data.load_dir(args.games)
    v = ((1 - args.q_weight) * z + args.q_weight * q).astype(np.float32)  # value target, only used with --with-value
    is_val = data.split_by_game(ids, 0.15, args.seed)
    print(f"{len(x)} positions from {len(np.unique(ids))} games, {is_val.sum()} validation positions")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    provenance.record(out)
    t0 = time.time()

    if args.with_value:
        base = float(np.mean((v[is_val] - v[~is_val].mean()) ** 2))
        vnet = model.value_net()
        score, epoch = fit(vnet, value_loss, value_metric, (x[~is_val], v[~is_val]), (x[is_val], v[is_val]), args, device, rng, "value")
        with torch.no_grad():
            pred = torch.tanh(vnet(torch.from_numpy(x[is_val]).to(device))).squeeze(1).cpu().numpy()
        decided = z[is_val] != 0
        sign = float(np.mean((pred[decided] > 0) == (z[is_val][decided] > 0)))
        mse_z = float(np.mean((pred - z[is_val]) ** 2))
        base_z = float(np.mean((z[is_val] - z[~is_val].mean()) ** 2))
        corr_q = float(np.corrcoef(pred, q[is_val])[0, 1])
        print(f"value: validation MSE {score:.4f} on the target (predicting the training mean: {base:.4f}), best epoch {epoch}; "
              f"against the game result MSE {mse_z:.4f} (mean: {base_z:.4f}), sign accuracy on decided games {sign:.3f}, correlation with the search value {corr_q:.3f}")
        model.export_uttn(vnet.cpu(), model.TANH, out / "valueNetwork.uttn")

    mask = playable_mask(x[is_val])
    uniform = float(np.mean(np.log(mask.sum(1).clip(1))))
    hidden = [int(h) for h in args.hidden.split(",") if h.strip()]
    pnet = model.policy_net(hidden, args.conv)
    print(f"policy network: convolution {args.conv or 'none'}, hidden {hidden}, {sum(p.numel() for p in pnet.parameters()):,} weights")
    score, epoch = fit(pnet, policy_loss, policy_metric, (x[~is_val], p[~is_val]), (x[is_val], p[is_val]), args, device, rng, "policy")
    with torch.no_grad():
        logits = pnet(torch.from_numpy(x[is_val]).to(device)).cpu().numpy()
    logits[~mask] = -np.inf
    top = float(np.mean(p[is_val][np.arange(mask.shape[0]), logits.argmax(1)] >= p[is_val].max(1) - 1e-6))
    print(f"policy: validation cross entropy {score:.4f} (uniform over playable cells: {uniform:.4f}), best epoch {epoch}, top-1 agreement {top:.3f}")
    model.export_uttn(pnet.cpu(), model.SOFTMAX, out / "policyNetwork.uttn")
    model.write_evaluator_zip(out, out / "evaluator.zip", with_value=args.with_value)
    print(f"wrote {out}/policyNetwork.uttn and evaluator.zip in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
