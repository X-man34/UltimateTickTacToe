"""Train one route policy on existing .utg files, then check its exported Rust predictions.

    python train_route.py ../../data/selfplay/overnight1 output --rounds 2 --threads 4
"""

import argparse
import copy
import hashlib
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

import route_model as model
import provenance
import uttt_data as data

ENGINE = Path(__file__).resolve().parents[2] / "engine"


def played_targets(cells, p, q, ids, train, mix):
    """Use a fraction of the actual play for likely proved wins/draws.

    The stored visits can favor another move when the solver terminates early.
    The format stores no proof bit, so exact search values 0 and 1 are a proxy.
    Skip the eight sampled plies and never infer a move across a game boundary.
    """
    targets = p.copy()
    candidate = train[:-1] & (ids[:-1] == ids[1:]) & np.isin(q[:-1], [0, 1])
    candidate &= cells[:-1, :, 2].sum(1) <= 81 - 8
    rows = np.flatnonzero(candidate)
    # The side to move changes, but the empty channel is independent of color.
    delta = cells[rows, :, 2] - cells[rows + 1, :, 2]
    if not np.all((delta == 1).sum(1) == 1) or np.any(delta < 0):
        raise ValueError("expected exactly one move between successive positions")
    moves = delta.argmax(1)
    if not np.all(cells[rows, moves, 3]):
        raise ValueError("recorded move on an inactive board")
    targets[rows] *= 1 - mix
    targets[rows, moves] += mix
    return targets


def rust(x, action, path=None):
    """Use the engine's feature implementation, including at training time."""
    command = ["cargo", "run", "--quiet", "--release", "-p", "uttt-nn", "--example", "policy_data", "--", action]
    if path is not None:
        command.append(str(path.resolve()))
    result = subprocess.run(command, cwd=ENGINE, input=x.astype(np.uint8).tobytes(), stdout=subprocess.PIPE, check=True)
    if action == "predict":
        return np.frombuffer(result.stdout, "<f4").reshape(len(x), 81)
    return torch.from_numpy(np.frombuffer(result.stdout, np.uint8).copy())


class Positions:
    """Store move features only for legal moves. Keep their mapping to the original 81 cells."""

    def __init__(self, directory, graph, solved_mix):
        x, p, z, q, ids = data.load_dir(directory)
        digest = hashlib.sha256()
        for array in (x, p, z, q, ids):
            digest.update(array)
        print(f"SHA256 of inputs, policies, results, search values and IDs: {digest.hexdigest()}")
        val = data.split_by_game(ids, 0.15, 12345)
        print(f"{len(x)} positions from {len(np.unique(ids))} games, {val.sum()} validation positions")
        self.train = torch.from_numpy(np.flatnonzero(~val))
        self.val = torch.from_numpy(np.flatnonzero(val))
        self.held_out = x[val]
        cells = x.reshape(-1, 81, 4)
        legal = (cells[:, :, 2] * cells[:, :, 3]) > 0
        if not np.all((x == 0) | (x == 1)) or np.any(p < 0) or np.any(p[~legal]) or not np.allclose(p.sum(1), 1):
            raise ValueError("expected binary inputs and normalized policies over legal moves")
        self.p, self.q = map(torch.from_numpy, (p, q))
        self.targets = torch.from_numpy(played_targets(cells, p, q, ids, ~val, solved_mix)) if solved_mix else self.p
        index = np.full(p.shape, -1, dtype=np.int64)
        index[legal] = np.arange(legal.sum())
        self.index = torch.from_numpy(index)

        features = rust(x, "features").view(int(legal.sum()), model.MOVE)
        sample = np.flatnonzero(np.repeat(~val, legal.sum(1)))[::9]
        self.moves, move_stats = model.normalized(features, sample)
        self.stats = [move_stats]
        self.graph = graph
        if graph:
            raw = rust(x, "graph").view(len(x), 9 * model.NODE + 81 * model.EDGE)
            nodes, edges = raw.split([9 * model.NODE, 81 * model.EDGE], 1)
            self.nodes, node_stats = model.normalized(nodes.view(-1, 9, model.NODE), self.train[::9])
            self.edges, edge_stats = model.normalized(edges.view(-1, 9, 9, model.EDGE), self.train[::9])
            self.stats.extend([node_stats, edge_stats])

    def predict(self, net, batch):
        index = self.index.index_select(0, batch)
        row, cell = (index >= 0).nonzero(as_tuple=True)
        features = self.moves.index_select(0, index[row, cell])
        if self.graph:
            nodes = self.nodes.index_select(0, batch)
            edges = self.edges.index_select(0, batch)
            logits, auxiliary = net(features, nodes, edges, row, cell)
            value_loss = F.mse_loss(auxiliary, self.q[batch])
        else:
            logits, value_loss = net(features), 0.0
        scores = logits.new_full(index.shape, -1e9)
        scores[row, cell] = logits
        return scores, value_loss

    @torch.no_grad()
    def validate(self, net, scale=1.0):
        net.eval()
        logits = torch.cat([self.predict(net, b)[0] for b in self.val.split(1024)])
        p = self.p[self.val]
        ce = -(p * F.log_softmax(logits * scale, 1)).sum(1).mean()
        choice = p.gather(1, logits.argmax(1, keepdim=True))[:, 0]
        top = (choice >= p.max(1).values - 1e-6).float().mean()
        return ce.item(), top.item(), (logits * scale).softmax(1).numpy()


@torch.no_grad()
def update_average(avg, net, decay):
    # Include the running statistics of batch normalization, skipping integer counters.
    for target, current in zip(avg.state_dict().values(), net.state_dict().values()):
        if target.is_floating_point():
            target.lerp_(current, 1.0 - decay)


def fit(dataset, net, args):
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.03)
    avg = copy.deepcopy(net).requires_grad_(False) if args.ema else net
    best, best_epoch, best_state = math.inf, 0, None
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        net.train()
        total = 0.0
        order = dataset.train[torch.randperm(len(dataset.train))]
        for batch in order.split(args.batch):
            logits, aux = dataset.predict(net, batch)
            target = dataset.targets[batch]
            ce = -(target * F.log_softmax(logits, 1)).sum(1).mean()
            loss = ce + args.aux * aux
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if args.ema:
                update_average(avg, net, args.ema)
            total += ce.item() * len(batch)
        schedule.step()
        score, acc, _ = dataset.validate(avg)
        print(f"epoch {epoch:3d}  train {total / len(order):.5f}  val {score:.5f}  "
              f"top-1 {acc:.4f}  {time.monotonic() - start:.1f}s", flush=True)
        if score < best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(avg.state_dict())
        if epoch - best_epoch >= args.patience:
            break
    if best_state is None:
        raise ValueError("no finite validation loss")
    net.load_state_dict(best_state)
    return best_epoch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("games", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rounds", type=int, default=0, choices=range(5), help="0 for the compact move scorer")
    ap.add_argument("--hidden", default="32,16", help="hidden sizes for the move scorer")
    ap.add_argument("--channels", type=int, default=8, help="width of a graph message")
    ap.add_argument("--state", type=int, default=16, help="width of the state added to each board")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.99, help="exponential moving average of weights, 0 disables")
    ap.add_argument("--aux", type=float, default=0.1, help="graph auxiliary search-value loss coefficient")
    ap.add_argument("--solved-mix", type=float, default=0., help="weight on recorded play for likely proved wins/draws")
    ap.add_argument("--scale", type=float, default=1., help="multiply logits by this factor at inference")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=12345, help="training seed, independent of the fixed validation split")
    args = ap.parse_args()
    hidden = [int(h) for h in args.hidden.split(",")]
    if not 1 <= len(hidden) <= 15 or not all(1 <= n <= 512 for n in hidden):
        ap.error("expected 1 to 15 hidden sizes between 1 and 512")
    if args.rounds and (len(hidden) != 2 or hidden[0] > 64 or not 1 <= args.channels <= 32 or not 1 <= args.state <= 64):
        ap.error("graphs require two hidden sizes, first <=64, 1..32 channels and 1..64 state")
    if not 0 <= args.ema < 1 or not 0 < args.scale < math.inf or not 0 <= args.solved_mix <= 1:
        ap.error("expected 0 <= ema < 1, a finite positive scale and 0 <= solved-mix <= 1")
    print(args)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    dataset = Positions(args.games, args.rounds > 0, args.solved_mix)
    net = model.GraphPolicy(hidden, args.rounds, args.channels, args.state) if args.rounds else model.Scorer(hidden)
    epoch = fit(dataset, net, args)
    loss, top, expected = dataset.validate(net, args.scale)
    args.out.mkdir(parents=True, exist_ok=True)
    provenance.record(args.out)
    tmp = args.out / "policyNetwork.uttn.tmp"
    model.export(net, dataset.stats, args.scale, tmp)
    actual = rust(dataset.held_out, "predict", tmp)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
    print(f"policy: validation cross entropy {loss:.5f}, best epoch {epoch}, top-1 agreement {top:.4f}")
    print(f"Rust vs PyTorch over {len(actual)} positions: max probability error {np.abs(actual - expected).max():.3g}")
    tmp.replace(args.out / "policyNetwork.uttn")


if __name__ == "__main__":
    main()
