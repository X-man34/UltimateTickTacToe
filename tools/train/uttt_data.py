"""Reads game_<id>.utg files (see TrainingData.java) and the board symmetries shared with Java."""
import json
import struct
from pathlib import Path

import numpy as np

CELLS, CHANNELS = 81, 4
INPUT_SIZE = CELLS * CHANNELS
MAGIC = 0x47545455  # "UTTG" read as a little-endian int


def symmetries():
    """int array [8, 81]: under symmetry s, cell c moves to cell table[s][c]. Generated from BoardEncoder."""
    return np.array(json.loads((Path(__file__).parent / "symmetries.json").read_text()), dtype=np.int64)


def read_game(path):
    """returns inputs [n,324], policies [n,81], game results [n], search values [n] (the results again for version 1 files)"""
    raw = Path(path).read_bytes()
    if len(raw) < 12:
        raise ValueError(f"{path} is not a game file")
    magic, version, n = struct.unpack_from("<iii", raw)
    if magic != MAGIC or version not in (1, 2):
        raise ValueError(f"{path} is not a version 1 or 2 game file")
    extra = 1 if version == 1 else 2
    if n < 1 or len(raw) != 12 + 4 * n * (INPUT_SIZE + CELLS + extra):
        raise ValueError(f"{path} has the wrong size for {n} positions")
    data = np.frombuffer(raw, dtype="<f4", offset=12)
    x = data[: n * INPUT_SIZE].reshape(n, INPUT_SIZE)
    p = data[n * INPUT_SIZE : n * (INPUT_SIZE + CELLS)].reshape(n, CELLS)
    rest = data[n * (INPUT_SIZE + CELLS) :]
    v = rest[:n]
    q = rest[n : 2 * n] if version == 2 else v
    return x, p, v, q


def load_dir(directory):
    """returns inputs [N,324], policies [N,81], results [N], search values [N], game ids [N]"""
    files = sorted(Path(directory).glob("game_*.utg"))
    if not files:
        raise FileNotFoundError(f"no game_*.utg files in {directory}")
    xs, ps, vs, qs, ids = [], [], [], [], []
    for f in files:
        x, p, v, q = read_game(f)
        xs.append(x), ps.append(p), vs.append(v), qs.append(q)
        ids.append(np.full(len(v), int(f.stem.split("_")[1]), dtype=np.int64))
    return np.concatenate(xs), np.concatenate(ps), np.concatenate(vs), np.concatenate(qs), np.concatenate(ids)


def split_by_game(ids, fraction, seed):
    """boolean mask of the validation positions; all positions of a game land on the same side"""
    games = np.unique(ids)
    if len(games) < 2:
        raise ValueError("need at least two games")
    rng = np.random.default_rng(seed)
    n_val = max(1, min(len(games) - 1, round(len(games) * fraction)))
    return np.isin(ids, rng.permutation(games)[:n_val])


def permute_cells(array, symmetry, per_cell):
    """moves cell c of every row to cell symmetries()[symmetry][c]. per_cell = numbers per cell (4 for inputs, 1 for policies)"""
    perm = symmetries()[symmetry]
    shaped = array.reshape(len(array), CELLS, per_cell)
    out = np.empty_like(shaped)
    out[:, perm, :] = shaped
    return out.reshape(array.shape)
