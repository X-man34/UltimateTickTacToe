"""Play 100-game policy comparisons with the overnight time control. No training or self-play files are written."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
FRANK = ROOT / "data/models/frank/policyNetwork.uttn"
GAMES = 100


def summarize(records):
    scores = [game["pointsA"] for game in records]
    wins = scores.count(1)
    losses = scores.count(0)
    draws = scores.count(0.5)
    score = statistics.mean(scores)
    margin = 1.96 * statistics.stdev(scores) / math.sqrt(len(scores))
    return f"{wins} wins, {losses} losses, {draws} draws, {score:.1%} ± {margin:.1%} (approx. 95%)"


def check(report, offset):
    if (report["games"], report["timeMs"], report["threads"], report["iterations"]) != (GAMES, 500, 1, None):
        raise ValueError("unexpected time control")
    records = report["records"]
    if [r["game"] for r in records] != list(range(offset, offset + GAMES)):
        raise ValueError("incomplete or repeated game numbers")
    if any(r["aPlaysX"] != (r["game"] % 2 == 0) or r["pointsA"] not in (0, 0.5, 1) for r in records):
        raise ValueError("unexpected colors or result")
    if sum(r["pointsA"] for r in records) / GAMES != report["score"]:
        raise ValueError("score does not match game records")
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy", type=Path, help="candidate policyNetwork.uttn")
    ap.add_argument("out", type=Path, help="directory for JSON match records")
    ap.add_argument("--against", type=Path, default=FRANK)
    ap.add_argument("--blocks", type=int, default=1, help="number of separate 100-game matches")
    ap.add_argument("--game-offset", type=int, default=0, help="first game number, for fresh seeds")
    ap.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
    ap.add_argument("--cli", type=Path, default=ROOT / "engine/target/release/uttt-cli")
    ap.add_argument("--prior-delay", type=int, help="optional candidate-only tuning experiment")
    ap.add_argument("--policy-c", type=float, help="optional candidate-only tuning experiment")
    args = ap.parse_args()
    if args.blocks <= 0 or args.jobs <= 0 or args.game_offset < 0:
        ap.error("expected positive block and job counts and a nonnegative game offset")
    cli = args.cli.resolve(strict=True)
    models = [p.resolve(strict=True) for p in (args.policy, args.against)]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in [cli, *models]]
    candidate = {"policy": str(models[0])}
    if args.prior_delay is not None:
        candidate["priorDelay"] = args.prior_delay
    if args.policy_c is not None:
        candidate["policyC"] = args.policy_c
    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    for block in range(args.blocks):
        offset = args.game_offset + GAMES * block
        path = args.out / f"match-{offset}.json"
        if path.exists():
            raise FileExistsError(path)
        subprocess.run([
            str(cli), "versus", "--a", str(cli), "--b", str(cli), "--games", str(GAMES),
            "--time-ms", "500", "--threads", "1", "--jobs", str(args.jobs),
            "--game-offset", str(offset), "--out", str(path),
            "--a-extra", json.dumps(candidate), "--b-extra", json.dumps({"policy": str(models[1])}),
        ], check=True)
        report = json.loads(path.read_text())
        history.extend(check(report, offset))
        report["sha256"] = dict(zip(["cli", "a", "b"], hashes))
        path.write_text(json.dumps(report, separators=(",", ":")) + "\n")
        print(f"After {len(history)} games, {summarize(history)}", flush=True)
    for x in (True, False):
        print(f"As {'X' if x else 'O'}, {summarize([g for g in history if g['aPlaysX'] == x])}")


if __name__ == "__main__":
    main()
