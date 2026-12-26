"""Records how a model was made: the exact command, the commit and the time, in <out>/command.txt.

Eugene's training options were lost because nobody wrote them down; every trainer now calls record() once its output
directory exists, so any model in data/models/ can be made again.
"""
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def git_commit(cwd: Path) -> str:
    """the current commit, with "+changes" when the working tree differs from it; "unknown" outside a git checkout"""
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
        commit = run("rev-parse", "--short", "HEAD")
        return commit + ("+changes" if run("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def record(out: Path, argv=None) -> Path:
    """appends the command (runnable as written, from the current directory) to out/command.txt and returns its path"""
    argv = sys.argv if argv is None else argv
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "command.txt"
    here = Path.cwd()
    with path.open("a") as f:
        f.write(f"# {datetime.now():%Y-%m-%d %H:%M}, commit {git_commit(here)}, in {here}\n")
        f.write(shlex.join([sys.executable, *argv]) + "\n")
    return path
