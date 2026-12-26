import shlex

import provenance


def test_record_writes_a_runnable_command_and_appends(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "model"
    path = provenance.record(out, ["train.py", "games dir", "model", "--hidden", "32,16"])
    provenance.record(out, ["train.py", "again"])
    lines = path.read_text().splitlines()
    assert len(lines) == 4, lines
    assert lines[0].startswith("# ") and "commit unknown" in lines[0]  # tmp_path is not a git checkout
    assert shlex.split(lines[1])[1:] == ["train.py", "games dir", "model", "--hidden", "32,16"]
    assert shlex.split(lines[3])[1:] == ["train.py", "again"]


def test_git_commit_names_this_checkout():
    from pathlib import Path
    commit = provenance.git_commit(Path(__file__).parent)
    assert commit != "unknown" and len(commit.split("+")[0]) >= 7
