import json

import pytest

from judgemeter.cli import main

POS = "item,first,winner\n" + "\n".join(
    f"q{i},{f},{w}"
    for i in range(10)
    for f, w in (("A", "A"), ("B", "B"))  # always picks whatever is first
)
CON = "item,answer\n" + "\n".join(f"q{i},pass" for i in range(10) for _ in range(3))


@pytest.fixture
def files(tmp_path):
    p, c = tmp_path / "pos.csv", tmp_path / "con.csv"
    p.write_text(POS)
    c.write_text(CON)
    return str(p), str(c)


def test_position_text(files, capsys):
    assert main(["position", files[0]]) == 0
    out = capsys.readouterr().out
    assert "First-position win rate: 100.0%" in out


def test_position_with_consistency_flags_paradox(files, capsys):
    assert main(["position", files[0], "--consistency", files[1], "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["position"]["first_position_win_rate"] == 1.0
    assert data["stability_bias"]["flagged"] is True


def test_consistency_markdown(files, capsys):
    assert main(["consistency", files[1], "--position", files[0], "--format", "markdown"]) == 0
    assert "Stability versus position bias" in capsys.readouterr().out


def test_consistency_text(files, capsys):
    assert main(["consistency", files[1]]) == 0
    assert "100.0%" in capsys.readouterr().out


def test_row_specific_error(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("item,answer\nq1,pass\nq1,\n")
    with pytest.raises(SystemExit, match="row 3 has an empty answer"):
        main(["consistency", str(p)])


def test_single_run_rejected(tmp_path):
    p = tmp_path / "one.csv"
    p.write_text("item,answer\nq1,pass\n")
    with pytest.raises(SystemExit, match="only one run"):
        main(["consistency", str(p)])


def test_missing_column(files):
    with pytest.raises(SystemExit, match="not found"):
        main(["position", files[0], "--winner-col", "nope"])
