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


def test_csv_saved_by_excel_with_a_byte_order_mark_is_read(tmp_path, capsys):
    path = tmp_path / "labels.csv"
    path.write_bytes(b"\xef\xbb\xbfjudge,human\npass,pass\nfail,pass\npass,pass\n")
    assert main(["agreement", str(path), "--judge", "judge", "--human", "human"]) == 0
    assert "Percent agreement: 66.7%" in capsys.readouterr().out


def test_json_saved_with_a_byte_order_mark_is_read(tmp_path, capsys):
    run = tmp_path / "run.json"
    run.write_bytes(b"\xef\xbb\xbf" + b'{"testCases": []}')
    with pytest.raises(SystemExit) as exc:
        main(["deepeval", str(run), "--metric", "Faithfulness", "--human", str(run)])
    assert "Expecting value" not in str(exc.value)  # parsed as JSON, failed later


def test_empty_csv_says_so(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(SystemExit) as exc:
        main(["agreement", str(path), "--judge", "a", "--human", "b"])
    assert "empty or has no header row" in str(exc.value)


def test_item_with_one_candidate_is_rejected(tmp_path):
    path = tmp_path / "pos.csv"
    path.write_text("item,first,winner\nq1,A,A\n")
    with pytest.raises(SystemExit) as exc:
        main(["position", str(path)])
    assert "only one candidate" in str(exc.value)


def test_mixed_candidate_counts_print_p_as_not_available(tmp_path, capsys):
    path = tmp_path / "pos.csv"
    path.write_text("item,first,winner\na,x,x\na,y,x\nb,p,p\nb,q,p\nb,r,r\nb,p,p\nb,q,q\nb,r,q\n")
    assert main(["position", str(path)]) == 0
    assert "p = n/a" in capsys.readouterr().out
