"""The browser app's maths must match the Python library on the same data."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from judgemeter import agreement
from judgemeter.cli import _consistency_from_csv, _position_from_csv

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _dataset(seed: int):
    rng = random.Random(seed)
    labels = ["1", "2", "3"]  # ordered scores sort the same way in both
    human = [rng.choice(labels) for _ in range(60)]
    judge = [h if rng.random() < 0.7 else rng.choice(labels) for h in human]
    position = []
    for i in range(25):
        for first, second in (("A", "B"), ("B", "A")):
            position.append(
                {
                    "item": f"q{i}",
                    "first": first,
                    "winner": first if rng.random() < 0.65 else second,
                }
            )
    consistency = [
        {"item": f"q{i}", "answer": rng.choice(["pass", "pass", "fail"])}
        for i in range(20)
        for _ in range(4)
    ]
    return judge, human, position, consistency


def _run_browser(judge, human):
    payload = {"judge": judge, "human": human, "weights": None, "position": [], "consistency": []}
    out = subprocess.run(
        ["node", str(ROOT / "tests/parity/run_core.js"), str(ROOT / "docs/index.html")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


@pytest.mark.parametrize(
    "judge, human",
    [
        (["pass", "fail", "pass", "pass"], ["pass", "pass", "pass", "pass"]),  # human never varies
        (["pass", "pass", "pass", "pass"], ["pass", "fail", "pass", "pass"]),  # judge never varies
        (["pass", "pass", "pass"], ["pass", "pass", "pass"]),  # both: kappa undefined, no note
        (["pass", "fail", "pass", "fail"], ["pass", "fail", "fail", "pass"]),  # nobody constant
    ],
)
def test_browser_single_class_warnings_match_python(judge, human):
    js = _run_browser(judge, human)
    py = agreement(judge, human, bootstrap=0)
    assert js["warnings"] == py.warnings


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_browser_matches_python(tmp_path, seed, weights):
    judge, human, position, consistency = _dataset(seed)
    payload = {
        "judge": judge,
        "human": human,
        "weights": weights,
        "position": position,
        "consistency": consistency,
    }
    out = subprocess.run(
        ["node", str(ROOT / "tests/parity/run_core.js"), str(ROOT / "docs/index.html")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    js = json.loads(out.stdout)

    py = agreement(judge, human, weights=weights, bootstrap=0)
    assert js["kappa"] == pytest.approx(py.kappa, abs=1e-9)
    assert js["percent"] == pytest.approx(py.percent_agreement, abs=1e-12)

    pos_csv = tmp_path / "pos.csv"
    pos_csv.write_text(
        "item,first,winner\n"
        + "\n".join(f"{r['item']},{r['first']},{r['winner']}" for r in position)
    )
    con_csv = tmp_path / "con.csv"
    con_csv.write_text(
        "item,answer\n" + "\n".join(f"{r['item']},{r['answer']}" for r in consistency)
    )
    p = _position_from_csv(str(pos_csv), "item", "first", "winner")
    c = _consistency_from_csv(str(con_csv), "item", "answer")
    assert js["position"]["firstRate"] == pytest.approx(p.first_position_win_rate, abs=1e-12)
    assert js["position"]["consistency"] == pytest.approx(p.consistency, abs=1e-12)
    assert js["position"]["pValue"] == pytest.approx(p.p_value, abs=1e-9)
    assert js["consistency"]["agreement"] == pytest.approx(c.agreement, abs=1e-12)
    assert js["consistency"]["stableShare"] == pytest.approx(c.stable_share, abs=1e-12)
