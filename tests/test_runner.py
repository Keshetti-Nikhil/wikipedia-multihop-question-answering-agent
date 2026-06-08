import json

from wmq.runner import run
from wmq.types import Agent, DataSpec


def test_end_to_end_smoke(tmp_path) -> None:
    run(tmp_path / "out", DataSpec(n_questions=120, seed=2))
    data = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert len(data["results"]) == len(Agent)
    for r in data["results"]:
        assert 0.0 <= r["accuracy"] <= 1.0


def test_verify_has_lowest_hallucination(tmp_path) -> None:
    summary = run(tmp_path / "out", DataSpec(n_questions=250, seed=1))
    by = {r["agent"]: r for r in summary["results"]}
    # verification abstains instead of guessing, so it must hallucinate least
    assert by[Agent.SELF_ASK_VERIFY.value]["hallucination_rate"] == min(
        r["hallucination_rate"] for r in summary["results"]
    )


def test_accuracy_decays_with_hops(tmp_path) -> None:
    summary = run(tmp_path / "out", DataSpec(n_questions=400, seed=7))
    it = next(r for r in summary["results"] if r["agent"] == Agent.ITERATIVE.value)
    by_hop = {int(k): v for k, v in it["accuracy_by_hop"].items()}
    # greedy iterative retrieval should do worse at 4 hops than at 1 hop
    assert by_hop[max(by_hop)] < by_hop[min(by_hop)]
