from wmq.data.generate import Question
from wmq.models.agents import run
from wmq.types import Agent, DataSpec

SPEC = DataSpec()


def test_single_hop_fails_multihop() -> None:
    q = Question(hops=3, hop_draws=[0.1, 0.1, 0.1])  # all easy hops
    ep = run(Agent.SINGLE_HOP, q, SPEC)
    assert not ep.correct  # cannot chain beyond one hop


def test_iterative_compounds_errors() -> None:
    # second hop just misses rank-1 (between p_rank1 and p_top3): chain breaks
    q = Question(
        hops=2,
        hop_draws=[0.1, 0.7],
    )
    ep = run(Agent.ITERATIVE, q, SPEC)
    assert not ep.correct


def test_decomposition_recovers_top3_hop() -> None:
    q = Question(hops=2, hop_draws=[0.1, 0.7])  # 0.7 < p_top3 (0.80)
    ep = run(Agent.DECOMPOSITION, q, SPEC)
    assert ep.correct


def test_verify_abstains_when_hop_unretrievable() -> None:
    q = Question(hops=2, hop_draws=[0.1, 0.98])  # 0.98 > p_recall: gold never retrieved
    ep = run(Agent.SELF_ASK_VERIFY, q, SPEC)
    assert not ep.answered
    assert not ep.correct


def test_verify_never_answers_wrong() -> None:
    # across many draws, verify is correct whenever it answers (no hallucination)
    import numpy as np

    rng = np.random.default_rng(0)
    for _ in range(200):
        hops = int(rng.integers(1, 5))
        q = Question(hops=hops, hop_draws=rng.random(hops).tolist())
        ep = run(Agent.SELF_ASK_VERIFY, q, SPEC)
        if ep.answered:
            assert ep.correct
