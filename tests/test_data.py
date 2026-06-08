import pytest

from wmq.data.generate import generate
from wmq.types import DataSpec

SPEC = DataSpec(n_questions=120, seed=4)


@pytest.mark.parametrize("seed", [4, 17])
def test_deterministic(seed: int) -> None:
    a = generate(DataSpec(n_questions=80, seed=seed))
    b = generate(DataSpec(n_questions=80, seed=seed))
    assert [q.hops for q in a] == [q.hops for q in b]
    assert [q.hop_draws for q in a] == [q.hop_draws for q in b]


def test_shapes() -> None:
    qs = generate(SPEC)
    assert len(qs) == 120
    for q in qs:
        assert 1 <= q.hops <= SPEC.max_hops
        assert len(q.hop_draws) == q.hops


def test_draws_in_unit_interval() -> None:
    for q in generate(SPEC):
        assert all(0.0 <= d < 1.0 for d in q.hop_draws)
