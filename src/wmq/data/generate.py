"""Deterministic generator of multi-hop questions with per-hop retrieval outcomes.

Each question requires following a chain of relations over a knowledge graph. We
do not simulate text; we simulate the thing that actually decides multi-hop
accuracy: at each hop, how well the retriever surfaces the one gold fact for the
(entity, relation) being resolved. A single uniform draw per hop is thresholded
into a nested outcome:

    q < p_rank1   -> gold is the top-1 result (greedy retrieval succeeds)
    q < p_top3    -> gold is in the top-3 (decomposition's wider read finds it)
    q < p_recall  -> gold is retrieved but ranked low (only verification finds it)
    otherwise     -> gold is not retrieved at all (no strategy can recover the hop)

Because every strategy reads the same per-hop draws, differences are purely
differences in how each strategy uses the retrieved candidates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wmq.types import DataSpec


@dataclass
class Question:
    hops: int
    hop_draws: list[float]  # one uniform in [0,1) per hop


def generate(spec: DataSpec) -> list[Question]:
    rng = np.random.default_rng(spec.seed)
    # roughly uniform over hop depths 1..max_hops
    depths = rng.integers(1, spec.max_hops + 1, size=spec.n_questions)
    questions: list[Question] = []
    for d in depths:
        draws = rng.random(int(d)).tolist()
        questions.append(Question(hops=int(d), hop_draws=draws))
    return questions
