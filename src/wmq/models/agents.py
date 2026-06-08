"""The four multi-hop QA strategies, as deterministic policies over hop outcomes.

A hop's draw maps to how well the gold fact was retrieved. Each strategy succeeds
on a hop under a different condition, and a question is answered correctly only if
every hop in its chain succeeds, which is where error compounding comes from.
"""

from __future__ import annotations

from dataclasses import dataclass

from wmq.data.generate import Question
from wmq.types import Agent, DataSpec


@dataclass
class Episode:
    answered: bool
    correct: bool
    chain_valid: bool
    retrievals: int


def run(agent: Agent, q: Question, spec: DataSpec) -> Episode:
    p1, p3, pr = spec.p_rank1, spec.p_top3, spec.p_recall

    if agent is Agent.SINGLE_HOP:
        # one retrieval, then answer; only single-hop questions are even addressable
        ok = q.hops == 1 and q.hop_draws[0] < p1
        return Episode(answered=True, correct=ok, chain_valid=ok, retrievals=1)

    if agent is Agent.ITERATIVE:
        # greedy: take the top-1 candidate at each hop; a wrong hop dooms the chain
        valid = all(d < p1 for d in q.hop_draws)
        return Episode(answered=True, correct=valid, chain_valid=valid, retrievals=q.hops)

    if agent is Agent.DECOMPOSITION:
        # reads the top-3 per sub-question, more robust per hop but still no checking
        valid = all(d < p3 for d in q.hop_draws)
        return Episode(answered=True, correct=valid, chain_valid=valid, retrievals=q.hops)

    # SELF_ASK_VERIFY: verify each hop's evidence before chaining. If the gold fact
    # is anywhere in the retrieved set, verification finds it; if a hop's gold was
    # not retrieved at all, the agent abstains rather than guess.
    all_retrievable = all(d < pr for d in q.hop_draws)
    # verification re-reads candidates, so it costs an extra pass per hop
    retrievals = q.hops * 2
    if all_retrievable:
        return Episode(answered=True, correct=True, chain_valid=True, retrievals=retrievals)
    return Episode(answered=False, correct=False, chain_valid=False, retrievals=retrievals)
