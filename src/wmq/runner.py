"""Orchestration: generate questions, run every agent, aggregate, chart."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from wmq.data.generate import Question, generate
from wmq.models.agents import run as run_agent
from wmq.types import Agent, AgentResult, DataSpec


def evaluate(agent: Agent, questions: list[Question], spec: DataSpec) -> AgentResult:
    answered = correct = valid = 0
    retrievals = 0
    by_hop_total: dict[int, int] = defaultdict(int)
    by_hop_correct: dict[int, int] = defaultdict(int)

    for q in questions:
        ep = run_agent(agent, q, spec)
        answered += int(ep.answered)
        correct += int(ep.correct)
        valid += int(ep.chain_valid)
        retrievals += ep.retrievals
        by_hop_total[q.hops] += 1
        by_hop_correct[q.hops] += int(ep.correct)

    n = len(questions)
    hallucinated = sum(
        1 for q in questions if (ep := run_agent(agent, q, spec)).answered and not ep.correct
    )
    accuracy_by_hop = {h: by_hop_correct[h] / by_hop_total[h] for h in sorted(by_hop_total)}
    return AgentResult(
        agent=agent,
        accuracy=correct / n,
        answered_rate=answered / n,
        hallucination_rate=hallucinated / n,
        chain_validity=valid / n,
        avg_retrievals=retrievals / n,
        accuracy_by_hop=accuracy_by_hop,
        n_questions=n,
    )


def run(out_dir: Path, spec: DataSpec) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = generate(spec)
    results = [evaluate(a, questions, spec) for a in Agent]
    summary = {
        "spec": spec.model_dump(),
        "n_questions": spec.n_questions,
        "results": [r.model_dump() for r in results],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    try:
        from wmq.viz.charts import render_all

        render_all(results, questions, Path("results/figures"))
    except Exception as exc:
        summary["chart_error"] = str(exc)
        raise
    return summary
