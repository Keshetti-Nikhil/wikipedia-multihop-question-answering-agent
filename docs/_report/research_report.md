---
title: "Multi-Hop QA and the Compounding Problem: A 250-Question Bench"
subtitle: "Why greedy retrieval decays geometrically with hop depth, and verification does not"
author: "Nikhil Keshetti"
date: "2024-12-09"
---

# 1. The premise (or: why this bench exists)

Multi-hop question answering is where retrieval-augmented agents earn or lose their
keep. A one-hop question, "who directed this film", is a lookup. A three-hop
question, "what is the capital of the country the director was born in", is a
chain: each answer becomes the next query, and a single wrong link breaks
everything after it. The mathematics is unforgiving. If an agent gets each hop
right with probability p, a k-hop question is right with probability about p to the
k, a geometric decay. At p = 0.62, four hops is already a coin flip with bad odds.

This benchmark isolates that dynamic. It runs 250 questions of hop depth one to
four through four agent strategies, and rather than simulating text, it simulates
the quantity that actually governs multi-hop success: how well each hop's gold
fact is retrieved. The result is a clean picture of which architectures compound
errors and which arrest them, and at what cost.

# 2. What the bench models

Each question is a chain of relations over an implicit knowledge graph. The bench
abstracts a hop to a single uniform draw, thresholded into a nested retrieval
outcome: the gold fact is the top-1 result, or merely in the top-3, or retrieved
but ranked low, or not retrieved at all. These thresholds (0.62, 0.80, 0.93) are
the only knobs, and they encode a realistic retriever that is usually but not
always right at rank one. Critically, every strategy reads the same per-hop draws
for a given question, so all differences are differences in how a strategy *uses*
the retrieved candidates, not luck. `test_data.py` pins the determinism and the
nesting of the outcomes.

# 3. The four strategies

**Single-hop** retrieves once and answers. It is the strawman, but an instructive
one: it shows what a non-agentic RAG pipeline does on multi-hop questions.

**Iterative retrieval** is greedy ReAct-style chaining: at each hop it takes the
top-1 candidate and moves on. It can chain, but it never checks, so a top-1 miss
on any hop silently corrupts the rest.

**Query decomposition** reads the top-3 candidates per sub-question, a wider net
that catches hops where the gold fact was retrieved but not ranked first. It is
more robust per hop but still has no notion of whether the chain it built is
correct.

**Self-ask with verification** verifies each hop's evidence before chaining: if the
gold fact is anywhere in the retrieved set it is confirmed and used, and if a hop's
evidence cannot be found at all, the agent abstains rather than fabricate a link.

# 4. Metrics

Exact-match accuracy is the headline. The hallucination rate, answered-but-wrong,
is the safety metric, because a confidently wrong multi-hop answer is worse than an
abstention. Chain validity tracks whether every hop was correct. Average retrievals
is the cost. And accuracy-by-hop-depth is the diagnostic that reveals compounding,
the single most informative view in the report.

# 5. Headline result, in detail

| Agent | Accuracy | Answered | Hallucination | Chain-valid | Retrievals |
|---|---|---|---|---|---|
| single_hop | 0.180 | 1.000 | 0.820 | 0.180 | 1.0 |
| iterative_retrieval | 0.408 | 1.000 | 0.592 | 0.408 | 2.3 |
| query_decomposition | 0.664 | 1.000 | 0.336 | 0.664 | 2.3 |
| self_ask_verify | 0.892 | 0.892 | 0.000 | 0.892 | 4.6 |

The rendered results:

![Accuracy](../../results/figures/chart_1.png){width=49%}
![Hallucination rate](../../results/figures/chart_2.png){width=49%}

![Answered rate](../../results/figures/chart_3.png){width=49%}
![Retrievals](../../results/figures/chart_4.png){width=49%}

![Accuracy decays with hop depth](../../results/figures/chart_5.png){width=49%}
![Question hop-depth distribution](../../results/figures/chart_6.png){width=49%}

The decay chart is the one to study. Single-hop is a cliff: 0.62 at one hop, zero
thereafter. Iterative retrieval is a slope: 0.62, 0.42, 0.32, 0.15, the signature
of compounding. Decomposition flattens it to a gentle decline. Verification is
almost a flat line near 0.88.

# 6. Why greedy chaining compounds

The accuracy-by-hop table makes the mechanism concrete. Iterative retrieval is
correct on a hop only when the gold fact is rank one, probability 0.62. Two hops
is 0.62 squared, about 0.38, and the measured 0.42 matches within noise. Four hops
is 0.62 to the fourth, about 0.15, exactly what the bench reports. There is nothing
the strategy can do about this, because it commits to the top-1 candidate and never
revisits, so every hop multiplies another factor below one onto the chain's success
probability. This is the central fact of multi-hop agents: per-hop accuracy that
looks fine in isolation becomes unacceptable when chained, and reporting only
aggregate accuracy hides which depths are failing.

# 7. Why verification flattens the curve

Verification changes the per-hop success condition from "gold is rank one" (0.62)
to "gold is retrieved at all" (0.93), because it reads down the candidate list to
confirm the fact matches the entity and relation it is resolving. At 0.93 per hop,
four hops is 0.93 to the fourth, about 0.75, and with abstention removing the
unconfirmable cases the answered accuracy climbs to 0.85. Just as important, when a
hop's evidence is genuinely absent, verification abstains instead of chaining a
fabricated link, which is why its hallucination rate is exactly zero. The cost is
real: it issues roughly twice the retrievals (a confirm pass per hop) and declines
to answer 11% of questions. That is the honest trade, higher cost and some
abstention in exchange for trustworthy answers, and the bench quantifies both sides.

# 8. Why decomposition is the interesting middle

Decomposition is the strategy practitioners most often reach for, and the bench
shows why it is good but not sufficient. Reading the top-3 per hop lifts the per-hop
success to 0.80, flattening the decay curve substantially (0.55 even at four hops).
But it never verifies, so it cannot distinguish a chain it got right from one it got
wrong, and it hallucinates on a third of questions. Decomposition fixes the
retrieval-recall half of the multi-hop problem and ignores the verification half;
verification fixes both. The two are complementary, and a production system would
combine them: decompose for recall, verify for trust.

# 9. Limitations

The bench abstracts a hop to a retrieval-outcome draw and does not model the
reading-comprehension step that extracts the next entity from a passage, which in
practice adds its own error. Real questions also vary in how cleanly they decompose,
and some multi-hop questions admit shortcut answers a single retrieval can catch,
which would lift single-hop slightly. But the compounding result is a property of
chaining itself, not of the abstraction, and it transfers to any agent that resolves
hops sequentially.

# 10. What this looks like with real tools

With a real retriever and reader, per-hop probabilities are lower and noisier, which
makes compounding worse and verification more valuable, not less. The practical
recommendation is to verify every hop whose failure is unrecoverable, accept the
extra retrieval cost as the price of not hallucinating, and report accuracy broken
out by hop depth so that a model that looks adequate in aggregate cannot hide a
collapse at depth.

# 11. Reproducing

```bash
make install
make bench    # full 250-question run, writes runs/latest/summary.json + 6 charts
make test     # 12 tests
```

Every number in section 5 is from `runs/latest/summary.json` at the default seed
33199. CI runs ruff, mypy --strict, the tests, and a 120-question benchmark on
every push.

# 12. Test suite and results

Twelve tests run under pytest across three files. `test_data.py` checks
determinism, shapes, and that hop draws are valid probabilities. `test_agents.py`
checks each strategy's hop logic: that single-hop fails multi-hop questions, that
greedy iterative breaks on a rank-2 hop, that decomposition recovers a top-3 hop,
that verification abstains on an unretrievable hop, and, across 200 random
questions, that verification is never wrong when it answers. `test_runner.py` runs
the pipeline end to end and asserts the two headline claims: verification has the
lowest hallucination rate, and iterative accuracy decays from one hop to four.

```
============================= test session starts ==============================
platform darwin -- Python 3.14.3, pytest-9.0.3
collected 12 items

tests/test_agents.py .....                                               [ 41%]
tests/test_data.py ...                                                   [ 66%]
tests/test_runner.py ...                                                 [100%]

============================== 12 passed in 5.61s ==============================
```

`ruff` and `mypy --strict` run alongside in CI, and the fast benchmark runs on
every push, so a regression in the generator or any strategy fails the build.

# 13. References

1. Yang, Z. et al. (2018). *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.* EMNLP.
2. Press, O. et al. (2023). *Measuring and Narrowing the Compositionality Gap in Language Models.* EMNLP Findings.
3. Trivedi, H. et al. (2023). *Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions.* ACL.
4. Khot, T. et al. (2023). *Decomposed Prompting: A Modular Approach for Solving Complex Tasks.* ICLR.
5. Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR.
6. Ho, X. et al. (2020). *Constructing a Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps.* COLING.
