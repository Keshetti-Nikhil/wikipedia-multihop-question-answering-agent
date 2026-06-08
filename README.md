# wikipedia-multihop-question-answering-agent

![python](https://img.shields.io/badge/python-3.11+-blue)
![tests](https://img.shields.io/badge/tests-12_passing-brightgreen)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
![ruff](https://img.shields.io/badge/lint-ruff-purple)
![scale](https://img.shields.io/badge/questions-250-orange)
![license](https://img.shields.io/badge/license-MIT-green)

A multi-hop question-answering benchmark. Across 250 questions of hop depth 1 to
4, it compares four agent strategies, **single-hop**, **iterative retrieval**,
**query decomposition**, and **self-ask with verification**, and shows the thing
that dominates multi-hop QA in practice: answer accuracy compounds *downward* with
each hop, and only per-hop verification arrests the decay. Deterministic, offline,
sub-second.

## The challenge

"What country is the director of this film from?" needs two hops: find the
director, then find their country. Three hops needs the intermediate to be right
before the next retrieval even makes sense. A single wrong hop poisons everything
downstream, so accuracy on a k-hop question is roughly the per-hop success rate
raised to the k, a geometric collapse. The interesting question is which agent
architecture flattens that curve.

## Use case

Use it to reason about retrieval-augmented reasoning agents: why a single
retrieval pass cannot answer multi-hop questions, why greedy chaining compounds
errors, and what verification buys (and costs) when the alternative is a confident
wrong answer.

## Headline result

250 questions · hop depth 1-4 · per-hop retrieval rank-1 / top-3 / recall = 0.62 / 0.80 / 0.93.

| Agent | Accuracy | Answered | Hallucination | Chain-valid | Retrievals |
|---|---|---|---|---|---|
| single_hop | 0.180 | 1.000 | 0.820 | 0.180 | 1.0 |
| iterative_retrieval | 0.408 | 1.000 | 0.592 | 0.408 | 2.3 |
| query_decomposition | 0.664 | 1.000 | 0.336 | 0.664 | 2.3 |
| self_ask_verify | **0.892** | 0.892 | **0.000** | **0.892** | 4.6 |

Accuracy by hop depth (the compounding curve):

| Agent | 1 hop | 2 hops | 3 hops | 4 hops |
|---|---|---|---|---|
| single_hop | 0.62 | 0.00 | 0.00 | 0.00 |
| iterative_retrieval | 0.62 | 0.42 | 0.32 | 0.15 |
| query_decomposition | 0.83 | 0.59 | 0.62 | 0.55 |
| self_ask_verify | 0.94 | 0.85 | 0.90 | 0.85 |

- **Single-hop answers everything and is wrong 82% of the time**, scoring 0.00 on
  every question past one hop. It is structurally incapable of chaining.
- **Greedy iterative retrieval compounds errors geometrically**: 0.62 at one hop
  collapses to 0.15 at four, because a wrong intermediate dooms every later hop.
- **Decomposition's wider per-hop read flattens the curve** (0.55 even at four
  hops) but still cannot tell a good chain from a bad one, so it hallucinates on a
  third of questions.
- **Verification nearly removes the hop-depth penalty** (0.85 at four hops) and
  hallucinates on zero questions, because it abstains rather than guess when a
  hop's evidence cannot be confirmed. The price is 2x the retrievals and an 11%
  abstention rate.

## Architecture

```mermaid
flowchart LR
    Q[Multi-hop question] --> S{Strategy}
    S -->|single-hop| O1[Retrieve once, answer]
    S -->|iterative| O2[Greedy hop chaining]
    S -->|decomposition| O3[Top-3 read per sub-question]
    S -->|self-ask-verify| O4[Verify each hop or abstain]
    O1 & O2 & O3 & O4 --> M[Accuracy / hallucination / by-hop decay]
```

## Chart gallery

| | | |
|---|---|---|
| ![](results/figures/chart_1.png) | ![](results/figures/chart_2.png) | ![](results/figures/chart_3.png) |
| ![](results/figures/chart_4.png) | ![](results/figures/chart_5.png) | ![](results/figures/chart_6.png) |

## Test pyramid

```
            /\        end-to-end + hallucination/decay claims (test_runner)
           /  \
          /----\      per-strategy hop logic (test_agents)
         /      \
        /--------\    question generation (test_data)
       /__________\   12 tests total
```

## Quickstart

```bash
make install
make test         # 12 tests
make bench-fast   # 120 questions
make bench        # full 250-question run, <1s
```

## What is in the repo

```
src/wmq/
  types.py             DataSpec, AgentResult, Agent enum
  data/generate.py     questions with per-hop retrieval-outcome draws
  models/agents.py     the four strategies as policies over hop outcomes
  bench/ + runner.py   accuracy, hallucination, chain validity, by-hop accuracy
  viz/charts.py        six charts incl. the accuracy-vs-hop-depth decay curve
  cli/main.py          `wmq info` and `wmq bench`
```

## References

1. Yang, Z. et al. (2018). *HotpotQA: A Dataset for Diverse, Explainable Multi-hop QA.* EMNLP.
2. Press, O. et al. (2023). *Measuring and Narrowing the Compositionality Gap in Language Models (Self-Ask).* EMNLP Findings.
3. Trivedi, H. et al. (2023). *Interleaving Retrieval with Chain-of-Thought (IRCoT).* ACL.
4. Khot, T. et al. (2023). *Decomposed Prompting.* ICLR.
5. Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR.

## License

MIT.
