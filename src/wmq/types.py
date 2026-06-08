"""Typed specs and results for the multi-hop QA agent bench."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Agent(StrEnum):
    SINGLE_HOP = "single_hop"
    ITERATIVE = "iterative_retrieval"
    DECOMPOSITION = "query_decomposition"
    SELF_ASK_VERIFY = "self_ask_verify"


class DataSpec(BaseModel):
    n_questions: int = Field(default=250, ge=10)
    max_hops: int = Field(default=4, ge=1, le=8)
    # per-hop retrieval realisation thresholds (nested): gold is rank-1, else in
    # top-3, else merely retrieved (in top-k), else missed entirely.
    p_rank1: float = Field(default=0.62, ge=0.0, le=1.0)
    p_top3: float = Field(default=0.80, ge=0.0, le=1.0)
    p_recall: float = Field(default=0.93, ge=0.0, le=1.0)
    seed: int = Field(default=33199)


class AgentResult(BaseModel):
    agent: Agent
    accuracy: float  # exact-match over all questions (abstention counts as miss)
    answered_rate: float
    hallucination_rate: float  # answered but wrong
    chain_validity: float  # all hops correct
    avg_retrievals: float
    accuracy_by_hop: dict[int, float]
    n_questions: int
