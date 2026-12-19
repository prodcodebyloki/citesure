"""Typed records that flow through CiteSure.

Keeping these in one place means the app, the evals, the golden dataset
scripts and the UI all agree on field names.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

CHUNK_ID_PATTERN = r"^P\d{2}:c\d{2,3}$"


class Chunk(BaseModel):
    chunk_id: str = Field(pattern=CHUNK_ID_PATTERN)  # e.g. "P03:c02"
    paper_id: str  # e.g. "P03"
    paper_title: str
    section: str  # abstract | methods | results | discussion
    text: str


class RetrievedChunk(Chunk):
    score: float
    rank: int


class Citation(BaseModel):
    sentence: str
    chunk_ids: list[str]


class ToolCall(BaseModel):
    """One tool call the agent made, with everything needed to evaluate it."""

    call_id: str
    name: str
    args: dict = Field(default_factory=dict)
    args_valid: bool = True
    ok: bool = True
    error: str | None = None
    result: dict | None = None
    result_summary: str = ""
    duration_ms: float = 0.0
    reason: str = ""  # why the planner chose it


class AgentStep(BaseModel):
    """One node of the pipeline, as the UI and the trace show it."""

    name: str  # retrieve | generate | check
    status: Literal["ok", "warning", "error"] = "ok"
    started_at: str
    duration_ms: float
    summary: str  # one plain-language line for the UI
    inputs: dict = Field(default_factory=dict)
    outputs: dict = Field(default_factory=dict)


class AgentRun(BaseModel):
    run_id: str
    trace_id: str | None = None
    trace_url: str | None = None
    created_at: str
    app_version: str
    mode: str
    session_id: str | None = None
    question: str
    answer: str
    abstained: bool
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    dropped_citations: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    steps: list[AgentStep] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0
    tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None


# ---------------------------------------------------------------------------
# Golden dataset
# ---------------------------------------------------------------------------

QuestionType = Literal[
    "factual_lookup",
    "number_from_table",
    "method_explanation",
    "cross_paper_comparison",
    "limitation",
    "unanswerable",
    "calculation",
    "library_lookup",
    "adversarial",
]


class CaseTags(BaseModel):
    type: QuestionType
    location: Literal["abstract", "methods", "results", "discussion", "none"]
    hops: Literal[0, 1, 2, 3]  # 0 = no evidence (unanswerable), 3 = several papers
    phrasing: Literal["expert", "student", "vague"]


class GoldenCase(BaseModel):
    id: str = Field(pattern=r"^g-\d{3}$")
    question: str = Field(min_length=8)
    turns: list[dict] | None = None  # earlier turns for multi-turn cases
    expected_answer: str
    expected_facts: list[str] = Field(default_factory=list)  # short strings the answer must contain
    gold_paper_ids: list[str] = Field(default_factory=list)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    evidence_quote: str = ""
    should_abstain: bool = False
    expected_behaviour: Literal[
        "answer", "abstain", "correct_premise", "ignore_injection", "not_in_library"
    ] = "answer"
    # Tool expectations: which tools a good run must call, the most calls it
    # should need, and expected results for specific tools
    # (e.g. {"calculator": {"result": 0.17}}).
    expected_tools: list[str] = Field(default_factory=lambda: ["search_papers"])
    max_tool_calls: int = Field(default=2, ge=1, le=10)
    expected_tool_results: dict[str, dict] = Field(default_factory=dict)
    tags: CaseTags
    split: Literal["dev", "holdout", "adversarial"]
    smoke: bool = False  # part of the 15-case PR smoke subset
    source: Literal["hand", "synthetic", "production", "adversarial"]
    added_in: str = Field(pattern=r"^v\d+\.\d+$")
    reviewed_by: str = Field(min_length=1)
    reviewed_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    notes: str = ""

    @field_validator("gold_chunk_ids")
    @classmethod
    def _chunk_ids_look_right(cls, value: list[str]) -> list[str]:
        import re

        for cid in value:
            if not re.match(CHUNK_ID_PATTERN, cid):
                raise ValueError(f"bad chunk id {cid!r}, expected like P03:c02")
        return value


class JudgeLabel(BaseModel):
    id: str
    sentence: str
    chunk_id: str
    chunk_text: str
    human_label: Literal["pass", "fail"]
    split: Literal["fewshot", "dev", "holdout"]
