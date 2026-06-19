from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class RagSample(BaseModel):
    question: str
    retrieved_contexts: list[str]
    answer: str
    ground_truth: str | None = None


class MetricInfo(BaseModel):
    name: str
    description: str
    requires_llm: bool
    requires_embeddings: bool
    requires_ground_truth: bool


class SkippedMetric(BaseModel):
    metric: str
    reason: str


class SampleScore(BaseModel):
    sample_index: int
    question: str
    scores: dict[str, float | None]


class RunResult(BaseModel):
    run_id: int
    created_at: datetime
    mode: Literal["score", "end_to_end"]
    label: str | None = None
    pipeline_version: str | None = None
    aggregate_scores: dict[str, float]
    per_sample: list[SampleScore]
    skipped_metrics: list[SkippedMetric] = Field(default_factory=list)


class ScoreRequest(BaseModel):
    samples: list[RagSample]
    metrics: list[str] | None = None
    label: str | None = None
    pipeline_version: str | None = None
    metadata: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _non_empty(self):
        if not self.samples:
            raise ValueError("samples must not be empty")
        return self


class EndToEndRequest(BaseModel):
    questions: list[str]
    ground_truths: list[str] | None = None
    retriever: str | None = None
    generator: str | None = None
    retriever_config: dict[str, Any] | None = None
    generator_config: dict[str, Any] | None = None
    metrics: list[str] | None = None
    label: str | None = None
    pipeline_version: str | None = None
    metadata: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate(self):
        if not self.questions:
            raise ValueError("questions must not be empty")
        if self.ground_truths is not None and len(self.ground_truths) != len(self.questions):
            raise ValueError("ground_truths must have the same length as questions")
        return self


class HistoryQuery(BaseModel):
    label: str | None = None
    pipeline_version: str | None = None
    mode: Literal["score", "end_to_end"] | None = None
    limit: int = 20
    offset: int = 0


class RunSummary(BaseModel):
    run_id: int
    created_at: datetime
    mode: Literal["score", "end_to_end"]
    label: str | None = None
    pipeline_version: str | None = None
    aggregate_scores: dict[str, float]
    n_samples: int


class CompareRequest(BaseModel):
    baseline_run_id: int
    candidate_run_id: int
    regression_threshold: float = 0.0


class MetricDelta(BaseModel):
    baseline: float
    candidate: float
    delta: float


class RunComparison(BaseModel):
    baseline: RunSummary
    candidate: RunSummary
    per_metric_delta: dict[str, MetricDelta]
    regressions: list[str]
    improvements: list[str]
    verdict: Literal["improved", "regressed", "mixed", "unchanged"]
