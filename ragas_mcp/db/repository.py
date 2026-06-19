from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ragas_mcp.db.models import MetricDef, Run, Sample, SampleScore


@dataclass
class ScoredSample:
    question: str
    retrieved_contexts: list[str]
    answer: str
    ground_truth: str | None
    scores: dict[str, float | None]


@dataclass
class SkippedMetric:
    metric: str
    reason: str


@dataclass
class EvalOutcome:
    samples: list[ScoredSample]
    aggregate_scores: dict[str, float]
    skipped_metrics: list[SkippedMetric] = field(default_factory=list)


def ensure_metric_defs(session: Session, registry: dict[str, Any]) -> None:
    existing = {m.name for m in session.scalars(select(MetricDef))}
    for key, spec in registry.items():
        if key in existing:
            continue
        session.add(
            MetricDef(
                name=key,
                description=spec.description,
                requires_llm=spec.requires_llm,
                requires_embeddings=spec.requires_embeddings,
                requires_ground_truth=spec.requires_ground_truth,
            )
        )
    session.commit()


def _metric_id_map(session: Session) -> dict[str, int]:
    return {m.name: m.id for m in session.scalars(select(MetricDef))}


def save_run(
    session: Session,
    *,
    mode: str,
    outcome: EvalOutcome,
    label: str | None = None,
    pipeline_version: str | None = None,
    judge_model: str | None = None,
    embedding_backend: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Run:
    metric_ids = _metric_id_map(session)

    run = Run(
        mode=mode,
        label=label,
        pipeline_version=pipeline_version,
        judge_model=judge_model,
        embedding_backend=embedding_backend,
        metadata_json=metadata,
        aggregate_scores_json=outcome.aggregate_scores,
        skipped_metrics_json=[{"metric": s.metric, "reason": s.reason} for s in outcome.skipped_metrics],
    )
    session.add(run)
    session.flush()

    for idx, scored in enumerate(outcome.samples):
        sample = Sample(
            run_id=run.id,
            sample_index=idx,
            question=scored.question,
            retrieved_contexts_json=scored.retrieved_contexts,
            answer=scored.answer,
            ground_truth=scored.ground_truth,
        )
        session.add(sample)
        session.flush()

        for metric_name, score in scored.scores.items():
            metric_id = metric_ids.get(metric_name)
            if metric_id is None:
                continue
            session.add(SampleScore(sample_id=sample.id, metric_id=metric_id, score=score))

    session.commit()
    session.refresh(run)
    return run


def get_run(session: Session, run_id: int) -> Run | None:
    return session.get(Run, run_id)


def list_runs(
    session: Session,
    *,
    label: str | None = None,
    pipeline_version: str | None = None,
    mode: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[Run]:
    stmt = select(Run).order_by(Run.created_at.desc())
    if label is not None:
        stmt = stmt.where(Run.label == label)
    if pipeline_version is not None:
        stmt = stmt.where(Run.pipeline_version == pipeline_version)
    if mode is not None:
        stmt = stmt.where(Run.mode == mode)
    stmt = stmt.offset(offset).limit(limit)
    return list(session.scalars(stmt))


def compare_runs(
    session: Session,
    *,
    baseline_id: int,
    candidate_id: int,
    regression_threshold: float = 0.0,
) -> dict[str, Any]:
    baseline = session.get(Run, baseline_id)
    candidate = session.get(Run, candidate_id)
    if baseline is None:
        raise ValueError(f"run {baseline_id} not found")
    if candidate is None:
        raise ValueError(f"run {candidate_id} not found")

    metrics = set(baseline.aggregate_scores_json) | set(candidate.aggregate_scores_json)
    per_metric_delta: dict[str, dict[str, float]] = {}
    regressions: list[str] = []
    improvements: list[str] = []

    for metric in sorted(metrics):
        b = baseline.aggregate_scores_json.get(metric)
        c = candidate.aggregate_scores_json.get(metric)
        if b is None or c is None:
            continue
        delta = c - b
        per_metric_delta[metric] = {"baseline": b, "candidate": c, "delta": delta}
        if delta < -regression_threshold:
            regressions.append(metric)
        elif delta > regression_threshold:
            improvements.append(metric)

    if regressions and improvements:
        verdict = "mixed"
    elif regressions:
        verdict = "regressed"
    elif improvements:
        verdict = "improved"
    else:
        verdict = "unchanged"

    return {
        "baseline": baseline,
        "candidate": candidate,
        "per_metric_delta": per_metric_delta,
        "regressions": regressions,
        "improvements": improvements,
        "verdict": verdict,
    }
