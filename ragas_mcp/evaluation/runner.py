import math
from functools import partial

import anyio
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper

from ragas_mcp.db.repository import EvalOutcome, ScoredSample, SkippedMetric
from ragas_mcp.evaluation.metrics import METRIC_REGISTRY, MetricSpec, default_metric_keys
from ragas_mcp.schemas import RagSample


def _resolve_metrics(
    requested: list[str] | None, samples: list[RagSample]
) -> tuple[list[tuple[str, MetricSpec]], list[SkippedMetric]]:
    keys = requested if requested is not None else default_metric_keys()
    has_ground_truth = all(s.ground_truth for s in samples)

    resolved: list[tuple[str, MetricSpec]] = []
    skipped: list[SkippedMetric] = []
    for key in keys:
        spec = METRIC_REGISTRY.get(key)
        if spec is None:
            skipped.append(SkippedMetric(metric=key, reason=f"unknown metric, valid keys: {default_metric_keys()}"))
            continue
        if spec.requires_ground_truth and not has_ground_truth:
            skipped.append(SkippedMetric(metric=key, reason="requires ground_truth on every sample"))
            continue
        resolved.append((key, spec))
    return resolved, skipped


def _clean_score(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return float(value)


def run_evaluation(
    samples: list[RagSample],
    *,
    metrics: list[str] | None,
    llm: LangchainLLMWrapper,
    embeddings: LangchainEmbeddingsWrapper,
) -> EvalOutcome:
    resolved, skipped = _resolve_metrics(metrics, samples)

    if not resolved:
        scored = [
            ScoredSample(
                question=s.question,
                retrieved_contexts=s.retrieved_contexts,
                answer=s.answer,
                ground_truth=s.ground_truth,
                scores={},
            )
            for s in samples
        ]
        return EvalOutcome(samples=scored, aggregate_scores={}, skipped_metrics=skipped)

    ragas_dataset = EvaluationDataset(
        [
            SingleTurnSample(
                user_input=s.question,
                retrieved_contexts=s.retrieved_contexts,
                response=s.answer,
                reference=s.ground_truth,
            )
            for s in samples
        ]
    )
    metric_instances = [spec.factory() for _, spec in resolved]
    registry_keys = [key for key, _ in resolved]

    result = evaluate(
        dataset=ragas_dataset,
        metrics=metric_instances,
        llm=llm,
        embeddings=embeddings,
        show_progress=False,
        raise_exceptions=False,
    )

    score_rows = result.scores
    scored_samples: list[ScoredSample] = []
    for sample, row in zip(samples, score_rows):
        scores = {key: _clean_score(row.get(metric.name)) for key, metric in zip(registry_keys, metric_instances)}
        scored_samples.append(
            ScoredSample(
                question=sample.question,
                retrieved_contexts=sample.retrieved_contexts,
                answer=sample.answer,
                ground_truth=sample.ground_truth,
                scores=scores,
            )
        )

    aggregate_scores: dict[str, float] = {}
    for key in registry_keys:
        values = [s.scores[key] for s in scored_samples if s.scores.get(key) is not None]
        if values:
            aggregate_scores[key] = sum(values) / len(values)

    return EvalOutcome(samples=scored_samples, aggregate_scores=aggregate_scores, skipped_metrics=skipped)


async def run_evaluation_async(
    samples: list[RagSample],
    *,
    metrics: list[str] | None,
    llm: LangchainLLMWrapper,
    embeddings: LangchainEmbeddingsWrapper,
) -> EvalOutcome:
    fn = partial(run_evaluation, samples, metrics=metrics, llm=llm, embeddings=embeddings)
    return await anyio.to_thread.run_sync(fn)
