import math
from dataclasses import dataclass

from ragas_mcp.evaluation import runner
from ragas_mcp.schemas import RagSample


@dataclass
class FakeEvaluationResult:
    scores: list[dict[str, float]]


def _sample(question="q", ground_truth=None):
    return RagSample(question=question, retrieved_contexts=["ctx"], answer="ans", ground_truth=ground_truth)


def test_unknown_metric_is_skipped_with_reason():
    samples = [_sample()]
    resolved, skipped = runner._resolve_metrics(["not_a_real_metric"], samples)
    assert resolved == []
    assert skipped[0].metric == "not_a_real_metric"
    assert "unknown metric" in skipped[0].reason


def test_ground_truth_metric_skipped_when_missing(monkeypatch):
    samples = [_sample(ground_truth=None)]
    resolved, skipped = runner._resolve_metrics(["faithfulness", "context_recall"], samples)
    resolved_keys = [key for key, _ in resolved]
    assert resolved_keys == ["faithfulness"]
    assert skipped[0].metric == "context_recall"
    assert "ground_truth" in skipped[0].reason


def test_ground_truth_metric_included_when_present():
    samples = [_sample(ground_truth="gt")]
    resolved, skipped = runner._resolve_metrics(["context_recall"], samples)
    assert [key for key, _ in resolved] == ["context_recall"]
    assert skipped == []


def test_run_evaluation_computes_aggregate_and_handles_nan(monkeypatch):
    samples = [_sample(question="q1"), _sample(question="q2")]

    fake_result = FakeEvaluationResult(scores=[{"faithfulness": 0.8}, {"faithfulness": float("nan")}])

    def fake_evaluate(*, dataset, metrics, llm, embeddings, show_progress, raise_exceptions):
        return fake_result

    monkeypatch.setattr(runner, "evaluate", fake_evaluate)

    outcome = runner.run_evaluation(samples, metrics=["faithfulness"], llm=object(), embeddings=object())

    assert outcome.samples[0].scores["faithfulness"] == 0.8
    assert outcome.samples[1].scores["faithfulness"] is None
    assert outcome.aggregate_scores["faithfulness"] == 0.8
    assert outcome.skipped_metrics == []


def test_run_evaluation_with_no_resolved_metrics_returns_empty_scores():
    samples = [_sample()]
    outcome = runner.run_evaluation(samples, metrics=["context_recall"], llm=object(), embeddings=object())

    assert outcome.aggregate_scores == {}
    assert outcome.samples[0].scores == {}
    assert outcome.skipped_metrics[0].metric == "context_recall"
