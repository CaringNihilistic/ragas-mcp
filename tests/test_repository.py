import pytest

from ragas_mcp.db.repository import EvalOutcome, ScoredSample, SkippedMetric, compare_runs, get_run, list_runs, save_run


def _outcome(faithfulness_scores: list[float]) -> EvalOutcome:
    samples = [
        ScoredSample(
            question=f"q{i}",
            retrieved_contexts=["ctx"],
            answer="answer",
            ground_truth=None,
            scores={"faithfulness": score},
        )
        for i, score in enumerate(faithfulness_scores)
    ]
    aggregate = {"faithfulness": sum(faithfulness_scores) / len(faithfulness_scores)}
    return EvalOutcome(samples=samples, aggregate_scores=aggregate, skipped_metrics=[SkippedMetric(metric="context_recall", reason="no ground truth")])


def test_save_and_get_run_round_trip(db_session):
    outcome = _outcome([0.8, 0.9])
    run = save_run(db_session, mode="score", outcome=outcome, label="v1")

    fetched = get_run(db_session, run.id)
    assert fetched is not None
    assert fetched.mode == "score"
    assert fetched.label == "v1"
    assert fetched.aggregate_scores_json["faithfulness"] == pytest.approx(0.85)
    assert len(fetched.samples) == 2
    assert fetched.samples[0].scores[0].score == 0.8
    assert fetched.skipped_metrics_json == [{"metric": "context_recall", "reason": "no ground truth"}]


def test_list_runs_filters_by_label(db_session):
    save_run(db_session, mode="score", outcome=_outcome([0.5]), label="alpha")
    save_run(db_session, mode="score", outcome=_outcome([0.6]), label="beta")
    save_run(db_session, mode="end_to_end", outcome=_outcome([0.7]), label="alpha")

    alpha_runs = list_runs(db_session, label="alpha")
    assert len(alpha_runs) == 2

    score_runs = list_runs(db_session, mode="score")
    assert len(score_runs) == 2


def test_compare_runs_detects_regression(db_session):
    baseline = save_run(db_session, mode="score", outcome=_outcome([0.9, 0.9]))
    candidate = save_run(db_session, mode="score", outcome=_outcome([0.5, 0.5]))

    result = compare_runs(db_session, baseline_id=baseline.id, candidate_id=candidate.id, regression_threshold=0.05)

    assert result["verdict"] == "regressed"
    assert "faithfulness" in result["regressions"]
    assert result["per_metric_delta"]["faithfulness"]["delta"] < 0


def test_compare_runs_detects_improvement(db_session):
    baseline = save_run(db_session, mode="score", outcome=_outcome([0.5]))
    candidate = save_run(db_session, mode="score", outcome=_outcome([0.9]))

    result = compare_runs(db_session, baseline_id=baseline.id, candidate_id=candidate.id)

    assert result["verdict"] == "improved"
    assert "faithfulness" in result["improvements"]
