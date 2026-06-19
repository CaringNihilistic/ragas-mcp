from dataclasses import dataclass
from typing import Any, Callable

from ragas.metrics import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextEntityRecall,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)


@dataclass
class MetricSpec:
    name: str
    description: str
    factory: Callable[[], Any]
    requires_llm: bool
    requires_embeddings: bool
    requires_ground_truth: bool


METRIC_REGISTRY: dict[str, MetricSpec] = {
    "faithfulness": MetricSpec(
        name="faithfulness",
        description="How factually consistent the answer is with the retrieved contexts.",
        factory=Faithfulness,
        requires_llm=True,
        requires_embeddings=False,
        requires_ground_truth=False,
    ),
    "answer_relevancy": MetricSpec(
        name="answer_relevancy",
        description="How relevant the answer is to the question.",
        factory=AnswerRelevancy,
        requires_llm=True,
        requires_embeddings=True,
        requires_ground_truth=False,
    ),
    "context_precision": MetricSpec(
        name="context_precision",
        description="Whether relevant items in the retrieved contexts are ranked higher, vs. a reference answer.",
        # default metric name on this class ("llm_context_precision_with_reference")
        # doesn't match our registry key, so pin it explicitly to keep result
        # columns consistent with the keys exposed by list_metrics().
        factory=lambda: LLMContextPrecisionWithReference(name="context_precision"),
        requires_llm=True,
        requires_embeddings=False,
        requires_ground_truth=True,
    ),
    "context_recall": MetricSpec(
        name="context_recall",
        description="Whether the retrieved contexts contain the information needed to support the reference answer.",
        factory=LLMContextRecall,
        requires_llm=True,
        requires_embeddings=False,
        requires_ground_truth=True,
    ),
    "answer_correctness": MetricSpec(
        name="answer_correctness",
        description="Combined factual and semantic correctness of the answer against the reference answer.",
        factory=AnswerCorrectness,
        requires_llm=True,
        requires_embeddings=True,
        requires_ground_truth=True,
    ),
    "context_entity_recall": MetricSpec(
        name="context_entity_recall",
        description="Recall of entities present in the reference answer that also appear in the retrieved contexts.",
        factory=ContextEntityRecall,
        requires_llm=True,
        requires_embeddings=False,
        requires_ground_truth=True,
    ),
}


def default_metric_keys() -> list[str]:
    return list(METRIC_REGISTRY)
