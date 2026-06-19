import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from mcp.server.fastmcp import Context, FastMCP

from ragas_mcp.config import Settings, get_settings
from ragas_mcp.db.repository import (
    compare_runs,
    ensure_metric_defs,
    get_run,
    list_runs,
    save_run,
)
from ragas_mcp.db.session import make_session_factory
from ragas_mcp.errors import RagasMcpError
from ragas_mcp.evaluation.embeddings import build_embeddings
from ragas_mcp.evaluation.judge import build_judge_llm
from ragas_mcp.evaluation.metrics import METRIC_REGISTRY
from ragas_mcp.evaluation.runner import run_evaluation_async
from ragas_mcp.schemas import (
    CompareRequest,
    EndToEndRequest,
    HistoryQuery,
    MetricDelta,
    MetricInfo,
    RunComparison,
    RunResult,
    RunSummary,
    SampleScore,
    ScoreRequest,
    SkippedMetric,
)

logger = logging.getLogger("ragas_mcp")


@dataclass
class AppContext:
    settings: Settings
    judge_llm: object
    embeddings: object
    session_factory: object


@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
    settings = get_settings()
    judge_llm = build_judge_llm(settings)
    embeddings = build_embeddings(settings)
    session_factory = make_session_factory(settings.db_path)

    with session_factory() as session:
        ensure_metric_defs(session, METRIC_REGISTRY)

    logger.info("ragas-mcp ready (judge=%s, embeddings=%s)", settings.judge_model, settings.embedding_backend)
    yield AppContext(
        settings=settings,
        judge_llm=judge_llm,
        embeddings=embeddings,
        session_factory=session_factory,
    )


mcp = FastMCP("ragas-mcp", lifespan=app_lifespan)


def _app_ctx(ctx: Context) -> AppContext:
    return ctx.request_context.lifespan_context


def _run_to_result(run) -> RunResult:
    sample_scores = []
    for sample in sorted(run.samples, key=lambda s: s.sample_index):
        scores = {sc.metric.name: sc.score for sc in sample.scores}
        sample_scores.append(SampleScore(sample_index=sample.sample_index, question=sample.question, scores=scores))

    skipped = [SkippedMetric(**s) for s in (run.skipped_metrics_json or [])]

    return RunResult(
        run_id=run.id,
        created_at=run.created_at,
        mode=run.mode,
        label=run.label,
        pipeline_version=run.pipeline_version,
        aggregate_scores=run.aggregate_scores_json,
        per_sample=sample_scores,
        skipped_metrics=skipped,
    )


def _run_to_summary(run) -> RunSummary:
    return RunSummary(
        run_id=run.id,
        created_at=run.created_at,
        mode=run.mode,
        label=run.label,
        pipeline_version=run.pipeline_version,
        aggregate_scores=run.aggregate_scores_json,
        n_samples=len(run.samples),
    )


@mcp.tool()
def list_metrics() -> list[MetricInfo]:
    """List all RAGAS metrics this server can compute, and what each one requires."""
    return [
        MetricInfo(
            name=spec.name,
            description=spec.description,
            requires_llm=spec.requires_llm,
            requires_embeddings=spec.requires_embeddings,
            requires_ground_truth=spec.requires_ground_truth,
        )
        for spec in METRIC_REGISTRY.values()
    ]


@mcp.tool()
async def score_rag_output(req: ScoreRequest, ctx: Context) -> RunResult:
    """Score pre-generated RAG outputs (question/contexts/answer[/ground_truth]) with RAGAS metrics."""
    app_ctx = _app_ctx(ctx)
    try:
        outcome = await run_evaluation_async(
            req.samples,
            metrics=req.metrics,
            llm=app_ctx.judge_llm,
            embeddings=app_ctx.embeddings,
        )
    except Exception as exc:
        raise RagasMcpError(f"evaluation failed: {exc}") from exc

    with app_ctx.session_factory() as session:
        run = save_run(
            session,
            mode="score",
            outcome=outcome,
            label=req.label,
            pipeline_version=req.pipeline_version,
            judge_model=app_ctx.settings.judge_model,
            embedding_backend=app_ctx.settings.embedding_backend,
            metadata=req.metadata,
        )
        return _run_to_result(run)


@mcp.tool()
async def run_end_to_end_eval(req: EndToEndRequest, ctx: Context) -> RunResult:
    """Run a configured retriever+generator pipeline on questions, then score the results with RAGAS."""
    from ragas_mcp.pipeline.registry import build_generator, build_retriever
    from ragas_mcp.pipeline.base import RagPipeline
    from ragas_mcp.schemas import RagSample

    app_ctx = _app_ctx(ctx)
    settings = app_ctx.settings

    retriever_key = req.retriever or settings.default_retriever
    generator_key = req.generator or settings.default_generator
    if not retriever_key or not generator_key:
        raise RagasMcpError(
            "no retriever/generator specified and no DEFAULT_RETRIEVER/DEFAULT_GENERATOR configured"
        )

    retriever = build_retriever(retriever_key, req.retriever_config or {})
    generator = build_generator(generator_key, req.generator_config or {})
    pipeline = RagPipeline(retriever, generator, max_concurrency=settings.max_concurrency)

    ground_truths = req.ground_truths or [None] * len(req.questions)
    raw_samples = await pipeline.run_many(req.questions, ground_truths)
    samples = [RagSample(**s.__dict__) for s in raw_samples]

    try:
        outcome = await run_evaluation_async(
            samples,
            metrics=req.metrics,
            llm=app_ctx.judge_llm,
            embeddings=app_ctx.embeddings,
        )
    except Exception as exc:
        raise RagasMcpError(f"evaluation failed: {exc}") from exc

    with app_ctx.session_factory() as session:
        run = save_run(
            session,
            mode="end_to_end",
            outcome=outcome,
            label=req.label,
            pipeline_version=req.pipeline_version,
            judge_model=settings.judge_model,
            embedding_backend=settings.embedding_backend,
            metadata=req.metadata,
        )
        return _run_to_result(run)


@mcp.tool()
def get_run_history(req: HistoryQuery, ctx: Context) -> list[RunSummary]:
    """List past evaluation runs, optionally filtered by label/pipeline_version/mode, newest first."""
    app_ctx = _app_ctx(ctx)
    with app_ctx.session_factory() as session:
        runs = list_runs(
            session,
            label=req.label,
            pipeline_version=req.pipeline_version,
            mode=req.mode,
            limit=req.limit,
            offset=req.offset,
        )
        return [_run_to_summary(r) for r in runs]


@mcp.tool()
def get_run_detail(run_id: int, ctx: Context) -> RunResult:
    """Get full per-sample scores and artifacts for a single past run."""
    app_ctx = _app_ctx(ctx)
    with app_ctx.session_factory() as session:
        run = get_run(session, run_id)
        if run is None:
            raise RagasMcpError(f"run {run_id} not found")
        return _run_to_result(run)


@mcp.tool()
def compare_runs_tool(req: CompareRequest, ctx: Context) -> RunComparison:
    """Compare two past runs metric-by-metric and flag regressions/improvements."""
    app_ctx = _app_ctx(ctx)
    with app_ctx.session_factory() as session:
        try:
            result = compare_runs(
                session,
                baseline_id=req.baseline_run_id,
                candidate_id=req.candidate_run_id,
                regression_threshold=req.regression_threshold,
            )
        except ValueError as exc:
            raise RagasMcpError(str(exc)) from exc

        return RunComparison(
            baseline=_run_to_summary(result["baseline"]),
            candidate=_run_to_summary(result["candidate"]),
            per_metric_delta={k: MetricDelta(**v) for k, v in result["per_metric_delta"].items()},
            regressions=result["regressions"],
            improvements=result["improvements"],
            verdict=result["verdict"],
        )


@mcp.resource("ragas://metrics")
def metrics_resource() -> list[dict]:
    """Browsable mirror of list_metrics()."""
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "requires_llm": spec.requires_llm,
            "requires_embeddings": spec.requires_embeddings,
            "requires_ground_truth": spec.requires_ground_truth,
        }
        for spec in METRIC_REGISTRY.values()
    ]


@mcp.resource("ragas://config")
def config_resource() -> dict:
    """Effective server config, with secrets redacted."""
    settings = get_settings()
    return {
        "judge_model": settings.judge_model,
        "embedding_backend": settings.embedding_backend,
        "embedding_model": settings.embedding_model,
        "db_path": settings.db_path,
        "max_concurrency": settings.max_concurrency,
        "default_retriever": settings.default_retriever,
        "default_generator": settings.default_generator,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    mcp.run()


if __name__ == "__main__":
    main()
