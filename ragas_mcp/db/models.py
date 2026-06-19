from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class MetricDef(Base):
    __tablename__ = "metric_def"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    description: Mapped[str] = mapped_column(String, default="")
    requires_llm: Mapped[bool] = mapped_column(default=False)
    requires_embeddings: Mapped[bool] = mapped_column(default=False)
    requires_ground_truth: Mapped[bool] = mapped_column(default=False)


class Run(Base):
    __tablename__ = "run"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    mode: Mapped[str] = mapped_column(String, nullable=False)
    label: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    pipeline_version: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    judge_model: Mapped[str | None] = mapped_column(String, nullable=True)
    embedding_backend: Mapped[str | None] = mapped_column(String, nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    aggregate_scores_json: Mapped[dict] = mapped_column(JSON, default=dict)
    skipped_metrics_json: Mapped[list | None] = mapped_column(JSON, nullable=True)

    samples: Mapped[list["Sample"]] = relationship(back_populates="run", cascade="all, delete-orphan")


class Sample(Base):
    __tablename__ = "sample"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("run.id"), index=True, nullable=False)
    sample_index: Mapped[int] = mapped_column(Integer, nullable=False)
    question: Mapped[str] = mapped_column(String, nullable=False)
    retrieved_contexts_json: Mapped[list] = mapped_column(JSON, default=list)
    answer: Mapped[str] = mapped_column(String, default="")
    ground_truth: Mapped[str | None] = mapped_column(String, nullable=True)

    run: Mapped["Run"] = relationship(back_populates="samples")
    scores: Mapped[list["SampleScore"]] = relationship(back_populates="sample", cascade="all, delete-orphan")


class SampleScore(Base):
    __tablename__ = "sample_score"
    __table_args__ = (UniqueConstraint("sample_id", "metric_id", name="uq_sample_metric"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sample_id: Mapped[int] = mapped_column(ForeignKey("sample.id"), index=True, nullable=False)
    metric_id: Mapped[int] = mapped_column(ForeignKey("metric_def.id"), index=True, nullable=False)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)

    sample: Mapped["Sample"] = relationship(back_populates="scores")
    metric: Mapped["MetricDef"] = relationship()
