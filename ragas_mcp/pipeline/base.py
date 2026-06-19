import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class Retriever(ABC):
    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any]) -> "Retriever": ...

    @abstractmethod
    async def retrieve(self, question: str) -> list[str]: ...


class Generator(ABC):
    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any]) -> "Generator": ...

    @abstractmethod
    async def generate(self, question: str, contexts: list[str]) -> str: ...


@dataclass
class PipelineSample:
    question: str
    retrieved_contexts: list[str]
    answer: str
    ground_truth: str | None


class RagPipeline:
    def __init__(self, retriever: Retriever, generator: Generator, *, max_concurrency: int = 5):
        self.retriever = retriever
        self.generator = generator
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def _run_one(self, question: str, ground_truth: str | None) -> PipelineSample:
        async with self._semaphore:
            contexts = await self.retriever.retrieve(question)
            answer = await self.generator.generate(question, contexts)
            return PipelineSample(
                question=question,
                retrieved_contexts=contexts,
                answer=answer,
                ground_truth=ground_truth,
            )

    async def run_many(self, questions: list[str], ground_truths: list[str | None]) -> list[PipelineSample]:
        tasks = [self._run_one(q, gt) for q, gt in zip(questions, ground_truths)]
        return await asyncio.gather(*tasks)
