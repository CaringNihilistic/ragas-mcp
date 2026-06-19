from langchain_anthropic import ChatAnthropic
from ragas.llms import LangchainLLMWrapper

from ragas_mcp.config import Settings


def build_judge_llm(settings: Settings) -> LangchainLLMWrapper:
    chat = ChatAnthropic(
        model=settings.judge_model,
        api_key=settings.anthropic_api_key,
        timeout=120,
        max_retries=2,
    )
    return LangchainLLMWrapper(chat)
