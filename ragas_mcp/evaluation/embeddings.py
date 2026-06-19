from ragas.embeddings import LangchainEmbeddingsWrapper

from ragas_mcp.config import Settings
from ragas_mcp.errors import ConfigError


def build_embeddings(settings: Settings) -> LangchainEmbeddingsWrapper:
    if settings.embedding_backend == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        backend = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    elif settings.embedding_backend == "openai":
        if not settings.openai_api_key:
            raise ConfigError("EMBEDDING_BACKEND=openai requires OPENAI_API_KEY")
        from langchain_openai import OpenAIEmbeddings

        backend = OpenAIEmbeddings(api_key=settings.openai_api_key, model=settings.embedding_model)
    elif settings.embedding_backend == "voyage":
        if not settings.voyage_api_key:
            raise ConfigError("EMBEDDING_BACKEND=voyage requires VOYAGE_API_KEY")
        from langchain_voyageai import VoyageAIEmbeddings

        backend = VoyageAIEmbeddings(voyage_api_key=settings.voyage_api_key, model=settings.embedding_model)
    else:
        raise ConfigError(f"unknown embedding backend: {settings.embedding_backend}")

    return LangchainEmbeddingsWrapper(backend)
