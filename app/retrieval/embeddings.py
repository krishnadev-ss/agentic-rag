from __future__ import annotations

from typing import Any

from llama_index.core import Settings as LlamaSettings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding

from app.core.config import Settings


def build_embedding_model(settings: Settings) -> Any:
    if settings.embedding_provider == "local" or not settings.effective_openai_key:
        model = HuggingFaceEmbedding(model_name=settings.local_embedding_model)
    else:
        model = OpenAIEmbedding(
            api_key=settings.effective_openai_key,
            model=settings.openai_embedding_model,
        )
    LlamaSettings.embed_model = model
    return model


def infer_embedding_dimension(settings: Settings) -> int:
    if settings.embedding_provider == "local" or not settings.effective_openai_key:
        return 384
    if settings.openai_embedding_model == "text-embedding-3-large":
        return 3072
    return 1536
