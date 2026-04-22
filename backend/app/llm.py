"""Shared LLM, embeddings, Chroma client, and ML helper-model singletons."""
from __future__ import annotations

import logging
from functools import lru_cache

import chromadb
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from .config import settings

logger = logging.getLogger("app.llm")


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    if not settings.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to backend/.env or your environment."
        )
    return ChatGroq(
        model=settings.GROQ_MODEL,
        temperature=settings.LLM_TEMPERATURE,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_chroma_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(settings.CHROMA_DB_PATH))


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder | None:
    """Cross-encoder used to rerank RAG candidates. Returns None if unavailable."""
    try:
        return CrossEncoder(settings.RERANKER_MODEL)
    except Exception:
        logger.exception("Failed to load reranker model %s", settings.RERANKER_MODEL)
        return None


@lru_cache(maxsize=1)
def get_nli_model() -> CrossEncoder | None:
    """Cross-encoder NLI model. Returns 3-way logits: [contradiction, entailment, neutral]."""
    try:
        return CrossEncoder(settings.NLI_MODEL)
    except Exception:
        logger.exception("Failed to load NLI model %s", settings.NLI_MODEL)
        return None
