"""Builds the LLM and embedder from environment variables.

RAG_MODE=offline (default)  OfflineLLM + HashingEmbedder: no model, runs anywhere, used in CI
RAG_MODE=api                any OpenAI-compatible server (Ollama by default)

API settings: RAG_BASE_URL (default http://localhost:11434/v1), RAG_API_KEY, RAG_CHAT_MODEL (llama3.1),
RAG_EMBED_MODEL (nomic-embed-text), RAG_VISION_MODEL (optional, e.g. llava; enables image captioning).
"""
from __future__ import annotations

import os

from .embeddings import ApiEmbedder, HashingEmbedder
from .kb import KnowledgeBase
from .llm import ApiLLM, OfflineLLM


def mode() -> str:
    return os.getenv("RAG_MODE", "offline").lower()


def build_llm():
    if mode() == "api":
        return ApiLLM(os.getenv("RAG_BASE_URL", "http://localhost:11434/v1"),
                      os.getenv("RAG_CHAT_MODEL", "llama3.1"),
                      api_key=os.getenv("RAG_API_KEY", ""),
                      vision_model=os.getenv("RAG_VISION_MODEL") or None)
    return OfflineLLM()


def build_embedder():
    if mode() == "api":
        return ApiEmbedder(os.getenv("RAG_BASE_URL", "http://localhost:11434/v1"),
                           os.getenv("RAG_EMBED_MODEL", "nomic-embed-text"),
                           api_key=os.getenv("RAG_API_KEY", ""))
    return HashingEmbedder()


def build_kb(llm=None) -> KnowledgeBase:
    captioner = None
    if mode() == "api" and os.getenv("RAG_VISION_MODEL") and llm is not None:
        captioner = llm.describe_image
    return KnowledgeBase.build(build_embedder(), captioner=captioner)
