"""Слой эмбеддингов проекта: модель multilingual-e5-small (выбрана в занятии 5).

E5 обучали с префиксами: вопрос кодируется как "query: ...", чанк как "passage: ...".
Без них модель используется не так, как ее учили, поэтому префиксы добавляются здесь,
а не в коде ноутбуков.
"""
import json
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from . import config

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "
DOCUMENT_PREFIX = "passage: "
EMBEDDINGS_DIR = config.CACHE_DIR / "embeddings"

_model = None


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def get_model() -> SentenceTransformer:
    """Модель загружается один раз и дальше переиспользуется."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device())
    return _model


def encode_documents(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Нормализованные эмбеддинги чанков, форма (len(texts), 384)."""
    return get_model().encode(
        [DOCUMENT_PREFIX + t for t in texts],
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=False,
    )


def encode_query(question: str) -> np.ndarray:
    """Нормализованный эмбеддинг вопроса, форма (384,)."""
    return get_model().encode(QUERY_PREFIX + question, normalize_embeddings=True)


def embed_chunks(chunks: list[dict], name: str = "e5-small") -> np.ndarray:
    """Эмбеддинги чанков с кешем в data/cache/embeddings/<name>.npy.

    Кеш годится, только если число чанков совпадает; если чанки изменились,
    эмбеддинги пересчитываются и кеш перезаписывается.
    """
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    emb_path = EMBEDDINGS_DIR / f"{name}.npy"
    meta_path = EMBEDDINGS_DIR / f"{name}.json"
    if emb_path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text())["n_chunks"] == len(chunks):
            return np.load(emb_path)

    start = time.perf_counter()
    embeddings = encode_documents([c["text"] for c in chunks])
    meta = {"n_chunks": len(chunks), "encode_seconds": round(time.perf_counter() - start, 1)}
    np.save(emb_path, embeddings)
    meta_path.write_text(json.dumps(meta))
    return embeddings
