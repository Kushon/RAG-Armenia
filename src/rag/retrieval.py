"""Слой поиска проекта.

Занятие 6: retrieve - точный поиск в Qdrant local по эмбеддингам e5-small.
Занятие 7: hybrid_retrieve - тот же dense + BM25 с леммами, объединенные через RRF.
Занятие 8: rerank_retrieve - 20 кандидатов гибрида, пересортированные CrossEncoder.
"""
import re
from functools import lru_cache

import pymorphy3
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from . import config, embeddings

QDRANT_PATH = config.CACHE_DIR / "qdrant"
COLLECTION = "armenia_chunks"
DEFAULT_K = 3
DEFAULT_THRESHOLD = 0.82
CANDIDATES = 20
RRF_C = 60
PAYLOAD_FIELDS = ["chunk_id", "text", "source", "title", "url", "source_type", "lang", "updated", "parent_id"]

_client = None


def get_client() -> QdrantClient:
    """Qdrant local в папке открывается одним клиентом на процесс."""
    global _client
    if _client is None:
        _client = QdrantClient(path=str(QDRANT_PATH))
    return _client


def build_index(chunks: list[dict]) -> int:
    """Пересоздает коллекцию из чанков и возвращает число points."""
    client = get_client()
    vectors = embeddings.embed_chunks(chunks)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
    )
    points = [
        models.PointStruct(id=i, vector=vectors[i].tolist(), payload={f: c.get(f) for f in PAYLOAD_FIELDS})
        for i, c in enumerate(chunks)
    ]
    for start in range(0, len(points), 500):
        client.upsert(collection_name=COLLECTION, points=points[start:start + 500])
    return client.count(COLLECTION).count


def make_filter(filters: dict | None) -> models.Filter | None:
    """dict -> Qdrant Filter, условия через AND.

    "updated_from": "2026-11-01" - только чанки с датой не раньше этой;
    любой другой ключ - точное совпадение поля payload, например {"source_type": "official"}.
    """
    if not filters:
        return None
    conditions = []
    for key, value in filters.items():
        if key == "updated_from":
            conditions.append(models.FieldCondition(key="updated", range=models.DatetimeRange(gte=value)))
        else:
            conditions.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    return models.Filter(must=conditions)


def retrieve(question: str, k: int = DEFAULT_K, filters: dict | None = None,
             score_threshold: float | None = DEFAULT_THRESHOLD) -> list[dict]:
    """До k чанков, похожих на вопрос, с score не ниже порога. Может вернуть пустой список."""
    response = get_client().query_points(
        collection_name=COLLECTION,
        query=embeddings.encode_query(question).tolist(),
        limit=k,
        query_filter=make_filter(filters),
        score_threshold=score_threshold,
        with_payload=True,
    )
    return [{"score": round(p.score, 3), **p.payload} for p in response.points]


# --- BM25 с леммами и гибрид (занятие 7) ---

EDGE_PUNCTUATION = '.,:;!?()[]{}"«»“”*#|`\'<>'
# пробел, неразрывный пробел или запятая между разрядами: "150 000", "3,200" -> "150000", "3200"
NUMBER_GAP = re.compile(r"(?<=\d)[ \u00a0\u202f,](?=\d{3}(?!\d))")
_morph = pymorphy3.MorphAnalyzer()
_bm25 = None


@lru_cache(maxsize=200_000)
def _lemma(token: str) -> str:
    return _morph.parse(token)[0].normal_form


def tokenize_lemmas(text: str) -> list[str]:
    """Разряды чисел склеены, регистр, пунктуация по краям, леммы pymorphy3. Коды и армянские слова остаются как есть."""
    tokens = []
    for part in NUMBER_GAP.sub("", text).casefold().split():
        token = part.strip(EDGE_PUNCTUATION)
        if any(ch.isalnum() for ch in token):
            tokens.append(_lemma(token))
    return tokens


def build_bm25(chunks: list[dict]) -> None:
    """Строит BM25 по леммам; чанки должны идти в том же порядке, что в Qdrant (id = индекс)."""
    global _bm25
    tokenized = [tokenize_lemmas(c["text"]) for c in chunks]
    _bm25 = {"bm25": BM25Okapi(tokenized), "tokens": [set(t) for t in tokenized], "chunks": chunks}


def _matches(chunk: dict, filters: dict | None) -> bool:
    for key, value in (filters or {}).items():
        if key == "updated_from":
            if str(chunk.get("updated", "")) < value:
                return False
        elif chunk.get(key) != value:
            return False
    return True


def bm25_retrieve(question: str, k: int = CANDIDATES, filters: dict | None = None) -> list[dict]:
    """До k чанков, где есть хотя бы одна лемма вопроса."""
    if _bm25 is None:
        raise RuntimeError("сначала вызовите build_bm25(chunks)")
    query = tokenize_lemmas(question)
    scores = _bm25["bm25"].get_scores(query)
    found = [i for i, toks in enumerate(_bm25["tokens"]) if toks & set(query) and _matches(_bm25["chunks"][i], filters)]
    found.sort(key=lambda i: -scores[i])
    return [{"score": round(float(scores[i]), 3), **{f: _bm25["chunks"][i].get(f) for f in PAYLOAD_FIELDS}} for i in found[:k]]


def hybrid_retrieve(question: str, k: int = DEFAULT_K, filters: dict | None = None,
                    score_threshold: float | None = DEFAULT_THRESHOLD) -> list[dict]:
    """RRF по top-20 dense и top-20 BM25 с леммами.

    Порог проверяется по лучшему dense score, как в retrieve: если он ниже, ответа в корпусе, скорее всего, нет.
    """
    dense = retrieve(question, k=CANDIDATES, filters=filters, score_threshold=None)
    if not dense or (score_threshold is not None and dense[0]["score"] < score_threshold):
        return []
    fused = {}
    for results in (dense, bm25_retrieve(question, CANDIDATES, filters)):
        for rank, r in enumerate(results, start=1):
            item = fused.setdefault(r["chunk_id"], {**r, "score": 0.0})
            item["score"] += 1 / (RRF_C + rank)
    ranked = sorted(fused.values(), key=lambda r: -r["score"])[:k]
    for r in ranked:
        r["score"] = round(r["score"], 4)
    return ranked


# --- Реранкинг (занятие 8) ---

RERANK_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANK_K = 8
_reranker = None


def get_reranker():
    """CrossEncoder загружается при первом вызове, один на процесс."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL_NAME, device="cpu")
    return _reranker


def rerank_retrieve(question: str, k: int = RERANK_K, filters: dict | None = None,
                    score_threshold: float | None = DEFAULT_THRESHOLD) -> list[dict]:
    """20 кандидатов hybrid_retrieve, пересортированных реранкером; в score - оценка реранкера.

    Порог тот же, что в hybrid_retrieve: если он отсек вопрос, реранкер не запускается.
    """
    candidates = hybrid_retrieve(question, k=CANDIDATES, filters=filters, score_threshold=score_threshold)
    if not candidates:
        return []
    scores = get_reranker().predict([(question, c["text"]) for c in candidates], batch_size=16, show_progress_bar=False)
    ranked = sorted(zip(candidates, scores), key=lambda pair: -pair[1])[:k]
    return [{**c, "score": round(float(s), 3)} for c, s in ranked]
