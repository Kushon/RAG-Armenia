"""Итоговый пайплайн проекта: вопрос -> поиск -> контекст -> ответ LLM.

Чанки берутся из chunking.py. Поиск: по 20 лучших чанков от e5-small и от BM25 с леммами объединяются через RRF,
20 лучших после объединения пересортировывает реранкер CrossEncoder. Если лучший чанк по e5 похож на вопрос меньше порога,
модель не вызывается. Контекст собирается без дублей целыми чанками до бюджета токенов.
Решения проверены в ноутбуке experiments/experiments.ipynb.
"""
import numpy as np
from rank_bm25 import BM25Okapi

from . import chunking, context, embeddings, llm, retrieval

CANDIDATES = 20
NO_ANSWER = "В документах нет ответа."


# --- поиск ---

class Searcher:
    def __init__(self, chunks: list[dict], cache_name: str):
        self.chunks = chunks
        self.index = embeddings.embed_chunks(chunks, name=cache_name)
        self.bm25 = BM25Okapi([retrieval.tokenize_lemmas(c["text"]) for c in chunks])

    def top_dense_score(self, question: str) -> float:
        return float(np.max(self.index @ embeddings.encode_query(question)))

    def search(self, question: str, k: int = CANDIDATES) -> list[dict]:
        """По 20 лучших от e5 и от BM25 объединяются через RRF, 20 лучших после объединения пересортировывает реранкер; возвращает k лучших."""
        dense = list(np.argsort(self.index @ embeddings.encode_query(question))[::-1][:CANDIDATES])
        sparse = list(np.argsort(self.bm25.get_scores(retrieval.tokenize_lemmas(question)))[::-1][:CANDIDATES])
        fused = {}
        for ranking in (dense, sparse):
            for rank, i in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0) + 1 / (retrieval.RRF_C + rank)
        candidates = sorted(fused, key=lambda i: -fused[i])[:CANDIDATES]
        scores = retrieval.get_reranker().predict([(question, self.chunks[i]["text"]) for i in candidates],
                                                   batch_size=16, show_progress_bar=False)
        order = np.argsort(scores)[::-1][:k]
        return [{**self.chunks[candidates[j]], "rerank_score": round(float(scores[j]), 3)} for j in order]


_searcher = None


def get_searcher(chunk_tokens: int = 256) -> Searcher:
    """Searcher загружается один раз на процесс."""
    global _searcher
    if _searcher is None:
        chunks = chunking.load_chunks()
        if chunk_tokens != 128:
            chunks = chunking.merge_chunks(chunks, max_tokens=chunk_tokens)
        _searcher = Searcher(chunks, cache_name=f"e5-small-{chunk_tokens}")
    return _searcher


# --- ответ ---

def answer(question: str, budget: int = context.BUDGET, threshold: float = retrieval.DEFAULT_THRESHOLD) -> dict:
    """Ответ с источниками. Если вопрос далек от корпуса, LLM не вызывается."""
    searcher = get_searcher()
    if searcher.top_dense_score(question) < threshold:
        return {"question": question, "answer": NO_ANSWER, "sources": [], "context": ""}
    package = context.pack(context.deduplicate(searcher.search(question)), budget=budget)
    user = f"ФРАГМЕНТЫ:\n{package['text']}\n\nВОПРОС: {question}"
    reply = llm.chat(context.SYSTEM_RULES, user, max_tokens=500)
    sources = [{"label": f"C{i}", "title": c["title"], "source_type": c["source_type"], "updated": c["updated"],
                "url": c.get("url")} for i, c in enumerate(package["selected"], 1)]
    return {"question": question, "answer": reply["text"], "sources": sources, "context": package["text"],
            "latency_ms": reply["latency_ms"]}
