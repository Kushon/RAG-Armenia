"""Чанки проекта.

Парсинг документов и базовый чанкинг сделаны в домашних работах 3 и 4, результат лежит
в data/chunks/final_chunks.json: разделы по заголовкам, куски до 128 токенов с перекрытием 30
и заголовком раздела в начале, строки таблиц в виде "колонка: значение", отчеты опроса целиком.
Эксперименты показали, что под e5 лучше чанки крупнее, поэтому здесь соседние куски одного
раздела склеиваются до 256 токенов.
"""
import json

from . import config, embeddings

CHUNKS_PATH = config.DATA_DIR / "chunks" / "final_chunks.json"


def load_chunks() -> list[dict]:
    return json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))


def _split_heading(text: str) -> tuple[str, str]:
    first, _, rest = text.partition("\n")
    return (first, rest) if first.startswith("Раздел:") and rest else ("", text)


def _glue(left: str, right: str) -> str:
    """Убирает повтор на стыке, оставшийся от перекрытия соседних чанков."""
    for size in range(min(len(left), len(right), 300), 20, -1):
        if left.endswith(right[:size]):
            return left + right[size:]
    return left + "\n" + right


def merge_chunks(chunks: list[dict], max_tokens: int = 256) -> list[dict]:
    """Склеивает соседние текстовые чанки одного раздела, пока они помещаются в max_tokens токенов e5."""
    tokenizer = embeddings.get_model().tokenizer
    n_tokens = lambda text: len(tokenizer.encode(text, add_special_tokens=True))
    merged, current = [], None
    for c in chunks:
        heading, body = _split_heading(c["text"])
        if current and c["parent_id"] == current["parent_id"] and c["block_type"] == "text" == current["block_type"]:
            candidate = _glue(current["body"], body)
            if n_tokens(current["heading"] + "\n" + candidate) <= max_tokens:
                current["body"] = candidate
                continue
        if current:
            merged.append(current)
        current = {**c, "heading": heading, "body": body}
    merged.append(current)
    result = []
    for m in merged:
        m = {k: v for k, v in m.items() if k not in ("heading", "body")} | {"text": (m["heading"] + "\n" + m["body"]).strip()}
        result.append(m)
    return result
