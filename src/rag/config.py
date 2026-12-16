"""Пути и настройки проекта. Всё, что зависит от машины, читается из .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "rag_corpus"
CACHE_DIR = DATA_DIR / "cache"
EVAL_DIR = PROJECT_ROOT / "eval"

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:9b")
