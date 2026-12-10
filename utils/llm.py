"""
Скрипт для взаимодействия с ИИ-сервисом, создания базы данных и логирования результатов
"""

import sqlite3
import time
import streamlit as st
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "usage.db"
NON_CHAT_MODELS = (
    "whisper",
    "tts",
    "guard",
    "embed",
    "moderation",
    "orpheus",
    "playai",
    "allam",
)


def _init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                request_type TEXT,
                model TEXT,
                base_url TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                total_tokens INTEGER,
                latency_s REAL,
                status TEXT,
                error TEXT
            )"""
        )


def _log(request_type, model, base_url, usage, latency, status, error=None):
    _init_db()
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO requests (ts, request_type, model, base_url, prompt_tokens,"
            " completion_tokens, total_tokens, latency_s, status, error)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), request_type, model, base_url,
             usage.get("prompt", 0), usage.get("completion", 0), usage.get("total", 0),
             round(latency, 3), status, error),
        )


@st.cache_data(ttl=600, show_spinner=False)
def list_models(base_url: str, api_key: str) -> list[str]:
    """
    Возвращает id моделей из эндпоинта /models
    - Возвращает пустой список при любой ошибке
    """
    try:
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=15, max_retries=0)
        return sorted(
            m.id for m in client.models.list().data
            if not any(bad in m.id.lower() for bad in NON_CHAT_MODELS)
        )
    except Exception:
        return []


def chat(messages: list[dict], cfg: dict, request_type: str = "chat") -> tuple[str, dict]:
    """Запрос на генерацию, логирует запрос, 
       выбрасывает исключение при ошибке
    """
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=60, max_retries=1)
    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=cfg["model"],
            messages=messages,
            temperature=cfg["temperature"],
            max_tokens=cfg["max_tokens"],
        )
    except Exception as e:
        _log(request_type, cfg["model"], cfg["base_url"], {}, time.perf_counter() - start,
             "error", f"{type(e).__name__}: {e}"[:500])
        raise

    latency = time.perf_counter() - start
    u = resp.usage
    usage = {
        "prompt": getattr(u, "prompt_tokens", 0) or 0,
        "completion": getattr(u, "completion_tokens", 0) or 0,
        "total": getattr(u, "total_tokens", 0) or 0,
    }
    _log(request_type, cfg["model"], cfg["base_url"], usage, latency, "ok")
    return resp.choices[0].message.content or "", {**usage, "latency": latency}
