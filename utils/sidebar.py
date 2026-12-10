"""
Боковая панель для LLM и RAG
"""

import os
import streamlit as st
from utils.llm import list_models


PROVIDERS = {
    "Groq": (
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "llama-3.3-70b-versatile",
    ),
    "Свой эндпоинт": ("", "", ""),
}

DEFAULT_SYSTEM_PROMPT = "Ты полезный ассистент. Отвечай по-русски, кратко и по делу."


def llm_sidebar() -> dict:
    """
    Боковая панель с настройками LLM
    - Возвращает настройки в виде словаря
    """
    st.sidebar.header("⚙️ Настройки модели")

    provider = st.sidebar.selectbox("Провайдер", list(PROVIDERS))
    default_url, env_name, default_model = PROVIDERS[provider]

    base_url = st.sidebar.text_input("Base URL", default_url, key=f"url_{provider}")

    typed_key = st.sidebar.text_input(
        "API-ключ (необязательно)",
        "",
        type="password",
        key=f"key_{provider}",
        placeholder="Берётся из .env",
        help="Оставьте пустым, чтобы использовать ключ из файла .env",
    )
    env_key = os.getenv(env_name, "") if env_name else ""
    api_key = typed_key or env_key
    if not typed_key:
        st.sidebar.caption(
            "✅ Ключ из .env" if env_key else "⚠️ Ключ не найден, введите вручную"
        )

    models = list_models(base_url, api_key) if base_url and api_key else []
    if models:
        idx = models.index(default_model) if default_model in models else 0
        model = st.sidebar.selectbox("Модель", models, index=idx)
    else:
        model = st.sidebar.text_input("Модель", default_model)
        st.sidebar.caption("Не удалось загрузить список моделей, введите вручную.")

    temperature = st.sidebar.slider("Температура", 0.0, 2.0, 0.7, 0.05)
    max_tokens = st.sidebar.number_input("max_tokens", 64, 8192, 1024, 64)
    system_prompt = st.sidebar.text_area(
        "Системный промпт", DEFAULT_SYSTEM_PROMPT, height=120
    )

    return dict(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=int(max_tokens),
        system_prompt=system_prompt,
    )
