"""
Страница ИИ-чата на базе Streamlit для управления историей диалога
в session_state, загрузки настроек модели из боковой панели и отображения
ответов с метриками токенов и задержки
"""

import streamlit as st

from utils.llm import chat
from utils.page import setup_page
from utils.sidebar import llm_sidebar


setup_page("Чат с ИИ", "💬")
cfg = llm_sidebar()

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("🗑️ Очистить диалог", use_container_width=True):
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Задайте вопрос..."):
    with st.chat_message("user"):
        st.markdown(prompt)

    history = st.session_state.messages + [{"role": "user", "content": prompt}]
    api_messages = [{"role": "system", "content": cfg["system_prompt"]}] + history

    with st.chat_message("assistant"):
        try:
            with st.spinner("Думаю..."):
                answer, info = chat(api_messages, cfg, request_type="chat")
        except Exception as e:
            st.error(f"Ошибка запроса: {e}")
            st.stop()
        st.markdown(answer)
        st.caption(f"Токенов: {info['total']} · время: {info['latency']:.1f} с")

    st.session_state.messages = history + [{"role": "assistant", "content": answer}]
