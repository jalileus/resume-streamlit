"""
Страница RAG-поиска по резюме на базе Streamlit для настройки параметров
индексации в боковой панели, поиска релевантных фрагментов и генерации
ответов LLM с отображением источников и метрик
"""

import streamlit as st

from utils.llm import chat
from utils.page import setup_page
from utils.rag import EMBEDDERS, build_index, search
from utils.sidebar import llm_sidebar


RAG_SYSTEM = (
    "Ты помощник HR. Фрагменты в контексте — это резюме соискателей, и все они ищут работу. "
    "Поле «Желаемая должность» — это позиция, на которую претендует соискатель; "
    "не требуй, чтобы он отдельно писал, что ищет работу. "
    "Отвечай только на основе фрагментов. "
    "Формат ответа: перечисли подходящих кандидатов списком, для каждого укажи номер фрагмента "
    "в квадратных скобках, желаемую должность, город, возраст, зарплату и 1–2 факта из опыта. "
    "Не включай кандидатов, которые не подходят под вопрос, а если таких нет, так и скажи. "
    "Отвечай по-русски."
)

COLS = {
    "score": "Схожесть",
    "chunk_type": "Тип чанка",
    "position": "Должность",
    "city": "Город",
    "gender": "Пол",
    "age": "Возраст",
    "salary_rub": "Зарплата, руб.",
    "experience_years": "Опыт, лет",
    "text": "Текст чанка",
}

setup_page("RAG по резюме", "🔎")
cfg = llm_sidebar()

st.sidebar.divider()
st.sidebar.header("🔎 Параметры RAG")
embedder = st.sidebar.selectbox("Модель эмбеддингов", list(EMBEDDERS))
chunk_size = st.sidebar.slider("Размер чанка, символов", 200, 1500, 600, 50)
overlap = st.sidebar.slider("Перекрытие (overlap)", 0, 300, 100, 10)
n_resumes = st.sidebar.slider(
    "Резюме в индексе",
    100,
    2000,
    300,
    100,
    help="Индекс строится на случайной выборке",
)
top_k = st.sidebar.slider("Top-k", 1, 10, 5)
per_resume = st.sidebar.slider(
    "Макс. чанков с одного резюме",
    min_value=1,
    max_value=3,
    key="rag_per_resume",
    help="1 — каждое резюме встречается один раз",
)

if overlap >= chunk_size // 2:
    overlap = chunk_size // 2
    st.sidebar.warning(f"Overlap уменьшен до {overlap}")

if st.sidebar.button("🗑️ Очистить диалог", width="stretch", key="clear_rag"):
    st.session_state.rag_messages = []
if "rag_messages" not in st.session_state:
    st.session_state.rag_messages = []

with st.spinner(
    "Строю индекс (при первом запуске это может занять несколько минут)..."
):
    index, chunks = build_index(embedder, chunk_size, overlap, n_resumes)
st.caption(f"Индекс: {n_resumes} резюме → {len(chunks)} чанков · модель: {embedder}")


def show_sources(src):
    with st.expander(f"📚 Источники ({len(src)})"):
        st.dataframe(
            src[list(COLS)].rename(columns=COLS),
            width="stretch",
            hide_index=True,
        )


def make_prompt(question, src):
    blocks = []
    for i, r in enumerate(src.itertuples(), 1):
        last = r.last_position if isinstance(r.last_position, str) else "не указана"
        blocks.append(
            f"[{i}] Желаемая должность: {r.position}; последняя должность: {last}; "
            f"город: {r.city}; {r.gender}, {r.age:.0f} лет; "
            f"ожидаемая зарплата: {r.salary_rub:.0f} руб.\n{r.text}"
        )
    return "Контекст:\n\n" + "\n\n".join(blocks) + f"\n\nВопрос: {question}"


for m in st.session_state.rag_messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if "sources" in m:
            show_sources(m["sources"])

if question := st.chat_input(
    "Вопрос по резюме, например: кто ищет работу DevOps в Казани?"
):
    with st.chat_message("user"):
        st.markdown(question)

    src = search(question, embedder, index, chunks, top_k, per_resume)
    messages = [
        {"role": "system", "content": RAG_SYSTEM},
        {"role": "user", "content": make_prompt(question, src)},
    ]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Думаю..."):
                answer, info = chat(messages, cfg, request_type="rag")
        except Exception as e:
            st.error(f"Ошибка запроса: {e}")
            st.stop()
        st.markdown(answer)
        st.caption(f"Токенов: {info['total']} · время: {info['latency']:.1f} с")
        show_sources(src)

    st.session_state.rag_messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "sources": src},
    ]
