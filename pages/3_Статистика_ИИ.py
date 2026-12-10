"""
Страница статистики обработки запросов к ИИ-сервису
"""

import sqlite3
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.llm import DB_PATH
from utils.page import setup_page


setup_page("Статистика ИИ-сервиса", "📊")

if not DB_PATH.exists():
    st.info("В журнале пока нет запросов. Задайте вопросы на страницах «Чат» и «RAG».")
    st.stop()

with sqlite3.connect(DB_PATH) as con:
    df = pd.read_sql("SELECT * FROM requests", con)
if df.empty:
    st.info("В журнале пока нет запросов.")
    st.stop()

df["ts"] = pd.to_datetime(df["ts"])
df["Тип запроса"] = (
    df["request_type"].map({"chat": "Чат", "rag": "RAG"}).fillna(df["request_type"])
)
df["Статус"] = df["status"].map({"ok": "Успешно", "error": "Ошибка"})
df["Модель"] = df["model"]

ok = df[df["status"] == "ok"]

# 5 метрик (Запросы, Токены, Среднее время, Ошибки, Токены на запрос)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Запросов", len(df))
c2.metric("Токенов всего", int(df["total_tokens"].sum()))
c3.metric("Среднее время, с", f"{ok['latency_s'].mean():.2f}" if len(ok) else "—")
c4.metric("Ошибок", int((df["status"] == "error").sum()))
c5.metric("Токенов на запрос", f"{ok['total_tokens'].mean():.0f}" if len(ok) else "—")

# график 1, любая числовая метрика во времени с разделением по цветам по выбранному полю
st.subheader("Показатель по запросам")
a, b = st.columns(2)
y_name = a.selectbox(
    "Показатель",
    ["Всего токенов", "Токены промпта", "Токены ответа", "Время ответа, с"],
)
color = b.selectbox("Цвет по", ["Тип запроса", "Модель", "Статус"])
y_col = {
    "Всего токенов": "total_tokens",
    "Токены промпта": "prompt_tokens",
    "Токены ответа": "completion_tokens",
    "Время ответа, с": "latency_s",
}[y_name]
fig = px.line(
    df,
    x="ts",
    y=y_col,
    color=color,
    markers=True,
    labels={"ts": "Время", y_col: y_name},
    title=f"{y_name} по запросам",
)
st.plotly_chart(fig, width="stretch")

# график 2, количество запросов по выбранному полю
st.subheader("Количество запросов")
by = st.selectbox("Группировать по", ["Тип запроса", "Модель", "Статус"])
counts = df[by].value_counts().rename_axis(by).reset_index(name="Количество")
fig = px.bar(
    counts, x=by, y="Количество", color=by, title=f"Запросы по признаку: {by.lower()}"
)
st.plotly_chart(fig, width="stretch")

# ошибки
errs = df[df["status"] == "error"]
if not errs.empty:
    st.subheader("Ошибки")
    st.dataframe(
        errs[["ts", "Тип запроса", "Модель", "error"]].rename(
            columns={"ts": "Время", "error": "Текст ошибки"}
        ),
        width="stretch",
        hide_index=True,
    )
