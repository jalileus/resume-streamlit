"""
Модуль RAG-поиска по базе резюме на базе FAISS и SentenceTransformers
"""

import re
import faiss
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from pathlib import Path

from utils.data import load_resumes


CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "index_cache"
EMBEDDERS = {
    "multilingual-e5-small": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
    "multilingual-e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "paraphrase-multilingual-MiniLM-L12-v2": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
}


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Разделяет по символам на границах слов с перекрытием"""

    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []

    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut != -1:
                end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        nxt = text.find(" ", start, end)      
        if nxt != -1:
            start = nxt + 1

    return chunks


def build_chunks(df: pd.DataFrame, chunk_size: int, overlap: int) -> pd.DataFrame:
    rows = []

    for rid, r in zip(df.index, df.itertuples()):
        prefix = f"Должность: {r.position}. Город: {r.city}. "
        meta = dict(
            resume_id=int(rid), position=r.position, last_position=r.last_position,
            city=r.city, gender=r.gender, age=r.age, salary_rub=r.salary_rub,
            experience_years=r.experience_years,
        )
        profile = (
            f"{prefix}Последняя должность: {r.last_position}. "
            f"Образование: {r.education}. Занятость: {r.employment}. График: {r.schedule}."
        )
        rows.append({**meta, "chunk_type": "профиль", "text": profile})

        if isinstance(r.experience_text, str):
            for part in split_text(r.experience_text, chunk_size, overlap):
                rows.append({**meta, "chunk_type": "опыт", "text": prefix + part})

    return pd.DataFrame(rows)


@st.cache_resource(show_spinner=False)
def get_embedder(model_label: str) -> SentenceTransformer:
    return SentenceTransformer(EMBEDDERS[model_label][0])


@st.cache_resource(show_spinner=False)
def build_index(model_label: str, chunk_size: int, overlap: int, n_resumes: int, seed: int = 42):
    """Возвращает индекс FAISS и DataFrame с чанками"""
    df = load_resumes()
    df = df.sample(min(n_resumes, len(df)), random_state=seed)
    chunks = build_chunks(df, chunk_size, overlap)

    model = get_embedder(model_label)
    passage_prefix = EMBEDDERS[model_label][2]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(
        f"{model_label}|{chunk_size}|{overlap}|{n_resumes}|{seed}".encode()
    ).hexdigest()[:12]
    cache_file = CACHE_DIR / f"{key}.npy"

    if cache_file.exists():
        vectors = np.load(cache_file)
    else:
        model = get_embedder(model_label)
        passage_prefix = EMBEDDERS[model_label][2]
        vectors = model.encode(
            [passage_prefix + t for t in chunks["text"]],
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")
        np.save(cache_file, vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, chunks


def search(query: str, model_label: str, index, chunks: pd.DataFrame,
           top_k: int, per_resume: int = 1) -> pd.DataFrame:
    model = get_embedder(model_label)
    q = model.encode([EMBEDDERS[model_label][1] + query],
                     normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, min(top_k * 10, index.ntotal))
    result = chunks.iloc[ids[0]].copy()
    result["score"] = scores[0]
    result = result.drop_duplicates(subset="text")
    # Оставляет не более `per_resume` лучших чанков на каждое резюме (порядок по оценке схожести сохраняется)
    result = result.groupby("resume_id", sort=False).head(per_resume).head(top_k)
    return result.reset_index(drop=True)
