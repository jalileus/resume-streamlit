import streamlit as st

from utils.data import load_resumes


NUM = {
    "salary_rub": "Зарплата, руб.",
    "age": "Возраст, лет",
    "experience_years": "Опыт работы, лет",
}

CAT = {"gender": "Пол", "ready_to_relocate": "Готовность к переезду", "city": "Город"}


@st.cache_data(show_spinner=False)
def get_data():
    df = load_resumes()
    total = len(df)
    exp_ok = df["experience_years"].isna() | (
        df["experience_years"].between(0, 50)
        & (df["experience_years"] <= df["age"] - 14)
    )
    df = df[
        df["salary_rub"].between(5_000, 1_000_000) & df["age"].between(16, 70) & exp_ok
    ].copy()
    df["ready_to_relocate"] = df["ready_to_relocate"].map(
        {True: "Готов к переезду", False: "Не готов к переезду"}
    )
    return df, total


def fmt_p(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def decision(p: float, alpha: float) -> str:
    if p < alpha:
        return f"p-value ({fmt_p(p)}) < α ({alpha}): **H0 отвергается**."
    return f"p-value ({fmt_p(p)}) ≥ α ({alpha}): **оснований отвергнуть H0 нет**."
