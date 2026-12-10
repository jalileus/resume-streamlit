"""
Скрипт для подготовки и очистки датасета
"""

import re
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "hh_ru.csv"

# курсы к RUB,
# (по данным Центрального банка Российской Федерации на 8 декабря 2026 года)
RATES_TO_RUB = {
    "руб.": 1.0,
    "KZT": 0.182733,
    "USD": 83.7995,
    "бел.руб.": 27.4915,   
    "EUR": 91.0482,
    "грн.": 1.86076,
    "сум": 0.00692446,
    "KGS": 0.958256,
    "AZN": 49.2938,
}

# для Python и личных соглашений
RENAME = {
    "Пол, возраст": "gender_age",
    "ЗП": "salary_raw",
    "Ищет работу на должность:": "position",
    "Город, переезд, командировки": "location_raw",
    "Занятость": "employment",
    "График": "schedule",
    "Опыт работы": "experience_text",
    "Последнее/нынешнее место работы": "last_company",
    "Последняя/нынешняя должность": "last_position",
    "Образование и ВУЗ": "education",
    "Обновление резюме": "updated",
    "Авто": "car",
}


def _parse_salary(s: str):
    m = re.match(r"\s*(\d+)\s*(\S.*?)\s*$", str(s))
    if not m:
        return np.nan, None
    amount, cur = int(m.group(1)), m.group(2)
    return amount * RATES_TO_RUB.get(cur, np.nan), cur


def _parse_experience_years(text):
    if not isinstance(text, str):
        return np.nan
    m = re.match(
        r"\s*Опыт работы\s+(?:(\d+)\s+(?:лет|год|года))?\s*(?:(\d+)\s+мес)?", text
    )
    if not m or (m.group(1) is None and m.group(2) is None):
        return np.nan
    years = int(m.group(1) or 0)
    months = int(m.group(2) or 0)
    return round(years + months / 12, 2)


def _parse_city(loc: str) -> str:
    city = str(loc).split(",")[0]
    city = re.sub(r"\(.*?\)", "", city) 
    return city.strip()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=RENAME).drop_duplicates().reset_index(drop=True)

    df["gender"] = df["gender_age"].str.extract(r"^\s*(Мужчина|Женщина)")[0]
    df["age"] = (
        df["gender_age"].str.extract(r"(\d+)\s+(?:лет|год|года)")[0].astype(float)
    )

    # зарплата в рублях
    parsed = df["salary_raw"].apply(_parse_salary)
    df["salary_rub"] = parsed.str[0]
    df["salary_currency"] = parsed.str[1]

    # город + переезд
    df["city"] = df["location_raw"].apply(_parse_city)
    df["ready_to_relocate"] = ~df["location_raw"].str.contains(
        "не готов", case=False, na=False
    )

    # опыт работы
    df["experience_years"] = df["experience_text"].apply(_parse_experience_years)

    # "Не указано" -> пропущенные значения
    for col in ["last_position", "car"]:
        df[col] = df[col].replace("Не указано", np.nan)

    return df


@st.cache_data(show_spinner="Loading dataset...")
def load_resumes() -> pd.DataFrame:
    raw = pd.read_csv(DATA_PATH, sep=";")
    return clean_dataframe(raw)
