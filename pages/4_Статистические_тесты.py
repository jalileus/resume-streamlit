"""
Страница статистических тестов по датасету резюме

    - t-test Уэлча для сравнения двух групп
    - корреляционный анализ Пирсона/Спирмена с настройкой уровня значимости α
"""

import numpy as np
import plotly.express as px
import streamlit as st
from scipy import stats

from utils.page import setup_page
from utils.tests import get_data, fmt_p, decision, NUM, CAT


setup_page("Статистические тесты", "📐")

df, total = get_data()
alpha = st.sidebar.slider("Уровень значимости α", 0.01, 0.10, 0.05, 0.01)
st.sidebar.caption(
    f"Для анализа взято {len(df)} из {total} резюме "
    "Исключены выбросы: зарплата вне 5 000–1 000 000 руб, возраст вне 16–70 лет, "
    "опыт больше 50 лет или больше (возраст - 14)"
)

tab1, tab2 = st.tabs(["Сравнение двух групп (t-критерий Уэлча)", "Корреляция"])

# t-тест Уэлча
with tab1:
    c1, c2 = st.columns(2)
    num = c1.selectbox(
        "Числовой показатель", list(NUM), format_func=NUM.get, key="t1_num"
    )
    cat = c2.selectbox(
        "Группирующий признак", list(CAT), format_func=CAT.get, key="t1_cat"
    )

    values = df[cat].value_counts().head(15).index.tolist()
    c3, c4 = st.columns(2)
    g1 = c3.selectbox("Группа 1", values, index=0)
    g2 = c4.selectbox("Группа 2", values, index=min(1, len(values) - 1))

    a = df.loc[df[cat] == g1, num].dropna()
    b = df.loc[df[cat] == g2, num].dropna()

    if g1 == g2:
        st.warning("Выберите две разные группы.")
    elif len(a) < 2 or len(b) < 2:
        st.warning("В одной из групп слишком мало наблюдений.")
    else:
        t, p = stats.ttest_ind(a, b, equal_var=False)
        diff = a.mean() - b.mean()
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = np.sqrt(va + vb)
        dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
        tcrit = stats.t.ppf(1 - alpha / 2, dof)
        lo, hi = diff - tcrit * se, diff + tcrit * se

        st.markdown(
            f"**H0:** среднее значение показателя «{NUM[num]}» в группах «{g1}» "
            f"и «{g2}» одинаково.  \n**H1:** средние различаются."
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("t-статистика", f"{t:.3f}")
        m2.metric("p-value", fmt_p(p))
        m3.metric("Разность средних", f"{diff:.2f}")
        m4.metric(f"{(1 - alpha):.0%} ДИ разности", f"[{lo:.2f}; {hi:.2f}]")

        st.markdown(decision(p, alpha))
        higher = g1 if diff > 0 else g2
        if p < alpha:
            st.info(
                f"Различие статистически значимо: в среднем «{NUM[num]}» выше в группе «{higher}» "
                f"(средние: {a.mean():.2f} против {b.mean():.2f}; n = {len(a)} и {len(b)})."
            )
        else:
            st.info(
                f"Статистически значимого различия средних не найдено "
                f"({a.mean():.2f} против {b.mean():.2f}; n = {len(a)} и {len(b)})."
            )
        st.caption(
            "При большом числе наблюдений даже малые различия значимы, поэтому "
            "смотрите и на размер разности и доверительный интервал."
        )

        sub = df[df[cat].isin([g1, g2])]
        fig = px.box(
            sub,
            x=cat,
            y=num,
            color=cat,
            labels={cat: CAT[cat], num: NUM[num]},
            title=f"{NUM[num]} по группам: {g1} и {g2}",
        )
        st.plotly_chart(fig, width="stretch")

# Корреляция
with tab2:
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox("Признак X", list(NUM), format_func=NUM.get, key="c_x")
    y = c2.selectbox(
        "Признак Y", [k for k in NUM if k != x], format_func=NUM.get, key="c_y"
    )
    method = c3.radio("Метод", ["Спирмен", "Пирсон"], horizontal=True)

    d = df[[x, y]].dropna()
    n = len(d)
    if method == "Пирсон":
        r, p = stats.pearsonr(d[x], d[y])
        sd = 1 / np.sqrt(n - 3)
    else:
        r, p = stats.spearmanr(d[x], d[y])
        sd = np.sqrt(
            1.06 / (n - 3)
        )  # аппроксимация для коэффициента Спирмена (аппроксимация Филлера Хартли-Пирсона)

    zc = stats.norm.ppf(1 - alpha / 2)
    lo, hi = np.tanh(np.arctanh(r) - zc * sd), np.tanh(np.arctanh(r) + zc * sd)

    st.markdown(
        f"**H0:** корреляции между «{NUM[x]}» и «{NUM[y]}» нет (ρ = 0).  \n"
        f"**H1:** корреляция есть."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Коэффициент ({method})", f"{r:.3f}")
    m2.metric("p-value", fmt_p(p))
    m3.metric("Наблюдений", n)
    m4.metric(f"{(1 - alpha):.0%} ДИ", f"[{lo:.3f}; {hi:.3f}]")

    st.markdown(decision(p, alpha))
    strength = (
        "пренебрежимо малая"
        if abs(r) < 0.1
        else "слабая" if abs(r) < 0.3 else "умеренная" if abs(r) < 0.5 else "сильная"
    )
    direction = "положительная" if r > 0 else "отрицательная"
    if p < alpha:
        st.info(
            f"Связь статистически значима: {strength} {direction} корреляция (r = {r:.2f}). "
            f"Чем больше «{NUM[x]}», тем {'больше' if r > 0 else 'меньше'} «{NUM[y]}»."
        )
    else:
        st.info("Статистически значимой связи не обнаружено.")
    st.caption("Доверительный интервал приближённый (преобразование Фишера).")

    fig = px.scatter(
        d.sample(min(n, 3000), random_state=1),
        x=x,
        y=y,
        opacity=0.4,
        labels=NUM,
        title=f"{NUM[y]} и {NUM[x]} (случайные 3000 точек)",
    )
    st.plotly_chart(fig, width="stretch")
