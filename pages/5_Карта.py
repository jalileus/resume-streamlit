"""
Страница, многоугольник на карте
"""

import pandas as pd
import pydeck as pdk
import streamlit as st

from utils.page import setup_page


setup_page("Многоугольник на карте", "🗺️")


if "points" not in st.session_state:
    st.session_state.points = []  # список добавленных объектов
if "drawn" not in st.session_state:
    st.session_state.drawn = False  


def parse_coord(text: str, name: str, low: float, high: float):
    """
    Проверяет одну координату, возвращает (число, None) или (None, текст ошибки)
    """
    text = text.strip().replace(",", ".")  # разрешена запятая: 55,75 -> 55.75
    if not text:
        return None, f"{name}: поле не заполнено"
    try:
        value = float(text)
    except ValueError:
        return None, f"{name}: нужно ввести число"
    if not (low <= value <= high):
        return None, f"{name}: значение должно быть от {low} до {high}"
    return value, None


# Форма: поля отправляются только по нажатию кнопки внутри неё
# clear_on_submit=True очищает поля после добавления точки
with st.form("point_form", clear_on_submit=True):
    name = st.text_input("Название объекта (необязательно)")
    col1, col2 = st.columns(2)
    lat_text = col1.text_input("Широта (-90 … 90)", placeholder="55.7558")
    lon_text = col2.text_input("Долгота (-180 … 180)", placeholder="37.6173")
    submitted = st.form_submit_button("➕ Добавить объект")


if submitted:
    lat, err_lat = parse_coord(lat_text, "Широта", -90, 90)
    lon, err_lon = parse_coord(lon_text, "Долгота", -180, 180)
    errors = [e for e in (err_lat, err_lon) if e]
    if errors:
        for e in errors:
            st.error(e)
    else:
        st.session_state.points.append(
            {
                # если название не ввели, подставляем «Точка N»
                "name": name.strip() or f"Точка {len(st.session_state.points) + 1}",
                "lat": lat,
                "lon": lon,
            }
        )
        st.session_state.drawn = False
        st.success("Объект добавлен")


col_draw, col_clear = st.columns(2)

if col_draw.button("🔷 Нарисовать многоугольник", width="stretch"):
    if len(st.session_state.points) < 3:
        # многоугольник возможен минимум из 3 вершин
        st.warning("Нужно минимум 3 точки")
        st.session_state.drawn = False
    else:
        st.session_state.drawn = True

if col_clear.button("🗑️ Очистить", width="stretch"):
    st.session_state.points = []
    st.session_state.drawn = False
    st.rerun() 

points = st.session_state.points

if points:
    df = pd.DataFrame(points)
    st.dataframe(df, width="stretch")

    # Слои карты (pydeck)
    layers = [
        pdk.Layer(
            "ScatterplotLayer",
            data=df,
            get_position="[lon, lat]", 
            get_radius=300,
            radius_min_pixels=6, 
            get_fill_color=[108, 92, 231],
            pickable=True,
        )
    ]

    # Многоугольник после кнопки "Нарисовать"
    if st.session_state.drawn:
        ring = [[p["lon"], p["lat"]] for p in points]  
        layers.insert(
            0,  
            pdk.Layer(
                "PolygonLayer",
                data=[{"polygon": ring}],
                get_polygon="polygon",
                get_fill_color=[108, 92, 231, 80],  
                get_line_color=[108, 92, 231],
                line_width_min_pixels=2,
            ),
        )

    view = pdk.ViewState(
        latitude=float(df["lat"].mean()),
        longitude=float(df["lon"].mean()),
        zoom=4,
    )
    st.pydeck_chart(
        pdk.Deck(layers=layers, initial_view_state=view, tooltip={"text": "{name}"})
    )
else:
    st.info("Список пуст. Добавьте хотя бы 3 точки.")
