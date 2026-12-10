"""
Общий стиль для всех страниц
"""

import streamlit as st


def setup_page(title: str, icon: str):
    st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    st.markdown(
        """
        <style>
        h1 {border-bottom: 3px solid #6C5CE7; padding-bottom: .3rem;}
        [data-testid="stChatMessage"] {border-radius: 14px; padding: .8rem 1rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title(f"{icon} {title}")
