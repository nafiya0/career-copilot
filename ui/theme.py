from pathlib import Path
import streamlit as st

STYLES_PATH = Path(__file__).resolve().parent / "styles.css"


def configure_page() -> None:
    st.set_page_config(
        page_title="Career Copilot",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="collapsed",
    )


def load_css() -> None:
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)