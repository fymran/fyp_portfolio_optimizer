"""
streamlit_app.py
================
Multi-page entrypoint for the Shariah-compliant Malaysian retail portfolio
optimizer. Uses top navigation (no scrolling sidebar) across three views:

  1. Simple Planner (default)   — Jargon-free everyday savings planner with instrument logos
  2. Instruments Guide          — Visual cheat sheet of the 5 Malaysian Shariah instruments
  3. Technical Lab (NSGA-II)    — Full multi-objective research workbench & benchmarks

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path so `app.*` and `src.*` imports resolve
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from app.shared import init_shared_state

st.set_page_config(
    page_title="Shariah Portfolio Optimizer",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

init_shared_state()

pages = [
    st.Page(
        "app_pages/simple_planner.py",
        title="Simple Planner",
        icon=":material/savings:",
        default=True,
    ),
    st.Page(
        "app_pages/instruments_guide.py",
        title="Instruments Guide",
        icon=":material/menu_book:",
    ),
    st.Page(
        "app_pages/technical_lab.py",
        title="Technical Lab (NSGA-II)",
        icon=":material/science:",
    ),
]

active_page = st.navigation(pages, position="top")
active_page.run()
