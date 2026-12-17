"""Entry point: the public chat for hiring managers, plus the owner's pages in owner mode.

There is no login. Normally the app shows only the chat page (hiring managers need no
account). With OWNER_MODE=true in .env, it also shows the owner's pages: Documents and
settings, Test case generator and Cost analysis. Turn owner mode on only where just the
owner can reach the app (e.g. on your own computer), and leave it off for the public app.

Run (the auth API is needed for saving and showing costs, see auth_api.py):
    uv run streamlit run src/llmragap/main_app.py
"""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from llmragap.app_resources import OWNER_USERNAME, owner_mode  # noqa: E402  (after .env is loaded)

CHAT_PAGE = Path(__file__).resolve().parent / "chat_gui.py"
TEST_DATA_PAGE = Path(__file__).resolve().parent / "test_data_gui.py"
SETTINGS_PAGE = Path(__file__).resolve().parent / "settings_gui.py"
COST_PAGE = Path(__file__).resolve().parent / "cost_analysis_gui.py"

CANDIDATE_NAME = os.getenv("CANDIDATE_NAME", "").strip() or "the candidate"

st.set_page_config(page_title=f"Ask about {CANDIDATE_NAME}", page_icon=":material/badge:")

chat_page = st.Page(CHAT_PAGE, title=f"Ask about {CANDIDATE_NAME}", icon=":material/badge:", default=True)

# Only the pages this app may show are registered: without owner mode, the owner's pages
# don't exist (not even by URL).
if owner_mode():
    with st.sidebar:
        st.caption(
            ":material/admin_panel_settings: Owner mode: only run it where just you can reach the app."
        )
        if not OWNER_USERNAME:
            st.caption("Set OWNER_USERNAME in .env to save your session costs.")
    pages = {
        "": [chat_page],
        "Owner": [
            st.Page(SETTINGS_PAGE, title="Documents and settings", icon=":material/settings:"),
            st.Page(TEST_DATA_PAGE, title="Test case generator", icon=":material/fact_check:"),
            st.Page(COST_PAGE, title="Cost analysis", icon=":material/monitoring:"),
        ],
    }
    st.navigation(pages, position="sidebar").run()
else:
    st.navigation([chat_page], position="hidden").run()
