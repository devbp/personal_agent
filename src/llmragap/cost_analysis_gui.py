"""Cost analysis page (owner mode only): the owner's saved session costs from Supabase.

Reads the session_costs table through the auth API (GET /users/{username}/session-costs
for OWNER_USERNAME; the Supabase key stays on the API server) and shows the totals, the
cost per part (chat agent, search and upload embeddings, test generation, evaluation), the
spend per day and every session. Amounts are as billed by OpenRouter.

Each session row holds that session's running totals; the current session is saved after
every answer, upload or test run, so it is included (refresh to see its latest numbers).

Run as part of the app, with OWNER_MODE=true and OWNER_USERNAME in .env:
    uv run streamlit run src/llmragap/main_app.py
"""

import os
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import altair as alt
import httpx
import pandas as pd
import streamlit as st
from dotenv import find_dotenv, load_dotenv

from llmragap.app_resources import OWNER_USERNAME, owner_mode
from llmragap.session_cost import money

load_dotenv(find_dotenv())
AUTH_API_URL = os.getenv("AUTH_API_URL", "http://127.0.0.1:8000").rstrip("/")

# Cost column -> label, in a fixed order; each part keeps its colour whatever the period.
PARTS = {
    "agent_usd": "Chat agent",
    "search_usd": "Search embeddings",
    "upload_usd": "Upload embeddings",
    "testgen_usd": "Test generation",
    "eval_usd": "Evaluation",
}
# Categorical slots 1-5 of the validated chart palette (blue, orange, aqua, yellow, magenta).
PART_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
TOKEN_COLUMNS = ["tokens", "upload_tokens", "testgen_tokens", "eval_tokens"]
PERIODS = {"7 days": 7, "30 days": 30, "90 days": 90, "All time": None}
USD = "$%.6f"  # table format: keeps tiny embedding costs visible


@st.cache_data(ttl=60, show_spinner="Loading your costs...")
def fetch_session_costs(username: str) -> pd.DataFrame:
    """The user's sessions from the auth API, newest first (cached for a minute).

    Raises httpx.HTTPError if the API can't be reached or answers with an error
    (404 if the username is not in app_users).
    """
    response = httpx.get(f"{AUTH_API_URL}/users/{quote(username, safe='')}/session-costs", timeout=10)
    response.raise_for_status()
    sessions = pd.DataFrame(response.json())
    if not sessions.empty:
        for column in ("started_at", "updated_at"):
            sessions[column] = pd.to_datetime(sessions[column], utc=True, format="ISO8601")
    return sessions


def in_period(sessions: pd.DataFrame, days: int | None) -> pd.DataFrame:
    """Sessions started in the last `days` days (all of them for None)."""
    if days is None or sessions.empty:
        return sessions
    since = datetime.now(timezone.utc) - timedelta(days=days)
    return sessions[sessions["started_at"] >= since]


def render_kpis(sessions: pd.DataFrame) -> None:
    """Four headline numbers: total cost, sessions, average per session, chat answers."""
    total = sessions["total_usd"].sum()
    answers = int(sessions["answers"].sum())
    total_col, sessions_col, average_col, answers_col = st.columns(4)
    total_col.metric("Total cost", money(total), border=True)
    sessions_col.metric("Sessions", f"{len(sessions):,}", border=True)
    average_col.metric("Average per session", money(total / len(sessions)), border=True)
    per_answer = money(sessions["agent_usd"].sum() / answers) if answers else "no answers"
    answers_col.metric("Chat answers", f"{answers:,}", border=True, help=f"Agent cost per answer: {per_answer}")


def parts_table(sessions: pd.DataFrame) -> pd.DataFrame:
    """One row per part: its cost, share of the total, activity and tokens."""
    total = sessions["total_usd"].sum()
    activity = {
        "agent_usd": f"{int(sessions['answers'].sum()):,} answers",
        "search_usd": "questions embedded for search",
        "upload_usd": f"{int(sessions['upload_files'].sum()):,} files",
        "testgen_usd": f"{int(sessions['testgen_runs'].sum()):,} runs",
        "eval_usd": f"{int(sessions['eval_runs'].sum()):,} runs",
    }
    tokens = {
        "agent_usd": sessions["tokens"].sum(),
        "search_usd": None,  # not stored per session
        "upload_usd": sessions["upload_tokens"].sum(),
        "testgen_usd": sessions["testgen_tokens"].sum(),
        "eval_usd": sessions["eval_tokens"].sum(),
    }
    return pd.DataFrame(
        {
            "Part": list(PARTS.values()),
            "Cost": [sessions[c].sum() for c in PARTS],
            "Share": [sessions[c].sum() / total if total else 0.0 for c in PARTS],
            "Activity": [activity[c] for c in PARTS],
            "Tokens": [tokens[c] for c in PARTS],
        }
    )


def render_parts(sessions: pd.DataFrame) -> None:
    """Cost per part: a horizontal bar chart (one bar per part) and the numbers behind it."""
    st.subheader("Cost by part")
    table = parts_table(sessions)
    labels = list(PARTS.values())
    chart = (
        alt.Chart(table)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Cost:Q", title="USD", axis=alt.Axis(format="$.4f")),
            # Fixed order and colours, so a part looks the same in every period.
            y=alt.Y("Part:N", sort=labels, title=None),
            color=alt.Color("Part:N", scale=alt.Scale(domain=labels, range=PART_COLORS), legend=None),
            tooltip=[
                alt.Tooltip("Part:N"),
                alt.Tooltip("Cost:Q", format="$.6f"),
                alt.Tooltip("Share:Q", format=".1%"),
            ],
        )
        .properties(height=220)
    )
    st.altair_chart(chart)
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Cost": st.column_config.NumberColumn(format=USD),
            "Share": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0),
            "Tokens": st.column_config.NumberColumn(format="localized"),
        },
    )


def render_daily(sessions: pd.DataFrame) -> None:
    """Spend per day, stacked by part (each session counts on the day it started)."""
    st.subheader("Spend per day")
    daily = (
        sessions.set_index("started_at")[list(PARTS)]
        .resample("D")
        .sum()  # days without a session become 0
        .rename(columns=PARTS)
    )
    daily.index = daily.index.date
    st.bar_chart(daily, color=PART_COLORS, x_label="Day", y_label="USD", height=320)
    st.caption("Each session counts on the day it started.")


def render_sessions(sessions: pd.DataFrame) -> None:
    """Every session in the period, newest first, with a CSV download."""
    st.subheader("Sessions")
    current = st.session_state.get("session_id")
    table = pd.DataFrame(
        {
            "Started": sessions["started_at"].dt.tz_convert(None),
            "Last update": sessions["updated_at"].dt.tz_convert(None),
            "This session": sessions["session_id"] == current,
            "Answers": sessions["answers"],
            "Tokens": sessions[TOKEN_COLUMNS].sum(axis=1),
            **{label: sessions[column] for column, label in PARTS.items()},
            "Total": sessions["total_usd"],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Started": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
            "Last update": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
            "Tokens": st.column_config.NumberColumn(format="localized"),
            **{label: st.column_config.NumberColumn(format=USD) for label in [*PARTS.values(), "Total"]},
        },
    )
    st.caption("Times in UTC.")
    st.download_button(
        "Download as CSV",
        table.to_csv(index=False),
        file_name=f"session_costs_{datetime.now():%Y-%m-%d}.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )


def main() -> None:
    """Draw the page: period filter, headline numbers, charts and the session table."""
    st.title(":material/monitoring: Cost analysis")
    st.caption("Your saved sessions from Supabase, as billed by OpenRouter.")

    if not owner_mode():
        st.error("The cost analysis is only available in owner mode (OWNER_MODE=true in .env).")
        return
    if not OWNER_USERNAME:
        st.info(
            "Set OWNER_USERNAME in .env to your account in Supabase (app_users) to save and see "
            "your session costs.",
            icon=":material/manage_accounts:",
        )
        return

    period_col, refresh_col = st.columns([3, 1], vertical_alignment="bottom")
    with period_col:
        period = st.segmented_control("Period", list(PERIODS), default="30 days", required=True)
    with refresh_col:
        if st.button("Refresh", icon=":material/refresh:", width="stretch"):
            fetch_session_costs.clear()

    try:
        all_sessions = fetch_session_costs(OWNER_USERNAME)
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            st.error(f"OWNER_USERNAME `{OWNER_USERNAME}` is not an account in Supabase (app_users).")
        else:
            st.error(f"Could not load your costs from the API at {AUTH_API_URL}: {e}", icon=":material/cloud_off:")
        return
    except httpx.HTTPError as e:
        st.error(f"Could not load your costs from the API at {AUTH_API_URL}: {e}", icon=":material/cloud_off:")
        return

    sessions = in_period(all_sessions, PERIODS[period])
    if sessions.empty:
        st.info(f"No sessions in the last {period}." if PERIODS[period] else "No saved sessions yet.")
        return

    render_kpis(sessions)
    render_parts(sessions)
    render_daily(sessions)
    render_sessions(sessions)


main()
