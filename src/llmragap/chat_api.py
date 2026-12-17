"""Chat API (FastAPI) behind the React frontend (frontend/): the candidate's agent as JSON.

Runs on Vercel (api/index.py imports `app`) and locally (uvicorn). It is stateless: no
conversation memory, no database, no writable disk; every question is answered on its own.

Endpoints:
    GET  /api/health  - liveness check and how many document chunks are loaded
    GET  /api/config  - candidate name, suggested questions, limits
    POST /api/chat    - ask a question; returns only the answer text

The agent is RagAgent (Main_Rag_Agent.py) with an OpenRouter model (AGENT_MODEL). It
searches the JSON snapshot of the candidate's documents (profile_index.py), which
build_index.py writes from the PDFs.

Every visitor may ask MAX_VISITOR_QUESTIONS questions per IP address per 24 hours. The
counts are kept in memory, so they reset on restart and, on Vercel, are per function
instance: a soft limit. Set a spending limit on the OpenRouter key as the hard one. Each
answer's tokens and cost are written to the log (Vercel: the function's logs).

Run locally (from the project root):
    uv run uvicorn llmragap.chat_api:app --port 8001
If frontend/dist exists (npm run build), it is served at / too, so one server is enough.
"""

import logging
import os
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from llmragap.app_config import AGENT_MODEL, MAX_VISITOR_QUESTIONS, PROJECT_ROOT, SEARCH_MODE
from llmragap.Main_Rag_Agent import CANDIDATE_NAME, ChatCostCallback, RagAgent
from llmragap.profile_index import ProfileIndex

logger = logging.getLogger("llmragap.chat_api")
logging.basicConfig(level=logging.INFO)

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
# Browser origins allowed to call the API from another site (comma-separated). Not needed
# when the frontend is served from the same origin (Vercel, or the API serving dist/).
FRONTEND_ORIGINS = [
    o.strip()
    for o in os.getenv("FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if o.strip()
]
MAX_QUESTION_CHARS = 8000  # room for a pasted job description
VISITOR_WINDOW_SECONDS = 24 * 3600

SUGGESTIONS = [
    f"Give me a short summary of {CANDIDATE_NAME}'s profile.",
    f"What is {CANDIDATE_NAME}'s most recent work experience?",
    f"What are {CANDIDATE_NAME}'s key technical skills?",
    f"What is {CANDIDATE_NAME}'s education?",
]

app = FastAPI(title=f"Chat API · ask about {CANDIDATE_NAME}")
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ---------- JSON models ----------


class HealthOut(BaseModel):
    """GET /api/health response."""

    status: Literal["ok"]
    chunks: int  # document chunks in the loaded snapshot (0: nothing to answer from)


class ConfigOut(BaseModel):
    """What the frontend needs to draw itself."""

    candidate_name: str
    suggestions: list[str]
    max_visitor_questions: int
    max_question_chars: int


class ChatIn(BaseModel):
    """POST /api/chat body."""

    message: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class ChatOut(BaseModel):
    """POST /api/chat response."""

    answer: str  # the answer text only: no citations, searches or scores
    questions_left: int


# ---------- shared resources (loaded once per process / function instance) ----------


@lru_cache(maxsize=1)
def get_index() -> ProfileIndex:
    """The candidate's documents: the JSON snapshot, loaded into memory once."""
    return ProfileIndex()


@lru_cache(maxsize=1)
def get_agent() -> RagAgent:
    """The agent, built once."""
    return RagAgent(get_index(), SEARCH_MODE, model=f"openrouter:{AGENT_MODEL}")


# ---------- visitor limit ----------

_visitor_questions: dict[str, deque] = defaultdict(deque)  # ip -> times of recent questions
_visitor_lock = threading.Lock()


def client_ip(request: Request) -> str:
    """The visitor's IP address. On Vercel the client address is the platform's proxy, so
    the first address in X-Forwarded-For (set by Vercel) is used."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if os.getenv("VERCEL") and forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def take_visitor_question(ip: str) -> int:
    """Count one question for this IP address; return how many are left in the 24-hour window.

    Raises HTTP 429 when the limit is reached.
    """
    now = time.monotonic()
    with _visitor_lock:
        times = _visitor_questions[ip]
        while times and now - times[0] > VISITOR_WINDOW_SECONDS:
            times.popleft()
        if len(times) >= MAX_VISITOR_QUESTIONS:
            raise HTTPException(
                status_code=429,
                detail=f"You've reached the limit of {MAX_VISITOR_QUESTIONS} questions for today. "
                f"Thank you for your interest; please contact {CANDIDATE_NAME} directly for more.",
            )
        times.append(now)
        return MAX_VISITOR_QUESTIONS - len(times)


def give_back_visitor_question(ip: str) -> None:
    """Undo take_visitor_question when the answer failed, so errors don't use up the limit."""
    with _visitor_lock:
        if _visitor_questions[ip]:
            _visitor_questions[ip].pop()


# ---------- endpoints ----------


@app.get("/api/health", response_model=HealthOut)
def health() -> HealthOut:
    """Liveness check; also says how many document chunks the snapshot holds."""
    return HealthOut(status="ok", chunks=len(get_index()))


@app.get("/api/config", response_model=ConfigOut)
def config() -> ConfigOut:
    """Candidate name, suggested questions and limits."""
    return ConfigOut(
        candidate_name=CANDIDATE_NAME,
        suggestions=SUGGESTIONS,
        max_visitor_questions=MAX_VISITOR_QUESTIONS,
        max_question_chars=MAX_QUESTION_CHARS,
    )


@app.post("/api/chat", response_model=ChatOut)
def chat(body: ChatIn, request: Request) -> ChatOut:
    """Answer one question (no memory of earlier ones).

    429 when the visitor's daily limit is reached; 502 with a generic message when the
    answer fails (details only in the log).
    """
    ip = client_ip(request)
    questions_left = take_visitor_question(ip)

    cost = ChatCostCallback()
    index = get_index()
    search_before = index.total_usage["cost_usd"]
    try:
        messages = get_agent().invoke(body.message, callbacks=[cost])["messages"]
    except Exception:
        logger.exception("Chat answer failed")
        give_back_visitor_question(ip)
        raise HTTPException(status_code=502, detail="Sorry, something went wrong. Please try again in a moment.") from None

    # Query embeddings: the change in the shared embedding total (approximate when requests overlap).
    search_usd = max(index.total_usage["cost_usd"] - search_before, 0.0)
    logger.info(
        "Answered: %d model calls, %d in / %d out tokens, $%.6f (search $%.6f)",
        cost.calls, cost.input_tokens, cost.output_tokens, cost.cost_usd + search_usd, search_usd,
    )
    return ChatOut(answer=messages[-1].text, questions_left=questions_left)


# The built React app (npm run build) when running locally; on Vercel the frontend is
# served by Vercel itself and dist/ isn't in the function. Mounted last so /api/* wins.
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
