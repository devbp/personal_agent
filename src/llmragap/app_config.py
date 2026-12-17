"""Settings shared by the chat API (chat_api.py, also on Vercel) and build_index.py.

Light on purpose: the chat API imports it on Vercel, where only pyproject.toml's main
dependencies are installed.

From .env (or the Vercel project's environment variables):
    OPENROUTER_API_KEY     OpenRouter key for the chat, embedding and safety models
    CANDIDATE_NAME         the candidate's name as the agent uses it in answers
    MAX_VISITOR_QUESTIONS  questions one visitor (IP address) may ask per 24 hours
    AGENT_MODEL            OpenRouter chat model (must support tool calling)
    SEARCH_MODE            semantic, keyword or hybrid
"""

import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_VISITOR_QUESTIONS = int(os.getenv("MAX_VISITOR_QUESTIONS", "30"))

# The candidate's documents (CV, certificates, references, ...): one collection.
PROFILE_COLLECTION = "profile_docs"

# How the search tool finds passages:
#   "semantic" - embedding similarity (finds passages with the same meaning)
#   "keyword"  - BM25 keyword match (finds exact terms like "Kubernetes" or "AWS")
#   "hybrid"   - both, merged with reciprocal rank fusion
SEARCH_MODES = ("semantic", "keyword", "hybrid")
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid").strip().lower()
if SEARCH_MODE not in SEARCH_MODES:
    raise ValueError(f"SEARCH_MODE must be one of {SEARCH_MODES}, got {SEARCH_MODE!r}")
DEFAULT_SELECTION_MODE = SEARCH_MODE
DEFAULT_CHUNKS_RETRIEVED = 4  # chunks returned by one search

# OpenRouter model ids (without the "openrouter:" prefix).
AGENT_MODEL = os.getenv("AGENT_MODEL", "").strip() or "openai/gpt-4o-mini"
# Embedding model for build_index.py; the snapshot records it, and the chat API embeds
# questions with the same model.
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-large"
