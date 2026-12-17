"""Test setup: settings for the chat API, read when llmragap.app_config is imported.

No network calls: the tests replace the chat model, the embeddings and the safety check.
    uv run pytest
"""

import os

os.environ.update(CANDIDATE_NAME="Alex Example", MAX_VISITOR_QUESTIONS="2", SEARCH_MODE="hybrid")
os.environ.pop("VERCEL", None)
