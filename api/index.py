"""Vercel entry point: the FastAPI chat API (src/llmragap/chat_api.py) as a Python function.

vercel.json rewrites every /api/* request to this function; FastAPI sees the original
path (/api/chat, /api/config, /api/health). The React frontend (frontend/dist) is served
by Vercel itself.
"""

import sys
from pathlib import Path

# The package lives in src/; make it importable even if Vercel doesn't install the project.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llmragap.chat_api import app  # noqa: E402,F401  (Vercel looks for `app`)
