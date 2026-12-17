"""Streamlit resources shared by all pages.

One FilesEmbeddings per embedding model for the whole app: it caches each collection's
keyword (BM25) index and clears it when documents are added or a collection is reset, so
every page must use the same instance to see those changes.

The embedding model is chosen on the settings page and kept in st.session_state, so the
chat, test-case and settings pages of one session all use the same model.

Owner mode (OWNER_MODE=true in .env) shows the owner's pages and tools without a login;
leave it off for the public app that hiring managers use.
"""

import os

import streamlit as st
from dotenv import find_dotenv, load_dotenv

from llmragap.files_embeddings import DEFAULT_EMBEDDING_MODEL, FilesEmbeddings

load_dotenv(find_dotenv())

EMBEDDING_MODEL_KEY = "embedding_model"  # session_state key: the chosen embedding model id

# The owner's account in Supabase (app_users.username): their session costs are saved
# under it and shown on the Cost analysis page. Empty: costs are not saved.
OWNER_USERNAME = os.getenv("OWNER_USERNAME", "").strip()


def owner_mode() -> bool:
    """True when OWNER_MODE is on in .env: every session of this app is the owner's, with
    the owner pages (documents, test cases, costs), the model picker and the costs.

    There is no login: anyone who can open an app running in owner mode can change the
    documents, so only turn it on where just the owner can reach the app.
    """
    return os.getenv("OWNER_MODE", "").strip().lower() in {"1", "true", "yes", "on"}


def current_embedding_model() -> str:
    """The embedding model this session uses (set on the settings page)."""
    return st.session_state.get(EMBEDDING_MODEL_KEY, DEFAULT_EMBEDDING_MODEL)


@st.cache_resource(max_entries=5)
def get_files_embeddings_for(embedding_model: str) -> FilesEmbeddings:
    """Open the Chroma collections of one embedding model once, for all pages and sessions."""
    return FilesEmbeddings(embedding_model=embedding_model)


def get_files_embeddings() -> FilesEmbeddings:
    """The FilesEmbeddings for this session's embedding model."""
    return get_files_embeddings_for(current_embedding_model())
