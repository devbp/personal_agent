"""The snapshot search (profile_index.py), with tiny hand-made embeddings."""

import json

import pytest

from llmragap.profile_index import ProfileIndex, file_name, write_snapshot


class FakeEmbeddings:
    """3-dimensional "embeddings": python, education, kubernetes."""

    def embed_query(self, query: str) -> list[float]:
        q = query.lower()
        return [float("python" in q), float("study" in q or "education" in q), float("kubernetes" in q)]


@pytest.fixture
def index(tmp_path) -> ProfileIndex:
    path = tmp_path / "snapshot.json"
    write_snapshot(
        "fake/embed",
        ["cv.pdf::chunk-0", "cv.pdf::chunk-1", "refs.pdf::chunk-0"],
        ["Senior ML engineer, 5 years Python and LangChain.", "M.Sc. Computer Science, TU Munich.", "Reference: great Kubernetes work."],
        [{"source": r"C:\Users\me\documents\cv.pdf", "page": 0}, {"source": "/home/me/cv.pdf", "page": 1}, {"source": "refs.pdf", "page": 0}],
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        path=path,
    )
    return ProfileIndex(path, embeddings_factory=lambda model, tracker: FakeEmbeddings())


def test_snapshot_keeps_only_file_names(index, tmp_path):
    assert {d.metadata["source"] for d in index.docs} == {"cv.pdf", "refs.pdf"}
    assert "Users" not in (tmp_path / "snapshot.json").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "snapshot.json").read_text(encoding="utf-8"))["embedding_model"] == "fake/embed"


def test_file_name_handles_windows_and_posix_paths():
    assert file_name(r"C:\a\b\cv.pdf") == "cv.pdf"
    assert file_name("/a/b/cv.pdf") == "cv.pdf"


def test_semantic_search_finds_closest_chunk_with_distance(index):
    [doc] = index.search("profile_docs", "Where did they study?", "semantic", 1)
    assert doc.id == "cv.pdf::chunk-1"
    assert doc.metadata["score"] == pytest.approx(0.0)
    assert "score" not in index.docs[1].metadata  # results are copies


def test_keyword_search(index):
    [doc] = index.search("profile_docs", "Kubernetes", "keyword", 2)
    assert doc.id == "refs.pdf::chunk-0"


def test_hybrid_search_merges_both(index):
    ids = [d.id for d in index.search("profile_docs", "Python LangChain", "hybrid", 2)]
    assert ids[0] == "cv.pdf::chunk-0"


def test_missing_snapshot_gives_empty_index(tmp_path):
    empty = ProfileIndex(tmp_path / "missing.json")
    assert len(empty) == 0
    assert empty.search("profile_docs", "anything", "hybrid", 4) == []


def test_unknown_mode_or_collection_is_rejected(index):
    with pytest.raises(ValueError):
        index.search("profile_docs", "x", "fuzzy", 4)
    with pytest.raises(ValueError):
        index.search("law_docs", "x", "hybrid", 4)
