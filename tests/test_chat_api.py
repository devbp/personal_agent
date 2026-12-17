"""The chat API (chat_api.py) with a fake chat model, fake embeddings and no safety model."""

import itertools

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import llmragap.chat_api as api
import llmragap.Main_Rag_Agent as agent_module
from llmragap.profile_index import ProfileIndex, write_snapshot
from llmragap.safeguard import SAFE, SafeGuard, Verdict


class FakeChatModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class FakeEmbeddings:
    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0]


def replies(fail: dict):
    """Search once, then answer; raise instead while fail["on"] is set."""
    for n in itertools.count(1):
        if fail["on"]:
            raise RuntimeError("OpenRouter is down (internal detail)")
        yield AIMessage("", tool_calls=[{"name": "search_profile_docs", "args": {"query": "Python"}, "id": f"c{n}"}])
        yield AIMessage(f"Alex has 5 years of Python experience. ({n})")


@pytest.fixture
def client(tmp_path, monkeypatch):
    path = tmp_path / "snapshot.json"
    write_snapshot("fake/embed", ["cv.pdf::chunk-0"], ["5 years Python."], [{"source": "cv.pdf", "page": 0}], [[1, 0]], path=path)
    fail = {"on": False}
    monkeypatch.setattr(agent_module, "init_chat_model", lambda *a, **k: FakeChatModel(messages=replies(fail)))
    monkeypatch.setattr(SafeGuard, "check", lambda self, *a, **k: Verdict(SAFE, "test"))
    monkeypatch.setattr(api, "ProfileIndex", lambda: ProfileIndex(path, embeddings_factory=lambda m, t: FakeEmbeddings()))
    api.get_index.cache_clear()
    api.get_agent.cache_clear()
    api._visitor_questions.clear()
    test_client = TestClient(api.app)
    test_client.fail = fail
    yield test_client
    api.get_index.cache_clear()
    api.get_agent.cache_clear()


def test_health_reports_loaded_chunks(client):
    assert client.get("/api/health").json() == {"status": "ok", "chunks": 1}


def test_config(client):
    config = client.get("/api/config").json()
    assert config["candidate_name"] == "Alex Example"
    assert config["max_visitor_questions"] == 2
    assert len(config["suggestions"]) == 4


def test_chat_returns_only_the_answer(client):
    response = client.post("/api/chat", json={"message": "Python experience?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Alex has 5 years of Python experience. (1)", "questions_left": 1}


def test_daily_limit_per_visitor(client):
    assert client.post("/api/chat", json={"message": "1"}).json()["questions_left"] == 1
    assert client.post("/api/chat", json={"message": "2"}).json()["questions_left"] == 0
    limited = client.post("/api/chat", json={"message": "3"})
    assert limited.status_code == 429
    assert "limit of 2 questions" in limited.json()["detail"]


def test_failed_answer_is_generic_and_not_counted(client):
    client.fail["on"] = True
    response = client.post("/api/chat", json={"message": "boom"})
    assert response.status_code == 502
    assert "internal detail" not in response.text
    assert sum(len(t) for t in api._visitor_questions.values()) == 0


def test_message_length_is_checked(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={"message": "x" * 8001}).status_code == 422


def test_vercel_uses_forwarded_client_ip(client, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    client.post("/api/chat", json={"message": "hi"}, headers={"X-Forwarded-For": "203.0.113.7, 10.0.0.1"})
    assert list(api._visitor_questions) == ["203.0.113.7"]


def test_vercel_entry_point_exposes_the_app():
    import importlib.util
    from pathlib import Path

    entry = Path(__file__).resolve().parents[1] / "api" / "index.py"
    spec = importlib.util.spec_from_file_location("vercel_entry", entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.app is api.app
