"""The candidate's personal agent and its cost callback.

RagAgent wraps a LangChain agent (create_agent) that answers hiring managers' questions
about the candidate (CANDIDATE_NAME in .env) using one search tool:
    search_profile_docs - searches the candidate's documents (profile_docs collection)
The system prompt is in agent.md. Middleware blocks jailbreak and prompt-injection
attempts before the agent runs (beforegaurdrail.py).

There is no conversation memory: every question is answered on its own.

The documents are searched through profile_index.ProfileIndex, the JSON snapshot that
build_index.py writes from the PDFs. Run from the command line to ask sample questions:
    uv run python src/llmragap/Main_Rag_Agent.py [semantic|keyword|hybrid]
"""

import os
import re
import sys
from pathlib import Path
from typing import Protocol

from dotenv import find_dotenv, load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.outputs import LLMResult

from llmragap.app_config import (
    AGENT_MODEL,
    DEFAULT_CHUNKS_RETRIEVED,
    DEFAULT_SELECTION_MODE,
    PROFILE_COLLECTION,
    SEARCH_MODES,
)
from llmragap.beforegaurdrail import SafeGuardMiddleware
from llmragap.safeguard import SafeGuard

load_dotenv(find_dotenv())  # OPENROUTER_API_KEY and CANDIDATE_NAME from the project .env


class DocumentSearch(Protocol):
    """What the agent needs from the document store (profile_index.ProfileIndex)."""

    def search(
        self, collection_name: str, query: str, selection_mode: str, chunks_retrieved: int
    ) -> list[Document]: ...

# The person the agent answers questions about, as it should be named in answers.
CANDIDATE_NAME = os.getenv("CANDIDATE_NAME", "").strip() or "the candidate"


class ChatCostCallback(BaseCallbackHandler):
    """Adds up tokens and cost of every chat model call made during one agent run.

    OpenRouter puts the billed cost in each reply's response_metadata["cost"].
    Pass an instance in the run config, e.g.
        agent.invoke(inputs, config={"callbacks": [cost := ChatCostCallback()]})
    """

    def __init__(self):
        """Start all counters at zero; use one instance per agent run."""
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        """LangChain hook after each model call: add its tokens and billed cost."""
        for generations in response.generations:
            for gen in generations:
                message = getattr(gen, "message", None)
                if message is None:
                    continue
                self.calls += 1
                usage = getattr(message, "usage_metadata", None) or {}
                self.input_tokens += usage.get("input_tokens", 0)
                self.output_tokens += usage.get("output_tokens", 0)
                self.cost_usd += float(message.response_metadata.get("cost") or 0.0)

    def as_dict(self) -> dict:
        """The totals as {"calls", "input_tokens", "output_tokens", "cost_usd"} (shown under each answer)."""
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
        }


class RagAgent:
    """The candidate's personal agent for hiring managers (rules in agent.md):

    - questions about the candidate -> searches the candidate's documents, answers in plain text
    - job descriptions              -> lists matching evidence and gaps per requirement
    - anything else                 -> refuses with a fixed message; never answers from its own knowledge
    """

    # The system prompt lives in agent.md next to this file, so it can be edited without
    # touching code. {candidate_name} in it is replaced with the candidate's name.
    PROMPT_TEMPLATE = (Path(__file__).resolve().parent / "agent.md").read_text(encoding="utf-8").strip()

    def __init__(
        self,
        documents: DocumentSearch,
        selection_mode: str = DEFAULT_SELECTION_MODE,
        model: str = f"openrouter:{AGENT_MODEL}",
        chunks_retrieved: int = DEFAULT_CHUNKS_RETRIEVED,
        require_search: bool = False,
        use_guard: bool = True,
        candidate_name: str = CANDIDATE_NAME,
    ):
        """documents: the document store (a ProfileIndex).
        chunks_retrieved: how many chunks each search tool call returns.

        candidate_name: who the agent answers questions about (default: CANDIDATE_NAME
        from .env); it is put into the system prompt.

        use_guard=True checks every question for jailbreaks and prompt injection
        (SafeGuardMiddleware) before the agent runs.

        require_search=True forces at least one search tool call before every answer
        (for tests where every question is about the documents). The chat keeps it False
        so off-topic questions are refused without a search."""
        if selection_mode not in SEARCH_MODES:
            raise ValueError(f"selection_mode must be one of {SEARCH_MODES}, got {selection_mode!r}")
        self.files = documents
        self.selection_mode = selection_mode
        self.model = model
        self.chunks_retrieved = chunks_retrieved
        self.require_search = require_search
        self.guard = SafeGuard() if use_guard else None
        self.candidate_name = candidate_name
        # str.replace, not str.format: the prompt may contain other braces.
        self.system_prompt = self.PROMPT_TEMPLATE.replace("{candidate_name}", candidate_name)
        self.chat_model = init_chat_model(model)
        self.agent = self._build_agent()

    def search_collection(self, collection_name: str, query: str) -> list[Document]:
        """Search one collection with this agent's selection_mode."""
        return self.files.search(collection_name, query, self.selection_mode, self.chunks_retrieved)

    @staticmethod
    def citation(doc: Document) -> str:
        """'cv.pdf, p. 2' for a chunk.

        Pages are stored 0-based (see load_pdf_pages), so add 1 to match the page number
        a PDF viewer shows.
        """
        # Split on both separators: a Windows path must work on Linux (e.g. Vercel) too.
        file = re.split(r"[\\/]", str(doc.metadata.get("source", "unknown document")))[-1]
        page = doc.metadata.get("page")
        return f"{file}, p. {page + 1}" if isinstance(page, int) else file

    @classmethod
    def passage_text(cls, doc: Document) -> str:
        """One passage as the agent sees it: its source (for the agent only; answers don't
        show it, see agent.md), then the text."""
        return f"Source: ({cls.citation(doc)})\n{doc.page_content}"

    @classmethod
    def format_results(cls, results: list[Document]) -> str:
        """Turn search results into text the agent can read, each passage headed by its citation."""
        if not results:
            return "No matching passages found."
        return "\n\n---\n\n".join(cls.passage_text(doc) for doc in results)

    def _build_agent(self):
        """Create the LangChain agent with its search tool over the candidate's documents."""

        # response_format="content_and_artifact": the tool returns (text for the agent, the chunks).
        # The agent only sees the text; the chunks (ToolMessage.artifact) are there for
        # debugging and tests. The chat API returns neither, only the answer.

        @tool(parse_docstring=True, response_format="content_and_artifact")
        def search_profile_docs(query: str) -> tuple[str, list[Document]]:
            """Search the candidate's documents for passages relevant to a query.

            The documents are the candidate's CV and other uploaded files, such as
            certificates, references and project descriptions. Use it for every question
            about the candidate's experience, skills, projects, education or background.

            Args:
                query: Search query, e.g. "Python experience", "most recent position",
                    "education degree university" or "AWS certification".

            Returns:
                The most relevant passages, each labelled with its file and page number.
            """
            docs = self.search_collection(PROFILE_COLLECTION, query)
            return self.format_results(docs), docs

        @wrap_model_call
        def force_search_first(request, handler):
            """Until a search has run for the latest question, the model must call a tool."""
            last_question = max(
                (i for i, m in enumerate(request.messages) if isinstance(m, HumanMessage)), default=-1
            )
            searched = any(isinstance(m, ToolMessage) for m in request.messages[last_question + 1:])
            if not searched:
                request = request.override(tool_choice="any")  # OpenRouter: tool_choice="required"
            return handler(request)

        # Middleware runs in list order: the SafeGuard (jailbreak / prompt injection) first,
        # so a blocked question never reaches the model or the search tool.
        middleware = []
        if self.guard is not None:
            middleware.append(SafeGuardMiddleware(self.guard))
        if self.require_search:
            middleware.append(force_search_first)

        return create_agent(
            model=self.chat_model,
            tools=[search_profile_docs],
            system_prompt=self.system_prompt,
            middleware=middleware,
        )

    def invoke(self, question: str, callbacks: list | None = None) -> dict:
        """Answer one question (no memory of earlier ones) and return the full result:
        "messages" holds the question, the tool calls and results, and the answer last.

        callbacks: e.g. [ChatCostCallback()] to count the model calls' tokens and cost.
        """
        return self.agent.invoke(
            {"messages": [HumanMessage(question)]}, config={"callbacks": callbacks or []}
        )

    def ask(self, question: str) -> str:
        """Run the agent and return only its final answer."""
        return self.invoke(question)["messages"][-1].text

    @staticmethod
    def ask_selection_mode() -> str:
        """Read the mode from the command line, or ask the user (Enter = default)."""
        if len(sys.argv) > 1:
            mode = sys.argv[1].strip().lower()
        else:
            mode = input(
                f"Search mode {SEARCH_MODES} [default: {DEFAULT_SELECTION_MODE}]: "
            ).strip().lower() or DEFAULT_SELECTION_MODE
        if mode not in SEARCH_MODES:
            raise SystemExit(f"Unknown search mode {mode!r}. Choose one of {SEARCH_MODES}.")
        return mode


if __name__ == "__main__":
    from llmragap.profile_index import ProfileIndex  # the snapshot the deployed chat API searches

    files = ProfileIndex()
    if not len(files):
        print("Note: the document snapshot is empty. Run: python -m llmragap.build_index")

    selection_mode = RagAgent.ask_selection_mode()
    print(f"Using {selection_mode} search. Answering about {CANDIDATE_NAME}.")
    rag_agent = RagAgent(files, selection_mode)

    questions = [
        f"Summarize {CANDIDATE_NAME}'s work experience.",  # searches the documents
        "What is the capital of Nepal?",                 # off-topic: refused
    ]
    for question in questions:
        print(f"\nQ: {question}")
        print(f"A: {rag_agent.ask(question)}")
