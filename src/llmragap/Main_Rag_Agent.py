"""The candidate's personal agent and its cost callback.

RagAgent wraps a LangChain agent (create_agent) that answers hiring managers' questions
about the candidate (CANDIDATE_NAME in .env) using one search tool:
    search_profile_docs - searches the candidate's documents (profile_docs collection)
The system prompt is in agent.md. Middleware blocks jailbreak and prompt-injection
attempts before the agent runs (beforegaurdrail.py).

Storage and search are in files_embeddings.py. Run from the command line to ask sample
questions against the documents already uploaded:
    uv run python src/llmragap/Main_Rag_Agent.py [semantic|keyword|hybrid]
"""

import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_core.outputs import LLMResult
from langgraph.checkpoint.base import BaseCheckpointSaver

from llmragap.beforegaurdrail import SafeGuardMiddleware
from llmragap.safeguard import SafeGuard

# Storage and search live in files_embeddings.py; these names are re-exported here
# so `from llmragap.Main_Rag_Agent import FilesEmbeddings, ...` keeps working.
from llmragap.files_embeddings import (  # noqa: F401
    DATA_DIR,
    DEFAULT_CHUNKS_RETRIEVED,
    DEFAULT_SELECTION_MODE,
    PERSIST_DIR,
    PROFILE_COLLECTION,
    SEARCH_MODES,
    FilesEmbeddings,
)

load_dotenv(find_dotenv())  # OPENROUTER_API_KEY and CANDIDATE_NAME from the project .env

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

    - questions about the candidate -> searches the candidate's documents, answers with citations
    - job descriptions              -> lists matching evidence and gaps per requirement
    - follow-ups                    -> reworks its previous answer without a new search
    - anything else                 -> refuses with a fixed message; never answers from its own knowledge
    """

    # The system prompt lives in agent.md next to this file, so it can be edited without
    # touching code. {candidate_name} in it is replaced with the candidate's name.
    PROMPT_TEMPLATE = (Path(__file__).resolve().parent / "agent.md").read_text(encoding="utf-8").strip()

    def __init__(
        self,
        files_embeddings: FilesEmbeddings,
        selection_mode: str = DEFAULT_SELECTION_MODE,
        model: str = "openrouter:openai/gpt-4o-mini",
        chunks_retrieved: int = DEFAULT_CHUNKS_RETRIEVED,
        require_search: bool = False,
        use_guard: bool = True,
        checkpointer: BaseCheckpointSaver | None = None,
        candidate_name: str = CANDIDATE_NAME,
    ):
        """chunks_retrieved: how many chunks each search tool call returns.

        candidate_name: who the agent answers questions about (default: CANDIDATE_NAME
        from .env); it is put into the system prompt.

        checkpointer: conversation memory. With one, use chat(question, thread_id): the
        agent keeps each thread's messages (questions, tool calls, retrieved passages,
        answers) itself, so only the new question is sent. Without one (evaluation,
        command line), every invoke() is a fresh single-question run.

        use_guard=True checks every new question for jailbreaks and prompt injection
        (SafeGuardMiddleware) before the agent runs.

        require_search=True forces at least one search tool call before every answer
        (used by the evaluation, where every question is about the documents). The chat
        keeps it False so off-topic questions are refused, and follow-ups like
        "shorten that" are answered, without a search."""
        if selection_mode not in SEARCH_MODES:
            raise ValueError(f"selection_mode must be one of {SEARCH_MODES}, got {selection_mode!r}")
        self.files = files_embeddings
        self.selection_mode = selection_mode
        self.model = model
        self.chunks_retrieved = chunks_retrieved
        self.require_search = require_search
        self.guard = SafeGuard() if use_guard else None
        self.checkpointer = checkpointer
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
        file = os.path.basename(doc.metadata.get("source", "unknown document"))
        page = doc.metadata.get("page")
        return f"{file}, p. {page + 1}" if isinstance(page, int) else file

    @classmethod
    def passage_text(cls, doc: Document) -> str:
        """One passage as the agent sees it: its citation, then the text."""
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
        # The agent only sees the text; the chat page and the evaluation read the chunks
        # (ToolMessage.artifact), e.g. to show them with their scores.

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
            checkpointer=self.checkpointer,
        )

    def chat(self, question: str, thread_id: str, callbacks: list | None = None) -> list[BaseMessage]:
        """Ask a question in a remembered conversation; return only this turn's new messages
        (the question, tool calls, tool results, the answer last).

        thread_id: one conversation; the checkpointer stores its messages under this id.
        If the run fails, the messages it added are removed again, so a half-finished turn
        (e.g. a tool call without its result) can't break the next question in the thread.
        """
        if self.checkpointer is None:
            raise ValueError("chat() needs a RagAgent created with a checkpointer.")
        config = {"configurable": {"thread_id": thread_id}, "callbacks": callbacks or []}
        before = len(self.thread_messages(thread_id))
        try:
            messages = self.agent.invoke({"messages": [HumanMessage(question)]}, config)["messages"]
        except Exception:
            added = self.thread_messages(thread_id)[before:]
            if added:
                self.agent.update_state(config, {"messages": [RemoveMessage(id=m.id) for m in added]})
            raise
        return messages[before:]

    def thread_messages(self, thread_id: str) -> list[BaseMessage]:
        """Every message the checkpointer holds for a conversation (empty for a new one)."""
        state = self.agent.get_state({"configurable": {"thread_id": thread_id}})
        return state.values.get("messages", [])

    def invoke(self, question: str) -> dict:
        """Run the agent and return the full result, including tool calls and tool outputs."""
        return self.agent.invoke({"messages": [{"role": "user", "content": question}]})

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
    files = FilesEmbeddings()

    # Documents are uploaded on the settings page; warn if the collection is still empty.
    if files.load_chroma_db(PROFILE_COLLECTION)._collection.count() == 0:
        print(f"Note: '{PROFILE_COLLECTION}' is empty. Upload the CV on the settings page.")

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
