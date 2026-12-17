"""Public chat page: hiring managers ask the candidate's agent (Main_Rag_Agent.py) about
the candidate (CANDIDATE_NAME in .env). Answers come only from the candidate's documents,
with citations; other questions are refused (rules in agent.md).

Two views (there is no login):
  - Visitors: a plain chat with the default model and search mode, at most
    MAX_VISITOR_QUESTIONS questions per browser session, and no costs or debug details.
  - The owner (OWNER_MODE=true in .env, see app_resources.owner_mode): also chooses the
    search mode and model, and sees the tool calls, retrieved chunks and costs.
    Documents are managed on the settings page.

Conversation memory: a LangGraph checkpointer stores each conversation on the agent side,
including the tool calls and retrieved passages, so every turn sends only the new
question. Each visitor's browser session is its own thread; in owner mode the thread is
"owner:<OWNER_USERNAME>", so the owner's conversation continues in every session.
The conversations are stored in a local SQLite file (SqliteSaver, CHAT_MEMORY_DB), so they
also survive an app restart.
st.session_state.messages is what the page displays and exports; it is rebuilt from the
checkpointer when a session starts.

Run:
    uv run streamlit run src/llmragap/main_app.py   (or chat_gui.py on its own)
"""

import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from llmragap.agent_models import DEFAULT_AGENT_MODEL, default_index, list_agent_models
from llmragap.app_resources import (
    OWNER_USERNAME,
    current_embedding_model,
    get_files_embeddings,
    get_files_embeddings_for,
    owner_mode,
)
from llmragap.chat_export import build_chat_pdf
from llmragap.files_embeddings import DEFAULT_SELECTION_MODE, SEARCH_MODES, FilesEmbeddings
from llmragap.Main_Rag_Agent import CANDIDATE_NAME, ChatCostCallback, RagAgent
from llmragap.session_cost import (
    init_session_costs,
    money,
    save_session_cost,
    session_total_usd,
    show_cost_save_error,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The chat memory database; set CHAT_MEMORY_DB in .env to keep it somewhere else.
CHAT_MEMORY_DB = Path(os.getenv("CHAT_MEMORY_DB") or PROJECT_ROOT / "chat_memory.sqlite")
# Questions a visitor can ask per browser session: every answer costs model calls, and the
# chat is public. A new browser session starts again at zero, so this is a soft limit.
MAX_VISITOR_QUESTIONS = int(os.getenv("MAX_VISITOR_QUESTIONS", "30"))


class ChatApp:
    """Streamlit chat page around a RagAgent.

    Streamlit reruns this whole script on every interaction, so the chat history
    lives in st.session_state and the slow-to-build objects (Chroma collections,
    agent) are cached with st.cache_resource.
    """

    TITLE = f"Ask about {CANDIDATE_NAME}"
    SUGGESTIONS = {
        ":blue[:material/person:] Profile summary": f"Give me a short summary of {CANDIDATE_NAME}'s profile.",
        ":green[:material/work:] Work experience": f"What is {CANDIDATE_NAME}'s most recent work experience?",
        ":orange[:material/build:] Key skills": f"What are {CANDIDATE_NAME}'s key technical skills?",
        ":violet[:material/school:] Education": f"What is {CANDIDATE_NAME}'s education?",
    }
    MAX_TOOL_OUTPUT_CHARS = 2000  # tool outputs longer than this are cut off in the UI

    def __init__(self):
        """Create the per-session state on first run; search mode and model are set by the sidebar.

        The displayed chat starts from what the agent remembers for this thread, so in
        owner mode the owner's earlier conversation is shown and continued.
        """
        if "chat_thread_id" not in st.session_state:
            st.session_state.chat_thread_id = self.thread_id_for_session()
        if "messages" not in st.session_state:
            st.session_state.messages = self.history_from_memory(st.session_state.chat_thread_id)
        if "questions_asked" not in st.session_state:
            st.session_state.questions_asked = 0  # not reset by "Clear chat" (visitor limit)
        init_session_costs()  # upload_costs, chat_costs, session_id, ... (shared with other pages)
        self.selection_mode = DEFAULT_SELECTION_MODE
        self.agent_model = DEFAULT_AGENT_MODEL  # OpenRouter model id; the owner can change it

    @property
    def is_owner(self) -> bool:
        """True in owner mode (OWNER_MODE=true in .env); otherwise this is a visitor."""
        return owner_mode()

    @property
    def messages(self) -> list[dict]:
        """Chat history for this browser session: {"role", "content", "steps"?} dicts."""
        return st.session_state.messages

    # --- Cached resources (shared across reruns and sessions) ---

    @staticmethod
    def get_vectors_embeddings() -> FilesEmbeddings:
        """The Chroma collections, opened once and shared with the settings page."""
        return get_files_embeddings()

    @staticmethod
    @st.cache_resource
    def get_checkpointer() -> SqliteSaver:
        """Conversation memory for every chat session, keyed by thread id, in a local
        SQLite file (CHAT_MEMORY_DB), so conversations survive an app restart.

        One checkpointer shared by all cached agents and sessions, so switching the search
        mode or the agent model mid-chat keeps the conversation. Streamlit runs each
        session in its own thread, so the connection allows use from other threads
        (check_same_thread=False); SqliteSaver serializes its own access with a lock.
        WAL mode lets the file be read while a write is in progress.
        """
        CHAT_MEMORY_DB.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(CHAT_MEMORY_DB, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        saver = SqliteSaver(conn)
        saver.setup()  # creates the checkpoint tables on first use
        return saver

    @staticmethod
    @st.cache_resource(max_entries=12)
    def get_agent(selection_mode: str, model: str, embedding_model: str) -> RagAgent:
        """Build one agent per search mode, chat model and embedding model
        (kept for the most recent 12 combinations); all share the conversation memory."""
        return RagAgent(
            get_files_embeddings_for(embedding_model),
            selection_mode,
            model=f"openrouter:{model}",
            checkpointer=ChatApp.get_checkpointer(),
        )

    # --- Conversation memory ---

    @staticmethod
    def thread_id_for_session() -> str:
        """The conversation thread: in owner mode "owner:<OWNER_USERNAME>", so the owner's
        conversation continues in every session; otherwise a random id, so every visitor's
        browser session is a separate conversation.
        """
        if owner_mode():
            return f"owner:{OWNER_USERNAME or 'local'}"
        return str(uuid.uuid4())

    @classmethod
    def history_from_memory(cls, thread_id: str) -> list[dict]:
        """Rebuild the displayed chat from the messages the checkpointer holds for a thread.

        A final answer (an AI message without tool calls) closes a turn; the question and
        tool steps before it belong to that turn. The cost per answer isn't stored, so
        restored answers have none. A blocked question was removed from memory, so its
        refusal is shown without it.
        """
        saved = cls.get_checkpointer().get_tuple({"configurable": {"thread_id": thread_id}})
        stored = saved.checkpoint["channel_values"].get("messages", []) if saved else []
        history, turn = [], []
        for message in stored:
            turn.append(message)
            if isinstance(message, AIMessage) and not message.tool_calls:
                question = next((m for m in turn if isinstance(m, HumanMessage)), None)
                if question is not None:
                    history.append({"role": "user", "content": question.text})
                history.append(
                    {"role": "assistant", "content": message.text, "steps": cls.steps_from(turn), "cost": None}
                )
                turn = []
        return history

    @staticmethod
    def steps_from(messages: list) -> list[dict]:
        """The tool calls in one turn's messages, each with its input, output and retrieved chunks."""
        tool_results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
        steps = []
        for m in messages:
            if not isinstance(m, AIMessage):
                continue
            for call in m.tool_calls:
                result = tool_results.get(call["id"])
                docs = (result.artifact if result else None) or []  # chunks returned by the search tool
                # Restored from the checkpointer, the chunks come back as plain dicts.
                docs = [
                    Document(page_content=d["page_content"], metadata=d.get("metadata") or {})
                    if isinstance(d, dict) else d
                    for d in docs
                ]
                steps.append({
                    "tool": call["name"],
                    "input": call["args"],
                    "output": result.text if result else "",
                    "chunks": [
                        {"citation": RagAgent.citation(d), "score": d.metadata.get("score"), "text": d.page_content}
                        for d in docs
                    ],
                })
        return steps

    # --- Agent ---

    def run_agent(self, question: str) -> tuple[str, list[dict], dict]:
        """Send the new question to the agent; it remembers the conversation itself
        (checkpointer, thread = the user's id). Return (answer, tool steps, cost)."""
        cost = ChatCostCallback()  # counts every model call in this run, including inside tools
        # Document searches embed the query; measure that as the change in the embedding total.
        # (The embeddings object is shared, so a simultaneous search in another tab could add to it.)
        embeddings_before = self.get_vectors_embeddings().total_usage["cost_usd"]
        agent = self.get_agent(self.selection_mode, self.agent_model, current_embedding_model())
        new_messages = agent.chat(question, st.session_state.chat_thread_id, callbacks=[cost])
        search_cost = self.get_vectors_embeddings().total_usage["cost_usd"] - embeddings_before
        steps = self.steps_from(new_messages)
        return new_messages[-1].text, steps, {**cost.as_dict(), "search_embedding_usd": search_cost}

    # --- UI parts ---

    def render_header(self) -> None:
        """Page config, title and a caption saying what the chat can answer."""
        # The owner's wide layout leaves room for the tools panel next to the chat.
        st.set_page_config(
            page_title=self.TITLE, page_icon=":material/badge:", layout="wide" if self.is_owner else "centered"
        )
        st.title(f":material/badge: {self.TITLE}")
        st.caption(
            f"I'm {CANDIDATE_NAME}'s assistant. Ask about {CANDIDATE_NAME}'s experience, skills, "
            "projects and education, or paste a job description to see how it matches. Answers "
            f"come only from {CANDIDATE_NAME}'s CV and documents, with the source of each fact."
        )

    def render_sidebar(self) -> None:
        """Sidebar: clear chat and PDF export for everyone; search mode, agent model and the
        session cost for the owner only."""
        with st.sidebar:
            if self.is_owner:
                self.selection_mode = st.segmented_control(
                    "Document search mode",
                    SEARCH_MODES,
                    default=DEFAULT_SELECTION_MODE,
                    required=True,
                )
                self.agent_model = self.select_agent_model()
            if st.button("Clear chat", icon=":material/delete:", width="stretch"):
                self.clear_chat()
            self.render_export_button()
            if self.is_owner:
                st.divider()
                self.render_cost_summary()
            else:
                st.caption(
                    f"Answers can contain mistakes; please confirm important details with {CANDIDATE_NAME} directly."
                )

    @staticmethod
    def select_agent_model() -> str:
        """Pick the agent's model from the models available for the OpenRouter API key."""
        models = list_agent_models()
        return st.selectbox("Agent model", models, index=default_index(models), key="agent_model")

    def render_export_button(self) -> None:
        """Download the chat history as a PDF. The PDF is only built when the button is clicked."""
        # The callable runs in a separate thread without access to st.session_state,
        # so give it a copy of the messages as they are now. Visitors' PDFs hold only the
        # questions and answers (with their sources), not tool calls or costs.
        if self.is_owner:
            messages = list(self.messages)
        else:
            messages = [{"role": m["role"], "content": m["content"]} for m in self.messages]
        st.download_button(
            "Export chat as PDF",
            data=lambda: build_chat_pdf(messages, self.TITLE),
            file_name=f"chat_history_{datetime.now():%Y-%m-%d_%H-%M}.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            width="stretch",
            disabled=not messages,
            on_click="ignore",  # downloading doesn't need to rerun the page
            help="Questions and answers with their sources.",
        )

    money = staticmethod(money)

    @staticmethod
    def plural(n: int, word: str) -> str:
        """'1 answer', '3 answers' (with thousands separators)."""
        return f"{n:,} {word}{'' if n == 1 else 's'}"

    @classmethod
    def format_cost(cls, usage: dict) -> str:
        """'1,234 tokens, $0.000123' for a {"tokens", "cost_usd"} dict."""
        return f"{usage['tokens']:,} tokens, {cls.money(usage['cost_usd'])}"

    @staticmethod
    def save_session_cost() -> None:
        """Send this session's running cost totals to the auth API (see session_cost.py)."""
        save_session_cost()

    def render_cost_summary(self) -> None:
        """Sidebar: everything this session cost (as billed by OpenRouter), with a breakdown."""
        uploads = st.session_state.upload_costs
        chat = st.session_state.chat_costs
        testgen = st.session_state.testgen_costs
        evals = st.session_state.eval_costs
        upload_usd = sum(u["cost_usd"] for u in uploads)
        upload_tokens = sum(u["tokens"] for u in uploads)

        with st.container(border=True):
            st.metric(":material/payments: Total cost this session", self.money(session_total_usd()), border=False)
            st.table(
                {
                    "Part": ["Agent model", "Search embeddings", "Upload embeddings", "Test generation", "Evaluation"],
                    "Cost": [
                        self.money(chat["agent_usd"]),
                        self.money(chat["search_usd"]),
                        self.money(upload_usd),
                        self.money(testgen["usd"]),
                        self.money(evals["usd"]),
                    ],
                    "Details": [
                        f"{self.plural(chat['answers'], 'answer')}, {chat['tokens']:,} tokens",
                        "questions embedded for document search",
                        f"{self.plural(len(uploads), 'file')}, {upload_tokens:,} tokens",
                        f"{self.plural(testgen['runs'], 'run')}, {self.plural(testgen['cases'], 'test case')}",
                        f"{self.plural(evals['runs'], 'run')}, {self.plural(evals['cases'], 'test case')}",
                    ],
                },
                hide_index=True,
            )
            for u in reversed(uploads[-5:]):  # latest uploads first
                st.caption(f"{u['file']}: {u['chunks']} chunks · {self.format_cost(u)}")

    def clear_chat(self) -> None:
        """Forget the conversation (costs stay) and rerun the page.

        The agent's memory of it (the user's thread) is deleted too, so the next question
        starts a fresh conversation in the same thread.
        """
        self.get_checkpointer().delete_thread(st.session_state.chat_thread_id)
        st.session_state.messages = []
        st.session_state.pop("suggestion", None)  # so the old suggestion isn't asked again
        st.rerun()

    def show_step_details(self, step: dict) -> None:
        """A tool call's input (JSON) and output (cut off if very long)."""
        st.json(step["input"])
        output = step["output"]
        if len(output) > self.MAX_TOOL_OUTPUT_CHARS:
            output = output[: self.MAX_TOOL_OUTPUT_CHARS] + "\n..."
        st.text(output)

    def show_steps(self, steps: list[dict]) -> None:
        """Show the agent's tool calls as a collapsed timeline."""
        if not steps:
            return
        with st.expander(f"Used {len(steps)} tool call(s)", type="compact"):
            for step in steps:
                with st.expander(step["tool"], type="step"):
                    self.show_step_details(step)

    def render_tool_panel(self) -> None:
        """Right-hand panel: every tool the agent called this chat, newest question first."""
        st.subheader(":material/build: Tools called")
        turns = [
            (self.messages[i - 1]["content"] if i > 0 else "", msg["steps"])
            for i, msg in enumerate(self.messages)
            if msg["role"] == "assistant" and msg.get("steps")
        ]
        if not turns:
            st.caption("No tools called yet. They appear here after each answer.")
            return

        total = sum(len(steps) for _, steps in turns)
        st.caption(f"{self.plural(total, 'call')} in {self.plural(len(turns), 'answer')}")
        for question, steps in reversed(turns):
            with st.container(border=True):
                st.caption(f":material/help: {question[:120]}{'…' if len(question) > 120 else ''}")
                for step in steps:
                    with st.expander(step["tool"], icon=":material/construction:"):
                        self.show_chunks(step)

    def show_chunks(self, step: dict) -> None:
        """The search query, then each retrieved chunk with its citation and score."""
        chunks = step.get("chunks")
        if not chunks:  # older answers, or no chunks found
            self.show_step_details(step)
            return
        st.caption(f"Query: {step['input'].get('query', step['input'])}")
        for rank, chunk in enumerate(chunks, start=1):
            score = chunk["score"]
            score_text = f"score {score:.4f}" if score is not None else "keyword match (no score)"
            st.markdown(f"**#{rank}** · :blue[{chunk['citation']}] · :orange[{score_text}]")
            st.text(chunk["text"])

    @staticmethod
    def show_message_cost(cost: dict | None) -> None:
        """Small line under an answer: what the model calls for it cost."""
        if not cost:
            return
        total = cost["cost_usd"] + cost.get("search_embedding_usd", 0.0)
        st.caption(
            f":material/payments: {ChatApp.money(total)} · "
            f"{cost['input_tokens']:,} in / {cost['output_tokens']:,} out tokens · "
            f"{ChatApp.plural(cost['calls'], 'model call')}"
        )

    def render_history(self) -> None:
        """Redraw every message so far; for the owner, answers also show their tool calls and cost line."""
        for msg in self.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and self.is_owner:
                    self.show_steps(msg.get("steps", []))
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and self.is_owner:
                    self.show_message_cost(msg.get("cost"))

    def visitor_limit_reached(self) -> bool:
        """True when a visitor has used up MAX_VISITOR_QUESTIONS (the owner has no limit)."""
        return not self.is_owner and st.session_state.questions_asked >= MAX_VISITOR_QUESTIONS

    def get_prompt(self, chat_area) -> str | None:
        """Return the typed question, or a picked suggestion while the chat is empty.

        The chat input stays at the top level so it remains pinned to the bottom of the page;
        the suggestion pills go in the chat column.
        """
        if self.visitor_limit_reached():
            with chat_area:
                st.info(
                    f"You've reached the limit of {MAX_VISITOR_QUESTIONS} questions for this session. "
                    f"Thank you for your interest; please contact {CANDIDATE_NAME} directly for more.",
                    icon=":material/info:",
                )
            st.chat_input("Question limit reached", disabled=True)
            return None
        prompt = st.chat_input(f"Ask about {CANDIDATE_NAME}", submit_mode="disable")
        if not self.messages and not prompt:
            with chat_area:
                picked = st.pills(
                    "Try asking:", list(self.SUGGESTIONS), label_visibility="collapsed", key="suggestion"
                )
            if picked:
                prompt = self.SUGGESTIONS[picked]
        return prompt

    def handle_prompt(self, prompt: str) -> None:
        """Show the question, ask the agent, show and store the answer."""
        st.session_state.questions_asked += 1
        self.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    answer, steps, cost = self.run_agent(prompt)
            except Exception as e:
                print(f"Chat answer failed: {e!r}")
                # Visitors don't see internal error details; the owner does.
                detail = f": {e}" if self.is_owner else ". Please try again in a moment."
                answer, steps, cost = f":red[Sorry, something went wrong{detail}]", [], None
            if self.is_owner:
                self.show_steps(steps)
            st.markdown(answer)
            if self.is_owner:
                self.show_message_cost(cost)

        if cost:
            totals = st.session_state.chat_costs
            totals["answers"] += 1
            totals["tokens"] += cost["input_tokens"] + cost["output_tokens"]
            totals["agent_usd"] += cost["cost_usd"]
            totals["search_usd"] += cost["search_embedding_usd"]
            self.save_session_cost()

        self.messages.append({"role": "assistant", "content": answer, "steps": steps, "cost": cost})
        st.rerun()

    def run(self) -> None:
        """Draw the page; called on every Streamlit rerun."""
        self.render_header()
        show_cost_save_error()
        self.render_sidebar()
        if self.is_owner:  # the tools panel (searches and retrieved chunks) is for the owner
            chat_area, tools_area = st.columns([3, 1], gap="large")
            with tools_area:
                self.render_tool_panel()
        else:
            chat_area = st.container()
        with chat_area:
            self.render_history()
        if prompt := self.get_prompt(chat_area):
            with chat_area:
                self.handle_prompt(prompt)


ChatApp().run()
