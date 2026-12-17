"""Agent middleware that runs before the agent and can end a run early.

SafeGuardMiddleware: jailbreak / prompt-injection check (patterns + classifier, see safeguard.py).

It looks only at the latest user message and, when it blocks it, returns a fixed
answer with jump_to="end", so the chat model and the search tool never run. The blocked
message is also removed from the conversation memory (checkpointer), so it can't reach
the model in a later turn, when it is no longer the latest message and isn't checked again.
"""

from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage, BaseMessage, RemoveMessage
from langgraph.config import get_config
from langgraph.runtime import Runtime

from llmragap.safeguard import SafeGuard


def latest_question(state: AgentState):
    """The latest user message. The conversation memory holds the earlier turns too, so
    only the newest question is new; earlier ones were already checked."""
    return next((m for m in reversed(state["messages"]) if m.type == "human"), None)


def stop_with(answer: str, blocked: BaseMessage) -> dict[str, Any]:
    """End the run at once with this answer: no model call, no search.

    The blocked message is replaced by the answer in the agent state, so the stored
    conversation never contains it.
    """
    return {
        "messages": [RemoveMessage(id=blocked.id), AIMessage(answer)],
        "jump_to": "end",
    }


class SafeGuardMiddleware(AgentMiddleware):
    """Blocks jailbreaks and prompt injection in the latest user message (see safeguard.py).

    Runs before the agent, so a blocked message never reaches the chat model or the search
    tool. If the safety check itself fails (network or model error), the message is blocked
    too: an attack must not get through just because the check was unavailable.
    """

    BLOCKED = (
        "I can't process this message: it looks like an attempt to change or get around my "
        "instructions. Please ask a question about the candidate's background."
    )
    UNAVAILABLE = "The safety check is unavailable right now, so your message was not processed. Please try again."

    def __init__(self, guard: SafeGuard):
        """guard: the SafeGuard that classifies each new question."""
        super().__init__()
        self.guard = guard

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """End the run if the latest question is a jailbreak or injection, or if the check
        itself fails (fail closed); return None to let the agent run."""
        last_question = latest_question(state)
        if last_question is None:
            return None
        try:
            # The run's config carries its callbacks, so the chat's cost line includes this check.
            verdict = self.guard.check(last_question.text, "user", config=get_config())
        except Exception as e:
            print(f"SafeGuard failed, message blocked: {e}")
            return stop_with(self.UNAVAILABLE, last_question)
        if verdict.blocked:
            print(f"SafeGuard blocked a message: {verdict.label} ({verdict.reason})")
            return stop_with(self.BLOCKED, last_question)
        return None
