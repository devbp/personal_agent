import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, getConfig, sendMessage } from "./api";
import { Composer } from "./components/Composer";
import { MessageBubble } from "./components/MessageBubble";
import { downloadText, transcriptMarkdown } from "./transcript";
import type { ChatMessage, Config } from "./types";

// The conversation is kept in this browser only (the API has no memory), so a reload shows it again.
export const MESSAGES_KEY = "candidate-chat-messages";
const MAX_STORED_MESSAGES = 100;

function readMessages(): ChatMessage[] {
  try {
    const stored = JSON.parse(localStorage.getItem(MESSAGES_KEY) ?? "[]");
    return Array.isArray(stored) ? stored : [];
  } catch {
    return []; // storage blocked (private mode, settings) or unreadable
  }
}

function writeMessages(messages: ChatMessage[]): void {
  try {
    if (messages.length) localStorage.setItem(MESSAGES_KEY, JSON.stringify(messages.slice(-MAX_STORED_MESSAGES)));
    else localStorage.removeItem(MESSAGES_KEY);
  } catch {
    // the conversation then lasts only until the page is reloaded
  }
}

let nextId = 0;
const newId = () => `m${Date.now().toString(36)}${++nextId}`;

export default function App() {
  const [config, setConfig] = useState<Config | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>(readMessages);
  const [pending, setPending] = useState(false);
  const [limitMessage, setLimitMessage] = useState<string | null>(null);
  const [questionsLeft, setQuestionsLeft] = useState<number | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    getConfig()
      .then((cfg) => {
        if (cancelled) return;
        setConfig(cfg);
        document.title = `Ask about ${cfg.candidate_name}`;
      })
      .catch((e) => !cancelled && setLoadError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => writeMessages(messages), [messages]);

  useEffect(() => {
    endRef.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
  }, [messages, pending]);

  const ask = useCallback(
    async (text: string) => {
      if (!config || pending) return;
      setMessages((prev) => [...prev, { id: newId(), role: "user", content: text }]);
      setPending(true);
      try {
        const res = await sendMessage(text);
        setQuestionsLeft(res.questions_left);
        setMessages((prev) => [
          ...prev,
          { id: newId(), role: "assistant", content: res.answer },
        ]);
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e);
        if (e instanceof ApiError && e.status === 429) {
          setLimitMessage(message);
          setQuestionsLeft(0);
        }
        setMessages((prev) => [...prev, { id: newId(), role: "assistant", content: message, error: true }]);
      } finally {
        setPending(false);
      }
    },
    [config, pending],
  );

  if (loadError) {
    return (
      <main className="page center">
        <div className="notice notice-error" role="alert">
          {loadError}
        </div>
      </main>
    );
  }
  if (!config) {
    return (
      <main className="page center">
        <div className="loading" aria-live="polite">
          Loading…
        </div>
      </main>
    );
  }

  const name = config.candidate_name;
  const showLeft = questionsLeft !== null && questionsLeft <= 5 && !limitMessage;

  return (
    <div className="page">
      <header className="header">
        <div className="header-text">
          <h1>Ask about {name}</h1>
          <p className="subtitle">
            I'm {name}'s assistant. Ask about experience, skills, projects and education, or paste a job
            description to see how it matches. Answers come only from {name}'s CV and documents.
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="button"
            disabled={messages.length === 0}
            onClick={() => downloadText(transcriptMarkdown(messages, name), "chat.md")}
          >
            Download
          </button>
          <button type="button" className="button" onClick={() => setMessages([])} disabled={pending || messages.length === 0}>
            Clear chat
          </button>
        </div>
      </header>

      <main className="conversation" aria-live="polite" aria-busy={pending}>
        {messages.length === 0 && !pending && (
          <section className="empty">
            <p>Try asking:</p>
            <div className="suggestions">
              {config.suggestions.map((s) => (
                <button key={s} type="button" className="chip" onClick={() => ask(s)} disabled={Boolean(limitMessage)}>
                  {s}
                </button>
              ))}
            </div>
          </section>
        )}
        {messages.map((m) => (
          <MessageBubble key={m.id} message={m} candidateName={name} />
        ))}
        {pending && (
          <div className="message message-assistant">
            <div className="bubble typing" aria-label="The assistant is answering">
              <span />
              <span />
              <span />
            </div>
          </div>
        )}
        <div ref={endRef} />
      </main>

      <footer className="footer">
        {limitMessage && (
          <div className="notice" role="status">
            {limitMessage}
          </div>
        )}
        {showLeft && (
          <div className="questions-left" role="status">
            {questionsLeft} question{questionsLeft === 1 ? "" : "s"} left today
          </div>
        )}
        <Composer
          candidateName={name}
          maxChars={config.max_question_chars}
          disabled={pending || Boolean(limitMessage)}
          disabledReason={limitMessage ? "Question limit reached" : undefined}
          onSend={ask}
        />
        <p className="disclaimer">
          Each question is answered on its own, so please ask complete questions. Answers can contain
          mistakes; please confirm important details with {name} directly.
        </p>
      </footer>
    </div>
  );
}
