import { useState, type FormEvent, type KeyboardEvent } from "react";

interface Props {
  candidateName: string;
  maxChars: number; // the chat API's limit (from /api/config)
  disabled: boolean;
  disabledReason?: string;
  onSend: (text: string) => void;
}

/** Question box: Enter sends, Shift+Enter adds a line (for pasted job descriptions). */
export function Composer({ candidateName, maxChars, disabled, disabledReason, onSend }: Props) {
  const [text, setText] = useState("");
  const trimmed = text.trim();
  const tooLong = text.length > maxChars;

  function submit(event?: FormEvent) {
    event?.preventDefault();
    if (!trimmed || disabled || tooLong) return;
    onSend(trimmed);
    setText("");
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <form className="composer" onSubmit={submit}>
      <label htmlFor="question" className="visually-hidden">
        Your question
      </label>
      <textarea
        id="question"
        rows={2}
        value={text}
        placeholder={disabledReason ?? `Ask about ${candidateName}, or paste a job description`}
        disabled={disabled && Boolean(disabledReason)}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={onKeyDown}
      />
      <div className="composer-row">
        <span className={`char-count${tooLong ? " too-long" : ""}`}>
          {text.length > maxChars * 0.8 && `${text.length.toLocaleString()} / ${maxChars.toLocaleString()}`}
        </span>
        <button type="submit" className="button primary" disabled={!trimmed || disabled || tooLong}>
          Send
        </button>
      </div>
    </form>
  );
}
