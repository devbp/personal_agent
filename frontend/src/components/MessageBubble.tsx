import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatMessage } from "../types";

interface Props {
  message: ChatMessage;
  candidateName: string;
}

/** One chat message: only its text (answers are Markdown; raw HTML is not rendered). */
export function MessageBubble({ message, candidateName }: Props) {
  const isUser = message.role === "user";
  return (
    <article className={`message ${isUser ? "message-user" : "message-assistant"}`}>
      <div className="message-author">{isUser ? "You" : `${candidateName}'s assistant`}</div>
      <div className={`bubble${message.error ? " bubble-error" : ""}`}>
        {isUser ? (
          <p className="plain">{message.content}</p>
        ) : (
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
        )}
      </div>
    </article>
  );
}
