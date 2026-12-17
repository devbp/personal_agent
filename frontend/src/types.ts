// JSON shapes returned by the chat API (src/llmragap/chat_api.py).

export interface Config {
  candidate_name: string;
  suggestions: string[];
  max_visitor_questions: number;
  max_question_chars: number;
}

export interface ChatResponse {
  answer: string; // the answer text only
  questions_left: number;
}

/** A message as the page shows it (kept in the browser; the API has no memory). */
export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  error?: boolean;
}
