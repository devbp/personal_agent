// Calls to the FastAPI chat API. All responses are JSON.
import type { ChatResponse, Config } from "./types";

/** API base URL: same origin by default (Vercel, the Vite proxy in dev, or FastAPI serving dist/). */
const BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, "") ?? "";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** Turn FastAPI's error body ({"detail": "..."} or a validation list) into a message. */
async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((d: { msg?: string }) => d.msg ?? "Invalid input").join(" ");
    }
  } catch {
    // not JSON
  }
  return `The server answered with status ${response.status}.`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError("Can't reach the chat server. Please try again in a moment.", 0);
  }
  if (!response.ok) throw new ApiError(await errorMessage(response), response.status);
  return (await response.json()) as T;
}

export function getConfig(): Promise<Config> {
  return request<Config>("/api/config");
}

/** Ask one question. The API has no memory: every question is answered on its own. */
export function sendMessage(message: string): Promise<ChatResponse> {
  return request<ChatResponse>("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
  });
}
