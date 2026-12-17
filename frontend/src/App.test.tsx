import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App, { MESSAGES_KEY } from "./App";
import { transcriptMarkdown } from "./transcript";
import type { Config } from "./types";

const visitorConfig: Config = {
  candidate_name: "Alex Example",
  suggestions: ["Give me a short summary of Alex Example's profile."],
  max_visitor_questions: 30,
  max_question_chars: 8000,
};

type Handler = (url: string, init?: RequestInit) => { status?: number; body?: unknown };

function mockFetch(handler: Handler) {
  const fn = vi.fn(async (url: string, init?: RequestInit) => {
    const { status = 200, body } = handler(url, init);
    return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

beforeEach(() => localStorage.clear());
afterEach(() => vi.unstubAllGlobals());

describe("visitor", () => {
  it("shows suggestions, sends only the question and renders the Markdown answer", async () => {
    const fetchMock = mockFetch((url, init) => {
      if (url === "/api/config") return { body: visitorConfig };
      if (url === "/api/chat" && init?.method === "POST") {
        expect(JSON.parse(String(init.body))).toEqual({ message: "Python?" });
        return { body: { answer: "Alex has **5 years** of Python experience.", questions_left: 29 } };
      }
      throw new Error(`unexpected ${url}`);
    });
    render(<App />);

    expect(await screen.findByRole("heading", { name: "Ask about Alex Example" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /short summary/ })).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText("Your question"), "Python?{Enter}");

    expect(await screen.findByText("5 years")).toHaveProperty("tagName", "STRONG");
    expect(screen.getByText("Python?")).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2);
    // kept in the browser, so a reload shows the conversation again
    expect(JSON.parse(localStorage.getItem(MESSAGES_KEY)!)).toHaveLength(2);
  });

  it("shows the conversation kept in the browser after a reload", async () => {
    localStorage.setItem(
      MESSAGES_KEY,
      JSON.stringify([
        { id: "a", role: "user", content: "Where did Alex study?" },
        { id: "b", role: "assistant", content: "TU Munich (cv.pdf, p. 1)." },
      ]),
    );
    const fetchMock = mockFetch(() => ({ body: visitorConfig }));
    render(<App />);
    expect(await screen.findByText("Where did Alex study?")).toBeInTheDocument();
    expect(screen.getByText("TU Munich (cv.pdf, p. 1).")).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(1); // only /api/config: no history on the server
  });

  it("disables the question box when the daily limit is reached", async () => {
    mockFetch((url) => {
      if (url === "/api/config") return { body: visitorConfig };
      return { status: 429, body: { detail: "You've reached the limit of 30 questions for today." } };
    });
    render(<App />);
    await screen.findByRole("heading", { name: "Ask about Alex Example" });
    await userEvent.type(screen.getByLabelText("Your question"), "One more?{Enter}");

    expect(await screen.findAllByText(/reached the limit/)).toHaveLength(2); // error bubble + notice
    expect(screen.getByLabelText("Your question")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
  });

  it("shows a message when the server can't be reached", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Can't reach the chat server");
  });

  it("Clear chat forgets the conversation in the browser", async () => {
    localStorage.setItem(MESSAGES_KEY, JSON.stringify([{ id: "a", role: "assistant", content: "Hello" }]));
    mockFetch(() => ({ body: visitorConfig }));
    render(<App />);
    await screen.findByText("Hello");
    await userEvent.click(screen.getByRole("button", { name: "Clear chat" }));
    await waitFor(() => expect(screen.queryByText("Hello")).not.toBeInTheDocument());
    expect(localStorage.getItem(MESSAGES_KEY)).toBeNull();
    expect(screen.getByText("Try asking:")).toBeInTheDocument();
  });
});

describe("answers", () => {
  it("show only the message text, and the questions left when few remain", async () => {
    mockFetch((url) => {
      if (url === "/api/config") return { body: visitorConfig };
      return { body: { answer: "Alex knows Python.", questions_left: 3 } };
    });
    render(<App />);
    await screen.findByRole("heading", { name: "Ask about Alex Example" });
    await userEvent.type(screen.getByLabelText("Your question"), "Python?{Enter}");

    const answer = await screen.findByText("Alex knows Python.");
    // only the message: no search panel, scores, cost line or model picker
    expect(answer.closest("article")?.textContent).toBe("Alex Example's assistantAlex knows Python.");
    expect(document.querySelector("details, select")).toBeNull();
    expect(screen.getByText("3 questions left today")).toBeInTheDocument();
  });
});

describe("transcript", () => {
  it("writes questions and answers as Markdown, without error messages", () => {
    const md = transcriptMarkdown(
      [
        { id: "1", role: "user", content: "Skills?" },
        { id: "2", role: "assistant", content: "Python (cv.pdf, p. 1)." },
        { id: "3", role: "assistant", content: "Server down", error: true },
      ],
      "Alex Example",
      new Date(2026, 11, 17),
    );
    expect(md).toContain("# Questions about Alex Example");
    expect(md).toContain("## Question\n\nSkills?");
    expect(md).toContain("## Answer\n\nPython (cv.pdf, p. 1).");
    expect(md).not.toContain("Server down");
  });
});
