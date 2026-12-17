import type { ChatMessage } from "./types";

/** The conversation as Markdown, for the "Download" button (built in the browser). */
export function transcriptMarkdown(messages: ChatMessage[], candidateName: string, now = new Date()): string {
  const lines = [`# Questions about ${candidateName}`, "", `Saved ${now.toLocaleString()}`, ""];
  for (const m of messages) {
    if (m.error) continue;
    lines.push(m.role === "user" ? "## Question" : "## Answer", "", m.content.trim(), "");
  }
  return lines.join("\n");
}

/** Offer text as a file download. */
export function downloadText(text: string, fileName: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: "text/markdown;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
