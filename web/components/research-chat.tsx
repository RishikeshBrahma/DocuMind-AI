"use client";

import { useState } from "react";

type Doc = { id: string; filename: string };
type Message = { role: "user" | "assistant"; content: string; citations?: any[] };

export default function ResearchChat({ documents }: { documents: Doc[] }) {
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function toggle(id: string) {
    const next = new Set(selected);
    next.has(id) ? next.delete(id) : next.add(id);
    setSelected(next);
  }

  async function ask(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim() || busy) return;
    setBusy(true);
    setError(null);
    const userMsg: Message = { role: "user", content: question };
    setMessages((m) => [...m, userMsg]);
    try {
      const res = await fetch("/research/api-ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          // Empty selection => let the backend use all documents in the caller's scope.
          document_ids: selected.size ? Array.from(selected) : null,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data?.error ?? data?.detail ?? `Request failed (${res.status}).`);
      } else {
        setMessages((m) => [
          ...m,
          { role: "assistant", content: data.answer ?? JSON.stringify(data), citations: data.citations },
        ]);
      }
    } catch {
      setError("Could not reach the research service.");
    } finally {
      setQuestion("");
      setBusy(false);
    }
  }

  return (
    <div>
      <div className="card">
        <strong className="muted">Filter documents (optional)</strong>
        <div className="row" style={{ marginTop: 8 }}>
          {documents.length === 0 && <span className="muted">No completed documents yet.</span>}
          {documents.map((d) => (
            <label key={d.id} className="pill" style={{ cursor: "pointer" }}>
              <input
                type="checkbox"
                style={{ width: "auto", marginRight: 6 }}
                checked={selected.has(d.id)}
                onChange={() => toggle(d.id)}
              />
              {d.filename}
            </label>
          ))}
        </div>
      </div>

      <div className="card">
        {messages.map((m, i) => (
          <div key={i} style={{ marginBottom: 16 }}>
            <p className={m.role === "user" ? "muted" : undefined}>
              <strong>{m.role === "user" ? "You: " : "Assistant: "}</strong>
              {m.content}
            </p>
            {m.citations?.length ? (
              <ul className="muted">
                {m.citations.map((c: any, j: number) => (
                  <li key={j}>
                    {c.filename ?? c.document_id} · p.{c.page_number ?? c.page ?? "?"}
                  </li>
                ))}
              </ul>
            ) : null}
          </div>
        ))}

        <form onSubmit={ask} className="row">
          <input
            placeholder="Ask a question about your documents…"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            style={{ flex: 1, minWidth: 240 }}
          />
          <button type="submit" disabled={busy}>
            {busy ? "Thinking…" : "Ask"}
          </button>
        </form>
        {error && <p className="error">{error}</p>}
      </div>
    </div>
  );
}
