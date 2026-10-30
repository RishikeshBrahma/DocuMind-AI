"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { createClient } from "@/lib/supabase/client";

const TEMPLATES = ["ieee", "acm", "springer", "generic"];

export default function NewPaperForm({ workspaceId }: { workspaceId: string }) {
  const router = useRouter();
  const supabase = createClient();
  const [title, setTitle] = useState("");
  const [template, setTemplate] = useState("ieee");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function create(e: React.FormEvent) {
    e.preventDefault();
    if (!title.trim() || busy) return;
    setBusy(true);
    setError(null);
    const {
      data: { user },
    } = await supabase.auth.getUser();
    const { error } = await supabase.from("papers").insert({
      workspace_id: workspaceId,
      owner_id: user!.id,
      title: title.trim(),
      template,
      visibility: "private",
    });
    setBusy(false);
    if (error) {
      setError(error.message);
      return;
    }
    setTitle("");
    router.refresh();
  }

  return (
    <form onSubmit={create} className="card row">
      <input
        placeholder="New paper title"
        value={title}
        onChange={(e) => setTitle(e.target.value)}
        style={{ flex: 1, minWidth: 220 }}
      />
      <select value={template} onChange={(e) => setTemplate(e.target.value)} style={{ width: 160 }}>
        {TEMPLATES.map((t) => (
          <option key={t} value={t}>{t.toUpperCase()}</option>
        ))}
      </select>
      <button type="submit" disabled={busy}>{busy ? "Creating…" : "New paper"}</button>
      {error && <span className="error">{error}</span>}
    </form>
  );
}
