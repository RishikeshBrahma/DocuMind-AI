"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { createClient } from "@/lib/supabase/client";

export default function NewWorkspaceForm() {
  const router = useRouter();
  const supabase = createClient();
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function create(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim() || busy) return;
    setBusy(true);
    setError(null);
    const { error } = await supabase.rpc("create_workspace", { p_name: name.trim() });
    setBusy(false);
    if (error) {
      setError(error.message);
      return;
    }
    setName("");
    router.refresh();
  }

  return (
    <form onSubmit={create} className="card row">
      <input
        placeholder="New workspace name"
        value={name}
        onChange={(e) => setName(e.target.value)}
        style={{ flex: 1, minWidth: 220 }}
      />
      <button type="submit" disabled={busy}>{busy ? "Creating…" : "Create workspace"}</button>
      {error && <span className="error">{error}</span>}
    </form>
  );
}
