"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { createClient } from "@/lib/supabase/client";

const MAX_BYTES = 50 * 1024 * 1024; // 50 MB
const BUCKET = "documents";

export default function DocumentUploader({ workspaceId }: { workspaceId: string }) {
  const router = useRouter();
  const supabase = createClient();
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function onFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setError(null);

    // Validate type by both MIME and magic bytes; never trust the filename alone.
    if (file.type !== "application/pdf" || file.size === 0) {
      setError("Please choose a non-empty PDF file.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setError("File exceeds the 50 MB limit.");
      return;
    }
    const head = new Uint8Array(await file.slice(0, 5).arrayBuffer());
    if (String.fromCharCode(...head) !== "%PDF-") {
      setError("The file is not a valid PDF (bad signature).");
      return;
    }

    const {
      data: { user },
    } = await supabase.auth.getUser();
    if (!user) {
      setError("Your session expired. Please sign in again.");
      return;
    }

    setBusy(true);
    try {
      const documentId = crypto.randomUUID();
      const safeName = file.name.replace(/[^\w.\-]+/g, "_");
      const storagePath = `${workspaceId}/${documentId}/${safeName}`;

      // 1) Create the owning documents row (RLS enforces ownership + role).
      const { error: insertErr } = await supabase.from("documents").insert({
        id: documentId,
        workspace_id: workspaceId,
        owner_id: user.id,
        filename: safeName,
        title: file.name,
        storage_path: storagePath,
        mime_type: "application/pdf",
        size_bytes: file.size,
        status: "queued",
        visibility: "workspace",
      });
      if (insertErr) throw insertErr;

      // 2) Upload bytes to the private bucket at the authorized path.
      setStatus("Uploading…");
      const { error: upErr } = await supabase.storage.from(BUCKET).upload(storagePath, file, {
        contentType: "application/pdf",
        upsert: false,
      });
      if (upErr) throw upErr;

      setStatus("Uploaded. Processing will be queued.");
      router.refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="card">
      <h3 style={{ marginTop: 0 }}>Upload a PDF</h3>
      <input type="file" accept="application/pdf" onChange={onFile} disabled={busy} />
      {busy && <p className="muted">{status ?? "Working…"}</p>}
      {status && !busy && <p className="notice">{status}</p>}
      {error && <p className="error">{error}</p>}
    </div>
  );
}
