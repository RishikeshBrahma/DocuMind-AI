"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { createClient } from "@/lib/supabase/client";

export default function AcceptInvitation({ token }: { token: string }) {
  const router = useRouter();
  const supabase = createClient();
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  async function accept() {
    setBusy(true);
    setMsg(null);
    const { error } = await supabase.rpc("accept_invitation", { p_token: token });
    setBusy(false);
    if (error) {
      setMsg(error.message);
      return;
    }
    setMsg("Accepted.");
    router.refresh();
  }

  return (
    <div className="row">
      <button onClick={accept} disabled={busy}>{busy ? "Accepting…" : "Accept"}</button>
      {msg && <span className="muted">{msg}</span>}
    </div>
  );
}
