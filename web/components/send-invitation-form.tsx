"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { createClient } from "@/lib/supabase/client";

type Workspace = { id: string; name: string };

export default function SendInvitationForm({ workspaces, currentWorkspaceId }: { workspaces: Workspace[]; currentWorkspaceId?: string }) {
  const supabase = createClient();
  const router = useRouter();
  const [workspaceId] = useState(currentWorkspaceId ?? "");
  const [email, setEmail] = useState("");
  const [role, setRole] = useState("viewer");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [inviteUrl, setInviteUrl] = useState("");
  const [open, setOpen] = useState(false);
  const [friendMatches, setFriendMatches] = useState<{id:string;display_name:string|null;email:string}[]>([]);

  useEffect(() => {
    if (email.trim().length < 2) { setFriendMatches([]); return; }
    const timer = setTimeout(async () => {
      const { data } = await supabase.rpc("search_people", { p_query: email.trim() });
      const { data: friends } = await supabase.rpc("list_friends");
      const friendIds = new Set((friends ?? []).map((friend: {id:string}) => friend.id));
      setFriendMatches((data ?? []).filter((person: {id:string}) => friendIds.has(person.id)));
    }, 250);
    return () => clearTimeout(timer);
  }, [email]);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (busy || !workspaceId) return;
    setBusy(true); setMessage(""); setInviteUrl("");
    const { data: { user } } = await supabase.auth.getUser();
    if (!user) { setMessage("Please sign in again."); setBusy(false); return; }
    const { data, error } = await supabase.from("invitations").insert({ workspace_id: workspaceId, email: email.trim().toLowerCase(), role, invited_by: user.id }).select("token").single();
    setBusy(false);
    if (error) { setMessage(error.message); return; }
    setMessage("Invitation created. Share the sign-in link; the invitation will appear for the matching email:");
    setInviteUrl(`${window.location.origin}/signin`);
    setEmail("");
    router.refresh();
  }

  return <>
    <button type="button" onClick={() => { setMessage(""); setInviteUrl(""); setOpen(true); }}>Colaboration</button>
    {open && <div className="invite-modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setOpen(false); }}>
    <form className="card invite-modal" onSubmit={submit}>
    <button type="button" className="invite-modal-close" aria-label="Close" onClick={() => setOpen(false)}>×</button>
    <h2 style={{ marginTop: 0 }}>Send an invitation</h2>
    {workspaces.length ? <>
      <label htmlFor="invite-email">User email</label>
      <input id="invite-email" type="email" required value={email} onChange={(event) => setEmail(event.target.value)} placeholder="name@example.com" />
      {friendMatches.length > 0 && <div className="invite-friend-matches">{friendMatches.map((friend) => <button type="button" className="secondary" key={friend.id} onClick={() => { setEmail(friend.email); setFriendMatches([]); }}>{friend.display_name || friend.email} · {friend.email}</button>)}</div>}
      <label htmlFor="invite-role">Role</label>
      <select id="invite-role" value={role} onChange={(event) => setRole(event.target.value)}><option value="viewer">Viewer</option><option value="editor">Editor</option><option value="admin">Admin</option></select>
      <div style={{ marginTop: 14 }}><button disabled={busy}>{busy ? "Sending…" : "Send invitation"}</button></div>
    </> : <p className="muted">You need admin access to a workspace to invite users.</p>}
    {message && <p className={inviteUrl ? "notice" : "error"}>{message}</p>}
    {inviteUrl && <div className="row"><input aria-label="Invitation link" readOnly value={inviteUrl} onFocus={(event) => event.currentTarget.select()} /><button type="button" className="secondary" onClick={() => navigator.clipboard.writeText(inviteUrl)}>Copy link</button><button type="button" className="secondary" onClick={() => setOpen(false)}>Done</button></div>}
  </form>
  </div>}
  </>;
}
