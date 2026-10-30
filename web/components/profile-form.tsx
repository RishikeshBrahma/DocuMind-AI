"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { createClient } from "@/lib/supabase/client";
import FriendsPanel from "@/components/friends-panel";

export default function ProfileForm({ initialName, initialAvatar, initialVisibility }: { initialName: string; initialAvatar: string; initialVisibility: "friends" | "everyone" }) {
  const router = useRouter();
  const supabase = createClient();
  const [name, setName] = useState(initialName);
  const [avatar, setAvatar] = useState(initialAvatar);
  const [visibility, setVisibility] = useState(initialVisibility);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  async function uploadAvatar(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    if (!file.type.startsWith("image/") || file.size > 5 * 1024 * 1024) { setMsg("Choose an image under 5 MB."); return; }
    setBusy(true); setMsg(null);
    const { data: { user } } = await supabase.auth.getUser();
    if (!user) { setMsg("Please sign in again."); setBusy(false); return; }
    const ext = file.type === "image/png" ? "png" : file.type === "image/webp" ? "webp" : "jpg";
    const path = `${user.id}/profile-${Date.now()}.${ext}`;
    const { error } = await supabase.storage.from("avatars").upload(path, file, { contentType: file.type });
    if (error) { setMsg(error.message); setBusy(false); return; }
    setAvatar(supabase.storage.from("avatars").getPublicUrl(path).data.publicUrl);
    setBusy(false);
  }

  async function save(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setMsg(null);
    const { data: { user } } = await supabase.auth.getUser();
    const { error } = await supabase.from("profiles").update({ display_name: name.trim(), avatar_url: avatar || null, profile_visibility: visibility }).eq("id", user!.id);
    setBusy(false); setMsg(error ? error.message : "Profile saved.");
    if (!error) router.refresh();
  }

  return <>
    <form onSubmit={save}>
      <label className="profile-avatar-picker" title="Click to change profile picture">
        {avatar ? <img src={avatar} alt="Profile picture" /> : <span>{(name || "?").slice(0, 1).toUpperCase()}</span>}
        <input aria-label="Upload profile picture" type="file" accept="image/png,image/jpeg,image/webp" onChange={uploadAvatar} />
        <small>{busy ? "Uploading…" : "Edit photo"}</small>
      </label>
      <label htmlFor="name">Display name</label>
      <input id="name" value={name} onChange={(event) => setName(event.target.value)} maxLength={80} />
      <label htmlFor="visibility">See my profile</label>
      <select id="visibility" value={visibility} onChange={(event) => setVisibility(event.target.value as "friends" | "everyone")}>
        <option value="friends">Friends only</option>
        <option value="everyone">Everyone</option>
      </select>
      <div className="row" style={{ marginTop: 16 }}><button type="submit" disabled={busy}>{busy ? "Saving…" : "Save profile"}</button>{msg && <span className="muted">{msg}</span>}</div>
    </form>
    <FriendsPanel />
  </>;
}
