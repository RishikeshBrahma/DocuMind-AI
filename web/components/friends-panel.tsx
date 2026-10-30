"use client";

import { useEffect, useState } from "react";
import { createClient } from "@/lib/supabase/client";

type Person = { id: string; display_name: string | null; email: string; avatar_url: string | null };
type RequestRow = Person & { id: string; direction: "received" | "sent" };
type ProfileView = Person & { is_private: boolean };

function Face({ person }: { person: Person }) {
  return <span className="friend-face">{person.avatar_url ? <img src={person.avatar_url} alt="" /> : (person.display_name || person.email).slice(0,1).toUpperCase()}</span>;
}

export default function FriendsPanel() {
  const supabase = createClient();
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<"friends" | "request">("friends");
  const [friends, setFriends] = useState<Person[]>([]);
  const [requests, setRequests] = useState<RequestRow[]>([]);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Person[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const [message, setMessage] = useState("");
  const [viewedProfile, setViewedProfile] = useState<ProfileView | null>(null);
  const [profileLoading, setProfileLoading] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);

  async function refresh() {
    const [{ data: friendData }, { data: requestData }] = await Promise.all([supabase.rpc("list_friends"), supabase.rpc("list_friend_requests")]);
    setFriends((friendData ?? []) as Person[]); setRequests((requestData ?? []) as RequestRow[]);
  }
  useEffect(() => { if (open) void refresh(); }, [open]);
  useEffect(() => {
    let cancelled = false;
    const email = query.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) { setResults([]); setSearching(false); setSearchError(""); return () => { cancelled = true; }; }
    setSearching(true); setSearchError("");
    const timer = setTimeout(async () => {
      // search_people is provided by migration 0005. Filter to exact email in
      // the client so this lookup does not depend on an additional RPC/schema reload.
      const { data, error } = await supabase.rpc("search_people", { p_query: email });
      if (cancelled) return;
      setResults(error ? [] : ((data ?? []) as Person[]).filter((person) => person.email.toLowerCase() === email.toLowerCase()));
      setSearchError(error?.message ?? "");
      setSearching(false);
    }, 250);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [query]);

  async function act(rpc: string, args: Record<string, string>) {
    setMessage("");
    const { error } = await supabase.rpc(rpc, args);
    if (error) {
      if (rpc === "send_friend_request" && (error.code === "23505" || /already sent|duplicate key/i.test(error.message))) {
        setMessage("Friend request already sent.");
        await refresh();
        return;
      }
      setMessage(error.message);
      return;
    }
    setMessage("Done."); await refresh();
  }

  async function removeSelected() {
    for (const id of selected) {
      const { error } = await supabase.rpc("remove_friend", { p_friend: id });
      if (error) { setMessage(error.message); await refresh(); return; }
    }
    setSelected([]); setMessage("Selected friends removed."); await refresh();
  }

  async function openProfile(person: Person) {
    setProfileOpen(true); setProfileLoading(true); setViewedProfile(null); setMessage("");
    const { data, error } = await supabase.rpc("view_profile", { p_profile: person.id });
    setProfileLoading(false);
    if (error) { setMessage(error.message); return; }
    if (!data?.length) { setMessage("This profile is unavailable."); return; }
    setViewedProfile((data?.[0] ?? null) as ProfileView | null);
  }

  return <div className="friends-area row">
    <button type="button" className="secondary" onClick={() => { setMode("friends"); setMessage(""); setOpen(true); }}>Friends <span className="pill">{friends.length}</span></button>
    <button type="button" onClick={() => { setMode("request"); setMessage(""); setSearchError(""); setQuery(""); setResults([]); setOpen(true); }}>Send request</button>
    {open && <div className="invite-modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setOpen(false); }}>
      <section className="card friends-modal" role="dialog" aria-modal="true" aria-labelledby="friends-title">
        <button type="button" className="invite-modal-close" aria-label="Close" onClick={() => setOpen(false)}>×</button>
        {profileOpen ? <>
          <button type="button" className="secondary" onClick={() => { setProfileOpen(false); setViewedProfile(null); setMessage(""); }}>← Back to friend requests</button>
          {profileLoading && <p className="muted">Loading profile…</p>}
          {!profileLoading && !!viewedProfile?.is_private && <p className="error profile-private-warning">This profile is private. Only friends can see it.</p>}
          {!profileLoading && !!viewedProfile && !viewedProfile.is_private && <div className="popup-profile-view">
            <div className="profile-view-avatar">{viewedProfile.avatar_url ? <img src={viewedProfile.avatar_url} alt="Profile picture" /> : (viewedProfile.display_name || viewedProfile.email).slice(0,1).toUpperCase()}</div>
            <h2>{viewedProfile.display_name || "Profile"}</h2><p className="muted">{viewedProfile.email}</p>
          </div>}
          {message && <p className="error">{message}</p>}
        </> : <>
        <h2 id="friends-title" style={{ marginTop: 0 }}>{mode === "request" ? "Send friend request" : "Friends"}</h2>
        {mode === "request" && <>
          <label htmlFor="people-search">Search by email</label>
          <input id="people-search" type="email" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="name@example.com" />
          {results.map((person) => {
            const alreadySent = requests.some((request) => request.direction === "sent" && request.email.toLowerCase() === person.email.toLowerCase());
            return <div className="friend-row" key={person.id}><Face person={person} /><span className="friend-person"><b><button type="button" className="friend-profile-link" onClick={() => void openProfile(person)}>{person.display_name || person.email}</button></b><small><button type="button" className="friend-profile-link" onClick={() => void openProfile(person)}>{person.email}</button></small></span><button type="button" className="secondary" disabled={alreadySent} onClick={() => void act("send_friend_request", { p_recipient: person.id })}>{alreadySent ? "Request already sent" : "Send friend request"}</button></div>;
          })}
          {searching && <p className="muted">Searching…</p>}
          {!searching && searchError && <p className="error">Could not search users: {searchError}</p>}
          {!searching && !searchError && /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(query.trim()) && results.length === 0 && <p className="muted">No account found for this email. Check the address and make sure the user has signed up.</p>}
        </>}
        {mode === "request" && message && <p className="muted">{message}</p>}
        {mode === "request" && <div className="row" style={{ marginTop: 12 }}><button type="button" className="secondary" onClick={() => setOpen(false)}>Close</button></div>}
        {mode === "friends" && <>
        <h3>Friend requests</h3>
        {requests.length === 0 && <p className="muted">No pending requests.</p>}
        {requests.map((request) => <div className="friend-row" key={request.id}><Face person={request} /><span className="friend-person"><b>{request.display_name || request.email}</b><small>{request.email} · {request.direction}</small></span>{request.direction === "received" ? <button type="button" onClick={() => void act("accept_friend_request", { p_request: request.id })}>Accept</button> : <span className="muted">Pending</span>}</div>)}
        <h3>Your friends</h3>
        {friends.length === 0 && <p className="muted">No friends yet.</p>}
        {friends.map((friend) => <label className="friend-row friend-select-row" key={friend.id}><input type="checkbox" checked={selected.includes(friend.id)} onChange={(event) => setSelected(event.target.checked ? [...selected, friend.id] : selected.filter((id) => id !== friend.id))} /><Face person={friend} /><span className="friend-person"><b>{friend.display_name || friend.email}</b><small>{friend.email}</small></span></label>)}
        <div className="row" style={{ marginTop: 12 }}><button type="button" className="secondary" disabled={!selected.length} onClick={() => void removeSelected()}>Remove selected</button><button type="button" className="secondary" onClick={() => setOpen(false)}>Close</button></div>
        {message && <p className="muted">{message}</p>}
        </>}
        </>}
      </section>
    </div>}
  </div>;
}
