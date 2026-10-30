import { createClient } from "@/lib/supabase/server";

export const metadata = { title: "Notifications · DocuMind-AI" };
export const dynamic = "force-dynamic";

export default async function NotificationsPage() {
  const supabase = createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  const { data: items } = await supabase
    .from("notifications")
    .select("id, type, title, body, read_at, created_at")
    .eq("user_id", user!.id)
    .order("created_at", { ascending: false })
    .limit(100);

  return (
    <div>
      <h1>Notifications</h1>
      <div className="card">
        {(items ?? []).length === 0 && <p className="muted">No notifications.</p>}
        {(items ?? []).map((n) => (
          <div key={n.id} style={{ borderBottom: "1px solid var(--border)", padding: "10px 0" }}>
            <strong>{n.title}</strong> <span className="pill">{n.type}</span>
            {!n.read_at && <span className="pill">unread</span>}
            <div className="muted">{n.body}</div>
            <div className="muted" style={{ fontSize: 12 }}>{new Date(n.created_at).toLocaleString()}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
