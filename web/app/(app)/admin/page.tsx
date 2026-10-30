import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";

export const metadata = { title: "Superadmin · DocuMind-AI" };
export const dynamic = "force-dynamic";

export default async function AdminPage() {
  const supabase = createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) redirect("/signin");

  // Server-verified platform role. RLS limits profiles.workspaces visibility to
  // superadmins, but we additionally refuse to render the area at all otherwise,
  // so workspace admins never inherit platform-wide access.
  const { data: profile } = await supabase
    .from("profiles")
    .select("platform_role")
    .eq("id", user.id)
    .single();

  if (profile?.platform_role !== "superadmin") {
    redirect("/dashboard");
  }

  const [{ count: users }, { count: workspaces }, { count: documents }] = await Promise.all([
    supabase.from("profiles").select("id", { count: "exact", head: true }),
    supabase.from("workspaces").select("id", { count: "exact", head: true }),
    supabase.from("documents").select("id", { count: "exact", head: true }),
  ]);

  return (
    <div>
      <h1>Platform administration</h1>
      <div className="grid">
        <div className="card"><h3>Users</h3><p style={{ fontSize: 28, margin: 0 }}>{users ?? 0}</p></div>
        <div className="card"><h3>Workspaces</h3><p style={{ fontSize: 28, margin: 0 }}>{workspaces ?? 0}</p></div>
        <div className="card"><h3>Documents</h3><p style={{ fontSize: 28, margin: 0 }}>{documents ?? 0}</p></div>
      </div>
      <div className="card">
        <h3 style={{ marginTop: 0 }}>Directory &amp; audited inspection</h3>
        <p className="muted">
          Platform-wide directories of users, workspaces, members, jobs, and usage are surfaced
          here. Any read of private paper contents, chat transcripts, or original files must go
          through <code>record_admin_access()</code>, which writes an actor/reason/timestamp audit
          row that ordinary users and workspace admins cannot modify or delete.
        </p>
      </div>
    </div>
  );
}
