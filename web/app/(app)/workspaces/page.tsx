import { createClient } from "@/lib/supabase/server";
import NewWorkspaceForm from "@/components/new-workspace-form";

export const metadata = { title: "Workspaces · DocuMind-AI" };
export const dynamic = "force-dynamic";

export default async function WorkspacesPage() {
  const supabase = createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  const { data: memberships } = await supabase
    .from("workspace_members")
    .select("role, workspaces(id, name, kind, is_archived)")
    .eq("user_id", user!.id)
    .order("joined_at", { ascending: true });

  return (
    <div>
      <h1>Workspaces</h1>
      <NewWorkspaceForm />
      <div className="card">
        <table className="table">
          <thead>
            <tr><th>Workspace</th><th>Type</th><th>Your role</th></tr>
          </thead>
          <tbody>
            {(memberships ?? []).map((m: any) => (
              <tr key={m.workspaces.id}>
                <td>{m.workspaces.name}</td>
                <td><span className="pill">{m.workspaces.kind}</span></td>
                <td>{m.role}</td>
              </tr>
            ))}
            {(memberships ?? []).length === 0 && (
              <tr><td colSpan={3} className="muted">No workspaces.</td></tr>
            )}
          </tbody>
        </table>
        <p className="muted" style={{ marginTop: 12 }}>
          Member management, invitations, role changes, and ownership transfer are
          server-enforced via RLS and the <code>transfer_workspace_ownership</code> RPC.
        </p>
      </div>
    </div>
  );
}
