import { createClient } from "@/lib/supabase/server";
import AcceptInvitation from "@/components/accept-invitation";
import SendInvitationForm from "@/components/send-invitation-form";
import { cookies } from "next/headers";

export const metadata = { title: "Invitations · DocuMind-AI" };
export const dynamic = "force-dynamic";

export default async function InvitationsPage() {
  const supabase = createClient();
  const { data: { user } } = await supabase.auth.getUser();
  const { data: memberships } = await supabase.from("workspace_members").select("role, workspaces(id, name, is_archived)").eq("user_id", user!.id);
  const inviteWorkspaces = (memberships ?? []).filter((membership: any) => ["owner", "admin"].includes(membership.role) && membership.workspaces && !membership.workspaces.is_archived).map((membership: any) => ({ id: membership.workspaces.id, name: membership.workspaces.name }));
  const selectedWorkspaceId = cookies().get("documind_workspace")?.value;
  const currentInviteWorkspace = inviteWorkspaces.find((workspace) => workspace.id === selectedWorkspaceId);
  const { data: invitations } = await supabase
    .from("invitations")
    .select("id, email, role, status, expires_at, workspace_id, token")
    .eq("status", "pending")
    .ilike("email", user!.email ?? "")
    .order("created_at", { ascending: false });

  return (
    <div>
      <h1>Invitations</h1>
      <SendInvitationForm workspaces={currentInviteWorkspace ? [currentInviteWorkspace] : []} currentWorkspaceId={currentInviteWorkspace?.id} />
      <p className="muted">Pending invitations addressed to your account email.</p>
      <div className="card">
        <table className="table">
          <thead>
            <tr><th>Workspace</th><th>Role</th><th>Expires</th><th></th></tr>
          </thead>
          <tbody>
            {(invitations ?? []).map((inv) => (
              <tr key={inv.id}>
                <td className="muted">{inv.workspace_id.slice(0, 8)}…</td>
                <td>{inv.role}</td>
                <td>{new Date(inv.expires_at).toLocaleDateString()}</td>
                <td><AcceptInvitation token={inv.token} /></td>
              </tr>
            ))}
            {(invitations ?? []).length === 0 && (
              <tr><td colSpan={4} className="muted">No pending invitations.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
