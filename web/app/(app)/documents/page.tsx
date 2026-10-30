import { createClient } from "@/lib/supabase/server";
import DocumentUploader from "@/components/document-uploader";

export const metadata = { title: "My Documents · DocuMind-AI" };
export const dynamic = "force-dynamic";

export default async function DocumentsPage() {
  const supabase = createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  // Resolve the caller's personal workspace to own private uploads.
  const { data: personalWs } = await supabase
    .from("workspaces")
    .select("id")
    .eq("owner_id", user!.id)
    .eq("kind", "personal")
    .limit(1)
    .maybeSingle();

  const { data: documents } = await supabase
    .from("documents")
    .select("id, filename, status, page_count, size_bytes, created_at")
    .eq("workspace_id", personalWs?.id ?? "00000000-0000-0000-0000-000000000000")
    .order("created_at", { ascending: false });

  return (
    <div>
      <h1>My Documents</h1>
      {personalWs ? (
        <DocumentUploader workspaceId={personalWs.id} />
      ) : (
        <p className="error">Personal workspace not found. Re-run account setup.</p>
      )}

      <div className="card">
        <table className="table">
          <thead>
            <tr>
              <th>Filename</th>
              <th>Status</th>
              <th>Pages</th>
              <th>Size</th>
              <th>Uploaded</th>
            </tr>
          </thead>
          <tbody>
            {(documents ?? []).map((d) => (
              <tr key={d.id}>
                <td>{d.filename}</td>
                <td><span className="pill">{d.status}</span></td>
                <td>{d.page_count ?? "—"}</td>
                <td>{Math.round((d.size_bytes ?? 0) / 1024)} KB</td>
                <td>{new Date(d.created_at).toLocaleString()}</td>
              </tr>
            ))}
            {(documents ?? []).length === 0 && (
              <tr>
                <td colSpan={5} className="muted">No documents yet. Upload a PDF above.</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
