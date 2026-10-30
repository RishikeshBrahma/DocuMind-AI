import Link from "next/link";
import { createClient } from "@/lib/supabase/server";
import NewPaperForm from "@/components/new-paper-form";

export const metadata = { title: "Research Papers · DocuMind-AI" };
export const dynamic = "force-dynamic";

export default async function PapersPage() {
  const supabase = createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  const { data: personalWs } = await supabase
    .from("workspaces")
    .select("id")
    .eq("owner_id", user!.id)
    .eq("kind", "personal")
    .limit(1)
    .maybeSingle();

  const { data: papers } = await supabase
    .from("papers")
    .select("id, title, template, status, updated_at")
    .eq("owner_id", user!.id)
    .order("updated_at", { ascending: false });

  return (
    <div>
      <h1>Research Papers</h1>
      {personalWs ? <NewPaperForm workspaceId={personalWs.id} /> : (
        <p className="error">Personal workspace not found.</p>
      )}
      <div className="card">
        <table className="table">
          <thead><tr><th>Title</th><th>Template</th><th>Status</th><th></th></tr></thead>
          <tbody>
            {(papers ?? []).map((p) => (
              <tr key={p.id}>
                <td>{p.title}</td>
                <td><span className="pill">{p.template}</span></td>
                <td>{p.status}</td>
                <td><Link href={`/papers/${p.id}`} className="muted">Open →</Link></td>
              </tr>
            ))}
            {(papers ?? []).length === 0 && (
              <tr><td colSpan={4} className="muted">No papers yet.</td></tr>
            )}
          </tbody>
        </table>
        <p className="muted" style={{ marginTop: 12 }}>
          The full authoring wizard, structured editor, citation manager, version history,
          and IEEE-oriented PDF/DOCX/LaTeX export are the next feature phases.
        </p>
      </div>
    </div>
  );
}
