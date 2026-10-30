import { createClient } from "@/lib/supabase/server";

export const metadata = { title: "Extract Tables · DocuMind-AI" };
export const dynamic = "force-dynamic";

export default async function ExtractPage() {
  const supabase = createClient();
  const { data: tables } = await supabase
    .from("extracted_tables")
    .select("id, name, created_at, document_id")
    .order("created_at", { ascending: false })
    .limit(100);

  return (
    <div>
      <h1>Extract Tables</h1>
      <div className="card">
        <p className="muted">
          PDF-to-tabular extraction runs through the FastAPI AI service. Extracted tables are
          stored with their source-page references and export to CSV/XLSX through a
          permission-checked download.
        </p>
        <table className="table">
          <thead><tr><th>Table</th><th>Document</th><th>Created</th></tr></thead>
          <tbody>
            {(tables ?? []).map((t) => (
              <tr key={t.id}>
                <td>{t.name}</td>
                <td className="muted">{t.document_id ? t.document_id.slice(0, 8) + "…" : "—"}</td>
                <td>{new Date(t.created_at).toLocaleString()}</td>
              </tr>
            ))}
            {(tables ?? []).length === 0 && (
              <tr><td colSpan={3} className="muted">No saved tables yet.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
