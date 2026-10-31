import { notFound } from "next/navigation";
import { createClient } from "@/lib/supabase/server";

export const metadata = { title: "Paper · DocuMind-AI" };
export const dynamic = "force-dynamic";

export default async function PaperDetail({ params }: { params: { id: string } }) {
  const supabase = createClient();
  const { data: paper } = await supabase
    .from("papers")
    .select("id, title, template, status, visibility, updated_at")
    .eq("id", params.id)
    .maybeSingle();

  // RLS already hides rows the caller cannot view; maybeSingle returns null then.
  if (!paper) notFound();

  const { data: sections } = await supabase
    .from("paper_sections")
    .select("id, name, ordinal, body")
    .eq("paper_id", paper.id)
    .order("ordinal", { ascending: true });

  return (
    <div>
      <h1>{paper.title}</h1>
      <p className="muted">
        Template <span className="pill">{paper.template}</span> · {paper.status} · {paper.visibility}
      </p>
      <div className="card">
        {(sections ?? []).length === 0 ? (
          <p className="muted">
            No sections yet. The authoring wizard (outline generation, section editor,
            citation manager, autosave, version history, and export) is the next phase.
          </p>
        ) : (
          (sections ?? []).map((s) => (
            <div key={s.id} style={{ marginBottom: 12 }}>
              <h3 style={{ margin: "4px 0" }}>{s.name}</h3>
              <p className="muted">{s.body || "(empty)"}</p>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
