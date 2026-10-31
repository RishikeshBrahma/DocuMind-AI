import { createClient } from "@/lib/supabase/server";
import ResearchChat from "@/components/research-chat";

export const metadata = { title: "AI Research Assistant · DocuMind-AI" };
export const dynamic = "force-dynamic";

export default async function ResearchPage() {
  const supabase = createClient();
  const { data: documents } = await supabase
    .from("documents")
    .select("id, filename, status")
    .eq("status", "completed")
    .order("created_at", { ascending: false });

  return (
    <div>
      <h1>AI Research Assistant</h1>
      <p className="muted">
        Evidence-grounded Q&amp;A over documents you are permitted to access. Answers cite the
        source document and page when available.
      </p>
      <ResearchChat documents={(documents ?? []).map((d) => ({ id: d.id, filename: d.filename }))} />
    </div>
  );
}
