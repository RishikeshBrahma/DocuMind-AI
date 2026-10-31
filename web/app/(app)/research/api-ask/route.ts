import { NextResponse } from "next/server";
import { createClient } from "@/lib/supabase/server";
import { aiFetch } from "@/lib/api";

// Server-side proxy to the FastAPI AI service. The browser never talks to
// FastAPI directly and never sees AI_API_BASE_URL; the user's access token is
// attached so FastAPI can independently verify identity and enforce scope.
export async function POST(request: Request) {
  const supabase = createClient();
  const {
    data: { session },
  } = await supabase.auth.getSession();

  if (!session) {
    return NextResponse.json({ error: "Authentication required." }, { status: 401 });
  }

  const body = await request.json().catch(() => ({}));
  const question: string = typeof body.question === "string" ? body.question : "";
  const documentIds: unknown[] = Array.isArray(body.document_ids) ? body.document_ids : [];

  if (!question.trim()) {
    return NextResponse.json({ error: "Question is required." }, { status: 400 });
  }

  const upstream = await aiFetch("/api/research/ask", session.access_token, {
    method: "POST",
    body: JSON.stringify({ question, document_ids: documentIds }),
  });

  const text = await upstream.text();
  return new NextResponse(text, {
    status: upstream.status,
    headers: { "Content-Type": upstream.headers.get("content-type") ?? "application/json" },
  });
}
