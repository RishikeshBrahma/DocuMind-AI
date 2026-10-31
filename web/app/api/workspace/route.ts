import { NextResponse } from "next/server";
import { createClient } from "@/lib/supabase/server";

export async function POST(request: Request) {
  const { workspaceId } = await request.json();
  if (typeof workspaceId !== "string") return NextResponse.json({ error: "Invalid workspace" }, { status: 400 });
  const supabase = createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  const { data } = await supabase.from("workspace_members").select("workspace_id").eq("user_id", user.id).eq("workspace_id", workspaceId).maybeSingle();
  if (!data) return NextResponse.json({ error: "Workspace access denied" }, { status: 403 });
  const response = NextResponse.json({ ok: true });
  response.cookies.set("documind_workspace", workspaceId, { httpOnly: true, sameSite: "lax", secure: process.env.NODE_ENV === "production", path: "/", maxAge: 31536000 });
  return response;
}
