import { NextResponse } from "next/server";
import { createClient } from "@/lib/supabase/server";

// Handles Supabase auth code exchange (email confirmation, password recovery,
// OAuth). Exchanging the code server-side keeps the session in httpOnly cookies.
export async function GET(request: Request) {
  const { searchParams, origin } = new URL(request.url);
  const code = searchParams.get("code");
  const next = searchParams.get("next") ?? "/dashboard";

  if (code) {
    const supabase = createClient();
    const { error } = await supabase.auth.exchangeCodeForSession(code);
    if (!error) {
      return NextResponse.redirect(`${origin}${next}`);
    }
  }

  return NextResponse.redirect(`${origin}/signin?error=auth`);
}
