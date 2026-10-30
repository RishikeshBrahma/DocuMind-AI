// Server-side helper for calling the FastAPI AI service. The caller's Supabase
// access token is forwarded so FastAPI independently verifies identity and scope.
// This runs only in server components / route handlers, so the token and the
// AI_API_BASE_URL never enter the browser bundle.
export async function aiFetch(
  path: string,
  accessToken: string,
  init: RequestInit = {}
): Promise<Response> {
  const base = process.env.AI_API_BASE_URL ?? "http://127.0.0.1:8000";
  return fetch(`${base}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${accessToken}`,
      ...(init.headers ?? {}),
    },
  });
}
