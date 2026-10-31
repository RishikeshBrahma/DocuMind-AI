"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import { createClient } from "@/lib/supabase/client";

type Mode = "signin" | "signup" | "reset";

export default function AuthForm({ mode }: { mode: Mode }) {
  const router = useRouter();
  const supabase = createClient();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setMessage(null);

    try {
      if (mode === "signup") {
        const { error } = await supabase.auth.signUp({
          email,
          password,
          options: {
            data: { name },
            emailRedirectTo: `${location.origin}/auth/callback`,
          },
        });
        if (error) throw error;
        setMessage("Check your email to confirm your account, then sign in.");
      } else if (mode === "reset") {
        const { error } = await supabase.auth.resetPasswordForEmail(email, {
          redirectTo: `${location.origin}/auth/callback?next=/settings`,
        });
        if (error) throw error;
        setMessage("Password reset link sent to your email.");
      } else {
        const { error } = await supabase.auth.signInWithPassword({ email, password });
        if (error) throw error;
        router.push("/dashboard");
        router.refresh();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="container" style={{ maxWidth: 420 }}>
      <div className="card">
        <h2 style={{ marginTop: 0 }}>
          {mode === "signup" ? "Create your account" : mode === "reset" ? "Reset password" : "Sign in"}
        </h2>
        <form onSubmit={onSubmit}>
          {mode === "signup" && (
            <>
              <label htmlFor="name">Name</label>
              <input id="name" value={name} onChange={(e) => setName(e.target.value)} required />
            </>
          )}
          <label htmlFor="email">Email</label>
          <input id="email" type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />

          {mode !== "reset" && (
            <>
              <label htmlFor="password">Password</label>
              <input
                id="password"
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                minLength={8}
              />
            </>
          )}

          <div style={{ marginTop: 16 }}>
            <button type="submit" disabled={loading}>
              {loading
                ? "Please wait…"
                : mode === "signup"
                ? "Sign up"
                : mode === "reset"
                ? "Send reset link"
                : "Sign in"}
            </button>
          </div>

          {message && <p className="notice">{message}</p>}
          {error && <p className="error">{error}</p>}
        </form>

        <div className="row" style={{ marginTop: 16 }}>
          {mode === "signin" && (
            <>
              <Link href="/signup" className="muted">Create account</Link>
              <Link href="/reset" className="muted">Forgot password?</Link>
            </>
          )}
          {mode === "signup" && <Link href="/signin" className="muted">Already have an account?</Link>}
          {mode === "reset" && <Link href="/signin" className="muted">Back to sign in</Link>}
        </div>
      </div>
    </div>
  );
}
