import { createClient } from "@/lib/supabase/server";
import ProfileForm from "@/components/profile-form";

export const metadata = { title: "Settings · DocuMind-AI" };
export const dynamic = "force-dynamic";

export default async function SettingsPage() {
  const supabase = createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  const { data: profile } = await supabase
    .from("profiles")
    .select("display_name, avatar_url, profile_visibility")
    .eq("id", user!.id)
    .single();

  return (
    <div>
      <h1>Settings</h1>
      <div className="card">
        <p className="muted">Signed in as <strong>{user?.email}</strong></p>
        <ProfileForm initialName={profile?.display_name ?? ""} initialAvatar={profile?.avatar_url ?? ""} initialVisibility={profile?.profile_visibility === "everyone" ? "everyone" : "friends"} />
      </div>
      <div className="card">
        <h3 style={{ marginTop: 0 }}>Account</h3>
        <p className="muted">
          Account deactivation and deletion are handled through trusted server-side flows so
          ownership history and audit records are preserved while future access is revoked.
        </p>
      </div>
    </div>
  );
}
