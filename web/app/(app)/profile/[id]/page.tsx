import Link from "next/link";
import { createClient } from "@/lib/supabase/server";

export const dynamic = "force-dynamic";

export default async function UserProfilePage({ params }: { params: { id: string } }) {
  const supabase = createClient();
  const { data: { user } } = await supabase.auth.getUser();
  const { data, error } = await supabase.rpc("view_profile", { p_profile: params.id });
  const profile = data?.[0];
  return <div className="card profile-view">
    <Link href="/settings" className="muted">← Back to settings</Link>
    {error || !profile ? <p className="error profile-private-warning">This profile is unavailable.</p> : profile.is_private ? <p className="error profile-private-warning">This profile is private. Only friends can see it.</p> : <>
      <div className="profile-view-avatar">{profile.avatar_url ? <img src={profile.avatar_url} alt="Profile picture" /> : (profile.display_name || profile.email || "?").slice(0,1).toUpperCase()}</div>
      <h1>{profile.display_name || "Profile"}</h1>
      <p className="muted">{profile.email}</p>
      {profile.id !== user?.id && <p className="muted">Connect with this person using the Send request button in Settings.</p>}
    </>}
  </div>;
}
