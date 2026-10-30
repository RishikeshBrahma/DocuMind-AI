import Link from "next/link";
import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import SignOutButton from "@/components/sign-out-button";
import WorkspaceSwitcher from "@/components/workspace-switcher";
import { cookies } from "next/headers";

const GROUPS = [
  { title: "WORKSPACE", links: [
    { href: "/dashboard", label: "Overview", icon: "◫" },
    { href: "/documents", label: "Documents", icon: "▤" },
    { href: "/research", label: "Research assistant", icon: "✳" },
    { href: "/extract", label: "Table extraction", icon: "▦" },
    { href: "/papers", label: "Paper drafts", icon: "✎" },
  ] },
  { title: "COLLABORATE", links: [
    { href: "/workspaces", label: "Workspaces", icon: "⌂" },
    { href: "/invitations", label: "Invitations", icon: "＋" },
    { href: "/notifications", label: "Notifications", icon: "♧" },
  ] },
];

export default async function AppLayout({ children }: { children: React.ReactNode }) {
  const supabase = createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) redirect("/signin");
  const { data: profile } = await supabase.from("profiles").select("platform_role").eq("id", user.id).single();
  const { data: memberships } = await supabase.from("workspace_members").select("workspaces(id, name, kind, is_archived)").eq("user_id", user.id);
  const workspaces = (memberships ?? []).map((membership: any) => membership.workspaces).filter((workspace: any) => workspace && !workspace.is_archived);
  const activeId = workspaces.some((workspace: any) => workspace.id === cookies().get("documind_workspace")?.value) ? cookies().get("documind_workspace")!.value : workspaces[0]?.id ?? "";
  const initials = (user.email?.split("@")[0] ?? "R").slice(0, 2).toUpperCase();

  return <div className="app-shell">
    <aside className="sidebar">
      <Link className="brand-lockup" href="/dashboard"><span className="brand-mark">D</span><span>DocuMind<span className="brand-ai">AI</span><small>RESEARCH STUDIO</small></span></Link>
      <WorkspaceSwitcher workspaces={workspaces} activeId={activeId} />
      <nav className="side-nav">
        {GROUPS.map((group) => <section key={group.title}><p className="nav-heading">{group.title}</p>{group.links.map((link) => <Link className="side-link" key={link.href} href={link.href}><span className="side-icon">{link.icon}</span>{link.label}</Link>)}</section>)}
        {profile?.platform_role === "superadmin" && <section><p className="nav-heading">ADMINISTRATION</p><Link className="side-link" href="/admin"><span className="side-icon">⌘</span>Platform admin</Link></section>}
      </nav>
      <div className="sidebar-bottom"><div className="help-card"><span className="help-icon">✦</span><b>Research, without the busywork.</b><p>Ask grounded questions and keep your sources close.</p><Link href="/research">Explore assistant <span>↗</span></Link></div><Link className="side-link settings-link" href="/settings"><span className="side-icon">⚙</span>Settings</Link><div className="side-user"><span className="user-avatar">{initials}</span><span className="user-info"><b>{user.email?.split("@")[0]}</b><small>{user.email}</small></span><SignOutButton /></div></div>
    </aside>
    <div className="main-column"><header className="topbar"><div className="breadcrumbs"><span>Workspace</span><span className="crumb-slash">/</span><b>Research studio</b></div><div className="topbar-actions"><span className="secure-label"><i /> Your data is private</span><Link href="/notifications" className="icon-button" aria-label="Notifications">♧</Link><Link href="/settings" className="top-user">{initials}</Link></div></header><main className="page-content">{children}</main><footer className="app-footer"><span>DocuMind AI <span>·</span> Research with clarity</span><span>Built for careful, source grounded work</span></footer></div>
  </div>;
}
