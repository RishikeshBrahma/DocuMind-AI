"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

type Workspace = { id: string; name: string; kind: string };

export default function WorkspaceSwitcher({ workspaces, activeId }: { workspaces: Workspace[]; activeId: string }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const active = workspaces.find((workspace) => workspace.id === activeId) ?? workspaces[0];
  async function changeWorkspace(event: React.ChangeEvent<HTMLSelectElement>) {
    setBusy(true);
    await fetch("/api/workspace", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ workspaceId: event.target.value }) });
    router.refresh();
    setBusy(false);
  }
  if (!active) return null;
  return <label className="workspace-switch" aria-label="Switch workspace"><span className="workspace-avatar">⌂</span><span className="workspace-switch-copy"><b>{active.name}</b><small>{active.kind === "personal" ? "Personal space" : "Workspace"}</small></span><select aria-label="Select workspace" value={active.id} onChange={changeWorkspace} disabled={busy}>{workspaces.map((workspace) => <option key={workspace.id} value={workspace.id}>{workspace.name}</option>)}</select><span className="switch-chevron">⌄</span></label>;
}
