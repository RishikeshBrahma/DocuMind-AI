export default function AuthLayout({ children }: { children: React.ReactNode }) {
  return (
    <div>
      <header className="nav">
        <span className="brand">DocuMind-AI</span>
        <span className="muted">AI Research Workspace</span>
      </header>
      <main className="auth-main">{children}</main>
    </div>
  );
}
