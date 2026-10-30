-- DocuMind-AI: AI-layer tables and pgvector index support
-- Depends on 0001 (core schema) and 0002 (RLS helper functions).
--
-- The FastAPI AI service reads/writes these tables directly over asyncpg as a
-- trusted role. RLS is still enabled for parity with the frontend and for any
-- future PostgREST access; the backend's own owner + workspace scoping is the
-- enforced boundary regardless.

-- ============================================================================
-- Extractions: structured field extraction results per document revision.
-- ============================================================================
create table if not exists public.extractions (
  id            uuid primary key default gen_random_uuid(),
  document_id   uuid not null references public.documents (id) on delete cascade,
  workspace_id  uuid references public.workspaces (id) on delete cascade,
  schema_type   text not null default 'default',
  extracted_data jsonb not null default '{}'::jsonb,
  confidence    real,
  review_status text not null default 'pending',   -- pending | approved | rejected | edited
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now()
);
create index if not exists extractions_document_idx on public.extractions (document_id, created_at desc);
create index if not exists extractions_workspace_idx on public.extractions (workspace_id);

-- ============================================================================
-- Extraction audit log: review actions and provenance/validation snapshots.
-- ============================================================================
create table if not exists public.extraction_audit_logs (
  id           uuid primary key default gen_random_uuid(),
  document_id  uuid not null references public.documents (id) on delete cascade,
  workspace_id uuid references public.workspaces (id) on delete cascade,
  action       text not null,
  reviewer     text not null default 'anonymous',
  details      jsonb,
  created_at   timestamptz not null default now()
);
create index if not exists extraction_audit_document_idx
  on public.extraction_audit_logs (document_id, created_at);

-- ============================================================================
-- Index build jobs: durable status for re-embed operations (never stores text).
-- ============================================================================
create table if not exists public.index_build_jobs (
  id             text primary key,
  catalog_hash   text not null,
  status         text not null,          -- pending | running | completed | failed | interrupted
  created_at     timestamptz not null default now(),
  started_at     timestamptz,
  finished_at    timestamptz,
  document_count integer,
  chunk_count    integer,
  error_type     text
);
create index if not exists index_build_jobs_status_idx on public.index_build_jobs (status);
create index if not exists index_build_jobs_catalog_idx on public.index_build_jobs (catalog_hash);

-- updated_at maintenance for extractions.
drop trigger if exists extractions_touch_updated_at on public.extractions;
create trigger extractions_touch_updated_at before update on public.extractions
  for each row execute function public.touch_updated_at();

-- ============================================================================
-- pgvector ANN index. Embeddings are L2-normalized, so inner product ranks by
-- cosine similarity and matches the retrieval scoring (1 - cosine_distance).
-- ============================================================================
create index if not exists document_chunks_embedding_idx
  on public.document_chunks using hnsw (embedding vector_ip_ops);

-- ============================================================================
-- Grants + RLS for the new tables (mirrors the 0002 workspace-membership model).
-- ============================================================================
grant select, insert, update, delete on
  public.extractions, public.extraction_audit_logs, public.index_build_jobs
  to authenticated;
grant usage on all sequences in schema public to authenticated;

alter table public.extractions enable row level security;
alter table public.extraction_audit_logs enable row level security;
alter table public.index_build_jobs enable row level security;

drop policy if exists "extractions_member_read" on public.extractions;
create policy "extractions_member_read" on public.extractions for select
  using (
    workspace_id in (select workspace_id from public.workspace_members where user_id = auth.uid())
    or document_id in (select d.id from public.documents d
                       where d.workspace_id in
                         (select wm.workspace_id from public.workspace_members wm where wm.user_id = auth.uid()))
  );

drop policy if exists "extractions_member_write" on public.extractions;
create policy "extractions_member_write" on public.extractions for all
  using (
    workspace_id in (select workspace_id from public.workspace_members where user_id = auth.uid())
  )
  with check (
    workspace_id in (select workspace_id from public.workspace_members where user_id = auth.uid())
  );

drop policy if exists "audit_member_read" on public.extraction_audit_logs;
create policy "audit_member_read" on public.extraction_audit_logs for select
  using (
    workspace_id in (select workspace_id from public.workspace_members where user_id = auth.uid())
  );

drop policy if exists "audit_member_write" on public.extraction_audit_logs;
create policy "audit_member_write" on public.extraction_audit_logs for insert
  with check (
    workspace_id in (select workspace_id from public.workspace_members where user_id = auth.uid())
  );

-- Index build jobs are platform-admin maintenance; only superadmins may read them
-- through PostgREST. The backend (trusted role) is unaffected by RLS.
drop policy if exists "index_jobs_admin_only" on public.index_build_jobs;
create policy "index_jobs_admin_only" on public.index_build_jobs for all
  using (public.is_platform_admin())
  with check (public.is_platform_admin());
