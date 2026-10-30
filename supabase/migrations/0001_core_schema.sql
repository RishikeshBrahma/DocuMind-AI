-- DocuMind-AI: multi-tenant core schema
-- Run order: 0001 -> 0002 -> 0003. Idempotent where practical.
-- Requires Supabase (auth.users, storage schema, pgvector available on Supabase Postgres).

-- Extensions -----------------------------------------------------------------
create extension if not exists "pgcrypto";      -- gen_random_uuid
create extension if not exists "vector";         -- pgvector for chunk embeddings

-- Enums ----------------------------------------------------------------------
create type workspace_kind as enum ('personal', 'team');
create type workspace_role as enum ('owner', 'admin', 'editor', 'reviewer', 'viewer');
create type platform_role as enum ('user', 'superadmin');
create type document_status as enum ('queued', 'processing', 'completed', 'failed');
create type visibility as enum ('private', 'workspace', 'restricted');
create type invitation_status as enum ('pending', 'accepted', 'declined', 'expired', 'revoked');
create type paper_status as enum ('draft', 'in_review', 'finalized', 'archived');
create type job_status as enum ('queued', 'running', 'completed', 'failed', 'interrupted');
create type notification_type as enum ('invitation', 'comment', 'mention', 'document', 'paper', 'system');

-- Profiles (1:1 with auth.users) ----------------------------------------------
-- Platform role lives here and is only ever set through trusted server-side
-- provisioning (service role / migration), never through user-editable fields.
create table if not exists public.profiles (
  id             uuid primary key references auth.users (id) on delete cascade,
  email          text not null,
  display_name   text,
  avatar_url     text,
  platform_role  platform_role not null default 'user',
  is_active      boolean not null default true,
  is_suspended   boolean not null default false,
  preferences    jsonb not null default '{}'::jsonb,
  created_at     timestamptz not null default now(),
  updated_at     timestamptz not null default now()
);

-- Workspaces -----------------------------------------------------------------
create table if not exists public.workspaces (
  id          uuid primary key default gen_random_uuid(),
  name        text not null check (length(btrim(name)) > 0),
  kind        workspace_kind not null default 'team',
  owner_id    uuid references public.profiles (id) on delete restrict,
  is_archived boolean not null default false,
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now()
);
create index if not exists workspaces_owner_idx on public.workspaces (owner_id);

-- Memberships ----------------------------------------------------------------
create table if not exists public.workspace_members (
  workspace_id uuid not null references public.workspaces (id) on delete cascade,
  user_id      uuid not null references public.profiles (id) on delete cascade,
  role         workspace_role not null default 'viewer',
  joined_at    timestamptz not null default now(),
  primary key (workspace_id, user_id)
);
create index if not exists workspace_members_user_idx on public.workspace_members (user_id);

-- A workspace must always have exactly one owner role row matching owner_id.
create unique index if not exists workspace_single_owner_role
  on public.workspace_members (workspace_id)
  where role = 'owner';

-- Invitations ----------------------------------------------------------------
create table if not exists public.invitations (
  id           uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references public.workspaces (id) on delete cascade,
  email        text not null,
  role         workspace_role not null default 'viewer',
  token        text not null unique default encode(gen_random_bytes(24), 'hex'),
  status       invitation_status not null default 'pending',
  invited_by   uuid references public.profiles (id) on delete set null,
  expires_at   timestamptz not null default (now() + interval '7 days'),
  accepted_at  timestamptz,
  created_at   timestamptz not null default now()
);
create index if not exists invitations_workspace_idx on public.invitations (workspace_id);
create index if not exists invitations_email_idx on public.invitations (lower(email));

-- Documents ------------------------------------------------------------------
-- storage_path is the private bucket object path; never a public URL.
create table if not exists public.documents (
  id            uuid primary key default gen_random_uuid(),
  workspace_id  uuid not null references public.workspaces (id) on delete cascade,
  owner_id      uuid references public.profiles (id) on delete set null,
  title         text not null default '',
  filename      text not null,
  storage_path  text,
  mime_type     text not null default 'application/pdf',
  size_bytes    bigint not null default 0 check (size_bytes >= 0),
  page_count    integer check (page_count >= 0),
  status        document_status not null default 'queued',
  progress      real not null default 0 check (progress >= 0 and progress <= 1),
  visibility    visibility not null default 'workspace',
  error         text,
  metadata      jsonb not null default '{}'::jsonb,
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now()
);
create index if not exists documents_workspace_idx on public.documents (workspace_id);
create index if not exists documents_owner_idx on public.documents (owner_id);
create index if not exists documents_status_idx on public.documents (status);

-- Document pages (normalized, page-aware provenance) -------------------------
create table if not exists public.document_pages (
  id          uuid primary key default gen_random_uuid(),
  document_id uuid not null references public.documents (id) on delete cascade,
  page_number integer not null check (page_number >= 1),
  text        text not null default '',
  is_ocr      boolean not null default false,
  metadata    jsonb not null default '{}'::jsonb,
  unique (document_id, page_number)
);

-- Document chunks + embeddings (RAG source of truth in Postgres) -------------
create table if not exists public.document_chunks (
  id          uuid primary key default gen_random_uuid(),
  document_id uuid not null references public.documents (id) on delete cascade,
  workspace_id uuid not null references public.workspaces (id) on delete cascade,
  page_number integer check (page_number >= 1),
  ordinal     integer not null default 0,
  content     text not null,
  embedding   vector(384),
  metadata    jsonb not null default '{}'::jsonb
);
create index if not exists document_chunks_document_idx on public.document_chunks (document_id);
create index if not exists document_chunks_workspace_idx on public.document_chunks (workspace_id);

-- Processing jobs (durable, retryable async pipeline) ------------------------
create table if not exists public.processing_jobs (
  id           uuid primary key default gen_random_uuid(),
  document_id  uuid references public.documents (id) on delete cascade,
  workspace_id uuid references public.workspaces (id) on delete cascade,
  kind         text not null,           -- 'pdf_processing' | 'index' | 'export' | 'paper_generation'
  status       job_status not null default 'queued',
  attempts     integer not null default 0,
  error        text,
  idempotency_key text unique,
  started_at   timestamptz,
  finished_at  timestamptz,
  created_at   timestamptz not null default now()
);
create index if not exists processing_jobs_status_idx on public.processing_jobs (status);

-- Chat sessions & messages ---------------------------------------------------
create table if not exists public.chat_sessions (
  id           uuid primary key default gen_random_uuid(),
  workspace_id uuid references public.workspaces (id) on delete cascade,
  owner_id     uuid references public.profiles (id) on delete cascade,
  title        text not null default 'New conversation',
  document_ids uuid[] not null default '{}',
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now()
);
create index if not exists chat_sessions_owner_idx on public.chat_sessions (owner_id);

create table if not exists public.chat_messages (
  id          uuid primary key default gen_random_uuid(),
  session_id  uuid not null references public.chat_sessions (id) on delete cascade,
  role        text not null check (role in ('user', 'assistant', 'system')),
  content     text not null,
  citations   jsonb not null default '[]'::jsonb,
  created_at  timestamptz not null default now()
);
create index if not exists chat_messages_session_idx on public.chat_messages (session_id);

-- Extracted tables -----------------------------------------------------------
create table if not exists public.extracted_tables (
  id           uuid primary key default gen_random_uuid(),
  document_id  uuid references public.documents (id) on delete cascade,
  workspace_id uuid not null references public.workspaces (id) on delete cascade,
  name         text not null default 'Table',
  columns      jsonb not null default '[]'::jsonb,
  rows         jsonb not null default '[]'::jsonb,
  page_refs    jsonb not null default '[]'::jsonb,
  confidence   real,
  created_by   uuid references public.profiles (id) on delete set null,
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now()
);
create index if not exists extracted_tables_workspace_idx on public.extracted_tables (workspace_id);

-- Research papers & sections -------------------------------------------------
create table if not exists public.papers (
  id           uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references public.workspaces (id) on delete cascade,
  owner_id     uuid references public.profiles (id) on delete set null,
  title        text not null default 'Untitled paper',
  domain       text,
  template     text not null default 'ieee',   -- user-selectable journal/conference template
  status       paper_status not null default 'draft',
  visibility   visibility not null default 'workspace',
  allowed_user_ids uuid[] not null default '{}',   -- used when visibility = 'restricted'
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now()
);
create index if not exists papers_workspace_idx on public.papers (workspace_id);

create table if not exists public.paper_sections (
  id          uuid primary key default gen_random_uuid(),
  paper_id    uuid not null references public.papers (id) on delete cascade,
  ordinal     integer not null default 0,
  name        text not null,
  body        text not null default '',
  word_target integer,
  updated_at  timestamptz not null default now()
);
create index if not exists paper_sections_paper_idx on public.paper_sections (paper_id, ordinal);

create table if not exists public.paper_versions (
  id         uuid primary key default gen_random_uuid(),
  paper_id   uuid not null references public.papers (id) on delete cascade,
  snapshot   jsonb not null,
  created_by uuid references public.profiles (id) on delete set null,
  created_at timestamptz not null default now()
);
create index if not exists paper_versions_paper_idx on public.paper_versions (paper_id, created_at desc);

-- Citations / references -----------------------------------------------------
-- verified=false rows must be surfaced for review, never presented as confirmed.
create table if not exists public.citations (
  id          uuid primary key default gen_random_uuid(),
  paper_id    uuid not null references public.papers (id) on delete cascade,
  document_id uuid references public.documents (id) on delete set null,
  label       text,
  authors     jsonb not null default '[]'::jsonb,
  title       text,
  venue       text,
  year        integer,
  doi         text,
  url         text,
  verified    boolean not null default false,
  metadata    jsonb not null default '{}'::jsonb,
  created_at  timestamptz not null default now()
);
create index if not exists citations_paper_idx on public.citations (paper_id);

-- Comments & replies ---------------------------------------------------------
create table if not exists public.comments (
  id          uuid primary key default gen_random_uuid(),
  paper_id    uuid references public.papers (id) on delete cascade,
  document_id uuid references public.documents (id) on delete cascade,
  section_id  uuid references public.paper_sections (id) on delete cascade,
  author_id   uuid references public.profiles (id) on delete set null,
  parent_id   uuid references public.comments (id) on delete cascade,
  body        text not null,
  resolved    boolean not null default false,
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now(),
  check (paper_id is not null or document_id is not null)
);
create index if not exists comments_paper_idx on public.comments (paper_id);

-- Notifications --------------------------------------------------------------
create table if not exists public.notifications (
  id         uuid primary key default gen_random_uuid(),
  user_id    uuid not null references public.profiles (id) on delete cascade,
  type       notification_type not null default 'system',
  title      text not null,
  body       text,
  link       text,
  read_at    timestamptz,
  created_at timestamptz not null default now()
);
create index if not exists notifications_user_idx on public.notifications (user_id, created_at desc);

-- Workspace activity feed ----------------------------------------------------
create table if not exists public.activity_logs (
  id          uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references public.workspaces (id) on delete cascade,
  actor_id    uuid references public.profiles (id) on delete set null,
  action      text not null,
  target_type text,
  target_id   uuid,
  details     jsonb not null default '{}'::jsonb,
  created_at  timestamptz not null default now()
);
create index if not exists activity_logs_workspace_idx on public.activity_logs (workspace_id, created_at desc);

-- Platform admin audit log ---------------------------------------------------
-- Ordinary users and workspace admins cannot read, modify, or delete these rows.
-- Only platform superadmins (service role / definer RPC) write and read them.
create table if not exists public.admin_audit_logs (
  id          uuid primary key default gen_random_uuid(),
  actor_id    uuid references public.profiles (id) on delete set null,
  action      text not null,
  reason      text,
  target_type text,
  target_id   uuid,
  metadata    jsonb not null default '{}'::jsonb,
  created_at  timestamptz not null default now()
);
create index if not exists admin_audit_created_idx on public.admin_audit_logs (created_at desc);

-- updated_at maintenance -----------------------------------------------------
create or replace function public.touch_updated_at()
returns trigger language plpgsql as $$
begin
  new.updated_at := now();
  return new;
end $$;

do $$
declare t text;
begin
  for t in
    select unnest(array['profiles','workspaces','documents','chat_sessions',
      'extracted_tables','papers','paper_sections','comments'])
  loop
    execute format('drop trigger if exists %1$s_touch_updated_at on public.%1$s;', t);
    execute format(
      'create trigger %1$s_touch_updated_at before update on public.%1$s '
      'for each row execute function public.touch_updated_at();', t);
  end loop;
end $$;

-- Bootstrap profile + personal workspace on signup ---------------------------
create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = public, pg_temp
as $$
declare
  ws_id uuid;
  personal_name text;
begin
  insert into public.profiles (id, email, display_name)
  values (new.id, new.email, coalesce(new.raw_user_meta_data->>'name', split_part(new.email, '@', 1)));

  personal_name := coalesce(new.raw_user_meta_data->>'name', split_part(new.email, '@', 1)) || '''s workspace';
  insert into public.workspaces (name, kind, owner_id)
  values (personal_name, 'personal', new.id)
  returning id into ws_id;

  insert into public.workspace_members (workspace_id, user_id, role)
  values (ws_id, new.id, 'owner');

  return new;
end $$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function public.handle_new_user();
