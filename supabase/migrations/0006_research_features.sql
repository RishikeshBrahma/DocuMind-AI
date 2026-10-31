-- DocuMind-AI: research-assistant features ported from the SQLite backend.
-- Depends on 0001 (core schema, chat_sessions/chat_messages), 0002 (RLS helpers)
-- and 0004 (extractions, index_build_jobs).
--
-- Adds document versioning, extraction templates, persisted conversation
-- provenance + feedback, saved comparisons, and durable research jobs. The
-- FastAPI service reads/writes these as a trusted role; RLS mirrors the
-- owner + workspace-membership model for PostgREST parity.

-- ============================================================================
-- Document versioning (a logical document groups its uploaded revisions).
-- ============================================================================
alter table public.documents add column if not exists logical_document_id text;
alter table public.documents add column if not exists version_number integer not null default 1;
alter table public.documents add column if not exists content_hash text;
alter table public.documents add column if not exists is_current boolean not null default true;
create index if not exists documents_logical_idx on public.documents (logical_document_id);
create index if not exists documents_content_hash_idx on public.documents (content_hash);
create unique index if not exists documents_logical_version_uq
  on public.documents (logical_document_id, version_number);
create unique index if not exists documents_one_current_version_uq
  on public.documents (logical_document_id) where is_current;

-- ============================================================================
-- Extraction templates (versioned, owner-scoped or system-provided schemas).
-- ============================================================================
create table if not exists public.extraction_templates (
  id             uuid primary key default gen_random_uuid(),
  owner_id       uuid references public.profiles (id) on delete cascade,
  workspace_id   uuid references public.workspaces (id) on delete cascade,
  name           text not null,
  description    text not null default '',
  schema_version integer not null default 1,
  fields         jsonb not null default '[]'::jsonb,
  is_system      boolean not null default false,
  archived       boolean not null default false,
  created_at     timestamptz not null default now(),
  updated_at     timestamptz not null default now()
);
create index if not exists extraction_templates_owner_idx
  on public.extraction_templates (owner_id, archived);

alter table public.extractions add column if not exists template_id uuid
  references public.extraction_templates (id) on delete set null;
alter table public.extractions add column if not exists template_version integer;
alter table public.extractions add column if not exists template_snapshot jsonb;

-- ============================================================================
-- Conversations reuse chat_sessions/chat_messages from 0001; add trace ids,
-- immutable citation provenance, and explicit answer feedback.
-- ============================================================================
alter table public.chat_messages add column if not exists trace_id text;
create index if not exists chat_messages_trace_idx on public.chat_messages (trace_id);

create table if not exists public.chat_message_sources (
  id            uuid primary key default gen_random_uuid(),
  message_id    uuid not null references public.chat_messages (id) on delete cascade,
  -- No FK: historical provenance must survive the source document's deletion.
  document_id   uuid,
  document_name text,
  page_number   integer,
  chunk_id      text,
  source_type   text,
  text_snippet  text,
  metadata      jsonb
);
create index if not exists chat_message_sources_message_idx
  on public.chat_message_sources (message_id);

create table if not exists public.answer_feedback (
  id              uuid primary key default gen_random_uuid(),
  message_id      uuid not null references public.chat_messages (id) on delete cascade,
  conversation_id uuid not null references public.chat_sessions (id) on delete cascade,
  user_id         uuid references public.profiles (id) on delete cascade,
  rating          text not null check (rating in ('up', 'down')),
  category        text,
  comment         text,
  trace_id        text,
  created_at      timestamptz not null default now(),
  unique (message_id, user_id)
);
create index if not exists answer_feedback_conversation_idx
  on public.answer_feedback (conversation_id);

-- ============================================================================
-- Saved comparisons, pinned to the exact document versions used.
-- ============================================================================
create table if not exists public.comparison_history (
  id                  uuid primary key default gen_random_uuid(),
  owner_id            uuid references public.profiles (id) on delete cascade,
  workspace_id        uuid references public.workspaces (id) on delete cascade,
  comparison_type     text not null default 'documents',
  title               text not null,
  source_document_ids jsonb not null default '[]'::jsonb,
  source_versions     jsonb not null default '[]'::jsonb,
  result_json         jsonb not null,
  request_id          text,
  created_at          timestamptz not null default now()
);
create index if not exists comparison_history_owner_created_idx
  on public.comparison_history (owner_id, created_at desc);

-- ============================================================================
-- Durable research jobs + replayable SSE events.
-- ============================================================================
create table if not exists public.research_jobs (
  id                   text primary key,
  dedupe_key           text not null,
  owner_user_id        uuid references public.profiles (id) on delete set null,
  question             text not null,
  document_scope       jsonb not null default '[]'::jsonb,
  source_versions      jsonb not null default '[]'::jsonb,
  conversation_id      uuid references public.chat_sessions (id) on delete set null,
  conversation_history jsonb not null default '[]'::jsonb,
  top_k                integer not null default 5,
  corpus_fingerprint   text,
  index_job_id         text,
  status               text not null default 'pending',
  created_at           timestamptz not null default now(),
  started_at           timestamptz,
  completed_at         timestamptz,
  result_json          jsonb,
  citation_references  jsonb not null default '[]'::jsonb,
  error_category       text,
  safe_error_message   text,
  trace_id             text not null
);
create unique index if not exists research_jobs_active_dedupe_uq
  on public.research_jobs (dedupe_key)
  where status in ('pending', 'waiting_for_index', 'running');
create index if not exists research_jobs_owner_created_idx
  on public.research_jobs (owner_user_id, created_at);
create index if not exists research_jobs_status_idx on public.research_jobs (status);

create table if not exists public.research_job_events (
  id         bigserial primary key,
  job_id     text not null references public.research_jobs (id) on delete cascade,
  event_type text not null,
  data_json  jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);
create index if not exists research_job_events_job_idx on public.research_job_events (job_id, id);

-- ============================================================================
-- Index build jobs: scope each build to the requesting caller's documents.
-- ============================================================================
alter table public.index_build_jobs add column if not exists owner_user_id uuid
  references public.profiles (id) on delete set null;
alter table public.index_build_jobs add column if not exists authorized_user_ids jsonb not null default '[]'::jsonb;
alter table public.index_build_jobs add column if not exists document_scope jsonb not null default '[]'::jsonb;
create unique index if not exists index_build_jobs_active_catalog_uq
  on public.index_build_jobs (catalog_hash) where status in ('pending', 'running');

-- ============================================================================
-- Security/product audit events written by the AI service (bounded metadata,
-- never document text). Readable only by platform admins through PostgREST.
-- ============================================================================
create table if not exists public.audit_events (
  id            bigserial primary key,
  user_id       uuid references public.profiles (id) on delete set null,
  action        text not null,
  resource_type text,
  resource_id   text,
  outcome       text not null default 'success',
  request_id    text,
  metadata      jsonb,
  created_at    timestamptz not null default now()
);
create index if not exists audit_events_created_action_idx on public.audit_events (created_at, action);
create index if not exists audit_events_user_idx on public.audit_events (user_id);

-- updated_at maintenance.
drop trigger if exists extraction_templates_touch_updated_at on public.extraction_templates;
create trigger extraction_templates_touch_updated_at before update on public.extraction_templates
  for each row execute function public.touch_updated_at();

-- ============================================================================
-- Grants + RLS (owner-scoped; templates are also readable when system-wide).
-- ============================================================================
grant select, insert, update, delete on
  public.extraction_templates, public.chat_message_sources, public.answer_feedback,
  public.comparison_history, public.research_jobs, public.research_job_events
  to authenticated;
grant usage on all sequences in schema public to authenticated;

alter table public.extraction_templates enable row level security;
alter table public.chat_message_sources enable row level security;
alter table public.answer_feedback enable row level security;
alter table public.comparison_history enable row level security;
alter table public.research_jobs enable row level security;
alter table public.research_job_events enable row level security;

drop policy if exists "templates_read" on public.extraction_templates;
create policy "templates_read" on public.extraction_templates for select
  using (is_system or owner_id = auth.uid()
         or (workspace_id is not null and public.is_ws_member(workspace_id)));

drop policy if exists "templates_owner_write" on public.extraction_templates;
create policy "templates_owner_write" on public.extraction_templates for all
  using (owner_id = auth.uid()) with check (owner_id = auth.uid() and not is_system);

drop policy if exists "message_sources_owner" on public.chat_message_sources;
create policy "message_sources_owner" on public.chat_message_sources for select
  using (message_id in (select m.id from public.chat_messages m
                        join public.chat_sessions s on s.id = m.session_id
                        where s.owner_id = auth.uid()));

drop policy if exists "feedback_owner" on public.answer_feedback;
create policy "feedback_owner" on public.answer_feedback for all
  using (user_id = auth.uid()) with check (user_id = auth.uid());

drop policy if exists "comparison_owner" on public.comparison_history;
create policy "comparison_owner" on public.comparison_history for all
  using (owner_id = auth.uid()) with check (owner_id = auth.uid());

drop policy if exists "research_jobs_owner" on public.research_jobs;
create policy "research_jobs_owner" on public.research_jobs for select
  using (owner_user_id = auth.uid());

drop policy if exists "research_job_events_owner" on public.research_job_events;
create policy "research_job_events_owner" on public.research_job_events for select
  using (job_id in (select id from public.research_jobs where owner_user_id = auth.uid()));

alter table public.audit_events enable row level security;
drop policy if exists "audit_events_admin_read" on public.audit_events;
create policy "audit_events_admin_read" on public.audit_events for select
  using (public.is_platform_admin());
