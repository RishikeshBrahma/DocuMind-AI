-- DocuMind-AI: authorization helpers + Row Level Security
-- Depends on 0001_core_schema.sql.

-- ============================================================================
-- Security definer helpers. Every policy relies on these so identity and
-- permission are checked in one auditable place. search_path is pinned.
-- ============================================================================

create or replace function public.role_rank(r public.workspace_role)
returns int immutable language sql as $$
  select case r
    when 'owner' then 5 when 'admin' then 4 when 'editor' then 3
    when 'reviewer' then 2 when 'viewer' then 1 else 0 end;
$$;

create or replace function public.ws_role(workspace_id uuid)
returns public.workspace_role
language sql stable security definer set search_path = public, pg_temp as $$
  select m.role from public.workspace_members m
  where m.workspace_id = workspace_id and m.user_id = auth.uid();
$$;

create or replace function public.is_ws_member(workspace_id uuid)
returns boolean language sql stable security definer set search_path = public, pg_temp as $$
  select exists (
    select 1 from public.workspace_members m
    where m.workspace_id = workspace_id and m.user_id = auth.uid()
  );
$$;

create or replace function public.ws_role_at_least(workspace_id uuid, minimum public.workspace_role)
returns boolean language sql stable security definer set search_path = public, pg_temp as $$
  select coalesce(public.role_rank(public.ws_role(workspace_id)) >= public.role_rank(minimum), false);
$$;

create or replace function public.is_workspace_owner(workspace_id uuid)
returns boolean language sql stable security definer set search_path = public, pg_temp as $$
  select public.ws_role(workspace_id) = 'owner';
$$;

-- Platform superadmin derives ONLY from the trusted profiles row, which is
-- written by server-side provisioning, never by the user's own session.
create or replace function public.is_platform_admin()
returns boolean language sql stable security definer set search_path = public, pg_temp as $$
  select exists (
    select 1 from public.profiles p
    where p.id = auth.uid() and p.platform_role = 'superadmin' and p.is_active and not p.is_suspended
  );
$$;

-- Document visibility resolution (distinguishes sharing from online presence).
create or replace function public.can_view_document(document_id uuid)
returns boolean language sql stable security definer set search_path = public, pg_temp as $$
  select exists (
    select 1 from public.documents d
    where d.id = document_id and (
      d.owner_id = auth.uid()
      or (d.visibility = 'workspace' and public.is_ws_member(d.workspace_id))
      or (d.visibility = 'restricted'
          and public.is_ws_member(d.workspace_id)
          and coalesce(d.metadata->'allowed_user_ids', '[]'::jsonb) @> to_jsonb(auth.uid()::text))
    )
  );
$$;

create or replace function public.can_edit_document(document_id uuid)
returns boolean language sql stable security definer set search_path = public, pg_temp as $$
  select exists (
    select 1 from public.documents d
    where d.id = document_id
      and (d.owner_id = auth.uid() or public.ws_role_at_least(d.workspace_id, 'editor'))
  );
$$;

create or replace function public.can_view_paper(paper_id uuid)
returns boolean language sql stable security definer set search_path = public, pg_temp as $$
  select exists (
    select 1 from public.papers p
    where p.id = paper_id and (
      p.owner_id = auth.uid()
      or (p.visibility = 'workspace' and public.is_ws_member(p.workspace_id))
      or (p.visibility = 'restricted'
          and public.is_ws_member(p.workspace_id)
          and p.allowed_user_ids @> array[auth.uid()])
    )
  );
$$;

-- ============================================================================
-- Column protection: a user may edit their own profile display fields but can
-- NEVER change privileged fields (platform_role / suspension / active state).
-- ============================================================================
create or replace function public.guard_profile_privileges()
returns trigger language plpgsql as $$
begin
  if (new.platform_role is distinct from old.platform_role
      or new.is_suspended is distinct from old.is_suspended
      or new.is_active is distinct from old.is_active)
     and not public.is_platform_admin() then
    -- Service role / migrations bypass auth.uid() and are allowed.
    if auth.uid() is not null then
      raise exception 'privileged profile fields cannot be changed by the account holder';
    end if;
  end if;
  return new;
end $$;

drop trigger if exists profiles_guard_privileges on public.profiles;
create trigger profiles_guard_privileges before update on public.profiles
  for each row execute function public.guard_profile_privileges();

-- ============================================================================
-- Enable RLS on every private table.
-- ============================================================================
alter table public.profiles          enable row level security;
alter table public.workspaces        enable row level security;
alter table public.workspace_members enable row level security;
alter table public.invitations       enable row level security;
alter table public.documents         enable row level security;
alter table public.document_pages    enable row level security;
alter table public.document_chunks   enable row level security;
alter table public.processing_jobs   enable row level security;
alter table public.chat_sessions     enable row level security;
alter table public.chat_messages     enable row level security;
alter table public.extracted_tables  enable row level security;
alter table public.papers            enable row level security;
alter table public.paper_sections    enable row level security;
alter table public.paper_versions    enable row level security;
alter table public.citations         enable row level security;
alter table public.comments          enable row level security;
alter table public.notifications     enable row level security;
alter table public.activity_logs     enable row level security;
alter table public.admin_audit_logs  enable row level security;

-- ============================================================================
-- Policies
-- ============================================================================

-- profiles: read own + anyone who shares a workspace; update own only.
drop policy if exists profiles_select on public.profiles;
create policy profiles_select on public.profiles for select
  using (
    id = auth.uid()
    or public.is_platform_admin()
    or exists (
      select 1 from public.workspace_members a
      join public.workspace_members b on a.workspace_id = b.workspace_id
      where a.user_id = auth.uid() and b.user_id = profiles.id
    )
  );

drop policy if exists profiles_update on public.profiles;
create policy profiles_update on public.profiles for update
  using (id = auth.uid()) with check (id = auth.uid());

-- workspaces
drop policy if exists workspaces_select on public.workspaces;
create policy workspaces_select on public.workspaces for select
  using (public.is_ws_member(id) or public.is_platform_admin());

drop policy if exists workspaces_insert on public.workspaces;
create policy workspaces_insert on public.workspaces for insert
  -- Membership does not exist yet at insert time, so ownership is checked only.
  -- The create_workspace() RPC (security definer) adds the owner membership atomically.
  with check (owner_id = auth.uid() and kind = 'team');

drop policy if exists workspaces_update on public.workspaces;
create policy workspaces_update on public.workspaces for update
  using (public.ws_role_at_least(id, 'admin'))
  with check (public.ws_role_at_least(id, 'admin'));

drop policy if exists workspaces_delete on public.workspaces;
create policy workspaces_delete on public.workspaces for delete
  using (public.is_workspace_owner(id));

-- workspace_members: members read the roster; admins manage; owner transfer guarded.
drop policy if exists members_select on public.workspace_members;
create policy members_select on public.workspace_members for select
  using (public.is_ws_member(workspace_id) or public.is_platform_admin());

drop policy if exists members_insert on public.workspace_members;
create policy members_insert on public.workspace_members for insert
  with check (public.ws_role_at_least(workspace_id, 'admin') or public.is_workspace_owner(workspace_id));

drop policy if exists members_update on public.workspace_members;
create policy members_update on public.workspace_members for update
  using (public.ws_role_at_least(workspace_id, 'admin') and role <> 'owner')
  with check (role <> 'owner');

drop policy if exists members_delete on public.workspace_members;
create policy members_delete on public.workspace_members for delete
  using (
    -- admins may remove non-owners; anyone may leave their own (non-owner) membership
    (user_id = auth.uid() and role <> 'owner')
    or (public.ws_role_at_least(workspace_id, 'admin') and role <> 'owner')
  );

-- invitations: workspace admins manage; recipient reads their own pending invite.
drop policy if exists invitations_select on public.invitations;
create policy invitations_select on public.invitations for select
  using (public.ws_role_at_least(workspace_id, 'admin') or lower(email) = lower(auth.jwt() ->> 'email'));

drop policy if exists invitations_insert on public.invitations;
create policy invitations_insert on public.invitations for insert
  with check (public.ws_role_at_least(workspace_id, 'admin') and invited_by = auth.uid());

drop policy if exists invitations_update on public.invitations;
create policy invitations_update on public.invitations for update
  using (public.ws_role_at_least(workspace_id, 'admin'));

drop policy if exists invitations_delete on public.invitations;
create policy invitations_delete on public.invitations for delete
  using (public.ws_role_at_least(workspace_id, 'admin'));

-- documents
drop policy if exists documents_select on public.documents;
create policy documents_select on public.documents for select
  using (public.can_view_document(id) or public.is_platform_admin());

drop policy if exists documents_insert on public.documents;
create policy documents_insert on public.documents for insert
  with check (
    owner_id = auth.uid()
    and public.ws_role_at_least(workspace_id, 'editor')
    and public.is_ws_member(workspace_id)
  );

drop policy if exists documents_update on public.documents;
create policy documents_update on public.documents for update
  using (public.can_edit_document(id)) with check (public.can_edit_document(id));

drop policy if exists documents_delete on public.documents;
create policy documents_delete on public.documents for delete
  using (owner_id = auth.uid() or public.ws_role_at_least(workspace_id, 'admin'));

-- document_pages / chunks follow their parent document's visibility
drop policy if exists pages_select on public.document_pages;
create policy pages_select on public.document_pages for select
  using (public.can_view_document(document_id));
drop policy if exists pages_write on public.document_pages;
create policy pages_write on public.document_pages for all
  using (public.can_edit_document(document_id))
  with check (public.can_edit_document(document_id));

drop policy if exists chunks_select on public.document_chunks;
create policy chunks_select on public.document_chunks for select
  using (public.can_view_document(document_id));
drop policy if exists chunks_write on public.document_chunks;
create policy chunks_write on public.document_chunks for all
  using (public.can_edit_document(document_id))
  with check (public.can_edit_document(document_id) and public.is_ws_member(workspace_id));

-- processing_jobs: readable/editable by workspace members who can edit the doc
drop policy if exists jobs_select on public.processing_jobs;
create policy jobs_select on public.processing_jobs for select
  using (document_id is null or public.can_view_document(document_id) or public.is_platform_admin());
drop policy if exists jobs_write on public.processing_jobs;
create policy jobs_write on public.processing_jobs for all
  using (workspace_id is null or public.ws_role_at_least(workspace_id, 'editor'))
  with check (workspace_id is null or public.ws_role_at_least(workspace_id, 'editor'));

-- chat_sessions / messages
drop policy if exists chats_select on public.chat_sessions;
create policy chats_select on public.chat_sessions for select
  using (owner_id = auth.uid() or (workspace_id is not null and public.is_ws_member(workspace_id)));
drop policy if exists chats_write on public.chat_sessions;
create policy chats_write on public.chat_sessions for all
  using (owner_id = auth.uid()) with check (owner_id = auth.uid());

drop policy if exists messages_select on public.chat_messages;
create policy messages_select on public.chat_messages for select
  using (exists (select 1 from public.chat_sessions s where s.id = session_id and s.owner_id = auth.uid()));
drop policy if exists messages_write on public.chat_messages;
create policy messages_write on public.chat_messages for all
  using (exists (select 1 from public.chat_sessions s where s.id = session_id and s.owner_id = auth.uid()))
  with check (exists (select 1 from public.chat_sessions s where s.id = session_id and s.owner_id = auth.uid()));

-- extracted_tables
drop policy if exists tables_select on public.extracted_tables;
create policy tables_select on public.extracted_tables for select
  using (document_id is null or public.can_view_document(document_id)
         or (public.is_ws_member(workspace_id) and document_id is null));
drop policy if exists tables_write on public.extracted_tables;
create policy tables_write on public.extracted_tables for all
  using (public.ws_role_at_least(workspace_id, 'editor'))
  with check (public.ws_role_at_least(workspace_id, 'editor') and created_by = auth.uid());

-- papers + dependents
drop policy if exists papers_select on public.papers;
create policy papers_select on public.papers for select
  using (public.can_view_paper(id) or public.is_platform_admin());
drop policy if exists papers_insert on public.papers;
create policy papers_insert on public.papers for insert
  with check (owner_id = auth.uid() and public.ws_role_at_least(workspace_id, 'editor'));
drop policy if exists papers_update on public.papers;
create policy papers_update on public.papers for update
  using (owner_id = auth.uid() or public.ws_role_at_least(workspace_id, 'editor'))
  with check (owner_id = auth.uid() or public.ws_role_at_least(workspace_id, 'editor'));
drop policy if exists papers_delete on public.papers;
create policy papers_delete on public.papers for delete
  using (owner_id = auth.uid() or public.ws_role_at_least(workspace_id, 'admin'));

drop policy if exists sections_rw on public.paper_sections;
create policy sections_rw on public.paper_sections for all
  using (public.can_view_paper(paper_id))
  with check (exists (select 1 from public.papers p where p.id = paper_id
                      and (p.owner_id = auth.uid() or public.ws_role_at_least(p.workspace_id, 'editor'))));

drop policy if exists versions_select on public.paper_versions;
create policy versions_select on public.paper_versions for select
  using (public.can_view_paper(paper_id));
drop policy if exists versions_insert on public.paper_versions;
create policy versions_insert on public.paper_versions for insert
  with check (created_by = auth.uid() and public.can_view_paper(paper_id));

drop policy if exists citations_rw on public.citations;
create policy citations_rw on public.citations for all
  using (exists (select 1 from public.papers p where p.id = paper_id and public.can_view_paper(p.id)))
  with check (exists (select 1 from public.papers p where p.id = paper_id
                      and (p.owner_id = auth.uid() or public.ws_role_at_least(p.workspace_id, 'editor'))));

-- comments: view if can view target; author creates/edits own; editors resolve.
drop policy if exists comments_select on public.comments;
create policy comments_select on public.comments for select
  using (
    (paper_id is not null and public.can_view_paper(paper_id))
    or (document_id is not null and public.can_view_document(document_id))
  );
drop policy if exists comments_insert on public.comments;
create policy comments_insert on public.comments for insert
  with check (
    author_id = auth.uid()
    and ((paper_id is not null and public.can_view_paper(paper_id))
         or (document_id is not null and public.can_view_document(document_id)))
  );
drop policy if exists comments_update on public.comments;
create policy comments_update on public.comments for update
  using (author_id = auth.uid()) with check (author_id = auth.uid());
drop policy if exists comments_delete on public.comments;
create policy comments_delete on public.comments for delete
  using (author_id = auth.uid());

-- notifications: only the recipient.
drop policy if exists notifications_select on public.notifications;
create policy notifications_select on public.notifications for select
  using (user_id = auth.uid());
drop policy if exists notifications_update on public.notifications;
create policy notifications_update on public.notifications for update
  using (user_id = auth.uid()) with check (user_id = auth.uid());

-- activity_logs: workspace members read; writes go through definer functions.
drop policy if exists activity_select on public.activity_logs;
create policy activity_select on public.activity_logs for select
  using (public.is_ws_member(workspace_id) or public.is_platform_admin());

-- admin_audit_logs: platform admins read only; no user-facing writes/updates/deletes.
drop policy if exists admin_audit_select on public.admin_audit_logs;
create policy admin_audit_select on public.admin_audit_logs for select
  using (public.is_platform_admin());
