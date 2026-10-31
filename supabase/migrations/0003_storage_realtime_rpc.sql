-- DocuMind-AI: grants, storage policies, realtime, and privileged RPCs
-- Depends on 0001 and 0002.

-- ============================================================================
-- Grants. RLS still governs row access; these only allow role usage.
-- ============================================================================
grant usage on schema public to anon, authenticated;
grant select, insert, update, delete on all tables in schema public to authenticated;
grant usage on all sequences in schema public to authenticated;
-- anon gets read on nothing sensitive; it is limited by RLS (no auth.uid()).
grant select on public.profiles, public.workspaces, public.workspace_members to anon;

-- ============================================================================
-- Private storage bucket for uploaded PDFs (signed URLs, no public access).
-- ============================================================================
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('documents', 'documents', false, 104857600, array['application/pdf'])
on conflict (id) do update
  set public = false,
      file_size_limit = excluded.file_size_limit,
      allowed_mime_types = excluded.allowed_mime_types;

-- Object layout: {workspace_id}/{document_id}/{filename}. The documents row is
-- created first (its storage_path is set), then the bytes are uploaded. The
-- insert policy authorizes only against that owning documents row.
drop policy if exists "documents_upload" on storage.objects;
create policy "documents_upload" on storage.objects for insert
  with check (
    bucket_id = 'documents'
    and exists (
      select 1 from public.documents d
      where d.storage_path = storage.objects.name
        and d.owner_id = auth.uid()
    )
  );

drop policy if exists "documents_read" on storage.objects;
create policy "documents_read" on storage.objects for select
  using (
    bucket_id = 'documents'
    and exists (
      select 1 from public.documents d
      where d.storage_path = storage.objects.name
        and public.can_view_document(d.id)
    )
  );

drop policy if exists "documents_modify" on storage.objects;
create policy "documents_modify" on storage.objects for update
  using (
    bucket_id = 'documents'
    and exists (select 1 from public.documents d where d.storage_path = storage.objects.name
                and public.can_edit_document(d.id))
  )
  with check (
    bucket_id = 'documents'
    and exists (select 1 from public.documents d where d.storage_path = storage.objects.name
                and public.can_edit_document(d.id))
  );

drop policy if exists "documents_delete" on storage.objects;
create policy "documents_delete" on storage.objects for delete
  using (
    bucket_id = 'documents'
    and exists (
      select 1 from public.documents d
      where d.storage_path = storage.objects.name
        and (d.owner_id = auth.uid() or public.ws_role_at_least(d.workspace_id, 'admin'))
    )
  );

-- ============================================================================
-- Realtime: private, RLS-governed channels for notifications + activity.
-- (Online presence uses ephemeral Supabase Realtime Presence, not a table,
--  which keeps "appears online" distinct from document sharing visibility.)
-- ============================================================================
do $$ begin
  alter publication supabase_realtime add table public.notifications;
exception when duplicate_object then null; end $$;
do $$ begin
  alter publication supabase_realtime add table public.activity_logs;
exception when duplicate_object then null; end $$;

-- ============================================================================
-- Privileged RPCs
-- ============================================================================

-- Create a team workspace with the caller as owner, atomically. RLS allows the
-- workspaces row (owner_id = auth.uid()); membership is added here because it
-- cannot exist at row-insert time.
create or replace function public.create_workspace(p_name text)
returns public.workspaces
language plpgsql security definer set search_path = public, pg_temp as $$
declare
  ws public.workspaces;
begin
  if btrim(coalesce(p_name, '')) = '' then
    raise exception 'workspace name is required';
  end if;
  if auth.uid() is null then
    raise exception 'authentication is required';
  end if;

  insert into public.workspaces (name, kind, owner_id)
  values (btrim(p_name), 'team', auth.uid())
  returning * into ws;

  insert into public.workspace_members (workspace_id, user_id, role)
  values (ws.id, auth.uid(), 'owner');

  return ws;
end $$;

-- Accept an invitation strictly for the authenticated user's own email.
-- Validates token, recipient identity, expiry, and intended workspace so a
-- token can never grant access to an unrelated workspace.
create or replace function public.accept_invitation(p_token text)
returns public.workspace_members
language plpgsql security definer set search_path = public, pg_temp as $$
declare
  inv public.invitations;
  caller_email text;
  member public.workspace_members;
begin
  caller_email := lower(coalesce(auth.jwt() ->> 'email', ''));
  if caller_email = '' then
    raise exception 'an authenticated email is required to accept an invitation';
  end if;

  select * into inv from public.invitations
    where token = p_token and status = 'pending' and expires_at > now();
  if not found then
    raise exception 'invitation is invalid, expired, or already used';
  end if;

  if lower(inv.email) <> caller_email then
    raise exception 'this invitation was issued to a different email address';
  end if;

  insert into public.workspace_members (workspace_id, user_id, role)
  values (inv.workspace_id, auth.uid(), inv.role)
  on conflict (workspace_id, user_id)
    do update set role = excluded.role
  returning * into member;

  update public.invitations set status = 'accepted', accepted_at = now() where id = inv.id;

  insert into public.notifications (user_id, type, title, body)
  values (inv.invited_by, 'invitation', 'Invitation accepted',
          caller_email || ' joined your workspace.');

  return member;
end $$;

-- Securely transfer workspace ownership. Only the current owner may transfer,
-- and the target must already be a member of that same workspace.
create or replace function public.transfer_workspace_ownership(p_workspace_id uuid, p_new_owner uuid)
returns void
language plpgsql security definer set search_path = public, pg_temp as $$
begin
  if not public.is_workspace_owner(p_workspace_id) then
    raise exception 'only the current owner can transfer ownership';
  end if;
  if not exists (select 1 from public.workspace_members
                 where workspace_id = p_workspace_id and user_id = p_new_owner) then
    raise exception 'new owner must already be a member of this workspace';
  end if;

  update public.workspace_members set role = 'admin'
    where workspace_id = p_workspace_id and user_id = auth.uid();
  update public.workspace_members set role = 'owner'
    where workspace_id = p_workspace_id and user_id = p_new_owner;
  update public.workspaces set owner_id = p_new_owner where id = p_workspace_id;
end $$;

-- Audited platform-admin access to private content. Ordinary users and workspace
-- admins cannot call this (is_platform_admin gate) and cannot tamper with logs.
create or replace function public.record_admin_access(
  p_action text, p_target_type text, p_target_id uuid, p_reason text)
returns void
language plpgsql security definer set search_path = public, pg_temp as $$
begin
  if not public.is_platform_admin() then
    raise exception 'platform administrator privileges are required';
  end if;
  insert into public.admin_audit_logs (actor_id, action, target_type, target_id, reason)
  values (auth.uid(), p_action, p_target_type, p_target_id, p_reason);
end $$;

revoke all on function public.accept_invitation(text) from anon;
revoke all on function public.record_admin_access(text, text, uuid, text) from anon;
