-- Friend connections and profile image uploads.
alter table public.profiles add column if not exists profile_visibility text not null default 'friends';
do $$ begin
  alter table public.profiles add constraint profiles_profile_visibility_check check (profile_visibility in ('friends','everyone'));
exception when duplicate_object then null; end $$;
create table if not exists public.friend_requests (
  id uuid primary key default gen_random_uuid(),
  sender_id uuid not null references public.profiles(id) on delete cascade,
  recipient_id uuid not null references public.profiles(id) on delete cascade,
  status text not null default 'pending' check (status in ('pending','accepted')),
  created_at timestamptz not null default now(),
  accepted_at timestamptz,
  check (sender_id <> recipient_id),
  unique (sender_id, recipient_id)
);
alter table public.friend_requests enable row level security;
drop policy if exists friend_requests_read on public.friend_requests;
create policy friend_requests_read on public.friend_requests for select using (auth.uid() in (sender_id, recipient_id));
grant select on public.friend_requests to authenticated;

create or replace function public.search_people(p_query text)
returns table(id uuid, display_name text, email text, avatar_url text)
language sql stable security definer set search_path=public, pg_temp as $$
  select p.id, p.display_name, p.email, p.avatar_url from public.profiles p
  where p.id <> auth.uid() and p.is_active and not p.is_suspended
    and (p.email ilike '%' || left(btrim(p_query), 100) || '%' or coalesce(p.display_name,'') ilike '%' || left(btrim(p_query),100) || '%')
  order by p.display_name nulls last, p.email limit 20;
$$;

create or replace function public.view_profile(p_profile uuid)
returns table(id uuid, display_name text, email text, avatar_url text, is_private boolean)
language sql stable security definer set search_path=public, pg_temp as $$
  select p.id,
    case when p.id=auth.uid() or p.profile_visibility='everyone' or exists (
      select 1 from public.friend_requests f where f.status='accepted' and
      ((f.sender_id=auth.uid() and f.recipient_id=p.id) or (f.sender_id=p.id and f.recipient_id=auth.uid()))
    ) then p.display_name else null end,
    case when p.id=auth.uid() or p.profile_visibility='everyone' or exists (
      select 1 from public.friend_requests f where f.status='accepted' and
      ((f.sender_id=auth.uid() and f.recipient_id=p.id) or (f.sender_id=p.id and f.recipient_id=auth.uid()))
    ) then p.email else null end,
    case when p.id=auth.uid() or p.profile_visibility='everyone' or exists (
      select 1 from public.friend_requests f where f.status='accepted' and
      ((f.sender_id=auth.uid() and f.recipient_id=p.id) or (f.sender_id=p.id and f.recipient_id=auth.uid()))
    ) then p.avatar_url else null end,
    not (p.id=auth.uid() or p.profile_visibility='everyone' or exists (
      select 1 from public.friend_requests f where f.status='accepted' and
      ((f.sender_id=auth.uid() and f.recipient_id=p.id) or (f.sender_id=p.id and f.recipient_id=auth.uid()))
    ))
  from public.profiles p where p.id=p_profile and p.is_active and not p.is_suspended;
$$;

create or replace function public.send_friend_request(p_recipient uuid)
returns uuid language plpgsql security definer set search_path=public, pg_temp as $$
declare request_id uuid;
begin
  if auth.uid() is null or p_recipient = auth.uid() then raise exception 'Invalid friend request'; end if;
  if not exists(select 1 from public.profiles where id=p_recipient and is_active and not is_suspended) then raise exception 'User not found'; end if;
  if exists(select 1 from public.friend_requests where status='accepted' and ((sender_id=auth.uid() and recipient_id=p_recipient) or (sender_id=p_recipient and recipient_id=auth.uid()))) then raise exception 'Already friends'; end if;
  if exists(select 1 from public.friend_requests where sender_id=p_recipient and recipient_id=auth.uid() and status='pending') then raise exception 'This user already sent you a request; accept it below'; end if;
  insert into public.friend_requests(sender_id,recipient_id) values(auth.uid(),p_recipient) returning id into request_id;
  return request_id;
end $$;

create or replace function public.accept_friend_request(p_request uuid)
returns void language plpgsql security definer set search_path=public, pg_temp as $$
begin
  update public.friend_requests set status='accepted', accepted_at=now()
   where id=p_request and recipient_id=auth.uid() and status='pending';
  if not found then raise exception 'Friend request not found'; end if;
end $$;

create or replace function public.remove_friend(p_friend uuid)
returns void language plpgsql security definer set search_path=public, pg_temp as $$
begin
  delete from public.friend_requests where status='accepted' and
    ((sender_id=auth.uid() and recipient_id=p_friend) or (sender_id=p_friend and recipient_id=auth.uid()));
  if not found then raise exception 'Friend not found'; end if;
end $$;

create or replace function public.list_friends()
returns table(id uuid, display_name text, email text, avatar_url text)
language sql stable security definer set search_path=public, pg_temp as $$
  select p.id,p.display_name,p.email,p.avatar_url from public.friend_requests f
  join public.profiles p on p.id=case when f.sender_id=auth.uid() then f.recipient_id else f.sender_id end
  where f.status='accepted' and auth.uid() in (f.sender_id,f.recipient_id)
  order by p.display_name nulls last,p.email;
$$;
create or replace function public.list_friend_requests()
returns table(id uuid, sender_id uuid, display_name text, email text, avatar_url text, direction text)
language sql stable security definer set search_path=public, pg_temp as $$
  select f.id,p.id,p.display_name,p.email,p.avatar_url,'received'::text
  from public.friend_requests f join public.profiles p on p.id=f.sender_id
  where f.status='pending' and f.recipient_id=auth.uid()
  union all
  select f.id,p.id,p.display_name,p.email,p.avatar_url,'sent'::text
  from public.friend_requests f join public.profiles p on p.id=f.recipient_id
  where f.status='pending' and f.sender_id=auth.uid();
$$;

grant execute on function public.search_people(text) to authenticated;
grant execute on function public.view_profile(uuid) to authenticated;
grant execute on function public.send_friend_request(uuid) to authenticated;
grant execute on function public.accept_friend_request(uuid) to authenticated;
grant execute on function public.remove_friend(uuid) to authenticated;
grant execute on function public.list_friends() to authenticated;
grant execute on function public.list_friend_requests() to authenticated;

insert into storage.buckets(id,name,public,file_size_limit,allowed_mime_types)
values('avatars','avatars',true,5242880,array['image/png','image/jpeg','image/webp'])
on conflict(id) do update set public=true, file_size_limit=5242880, allowed_mime_types=array['image/png','image/jpeg','image/webp'];
drop policy if exists avatar_upload_own on storage.objects;
create policy avatar_upload_own on storage.objects for insert to authenticated with check(bucket_id='avatars' and (storage.foldername(name))[1]=auth.uid()::text);
drop policy if exists avatar_update_own on storage.objects;
create policy avatar_update_own on storage.objects for update to authenticated using(bucket_id='avatars' and (storage.foldername(name))[1]=auth.uid()::text) with check(bucket_id='avatars' and (storage.foldername(name))[1]=auth.uid()::text);
