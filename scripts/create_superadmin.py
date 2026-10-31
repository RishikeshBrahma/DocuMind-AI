"""Provision a platform superadmin directly in Supabase Postgres.

Usage:
    python scripts/create_superadmin.py <email> <password> ["Display Name"]

Why direct SQL (not the GoTrue Admin API / signup):
  * The Supabase Admin API needs a legacy service_role *JWT*; the project only has
    the opaque sb_secret_ key, which GoTrue rejects as a bearer token.
  * The public signup endpoint enforces email-format validation AND email
    confirmation (SMTP), which we cannot complete headlessly.
  * The `postgres`/service connection the backend uses bypasses RLS and can insert
    auth.users directly. We mark the email confirmed so password login works.

Side effects handled here:
  * Drops the stale legacy `sync_profile_after_auth_insert` trigger (references
    removed profiles(user_id, full_name) columns and aborts every user insert).
  * Inserts auth.users (handle_new_user trigger creates profile + personal ws).
  * Inserts the auth.identities row GoTrue needs for password login.
  * Promotes the profile to platform_role = 'superadmin'.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text
from app.database.session import async_session_factory


async def run(email: str, password: str, display_name: str):
    async with async_session_factory() as db:
        # pgcrypto (crypt/gen_salt) lives in the `extensions` schema on Supabase.
        await db.execute(text("select set_config('search_path', 'public, extensions', false)"))

        # Remove the broken legacy signup trigger so auth.users inserts can commit.
        await db.execute(text("drop trigger if exists sync_profile_after_auth_insert on auth.users"))
        await db.execute(text("drop function if exists public.sync_profile_from_auth()"))

        existing = (await db.execute(
            text("select id from auth.users where email = :email"),
            {"email": email},
        )).scalar_one_or_none()

        if existing:
            uid = str(existing)
            print("USER_ALREADY_EXISTS", uid)
        else:
            insert_sql = text(
                """
                insert into auth.users (
                    id, instance_id, aud, role, email, encrypted_password,
                    email_confirmed_at, created_at, updated_at,
                    raw_app_meta_data, raw_user_meta_data
                ) values (
                    gen_random_uuid(),
                    '00000000-0000-0000-0000-000000000000',
                    'authenticated', 'authenticated',
                    :email, crypt(:password, gen_salt('bf')),
                    now(), now(), now(),
                    jsonb_build_object('provider', 'email',
                                       'providers', jsonb_build_array('email')),
                    jsonb_build_object('name', cast(:name as text))
                )
                returning id
                """
            )
            uid = str((await db.execute(
                insert_sql, {"email": email, "password": password, "name": display_name}
            )).scalar_one())
            print("USER_CREATED", uid)

        # GoTrue requires an auth.identities row for email/password login.
        identity_sql = text(
            """
            insert into auth.identities (
                user_id, provider_id, identity_data, provider,
                last_sign_in_at, created_at, updated_at
            ) values (
                cast(:uid as uuid),
                cast(:uid as text),
                jsonb_build_object('sub', cast(:uid as text),
                                   'email', cast(:email as text),
                                   'email_verified', true),
                'password',
                now(), now(), now()
            )
            on conflict do nothing
            """
        )
        await db.execute(identity_sql, {"uid": uid, "email": email})
        print("IDENTITY_ENSURED", uid)

        update_sql = text(
            """
            update public.profiles
               set platform_role = 'superadmin',
                   display_name  = :name,
                   is_active     = true,
                   is_suspended  = false
             where id = cast(:uid as uuid)
            """
        )
        promoted = (await db.execute(
            update_sql, {"uid": uid, "name": display_name}
        )).rowcount
        await db.commit()

        check_sql = text(
            """
            select p.email, p.display_name, p.platform_role, p.is_active, p.is_suspended,
                   (select count(*) from public.workspace_members m where m.user_id = p.id) as memberships
            from public.profiles p where p.id = cast(:uid as uuid)
            """
        )
        check = (await db.execute(check_sql, {"uid": uid})).mappings().one()
        print("PROFILE_ROWS_UPDATED", promoted)
        print("FINAL_PROFILE", dict(check))
        print("SUPERADMIN_ID", uid)


def main():
    if len(sys.argv) < 3:
        print("usage: python scripts/create_superadmin.py <email> <password> [display_name]")
        sys.exit(2)
    email = sys.argv[1]
    password = sys.argv[2]
    display_name = sys.argv[3] if len(sys.argv) > 3 else email.split("@")[0]
    asyncio.run(run(email, password, display_name))


if __name__ == "__main__":
    main()
