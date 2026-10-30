"""Delete the manually-created super@admin user and its owned personal workspace.

Order matters: workspaces.owner_id references profiles with ON DELETE RESTRICT,
so the personal workspace must be removed before the profile/auth user can go.
Deleting auth.users cascades to profiles, identities and memberships.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text
from app.database.session import async_session_factory

EMAIL = sys.argv[1] if len(sys.argv) > 1 else "super@admin"


async def main():
    async with async_session_factory() as db:
        uid = (await db.execute(
            text("select id from auth.users where email = :email"),
            {"email": EMAIL},
        )).scalar_one_or_none()
        if not uid:
            print("NO_USER_TO_DELETE")
            return
        uid = str(uid)
        print("DELETING_UID", uid)

        # Remove workspaces owned by this user (cascades members/documents/etc.).
        ws = (await db.execute(text(
            "delete from public.workspaces where owner_id = cast(:uid as uuid)"
        ), {"uid": uid})).rowcount
        print("WORKSPACES_DELETED", ws)

        # Remove the auth user; profiles + identities cascade.
        await db.execute(
            text("delete from auth.users where id = cast(:uid as uuid)"),
            {"uid": uid},
        )
        await db.commit()

        left = (await db.execute(text(
            "select (select count(*) from auth.users where email=:e), "
            "(select count(*) from public.profiles where email=:e)"
        ), {"e": EMAIL})).one()
        print("REMAINING auth_users,profiles =", left)


if __name__ == "__main__":
    asyncio.run(main())
