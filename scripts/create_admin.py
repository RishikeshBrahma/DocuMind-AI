"""Create the first or an additional administrator without placing credentials in argv."""
import asyncio
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select
from app.database.models import User
from app.database.session import async_session_factory, init_db
from app.security import hash_password


async def main():
    await init_db()
    email = input("Administrator email: ").strip().lower()
    password = getpass.getpass("Password (12+ characters): ")
    confirmation = getpass.getpass("Confirm password: ")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")
    async with async_session_factory() as session:
        if await session.scalar(select(User.id).where(User.email == email)):
            raise SystemExit("That account already exists.")
        user = User(email=email, password_hash=hash_password(password), role="admin")
        session.add(user)
        await session.commit()
        print(f"Created administrator account for {email}.")


if __name__ == "__main__":
    asyncio.run(main())
