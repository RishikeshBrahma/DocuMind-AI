"""Tenant-scoping tests: owner-only default plus workspace sharing.

The pure-logic part (trusted workspace-id parsing) runs anywhere. The repository
filtering part exercises owner-OR-workspace scoping against the real Postgres
schema and is skipped unless ``TEST_DATABASE_URL`` points at a migrated database.
"""
import asyncio
from uuid import uuid4

import pytest
from sqlalchemy import text

from app.core.security import _credentials_from_claims, _extract_workspace_ids
from app.database.repositories import (
    DocumentRepository, ExtractionRepository, WorkspaceRepository,
)


def _filenames(documents):
    return {document.filename for document in documents}


def test_workspace_membership_is_fail_closed_and_trusted_only():
    # app_metadata is the trusted source.
    from_app_meta = _credentials_from_claims({
        "sub": "alice", "app_metadata": {"workspace_ids": ["ws-1", "ws-2"]},
    })
    assert from_app_meta.workspace_ids == frozenset({"ws-1", "ws-2"})

    # A custom top-level access-token claim also works.
    assert _extract_workspace_ids({"workspace_ids": ["ws-9"]}) == frozenset({"ws-9"})

    # No claim / malformed claim yields owner-only access (fail closed), never a
    # spoofable broad scope.
    assert _credentials_from_claims({"sub": "alice"}).workspace_ids == frozenset()
    assert _extract_workspace_ids({"workspace_ids": "ws-1"}) == frozenset()
    assert _extract_workspace_ids({"app_metadata": {"workspace_ids": None}}) == frozenset()


async def _new_workspace(factory, owner_id: str) -> str:
    async with factory() as db:
        result = await db.execute(
            text("insert into public.workspaces (name, kind, owner_id) "
                 "values (:name, 'team', :owner) returning id"),
            {"name": f"team-{uuid4().hex[:8]}", "owner": owner_id},
        )
        workspace_id = str(result.scalar_one())
        await db.execute(
            text("insert into public.workspace_members (workspace_id, user_id, role) "
                 "values (:ws, :user, 'owner')"),
            {"ws": workspace_id, "user": owner_id},
        )
        await db.commit()
    return workspace_id


async def _add_member(factory, workspace_id: str, user_id: str) -> None:
    async with factory() as db:
        await db.execute(
            text("insert into public.workspace_members (workspace_id, user_id, role) "
                 "values (:ws, :user, 'editor')"),
            {"ws": workspace_id, "user": user_id},
        )
        await db.commit()


async def _seed(factory, make_tenant):
    alice = await make_tenant("personal")
    bob = await make_tenant("personal")
    carol = await make_tenant("personal")

    alice_shared = alice["workspace_id"]   # workspace shared with bob
    alice_private = await _new_workspace(factory, alice["user_id"])  # alice only

    await _add_member(factory, alice_shared, bob["user_id"])

    async with factory() as db:
        repo = DocumentRepository(db)
        ids = {}
        ids["alice_private"] = (await repo.create_document(
            "alice-private.pdf", owner_id=alice["user_id"],
            workspace_id=alice_private)).id
        ids["alice_ws"] = (await repo.create_document(
            "alice-ws.pdf", owner_id=alice["user_id"],
            workspace_id=alice_shared)).id
        ids["bob_ws"] = (await repo.create_document(
            "bob-ws.pdf", owner_id=bob["user_id"],
            workspace_id=alice_shared)).id
        ids["carol_ws"] = (await repo.create_document(
            "carol-ws2.pdf", owner_id=carol["user_id"],
            workspace_id=carol["workspace_id"])).id
        await ExtractionRepository(db).save_extraction(
            ids["bob_ws"], {"title": "Bob in shared workspace"},
            workspace_id=alice_shared,
        )
        await db.commit()
    return {
        "alice": alice, "bob": bob,
        "alice_shared": alice_shared,
        "ids": ids,
    }


def test_owner_only_when_caller_has_no_workspaces(session_factory, make_tenant):
    async def scenario():
        data = await _seed(session_factory, make_tenant)
        async with session_factory() as db:
            docs = await DocumentRepository(db).list_documents(
                owner_id=data["alice"]["user_id"], workspace_ids=frozenset()
            )
            return docs
    docs = asyncio.run(scenario())
    # Alice's own documents only, regardless of workspace.
    assert _filenames(docs) == {"alice-private.pdf", "alice-ws.pdf"}


def test_shared_workspace_documents_are_visible_to_members(session_factory, make_tenant):
    async def scenario():
        data = await _seed(session_factory, make_tenant)
        async with session_factory() as db:
            bob_ws = await WorkspaceRepository(db).get_user_workspace_ids(
                data["bob"]["user_id"]
            )
            docs = await DocumentRepository(db).list_documents(
                owner_id=data["bob"]["user_id"], workspace_ids=bob_ws
            )
            return docs
    docs = asyncio.run(scenario())
    # Bob sees his own document plus Alice's document in the shared workspace,
    # but never Alice's private workspace document or Carol's.
    assert _filenames(docs) == {"alice-ws.pdf", "bob-ws.pdf"}


def test_get_document_blocks_out_of_scope_and_allows_scope(session_factory, make_tenant):
    async def scenario():
        data = await _seed(session_factory, make_tenant)
        async with session_factory() as db:
            repo = DocumentRepository(db)
            bob_ws = await WorkspaceRepository(db).get_user_workspace_ids(
                data["bob"]["user_id"]
            )
            blocked = await repo.get_document(
                data["ids"]["alice_private"],
                owner_id=data["bob"]["user_id"], workspace_ids=bob_ws,
            )
            allowed = await repo.get_document(
                data["ids"]["alice_ws"],
                owner_id=data["bob"]["user_id"], workspace_ids=bob_ws,
            )
            return blocked, allowed
    blocked, allowed = asyncio.run(scenario())
    assert blocked is None
    assert allowed is not None


def test_extractions_respect_workspace_scope(session_factory, make_tenant):
    async def scenario():
        data = await _seed(session_factory, make_tenant)
        async with session_factory() as db:
            ext = ExtractionRepository(db)
            bob_ws = await WorkspaceRepository(db).get_user_workspace_ids(
                data["bob"]["user_id"]
            )
            shared = await ext.get_latest_extractions(
                owner_id=data["bob"]["user_id"], workspace_ids=bob_ws
            )
            return shared
    shared = asyncio.run(scenario())
    # Bob's own extraction lives on a document in a workspace Bob belongs to.
    assert {e.extracted_data["title"] for e in shared} == {"Bob in shared workspace"}


def test_delete_remains_owner_only_even_for_shared_documents(session_factory, make_tenant):
    async def scenario():
        data = await _seed(session_factory, make_tenant)
        async with session_factory() as db:
            repo = DocumentRepository(db)
            # Alice owns the shared document; Bob (a member) cannot delete it.
            deleted = await repo.delete_document(
                data["ids"]["alice_ws"], owner_id=data["bob"]["user_id"]
            )
            await db.rollback()
            return deleted
    assert asyncio.run(scenario()) is False
