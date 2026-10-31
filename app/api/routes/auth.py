"""Login and administrator-managed accounts; there is no public registration."""
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import AuditEvent, User
from app.dependencies import get_db
from app.security import get_current_user, hash_password, issue_token, require_admin, verify_password
from app.config import settings
from app.rate_limit import clear_account_failures, is_login_limited, record_login_failure
from app.observability import get_request_id

router = APIRouter()


class LoginRequest(BaseModel):
    email: str
    password: str

    @field_validator("email")
    @classmethod
    def validate_email(cls, value):
        value = value.strip().lower()
        if "@" not in value or value.startswith("@") or value.endswith("@"):
            raise ValueError("A valid email address is required.")
        return value


class UserCreate(BaseModel):
    email: str
    password: str = Field(min_length=12, max_length=256)
    role: str = "viewer"

    @field_validator("email")
    @classmethod
    def validate_email(cls, value):
        value = value.strip().lower()
        if "@" not in value or value.startswith("@") or value.endswith("@"):
            raise ValueError("A valid email address is required.")
        return value


class UserUpdate(BaseModel):
    role: str | None = None
    is_active: bool | None = None


@router.post("/login")
async def login(body: LoginRequest, request: Request, db: AsyncSession = Depends(get_db)):
    if len(settings.AUTH_TOKEN_SECRET) < 32 or "replace-with" in settings.AUTH_TOKEN_SECRET.casefold():
        raise HTTPException(status_code=503, detail="Authentication signing is not configured.")
    client_key = request.client.host if request.client else "unknown"
    limited, limit_scope = await is_login_limited(db, body.email, client_key)
    if limited:
        db.add(AuditEvent(action="login_rate_limited", outcome="denied",
                          request_id=get_request_id(),
                          metadata_json={"scope": limit_scope}))
        await db.commit()
        raise HTTPException(status_code=429, detail="Too many sign-in attempts. Try again later.")
    user = await db.scalar(select(User).where(User.email == body.email.lower()))
    # Same generic response for an unknown account and a bad password.
    if user is None or not user.is_active or not verify_password(body.password, user.password_hash):
        await record_login_failure(db, body.email, client_key)
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    from app.observability import get_request_id
    await clear_account_failures(db, body.email)
    db.add(AuditEvent(user_id=user.id, action="login", resource_type="user", resource_id=str(user.id), request_id=get_request_id(), metadata_json={"client": request.client.host if request.client else None}))
    return {"access_token": issue_token(user.id, token_version=user.token_version), "token_type": "bearer", "expires_in": 28800,
            "user": {"id": user.id, "email": user.email, "role": user.role}}


@router.post("/users", status_code=201)
async def create_user(
    body: UserCreate, db: AsyncSession = Depends(get_db), admin: User = Depends(require_admin),
):
    role = body.role.casefold()
    if role not in {"admin", "editor", "viewer"}:
        raise HTTPException(status_code=422, detail="role must be admin, editor, or viewer.")
    email = body.email.lower()
    if await db.scalar(select(User.id).where(User.email == email)):
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    user = User(email=email, password_hash=hash_password(body.password), role=role)
    db.add(user)
    await db.flush()
    db.add(AuditEvent(user_id=admin.id, action="user_created", resource_type="user", resource_id=str(user.id), metadata_json={"role": role}))
    return {"id": user.id, "email": user.email, "role": user.role, "is_active": user.is_active}


@router.post("/logout")
async def logout(db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    # Incrementing the account token version revokes all sessions for this user.
    user.token_version += 1
    db.add(AuditEvent(user_id=user.id, action="logout", resource_type="user", resource_id=str(user.id)))
    return {"logged_out": True}


@router.get("/users")
async def list_users(db: AsyncSession = Depends(get_db), admin: User = Depends(require_admin)):
    users = (await db.scalars(select(User).order_by(User.id))).all()
    return {"users": [{"id": user.id, "email": user.email, "role": user.role,
                        "is_active": user.is_active, "created_at": user.created_at.isoformat()}
                       for user in users]}


@router.patch("/users/{user_id}")
async def update_user(
    user_id: int, body: UserUpdate, db: AsyncSession = Depends(get_db),
    admin: User = Depends(require_admin),
):
    user = await db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")
    if body.role is None and body.is_active is None:
        raise HTTPException(status_code=422, detail="Provide a role or account status to update.")
    if body.role is not None:
        role = body.role.casefold()
        if role not in {"admin", "editor", "viewer"}:
            raise HTTPException(status_code=422, detail="role must be admin, editor, or viewer.")
        user.role = role
    if body.is_active is not None:
        user.is_active = body.is_active
    user.token_version += 1
    db.add(AuditEvent(user_id=admin.id, action="user_updated", resource_type="user", resource_id=str(user.id), metadata_json={"role": user.role, "is_active": user.is_active}))
    return {"id": user.id, "email": user.email, "role": user.role, "is_active": user.is_active}


@router.get("/audit")
async def read_audit_events(
    user_id: int | None = None, action: str | None = None,
    limit: int = 100, db: AsyncSession = Depends(get_db),
    admin: User = Depends(require_admin),
):
    if not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 500.")
    statement = select(AuditEvent)
    if user_id is not None:
        statement = statement.where(AuditEvent.user_id == user_id)
    if action:
        statement = statement.where(AuditEvent.action == action)
    events = (await db.scalars(statement.order_by(AuditEvent.created_at.desc()).limit(limit))).all()
    db.add(AuditEvent(user_id=admin.id, action="audit_viewed", resource_type="audit", outcome="success", metadata_json={"limit": limit, "action_filter": action, "user_filter": user_id}))
    return {"events": [{
        "id": event.id, "user_id": event.user_id, "action": event.action,
        "resource_type": event.resource_type, "resource_id": event.resource_id,
        "outcome": event.outcome, "request_id": event.request_id,
        "metadata": event.metadata_json, "created_at": event.created_at.isoformat(),
    } for event in events]}
