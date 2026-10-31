"""Authentication reference endpoints.

`/api/auth/me` is the canonical example of a protected AI-service endpoint: it
resolves the caller solely from a verified Supabase bearer token and returns
only that caller's own identity. Every other protected route should depend on
`get_current_user` (and, for platform administration, `require_platform_admin`).
"""
from fastapi import APIRouter, Depends

from app.core.security import CurrentUser, get_current_user

router = APIRouter()


@router.get("/me")
async def whoami(user: CurrentUser = Depends(get_current_user)) -> dict:
    """Return the authenticated caller's verified identity."""
    return {
        "id": user.id,
        "email": user.email,
        "role": user.role,
        "is_platform_admin": user.is_platform_admin,
    }
