"""Role-based access control helpers."""

from __future__ import annotations

from enum import Enum
from functools import wraps
from typing import Callable

from flask import abort
from flask_login import current_user


class Role(str, Enum):
    ADMIN = "admin"
    PROVIDER = "provider"


def role_required(*roles: Role) -> Callable:
    """Restrict a view to authenticated users holding one of ``roles``.

    Admins implicitly pass every check. Must be applied *under*
    ``login_required`` (closer to the function) or used alone — it
    aborts 401 for anonymous users itself.
    """

    def decorator(view: Callable) -> Callable:
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not current_user.is_authenticated:
                abort(401)
            allowed = {role.value for role in roles} | {Role.ADMIN.value}
            if current_user.role not in allowed:
                abort(403)
            return view(*args, **kwargs)

        return wrapped

    return decorator
