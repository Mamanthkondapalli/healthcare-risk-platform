"""Authentication and account management."""

from __future__ import annotations

import logging

from app.models.user import User
from app.repositories.user_repository import UserRepository
from app.security import Role

logger = logging.getLogger(__name__)


class AuthService:
    @staticmethod
    def authenticate(username: str, password: str) -> User | None:
        """Return the user when credentials are valid, else ``None``."""
        user = UserRepository.by_username(username.strip())
        if user is not None and user.check_password(password):
            return user
        logger.warning("Failed login attempt for username=%r", username)
        return None

    @staticmethod
    def create_user(username: str, password: str, role: Role) -> User:
        if UserRepository.by_username(username) is not None:
            raise ValueError(f"Username {username!r} already exists")
        user = User(username=username, role=role.value)
        user.set_password(password)
        return UserRepository.add(user)
