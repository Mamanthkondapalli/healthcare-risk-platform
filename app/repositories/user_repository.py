"""Data access for :class:`~app.models.user.User`."""

from __future__ import annotations

from sqlalchemy import select

from app.extensions import db
from app.models.user import User


class UserRepository:
    @staticmethod
    def by_username(username: str) -> User | None:
        return db.session.scalar(select(User).where(User.username == username))

    @staticmethod
    def add(user: User) -> User:
        db.session.add(user)
        db.session.commit()
        return user
