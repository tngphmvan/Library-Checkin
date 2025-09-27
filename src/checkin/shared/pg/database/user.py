from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import cast

from shared.logging import get_logger
from sqlalchemy.orm import Session

from ..models import User as UserModel
from .repository import Repository
from .schemas import User
from .utils import _delete
from .utils import _get_data
from .utils import _get_data_by_id
from .utils import _insert
from .utils import _update

logger = get_logger(__name__)


_insert_method = partial(_insert, logger, UserModel, User)
_update_method = partial(_update, logger, UserModel, User)
_delete_method = partial(_delete, logger, UserModel, User)
_get_method = partial(_get_data, logger, UserModel, User)
_get_by_id_method = partial(_get_data_by_id, logger, UserModel, User)


class UserController(Repository):
    def insert_user(self, session: Session, model: User) -> User:
        """Insert user

        Args:
            session (Session): Database Session
            model (User): User model

        Returns:
            User: inserted user
        """
        return cast(User, _insert_method(session, model))

    def update_user(self, session: Session, model: User) -> User | None:
        """Update user

        Args:
            session (Session): Database Session
            model (User): User model

        Returns:
            User | None: updated user or None if no update
        """
        result = _update_method(session, model)
        return cast(User, result) if result else None

    def delete_user(self, session: Session, id: str) -> User | None:
        """Delete user

        Args:
            session (Session): Database Session
            model (User): User model

        Returns:
            User | None: deleted user or None if no update
        """
        result = _delete_method(session, id)
        return cast(User, result) if result else None

    def get_users(
        self,
        session: Session,
        filter: dict[str, object] | None = None,
        order_by: Sequence | None = None,
        limit: int | None = None,
    ) -> list[User] | None:
        """Get users

        Args:
            session (Session): Database Session
            filter (dict[str, object] | None, optional): filter kwargs, if None will apply no filter. Defaults to None.
            limit (int | None, optional): Limit results returned, if None will return all results. Defaults to None.
        Returns:
            list[User] | None: users fetched, None if not found
        """
        result = _get_method(session, filter, order_by, limit)
        return cast(list[User], result) if result else None

    def get_user_by_id(self, session: Session, id: str) -> User | None:
        """Get user by id

        Args:
            session (Session): Database Session
            id (int): user id

        Returns:
            User: user fetched
        """
        result = _get_by_id_method(session, id)
        return cast(User, result) if result else None
