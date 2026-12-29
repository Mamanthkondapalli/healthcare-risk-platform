"""Prepare schema before seeding, including earlier unversioned demo databases.

The original seed command used create_all() and did not stamp an Alembic
revision. Do not guess or stamp the history of such databases. For the one
new nullable column, use an additive operation; revision-managed databases
continue through the normal Alembic upgrade path.
"""

from alembic.migration import MigrationContext
from alembic.operations import Operations
from flask_migrate import upgrade
import sqlalchemy as sa

from app.extensions import db


def _release_column(connection):
    return next(
        (column for column in sa.inspect(connection).get_columns("predictions")
         if column["name"] == "model_release_id"),
        None,
    )


def prepare_schema() -> None:
    """Create/upgrade before serving, with no historical provenance backfill."""
    with db.engine.connect() as connection:
        versioned = sa.inspect(connection).has_table("alembic_version")

    if versioned:
        upgrade()
    else:
        # Fresh seed-created databases get the current schema. create_all()
        # alone is insufficient to add a column to an existing legacy table.
        db.create_all()
        with db.engine.begin() as connection:
            if _release_column(connection) is None:
                Operations(MigrationContext.configure(connection)).add_column(
                    "predictions", sa.Column("model_release_id", sa.String(64), nullable=True)
                )

    with db.engine.connect() as connection:
        column = _release_column(connection)
        if (
            column is None
            or not column["nullable"]
            or column["default"] is not None
            or not isinstance(column["type"], sa.String)
            or column["type"].length != 64
        ):
            raise RuntimeError(
                "Unexpected predictions.model_release_id schema; contact the operator"
            )
