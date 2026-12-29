"""Add nullable verified model release identity to stored predictions.

Revision ID: 8bd031f11a27
Revises: c413b7e91a42
"""

from alembic import op
import sqlalchemy as sa


revision = "8bd031f11a27"
down_revision = "c413b7e91a42"
branch_labels = None
depends_on = None


def upgrade():
    # No default and no backfill: existing predictions have unknown provenance.
    op.add_column("predictions", sa.Column("model_release_id", sa.String(64), nullable=True))


def downgrade():
    # Explicit downgrade discards stored release IDs; never part of startup.
    with op.batch_alter_table("predictions") as batch_op:
        batch_op.drop_column("model_release_id")
