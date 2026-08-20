"""create prediction logs table

Revision ID: 8f1e2d3c4b5a
Revises: 0c47570852dc
Create Date: 2026-08-20 15:10:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '8f1e2d3c4b5a'
down_revision: Union[str, Sequence[str], None] = '0c47570852dc'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'prediction_logs',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('task_name', sa.String(length=100), nullable=False),
        sa.Column('model_name', sa.String(length=100), nullable=False),
        sa.Column('model_version', sa.Integer(), nullable=False),
        sa.Column('input_hash', sa.String(length=64), nullable=False),
        sa.Column('input_data', sa.JSON(), nullable=False),
        sa.Column('prediction', sa.JSON(), nullable=False),
        sa.Column('confidence', sa.Float(), nullable=True),
        sa.Column('latency_ms', sa.Float(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('api_key_name', sa.String(length=100), nullable=False),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_prediction_logs_input_hash'), 'prediction_logs', ['input_hash'], unique=False)
    op.create_index('ix_prediction_logs_task_model_created', 'prediction_logs', ['task_name', 'model_name', 'created_at'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_prediction_logs_task_model_created', table_name='prediction_logs')
    op.drop_index(op.f('ix_prediction_logs_input_hash'), table_name='prediction_logs')
    op.drop_table('prediction_logs')
