"""Add pattern analysis tables

Revision ID: b7e4c1a9d2f0
Revises: 5434609688e5
Create Date: 2026-12-01 19:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b7e4c1a9d2f0'
down_revision: Union[str, Sequence[str], None] = '5434609688e5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('region_results',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('job_id', sa.Uuid(), nullable=False),
    sa.Column('region', sa.String(length=50), nullable=False),
    sa.Column('confidence_when_covered', sa.Float(), nullable=False),
    sa.Column('confidence_drop', sa.Float(), nullable=False),
    sa.CheckConstraint('confidence_when_covered >= 0 AND confidence_when_covered <= 1', name='ck_region_results_confidence'),
    sa.ForeignKeyConstraint(['job_id'], ['jobs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('job_id', 'region', name='uq_region_results_job_region')
    )
    op.create_index(op.f('ix_region_results_job_id'), 'region_results', ['job_id'], unique=False)
    op.create_table('pattern_results',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('job_id', sa.Uuid(), nullable=False),
    sa.Column('pattern', sa.String(length=100), nullable=False),
    sa.Column('confidence_after', sa.Float(), nullable=False),
    sa.Column('confidence_drop', sa.Float(), nullable=False),
    sa.Column('still_detected', sa.Boolean(), nullable=False),
    sa.CheckConstraint('confidence_after >= 0 AND confidence_after <= 1', name='ck_pattern_results_confidence'),
    sa.ForeignKeyConstraint(['job_id'], ['jobs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('job_id', 'pattern', name='uq_pattern_results_job_pattern')
    )
    op.create_index(op.f('ix_pattern_results_job_id'), 'pattern_results', ['job_id'], unique=False)
    # Same as the other tables: Supabase only lets the backend's database user in.
    op.execute("ALTER TABLE public.region_results ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE public.pattern_results ENABLE ROW LEVEL SECURITY")


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_pattern_results_job_id'), table_name='pattern_results')
    op.drop_table('pattern_results')
    op.drop_index(op.f('ix_region_results_job_id'), table_name='region_results')
    op.drop_table('region_results')
