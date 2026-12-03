"""Initial experiment persistence schema."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("experiments",
        sa.Column("id", sa.Uuid(), primary_key=True), sa.Column("name", sa.String(120), nullable=False),
        sa.Column("status", sa.String(16), nullable=False), sa.Column("config_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)), sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("current_round", sa.Integer(), nullable=False), sa.Column("failure_reason", sa.Text()),
        sa.Column("final_model_path", sa.String(255)), sa.Column("report_path", sa.String(255)))
    op.create_index("ix_experiments_status", "experiments", ["status"])
    op.create_table("rounds",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("experiment_id", sa.Uuid(), sa.ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False),
        sa.Column("round_number", sa.Integer(), nullable=False), sa.Column("status", sa.String(16), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False), sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("responding_worker_ids", sa.JSON(), nullable=False), sa.Column("accepted_worker_ids", sa.JSON(), nullable=False),
        sa.Column("metrics_json", sa.JSON()), sa.Column("error_code", sa.String(64)), sa.Column("error_message", sa.Text()),
        sa.UniqueConstraint("experiment_id", "round_number"))
    op.create_table("worker_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("experiment_id", sa.Uuid(), sa.ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False),
        sa.Column("round_id", sa.Integer(), sa.ForeignKey("rounds.id", ondelete="CASCADE"), nullable=False),
        sa.Column("round_number", sa.Integer(), nullable=False), sa.Column("worker_id", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False), sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False), sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("error_code", sa.String(64)), sa.Column("error_message", sa.Text()),
        sa.UniqueConstraint("experiment_id", "round_number", "worker_id"))
    op.create_index("ix_worker_runs_experiment_round", "worker_runs", ["experiment_id", "round_number"])
    op.create_table("baseline_results", sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("experiment_id", sa.Uuid(), sa.ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("metrics_json", sa.JSON(), nullable=False), sa.Column("training_config_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False))


def downgrade():
    op.drop_table("baseline_results")
    op.drop_index("ix_worker_runs_experiment_round", table_name="worker_runs")
    op.drop_table("worker_runs")
    op.drop_table("rounds")
    op.drop_index("ix_experiments_status", table_name="experiments")
    op.drop_table("experiments")
