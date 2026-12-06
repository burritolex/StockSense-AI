"""Add Indian equity stocks and historical_prices tables for Phase 2.2.

Revision ID: 0002_add_market_data
Revises: 0001_initial_auth
Create Date: 2026-12-06
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_add_market_data"
down_revision: Union[str, Sequence[str], None] = "0001_initial_auth"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "stocks",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("exchange", sa.String(length=8), nullable=False),
        sa.Column("yahoo_symbol", sa.String(length=40), nullable=False),
        sa.Column("currency", sa.String(length=8), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("exchange IN ('NSE', 'BSE')", name="ck_stocks_exchange_indian"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("symbol", "exchange", name="uq_stocks_symbol_exchange"),
    )
    op.create_index("ix_stocks_yahoo_symbol", "stocks", ["yahoo_symbol"], unique=True)
    op.create_index("ix_stocks_symbol_exchange", "stocks", ["symbol", "exchange"], unique=False)

    op.create_table(
        "historical_prices",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("stock_id", sa.Integer(), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("open", sa.Numeric(precision=14, scale=4), nullable=False),
        sa.Column("high", sa.Numeric(precision=14, scale=4), nullable=False),
        sa.Column("low", sa.Numeric(precision=14, scale=4), nullable=False),
        sa.Column("close", sa.Numeric(precision=14, scale=4), nullable=False),
        sa.Column("adj_close", sa.Numeric(precision=14, scale=4), nullable=True),
        sa.Column("volume", sa.BigInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "open > 0 AND high > 0 AND low > 0 AND close > 0",
            name="ck_historical_prices_positive_ohlc",
        ),
        sa.CheckConstraint(
            "high >= low AND high >= open AND high >= close AND low <= open AND low <= close",
            name="ck_historical_prices_ohlc_envelope",
        ),
        sa.CheckConstraint(
            "volume >= 0",
            name="ck_historical_prices_non_negative_volume",
        ),
        sa.ForeignKeyConstraint(["stock_id"], ["stocks.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("stock_id", "date", name="uq_historical_prices_stock_date"),
    )
    op.create_index("ix_historical_prices_stock_id", "historical_prices", ["stock_id"], unique=False)
    op.create_index("ix_historical_prices_date", "historical_prices", ["date"], unique=False)
    op.create_index(
        "ix_historical_prices_stock_date",
        "historical_prices",
        ["stock_id", "date"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_historical_prices_stock_date", table_name="historical_prices")
    op.drop_index("ix_historical_prices_date", table_name="historical_prices")
    op.drop_index("ix_historical_prices_stock_id", table_name="historical_prices")
    op.drop_table("historical_prices")

    op.drop_index("ix_stocks_symbol_exchange", table_name="stocks")
    op.drop_index("ix_stocks_yahoo_symbol", table_name="stocks")
    op.drop_table("stocks")
