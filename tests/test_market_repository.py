"""Offline tests for Phase 2.2 database models, Alembic 0002 migration, and repository."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import delete, inspect, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.data import (
    DatabasePersistenceError,
    get_historical_prices,
    get_or_create_stock,
    get_stock,
    list_stocks,
    upsert_historical_prices,
)
from backend.security.hashing import hash_password
from database.database import create_db_engine
from database.models import HistoricalPrice, Stock, User, UserSession, utc_now


def _sample_ohlcv_df(
    dates: list[str],
    closes: list[float],
    *,
    include_adj_close: bool = True,
    volumes: list[int] | None = None,
) -> pd.DataFrame:
    vols = volumes if volumes is not None else [100000] * len(dates)
    data: dict[str, object] = {
        "open": [c - 5.0 for c in closes],
        "high": [c + 10.0 for c in closes],
        "low": [c - 10.0 for c in closes],
        "close": closes,
        "volume": vols,
    }
    if include_adj_close:
        data["adj_close"] = [c - 1.0 for c in closes]
    return pd.DataFrame(data, index=pd.Index(pd.to_datetime(dates), name="Date"))


def test_alembic_upgrade_and_downgrade_preserves_phase1_users(tmp_path: Path) -> None:
    db_file = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    project_root = Path(__file__).resolve().parent.parent
    alembic_cfg = AlembicConfig(str(project_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(project_root / "database" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    # Upgrade to Phase 1 revision and insert both User and UserSession records
    command.upgrade(alembic_cfg, "0001_initial_auth")
    eng = create_db_engine(db_url)
    SessionMaker = sessionmaker(bind=eng, autocommit=False, autoflush=False, expire_on_commit=False)
    auth_tables = {"users", "sessions", "email_verification_tokens", "password_reset_tokens"}
    assert auth_tables.issubset(set(inspect(eng).get_table_names()))

    now = utc_now()
    with SessionMaker() as session:
        user = User(
            email="existing@example.com",
            password_hash=hash_password("StrongPass!2026"),
            is_verified=True,
            created_at=now,
        )
        session.add(user)
        session.flush()
        session.add(
            UserSession(
                user_id=user.id,
                session_token_hash="a" * 64,
                csrf_token_hash="b" * 64,
                created_at=now,
                expires_at=now + timedelta(hours=12),
                revoked_at=None,
            )
        )
        session.commit()

    # Upgrade to Phase 2.2 head and verify all auth tables, market tables, user, and session are intact
    command.upgrade(alembic_cfg, "head")
    tables_after_up = set(inspect(eng).get_table_names())
    assert (auth_tables | {"stocks", "historical_prices"}).issubset(tables_after_up)

    with SessionMaker() as session:
        user = session.scalar(select(User).where(User.email == "existing@example.com"))
        assert user is not None and user.is_verified is True
        user_sess = session.scalar(select(UserSession).where(UserSession.user_id == user.id))
        assert user_sess is not None and user_sess.session_token_hash == "a" * 64

    # Downgrade back to 0001_initial_auth and verify market tables dropped + all auth tables/rows intact
    command.downgrade(alembic_cfg, "0001_initial_auth")
    tables_after_down = set(inspect(eng).get_table_names())
    assert auth_tables.issubset(tables_after_down)
    assert "stocks" not in tables_after_down
    assert "historical_prices" not in tables_after_down

    with SessionMaker() as session:
        user = session.scalar(select(User).where(User.email == "existing@example.com"))
        assert user is not None
        user_sess = session.scalar(select(UserSession).where(UserSession.user_id == user.id))
        assert user_sess is not None

    # Subsequent re-upgrade back to head works cleanly and leaves auth data undamaged
    command.upgrade(alembic_cfg, "head")
    tables_after_reup = set(inspect(eng).get_table_names())
    assert (auth_tables | {"stocks", "historical_prices"}).issubset(tables_after_reup)

    with SessionMaker() as session:
        user = session.scalar(select(User).where(User.email == "existing@example.com"))
        assert user is not None
        user_sess = session.scalar(select(UserSession).where(UserSession.user_id == user.id))
        assert user_sess is not None
        stock, created = get_or_create_stock(session, "RELIANCE", exchange="NSE")
        assert created is True
        inserted, updated = upsert_historical_prices(
            session, stock, _sample_ohlcv_df(["2025-01-02"], [2500.1234])
        )
        assert (inserted, updated) == (1, 0)

    eng.dispose()


def test_stock_create_retrieve_and_nse_bse_separation(db_session: Session) -> None:
    nse_stock, created_nse = get_or_create_stock(db_session, "RELIANCE", exchange="NSE")
    assert created_nse is True
    assert nse_stock.symbol == "RELIANCE"
    assert nse_stock.exchange == "NSE"
    assert nse_stock.yahoo_symbol == "RELIANCE.NS"
    assert nse_stock.currency == "INR"

    bse_stock, created_bse = get_or_create_stock(db_session, "RELIANCE", exchange="BSE")
    assert created_bse is True
    assert bse_stock.id != nse_stock.id
    assert bse_stock.exchange == "BSE"
    assert bse_stock.yahoo_symbol == "RELIANCE.BO"

    # Subsequent lookup returns existing stock without creating a duplicate
    same_nse, created_again = get_or_create_stock(db_session, "reliance.ns")
    assert created_again is False
    assert same_nse.id == nse_stock.id

    fetched_bse = get_stock(db_session, "RELIANCE.BO")
    assert fetched_bse is not None
    assert fetched_bse.id == bse_stock.id

    assert len(list_stocks(db_session)) == 2
    assert len(list_stocks(db_session, exchange="NSE")) == 1
    assert len(list_stocks(db_session, exchange="BSE")) == 1


def test_upsert_historical_prices_prevents_duplicates_and_updates_existing(
    db_session: Session,
) -> None:
    stock, _ = get_or_create_stock(db_session, "TCS", exchange="NSE")

    initial_df = _sample_ohlcv_df(["2025-01-02", "2025-01-03"], [4000.0, 4050.0])
    inserted, updated = upsert_historical_prices(db_session, stock, initial_df)
    assert (inserted, updated) == (2, 0)

    # Upsert overlapping date (2025-01-03 updated with 4-decimal precision) + new date (2025-01-06 inserted)
    refresh_df = _sample_ohlcv_df(["2025-01-03", "2025-01-06"], [4065.2575, 4100.5])
    inserted2, updated2 = upsert_historical_prices(db_session, stock, refresh_df)
    assert (inserted2, updated2) == (1, 1)

    rows = get_historical_prices(db_session, stock.id)
    assert len(rows) == 3
    assert [r.date for r in rows] == [date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6)]
    assert rows[1].close == Decimal("4065.2575")


def test_get_historical_prices_ascending_order_and_date_filtering(
    db_session: Session,
) -> None:
    stock, _ = get_or_create_stock(db_session, "INFY.NS")
    # Pass descending dates; repository must persist and retrieve ascending
    df = _sample_ohlcv_df(["2025-01-06", "2025-01-02", "2025-01-03"], [1920.0, 1880.0, 1900.0])
    upsert_historical_prices(db_session, stock, df)

    filtered = get_historical_prices(
        db_session,
        stock.id,
        start_date=date(2025, 1, 3),
        end_date=date(2025, 1, 6),
    )
    assert [r.date for r in filtered] == [date(2025, 1, 3), date(2025, 1, 6)]
    assert [r.close for r in filtered] == [Decimal("1900.0000"), Decimal("1920.0000")]


def test_optional_adj_close_and_zero_volume_persistence(db_session: Session) -> None:
    stock, _ = get_or_create_stock(db_session, "500325", exchange="BSE")
    df = _sample_ohlcv_df(
        ["2025-01-02"],
        [1350.5],
        include_adj_close=False,
        volumes=[0],
    )
    inserted, updated = upsert_historical_prices(db_session, stock, df)
    assert (inserted, updated) == (1, 0)

    rows = get_historical_prices(db_session, stock.id)
    assert len(rows) == 1
    assert rows[0].adj_close is None
    assert rows[0].volume == 0


def test_foreign_key_cascade_and_rollback_on_db_error(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stock, _ = get_or_create_stock(db_session, "HDFCBANK.NS")
    upsert_historical_prices(
        db_session,
        stock,
        _sample_ohlcv_df(["2025-01-02"], [1700.0]),
    )
    stock_id = stock.id

    # Invalid foreign key must be rejected by SQLite PRAGMA foreign_keys=ON
    orphan = HistoricalPrice(
        stock_id=999999,
        date=date(2025, 1, 3),
        open=Decimal("100.0000"),
        high=Decimal("105.0000"),
        low=Decimal("95.0000"),
        close=Decimal("102.0000"),
        adj_close=None,
        volume=100,
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    db_session.add(orphan)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Check constraint rejects negative volume at DB layer
    bad_vol = HistoricalPrice(
        stock_id=stock_id,
        date=date(2025, 1, 3),
        open=Decimal("100.0000"),
        high=Decimal("105.0000"),
        low=Decimal("95.0000"),
        close=Decimal("102.0000"),
        adj_close=None,
        volume=-5,
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    db_session.add(bad_vol)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Simulated commit failure during upsert must roll back cleanly
    def _broken_commit() -> None:
        raise SQLAlchemyError("disk I/O error")

    monkeypatch.setattr(db_session, "commit", _broken_commit)
    with pytest.raises(DatabasePersistenceError):
        upsert_historical_prices(
            db_session,
            stock,
            _sample_ohlcv_df(["2025-01-06"], [1710.0]),
        )
    monkeypatch.undo()

    # Uncommitted row must not exist, while earlier row remains intact
    assert [r.date for r in get_historical_prices(db_session, stock_id)] == [date(2025, 1, 2)]

    # Deleting stock via ORM cascades to historical_prices
    db_session.delete(stock)
    db_session.commit()
    assert db_session.scalar(select(Stock).where(Stock.id == stock_id)) is None
    assert (
        db_session.scalar(select(HistoricalPrice).where(HistoricalPrice.stock_id == stock_id))
        is None
    )

    # SQLite DB-level DELETE CASCADE also deletes historical_prices without ORM cascade
    stock2, _ = get_or_create_stock(db_session, "ICICIBANK.NS")
    upsert_historical_prices(db_session, stock2, _sample_ohlcv_df(["2025-01-02"], [1280.0]))
    stock2_id = stock2.id
    db_session.execute(delete(Stock).where(Stock.id == stock2_id))
    db_session.commit()
    assert (
        db_session.scalar(select(HistoricalPrice).where(HistoricalPrice.stock_id == stock2_id))
        is None
    )
