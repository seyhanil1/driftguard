"""Move every timestamp in the demo database so that its newest one is "now".

The demo data is generated once, while the image is built. Without this the dashboard's
"last 24 hours" window would be empty a day later.
"""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from app.db.models import Base
from app.db.types import UTCDateTime


def _timestamp_columns() -> list[tuple[str, str]]:
    return [
        (table.name, column.name)
        for table in Base.metadata.sorted_tables
        for column in table.columns
        if isinstance(column.type, UTCDateTime)
    ]


def shift_timestamps(db_path: Path, now: datetime | None = None) -> int:
    """Shift all timestamps by the same whole number of seconds; returns that offset."""
    columns = _timestamp_columns()
    with closing(sqlite3.connect(db_path, timeout=30)) as db, db:
        stored = [db.execute(f"SELECT max({c}) FROM {t}").fetchone()[0] for t, c in columns]
        newest = max((datetime.fromisoformat(v) for v in stored if v), default=None)
        if newest is None:
            return 0
        # SQLite drops the timezone; everything the API writes is UTC.
        offset = int(((now or datetime.now(UTC)) - newest.replace(tzinfo=UTC)).total_seconds())
        for table, column in columns:
            # %f has milliseconds; pad to the microseconds SQLAlchemy writes, so that string
            # comparisons against bound parameters stay correct.
            moved = f"strftime('%Y-%m-%d %H:%M:%f', {column}, ?) || '000'"
            db.execute(
                f"UPDATE {table} SET {column} = {moved}",
                (f"{offset:+d} seconds",),
            )
    return offset
