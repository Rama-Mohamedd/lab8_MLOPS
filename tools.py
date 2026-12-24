import sqlite3
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).with_name("Chinook.db")
MAX_ROWS = 20


def connect():
    # Read-only connection: SQL written by the LLM can never modify the database.
    return closing(sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True))


def get_schema() -> str:
    """Describe every table, its columns and its foreign keys."""
    lines = []
    with connect() as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for (table,) in tables:
            columns = [c[1] for c in conn.execute(f'PRAGMA table_info("{table}")')]
            lines.append(f"{table}({', '.join(columns)})")
            for fk in conn.execute(f'PRAGMA foreign_key_list("{table}")'):
                lines.append(f"  {table}.{fk[3]} -> {fk[2]}.{fk[4] or fk[3]}")
    return "\n".join(lines)


def run_query(query: str) -> str:
    """Run a query and return the rows as text. Raises sqlite3.Error if it is invalid."""
    with connect() as conn:
        cursor = conn.execute(query)
        rows = cursor.fetchmany(MAX_ROWS)
        if not rows:
            return ""
        header = " | ".join(c[0] for c in cursor.description)
    return "\n".join([header] + [" | ".join(str(v) for v in row) for row in rows])
