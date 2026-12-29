"""PostgreSQL connection pool and plain-SQL migration runner."""

from pathlib import Path
from pgvector.psycopg import register_vector
import psycopg
from psycopg_pool import ConnectionPool

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


def _configure_connection(conn: psycopg.Connection) -> None:
    """Register pgvector type adapters on pooled connections when extension exists."""
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # Happens only on the very first run before 001_init.sql creates the vector extension.
        conn.rollback()


def create_pool(database_url: str, min_size: int = 1, max_size: int = 8) -> ConnectionPool:
    """Create a psycopg3 connection pool with pgvector registered."""
    return ConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        configure=_configure_connection,
        check=ConnectionPool.check_connection,
        open=True,
    )


def run_migrations(database_url: str, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply numbered SQL migrations in order, tracking applied filenames."""
    applied: list[str] = []
    with psycopg.connect(database_url, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    filename TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                """
            )
            cur.execute("SELECT filename FROM schema_migrations;")
            already_applied = {row[0] for row in cur.fetchall()}

            for sql_file in sorted(migrations_dir.glob("*.sql")):
                if sql_file.name in already_applied:
                    continue
                sql = sql_file.read_text(encoding="utf-8")
                cur.execute(sql)
                cur.execute(
                    "INSERT INTO schema_migrations (filename) VALUES (%s);",
                    (sql_file.name,),
                )
                applied.append(sql_file.name)
        conn.commit()
    return applied
