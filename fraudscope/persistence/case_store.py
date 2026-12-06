"""DuckDB relational case store for structured alerts, telemetry, and splits."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from fraudscope.config import CASE_DB_PATH


class CaseStore:
    """Local on-premises DuckDB relational store (<5 ms indexed reads)."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or CASE_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path))

    def save_dataframe(self, table_name: str, df: pd.DataFrame) -> int:
        """Persist a DataFrame as a DuckDB table (replacing existing)."""
        with self._connect() as conn:
            conn.register("_tmp_df", df)
            conn.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM _tmp_df")
            count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        return int(count)

    def query_dataframe(self, sql: str) -> pd.DataFrame:
        """Execute a read-only SQL query and return a pandas DataFrame."""
        with self._connect() as conn:
            return conn.execute(sql).df()

    def get_case_by_id(self, case_id: str, table_name: str = "synthetic_cases") -> dict | None:
        """Fetch a single case record by case_id."""
        with self._connect() as conn:
            df = conn.execute(
                f"SELECT * FROM {table_name} WHERE case_id = ?", [case_id]
            ).df()
        if df.empty:
            return None
        return df.iloc[0].to_dict()

    def list_tables(self) -> list[str]:
        """List all tables in the DuckDB case store."""
        with self._connect() as conn:
            rows = conn.execute("SHOW TABLES").fetchall()
        return [r[0] for r in rows]
