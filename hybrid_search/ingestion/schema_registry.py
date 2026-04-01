"""Schema registry — discovers DB schema for NL-to-SQL translation."""
from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ColumnInfo:
    name: str
    data_type: str
    nullable: bool = True
    is_primary_key: bool = False
    is_foreign_key: bool = False
    references: str | None = None


@dataclass
class TableInfo:
    name: str
    columns: list[ColumnInfo] = field(default_factory=list)
    row_count_estimate: int = 0
    sample_values: dict[str, list[Any]] = field(default_factory=dict)

    def render_for_prompt(self) -> str:
        lines = [f"Table: {self.name}  (~{self.row_count_estimate:,} rows)"]
        for col in self.columns:
            flags = []
            if col.is_primary_key: flags.append("PK")
            if col.is_foreign_key: flags.append(f"FK→{col.references}")
            if not col.nullable:   flags.append("NOT NULL")
            flag_str = f"  [{', '.join(flags)}]" if flags else ""
            samples = self.sample_values.get(col.name, [])
            sample_str = f"  e.g. {samples[:3]}" if samples else ""
            lines.append(f"  {col.name}  {col.data_type}{flag_str}{sample_str}")
        return "\n".join(lines)


class SchemaRegistry:
    def __init__(self) -> None:
        self._tables: dict[str, TableInfo] = {}
        self._loaded = False

    @property
    def tables(self) -> dict[str, TableInfo]:
        return self._tables

    @property
    def table_names(self) -> list[str]:
        return list(self._tables.keys())

    def is_loaded(self) -> bool:
        return self._loaded and bool(self._tables)

    def render_for_prompt(self, max_tables: int = 30) -> str:
        return "\n\n".join(
            t.render_for_prompt()
            for t in list(self._tables.values())[:max_tables]
        )

    async def load_sqlite(self, db_path: str | Path) -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_sqlite_sync, str(db_path))
        self._loaded = True

    def _load_sqlite_sync(self, db_path: str) -> None:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        table_names = [r[0] for r in cur.fetchall()]

        for tname in table_names:
            cols: list[ColumnInfo] = []
            cur.execute(f"PRAGMA table_info([{tname}])")
            for row in cur.fetchall():
                cols.append(ColumnInfo(
                    name=row["name"],
                    data_type=row["type"] or "TEXT",
                    nullable=not row["notnull"],
                    is_primary_key=bool(row["pk"]),
                ))

            cur.execute(f"PRAGMA foreign_key_list([{tname}])")
            fk_map = {r["from"]: f"{r['table']}.{r['to']}" for r in cur.fetchall()}
            for col in cols:
                if col.name in fk_map:
                    col.is_foreign_key = True
                    col.references = fk_map[col.name]

            try:
                cur.execute(f"SELECT COUNT(*) FROM [{tname}]")
                row_count = cur.fetchone()[0]
            except Exception:
                row_count = 0

            sample_values: dict[str, list] = {}
            try:
                cur.execute(f"SELECT * FROM [{tname}] LIMIT 3")
                rows = cur.fetchall()
                if rows:
                    for col in cols:
                        sample_values[col.name] = [
                            r[col.name] for r in rows if r[col.name] is not None
                        ][:3]
            except Exception:
                pass

            self._tables[tname] = TableInfo(
                name=tname,
                columns=cols,
                row_count_estimate=row_count,
                sample_values=sample_values,
            )
        conn.close()

    async def load_postgres(self, db_url: str) -> None:
        import asyncpg
        conn = await asyncpg.connect(db_url)
        try:
            table_rows = await conn.fetch("""
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
                ORDER BY table_name
            """)
            for tr in table_rows:
                tname = tr["table_name"]
                col_rows = await conn.fetch("""
                    SELECT c.column_name, c.data_type, c.is_nullable,
                           CASE WHEN pk.column_name IS NOT NULL THEN true ELSE false END AS is_pk
                    FROM information_schema.columns c
                    LEFT JOIN (
                        SELECT ku.column_name FROM information_schema.table_constraints tc
                        JOIN information_schema.key_column_usage ku ON tc.constraint_name = ku.constraint_name
                        WHERE tc.constraint_type = 'PRIMARY KEY' AND tc.table_name = $1
                    ) pk ON pk.column_name = c.column_name
                    WHERE c.table_name = $1 AND c.table_schema = 'public'
                    ORDER BY c.ordinal_position
                """, tname)
                fk_rows = await conn.fetch("""
                    SELECT kcu.column_name, ccu.table_name ref_table, ccu.column_name ref_col
                    FROM information_schema.table_constraints tc
                    JOIN information_schema.key_column_usage kcu ON tc.constraint_name = kcu.constraint_name
                    JOIN information_schema.constraint_column_usage ccu ON ccu.constraint_name = tc.constraint_name
                    WHERE tc.constraint_type = 'FOREIGN KEY' AND tc.table_name = $1
                """, tname)
                fk_map = {r["column_name"]: f"{r['ref_table']}.{r['ref_col']}" for r in fk_rows}
                cols = [
                    ColumnInfo(
                        name=r["column_name"],
                        data_type=r["data_type"],
                        nullable=(r["is_nullable"] == "YES"),
                        is_primary_key=r["is_pk"],
                        is_foreign_key=r["column_name"] in fk_map,
                        references=fk_map.get(r["column_name"]),
                    )
                    for r in col_rows
                ]
                count_row = await conn.fetchrow(
                    "SELECT reltuples::bigint AS c FROM pg_class WHERE relname = $1", tname
                )
                row_count = int(count_row["c"]) if count_row else 0
                self._tables[tname] = TableInfo(
                    name=tname, columns=cols, row_count_estimate=row_count
                )
        finally:
            await conn.close()
        self._loaded = True
