"""Append-only record store: Parquet files on disk, queried with DuckDB.

Every append writes one new file and nothing is ever edited. A stage writes its
results first and its row in `runs` last, so a crashed stage leaves no visible
results: readers only accept annotations whose run was completed.
"""

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

S, F, I, B = pa.string(), pa.float64(), pa.int64(), pa.bool_()

# Columns listed in JSON_COLUMNS hold structured values, stored as JSON text.
JSON_COLUMNS = {"settings", "prompts", "metadata", "classes", "input_runs", "mask", "stats",
                "reasons", "picture"}
SCHEMAS = {
    "recordings": {
        "recording_id": S, "file_name": S, "file_sha256": S, "source": S, "simulated": B,
        "view": S, "width": I, "height": I, "rotation_cw": I, "duration_s": F,
        "frame_count": I, "sample_fps": F, "codec": S, "device": S, "captured_at": S,
        "metadata": S,
    },
    "frames": {
        "frame_id": S, "recording_id": S, "frame_index": I, "timestamp_ns": I,
        "sampled": B, "image_path": S, "width": I, "height": I, "metadata": S,
    },
    "class_versions": {
        "class_version_id": S, "recording_id": S, "origin": S, "approved": B, "classes": S,
        "run_id": S,
    },
    "runs": {
        "run_id": S, "stage": S, "recording_id": S, "model": S, "revision": S,
        "settings": S, "prompts": S, "input_runs": S, "cache_key": S, "duration_s": F,
        "peak_vram_mb": F, "stats": S,
    },
    "annotations": {
        "annotation_id": S, "frame_id": S, "recording_id": S, "run_id": S, "kind": S,
        "parent_id": S, "class_name": S, "score": F, "x1": F, "y1": F, "x2": F, "y2": F,
        "track_id": I, "pass_name": S, "mask": S, "model": S,
    },
    "quality_checks": {
        "check_id": S, "annotation_id": S, "recording_id": S, "run_id": S, "status": S,
        "reasons": S,
    },
    "answers": {
        "answer_id": S, "recording_id": S, "question_key": S, "purpose": S, "model": S,
        "revision": S, "prompt": S, "reply": S, "picture": S, "track_id": I, "annotation_id": S,
        "duration_s": F,
    },
    "dataset_versions": {
        "dataset_version_id": S, "recording_id": S, "run_id": S, "track_run_id": S,
        "class_version_id": S, "path": S, "simulated": B, "stats": S,
    },
    "dataset_labels": {
        "dataset_version_id": S, "coco_annotation_id": I, "yolo_file": S, "yolo_line": I,
        "annotation_id": S, "frame_id": S, "run_id": S,
    },
}


def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Store:
    def __init__(self, root):
        self.root = Path(root)

    def append(self, table, rows):
        """Write rows as one new Parquet file. Missing values are stored as unknown (null)."""
        rows = list(rows)
        if not rows:
            return
        columns = {**SCHEMAS[table], "created_at": S}
        unknown = {key for row in rows for key in row} - set(columns)
        if unknown:
            raise ValueError(f"unknown columns for {table}: {sorted(unknown)}")
        now = datetime.now(UTC).isoformat()
        encoded = [
            {
                key: json.dumps(value) if key in JSON_COLUMNS and value is not None else value
                for key, value in {"created_at": now, **row}.items()
            }
            for row in rows
        ]
        folder = self.root / table
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{now.replace(':', '')}_{uuid.uuid4().hex[:8]}"
        partial = folder / f".{name}.partial"
        pq.write_table(pa.Table.from_pylist(encoded, schema=pa.schema(columns)), partial)
        os.replace(partial, folder / f"{name}.parquet")

    def query(self, sql, params=()):
        """Run SQL in which every table that has data is available by name."""
        with duckdb.connect() as db:
            kinds = {S: "VARCHAR", F: "DOUBLE", I: "BIGINT", B: "BOOLEAN"}
            for table, columns in SCHEMAS.items():
                cols = ", ".join(f"{c} {kinds[t]}" for c, t in columns.items())
                if any((self.root / table).glob("*.parquet")):
                    glob = str(self.root / table / "*.parquet").replace("'", "''")
                    # The empty table adds columns that files of an older version lack.
                    db.execute(f"CREATE TABLE new_{table} ({cols}, created_at VARCHAR)")
                    db.execute(
                        f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{glob}', "
                        f"union_by_name = true) UNION ALL BY NAME SELECT * FROM new_{table}")
                else:
                    db.execute(f"CREATE TABLE {table} ({cols}, created_at VARCHAR)")
            cursor = db.execute(sql, list(params))
            names = [d[0] for d in cursor.description]
            return [
                {
                    k: json.loads(v) if k in JSON_COLUMNS and v is not None else v
                    for k, v in zip(names, row, strict=True)
                }
                for row in cursor.fetchall()
            ]

    def rows(self, table, **equals):
        bad = set(equals) - set(SCHEMAS[table])
        if bad:
            raise ValueError(f"unknown columns for {table}: {sorted(bad)}")
        where = " AND ".join(f"{key} = ?" for key in equals) or "TRUE"
        return self.query(
            f"SELECT * FROM {table} WHERE {where} ORDER BY created_at", equals.values()
        )

    def one(self, table, **equals):
        """The newest matching row, or an error that says what was looked for."""
        found = self.rows(table, **equals)
        if not found:
            raise LookupError(f"nothing in {table} for {equals}")
        return found[-1]

    def frames(self, recording_id, sampled_only=False):
        only = "AND sampled" if sampled_only else ""
        return self.query(
            f"SELECT * FROM frames WHERE recording_id = ? {only} ORDER BY frame_index",
            [recording_id],
        )

    def annotations(self, run_id):
        """Annotations of a completed run; results of a crashed run stay invisible."""
        return self.query(
            "SELECT a.* FROM annotations a LEFT JOIN frames f USING (frame_id) "
            "WHERE a.run_id = ? AND a.run_id IN (SELECT run_id FROM runs) "
            "ORDER BY f.frame_index, a.annotation_id",
            [run_id],
        )

    def checks(self, run_id):
        """Quality records of a completed run, by annotation id."""
        return {r["annotation_id"]: r for r in self.query(
            "SELECT * FROM quality_checks WHERE run_id = ? AND run_id IN (SELECT run_id FROM runs)",
            [run_id])}

    def dataset_annotations(self, dataset_version_id):
        """The labels that a dataset version holds."""
        return self.query(
            "SELECT a.* FROM dataset_labels l JOIN annotations a USING (annotation_id) "
            "WHERE l.dataset_version_id = ? ORDER BY l.coco_annotation_id", [dataset_version_id])

    def cached_run(self, cache_key):
        found = self.rows("runs", cache_key=cache_key)
        return found[-1] if found else None

    def latest_run(self, stage, recording_id):
        found = self.rows("runs", stage=stage, recording_id=recording_id)
        return found[-1] if found else None
