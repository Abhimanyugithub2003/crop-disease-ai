"""Prediction history persistence: uses MongoDB when MONGO_URI is configured and
reachable, with automatic SQLite fallback for zero-setup local execution."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DEFAULT_SQLITE_PATH = os.path.join(_ROOT, "data", "history.db")


class HistoryStore:
    """Stores and aggregates crop disease predictions."""

    def __init__(self, sqlite_path: str | None = None, mongo_uri: str | None = None):
        self.backend = "sqlite"
        self._mongo_col = None
        self._sqlite_path = sqlite_path or os.environ.get("CROP_DB_PATH", DEFAULT_SQLITE_PATH)

        uri = mongo_uri or os.environ.get("MONGO_URI")
        if uri:
            try:
                from pymongo import MongoClient
                client = MongoClient(uri, serverSelectionTimeoutMS=2000)
                client.admin.command("ping")
                db = client[os.environ.get("MONGO_DB", "crop_disease_ai")]
                self._mongo_col = db["predictions"]
                self.backend = "mongodb"
                return
            except Exception:
                self._mongo_col = None

        os.makedirs(os.path.dirname(self._sqlite_path) or ".", exist_ok=True)
        with closing(self._conn()) as con, con:
            con.execute(
                """CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    filename TEXT,
                    crop TEXT,
                    disease_key TEXT,
                    disease_name TEXT,
                    confidence REAL,
                    severity_pct REAL,
                    severity_level TEXT,
                    weather_risk_level TEXT,
                    language TEXT,
                    payload_json TEXT
                )"""
            )

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self._sqlite_path)
        con.row_factory = sqlite3.Row
        return con

    def save(self, record: dict) -> dict:
        """Persist a prediction summary record and return it with timestamp."""
        item = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "filename": record.get("filename", "upload.jpg"),
            "crop": record.get("crop", "Unknown"),
            "disease_key": record.get("class", "_default"),
            "disease_name": record.get("disease_name", "Unconfirmed"),
            "confidence": record.get("confidence"),
            "severity_pct": record.get("severity_pct", 0.0),
            "severity_level": record.get("severity_level", "Low"),
            "weather_risk_level": record.get("weather_risk_level"),
            "language": record.get("language", "en"),
        }
        if self.backend == "mongodb" and self._mongo_col is not None:
            doc = dict(item)
            res = self._mongo_col.insert_one(doc)
            item["id"] = str(res.inserted_id)
            return item

        with closing(self._conn()) as con, con:
            cur = con.execute(
                """INSERT INTO predictions
                   (created_at, filename, crop, disease_key, disease_name, confidence,
                    severity_pct, severity_level, weather_risk_level, language, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    item["created_at"],
                    item["filename"],
                    item["crop"],
                    item["disease_key"],
                    item["disease_name"],
                    item["confidence"],
                    item["severity_pct"],
                    item["severity_level"],
                    item["weather_risk_level"],
                    item["language"],
                    json.dumps(item),
                ),
            )
            item["id"] = cur.lastrowid
        return item

    def list_recent(self, limit: int = 50) -> list[dict]:
        """Return most recent predictions, newest first."""
        if self.backend == "mongodb" and self._mongo_col is not None:
            rows = list(self._mongo_col.find({}, {"_id": 0}).sort("created_at", -1).limit(limit))
            return rows

        with closing(self._conn()) as con:
            rows = con.execute(
                """SELECT id, created_at, filename, crop, disease_key, disease_name,
                          confidence, severity_pct, severity_level, weather_risk_level, language
                   FROM predictions ORDER BY id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        """Compute aggregate dashboard statistics across stored predictions."""
        rows = self.list_recent(limit=500)
        total = len(rows)
        if total == 0:
            return {"total_scans": 0, "avg_severity_pct": 0.0, "by_disease": {}, "by_severity": {"Low": 0, "Moderate": 0, "High": 0}}

        by_disease: dict[str, int] = {}
        by_severity = {"Low": 0, "Moderate": 0, "High": 0}
        sev_sum = 0.0
        for r in rows:
            name = r.get("disease_name") or "Unknown"
            by_disease[name] = by_disease.get(name, 0) + 1
            lvl = r.get("severity_level") or "Low"
            by_severity[lvl] = by_severity.get(lvl, 0) + 1
            sev_sum += float(r.get("severity_pct") or 0.0)

        return {
            "total_scans": total,
            "avg_severity_pct": round(sev_sum / total, 2),
            "by_disease": by_disease,
            "by_severity": by_severity,
        }

    def clear(self) -> None:
        """Delete all stored prediction records."""
        if self.backend == "mongodb" and self._mongo_col is not None:
            self._mongo_col.delete_many({})
            return
        with closing(self._conn()) as con, con:
            con.execute("DELETE FROM predictions")
