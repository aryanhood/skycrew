"""SQLite persistence for SkyCrew missions, sites, and tamper-evident SHA-256 audit ledger."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from skycrew.models import GeofencePolygon
from skycrew.sites.presets import SitePreset, build_default_sites

GENESIS_HASH = "0" * 64


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _compute_entry_hash(
    prev_hash: str,
    timestamp: str,
    event_type: str,
    mission_id: str | None,
    actor: str,
    detail_json: str,
) -> str:
    material = f"{prev_hash}|{timestamp}|{event_type}|{mission_id or ''}|{actor}|{detail_json}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class SkyCrewStore:
    """Thread-safe SQLite store for sites, missions, and hash-chained audit logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_default_sites()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sites (
                    site_id TEXT PRIMARY KEY,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS missions (
                    mission_id TEXT PRIMARY KEY,
                    site_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_checkpoints (
                    mission_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_ledger (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    mission_id TEXT,
                    actor TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL UNIQUE,
                    entry_hash TEXT NOT NULL
                )
                """
            )
            # Safe migration for existing tables created before UNIQUE(prev_hash)
            self._conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_audit_ledger_prev_hash
                ON audit_ledger(prev_hash)
                """
            )
            self._conn.commit()

    def _seed_default_sites(self) -> None:
        with self._lock:
            count = self._conn.execute("SELECT COUNT(*) FROM sites").fetchone()[0]
            if count > 0:
                return
            now = _utc_now_iso()
            for site in build_default_sites():
                self._conn.execute(
                    """
                    INSERT INTO sites (site_id, is_active, payload_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        site.site_id,
                        1 if site.is_active else 0,
                        site.model_dump_json(),
                        now,
                    ),
                )
            self._conn.commit()

    # ── Sites ──────────────────────────────────────────────────────────────

    def list_sites(self) -> list[SitePreset]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT is_active, payload_json FROM sites ORDER BY is_active DESC, site_id ASC"
            ).fetchall()
        sites: list[SitePreset] = []
        for row in rows:
            site = SitePreset.model_validate_json(row["payload_json"])
            site.is_active = bool(row["is_active"])
            sites.append(site)
        return sites

    def get_site(self, site_id: str) -> SitePreset | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT is_active, payload_json FROM sites WHERE site_id = ?",
                (site_id,),
            ).fetchone()
        if row is None:
            return None
        site = SitePreset.model_validate_json(row["payload_json"])
        site.is_active = bool(row["is_active"])
        return site

    def get_active_site(self) -> SitePreset:
        with self._lock:
            row = self._conn.execute(
                "SELECT is_active, payload_json FROM sites WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if row is None:
                row = self._conn.execute(
                    "SELECT is_active, payload_json FROM sites ORDER BY site_id ASC LIMIT 1"
                ).fetchone()
        if row is None:
            default_sites = build_default_sites()
            return default_sites[0]
        site = SitePreset.model_validate_json(row["payload_json"])
        site.is_active = bool(row["is_active"])
        return site

    def save_site(self, site: SitePreset) -> SitePreset:
        now = _utc_now_iso()
        with self._lock:
            if site.is_active:
                self._conn.execute("UPDATE sites SET is_active = 0")
            else:
                existing = self._conn.execute(
                    "SELECT is_active FROM sites WHERE site_id = ?",
                    (site.site_id,),
                ).fetchone()
                if existing is not None:
                    site.is_active = bool(existing["is_active"])
            self._conn.execute(
                """
                INSERT INTO sites (site_id, is_active, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(site_id) DO UPDATE SET
                    is_active = excluded.is_active,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (site.site_id, 1 if site.is_active else 0, site.model_dump_json(), now),
            )
            self._conn.commit()
        return site

    def activate_site(self, site_id: str) -> SitePreset:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM sites WHERE site_id = ?",
                (site_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Site '{site_id}' not found.")
            now = _utc_now_iso()
            self._conn.execute("UPDATE sites SET is_active = 0")
            site = SitePreset.model_validate_json(row["payload_json"])
            site.is_active = True
            self._conn.execute(
                """
                UPDATE sites SET is_active = 1, payload_json = ?, updated_at = ?
                WHERE site_id = ?
                """,
                (site.model_dump_json(), now, site_id),
            )
            self._conn.commit()
        return site

    def add_nfz(self, site_id: str, nfz: GeofencePolygon) -> SitePreset:
        with self._lock:
            site = self.get_site(site_id)
            if site is None:
                raise KeyError(f"Site '{site_id}' not found.")
            remaining = [z for z in site.airspace.no_fly_zones if z.name != nfz.name]
            remaining.append(nfz)
            site.airspace.no_fly_zones = remaining
            return self.save_site(site)

    def remove_nfz(self, site_id: str, nfz_name: str) -> SitePreset:
        with self._lock:
            site = self.get_site(site_id)
            if site is None:
                raise KeyError(f"Site '{site_id}' not found.")
            filtered = [z for z in site.airspace.no_fly_zones if z.name != nfz_name]
            if len(filtered) == len(site.airspace.no_fly_zones):
                raise KeyError(f"NFZ '{nfz_name}' not found on site '{site_id}'.")
            site.airspace.no_fly_zones = filtered
            return self.save_site(site)

    # ── Missions ───────────────────────────────────────────────────────────

    def upsert_mission(self, record: dict[str, Any], site_id: str | None = None) -> None:
        resolved_site_id = str(site_id or record.get("site_id") or "px4_sitl_yard")
        payload = dict(record)
        payload.setdefault("site_id", resolved_site_id)
        now = _utc_now_iso()
        created_at = str(payload.get("created_at") or now)
        updated_at = str(payload.get("updated_at") or now)
        status = str(payload.get("status") or "UNKNOWN")
        mission_id = str(payload["mission_id"])

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO missions (mission_id, site_id, status, created_at, updated_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(mission_id) DO UPDATE SET
                    site_id = excluded.site_id,
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (
                    mission_id,
                    resolved_site_id,
                    status,
                    created_at,
                    updated_at,
                    json.dumps(payload, ensure_ascii=True),
                ),
            )
            self._conn.commit()

    def get_mission(self, mission_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM missions WHERE mission_id = ?",
                (mission_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["payload_json"])

    def list_missions(self, limit: int = 50, site_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if site_id:
                rows = self._conn.execute(
                    """
                    SELECT payload_json FROM missions
                    WHERE site_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (site_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT payload_json FROM missions
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    # ── HITL Paused Mission State ──────────────────────────────────────────

    def save_hitl_state(self, mission_id: str, state: dict[str, Any]) -> None:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO hitl_checkpoints (mission_id, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(mission_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (mission_id, json.dumps(state, ensure_ascii=True), now),
            )
            self._conn.commit()

    def get_hitl_state(self, mission_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM hitl_checkpoints WHERE mission_id = ?",
                (mission_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["payload_json"])

    def delete_hitl_state(self, mission_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM hitl_checkpoints WHERE mission_id = ?",
                (mission_id,),
            )
            self._conn.commit()

    # ── Tamper-Evident Audit Ledger ────────────────────────────────────────

    def append_audit(
        self,
        event_type: str,
        *,
        mission_id: str | None = None,
        actor: str = "system",
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        timestamp = _utc_now_iso()
        detail_json = _canonical_json(detail or {})
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                last = self._conn.execute(
                    "SELECT entry_hash FROM audit_ledger ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                prev_hash = str(last["entry_hash"]) if last is not None else GENESIS_HASH
                entry_hash = _compute_entry_hash(
                    prev_hash,
                    timestamp,
                    event_type,
                    mission_id,
                    actor,
                    detail_json,
                )
                cursor = self._conn.execute(
                    """
                    INSERT INTO audit_ledger (timestamp, event_type, mission_id, actor, detail_json, prev_hash, entry_hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        timestamp,
                        event_type,
                        mission_id,
                        actor,
                        detail_json,
                        prev_hash,
                        entry_hash,
                    ),
                )
                self._conn.execute("COMMIT")
                seq = int(cursor.lastrowid or 0)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
        return {
            "seq": seq,
            "timestamp": timestamp,
            "event_type": event_type,
            "mission_id": mission_id,
            "actor": actor,
            "detail": detail or {},
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
        }

    def list_audit_ledger(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT seq, timestamp, event_type, mission_id, actor, detail_json, prev_hash, entry_hash
                FROM audit_ledger
                ORDER BY seq DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "seq": int(row["seq"]),
                "timestamp": row["timestamp"],
                "event_type": row["event_type"],
                "mission_id": row["mission_id"],
                "actor": row["actor"],
                "detail": json.loads(row["detail_json"]),
                "prev_hash": row["prev_hash"],
                "entry_hash": row["entry_hash"],
            }
            for row in rows
        ]

    def verify_audit_chain(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT seq, timestamp, event_type, mission_id, actor, detail_json, prev_hash, entry_hash
                FROM audit_ledger
                ORDER BY seq ASC
                """
            ).fetchall()

        expected_prev = GENESIS_HASH
        head_hash = GENESIS_HASH
        for row in rows:
            seq = int(row["seq"])
            if row["prev_hash"] != expected_prev:
                return {
                    "valid": False,
                    "checked_entries": len(rows),
                    "head_hash": head_hash,
                    "broken_seq": seq,
                    "reason": "prev_hash mismatch",
                }
            recomputed = _compute_entry_hash(
                row["prev_hash"],
                row["timestamp"],
                row["event_type"],
                row["mission_id"],
                row["actor"],
                row["detail_json"],
            )
            if row["entry_hash"] != recomputed:
                return {
                    "valid": False,
                    "checked_entries": len(rows),
                    "head_hash": head_hash,
                    "broken_seq": seq,
                    "reason": "entry_hash mismatch",
                }
            expected_prev = row["entry_hash"]
            head_hash = row["entry_hash"]

        return {
            "valid": True,
            "checked_entries": len(rows),
            "head_hash": head_hash,
            "broken_seq": None,
            "reason": "OK",
        }
