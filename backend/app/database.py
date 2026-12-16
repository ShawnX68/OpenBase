from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiosqlite
import numpy as np


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS cameras (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT 'Eufy Camera',
    source_type TEXT NOT NULL DEFAULT 'rtsp',
    rtsp_url TEXT NOT NULL DEFAULT '',
    eufy_serial TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    record_24_7 INTEGER NOT NULL DEFAULT 0,
    ai_enabled INTEGER NOT NULL DEFAULT 1,
    face_recognition INTEGER NOT NULL DEFAULT 1,
    ptz_capable INTEGER NOT NULL DEFAULT 0,
    clip_seconds INTEGER NOT NULL DEFAULT 30,
    notify_on TEXT NOT NULL DEFAULT '["ring","person","package","vehicle","pet"]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS faces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    avatar_file TEXT,
    created_at TEXT NOT NULL,
    last_seen_at TEXT
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    id TEXT PRIMARY KEY,
    face_id TEXT NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL,
    dim INTEGER NOT NULL,
    image_file TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    labels TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 0.0,
    face_id TEXT REFERENCES faces(id) ON DELETE SET NULL,
    face_name TEXT,
    face_similarity REAL,
    summary TEXT NOT NULL DEFAULT '',
    snapshot_file TEXT,
    clip_file TEXT,
    duration_seconds REAL,
    source TEXT NOT NULL DEFAULT 'rtsp_ai',
    is_false_positive INTEGER NOT NULL DEFAULT 0,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_created_at ON events(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_camera_created ON events(camera_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_face_id ON events(face_id);

CREATE TABLE IF NOT EXISTS recordings (
    id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    file_path TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    duration_seconds REAL,
    started_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_recordings_started ON recordings(started_at ASC);
CREATE INDEX IF NOT EXISTS idx_recordings_camera ON recordings(camera_id, started_at DESC);

CREATE TABLE IF NOT EXISTS kv_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: Optional[aiosqlite.Connection] = None

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(SCHEMA_SQL)
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    # ------------------------------------------------------------------
    # Key-value runtime settings
    # ------------------------------------------------------------------
    async def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        cur = await self.conn.execute("SELECT value FROM kv_settings WHERE key = ?", (key,))
        row = await cur.fetchone()
        return row["value"] if row else default

    async def set_setting(self, key: str, value: str) -> None:
        await self.conn.execute(
            "INSERT INTO kv_settings(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        await self.conn.commit()

    async def get_all_settings(self) -> Dict[str, str]:
        cur = await self.conn.execute("SELECT key, value FROM kv_settings")
        rows = await cur.fetchall()
        return {r["key"]: r["value"] for r in rows}

    # ------------------------------------------------------------------
    # Cameras
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_camera(row: aiosqlite.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "model": row["model"],
            "source_type": row["source_type"],
            "rtsp_url": row["rtsp_url"],
            "eufy_serial": row["eufy_serial"],
            "enabled": bool(row["enabled"]),
            "record_24_7": bool(row["record_24_7"]),
            "ai_enabled": bool(row["ai_enabled"]),
            "face_recognition": bool(row["face_recognition"]),
            "ptz_capable": bool(row["ptz_capable"]),
            "clip_seconds": int(row["clip_seconds"]),
            "notify_on": json.loads(row["notify_on"] or "[]"),
            "created_at": row["created_at"],
        }

    async def list_cameras(self) -> List[Dict[str, Any]]:
        cur = await self.conn.execute("SELECT * FROM cameras ORDER BY created_at ASC, id ASC")
        return [self._row_to_camera(r) for r in await cur.fetchall()]

    async def get_camera(self, camera_id: str) -> Optional[Dict[str, Any]]:
        cur = await self.conn.execute("SELECT * FROM cameras WHERE id = ?", (camera_id,))
        row = await cur.fetchone()
        return self._row_to_camera(row) if row else None

    async def get_camera_by_serial(self, serial: str) -> Optional[Dict[str, Any]]:
        if not serial:
            return None
        cur = await self.conn.execute("SELECT * FROM cameras WHERE eufy_serial = ?", (serial,))
        row = await cur.fetchone()
        return self._row_to_camera(row) if row else None

    async def upsert_camera(self, cam: Dict[str, Any]) -> Dict[str, Any]:
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO cameras (
                id, name, model, source_type, rtsp_url, eufy_serial,
                enabled, record_24_7, ai_enabled, face_recognition,
                ptz_capable, clip_seconds, notify_on, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                model = excluded.model,
                source_type = excluded.source_type,
                rtsp_url = excluded.rtsp_url,
                eufy_serial = excluded.eufy_serial,
                enabled = excluded.enabled,
                record_24_7 = excluded.record_24_7,
                ai_enabled = excluded.ai_enabled,
                face_recognition = excluded.face_recognition,
                ptz_capable = excluded.ptz_capable,
                clip_seconds = excluded.clip_seconds,
                notify_on = excluded.notify_on
            """,
            (
                cam["id"],
                cam["name"],
                cam.get("model", "Eufy Camera"),
                cam.get("source_type", "rtsp"),
                cam.get("rtsp_url", ""),
                cam.get("eufy_serial", ""),
                int(cam.get("enabled", True)),
                int(cam.get("record_24_7", False)),
                int(cam.get("ai_enabled", True)),
                int(cam.get("face_recognition", True)),
                int(cam.get("ptz_capable", False)),
                int(cam.get("clip_seconds", 30)),
                json.dumps(cam.get("notify_on", ["ring", "person", "package", "vehicle", "pet"])),
                cam.get("created_at", now),
            ),
        )
        await self.conn.commit()
        res = await self.get_camera(cam["id"])
        assert res is not None
        return res

    async def delete_camera(self, camera_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM cameras WHERE id = ?", (camera_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_event(row: aiosqlite.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "camera_id": row["camera_id"],
            "event_type": row["event_type"],
            "labels": json.loads(row["labels"] or "[]"),
            "confidence": float(row["confidence"]),
            "face_id": row["face_id"],
            "face_name": row["face_name"],
            "face_similarity": row["face_similarity"],
            "summary": row["summary"],
            "snapshot_file": row["snapshot_file"],
            "clip_file": row["clip_file"],
            "duration_seconds": row["duration_seconds"],
            "source": row["source"],
            "is_false_positive": bool(row["is_false_positive"]),
            "metadata": json.loads(row["metadata"] or "{}"),
            "created_at": row["created_at"],
        }

    async def create_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        event_id = event.get("id") or uuid.uuid4().hex[:16]
        created_at = event.get("created_at") or utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO events (
                id, camera_id, event_type, labels, confidence,
                face_id, face_name, face_similarity, summary,
                snapshot_file, clip_file, duration_seconds, source,
                is_false_positive, metadata, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                event["camera_id"],
                event["event_type"],
                json.dumps(event.get("labels", [])),
                float(event.get("confidence", 0.0)),
                event.get("face_id"),
                event.get("face_name"),
                event.get("face_similarity"),
                event.get("summary", ""),
                event.get("snapshot_file"),
                event.get("clip_file"),
                event.get("duration_seconds"),
                event.get("source", "rtsp_ai"),
                int(event.get("is_false_positive", False)),
                json.dumps(event.get("metadata", {})),
                created_at,
            ),
        )
        if event.get("face_id"):
            await self.conn.execute(
                "UPDATE faces SET last_seen_at = ? WHERE id = ?",
                (created_at, event["face_id"]),
            )
        await self.conn.commit()
        res = await self.get_event(event_id)
        assert res is not None
        return res

    async def update_event(self, event_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        allowed = {
            "clip_file",
            "snapshot_file",
            "duration_seconds",
            "is_false_positive",
            "face_id",
            "face_name",
            "face_similarity",
            "summary",
            "labels",
            "metadata",
        }
        updates = []
        values = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k in ("labels", "metadata"):
                v = json.dumps(v)
            elif k == "is_false_positive":
                v = int(bool(v))
            updates.append(f"{k} = ?")
            values.append(v)
        if not updates:
            return await self.get_event(event_id)
        values.append(event_id)
        await self.conn.execute(f"UPDATE events SET {', '.join(updates)} WHERE id = ?", values)
        await self.conn.commit()
        return await self.get_event(event_id)

    async def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        cur = await self.conn.execute("SELECT * FROM events WHERE id = ?", (event_id,))
        row = await cur.fetchone()
        return self._row_to_event(row) if row else None

    async def list_events(
        self,
        camera_id: Optional[str] = None,
        event_type: Optional[str] = None,
        face_id: Optional[str] = None,
        include_false_positives: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if camera_id:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        if event_type:
            clauses.append("(event_type = ? OR labels LIKE ?)")
            params.extend([event_type, f'%"{event_type}"%'])
        if face_id:
            clauses.append("face_id = ?")
            params.append(face_id)
        if not include_false_positives:
            clauses.append("is_false_positive = 0")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM events {where} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        cur = await self.conn.execute(sql, params)
        return [self._row_to_event(r) for r in await cur.fetchall()]

    async def count_events_since(self, since_iso: str) -> int:
        cur = await self.conn.execute(
            "SELECT COUNT(*) AS c FROM events WHERE created_at >= ? AND is_false_positive = 0",
            (since_iso,),
        )
        row = await cur.fetchone()
        return int(row["c"]) if row else 0

    async def delete_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        ev = await self.get_event(event_id)
        if not ev:
            return None
        await self.conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
        await self.conn.commit()
        return ev

    # ------------------------------------------------------------------
    # Familiar Faces & Embeddings
    # ------------------------------------------------------------------
    async def create_face(self, name: str, notes: str = "", avatar_file: Optional[str] = None) -> Dict[str, Any]:
        face_id = uuid.uuid4().hex[:12]
        now = utc_now_iso()
        await self.conn.execute(
            "INSERT INTO faces(id, name, notes, avatar_file, created_at) VALUES(?, ?, ?, ?, ?)",
            (face_id, name.strip(), notes.strip(), avatar_file, now),
        )
        await self.conn.commit()
        res = await self.get_face(face_id)
        assert res is not None
        return res

    async def get_face(self, face_id: str) -> Optional[Dict[str, Any]]:
        cur = await self.conn.execute(
            """
            SELECT f.*, COUNT(e.id) AS sample_count
            FROM faces f
            LEFT JOIN face_embeddings e ON e.face_id = f.id
            WHERE f.id = ?
            GROUP BY f.id
            """,
            (face_id,),
        )
        row = await cur.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "notes": row["notes"],
            "avatar_file": row["avatar_file"],
            "sample_count": int(row["sample_count"]),
            "created_at": row["created_at"],
            "last_seen_at": row["last_seen_at"],
        }

    async def list_faces(self) -> List[Dict[str, Any]]:
        cur = await self.conn.execute(
            """
            SELECT f.*, COUNT(e.id) AS sample_count
            FROM faces f
            LEFT JOIN face_embeddings e ON e.face_id = f.id
            GROUP BY f.id
            ORDER BY f.name COLLATE NOCASE ASC
            """
        )
        return [
            {
                "id": r["id"],
                "name": r["name"],
                "notes": r["notes"],
                "avatar_file": r["avatar_file"],
                "sample_count": int(r["sample_count"]),
                "created_at": r["created_at"],
                "last_seen_at": r["last_seen_at"],
            }
            for r in await cur.fetchall()
        ]

    async def rename_face(self, face_id: str, name: str, notes: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if notes is not None:
            await self.conn.execute(
                "UPDATE faces SET name = ?, notes = ? WHERE id = ?",
                (name.strip(), notes.strip(), face_id),
            )
        else:
            await self.conn.execute("UPDATE faces SET name = ? WHERE id = ?", (name.strip(), face_id))
        await self.conn.execute("UPDATE events SET face_name = ? WHERE face_id = ?", (name.strip(), face_id))
        await self.conn.commit()
        return await self.get_face(face_id)

    async def delete_face(self, face_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM faces WHERE id = ?", (face_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    async def add_face_embedding(
        self,
        face_id: str,
        embedding: np.ndarray,
        image_file: Optional[str] = None,
    ) -> str:
        emb_id = uuid.uuid4().hex[:14]
        vec = np.asarray(embedding, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        await self.conn.execute(
            """
            INSERT INTO face_embeddings(id, face_id, embedding, dim, image_file, created_at)
            VALUES(?, ?, ?, ?, ?, ?)
            """,
            (emb_id, face_id, vec.tobytes(), int(vec.shape[0]), image_file, utc_now_iso()),
        )
        if image_file:
            await self.conn.execute(
                "UPDATE faces SET avatar_file = COALESCE(avatar_file, ?) WHERE id = ?",
                (image_file, face_id),
            )
        await self.conn.commit()
        return emb_id

    async def load_all_face_embeddings(self) -> List[Tuple[str, str, np.ndarray]]:
        """Returns list of (face_id, face_name, unit_vector)."""
        cur = await self.conn.execute(
            """
            SELECT e.face_id, f.name, e.embedding, e.dim
            FROM face_embeddings e
            JOIN faces f ON f.id = e.face_id
            """
        )
        results: List[Tuple[str, str, np.ndarray]] = []
        for r in await cur.fetchall():
            arr = np.frombuffer(r["embedding"], dtype=np.float32)
            if arr.shape[0] == int(r["dim"]):
                results.append((r["face_id"], r["name"], arr.copy()))
        return results

    # ------------------------------------------------------------------
    # Recordings index
    # ------------------------------------------------------------------
    async def register_recording(
        self,
        camera_id: str,
        kind: str,
        file_path: str,
        size_bytes: int,
        started_at: Optional[str] = None,
        duration_seconds: Optional[float] = None,
    ) -> str:
        rec_id = uuid.uuid4().hex[:16]
        started = started_at or utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO recordings(id, camera_id, kind, file_path, size_bytes, duration_seconds, started_at)
            VALUES(?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_path) DO UPDATE SET
                size_bytes = excluded.size_bytes,
                duration_seconds = COALESCE(excluded.duration_seconds, recordings.duration_seconds)
            """,
            (rec_id, camera_id, kind, file_path, size_bytes, duration_seconds, started),
        )
        await self.conn.commit()
        return rec_id

    async def list_recordings(
        self,
        camera_id: Optional[str] = None,
        kind: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if camera_id:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM recordings {where} ORDER BY started_at DESC LIMIT ?"
        params.append(limit)
        cur = await self.conn.execute(sql, params)
        return [dict(r) for r in await cur.fetchall()]

    async def delete_recording_by_path(self, file_path: str) -> None:
        await self.conn.execute("DELETE FROM recordings WHERE file_path = ?", (file_path,))
        await self.conn.commit()
