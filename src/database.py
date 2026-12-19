"""
真实 SQLite 数据库持久化层 (D:\03\data\fall_monitor.db)
数据表：
  1. cameras         - 摄像头点位配置表
  2. alerts          - 疑似倒地提示与人工复核记录表
  3. detection_logs  - 每次检测流水记录表（便于审计与统计）
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional

DEFAULT_CAMERAS = [
    ("CAM-JA-01", "江岸区黎黄陂路步行街-东口3号点位", "步行街东口"),
    ("CAM-JA-02", "江岸区吉庆街游客广场-南入口1号点位", "吉庆街南口"),
    ("CAM-JA-03", "江岸区汉口江滩步道-观景台2号点位", "江滩观景台"),
    ("CAM-JA-04", "江岸区江汉路步行街-中段休憩区4号点位", "江汉路休憩区"),
]


class Database:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cameras (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT UNIQUE NOT NULL,
                    name TEXT UNIQUE NOT NULL,
                    zone TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    camera_location TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    threshold_sec REAL NOT NULL,
                    fall_count INTEGER NOT NULL,
                    inference_ms REAL NOT NULL,
                    screenshot_filename TEXT NOT NULL,
                    review_status TEXT NOT NULL DEFAULT '待人工复核',
                    reviewed_at TEXT DEFAULT NULL,
                    note TEXT NOT NULL DEFAULT '系统仅作疑似倒地提示，请值班人员人工复核后处置。'
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(timestamp DESC);

                CREATE TABLE IF NOT EXISTS detection_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    camera_location TEXT NOT NULL,
                    fall_count INTEGER NOT NULL,
                    sit_squat_count INTEGER NOT NULL,
                    stand_walk_count INTEGER NOT NULL,
                    duration_sec REAL NOT NULL,
                    alert_triggered INTEGER NOT NULL,
                    inference_ms REAL NOT NULL,
                    vlm_used INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_logs_ts ON detection_logs(id DESC);
                """
            )
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for code, name, zone in DEFAULT_CAMERAS:
                conn.execute(
                    "INSERT OR IGNORE INTO cameras (code, name, zone, created_at) VALUES (?, ?, ?, ?)",
                    (code, name, zone, now),
                )

    def list_cameras(self) -> List[Dict]:
        with self.connect() as conn:
            rows = conn.execute("SELECT id, code, name, zone, created_at FROM cameras ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

    def ensure_camera(self, name: str) -> None:
        clean = name.strip()
        if not clean:
            return
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        code = f"CAM-CUSTOM-{abs(hash(clean)) % 10000:04d}"
        with self.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO cameras (code, name, zone, created_at) VALUES (?, ?, ?, ?)",
                (code, clean, "自定义点位", now),
            )

    def insert_alert(self, record: Dict) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, timestamp, camera_location, duration_sec, threshold_sec,
                    fall_count, inference_ms, screenshot_filename, review_status, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["alert_id"],
                    record["timestamp"],
                    record["camera_location"],
                    record["duration_sec"],
                    record["threshold_sec"],
                    record["fall_count"],
                    record["inference_ms"],
                    record["screenshot_filename"],
                    record.get("review_status", "待人工复核"),
                    record.get("note", "系统仅作疑似倒地提示，请值班人员人工复核后处置。"),
                ),
            )

    def list_alerts(self, limit: int = 50) -> List[Dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_alert_review(self, alert_id: str, status: str) -> Optional[Dict]:
        reviewed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE alerts SET review_status = ?, reviewed_at = ? WHERE alert_id = ?",
                (status, reviewed_at, alert_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return dict(row) if row else None

    def insert_detection_log(
        self,
        timestamp: str,
        camera_location: str,
        fall_count: int,
        sit_squat_count: int,
        stand_walk_count: int,
        duration_sec: float,
        alert_triggered: bool,
        inference_ms: float,
        vlm_used: bool = False,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO detection_logs (
                    timestamp, camera_location, fall_count, sit_squat_count, stand_walk_count,
                    duration_sec, alert_triggered, inference_ms, vlm_used
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    camera_location,
                    fall_count,
                    sit_squat_count,
                    stand_walk_count,
                    round(duration_sec, 2),
                    1 if alert_triggered else 0,
                    round(inference_ms, 1),
                    1 if vlm_used else 0,
                ),
            )

    def list_detection_logs(self, limit: int = 30) -> List[Dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM detection_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_stats(self) -> Dict:
        with self.connect() as conn:
            total_logs = conn.execute("SELECT COUNT(*) FROM detection_logs").fetchone()[0]
            total_alerts = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
            pending_alerts = conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE review_status = '待人工复核'"
            ).fetchone()[0]
            confirmed_alerts = conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE review_status = '已确认并派员'"
            ).fetchone()[0]
            false_alerts = conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE review_status = '已标记误报'"
            ).fetchone()[0]
            return {
                "db_file": self.db_path.name,
                "total_detections": total_logs,
                "total_alerts": total_alerts,
                "pending_alerts": pending_alerts,
                "confirmed_alerts": confirmed_alerts,
                "false_alerts": false_alerts,
            }
