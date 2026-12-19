"""
倒地持续时间状态机与告警提示管理（基于真实 SQLite 数据库持久化）
- 支持设定倒地持续阈值（默认 10 秒）
- 达到阈值后生成包含：截图、时间、摄像头位置、持续时长的完整提示记录并写入 SQLite
- 所有结果仅作提示，进入人工复核，不自动定性/处置
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from src.database import Database


@dataclass
class AlertRecord:
    alert_id: str
    timestamp: str
    camera_location: str
    duration_sec: float
    threshold_sec: float
    fall_count: int
    inference_ms: float
    screenshot_filename: str
    review_status: str = "待人工复核"
    reviewed_at: Optional[str] = None
    note: str = "系统仅作疑似倒地提示，请值班人员人工复核后处置。"

    def to_dict(self) -> dict:
        return asdict(self)


class AlertManager:
    def __init__(self, alerts_dir: str | Path, db: Optional[Database] = None):
        self.alerts_dir = Path(alerts_dir)
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        self.db = db or Database(self.alerts_dir.parent / "data" / "fall_monitor.db")
        self.camera_fall_sec: Dict[str, float] = {}

    def reset_camera(self, camera_location: str) -> None:
        self.camera_fall_sec[camera_location] = 0.0

    def update_state(
        self,
        camera_location: str,
        has_fall: bool,
        step_sec: float,
        threshold_sec: float = 10.0,
        override_duration_sec: Optional[float] = None,
    ) -> tuple[float, bool]:
        if not has_fall:
            self.camera_fall_sec[camera_location] = 0.0
            return 0.0, False

        if override_duration_sec is not None:
            dur = max(0.0, float(override_duration_sec))
        else:
            dur = self.camera_fall_sec.get(camera_location, 0.0) + max(0.0, float(step_sec))
        self.camera_fall_sec[camera_location] = dur
        return dur, dur >= threshold_sec

    def record_alert(
        self,
        annotated_bgr: np.ndarray,
        camera_location: str,
        duration_sec: float,
        threshold_sec: float,
        fall_count: int,
        inference_ms: float,
        timestamp_str: Optional[str] = None,
    ) -> AlertRecord:
        ts = timestamp_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        alert_id = f"ALT-{datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
        fname = f"{alert_id}.jpg"
        fpath = self.alerts_dir / fname
        cv2.imwrite(str(fpath), annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        rec = AlertRecord(
            alert_id=alert_id,
            timestamp=ts,
            camera_location=camera_location,
            duration_sec=round(duration_sec, 1),
            threshold_sec=round(threshold_sec, 1),
            fall_count=fall_count,
            inference_ms=round(inference_ms, 1),
            screenshot_filename=fname,
        )
        self.db.ensure_camera(camera_location)
        self.db.insert_alert(rec.to_dict())
        return rec

    def list_alerts(self, limit: int = 30) -> List[Dict]:
        return self.db.list_alerts(limit=limit)

    def set_review_status(self, alert_id: str, status: str) -> Optional[Dict]:
        return self.db.update_alert_review(alert_id, status)
