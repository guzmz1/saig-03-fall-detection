"""
一键生成交付物要求的 5 张关键演示截图 -> D:\03\demo_screenshots\
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.detector import FallDetector


def load_img(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图片: {path}")
    return img


def main() -> None:
    out_dir = ROOT / "demo_screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = FallDetector(ROOT / "models" / "yolo11s-pose.pt")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cases = [
        (
            "01_fall_alert_triggered_elderly.jpg",
            ROOT / "assets" / "fall_dataset" / "images" / "fall005.jpg",
            "江岸区汉口江滩步道-观景台2号点位",
            10.5,
            10.0,
            True,
        ),
        (
            "02_fall_alert_triggered_indoor.jpg",
            ROOT / "assets" / "fall_dataset" / "images" / "fall008.jpg",
            "江岸区黎黄陂路步行街-东口3号点位",
            11.0,
            10.0,
            True,
        ),
        (
            "03_fall_counting_under_10s.jpg",
            ROOT / "assets" / "fall_dataset" / "images" / "fall006.jpg",
            "江岸区吉庆街游客广场-南入口1号点位",
            5.0,
            10.0,
            False,
        ),
        (
            "04_sit_squat_no_false_alarm.jpg",
            ROOT / "assets" / "fall_dataset" / "images" / "not fallen010.jpg",
            "江岸区江汉路步行街-中段休憩区4号点位",
            0.0,
            10.0,
            False,
        ),
        (
            "05_normal_street_no_false_alarm.jpg",
            ROOT / "assets" / "street_normal" / "01_normal_pedestrian_street.jpg",
            "江岸区黎黄陂路步行街-东口3号点位",
            0.0,
            10.0,
            False,
        ),
    ]

    for fname, src_path, cam_loc, dur, th, trig in cases:
        img = load_img(src_path)
        analysis, vis = detector.analyze_bgr(
            img,
            camera_location=cam_loc,
            timestamp_str=ts,
            duration_sec=dur,
            threshold_sec=th,
            alert_triggered=trig,
        )
        out_path = out_dir / fname
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok:
            out_path.write_bytes(buf.tobytes())
        print(f"[OK] {fname} -> fall={analysis.fall_count}, sit_squat={analysis.sit_squat_count}, stand={analysis.stand_walk_count}, {analysis.inference_ms:.1f}ms")


if __name__ == "__main__":
    main()
