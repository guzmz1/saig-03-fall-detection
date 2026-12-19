"""
项目 #03：街区有人晕倒、跌倒识别系统（FastAPI 后端 + SQLite 持久化 + 前后端分离）
- 支持本地离线运行（python app.py -> http://127.0.0.1:8003）
- 支持云服务器一键部署（HOST=0.0.0.0 PORT=8003，已配置 CORS 支持前后端独立部署）
"""

from __future__ import annotations

import base64
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from src.alert_manager import AlertManager
from src.database import Database
from src.detector import FallDetector, LABEL_ZH
from src.vlm_verifier import (
    check_local_vlm_health,
    is_borderline_or_fall,
    verify_crop_with_local_vlm,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "yolo11s-pose.pt"
ALERTS_DIR = ROOT / "alerts"
DATA_DIR = ROOT / "data"
FRONTEND_DIR = ROOT / "frontend"
ASSETS_DIR = ROOT / "assets"
EVAL_REPORT_PATH = ROOT / "eval_report.json"

app = FastAPI(title="江岸区街区人员倒地/晕倒离线识别提示系统 (#03)", version="2.0.0")

# 允许前后端分离部署时的跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = Database(DATA_DIR / "fall_monitor.db")
detector = FallDetector(model_path=MODEL_PATH, conf=0.25, imgsz=640)
alert_mgr = AlertManager(alerts_dir=ALERTS_DIR, db=db)

# Warmup once on startup
detector.analyze_bgr(np.zeros((480, 640, 3), dtype=np.uint8))

app.mount("/alerts", StaticFiles(directory=str(ALERTS_DIR)), name="alerts")
app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")


def _encode_jpg_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_upload_bgr(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="无法解析上传的图片，请上传 JPG/PNG 格式图片。")
    return img


def _load_sample_bgr(sample_rel: str) -> np.ndarray:
    target = (ASSETS_DIR / sample_rel).resolve()
    if not str(target).startswith(str(ASSETS_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail=f"内置示例图不存在: {sample_rel}")
    data = np.fromfile(str(target), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="无法读取示例图")
    return img


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((FRONTEND_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_PATH.name, "pose_mlp_loaded": detector.pose_mlp is not None}


@app.get("/api/info")
def get_info() -> dict:
    eval_data = {}
    if EVAL_REPORT_PATH.exists():
        try:
            eval_data = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            eval_data = {}

    samples = [
        {"label": "【倒地正样本】户外草地老人摔倒 (fall005)", "path": "fall_dataset/images/fall005.jpg", "tag": "fall"},
        {"label": "【倒地正样本】室内地面摔倒 (fall006)", "path": "fall_dataset/images/fall006.jpg", "tag": "fall"},
        {"label": "【倒地正样本】侧卧倒地 (fall008)", "path": "fall_dataset/images/fall008.jpg", "tag": "fall"},
        {"label": "【坐/蹲易误报】沙发坐姿休息 (not fallen010)", "path": "fall_dataset/images/not fallen010.jpg", "tag": "sit_squat"},
        {"label": "【坐/蹲易误报】老人坐姿看平板 (not fallen011)", "path": "fall_dataset/images/not fallen011.jpg", "tag": "sit_squat"},
        {"label": "【正常行走】步行街老人与游客漫步", "path": "street_normal/01_normal_pedestrian_street.jpg", "tag": "walk_stand"},
        {"label": "【正常站立】室内站立人物 (not fallen001)", "path": "fall_dataset/images/not fallen001.jpg", "tag": "walk_stand"},
    ]
    samples = [s for s in samples if (ASSETS_DIR / s["path"]).exists()]

    return {
        "cameras": db.list_cameras(),
        "samples": samples,
        "eval_summary": {
            "total_images": eval_data.get("total_images"),
            "fall_recall": eval_data.get("fall_recall"),
            "sit_squat_fp_rate": eval_data.get("sit_squat_fp_rate"),
            "all_normal_fp_rate": eval_data.get("all_normal_fp_rate"),
            "avg_inference_ms": eval_data.get("avg_inference_ms"),
            "estimated_alert_latency_sec": eval_data.get("estimated_alert_latency_sec"),
        },
        "db_stats": db.get_stats(),
        "alerts": alert_mgr.list_alerts(limit=30),
    }


@app.get("/api/stats")
def get_stats() -> dict:
    return db.get_stats()


@app.get("/api/logs")
def get_logs(limit: int = 30) -> dict:
    return {"logs": db.list_detection_logs(limit=limit)}


@app.get("/api/vlm/health")
def vlm_health(base_url: str = "http://127.0.0.1:11434/v1") -> dict:
    return check_local_vlm_health(base_url=base_url)


@app.post("/api/detect")
async def detect_image(
    file: Optional[UploadFile] = File(None),
    sample_path: Optional[str] = Form(None),
    camera_location: str = Form("江岸区黎黄陂路步行街-东口3号点位"),
    threshold_sec: float = Form(10.0),
    step_sec: float = Form(1.0),
    override_duration_sec: Optional[float] = Form(None),
    create_alert_if_triggered: bool = Form(True),
    use_local_vlm: bool = Form(False),
    vlm_base_url: str = Form("http://127.0.0.1:11434/v1"),
    vlm_model: str = Form("qwen2.5vl:3b"),
) -> JSONResponse:
    if file is not None:
        img_bgr = _decode_upload_bgr(await file.read())
    elif sample_path:
        img_bgr = _load_sample_bgr(sample_path)
    else:
        raise HTTPException(status_code=400, detail="请上传图片或选择一个内置示例图片。")

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db.ensure_camera(camera_location)
    analysis, kps_xy, kps_conf = detector.detect_raw(img_bgr)

    vlm_summary = {
        "enabled": use_local_vlm,
        "triggered_count": 0,
        "used_count": 0,
        "status_text": "已关闭（纯 YOLO11-Pose + PoseMLP 模式）",
    }
    vlm_badge = ""

    if use_local_vlm and analysis.persons:
        candidates = [
            p for p in analysis.persons
            if is_borderline_or_fall(p.posture, p.aspect_ratio, p.torso_angle_deg)
        ][:3]
        vlm_summary["triggered_count"] = len(candidates)
        if not candidates:
            vlm_summary["status_text"] = "已开启（画面无疑似/边界目标，跳过复核）"
        else:
            errors = []
            for p in candidates:
                vr = verify_crop_with_local_vlm(
                    image_bgr=img_bgr,
                    bbox=p.bbox,
                    base_url=vlm_base_url,
                    model_name=vlm_model,
                )
                if vr.used and vr.posture:
                    vlm_summary["used_count"] += 1
                    p.posture = vr.posture
                    p.posture_zh = LABEL_ZH[vr.posture]
                    p.reason = f"[本地VLM复核:{vr.model} {vr.latency_ms:.0f}ms] {vr.reason}"
                elif vr.error:
                    errors.append(vr.error)
            analysis.fall_count = sum(1 for p in analysis.persons if p.posture == "fall")
            analysis.sit_squat_count = sum(1 for p in analysis.persons if p.posture == "sit_squat")
            analysis.stand_walk_count = sum(1 for p in analysis.persons if p.posture == "stand_walk")
            analysis.has_fall = analysis.fall_count > 0

            if vlm_summary["used_count"] > 0:
                vlm_summary["status_text"] = f"本地 VLM ({vlm_model}) 已完成 {vlm_summary['used_count']} 个目标二次复核"
                vlm_badge = f"本地VLM复核:{vlm_model}"
            elif errors:
                vlm_summary["status_text"] = errors[0]

    dur_sec, triggered = alert_mgr.update_state(
        camera_location=camera_location,
        has_fall=analysis.has_fall,
        step_sec=step_sec,
        threshold_sec=threshold_sec,
        override_duration_sec=override_duration_sec,
    )

    annotated_bgr = detector.render_annotated(
        image_bgr=img_bgr,
        persons=analysis.persons,
        kps_xy=kps_xy,
        kps_conf=kps_conf,
        camera_location=camera_location,
        timestamp_str=ts,
        duration_sec=dur_sec,
        threshold_sec=threshold_sec,
        alert_triggered=triggered,
        vlm_badge=vlm_badge,
    )

    alert_record = None
    if triggered and create_alert_if_triggered:
        alert_record = alert_mgr.record_alert(
            annotated_bgr=annotated_bgr,
            camera_location=camera_location,
            duration_sec=dur_sec,
            threshold_sec=threshold_sec,
            fall_count=analysis.fall_count,
            inference_ms=analysis.inference_ms,
            timestamp_str=ts,
        ).to_dict()

    # Persist every detection event to SQLite detection_logs
    db.insert_detection_log(
        timestamp=ts,
        camera_location=camera_location,
        fall_count=analysis.fall_count,
        sit_squat_count=analysis.sit_squat_count,
        stand_walk_count=analysis.stand_walk_count,
        duration_sec=dur_sec,
        alert_triggered=triggered,
        inference_ms=analysis.inference_ms,
        vlm_used=vlm_summary["used_count"] > 0,
    )

    return JSONResponse({
        "timestamp": ts,
        "camera_location": camera_location,
        "duration_sec": round(dur_sec, 1),
        "threshold_sec": round(threshold_sec, 1),
        "alert_triggered": triggered,
        "analysis": analysis.to_dict(),
        "vlm_summary": vlm_summary,
        "db_stats": db.get_stats(),
        "annotated_image": _encode_jpg_b64(annotated_bgr),
        "alert_record": alert_record,
    })


@app.post("/api/reset_timer")
def reset_timer(camera_location: str = Form(...)) -> dict:
    alert_mgr.reset_camera(camera_location)
    return {"ok": True, "camera_location": camera_location, "duration_sec": 0.0}


@app.post("/api/alerts/{alert_id}/review")
def review_alert(alert_id: str, status: str = Form(...)) -> dict:
    rec = alert_mgr.set_review_status(alert_id, status)
    if rec is None:
        raise HTTPException(status_code=404, detail="未找到该提示记录")
    return {"ok": True, "alert": rec, "db_stats": db.get_stats()}


if __name__ == "__main__":
    import threading
    import webbrowser

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8003"))
    open_browser = os.environ.get("NO_BROWSER", "0") != "1" and host in ("127.0.0.1", "localhost")
    url = f"http://{host}:{port}"
    print(f"启动 #03 街区人员倒地/晕倒离线识别提示系统 -> {url}")
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="info")
