"""
综合交付验收测试脚本：
1. 未参与调参的图片泛化测试（DeZan train 集 + 街区正常图）
2. 连续视频流时序测试（使用 OpenCV 生成并逐秒抽帧测试 3 段场景视频）：
   - 视频 A：正常行走 3s -> 老人倒地持续 12s（验证：10~11s 内触发提示，<=15s，且带截图/时间/位置）
   - 视频 B：正常行走 3s -> 短暂摔倒 4s -> 起身恢复正常 5s（验证：未满 10s 自动清零，不误报）
   - 视频 C：正常行走 3s -> 坐下/蹲下持续 15s（验证：全程 0 误报）
3. FastAPI 接口与本地 VLM 开关安全红线自检
"""

from __future__ import annotations

import json
import os
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.alert_manager import AlertManager
from src.detector import FallDetector
from src.vlm_verifier import check_local_vlm_health


def load_img(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取: {path}")
    return img


def make_test_video(out_path: Path, segments: list[tuple[Path, int]], fps: int = 5, size: tuple[int, int] = (640, 480)) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, size)
    for img_path, seconds in segments:
        frame = cv2.resize(load_img(img_path), size)
        for _ in range(seconds * fps):
            writer.write(frame)
    writer.release()


def run_video_temporal_test(detector: FallDetector, video_path: Path, camera_loc: str, threshold_sec: float = 10.0) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
    step_frames = max(1, int(round(fps)))  # 每 1 秒抽 1 帧

    mgr = AlertManager(ROOT / "alerts" / "_video_test_tmp")
    mgr.reset_camera(camera_loc)

    frame_idx = 0
    sec_idx = 0
    first_fall_sec = None
    alert_sec = None
    alert_rec = None
    max_dur = 0.0
    infer_ms_list = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step_frames == 0:
            sec_idx += 1
            analysis, kps_xy, kps_conf = detector.detect_raw(frame)
            infer_ms_list.append(analysis.inference_ms)
            if analysis.has_fall and first_fall_sec is None:
                first_fall_sec = sec_idx
            dur, triggered = mgr.update_state(
                camera_location=camera_loc,
                has_fall=analysis.has_fall,
                step_sec=1.0,
                threshold_sec=threshold_sec,
            )
            max_dur = max(max_dur, dur)
            if triggered and alert_sec is None:
                alert_sec = sec_idx
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                vis = detector.render_annotated(
                    frame, analysis.persons, kps_xy, kps_conf,
                    camera_location=camera_loc, timestamp_str=ts,
                    duration_sec=dur, threshold_sec=threshold_sec, alert_triggered=True,
                )
                alert_rec = mgr.record_alert(vis, camera_loc, dur, threshold_sec, analysis.fall_count, analysis.inference_ms, ts)
        frame_idx += 1
    cap.release()

    latency = (alert_sec - first_fall_sec + 1) if (alert_sec is not None and first_fall_sec is not None) else None
    return {
        "video": video_path.name,
        "duration_total_s": sec_idx,
        "first_fall_sec": first_fall_sec,
        "alert_triggered": alert_rec is not None,
        "alert_sec": alert_sec,
        "fall_to_alert_sec": latency,
        "max_continuous_fall_sec": max_dur,
        "avg_infer_ms": round(float(np.mean(infer_ms_list)), 1) if infer_ms_list else 0.0,
        "alert_has_screenshot_time_loc": bool(
            alert_rec
            and (ROOT / "alerts" / "_video_test_tmp" / alert_rec.screenshot_filename).exists()
            and alert_rec.timestamp
            and alert_rec.camera_location
        ) if alert_rec else False,
    }


def main() -> None:
    detector = FallDetector(ROOT / "models" / "yolo11s-pose.pt")
    detector.analyze_bgr(np.zeros((480, 640, 3), dtype=np.uint8))

    print("=== [1] 未参与调参的公开图片泛化测试 (DeZan train 分支) ===")
    zpath = hf_hub_download("DeZan/fall-detection", "fall detection dataset.zip", repo_type="dataset", local_files_only=True)
    stats = {"fall": [0, 0], "sit_squat": [0, 0], "walk_stand": [0, 0]}
    times = []
    with zipfile.ZipFile(zpath) as zf:
        lbl_names = sorted(n for n in zf.namelist() if "/labels/train/" in n and n.endswith(".txt"))
        for ln in lbl_names:
            stem = Path(ln).stem
            img_entry = None
            for ext in (".jpg", ".png", ".jpeg"):
                cand = f"fall_dataset/images/train/{stem}{ext}"
                if cand in zf.namelist():
                    img_entry = cand
                    break
            if not img_entry:
                continue
            clss = {l.split()[0] for l in zf.read(ln).decode("utf-8", "ignore").splitlines() if l.strip()}
            if "0" in clss:
                gt = "fall"
            elif "2" in clss:
                gt = "sit_squat"
            elif "1" in clss:
                gt = "walk_stand"
            else:
                continue
            arr = np.frombuffer(zf.read(img_entry), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            analysis, _, _ = detector.detect_raw(img)
            times.append(analysis.inference_ms)
            stats[gt][0] += 1
            if analysis.has_fall:
                stats[gt][1] += 1

    f_rec = stats["fall"][1] / max(1, stats["fall"][0]) * 100
    s_fp = stats["sit_squat"][1] / max(1, stats["sit_squat"][0]) * 100
    w_fp = stats["walk_stand"][1] / max(1, stats["walk_stand"][0]) * 100
    print(f"  未见图片总数: {sum(v[0] for v in stats.values())} 张, 平均耗时: {np.mean(times):.1f} ms")
    print(f"  倒地召回率:     {f_rec:.2f}% ({stats['fall'][1]}/{stats['fall'][0]}) [标准 >=85%]")
    print(f"  蹲/坐误报率:    {s_fp:.2f}% ({stats['sit_squat'][1]}/{stats['sit_squat'][0]}) [标准 <=10%]")
    print(f"  站立/行走误报率: {w_fp:.2f}% ({stats['walk_stand'][1]}/{stats['walk_stand'][0]})")

    print("\n=== [2] 连续视频流 10 秒倒地时序测试 (3 段测试视频) ===")
    vdir = ROOT / "assets" / "test_videos"
    vdir.mkdir(parents=True, exist_ok=True)
    img_walk = ROOT / "assets" / "street_normal" / "01_normal_pedestrian_street.jpg"
    img_fall = ROOT / "assets" / "fall_dataset" / "images" / "fall005.jpg"
    img_sit = ROOT / "assets" / "fall_dataset" / "images" / "not fallen010.jpg"

    va = vdir / "caseA_fall_12s.mp4"
    vb = vdir / "caseB_brief_fall_4s_recover.mp4"
    vc = vdir / "caseC_sit_squat_15s.mp4"
    make_test_video(va, [(img_walk, 3), (img_fall, 12)])
    make_test_video(vb, [(img_walk, 3), (img_fall, 4), (img_walk, 5)])
    make_test_video(vc, [(img_walk, 3), (img_sit, 15)])

    ra = run_video_temporal_test(detector, va, "江岸区黎黄陂路步行街-东口3号点位", 10.0)
    rb = run_video_temporal_test(detector, vb, "江岸区吉庆街游客广场-南入口1号点位", 10.0)
    rc = run_video_temporal_test(detector, vc, "江岸区江汉路步行街-中段休憩区4号点位", 10.0)

    for label, r in [("场景A(倒地持续12s)", ra), ("场景B(倒地4s起身)", rb), ("场景C(坐/蹲持续15s)", rc)]:
        print(f"  {label}: triggered={r['alert_triggered']}, fall_to_alert={r['fall_to_alert_sec']}s, max_dur={r['max_continuous_fall_sec']}s, complete_info={r['alert_has_screenshot_time_loc']}, avg_ms={r['avg_infer_ms']}ms")

    print("\n=== [3] 本地 VLM 开关安全红线自检 ===")
    ext_chk = check_local_vlm_health("https://api.openai.com/v1")
    loc_chk = check_local_vlm_health("http://127.0.0.1:11434/v1")
    print("  外部云端 URL 拦截:", not ext_chk["ok"], "->", ext_chk["error"])
    print("  本机未启动 Ollama 平滑降级:", not loc_chk["ok"], "-> 正常提示未启动，不崩溃")


if __name__ == "__main__":
    main()
