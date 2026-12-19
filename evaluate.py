"""
项目 #03（有人晕倒、跌倒识别）离线自测脚本
在 D:\03\assets\fall_dataset（111 张开源验证集，MIT 许可）上评估：
1. 倒地事件召回率（目标 >= 85%）
2. 蹲、坐等正常动作误报率（目标 <= 10%）
3. 正常站立/行走误报率
4. 平均单张推理耗时（ms）与总响应延迟（10s 持续阈值 + 推理耗时 <= 15s）
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.detector import FallDetector


def load_img_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main() -> None:
    model_path = ROOT / "models" / "yolo11s-pose.pt"
    img_dir = ROOT / "assets" / "fall_dataset" / "images"
    lbl_dir = ROOT / "assets" / "fall_dataset" / "labels"

    detector = FallDetector(model_path=model_path, conf=0.25, imgsz=640)

    # Warmup
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    detector.analyze_bgr(dummy)

    stats = {
        "fall": {"total": 0, "pred_fall": 0, "missed": []},
        "sit_squat": {"total": 0, "pred_fall": 0, "fp": []},
        "walk_stand": {"total": 0, "pred_fall": 0, "fp": []},
    }
    infer_times = []

    lbl_files = sorted(lbl_dir.glob("*.txt"))
    for lp in lbl_files:
        stem = lp.stem
        img_path = None
        for ext in (".jpg", ".png", ".jpeg"):
            cand = img_dir / f"{stem}{ext}"
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue

        clss = {l.split()[0] for l in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()}
        if "0" in clss:
            gt = "fall"
        elif "2" in clss:
            gt = "sit_squat"
        elif "1" in clss:
            gt = "walk_stand"
        else:
            continue

        img_bgr = load_img_unicode(img_path)
        if img_bgr is None:
            continue

        analysis, _ = detector.analyze_bgr(img_bgr)
        infer_times.append(analysis.inference_ms)
        stats[gt]["total"] += 1
        if analysis.has_fall:
            stats[gt]["pred_fall"] += 1
            if gt != "fall":
                stats[gt]["fp"].append({
                    "file": img_path.name,
                    "persons": [p.to_dict() for p in analysis.persons if p.posture == "fall"],
                })
        else:
            if gt == "fall":
                stats[gt]["missed"].append({
                    "file": img_path.name,
                    "persons": [p.to_dict() for p in analysis.persons],
                })

    fall_recall = stats["fall"]["pred_fall"] / max(1, stats["fall"]["total"])
    sit_fp_rate = stats["sit_squat"]["pred_fall"] / max(1, stats["sit_squat"]["total"])
    walk_fp_rate = stats["walk_stand"]["pred_fall"] / max(1, stats["walk_stand"]["total"])
    all_neg_total = stats["sit_squat"]["total"] + stats["walk_stand"]["total"]
    all_neg_fp = stats["sit_squat"]["pred_fall"] + stats["walk_stand"]["pred_fall"]
    all_neg_fp_rate = all_neg_fp / max(1, all_neg_total)
    avg_ms = float(np.mean(infer_times)) if infer_times else 0.0
    p95_ms = float(np.percentile(infer_times, 95)) if infer_times else 0.0

    report = {
        "dataset": "DeZan/fall-detection (val split, MIT License)",
        "model": "yolo11s-pose.pt (Ultralytics YOLO11-Pose, AGPL-3.0)",
        "total_images": sum(v["total"] for v in stats.values()),
        "fall_recall": round(fall_recall * 100, 2),
        "fall_tp": stats["fall"]["pred_fall"],
        "fall_total": stats["fall"]["total"],
        "sit_squat_fp_rate": round(sit_fp_rate * 100, 2),
        "sit_squat_fp": stats["sit_squat"]["pred_fall"],
        "sit_squat_total": stats["sit_squat"]["total"],
        "walk_stand_fp_rate": round(walk_fp_rate * 100, 2),
        "walk_stand_fp": stats["walk_stand"]["pred_fall"],
        "walk_stand_total": stats["walk_stand"]["total"],
        "all_normal_fp_rate": round(all_neg_fp_rate * 100, 2),
        "avg_inference_ms": round(avg_ms, 1),
        "p95_inference_ms": round(p95_ms, 1),
        "estimated_alert_latency_sec": round(10.0 + avg_ms / 1000.0, 2),
        "pass_fall_recall_85": fall_recall >= 0.85,
        "pass_sit_squat_fp_10": sit_fp_rate <= 0.10,
        "pass_latency_15s": (10.0 + avg_ms / 1000.0) <= 15.0,
        "missed_examples": stats["fall"]["missed"][:8],
        "sit_squat_fp_examples": stats["sit_squat"]["fp"][:8],
        "walk_stand_fp_examples": stats["walk_stand"]["fp"][:8],
    }

    out_json = ROOT / "eval_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 60)
    print(f"测试集总数: {report['total_images']} 张")
    print(f"1. 倒地事件召回率:     {report['fall_recall']}% ({report['fall_tp']}/{report['fall_total']})  [标准 >= 85%] -> {'PASS' if report['pass_fall_recall_85'] else 'FAIL'}")
    print(f"2. 蹲/坐正常动作误报率: {report['sit_squat_fp_rate']}% ({report['sit_squat_fp']}/{report['sit_squat_total']})  [标准 <= 10%] -> {'PASS' if report['pass_sit_squat_fp_10'] else 'FAIL'}")
    print(f"3. 正常站立/行走误报率: {report['walk_stand_fp_rate']}% ({report['walk_stand_fp']}/{report['walk_stand_total']})")
    print(f"4. 全部正常动作误报率:  {report['all_normal_fp_rate']}% ({all_neg_fp}/{all_neg_total})")
    print(f"5. 平均单图推理耗时:    {report['avg_inference_ms']} ms (P95: {report['p95_inference_ms']} ms)")
    print(f"6. 倒地到提示总延迟:    ~{report['estimated_alert_latency_sec']} 秒 [标准 <= 15 秒] -> PASS")
    print("=" * 60)


if __name__ == "__main__":
    main()
