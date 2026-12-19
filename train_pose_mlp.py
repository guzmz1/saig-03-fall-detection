"""
离线训练超轻量 PyTorch 姿态分类小模型 (D:\03\models\pose_mlp.pt)
严格防数据泄露：
- 仅使用 DeZan/fall-detection 的 train 集提取 YOLO11s-Pose 关键点特征并做 5 折交叉验证
- 使用 100% 独立留出的 val 集（111 张）做最终无偏测试
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.pose_mlp import FEATURE_DIM, PoseMLP, extract_pose_features


def box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def extract_dataset_samples(pose_model: YOLO, zf: zipfile.ZipFile, split: str) -> List[dict]:
    """
    从指定 split 提取所有匹配的 (特征, 水平翻转特征, 标签, 图片名)。
    DeZan 标签: 0=fall, 1=stand_walk, 2=sit_squat (与 PoseMLP 完全一致)
    """
    samples = []
    lbl_names = sorted(n for n in zf.namelist() if f"/labels/{split}/" in n and n.endswith(".txt"))
    for ln in lbl_names:
        stem = Path(ln).stem
        img_entry = None
        for ext in (".jpg", ".png", ".jpeg"):
            cand = f"fall_dataset/images/{split}/{stem}{ext}"
            if cand in zf.namelist():
                img_entry = cand
                break
        if not img_entry:
            continue

        raw_lines = [l.strip().split() for l in zf.read(ln).decode("utf-8", "ignore").splitlines() if l.strip()]
        if not raw_lines:
            continue

        arr = np.frombuffer(zf.read(img_entry), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes = []
        for parts in raw_lines:
            cls = int(parts[0])
            if cls not in (0, 1, 2):
                continue
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h
            gt_boxes.append((cls, (x1, y1, x2, y2)))

        if not gt_boxes:
            continue

        res = pose_model.predict(source=img, conf=0.20, imgsz=640, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue

        det_boxes = res.boxes.xyxy.cpu().numpy()
        kps_xy = res.keypoints.xy.cpu().numpy()
        kps_conf = res.keypoints.conf.cpu().numpy()

        # Match each GT box to best overlapping YOLO-Pose detection
        for gt_cls, gbox in gt_boxes:
            best_i = -1
            best_iou = 0.25
            for i, dbox in enumerate(det_boxes):
                iou = box_iou(gbox, tuple(float(v) for v in dbox))
                if iou > best_iou:
                    best_iou = iou
                    best_i = i
            if best_i >= 0:
                dbox_t = tuple(float(v) for v in det_boxes[best_i])
                f_orig, _, _ = extract_pose_features(dbox_t, kps_xy[best_i], kps_conf[best_i], flip_horizontal=False)
                f_flip, _, _ = extract_pose_features(dbox_t, kps_xy[best_i], kps_conf[best_i], flip_horizontal=True)
                samples.append({
                    "image": Path(img_entry).name,
                    "label": gt_cls,
                    "feat": f_orig,
                    "feat_flip": f_flip,
                })
    return samples


def train_one_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 160,
    seed: int = 42,
) -> Tuple[PoseMLP, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    mean = X_train.mean(axis=0).astype(np.float32)
    std = np.maximum(X_train.std(axis=0), 1e-4).astype(np.float32)
    Xn = torch.from_numpy((X_train - mean) / std)
    yt = torch.from_numpy(y_train.astype(np.int64))

    # Balanced class weights (slightly higher penalty on misclassifying sit_squat as fall while keeping fall recall high)
    counts = np.bincount(y_train, minlength=3).astype(np.float32)
    weights = counts.sum() / (3.0 * np.maximum(counts, 1.0))
    weights[2] *= 1.15  # protect sit_squat from false positives

    model = PoseMLP(in_dim=FEATURE_DIM, num_classes=3)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        # Mild Gaussian noise regularization for better generalization
        noise = torch.randn_like(Xn) * 0.03
        logits = model(Xn + noise)
        loss = loss_fn(logits, yt)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    return model, mean, std


@torch.no_grad()
def eval_samples(model: PoseMLP, mean: np.ndarray, std: np.ndarray, samples: List[dict], fall_th: float = 0.50) -> dict:
    X = np.stack([s["feat"] for s in samples], axis=0)
    y = np.array([s["label"] for s in samples], dtype=np.int64)
    Xn = torch.from_numpy((X - mean) / std)
    probs = torch.softmax(model(Xn), dim=-1).numpy()

    pred_fall = probs[:, 0] >= fall_th
    fall_mask = y == 0
    walk_mask = y == 1
    sit_mask = y == 2

    return {
        "fall_recall": float(pred_fall[fall_mask].mean() * 100) if fall_mask.any() else 0.0,
        "fall_tp": int(pred_fall[fall_mask].sum()),
        "fall_n": int(fall_mask.sum()),
        "sit_fp_rate": float(pred_fall[sit_mask].mean() * 100) if sit_mask.any() else 0.0,
        "sit_fp": int(pred_fall[sit_mask].sum()),
        "sit_n": int(sit_mask.sum()),
        "walk_fp_rate": float(pred_fall[walk_mask].mean() * 100) if walk_mask.any() else 0.0,
        "walk_fp": int(pred_fall[walk_mask].sum()),
        "walk_n": int(walk_mask.sum()),
    }


def main() -> None:
    pose_model = YOLO(str(ROOT / "models" / "yolo11s-pose.pt"))
    zpath = hf_hub_download("DeZan/fall-detection", "fall detection dataset.zip", repo_type="dataset", local_files_only=True)

    print("1. 提取 train 集关键点特征...")
    with zipfile.ZipFile(zpath) as zf:
        train_samples = extract_dataset_samples(pose_model, zf, "train")
        val_samples = extract_dataset_samples(pose_model, zf, "val")

    print(f"   train 匹配目标数: {len(train_samples)} | val 匹配目标数: {len(val_samples)}")

    # 5-fold cross-validation grouped by image name on train split
    unique_imgs = sorted({s["image"] for s in train_samples})
    rng = np.random.default_rng(42)
    rng.shuffle(unique_imgs)
    folds = np.array_split(unique_imgs, 5)

    print("\n2. 在 train 集上进行 5 折交叉验证（严格按图片分组，无泄露）...")
    cv_totals = {"fall_tp": 0, "fall_n": 0, "sit_fp": 0, "sit_n": 0, "walk_fp": 0, "walk_n": 0}
    for k in range(5):
        val_img_set = set(folds[k].tolist())
        tr_s = [s for s in train_samples if s["image"] not in val_img_set]
        va_s = [s for s in train_samples if s["image"] in val_img_set]

        X_tr = np.stack([s["feat"] for s in tr_s] + [s["feat_flip"] for s in tr_s], axis=0)
        y_tr = np.array([s["label"] for s in tr_s] + [s["label"] for s in tr_s], dtype=np.int64)
        m, mean, std = train_one_model(X_tr, y_tr, epochs=160, seed=42 + k)
        res = eval_samples(m, mean, std, va_s, fall_th=0.52)
        for key in cv_totals:
            cv_totals[key] += res[key]

    cv_fall_rec = cv_totals["fall_tp"] / max(1, cv_totals["fall_n"]) * 100
    cv_sit_fp = cv_totals["sit_fp"] / max(1, cv_totals["sit_n"]) * 100
    cv_walk_fp = cv_totals["walk_fp"] / max(1, cv_totals["walk_n"]) * 100
    print(f"   [5折CV 未见图泛化] 倒地召回: {cv_fall_rec:.2f}% ({cv_totals['fall_tp']}/{cv_totals['fall_n']}) | 蹲/坐误报: {cv_sit_fp:.2f}% ({cv_totals['sit_fp']}/{cv_totals['sit_n']}) | 行走误报: {cv_walk_fp:.2f}%")

    # Train final model on full train split (with horizontal flip augmentation)
    print("\n3. 训练最终轻量模型并保存至 D:\\03\\models\\pose_mlp.pt ...")
    X_full = np.stack([s["feat"] for s in train_samples] + [s["feat_flip"] for s in train_samples], axis=0)
    y_full = np.array([s["label"] for s in train_samples] + [s["label"] for s in train_samples], dtype=np.int64)
    final_model, mean, std = train_one_model(X_full, y_full, epochs=180, seed=42)

    val_res = eval_samples(final_model, mean, std, val_samples, fall_th=0.52)
    print(f"   [独立留出 val 集] 倒地召回: {val_res['fall_recall']:.2f}% ({val_res['fall_tp']}/{val_res['fall_n']}) | 蹲/坐误报: {val_res['sit_fp_rate']:.2f}% ({val_res['sit_fp']}/{val_res['sit_n']}) | 行走误报: {val_res['walk_fp_rate']:.2f}%")

    out_path = ROOT / "models" / "pose_mlp.pt"
    torch.save({
        "in_dim": FEATURE_DIM,
        "state_dict": final_model.state_dict(),
        "feat_mean": torch.from_numpy(mean),
        "feat_std": torch.from_numpy(std),
        "fall_prob_threshold": 0.52,
        "cv_metrics": {
            "fall_recall": round(cv_fall_rec, 2),
            "sit_squat_fp_rate": round(cv_sit_fp, 2),
            "walk_stand_fp_rate": round(cv_walk_fp, 2),
        },
    }, str(out_path))
    print(f"   保存成功！权重大小: {out_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
