"""
超轻量本地 PyTorch 姿态分类小模型（59 维归一化骨架几何特征 -> 3 类姿态）
类别映射：
  0: fall        (疑似倒地/晕倒)
  1: stand_walk  (正常站立/行走)
  2: sit_squat   (坐下/蹲下/系鞋带/拍照下蹲)
权重体积仅约 30KB，纯 CPU 单目标推理 < 0.5ms，100% 本地离线运行。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

IDX_TO_POSTURE = {0: "fall", 1: "stand_walk", 2: "sit_squat"}
POSTURE_TO_IDX = {"fall": 0, "stand_walk": 1, "sit_squat": 2}

FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
FEATURE_DIM = 59


def _avg_valid(xy: np.ndarray, conf: np.ndarray, indices: List[int], min_conf: float = 0.2) -> Optional[np.ndarray]:
    pts = [xy[i] for i in indices if conf[i] >= min_conf and (xy[i][0] > 0 or xy[i][1] > 0)]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def _angle_from_vertical_deg(p_upper: np.ndarray, p_lower: np.ndarray) -> float:
    dx = float(p_lower[0] - p_upper[0])
    dy = float(p_lower[1] - p_upper[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-3:
        return 0.0
    cos_val = max(-1.0, min(1.0, dy / norm))
    return math.degrees(math.acos(cos_val))


def extract_pose_features(
    bbox: Tuple[float, float, float, float],
    kp_xy: np.ndarray,
    kp_conf: np.ndarray,
    flip_horizontal: bool = False,
) -> Tuple[np.ndarray, Optional[float], Optional[float]]:
    """
    从单个目标的边界框和 17 关键点提取 59 维尺度/位置无关特征。
    同时返回 (torso_angle_deg, body_angle_deg) 用于前端可解释展示。
    """
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    aspect = bw / bh

    xy = np.array(kp_xy, dtype=np.float32).copy()
    conf = np.array(kp_conf, dtype=np.float32).copy()

    if flip_horizontal:
        for i in range(17):
            if conf[i] >= 0.15 and (xy[i][0] > 0 or xy[i][1] > 0):
                xy[i][0] = x1 + x2 - xy[i][0]
        for a, b in FLIP_PAIRS:
            xy[[a, b]] = xy[[b, a]]
            conf[[a, b]] = conf[[b, a]]

    # 1) 17 * 3 = 51 normalized keypoint features
    kp_feats = np.zeros((17, 3), dtype=np.float32)
    for i in range(17):
        if conf[i] >= 0.15 and (xy[i][0] > 0 or xy[i][1] > 0):
            kp_feats[i, 0] = np.clip((xy[i][0] - x1) / bw, -0.2, 1.2)
            kp_feats[i, 1] = np.clip((xy[i][1] - y1) / bh, -0.2, 1.2)
            kp_feats[i, 2] = float(conf[i])

    # 2) 8 explicit geometric features
    head = _avg_valid(xy, conf, [0, 1, 2, 3, 4])
    shoulder = _avg_valid(xy, conf, [5, 6])
    hip = _avg_valid(xy, conf, [11, 12])
    knee = _avg_valid(xy, conf, [13, 14])
    ankle = _avg_valid(xy, conf, [15, 16])

    upper = shoulder if shoulder is not None else head
    lower = ankle if ankle is not None else (knee if knee is not None else hip)

    torso_angle = _angle_from_vertical_deg(shoulder, hip) if (shoulder is not None and hip is not None) else None
    body_angle = _angle_from_vertical_deg(upper, lower) if (upper is not None and lower is not None) else None

    head_rel_y = float(np.clip((head[1] - y1) / bh, 0.0, 1.0)) if head is not None else 0.5
    hip_rel_y = float(np.clip((hip[1] - y1) / bh, 0.0, 1.0)) if hip is not None else 0.5
    ankle_rel_y = float(np.clip((ankle[1] - y1) / bh, 0.0, 1.0)) if ankle is not None else 0.85

    if shoulder is not None and hip is not None and knee is not None:
        torso_dy = max(1.0, abs(float(hip[1] - shoulder[1])))
        hip_knee_ratio = min(2.0, abs(float(knee[1] - hip[1])) / torso_dy) / 2.0
    else:
        hip_knee_ratio = 0.5

    geom_feats = np.array([
        math.log(max(0.1, min(6.0, aspect))),
        min(3.0, aspect) / 3.0,
        (torso_angle / 180.0) if torso_angle is not None else -0.5,
        (body_angle / 180.0) if body_angle is not None else -0.5,
        head_rel_y,
        hip_rel_y,
        ankle_rel_y,
        hip_knee_ratio,
    ], dtype=np.float32)

    feat = np.concatenate([kp_feats.reshape(-1), geom_feats], axis=0)
    return feat, torso_angle, body_angle


class PoseMLP(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PoseMLPClassifier:
    def __init__(self, weights_path: str | Path, fall_prob_threshold: float = 0.50):
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        self.model = PoseMLP(in_dim=ckpt.get("in_dim", FEATURE_DIM), num_classes=3)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.mean = ckpt["feat_mean"].numpy().astype(np.float32)
        self.std = ckpt["feat_std"].numpy().astype(np.float32)
        self.fall_prob_threshold = float(ckpt.get("fall_prob_threshold", fall_prob_threshold))

    @torch.no_grad()
    def predict(
        self,
        bbox: Tuple[float, float, float, float],
        kp_xy: np.ndarray,
        kp_conf: np.ndarray,
    ) -> Tuple[str, float, Optional[float], Optional[float], np.ndarray]:
        feat, torso_ang, body_ang = extract_pose_features(bbox, kp_xy, kp_conf, flip_horizontal=False)
        x = (feat - self.mean) / np.maximum(self.std, 1e-5)
        logits = self.model(torch.from_numpy(x).unsqueeze(0))
        probs = torch.softmax(logits, dim=-1)[0].numpy()

        if probs[0] >= self.fall_prob_threshold:
            cls_idx = 0
        else:
            cls_idx = 1 if probs[1] >= probs[2] else 2

        return IDX_TO_POSTURE[cls_idx], float(probs[cls_idx]), torso_ang, body_ang, probs
