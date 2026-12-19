"""
核心姿态识别与倒地检测模块（100% 本地离线）
基于 YOLO11-Pose 17 关键点骨架几何分析，区分：
- fall: 疑似倒地/晕倒（提示人工复核，不自动定性）
- sit_squat: 坐下/蹲下/系鞋带/拍照下蹲等正常动作
- stand_walk: 正常站立/行走
不做人脸识别、不做身份比对、不输出任何个人身份信息。
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from src.pose_mlp import PoseMLPClassifier

# COCO 17-keypoint skeleton pairs for visualization
SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

LABEL_ZH = {
    "fall": "疑似倒地(待复核)",
    "sit_squat": "坐/蹲正常动作",
    "stand_walk": "正常站立/行走",
}

COLOR_RGB = {
    "fall": (220, 38, 38),       # 红色告警提示
    "sit_squat": (37, 99, 235),  # 蓝色正常坐/蹲
    "stand_walk": (22, 163, 74), # 绿色正常站立/行走
}


@dataclass
class PersonDetection:
    person_idx: int
    bbox: List[float]          # [x1, y1, x2, y2]
    det_conf: float
    posture: str               # "fall" | "sit_squat" | "stand_walk"
    posture_zh: str
    aspect_ratio: float        # w / h
    torso_angle_deg: Optional[float]
    body_angle_deg: Optional[float]
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrameAnalysis:
    image_width: int
    image_height: int
    inference_ms: float
    persons: List[PersonDetection]
    fall_count: int
    sit_squat_count: int
    stand_walk_count: int
    has_fall: bool

    def to_dict(self) -> dict:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "inference_ms": round(self.inference_ms, 1),
            "persons": [p.to_dict() for p in self.persons],
            "fall_count": self.fall_count,
            "sit_squat_count": self.sit_squat_count,
            "stand_walk_count": self.stand_walk_count,
            "has_fall": self.has_fall,
        }


def _avg_valid(xy: np.ndarray, conf: np.ndarray, indices: List[int], min_conf: float = 0.25) -> Optional[np.ndarray]:
    pts = [xy[i] for i in indices if conf[i] >= min_conf and (xy[i][0] > 0 or xy[i][1] > 0)]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def _angle_from_vertical_deg(p_upper: np.ndarray, p_lower: np.ndarray) -> float:
    """
    计算从 p_upper 指向 p_lower 的向量与竖直向下方向 (0, 1) 的夹角（度，0~180）。
    0° = 竖直站立；90° = 水平躺卧；>90° = 头部低于髋/脚部。
    """
    dx = float(p_lower[0] - p_upper[0])
    dy = float(p_lower[1] - p_upper[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-3:
        return 0.0
    cos_val = max(-1.0, min(1.0, dy / norm))
    return math.degrees(math.acos(cos_val))


def classify_posture(
    bbox: Tuple[float, float, float, float],
    kp_xy: np.ndarray,
    kp_conf: np.ndarray,
    min_kp_conf: float = 0.25,
) -> Tuple[str, Optional[float], Optional[float], str]:
    """
    结合人体边界框宽高比与 17 关键点骨架几何，区分：
    1) fall（疑似倒地/晕倒）
    2) sit_squat（坐下/蹲下/系鞋带/拍照下蹲）
    3) stand_walk（正常站立/行走）
    """
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    aspect = bw / bh

    head = _avg_valid(kp_xy, kp_conf, [0, 1, 2, 3, 4], min_kp_conf)
    shoulder = _avg_valid(kp_xy, kp_conf, [5, 6], min_kp_conf)
    hip = _avg_valid(kp_xy, kp_conf, [11, 12], min_kp_conf)
    knee = _avg_valid(kp_xy, kp_conf, [13, 14], min_kp_conf)
    ankle = _avg_valid(kp_xy, kp_conf, [15, 16], min_kp_conf)

    upper = shoulder if shoulder is not None else head
    lower = ankle if ankle is not None else (knee if knee is not None else hip)

    torso_angle = _angle_from_vertical_deg(shoulder, hip) if (shoulder is not None and hip is not None) else None
    body_angle = _angle_from_vertical_deg(upper, lower) if (upper is not None and lower is not None) else None

    # 1. 强倒地特征：躯干严重倾斜/水平/倒置（>= 50°），或全身主轴倒置（>= 85°，如脚高于肩）
    if (torso_angle is not None and torso_angle >= 50.0) or (body_angle is not None and body_angle >= 85.0):
        t_str = f"{torso_angle:.0f}°" if torso_angle is not None else "N/A"
        b_str = f"{body_angle:.0f}°" if body_angle is not None else "N/A"
        return (
            "fall",
            round(torso_angle, 1) if torso_angle is not None else None,
            round(body_angle, 1) if body_angle is not None else None,
            f"躯干倾角 {t_str} / 全身倾角 {b_str} 呈水平或倒置状态，宽高比 {aspect:.2f}",
        )

    # 2. 全身主轴明显水平（>= 55°）且外框宽大于高（含摔倒后半撑地状态）
    if body_angle is not None and body_angle >= 55.0 and aspect >= 1.15:
        if torso_angle is None or torso_angle >= 25.0:
            return (
                "fall",
                round(torso_angle, 1) if torso_angle is not None else None,
                round(body_angle, 1),
                f"全身主轴倾角 {body_angle:.0f}° 且横向铺展(宽高比 {aspect:.2f})",
            )

    # 3. 宽高比显著大于 1.35（横向躺卧/蜷缩倒地）且躯干有一定倾斜或关键点遮挡
    if aspect >= 1.35:
        if torso_angle is None or torso_angle >= 30.0:
            return (
                "fall",
                round(torso_angle, 1) if torso_angle is not None else None,
                round(body_angle, 1) if body_angle is not None else None,
                f"人体横向展宽(宽高比 {aspect:.2f})且非直立躯干",
            )

    # 4. 坐下 / 蹲下 / 系鞋带 / 拍照下蹲判定（正常动作，防误报核心）
    # 特征：躯干保持直立或前倾(< 58°)，但膝盖弯曲导致髋-膝垂直落差压缩，或框体偏方(aspect >= 0.62)
    is_compressed_lower = False
    if shoulder is not None and hip is not None and knee is not None:
        torso_dy = max(1.0, abs(float(hip[1] - shoulder[1])))
        hip_knee_dy = abs(float(knee[1] - hip[1]))
        if hip_knee_dy / torso_dy < 0.62:
            is_compressed_lower = True

    if is_compressed_lower or aspect >= 0.62 or (torso_angle is not None and torso_angle >= 28.0):
        t_str = f"{torso_angle:.0f}°" if torso_angle is not None else "N/A"
        return (
            "sit_squat",
            round(torso_angle, 1) if torso_angle is not None else None,
            round(body_angle, 1) if body_angle is not None else None,
            f"躯干保持上扬/前倾({t_str})，判定为坐/蹲/弯腰正常动作",
        )

    # 5. 其余归为正常站立/行走
    t_str = f"{torso_angle:.0f}°" if torso_angle is not None else "N/A"
    return (
        "stand_walk",
        round(torso_angle, 1) if torso_angle is not None else None,
        round(body_angle, 1) if body_angle is not None else None,
        f"躯干直立({t_str})，宽高比 {aspect:.2f}",
    )


def _load_cn_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


class FallDetector:
    def __init__(
        self,
        model_path: str | Path,
        conf: float = 0.25,
        imgsz: int = 640,
        mlp_weights_path: Optional[str | Path] = None,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"离线模型权重不存在: {self.model_path}")
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(str(self.model_path))

        # Auto-load lightweight local PoseMLP classifier if present (~30KB, <0.5ms)
        default_mlp = self.model_path.parent / "pose_mlp.pt"
        mlp_path = Path(mlp_weights_path) if mlp_weights_path else default_mlp
        self.pose_mlp: Optional[PoseMLPClassifier] = (
            PoseMLPClassifier(mlp_path) if mlp_path.exists() else None
        )

    def render_annotated(
        self,
        image_bgr: np.ndarray,
        persons: List[PersonDetection],
        kps_xy: Optional[np.ndarray] = None,
        kps_conf: Optional[np.ndarray] = None,
        camera_location: str = "",
        timestamp_str: str = "",
        duration_sec: Optional[float] = None,
        threshold_sec: float = 10.0,
        alert_triggered: bool = False,
        vlm_badge: str = "",
    ) -> np.ndarray:
        h, w = image_bgr.shape[:2]
        vis_bgr = image_bgr.copy()

        if kps_xy is not None and kps_conf is not None:
            for idx, p in enumerate(persons):
                if idx >= len(kps_xy):
                    break
                kp_xy = kps_xy[idx]
                kp_c = kps_conf[idx]
                r, g, b = COLOR_RGB[p.posture]
                bgr_col = (b, g, r)
                for a, c in SKELETON_EDGES:
                    if kp_c[a] >= 0.25 and kp_c[c] >= 0.25:
                        pt1 = (int(kp_xy[a][0]), int(kp_xy[a][1]))
                        pt2 = (int(kp_xy[c][0]), int(kp_xy[c][1]))
                        if pt1 != (0, 0) and pt2 != (0, 0):
                            cv2.line(vis_bgr, pt1, pt2, bgr_col, 2, cv2.LINE_AA)
                for k_i in range(17):
                    if kp_c[k_i] >= 0.25:
                        pt = (int(kp_xy[k_i][0]), int(kp_xy[k_i][1]))
                        if pt != (0, 0):
                            cv2.circle(vis_bgr, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                            cv2.circle(vis_bgr, pt, 2, bgr_col, -1, cv2.LINE_AA)

        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(vis_rgb)
        draw = ImageDraw.Draw(pil_img, "RGBA")
        font_scale = max(14, min(22, int(w / 45)))
        font = _load_cn_font(font_scale)
        banner_font = _load_cn_font(max(15, font_scale))

        for p in persons:
            x1, y1, x2, y2 = p.bbox
            col = COLOR_RGB[p.posture]
            width_px = 4 if p.posture == "fall" else 2
            draw.rectangle([x1, y1, x2, y2], outline=col, width=width_px)

            tag = f"#{p.person_idx} {p.posture_zh} {int(p.det_conf * 100)}%"
            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(0, y1 - th - 8)
            draw.rectangle([x1, ty, x1 + tw + 10, ty + th + 6], fill=(*col, 220))
            draw.text((x1 + 5, ty + 2), tag, fill=(255, 255, 255, 255), font=font)

        if timestamp_str or camera_location:
            suffix = f" | {vlm_badge}" if vlm_badge else ""
            status_txt = (
                f"【疑似倒地提示 · 待人工复核】持续 {duration_sec:.1f}s (阈值 {threshold_sec:.0f}s){suffix}"
                if alert_triggered and duration_sec is not None
                else (
                    f"【检测到疑似倒地 · 计时中】当前 {duration_sec:.1f}s / {threshold_sec:.0f}s{suffix}"
                    if any(p.posture == "fall" for p in persons) and duration_sec is not None
                    else f"【正常监测中 · 无倒地提示】{suffix}"
                )
            )
            line2 = f"时间: {timestamp_str or '-'}  |  位置: {camera_location or '未指定点位'}"
            b1 = draw.textbbox((0, 0), status_txt, font=banner_font)
            b2 = draw.textbbox((0, 0), line2, font=font)
            bw_box = max(b1[2] - b1[0], b2[2] - b2[0]) + 24
            bh_box = (b1[3] - b1[1]) + (b2[3] - b2[1]) + 22
            bg_col = (185, 28, 28, 215) if alert_triggered else (15, 23, 42, 195)
            draw.rectangle([8, 8, 8 + bw_box, 8 + bh_box], fill=bg_col)
            draw.text((18, 14), status_txt, fill=(255, 255, 255, 255), font=banner_font)
            draw.text((18, 18 + (b1[3] - b1[1]) + 4), line2, fill=(226, 232, 240, 255), font=font)

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def detect_raw(self, image_bgr: np.ndarray) -> Tuple[FrameAnalysis, Optional[np.ndarray], Optional[np.ndarray]]:
        t0 = time.perf_counter()
        results = self.model.predict(
            source=image_bgr,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0

        h, w = image_bgr.shape[:2]
        res = results[0]
        persons: List[PersonDetection] = []
        kps_xy = None
        kps_conf = None

        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            boxes_conf = res.boxes.conf.cpu().numpy()
            kps_xy = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
            kps_conf = res.keypoints.conf.cpu().numpy() if (res.keypoints is not None and res.keypoints.conf is not None) else None

            for idx in range(len(boxes_xyxy)):
                x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[idx]]
                det_conf = float(boxes_conf[idx])
                kp_xy = kps_xy[idx] if kps_xy is not None else np.zeros((17, 2))
                kp_c = kps_conf[idx] if kps_conf is not None else np.zeros((17,))
                aspect = (x2 - x1) / max(1.0, (y2 - y1))

                if self.pose_mlp is not None:
                    posture, cls_prob, torso_ang, body_ang, probs = self.pose_mlp.predict(
                        (x1, y1, x2, y2), kp_xy, kp_c
                    )
                    # 物理防误报护栏：明显竖直站立/直立坐姿时，绝不允许误报为倒地
                    if posture == "fall" and aspect < 0.72 and (torso_ang is not None and torso_ang < 28.0) and (body_ang is None or body_ang < 32.0):
                        posture = "stand_walk" if aspect < 0.58 else "sit_squat"
                        reason = f"姿态小模型+物理直立护栏修正(倾角{torso_ang:.0f}°, 宽高比{aspect:.2f})"
                    elif posture == "fall" and probs[0] < 0.58 and aspect < 1.05 and (torso_ang is not None and torso_ang < 40.0):
                        posture = "sit_squat"
                        reason = f"边界坐/蹲动作保护(倒地概率{probs[0]*100:.0f}%, 倾角{torso_ang:.0f}°)"
                    else:
                        t_str = f"{torso_ang:.0f}°" if torso_ang is not None else "N/A"
                        reason = f"PoseMLP小模型(倒地{probs[0]*100:.0f}%/站立{probs[1]*100:.0f}%/坐蹲{probs[2]*100:.0f}%, 倾角{t_str})"
                    torso_ang = round(torso_ang, 1) if torso_ang is not None else None
                    body_ang = round(body_ang, 1) if body_ang is not None else None
                else:
                    posture, torso_ang, body_ang, reason = classify_posture((x1, y1, x2, y2), kp_xy, kp_c)

                persons.append(
                    PersonDetection(
                        person_idx=idx + 1,
                        bbox=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        det_conf=round(det_conf, 3),
                        posture=posture,
                        posture_zh=LABEL_ZH[posture],
                        aspect_ratio=round(aspect, 2),
                        torso_angle_deg=torso_ang,
                        body_angle_deg=body_ang,
                        reason=reason,
                    )
                )

        fall_count = sum(1 for p in persons if p.posture == "fall")
        sit_count = sum(1 for p in persons if p.posture == "sit_squat")
        stand_count = sum(1 for p in persons if p.posture == "stand_walk")

        analysis = FrameAnalysis(
            image_width=w,
            image_height=h,
            inference_ms=infer_ms,
            persons=persons,
            fall_count=fall_count,
            sit_squat_count=sit_count,
            stand_walk_count=stand_count,
            has_fall=fall_count > 0,
        )
        return analysis, kps_xy, kps_conf

    def analyze_bgr(
        self,
        image_bgr: np.ndarray,
        camera_location: str = "",
        timestamp_str: str = "",
        duration_sec: Optional[float] = None,
        threshold_sec: float = 10.0,
        alert_triggered: bool = False,
    ) -> Tuple[FrameAnalysis, np.ndarray]:
        analysis, kps_xy, kps_conf = self.detect_raw(image_bgr)
        out_bgr = self.render_annotated(
            image_bgr=image_bgr,
            persons=analysis.persons,
            kps_xy=kps_xy,
            kps_conf=kps_conf,
            camera_location=camera_location,
            timestamp_str=timestamp_str,
            duration_sec=duration_sec,
            threshold_sec=threshold_sec,
            alert_triggered=alert_triggered,
        )
        return analysis, out_bgr
