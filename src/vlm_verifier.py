"""
本地多模态小模型 (VLM / LLM) 辅助复核模块（按需开关，100% 本地离线）
- 仅允许连接本机回环地址 (127.0.0.1 / localhost)，代码级锁死合规红线，绝不访问第三方云端接口
- 兼容 Ollama / LM Studio / llama.cpp / vLLM 等本地 OpenAI 兼容视觉接口
- 仅在 YOLO11-Pose 检测到疑似倒地或边界模糊姿态时按需触发，区分真倒地与系鞋带/拍照下蹲/坐姿休息
- 明确要求模型不做人脸识别、不输出任何个人身份信息
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, asdict
from typing import Optional
from urllib.parse import urlparse

import cv2
import httpx
import numpy as np

ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

SYSTEM_PROMPT = (
    "你是公共安全街区姿态辅助复核助手。只判断画面中人物的身体姿态，"
    "严禁进行人脸识别、严禁猜测或输出任何人物身份信息。"
    "请仔细区分：\n"
    "1) fall：人物明显倒地、晕倒、躺卧或摔倒在地面上；\n"
    "2) sit_squat：人物正常坐着（长椅/台阶/沙发/椅子）、蹲下、系鞋带、蹲下拍照或弯腰捡东西；\n"
    "3) stand_walk：人物正常站立或行走。\n"
    "只返回 JSON，不要输出其它文字，格式如下：\n"
    '{"posture": "fall|sit_squat|stand_walk", "confidence": 0.0-1.0, "reason": "简短中文姿态描述(20字内)"}'
)


@dataclass
class VLMVerifyResult:
    used: bool
    available: bool
    posture: Optional[str] = None
    confidence: Optional[float] = None
    reason: str = ""
    latency_ms: float = 0.0
    model: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def is_local_endpoint(base_url: str) -> bool:
    try:
        parsed = urlparse(base_url.strip())
        return parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in ALLOWED_LOCAL_HOSTS
    except Exception:
        return False


def check_local_vlm_health(base_url: str, timeout_s: float = 2.0) -> dict:
    if not is_local_endpoint(base_url):
        return {
            "ok": False,
            "error": "安全红线拦截：仅允许本机离线地址 (127.0.0.1 / localhost)，禁止连接第三方云端接口。",
            "models": [],
        }
    url = base_url.rstrip("/")
    # Support both /v1/models (OpenAI-compatible) and Ollama /api/tags
    try:
        with httpx.Client(timeout=timeout_s) as client:
            r = client.get(f"{url}/models")
            if r.status_code == 200:
                data = r.json()
                models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
                return {"ok": True, "models": models, "error": ""}
    except Exception as exc:
        return {
            "ok": False,
            "error": f"本机 VLM 服务未启动或不可达 ({url}): {exc}",
            "models": [],
        }
    return {"ok": False, "error": f"本机接口响应异常 ({url})", "models": []}


def is_borderline_or_fall(posture: str, aspect_ratio: float, torso_angle_deg: Optional[float]) -> bool:
    """
    判断该目标是否需要触发本地 VLM 二次复核：
    - 疑似倒地（fall）：复核以防复杂场景误报
    - 边界模糊的坐/蹲/弯腰（倾角 35°~55° 或 宽高比 0.95~1.40）：复核以防漏检真倒地
    """
    if posture == "fall":
        return True
    if torso_angle_deg is not None and 35.0 <= torso_angle_deg <= 55.0:
        return True
    if 0.95 <= aspect_ratio <= 1.40 and posture == "sit_squat":
        return True
    return False


def verify_crop_with_local_vlm(
    image_bgr: np.ndarray,
    bbox: list[float],
    base_url: str = "http://127.0.0.1:11434/v1",
    model_name: str = "qwen2.5vl:3b",
    timeout_s: float = 8.0,
) -> VLMVerifyResult:
    if not is_local_endpoint(base_url):
        return VLMVerifyResult(
            used=False,
            available=False,
            model=model_name,
            error="安全红线拦截：仅允许本机地址 (127.0.0.1 / localhost)",
        )

    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    pad_x = (x2 - x1) * 0.25
    pad_y = (y2 - y1) * 0.25
    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(w, int(x2 + pad_x))
    cy2 = min(h, int(y2 + pad_y))
    crop = image_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = image_bgr

    # Resize crop to max 512px for fast local VLM inference
    ch, cw = crop.shape[:2]
    scale = min(1.0, 512.0 / max(ch, cw))
    if scale < 1.0:
        crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return VLMVerifyResult(used=False, available=False, model=model_name, error="截图编码失败")

    img_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": 120,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请判断图中主要人物是否倒地/晕倒，还是正常坐/蹲/站立，仅输出 JSON。"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ],
    }

    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        return VLMVerifyResult(
            used=False,
            available=False,
            model=model_name,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            error=f"本地 VLM 未响应，已自动回退纯 YOLO11-Pose：{exc}",
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    # Extract JSON block from response
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return VLMVerifyResult(
            used=False,
            available=True,
            model=model_name,
            latency_ms=latency_ms,
            error="本地 VLM 输出格式无法解析，已保持姿态判定结果",
        )
    try:
        parsed = json.loads(m.group(0))
        posture = str(parsed.get("posture", "")).strip()
        if posture not in ("fall", "sit_squat", "stand_walk"):
            raise ValueError(f"invalid posture: {posture}")
        conf = float(parsed.get("confidence", 0.7))
        reason = str(parsed.get("reason", "本地小模型二次复核")).strip()
        return VLMVerifyResult(
            used=True,
            available=True,
            posture=posture,
            confidence=round(conf, 2),
            reason=reason,
            latency_ms=latency_ms,
            model=model_name,
        )
    except Exception as exc:
        return VLMVerifyResult(
            used=False,
            available=True,
            model=model_name,
            latency_ms=latency_ms,
            error=f"JSON 解析失败，保持姿态结果：{exc}",
        )
