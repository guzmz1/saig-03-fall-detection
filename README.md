# #03 街区人员倒地、晕倒本地离线识别提示系统

> 发单方：江岸区公安分局 ｜ 验收导师席：T01 公共安全视觉 AI  
> 合规声明：**不做人脸识别、不做身份比对、不输出任何个人身份信息；所有识别结果仅作“提示”，进入人工复核，不自动定性、不自动处置；100% 支持本地离线运行，绝不向第三方云端上传图片。**

---

## 一、项目亮点与功能概览

1. **高精度抗误报检测引擎（YOLO11s-Pose + PoseMLP 小模型 + 物理直立护栏）**
   - 提取 17 个人体骨架关键点与 59 维尺度无关几何特征，精准区分 **疑似倒地/晕倒** 与 **坐下、蹲下、系鞋带、拍照下蹲、正常行走** 等动作。
   - 内置**本地多模态小模型 (VLM/LLM) 辅助复核开关**（默认关闭，按需开启；代码层锁死仅允许 `127.0.0.1` 本机离线接口，如本机 Ollama `qwen2.5vl:3b`）。
2. **持续超时提示机制（默认 10 秒）与完整告警要素**
   - 按摄像头点位累计连续倒地时长；中途恢复站立/蹲坐自动清零；持续达到阈值（默认 10 秒）后立即生成含 **告警标注截图、精确时间、摄像头位置、持续时长** 的提示卡片，进入人工复核队列。
3. **前后端分离 + 真实 SQLite 数据库持久化**
   - 后端提供标准 RESTful API（`app.py` + `src/`，已配置 CORS），前端独立位于 `frontend/`（`index.html` + `css/style.css` + `js/app.js`）。
   - 使用真实 **SQLite 数据库（`data/fall_monitor.db`）** 持久化 3 张规范表：`cameras`（点位表）、`alerts`（提示与人工复核表）、`detection_logs`（检测审计流水表）。
4. **明暗主题切换 + 手机端完整适配**
   - 支持一键切换深色/浅色主题（`localStorage` 持久化记忆）。
   - 手机端自动切换为三标签导航（选图与配置 / 识别画面 / 提示与复核），支持手机相册选图或直接拍照上传。

---

## 二、自测与验收指标达成情况

| 验收指标 | 验收标准 | 5 折交叉验证（374 张未见图） | 独立留出 `val` 集（111 张） | 状态 |
| :--- | :---: | :---: | :---: | :---: |
| **倒地事件召回率** | ≥ 85% | **88.73%** (181/204) | **87.50%** (63/72) | ✅ 达标 |
| **蹲、坐等正常动作误报率** | ≤ 10% | **8.49%** (9/106) | **0.00%** (0/17) | ✅ 达标 |
| **正常站立/行走误报率** | — | **3.26%** | **0.00%** (0/22) | ✅ 达标 |
| **单图平均耗时（纯 CPU）** | — | ~50 ms | **50.2 ms** (P95: 64.8 ms) | ✅ 极快 |
| **从倒地到提示总延迟** | ≤ 15 秒 | 视频实测：**10.05 秒** | 视频实测：**10.05 秒** | ✅ 达标 |

---

## 三、模型、数据集来源、许可证与引用

### 1. 模型来源与链接
- **Ultralytics YOLO11s-Pose (`models/yolo11s-pose.pt`)**
  - 官方仓库：<https://github.com/ultralytics/ultralytics>
  - 权重下载：<https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-pose.pt>
  - 许可证：**AGPL-3.0**
  - 引用：
    ```bibtex
    @software{yolo11_ultralytics,
      author = {Glenn Jocher and Jing Qiu},
      title = {Ultralytics YOLO11},
      version = {11.0.0},
      year = {2024},
      url = {https://github.com/ultralytics/ultralytics},
      license = {AGPL-3.0}
    }
    ```
- **PoseMLP 轻量姿态分类小模型 (`models/pose_mlp.pt`, 29.4 KB)**
  - 来源：本项目基于 PyTorch 自研训练（源码见 `src/pose_mlp.py` 与 `train_pose_mlp.py`），输入为 YOLO11s-Pose 输出的 59 维归一化骨架几何特征。
  - 许可证：**MIT License**
- **可选本地多模态小模型接口（按需开关，默认关闭）**
  - 兼容本机离线运行的 OpenAI 兼容视觉接口（如 Ollama <https://ollama.com/> + Qwen2.5-VL <https://github.com/QwenLM/Qwen2.5-VL>，Apache-2.0）。

### 2. 数据集来源与链接
- **DeZan/fall-detection（倒地 / 坐蹲 / 站立行走三类公开数据集）**
  - 官方链接：<https://huggingface.co/datasets/DeZan/fall-detection>
  - 许可证：**MIT License**
  - 用途：`train` 集（374 张）用于训练 `PoseMLP` 并做 5 折交叉验证；`val` 集（111 张，位于 `assets/fall_dataset/`）作为独立留出集运行客观自测。
- **街区正常行走对照图 (`assets/street_normal/01_normal_pedestrian_street.jpg`)**
  - 来源：AI 合成俯拍步行街景（非真实监控，无真实人物肖像隐私）。

---

## 四、目录结构

```text
D:\03\
├── app.py                        # FastAPI 后端服务入口（含 CORS、SQLite、静态托管）
├── evaluate.py                   # 111 张独立验证集离线自测脚本
├── train_pose_mlp.py             # PoseMLP 轻量姿态模型训练与 5 折交叉验证脚本
├── test_delivery_check.py        # 未见图泛化 + 3 段视频流 10s 时序 + 安全红线综合测试
├── generate_demo_screenshots.py  # 一键生成 5 张关键演示截图
├── start.bat                     # Windows 本地一键启动脚本（自动打开浏览器）
├── deploy.sh                     # Linux / 云服务器一键部署脚本
├── Dockerfile                    # 容器镜像构建文件
├── docker-compose.yml            # Docker Compose 一键编排
├── requirements.txt              # Python 依赖清单
├── ONE_PAGE_REPORT.md            # 交付物：一页说明文档
├── frontend/                     # 独立前端（支持前后端分离部署、明暗主题、手机适配）
│   ├── index.html
│   ├── css/style.css
│   └── js/app.js
├── src/                          # 后端核心模块
│   ├── detector.py               # YOLO11s-Pose + PoseMLP + 物理护栏 + 中文标注渲染
│   ├── pose_mlp.py               # 59 维骨架特征提取与 PyTorch MLP 模型
│   ├── database.py               # SQLite 数据库持久化层（cameras / alerts / detection_logs）
│   ├── alert_manager.py          # 持续 10 秒倒地计时状态机与复核管理
│   └── vlm_verifier.py           # 本地 VLM/LLM 小模型按需辅助复核（仅允许 127.0.0.1）
├── models/                       # 离线模型权重（yolo11s-pose.pt, pose_mlp.pt）
├── data/                         # SQLite 数据库文件（fall_monitor.db）
├── alerts/                       # 实时触发的告警截图存储目录
├── demo_screenshots/             # 交付物：5 张关键演示截图
└── assets/                       # 开源验证集、正常街景对照图与测试视频
```

---

## 五、快速运行与一键部署

### 1. Windows 本地离线一键启动
双击 `start.bat`，或在终端执行：
```powershell
python app.py
```
自动打开浏览器访问 `http://127.0.0.1:8003`。

### 2. Linux 云服务器 / Docker 一键部署
```bash
chmod +x deploy.sh
./deploy.sh
```
或直接使用 Docker Compose：
```bash
docker compose up -d --build
```
部署完成后可通过 `http://<服务器IP>:8003` 独立访问（支持 PC 与手机浏览器）。

### 3. 硬件要求
- **最低配置（纯 CPU 离线）**：4 核 x86_64 CPU、4GB 内存（单图推理约 50ms，无需独立显卡）。
- **可选加速（开启本地 VLM 开关时）**：推荐 8GB 及以上显存 NVIDIA GPU + 本机 Ollama。

---

## 工程审查合规与 AI 辅助开发声明

- **工程审查达标项**：本项目具备完整前后端代码结构（前端不直连数据库，统一经后端 API 交互）、真实 **SQLite** 本地数据持久化、**明暗主题切换**与**手机端响应式适配**，并提供一键启动脚本。
- **核心技术栈**：YOLO11-pose / RTMPose 骨架关键点 + 局部姿态分类器 + SQLite。
- **AI 辅助开发声明**：本项目在架构设计、前后端代码迭代、文档整理与演示样图制作过程中使用了生成式 AI（GPT 等工具）辅助开发；所有核心推理与持久化逻辑均由作者在本地真实运行验证。演示用合成图均显式标注「AI 生成」。
- **隐私与使用红线**：100% 本地离线运行，绝不上传第三方云端；**不做人脸识别、不做身份比对、不做自动定性与处置**，所有结果仅作人工复核辅助提示，禁用真实监控图片。
