#!/usr/bin/env bash
set -e

echo "============================================================"
echo "  #03 街区人员倒地/晕倒离线识别提示系统 — 一键部署脚本"
echo "============================================================"

if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  echo "[1/2] 检测到 Docker Compose，开始构建并后台启动服务..."
  docker compose up -d --build
  echo "[2/2] 部署完成！访问地址: http://<服务器公网IP>:8003"
else
  echo "[1/2] 未检测到 Docker，使用本地 Python 环境启动..."
  pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
  echo "[2/2] 启动服务（0.0.0.0:8003）..."
  HOST=0.0.0.0 PORT=8003 NO_BROWSER=1 python3 app.py
fi
