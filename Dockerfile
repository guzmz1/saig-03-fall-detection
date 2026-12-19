FROM python:3.12-slim

WORKDIR /app

# OpenCV & Chinese font support for offline alert screenshots
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

COPY app.py evaluate.py generate_demo_screenshots.py ./
COPY src ./src
COPY frontend ./frontend
COPY models ./models
COPY assets ./assets
COPY eval_report.json ONE_PAGE_REPORT.md README.md ./

RUN mkdir -p /app/data /app/alerts /app/demo_screenshots

ENV HOST=0.0.0.0
ENV PORT=8003
ENV NO_BROWSER=1

EXPOSE 8003

CMD ["python", "app.py"]
