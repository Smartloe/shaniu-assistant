FROM python:3.12-slim

WORKDIR /app

# 先装依赖再拷源码，利用构建缓存
COPY pyproject.toml README.md ./
COPY app ./app
COPY skills ./skills
RUN pip install --no-cache-dir .

# 数据目录（SQLite）挂载为卷
RUN mkdir -p /app/data
VOLUME ["/app/data"]

EXPOSE 8000
ENV HOST=0.0.0.0 PORT=8000 DB_PATH=data/shaniu.db

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["shaniu-assistant"]
