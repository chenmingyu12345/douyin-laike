# ============================================================
# 抖音来客 AI 客服 - Docker 镜像
# ============================================================
FROM python:3.11-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖（faiss-cpu 可能需要）
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

# 确保必要的目录存在
RUN mkdir -p /app/docs /app/knowledge_base

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "webhook_server:app", "--host", "0.0.0.0", "--port", "8000"]
