FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS dependencies
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 SCREENER_RUNTIME_DIR=/opt/runtime \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN useradd -m -u 1000 viewer
COPY requirements-demo.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.3.0+cpu
RUN pip install --no-cache-dir -r requirements-demo.txt && pip check

FROM dependencies AS demo
COPY config/ config/
COPY scripts/prepare_runtime.py scripts/
COPY utils/__init__.py utils/runtime_assets.py utils/screener.py utils/keywords.py utils/preprocessor.py utils/
RUN python scripts/prepare_runtime.py --matching-only && chmod -R a+rX,go-w /opt/runtime
COPY NOTICE.txt ./
COPY utils/evidence.py utils/
COPY app/__init__.py app/demo.py app/
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HOME=/home/viewer
USER viewer
EXPOSE 7860
CMD ["gunicorn","--bind","0.0.0.0:7860","--workers","1","--timeout","120","app.demo:create_app()"]
