FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS dependencies
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 SCREENER_RUNTIME_DIR=/opt/runtime \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN useradd -m -u 1000 viewer
RUN python -m pip install --no-cache-dir pip==26.2 setuptools==84.1.0
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu
COPY requirements-common.txt requirements-demo.txt ./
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
