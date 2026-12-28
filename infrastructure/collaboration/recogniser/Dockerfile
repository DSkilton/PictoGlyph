FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY server.py recogniser_model.py ./
USER 10001:10001
EXPOSE 8091
CMD ["python","-m","uvicorn","server:app","--host","0.0.0.0","--port","8091","--no-access-log","--log-level","warning","--limit-concurrency","8","--timeout-keep-alive","2"]
