FROM python:3.12-slim
WORKDIR /app
ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu fastapi==0.115.12 'uvicorn[standard]==0.34.2' pydantic==2.11.4 numpy==2.2.6 scikit-learn==1.6.1 'torch==2.7.0+cpu'
COPY backend/app/ml.py ./worker_ml.py
COPY shared ./shared
COPY worker/app ./worker_app
ENV PYTHONPATH=/app
EXPOSE 8001
CMD ["uvicorn", "worker_app.main:app", "--host", "0.0.0.0", "--port", "8001"]
