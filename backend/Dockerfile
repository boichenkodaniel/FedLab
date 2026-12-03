FROM python:3.12-slim
WORKDIR /app
ENV PYTHONPATH=/app/backend:/app
ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu fastapi==0.115.12 'uvicorn[standard]==0.34.2' pydantic==2.11.4 sqlalchemy==2.0.41 alembic==1.15.2 'psycopg[binary]==3.2.9' httpx==0.28.1 numpy==2.2.6 scikit-learn==1.6.1 'torch==2.7.0+cpu'
COPY backend/pyproject.toml ./backend/pyproject.toml
COPY backend/app ./backend/app
COPY backend/alembic ./backend/alembic
COPY backend/alembic.ini ./backend/alembic.ini
COPY shared ./shared
EXPOSE 8000
CMD ["sh", "-c", "alembic -c /app/backend/alembic.ini upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
