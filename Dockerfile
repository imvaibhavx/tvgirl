FROM python:3.13-slim

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY --chown=user src/__init__.py src/__init__.py
COPY --chown=user src/api src/api
COPY --chown=user src/models/__init__.py src/models/aspects.py src/models/
COPY --chown=user artifacts artifacts

USER user
EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]