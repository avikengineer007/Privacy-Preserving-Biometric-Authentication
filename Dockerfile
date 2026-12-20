FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY crypto/ ./crypto/
COPY nodes/ ./nodes/
COPY client/ ./client/
COPY attacks/ ./attacks/
COPY eval/ ./eval/
COPY scripts/ ./scripts/

EXPOSE 8000
