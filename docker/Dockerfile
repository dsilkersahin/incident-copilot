FROM python:3.11-slim

WORKDIR /app

# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build the index at startup if it is missing (data/ and indexes/ are mounted volumes)
EXPOSE 8000
CMD ["sh", "-c", "[ -f indexes/default/chunks.jsonl ] || python -m src.ingest.build_index; uvicorn src.api.main:app --host 0.0.0.0 --port 8000"]
