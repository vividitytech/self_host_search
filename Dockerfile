FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only torch to keep image smaller; remove --index-url for GPU
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir -e .

# Pre-download embedding model so startup is instant
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Create sample DB
RUN python data/create_sample_db.py

EXPOSE 8000

ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "hybrid_search.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
