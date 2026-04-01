#!/usr/bin/env bash
# quickstart.sh — bootstrap the self-hosted hybrid search system
# Usage: bash quickstart.sh

set -euo pipefail

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GREEN}[✓]${NC} $*"; }
warn()  { echo -e "${YELLOW}[!]${NC} $*"; }

echo ""
echo "  Self-Hosted Hybrid Search — Quick Start"
echo "  ───────────────────────────────────────"
echo ""

# 1. Copy .env
if [ ! -f .env ]; then
    cp .env.example .env
    info "Created .env from .env.example"
else
    warn ".env already exists — skipping"
fi

# 2. Start Docker services
if command -v docker &>/dev/null; then
    info "Starting Docker services (Qdrant, Quickwit, Ollama)..."
    docker compose up -d qdrant quickwit ollama
    echo "    Waiting for services to be healthy..."
    sleep 8

    # Pull Ollama model if not already present
    MODEL="${OLLAMA_MODEL:-llama3.1}"
    if ! docker exec ollama ollama list 2>/dev/null | grep -q "$MODEL"; then
        info "Pulling Ollama model: $MODEL (this may take a few minutes)..."
        docker exec ollama ollama pull "$MODEL"
    else
        info "Ollama model '$MODEL' already present"
    fi
else
    warn "Docker not found — skipping service startup"
    warn "Start Qdrant, Quickwit, and Ollama manually before proceeding"
fi

# 3. Install Python dependencies
info "Installing Python dependencies..."
pip install -q -r requirements.txt

# 4. Install package
pip install -q -e .

# 5. Create sample database
info "Creating sample SQLite database..."
python data/create_sample_db.py

# 6. Initialize indexes
info "Initializing Qdrant collections and Quickwit indexes..."
python -m hybrid_search.cli startup || warn "Startup failed — are Qdrant and Quickwit running?"

# 7. Index sample data
info "Indexing sample documents..."
python -m hybrid_search.cli ingest data/sample_docs/ || true

info "Indexing sample DB tables..."
python -m hybrid_search.cli ingest-db products || true
python -m hybrid_search.cli ingest-db orders   || true

# 8. Run tests
info "Running test suite..."
python run_tests.py

echo ""
echo "  ───────────────────────────────────────"
info "Setup complete!"
echo ""
echo "  Start chatting:   python -m hybrid_search.cli chat"
echo "  Start API server: python -m hybrid_search.cli serve"
echo "  API docs:         http://localhost:8000/docs"
echo ""
