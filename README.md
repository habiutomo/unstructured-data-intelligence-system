# Unstructured Data Intelligence System (UDIS)

Sistem inteligensi data tidak terstruktur multi-modal dengan integrasi LLM lokal (Ollama).

## Fitur Utama

- **Multi-Modal Processing**: Teks, Dokumen (PDF, DOCX, PPTX, XLSX), Gambar (OCR), Audio (Speech-to-text), Video
- **NLP Analysis**: Sentiment analysis, keyword extraction, entity recognition
- **Document Classification**: Klasifikasi otomatis berdasarkan konten
- **Semantic Search**: Pencarian berdasarkan makna dengan vector embeddings
- **Local LLM Integration**: Menggunakan Ollama untuk analisis lanjutan
- **REST API**: FastAPI dengan endpoint lengkap
- **CLI Tool**: Command-line interface untuk penggunaan langsung

## Arsitektur

```
udis/
├── core/           # Config, models, utilities
├── processors/     # Text, document, image, audio, video processors
├── llm/           # Local LLM integration (Ollama)
├── search/        # Semantic search & vector store
├── api/           # FastAPI REST API
└── cli/           # Command-line interface
```

## Instalasi

### 1. Clone & Install

```bash
git clone <repository-url>
cd unstructured-data-intelligence-system
pip install -e ".[dev]"
```

### 2. Install Spacy Model

```bash
python -m spacy download en_core_web_sm
```

### 3. Install System Dependencies

```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr ffmpeg libmagic1

# macOS
brew install tesseract ffmpeg libmagic

# Windows
# Download Tesseract dari https://github.com/UB-Mannheim/tesseract/wiki
```

### 4. Setup Ollama

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull models
ollama pull llama3.1
ollama pull nomic-embed-text
```

## Penggunaan

### CLI

```bash
# Process file
udis process document.pdf

# Process text
udis process-text "Text analysis sample"

# Batch process
udis batch ./documents/

# Search
udis search "artificial intelligence"

# LLM generate
udis generate "Explain machine learning"

# Start API server
udis serve
```

### REST API

```bash
# Start server
python -m udis.api.main

# Process file
curl -X POST http://localhost:8000/process/file \
  -F "file=@document.pdf"

# Process text
curl -X POST "http://localhost:8000/process/text?text=Hello+world"

# Search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "machine learning", "top_k": 5}'

# LLM generate
curl -X POST "http://localhost:8000/llm/generate?prompt=Explain+AI"
```

### Python

```python
import asyncio
from udis.processors.pipeline import ProcessingPipeline
from udis.search.semantic_search import SemanticSearch

# Process file
pipeline = ProcessingPipeline()
result = asyncio.run(pipeline.process_file(Path("document.pdf")))
print(result.text_analysis.keywords)

# Semantic search
search = SemanticSearch()
results = asyncio.run(search.search_simple("machine learning"))
for r in results:
    print(f"{r.filename}: {r.score}")
```

## Docker

```bash
# Build and run
docker-compose up -d

# Access API
curl http://localhost:8000/health
```

## Konfigurasi

Edit `config/settings.yaml` untuk mengubah pengaturan:

- **LLM**: Model, temperature, timeout
- **OCR**: Tesseract languages
- **Audio**: Whisper model
- **Search**: Vector store, similarity threshold
- **Storage**: Directory paths

## Testing

```bash
pytest tests/ -v
```

## API Endpoints

| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| GET | `/` | Health check |
| POST | `/process/file` | Process uploaded file |
| POST | `/process/text` | Process raw text |
| POST | `/process/batch` | Batch process files |
| POST | `/search` | Semantic search |
| GET | `/search/simple` | Simple search |
| DELETE | `/documents/{id}` | Delete document |
| POST | `/llm/generate` | LLM text generation |
| POST | `/llm/summarize` | Text summarization |
| POST | `/llm/chat` | LLM chat |

## License

MIT
