# DocuMind-AI

**Intelligent Document Processing & Research Platform**

DocuMind-AI is an AI-powered platform for extracting structured data from PDFs, validating information, detecting conflicts across documents, and conducting RAG-based research with evidence-grounded answers.

## Features

- **PDF Ingestion**: Extract text, tables, and OCR from PDF documents
- **AI Extraction**: Convert unstructured PDF data into structured JSON using Groq LLMs
- **Validation**: Schema validation, data quality checks, and cross-document conflict detection
- **RAG Research**: Ask questions across your document corpus with page-level citations
- **Paper Comparison**: Compare research papers side-by-side
- **Human Review**: Approve, edit, or reject extracted data with full audit trails
- **Excel Export**: Download structured data as formatted Excel files
- **Streamlit UI**: Interactive dashboard for all operations

## Quick Start

```bash
# Clone and setup
git clone <repo-url>
cd DocuMind-AI
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env with your API keys

# Initialize database
python scripts/setup_database.py

# Run the application
python run.py
```

- **API**: http://localhost:8000/docs
- **UI**: http://localhost:8501

## Architecture

- **Backend**: FastAPI + SQLAlchemy + LangGraph
- **AI**: Groq API (Llama 3.1)
- **RAG**: Sentence Transformers + FAISS
- **Frontend**: Streamlit
- **Export**: OpenPyXL

## Project Structure

See the full directory layout in the project root.

## License

MIT
