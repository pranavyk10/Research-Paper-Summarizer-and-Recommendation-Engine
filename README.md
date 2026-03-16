# AI Research Paper Summarizer & Recommendation Engine

AI-powered system for discovering, summarizing, and getting recommendations for research papers.

## Features

- 🔍 Search papers from arXiv
- 📝 AI-powered summarization
- 🎯 Intelligent recommendations
- 💾 MongoDB storage
- 🚀 Fast vector search with FAISS

## Quick Start

### Prerequisites

- Python 3.10+
- MongoDB
- 8GB+ RAM

### Installation

1. Clone repository:
\`\`\`bash
git clone <your-repo>
cd research-paper-ai
\`\`\`

2. Setup backend:
\`\`\`bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
\`\`\`

3. Setup MongoDB:
\`\`\`bash
# Install MongoDB and start service
sudo systemctl start mongod
\`\`\`

4. Configure environment:
\`\`\`bash
cp .env.example .env
# Edit .env with your settings
\`\`\`

5. Initialize system:
\`\`\`bash
python ../scripts/setup_database.py
python ../scripts/download_models.py
python ../scripts/populate_data.py
python ../scripts/build_index.py
\`\`\`

6. Run backend:
\`\`\`bash
cd backend
python -m app.main
\`\`\`

7. Run frontend (new terminal):
\`\`\`bash
cd frontend
pip install -r requirements.txt
streamlit run streamlit_app.py
\`\`\`

8. Access:
- API: http://localhost:8000
- UI: http://localhost:8501
- Docs: http://localhost:8000/docs

## Usage

See [docs/USAGE.md](docs/USAGE.md)

## License

MIT
\`\`\`

---

## 🎯 STEP 7: Running Everything

### 7.1 Complete Setup Sequence

