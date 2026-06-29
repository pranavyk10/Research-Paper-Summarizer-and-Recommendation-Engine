# SETUP & RUN GUIDE — Research Paper Summarizer and Recommendation Engine

## Prerequisites
- **Python**: v3.11 recommended.
- **Node.js**: v18+ recommended (for the Next.js frontend web app).
- **MongoDB**: Installed locally or running via Docker.
- **Groq API Key**: Primary LLM for RAG & summarization (configured in backend/.env).
- **Gemini API Key** (optional): Secondary LLM fallback — large context, free tier.
- **OpenRouter API Key** (optional): Tertiary LLM fallback — free models when others rate-limit.

---

## 1. Start MongoDB
Make sure MongoDB is running before proceeding.

### Option A: Run MongoDB Locally
```bash
# If installed locally as a service or run manually:
mongod --dbpath ./data
```

### Option B: Run MongoDB via Docker (Recommended)
```bash
docker run -d --name mongodb -p 27017:27017 mongo:latest
```

---

## 2. Set Up Python Virtual Environment
Run the following from the project root directory:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (Command Prompt):
venv\Scripts\activate.bat
# On Windows (PowerShell):
venv\Scripts\Activate.ps1
# On macOS / Linux:
source venv/bin/activate
```

---

## 3. Install Dependencies & Configure Environment

```bash
# Upgrade pip
python -m pip install --upgrade pip

# Install Python requirements from root
pip install -r requirements.txt

# Create / configure backend env file
# Ensure backend/.env exists with at least one LLM provider key:
# Example backend/.env:
#   GROQ_API_KEY=your-groq-api-key
#   GEMINI_API_KEY=your-gemini-api-key
#   OPENROUTER_API_KEY=your-openrouter-api-key
#   LLM_PROVIDER_ORDER=groq,gemini,openrouter
#   MONGODB_URL=mongodb://localhost:27017
#   EMBEDDING_DEVICE=cpu
```

---

## 4. Run DB Setup, Model Pre-download, and Data Seeding (IN ORDER)
Run these scripts from the project root directory:

```bash
# Step 1: Initialize MongoDB database and create collections/indexes
python scripts/setup_database.py

# Step 2: Pre-download and cache HuggingFace models locally (~2.7GB)
python scripts/download_models.py

# Step 3: Fetch initial papers from arXiv and generate embeddings
python scripts/populate_data.py

# Step 4: Build the local FAISS index for paper recommendations
python scripts/build_index.py
```

---

## 5. Verify the Setup
Run the diagnostics script to check database connectivity, embeddings, index status, and cached models:

```bash
python scripts/verify_setup.py
```

---

## 6. Run the Application

You will need two terminal windows open:

### Terminal 1: Start the Backend FastAPI Service
Ensure your virtual environment is active, then:
```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
- Backend Swagger API Docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

### Terminal 2: Start the Next.js Frontend Web App
```bash
cd frontend-web
npm install     # Run once on first launch
npm run dev
```
- Frontend Web App URL: http://localhost:3000

---

## 7. (Optional) Run Legacy Streamlit UI
If you wish to run the legacy Streamlit UI instead of the Next.js frontend:
```bash
cd frontend
streamlit run streamlit_app.py
```

