import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

# ── ANSI colors ───────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def ok(msg):      print(f"  {GREEN}✅ PASS{RESET}  {msg}")
def warn(msg):    print(f"  {YELLOW}⚠️  WARN{RESET}  {msg}")
def fail(msg):    print(f"  {RED}❌ FAIL{RESET}  {msg}")
def info(msg):    print(f"  {CYAN}ℹ️  INFO{RESET}  {msg}")
def section(t):   print(f"\n{BOLD}{t}{RESET}")

issues = []

# ── 1. MongoDB ────────────────────────────────────────────────────────────────
section("1/9  MongoDB connectivity")
try:
    from pymongo import MongoClient
    from app.config import settings
    client = MongoClient(settings.mongodb_url, serverSelectionTimeoutMS=3000)
    client.server_info()
    ok(f"MongoDB reachable at {settings.mongodb_url}")
except Exception as e:
    fail(f"Cannot connect to MongoDB: {e}")
    issues.append("MongoDB not running")
    client = None

# ── 2. Database + papers collection ──────────────────────────────────────────
section("2/9  Database & collections")
if client:
    try:
        db = client[settings.database_name]
        cols = db.list_collection_names()
        if "papers" in cols:
            ok(f"Database '{settings.database_name}' exists, 'papers' collection present")
        else:
            fail("Collection 'papers' missing. Run: python scripts/setup_database.py")
            issues.append("papers collection missing — run setup_database.py")
    except Exception as e:
        fail(f"Cannot read database: {e}")
        issues.append("Cannot read database")
else:
    warn("Skipped — MongoDB unreachable")

# ── 3. Paper count ────────────────────────────────────────────────────────────
section("3/9  Paper count")
if client:
    try:
        count = db.papers.count_documents({})
        if count > 0:
            ok(f"{count} papers in MongoDB")
        else:
            fail("No papers found. Run: python scripts/populate_data.py")
            issues.append("No papers — run populate_data.py")
    except Exception as e:
        fail(f"Cannot count papers: {e}")
        issues.append("Cannot count papers")
else:
    warn("Skipped — MongoDB unreachable")

# ── 4. Embedded papers ────────────────────────────────────────────────────────
section("4/9  Embedded papers")
if client:
    try:
        emb_count = db.papers.count_documents({"embedding": {"$exists": True, "$ne": None}})
        if emb_count > 0:
            ok(f"{emb_count} papers have embeddings")
            if emb_count < count * 0.5:
                warn(
                    f"Only {emb_count}/{count} papers embedded. "
                    "Re-run populate_data.py to embed the rest."
                )
        else:
            fail("No papers have embeddings. Re-run: python scripts/populate_data.py")
            issues.append("No embedded papers — re-run populate_data.py")
    except Exception as e:
        fail(f"Cannot check embeddings: {e}")
else:
    warn("Skipped — MongoDB unreachable")

# ── 5. FAISS index file ───────────────────────────────────────────────────────
section("5/9  FAISS index file")
try:
    from app.config import settings as _s
    idx_path = _s.faiss_index_path
    if os.path.exists(idx_path):
        size_kb = os.path.getsize(idx_path) // 1024
        if size_kb > 0:
            ok(f"FAISS index found: {idx_path} ({size_kb} KB)")
        else:
            fail(f"FAISS index file is empty: {idx_path}")
            issues.append("FAISS index empty — run build_index.py")
    else:
        fail(f"FAISS index not found at: {idx_path}")
        info("Run: python scripts/build_index.py")
        issues.append("FAISS index missing — run build_index.py")
except Exception as e:
    fail(f"Cannot check FAISS index path: {e}")
    issues.append("Cannot determine FAISS index path")

# ── 6. Model cache ────────────────────────────────────────────────────────────
section("6/8  Model cache (HuggingFace)")

REQUIRED_MODELS = [
    ("sentence-transformers/all-mpnet-base-v2", "Embedding model (sentence-transformers)"),
    ("cross-encoder/nli-deberta-v3-small",       "Faithfulness NLI scorer"),
]

def _model_is_cached(model_id: str) -> bool:
    home = os.path.expanduser("~")
    hf_root = os.path.expanduser(
        os.getenv("HF_HOME", os.path.join(home, ".cache", "huggingface"))
    )
    st_root = os.path.join(home, ".cache", "torch", "sentence_transformers")
    model_name_only = model_id.split("/")[-1]
    slug = model_id.replace("/", "--")

    candidates = [
        # HuggingFace Hub standard path
        os.path.join(hf_root, "hub", f"models--{slug}"),
        # sentence-transformers: full ID with slashes→underscores
        os.path.join(st_root, model_id.replace("/", "_")),
        # sentence-transformers: model name only (most common on Windows)
        os.path.join(st_root, model_name_only),
        # sentence-transformers: all hyphens→underscores variant
        os.path.join(st_root, model_id.replace("/", "_").replace("-", "_")),
        # HF hub with name only (no org)
        os.path.join(hf_root, "hub", f"models--{model_name_only}"),
        # Windows %APPDATA% alternative HF cache
        os.path.join(os.getenv("APPDATA", ""), "huggingface", "hub", f"models--{slug}"),
    ]
    return any(os.path.isdir(p) for p in candidates if p)

for model_id, description in REQUIRED_MODELS:
    if _model_is_cached(model_id):
        ok(f"{model_id}  ({description})")
    else:
        fail(f"NOT cached: {model_id}  ({description})")
        info(f"  Run: python scripts/download_models.py")
        issues.append(f"Model not downloaded: {model_id}")

# ── 7. GPU detection ──────────────────────────────────────────────────────────
section("7/8  GPU (CUDA)")
try:
    import torch
    if torch.cuda.is_available():
        ok(f"GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        warn("No CUDA GPU detected — system will run on CPU (slower inference)")
        info("CPU is fine for demo; embedding and summarization will be slower")
except ImportError:
    warn("PyTorch not installed — cannot check GPU")
    issues.append("PyTorch missing")

# ── 8. VRAM ───────────────────────────────────────────────────────────────────
section("8/8  VRAM (≥ 2 GB free recommended)")
try:
    import torch
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_gb  = free_bytes  / (1024 ** 3)
        total_gb = total_bytes / (1024 ** 3)
        if free_gb >= 3.0:
            ok(f"VRAM free: {free_gb:.1f} GB / {total_gb:.1f} GB total")
        elif free_gb >= 1.5:
            warn(
                f"VRAM free: {free_gb:.1f} GB / {total_gb:.1f} GB — "
                "marginal. Close other GPU processes before running."
            )
            issues.append(f"Low VRAM: {free_gb:.1f} GB free (recommend ≥ 3 GB)")
        else:
            fail(
                f"VRAM free: {free_gb:.1f} GB / {total_gb:.1f} GB — "
                "too low for embedding model"
            )
            issues.append(f"Insufficient VRAM: {free_gb:.1f} GB free")
    else:
        info("No GPU — VRAM check skipped")
except Exception as e:
    warn(f"Cannot check VRAM: {e}")
except ImportError:
    warn("PyTorch not installed")

# ── 9. Backend API ────────────────────────────────────────────────────────────
section("9/8  Backend API (localhost:8000)")
try:
    import requests
    backend_url = os.getenv("API_URL", "http://localhost:8000")
    r = requests.get(f"{backend_url}/health", timeout=5)
    if r.status_code == 200:
        ok(f"Backend reachable at {backend_url}/health → HTTP {r.status_code}")
        try:
            rs = requests.get(f"{backend_url}/api/v1/status", timeout=5)
            if rs.status_code == 200:
                status = rs.json()
                models_loaded = status.get("models_loaded", {})
                info(f"Models currently loaded: {models_loaded}")
        except Exception:
            pass
    else:
        fail(f"Backend returned HTTP {r.status_code}")
        issues.append(f"Backend unhealthy: HTTP {r.status_code}")
except requests.exceptions.ConnectionError:
    fail("Cannot connect to backend. Start it with: uvicorn app.main:app --reload")
    issues.append("Backend not running — start with uvicorn")
except ImportError:
    warn("requests not installed in this environment")

# ── Final summary ─────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
if not issues:
    print(f"{GREEN}{BOLD}  ✅ READY FOR DEMO — all checks passed{RESET}")
else:
    print(f"{RED}{BOLD}  ❌ {len(issues)} issue(s) found:{RESET}")
    for i, issue in enumerate(issues, 1):
        print(f"     {i}. {issue}")
    print()
    print("  Fix the issues above, then re-run this script.")
print("=" * 55)

sys.exit(0 if not issues else 1)