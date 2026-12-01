import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

QUALITY_MODEL_PATH = MODEL_DIR / "doc_quality1.keras"
CATEGORY_MODEL_PATH = MODEL_DIR / "doc_category1.keras"
VALID_ID_MODEL_PATH = MODEL_DIR / "valid_id1.keras"

# ---------- Ollama ----------
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:3b-instruct"
)

OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "300"))
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))

# Correspondance exacte avec les classes du modèle VGG
DOCUMENT_TYPES = {
    0: "acte de naissance",
    1: "Attestation de baccalauréat",
    2: "Certificat de nationalité",
    3: "Relevé de notes",
}

# ---------- Seuils ----------
QUALITY_THRESHOLD = 0.5
CLASSIFICATION_THRESHOLD = 0.80
ID_PHOTO_THRESHOLD = 0.5

# ---------- OCR -> texte envoyé au LLM ----------
OCR_MIN_CONFIDENCE = 0.3
OCR_MAX_LINES = 60
OCR_MAX_CHARS = 3000

# ---------- API ----------
MAX_CONTENT_LENGTH = 10 * 1024 * 1024

# Origines autorisées (séparées par des virgules). En production : l'URL de ton frontend.
CORS_ORIGINS = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()
]
