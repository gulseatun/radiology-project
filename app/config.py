"""
Application configuration — all paths and model settings in one place.
"""
import os
from pathlib import Path


# ── Paths ──────────────────────────────────────────────
BASE_DIR = Path("/home/ain479/scratch/CT-RATE")
LORA_DIR = BASE_DIR / "models/Medgemma1.5_full/checkpoint-1500"
UPLOAD_DIR = BASE_DIR / "api_uploads"
RESULTS_DIR = BASE_DIR / "api_results"

# ── Model ──────────────────────────────────────────────
MODEL_ID = "google/medgemma-1.5-4b-it"
HF_TOKEN = os.getenv("HF_TOKEN")

# ── Inference ──────────────────────────────────────────
MAX_NEW_TOKENS = 1024
MAX_SLICES = 16
SLICE_SIZE = 384
REPETITION_PENALTY = 1.1
NO_REPEAT_NGRAM_SIZE = 4

# ── Server ─────────────────────────────────────────────
HOST = "0.0.0.0"
PORT = 8000
