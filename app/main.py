"""
main.py — Application entry point.
Wires together Controllers, loads the Model at startup, serves Views.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.models.inference_model import inference_model
from app.controllers.report_controller import router as report_router
from app.controllers.history_controller import router as history_router

# ── App ────────────────────────────────────────────────
app = FastAPI(
    title="Turkish CT Radiology Report Generator",
    description="Upload a CT scan (.nii.gz or .npz) and get a Turkish radiology report.",
    version="1.0.0",
)

# ── Register Controllers (routes) ─────────────────────
app.include_router(report_router)
app.include_router(history_router)

# ── Serve View (static files + templates) ──────────────
VIEWS_DIR = Path(__file__).parent / "views"
app.mount("/static", StaticFiles(directory=str(VIEWS_DIR / "static")), name="static")


@app.get("/")
async def serve_frontend():
    """Serve the main HTML page (View layer)."""
    return FileResponse(str(VIEWS_DIR / "templates" / "index.html"))


# ── Startup Event: load model into GPU ─────────────────
@app.on_event("startup")
async def on_startup():
    """Load the inference model once when the server starts."""
    inference_model.load()
