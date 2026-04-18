"""
report_controller.py — CONTROLLER layer.
Three separate endpoints: upload chunks, preprocess, inference.
Each step reports its own timing so UI can update in real time.
"""
import os
import time
import uuid
import json
import shutil
from datetime import datetime

import torch
from fastapi import APIRouter, UploadFile, File, HTTPException, Form

from app.config import RESULTS_DIR, UPLOAD_DIR
from app.models.inference_model import inference_model
from app.models.preprocessing import preprocess_nifti, preprocess_npz
from app.models.schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["reports"])

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# In-memory store for preprocessed slices (short-lived, cleared after inference)
_slice_cache = {}


# ── 1. Chunked Upload ─────────────────────────────────
@router.post("/upload_chunk")
async def upload_chunk(
    file: UploadFile = File(...),
    upload_id: str = Form(...),
    chunk_index: int = Form(...),
    total_chunks: int = Form(...),
    filename: str = Form(...),
):
    """Receive a single chunk."""
    chunk_dir = os.path.join(UPLOAD_DIR, upload_id)
    os.makedirs(chunk_dir, exist_ok=True)

    chunk_path = os.path.join(chunk_dir, f"chunk_{chunk_index:04d}")
    content = await file.read()
    with open(chunk_path, "wb") as f:
        f.write(content)

    return {
        "status": "ok",
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "received_bytes": len(content),
    }


# ── 2. Preprocess ─────────────────────────────────────
@router.post("/preprocess")
async def preprocess(
    upload_id: str = Form(...),
    filename: str = Form(...),
    total_chunks: int = Form(...),
):
    """Merge chunks and preprocess into slices. Returns timing."""
    chunk_dir = os.path.join(UPLOAD_DIR, upload_id)
    if not os.path.exists(chunk_dir):
        raise HTTPException(status_code=400, detail="Upload not found.")

    # Merge chunks
    suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".npz"
    merged_path = os.path.join(chunk_dir, f"merged{suffix}")

    with open(merged_path, "wb") as out_f:
        for i in range(total_chunks):
            chunk_path = os.path.join(chunk_dir, f"chunk_{i:04d}")
            if not os.path.exists(chunk_path):
                raise HTTPException(status_code=400, detail=f"Missing chunk {i}")
            with open(chunk_path, "rb") as cf:
                out_f.write(cf.read())

    file_size_mb = round(os.path.getsize(merged_path) / 1024 / 1024, 1)

    # Preprocess
    t1 = time.time()
    if merged_path.endswith(".npz"):
        slices = preprocess_npz(merged_path)
    else:
        slices = preprocess_nifti(merged_path)
    preprocess_time = round(time.time() - t1, 1)
    print(f"[TIMING] Preprocessing: {preprocess_time}s ({len(slices)} slices)")

    # Cache slices for inference step
    _slice_cache[upload_id] = {
        "slices": slices,
        "filename": filename,
        "file_size_mb": file_size_mb,
        "num_slices": len(slices),
    }

    # Clean up chunks and merged file
    shutil.rmtree(chunk_dir, ignore_errors=True)

    return {
        "status": "ok",
        "preprocess_time_sec": preprocess_time,
        "num_slices": len(slices),
        "file_size_mb": file_size_mb,
    }


# ── 3. Inference ──────────────────────────────────────
@router.post("/inference")
async def inference(
    upload_id: str = Form(...),
):
    """Run inference on preprocessed slices. Returns report + timing."""
    if not inference_model.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    if upload_id not in _slice_cache:
        raise HTTPException(status_code=400, detail="No preprocessed data found. Run /preprocess first.")

    cached = _slice_cache[upload_id]
    slices = cached["slices"]
    filename = cached["filename"]
    file_size_mb = cached["file_size_mb"]
    num_slices = cached["num_slices"]

    # Inference
    t2 = time.time()
    report = inference_model.generate(slices)
    inference_time = round(time.time() - t2, 1)
    print(f"[TIMING] Inference: {inference_time}s ({len(report)} chars)")

    # Clean up cache
    del _slice_cache[upload_id]

    # Save result
    result_id = str(uuid.uuid4())[:8]
    generated_at = datetime.now().isoformat()

    result_data = {
        "id": result_id,
        "filename": filename,
        "num_slices": num_slices,
        "report": report,
        "generated_at": generated_at,
        "file_size_mb": file_size_mb,
        "inference_time_sec": inference_time,
    }

    result_path = os.path.join(RESULTS_DIR, f"{result_id}.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)

    return result_data


@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=inference_model.is_loaded,
        gpu_available=torch.cuda.is_available(),
    )