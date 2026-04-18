"""
history_controller.py — CONTROLLER layer.
Endpoints for viewing past report generation results.
"""
import os
import json

from fastapi import APIRouter, HTTPException

from app.config import RESULTS_DIR
from app.models.schemas import HistoryResponse, HistoryItem

router = APIRouter(prefix="/api", tags=["history"])


@router.get("/history", response_model=HistoryResponse)
async def list_history():
    """List all previously generated reports."""
    reports = []

    if not os.path.exists(RESULTS_DIR):
        return HistoryResponse(total=0, reports=[])

    for fname in sorted(os.listdir(RESULTS_DIR), reverse=True):
        if not fname.endswith(".json"):
            continue
        filepath = os.path.join(RESULTS_DIR, fname)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            reports.append(
                HistoryItem(
                    id=data["id"],
                    filename=data["filename"],
                    report=data["report"],
                    generated_at=data["generated_at"],
                )
            )
        except Exception:
            continue

    return HistoryResponse(total=len(reports), reports=reports)


@router.get("/history/{report_id}")
async def get_report(report_id: str):
    """Get a single report by ID."""
    filepath = os.path.join(RESULTS_DIR, f"{report_id}.json")

    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Report not found.")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data


@router.delete("/history/{report_id}")
async def delete_report(report_id: str):
    """Delete a report by ID."""
    filepath = os.path.join(RESULTS_DIR, f"{report_id}.json")

    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Report not found.")

    os.remove(filepath)
    return {"status": "ok", "deleted": report_id}