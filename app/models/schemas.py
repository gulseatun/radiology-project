"""
schemas.py — Pydantic models for request/response validation.
Defines the data contracts between Controller and View layers.
"""
from pydantic import BaseModel
from typing import Optional
from datetime import datetime


# ── Response Schemas ───────────────────────────────────

class ReportResponse(BaseModel):
    """Response returned after report generation."""
    status: str
    filename: str
    num_slices: int
    report: str
    generated_at: str
    inference_time_sec: float


class HealthResponse(BaseModel):
    """Response for health check endpoint."""
    status: str
    model_loaded: bool
    gpu_available: bool


class HistoryItem(BaseModel):
    """Single item in report history."""
    id: str
    filename: str
    report: str
    generated_at: str


class HistoryResponse(BaseModel):
    """Response for history listing."""
    total: int
    reports: list[HistoryItem]


class ErrorResponse(BaseModel):
    """Standard error response."""
    status: str = "error"
    detail: str
