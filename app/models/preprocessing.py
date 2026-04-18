"""
preprocessing.py — MODEL layer.
Handles conversion of raw CT data (NIfTI / NPZ) into slice images
ready for the inference model.
"""
import numpy as np
import nibabel as nib
import cv2
from PIL import Image

from app.config import MAX_SLICES, SLICE_SIZE


# ── NIfTI → HU ────────────────────────────────────────

def nifti_to_hu(path: str) -> np.ndarray:
    """Load NIfTI file and convert to Hounsfield Units."""
    nii = nib.load(path)
    raw = np.asanyarray(nii.dataobj).astype(np.float32)

    hdr = nii.header
    slope = float(hdr.get("scl_slope", 1.0))
    inter = float(hdr.get("scl_inter", 0.0))

    if slope == 0 or np.isnan(slope):
        slope = 1.0
    if np.isnan(inter):
        inter = 0.0

    vol = raw * slope + inter

    # CT-RATE offset correction
    nz = vol[vol > 0]
    if nz.size:
        p50 = float(np.percentile(nz, 50))
        p99 = float(np.percentile(nz, 99))
        if p99 > 3000 and 5000 < p50 < 11000:
            vol = vol - 8192.0

    return vol


# ── Volume Orientation ─────────────────────────────────

def to_dhw_axial(vol: np.ndarray) -> np.ndarray:
    """Reorient volume to (Depth, Height, Width) with best axial axis."""
    assert vol.ndim == 3
    shp = vol.shape

    best_axis, best_score = None, 1e18
    for axis in range(3):
        hw = [shp[i] for i in range(3) if i != axis]
        h, w = hw
        score = abs(h - w) + (1024 - min(h, w)) * 0.5
        if score < best_score:
            best_score = score
            best_axis = axis

    return np.moveaxis(vol, best_axis, 0)


# ── Windowing ──────────────────────────────────────────

def _norm(ct2d: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    x = np.clip(ct2d, vmin, vmax).astype(np.float32)
    x = (x - vmin) / (vmax - vmin + 1e-6) * 255.0
    return x


def window_rgb(ct2d_hu: np.ndarray) -> np.ndarray:
    """Apply 3 HU windows as RGB channels: wide, mediastinal, lung."""
    windows = [(-1024, 1024), (-135, 215), (-1000, 400)]
    rgb = np.stack([_norm(ct2d_hu, a, b) for a, b in windows], axis=-1)
    return np.round(rgb).astype(np.uint8)


# ── Slice Sampling ─────────────────────────────────────

def sample_slices(vol_dhw: np.ndarray, max_slices: int, out_size: int) -> list[Image.Image]:
    """Sample evenly-spaced axial slices from volume."""
    D = vol_dhw.shape[0]

    start = int(D * 0.08)
    end = int(D * 0.92)
    if end <= start:
        start, end = 0, D

    D2 = end - start
    if D2 <= 0:
        start, end = 0, D
        D2 = D

    if D2 > max_slices:
        idxs = np.linspace(start, end - 1, max_slices, dtype=int)
    else:
        idxs = np.arange(start, end, dtype=int)

    images = []
    for d in idxs:
        rgb = window_rgb(vol_dhw[d, :, :])
        rgb = cv2.resize(rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)
        images.append(Image.fromarray(rgb))

    return images


# ── Public API ─────────────────────────────────────────

def preprocess_nifti(filepath: str) -> list[Image.Image]:
    """Full pipeline: NIfTI file → list of PIL slice images."""
    vol = nifti_to_hu(filepath)
    vol = to_dhw_axial(vol)
    return sample_slices(vol, max_slices=MAX_SLICES, out_size=SLICE_SIZE)


def preprocess_npz(filepath: str) -> list[Image.Image]:
    """Load preprocessed .npz → list of PIL slice images."""
    data = np.load(filepath)
    slices = data["slices"]  # (N, H, W, 3) uint8
    return [Image.fromarray(slices[i]) for i in range(slices.shape[0])]
