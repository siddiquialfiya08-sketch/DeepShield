"""
REST endpoints for image and video deepfake prediction.

POST /predict/image  — analyze a single uploaded image
POST /predict/video  — analyze an uploaded video (samples N frames)
"""

import base64
import os
import sys
import tempfile
from io import BytesIO

from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from PIL import Image, UnidentifiedImageError

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from api.schemas import PredictionResponse, VideoPredictionResponse

router = APIRouter()

ALLOWED_IMAGE = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO = {".mp4", ".avi", ".mov", ".mkv"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024


def _check_ext(filename: str, allowed: set, kind: str):
    ext = os.path.splitext(filename or "")[-1].lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported {kind} format '{ext}'. Allowed: {sorted(allowed)}",
        )
    return ext


@router.post("/predict/image", response_model=PredictionResponse)
async def predict_image_endpoint(
    file: UploadFile = File(...),
    gradcam: bool = Query(False, description="Also compute Grad-CAM (slower)"),
):
    """Upload an image and get Real/Fake label with confidence score."""
    ext = _check_ext(file.filename, ALLOWED_IMAGE, "image")
    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=422, detail="Uploaded image is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 200 MiB upload limit.")
    try:
        with Image.open(BytesIO(payload)) as image:
            image.verify()
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        raise HTTPException(status_code=422, detail="Uploaded file is not a readable image.")

    from api.main import get_model
    model, device = get_model()

    path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(payload)
            path = tmp.name
        from inference.predict import (
            build_prediction_explanation,
            get_transform,
            preprocess_image,
            predict,
        )
        import torch

        transform = get_transform()
        tensor = preprocess_image(path, transform)
        with torch.no_grad():
            label, confidence = predict(model, tensor, device)
        import torch as _torch
        logit = model(tensor.to(device))[0, 0].item()
        prob_real = _torch.sigmoid(_torch.tensor(logit)).item()
        reasoning = build_prediction_explanation(label, confidence, prob_real)
        gradcam_overlay_base64 = None
        if gradcam:
            import cv2
            from explainability.gradcam import generate_gradcam
            from explainability.heatmap_utils import overlay_heatmap

            gradcam_tensor = tensor.to(device).requires_grad_(True)
            heatmap = generate_gradcam(
                model,
                gradcam_tensor,
                target_layer=model.backbone.features[-1],
            )
            original = cv2.imread(path)
            overlay = overlay_heatmap(heatmap, original, alpha=0.5)
            encoded_ok, encoded_overlay = cv2.imencode(".png", overlay)
            if encoded_ok:
                gradcam_overlay_base64 = base64.b64encode(encoded_overlay).decode("ascii")

        return PredictionResponse(
            label=label,
            confidence=round(confidence, 4),
            prob_real=round(prob_real, 4),
            reasoning=reasoning,
            gradcam_overlay_base64=gradcam_overlay_base64,
        )
    finally:
        if path and os.path.exists(path):
            os.unlink(path)


@router.post("/predict/video", response_model=VideoPredictionResponse)
async def predict_video_endpoint(
    file: UploadFile = File(...),
    num_frames: int = Query(16, ge=1, le=64,
                            description="Number of frames to sample from the video"),
    top_k: int = Query(5, ge=1, le=20,
                       description="Number of highest fake-evidence frames to report"),
):
    """Upload a video and get a verdict plus frame-level forensic evidence."""
    ext = _check_ext(file.filename, ALLOWED_VIDEO, "video")
    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=422, detail="Uploaded video is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Video exceeds the 200 MiB upload limit.")

    path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(payload)
            path = tmp.name
        import cv2
        capture = cv2.VideoCapture(path)
        video_is_readable = capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_COUNT) > 0
        capture.release()
        if not video_is_readable:
            raise HTTPException(status_code=422, detail="Uploaded file is not a readable video.")

        from api.main import get_video_model
        from inference.forensics import analyze_video

        model, device = get_video_model()
        result = analyze_video(
            model,
            device,
            path,
            num_frames=num_frames,
            top_k=top_k,
        )
        return VideoPredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if path and os.path.exists(path):
            os.unlink(path)
