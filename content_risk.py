import hashlib
import io
import math
import os
import tempfile
from typing import Any, Dict, Iterable, List, Optional

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


FINGERPRINT_VERSION = "visual-dhash-v1"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}
SIMILARITY_THRESHOLD = 0.90
VIDEO_SAMPLE_COUNT = 5


def sha256_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _difference_hash(image: Image.Image | np.ndarray) -> str:
    if isinstance(image, Image.Image):
        gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = gray[:, 1:] > gray[:, :-1]
    value = 0
    for bit in bits.flat:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def _video_difference_hashes(payload: bytes, suffix: str) -> List[str]:
    temporary_path = None
    capture = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary_file:
            temporary_file.write(payload)
            temporary_path = temporary_file.name

        capture = cv2.VideoCapture(temporary_path)
        if not capture.isOpened():
            return []
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            return []

        sample_indices = np.unique(np.linspace(
            0, frame_count - 1, min(VIDEO_SAMPLE_COUNT, frame_count), dtype=int
        ))
        hashes = []
        for frame_index in sample_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if ok and frame is not None:
                hashes.append(_difference_hash(frame))
        return hashes
    finally:
        if capture is not None:
            capture.release()
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def build_fingerprint(file_bytes: bytes | str | None, *, file_name: str = "") -> Dict[str, Any]:
    """Create exact and visual fingerprints for local-only evidence comparison."""
    if file_bytes is None:
        return {
            "sha256": "",
            "size_bytes": 0,
            "simple_hash": "",
            "perceptual_hash": "",
            "visual_hashes": [],
            "fingerprint_version": "",
            "file_name": file_name,
        }

    if isinstance(file_bytes, str):
        payload = file_bytes.encode("utf-8")
    else:
        payload = file_bytes

    digest = sha256_digest(payload)
    simple_hash = hashlib.md5(payload).hexdigest()
    suffix = os.path.splitext(file_name)[1].lower()
    visual_hashes = []
    if suffix in IMAGE_EXTENSIONS:
        try:
            with Image.open(io.BytesIO(payload)) as image:
                visual_hashes = [_difference_hash(image)]
        except (
            OSError,
            ValueError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ):
            pass
    elif suffix in VIDEO_EXTENSIONS:
        visual_hashes = _video_difference_hashes(payload, suffix)

    perceptual_hash = visual_hashes[0] if visual_hashes else ""

    return {
        "sha256": digest,
        "simple_hash": simple_hash,
        "perceptual_hash": perceptual_hash,
        "visual_hashes": visual_hashes,
        "fingerprint_version": FINGERPRINT_VERSION if visual_hashes else "",
        "size_bytes": len(payload),
        "file_name": file_name,
    }


def assess_media_risk(
    prob_real: float,
    confidence: float,
    media_type: str = "image",
    suspicious_frames: int = 0,
    review_required: bool = False,
) -> Dict[str, Any]:
    """Translate AI output into a conservative digital risk assessment.

    This is a policy-level score for context, not an absolute truth claim.
    """
    prob_real = float(prob_real)
    confidence = float(confidence)
    fake_probability = max(0.0, 1.0 - prob_real)
    risk_score = fake_probability * 60.0 + confidence * 25.0 + min(suspicious_frames * 7.0, 20.0)
    if review_required:
        risk_score += 10.0
    if media_type == "video":
        risk_score += 5.0

    risk_score = min(max(risk_score, 0.0), 100.0)

    if risk_score >= 75:
        risk_level = "high"
    elif risk_score >= 45:
        risk_level = "medium"
    else:
        risk_level = "low"

    summary = (
        f"This {media_type} has a {risk_level} risk profile based on a low real score, high model confidence, "
        f"and the current evidence pattern. It is a risk indicator, not a final legal finding."
    )

    return {
        "risk_score": round(risk_score, 1),
        "risk_level": risk_level,
        "fake_probability": round(fake_probability, 4),
        "summary": summary,
        "media_type": media_type,
        "review_required": review_required,
    }


def find_related_records(current_fingerprint: Dict[str, Any], previous_records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Find exact or qualifying visual-hash matches in local analysis history only."""
    if not current_fingerprint:
        return []

    matches: List[Dict[str, Any]] = []
    current_sha = current_fingerprint.get("sha256", "")
    current_hashes = current_fingerprint.get("visual_hashes") or []
    current_suffix = os.path.splitext(current_fingerprint.get("file_name", ""))[1].lower()
    current_media_type = "video" if current_suffix in VIDEO_EXTENSIONS else "image" if current_suffix in IMAGE_EXTENSIONS else ""

    for record in previous_records:
        if not isinstance(record, dict):
            continue
        sha = record.get("sha256")
        if current_sha and sha == current_sha:
            matches.append({**record, "match_type": "exact", "similarity": 1.0})
            continue

        if (
            not current_hashes
            or current_fingerprint.get("fingerprint_version") != FINGERPRINT_VERSION
            or record.get("fingerprint_version") != FINGERPRINT_VERSION
            or (current_media_type and record.get("media_type") and current_media_type != record["media_type"])
        ):
            continue
        previous_hashes = record.get("visual_hashes") or []
        if not previous_hashes:
            continue

        nearest_scores = []
        for current_hash in current_hashes:
            current_value = int(current_hash, 16)
            nearest_distance = min(
                (current_value ^ int(previous_hash, 16)).bit_count()
                for previous_hash in previous_hashes
            )
            nearest_scores.append(1.0 - nearest_distance / 64.0)

        qualifying_scores = [score for score in nearest_scores if score >= SIMILARITY_THRESHOLD]
        required_matches = min(
            min(len(current_hashes), len(previous_hashes)),
            max(1, math.ceil(0.6 * min(len(current_hashes), len(previous_hashes)))),
        )
        if len(qualifying_scores) >= required_matches:
            matches.append({
                **record,
                "match_type": "visual similarity",
                "similarity": round(sum(qualifying_scores) / len(qualifying_scores), 4),
                "matched_frames": len(qualifying_scores),
                "compared_frames": len(current_hashes),
            })

    return sorted(matches, key=lambda item: item.get("similarity", 0.0), reverse=True)
