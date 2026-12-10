"""Run real local image/video samples through the API and local-history workflow."""

import asyncio
import base64
import io
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi import UploadFile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis_history import get_recent_results, save_analysis_record
from api.routes.predict import predict_image_endpoint, predict_video_endpoint
from content_risk import assess_media_risk, build_fingerprint, find_related_records
from inference.predict import load_model, predict_image, predict_with_gradcam


def run():
    real_image_path = ROOT / "datasets/video_frames/test/real/044_f0.jpg"
    labeled_fake_image_path = ROOT / "datasets/video_frames/test/fake/168_222_f0.jpg"
    real_video_path = ROOT / "datasets/ffpp/original_sequences/youtube/c23/videos/033.mp4"
    fake_video_path = ROOT / "datasets/ffpp/manipulated_sequences/Deepfakes/c23/videos/033_097.mp4"
    video_model_path = ROOT / "saved_models/video_cnn_best.pth"

    for sample in (real_image_path, labeled_fake_image_path, real_video_path, fake_video_path):
        if not sample.is_file():
            raise FileNotFoundError(f"Required audit sample is missing: {sample}")

    for sample in (real_image_path, labeled_fake_image_path):
        output = predict_image(str(ROOT / "saved_models/best_model.pth"), str(sample))
        print(
            f"IMAGE {sample.name}: {output['label']}; P(Real)={output['prob_real']:.4f}; "
            f"reasoning={'present' if output.get('reasoning') else 'missing'}"
        )

    gradcam_output = predict_with_gradcam(
        str(ROOT / "saved_models/best_model.pth"), str(real_image_path)
    )
    standard_output = predict_image(
        str(ROOT / "saved_models/best_model.pth"), str(real_image_path)
    )
    assert gradcam_output["label"] == standard_output["label"]
    assert gradcam_output["review_required"] == standard_output["review_required"]
    assert gradcam_output["overlay"].size > 0
    print(f"GRADCAM: label-consistent ({gradcam_output['label']}); overlay generated")

    model_path = video_model_path if video_model_path.is_file() else ROOT / "saved_models/best_model.pth"
    model, device = load_model(str(model_path))
    for sample in (real_video_path, fake_video_path):
        upload = UploadFile(
            io.BytesIO(sample.read_bytes()),
            filename=sample.name,
        )
        with patch("api.main.get_video_model", return_value=(model, device)):
            output = asyncio.run(predict_video_endpoint(upload, num_frames=4, top_k=2))
        assert output.frames_analyzed > 0
        assert output.reasoning
        print(
            f"VIDEO {sample.name}: {output.label}; P(Real)={output.prob_real:.4f}; "
            f"frames={output.frames_analyzed}; below-threshold={len(output.suspicious_frames)}"
        )

    image_bytes = real_image_path.read_bytes()
    same_pixels_different_bytes = image_bytes + b"audit metadata variation"
    current_fingerprint = build_fingerprint(
        same_pixels_different_bytes, file_name="variation.jpg"
    )
    stored_fingerprint = build_fingerprint(image_bytes, file_name=real_image_path.name)
    assert current_fingerprint["sha256"] != stored_fingerprint["sha256"]

    risk = assess_media_risk(
        standard_output["prob_real"],
        standard_output["confidence"],
        media_type="image",
        review_required=standard_output["review_required"],
    )
    with tempfile.TemporaryDirectory() as directory:
        db_path = str(Path(directory) / "history.db")
        save_analysis_record(
            "image",
            standard_output["label"],
            standard_output["confidence"],
            standard_output["prob_real"],
            "audit_sample",
            details={**stored_fingerprint, "risk_score": risk["risk_score"]},
            db_path=db_path,
        )
        row = get_recent_results(db_path=db_path)[0]
        assert row["details"]["risk_score"] == risk["risk_score"]
        match = find_related_records(
            current_fingerprint,
            [{**row["details"], "id": row["id"], "media_type": row["media_type"]}],
        )
        assert match and match[0]["match_type"] == "visual similarity"
        assert match[0]["similarity"] == 1.0
        print(
            f"HISTORY/TRACKER: saved and reloaded record #{row['id']}; "
            f"risk={risk['risk_score']:.1f}; visual match={match[0]['similarity']:.0%}"
        )

    image_upload = UploadFile(io.BytesIO(image_bytes), filename=real_image_path.name)
    with patch("api.main.get_model", return_value=load_model(str(ROOT / "saved_models/best_model.pth"))):
        api_image = asyncio.run(predict_image_endpoint(image_upload, gradcam=True))
    assert api_image.gradcam_overlay_base64
    base64.b64decode(api_image.gradcam_overlay_base64, validate=True)
    assert api_image.reasoning
    print(f"IMAGE API: {api_image.label}; Grad-CAM overlay is valid base64 PNG")


if __name__ == "__main__":
    run()