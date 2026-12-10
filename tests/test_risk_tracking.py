import io
import tempfile
import unittest

import numpy as np
from PIL import Image

from analysis_history import get_recent_results, save_analysis_record
from content_risk import assess_media_risk, build_fingerprint, find_related_records


def _encoded_gradient(format_name="PNG"):
    pixels = np.tile(np.arange(128, dtype=np.uint8), (128, 1))
    image = Image.fromarray(pixels, mode="L").convert("RGB")
    output = io.BytesIO()
    image.save(output, format=format_name)
    return output.getvalue()


class RiskTrackingTest(unittest.TestCase):
    def test_risk_score_flags_suspicious_media(self):
        risk = assess_media_risk(
            prob_real=0.12,
            confidence=0.88,
            media_type="image",
            suspicious_frames=3,
            review_required=False,
        )
        self.assertGreaterEqual(risk["risk_score"], 70)
        self.assertIn(risk["risk_level"], {"medium", "high"})
        self.assertTrue(risk["summary"])

    def test_fingerprint_matching_detects_exact_match(self):
        fingerprint = build_fingerprint(b"example-content")
        matches = find_related_records(
            fingerprint,
            [{"sha256": fingerprint["sha256"], "label": "Fake", "media_type": "image"}],
        )
        self.assertEqual(matches[0]["match_type"], "exact")

    def test_visual_match_survives_local_history_round_trip(self):
        original = _encoded_gradient()
        reencoded = _encoded_gradient("JPEG")
        fingerprint = build_fingerprint(original, file_name="original.png")
        reencoded_fingerprint = build_fingerprint(reencoded, file_name="reencoded.jpg")
        self.assertEqual(fingerprint["fingerprint_version"], "visual-dhash-v1")
        self.assertTrue(fingerprint["visual_hashes"])

        with tempfile.TemporaryDirectory() as directory:
            db_path = f"{directory}/history.db"
            save_analysis_record(
                "image", "Real", 0.9, 0.9, "image_upload",
                details={**fingerprint, "file_name": "original.png"},
                db_path=db_path,
            )
            history = get_recent_results(db_path=db_path)
            stored = history[0]["details"]
            matches = find_related_records(
                reencoded_fingerprint,
                [{**stored, "id": history[0]["id"], "media_type": history[0]["media_type"]}],
            )

        self.assertEqual(matches[0]["match_type"], "visual similarity")
        self.assertEqual(matches[0]["similarity"], 1.0)
        self.assertEqual(matches[0]["file_name"], "original.png")

    def test_unversioned_old_similarity_hash_is_not_trusted(self):
        fingerprint = build_fingerprint(_encoded_gradient(), file_name="sample.png")
        matches = find_related_records(
            fingerprint,
            [{"perceptual_hash": fingerprint["perceptual_hash"], "label": "Fake"}],
        )
        self.assertEqual(matches, [])


if __name__ == "__main__":
    unittest.main()
