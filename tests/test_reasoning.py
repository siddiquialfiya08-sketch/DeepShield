import unittest

from inference.predict import (
    aggregate_video_scores,
    build_prediction_explanation,
    build_video_explanation,
    get_confidence_status,
)


class ReasoningTest(unittest.TestCase):
    def test_build_prediction_explanation_real_summary(self):
        reason = build_prediction_explanation("Real", 0.82, 0.82)
        self.assertIn("real score", reason["summary"].lower())
        self.assertIn("real", reason["summary"].lower())
        self.assertTrue(reason["evidence"])

    def test_build_video_explanation_mentions_suspicious_frames(self):
        suspicious = [{
            "frame_idx": 8,
            "timestamp": 1.25,
            "label": "Fake",
            "prob_real": 0.12,
            "confidence": 0.88,
        }]
        reason = build_video_explanation(
            label="Fake",
            prob_real=0.28,
            confidence=0.72,
            frame_results=[
                {"label": "Fake", "prob_real": 0.12},
                {"label": "Real", "prob_real": 0.83},
            ],
            suspicious_frames=suspicious,
            frames_analyzed=2,
            threshold=0.5,
        )
        self.assertIn("suspicious", reason["summary"].lower())
        self.assertIn("frame 8", reason["summary"].lower())
        self.assertTrue(reason["evidence"])

    def test_borderline_result_requires_human_review(self):
        status = get_confidence_status(0.52)
        self.assertIn("low", status.lower())
        reason = build_prediction_explanation("Real", 0.52, 0.52)
        self.assertIn("human review", reason["summary"].lower())

    def test_mixed_video_scores_trigger_human_review(self):
        decision = aggregate_video_scores([0.91, 0.87, 0.13, 0.18, 0.16, 0.12])
        self.assertEqual(decision["label"], "Needs Human Review")
        self.assertTrue(decision["review_required"])


if __name__ == "__main__":
    unittest.main()
