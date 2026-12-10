import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import analysis_history
import inference.predict as inference_predict
import inference.forensics as inference_forensics
import cv2
from PIL import Image
import streamlit
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class _UnreadableVideoCapture:
    def isOpened(self):
        return False

    def get(self, _property):
        return 0

    def set(self, _property, _value):
        return False

    def read(self):
        return False, None

    def release(self):
        pass


class StreamlitDemoTest(unittest.TestCase):
    def test_primary_scan_tabs_and_first_run_states_render(self):
        with tempfile.TemporaryDirectory() as temp_directory:
            history_path = Path(temp_directory) / "history.db"
            with patch.object(analysis_history, "DEFAULT_DB_PATH", str(history_path)):
                app = AppTest.from_file(str(APP_PATH)).run(timeout=10)

        self.assertEqual(len(app.exception), 0)
        labels = [tab.label for tab in app.tabs]
        self.assertEqual(labels[:3], ["Image Scan", "Video Scan", "Overview"])

        caption_messages = [element.value for element in app.caption]
        self.assertIn("No image selected.", caption_messages)
        self.assertIn("No video selected.", caption_messages)

        info_messages = [element.value for element in app.info]
        self.assertTrue(any("No analyses recorded yet" in message for message in info_messages))

    def test_image_report_rerun_reuses_scan_and_history_record(self):
        image_buffer = io.BytesIO()
        Image.new("RGB", (16, 16), color=(20, 120, 180)).save(image_buffer, format="PNG")
        output = {
            "label": "Real",
            "confidence": 0.9,
            "prob_real": 0.9,
            "reasoning": {"summary": "Mocked explanation", "evidence": ["Mocked score"]},
            "review_required": False,
        }

        with tempfile.TemporaryDirectory() as temp_directory:
            history_path = Path(temp_directory) / "history.db"
            download_payloads = []
            original_download_button = streamlit.download_button

            def capture_pdf_payload(*args, **kwargs):
                label = kwargs.get("label", args[0] if args else "")
                if label == "Download image report (PDF)":
                    download_payloads.append(kwargs["data"])
                return original_download_button(*args, **kwargs)

            with patch.object(analysis_history, "DEFAULT_DB_PATH", str(history_path)), patch.object(
                inference_predict, "predict_image", return_value=output
            ) as predict_mock, patch.object(streamlit, "download_button", side_effect=capture_pdf_payload):
                app = AppTest.from_file(str(APP_PATH)).run(timeout=10)
                app.file_uploader[0].set_value(("demo.png", image_buffer.getvalue(), "image/png"))
                app.run(timeout=15)
                self.assertEqual(predict_mock.call_count, 1)
                self.assertEqual(len(analysis_history.get_recent_results(db_path=str(history_path))), 1)

                download_button = next(
                    element for element in app.get("download_button")
                    if element.label == "Download image report (PDF)"
                )
                download_button.click().run(timeout=15)

                self.assertEqual(predict_mock.call_count, 1)
                self.assertEqual(len(analysis_history.get_recent_results(db_path=str(history_path))), 1)
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(download_payloads)
                pdf_data = download_payloads[-1]
                self.assertIsInstance(pdf_data, bytes)
                self.assertTrue(pdf_data.startswith(b"%PDF-"))
                self.assertIn(b"demo.png", pdf_data)
                self.assertIn(b"Evidence SHA-256:", pdf_data)
                self.assertIn(b"Advisory risk score:", pdf_data)

    def test_video_exports_contain_scan_data_and_rerun_does_not_rescan(self):
        result = {
            "label": "Needs Human Review",
            "confidence": 0.6,
            "prob_real": 0.48,
            "review_required": True,
            "authenticity_score": 48.0,
            "decision_threshold": 0.5,
            "frames_analyzed": 2,
            "frame_results": [
                {"frame_idx": 0, "timestamp": 0.0, "label": "Real", "confidence": 0.6, "prob_real": 0.6},
                {"frame_idx": 10, "timestamp": 1.0, "label": "Fake", "confidence": 0.7, "prob_real": 0.3},
            ],
            "suspicious_frames": [
                {"frame_idx": 10, "timestamp": 1.0, "label": "Fake", "confidence": 0.7, "prob_real": 0.3},
            ],
            "video_metadata": {"filename": "demo.mp4", "fps": 10.0, "total_frames": 20},
            "manipulation_type": "Undetermined",
            "manipulation_type_status": "not_supported_by_binary_model",
            "limitations": ["Sampled frames are not temporal analysis."],
            "reasoning": {"summary": "Mocked frame aggregation explanation.", "evidence": ["2 sampled frames"]},
        }
        exported = {}
        original_download_button = streamlit.download_button

        def capture_exports(*args, **kwargs):
            label = kwargs.get("label", args[0] if args else "")
            exported[label] = kwargs.get("data")
            return original_download_button(*args, **kwargs)

        with tempfile.TemporaryDirectory() as temp_directory:
            history_path = Path(temp_directory) / "history.db"
            with patch.object(analysis_history, "DEFAULT_DB_PATH", str(history_path)), patch.object(
                inference_forensics, "analyze_video", return_value=result
            ) as analyze_mock, patch.object(
                inference_predict, "load_model", return_value=(None, "cpu")
            ), patch.object(cv2, "VideoCapture", side_effect=lambda *_args, **_kwargs: _UnreadableVideoCapture()), patch.object(
                streamlit, "download_button", side_effect=capture_exports
            ):
                app = AppTest.from_file(str(APP_PATH)).run(timeout=10)
                app.file_uploader[1].set_value(("demo.mp4", b"mock-video-bytes", "video/mp4"))
                app.run(timeout=15)

                self.assertEqual(analyze_mock.call_count, 1)
                self.assertEqual(len(analysis_history.get_recent_results(db_path=str(history_path))), 1)
                self.assertIn("PDF report", exported)
                self.assertIn("JSON evidence", exported)
                self.assertIn("Text summary", exported)
                self.assertTrue(exported["PDF report"].startswith(b"%PDF-"))
                self.assertIn(b"demo.mp4", exported["PDF report"])
                self.assertIn(b"Frame 10 @ 1.00s", exported["PDF report"])
                json_report = json.loads(exported["JSON evidence"])
                self.assertEqual(json_report["label"], "Needs Human Review")
                self.assertEqual(json_report["frame_results"][1]["frame_idx"], 10)
                self.assertIn("Analysis date and time:", exported["Text summary"])
                self.assertIn("demo.mp4", exported["Text summary"])

                next(button for button in app.get("download_button") if button.label == "PDF report").click().run(timeout=15)
                self.assertEqual(analyze_mock.call_count, 1)
                self.assertEqual(len(analysis_history.get_recent_results(db_path=str(history_path))), 1)
                self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()