import asyncio
import io
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException, UploadFile

from api.routes.predict import predict_image_endpoint, predict_video_endpoint


class ApiUploadValidationTest(unittest.TestCase):
    def _call(self, endpoint, upload, **kwargs):
        return asyncio.run(endpoint(upload, **kwargs))

    def test_image_rejects_unsupported_extension_before_model_load(self):
        upload = UploadFile(io.BytesIO(b"not an image"), filename="sample.gif")
        with self.assertRaises(HTTPException) as raised:
            self._call(predict_image_endpoint, upload)
        self.assertEqual(raised.exception.status_code, 415)

    def test_image_rejects_invalid_and_empty_payloads(self):
        for payload, expected_status in ((b"not an image", 422), (b"", 422)):
            with self.subTest(payload=payload):
                upload = UploadFile(io.BytesIO(payload), filename="sample.jpg")
                with self.assertRaises(HTTPException) as raised:
                    self._call(predict_image_endpoint, upload)
                self.assertEqual(raised.exception.status_code, expected_status)

    def test_image_rejects_payload_over_limit(self):
        upload = UploadFile(io.BytesIO(b"12345"), filename="sample.jpg")
        with patch("api.routes.predict.MAX_UPLOAD_BYTES", 4):
            with self.assertRaises(HTTPException) as raised:
                self._call(predict_image_endpoint, upload)
        self.assertEqual(raised.exception.status_code, 413)

    def test_video_rejects_invalid_and_empty_payloads(self):
        payloads = (b"not a video", b"")
        temporary_paths = []
        original_named_temp_file = tempfile.NamedTemporaryFile

        def tracked_named_temp_file(*args, **kwargs):
            temporary_file = original_named_temp_file(*args, **kwargs)
            temporary_paths.append(temporary_file.name)
            return temporary_file

        with patch("api.routes.predict.tempfile.NamedTemporaryFile", side_effect=tracked_named_temp_file):
            for payload in payloads:
                with self.subTest(payload=payload):
                    upload = UploadFile(io.BytesIO(payload), filename="sample.mp4")
                    with self.assertRaises(HTTPException) as raised:
                        self._call(predict_video_endpoint, upload)
                    self.assertEqual(raised.exception.status_code, 422)

        self.assertEqual(len(temporary_paths), 1)
        self.assertFalse(os.path.exists(temporary_paths[0]))


if __name__ == "__main__":
    unittest.main()