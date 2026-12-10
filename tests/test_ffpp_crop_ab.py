import unittest
from pathlib import Path

import numpy as np

from training.evaluate_ffpp_crop_ab import build_source_components, face_crop_or_fallback


class FfppCropExperimentTest(unittest.TestCase):
    def test_related_originals_and_manipulated_pair_share_component(self):
        real_files = [Path("033.mp4"), Path("097.mp4"), Path("044.mp4")]
        fake_files = [Path("033_097.mp4")]
        components, video_components, missing = build_source_components(real_files, fake_files)
        self.assertEqual(video_components[real_files[0]], video_components[real_files[1]])
        self.assertEqual(video_components[real_files[0]], video_components[fake_files[0]])
        self.assertNotEqual(video_components[real_files[0]], video_components[real_files[2]])
        self.assertEqual(missing, [])
        self.assertEqual(len(components), 2)

    def test_missing_original_source_is_reported(self):
        real_files = [Path("033.mp4")]
        fake_files = [Path("033_097.mp4")]
        _, video_components, missing = build_source_components(real_files, fake_files)
        self.assertIn(fake_files[0], video_components)
        self.assertEqual(missing, ["097"])

    def test_face_detection_failure_falls_back_to_original_frame(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        output, detected = face_crop_or_fallback(frame)
        self.assertFalse(detected)
        self.assertIs(output, frame)


if __name__ == "__main__":
    unittest.main()