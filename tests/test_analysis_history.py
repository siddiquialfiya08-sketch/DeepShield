import tempfile
import unittest
from pathlib import Path

from analysis_history import get_recent_results, get_summary, initialize_db, save_analysis_record


class AnalysisHistoryTest(unittest.TestCase):
    def test_analysis_history_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "history.db")
            initialize_db(db_path)

            record_id = save_analysis_record(
                media_type="image",
                label="Fake",
                confidence=0.86,
                prob_real=0.14,
                source="upload",
                details={"note": "example"},
                db_path=db_path,
            )

            rows = get_recent_results(db_path=db_path, limit=5)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["id"], record_id)
            self.assertEqual(rows[0]["label"], "Fake")
            self.assertEqual(rows[0]["media_type"], "image")

            summary = get_summary(db_path=db_path)
            self.assertEqual(summary["total"], 1)
            self.assertEqual(summary["fake"], 1)
            self.assertEqual(summary["real"], 0)


if __name__ == "__main__":
    unittest.main()
