import unittest

from report_generation import build_pdf_report


class PdfReportTest(unittest.TestCase):
    def test_pdf_contains_supplied_scan_values_and_frame_evidence(self):
        pdf = build_pdf_report(
            label="Needs Human Review",
            confidence=0.84,
            prob_real=0.16,
            report_title="DeepShield Image Forensic Report",
            details=[
                "Source filename: sample.jpg",
                "Local record ID: IMG-123",
                "Evidence SHA-256: abcdef123456",
                "Advisory risk score: 72.0/100 (high)",
            ],
            suspicious=["Frame 8 at 1.25s: Fake, P(Real)=0.120"],
            highlights=["The model recommends human review for this borderline result."],
            analyzed_at="2026-10-09 18:30:00 UTC",
        )

        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertIn(b"%%EOF", pdf)
        for actual_value in (
            b"Needs Human",
            b"Review",
            b"IMG-123",
            b"abcdef123456",
            b"72.0/100",
            b"Frame 8 at 1.25s",
            b"human review",
            b"2026-10-09 18:30:00 UTC",
        ):
            with self.subTest(value=actual_value):
                self.assertIn(actual_value, pdf)


if __name__ == "__main__":
    unittest.main()