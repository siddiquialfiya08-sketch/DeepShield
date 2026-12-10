"""Build readable local forensic PDF reports from completed analysis data."""

from datetime import datetime
from html import escape
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


NAVY = colors.HexColor("#0B1830")
CYAN = colors.HexColor("#32BFC1")
INK = colors.HexColor("#243247")
MUTED = colors.HexColor("#64748B")
PALE = colors.HexColor("#F1F5F9")
LINE = colors.HexColor("#D8E1EB")


def build_pdf_report(
    label: str,
    confidence: float,
    prob_real: float,
    report_title: str,
    details: list[str],
    suspicious: list[str] | None = None,
    highlights: list[str] | None = None,
    analyzed_at: str | None = None,
) -> bytes:
    """Render supplied analysis values into a styled, multipage PDF report."""
    analyzed_at = analyzed_at or datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DeepShieldTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=20, leading=25, textColor=NAVY, alignment=TA_LEFT, spaceAfter=3,
    )
    meta_style = ParagraphStyle(
        "DeepShieldMeta", parent=styles["Normal"], fontSize=9,
        leading=13, textColor=MUTED,
    )
    section_style = ParagraphStyle(
        "DeepShieldSection", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=11, leading=15, textColor=NAVY, spaceBefore=12, spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "DeepShieldBody", parent=styles["BodyText"], fontSize=9,
        leading=13, textColor=INK, spaceAfter=4,
    )
    metric_style = ParagraphStyle(
        "DeepShieldMetric", parent=styles["Normal"], fontSize=9,
        leading=14, textColor=colors.white,
    )
    small_style = ParagraphStyle(
        "DeepShieldSmall", parent=styles["Normal"], fontSize=8,
        leading=11, textColor=MUTED,
    )

    def metric(label_text: str, value: str) -> Paragraph:
        return Paragraph(
            f'<font size="7" color="#A9BED4">{escape(label_text.upper())}</font><br/>'
            f'<font name="Helvetica-Bold" size="11" color="#FFFFFF">{escape(value)}</font>',
            metric_style,
        )

    story = [
        Paragraph(escape(report_title), title_style),
        Paragraph(f"Analysis date and time: {escape(analyzed_at)}", meta_style),
        Spacer(1, 8),
    ]

    metric_table = Table(
        [[
            metric("Verdict", label),
            metric("Confidence", f"{confidence:.1%}"),
            metric("P(Real)", f"{prob_real:.3f}"),
            metric("P(Fake)", f"{1.0 - prob_real:.3f}"),
        ]],
        colWidths=[(A4[0] - 36 * mm) / 4] * 4,
    )
    metric_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("BOX", (0, 0), (-1, -1), 0.5, NAVY),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#2A3C56")),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.extend([metric_table, Paragraph("Analysis details", section_style)])
    story.extend(Paragraph(escape(str(line)), body_style) for line in details)

    if highlights:
        story.append(Paragraph("Explanation and limitations", section_style))
        story.extend(Paragraph(escape(str(item)), body_style) for item in highlights)

    if suspicious:
        story.append(Paragraph("Sampled frame findings", section_style))
        story.extend(Paragraph(escape(str(item)), body_style) for item in suspicious)

    story.extend([
        Spacer(1, 8),
        Table(
            [[Paragraph(
                "Advisory only. Model scores and visual attribution are not proof of authenticity, "
                "manipulation, source, intent, or legal findings. Video analysis uses sampled still "
                "frames and does not assess motion or temporal consistency.",
                small_style,
            )]],
            colWidths=[A4[0] - 36 * mm],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), PALE),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]),
        ),
    ])

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title=report_title,
        author="DeepShield",
    )

    def draw_chrome(pdf_canvas, doc):
        pdf_canvas.saveState()
        page_width, page_height = A4
        pdf_canvas.setFillColor(NAVY)
        pdf_canvas.rect(0, page_height - 9 * mm, page_width, 9 * mm, fill=1, stroke=0)
        pdf_canvas.setFillColor(CYAN)
        pdf_canvas.rect(0, page_height - 9.6 * mm, page_width, 0.6 * mm, fill=1, stroke=0)
        pdf_canvas.setFillColor(colors.white)
        pdf_canvas.setFont("Helvetica-Bold", 8)
        pdf_canvas.drawString(18 * mm, page_height - 6 * mm, "DEEPSHIELD  /  LOCAL MEDIA ANALYSIS")
        pdf_canvas.setStrokeColor(LINE)
        pdf_canvas.line(18 * mm, 13 * mm, page_width - 18 * mm, 13 * mm)
        pdf_canvas.setFillColor(MUTED)
        pdf_canvas.setFont("Helvetica", 7)
        pdf_canvas.drawString(18 * mm, 8 * mm, "Generated locally · Handle source media and reports responsibly")
        pdf_canvas.drawRightString(page_width - 18 * mm, 8 * mm, f"Page {doc.page}")
        pdf_canvas.restoreState()

    def uncompressed_canvas(*args, **kwargs):
        kwargs["pageCompression"] = 0
        return canvas.Canvas(*args, **kwargs)

    document.build(
        story,
        onFirstPage=draw_chrome,
        onLaterPages=draw_chrome,
        canvasmaker=uncompressed_canvas,
    )
    return buffer.getvalue()