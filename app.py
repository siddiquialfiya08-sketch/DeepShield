"""
DeepShield — Deepfake Detection
Run from project root: streamlit run app.py
"""

import os
import json
import hashlib
import sys
import tempfile
import time
from io import BytesIO
from PIL import Image, UnidentifiedImageError
from content_risk import assess_media_risk, build_fingerprint, find_related_records


import cv2
import numpy as np
import streamlit as st

from analysis_history import get_recent_results, get_summary, save_analysis_record
from content_risk import assess_media_risk, build_fingerprint, find_related_records
from i18n import t

def search_helpers():
    st.markdown("**Check where else this image appears online**")
    c1, c2, c3 = st.columns(3)
    c1.link_button("Google Lens", "https://lens.google.com/", use_container_width=True)
    c2.link_button("TinEye", "https://tineye.com/", use_container_width=True)
    c3.link_button("Bing Visual Search", "https://www.bing.com/visualsearch", use_container_width=True)
    st.caption("DeepShield does not send your image anywhere. You upload it yourself on the site you choose.")

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MODEL_PATH = os.path.join(ROOT, "saved_models", "best_model.pth")
MAX_UPLOAD_BYTES = 200 * 1024 * 1024

# Auto-download from GitHub release if model is missing
MODEL_RELEASE_URL = "https://github.com/priyankagnana/DeepShield/releases/download/model/best_model.pth"


VIDEO_MODEL_PATH = os.path.join(
    ROOT, "saved_models", "video_cnn_best.pth"
)

VIDEO_MODEL_RELEASE_URL = (
    "https://github.com/priyankagnana/DeepShield/releases/download/model/"
    "video_cnn_best.pth"
)


def _ensure_video_model():
    """Download the video checkpoint if it is not available locally."""
    if os.path.isfile(VIDEO_MODEL_PATH):
        return True

    temp_path = VIDEO_MODEL_PATH + ".download"

    try:
        import urllib.request

        os.makedirs(os.path.dirname(VIDEO_MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(
            VIDEO_MODEL_RELEASE_URL, temp_path
        )

        if (
            not os.path.isfile(temp_path)
            or os.path.getsize(temp_path) == 0
        ):
            return False

        os.replace(temp_path, VIDEO_MODEL_PATH)
        return True

    except Exception:
        return False

    finally:
        if os.path.isfile(temp_path):
            os.remove(temp_path)


def _ensure_model():
    """Download best_model.pth from GitHub release if not present locally."""
    if os.path.isfile(MODEL_PATH):
        return True
    try:
        import urllib.request
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(MODEL_RELEASE_URL, MODEL_PATH)
        return os.path.isfile(MODEL_PATH)
    except Exception:
        return False


st.set_page_config(
    page_title="DeepShield",
    page_icon="shield",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS — local dark-navy visual system
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
:root {
    --ds-bg: #08111f;
    --ds-sidebar: #0d192a;
    --ds-panel: #111f32;
    --ds-panel-raised: #16263c;
    --ds-border: #263851;
    --ds-text: #e6edf7;
    --ds-muted: #9aabc0;
    --ds-cyan: #52d6d0;
    --ds-violet: #9c91ff;
    --ds-real: #49c6a2;
    --ds-fake: #ff7388;
    --ds-review: #f2bd65;
}

.stApp, [data-testid="stAppViewContainer"] {
    background: var(--ds-bg);
    color: var(--ds-text);
    font-family: "Aptos", "Segoe UI", sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] {
    background: var(--ds-sidebar);
    border-right: 1px solid var(--ds-border);
}
.block-container { padding-top: 2rem !important; padding-bottom: 3rem !important; }

[data-testid="stTabs"] [role="tablist"] {
    gap: 0.35rem;
    border-bottom: 1px solid var(--ds-border);
}
[data-testid="stTabs"] [role="tab"] {
    color: var(--ds-muted);
    border-radius: 6px 6px 0 0;
    font-weight: 600;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: var(--ds-cyan) !important;
    border-bottom: 2px solid var(--ds-cyan) !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: var(--ds-cyan) !important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: var(--ds-cyan) !important; }
[data-testid="stFileUploader"] section {
    background: var(--ds-panel);
    border: 1px dashed #3b5874;
    border-radius: 8px;
}
[data-testid="stDownloadButton"] button {
    background: var(--ds-cyan);
    color: #06151c;
    border: 0;
    border-radius: 6px;
    font-weight: 700;
}
[data-testid="stDownloadButton"] button:hover {
    background: #82e6df;
    color: #06151c;
}
[data-testid="stAlert"] { border-radius: 6px; }

.ds-title {
    color: var(--ds-text);
    font-size: 1.9rem;
    font-weight: 700;
    margin: 0 0 2px;
}
.ds-subtitle {
    color: var(--ds-muted);
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    margin: 0 0 24px;
}
.ds-subtitle span { color: var(--ds-violet); padding: 0 0.25rem; }

.verdict-row {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 14px 18px;
    border-radius: 8px;
    border: 1px solid var(--ds-border);
    margin: 14px 0 10px;
    background: var(--ds-panel);
}
.verdict-row.real {
    border-left: 3px solid var(--ds-real);
}
.verdict-row.fake {
    border-left: 3px solid var(--ds-fake);
}
.verdict-row.review {
    border-left: 3px solid var(--ds-review);
}
.verdict-dot {
    width: 12px; height: 12px;
    border-radius: 50%;
    flex-shrink: 0;
}
.verdict-dot.real { background: var(--ds-real); }
.verdict-dot.fake { background: var(--ds-fake); }
.verdict-dot.review { background: var(--ds-review); }
.verdict-label {
    font-size: 1.15rem;
    font-weight: 700;
}
.verdict-label.real { color: var(--ds-real); }
.verdict-label.fake { color: var(--ds-fake); }
.verdict-label.review { color: var(--ds-review); }
.verdict-meta {
    font-size: 0.82rem;
    color: var(--ds-muted);
    margin-left: auto;
}
@media (max-width: 640px) {
    .verdict-row { flex-wrap: wrap; padding: 12px 14px; }
    .verdict-meta { width: 100%; margin-left: 26px; }
    .ds-title { font-size: 1.6rem; }
}

.conf-wrap { margin: 6px 0 14px; }
.conf-label { color: var(--ds-muted); font-size: 0.78rem; margin-bottom: 4px; }
.conf-track {
    height: 6px;
    border-radius: 3px;
    background: var(--ds-panel-raised);
    overflow: hidden;
}
.conf-fill-real { background: var(--ds-real); height: 100%; border-radius: 3px; }
.conf-fill-fake { background: var(--ds-fake); height: 100%; border-radius: 3px; }

.sec-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--ds-muted);
    margin: 18px 0 8px;
}

.thin-hr { border: none; border-top: 1px solid var(--ds-border); margin: 16px 0; }

.dashboard-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px;
    margin: 18px 0 12px;
}
.stat-card {
    background: var(--ds-panel);
    border: 1px solid var(--ds-border);
    border-radius: 6px;
    padding: 15px 16px;
}
.stat-card .mini {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ds-muted);
}
.stat-card .value {
    font-size: 1.85rem;
    font-weight: 700;
    margin-top: 8px;
}
.status-strip {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 14px;
    border-radius: 6px;
    background: var(--ds-panel);
    border: 1px solid var(--ds-border);
    border-left: 3px solid var(--ds-cyan);
    margin: 12px 0 18px;
}
.status-dot {
    width: 10px;
    height: 10px;
    background: var(--ds-cyan);
    border-radius: 50%;
    box-shadow: 0 0 10px rgba(82,214,208,0.42);
}
.dashboard-list {
    margin-top: 8px;
    padding-left: 18px;
    color: var(--ds-muted);
}
.dashboard-list li {
    margin: 10px 0;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 10px;
    transition: border-color 0.2s, transform 0.2s;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--ds-cyan);
}
.card-desc {
    color: var(--ds-muted);
    font-size: 0.85rem;
    min-height: 2.8em;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Cached model
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def _load_model():
    from inference.predict import load_model
    return load_model(MODEL_PATH)



@st.cache_resource(show_spinner="Loading video model…")
def _load_video_model():
    from inference.predict import load_model

    if _ensure_video_model():
        return load_model(VIDEO_MODEL_PATH)

    return _load_model()


# ─────────────────────────────────────────────────────────────────────────────
# Shared UI helpers
# ─────────────────────────────────────────────────────────────────────────────
def _verdict_row(label: str, confidence: float, prob_real: float, note: str = ""):
    if label == "Needs Human Review":
        cls = "review"
    else:
        cls = "real" if label == "Real" else "fake"
    fake_pct = (1 - prob_real) * 100
    real_pct = prob_real * 100
    meta = f"P(Real) {real_pct:.1f}%  ·  P(Fake) {fake_pct:.1f}%"
    if note:
        meta += f"  ·  {note}"
    fill = f"{confidence * 100:.1f}%"
    st.markdown(f"""
<div class="verdict-row {cls}">
  <div class="verdict-dot {cls}"></div>
  <span class="verdict-label {cls}">{label}</span>
  <span class="verdict-meta">{meta}</span>
</div>
<div class="conf-wrap">
  <div class="conf-label">Confidence — {confidence:.1%}</div>
  <div class="conf-track">
    <div class="conf-fill-{cls if cls in ['real','fake'] else 'real'}" style="width:{fill}"></div>
  </div>
</div>
""", unsafe_allow_html=True)


def _donut(prob_real: float):
    try:
        import plotly.graph_objects as go
        fig = go.Figure(go.Pie(
            values=[prob_real, 1 - prob_real],
            labels=["Real", "Fake"],
            hole=0.65,
            marker_colors=["#2d8f4e", "#b94040"],
            textinfo="label+percent",
            textfont=dict(size=12),
            hovertemplate="%{label}: %{value:.3f}<extra></extra>",
        ))
        fig.add_annotation(
            text=f"{'Real' if prob_real >= 0.5 else 'Fake'}",
            font=dict(size=16, family="sans-serif"),
            showarrow=False,
        )
        fig.update_layout(
            margin=dict(t=8, b=8, l=8, r=8),
            height=220,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.metric("P(Real)", f"{prob_real:.3f}")
        st.metric("P(Fake)", f"{1 - prob_real:.3f}")


def _authenticity_gauge(prob_real: float):
    """Horizontal 0–100% authenticity (P(Real)) gauge."""
    try:
        import plotly.graph_objects as go
        pct = prob_real * 100
        color = "#2d8f4e" if prob_real >= 0.5 else "#b94040"
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pct,
            number=dict(suffix="%", font=dict(size=22)),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1),
                bar=dict(color=color),
                steps=[dict(range=[0, 100], color="rgba(128,128,128,0.1)")],
                threshold=dict(line=dict(color="#b94040", width=2), thickness=0.8, value=50),
            ),
            title=dict(text="Authenticity (P(Real))", font=dict(size=13)),
        ))
        fig.update_layout(
            margin=dict(t=36, b=24, l=24, r=24),
            height=180,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="sans-serif"),
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.metric("Authenticity", f"{prob_real:.1%}")


def _certainty_badge(prob_real: float):
    """Decision margin and High/Medium/Low certainty label."""
    margin = abs(prob_real - 0.5)
    if margin >= 0.4:
        level, color = "High", "#2d8f4e"
        st.markdown(
            f'<div style="font-size:0.8rem; opacity:0.7;">'
            f'Decision margin: <strong>{margin:.2f}</strong>  ·  '
            f'Certainty: <span style="color:{color}; font-weight:600;">{level}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif margin >= 0.2:
        level, color = "Medium", "#7a8f2d"
        st.markdown(
            f'<div style="font-size:0.8rem; opacity:0.7;">'
            f'Decision margin: <strong>{margin:.2f}</strong>  ·  '
            f'Certainty: <span style="color:{color}; font-weight:600;">{level}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        level, color = "Low", "#8f6b2d"
        st.warning("⚠️ Low confidence: this result is close to the decision boundary and should be reviewed by a human.")
        st.markdown(
            f'<div style="font-size:0.8rem; opacity:0.7;">'
            f'Decision margin: <strong>{margin:.2f}</strong>  ·  '
            f'Certainty: <span style="color:{color}; font-weight:600;">{level}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


def _review_banner(prob_real: float):
    """Show a clear human-review message when the prediction is close to a 50/50 decision."""
    if abs(prob_real - 0.5) >= 0.15:
        return
    st.info("Human review recommended: this outcome is close to the decision boundary and should not be treated as fully definitive.")


def _render_suspicious_frames(suspicious_frames: list | None):
    """Render a plain-language suspicious-frame summary for video analysis."""
    if not suspicious_frames:
        return
    st.markdown("### Suspicious frame summary")
    for item in suspicious_frames[:5]:
        frame_idx = item.get("frame_idx", "?")
        timestamp = item.get("timestamp", 0.0)
        label = item.get("label", "Unknown")
        prob_real = item.get("prob_real", 0.0)
        st.write(f"• Frame {frame_idx} at {timestamp:.2f}s looked {label.lower()} with P(Real) {prob_real:.3f}.")


def _inference_time_display(seconds: float, frames: int | None = None):
    """Display 'Analyzed in 0.3s' or 'Analyzed N frames in 2.1s' under the verdict."""
    if frames is not None and frames > 1:
        st.caption(f"Analyzed {frames} frames in {seconds:.2f}s")
    else:
        st.caption(f"Analyzed in {seconds:.2f}s")


def _copy_summary(label: str, confidence: float, prob_real: float, frames: int | None = None):
    """Show a one-line summary in a code block for easy copy-paste."""
    line = f"DeepShield: {label} · {confidence:.1%} confidence · P(Real)={prob_real:.3f}"
    if frames is not None and frames > 1:
        line += f" · {frames} frames"
    st.caption("Copy summary:")
    st.code(line, language=None)


def _risk_assessment_panel(prob_real: float, confidence: float, media_type: str = "image", suspicious_frames: int = 0, review_required: bool = False):
    """Provide a simple digital-content risk score. This is an assessment layer, not a legal finding."""
    risk = assess_media_risk(prob_real, confidence, media_type=media_type, suspicious_frames=suspicious_frames, review_required=review_required)
    color = {"low": "#2d8f4e", "medium": "#d98a1e", "high": "#b94040"}[risk["risk_level"]]
    st.markdown("### Risk assessment")
    st.caption("Advisory-only: this score reflects model uncertainty and evidence pattern, not proof of manipulation.")
    st.markdown(
        f'<div style="padding:14px 16px;border-radius:12px;border:1px solid {color};background:rgba(255,255,255,0.02);">'
        f'<div style="font-size:0.78rem;opacity:0.7;">Risk level</div>'
        f'<div style="font-size:2rem;font-weight:700;color:{color};">{risk["risk_level"].title()}</div>'
        f'<div style="margin-top:8px;font-size:1rem;">Score: <strong>{risk["risk_score"]:.1f}/100</strong></div>'
        f'<div style="margin-top:8px;opacity:0.8;">{risk["summary"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    return risk


def _circulation_tracker_panel(file_bytes: bytes | None = None, record: dict | None = None):
    """Compare current media against visual fingerprints stored in local analysis history."""
    st.markdown("### Local fingerprint comparison")
    st.caption("Compares only with the 50 most recent local analysis records. It does not search social platforms or the wider internet, and it does not track where copies circulate.")

    history = get_recent_results(limit=50)
    if not history:
        st.info("No local record exists yet. Run an analysis to establish a baseline for matching.")
        return []

    fingerprint = build_fingerprint(
        file_bytes if file_bytes is not None else record.get("payload", b""),
        file_name=record.get("name", "") if record else "",
    ) if file_bytes is not None or record else build_fingerprint(b"")

    if file_bytes is None and record is None:
        st.warning("Upload a file or provide a record to perform a local circulation comparison.")
        return []

    previous = []
    for row in history:
        details = row.get("details", {}) or {}
        previous.append({
            "id": row.get("id"),
            "case_id": details.get("case_id"),
            "file_name": details.get("file_name"),
            "sha256": details.get("sha256"),
            "perceptual_hash": details.get("perceptual_hash"),
            "visual_hashes": details.get("visual_hashes", []),
            "fingerprint_version": details.get("fingerprint_version", ""),
            "label": row.get("label"),
            "media_type": row.get("media_type"),
            "created_at": row.get("created_at"),
        })

    matches = find_related_records(fingerprint, previous)
    if not matches:
        if not fingerprint.get("visual_hashes"):
            st.warning("No visual fingerprint could be generated, so this upload was not compared.")
        st.info("No exact or qualifying visual match was found in local analysis history. This is not a search of external platforms.")
        return matches

    for match in matches:
        similarity = match.get("similarity", 0.0)
        if match.get("match_type") == "exact":
            st.warning(f"Exact file match · 100% · record #{match.get('id')} · {match.get('created_at')}")
        else:
            st.warning(
                f"Visual-hash match · {similarity:.0%} similarity · "
                f"{match.get('matched_frames', 0)}/{match.get('compared_frames', 0)} sampled frames · "
                f"record #{match.get('id')} · {match.get('created_at')}"
            )
        st.caption(
            f"Stored item: {match.get('file_name') or match.get('case_id') or 'name not recorded'} · "
            f"{match.get('media_type', 'unknown')} · {match.get('label', 'unknown')}. "
            "A visual-hash match is a coarse lead, not proof of shared origin or online circulation."
        )
    return matches


def _log_analysis(media_type: str, label: str, confidence: float, prob_real: float, source: str, details: dict | None = None):
    """Persist the latest analysis to the local history database and return the case ID."""
    try:
        record_id = save_analysis_record(
            media_type=media_type,
            label=label,
            confidence=float(confidence),
            prob_real=float(prob_real),
            source=source,
            details=details or {},
        )
        return record_id
    except Exception:
        return None


def _dashboard_panel():
    """Show a cyber-defense style overview and recent analysis history."""
    summary = get_summary()
    total, real, fake, review = summary["total"], summary["real"], summary["fake"], summary["review"]
    avg_prob = summary["avg_prob_real"]

    st.markdown("### Command center overview")
    st.markdown(
        '<div class="status-strip"><span class="status-dot"></span><strong>System status:</strong> local analysis ready · external circulation monitoring is not connected</div>',
        unsafe_allow_html=True,
    )

    cards = st.columns(4)
    cards[0].markdown(f'<div class="stat-card"><div class="mini">Total</div><div class="value">{total}</div></div>', unsafe_allow_html=True)
    cards[1].markdown(f'<div class="stat-card"><div class="mini">Real</div><div class="value">{real}</div></div>', unsafe_allow_html=True)
    cards[2].markdown(f'<div class="stat-card"><div class="mini">Fake</div><div class="value">{fake}</div></div>', unsafe_allow_html=True)
    cards[3].markdown(f'<div class="stat-card"><div class="mini">Review</div><div class="value">{review}</div></div>', unsafe_allow_html=True)

    st.markdown("#### Risk posture")
    st.caption(f"Average P(Real): {avg_prob:.3f} · Local sample history: {total} analyses")

    st.markdown("#### Recent activity")
    rows = get_recent_results(limit=200)
    if not rows:
        st.info("No analyses recorded yet. Start with Image Scan or Video Scan; completed scans will appear here.")
        return

    media_options = ["All media"] + sorted({row["media_type"].title() for row in rows})
    verdict_options = ["All verdicts"] + sorted({row["label"] for row in rows})
    media_filter_col, verdict_filter_col = st.columns(2)
    media_filter = media_filter_col.selectbox("Media type", media_options, key="history_media_filter")
    verdict_filter = verdict_filter_col.selectbox("Verdict", verdict_options, key="history_verdict_filter")
    visible_rows = [
        row for row in rows
        if (media_filter == "All media" or row["media_type"].title() == media_filter)
        and (verdict_filter == "All verdicts" or row["label"] == verdict_filter)
    ]
    st.caption(f"Showing {len(visible_rows)} of the {len(rows)} most recent stored analyses.")
    if not visible_rows:
        st.info("No stored analyses match these filters.")
        return

    import pandas as pd
    activity = pd.DataFrame([
        {
            "Analyzed (UTC)": row["created_at"],
            "Media": row["media_type"].title(),
            "Verdict": row["label"],
            "Confidence": row["confidence"],
            "P(Real)": row["prob_real"],
            "Record": row["id"],
        }
        for row in visible_rows
    ])
    st.dataframe(
        activity,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Confidence": st.column_config.NumberColumn(format="%.1%%"),
            "P(Real)": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    st.markdown("#### Operational guidance")
    st.markdown(
        """
        <ul class="dashboard-list">
            <li>Keep the original media file and preserve metadata before sharing or reporting it.</li>
            <li>Use the model verdict as a forensic signal, not as a legal claim or automatic platform action.</li>
            <li>Escalate borderline results to human review and investigate context before concluding.</li>
        </ul>
        """,
        unsafe_allow_html=True,
    )


def _render_reasoning(reasoning: dict | None, label: str, prob_real: float, confidence: float):
    """Present the model explanation in simple language for non-technical users."""
    if not reasoning:
        from inference.predict import build_prediction_explanation
        reasoning = build_prediction_explanation(label, confidence, prob_real)

    st.markdown("### Why this verdict?")
    st.write(reasoning.get("summary", ""))
    with st.expander("Evidence used by the model"):
        for item in reasoning.get("evidence", []):
            st.write(f"• {item}")


def _build_pdf_report(
    label: str,
    confidence: float,
    prob_real: float,
    report_title: str,
    details: list[str],
    suspicious: list[str] | None = None,
    highlights: list[str] | None = None,
    analyzed_at: str | None = None,
):
    """Create a PDF report using the values supplied by the completed scan."""
    from report_generation import build_pdf_report

    return build_pdf_report(
        label,
        confidence,
        prob_real,
        report_title,
        details,
        suspicious=suspicious,
        highlights=highlights,
        analyzed_at=analyzed_at,
    )


def _forensic_summary_panel(label: str, confidence: float, prob_real: float, media_type: str = "image", risk: dict | None = None):
    """Create a clearer evidence summary block for the forensic workflow."""
    st.markdown("### Forensic evidence summary")
    summary = [
        f"Media type: {media_type}",
        f"Verdict: {label}",
        f"Confidence: {confidence:.1%}",
        f"P(Real): {prob_real:.3f}",
        f"P(Fake): {1.0 - prob_real:.3f}",
        f"Analysis time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
    ]
    if risk:
        summary.append(f"Risk assessment: {risk['risk_level'].title()} ({risk['risk_score']:.1f}/100)")
    summary.append("Interpretation: This output is an advisory forensic signal and should be reviewed with context and human judgment.")

    for line in summary:
        st.write(f"• {line}")


def _cyber_help_panel():
    """Provide an incident-response and official-reporting checklist."""
    st.markdown("### Incident response guidance")
    st.warning(
        "If media may be manipulated or harmful, preserve the original and verify context before sharing. A model score alone does not establish authenticity."
    )
    st.markdown(
        """
        - Save the original file or screenshot.
        - Keep the source link, date, and time.
        - Report it to the platform where it was posted.
        - If it is harmful, contact a cybercrime or online safety office.
        - Do not forward it to other people unless you are reporting it officially.
        """
    )
    st.caption("DeepShield does not contact platforms or authorities, search external services, or remove content on your behalf.")
    st.markdown("**Cyber help website:** https://cybercrime.gov.in")
    st.markdown("**Helpline / emergency number:** +91-1930 (India cyber helpline, use local authority numbers when applicable)")
    st.caption("Use the official cybercrime portal or local police reporting channel depending on your country and the nature of the threat.")


def _gradcam_histogram(heatmap: np.ndarray):
    """Histogram of Grad-CAM heatmap values (where the model focused)."""
    try:
        import plotly.graph_objects as go
        flat = heatmap.flatten()
        flat = flat[flat > 0]  # ignore zeros
        if flat.size == 0:
            st.caption("No activation data.")
            return
        fig = go.Figure(go.Histogram(
            x=flat,
            nbinsx=25,
            marker_color="rgba(74,127,165,0.7)",
            hovertemplate="Intensity ≈ %{x:.2f}<br>Pixels: %{y}<extra></extra>",
        ))
        fig.update_layout(
            xaxis_title="Attention intensity",
            yaxis_title="Pixel count",
            height=160,
            margin=dict(t=8, b=36, l=40, r=8),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        fig.update_xaxes(gridcolor="rgba(128,128,128,0.1)")
        fig.update_yaxes(gridcolor="rgba(128,128,128,0.1)")
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        pass


def _gradcam_legend():
    """Color bar: Low contribution → High contribution (JET-like)."""
    legend = np.zeros((20, 200, 3), dtype=np.uint8)
    for i in range(200):
        # Approximate JET: blue (low) → cyan → green → yellow → red (high)
        t = i / 199.0
        if t < 0.25:
            r = 0
            g = int(4 * t * 255)
            b = 255
        elif t < 0.5:
            r = 0
            g = 255
            b = int((1 - 4 * (t - 0.25)) * 255)
        elif t < 0.75:
            r = int(4 * (t - 0.5) * 255)
            g = 255
            b = 0
        else:
            r = 255
            g = int((1 - 4 * (t - 0.75)) * 255)
            b = 0
        legend[:, i] = [b, g, r]  # BGR for cv2
    st.image(legend, channels="BGR", width=200)
    st.caption("Low contribution ← → High contribution")


def _timeline(frame_results: list, show_uncertainty_band: bool = True):
    """P(Real) per frame with optional shaded 0.4–0.6 uncertainty zone."""
    try:
        import plotly.graph_objects as go
        frames = [r["frame_idx"] for r in frame_results]
        probs  = [r["prob_real"] for r in frame_results]
        pt_colors = ["#2d8f4e" if p >= 0.5 else "#b94040" for p in probs]
        fig = go.Figure()
        if show_uncertainty_band and frames:
            fig.add_hrect(
                y0=0.4, y1=0.6,
                fillcolor="rgba(128,128,128,0.12)",
                line_width=0,
                annotation_text="Uncertain",
                annotation_position="top right",
                annotation_font_size=10,
            )
        fig.add_hline(
            y=0.5, line_dash="dot", line_color="rgba(128,128,128,0.5)",
            annotation_text="threshold", annotation_font_size=11,
            annotation_position="bottom right",
        )
        fig.add_trace(go.Scatter(
            x=frames, y=probs,
            mode="lines+markers",
            line=dict(color="rgba(74,127,165,0.7)", width=1.8),
            marker=dict(color=pt_colors, size=7, line=dict(width=1, color="white")),
            name="P(Real)",
            hovertemplate="Frame %{x}<br>P(Real) = %{y:.3f}<extra></extra>",
        ))
        fig.update_layout(
            xaxis_title="Frame",
            yaxis_title="P(Real)",
            yaxis=dict(range=[0, 1], gridcolor="rgba(128,128,128,0.1)"),
            xaxis=dict(gridcolor="rgba(128,128,128,0.1)"),
            height=240,
            margin=dict(t=10, b=36, l=36, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        import pandas as pd
        df = pd.DataFrame(frame_results)
        st.line_chart(df.set_index("frame_idx")["prob_real"], use_container_width=True)


def _frame_ratio_donut(real_votes: int, total: int):
    """Small donut: share of frames classified Real vs Fake."""
    if total == 0:
        return
    try:
        import plotly.graph_objects as go
        fake_votes = total - real_votes
        fig = go.Figure(go.Pie(
            values=[real_votes, fake_votes],
            labels=["Real", "Fake"],
            hole=0.6,
            marker_colors=["#2d8f4e", "#b94040"],
            textinfo="label+percent",
            textfont=dict(size=11),
            hovertemplate="%{label}: %{value} frames<extra></extra>",
        ))
        fig.update_layout(
            margin=dict(t=8, b=8, l=8, r=8),
            height=180,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.metric("Real frames", real_votes)
        st.metric("Fake frames", total - real_votes)


def _histogram(frame_results: list):
    try:
        import plotly.graph_objects as go
        probs = [r["prob_real"] for r in frame_results]
        fig = go.Figure(go.Histogram(
            x=probs, nbinsx=10,
            marker_color="rgba(74,127,165,0.65)",
            hovertemplate="P(Real) ≈ %{x:.2f}<br>Frames: %{y}<extra></extra>",
        ))
        fig.add_vline(
            x=0.5, line_dash="dot",
            line_color="rgba(185,64,64,0.6)",
            annotation_text="0.5",
            annotation_font_size=11,
        )
        fig.update_layout(
            xaxis_title="P(Real)",
            yaxis_title="Frames",
            yaxis=dict(gridcolor="rgba(128,128,128,0.1)"),
            xaxis=dict(gridcolor="rgba(128,128,128,0.1)"),
            height=240,
            margin=dict(t=10, b=36, l=36, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        pass


def _sec(text: str):
    st.markdown(f'<div class="sec-label">{text}</div>', unsafe_allow_html=True)


def _hr():
    st.markdown('<hr class="thin-hr">', unsafe_allow_html=True)


# block tab 
def _stability_panel(payload: bytes):
    """Re-test the image after simple edits to see if the verdict holds."""
    import pandas as pd
    from stability import run_stability_test, summarize_stability
    from inference.predict import predict_image

    st.markdown("### Stability test")
    st.caption("Re-checks the image after compression, resizing, blur and cropping. If the verdict flips, treat it with caution.")

    key = "_stab_" + hashlib.sha256(payload).hexdigest()
    if st.button("Run stability test", key="run_stability"):
        with st.spinner("Running 6 quick re-checks…"):
            st.session_state[key] = run_stability_test(MODEL_PATH, payload, predict_image)

    rows = st.session_state.get(key)
    if not rows:
        return

    level, message = summarize_stability(rows)
    if level == "stable":
        st.success(f"Stable. {message}")
    elif level == "moderate":
        st.info(f"Moderate. {message}")
    else:
        st.warning(f"Unstable. {message}")

    df = pd.DataFrame(rows)
    st.bar_chart(df.set_index("Test")["P(Real)"])
    st.dataframe(df, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# Image tab
# ─────────────────────────────────────────────────────────────────────────────
def _image_tab(show_gradcam: bool):
    file = st.file_uploader(
        "Upload an image (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="visible",
    )
    if file is None:
        st.caption("No image selected.")
        return

    payload = file.getvalue()
    if not payload:
        st.warning("The uploaded image is empty. Please choose a valid image.")
        return
    if len(payload) > MAX_UPLOAD_BYTES:
        st.error("The image exceeds the 200 MiB upload limit.")
        return
    try:
        with Image.open(BytesIO(payload)) as uploaded_image:
            uploaded_image.verify()
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        st.error("The uploaded file is not a readable image. Please provide a valid JPG or PNG.")
        return

    cache_key = (hashlib.sha256(payload).hexdigest(), bool(show_gradcam))
    cached_scan = st.session_state.get("_deepshield_image_scan")
    if cached_scan and cached_scan["key"] == cache_key:
        out = cached_scan["output"]
        elapsed = cached_scan["elapsed"]
        fingerprint = cached_scan["fingerprint"]
        record_id = cached_scan["record_id"]
        analyzed_at = cached_scan["analyzed_at"]
    else:
        with st.spinner("Running local image analysis…"):
            suffix = os.path.splitext(file.name)[-1]
            path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(payload)
                    path = tmp.name
                t0 = time.perf_counter()
                if show_gradcam:
                    from inference.predict import predict_with_gradcam
                    out = predict_with_gradcam(MODEL_PATH, path)
                else:
                    from inference.predict import predict_image
                    out = predict_image(MODEL_PATH, path)
                elapsed = time.perf_counter() - t0
            except Exception as e:
                st.error("Image scan could not be completed. Check that the file is a readable JPG or PNG and retry.")
                st.caption(f"Diagnostic: {type(e).__name__}: {e}")
                return
            finally:
                if path and os.path.exists(path):
                    os.unlink(path)
        fingerprint = build_fingerprint(payload, file_name=file.name)
        record_id = None
        analyzed_at = time.strftime("%Y-%m-%d %H:%M:%S %Z")

        _hr()
    risk = assess_media_risk(
        out["prob_real"], out["confidence"], media_type="image",
        suspicious_frames=0,
        review_required=out.get("review_required", False),
    )

    if record_id is None:
        record_id = _log_analysis(
            "image",
            out["label"],
            out["confidence"],
            out["prob_real"],
            "image_upload",
            {
                "source": "image_uploader",
                "show_gradcam": show_gradcam,
                "sha256": fingerprint["sha256"],
                "simple_hash": fingerprint["simple_hash"],
                "perceptual_hash": fingerprint["perceptual_hash"],
                "visual_hashes": fingerprint["visual_hashes"],
                "fingerprint_version": fingerprint["fingerprint_version"],
                "file_name": file.name,
                "risk_score": risk["risk_score"],
                "review_required": out.get("review_required", False),
                "case_id": f"IMG-{int(time.time())}",
            },
        )
        st.session_state["_deepshield_image_scan"] = {
            "key": cache_key,
            "output": out,
            "elapsed": elapsed,
            "fingerprint": fingerprint,
            "record_id": record_id,
            "analyzed_at": analyzed_at,
        }

    tab_v, tab_e, tab_r, tab_p, tab_s = st.tabs(
        ["✅ Verdict", "🧠 Explain", "⚠️ Risk", "📄 Report", "🧪 Stability"]
    )

    with tab_v:
        left, right = st.columns([1.6, 1])
        with left:
            _verdict_row(out["label"], out["confidence"], out["prob_real"])
            _certainty_badge(out["prob_real"])
            _review_banner(out["prob_real"])
            _inference_time_display(elapsed)
            m1, m2 = st.columns(2)
            m1.metric("P(Real)", f"{out['prob_real']:.3f}")
            m2.metric("Model confidence", f"{out['confidence']:.1%}")
        with right:
            st.image(payload, width=300)
        g1, g2 = st.columns(2)
        with g1:
            _authenticity_gauge(out["prob_real"])
        with g2:
            _donut(out["prob_real"])
        with st.expander("🔎 Check where else this image appears online"):
            search_helpers()

    with tab_e:
        _render_reasoning(out.get("reasoning"), out["label"], out["prob_real"], out["confidence"])
        if show_gradcam:
            c1, c2 = st.columns(2)
            with c1:
                _sec("Original")
                st.image(payload, use_container_width=True)
            with c2:
                _sec("Grad-CAM")
                st.image(out["overlay"], channels="BGR", use_container_width=True)
                _, png_buf = cv2.imencode(".png", out["overlay"])
                st.download_button(
                    "Download overlay",
                    data=png_buf.tobytes(),
                    file_name="gradcam_overlay.png",
                    mime="image/png",
                    key="download_gradcam_image",
                )
                _gradcam_legend()
            _sec("Grad-CAM attention distribution")
            _gradcam_histogram(out["heatmap"])
        else:
            st.info("Turn on **Grad-CAM overlay** in the sidebar to see which areas the model focused on.")

    with tab_r:
        _risk_assessment_panel(
            out["prob_real"], out["confidence"], "image",
            suspicious_frames=0,
            review_required=out.get("review_required", False),
        )
        _forensic_summary_panel(out["label"], out["confidence"], out["prob_real"], "image", risk=risk)
        st.caption(f"Case ID: {record_id if record_id is not None else 'not recorded'}")

    with tab_p:
        image_reasoning = (out.get("reasoning") or {}).get("summary")
        image_highlights = ([image_reasoning] if image_reasoning else []) + [
            "The probability scores summarize the model output; they do not identify a manipulation technique or prove authenticity.",
            "Grad-CAM, when enabled, is a coarse visual attribution map, not a pixel-accurate explanation or proof of manipulation.",
            "Review this result with the source, context, and other evidence before drawing conclusions.",
        ]
        report_bytes = _build_pdf_report(
            out["label"],
            out["confidence"],
            out["prob_real"],
            "DeepShield Image Forensic Report",
            [
                "Analysis type: image",
                f"Source filename: {file.name}",
                f"Local record ID: {record_id if record_id is not None else 'not recorded'}",
                f"Evidence SHA-256: {fingerprint['sha256']}",
                f"Grad-CAM overlay: {'generated' if show_gradcam else 'not requested'}",
                "Evidence: model probability and confidence estimate",
                f"Advisory risk score: {risk['risk_score']:.1f}/100 ({risk['risk_level']})",
                "Risk is an advisory triage score, not a probability of harm or legal finding.",
                "Recommendation: review the image with context and preserve evidence if suspicious.",
            ],
            highlights=image_highlights,
            analyzed_at=analyzed_at,
        )
        st.write("Download a PDF with the verdict, scores and evidence hash.")
        st.download_button(
            "Download image report (PDF)",
            data=report_bytes,
            file_name="deepshield_image_report.pdf",
            mime="application/pdf",
            key="download_image_pdf",
        )
        _copy_summary(out["label"], out["confidence"], out["prob_real"])

    with tab_s:
        _stability_panel(payload)

# ─────────────────────────────────────────────────────────────────────────────
# Video tab
#------------------------------------------------------------------------------
def _video_tab(show_gradcam: bool):
    import pandas as pd

    up_col, cfg_col = st.columns([2, 1])
    with up_col:
        file = st.file_uploader(
            "Upload a video (MP4 / AVI / MOV)",
            type=["mp4", "avi", "mov"],
            label_visibility="visible",
        )
    with cfg_col:
        num_frames = st.slider(
            "Frames to sample", min_value=4, max_value=32, value=16, step=4,
            help="More frames → more accurate, slower",
        )

    if file is None:
        st.caption("No video selected.")
        return

    suffix = os.path.splitext(file.name)[-1]
    video_bytes = file.read()
    if len(video_bytes) == 0:
        st.warning("The uploaded video file is empty. Please choose a valid file.")
        return
    if len(video_bytes) > MAX_UPLOAD_BYTES:
        st.error("The video exceeds the 200 MiB upload limit.")
        return
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_bytes)
        vid_path = tmp.name

    try:
        cache_key = (hashlib.sha256(video_bytes).hexdigest(), num_frames, bool(show_gradcam))
        cached_scan = st.session_state.get("_deepshield_video_scan")
        if cached_scan and cached_scan["key"] == cache_key:
            result = cached_scan["result"]
            elapsed = cached_scan["elapsed"]
            fingerprint = cached_scan["fingerprint"]
            record_id = cached_scan["record_id"]
            analyzed_at = cached_scan["analyzed_at"]
            if show_gradcam:
                model, device = _load_video_model()
        else:
            with st.spinner(f"Loading the local video model and sampling up to {num_frames} frames…"):
                from inference.forensics import analyze_video
                t0 = time.perf_counter()
                model, device = _load_video_model()
                result = analyze_video(model, device, vid_path, num_frames=num_frames, top_k=5)
                elapsed = time.perf_counter() - t0
            fingerprint = build_fingerprint(video_bytes, file_name=file.name)
            record_id = None
            analyzed_at = time.strftime("%Y-%m-%d %H:%M:%S")

        real_votes = sum(1 for r in result["frame_results"] if r["label"] == "Real")
        fake_votes = sum(1 for r in result["frame_results"] if r["label"] == "Fake")

        risk = assess_media_risk(
            result["prob_real"], result["confidence"], media_type="video",
            suspicious_frames=fake_votes,
            review_required=result.get("review_required", False),
        )

        if record_id is None:
            record_id = _log_analysis(
                "video",
                result["label"],
                result["confidence"],
                result["prob_real"],
                "video_upload",
                {
                    "frames_analyzed": result.get("frames_analyzed"),
                    "suspicious_frames": fake_votes,
                    "show_gradcam": show_gradcam,
                    "risk_score": risk["risk_score"],
                    "review_required": result.get("review_required", False),
                    "sha256": fingerprint["sha256"],
                    "simple_hash": fingerprint["simple_hash"],
                    "perceptual_hash": fingerprint["perceptual_hash"],
                    "visual_hashes": fingerprint["visual_hashes"],
                    "fingerprint_version": fingerprint["fingerprint_version"],
                    "file_name": file.name,
                    "case_id": f"VID-{int(time.time())}",
                },
            )
            st.session_state["_deepshield_video_scan"] = {
                "key": cache_key,
                "result": result,
                "elapsed": elapsed,
                "fingerprint": fingerprint,
                "record_id": record_id,
                "analyzed_at": analyzed_at,
            }

        probs = [r["prob_real"] for r in result["frame_results"]] if result["frame_results"] else []
        stability_std = float(np.std(probs)) if len(probs) > 1 else 0.0
        stability_label = "Stable" if stability_std < 0.15 else ("Mixed" if stability_std < 0.3 else "Variable")

        _hr()
        tab_v, tab_t, tab_f, tab_r, tab_p = st.tabs(
            ["✅ Verdict", "📈 Timeline", "🎞️ Frames", "⚠️ Risk", "📄 Report"]
        )

        # ── Verdict ──────────────────────────────────────────────
        with tab_v:
            _verdict_row(
                result["label"], result["confidence"], result["prob_real"],
                note=f"{real_votes} real / {fake_votes} fake frames",
            )
            _certainty_badge(result["prob_real"])
            _review_banner(result["prob_real"])
            _inference_time_display(elapsed, result["frames_analyzed"])

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Frames", result["frames_analyzed"])
            m2.metric("Avg P(Real)", f"{result['prob_real']:.3f}")
            m3.metric("Real frames", real_votes)
            m4.metric("Fake frames", fake_votes)
            m5.metric("Stability", f"{stability_std:.2f} ({stability_label})")

            g1, g2 = st.columns(2)
            with g1:
                _sec("Video authenticity")
                _authenticity_gauge(result["prob_real"])
            with g2:
                _sec("Real vs fake frames")
                _frame_ratio_donut(real_votes, result["frames_analyzed"])

            _render_reasoning(result.get("reasoning"), result["label"], result["prob_real"], result["confidence"])

        # ── Timeline ─────────────────────────────────────────────
        with tab_t:
            if result["frame_results"]:
                ch1, ch2 = st.columns([2, 1])
                with ch1:
                    _sec("P(Real) per frame")
                    _timeline(result["frame_results"], show_uncertainty_band=True)
                with ch2:
                    _sec("Score distribution")
                    _histogram(result["frame_results"])
            else:
                st.info("No frame results to plot.")

        # ── Frames ───────────────────────────────────────────────
        with tab_f:
            _render_suspicious_frames(result.get("suspicious_frames"))

            cap = cv2.VideoCapture(vid_path)
            preview_idx = result["suspicious_frames"][0]["frame_idx"] if result["suspicious_frames"] else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, preview_idx)
            ret, frame = cap.read()
            cap.release()
            if ret:
                if show_gradcam:
                    from inference.predict import get_transform, preprocess_image
                    from explainability.gradcam import generate_gradcam
                    from explainability.heatmap_utils import overlay_heatmap
                    import torch
                    t_fn = get_transform()
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    input_tensor = preprocess_image(frame_rgb, t_fn)
                    input_tensor = input_tensor.clone().detach().to(device).requires_grad_(True)
                    heatmap = generate_gradcam(model, input_tensor, target_layer=model.backbone.features[-1])
                    frame = overlay_heatmap(heatmap, frame, alpha=0.45)

                lbl = f"{result['label']}  {result['confidence']:.0%}"
                cv2.putText(frame, lbl, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
                cv2.putText(frame, lbl, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1)

                _sec("Suspicious frame preview" if result["suspicious_frames"] else "Sampled frame preview")
                _, fc, _ = st.columns([0.2, 0.6, 0.2])
                with fc:
                    st.image(frame, channels="BGR", use_container_width=True)
                    if result["suspicious_frames"]:
                        first = result["suspicious_frames"][0]
                        st.caption(
                            f"Frame {first['frame_idx']} at {first['timestamp']:.2f}s: {first['label']}  ·  "
                            f"P(Real) = {first['prob_real']:.3f}  ·  Confidence = {first['confidence']:.2f}"
                        )
                    else:
                        st.caption("No sampled frame fell below the decision threshold; showing the first sampled frame.")
                    if show_gradcam:
                        _gradcam_legend()

            with st.expander("Per-frame details"):
                df = pd.DataFrame(result["frame_results"]).rename(columns={
                    "frame_idx": "Frame", "label": "Verdict",
                    "prob_real": "P(Real)", "confidence": "Confidence",
                })
                st.dataframe(df[["Frame", "Verdict", "P(Real)", "Confidence"]],
                             use_container_width=True, hide_index=True)

            if result["suspicious_frames"]:
                with st.expander("Suspicious frame evidence"):
                    sdf = pd.DataFrame(result["suspicious_frames"]).rename(columns={
                        "frame_idx": "Frame", "timestamp": "Timestamp (s)", "label": "Verdict",
                        "prob_real": "P(Real)", "confidence": "Confidence",
                    })
                    st.dataframe(sdf[["Frame", "Timestamp (s)", "Verdict", "P(Real)", "Confidence"]],
                                 use_container_width=True, hide_index=True)

        # ── Risk ─────────────────────────────────────────────────
        with tab_r:
            _risk_assessment_panel(
                result["prob_real"], result["confidence"], "video",
                suspicious_frames=fake_votes,
                review_required=result.get("review_required", False),
            )
            _forensic_summary_panel(result["label"], result["confidence"], result["prob_real"], "video", risk=risk)
            st.caption(f"Case ID: {record_id if record_id is not None else 'not recorded'}")

        # ── Report ───────────────────────────────────────────────
        with tab_p:
            suspicious_summary = [
                f"Frame {item['frame_idx']} @ {item['timestamp']:.2f}s — {item['label']} (P(Real) {item['prob_real']:.3f})"
                for item in result.get("suspicious_frames", [])
            ]
            video_reasoning = (result.get("reasoning") or {}).get("summary")
            video_highlights = ([video_reasoning] if video_reasoning else []) + [
                "The score is aggregated from sampled still frames; this model does not analyze motion or temporal consistency.",
                "The report lists model scores for sampled frames and ranks lower real-score frames for review.",
                "A sampled-frame result is an advisory signal, not proof of manipulation or authenticity.",
                "Grad-CAM, when enabled in the UI, is shown only for the selected preview frame and is not a video-wide explanation.",
            ]
            report_bytes = _build_pdf_report(
                result["label"],
                result["confidence"],
                result["prob_real"],
                "DeepShield Video Forensic Report",
                [
                    f"Frames analyzed: {result['frames_analyzed']}",
                    f"Source filename: {file.name}",
                    f"Local record ID: {record_id if record_id is not None else 'not recorded'}",
                    f"Evidence SHA-256: {fingerprint['sha256']}",
                    f"Average confidence: {result['confidence']:.1%}",
                    f"Threshold: {result['decision_threshold']:.2f}",
                    f"Advisory risk score: {risk['risk_score']:.1f}/100 ({risk['risk_level']})",
                    "Analysis type: video forensic evidence",
                ],
                suspicious_summary,
                video_highlights,
                analyzed_at=analyzed_at,
            )
            st.write("Download the evidence in the format you need.")
            pdf_col, json_col, text_col = st.columns(3)
            with pdf_col:
                st.download_button(
                    "PDF report", data=report_bytes,
                    file_name="deepshield_video_report.pdf", mime="application/pdf",
                    key="download_video_pdf", use_container_width=True,
                )
            with json_col:
                st.download_button(
                    "JSON evidence",
                    data=json.dumps({
                        **result,
                        "analysis_datetime": analyzed_at,
                        "local_record_id": record_id,
                        "source_filename": file.name,
                        "evidence_sha256": fingerprint["sha256"],
                        "risk_assessment": risk,
                    }, indent=2),
                    file_name="deepShield_forensic_report.json", mime="application/json",
                    key="download_forensic_report", use_container_width=True,
                )
            with text_col:
                st.download_button(
                    "Text summary",
                    data="\n".join([
                        "DeepShield Forensic Summary",
                        f"Analysis date and time: {analyzed_at}",
                        f"Source filename: {file.name}",
                        f"Local record ID: {record_id if record_id is not None else 'not recorded'}",
                        f"Evidence SHA-256: {fingerprint['sha256']}",
                        f"Verdict: {result['label']}",
                        f"Confidence: {result['confidence']:.1%}",
                        f"P(Real): {result['prob_real']:.3f}",
                        f"P(Fake): {1.0 - result['prob_real']:.3f}",
                        f"Advisory risk score: {risk['risk_score']:.1f}/100 ({risk['risk_level']})",
                        f"Frames analyzed: {result['frames_analyzed']}",
                        f"Frames below decision threshold: {fake_votes}",
                        "Interpretation: advisory forensic signal only. Review with context and human judgment.",
                    ]),
                    file_name="deepshield_forensic_summary.txt", mime="text/plain",
                    key="download_video_summary_txt", use_container_width=True,
                )
            _copy_summary(result["label"], result["confidence"], result["prob_real"],
                          frames=result["frames_analyzed"])

    except Exception as e:
        st.error("Video scan could not be completed. Check that the file is a readable MP4, AVI, or MOV and retry.")
        st.caption(f"Diagnostic: {type(e).__name__}: {e}")
    finally:
        if os.path.exists(vid_path):
            os.unlink(vid_path)


# ─────────────────────────────────────────────────────────────────────────────
# Webcam tab — Cloud compatible with st.camera_input fallback
# ─────────────────────────────────────────────────────────────────────────────
def _webcam_tab():
    webrtc_available = False
    try:
        from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
        import av
        webrtc_available = True
    except ImportError:
        webrtc_available = False

    cam_mode = st.radio(
        "Capture mode",
        ["Camera snapshot", "Live stream"],
        horizontal=True,
        help="Snapshot analyzes one still image. Live stream depends on browser camera permissions and local network support.",
    )

    if cam_mode == "Camera snapshot":
        _camera_snapshot_mode()
    else:
        _live_stream_mode(webrtc_available)


def _camera_snapshot_mode():
    """Analyze one browser-captured still image, shown in sub-tabs."""
    st.caption("Snapshot mode analyzes a single still image; it does not assess motion.")

    camera_image = st.camera_input("Take a picture")
    if camera_image is None:
        return

    try:
        payload = camera_image.getvalue()
        key = hashlib.sha256(payload).hexdigest()
        cached = st.session_state.get("_deepshield_cam_scan")

        if cached and cached["key"] == key:
            label = cached["label"]
            confidence = cached["confidence"]
            prob_real = cached["prob_real"]
            reasoning = cached["reasoning"]
            risk = cached["risk"]
            record_id = cached["record_id"]
            analyzed_at = cached["analyzed_at"]
        else:
            from inference.predict import (
                build_prediction_explanation, get_transform, preprocess_image, predict,
            )
            import torch

            model, device = _load_model()
            img_array = np.array(Image.open(BytesIO(payload)).convert("RGB"))

            with st.spinner("Analyzing…"):
                tensor = preprocess_image(img_array, get_transform())
                with torch.no_grad():
                    label, confidence = predict(model, tensor, device)
                    logit = model(tensor.to(device))[0, 0].item()
                    prob_real = torch.sigmoid(torch.tensor(logit)).item()

            review_required = abs(prob_real - 0.5) < 0.15
            reasoning = build_prediction_explanation(label, confidence, prob_real)
            risk = assess_media_risk(
                prob_real, confidence, media_type="image",
                suspicious_frames=0, review_required=review_required,
            )
            analyzed_at = time.strftime("%Y-%m-%d %H:%M:%S")
            record_id = _log_analysis(
                "image", label, confidence, prob_real, "camera_snapshot",
                {
                    "source": "webcam_snapshot",
                    "risk_score": risk["risk_score"],
                    "review_required": review_required,
                    "sha256": key,
                    "file_name": "camera_snapshot.png",
                    "case_id": f"CAM-{int(time.time())}",
                },
            )
            st.session_state["_deepshield_cam_scan"] = {
                "key": key, "label": label, "confidence": confidence,
                "prob_real": prob_real, "reasoning": reasoning, "risk": risk,
                "record_id": record_id, "analyzed_at": analyzed_at,
            }

        _hr()
        tab_v, tab_e, tab_r, tab_p = st.tabs(
            ["✅ Verdict", "🧠 Explain", "⚠️ Risk", "📄 Report"]
        )

        with tab_v:
            left, right = st.columns([1, 1])
            with left:
                st.image(payload, caption="Captured image", use_container_width=True)
            with right:
                _verdict_row(label, confidence, prob_real)
                _certainty_badge(prob_real)
                _review_banner(prob_real)
                m1, m2 = st.columns(2)
                m1.metric("P(Real)", f"{prob_real:.3f}")
                m2.metric("Model confidence", f"{confidence:.1%}")
            g1, g2 = st.columns(2)
            with g1:
                _authenticity_gauge(prob_real)
            with g2:
                _donut(prob_real)

        with tab_e:
            _render_reasoning(reasoning, label, prob_real, confidence)

        with tab_r:
            _risk_assessment_panel(
                prob_real, confidence, "image",
                review_required=abs(prob_real - 0.5) < 0.15,
            )
            _forensic_summary_panel(label, confidence, prob_real, "camera snapshot", risk=risk)
            st.caption(f"Local record ID: {record_id if record_id is not None else 'not recorded'}")

        with tab_p:
            report_bytes = _build_pdf_report(
                label, confidence, prob_real,
                "DeepShield Camera Snapshot Report",
                [
                    "Analysis type: camera snapshot (single still image)",
                    f"Local record ID: {record_id if record_id is not None else 'not recorded'}",
                    f"Evidence SHA-256: {key}",
                    f"Advisory risk score: {risk['risk_score']:.1f}/100 ({risk['risk_level']})",
                    "Recommendation: review with context and preserve evidence if suspicious.",
                ],
                highlights=[
                    (reasoning or {}).get("summary", ""),
                    "A single snapshot does not assess motion or temporal consistency.",
                ],
                analyzed_at=analyzed_at,
            )
            st.write("Download a PDF with the verdict, scores and evidence hash.")
            st.download_button(
                "Download snapshot report (PDF)",
                data=report_bytes,
                file_name="deepshield_camera_report.pdf",
                mime="application/pdf",
                key="download_camera_pdf",
            )
            _copy_summary(label, confidence, prob_real)

    except Exception as e:
        st.error("Camera snapshot could not be analyzed. Check browser camera permission and try again.")
        st.caption(f"Diagnostic: {type(e).__name__}: {e}")

def _live_stream_mode(webrtc_available: bool):
    """WebRTC live stream with Live / Trend / Risk / Report sub-tabs."""
    if not webrtc_available:
        st.warning("Live stream is unavailable in this environment. Use Camera snapshot mode instead.")
        return

    try:
        import threading
        from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
        import av

        model, device = _load_model()

        class _Processor(VideoProcessorBase):
            def __init__(self):
                from inference.predict import get_transform
                self._transform = get_transform()
                self.label = ""
                self.confidence = 0.0
                self.prob_real = 0.5
                self.history = []          # list of P(Real) values over time
                self.lock = threading.Lock()
                self._n = 0

            def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
                img = frame.to_ndarray(format="bgr24")
                if self._n % 3 == 0:
                    from inference.predict import preprocess_image, predict
                    import torch
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    tensor = preprocess_image(rgb, self._transform)
                    with torch.no_grad():
                        label, conf = predict(model, tensor, device)
                        logit = model(tensor.to(device))[0, 0].item()
                        prob = torch.sigmoid(torch.tensor(logit)).item()
                    with self.lock:
                        self.label, self.confidence, self.prob_real = label, conf, prob
                        self.history.append(prob)
                        self.history = self.history[-300:]
                self._n += 1

                h, w = img.shape[:2]
                bar_w = int(w * self.prob_real)
                bar_col = (45, 143, 78) if self.prob_real >= 0.5 else (64, 64, 185)
                cv2.rectangle(img, (0, 0), (w, 5), (50, 50, 50), -1)
                cv2.rectangle(img, (0, 0), (bar_w, 5), bar_col, -1)
                return av.VideoFrame.from_ndarray(img, format="bgr24")

        RTC_CONFIG = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        )

        tab_l, tab_t, tab_r, tab_p = st.tabs(["🔴 Live", "📈 Trend", "⚠️ Risk", "📄 Report"])

        with tab_l:
            _, cam_col, _ = st.columns([0.1, 0.8, 0.1])
            with cam_col:
                ctx = webrtc_streamer(
                    key="deepshield-webcam",
                    video_processor_factory=_Processor,
                    rtc_configuration=RTC_CONFIG,
                    media_stream_constraints={"video": True, "audio": False},
                )
            live_box = st.empty()
            st.caption(
                "The top bar on the video shows P(Real). The score refreshes every three frames; "
                "it is not temporal video analysis."
            )

        with tab_t:
            trend_box = st.empty()

        with tab_r:
            risk_box = st.empty()

        saved = st.session_state.get("_live_history", [])

        with tab_p:
            if len(saved) >= 3:
                avg = float(np.mean(saved))
                real_pct = 100.0 * sum(1 for p in saved if p >= 0.5) / len(saved)
                summary_text = "\n".join([
                    "DeepShield Live Session Summary",
                    f"Created: {time.strftime('%Y-%m-%d %H:%M:%S')}",
                    f"Checks made: {len(saved)}",
                    f"Average P(Real): {avg:.3f}",
                    f"Lowest P(Real): {min(saved):.3f}",
                    f"Share of checks leaning Real: {real_pct:.0f}%",
                    "Interpretation: advisory signal only. Review with context and human judgment.",
                ])
                st.write("Summary of your last live session.")
                st.code(summary_text, language=None)
                st.download_button(
                    "Download session summary (TXT)",
                    data=summary_text,
                    file_name="deepshield_live_summary.txt",
                    mime="text/plain",
                    key="download_live_summary",
                )
            else:
                st.info("Start the stream and let it run for a few seconds. A summary appears here after you stop it.")

        # Keep the screen updating while the stream is playing
        while ctx.state.playing:
            proc = ctx.video_processor
            if proc is not None:
                with proc.lock:
                    label, conf, prob = proc.label, proc.confidence, proc.prob_real
                    hist = list(proc.history)

                if label:
                    st.session_state["_live_history"] = hist

                    with live_box.container():
                        _verdict_row(label, conf, prob)
                        _certainty_badge(prob)
                        st.progress(float(prob), text=f"P(Real) = {prob:.0%}")

                    with trend_box.container():
                        recent = hist[-10:]
                        t1, t2, t3, t4 = st.columns(4)
                        t1.metric("Checks", len(hist))
                        t2.metric("Average", f"{np.mean(hist):.3f}")
                        t3.metric("Lowest", f"{min(hist):.3f}")
                        t4.metric("Last 10 avg", f"{np.mean(recent):.3f}")
                        st.line_chart(hist, height=240)
                        st.caption("P(Real) over time. Values near 0.5 are uncertain.")

                    with risk_box.container():
                        _risk_assessment_panel(
                            float(np.mean(hist[-10:])), conf, "image",
                            review_required=abs(prob - 0.5) < 0.15,
                        )
                else:
                    live_box.caption("Starting analysis…")
            time.sleep(1.0)

    except Exception as e:
        st.error("Live stream could not start. Check camera permission, browser compatibility, and network access, then try Camera snapshot.")
        st.caption(f"Diagnostic: {type(e).__name__}: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def _sidebar() -> bool:
    with st.sidebar:
        st.selectbox(
            "Language / भाषा",
            ["en", "hi"],
            format_func=lambda c: {"en": "English", "hi": "हिंदी"}[c],
            key="lang",
        )
        st.markdown("**DeepShield**")
        st.caption("Local inference · explainable outputs")
        st.divider()

        st.markdown("### Quick status")
        summary = get_summary()
        st.metric("Stored analyses", summary["total"])
        st.metric("Average P(Real)", f"{summary['avg_prob_real']:.3f}")

        st.divider()
        st.caption("Research note: local-only forensic aid. Not an automatic moderation, takedown, or external platform search system.")

        show_gradcam = st.checkbox(
            "Grad-CAM overlay",
            value=False,
            help="Shows a coarse visual attribution map for an image; it is not proof of manipulation. Adds ~1–2 s.",
        )

        with st.expander("Score guide"):
            st.caption("P(Real) > 0.9 → model strongly leans Real")
            st.caption("P(Real) 0.6–0.9 → model leans Real")
            st.caption("P(Real) 0.4–0.6 → near the decision boundary")
            st.caption("P(Real) < 0.4 → model leans Fake")

        with st.expander("About the model"):
            st.caption("Model: EfficientNet-B0")
            st.caption("Dataset: 140k-faces")
            st.caption("Inference runs locally. The app may download the checkpoint if it is missing.")

        st.divider()
        st.caption("**Theme:** Use the menu (⋮) at top-right → Settings → Theme (Light / Dark).")

    return show_gradcam


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
FEATURES = [
    ("image", "🖼️", "tab_image",
     "Scan a photo and check if it looks real or fake.",
     "फोटो जाँचें कि वह असली है या नकली।"),
    ("video", "🎬", "tab_video",
     "Scan a video frame by frame with a timeline.",
     "वीडियो को फ्रेम-दर-फ्रेम जाँचें।"),
    ("camera", "📷", "tab_camera",
     "Check a live camera snapshot or stream.",
     "लाइव कैमरा से जाँच करें।"),
    ("overview", "📊", "tab_overview",
     "See all past scans, totals and history.",
     "अब तक के सभी स्कैन और इतिहास देखें।"),
    ("risk", "⚠️", "tab_risk",
     "View the risk score of your latest scan.",
     "आपके आखिरी स्कैन का जोखिम स्कोर देखें।"),
    ("matches", "🔍", "tab_matches",
     "Find copies of a file in your local history.",
     "लोकल इतिहास में फ़ाइल की कॉपी खोजें।"),
    ("safety", "🛡️", "tab_safety",
     "Steps to take and where to report harmful media.",
     "हानिकारक मीडिया पर क्या करें और कहाँ रिपोर्ट करें।"),
]


def _go(page: str):
    st.session_state["page"] = page


def _home_page():
    lang = st.session_state.get("lang", "en")
    summary = get_summary()

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total scans" if lang == "en" else "कुल स्कैन", summary["total"])
    s2.metric("Real" if lang == "en" else "असली", summary["real"])
    s3.metric("Fake" if lang == "en" else "नकली", summary["fake"])
    s4.metric("Needs review" if lang == "en" else "जाँच ज़रूरी", summary["review"])

    st.markdown("### What would you like to do?" if lang == "en" else "### आप क्या करना चाहेंगे?")
    for start in range(0, len(FEATURES), 4):
        cols = st.columns(4)
        for col, (key, icon, title_key, d_en, d_hi) in zip(cols, FEATURES[start:start + 4]):
            with col.container(border=True):
                st.markdown(f"#### {icon} {t(title_key)}")
                st.markdown(
                    f'<div class="card-desc">{d_hi if lang == "hi" else d_en}</div>',
                    unsafe_allow_html=True,
                )
                st.button(
                    "Open" if lang == "en" else "खोलें",
                    key=f"open_{key}",
                    on_click=_go,
                    args=(key,),
                    use_container_width=True,
                )


def _risk_page():
    st.markdown("### Digital content risk overview")
    st.write(
        "Risk scores are advisory only and represent the model's uncertainty "
        "and evidence pattern, not a legal judgment."
    )
    latest = get_recent_results(limit=1)
    if latest:
        row = latest[0]
        _risk_assessment_panel(
            row["prob_real"],
            row["confidence"],
            row["media_type"],
            suspicious_frames=int((row.get("details") or {}).get("suspicious_frames", 0)),
            review_required=(row["label"] == "Needs Human Review"),
        )
        st.caption(f"Latest record: {row['label']} · {row['media_type']} · {row['created_at']}")
    else:
        st.info("Risk overview will appear after the first completed image or video scan.")


def _matches_page():
    st.markdown("### Local fingerprint matching")
    st.caption(
        "Compares this upload with saved analysis records only. "
        "It does not search external websites or social media."
    )
    uploaded = st.file_uploader(
        "Upload a file for local matching check",
        type=["jpg", "jpeg", "png", "mp4", "mov", "avi"],
        key="local_matching_upload",
    )
    if uploaded is not None:
        payload = uploaded.getvalue()
        if not payload:
            st.warning("The uploaded file is empty. Please choose a valid media file.")
        elif len(payload) > MAX_UPLOAD_BYTES:
            st.error("The upload exceeds the 200 MiB upload limit.")
        else:
            fingerprint = build_fingerprint(payload, file_name=uploaded.name)
            if not fingerprint["sha256"] or not fingerprint["visual_hashes"]:
                st.error("Could not read this upload as a supported image or video. No local match was attempted.")
            else:
                st.code(
                    f"SHA-256: {fingerprint['sha256']}\n"
                    f"Visual difference hash: {fingerprint['perceptual_hash']}\n"
                    f"Visual samples: {len(fingerprint['visual_hashes'])}\n"
                    f"Size: {fingerprint['size_bytes']} bytes"
                )
                _circulation_tracker_panel(file_bytes=payload)
    else:
        st.info("Upload a file to compare against the local history database.")
    _hr()
    search_helpers()

def _page_header(page: str):
    """Feature name shown under the title on every page except Home."""
    for key, icon, title_key, _, _ in FEATURES:
        if key == page:
            st.markdown(f"### {icon} {t(title_key)}")
    _hr()

def main():
    st.session_state.setdefault("page", "home")

    if st.session_state["page"] == "home":
        st.markdown('<div class="ds-title">DeepShield</div>', unsafe_allow_html=True)
    else:
        arrow_col, title_col = st.columns([1, 14], vertical_alignment="center")
        arrow_col.button("←", key="back_home", on_click=_go, args=("home",), help="Back to Home")
        title_col.markdown('<div class="ds-title">DeepShield</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ds-subtitle">LOCAL MEDIA ANALYSIS <span> / </span> IMAGE + VIDEO SCANS</div>',
        unsafe_allow_html=True,
    )

    if not os.path.isfile(MODEL_PATH):
        with st.spinner("Downloading model from GitHub…"):
            if not _ensure_model():
                st.error(
                    f"Model not found at `{MODEL_PATH}` and download failed. "
                    "Train locally with `python -m training.train` or check your connection."
                )
                return

    show_gradcam = _sidebar()

    st.session_state.setdefault("page", "home")
    page = st.session_state["page"]

    if page == "home":
        _home_page()
        return

    _page_header(page)

    if page == "image":
        _image_tab(show_gradcam)
    elif page == "video":
        _video_tab(show_gradcam)
    elif page == "camera":
        _webcam_tab()
    elif page == "overview":
        _dashboard_panel()
    elif page == "risk":
        _risk_page()
    elif page == "matches":
        _matches_page()
    elif page == "safety":
        _cyber_help_panel()
    
# ─────────────────────────────────────────────────────────────────────────────
# Main — Called directly (no if __name__ guard for Streamlit Cloud compatibility)
# ─────────────────────────────────────────────────────────────────────────────

# Debug: Confirm app is loading (remove after confirming deployment works)
# st.write("✅ App loaded successfully")

try:
    main()
except Exception as e:
    st.error(f"❌ Application error: {str(e)}")
    st.exception(e)
    