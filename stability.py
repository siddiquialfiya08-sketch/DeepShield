import os
import tempfile
from io import BytesIO

from PIL import Image, ImageFilter


def _variants(img):
    """Yield (name, modified image) pairs."""
    w, h = img.size
    yield "Original", img

    for q in (60, 30):
        buf = BytesIO()
        img.save(buf, "JPEG", quality=q)
        buf.seek(0)
        yield f"JPEG quality {q}", Image.open(buf).convert("RGB")

    small = img.resize((max(1, w // 2), max(1, h // 2)))
    yield "Resized to 50%", small.resize((w, h))

    yield "Slight blur", img.filter(ImageFilter.GaussianBlur(1.5))

    dx, dy = int(w * 0.05), int(h * 0.05)
    yield "Center crop 90%", img.crop((dx, dy, w - dx, h - dy))


def run_stability_test(model_path, payload, predict_fn):
    """Run the model on the original and each modified copy."""
    img = Image.open(BytesIO(payload)).convert("RGB")
    rows = []
    for name, variant in _variants(img):
        path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                variant.save(tmp, "PNG")
                path = tmp.name
            out = predict_fn(model_path, path)
            rows.append({
                "Test": name,
                "P(Real)": round(float(out["prob_real"]), 3),
                "Verdict": out["label"],
            })
        finally:
            if path and os.path.exists(path):
                os.unlink(path)
    return rows


def summarize_stability(rows):
    """Return (level, message) where level is stable / moderate / unstable."""
    base = rows[0]["Verdict"]
    flips = [r["Test"] for r in rows[1:] if r["Verdict"] != base]
    probs = [r["P(Real)"] for r in rows]
    spread = max(probs) - min(probs)

    if flips or spread > 0.30:
        msg = "The verdict changed under simple edits"
        if flips:
            msg += f" ({', '.join(flips)})"
        return "unstable", msg + ". Treat this result with caution and get a human review."
    if spread > 0.15:
        return "moderate", f"The score moved by {spread:.2f} but the verdict stayed the same."
    return "stable", f"The verdict held up under all tests (score moved only {spread:.2f})."