# 🛡️ DeepShield — Offline Explainable Deepfake Detection System


A local-first deepfake research application built on **EfficientNet-B0**, with image Grad-CAM attribution, sampled-frame video analysis, a Streamlit UI, and a FastAPI inference API.

---

## 📌 Overview

Deepfake technology uses generative AI to create highly realistic synthetic faces in images and videos. While powerful, it poses serious risks — misinformation, identity fraud, impersonation, and reputational harm.

**DeepShield** provides local forensic signals that:

- Classifies images and sampled video frames as **Real**, **Fake**, or **Needs Human Review**
- Provides **confidence scores** and **P(Real) / P(Fake)** probabilities
- Provides image **Grad-CAM attribution maps** and plain-language score explanations
- Stores analysis metadata and fingerprints in a local SQLite database; uploaded media is not stored as history

Inference runs in the local process. If `saved_models/best_model.pth` is missing, the Streamlit app attempts to download it from the configured GitHub release. WebRTC live camera mode may use network connectivity for ICE/STUN; public deployment is not configured or verified.

---

## 🏗️ System Architecture

```
┌─────────────────────┐
│   Image / Video /   │
│   Camera Snapshot   │
└──────────┬──────────┘
           ↓
┌─────────────────────┐
│   Video Sampling    │  ← Uniform samples; optional face crop for video frames
│   Image: direct     │  ← Image path does not run face detection
└──────────┬──────────┘
           ↓
┌─────────────────────┐
│  Image Preprocessing│  ← Resize 224×224, ImageNet normalize
└──────────┬──────────┘
           ↓
┌──────────────────────────────────────┐
│         DeepfakeCNN Model            │
│                                      │
│  EfficientNet-B0 (current checkpoint) │  → binary logit
│  Optional FFT branch                  │  → disabled in default model/checkpoint
└──────────┬───────────────────────────┘
           ↓
┌─────────────────────┐
│  Classification     │  Real / Fake + confidence score
└──────────┬──────────┘
           ↓
┌─────────────────────┐
│  Grad-CAM Module    │  Visual heatmap over suspicious regions
└─────────────────────┘
```

---

## ✨ Feature status

### ✅ Fully implemented

| Feature | Status | Details |
|---|---|---|
| **EfficientNet-B0 detection pipeline** | Implemented | Image and video analysis working with the current model and inference flow |
| **Image detection and reasoning** | Implemented | Uses the existing checkpoint; outputs a score-derived verdict and confidence, not verified forensic proof |
| **Image Grad-CAM** | Implemented | Coarse visual attribution overlay; not pixel-accurate evidence. API supports optional base64 overlay output |
| **Video analysis** | Implemented | Samples frames, aggregates scores, and plots a per-video frame-score timeline; it does not model motion or temporal consistency |
| **Risk score** | Implemented, advisory | Deterministic heuristic using model scores, review status, fake-scored frame count, and media type; not a calibrated harm probability |
| **Local analysis history** | Implemented | SQLite stores verdicts, scores, filenames, and fingerprints; raw uploads are not stored in history |
| **PDF / TXT / JSON exports** | Implemented | Includes analysis time and model outputs; reports are advisory and do not establish source, intent, or manipulation technique |
| **Local fingerprint comparison** | Implemented, coarse | SHA-256 exact matches and versioned 64-bit visual difference-hash comparisons against the latest 50 fingerprints in local analysis history |
| **Upload validation and temporary cleanup** | Implemented | Streamlit and API validate supported type/readability and cap uploads at 200 MiB; temporary media files are removed in `finally` paths |
| **Webcam snapshot** | Implemented, limited | Runs image inference and stores a history record; does not provide the full image report/Grad-CAM workflow |
| **Live webcam stream** | Partial / environment-dependent | Uses Streamlit WebRTC when dependencies and browser/network conditions permit; not verified as a deployment feature |
| **FastAPI image/video inference** | Implemented locally | Includes upload validation and structured video response; API has no authentication or rate limiting and is not ready for public exposure |

### ⚠️ Partially implemented

| Feature | Status | Details |
|---|---|---|
| **Visual similarity matching** | Partial | Uses a coarse difference hash, with a 90% Hamming-similarity threshold; video uses up to five sampled frames and needs matches across at least 60% of comparable samples. It can miss transformed copies and produce false leads. Legacy unversioned hashes are not used for approximate matches |
| **Case management** | Partial | Local IDs and analysis metadata only; there is no evidence chain-of-custody, user/role management, or retention interface |
| **Video Grad-CAM** | Partial | The Streamlit UI may show attribution for one selected preview frame only; no video-wide explanation is generated |

### 🔮 Future work

| Feature | Status | Details |
|---|---|---|
| **External social-media search** | Future | Requires platform APIs, permission, and implementation |
| **Circulation timeline** | Future | No URL/source observation records or external circulation events are collected |
| **Automatic moderation or takedown** | Future | Not implemented; would require authorized platform integrations |
| **Public deployment** | Future | Not started; local security and deployment review remain necessary |

### ❌ Unavailable in this build

| Feature | Status | Details |
|---|---|---|
| **Instagram, Facebook, YouTube, or wider-internet search** | Unavailable | No search, crawling, monitoring, or platform connector is present |
| **Circulation tracking timeline** | Unavailable | The Tracker tab compares an uploaded item only with stored local analysis fingerprints; it does not show when or where copies circulated |
| **Direct social media enforcement actions** | Unavailable | No blocking, removal, or moderation action is implemented |

> DeepShield is a local forensic support tool. Its risk scores and visual matches are advisory. The Tracker tab performs local fingerprint matching only; it does not search Instagram, Facebook, YouTube, or the wider internet and does not provide a circulation timeline. It does not automatically remove, block, or moderate external content.

---

## 📂 Project Structure

```
DeepShield/
│
├── api/                        ← FastAPI backend
│   ├── main.py                 ← App entry point, model loaded at startup
│   ├── schemas.py              ← Pydantic response models
│   └── routes/
│       ├── predict.py          ← POST /predict/image, POST /predict/video
│       └── stream.py           ← WS /ws/webcam (real-time frame inference)
│
├── model/
│   ├── cnn_model.py            ← DeepfakeCNN (EfficientNet-B0 + optional FrequencyBranch)
│   ├── frequency_branch.py     ← FFT-based spectral feature extractor
│   └── loss.py
│
├── inference/
│   ├── predict.py              ← load_model, predict, predict_image, predict_video, predict_with_gradcam
│   ├── forensics.py            ← structured video evidence and suspicious-frame analysis
│   └── realtime_inference.py   ← CLI webcam / video loop with frame skipping
│
├── training/
│   ├── train.py                ← Two-phase EfficientNet fine-tuning
│   ├── evaluate.py             ← Test-set evaluation with tqdm progress
│   ├── dataset.py              ← DataLoader, balanced subset sampling
│   ├── metrics.py              ← Accuracy, precision, recall, F1, confusion matrix
│   └── early_stopping.py
│
├── preprocessing/
│   ├── face_detector.py        ← detect_and_crop_face() using OpenCV Haar cascade
│   ├── frame_extractor.py      ← Extract 30 frames/video with multiprocessing
│   ├── dataset_split.py        ← Sort raw videos → real/ fake/ using metadata.json
│   ├── split_train_val_test.py ← 70/15/15 split grouped by video ID
│   └── augmentations.py
│
├── explainability/
│   ├── gradcam.py              ← Grad-CAM with forward + backward hooks
│   └── heatmap_utils.py        ← Heatmap colormap overlay
│
├── saved_models/
│   └── best_model.pth          ← Best checkpoint saved during training
│
├── app.py                      ← Streamlit UI (Image / Video / Webcam tabs)
├── report_generation.py        ← Styled local PDF forensic report renderer
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Deep Learning** | PyTorch, TorchVision |
| **Model** | EfficientNet-B0 (ImageNet pretrained) |
| **Video model** | Video-specific EfficientNet-B0 fine-tuned from `best_model.pth` on extracted video face frames |
| **Computer Vision** | OpenCV |
| **Frequency Analysis** | PyTorch FFT (`torch.fft.fft2`, fftshift) |
| **Explainability** | Grad-CAM (backward hooks) |
| **Frontend** | Streamlit, streamlit-webrtc, Plotly |
| **Backend API** | FastAPI, Uvicorn, WebSockets |
| **Data / Metrics** | NumPy, Pandas, Scikit-learn |
| **Training utilities** | tqdm, early stopping |

The FFT/frequency branch exists in the model code but is disabled by the default model configuration and is not used by the current checkpoint inference path. The video UI uses the video-specific checkpoint when present and falls back to `best_model.pth` otherwise.

---

## 📊 Model Validation Status

The existing `saved_models/best_model.pth` checkpoint was evaluated without retraining or modification. Its SHA-256 is `95522919435fdde6f82e66b5c477f671e9a03a1af372aef1906a97ff76b2ba1c`.

| Measure | Balanced held-out result |
|---|---:|
| Sample size | 2,000 images (1,000 fake, 1,000 real) |
| Accuracy | 94.15% |
| Precision (fake positive class) | 93.58% |
| Recall (fake) | 94.80% |
| F1 (fake) | 94.19% |
| False-positive rate (real classified fake) | 6.50% |
| False-negative rate (fake classified real) | 5.20% |
| Confusion matrix (true rows fake/real; predicted columns fake/real) | `[[948, 52], [65, 935]]` |

The deterministic subset is drawn from the configured 140k dataset's test split. Its CSV has 20,000 entries (10,000/class); the training CSV has 100,000 entries, with no shared source IDs and no path/label mismatches. The evaluation screened all 100,000 training images using a 64-bit DCT perceptual hash and excluded test candidates within Hamming distance 4 of training images; 308 candidates were excluded and one selected-test near-duplicate was excluded. The seeded test subset and detailed per-image scores are recorded in `results/image_evaluation_baseline.json`.

### Investigated false negative

`datasets/video_frames/test/fake/168_222_f0.jpg` is correctly in the `fake` folder and comes from the FF++ manipulated sequence `Deepfakes/c23/videos/168_222.mp4`. The inference and training conventions agree: `ImageFolder` maps `fake=0`, `real=1`; the loss uses Real as the positive logit target; checkpoint loading succeeds strictly; and inference preprocessing is numerically identical to the training evaluation transform (224×224 resize, RGB tensor, ImageNet normalization). The current checkpoint produces P(Real)=0.989632 on the full frame. Applying the existing face detector first lowers P(Real) to 0.827584, but still predicts Real.

The likely cause is cross-domain generalization failure, not an inverted label or normalization bug: the image model was trained on `1-million-fake-faces` synthetic fakes and FlickrFacesHQ real stills, while this sample is a compressed FF++ manipulated-video frame. Face cropping helps, suggesting the full-frame context affects the score, but it does not fix the error. The 94.15% result is therefore an in-domain still-image baseline, not evidence of cross-dataset robustness.

### Video evaluation caveat

Video scores are produced by sampling still frames and aggregating their image-model outputs; they are **not temporal deepfake detection** and do not analyze motion or frame-to-frame consistency. The existing `results/video_evaluation.json` reports 90% video accuracy, but it is not accepted here as a clean held-out result: the split was made independently for real and manipulated videos, and test fake clips reuse original source-video IDs found in train/validation (10 IDs overlap train and 3 overlap validation). The report also lacks a checkpoint hash. Do not treat that value as a reliable generalization metric until a source-disjoint video split is evaluated.

The source-disjoint FF++ evaluation below compares face-cropped inputs with the current full-frame path. No model fix or retraining was applied.

### FF++ Full-Frame vs Face-Crop Experiment (2026-10-09)

The approved experiment is saved in `results/ffpp_crop_ab.json`. It used the unchanged `saved_models/best_model.pth` checkpoint (SHA-256 `95522919435fdde6f82e66b5c477f671e9a03a1af372aef1906a97ff76b2ba1c`), fixed P(Real) threshold 0.5, identical uniformly sampled frames, the existing frame-quality rule, and horizontal-flip test-time augmentation for both conditions. The model was trained on the separate 140k still-image corpus; no FF++ videos were used to fit this checkpoint or tune this threshold.

| Metric | Full-frame | Face-cropped |
|---|---:|---:|
| Accuracy | 50.00% | 50.50% |
| Fake precision | 0.00% | 57.14% |
| Fake recall | 0.00% | 4.00% |
| Fake F1 | 0.00% | 7.48% |
| False-positive rate | 0.00% | 3.00% |
| False-negative rate | 100.00% | 96.00% |
| Confusion matrix (true rows fake/real; predicted columns fake/real) | `[[0, 100], [0, 100]]` | `[[4, 96], [3, 97]]` |

The cohort contains 200 videos (100 originals, 100 Deepfakes manipulations) in 50 connected source components. Each manipulated `a_b` clip was linked to both original source IDs, keeping both originals and related manipulation directions in the same external-validation cohort. There were no missing original sources. Across 1,555 sampled frames, face detection failed 18 times (1.16%); on failure the crop condition fell back to the full frame. Eleven videos used the existing low-quality-frame fallback. No videos were excluded.

Per-source results are in the JSON: by-manipulation-source metrics for Deepfakes, each of the 50 source-component breakdowns, and per-video/per-frame scores. Face-cropping changed seven video predictions: it correctly flipped four fake videos, but incorrectly flipped three real videos to fake. Component accuracy improved in 3 groups, regressed in 2, and was unchanged in 45. Despite a 0.50 percentage-point overall accuracy increase, fake recall remains only 4%, and real-video false positives rise to 3%.

**Recommendation: investigate further; do not adopt face-cropping as the default.** Its slight net accuracy gain is not meaningful against 96% fake misses and new false alarms on real clips. The experiment did not retrain, fine-tune, replace the checkpoint, or change production inference. Results apply only to the available FF++ c23 Deepfakes source and this fixed threshold; they do not establish temporal detection or performance on other manipulation methods/codecs.

---

## 📥 Dataset Setup

This project uses the **140k Real vs Fake Faces** dataset from Kaggle.

**Download link:** [https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)

After downloading, place it at the project root:

```
DeepShield/
└── 140k-faces/
    └── real_vs_fake/
        └── real-vs-fake/
            ├── train/
            │   ├── real/
            │   └── fake/
            ├── valid/
            │   ├── real/
            │   └── fake/
            └── test/
                ├── real/
                └── fake/
```

> The `140k-faces/` folder is in `.gitignore` and must be placed manually on each machine.

The dataset is needed for training and evaluation, not for local inference when the model checkpoints are already present under `saved_models/`.

---

## 🚀 Full Setup & Workflow

### Prerequisites

#### 1. System libraries (macOS — install before creating the venv)

```bash
brew install xz cmake libomp
```

#### 2. Python version (3.10+ recommended)

```bash
pyenv install 3.12.2
pyenv local 3.12.2
```

#### 3. Virtual environment

```bash
python3 -m venv venv
source venv/bin/activate       # macOS / Linux
# venv\Scripts\activate        # Windows
```

#### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

### Step 1 — Train the Model

```bash
python -m training.train
```

Trains DeepfakeCNN using two-phase EfficientNet fine-tuning for up to 50 epochs. Best checkpoint is saved to `saved_models/best_model.pth` whenever validation accuracy improves. Training was not run as part of the feature audit.

**Training phases:**
- **Phase 1** (epochs 1–5): Backbone frozen, only the classifier head trains at lr=1e-4
- **Phase 2** (epoch 6+): Last two EfficientNet blocks unfrozen, full model trains at lr=1e-5

---

### Step 2 — Evaluate on the Test Set

```bash
python -m training.evaluate
```

Loads `saved_models/best_model.pth` and reports Accuracy, Precision, Recall, F1, and Confusion Matrix on the held-out test set. Includes a tqdm progress bar.

No numerical sample metrics are included here; use the output from an evaluation run on the locally available held-out dataset. The current checkpoint has not been validated to those metrics in this audit.

---

### Step 3 — Launch the Streamlit App

#### Quick local demo (Windows PowerShell)

```powershell
py -3 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

If the project virtual environment and dependencies already exist, activate it and run `streamlit run app.py`. The default address is `http://localhost:8501`. Image Scan and Video Scan are the first two workflows; Overview, Live Camera, Risk, Local Matches, and Safety remain available in the same app.

```bash
streamlit run app.py
```

Opens the UI at `http://localhost:8501`.

#### 📷 Image Tab
- Upload any face image (JPG/PNG)
- Shows verdict card with confidence %, P(Real), P(Fake)
- Enable **Grad-CAM** in the sidebar for a coarse image attribution map; it is not proof of manipulation
- Plotly donut chart shows Real/Fake probability split

#### 🎬 Video Tab
- Upload a video (MP4/AVI/MOV)
- Choose how many frames to analyze (4–32)
- Summary metrics: frames analyzed, avg P(Real), real/fake frame counts
- Interactive **per-frame P(Real) chart** (video analysis timeline only, not a circulation timeline)
- **Frame distribution histogram** showing score spread
- Collapsible per-frame detail table

#### 📹 Webcam Tab
- Browser camera snapshot and optional WebRTC live stream
- Live streaming depends on installed WebRTC packages and browser/network support; camera snapshot is the simpler fallback
- Webcam flow is not the full image-report and Grad-CAM workflow

**Sidebar options:**
- Toggle Grad-CAM overlay
- Score interpretation table (what P(Real) ranges mean)

---

### Step 4 — Run the FastAPI Backend

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Model is loaded **once at startup** and reused for all requests.

Interactive API docs: `http://localhost:8000/docs`

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Check if model is loaded and which device is in use |
| `/predict/image` | POST | Upload image → verdict, score-derived reasoning; `?gradcam=true` also returns `gradcam_overlay_base64` |
| `/predict/video` | POST | Upload video → verdict, timestamps, suspicious frames, metadata, and limitations |
| `/ws/webcam` | WebSocket | Send JPEG bytes → receive JSON predictions in real-time |

Example request (image):
```bash
curl -X POST http://localhost:8000/predict/image \
  -F "file=@face.jpg"
```

Example response:
```json
{
  "label": "Fake",
  "confidence": 0.9312,
  "prob_real": 0.0688
}
```

Video requests accept `num_frames` and `top_k` query parameters. The response includes
an authenticity score based on average `P(Real)`, but manipulation type remains
`Undetermined` because the current model is binary and does not classify techniques.

---

### Step 5 — CLI Real-Time Inference (Webcam or Video)

```bash
# Webcam
python -m inference.realtime_inference

# Video file
python -m inference.realtime_inference --video path/to/video.mp4

# With Grad-CAM overlay
python -m inference.realtime_inference --video path/to/video.mp4 --gradcam
```

Press **Q** to quit. Inference runs every 3rd frame for smooth display.

---

### Quick Reference

```bash
# ── Environment ─────────────────────────────────────────
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# ── Train ───────────────────────────────────────────────
python -m training.train

# ── Evaluate ────────────────────────────────────────────
python -m training.evaluate

# ── Evaluate complete videos ────────────────────────────
python -m training.evaluate_video \
  --real-dir datasets/ffpp/original_sequences/youtube/c23/videos \
  --fake-dir datasets/ffpp/manipulated_sequences/Deepfakes/c23/videos

# ── Evaluate extracted video test frames ─────────────────
python -m training.evaluate_video_frames

# ── Build a larger multi-manipulation video dataset ──────
python preprocess_face_video.py --clean \
  --real-dir datasets/ffpp/original_sequences/youtube/c23/videos \
  --fake-dir datasets/ffpp/manipulated_sequences/Deepfakes/c23/videos \
  --fake-dir datasets/ffpp/manipulated_sequences/FaceSwap/c23/videos

# ── Streamlit UI ────────────────────────────────────────
streamlit run app.py

# ── FastAPI backend ─────────────────────────────────────
uvicorn api.main:app --reload --port 8000

# ── CLI webcam / video ───────────────────────────────────
python -m inference.realtime_inference [--video <path>] [--gradcam]
```

---

## 🔬 Model Architecture Details

### DeepfakeCNN

```
EfficientNet-B0 (pretrained on ImageNet)
  └── features[0..8]  (MBConv blocks)
  └── classifier
        ├── Dropout(0.4)
        └── Linear(1280 → 1)          # Default mode

Optional: use_frequency=True
  EfficientNet features (1280-dim)
  + FrequencyBranch (128-dim)
  → Linear(1408 → 256) → ReLU → Dropout(0.4) → Linear(256 → 1)
```

### FrequencyBranch

Detects spectral artefacts characteristic of GAN-generated images:

1. `torch.fft.fft2` — 2D Fast Fourier Transform
2. `fftshift` — centres low-frequency content for spatially-consistent conv filters
3. `log1p` — compresses extreme dynamic range of FFT magnitudes
4. Two Conv2D + BatchNorm + MaxPool blocks
5. Fully connected → 128-dim feature vector

### Two-Phase Training

| Phase | Epochs | LR | Backbone |
|---|---|---|---|
| Phase 1 (warm-up) | 1–5 | 1e-4 | Fully frozen |
| Phase 2 (fine-tune) | 6+ | 1e-5 | Last 2 blocks unfrozen |

---

## 📊 Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Overall correct classifications |
| Precision | Of predicted fakes, how many were actually fake |
| Recall | Of actual fakes, how many were caught |
| F1 Score | Harmonic mean of precision and recall |
| Confusion Matrix | True/False Positive/Negative breakdown |

---

## 🌐 Applications

- Social media content verification
- News authenticity validation
- Digital identity protection

---
## Application Screenshots

### Overview Dashboard
![Dashboard](screenshots/dashboard.png)

### Image Scan
![Image Scan](screenshots/image-scan.png)

### Video Scan
![Video Scan](screenshots/video-scan.png)

### Grad-CAM Explainability
![Grad-CAM](screenshots/gradcam.png)

### Live Camera
![Live Camera](screenshots/live-camera.png)

---

## ✅ Audit Verification (2026-10-09)

Run from the project root in PowerShell with the project virtual environment:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests
.\venv\Scripts\python.exe tests\verify_sample_media.py
Invoke-WebRequest -Uri http://localhost:8501 -UseBasicParsing -TimeoutSec 15
```

The sample-media smoke script uses repository samples and the existing checkpoints. In the audit run, image/video inference, image Grad-CAM, FastAPI image/video upload handlers, local SQLite persistence, and visual matching all completed. The labeled fake image `168_222_f0.jpg` was classified as **Real**; this is an observed miss, not an accuracy estimate. The FF++ real sample was classified Real and the manipulated sample returned Needs Human Review. These few samples do not establish model performance.

Repeat the focused image baseline and specific sample diagnosis with:

```powershell
.\venv\Scripts\python.exe -m training.evaluate_image_heldout --samples-per-class 1000 --seed 42 --batch-size 32 --output results/image_evaluation_baseline.json
.\venv\Scripts\python.exe tests\diagnose_image.py datasets\video_frames\test\fake\168_222_f0.jpg --label fake
```

The held-out evaluator scans the full training image split for near-duplicates before scoring and does not hardcode predictions. Its runtime depends on the CPU and image storage; the audit run took about 18.6 minutes.

Reproduce the approved FF++ A/B experiment with:

```powershell
.\venv\Scripts\python.exe -m training.evaluate_ffpp_crop_ab --num-frames 8 --output results/ffpp_crop_ab.json
```

The A/B command evaluates 200 local videos and took about 20.6 minutes on the audit machine. It does not use or modify `video_cnn_best.pth`, and it does not alter the app's full-frame image inference behavior.

The upload endpoints reject unsupported extensions, empty or malformed media, and files over 200 MiB. Temporary API/UI analysis files are cleaned up after success or failure. The local Tracker is fingerprint matching only: no circulation timeline, URL history, public search, or Instagram/Facebook/YouTube integration exists. The API has no authentication or rate limiting; do not expose it publicly as-is.
- Cybercrime and fraud detection
- Media forensics and journalism

---

## 🔮 Future Enhancements

- Temporal modeling with 3D CNN or Vision Transformer across video frames
- Audio-visual consistency check (voice + face sync)
- Browser extension for in-page detection
- Mobile deployment (CoreML / TFLite)
- Confidence calibration and uncertainty estimation

---

## 📜 License

This project is released under the MIT License.
