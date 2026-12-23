# Handwritten OCR & Explainable CNN Suite
https://emnist-handwriting-cnn-1.onrender.com/ (NOTE: Render's free tier may take ~30–50 seconds to wake up after sitting idle)

An interactive PyTorch web application for **single-character recognition**, **Grad-CAM visual explainability**, and **multi-character word/code OCR** trained on the `EMNIST Balanced` dataset (47 classes: digits `0–9`, uppercase `A–Z`, and 11 distinct lowercase letters `a, b, d, e, f, g, h, n, q, r, t`).

## Key Features

- **Multi-Character Word & Code OCR:** Uses a pure-NumPy breadth-first connected-component segmenter to isolate individual strokes, merge detached fragments (such as crossbars on `T` or dots on `i`), group characters into lines, run batched CNN inference, draw color-coded bounding boxes (Green ≥ 80%, Amber 50–79%, Red < 50%), and reconstruct copyable text.
- **Grad-CAM Explainability:** Hooks into the final convolutional layer (`features[:14]`, `64 × 14 × 14`) to overlay thermal saliency heatmaps on your input for any of the Top-5 predicted classes.
- **Pipeline X-Ray & Ambiguity Diagnostics:** Displays all four preprocessing stages side-by-side (Raw Input → Tight Crop → Aspect-Preserved `28×28` Tensor → Grad-CAM Overlay), alongside Block 1 & Block 2 `Conv2d` feature-map grids, Top-1 vs. Top-2 confidence margins, and look-alike cluster warnings.
- **Smart Upload Handling:** Handles both dark-on-light photos and light-on-dark drawings with border-based auto-inversion, Otsu thresholding, transparency flattening, and optional stroke thickening.
- **Human-in-the-Loop Session Tracker:** Logs predictions in session state with **Mark Correct** / **Flag Error** controls, inline ground-truth editing, live real-world accuracy tracking, and CSV export.

## Model & Training Pipeline

- **Dataset:** `EMNIST Balanced` (47 zero-indexed classes; merges visually identical pairs like `C/c`, `O/o`, `S/s`, `Z/z` while keeping distinct forms separate) with orientation transposition (`transpose(1, 2)`) to restore upright glyphs.
- **Architecture (`HandwrittenCNN`):**
  - Block 1: `2× Conv2d(3×3)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` → `Dropout2d(0.15)` (`32 × 14 × 14`)
  - Block 2: `2× Conv2d(3×3)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` → `Dropout2d(0.20)` (`64 × 7 × 7`)
  - Classifier: `Flatten (3,136)` → `Linear(3136 → 192)` → `BatchNorm1d` → `ReLU` → `Dropout(0.35)` → `Linear(192 → 47)`
- **Training Setup (`train.py`):** `AdamW`, `CosineAnnealingLR`, `CrossEntropyLoss`, `RandomAffine` rotation/shift/scale augmentation, trained for 12 epochs and serialized to `emnist_cnn.pth`.

## Project Structure

```text
emnist-handwriting-cnn/
├── .streamlit/
│   └── config.toml        # Custom UI theme configuration
├── .gitignore             # Excludes venv/ and downloaded data/
├── app.py                 # Streamlit OCR, Grad-CAM & evaluation dashboard
├── train.py               # EMNIST Balanced CNN training script
├── emnist_cnn.pth         # Saved PyTorch model weights & normalization stats
├── requirements.txt       # Web app Python dependencies
└── README.md              # Project documentation
