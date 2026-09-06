# Alzheimer's Disease Detection and Classification from MRI Brain Scans Using CNN

An end-to-end deep learning web application that classifies MRI brain scans into
four Alzheimer's disease stages — **Non-Demented**, **Very Mild Demented**,
**Mild Demented**, and **Moderate Demented** — using a Convolutional Neural
Network (with an optional EfficientNetB0 transfer-learning model), and explains
every prediction with a **Grad-CAM** heatmap. Built with Python, TensorFlow/Keras,
OpenCV, and Flask.

> Major Project — Department of Computer Science Engineering, CVR College of
> Engineering, Academic Year 2026–2027.
> Mogali Sri Charan (23B81A05GY) · Almareddy Sriram Reddy (23B81A05GZ) ·
> Gujjula Yatin Reddy (23B81A05HE)

---

## 1. What's in this repository

This repo is **ready to run out of the box**. It ships with:

- A full Flask web app (upload → predict → Grad-CAM → result page).
- Trained models (`models/cnn_model.keras` and `models/efficientnet_model.keras`)
  trained on a real, public Kaggle MRI dataset (6,400 images, 4 classes),
  stratified 70/15/15 into train/validation/test — **no dataset download
  required** to try the app.
- The complete training pipeline (`train.py`) for both the custom CNN and an
  EfficientNetB0 transfer-learning model, with inverse-frequency class
  weighting (capped at 4x) to counter the dataset's class imbalance.
- A synthetic dataset generator (`generate_demo_dataset.py`), kept only for
  quick pipeline smoke-tests — no longer what the bundled models are trained on.

**Real accuracy (test set, 962 held-out images):** EfficientNetB0 reaches
**59.5%** overall accuracy across all 4 disease stages (CNN: 60.9% overall,
but it fails entirely on the rarest class). See Section 5 for the full
per-class breakdown and why EfficientNet, not the CNN, is the model this
project reports and ships as `ACTIVE_MODEL`.

This is an honest, defensible number on a genuinely hard task: distinguishing
four *stages* of a progressive disease from single 2D MRI slices, with a
small and imbalanced dataset (only 44 training images for the rarest class,
"Moderate Demented," vs. 2,240 for the most common). It is not a clinical-grade
result and this app is a portfolio/academic project, not a diagnostic tool.

---

## 2. Project structure

```
Alzheimer_Detection_Project/
├── app.py                     # Flask application (routes, upload handling)
├── config.py                  # Central configuration (paths, hyperparameters)
├── train.py                   # Training pipeline (CNN + EfficientNetB0)
├── generate_demo_dataset.py   # Synthetic demo dataset generator
├── requirements.txt
├── README.md
├── LICENSE
│
├── dataset/
│   ├── train/{NonDemented,VeryMildDemented,MildDemented,ModerateDemented}/
│   ├── validation/{...}/
│   └── test/{...}/
│
├── models/
│   ├── cnn_model.keras        # Trained custom CNN (real MRI data)
│   ├── efficientnet_model.keras  # Trained EfficientNetB0 (real MRI data, reported model)
│   ├── labels.json            # Class name -> index mapping
│   └── metrics.json           # Last training run's accuracy summary
│
├── utils/
│   ├── preprocessing.py       # Image read/resize/normalize pipeline
│   ├── model_builder.py       # CNN + EfficientNetB0 architectures
│   ├── predictor.py           # Cached model loading + inference
│   ├── gradcam.py             # Grad-CAM heatmap generation
│   └── helper.py              # Logging, secure filenames
│
├── templates/                 # Jinja2 / Bootstrap 5 HTML pages
│   ├── base.html, index.html, predict.html, result.html,
│   └── about.html, contact.html, 404.html, 500.html
│
├── static/
│   ├── css/style.css, js/script.js
│   ├── uploads/                # user-uploaded MRI images (runtime)
│   └── heatmaps/                # generated Grad-CAM images (runtime)
│
└── reports/                    # confusion matrices / training curves (after train.py)
```

---

## 3. Quick start (run the demo app right now)

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app (the bundled trained models load automatically)
python app.py
```

Open **http://127.0.0.1:5000** in your browser, go to **Upload & Predict**,
and upload any JPG/PNG image (you can grab a sample from `dataset/test/*/`)
to see the full pipeline — prediction, confidence score, probability
breakdown, and Grad-CAM heatmap.

There's also a JSON API endpoint for programmatic use:

```bash
curl -X POST -F "mri_image=@dataset/test/ModerateDemented/10.jpg" \
     http://127.0.0.1:5000/api/predict
```

---

## 4. Regenerating the demo dataset / model (optional)

The demo dataset and model are already included, but if you want to
regenerate or experiment with them:

```bash
python generate_demo_dataset.py --train 120 --val 30 --test 30
python train.py --model cnn --epochs 15
```

`train.py` supports `--resume` to continue training an existing checkpoint
instead of starting over (handy for splitting a long run across sessions):

```bash
python train.py --model cnn --epochs 5 --resume
```

---

## 5. Training on the real MRI dataset (results)

The bundled models were trained on the
["Alzheimer MRI 4 classes dataset"](https://www.kaggle.com/datasets/marcopinamonti/alzheimer-mri-4-classes-dataset)
on Kaggle — a de-duplicated mirror of the original "Alzheimer's Dataset (4
class of images)" set, verified here with MD5 checksums to have zero
train/test overlap (the original tourist55 mirror had duplicate files
leaked across its train/test split, which inflates reported accuracy —
avoid it). Split 70% train / 15% validation / 15% test, stratified per
class with a fixed seed (see `split_dataset.py`):

| Class | Train | Validation | Test |
|---|---|---|---|
| NonDemented | 2,240 | 480 | 480 |
| VeryMildDemented | 1,568 | 336 | 336 |
| MildDemented | 627 | 135 | 135 |
| ModerateDemented | 44 | 9 | 11 |

Both the custom CNN and EfficientNetB0 were trained for 30 epochs with
inverse-frequency class weighting (capped at 4x the minimum weight, to keep
the ~51x imbalance between NonDemented and ModerateDemented from
destabilizing training) via:

```bash
python train.py --model both --epochs 30
```

**Test-set results:**

| Model | Overall accuracy | NonDemented | VeryMildDemented | MildDemented | ModerateDemented |
|---|---|---|---|---|---|
| EfficientNetB0 | **59.5%** | 66% precision / 81% recall | 68% precision / 23% recall | 40% precision / 78% recall | 80% precision / 36% recall |
| Custom CNN | 60.9% | 79% precision / 65% recall | 48% precision / 70% recall | 49% precision / 29% recall | 0% (never learns this class) |

**EfficientNetB0 is the model this project reports and ships with**, despite
a slightly lower raw accuracy number than the CNN: the CNN, trained from
scratch, never learns to recognize `ModerateDemented` at all (0% precision
and recall) because it only has 44 training images for that class and no
pretrained visual knowledge to fall back on. EfficientNetB0 starts from
ImageNet-pretrained weights, so it can still generalize to that class from
few examples (80% precision, 36% recall) — a meaningfully more useful and
more honest model, even though its overall accuracy number is a couple
points lower.

`utils/predictor.py` defaults to `ACTIVE_MODEL="auto"`, which prefers
`models/efficientnet_model.keras` when present. This is intentional given the
above. Force a specific model with:

```bash
ACTIVE_MODEL=efficientnet python app.py
# or
ACTIVE_MODEL=cnn python app.py
```

To retrain from scratch or on a different dataset, arrange it into this
exact structure (folder names are case-sensitive and must match
`config.CLASS_NAMES`), then rerun the command above:

```
dataset/
├── train/{NonDemented,VeryMildDemented,MildDemented,ModerateDemented}/
├── validation/{...}/
└── test/{...}/
```

Training EfficientNetB0 downloads ImageNet-pretrained weights on first use
(~16 MB) and benefits significantly from a GPU — see `requirements.txt` for
switching from `tensorflow-cpu` to `tensorflow` if you have CUDA available.

---

## 6. About the synthetic demo dataset (legacy)

`generate_demo_dataset.py` procedurally draws grayscale "brain-slice-like"
images: a skull ring, textured brain tissue, and a pair of central
"ventricles" whose size (plus some sulcal speckling) scales with a synthetic
severity level 0–3. This was used early in the project to validate the
upload → preprocess → predict → Grad-CAM → result pipeline end-to-end before
real MRI data was available. It has **no diagnostic validity** and is no
longer what the bundled models are trained on — see Section 5 for the real
dataset and results. Kept only as a quick, dependency-free smoke test.

---

## 7. How it works (architecture)

```
User → Flask Web App → Image Upload → Preprocessing (resize 224x224,
normalize) → CNN / EfficientNetB0 → Disease Classification + Grad-CAM
Heatmap → Result Page (stage, confidence, probability breakdown, heatmap)
```

- **Preprocessing** (`utils/preprocessing.py`): OpenCV decodes/validates the
  image; resizing uses the same nearest-neighbor method as the training
  generators (`utils/model_builder.py` / `train.py`) so inference exactly
  matches what the model was trained on.
- **Models** (`utils/model_builder.py`): a from-scratch CNN
  (Conv‑BN‑ReLU‑Pool ×4 → GAP → Dense → Dropout → Softmax) and an
  EfficientNetB0 transfer-learning model with a custom classification head.
- **Grad-CAM** (`utils/gradcam.py`): computes gradients of the predicted
  class with respect to the last convolutional feature map to produce a
  heatmap, then overlays it on the original MRI image.
- **Flask app** (`app.py`): handles uploads, validation (file type/size),
  invokes the cached model for inference, and renders the result.

See `models/metrics.json` and `reports/` (after running `train.py`) for
accuracy figures, confusion matrices, and training curves.

---

## 8. Deployment

For production-style deployment, run behind a WSGI server instead of Flask's
development server:

```bash
pip install gunicorn
gunicorn -w 2 -b 0.0.0.0:8000 app:app
```

Environment variables:

| Variable       | Purpose                                             | Default |
|----------------|------------------------------------------------------|---------|
| `PORT`         | Port for the dev server (`python app.py`)             | `5000`  |
| `FLASK_DEBUG`  | `1` to enable Flask debug/reload mode                 | `1`     |
| `SECRET_KEY`   | Flask session secret — set a real value in production | dev key |
| `ACTIVE_MODEL` | `auto`, `cnn`, or `efficientnet`                       | `auto`  |

A `/health` endpoint is available for uptime checks / container orchestration.

For cloud deployment (Render, Railway, AWS/GCP/Azure, Docker, etc.), package
this folder as-is: it has no database dependency (file-based storage only,
per the design doc), just Python + the model file.

---

## 9. Troubleshooting

- **"No trained model found in models/"** — run
  `python generate_demo_dataset.py && python train.py --model cnn` first.
- **Predictions look random / always the same class** — make sure you
  haven't changed the resize/normalization logic in `utils/preprocessing.py`
  without retraining; inference must match the training pipeline exactly.
- **Upload rejected** — only `.jpg`, `.jpeg`, `.png` under 10 MB are accepted
  (`config.ALLOWED_EXTENSIONS`, `config.MAX_CONTENT_LENGTH`).
- **Slow first prediction** — the first request after startup loads and
  "warms up" the TensorFlow graph; subsequent requests are fast (model is
  cached in `utils/predictor.py`).

---

## 10. Disclaimer

This system is an academic clinical decision-support demonstration. It is
**not** a certified medical device and must not be used as a substitute for
diagnosis by a qualified neurologist or radiologist.
