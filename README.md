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
- A trained demo CNN model (`models/cnn_model.keras`) so you can try the app
  immediately, **no dataset download required**.
- The complete training pipeline (`train.py`) for both the custom CNN and an
  EfficientNetB0 transfer-learning model, ready to retrain on the real MRI
  dataset for clinically meaningful accuracy.
- A synthetic dataset generator (`generate_demo_dataset.py`) used to produce
  the small demo dataset the bundled model was trained on.

**Important:** the bundled model was trained on procedurally generated,
synthetic "brain-scan-like" images (see Section 6), not real MRI scans. It
proves the entire pipeline works end-to-end, but it is **not clinically
accurate**. Follow Section 5 to train on the real dataset before using this
for anything beyond a demo.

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
│   ├── cnn_model.keras        # Bundled demo model (custom CNN)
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

# 3. Run the app (the bundled demo model loads automatically)
python app.py
```

Open **http://127.0.0.1:5000** in your browser, go to **Upload & Predict**,
and upload any JPG/PNG image (you can grab a sample from `dataset/test/*/`)
to see the full pipeline — prediction, confidence score, probability
breakdown, and Grad-CAM heatmap.

There's also a JSON API endpoint for programmatic use:

```bash
curl -X POST -F "mri_image=@dataset/test/ModerateDemented/moderatedemented_test_0000.jpg" \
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

## 5. Training on the real MRI dataset (for actual accuracy)

The demo model is trained on synthetic images purely to validate the
pipeline. For a clinically meaningful model, retrain on a real Alzheimer's
MRI dataset:

1. **Download a dataset.** A commonly used public option is the
   ["Alzheimer's Dataset (4 class of images)"](https://www.kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images)
   on Kaggle (also available as the "Augmented Alzheimer MRI Dataset"). Both
   provide the same four classes used throughout this project.

2. **Arrange it into this exact structure** (folder names are case-sensitive
   and must match `config.CLASS_NAMES`):

   ```
   dataset/
   ├── train/{NonDemented,VeryMildDemented,MildDemented,ModerateDemented}/
   ├── validation/{...}/
   └── test/{...}/
   ```

   If your download only has train/test splits, carve out ~15–20% of the
   training images per class into `validation/` (a simple script using
   `sklearn.model_selection.train_test_split` or `shutil` works fine).

3. **Train both models and compare:**

   ```bash
   python train.py --model both --epochs 30
   ```

   This trains the custom CNN and EfficientNetB0, evaluates both on the test
   set, and writes classification reports + confusion matrices to `reports/`.
   `models/metrics.json` records both accuracies so you can compare.

4. **Model selection.** `utils/predictor.py` defaults to `ACTIVE_MODEL="auto"`,
   which prefers `models/efficientnet_model.keras` if present, otherwise
   falls back to `models/cnn_model.keras`. Force a specific model with:

   ```bash
   ACTIVE_MODEL=efficientnet python app.py
   ```

Training EfficientNetB0 downloads ImageNet-pretrained weights on first use
(~16 MB) and benefits significantly from a GPU — see `requirements.txt` for
switching from `tensorflow-cpu` to `tensorflow` if you have CUDA available.

---

## 6. About the synthetic demo dataset

`generate_demo_dataset.py` procedurally draws grayscale "brain-slice-like"
images: a skull ring, textured brain tissue, and a pair of central
"ventricles" whose size (plus some sulcal speckling) scales with a synthetic
severity level 0–3. This creates a learnable, clearly-separable classification
task so the bundled model converges in minutes on CPU with no external data
— purely to prove the upload → preprocess → predict → Grad-CAM → result
pipeline functions correctly. It has **no diagnostic validity** and should be
fully replaced by the real dataset (Section 5) before any real-world use.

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
