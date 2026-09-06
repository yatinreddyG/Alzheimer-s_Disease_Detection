"""
Flask web application for the Alzheimer's Disease Detection & Classification
system (Chapter 5.16-5.18 of the project documentation).

Routes:
    GET  /            Home page
    GET  /predict      Upload page
    POST /predict      Handle upload, run inference, render result page
    GET  /about         About page
    GET  /contact        Contact page

Run:
    python app.py
Then open http://127.0.0.1:5000 in a browser.
"""

import os

from flask import (
    Flask, render_template, request, redirect, url_for, flash,
    send_from_directory, jsonify,
)
from werkzeug.exceptions import RequestEntityTooLarge

import config
from utils.helper import setup_logger, unique_secure_filename
from utils.preprocessing import is_allowed_file
from utils import predictor

logger = setup_logger(__name__)

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = config.UPLOAD_FOLDER

os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(config.HEATMAP_FOLDER, exist_ok=True)


@app.context_processor
def inject_asset_versioning():
    """
    Cache-busting helper for static assets (CSS/JS/images). Appends the
    file's last-modified timestamp as a query string so browsers always
    fetch the latest version after an edit, instead of serving a stale
    cached copy under the same URL.

    Usage in templates: {{ asset_url('css/style.css') }}
    """
    def asset_url(relative_path):
        full_path = os.path.join(app.static_folder, relative_path)
        try:
            version = int(os.path.getmtime(full_path))
        except OSError:
            version = 0
        return f"{url_for('static', filename=relative_path)}?v={version}"

    return dict(asset_url=asset_url)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict_route():
    if request.method == "GET":
        return render_template("predict.html")

    # POST: handle the uploaded MRI image
    if "mri_image" not in request.files:
        flash("No file part in the request.", "danger")
        return redirect(url_for("predict_route"))

    file = request.files["mri_image"]

    if file.filename == "":
        flash("Please choose an MRI image before submitting.", "danger")
        return redirect(url_for("predict_route"))

    if not is_allowed_file(file.filename):
        flash("Unsupported file type. Please upload a JPG, JPEG, or PNG image.",
              "danger")
        return redirect(url_for("predict_route"))

    try:
        filename = unique_secure_filename(file.filename)
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        result = predictor.predict(save_path, generate_heatmap=True)
        result["uploaded_image"] = filename

        logger.info("Rendering result for %s -> %s", filename,
                     result["predicted_label"])
        return render_template("result.html", result=result)

    except FileNotFoundError as exc:
        logger.error("Model not available: %s", exc)
        flash(
            "The trained model is not available on the server yet. Run "
            "generate_demo_dataset.py and train.py first (see README.md).",
            "danger",
        )
        return redirect(url_for("predict_route"))

    except ValueError as exc:
        logger.warning("Invalid image upload: %s", exc)
        flash(f"Could not process the uploaded image: {exc}", "danger")
        return redirect(url_for("predict_route"))

    except Exception:
        logger.exception("Unexpected error while handling prediction request")
        flash("An unexpected error occurred while processing your image. "
              "Please try again.", "danger")
        return redirect(url_for("predict_route"))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint, useful for integration/testing without the UI."""
    if "mri_image" not in request.files:
        return jsonify({"error": "No file part in the request."}), 400

    file = request.files["mri_image"]
    if file.filename == "" or not is_allowed_file(file.filename):
        return jsonify({"error": "Invalid or missing image file."}), 400

    try:
        filename = unique_secure_filename(file.filename)
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)
        result = predictor.predict(save_path, generate_heatmap=True)
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("API prediction error")
        return jsonify({"error": "Internal server error."}), 500


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


@app.route("/health")
def health():
    """Simple health-check endpoint for deployment platforms / uptime checks."""
    try:
        predictor.load_model()
        return jsonify({"status": "ok", "model_loaded": True})
    except Exception as exc:
        return jsonify({"status": "degraded", "model_loaded": False, "error": str(exc)}), 503


@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(_exc):
    flash("The uploaded file is too large. Maximum allowed size is 10 MB.", "danger")
    return redirect(url_for("predict_route")), 413


@app.errorhandler(404)
def handle_404(_exc):
    return render_template("404.html"), 404


@app.errorhandler(500)
def handle_500(_exc):
    logger.exception("Internal server error")
    return render_template("500.html"), 500


if __name__ == "__main__":
    # Load the model once at startup so the first request isn't slow.
    try:
        predictor.load_model()
    except FileNotFoundError as exc:
        logger.warning("%s", exc)
        logger.warning(
            "Starting the app without a trained model. Run "
            "'python generate_demo_dataset.py && python train.py --model cnn' "
            "to create one."
        )

    debug_mode = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=debug_mode)
