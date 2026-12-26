#!/usr/bin/env python3
"""Local Flask dashboard for the lossless image authentication system."""
from __future__ import annotations

import base64
import hashlib
import io
import mimetypes
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import numpy as np

from flask import Flask, jsonify, render_template, request
from PIL import Image
from werkzeug.utils import secure_filename

from baselines import lossless


ROOT = Path(__file__).resolve().parent
BENCHMARK_JSON = ROOT / "output" / "benchmark" / "benchmark.json"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Strict"
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_DIMENSION = 10_000


def validate_image_bytes(raw: bytes):
    if not raw:
        raise ValueError("The uploaded image is empty.")
    if len(raw) > app.config["MAX_CONTENT_LENGTH"]:
        raise ValueError("The uploaded image exceeds the allowed size.")
    with Image.open(io.BytesIO(raw)) as image:
        image.verify()
    with Image.open(io.BytesIO(raw)) as image:
        width, height = image.size
        image_format = image.format
        if width < 1 or height < 1:
            raise ValueError("The image dimensions are invalid.")
        if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
            raise ValueError("The image dimensions exceed the allowed limits.")
        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError("The image pixel count exceeds the allowed limit.")
        if image_format not in {"PNG", "JPEG", "BMP", "WEBP", "TIFF"}:
            raise ValueError("Unsupported image format.")
        return width, height, image_format


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/inspect")
def inspect_image():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify({"success": False, "error": "Select an image file."}), 400
    try:
        raw = upload.read()
        digest = hashlib.sha256(raw).hexdigest()
        width, height, image_format = validate_image_bytes(raw)
        with Image.open(io.BytesIO(raw)) as image:
            mode = image.mode
            preview = "data:" + (
                mimetypes.types_map.get("." + (image_format or "").lower(), "image/octet-stream")
            ) + ";" + "base64," + base64.b64encode(raw).decode("ascii")
        return jsonify({
            "success": True,
            "filename": secure_filename(upload.filename),
            "bytes": len(raw),
            "sha256": digest,
            "width": width,
            "height": height,
            "mode": mode,
            "format": image_format,
            "preview": preview,
        })
    except Exception as exc:
        return jsonify({"success": False, "error": f"Invalid or unsupported image: {exc}"}), 400


@app.post("/api/generate")
def generate_shares():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify({"success": False, "error": "Select an image file."}), 400
    try:
        n = int(request.form.get("shares", "5"))
        k = int(request.form.get("threshold", "3"))
    except ValueError:
        return jsonify({"success": False, "error": "Shares and threshold must be integers."}), 400
    if not 2 <= k <= n < 257:
        return jsonify({
            "success": False,
            "error": "Invalid threshold. Use 2 <= threshold <= shares < 257.",
        }), 400

    with tempfile.TemporaryDirectory(prefix="imgauth-") as temp:
        temp_dir = Path(temp)
        filename = secure_filename(upload.filename) or "image.bin"
        source = temp_dir / filename
        raw = upload.read()
        try:
            validate_image_bytes(raw)
        except Exception as exc:
            message = str(exc)
            if isinstance(exc, (ValueError, OSError)):
                return jsonify({"success": False, "error": message or "Invalid image file."}), 400
            return jsonify({"success": False, "error": "Invalid or unsupported image file."}), 400
        source.write_bytes(raw)

        with tempfile.TemporaryDirectory(prefix="imgauth-shares-") as share_temp:
            share_dir = Path(share_temp)
            report = lossless.create_shares(source, share_dir, n=n, k=k)
            sha256 = report["sha256"]
            shares = []
            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                for i in range(1, n + 1):
                    share_path = share_dir / f"lossless_share_{i}.npz"
                    share_bytes = share_path.read_bytes()
                    archive.writestr(share_path.name, share_bytes)
                    shares.append({
                        "name": share_path.name,
                        "base64": base64.b64encode(share_bytes).decode("ascii"),
                    })
            return jsonify({
                "success": True,
                "n": n,
                "k": k,
                "filename": filename,
                "sha256": sha256,
                "shares": shares,
                "zip": {
                    "name": f"{Path(filename).stem}_shares.zip",
                    "base64": base64.b64encode(zip_buffer.getvalue()).decode("ascii"),
                },
            })


@app.post("/api/reconstruct")
def reconstruct():
    uploads = request.files.getlist("shares")
    if not uploads:
        return jsonify({
            "success": False,
            "error": "Upload at least the configured threshold number of share files.",
        }), 400
    if len(uploads) > 256:
        return jsonify({"success": False, "error": "Too many share uploads."}), 400
    invalid_names = [
        upload.filename for upload in uploads
        if not upload.filename or Path(secure_filename(upload.filename)).suffix.lower() != ".npz"
    ]
    if invalid_names:
        return jsonify({"success": False, "error": "Every share must be an NPZ file."}), 400

    supplied_threshold = request.form.get("threshold")
    if supplied_threshold:
        try:
            if int(supplied_threshold) < 2:
                raise ValueError
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "Invalid reconstruction threshold."}), 400

    with tempfile.TemporaryDirectory(prefix="imgauth-recover-") as temp:
        temp_dir = Path(temp)
        share_paths = []
        for index, upload in enumerate(uploads, 1):
            if upload.stream is not None:
                upload.stream.seek(0, 2)
                upload_size = upload.stream.tell()
                upload.stream.seek(0)
                if upload_size > app.config["MAX_CONTENT_LENGTH"]:
                    return jsonify({"success": False, "error": "Share upload exceeds the allowed size."}), 413
            filename = secure_filename(upload.filename) or f"share_{index}.npz"
            path = temp_dir / f"{index}_{filename}"
            path.write_bytes(upload.read())
            share_paths.append(path)
        try:
            output_path = temp_dir / "recovered.bin"
            report = lossless.recover_image(share_paths, output_path)
            raw = output_path.read_bytes()
            original_name = "recovered-image"
            with share_paths[0].open("rb"):
                pass
            import numpy as np
            with np.load(share_paths[0], allow_pickle=False) as share:
                original_name = str(share["filename"])
            recovered_sha = hashlib.sha256(raw).hexdigest()
            return jsonify({
                "success": True,
                "filename": secure_filename(original_name) or "recovered-image",
                "sha256": recovered_sha,
                "bytes": len(raw),
                "exact_bytes_verified": report["exact_bytes_verified"],
                "data": base64.b64encode(raw).decode("ascii"),
                "message": "Exact image recovered and integrity verified.",
            })
        except ImportError:
            return jsonify({"success": False, "error": "Recovery dependencies unavailable."}), 500
        except Exception as exc:
            message = str(exc)
            if "pickled" in message.lower() or "unable to open" in message.lower():
                message = "Invalid or malformed share package."
            elif "InvalidTag" in type(exc).__name__ or "InvalidTag" in message:
                message = "Authentication failed: corrupted, mixed, or invalid shares."
            elif "at least" in message.lower() or "need at least" in message.lower():
                message = "Insufficient shares. Add at least the configured threshold."
            elif "do not belong" in message:
                message = "Shares belong to different sessions or have been modified."
            elif "duplicate" in message.lower():
                message = "Duplicate shares or share coordinates are not allowed."
            elif "malformed" in message.lower():
                message = "Invalid or malformed share package."
            elif any(word in message.lower() for word in (
                "invalid threshold",
                "invalid share",
                "share values",
                "nonce length",
                "ciphertext",
            )):
                message = "Invalid share package or reconstruction data."
            else:
                message = "Invalid share package or reconstruction data."
            return jsonify({"success": False, "error": message}), 400


@app.get("/api/benchmark")
def benchmark():
    if not BENCHMARK_JSON.is_file():
        return jsonify({"success": False, "error": "No benchmark results yet."}), 404
    try:
        return jsonify({"success": True, "report": __import__("json").loads(BENCHMARK_JSON.read_text(encoding="utf-8"))})
    except Exception as exc:
        return jsonify({"success": False, "error": f"Unable to read benchmark results: {exc}"}), 500


@app.post("/api/benchmark/run")
def run_benchmark():
    try:
        runs = int(request.json.get("runs", 1) if request.is_json else 1)
    except (AttributeError, TypeError, ValueError):
        runs = 1
    runs = max(1, min(runs, 3))
    try:
        completed = subprocess.run(
            [sys.executable, str(ROOT / "experiments" / "benchmark.py"), "--runs", str(runs)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if completed.returncode != 0:
            return jsonify({
                "success": False,
                "error": completed.stderr.strip() or "Benchmark failed.",
            }), 500
        return benchmark()
    except subprocess.TimeoutExpired:
        return jsonify({"success": False, "error": "Benchmark exceeded the 15-minute timeout."}), 504
    except Exception as exc:
        return jsonify({"success": False, "error": f"Unable to run benchmark: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
