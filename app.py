import os
import uuid

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from ssd_model import SSDModel
from video_processing import process_video
from video_stream import generate_frames

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

ALLOWED = (".mp4", ".avi", ".mov", ".wmv", ".mkv")

app = Flask(__name__)
model = SSDModel(model_type="openimages", threshold=0.4)          # loaded once, shared by every route


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(model),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html")

    file = request.files.get("video")
    if file is None or file.filename == "":
        return jsonify(error="No video file provided."), 400
    if not file.filename.lower().endswith(ALLOWED):
        return jsonify(error="Unsupported file type. Use mp4, avi, mov, wmv or mkv."), 400

    name = secure_filename(file.filename)
    unique = uuid.uuid4().hex[:8]
    input_path = os.path.join(UPLOAD_FOLDER, f"{unique}_{name}")
    output_name = f"processed_{unique}.mp4"
    file.save(input_path)

    try:
        process_video(model, input_path, os.path.join(OUTPUT_FOLDER, output_name))
    except Exception as e:
        app.logger.exception("Video processing failed")
        return jsonify(error=str(e)), 500

    return jsonify(download_url=f"/outputs/{output_name}")


@app.route("/outputs/<filename>")
def outputs(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=5001)
