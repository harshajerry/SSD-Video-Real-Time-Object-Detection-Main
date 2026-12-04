# SSD Video Object Detection

Flask app that runs SSD MobileNet V2 (COCO) with simple object tracking on
uploaded videos and on a live webcam.

## Setup
1. Install Python 3.10 or 3.11 and (optionally) FFmpeg.
2. Create and activate a virtual environment, then install dependencies with:
   `python -m pip install -r requirements.txt`
3. Download the model once: `python download_model.py`
4. Run `python app.py` from the activated environment and open
   http://127.0.0.1:5001. In VS Code, select that same virtual environment as
   the workspace interpreter.

## Files
- app.py: Flask routes
- ssd_model.py: loads the model and detects objects
- tracker.py: assigns IDs to objects across frames
- video_stream.py: live webcam stream
- video_processing.py: processes uploaded videos
- labels.py: COCO class names
- templates/, static/: web pages and CSS
