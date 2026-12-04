import os
import shutil
import subprocess

import cv2

from tracker import CentroidTracker
from utils import draw_detections


def process_video(model, input_path, output_path):
    """Runs detection + tracking on every frame and saves a browser-playable MP4."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open the video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    raw_path = output_path.replace(".mp4", "_raw.mp4")
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    tracker = CentroidTracker()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections = model.detect(frame)
            ids = tracker.update(detections)
            writer.write(draw_detections(frame, detections, ids))
    finally:
        cap.release()
        writer.release()

    # Re-encode to H.264 so every browser can play it.
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-i", raw_path, "-vcodec", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", output_path],
            check=True, capture_output=True,
        )
        os.remove(raw_path)
    else:
        print("FFmpeg not found - using unconverted file (may not play in browser).")
        os.replace(raw_path, output_path)
