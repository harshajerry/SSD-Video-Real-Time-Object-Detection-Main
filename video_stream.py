import cv2

from tracker import CentroidTracker
from utils import draw_detections


def generate_frames(model, camera_index=0):
    """Streams webcam frames with detections as MJPEG."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Error: could not open camera.")
        return

    tracker = CentroidTracker()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections = model.detect(frame)
            ids = tracker.update(detections)
            draw_detections(frame, detections, ids)

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buffer.tobytes() + b"\r\n")
    finally:
        cap.release()   # runs even when the browser disconnects
