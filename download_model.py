"""Run once:  python download_model.py
Downloads SSD MobileNet V2 320x320 (COCO) into models/."""
import os
import tarfile
import urllib.request

URL = ("http://download.tensorflow.org/models/object_detection/tf2/20200711/"
       "ssd_mobilenet_v2_320x320_coco17_tpu-8.tar.gz")
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
ARCHIVE = os.path.join(MODELS_DIR, "ssd_mobilenet_v2.tar.gz")

os.makedirs(MODELS_DIR, exist_ok=True)
print("Downloading model (about 46 MB)...")
urllib.request.urlretrieve(URL, ARCHIVE)
print("Extracting...")
with tarfile.open(ARCHIVE) as tar:
    tar.extractall(MODELS_DIR)
os.remove(ARCHIVE)
print("Done. Model is in:", os.path.join(
    MODELS_DIR, "ssd_mobilenet_v2_320x320_coco17_tpu-8", "saved_model"))
