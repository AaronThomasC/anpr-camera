# upload-training.py
# Upload images from images/ folder to a new NanoNets OCR model.
import os, requests
from pathlib import Path

API_KEY = os.environ.get("NANONETS_API_KEY")
BASE = "https://app.nanonets.com/api/v2"

if not API_KEY:
    raise SystemExit("Set NANONETS_API_KEY environment variable before running upload-training.py")

def create_model():
    url = f"{BASE}/OCR/Model/"
    r = requests.post(url, auth=(API_KEY, ''))
    r.raise_for_status()
    return r.json().get("modelId")

def upload_file(model_id, filepath):
    url = f"{BASE}/OCR/Model/{model_id}/UploadFile/"
    with open(filepath, 'rb') as f:
        files = {'file': f}
        r = requests.post(url, auth=(API_KEY, ''), files=files)
    print(filepath, r.status_code)

def main():
    model_id = create_model()
    print("Created model:", model_id)
    images_dir = Path("images")
    if not images_dir.exists():
        raise SystemExit("images/ folder not found — put training images and annotations in images/")
    for p in sorted(images_dir.glob("*.*")):
        upload_file(model_id, str(p))
    print("Upload complete. Set NANONETS_MODEL_ID to:", model_id)

if __name__ == "__main__":
    main()
