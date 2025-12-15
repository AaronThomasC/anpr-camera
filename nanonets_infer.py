# nanonets_infer.py
import os, requests

API_KEY = os.environ.get("NANONETS_API_KEY")
MODEL_ID = os.environ.get("NANONETS_MODEL_ID")
BASE = "https://app.nanonets.com/api/v2"

def infer_image(path):
    """Return (text, confidence) or (None,0.0)"""
    if not API_KEY or not MODEL_ID:
        return None, 0.0
    url = f"{BASE}/OCR/Model/{MODEL_ID}/LabelFile/"
    try:
        with open(path, 'rb') as f:
            files = {'file': f}
            r = requests.post(url, auth=(API_KEY,''), files=files, timeout=30)
        if r.status_code != 200:
            return None, 0.0
        resp = r.json()
        # parse result — get highest confidence prediction
        best_text, best_conf = None, 0.0
        for page in resp.get("result", []):
            # page is a list of objects; each object -> "prediction"
            if isinstance(page, list):
                for obj in page:
                    for pred in obj.get("prediction", []):
                        label = pred.get("ocr_text") or pred.get("label") or pred.get("text")
                        conf = float(pred.get("confidence", 0) or 0)
                        if label and conf > best_conf:
                            best_conf = conf; best_text = label
        if best_text:
            return best_text, float(best_conf)
    except Exception:
        return None, 0.0
    return None, 0.0
