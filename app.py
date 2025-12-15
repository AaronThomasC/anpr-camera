# app.py
import os
import re
import cv2
import numpy as np
import traceback
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import mysql.connector.pooling
import easyocr
from collections import Counter

# Optional Tesseract
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except Exception:
    TESSERACT_AVAILABLE = False

# ---------- CONFIG - EDIT THESE ----------
DB_CONFIG = {
    "user": "root",
    "password": "Aaron@575",   # <-- change this
    "host": "localhost",
    "database": "anpr_db",
    "pool_name": "anpr_pool",
    "pool_size": 5
}
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

NUM_FRAMES_VOTE = 3
# ---------------------------------------

reader = easyocr.Reader(['en'], gpu=False)
app = Flask(__name__, template_folder="templates")

# try create DB pool
try:
    db_pool = mysql.connector.pooling.MySQLConnectionPool(**DB_CONFIG)
    print("MySQL pool created.")
except Exception as e:
    print("Could not create MySQL pool:", e)
    db_pool = None

# ---------- Utility image helpers ----------
def upscale(img, scale=2):
    h,w = img.shape[:2]
    return cv2.resize(img, (w*scale, h*scale), interpolation=cv2.INTER_CUBIC)

def enhance_for_ocr(roi):
    try:
        roi_big = upscale(roi, scale=2)
        gray = cv2.cvtColor(roi_big, cv2.COLOR_BGR2GRAY)
        den = cv2.bilateralFilter(gray, 9, 75, 75)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enh = clahe.apply(den)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        opened = cv2.morphologyEx(enh, cv2.MORPH_OPEN, kernel, iterations=1)
        th = cv2.adaptiveThreshold(opened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 10)
        inv = 255 - th
        final = cv2.medianBlur(inv, 3)
        return final
    except Exception:
        return cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

def detect_plate_rois(img):
    H,W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15,5))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    _, bw = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kern2 = cv2.getStructuringElement(cv2.MORPH_RECT, (25,7))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kern2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rois = []
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        area = w*h
        ar = (w+0.0)/(h+1)
        if area < (W*H)*0.0005: continue
        if ar < 2.0 or ar > 12.0: continue
        padx = int(0.04*w); pady = int(0.08*h)
        x0 = max(0,x-padx); y0 = max(0,y-pady)
        x1 = min(W,x+w+padx); y1 = min(H,y+h+pady)
        roi = img[y0:y1, x0:x1]
        rois.append(roi)
    if not rois:
        cy = H//2; cx = W//2
        h2 = int(H*0.28); w2 = int(W*0.8)
        x0 = max(0,cx-w2//2); y0 = max(0,cy-h2//2)
        x1 = min(W,cx+w2//2); y1 = min(H,cy+h2//2)
        rois = [img[y0:y1, x0:x1]]
    return rois

# ---------- OCR helpers ----------
def easyocr_read_image(img):
    try:
        if len(img.shape) == 2:
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = reader.readtext(rgb, detail=1)
        if not res: return "", 0.0
        txts = [r[1] for r in res if r[1].strip()]
        confs = [float(r[2]) for r in res if r[2] is not None]
        text = " ".join(txts).strip()
        conf = float(np.mean(confs)) if confs else 0.0
        return text, conf
    except Exception:
        return "", 0.0

def tesseract_read_image(img):
    if not TESSERACT_AVAILABLE:
        return "", 0.0
    try:
        config = "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 --psm 7"
        if len(img.shape)==2:
            pil_img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            pil_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        text = pytesseract.image_to_string(pil_img, config=config).strip()
        try:
            o = pytesseract.image_to_data(pil_img, config=config, output_type=pytesseract.Output.DICT)
            confs = [int(x) for x in o['conf'] if x != '-1']
            conf = float(np.mean(confs))/100.0 if confs else 0.0
        except Exception:
            conf = 0.0
        return text, conf
    except Exception:
        return "", 0.0

# ---------- Postprocessing for Indian plates ----------
def levenshtein(a: str, b: str) -> int:
    if a == b: return 0
    la, lb = len(a), len(b)
    if la == 0: return lb
    if lb == 0: return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0]*lb
        for j, cb in enumerate(b, start=1):
            add = prev[j] + 1
            delete = cur[j-1] + 1
            change = prev[j-1] + (0 if ca == cb else 1)
            cur[j] = min(add, delete, change)
        prev = cur
    return prev[lb]

LOOKALIKES = {
    "O":"0","Q":"0","D":"0",
    "I":"1","L":"1","T":"1",
    "Z":"2","S":"5","B":"8","G":"6",
    "A":"A"
}
INV_LOOKALIKES = {v:k for k,v in LOOKALIKES.items()}
CANONICAL_RE = re.compile(r'^[A-Z]{2}\d{1,2}[A-Z]{1,2}\d{3,4}$')

def canonicalize_raw(raw: str) -> str:
    if not raw:
        return ""
    s = re.sub(r'[^A-Za-z0-9]', '', raw).upper()
    if s.startswith("IND"): s = s[3:]
    return s

def generate_candidates(s: str, max_candidates=300):
    s = canonicalize_raw(s)
    if not s: return []
    positions = []
    for i,ch in enumerate(s):
        entry = []
        if ch in LOOKALIKES:
            entry.append(LOOKALIKES[ch])
        if ch in INV_LOOKALIKES:
            entry.append(INV_LOOKALIKES[ch])
        entry.append(ch)
        positions.append(list(dict.fromkeys(entry)))
    candidates = set()
    def backtrack(i, cur):
        if len(candidates) >= max_candidates:
            return
        if i == len(positions):
            candidates.add("".join(cur)); return
        for ch in positions[i]:
            cur.append(ch); backtrack(i+1, cur); cur.pop()
    backtrack(0, [])
    subs = set()
    L = len(s)
    for length in range(7, 12):
        for i in range(0, max(1, L-length+1)):
            subs.add(s[i:i+length])
            subs.add("".join(LOOKALIKES.get(c,c) for c in s[i:i+length]))
    candidates.update(subs)
    candidates = [c for c in candidates if 6 <= len(c) <= 11]
    candidates = sorted(candidates, key=lambda x:(-len(x), x))
    return candidates[:max_candidates]

def score_candidate(candidate: str) -> float:
    cand = re.sub(r'[^A-Z0-9]', '', candidate).upper()
    if CANONICAL_RE.match(cand):
        return 1.0
    best_ratio = 0.0
    targets = []
    for dlen in (1,2):
        for llen in (1,2):
            t = "A"*2 + "d"*dlen + "A"*llen + "d"*4
            targets.append(t)
    for t in targets:
        mapped = "".join(('A' if c.isalpha() else 'd') for c in cand)
        L = min(len(mapped), len(t))
        matches = sum(1 for i in range(L) if mapped[i]==t[i])
        ratio = matches / max(len(t),1)
        best_ratio = max(best_ratio, ratio)
        dist = levenshtein(mapped[:len(t)], t)
        ed_score = 1.0 - (dist / max(len(t),1))
        best_ratio = max(best_ratio, ed_score * 0.8)
    if len(cand) >= 4 and cand[-4:].isdigit():
        best_ratio = max(best_ratio, 0.8)
    if len(cand) < 7 or len(cand) > 11:
        best_ratio *= 0.6
    return float(best_ratio)

def postprocess_plate(raws):
    cand_scores = {}
    for raw in raws:
        if not raw: continue
        raw_clean = canonicalize_raw(raw)
        cands = generate_candidates(raw_clean, max_candidates=500)
        for c in cands:
            sc = score_candidate(c)
            if CANONICAL_RE.match(c):
                sc += 0.2
            if c not in cand_scores or sc > cand_scores[c]:
                cand_scores[c] = sc
    if not cand_scores:
        return ""
    best = max(cand_scores.items(), key=lambda kv: (kv[1], len(kv[0])))
    plate, score = best[0], best[1]
    if score < 0.45:
        return ""
    plate = re.sub(r'[^A-Z0-9]', '', plate).upper()
    if len(plate) >= 7 and plate[-4:].isdigit():
        return plate
    return ""

def ensemble_read_roi_improved(roi):
    raw_list = []
    prep_bgr = roi.copy()
    prep_gray = cv2.cvtColor(prep_bgr, cv2.COLOR_BGR2GRAY)
    preps = []
    try:
        preps.append(prep_bgr)
        preps.append(cv2.cvtColor(prep_gray, cv2.COLOR_GRAY2BGR))
        preps.append(enhance_for_ocr(roi))
    except Exception:
        preps = [prep_bgr]
    for p in preps:
        try:
            txt_e, conf_e = easyocr_read_image(p)
            if txt_e:
                raw_list.append(txt_e)
        except Exception:
            pass
    if TESSERACT_AVAILABLE:
        try:
            txt_t, conf_t = tesseract_read_image(preps[-1] if preps else prep_gray)
            if txt_t:
                raw_list.append(txt_t)
        except Exception:
            pass
    if not raw_list:
        txt_e, conf_e = easyocr_read_image(roi)
        if txt_e:
            raw_list.append(txt_e)
    plate = postprocess_plate(raw_list)
    return plate, " | ".join(raw_list)

# ---------- DB insert WITHOUT raw_text ----------
def insert_scan(plate, path):
    if db_pool is None:
        print("DB pool not available; skip insert")
        return None
    try:
        conn = db_pool.get_connection(); cur = conn.cursor()
        # Insert only plate, image_path, scanned_at
        cur.execute("INSERT INTO scans (plate, image_path, scanned_at) VALUES (%s,%s,NOW())",
                    (plate, path))
        conn.commit()
        rid = cur.lastrowid
        cur.close(); conn.close()
        return rid
    except Exception as e:
        print("DB insert err:", e)
        traceback.print_exc()
        return None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/scan", methods=["POST"])
def api_scan():
    try:
        file = request.files.get("image")
        if not file:
            return jsonify({"error":"no_image"}), 400
        ts = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
        filename = secure_filename(file.filename or f"frame.jpg")
        saved = os.path.join(UPLOAD_FOLDER, f"frame_{ts}_{filename}")
        file.save(saved)
        # Open saved image robustly on Windows
        img = cv2.imdecode(np.fromfile(saved, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error":"bad_image"}), 400
        rois = detect_plate_rois(img)
        plates = []
        raws = []
        for roi in rois:
            plate, raw = ensemble_read_roi_improved(roi)
            plates.append(plate); raws.append(raw)
        if not any(plates):
            plate, raw = ensemble_read_roi_improved(img)
            plates = [plate]; raws=[raw]
        valid = [p for p in plates if p]
        if not valid:
            return jsonify({"db_status":"invalid_plate", "raw": raws[0] if raws else ""})
        most_common = Counter(valid).most_common(1)[0][0]
        best_idx = None
        for i,p in enumerate(plates):
            if p == most_common:
                best_idx = i; break
        saved_path = saved
        rowid = insert_scan(most_common, saved_path)
        if rowid is None:
            return jsonify({"db_status":"db_error", "plate": most_common, "raw": raws[best_idx] if best_idx is not None else ""})
        return jsonify({"db_status":"ok", "plate": most_common, "db_id": int(rowid)})
    except Exception as e:
        print("SCAN ERROR:", traceback.format_exc())
        return jsonify({"error":"internal_error"}), 500

if __name__ == "__main__":
    use_ssl = os.path.exists("cert.pem") and os.path.exists("key.pem")
    if use_ssl:
        app.run(host="0.0.0.0", port=5000, ssl_context=("cert.pem","key.pem"), debug=True)
    else:
        app.run(host="0.0.0.0", port=5000, debug=True)
