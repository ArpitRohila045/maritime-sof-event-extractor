import os
import re
import json
import math
import traceback
from io import BytesIO
from PIL import Image
from flask import Flask, request, render_template, jsonify
import fitz  # PyMuPDF
import easyocr
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from rapidfuzz import process, fuzz
import multiprocessing

app = Flask(__name__, template_folder="templates")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -----------------------------
# Configuration - tune these if needed
# -----------------------------
OCR_GPU = False               # Set True only if you want GPU OCR and your machine can handle it
PDF_RENDER_DPI = 150          # Lower DPI -> faster render, lower memory. 150 is often good.
MAX_PAGE_WIDTH = 1800         # downscale any rendered page wider than this in pixels
DEFAULT_USE_THREADS = False   # default to sequential processing (less CPU spike)
MAX_WORKERS = min(4, max(1, (os.cpu_count() or 1) - 1))  # cap workers sensibly

# -----------------------------
# Initialize EasyOCR (prefer CPU by default to avoid heavy GPU usage)
# -----------------------------
try:
    reader = easyocr.Reader(['en'], gpu=OCR_GPU)
    print(f"✅ EasyOCR initialized (gpu={OCR_GPU})")
except Exception as e:
    print("⚠️ EasyOCR init failed, retrying with CPU:", str(e))
    reader = easyocr.Reader(['en'], gpu=False)
    print("✅ EasyOCR initialized with CPU")

# -----------------------------
# Header normalization helpers
# -----------------------------
STANDARD_HEADERS = [
    "Date", "Day", "From", "To", "Hours Worked", "Hours Stopped",
    "Hatch", "Quantity Discharged", "Laytime Used", "Laytime Saved", "Remarks",
    "Hours", "Hour", "Time"
]

def normalize_header(header_text):
    if not header_text or not isinstance(header_text, str):
        return header_text
    match_tuple = process.extractOne(header_text, STANDARD_HEADERS, scorer=fuzz.partial_ratio)
    if not match_tuple:
        return header_text
    match, score, _ = match_tuple
    return match if score and score > 70 else header_text

# -----------------------------
# Geometry helpers for OCR bboxes
# -----------------------------
def bbox_center(bbox):
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return (float(sum(xs)) / 4.0, float(sum(ys)) / 4.0)

def bbox_minmax(bbox):
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))

# -----------------------------
# Token -> lines grouping
# -----------------------------
def group_tokens_to_lines(tokens, y_tol=10):
    if not tokens:
        return []
    tokens_sorted = sorted(tokens, key=lambda t: (t['y_c'], t['x_c']))
    lines = []
    current = [tokens_sorted[0]]
    prev_y = tokens_sorted[0]['y_c']
    for t in tokens_sorted[1:]:
        if abs(t['y_c'] - prev_y) <= y_tol:
            current.append(t)
        else:
            current = sorted(current, key=lambda x: x['x_c'])
            lines.append(current)
            current = [t]
        prev_y = t['y_c']
    if current:
        current = sorted(current, key=lambda x: x['x_c'])
        lines.append(current)
    return lines

def is_table_line(line):
    # heuristic: at least 2 tokens and either contains digit(s) or token count >=3
    if not line or len(line) < 2:
        return False
    numeric = sum(1 for t in line if re.search(r'\d', t['text']))
    if numeric > 0:
        return True
    if len(line) >= 3:
        return True
    return False

def split_into_table_blocks(lines):
    blocks = []
    current = []
    for ln in lines:
        if is_table_line(ln):
            current.append(ln)
        else:
            if current:
                blocks.append(current)
                current = []
    if current:
        blocks.append(current)
    return blocks

# -----------------------------
# Simple X clustering for header detection (no kmeans dependency)
# -----------------------------
def cluster_x_positions(xs, gap_thresh=20.0):
    if not xs:
        return []
    clusters = []
    current = [xs[0]]
    for x in xs[1:]:
        if (x - current[-1]) > gap_thresh:
            clusters.append(current)
            current = [x]
        else:
            current.append(x)
    clusters.append(current)
    return clusters

# -----------------------------
# Build schema from header rows (token-driven)
# -----------------------------
def build_schema_from_header_rows(header_rows):
    header_tokens = []
    for ln in header_rows:
        for t in ln:
            header_tokens.append(t)

    if not header_tokens:
        return [], []

    header_tokens_sorted = sorted(header_tokens, key=lambda t: t['x_c'])
    xs = [t['x_c'] for t in header_tokens_sorted]

    page_width = max(xs) - min(xs) if xs else 0
    gap_thresh = max(18.0, page_width * 0.02)

    clusters = cluster_x_positions(xs, gap_thresh=gap_thresh)
    cluster_centers = [np.mean(c) for c in clusters]

    headers = []
    schema_bboxes = []
    for cc in cluster_centers:
        collected_tokens = [t for t in header_tokens_sorted if abs(t['x_c'] - cc) <= gap_thresh + 1.0]
        if not collected_tokens:
            nearest = min(header_tokens_sorted, key=lambda t: abs(t['x_c'] - cc))
            collected_tokens = [nearest]
        seen = set()
        collected_tokens_sorted = sorted(collected_tokens, key=lambda t: (t['y_c'], t['x_c']))
        deduped = []
        for t in collected_tokens_sorted:
            key = (round(t['y_c'],1), round(t['x_c'],1), t['text'])
            if key not in seen:
                seen.add(key)
                deduped.append(t)
        header_text = " ".join([t['text'] for t in deduped]).strip()
        if header_text == "":
            header_text = f"Column_{len(headers)+1}"
        header_text = normalize_header(header_text)
        headers.append(header_text)
        min_x = min(t['min_x'] for t in deduped)
        min_y = min(t['min_y'] for t in deduped)
        max_x = max(t['max_x'] for t in deduped)
        max_y = max(t['max_y'] for t in deduped)
        schema_bboxes.append({"min_x": float(min_x), "min_y": float(min_y), "max_x": float(max_x), "max_y": float(max_y)})

    column_centers = [ (b['min_x'] + b['max_x']) / 2.0 for b in schema_bboxes ]
    return headers, schema_bboxes, column_centers

# -----------------------------
# Build table from block (token-only) - uses schema bounding boxes for mapping
# -----------------------------
def build_table_from_block(block_lines):
    """
    block_lines: list of lines (each is list of token dicts sorted left->right)
    returns table dict: {"schema": [...], "schema_bboxes": [...], "rows": [...]}
    """
    max_header_rows = 2
    header_rows = []
    for i, ln in enumerate(block_lines[:max_header_rows]):
        total = len(ln)
        numeric = sum(1 for t in ln if re.search(r'\d', t['text']))
        numeric_ratio = numeric / total if total else 1.0
        if numeric_ratio < 0.35:
            header_rows.append(ln)
        else:
            break
    if not header_rows and block_lines:
        header_rows = [block_lines[0]]
        data_rows = block_lines[1:]
    else:
        data_rows = block_lines[len(header_rows):]

    if not data_rows:
        return None

    headers, schema_bboxes, column_centers = build_schema_from_header_rows(header_rows)

    # fallback if headers empty
    if not headers:
        counts = [len(r) for r in data_rows if len(r) > 0]
        col_count = int(round(np.median(counts))) if counts else max(1, len(block_lines[0]))
        headers = [f"Column_{i+1}" for i in range(col_count)]
        all_tokens = [t for ln in (header_rows + data_rows) for t in ln]
        if all_tokens:
            min_x_all = min(t['min_x'] for t in all_tokens)
            max_x_all = max(t['max_x'] for t in all_tokens)
            width = max_x_all - min_x_all
            column_centers = [min_x_all + (i + 0.5) * (width / col_count) for i in range(col_count)]
            schema_bboxes = []
            for i in range(col_count):
                left = min_x_all + i * (width / col_count)
                right = min_x_all + (i+1) * (width / col_count)
                schema_bboxes.append({"min_x": float(left), "min_y": 0.0, "max_x": float(right), "max_y": 0.0})
        else:
            column_centers = [0.0 for _ in headers]
            schema_bboxes = [{"min_x": 0.0, "min_y": 0.0, "max_x": 0.0, "max_y": 0.0} for _ in headers]

    # For each data row, assign tokens to column by schema_bboxes
    rows_out = []
    for r in data_rows:
        # prepare list of tokens per column
        cells = [[] for _ in range(len(schema_bboxes))]
        for t in r:
            assigned = False
            # tolerance as small margin (5% of column width or 10px min)
            for ci, bbox in enumerate(schema_bboxes):
                col_width = max(1.0, bbox['max_x'] - bbox['min_x'])
                tol = max(10.0, 0.05 * col_width)
                if (t['x_c'] >= (bbox['min_x'] - tol)) and (t['x_c'] <= (bbox['max_x'] + tol)):
                    cells[ci].append((t['x_c'], t['text']))
                    assigned = True
                    break
            if not assigned:
                # fallback: nearest column center
                dists = [abs(t['x_c'] - ((b['min_x'] + b['max_x']) / 2.0)) for b in schema_bboxes]
                best_idx = int(np.argmin(dists))
                cells[best_idx].append((t['x_c'], t['text']))

        row_obj = {}
        for ci, header in enumerate(headers):
            if cells[ci]:
                tokens_sorted = sorted(cells[ci], key=lambda x: x[0])
                row_text = " ".join([tok for _, tok in tokens_sorted]).strip()
                row_obj[header] = row_text
            else:
                row_obj[header] = ""
        rows_out.append(row_obj)

    non_empty_counts = [sum(1 for v in r.values() if v and str(v).strip()) for r in rows_out]
    if non_empty_counts:
        min_count = min(non_empty_counts)
        num_cols = max(1, len(headers))
        threshold = max(1, math.ceil(num_cols / 2.0))
        if min_count < threshold:
            while rows_out and sum(1 for v in rows_out[-1].values() if v and str(v).strip()) == min_count:
                rows_out.pop()

    table = {
        "schema": headers,
        "schema_bboxes": schema_bboxes,
        "rows": rows_out
    }
    return table

# -----------------------------
# Page-level extraction
# -----------------------------
def extract_sof_from_page_img_np(img_np):
    sof_json = {"Key-Value": [], "Events": [], "Tables": [], "Misc": []}
    try:
        results = reader.readtext(img_np, detail=1)
    except Exception as e:
        print("OCR failure:", e)
        return sof_json

    tokens = []
    for res in results:
        try:
            bbox, text = res[0], res[1]
            x_c, y_c = bbox_center(bbox)
            min_x, min_y, max_x, max_y = bbox_minmax(bbox)
            tokens.append({
                "text": text.strip(),
                "bbox": bbox,
                "x_c": float(x_c),
                "y_c": float(y_c),
                "min_x": float(min_x),
                "min_y": float(min_y),
                "max_x": float(max_x),
                "max_y": float(max_y)
            })
        except Exception:
            continue

    if not tokens:
        return sof_json

    lines = group_tokens_to_lines(tokens, y_tol=10)
    table_blocks = split_into_table_blocks(lines)

    table_line_set = set()
    for block in table_blocks:
        for ln in block:
            ys = tuple([round(t['y_c'], 1) for t in ln])
            table_line_set.add(ys)

    date_pattern = re.compile(
        r'(\d{2}[./-]\d{2}[./-]\d{4})'
        r'|(\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s+\d{4})'
        r'|((?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s+\d{1,2},?\s+\d{4})'
        r'|(\d{4})', re.IGNORECASE)
    time_pattern = re.compile(r'\b([01]?\d{1,2}[:.\-]\d{2}|[01]?\d{3}|2[0-3]00)\b')

    for ln in lines:
        ys = tuple([round(t['y_c'], 1) for t in ln])
        if ys in table_line_set:
            continue
        text_line = " ".join([t['text'] for t in ln]).strip()
        if not text_line:
            continue
        if ":" in text_line or any(k in text_line.upper() for k in ["VESSEL", "MASTER", "CARGO", "SHIPPER", "CONSIGNEE", "PORT"]):
            if ":" in text_line:
                parts = text_line.split(":", 1)
                key = parts[0].strip()
                value = parts[1].strip()
                sof_json["Key-Value"].append({key: value})
            else:
                sof_json["Key-Value"].append({ln[0]['text']: " ".join([t['text'] for t in ln[1:]]) if len(ln) > 1 else ""})
            continue
        if date_pattern.search(text_line) or time_pattern.search(text_line) or re.search(r'\b(ARRIVAL|DEPARTURE|LOADING|DISCHARGE|BERTHING|PILOT)\b', text_line.upper()):
            dates = [m.group(0) for m in date_pattern.finditer(text_line)]
            times_raw = time_pattern.findall(text_line)
            times = []
            for t in times_raw:
                if isinstance(t, tuple):
                    t = t[0] or t[1]
                times.append(t)
            sof_json["Events"].append({"Event": text_line, "Dates": dates, "Times": times})
            continue
        sof_json["Misc"].append(text_line)

    for block in table_blocks:
        tb = build_table_from_block(block)
        if tb:
            sof_json["Tables"].append(tb)

    if sof_json["Tables"]:
        sof_json["Events"] = sof_json["Tables"][0]["rows"]

    return sof_json

# -----------------------------
# Helpers: render page to numpy array (PIL -> np)
# -----------------------------
def render_page_to_np(doc, page_num, dpi=PDF_RENDER_DPI, max_width=MAX_PAGE_WIDTH):
    page = doc.load_page(page_num)
    mat = fitz.Matrix(dpi/72.0, dpi/72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img_bytes = pix.tobytes("png")
    pil = Image.open(BytesIO(img_bytes)).convert("RGB")
    # downscale if too wide
    w, h = pil.size
    if w > max_width:
        scale = max_width / float(w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    img_np = np.array(pil)
    return img_np

# -----------------------------
# PDF extraction (controlled threading, no reopening per page)
# -----------------------------
def extract_sof_from_pdf(file_bytes, use_threads=DEFAULT_USE_THREADS):
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        num_pages = len(doc)
    except Exception as e:
        print("Failed to open PDF:", e)
        return {"Key-Value": [], "Events": [], "Tables": [], "Misc": []}

    final_json = {"Key-Value": [], "Events": [], "Tables": [], "Misc": []}

    # If threads disabled, process sequentially (safer / less CPU spike)
    if not use_threads or num_pages <= 1:
        for i in range(num_pages):
            try:
                img_np = render_page_to_np(doc, i)
                page_json = extract_sof_from_page_img_np(img_np)
            except Exception as e:
                print(f"Error processing page {i} sequentially: {e}")
                traceback.print_exc()
                page_json = {"Key-Value": [], "Events": [], "Tables": [], "Misc": []}
            for key in final_json:
                final_json[key].extend(page_json.get(key, []))
        doc.close()
        return final_json

    # If threads enabled: render pages sequentially but OCR each rendered image in a worker.
    # Rendering is CPU+I/O heavy; we avoid rendering inside each worker to reduce repeated PDF IO.
    try:
        rendered_pages = []
        for i in range(num_pages):
            try:
                img_np = render_page_to_np(doc, i)
                rendered_pages.append(img_np)
            except Exception as e:
                print(f"Failed to render page {i}: {e}")
                rendered_pages.append(None)
        doc.close()
    except Exception as e:
        print("Failed during rendering stage, falling back to sequential:", e)
        traceback.print_exc()
        # fallback sequential
        for i in range(num_pages):
            try:
                img_np = render_page_to_np(doc, i)
                page_json = extract_sof_from_page_img_np(img_np)
            except Exception as e:
                print(f"Error processing page {i} sequentially (fallback): {e}")
                traceback.print_exc()
                page_json = {"Key-Value": [], "Events": [], "Tables": [], "Misc": []}
            for key in final_json:
                final_json[key].extend(page_json.get(key, []))
        return final_json

    # OCR worker
    def ocr_worker(img_np, page_idx):
        if img_np is None:
            return {"Key-Value": [], "Events": [], "Tables": [], "Misc": []}
        try:
            return extract_sof_from_page_img_np(img_np)
        except Exception as e:
            print(f"OCR worker failed for page {page_idx}: {e}")
            traceback.print_exc()
            return {"Key-Value": [], "Events": [], "Tables": [], "Misc": []}

    workers = max(1, min(MAX_WORKERS, len(rendered_pages)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(ocr_worker, rendered_pages[i], i): i for i in range(len(rendered_pages))}
        for fut in as_completed(futures):
            page_num = futures[fut]
            try:
                page_json = fut.result()
            except Exception as e:
                print(f"Worker failed for page {page_num}: {e}")
                page_json = {"Key-Value": [], "Events": [], "Tables": [], "Misc": []}
            for key in final_json:
                final_json[key].extend(page_json.get(key, []))

    return final_json

# -----------------------------
# Flask routes
# -----------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "pdf" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["pdf"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    try:
        file_bytes = file.read()
        sof_json = extract_sof_from_pdf(file_bytes, use_threads=DEFAULT_USE_THREADS)
        return jsonify({"data": sof_json})
    except Exception as e:
        print("Fatal error during upload processing:", e)
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    app.run(debug=True)
