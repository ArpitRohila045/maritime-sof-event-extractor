# full updated script — rebuild continuation-page rows using remembered/padded schema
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
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from rapidfuzz import process, fuzz

app = Flask(__name__, template_folder="templates")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -----------------------------
# Configuration
# -----------------------------
OCR_GPU = False
PDF_RENDER_DPI = 150
MAX_PAGE_WIDTH = 1800
DEFAULT_USE_THREADS = False
MAX_WORKERS = min(4, max(1, (os.cpu_count() or 1) - 1))

# Padding for schema when moving across pages
DEFAULT_PAD_X_PX = 12
DEFAULT_PAD_Y_PX = 8

# Schema merging thresholds
MERGE_JOINED_THRESHOLD = 65
MERGE_HEADER_AVG_THRESHOLD = 60

# -----------------------------
# Initialize EasyOCR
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

def clean_header_for_compare(s):
    if not s:
        return ""
    s2 = re.sub(r'[^0-9a-zA-Z\s]', ' ', s.lower())
    s2 = re.sub(r'\s+', ' ', s2).strip()
    return s2

def schemas_match(headers_a, headers_b,
                  joined_thresh=MERGE_JOINED_THRESHOLD,
                  header_avg_thresh=MERGE_HEADER_AVG_THRESHOLD):
    """
    Decide whether two schemas should be considered the same.
    Returns (bool, scores)
    """
    if not headers_a and not headers_b:
        return True, {"reason": "both_empty"}
    if not headers_a or not headers_b:
        return True, {"reason": "one_empty"}

    norm_a = [clean_header_for_compare(normalize_header(h)) for h in headers_a]
    norm_b = [clean_header_for_compare(normalize_header(h)) for h in headers_b]

    joined_a = " || ".join(norm_a)
    joined_b = " || ".join(norm_b)

    joined_sim = fuzz.token_set_ratio(joined_a, joined_b)

    # per-header best-match averages
    bests = []
    for ha in norm_a:
        if not ha: continue
        best = 0
        for hb in norm_b:
            if not hb: continue
            sc = fuzz.partial_ratio(ha, hb)
            if sc > best: best = sc
        bests.append(best)
    avg_a = int(round(sum(bests) / len(bests))) if bests else 0

    bests_b = []
    for hb in norm_b:
        if not hb: continue
        best = 0
        for ha in norm_a:
            sc = fuzz.partial_ratio(hb, ha)
            if sc > best: best = sc
        bests_b.append(best)
    avg_b = int(round(sum(bests_b) / len(bests_b))) if bests_b else 0

    avg_sym = int(round((avg_a + avg_b) / 2.0)) if (bests and bests_b) else (avg_a or avg_b or 0)

    scores = {"joined_sim": joined_sim, "avg_header_sim": avg_sym}

    if joined_sim >= joined_thresh or avg_sym >= header_avg_thresh:
        return True, scores
    return False, scores

# -----------------------------
# Geometry helpers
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
# Build schema from header rows
# -----------------------------
def build_schema_from_header_rows(header_rows):
    header_tokens = []
    for ln in header_rows:
        for t in ln:
            header_tokens.append(t)
    if not header_tokens:
        return [], [], []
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
# adjust and pad remembered schema for a new page
# -----------------------------
def adjust_and_pad_schema_for_page(schema_bboxes, page_top_y, page_bottom_y, page_width,
                                   pad_x_px=DEFAULT_PAD_X_PX, pad_y_px=DEFAULT_PAD_Y_PX):
    adjusted = []
    for b in schema_bboxes:
        new_min_x = b.get('min_x', 0.0) - pad_x_px
        new_max_x = b.get('max_x', page_width) + pad_x_px
        new_min_x = max(0.0, new_min_x)
        new_max_x = min(float(page_width), new_max_x)
        if new_max_x <= new_min_x + 1.0:
            new_max_x = min(float(page_width), new_min_x + 2.0)
        new_min_y = float(page_top_y + pad_y_px)
        new_max_y = float(max(page_top_y + pad_y_px + 1.0, page_bottom_y - pad_y_px))
        adjusted.append({
            "min_x": float(new_min_x),
            "min_y": float(new_min_y),
            "max_x": float(new_max_x),
            "max_y": float(new_max_y)
        })
    return adjusted

# -----------------------------
# Build table from block (supports forced_schema)
# -----------------------------
def build_table_from_block(block_lines, forced_schema=None):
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

    # override with forced_schema if provided
    if forced_schema:
        if forced_schema.get('schema'):
            headers = forced_schema.get('schema', headers)
        if forced_schema.get('schema_bboxes'):
            schema_bboxes = forced_schema.get('schema_bboxes', schema_bboxes)
        if forced_schema.get('centers'):
            column_centers = forced_schema.get('centers', column_centers)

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

    # assign tokens to columns using schema_bboxes (no extra padding here)
    rows_out = []
    for r in data_rows:
        cells = [[] for _ in range(len(schema_bboxes))]
        for t in r:
            assigned = False
            for ci, bbox in enumerate(schema_bboxes):
                col_width = max(1.0, bbox['max_x'] - bbox['min_x'])
                tol = max(8.0, 0.04 * col_width)
                if (t['x_c'] >= (bbox['min_x'] - tol)) and (t['x_c'] <= (bbox['max_x'] + tol)):
                    cells[ci].append((t['x_c'], t['text']))
                    assigned = True
                    break
            if not assigned:
                if column_centers:
                    dists = [abs(t['x_c'] - cc) for cc in column_centers]
                    best_idx = int(np.argmin(dists))
                else:
                    best_idx = 0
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

    # trim trailing sparse rows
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
# Page-level extraction (returns table_blocks for rebuild)
# -----------------------------
def extract_sof_from_page_img_np(img_np, y_offset=0.0):
    sof_json = {"Key-Value": [], "Events": [], "Tables": [], "Misc": [], "table_blocks": []}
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
                "y_c": float(y_c + y_offset),
                "min_x": float(min_x),
                "min_y": float(min_y + y_offset),
                "max_x": float(max_x),
                "max_y": float(max_y)
            })
        except Exception:
            continue

    if not tokens:
        return sof_json

    lines = group_tokens_to_lines(tokens, y_tol=10)
    table_blocks = split_into_table_blocks(lines)

    # save raw table_blocks so caller can rebuild with forced schema
    sof_json["table_blocks"] = table_blocks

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

    # Build simple tables using detected headers (best-effort). We still return these, but caller
    # may choose to rebuild per-block using forced schema for continuation pages.
    for block in table_blocks:
        tb = build_table_from_block(block)
        if tb:
            sof_json["Tables"].append(tb)

    if sof_json["Tables"] and not sof_json["Events"]:
        sof_json["Events"] = sof_json["Tables"][0]["rows"]

    return sof_json

# -----------------------------
# Render helper
# -----------------------------
def render_page_to_np(doc, page_num, dpi=PDF_RENDER_DPI, max_width=MAX_PAGE_WIDTH):
    page = doc.load_page(page_num)
    mat = fitz.Matrix(dpi/72.0, dpi/72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img_bytes = pix.tobytes("png")
    pil = Image.open(BytesIO(img_bytes)).convert("RGB")
    w, h = pil.size
    if w > max_width:
        scale = max_width / float(w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    img_np = np.array(pil)
    return img_np, pil.size[1]

# -----------------------------
# PDF extraction with forced rebuild-on-continuation
# -----------------------------
def extract_sof_from_pdf(file_bytes, use_threads=DEFAULT_USE_THREADS):
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        num_pages = len(doc)
    except Exception as e:
        print("Failed to open PDF:", e)
        return {"Key-Value": [], "Events": [], "Tables": [], "Misc": []}

    final_json = {"Key-Value": [], "Events": [], "Tables": [], "Misc": []}
    ongoing_table = None
    ongoing_schema_headers = None
    y_offset = 0.0

    if not use_threads or num_pages <= 1:
        # Sequential: we can persist schema across pages deterministically
        for i in range(num_pages):
            try:
                img_np, page_height = render_page_to_np(doc, i)
                page_top = float(y_offset)
                page_bottom = float(y_offset + page_height)
                page_json = extract_sof_from_page_img_np(img_np, y_offset=y_offset)
                y_offset += page_height
            except Exception as e:
                print(f"Error processing page {i} sequentially: {e}")
                traceback.print_exc()
                page_json = {"Key-Value": [], "Events": [], "Tables": [], "Misc": [], "table_blocks": []}

            # Merge KV/Events/Misc
            for key in ["Key-Value", "Events", "Misc"]:
                final_json[key].extend(page_json.get(key, []))

            # For each table block, decide whether to start new table or continue ongoing_table.
            # We use the raw table_blocks so we can rebuild rows under a forced schema.
            table_blocks = page_json.get("table_blocks", [])

            for block in table_blocks:
                # detect table using page detection (best-effort)
                tb_detected = build_table_from_block(block)
                detected_schema = tb_detected.get("schema") if (tb_detected and tb_detected.get("schema")) else []

                if ongoing_table is None:
                    # No ongoing table -> start new one using detected tb if available; pad its schema
                    if tb_detected:
                        if tb_detected.get("schema_bboxes"):
                            adjusted = adjust_and_pad_schema_for_page(tb_detected["schema_bboxes"], page_top, page_bottom, page_width=img_np.shape[1], pad_x_px=DEFAULT_PAD_X_PX, pad_y_px=DEFAULT_PAD_Y_PX)
                            tb_detected["schema_bboxes"] = adjusted
                        ongoing_table = tb_detected
                        ongoing_schema_headers = detected_schema
                        final_json["Tables"].append(ongoing_table)
                    else:
                        # nothing detected — skip
                        continue
                    continue

                # We have an ongoing_table; decide match
                match, scores = schemas_match(detected_schema, ongoing_schema_headers)

                if match:
                    # continuation: rebuild block rows using ongoing_table schema adjusted for current page
                    if ongoing_table and ongoing_table.get("schema_bboxes"):
                        forced_bboxes = adjust_and_pad_schema_for_page(ongoing_table["schema_bboxes"], page_top, page_bottom, page_width=img_np.shape[1], pad_x_px=DEFAULT_PAD_X_PX, pad_y_px=DEFAULT_PAD_Y_PX)
                        # build centers for forced_schema (simple centers from bbox)
                        centers = [ (b['min_x'] + b['max_x'])/2.0 for b in forced_bboxes ]
                        forced_schema = {"schema": ongoing_table.get("schema", []), "schema_bboxes": forced_bboxes, "centers": centers}
                        tb_forced = build_table_from_block(block, forced_schema=forced_schema)
                        if tb_forced:
                            ongoing_table["rows"].extend(tb_forced.get("rows", []))
                        else:
                            # fallback: if forced rebuild failed, append detected rows if any
                            if tb_detected:
                                ongoing_table["rows"].extend(tb_detected.get("rows", []))
                    else:
                        # no stored schema bboxes -> just append detected if available
                        if tb_detected:
                            ongoing_table["rows"].extend(tb_detected.get("rows", []))
                else:
                    # Not a match -> start new table (pad its schema) and append to final_json
                    if tb_detected:
                        if tb_detected.get("schema_bboxes"):
                            adjusted = adjust_and_pad_schema_for_page(tb_detected["schema_bboxes"], page_top, page_bottom, page_width=img_np.shape[1], pad_x_px=DEFAULT_PAD_X_PX, pad_y_px=DEFAULT_PAD_Y_PX)
                            tb_detected["schema_bboxes"] = adjusted
                        ongoing_table = tb_detected
                        ongoing_schema_headers = tb_detected.get("schema", [])
                        final_json["Tables"].append(ongoing_table)
                    else:
                        # If no detected schema and not match, treat as standalone rows -> start new generic table
                        # Build generic table from block
                        tb_generic = build_table_from_block(block)
                        if tb_generic:
                            if tb_generic.get("schema_bboxes"):
                                adjusted = adjust_and_pad_schema_for_page(tb_generic["schema_bboxes"], page_top, page_bottom, page_width=img_np.shape[1], pad_x_px=DEFAULT_PAD_X_PX, pad_y_px=DEFAULT_PAD_Y_PX)
                                tb_generic["schema_bboxes"] = adjusted
                            ongoing_table = tb_generic
                            ongoing_schema_headers = tb_generic.get("schema", [])
                            final_json["Tables"].append(ongoing_table)
                        # else skip

        doc.close()
        return final_json

    # Threaded mode (no cross-page persistence) — fallback to earlier behavior
    try:
        rendered_pages = []
        page_heights = []
        for i in range(num_pages):
            try:
                img_np, page_height = render_page_to_np(doc, i)
                rendered_pages.append(img_np)
                page_heights.append(page_height)
            except Exception as e:
                print(f"Failed to render page {i}: {e}")
                rendered_pages.append(None)
                page_heights.append(0)
        doc.close()
    except Exception as e:
        print("Failed during rendering stage, falling back to sequential:", e)
        traceback.print_exc()
        doc.close()
        return extract_sof_from_pdf(file_bytes, use_threads=False)

    y_offsets = []
    acc = 0.0
    for h in page_heights:
        y_offsets.append(acc)
        acc += float(h)

    def ocr_worker(img_np, y_off, page_idx):
        if img_np is None:
            return {"Key-Value": [], "Events": [], "Tables": [], "Misc": [], "table_blocks": []}
        try:
            return extract_sof_from_page_img_np(img_np, y_offset=y_off)
        except Exception as e:
            print(f"OCR worker failed for page {page_idx}: {e}")
            traceback.print_exc()
            return {"Key-Value": [], "Events": [], "Tables": [], "Misc": [], "table_blocks": []}

    workers = max(1, min(MAX_WORKERS, len(rendered_pages)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for i, img in enumerate(rendered_pages):
            futures[executor.submit(ocr_worker, img, y_offsets[i], i)] = i

        for fut in as_completed(futures):
            page_num = futures[fut]
            try:
                page_json = fut.result()
            except Exception as e:
                print(f"Worker failed for page {page_num}: {e}")
                page_json = {"Key-Value": [], "Events": [], "Tables": [], "Misc": [], "table_blocks": []}

            for key in ["Key-Value", "Events", "Misc"]:
                final_json[key].extend(page_json.get(key, []))

            # append detected tables as separate objects (no cross-page continuation)
            for tb in page_json.get("Tables", []):
                final_json["Tables"].append(tb)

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
