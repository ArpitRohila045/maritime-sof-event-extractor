# PDF Statement of Facts (SoF) Extractor

A Flask-based application for extracting **tables, key-value pairs, and events** from PDF Statement of Facts (SoF) documents using **OCR (EasyOCR)** and **PyMuPDF**.  
The system is designed to handle **multi-page continuation tables** by remembering and padding schema information across pages.

---

## Features

- **PDF Rendering** with PyMuPDF at configurable DPI.  
- **OCR** using EasyOCR (GPU optional).  
- **Table Detection** with heuristic grouping of tokens into lines and blocks.  
- **Schema Building & Continuation**  
  - Normalizes headers with fuzzy matching.  
  - Rebuilds continuation-page rows using remembered/padded schema.  
  - Handles cross-page tables intelligently.  
- **Output Format**: Extracted data is structured into JSON with:
  - `Key-Value` (document metadata like Vessel, Cargo, etc.)  
  - `Events` (timestamped events, arrivals, departures, etc.)  
  - `Tables` (row-column structured tables with schema)  
  - `Misc` (uncategorized text)  

---

## Tech Stack

- **Language**: Python 3.9+  
- **Framework**: Flask  
- **OCR**: EasyOCR  
- **PDF Rendering**: PyMuPDF (fitz)  
- **Similarity Matching**: RapidFuzz  
- **Concurrency**: ThreadPoolExecutor (optional threaded OCR)  

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/sof-extractor.git
cd sof-extractor
```

### 2. Create virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

**Example `requirements.txt`:**
```
flask
pillow
pymupdf
easyocr
numpy
rapidfuzz
```

---

## Usage

### Run the Flask server
```bash
python app.py
```

Server will start at:
```
http://127.0.0.1:5000/
```

### Upload a PDF
Use the `/upload` route with `POST` request:

```bash
curl -X POST -F "pdf=@sample.pdf" http://127.0.0.1:5000/upload
```

Response (truncated for clarity):
```json
{
  "data": {
    "Key-Value": [{"Vessel": "MV Example"}],
    "Events": [{"Event": "Arrival 01-01-2024 1000", "Dates": ["01-01-2024"], "Times": ["1000"]}],
    "Tables": [
      {
        "schema": ["Date", "Day", "From", "To", "Hours Worked"],
        "rows": [
          {"Date": "01-01-2024", "Day": "Mon", "From": "1000", "To": "1800", "Hours Worked": "8"}
        ]
      }
    ],
    "Misc": []
  }
}
```

---

## Configuration

Edit constants in `app.py`:

| Variable                  | Default | Description |
|----------------------------|---------|-------------|
| `OCR_GPU`                 | `False` | Use GPU if available |
| `PDF_RENDER_DPI`          | `150`   | Rendering DPI |
| `MAX_PAGE_WIDTH`          | `1800`  | Resize wide pages |
| `DEFAULT_PAD_X_PX`        | `12`    | Schema padding (X axis) |
| `DEFAULT_PAD_Y_PX`        | `8`     | Schema padding (Y axis) |
| `MERGE_JOINED_THRESHOLD`  | `65`    | Fuzzy join similarity for schemas |
| `MERGE_HEADER_AVG_THRESHOLD` | `60` | Average per-header similarity threshold |

---

## Project Structure

```
.
├── app.py               # Main Flask app + extraction logic
├── templates/
│   └── index.html       # Upload form (basic)
├── uploads/             # Uploaded PDFs (auto-created)
├── requirements.txt     # Dependencies
└── README.md            # Documentation
```

---

## How It Works

1. **PDF → Image**  
   Each page is rendered as an image using PyMuPDF.

2. **OCR**  
   EasyOCR extracts text tokens with bounding boxes.

3. **Line & Block Grouping**  
   Tokens are grouped into lines and then blocks to detect potential tables.

4. **Schema Detection**  
   Headers are detected and normalized against known header list.  
   Schema bounding boxes are built.

5. **Cross-Page Continuation**  
   When a new page is processed, its schema is compared to the ongoing schema.  
   If matched, rows are rebuilt using the remembered/padded schema.

6. **Structured Output**  
   Extracted content is organized into JSON for downstream use.

---

## Example

Sample detected table schema across multiple pages:

```
Page 1
+------------+------+-------+-------+--------------+
| Date       | Day  | From  | To    | Hours Worked |
+------------+------+-------+-------+--------------+
| 01-01-2024 | Mon  | 1000  | 1800  | 8            |
| 02-01-2024 | Tue  | 0900  | 1700  | 8            |
+------------+------+-------+-------+--------------+

Page 2 (continuation, same schema auto-applied)
+------------+------+-------+-------+--------------+
| 03-01-2024 | Wed  | 1000  | 1800  | 8            |
| 04-01-2024 | Thu  | 0900  | 1700  | 8            |
+------------+------+-------+-------+--------------+
```

---

## Limitations

- OCR accuracy depends on scan quality.  
- Complex multi-row headers may not normalize correctly.  
- Schema detection is heuristic. Some misalignments may occur.  
- GPU usage requires CUDA-compatible setup.  

---

## License

MIT License
gunicorn
