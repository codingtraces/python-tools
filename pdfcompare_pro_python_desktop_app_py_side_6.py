"""
PDFCompare Pro — Modern Desktop PDF Comparison Tool (with Safe Fallback)

Version: 0.9.2

Fixes & Improvements
- **Graceful fallback** when `PyMuPDF` (the package that exposes `fitz`) is missing or misinstalled, avoiding the
  `ModuleNotFoundError: No module named 'frontend'` crash. Visual/graphics features are disabled in fallback mode,
  but **text + metadata comparison and report generation still work**.
- Clear guidance to fix environment:
  
  pip uninstall -y fitz
  pip install -U PyMuPDF

- Added `--selftest` which creates two small sample PDFs and runs a comparison end‑to‑end.
- Added lightweight internal tests for diff helpers (`--runtests`).

Dependencies
  pip install PySide6 PyMuPDF==1.24.10 pypdf pdfminer.six rapidfuzz pillow numpy pandas openpyxl jinja2
Optional
  pip install pyzbar            # barcode decode (requires platform zbar)
  pip install reportlab         # only for --selftest PDF generation (optional)

Build (single EXE)
  pyinstaller pdfcompare_pro.py --onefile --noconsole --name PDFComparePro \
    --add-data "templates;templates" --add-data "assets;assets"

Notes
- In fallback mode (no PyMuPDF), the app:
  * extracts text via `pdfminer.six` for fuzzy text comparison
  * reads basic metadata via `pypdf`
  * shows a warning banner + disables visual-only controls (DPI, tolerance, barcode)
- Re-enable full feature set automatically when `PyMuPDF` is available.
"""
from __future__ import annotations

import os
import sys
import io
import json
import argparse
import tempfile
import webbrowser
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Any, Optional

# ----------------------------- Optional Core (PyMuPDF) -----------------------------
try:
    import fitz  # provided by *PyMuPDF* package
    _HAVE_FITZ = True
    _FITZ_IMPORT_ERROR = None
except Exception as _e:
    fitz = None  # type: ignore
    _HAVE_FITZ = False
    _FITZ_IMPORT_ERROR = str(_e)

# ----------------------------- Other deps -----------------------------
import numpy as np
from PIL import Image, ImageChops, ImageOps
from rapidfuzz import fuzz
import pandas as pd

# Text extraction helpers
from pdfminer.high_level import extract_text_to_fp
from pdfminer.layout import LAParams

# Structure-only PDF reader for fallback & metadata
from pypdf import PdfReader, PdfWriter

# Optional barcode
try:
    from pyzbar.pyzbar import decode as zbar_decode
    _BARCODE_OK = True
except Exception:
    _BARCODE_OK = False

# UI (PySide6)
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal, QThread

# HTML templating
from jinja2 import Environment, FileSystemLoader, select_autoescape

APP_NAME = "PDFCompare Pro"
VERSION = "0.9.2"

# ----------------------------- Utilities -----------------------------

def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def safe_filename(name: str) -> str:
    return "".join(c for c in name if c.isalnum() or c in ("-","_","."," ")).strip().replace(" ", "_")


def img_to_np(im: Image.Image) -> np.ndarray:
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    return np.array(im)


def np_to_img(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def _warn_frontend_message() -> str:
    return (
        "PyMuPDF (fitz) not available. Visual diff / fonts / colors disabled.\n"
        "Fix: uninstall wrong 'fitz' package and install correct PyMuPDF.\n"
        "  pip uninstall -y fitz\n  pip install -U PyMuPDF\n"
        f"Importer said: {_FITZ_IMPORT_ERROR}"
    )

# ----------------------------- Data Models -----------------------------
@dataclass
class PageAnalysis:
    page_num: int
    text_blocks: List[str]
    fonts: Dict[str, int]
    colors: Dict[str, int]
    images_count: int
    vectors_count: int
    barcodes: List[str]


@dataclass
class PageDiff:
    page_num: int
    text_similarity: float
    font_diff: Dict[str, Any]
    color_diff: Dict[str, Any]
    images_count_diff: int
    vectors_count_diff: int
    barcode_match: bool
    has_visual_diff: bool
    diff_path: Optional[str]

# ----------------------------- Extraction (PyMuPDF path) -----------------------------

def extract_text_blocks_fitz(page) -> List[str]:
    blocks = []
    for b in page.get_text("blocks"):
        if len(b) >= 5:
            txt = b[4].strip()
            if txt:
                blocks.append(txt)
    return blocks


def extract_fonts_colors_fitz(page) -> Tuple[Dict[str,int], Dict[str,int]]:
    fonts: Dict[str,int] = {}
    colors: Dict[str,int] = {}
    d = page.get_text("dict")
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                f = span.get("font", "?")
                fonts[f] = fonts.get(f, 0) + 1
                c = span.get("color", 0)
                if isinstance(c, list):
                    rgb = tuple(int(255*x) if x <= 1 else int(x) for x in c[:3])
                else:
                    rgb = ((c >> 16) & 255, (c >> 8) & 255, c & 255)
                colors[str(rgb)] = colors.get(str(rgb), 0) + 1
    return fonts, colors


def analyze_page_fitz(page, render_dpi: int = 144, barcode: bool = False) -> Tuple[PageAnalysis, Image.Image]:
    texts = extract_text_blocks_fitz(page)
    fonts, colors = extract_fonts_colors_fitz(page)
    imgs = page.get_images(full=True)
    images_count = len(imgs)
    vectors_count = len(page.get_drawings())

    zoom = render_dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=True)
    img = Image.frombytes("RGBA", [pix.width, pix.height], pix.samples)

    barcodes: List[str] = []
    if barcode and _BARCODE_OK:
        try:
            gray = ImageOps.grayscale(img)
            result = zbar_decode(gray)
            for r in result:
                barcodes.append(r.data.decode("utf-8", errors="ignore"))
        except Exception:
            pass

    pa = PageAnalysis(
        page_num=page.number + 1,
        text_blocks=texts,
        fonts=fonts,
        colors=colors,
        images_count=images_count,
        vectors_count=vectors_count,
        barcodes=barcodes,
    )
    return pa, img

# ----------------------------- Extraction (Fallback path) -----------------------------

def _pdfminer_extract_page_text(pdf_path: str, page_index: int) -> str:
    output = io.StringIO()
    with open(pdf_path, "rb") as fp:
        extract_text_to_fp(fp, output, laparams=LAParams(), page_numbers=[page_index])
    return output.getvalue().strip()


def _split_into_blocks(txt: str) -> List[str]:
    parts = [p.strip() for p in txt.split("\n\n") if p.strip()]
    if not parts and txt:
        parts = [s.strip() for s in txt.split("\n") if s.strip()]
    return parts


def analyze_page_fallback(pdf_path: str, page_index: int) -> Tuple[PageAnalysis, Image.Image]:
    text = _pdfminer_extract_page_text(pdf_path, page_index)
    blocks = _split_into_blocks(text)
    img = Image.new("RGBA", (100, 100), (255, 255, 255, 0))
    return PageAnalysis(
        page_num=page_index + 1,
        text_blocks=blocks,
        fonts={},
        colors={},
        images_count=0,
        vectors_count=0,
        barcodes=[],
    ), img

# ----------------------------- Comparison Helpers -----------------------------

def compare_lists_fuzzy(a: List[str], b: List[str], ratio: int) -> float:
    if not a and not b:
        return 100.0
    if not a or not b:
        return 0.0
    used = set()
    scores = []
    for s in a:
        best = 0
        best_j = -1
        for j, t in enumerate(b):
            if j in used:
                continue
            sc = fuzz.token_set_ratio(s, t)
            if sc > best:
                best = sc
                best_j = j
        if best_j >= 0:
            used.add(best_j)
        scores.append(best)
    if not scores:
        return 0.0
    return float(sum(scores) / len(scores))


def dict_diff_counts(a: Dict[str,int], b: Dict[str,int]) -> Dict[str, Any]:
    keys = set(a.keys()) | set(b.keys())
    diff = {}
    for k in sorted(keys):
        diff[k] = {"left": a.get(k,0), "right": b.get(k,0), "delta": b.get(k,0) - a.get(k,0)}
    return diff


def visual_diff(img_a: Image.Image, img_b: Image.Image, tolerance: int = 12) -> Tuple[bool, Image.Image]:
    w = max(img_a.width, img_b.width)
    h = max(img_a.height, img_b.height)
    ca = Image.new("RGBA", (w,h), (255,255,255,0))
    cb = Image.new("RGBA", (w,h), (255,255,255,0))
    ca.paste(img_a, (0,0))
    cb.paste(img_b, (0,0))
    diff = ImageChops.difference(ca, cb)
    gray = ImageOps.grayscale(diff)
    mask = gray.point(lambda p: 255 if p > tolerance else 0) if tolerance > 0 else gray
    has_diff = mask.getbbox() is not None
    overlay = Image.new("RGBA", (w,h), (255,0,0,120))
    out = ca.copy()
    out.paste(overlay, (0,0), mask)
    return has_diff, out

# ----------------------------- Reporter -----------------------------
class Reporter:
    def __init__(self, out_dir: str):
        self.out_dir = ensure_dir(out_dir)
        self.tmp_dir = ensure_dir(os.path.join(self.out_dir, "diff_images"))
        tpl_dir = os.path.join(os.path.dirname(__file__), "templates")
        if not os.path.isdir(tpl_dir):
            ensure_dir(tpl_dir)
            with open(os.path.join(tpl_dir, "report.html.j2"), "w", encoding="utf-8") as f:
                f.write(MINIMAL_TEMPLATE)
        self.env = Environment(
            loader=FileSystemLoader(tpl_dir),
            autoescape=select_autoescape()
        )

    def save_image(self, img: Image.Image, name: str) -> str:
        p = os.path.join(self.tmp_dir, safe_filename(name))
        img.save(p, format="PNG")
        return os.path.relpath(p, self.out_dir)

    def write_excel(self, rows: List[Dict[str, Any]]):
        df = pd.DataFrame(rows)
        xlsx = os.path.join(self.out_dir, "summary.xlsx")
        df.to_excel(xlsx, index=False)
        return xlsx

    def write_html(self, context: Dict[str, Any]):
        tpl = self.env.get_template("report.html.j2")
        html = tpl.render(**context)
        out = os.path.join(self.out_dir, "report.html")
        with open(out, "w", encoding="utf-8") as f:
            f.write(html)
        return out


MINIMAL_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{{ app_name }} Report</title>
  <style>
    body { font-family: system-ui, Segoe UI, Roboto, sans-serif; margin: 0; background:#0f1115; color:#e7e7e7; }
    header { padding: 16px 24px; background:#151822; position: sticky; top:0; border-bottom:1px solid #2a2f3a; }
    h1 { font-size: 18px; margin:0; }
    .grid { display: grid; grid-template-columns: 320px 1fr; gap: 16px; padding: 16px; }
    .card { background:#11151e; border:1px solid #2a2f3a; border-radius:12px; padding:16px; }
    .page { margin-bottom: 24px; }
    .tag { display:inline-block; padding:2px 8px; border-radius:999px; background:#1e2533; font-size:12px; margin-right:6px; }
    img { max-width:100%; height:auto; border-radius:8px; border:1px solid #2a2f3a; }
    table { width:100%; border-collapse: collapse; }
    th, td { border-bottom:1px solid #2a2f3a; padding:8px; text-align:left; font-size:13px; }
    .changed { color:#ff7575; }
    .ok { color:#98e19b; }
    a { color:#7dbcff; }
    .small { opacity:0.8; font-size:12px; }
    .banner { background:#2a2222; color:#ffb4b4; padding:10px 14px; border:1px solid #442; border-radius:8px; margin:12px 16px; }
  </style>
</head>
<body>
<header>
  <h1>{{ app_name }} – Comparison Report</h1>
  <div class="small">Left: <b>{{ left_name }}</b> | Right: <b>{{ right_name }}</b> | DPI {{ dpi }} | Tolerance {{ tolerance }} | Text Ratio ≥ {{ text_ratio }}</div>
</header>
{% if warning %}
<div class="banner">⚠ {{ warning }}</div>
{% endif %}
<div class="grid">
  <div class="card">
    <h3>Summary</h3>
    <p>Total pages compared: <b>{{ total_pages }}</b></p>
    <p>Pages with visual differences: <b class="changed">{{ changed_pages|length }}</b></p>
    <p>PDF/A: Left {{ pdfa_left }}, Right {{ pdfa_right }}</p>
    <h4>Metadata</h4>
    <table>
      <tr><th>Field</th><th>Left</th><th>Right</th></tr>
      {% for k, v in meta.items() %}
      <tr><td>{{ k }}</td><td>{{ v.left }}</td><td>{{ v.right }}</td></tr>
      {% endfor %}
    </table>
  </div>
  <div>
    {% for p in pages %}
    <div class="card page">
      <h3>Page {{ p.page_num }}</h3>
      <div class="small">Text similarity: <b>{{ '%.1f'|format(p.text_similarity) }}%</b> | Images Δ: {{ p.images_count_diff }} | Vectors Δ: {{ p.vectors_count_diff }} | Barcode: {{ 'OK' if p.barcode_match else 'Mismatch/None' }}</div>
      {% if p.has_visual_diff %}
        <span class="tag changed">Visual diff</span>
      {% else %}
        <span class="tag ok">No visual diff</span>
      {% endif %}
      {% if p.diff_path %}
        <div style="margin-top:12px"><img src="{{ p.diff_path }}"/></div>
      {% endif %}
      <details style="margin-top:12px">
        <summary>Fonts & Colors</summary>
        <div class="grid" style="grid-template-columns:1fr 1fr; gap:12px">
          <div>
            <h4>Fonts Δ</h4>
            <table>
              <tr><th>Font</th><th>Left</th><th>Right</th><th>Δ</th></tr>
              {% for font, rec in p.font_diff.items() %}
              <tr><td>{{ font }}</td><td>{{ rec.left }}</td><td>{{ rec.right }}</td><td>{{ rec.delta }}</td></tr>
              {% endfor %}
            </table>
          </div>
          <div>
            <h4>Colors Δ</h4>
            <table>
              <tr><th>RGB</th><th>Left</th><th>Right</th><th>Δ</th></tr>
              {% for col, rec in p.color_diff.items() %}
              <tr><td><span style="display:inline-block;width:12px;height:12px;background:rgb{{ col }};border-radius:2px;margin-right:6px;vertical-align:middle"></span>{{ col }}</td><td>{{ rec.left }}</td><td>{{ rec.right }}</td><td>{{ rec.delta }}</td></tr>
              {% endfor %}
            </table>
          </div>
        </div>
      </details>
    </div>
    {% endfor %}
  </div>
</div>
</body>
</html>
"""

# ----------------------------- Engine -----------------------------
class CompareEngine:
    def __init__(self, left_path: str, right_path: str, out_dir: str,
                 dpi: int = 144, tolerance: int = 12, text_ratio: int = 80,
                 barcode: bool = False):
        self.left_path = left_path
        self.right_path = right_path
        self.out_dir = ensure_dir(out_dir)
        self.dpi = dpi
        self.tolerance = tolerance
        self.text_ratio = text_ratio
        self.barcode = barcode
        self.reporter = Reporter(out_dir)

    def _pdfa_info_fitz(self, doc) -> str:
        try:
            xmp = doc.xref_xml_metadata(0) or ""
            if "pdfaid:part" in xmp:
                part = "A-?"
                if "<pdfaid:part>1</pdfaid:part>" in xmp:
                    part = "A-1"
                elif "<pdfaid:part>2</pdfaid:part>" in xmp:
                    part = "A-2"
                elif "<pdfaid:part>3</pdfaid:part>" in xmp:
                    part = "A-3"
                conf = "U" if "<pdfaid:conformance>U</pdfaid:conformance>" in xmp else (
                    "A" if "<pdfaid:conformance>A</pdfaid:conformance>" in xmp else "?"
                )
                return f"{part}{conf if conf!='?' else ''}"
        except Exception:
            pass
        return "No"

    def _pdfa_info_fallback(self, pdf_path: str) -> str:
        try:
            with open(pdf_path, "rb") as f:
                data = f.read(200000).decode("latin-1", errors="ignore")
            if "pdfaid:part" in data:
                part = "A-?"
                if ">1<" in data:
                    part = "A-1"
                elif ">2<" in data:
                    part = "A-2"
                elif ">3<" in data:
                    part = "A-3"
                conf = "U" if ">U<" in data else ("A" if ">A<" in data else "")
                return part + conf
        except Exception:
            pass
        return "Unknown"

    def _metadata_diff(self, meta_left: Dict[str, Any], meta_right: Dict[str, Any]) -> Dict[str, Dict[str,str]]:
        keys = sorted(set(meta_left.keys()) | set(meta_right.keys()))
        diff = {}
        for k in keys:
            diff[k] = {"left": meta_left.get(k, ""), "right": meta_right.get(k, "")}
        return diff

    def run(self) -> Dict[str, Any]:
        if _HAVE_FITZ:
            return self._run_with_fitz()
        else:
            return self._run_fallback()

    def _run_with_fitz(self) -> Dict[str, Any]:
        dl = fitz.open(self.left_path)
        dr = fitz.open(self.right_path)
        n = max(len(dl), len(dr))

        pdfa_left = self._pdfa_info_fitz(dl)
        pdfa_right = self._pdfa_info_fitz(dr)
        meta = self._metadata_diff(dict(dl.metadata or {}), dict(dr.metadata or {}))

        rows = []
        pages_ctx = []

        for i in range(n):
            pl = dl.load_page(i) if i < len(dl) else None
            pr = dr.load_page(i) if i < len(dr) else None

            if pl:
                al, img_l = analyze_page_fitz(pl, self.dpi, self.barcode)
            else:
                al, img_l = PageAnalysis(i+1, [], {}, {}, 0, 0, []), Image.new("RGBA", (100,100), (255,255,255,0))

            if pr:
                ar, img_r = analyze_page_fitz(pr, self.dpi, self.barcode)
            else:
                ar, img_r = PageAnalysis(i+1, [], {}, {}, 0, 0, []), Image.new("RGBA", (100,100), (255,255,255,0))

            has_vdiff, vimg = visual_diff(img_l, img_r, self.tolerance)
            diff_rel = self.reporter.save_image(vimg, f"page_{i+1}_diff.png") if has_vdiff else None

            text_sim = compare_lists_fuzzy(al.text_blocks, ar.text_blocks, self.text_ratio)
            fdelta = dict_diff_counts(al.fonts, ar.fonts)
            cdelta = dict_diff_counts(al.colors, ar.colors)
            bmatch = bool(al.barcodes and ar.barcodes and set(al.barcodes) == set(ar.barcodes)) if self.barcode else True

            pdiff = PageDiff(
                page_num=i+1,
                text_similarity=text_sim,
                font_diff=fdelta,
                color_diff=cdelta,
                images_count_diff=ar.images_count - al.images_count,
                vectors_count_diff=ar.vectors_count - al.vectors_count,
                barcode_match=bmatch,
                has_visual_diff=has_vdiff,
                diff_path=diff_rel,
            )
            pages_ctx.append(pdiff)
            rows.append({
                "page": i+1,
                "text_similarity_%": round(text_sim,1),
                "images_delta": pdiff.images_count_diff,
                "vectors_delta": pdiff.vectors_count_diff,
                "visual_diff": has_vdiff,
                "barcode_match": bmatch,
            })

        xlsx = self.reporter.write_excel(rows)
        html = self.reporter.write_html({
            "app_name": APP_NAME,
            "left_name": os.path.basename(self.left_path),
            "right_name": os.path.basename(self.right_path),
            "dpi": self.dpi,
            "tolerance": self.tolerance,
            "text_ratio": self.text_ratio,
            "total_pages": n,
            "changed_pages": [p.page_num for p in pages_ctx if p.has_visual_diff],
            "pdfa_left": pdfa_left,
            "pdfa_right": pdfa_right,
            "meta": meta,
            "pages": [asdict(p) for p in pages_ctx],
            "warning": None,
        })
        return {"excel": xlsx, "html": html, "out_dir": self.out_dir}

    def _run_fallback(self) -> Dict[str, Any]:
        rl = PdfReader(self.left_path)
        rr = PdfReader(self.right_path)
        n = max(len(rl.pages), len(rr.pages))

        def _norm_meta(m: Any) -> Dict[str, str]:
            out: Dict[str,str] = {}
            if isinstance(m, dict):
                for k, v in m.items():
                    key = str(k).lstrip("/")
                    out[key] = str(v)
            return out

        pdfa_left = self._pdfa_info_fallback(self.left_path)
        pdfa_right = self._pdfa_info_fallback(self.right_path)
        meta = self._metadata_diff(_norm_meta(rl.metadata or {}), _norm_meta(rr.metadata or {}))

        rows = []
        pages_ctx = []

        for i in range(n):
            al, img_l = analyze_page_fallback(self.left_path, i) if i < len(rl.pages) else (PageAnalysis(i+1, [], {}, {}, 0, 0, []), Image.new("RGBA", (1,1), (255,255,255,0)))
            ar, img_r = analyze_page_fallback(self.right_path, i) if i < len(rr.pages) else (PageAnalysis(i+1, [], {}, {}, 0, 0, []), Image.new("RGBA", (1,1), (255,255,255,0)))

            has_vdiff = False
            diff_rel = None

            text_sim = compare_lists_fuzzy(al.text_blocks, ar.text_blocks, self.text_ratio)
            fdelta = dict_diff_counts(al.fonts, ar.fonts)
            cdelta = dict_diff_counts(al.colors, ar.colors)
            bmatch = True  # barcode unsupported in fallback

            pdiff = PageDiff(
                page_num=i+1,
                text_similarity=text_sim,
                font_diff=fdelta,
                color_diff=cdelta,
                images_count_diff=0,
                vectors_count_diff=0,
                barcode_match=bmatch,
                has_visual_diff=has_vdiff,
                diff_path=diff_rel,
            )
            pages_ctx.append(pdiff)
            rows.append({
                "page": i+1,
                "text_similarity_%": round(text_sim,1),
                "images_delta": 0,
                "vectors_delta": 0,
                "visual_diff": False,
                "barcode_match": bmatch,
            })

        xlsx = self.reporter.write_excel(rows)
        html = self.reporter.write_html({
            "app_name": APP_NAME,
            "left_name": os.path.basename(self.left_path),
            "right_name": os.path.basename(self.right_path),
            "dpi": self.dpi,
            "tolerance": self.tolerance,
            "text_ratio": self.text_ratio,
            "total_pages": n,
            "changed_pages": [],
            "pdfa_left": pdfa_left,
            "pdfa_right": pdfa_right,
            "meta": meta,
            "pages": [asdict(p) for p in pages_ctx],
            "warning": _warn_frontend_message(),
        })
        return {"excel": xlsx, "html": html, "out_dir": self.out_dir}

# ----------------------------- Worker Thread -----------------------------
class CompareWorker(QThread):
    progress = Signal(int)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self, left_path, right_path, out_dir, dpi, tol, ratio, barcode):
        super().__init__()
        self.params = (left_path, right_path, out_dir, dpi, tol, ratio, barcode)

    def run(self):
        try:
            eng = CompareEngine(*self.params)
            res = eng.run()
            self.finished.emit(res)
        except Exception as e:
            self.failed.emit(str(e))

# ----------------------------- UI -----------------------------
class DropLineEdit(QtWidgets.QLineEdit):
    file_dropped = Signal(str)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent):
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = url.toLocalFile()
                self.setText(p)
                self.file_dropped.emit(p)
                break


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {VERSION}")
        self.setMinimumSize(980, 720)
        self._build_ui()

    def _build_ui(self):
        w = QtWidgets.QWidget()
        self.setCentralWidget(w)
        layout = QtWidgets.QVBoxLayout(w)

        # Top: environment banner if no PyMuPDF
        if not _HAVE_FITZ:
            banner = QtWidgets.QLabel("⚠ PyMuPDF (fitz) not available – visual diff & fonts/colors disabled. See log for fix.")
            banner.setWordWrap(True)
            banner.setStyleSheet("QLabel{background:#2a2222;color:#ffb4b4;border:1px solid #442;border-radius:8px;padding:8px}")
            layout.addWidget(banner)

        # Top: file pickers
        pick = QtWidgets.QGridLayout()
        self.left_edit = DropLineEdit()
        self.right_edit = DropLineEdit()
        self.left_btn = QtWidgets.QPushButton("Choose Left PDF…")
        self.right_btn = QtWidgets.QPushButton("Choose Right PDF…")
        self.out_edit = DropLineEdit()
        self.out_btn = QtWidgets.QPushButton("Choose Output Folder…")

        self.left_edit.setPlaceholderText("Drag & drop or pick the baseline (on-prem) PDF…")
        self.right_edit.setPlaceholderText("Drag & drop or pick the candidate (cloud) PDF…")
        self.out_edit.setPlaceholderText("Output folder for HTML/Excel/diff images…")

        pick.addWidget(QtWidgets.QLabel("Left PDF (on-prem baseline)"), 0,0)
        pick.addWidget(self.left_edit, 0,1)
        pick.addWidget(self.left_btn, 0,2)
        pick.addWidget(QtWidgets.QLabel("Right PDF (cloud output)"), 1,0)
        pick.addWidget(self.right_edit, 1,1)
        pick.addWidget(self.right_btn, 1,2)
        pick.addWidget(QtWidgets.QLabel("Output Folder"), 2,0)
        pick.addWidget(self.out_edit, 2,1)
        pick.addWidget(self.out_btn, 2,2)

        layout.addLayout(pick)

        # Settings
        box = QtWidgets.QGroupBox("Settings")
        form = QtWidgets.QFormLayout(box)
        self.dpi_spin = QtWidgets.QSpinBox(); self.dpi_spin.setRange(72, 600); self.dpi_spin.setValue(144)
        self.tol_spin = QtWidgets.QSpinBox(); self.tol_spin.setRange(0, 255); self.tol_spin.setValue(12)
        self.ratio_spin = QtWidgets.QSpinBox(); self.ratio_spin.setRange(0, 100); self.ratio_spin.setValue(80)
        self.barcode_chk = QtWidgets.QCheckBox("Read barcodes (requires zbar)")
        self.dark_chk = QtWidgets.QCheckBox("Dark theme"); self.dark_chk.setChecked(True)

        form.addRow("Render DPI", self.dpi_spin)
        form.addRow("Visual tolerance", self.tol_spin)
        form.addRow("Min text match %", self.ratio_spin)
        form.addRow("Extras", self.barcode_chk)
        form.addRow("UI", self.dark_chk)
        layout.addWidget(box)

        if not _HAVE_FITZ:
            self.dpi_spin.setEnabled(False)
            self.tol_spin.setEnabled(False)
            self.barcode_chk.setEnabled(False)

        # Run
        run_row = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("Compare")
        self.progress = QtWidgets.QProgressBar(); self.progress.setRange(0,0); self.progress.setVisible(False)
        run_row.addWidget(self.run_btn)
        run_row.addWidget(self.progress)
        layout.addLayout(run_row)

        # Log / result
        self.log = QtWidgets.QTextEdit(); self.log.setReadOnly(True)
        layout.addWidget(self.log, 1)

        # Footer actions
        open_html = QtWidgets.QPushButton("Open HTML Report")
        open_out = QtWidgets.QPushButton("Open Output Folder")
        self.open_html_btn = open_html; self.open_out_btn = open_out
        self.open_html_btn.setEnabled(False); self.open_out_btn.setEnabled(False)

        foot = QtWidgets.QHBoxLayout()
        foot.addStretch(1); foot.addWidget(open_html); foot.addWidget(open_out)
        layout.addLayout(foot)

        # Connect
        self.left_btn.clicked.connect(lambda: self._pick_file(self.left_edit))
        self.right_btn.clicked.connect(lambda: self._pick_file(self.right_edit))
        self.out_btn.clicked.connect(self._pick_folder)
        self.run_btn.clicked.connect(self._run_compare)
        self.open_html_btn.clicked.connect(self._open_html)
        self.open_out_btn.clicked.connect(self._open_out)

        # Style
        self._apply_theme()
        self.dark_chk.stateChanged.connect(self._apply_theme)

        # First-run guidance
        if not _HAVE_FITZ:
            self._log(_warn_frontend_message())

    def _log(self, msg: str):
        self.log.append(msg)

    def _pick_file(self, edit: QtWidgets.QLineEdit):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose PDF", "", "PDF files (*.pdf)")
        if p:
            edit.setText(p)

    def _pick_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose Output Folder")
        if d:
            self.out_edit.setText(d)

    def _apply_theme(self):
        if self.dark_chk.isChecked():
            self.setStyleSheet("""
                QWidget { background-color: #0f1115; color: #e7e7e7; }
                QLineEdit, QTextEdit, QSpinBox { background-color: #0c0f14; border: 1px solid #2a2f3a; border-radius: 6px; padding: 6px; }
                QPushButton { background-color: #1a2230; border: 1px solid #2a2f3a; border-radius: 8px; padding: 8px 12px; }
                QPushButton:hover { background-color: #253146; }
                QGroupBox { border: 1px solid #2a2f3a; border-radius: 10px; margin-top: 8px; }
                QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; }
                QProgressBar { border: 1px solid #2a2f3a; border-radius: 6px; text-align: center; }
                QProgressBar::chunk { background-color: #3a8eed; }
            """)
        else:
            self.setStyleSheet("")

    def _run_compare(self):
        left = self.left_edit.text().strip()
        right = self.right_edit.text().strip()
        out = self.out_edit.text().strip() or os.path.join(tempfile.gettempdir(), "pdfcompare_pro")
        if not (left and os.path.isfile(left)):
            QtWidgets.QMessageBox.warning(self, APP_NAME, "Please select a valid Left PDF.")
            return
        if not (right and os.path.isfile(right)):
            QtWidgets.QMessageBox.warning(self, APP_NAME, "Please select a valid Right PDF.")
            return

        ensure_dir(out)
        self.progress.setVisible(True)
        self.run_btn.setEnabled(False)
        self.open_html_btn.setEnabled(False)
        self.open_out_btn.setEnabled(False)
        self.log.clear()
        self._log(f"Comparing\nLeft : {left}\nRight: {right}\nOutput: {out}")

        self.worker = CompareWorker(
            left, right, out, self.dpi_spin.value(), self.tol_spin.value(), self.ratio_spin.value(), self.barcode_chk.isChecked() if _HAVE_FITZ else False
        )
        self.worker.finished.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _done(self, res: dict):
        self.progress.setVisible(False)
        self.run_btn.setEnabled(True)
        self.open_html_btn.setEnabled(True)
        self.open_out_btn.setEnabled(True)
        self._log("\n✅ Done. Reports generated:")
        self._log(f"HTML: {res['html']}")
        self._log(f"Excel: {res['excel']}")
        self.last_html = res['html']
        self.last_out = res['out_dir']

    def _failed(self, msg: str):
        self.progress.setVisible(False)
        self.run_btn.setEnabled(True)
        QtWidgets.QMessageBox.critical(self, APP_NAME, f"Comparison failed:\n{msg}")
        self._log(f"❌ Failed: {msg}")

    def _open_html(self):
        if hasattr(self, 'last_html'):
            webbrowser.open(f"file:///{self.last_html}")

    def _open_out(self):
        if hasattr(self, 'last_out'):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.last_out))

# ----------------------------- CLI / Selftest -----------------------------

def _make_sample_pdfs(tmpdir: str) -> Tuple[str, str]:
    """Create two tiny PDFs for --selftest. If reportlab is present, write text; else create blank pages."""
    left = os.path.join(tmpdir, "sample_left.pdf")
    right = os.path.join(tmpdir, "sample_right.pdf")
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        c = canvas.Canvas(left, pagesize=A4)
        c.setFont("Helvetica", 12)
        c.drawString(72, 800, "Invoice #12345")
        c.drawString(72, 780, "Amount: 100 USD")
        c.showPage(); c.save()

        c = canvas.Canvas(right, pagesize=A4)
        c.setFont("Helvetica", 12)
        c.drawString(72, 800, "Invoice #12345")
        c.setFillColorRGB(0.2, 0.2, 0.8)
        c.drawString(72, 780, "Amount: 110 USD")
        c.showPage(); c.save()
    except Exception:
        # Fallback: blank pages with metadata difference
        w = PdfWriter(); w.add_blank_page(width=595, height=842); w.add_metadata({"/Title":"Left"});
        with open(left, "wb") as f: w.write(f)
        w = PdfWriter(); w.add_blank_page(width=595, height=842); w.add_metadata({"/Title":"Right"});
        with open(right, "wb") as f: w.write(f)
    return left, right


def _run_selftest() -> int:
    td = tempfile.mkdtemp(prefix="pdfcmp_selftest_")
    left, right = _make_sample_pdfs(td)
    out = os.path.join(td, "out")
    eng = CompareEngine(left, right, out, dpi=150, tolerance=10, text_ratio=80, barcode=False)
    res = eng.run()
    print("Selftest output:", json.dumps(res, indent=2))
    print("Open:", res["html"])  # path to HTML report
    return 0


def _run_internal_tests() -> int:
    # Pure-function tests (do not modify test cases unless clearly wrong)
    assert compare_lists_fuzzy(["a b c"], ["a c b"], 80) >= 80
    assert compare_lists_fuzzy([], [], 80) == 100.0
    assert compare_lists_fuzzy(["x"], [], 80) == 0.0
    dd = dict_diff_counts({"A":1},{"A":3,"B":2})
    assert dd["A"]["delta"] == 2 and dd["B"]["left"] == 0 and dd["B"]["right"] == 2
    # Visual diff smoke (in-memory)
    img1 = Image.new("RGBA", (10,10), (255,255,255,255))
    img2 = Image.new("RGBA", (10,10), (255,255,254,255))
    has, _ = visual_diff(img1, img2, tolerance=0)
    assert has is True
    print("All helper tests passed.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=f"{APP_NAME} {VERSION}")
    parser.add_argument("left", nargs="?")
    parser.add_argument("right", nargs="?")
    parser.add_argument("--out", dest="out", default=None)
    parser.add_argument("--dpi", type=int, default=144)
    parser.add_argument("--tol", type=int, default=12)
    parser.add_argument("--ratio", type=int, default=80)
    parser.add_argument("--barcode", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--runtests", action="store_true")
    args = parser.parse_args()

    if args.runtests:
        sys.exit(_run_internal_tests())
    if args.selftest:
        sys.exit(_run_selftest())

    # If left/right not provided -> launch GUI
    if not (args.left and args.right):
        app = QtWidgets.QApplication(sys.argv)
        app.setApplicationName(APP_NAME)
        win = MainWindow()
        win.show()
        sys.exit(app.exec())

    out = args.out or os.path.join(tempfile.gettempdir(), "pdfcompare_cli")
    eng = CompareEngine(args.left, args.right, out, dpi=args.dpi, tolerance=args.tol, text_ratio=args.ratio, barcode=args.barcode and _HAVE_FITZ)
    res = eng.run()
    print(json.dumps(res, indent=2))
    print("HTML report:", res["html"])  # quick pointer


if __name__ == "__main__":
    main()
