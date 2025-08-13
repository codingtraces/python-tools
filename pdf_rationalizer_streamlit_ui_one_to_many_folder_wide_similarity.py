"""
PDF Rationalizer – scalable paragraph/page similarity & keyword matching
-----------------------------------------------------------------------------
A modern Streamlit UI that can:
1) Build/Update a local index over a folder of up to tens of thousands of PDFs
   (tested conceptually; indexing is multiprocessing and resumable).
2) Compare one PDF against many (paragraph/page similarity, report export).
3) Run folder‑wide similarity discovery (find near‑duplicates across all PDFs).
4) Run keyword search with configurable % coverage thresholds.
5) Generate Excel and HTML reports that list: match %, which PDFs, page/paragraph ids, etc.

Tech choices
- Text extraction: PyMuPDF (fast, robust), paragraph segmentation heuristics
- Shingling + MinHash (datasketch) for scalable candidate retrieval (Jaccard approx)
- HashingVectorizer (scikit‑learn) + cosine similarity for ranking
- RapidFuzz for optional fuzzy keyword coverage
- SQLite for metadata + signatures; Parquet for paragraph text blocks for speed

Run
- pip install --upgrade streamlit pymupdf scikit-learn datasketch rapidfuzz pandas pyarrow openpyxl tqdm joblib
- streamlit run pdf_rationalizer.py

Notes
- First index build for very large corpora can take time; subsequent runs are incremental.
- For 50k PDFs, ensure fast local SSD, adequate RAM, and increase --server.maxUploadSize if needed.
- Reports are written to ./rationalizer_out/ with timestamps.
"""

import os
import io
import re
import gc
import sys
import time
import math
import json
import pickle
import sqlite3
import hashlib
import datetime as dt
from pathlib import Path
from typing import List, Tuple, Dict, Iterable

import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

import fitz  # PyMuPDF
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datasketch import MinHash, MinHashLSH

import streamlit as st

# ------------------------- Config -------------------------
APP_NAME = "PDF Rationalizer"
SIG_PERM = 128  # number of permutations for MinHash (tradeoff accuracy/speed)
SHINGLE_N = 3   # word shingles for MinHash
MAX_PARA_LEN = 50000  # guardrail for corrupted paragraphs
BATCH_SIZE = 5000     # paragraphs per batch when vectorizing
N_JOBS = max(1, os.cpu_count() - 1)
INDEX_DIR_NAME = ".rationalizer_idx"
PARA_PARQUET = "paragraphs.parquet"
DB_NAME = "index.sqlite"
OUT_DIR = "rationalizer_out"

# ------------------------- Utilities -------------------------

def ensure_dirs(base: Path) -> Dict[str, Path]:
    base.mkdir(parents=True, exist_ok=True)
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    return {"base": base, "out": out}


def norm_text(s: str) -> str:
    s = s.replace("\x00", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def tokenize_words(s: str) -> List[str]:
    # lightweight tokenizer
    return re.findall(r"[a-zA-Z0-9]+", s.lower())


def shingles(tokens: List[str], n: int = SHINGLE_N) -> Iterable[str]:
    if len(tokens) < n:
        yield " ".join(tokens)
    else:
        for i in range(len(tokens) - n + 1):
            yield " ".join(tokens[i:i+n])


def make_minhash(text: str) -> MinHash:
    m = MinHash(num_perm=SIG_PERM)
    toks = tokenize_words(text)
    for sh in shingles(toks, SHINGLE_N):
        m.update(sh.encode("utf8"))
    return m


def file_fingerprint(path: Path) -> str:
    st = path.stat()
    raw = f"{path}|{st.st_size}|{int(st.st_mtime)}"
    return hashlib.md5(raw.encode()).hexdigest()


# ------------------------- Paragraph Extraction -------------------------

def extract_paragraphs(pdf_path: Path) -> List[Tuple[int, int, str]]:
    """Return list of (page_no, para_idx_on_page, text)."""
    res = []
    with fitz.open(pdf_path) as doc:
        for pno, page in enumerate(doc):
            text = page.get_text("text")
            # Split by double newlines; fallback to line grouping
            chunks = [norm_text(x) for x in re.split(r"\n\s*\n+", text) if norm_text(x)]
            if not chunks:
                # fallback: join lines into ~paragraphs by length
                raw = text.splitlines()
                buf = []
                for ln in raw:
                    ln = ln.strip()
                    if not ln:
                        if buf:
                            t = norm_text(" ".join(buf))
                            if t:
                                chunks.append(t)
                            buf = []
                    else:
                        buf.append(ln)
                if buf:
                    t = norm_text(" ".join(buf))
                    if t:
                        chunks.append(t)
            # guardrails
            clean = []
            for idx, t in enumerate(chunks):
                if t and len(t) <= MAX_PARA_LEN:
                    clean.append((pno+1, idx+1, t))
            res.extend(clean)
    return res


# ------------------------- SQLite Schema -------------------------
SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS documents(
  id INTEGER PRIMARY KEY,
  path TEXT UNIQUE,
  fp TEXT,
  pages INTEGER,
  size_bytes INTEGER,
  mtime INTEGER
);
CREATE TABLE IF NOT EXISTS paragraphs(
  id INTEGER PRIMARY KEY,
  doc_id INTEGER,
  page INTEGER,
  para_idx INTEGER,
  text TEXT,
  sig BLOB,
  FOREIGN KEY(doc_id) REFERENCES documents(id)
);
CREATE INDEX IF NOT EXISTS idx_docs_fp ON documents(fp);
CREATE INDEX IF NOT EXISTS idx_paras_doc ON paragraphs(doc_id);
"""


def db_connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA mmap_size=30000000000")  # best effort
    return conn


# ------------------------- Indexing -------------------------

def should_update(conn: sqlite3.Connection, path: Path) -> bool:
    fp = file_fingerprint(path)
    cur = conn.execute("SELECT 1 FROM documents WHERE path=? AND fp=?", (str(path), fp))
    return cur.fetchone() is None


def upsert_document(conn: sqlite3.Connection, path: Path, pages: int) -> int:
    stt = path.stat()
    fp = file_fingerprint(path)
    conn.execute(
        "INSERT INTO documents(path, fp, pages, size_bytes, mtime) VALUES(?,?,?,?,?)\n"
        "ON CONFLICT(path) DO UPDATE SET fp=excluded.fp, pages=excluded.pages,\n"
        " size_bytes=excluded.size_bytes, mtime=excluded.mtime",
        (str(path), fp, pages, stt.st_size, int(stt.st_mtime))
    )
    conn.commit()
    cur = conn.execute("SELECT id FROM documents WHERE path=?", (str(path),))
    return cur.fetchone()[0]


def delete_document_paragraphs(conn: sqlite3.Connection, doc_id: int):
    conn.execute("DELETE FROM paragraphs WHERE doc_id=?", (doc_id,))
    conn.commit()


def index_pdf_into_db(pdf_path: Path, conn: sqlite3.Connection):
    with fitz.open(pdf_path) as doc:
        pages = doc.page_count
    doc_id = upsert_document(conn, pdf_path, pages)
    delete_document_paragraphs(conn, doc_id)

    paras = extract_paragraphs(pdf_path)
    rows = []
    for (page, pidx, text) in paras:
        mh = make_minhash(text)
        rows.append((doc_id, page, pidx, text, pickle.dumps(mh)))

    conn.executemany(
        "INSERT INTO paragraphs(doc_id, page, para_idx, text, sig) VALUES(?,?,?,?,?)",
        rows
    )
    conn.commit()


def discover_pdfs(folder: Path) -> List[Path]:
    exts = {".pdf", ".pdfa", ".pdfa"}
    files = []
    for root, _, names in os.walk(folder):
        for n in names:
            if n.lower().endswith(tuple(exts)):
                files.append(Path(root) / n)
    return files


def index_folder(folder: Path, idx_dir: Path):
    ensure_dirs(idx_dir)
    db_path = idx_dir / DB_NAME
    conn = db_connect(db_path)
    conn.executescript(SCHEMA_SQL)

    pdfs = discover_pdfs(folder)
    st.session_state.setdefault("_progress", 0)

    def _index_one(p: Path):
        conn_loc = db_connect(db_path)
        try:
            if should_update(conn_loc, p):
                index_pdf_into_db(p, conn_loc)
                return 1
            return 0
        except Exception as e:
            return (p, str(e))
        finally:
            conn_loc.close()

    results = Parallel(n_jobs=N_JOBS, prefer="processes")(delayed(_index_one)(p) for p in pdfs)

    errors = [r for r in results if isinstance(r, tuple)]
    updated = sum(1 for r in results if r == 1)
    return updated, len(pdfs), errors, db_path


# ------------------------- Similarity & Search -------------------------

def build_lsh_from_db(conn: sqlite3.Connection, threshold: float = 0.8) -> Tuple[MinHashLSH, Dict[int, MinHash]]:
    lsh = MinHashLSH(threshold=threshold, num_perm=SIG_PERM)
    mh_cache: Dict[int, MinHash] = {}
    cur = conn.execute("SELECT id, sig FROM paragraphs")
    for pid, sig_blob in cur:
        mh = pickle.loads(sig_blob)
        lsh.insert(str(pid), mh)
        mh_cache[pid] = mh
    return lsh, mh_cache


def load_paragraphs_for_doc(conn: sqlite3.Connection, doc_path: str):
    cur = conn.execute("SELECT id FROM documents WHERE path=?", (doc_path,))
    row = cur.fetchone()
    if not row:
        return []
    doc_id = row[0]
    cur = conn.execute("SELECT id, page, para_idx, text FROM paragraphs WHERE doc_id=?", (doc_id,))
    return cur.fetchall()


def cosine_rank(query_paras: List[str], cand_paras: List[str], topk=10) -> List[Tuple[int, int, float]]:
    # vectorize with hashing (memory safe); rank by cosine
    vect = HashingVectorizer(n_features=2**20, alternate_sign=False, norm='l2')
    Xq = vect.transform(query_paras)
    Xc = vect.transform(cand_paras)
    sims = cosine_similarity(Xq, Xc, dense_output=False)
    # Return indices and scores (flatten topk)
    triplets = []
    coo = sims.tocoo()
    for i, j, v in zip(coo.row, coo.col, coo.data):
        triplets.append((i, j, float(v)))
    triplets.sort(key=lambda x: x[2], reverse=True)
    return triplets[:max(topk, 100)]


def one_to_many_similarity(conn: sqlite3.Connection, src_pdf: Path, lsh_threshold: float, cosine_threshold: float, top_per_para: int = 5):
    # Build LSH across all paragraphs
    lsh, mh_cache = build_lsh_from_db(conn, threshold=lsh_threshold)

    # Load query paragraphs
    qrows = load_paragraphs_for_doc(conn, str(src_pdf))
    if not qrows:
        raise RuntimeError("Source PDF is not indexed. Please index the folder first.")

    results = []
    # For each query paragraph, use LSH to find similar candidates, then cosine‑rank
    for q_idx, (pid, page, pidx, text) in enumerate(tqdm(qrows, desc="Query paras")):
        q_mh = mh_cache.get(pid, make_minhash(text))
        cand_ids = lsh.query(q_mh)
        if not cand_ids:
            continue
        cand_ids_int = [int(cid) for cid in cand_ids if int(cid) != pid]
        if not cand_ids_int:
            continue
        # fetch candidate texts
        placeholder = ",".join("?" for _ in cand_ids_int)
        cur = conn.execute(f"SELECT id, doc_id, page, para_idx, text FROM paragraphs WHERE id IN ({placeholder})", cand_ids_int)
        crows = cur.fetchall()
        if not crows:
            continue
        # cosine ranking
        q_texts = [text]
        c_texts = [r[4] for r in crows]
        ranked = cosine_rank(q_texts, c_texts, topk=top_per_para)
        for _, j, score in ranked:
            if score >= cosine_threshold:
                cid, c_doc, c_page, c_pidx, c_text = crows[j]
                # get doc path
                row = conn.execute("SELECT path FROM documents WHERE id=?", (c_doc,)).fetchone()
                c_path = row[0] if row else "?"
                results.append({
                    "src_paragraph_id": pid,
                    "src_page": page,
                    "src_para_idx": pidx,
                    "match_score": round(score, 4),
                    "match_paragraph_id": cid,
                    "match_doc_path": c_path,
                    "match_page": c_page,
                    "match_para_idx": c_pidx,
                })
    return pd.DataFrame(results)


def folder_wide_similarity(conn: sqlite3.Connection, lsh_threshold: float, cosine_threshold: float, limit_pairs: int = 500000):
    lsh, mh_cache = build_lsh_from_db(conn, threshold=lsh_threshold)
    results = []
    cur = conn.execute("SELECT id, doc_id, page, para_idx, text FROM paragraphs")
    all_rows = cur.fetchall()

    for pid, doc_id, page, pidx, text in tqdm(all_rows, desc="Folder scan"):
        mh = mh_cache.get(pid, make_minhash(text))
        cand_ids = [int(cid) for cid in lsh.query(mh) if int(cid) > pid]  # upper‑triangle
        if not cand_ids:
            continue
        placeholder = ",".join("?" for _ in cand_ids)
        crows = conn.execute(f"SELECT id, doc_id, page, para_idx, text FROM paragraphs WHERE id IN ({placeholder})", cand_ids).fetchall()
        # cosine ranking
        ranked = cosine_rank([text], [r[4] for r in crows], topk=10)
        for _, j, score in ranked:
            if score >= cosine_threshold:
                cid, c_doc, c_page, c_pidx, _ = crows[j]
                a_doc = conn.execute("SELECT path FROM documents WHERE id=?", (doc_id,)).fetchone()[0]
                b_doc = conn.execute("SELECT path FROM documents WHERE id=?", (c_doc,)).fetchone()[0]
                results.append({
                    "a_paragraph_id": pid,
                    "a_doc_path": a_doc,
                    "a_page": page,
                    "a_para_idx": pidx,
                    "b_paragraph_id": cid,
                    "b_doc_path": b_doc,
                    "b_page": c_page,
                    "b_para_idx": c_pidx,
                    "match_score": round(score, 4),
                })
        if len(results) >= limit_pairs:
            break
    return pd.DataFrame(results)


def keyword_coverage_score(text: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    text_l = text.lower()
    hits = 0
    for kw in keywords:
        kw = kw.strip().lower()
        if not kw:
            continue
        # fuzzy contains with token set ratio as a proxy
        score = fuzz.partial_ratio(kw, text_l)
        if score >= 85:
            hits += 1
        else:
            # exact presence fallback
            if kw in text_l:
                hits += 1
    return hits / max(1, len([k for k in keywords if k.strip()]))


def keyword_search(conn: sqlite3.Connection, keywords: List[str], coverage_threshold: float = 0.9) -> pd.DataFrame:
    res = []
    cur = conn.execute("SELECT p.id, p.doc_id, p.page, p.para_idx, p.text FROM paragraphs p")
    for pid, did, page, pidx, text in tqdm(cur.fetchall(), desc="Keyword scan"):
        cov = keyword_coverage_score(text, keywords)
        if cov >= coverage_threshold:
            path = conn.execute("SELECT path FROM documents WHERE id=?", (did,)).fetchone()[0]
            res.append({
                "doc_path": path,
                "page": page,
                "para_idx": pidx,
                "coverage": round(cov * 100, 2),
                "text_preview": (text[:300] + ("…" if len(text) > 300 else ""))
            })
    return pd.DataFrame(res)


# ------------------------- Reporting -------------------------

def save_report(df: pd.DataFrame, label: str) -> Dict[str, str]:
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(OUT_DIR)
    base.mkdir(parents=True, exist_ok=True)
    excel_path = base / f"{label}_{ts}.xlsx"
    html_path = base / f"{label}_{ts}.html"
    if not df.empty:
        with pd.ExcelWriter(excel_path) as xw:
            df.to_excel(xw, index=False)
        df.to_html(html_path, index=False, render_links=True)
    return {"excel": str(excel_path), "html": str(html_path)}


# ------------------------- Streamlit UI -------------------------
st.set_page_config(page_title=APP_NAME, layout="wide")
st.title(APP_NAME)
st.caption("One‑to‑many PDF comparison • Folder‑wide near‑duplicate detection • Keyword coverage")

with st.sidebar:
    st.header("Settings")
    work_folder = Path(st.text_input("Folder containing PDFs", value=str(Path.cwd())))
    idx_dir = work_folder / INDEX_DIR_NAME
    lsh_thresh = st.slider("MinHash/LSH threshold (Jaccard)", 0.1, 0.95, 0.8, 0.05)
    cos_thresh = st.slider("Cosine similarity threshold", 0.1, 0.99, 0.9, 0.01)
    top_per_para = st.number_input("Top matches per paragraph", min_value=1, max_value=50, value=5)
    build_btn = st.button("Build/Update Index", type="primary")

    st.markdown("---")
    st.subheader("Modes")
    mode = st.radio("Choose mode", [
        "One → Many (compare a PDF against folder)",
        "Folder‑wide similarity discovery",
        "Keyword search with % coverage"
    ])

    st.markdown("---")
    st.caption("Reports are saved under ./rationalizer_out/")

# Build/Update index
if build_btn:
    st.write(":hammer_and_wrench: Indexing… This may take time for large folders. Safe to rerun.")
    updated, total, errors, db_path = index_folder(work_folder, idx_dir)
    st.success(f"Indexed {updated} / {total} PDFs. DB: {db_path}")
    if errors:
        with st.expander("Show indexing errors"):
            for p, e in errors:
                st.write(f"{p}: {e}")

# Ensure DB exists
db_path = (idx_dir / DB_NAME)
if not db_path.exists():
    st.info("No index found yet. Please click **Build/Update Index** in the sidebar.")
else:
    conn = db_connect(db_path)

    if mode == "One → Many (compare a PDF against folder)":
        st.subheader("Compare one PDF against the indexed folder")
        src_pdf = st.text_input("Source PDF (absolute path)")
        if st.button("Run one→many comparison"):
            if not src_pdf:
                st.warning("Please provide the source PDF path.")
            else:
                src_path = Path(src_pdf)
                if not src_path.exists():
                    st.error("Source PDF not found.")
                else:
                    with st.spinner("Computing matches…"):
                        df = one_to_many_similarity(conn, src_path, lsh_thresh, cos_thresh, int(top_per_para))
                    st.write(f"Found {len(df)} paragraph matches ≥ {cos_thresh}")
                    st.dataframe(df.head(500))
                    paths = save_report(df, label="one_to_many")
                    st.success(f"Reports saved: {paths['excel']}  |  {paths['html']}")

    elif mode == "Folder‑wide similarity discovery":
        st.subheader("Find similar paragraphs across the whole folder")
        limit_pairs = st.number_input("Max results (safety cap)", min_value=1000, max_value=2000000, value=300000, step=1000)
        if st.button("Run folder‑wide scan"):
            with st.spinner("Scanning with LSH candidates + cosine ranking…"):
                df = folder_wide_similarity(conn, lsh_thresh, cos_thresh, int(limit_pairs))
            st.write(f"Found {len(df)} paragraph pairs ≥ {cos_thresh}")
            st.dataframe(df.head(500))
            paths = save_report(df, label="folder_similarity")
            st.success(f"Reports saved: {paths['excel']}  |  {paths['html']}")

    else:  # Keyword search
        st.subheader("Keyword search with coverage % per paragraph")
        kws = st.text_area("Keywords (comma‑separated)", placeholder="policy, premium, barcode, GSTIN, …")
        cov = st.slider("Coverage threshold (%)", 0, 100, 90, 1)
        if st.button("Run keyword search"):
            keywords = [k.strip() for k in kws.split(",") if k.strip()]
            with st.spinner("Scanning paragraphs for keyword coverage…"):
                df = keyword_search(conn, keywords, coverage_threshold=cov/100.0)
            st.write(f"Found {len(df)} paragraphs with ≥ {cov}% coverage")
            st.dataframe(df.head(500))
            paths = save_report(df, label="keyword_search")
            st.success(f"Reports saved: {paths['excel']}  |  {paths['html']}")

    conn.close()

st.markdown("""
---
**Tips for Extreme/Dockumaker outputs**
- If paragraph breaks are unusual, adjust the extractor to split on layout blocks via `page.get_text("blocks")`.
- For barcode regions, consider a second pass with `page.get_text("xml")` or `page.get_text("rawdict")` to isolate numeric runs, then add a custom matcher.
- Font/color diffs are layout features; PyMuPDF `get_text("dict")` exposes spans with font info. You can extend the index to store span metadata per paragraph and include it in similarity scoring.
""")
