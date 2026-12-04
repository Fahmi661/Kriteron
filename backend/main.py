"""
Kriteron (Cursor for Scientific Integrity)
Local Offline Neuro-Symbolic Audit Server.
FastAPI backend running at 127.0.0.1:8000.
100% Offline, Zero-PII, Zero-AGPL.
"""

import os
import sys

# Force 100% Offline mode for Hugging Face and ML libraries
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import json
import re
import time
import shutil
import tempfile
import argparse
import hashlib
import threading
import asyncio
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel

# Add workspace root to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.layer1_perception.pdf_reader import FastPdfReader
from backend.layer2_core.cell_linker import CellLinker
from backend.layer2_core.stat_solvers import (
    StatcheckSolver,
    GuardedGrimSolver,
    GrimmerSolver,
    DebitSolver,
    ConfusionMatrixAndSumAuditor
)
from backend.layer3_export.pii_redactor import PiiRedactor
from backend.layer3_export.revision_builder import RevisionBuilder

app = FastAPI(
    title="Kriteron Engine API",
    description="Offline Neuro-Symbolic Proof Engine for Scientific Table & Text Consistency",
    version="1.0.0"
)

# CORS middleware for local operations (hardened for local security)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


class NoCacheStaticFiles(StaticFiles):
    """Overrides file_response to strictly enforce fresh assets without browser caching."""
    def file_response(self, *args, **kwargs) -> Response:
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"
        return resp


# Ensure static directories exist before mounting (prevents fresh-clone startup crash)
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
STATIC_PAGES_DIR = os.path.join(BASE_DIR, "data", "rendered_pages")
PRESETS_DIR = os.path.join(BASE_DIR, "data", "presets")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_PAGES_DIR, exist_ok=True)
os.makedirs(PRESETS_DIR, exist_ok=True)

app.mount("/static/pages", StaticFiles(directory=STATIC_PAGES_DIR), name="static_pages")
app.mount("/static/presets", StaticFiles(directory=PRESETS_DIR), name="static_presets")

# Frontend directory mount with NoCacheStaticFiles
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/app", NoCacheStaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


linker_engine = CellLinker()
latest_audit_cache = None

audit_cancel_event = threading.Event()
_audit_state_lock = threading.Lock()

MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50 MB
CHUNK_SIZE = 64 * 1024  # 64 KB

audit_progress_state = {
    "step_index": 1,
    "step_name": "Siap",
    "detail_text": "Menunggu dokumen...",
    "percent": 0,
    "current_page": 0,
    "total_pages": 1,
    "current_claim": 0,
    "total_claims": 0,
    "elapsed_seconds": 0.0,
    "last_updated_ts": time.time(),
    "is_running": False,
    "cancelled": False
}


class TableBboxNorm(BaseModel):
    page: int
    x0: float
    y0: float
    x1: float
    y1: float


class FindingContractItem(BaseModel):
    finding_id: str
    verdict: str
    severity: str
    table_ref: str
    row_category: str
    stat_column: str
    claim_value_display: str
    table_value_display: str
    highlighted_clause: str
    human_explanation: str
    stack_trace_path: str
    socratic_hints: List[str]
    table_bbox_norm: Optional[TableBboxNorm] = None
    page_width_pt: Optional[float] = None
    page_height_pt: Optional[float] = None
    render_scale: Optional[float] = None
    claim_rects: Optional[List[List[float]]] = None
    cell_page: Optional[int] = None
    cell_page_width_pt: Optional[float] = None
    cell_page_height_pt: Optional[float] = None
    cell_rect: Optional[List[float]] = None
    claim_source: Optional[Dict[str, Any]] = None
    table_evidence: Optional[Dict[str, Any]] = None
    diff_details: Optional[Dict[str, Any]] = None
    math_and_logic_trace: Optional[Dict[str, Any]] = None
    pedagogical_prompt: Optional[Dict[str, Any]] = None


class AuditResponse(BaseModel):
    status: str
    engine_version: str = "v3.5-grounded"
    elapsed_seconds: float
    readiness_score: float
    skipped_count: int
    pattern_summary: Dict[str, Any]
    document_sha256: str
    data: Dict[str, Any]


class WhatIfRequest(BaseModel):
    finding_type: Optional[str] = None
    test_type: Optional[str] = "t"
    stat_val: Optional[float] = None
    df1: Optional[float] = None
    df2: Optional[float] = None
    p_reported: Optional[float] = None
    context_text: str = ""
    mean_val: Optional[float] = None
    n_sample: Optional[int] = None
    k_items: int = 1
    polarity: Optional[int] = None
    other_vals: Optional[List[float]] = None


class ExportReceiptRequest(BaseModel):
    proof_bundle: Dict[str, Any]
    redact_pii: bool = True


@app.get("/")
def read_root():
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Kriteron Scientific Integrity Engine is running offline.", "docs": "/docs"}


@app.get("/kriteron_demo.gif")
@app.get("/LOCUS_demo.gif")
def get_demo_gif():
    for candidate in ("kriteron_demo.gif", "LOCUS_demo.gif"):
        gif_path = os.path.join(FRONTEND_DIR, candidate)
        if os.path.exists(gif_path):
            return FileResponse(gif_path, media_type="image/gif")
        root_gif = os.path.join(BASE_DIR, candidate)
        if os.path.exists(root_gif):
            return FileResponse(root_gif, media_type="image/gif")
    raise HTTPException(status_code=404, detail="File not found")


@app.get("/api/v1/latest-audit")
@app.get("/api/latest-audit")
def get_latest_audit():
    global latest_audit_cache
    with _audit_state_lock:
        if latest_audit_cache and latest_audit_cache.get("bundle"):
            resp = latest_audit_cache.get("response") or {}
            return {
                "status": "success",
                "engine_version": "v3.5-grounded",
                "elapsed_seconds": resp.get("elapsed_seconds", 1.2),
                "readiness_score": resp.get("readiness_score", 95.0),
                "skipped_count": resp.get("skipped_count", 0),
                "pattern_summary": resp.get("pattern_summary", {}),
                "document_sha256": resp.get("document_sha256", ""),
                "data": latest_audit_cache["bundle"],
                "filename": latest_audit_cache.get("filename", "BAB 4.pdf")
            }

    real_file = os.path.join(BASE_DIR, "data", "latest_real_audit.json")
    if os.path.exists(real_file):
        try:
            with open(real_file, "r", encoding="utf-8") as f:
                d = json.load(f)
                with _audit_state_lock:
                    latest_audit_cache = d
                resp = d.get("response") or {}
                return {
                    "status": "success",
                    "engine_version": "v3.5-grounded",
                    "elapsed_seconds": resp.get("elapsed_seconds", 1.2),
                    "readiness_score": resp.get("readiness_score", 95.0),
                    "skipped_count": resp.get("skipped_count", 0),
                    "pattern_summary": resp.get("pattern_summary", {}),
                    "document_sha256": resp.get("document_sha256", ""),
                    "data": d.get("bundle"),
                    "filename": d.get("filename", "BAB 4.pdf")
                }
        except Exception:
            pass

    return {"status": "empty"}


@app.get("/api/v1/presets")
def get_presets():
    """
    Returns 3 instant Golden Presets with their precomputed ProofBundles for stage demo (<50 ms).
    """
    presets_file = os.path.join(PRESETS_DIR, "presets_precomputed.json")
    if os.path.exists(presets_file):
        with open(presets_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {"status": "success", "presets": data}
    return {"status": "error", "message": "Presets not found. Run generate_presets.py first."}


@app.get("/api/v1/audit/progress")
@app.get("/api/audit/progress")
def get_audit_progress():
    """Returns real-time server-side progress of ongoing PDF audit."""
    with _audit_state_lock:
        return {"status": "success", "progress": dict(audit_progress_state)}


@app.post("/api/v1/audit/cancel")
@app.post("/api/audit/cancel")
def cancel_audit():
    """Cancels an ongoing PDF audit in realtime."""
    global audit_cancel_event, audit_progress_state
    with _audit_state_lock:
        audit_cancel_event.set()
        audit_progress_state.update({
            "is_running": False,
            "cancelled": True,
            "detail_text": "Audit dibatalkan oleh pengguna",
            "last_updated_ts": time.time()
        })
    return {"status": "cancelled", "cancelled": True, "message": "Audit cancellation requested"}


def _update_audit_progress(
    step_index: int = 1,
    step_name: str = "Deteksi tabel",
    detail_text: Optional[str] = None,
    percent: float = 5.0,
    current_page: int = 0,
    total_pages: int = 1,
    current_claim: int = 0,
    total_claims: int = 0,
    elapsed_seconds: float = 0.0,
    is_running: bool = True,
    cancelled: bool = False
) -> None:
    with _audit_state_lock:
        audit_progress_state.update({
            "step_index": step_index,
            "step_name": step_name,
            "detail_text": detail_text or f"{step_name} (Halaman {current_page}/{total_pages})",
            "percent": percent,
            "current_page": current_page,
            "total_pages": total_pages,
            "current_claim": current_claim,
            "total_claims": total_claims,
            "elapsed_seconds": elapsed_seconds,
            "last_updated_ts": time.time(),
            "is_running": is_running,
            "cancelled": cancelled
        })


async def _execute_audit(file: UploadFile) -> Dict[str, Any]:
    global latest_audit_cache, audit_progress_state, audit_cancel_event
    start_time = time.perf_counter()
    raw_name = file.filename or "uploaded.pdf"
    filename = os.path.basename(raw_name) or "uploaded.pdf"
    unique_id = f"DOC-{int(time.time() * 1000)}"
    doc_upload_dir = os.path.join(STATIC_PAGES_DIR, unique_id)

    # Guard against concurrent audit race conditions
    with _audit_state_lock:
        if audit_progress_state.get("is_running"):
            raise HTTPException(
                status_code=409,
                detail="Audit lain sedang berjalan. Tunggu hingga selesai atau batalkan terlebih dahulu."
            )
        audit_cancel_event.clear()
        audit_progress_state.update({
            "step_index": 1,
            "step_name": "Deteksi tabel",
            "detail_text": f"Mempersiapkan dokumen {filename}...",
            "percent": 5,
            "current_page": 0,
            "total_pages": 1,
            "current_claim": 0,
            "total_claims": 0,
            "elapsed_seconds": 0.0,
            "last_updated_ts": time.time(),
            "is_running": True,
            "cancelled": False
        })

    # Save PDF strictly with unique_id.pdf to prevent path traversal
    pdf_temp_path = os.path.join(UPLOAD_DIR, f"{unique_id}.pdf")
    hasher = hashlib.sha256()
    total_bytes = 0
    first_chunk = True
    audit_succeeded = False

    try:
        try:
            with open(pdf_temp_path, "wb") as f:
                while True:
                    chunk = await file.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="Ukuran berkas melebihi batas maksimum 50 MB"
                        )
                    if first_chunk:
                        if not chunk.startswith(b"%PDF-"):
                            raise HTTPException(
                                status_code=400,
                                detail="Berkas bukan format PDF yang valid (magic bytes tidak sesuai)"
                            )
                        first_chunk = False
                    f.write(chunk)
                    hasher.update(chunk)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Gagal menyimpan berkas PDF sementara: {str(e)}")

        if total_bytes == 0 or first_chunk:
            raise HTTPException(
                status_code=400,
                detail="Berkas kosong atau bukan format PDF yang valid"
            )

        doc_sha256 = hasher.hexdigest()

        # Create rendered page output directory only after PDF validation passes
        os.makedirs(doc_upload_dir, exist_ok=True)

        def progress_hook(
            current_page: int,
            total_pages: int,
            step_name: str = "Solver deterministik",
            pct: Optional[int] = None,
            detail_text: Optional[str] = None,
            step_index: Optional[int] = None,
            current_claim: int = 0,
            total_claims: int = 0
        ):
            elapsed = round(time.perf_counter() - start_time, 2)
            calc_pct = pct if pct is not None else int(min(95, 20 + (current_page / max(total_pages, 1)) * 75))
            if step_index is None:
                step_index = 5 if "deterministik" in step_name.lower() else (2 if "ekstrak" in step_name.lower() else 1)
            with _audit_state_lock:
                audit_progress_state.update({
                    "step_index": step_index,
                    "step_name": step_name,
                    "detail_text": detail_text or f"{step_name} (Halaman {current_page}/{total_pages})",
                    "percent": calc_pct,
                    "current_page": current_page,
                    "total_pages": total_pages,
                    "current_claim": current_claim,
                    "total_claims": total_claims,
                    "elapsed_seconds": elapsed,
                    "last_updated_ts": time.time(),
                    "is_running": True,
                    "cancelled": False
                })

        # Layer 1 Perception (Worker Thread via asyncio.to_thread)
        with _audit_state_lock:
            audit_progress_state.update({
                "step_index": 1,
                "step_name": "Deteksi tabel",
                "detail_text": "Merender halaman & memindai tabel...",
                "percent": 10
            })
        doc_graph = await asyncio.to_thread(
            FastPdfReader.process_pdf,
            pdf_temp_path,
            output_images_dir=doc_upload_dir,
            progress_callback=progress_hook,
            cancel_event=audit_cancel_event
        )

        if audit_cancel_event.is_set() or doc_graph.get("cancelled"):
            with _audit_state_lock:
                audit_progress_state.update({
                    "is_running": False,
                    "cancelled": True,
                    "detail_text": "Audit dibatalkan oleh pengguna"
                })
            raise HTTPException(status_code=499, detail="Audit dibatalkan oleh pengguna")

        doc_graph["document_id"] = unique_id

        # Layer 2 Core Neuro-Symbolic Audit (Worker Thread via asyncio.to_thread)
        with _audit_state_lock:
            audit_progress_state.update({
                "step_index": 5,
                "step_name": "Solver deterministik",
                "detail_text": "Mengevaluasi solver deterministik...",
                "percent": 50
            })
        bundle = await asyncio.to_thread(
            linker_engine.audit_document,
            doc_graph,
            progress_callback=progress_hook,
            cancel_event=audit_cancel_event
        )

        if audit_cancel_event.is_set():
            with _audit_state_lock:
                audit_progress_state.update({
                    "is_running": False,
                    "cancelled": True,
                    "detail_text": "Audit dibatalkan oleh pengguna"
                })
            raise HTTPException(status_code=499, detail="Audit dibatalkan oleh pengguna")

        elapsed_sec = round(time.perf_counter() - start_time, 3)
        bundle["processing_time_ms"] = round(elapsed_sec * 1000.0, 2)
        bundle["document_sha256"] = doc_sha256

        findings = bundle.get("findings", [])
        skipped_count = bundle.get("summary_counts", {}).get("skip_nei_count", 0)

        # Pattern summary & readiness score
        VERDICT_HUMAN_LABELS = {
            "DIRECT_CELL_CONTRADICTION": "Inkonsistensi Nilai Sel",
            "VALUE_MISMATCH": "Inkonsistensi Nilai Sel",
            "QUAD_TUPLE_VALUE_MISMATCH": "Inkonsistensi Nilai Sel",
            "COLUMN_SWAP_ERROR": "Salah Baca Kolom Tabel",
            "ROW_SUM_MISMATCH": "Ketidakcocokan Jumlah Sampel",
            "TABLE_REFERENCE_TYPO": "Salah Nomor Rujukan Tabel",
            "UNSUPPORTED_SUPERLATIVE": "Klaim Superlatif Tanpa Bukti",
            "CONFUSION_MATRIX_SUM_MISMATCH": "Ketidakcocokan Jumlah Matriks",
            "WARN_TRUNCATION_ROUNDING": "Pemotongan Desimal Tanpa Pembulatan",
            "WARN_ROUNDING": "Variasi Pembulatan Desimal",
            "DECISION_FLIP": "Pembalik Keputusan Signifikansi",
            "DECISION_FLIP_ERROR": "Pembalik Keputusan Signifikansi",
            "POLARITY_INVERSION_ERROR": "Inversi Polaritas Metrik",
            "PREREQUISITE_LOGIC_INVERSION": "Logika Uji Normalitas Terbalik",
            "INLINE_FORMULA_NARRATIVE_CONTRADICTION": "Inkonsistensi Nilai Rumus",
            "GRIM_INCONSISTENCY": "Inkonsistensi Rata-Rata (GRIM)",
            "SPRITE_INCONSISTENCY": "Inkonsistensi Varians (SPRITE)",
            "MANUAL_REVIEW_NEEDED": "Perlu Verifikasi Manual",
        }

        anomaly_findings = [f for f in findings if f.get("verdict") != "PASS_EXACT_MATCH"]
        pattern_counts: Dict[str, int] = {}
        for f in anomaly_findings:
            v = f.get("verdict", "OTHER")
            pattern_counts[v] = pattern_counts.get(v, 0) + 1

        if pattern_counts:
            dominant_raw = max(pattern_counts.items(), key=lambda x: x[1])[0]
            dominant_label = VERDICT_HUMAN_LABELS.get(dominant_raw, dominant_raw)
        else:
            dominant_raw = "NONE"
            dominant_label = "Bebas Inkonsistensi (Konsisten)"

        pattern_summary = {
            "total_anomalies": len(anomaly_findings),
            "counts_by_verdict": pattern_counts,
            "dominant_pattern_code": dominant_raw,
            "dominant_pattern": dominant_label,
            "dominant_pattern_label": dominant_label
        }

        readiness_score = max(15.0, round(100.0 - (len(anomaly_findings) * 8.5), 1)) if anomaly_findings else 100.0

        with _audit_state_lock:
            audit_progress_state.update({
                "step_index": 6,
                "step_name": "Sintesis bukti",
                "detail_text": "Audit selesai",
                "percent": 100,
                "elapsed_seconds": elapsed_sec,
                "is_running": False,
                "cancelled": False
            })

        response_payload = {
            "status": "success",
            "engine_version": "v3.5-grounded",
            "elapsed_seconds": elapsed_sec,
            "readiness_score": readiness_score,
            "skipped_count": skipped_count,
            "pattern_summary": pattern_summary,
            "document_sha256": doc_sha256,
            "data": bundle
        }

        with _audit_state_lock:
            latest_audit_cache = {"bundle": bundle, "filename": filename, "response": response_payload}

        real_file = os.path.join(BASE_DIR, "data", "latest_real_audit.json")
        try:
            with open(real_file, "w", encoding="utf-8") as f:
                json.dump({"bundle": bundle, "filename": filename, "response": response_payload}, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

        audit_succeeded = True
        return response_payload
    except HTTPException:
        with _audit_state_lock:
            audit_progress_state["is_running"] = False
        raise
    except Exception as e:
        with _audit_state_lock:
            audit_progress_state["is_running"] = False
        raise HTTPException(status_code=500, detail=f"Gagal melakukan audit PDF: {str(e)}")
    finally:
        if os.path.exists(pdf_temp_path):
            try:
                os.remove(pdf_temp_path)
            except Exception:
                pass
        if not audit_succeeded and os.path.exists(doc_upload_dir):
            try:
                shutil.rmtree(doc_upload_dir, ignore_errors=True)
            except Exception:
                pass


@app.post("/api/v1/audit", response_model=AuditResponse)
async def audit_pdf_v1(file: UploadFile = File(...)):
    """Uploads PDF and executes authoritative v3.5-grounded audit (v1 route)."""
    return await _execute_audit(file)


@app.post("/api/audit", response_model=AuditResponse)
async def audit_pdf_root(file: UploadFile = File(...)):
    """Uploads PDF and executes authoritative v3.5-grounded audit (root API route)."""
    return await _execute_audit(file)


@app.post("/api/v1/what-if")
def calculate_what_if(req: WhatIfRequest):
    """
    Live What-If Cell Stepper: recalculates p-values, polarities, or GRIM feasibility
    in <5 ms when the user steps a cell value by ±0.01.
    """
    t0 = time.perf_counter()

    # Branch 1: Polarity Inversion What-If (e.g. RMSE, MAE, Error metrics)
    if req.finding_type == "POLARITY_INVERSION" or (req.polarity is not None and req.other_vals):
        val = req.stat_val if req.stat_val is not None else 0.92
        others = req.other_vals or [0.41, 0.57]
        is_lower_better = (req.polarity == -1)

        if is_lower_better:
            is_best = val < min(others)
            best_other = min(others)
        else:
            is_best = val > max(others)
            best_other = max(others)

        if is_best:
            verdict = "PASS"
            status_text = f"Klaim Benar: Nilai {val:.2f} adalah yang terbaik dibandingkan model lain ({', '.join(f'{x:.2f}' for x in others)})"
        else:
            verdict = "POLARITY_INVERSION_ERROR"
            status_text = f"Inkonsisten: Nilai {val:.2f} kalah unggul dibandingkan model lain (terbaik: {best_other:.2f})"

        res = {
            "verdict": verdict,
            "status_text": status_text,
            "current_val": val,
            "is_best": is_best
        }

    # Branch 2: Normality or Prerequisite Inversion What-If
    elif req.finding_type == "PREREQUISITE_INVERSION" or req.test_type == "normality":
        val = req.stat_val if req.stat_val is not None else 0.018
        if val >= 0.05:
            verdict = "PASS"
            status_text = f"Klaim Terbukti: Nilai Sig. ({val:.3f}) >= 0,05 (distribusi normal terpenuhi)"
        else:
            verdict = "PREREQUISITE_INVERSION_ERROR"
            status_text = f"Inkonsisten: Nilai Sig. ({val:.3f}) < 0,05 (distribusi TIDAK normal)"

        res = {
            "verdict": verdict,
            "status_text": status_text,
            "current_val": val,
            "p_val": val
        }

    # Branch 3: GRIM / Integer Arithmetic What-If
    elif req.mean_val is not None and req.n_sample is not None:
        res = GuardedGrimSolver.solve(
            mean_val=req.mean_val,
            n_sample=req.n_sample,
            k_items=req.k_items,
            mean_str=str(req.mean_val)
        )

    # Branch 4: Statcheck Continuous p-value Recalculation
    else:
        stat_v = req.stat_val if req.stat_val is not None else 2.41
        df_1 = req.df1 if req.df1 is not None else 58.0
        p_rep = req.p_reported if req.p_reported is not None else 0.002
        res = StatcheckSolver.solve(
            test_type=req.test_type or "t",
            stat_val=stat_v,
            df1=df_1,
            df2=req.df2,
            p_reported=p_rep,
            stat_str=str(stat_v),
            context_text=req.context_text
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res["latency_ms"] = round(elapsed_ms, 3)
    return {"status": "success", "result": res}


@app.post("/api/v1/export-receipt")
def export_receipt(req: ExportReceiptRequest):
    """
    Generates a Zero-PII Numerical Consistency Receipt with SHA-256 verification hash.
    """
    receipt = PiiRedactor.generate_consistency_receipt(req.proof_bundle)
    return {"status": "success", "receipt": receipt}




class ExportPdfRequest(BaseModel):
    zero_pii: bool = True
    include_solvers: bool = True
    include_recalc: bool = False


class VerifyReceiptRequest(BaseModel):
    receipt: Dict[str, Any]
    pdf_sha256: Optional[str] = None


# =====================================================================
# KRITERON CRYPTOGRAPHIC SIGNING ENGINE (Ed25519 + SHA-256, 100% Offline)
# =====================================================================
KEYS_DIR = os.path.join(BASE_DIR, "data", "keys")
_ED25519_PRIV_PATH = os.path.join(KEYS_DIR, "kriteron_ed25519.pem")
_ED25519_PUB_PATH = os.path.join(KEYS_DIR, "kriteron_ed25519.pub")
_key_lock = threading.Lock()
_cached_signing_ctx: Optional[Dict[str, Any]] = None


def _get_or_create_signing_key() -> Dict[str, Any]:
    """Load or generate a persistent local Ed25519 institutional keypair (falls back to HMAC-SHA256 only if cryptography is unavailable)."""
    global _cached_signing_ctx
    with _key_lock:
        if _cached_signing_ctx is not None:
            return _cached_signing_ctx
        os.makedirs(KEYS_DIR, exist_ok=True)
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            from cryptography.hazmat.primitives import serialization

            if os.path.exists(_ED25519_PRIV_PATH):
                with open(_ED25519_PRIV_PATH, "rb") as f:
                    priv = serialization.load_pem_private_key(f.read(), password=None)
            else:
                priv = Ed25519PrivateKey.generate()
                priv_pem = priv.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.PKCS8,
                    encryption_algorithm=serialization.NoEncryption(),
                )
                with open(_ED25519_PRIV_PATH, "wb") as f:
                    f.write(priv_pem)
                pub_pem = priv.public_key().public_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PublicFormat.SubjectPublicKeyInfo,
                )
                with open(_ED25519_PUB_PATH, "wb") as f:
                    f.write(pub_pem)

            pub = priv.public_key()
            pub_raw = pub.public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            )
            pub_hex = pub_raw.hex()
            pub_fp = hashlib.sha256(pub_raw).hexdigest()[:16].upper()
            _cached_signing_ctx = {
                "algorithm": "Ed25519 + SHA-256",
                "priv": priv,
                "pub": pub,
                "pub_hex": pub_hex,
                "pub_fp": pub_fp,
            }
            return _cached_signing_ctx
        except Exception:
            import hmac
            secret_path = os.path.join(KEYS_DIR, "kriteron_hmac.key")
            if os.path.exists(secret_path):
                with open(secret_path, "rb") as f:
                    secret = f.read()
            else:
                secret = os.urandom(32)
                with open(secret_path, "wb") as f:
                    f.write(secret)
            pub_fp = hashlib.sha256(secret).hexdigest()[:16].upper()
            _cached_signing_ctx = {
                "algorithm": "HMAC-SHA256 (Fallback)",
                "secret": secret,
                "pub_hex": hashlib.sha256(secret).hexdigest(),
                "pub_fp": pub_fp,
            }
            return _cached_signing_ctx


def _canonical_json_bytes(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _classify_finding_status(f: Dict[str, Any]) -> str:
    verdict = str(f.get("verdict") or "").upper()
    sev = str(f.get("severity") or "").upper()
    if verdict.startswith("PASS") or sev == "LOW":
        return "SESUAI"
    if "WARN" in verdict or "ROUND" in verdict or sev == "MEDIUM":
        return "PERINGATAN"
    return "FATAL"


def _build_signed_receipt(audit_payload: Dict[str, Any], zero_pii: bool = True) -> Dict[str, Any]:
    """Create a canonical, Ed25519-signed tamper-evident audit receipt."""
    bundle = audit_payload.get("data") or audit_payload.get("bundle") or {}
    findings = bundle.get("findings") or []
    summary = bundle.get("summary_counts") or {}
    filename = audit_payload.get("filename") or bundle.get("document_id") or "dokumen_audit.pdf"
    doc_sha256 = (
        audit_payload.get("document_sha256")
        or bundle.get("document_sha256")
        or hashlib.sha256(str(filename).encode("utf-8")).hexdigest()
    )

    fatal_n = sum(1 for f in findings if _classify_finding_status(f) == "FATAL")
    warn_n = sum(1 for f in findings if _classify_finding_status(f) == "PERINGATAN")
    pass_n = sum(1 for f in findings if _classify_finding_status(f) == "SESUAI")
    total_claims = int(summary.get("total_claims_checked") or len(findings))
    total_review = (
        int(summary["contradiction_or_flip_count"]) + int(summary.get("warn_rounding_count", 0))
        if summary.get("contradiction_or_flip_count") is not None
        else (fatal_n + warn_n)
    )
    total_pass = int(summary["pass_count"]) if summary.get("pass_count") is not None else pass_n

    # Bind exact findings verdicts into a deterministic digest so editing even 1 finding invalidates the signature
    findings_fingerprint_items = [
        {
            "id": f.get("finding_id", ""),
            "verdict": f.get("verdict", ""),
            "claim": f.get("claim_value_display", ""),
            "table": f.get("table_value_display", ""),
        }
        for f in findings
    ]
    findings_digest = hashlib.sha256(_canonical_json_bytes({"items": findings_fingerprint_items})).hexdigest()

    cert_id = f"KRT-{time.strftime('%Y')}-{doc_sha256[:8].upper()}"
    signed_payload = {
        "certificate_id": cert_id,
        "engine_version": audit_payload.get("engine_version", "v3.5-grounded"),
        "issued_at": time.strftime("%Y-%m-%dT%H:%M:%S+07:00"),
        "document_name": "[DISAMARKAN · ZERO-PII]" if zero_pii else filename,
        "document_sha256": doc_sha256,
        "zero_pii": bool(zero_pii),
        "total_claims_checked": total_claims,
        "review_count": total_review,
        "fatal_count": fatal_n,
        "warning_count": warn_n,
        "consistent_count": total_pass,
        "findings_digest": findings_digest,
    }

    ctx = _get_or_create_signing_key()
    msg_bytes = _canonical_json_bytes(signed_payload)
    if "priv" in ctx:
        sig_hex = ctx["priv"].sign(msg_bytes).hex()
    else:
        import hmac
        sig_hex = hmac.new(ctx["secret"], msg_bytes, hashlib.sha256).hexdigest()

    return {
        "schema": "kriteron.signed-receipt.v1",
        "algorithm": ctx["algorithm"],
        "certificate_id": cert_id,
        "public_key_hex": ctx["pub_hex"],
        "public_key_fingerprint": ctx["pub_fp"],
        "payload": signed_payload,
        "signature_hex": sig_hex,
    }


def _verify_signed_receipt(receipt: Dict[str, Any], pdf_sha256: Optional[str] = None) -> Dict[str, Any]:
    """Cryptographically verify an Ed25519-signed receipt and optional PDF SHA-256 match."""
    payload = receipt.get("payload")
    sig_hex = str(receipt.get("signature_hex") or "").strip()
    if not isinstance(payload, dict) or not sig_hex:
        return {
            "valid": False,
            "signature_valid": False,
            "document_match": None,
            "status_code": "FORMAT_TIDAK_VALID",
            "message": "Struktur berkas receipt tidak lengkap (payload atau tanda tangan kosong).",
        }

    ctx = _get_or_create_signing_key()
    msg_bytes = _canonical_json_bytes(payload)
    sig_valid = False
    try:
        if "pub" in ctx:
            ctx["pub"].verify(bytes.fromhex(sig_hex), msg_bytes)
            sig_valid = True
        else:
            import hmac
            expected = hmac.new(ctx["secret"], msg_bytes, hashlib.sha256).hexdigest()
            sig_valid = hmac.compare_digest(expected, sig_hex)
    except Exception:
        sig_valid = False

    doc_match = None
    if pdf_sha256:
        expected_doc_hash = str(payload.get("document_sha256") or "").lower().strip()
        doc_match = bool(expected_doc_hash) and (pdf_sha256.lower().strip() == expected_doc_hash)

    if not sig_valid:
        return {
            "valid": False,
            "signature_valid": False,
            "document_match": doc_match,
            "status_code": "TANDA_TANGAN_TIDAK_VALID",
            "message": "DITOLAK: Tanda tangan kriptografis Ed25519 tidak cocok. Isi sertifikat telah dimodifikasi atau bukan diterbitkan oleh mesin Kriteron ini.",
        }
    if doc_match is False:
        return {
            "valid": False,
            "signature_valid": True,
            "document_match": False,
            "status_code": "DOKUMEN_PDF_BERBEDA",
            "message": "Tanda tangan receipt valid, tetapi berkas PDF yang diunggah berbeda atau telah diubah sejak audit dilakukan.",
        }
    return {
        "valid": True,
        "signature_valid": True,
        "document_match": doc_match,
        "status_code": "OTENTIK",
        "certificate_id": payload.get("certificate_id", ""),
        "public_key_fingerprint": ctx["pub_fp"],
        "message": (
            "OTENTIK: Tanda tangan Ed25519 valid dan berkas PDF cocok 100% bit-per-bit."
            if doc_match is True
            else "OTENTIK: Tanda tangan kriptografis Ed25519 valid dan isi laporan belum pernah dimodifikasi."
        ),
    }


@app.get("/api/v1/signed-receipt")
@app.get("/api/signed-receipt")
def get_signed_receipt(zero_pii: bool = True):
    latest = get_latest_audit()
    if not latest or latest.get("status") == "empty":
        raise HTTPException(status_code=404, detail="Belum ada hasil audit untuk ditandatangani.")
    return {"status": "success", "receipt": _build_signed_receipt(latest, zero_pii=zero_pii)}


@app.post("/api/v1/verify-receipt")
@app.post("/api/verify-receipt")
def verify_receipt_endpoint(req: VerifyReceiptRequest):
    result = _verify_signed_receipt(req.receipt, pdf_sha256=req.pdf_sha256)
    return {"status": "success", "verification": result}


def _pdf_escape(text: str) -> str:
    """Escape text for PDF Type1 Helvetica/Courier strings (Latin-1 safe)."""
    s = str(text or "")
    for a, b in [("—", "-"), ("–", "-"), ("−", "-"), ("·", "|"), ("•", "*"), ("✓", "OK"), ("≥", ">="), ("≤", "<="), ("≠", "!="), ("“", '"'), ("”", '"'), ("’", "'"), ("‘", "'")]:
        s = s.replace(a, b)
    s = s.encode("latin-1", "replace").decode("latin-1")
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_text(text: str, max_chars: int) -> List[str]:
    words = str(text or "").split()
    if not words:
        return [""]
    lines: List[str] = []
    cur = words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= max_chars:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _build_kriteron_certificate_pdf(
    audit_payload: Dict[str, Any],
    zero_pii: bool = True,
    include_solvers: bool = True,
    include_recalc: bool = False,
) -> bytes:
    """
    Generate a real, standalone, printable A4 PDF certificate (100% offline, Zero-AGPL)
    embedded with an Ed25519 digital signature and SHA-256 document fingerprint.
    """
    bundle = audit_payload.get("data") or audit_payload.get("bundle") or {}
    findings = bundle.get("findings") or []
    summary = bundle.get("summary_counts") or {}
    filename = audit_payload.get("filename") or bundle.get("document_id") or "dokumen_audit.pdf"
    signed = _build_signed_receipt(audit_payload, zero_pii=zero_pii)
    sp = signed["payload"]
    sha256_hash = sp["document_sha256"]
    cert_id = signed["certificate_id"]
    sig_hex = signed["signature_hex"]
    pub_fp = signed["public_key_fingerprint"]
    algo_name = signed["algorithm"]

    elapsed_sec = audit_payload.get("elapsed_seconds")
    if elapsed_sec is None and bundle.get("processing_time_ms") is not None:
        elapsed_sec = float(bundle["processing_time_ms"]) / 1000.0
    elapsed_str = f"{float(elapsed_sec):.2f} dtk (Lokal CPU)" if elapsed_sec is not None else "Lokal CPU"

    page_images = bundle.get("page_images") or []
    page_count = len(page_images) if isinstance(page_images, list) and page_images else len(bundle.get("page_dimensions") or {})

    total_claims = sp["total_claims_checked"]
    total_review = sp["review_count"]
    fatal_n = sp["fatal_count"]
    total_pass = sp["consistent_count"]

    date_str = time.strftime("%d %b %Y, %H:%M WIB")
    author_str = "[Disamarkan - Zero-PII]" if zero_pii else "Sesuai metadata naskah"

    order_map = {"FATAL": 0, "PERINGATAN": 1, "SESUAI": 2}
    sorted_findings = sorted(findings, key=lambda x: order_map.get(_classify_finding_status(x), 3))

    pages_cmds: List[List[str]] = []
    cmds: List[str] = []
    y = 795.0

    def new_page(cont: bool = False):
        nonlocal cmds, y
        if cmds:
            pages_cmds.append(cmds)
        cmds = []
        y = 795.0
        cmds.append("0.07 0.07 0.07 rg")
        cmds.append(f"BT /F2 15 Tf 48 {y:.1f} Td ({_pdf_escape('KRITERON')}) Tj ET")
        cmds.append("0.35 0.35 0.35 rg")
        hdr_right = f"No. {cert_id} | Lanjutan Lampiran" if cont else f"Sertifikat Audit | No. {cert_id}"
        cmds.append(f"BT /F3 8.5 Tf 310 {y+2:.1f} Td ({_pdf_escape(hdr_right)}) Tj ET")
        y -= 10
        cmds.append("0.1 0.1 0.1 RG 1.0 w 48 " + f"{y:.1f} m 547 {y:.1f} l S")
        cmds.append("0.75 0.75 0.73 RG 0.4 w 48 " + f"{y-2.5:.1f} m 547 {y-2.5:.1f} l S")
        y -= 18

    new_page(cont=False)

    meta_lines = [
        (f"Berkas      : {filename}" + (f" ({page_count} hal.)" if page_count else ""), f"Waktu Audit : {elapsed_str}"),
        (f"Penulis     : {author_str}", f"Tanggal     : {date_str}"),
        (f"Kriptografi : {algo_name} (Key ID: {pub_fp})", f"Mode        : 100% Offline (0 byte keluar)"),
    ]
    cmds.append("0.1 0.1 0.1 rg")
    for left_t, right_t in meta_lines:
        cmds.append(f"BT /F3 8.5 Tf 48 {y:.1f} Td ({_pdf_escape(left_t[:54])}) Tj ET")
        cmds.append(f"BT /F3 8.5 Tf 340 {y:.1f} Td ({_pdf_escape(right_t[:38])}) Tj ET")
        y -= 14

    y -= 6
    box_y = y - 46
    cmds.append("0.97 0.97 0.96 rg 48 " + f"{box_y:.1f} 499 46 re f")
    cmds.append("0.82 0.82 0.80 RG 0.6 w 48 " + f"{box_y:.1f} 499 46 re S")
    cmds.append(f"214 {box_y:.1f} m 214 {box_y+46:.1f} l S 380 {box_y:.1f} m 380 {box_y+46:.1f} l S")

    kpis = [
        (48, 166, str(total_claims), "Total Klaim Diperiksa", "0.07 0.07 0.07"),
        (214, 166, str(total_review), f"Perlu Tinjauan ({fatal_n} Fatal)", "0.72 0.11 0.11"),
        (380, 167, str(total_pass), "Konsisten Sesuai Tabel", "0.08 0.50 0.24"),
    ]
    for bx, bw, val_s, lbl_s, col_rgb in kpis:
        cmds.append(f"{col_rgb} rg BT /F2 17 Tf {bx + 16:.1f} {box_y + 22:.1f} Td ({_pdf_escape(val_s)}) Tj ET")
        cmds.append(f"0.35 0.35 0.35 rg BT /F1 8.5 Tf {bx + 16:.1f} {box_y + 8:.1f} Td ({_pdf_escape(lbl_s)}) Tj ET")
    y = box_y - 22

    cmds.append("0.07 0.07 0.07 rg BT /F2 10.5 Tf 48 " + f"{y:.1f} Td ({_pdf_escape('Ringkasan Temuan Audit')}) Tj ET")
    y -= 16

    def draw_table_header():
        nonlocal y
        cmds.append("0.95 0.95 0.94 rg 48 " + f"{y-4:.1f} 499 17 re f")
        cmds.append("0.80 0.80 0.78 RG 0.5 w 48 " + f"{y-4:.1f} 499 17 re S")
        cmds.append("0.25 0.25 0.25 rg")
        cmds.append(f"BT /F2 8 Tf 54 {y+1:.1f} Td (Hal) Tj ET")
        cmds.append(f"BT /F2 8 Tf 82 {y+1:.1f} Td (Tabel) Tj ET")
        cmds.append(f"BT /F2 8 Tf 168 {y+1:.1f} Td (Ringkasan Temuan & Nilai) Tj ET")
        cmds.append(f"BT /F2 8 Tf 488 {y+1:.1f} Td (Status) Tj ET")
        y -= 18

    draw_table_header()

    if not sorted_findings:
        cmds.append("0.4 0.4 0.4 rg BT /F1 9 Tf 54 " + f"{y:.1f} Td (Belum ada temuan audit tersimpan.) Tj ET")
        y -= 18
    else:
        for f in sorted_findings[:40]:
            status = _classify_finding_status(f)
            page_no = (
                (f.get("claim_source") or {}).get("page")
                or f.get("cell_page")
                or (f.get("table_evidence") or {}).get("page")
                or "-"
            )
            tbl_raw = str(f.get("table_ref") or (f.get("table_evidence") or {}).get("table_id") or "-")
            tbl_clean = re.sub(r"\b(Tabel[\s_]+)+", "Tabel ", tbl_raw, flags=re.I).strip()
            m_tbl = re.search(r"Tabel\s+([0-9]+(?:[.\-][0-9A-Za-z]+)*|[IVX]+(?:\.[0-9]+)*)", tbl_clean, re.I)
            tbl_short = f"Tabel {m_tbl.group(1)}" if m_tbl else tbl_clean[:14]

            desc = str(f.get("human_explanation") or f.get("verdict") or "Temuan numerik")
            if include_recalc:
                trace = f.get("math_and_logic_trace") or {}
                op = trace.get("operation") or ""
                if op:
                    desc = f"{desc} [{op}]"
            wrapped = _wrap_text(desc, 62)[:2]
            row_h = max(18, len(wrapped) * 11 + 7)

            if y - row_h < 155:
                new_page(cont=True)
                draw_table_header()

            cmds.append("0.88 0.88 0.86 RG 0.4 w 48 " + f"{y - row_h + 12:.1f} m 547 {y - row_h + 12:.1f} l S")
            cmds.append("0.30 0.30 0.30 rg")
            cmds.append(f"BT /F3 8 Tf 54 {y:.1f} Td ({_pdf_escape(str(page_no))}) Tj ET")
            cmds.append(f"BT /F3 8 Tf 82 {y:.1f} Td ({_pdf_escape(tbl_short[:15])}) Tj ET")
            cmds.append("0.10 0.10 0.10 rg")
            for li, line_txt in enumerate(wrapped):
                cmds.append(f"BT /F1 8 Tf 168 {y - li*10.5:.1f} Td ({_pdf_escape(line_txt)}) Tj ET")

            st_col = "0.72 0.11 0.11" if status == "FATAL" else ("0.71 0.33 0.04" if status == "PERINGATAN" else "0.08 0.50 0.24")
            cmds.append(f"{st_col} rg BT /F2 8 Tf 488 {y:.1f} Td ({_pdf_escape(status)}) Tj ET")
            y -= row_h

    if y < 165:
        new_page(cont=True)

    y -= 10
    if include_solvers:
        cmds.append("0.35 0.35 0.35 rg BT /F3 7.8 Tf 48 " + f"{y:.1f} Td ({_pdf_escape('Solver Aktif: Table-Prose Sync | Rounding Bound | Statcheck SciPy | Polarity Guard | Guarded GRIM')}) Tj ET")
        y -= 16

    # Cryptographic Ed25519 + SHA-256 Attestation Block
    cmds.append("0.97 0.97 0.96 rg 48 " + f"{y-84:.1f} 499 84 re f")
    cmds.append("0.15 0.15 0.15 RG 0.7 w 48 " + f"{y-84:.1f} 499 84 re S")
    cmds.append("0.07 0.07 0.07 rg BT /F2 8.5 Tf 58 " + f"{y-14:.1f} Td ({_pdf_escape(f'ATESTASI KRIPTOGRAFIS ANTI-PEMALSUAN ({algo_name})')}) Tj ET")
    cmds.append("0.20 0.20 0.20 rg BT /F3 7.8 Tf 58 " + f"{y-28:.1f} Td ({_pdf_escape(f'SHA-256 Dokumen : {sha256_hash}')}) Tj ET")
    cmds.append("0.20 0.20 0.20 rg BT /F3 7.8 Tf 58 " + f"{y-41:.1f} Td ({_pdf_escape(f'Ed25519 Sig (1) : {sig_hex[:64]}')}) Tj ET")
    cmds.append("0.20 0.20 0.20 rg BT /F3 7.8 Tf 58 " + f"{y-53:.1f} Td ({_pdf_escape(f'Ed25519 Sig (2) : {sig_hex[64:128]}')}) Tj ET")
    cmds.append("0.35 0.35 0.35 rg BT /F1 7.8 Tf 58 " + f"{y-70:.1f} Td ({_pdf_escape(f'Public Key ID: {pub_fp} | Verifikasi keaslian 100% offline melalui tab Verifikasi di Kriteron.')}) Tj ET")

    pages_cmds.append(cmds)

    objects: List[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    f1_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f2_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    f3_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>")

    pages_id_placeholder = add_obj(b"")
    page_ids: List[int] = []

    for p_idx, p_cmds in enumerate(pages_cmds, 1):
        p_cmds.append(f"0.45 0.45 0.45 rg BT /F3 7.5 Tf 48 28 Td (Kriteron Engine v3.5 | {cert_id} | Halaman {p_idx} dari {len(pages_cmds)}) Tj ET")
        stream_bytes = "\n".join(p_cmds).encode("latin-1", "replace")
        content_id = add_obj(f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"\nendstream")
        page_dict = (
            f"<< /Type /Page /Parent {pages_id_placeholder} 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 {f1_id} 0 R /F2 {f2_id} 0 R /F3 {f3_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(add_obj(page_dict))

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id_placeholder - 1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>".encode("ascii")
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id_placeholder} 0 R >>".encode("ascii"))

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for idx, obj_body in enumerate(objects, 1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj_body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


@app.get("/api/v1/export-pdf")
@app.get("/api/export-pdf")
def export_pdf_get(zero_pii: bool = True, include_solvers: bool = True, include_recalc: bool = False):
    """Generate and stream a real downloadable A4 PDF Audit Certificate with Ed25519 signature."""
    latest = get_latest_audit()
    if not latest or latest.get("status") == "empty":
        raise HTTPException(status_code=404, detail="Belum ada hasil audit untuk diekspor ke PDF.")
    pdf_bytes = _build_kriteron_certificate_pdf(
        latest,
        zero_pii=zero_pii,
        include_solvers=include_solvers,
        include_recalc=include_recalc,
    )
    base_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(latest.get("filename", "dokumen")).replace(".pdf", ""))
    dl_name = f"Sertifikat_Audit_Kriteron_{base_name}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
    )


@app.post("/api/v1/export-pdf")
@app.post("/api/export-pdf")
def export_pdf_post(req: ExportPdfRequest):
    return export_pdf_get(
        zero_pii=req.zero_pii,
        include_solvers=req.include_solvers,
        include_recalc=req.include_recalc,
    )


# CLI Batch Audit
def run_cli_batch_audit(folder_path: str, output_json: str, anonymize: bool = True):
    if not os.path.exists(folder_path):
        print(f"Error: Folder {folder_path} does not exist.")
        return

    pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith(".pdf")]
    print(f"Auditing batch of {len(pdf_files)} PDFs from {folder_path}...")

    results = []
    total_findings = 0

    for idx, pdf_name in enumerate(pdf_files, 1):
        pdf_p = os.path.join(folder_path, pdf_name)
        doc_graph = FastPdfReader.process_pdf(pdf_p)
        bundle = linker_engine.audit_document(doc_graph)
        if anonymize:
            bundle = PiiRedactor.redact_proof_bundle(bundle)

        findings_count = len(bundle.get("findings", []))
        total_findings += findings_count
        results.append({
            "sample_id": f"SAMPEL-{idx:02d}",
            "file": pdf_name,
            "findings_count": findings_count,
            "summary": bundle.get("summary_counts", {})
        })
        print(f"[{idx}/{len(pdf_files)}] {pdf_name}: {findings_count} temuan inkonsistensi")

    summary_out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_documents": len(pdf_files),
        "total_inconsistencies_found": total_findings,
        "batch_details": results
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)
    print(f"Batch audit summary saved to {output_json}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kriteron Scientific Integrity Engine")
    parser.add_argument("--batch-audit", help="Run batch audit on folder of PDFs")
    parser.add_argument("--anonymize", action="store_true", help="Redact PII in batch audit")
    parser.add_argument("--out", default="data/audit_summary.json", help="Output path for batch summary")
    parser.add_argument("--port", type=int, default=8000, help="Port for server")

    args = parser.parse_args()

    if args.batch_audit:
        run_cli_batch_audit(args.batch_audit, args.out, args.anonymize)
    else:
        import uvicorn
        print("Starting Kriteron Offline Server at http://127.0.0.1:8000 ...")
        uvicorn.run("backend.main:app", host="127.0.0.1", port=args.port, reload=False)