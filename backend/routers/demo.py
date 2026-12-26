"""Read-only, isolated portfolio demo endpoints.

Serves preloaded example images from ``docs/examples/phyto/`` analysed with the
real ``state.pipeline`` and cached strictly in memory.

Guarantees:
* Read-only (GET only).
* Zero database queries and zero writes to ``uploads/`` or ``reports/``.
* Zero access to any real user's samples, files, reviews, or settings.
* Never fabricates accuracy metrics, predictions, or scientific claims.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import threading
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from ai import novelty
from backend import state
from backend.config import PROJECT_ROOT, get_settings
from backend.services.discovery_service import choose_eps, dbscan, pca_2d
from backend.services.seed import class_order, color_for, group_of

log = logging.getLogger("oceaninsight.demo")
router = APIRouter(prefix="/api/demo", tags=["demo"])

_DEMO_DIR = PROJECT_ROOT / "docs" / "examples" / "phyto"
# Curated subset representing all 4 primary taxonomic groups + "Other" from the bundled examples
_DEMO_FILES = [
    ("DEMO-001", "Aphanizomenon_flosaquae.png", "Bundled example · Cyanobacteria"),
    ("DEMO-002", "Skeletonema_marinoi.png", "Bundled example · Diatom"),
    ("DEMO-003", "Heterocapsa_triquetra.png", "Bundled example · Dinoflagellate"),
    ("DEMO-004", "Thalassiosira_levanderi.png", "Bundled example · Diatom"),
    ("DEMO-005", "Cryptophyceae-Teleaulax.png", "Bundled example · Cryptophyte"),
    ("DEMO-006", "Dolichospermum-Anabaenopsis.png", "Bundled example · Cyanobacteria"),
]

_PROVENANCE_NOTE = (
    "Preloaded read-only portfolio examples from docs/examples/phyto/. "
    "These single-organism images were picked by a fixed rule from the dataset test split "
    "for interactive demonstration only; they are NOT an accuracy measurement. "
    "See ai/models/MODEL_CARD.md for measured evaluation figures."
)

_lock = threading.Lock()
_cache: dict = {"key": None, "data": None}


def _ensure_enabled() -> None:
    if not get_settings().demo_enabled:
        raise HTTPException(
            status_code=404,
            detail={"code": "demo_disabled", "message": "The public portfolio demo is disabled on this server."},
        )


def _encode_bytes(img: np.ndarray, ext: str = ".png") -> bytes:
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 90] if ext == ".jpg" else [])
    if not ok:
        raise RuntimeError("Could not encode demo image")
    return buf.tobytes()


def _build_cache() -> dict:
    mm = state.model_manager
    key = (mm.mode, mm.model_name, mm.model_version, mm.demo_classifier)
    with _lock:
        if _cache["key"] == key and _cache["data"] is not None:
            return _cache["data"]

    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    samples: list[dict] = []
    media: dict[tuple[str, str], tuple[bytes, str]] = {}
    observations: dict[int, dict] = {}
    embeddings_rows: list[dict] = []
    next_det_id = 1

    for demo_id, filename, caption in _DEMO_FILES:
        path: Path = _DEMO_DIR / filename
        if not path.is_file():
            continue
        raw_bytes = path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        res = state.pipeline.run(str(path), threshold=0.50, frame_mode="auto")
        orig_h, orig_w = res.analyzed_image.shape[:2]
        media[(demo_id, "original")] = (raw_bytes, "image/png")
        media[(demo_id, "analyzed")] = (_encode_bytes(res.analyzed_image, ".jpg"), "image/jpeg")

        dets_out: list[dict] = []
        boundary_counts: dict[str, int] = {}
        empty_index = novelty.ReferenceIndex.build(res.feature_version, [])
        quality = res.extra.get("quality") or {}

        for d in res.detections:
            det_id = next_det_id
            next_det_id += 1
            crop_url = None
            if d.crop is not None and d.crop.size > 0:
                media[(demo_id, f"crop-{det_id}")] = (_encode_bytes(d.crop, ".png"), "image/png")
                crop_url = f"/api/demo/media/{demo_id}/crop-{det_id}"

            signals = novelty.compute_signals(d.embedding, d.class_scores, d.confidence, empty_index)
            decision = novelty.decide(signals, d.is_unknown, res.threshold, quality.get("grade"), novelty.DEFAULT_THRESHOLDS)
            status = decision["status"]
            boundary_counts[status] = boundary_counts.get(status, 0) + 1

            det_dict = {
                "id": det_id,
                "index": d.index,
                "label": d.label,
                "display_label": d.label,
                "morphotype": d.morphotype,
                "group": group_of(d.label),
                "color": color_for(d.label),
                "confidence": round(d.confidence, 4),
                "confidence_pct": round(d.confidence * 100, 1),
                "objectness": round(d.objectness, 4) if d.objectness is not None else None,
                "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2,
                "area_px": float((d.x2 - d.x1) * (d.y2 - d.y1)),
                "is_unknown": bool(d.is_unknown),
                "requires_review": bool(d.requires_review),
                "review_reasons": list(d.review_reasons),
                "classification_source": d.classification_source,
                "class_scores": d.class_scores,
                "shape_features": d.shape_features,
                "crop_url": crop_url,
                "boundary_status": status,
                "novelty": decision["novelty"],
                "novelty_pct": round(decision["novelty"] * 100, 1) if decision["novelty"] is not None else None,
                "knowledge": {"signals": signals, **decision},
                "feature_version": res.feature_version if d.embedding is not None else None,
                "verification_state": "UNVERIFIED",
                "verified": False,
                "verified_label": None,
                "verified_by": None,
                "verified_at": None,
                "status_label": novelty.STATUS_LABELS.get(status, status),
            }
            dets_out.append(det_dict)
            if d.embedding is not None:
                embeddings_rows.append({
                    "id": det_id,
                    "sample_id": demo_id,
                    "label": d.label,
                    "ai_label": d.label,
                    "is_unknown": bool(d.is_unknown),
                    "confidence": round(d.confidence, 4),
                    "status": status,
                    "novelty": decision["novelty"],
                    "verification_state": "UNVERIFIED",
                    "verified": False,
                    "crop_url": crop_url,
                    "observed_at": now_iso,
                    "location": caption,
                    "model_version": res.model_version,
                    "model_mode": res.mode,
                    "embedding": [float(x) for x in d.embedding],
                    "requires_review": bool(d.requires_review),
                })

        # Organism table
        org_map: dict[str, dict] = {}
        for det in dets_out:
            r = org_map.setdefault(det["label"], {
                "organism": det["label"],
                "group": det["group"],
                "color": det["color"],
                "count": 0,
                "conf_sum": 0.0,
                "is_unknown": det["is_unknown"],
            })
            r["count"] += 1
            r["conf_sum"] += det["confidence"]
        total = sum(r["count"] for r in org_map.values()) or 1
        order = class_order()
        org_table = [
            {
                "organism": name,
                "group": org_map[name]["group"],
                "color": org_map[name]["color"],
                "count": org_map[name]["count"],
                "percentage": round(100.0 * org_map[name]["count"] / total, 1),
                "avg_confidence": round(org_map[name]["conf_sum"] / org_map[name]["count"], 4),
                "is_unknown": org_map[name]["is_unknown"],
            }
            for name in sorted(org_map, key=lambda n: (order.index(n) if n in order else 999, n))
        ]

        summary = {
            "sample_id": demo_id,
            "created_at": now_iso,
            "collected_at": None,
            "location": caption,
            "sample_type": "Preloaded example",
            "status": "completed",
            "processing_stage": "completed",
            "model_mode": res.mode,
            "total": res.counts["total"],
            "identified": res.counts["identified"],
            "unknown": res.counts["unknown"],
            "flagged": res.counts["flagged"],
            "mean_confidence": res.counts["mean_confidence"],
            "confidence_threshold": res.threshold,
            "processing_time_ms": None,
            "thumbnail_url": f"/api/demo/media/{demo_id}/analyzed",
            "batch_id": None,
            "duplicate_of": None,
            "quality_grade": quality.get("grade"),
            "domain_band": None,
            "boundary": boundary_counts,
            "demo": True,
            "read_only": True,
        }
        detail = {
            **summary,
            "latitude": None,
            "longitude": None,
            "image_source": "Bundled example image",
            "notes": _PROVENANCE_NOTE,
            "frame_mode": res.extra.get("frame_mode"),
            "analyst": "Preloaded portfolio example (read-only)",
            "error_message": None,
            "model": {
                "mode": res.mode,
                "name": res.model_name,
                "version": res.model_version,
                "dataset_version": res.dataset_version,
                "classification_source": res.classification_source,
                "feature_version": res.feature_version,
                "similarity_threshold": None,
            },
            "stages": [],
            "images": {
                "original_url": f"/api/demo/media/{demo_id}/original",
                "analyzed_url": f"/api/demo/media/{demo_id}/analyzed",
                "width": orig_w,
                "height": orig_h,
                "original_filename": filename,
                "checksum_sha256": sha256,
            },
            "environmental": None,
            "counts": dict(res.counts),
            "organism_table": org_table,
            "detections": dets_out,
            "unknown_observations": [],
            "assessment": {
                "status": "insufficient_data",
                "headline": "Read-only preloaded example image.",
                "observations": [],
                "environmental_conclusions": [],
                "environmental_missing": [],
                "disclaimer": _PROVENANCE_NOTE,
            },
            "image_quality": quality or None,
            "domain_shift": None,
            "boundary": boundary_counts,
            "verified_count": 0,
            "rejected_count": 0,
            "reports": [],
            "comparison": None,
        }
        samples.append(detail)
        for det in dets_out:
            observations[det["id"]] = {
                **det,
                "sample": summary,
                "neighbours": [],
                "cluster": None,
                "reviews": [],
                "trace": {
                    "detection_id": det["id"],
                    "sample_id": demo_id,
                    "source_image": f"/api/demo/media/{demo_id}/original",
                    "source_filename": filename,
                    "source_sha256": sha256,
                    "model_mode": res.mode,
                    "model_name": res.model_name,
                    "model_version": res.model_version,
                    "dataset_version": res.dataset_version,
                    "classification_source": det["classification_source"],
                    "embedding_model": det["feature_version"],
                    "confidence_threshold": res.threshold,
                    "verification_state": "UNVERIFIED",
                },
            }

    disc_map = _build_demo_map(embeddings_rows, mm.embedder.version)
    data = {
        "samples": samples,
        "by_id": {s["sample_id"]: s for s in samples},
        "media": media,
        "observations": observations,
        "discovery": disc_map,
        "generated_at": now_iso,
    }
    with _lock:
        _cache["key"] = key
        _cache["data"] = data
    return data


def _build_demo_map(rows: list[dict], feature_version: str) -> dict:
    n = len(rows)
    base = {
        "feature_version": feature_version,
        "n": n,
        "demo": True,
        "read_only": True,
        "method": {"projection": "PCA (2 components, numpy SVD)", "clustering": "DBSCAN on cosine distance"},
        "status_labels": novelty.STATUS_LABELS,
    }
    if n < 4:
        return {**base, "available": False, "points": [], "clusters": [],
                "message": "Not enough preloaded observations to compute a map."}
    mat = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    coords, ratios = pca_2d(mat)
    dist = np.clip(1.0 - mat @ mat.T, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    eps = choose_eps(dist)
    labels = dbscan(dist, eps)
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    span = np.where((hi - lo) > 1e-9, hi - lo, 1.0)
    unit = (coords - lo) / span
    points = [
        {k: r[k] for k in r if k != "embedding"} | {
            "x": round(float(unit[i, 0]), 4),
            "y": round(float(unit[i, 1]), 4),
            "cluster": int(labels[i]) if labels[i] >= 0 else None,
            "color": color_for(r["label"]),
        }
        for i, r in enumerate(rows)
    ]
    status_counts: dict[str, int] = {}
    for p in points:
        status_counts[p["status"]] = status_counts.get(p["status"], 0) + 1
    return {
        **base,
        "available": True,
        "points": points,
        "clusters": [],
        "explained_variance": ratios,
        "eps": round(eps, 4),
        "noise": int((labels < 0).sum()),
        "status_counts": status_counts,
        "novelty_clusters": 0,
    }


def _summary_of(detail: dict) -> dict:
    drop = {"detections", "organism_table", "unknown_observations", "assessment",
            "image_quality", "domain_shift", "images", "model", "stages", "environmental", "reports", "comparison"}
    return {k: v for k, v in detail.items() if k not in drop}


@router.get("/overview")
def demo_overview():
    _ensure_enabled()
    data = _build_cache()
    samples = data["samples"]
    total_dets = sum(s["total"] for s in samples)
    total_unknown = sum(s["unknown"] for s in samples)
    mm = state.model_manager
    return {
        "demo": True,
        "read_only": True,
        "note": _PROVENANCE_NOTE,
        "samples": len(samples),
        "detections": total_dets,
        "unknown": total_unknown,
        "model": {
            "mode": mm.mode,
            "model_name": mm.model_name,
            "model_version": mm.model_version,
            "engine_label": mm.engine_label,
            "metrics": mm.metrics(),  # straight from manifest.json or None — never invented
        },
        "latest_sample_id": samples[0]["sample_id"] if samples else None,
    }


@router.get("/samples")
def demo_samples():
    _ensure_enabled()
    data = _build_cache()
    return {
        "demo": True,
        "read_only": True,
        "note": _PROVENANCE_NOTE,
        "items": [_summary_of(s) for s in data["samples"]],
        "total": len(data["samples"]),
    }


@router.get("/samples/{demo_id}")
def demo_sample(demo_id: str):
    _ensure_enabled()
    data = _build_cache()
    s = data["by_id"].get(demo_id)
    if not s:
        raise HTTPException(404, detail={"code": "not_found", "message": "Demo sample not found."})
    return s


@router.get("/analytics/distribution")
def demo_distribution():
    _ensure_enabled()
    data = _build_cache()
    counts: dict[str, int] = {}
    for s in data["samples"]:
        for d in s["detections"]:
            counts[d["label"]] = counts.get(d["label"], 0) + 1
    order = class_order()
    labels = [c for c in order if c in counts] + sorted(set(counts) - set(order))
    return {
        "demo": True,
        "labels": labels,
        "values": [counts[l] for l in labels],
        "colors": [color_for(l) for l in labels],
        "total": sum(counts.values()),
    }


@router.get("/analytics/confidence")
def demo_confidence():
    _ensure_enabled()
    data = _build_cache()
    bins = 10
    vals = [d["confidence"] for s in data["samples"] for d in s["detections"]]
    counts = [0] * bins
    for v in vals:
        counts[min(bins - 1, max(0, int(v * bins)))] += 1
    labels = [f"{int((i / bins) * 100)}–{int(((i + 1) / bins) * 100)}%" for i in range(bins)]
    return {"demo": True, "labels": labels, "values": counts, "n": len(vals)}


@router.get("/discovery/map")
def demo_discovery_map():
    _ensure_enabled()
    return _build_cache()["discovery"]


@router.get("/discovery/observation/{det_id}")
def demo_observation(det_id: int):
    _ensure_enabled()
    obs = _build_cache()["observations"].get(det_id)
    if not obs:
        raise HTTPException(404, detail={"code": "not_found", "message": "Demo observation not found."})
    return obs


@router.get("/media/{demo_id}/{kind}")
def demo_media(demo_id: str, kind: str):
    _ensure_enabled()
    if not (kind in ("original", "analyzed") or kind.startswith("crop-")):
        raise HTTPException(404, detail={"code": "not_found", "message": "Demo media not found."})
    item = _build_cache()["media"].get((demo_id, kind))
    if not item:
        raise HTTPException(404, detail={"code": "not_found", "message": "Demo media not found."})
    raw, media_type = item
    return Response(
        content=raw,
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=3600",
            "X-Content-Type-Options": "nosniff",
        },
    )
