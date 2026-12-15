"""Persistent media analysis cache for images (.jpg) and videos (.mp4)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import cv2
from google import genai
from google.genai import types
from PIL import Image

from code import config
from code.llm_client import generate_json_with_fallback
from code.utils_retry import UsageTracker

_CACHE_LOCK = threading.Lock()


def get_cache_file() -> Path:
    """Return active media_analysis.json path inside config.CACHE_DIR."""
    return config.CACHE_DIR / "media_analysis.json"


def normalize_media_path(media_path: str) -> str:
    """Normalize a dataset media path to 'media/<brand>/<filename>'."""
    norm = str(media_path).strip().replace("\\", "/")
    if norm.startswith("./"):
        norm = norm[2:]
    if norm.startswith("dataset/"):
        norm = norm[len("dataset/") :]
    return norm


def _resolve_media_file(norm_path: str) -> Path:
    """Resolve normalized media_path against DATASET_DIR."""
    return config.DATASET_DIR / norm_path


def _load_cache_unlocked() -> dict[str, dict[str, Any]]:
    """Read existing media_analysis.json if present."""
    cache_file = get_cache_file()
    if not cache_file.is_file():
        return {}
    raw = cache_file.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    data = json.loads(raw)
    if isinstance(data, dict):
        return data
    return {}


def _save_cache_unlocked(cache: dict[str, dict[str, Any]]) -> None:
    """Atomically write media_analysis.json with UTF-8 + LF."""
    cache_file = get_cache_file()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_file.with_suffix(".json.tmp")
    payload = json.dumps(cache, indent=2, ensure_ascii=False) + "\n"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(payload)
    os.replace(tmp_path, cache_file)


def _format_ms(ms: int) -> str:
    """Format milliseconds as MM:SS."""
    total_sec = max(0, int(round(ms / 1000.0)))
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}"


def _encode_pil_jpeg(img: Image.Image, max_side: int = 1024) -> bytes:
    """Convert PIL Image to RGB JPEG bytes, downscaling large frames."""
    rgb = img.convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side))
    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _extract_video_keyframes(
    video_path: Path, segment_hints: Optional[list[dict[str, Any]]] = None
) -> tuple[float, list[tuple[int, str, bytes]]]:
    """Extract keyframes aligned to video_segment_metrics timestamps or start/mid/end."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_ms = int((frame_count / fps) * 1000.0) if fps > 0 and frame_count > 0 else 0

        target_ms: list[int] = [0]
        if segment_hints:
            for seg in segment_hints:
                start_ms = int(seg.get("segment_start_ms") or 0)
                end_ms = int(seg.get("segment_end_ms") or start_ms)
                mid_ms = (start_ms + end_ms) // 2
                target_ms.extend([start_ms, mid_ms, end_ms])
        elif duration_ms > 0:
            for frac in (0.0, 0.25, 0.5, 0.75, 0.95):
                target_ms.append(int(duration_ms * frac))

        # Deduplicate timestamps within 500ms while preserving order, cap at 8 frames
        sorted_ms = sorted({max(0, min(ms, max(0, duration_ms - 100))) for ms in target_ms})
        dedup_ms: list[int] = []
        for ms in sorted_ms:
            if not dedup_ms or (ms - dedup_ms[-1]) >= 450:
                dedup_ms.append(ms)
        if len(dedup_ms) > 8:
            step = (len(dedup_ms) - 1) / 7.0
            dedup_ms = [dedup_ms[round(i * step)] for i in range(8)]

        frames: list[tuple[int, str, bytes]] = []
        for ms in dedup_ms:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(ms))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            jpg_bytes = _encode_pil_jpeg(Image.fromarray(rgb), max_side=896)
            frames.append((ms, _format_ms(ms), jpg_bytes))

        if not frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append((0, "00:00", _encode_pil_jpeg(Image.fromarray(rgb), max_side=896)))

        duration_s = round(duration_ms / 1000.0, 2) if duration_ms > 0 else 0.0
        return duration_s, frames
    finally:
        cap.release()


def _parse_json_response(text: str) -> dict[str, Any]:
    """Parse JSON text, stripping optional markdown fences."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    parsed = json.loads(cleaned)
    if isinstance(parsed, dict):
        return parsed
    return {"raw": parsed}


def _analyze_image(
    norm_path: str,
    abs_path: Path,
    client: genai.Client,
    usage_tracker: Optional[UsageTracker],
) -> dict[str, Any]:
    """Analyze a single .jpg creative using GEMINI_MEDIA_MODEL."""
    with Image.open(abs_path) as img:
        jpg_bytes = _encode_pil_jpeg(img)

    prompt = (
        "Analyze this marketing ad image for media planning. Return ONLY a JSON object with keys:\n"
        "- visual_scene (string): concise description of people, setting, objects, and composition\n"
        "- on_screen_text (array of strings): exact legible headlines, badges, prices, or captions shown in the image\n"
        "- product_or_offer (string): specific product(s), flavor/model, or promotion featured\n"
        "- cta_visibility (string): any visible CTA button/prompt and how clear the next step is\n"
        "- quality_or_clarity_issues (string): any visual clutter, mismatch, legibility, or localization issues, or 'none'"
    )

    llm_resp = generate_json_with_fallback(
        primary_model=config.GEMINI_MEDIA_MODEL,
        contents=[
            prompt,
            types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"),
        ],
        temperature=0.1,
        usage_tracker=usage_tracker,
        gemini_client=client,
    )
    return {
        "media_path": norm_path,
        "media_type": "image",
        "model": llm_resp.model,
        **llm_resp.parsed_json,
    }


def _analyze_video(
    norm_path: str,
    abs_path: Path,
    segment_hints: Optional[list[dict[str, Any]]],
    client: genai.Client,
    usage_tracker: Optional[UsageTracker],
) -> dict[str, Any]:
    """Extract keyframes and analyze a .mp4 creative using GEMINI_MEDIA_MODEL."""
    duration_s, frames = _extract_video_keyframes(abs_path, segment_hints=segment_hints)

    seg_summary = ""
    if segment_hints:
        ranges = sorted(
            {
                f"{_format_ms(int(s['segment_start_ms']))}–{_format_ms(int(s['segment_end_ms']))}"
                for s in segment_hints
            }
        )
        seg_summary = f" Observed delivery segment windows: {', '.join(ranges)}."

    contents: list[Any] = [
        (
            f"Analyze these chronological keyframes from marketing video '{norm_path}' "
            f"(duration ~{duration_s}s).{seg_summary} "
            "Return ONLY a JSON object with keys:\n"
            "- opening_hook (string): what happens in the opening 00:00–00:03\n"
            "- timestamped_observations (array of objects with keys 'timestamp' in MM:SS–MM:SS format, "
            "'visual', 'on_screen_text', 'hook_or_cta')\n"
            "- product_demo_timestamps (array of strings in MM:SS–MM:SS format): when the core product/app demo appears\n"
            "- cta_visibility (string): where and how clearly the CTA/next step appears\n"
            "- quality_or_clarity_issues (string): late hook, unclear text, or 'none'"
        )
    ]
    for ms, label, jpg_bytes in frames:
        contents.append(f"Keyframe at {label} ({ms}ms):")
        contents.append(types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"))

    llm_resp = generate_json_with_fallback(
        primary_model=config.GEMINI_MEDIA_MODEL,
        contents=contents,
        temperature=0.1,
        usage_tracker=usage_tracker,
        gemini_client=client,
    )
    return {
        "media_path": norm_path,
        "media_type": "video",
        "duration_s": duration_s,
        "sampled_timestamps": [label for _, label, _ in frames],
        "model": llm_resp.model,
        **llm_resp.parsed_json,
    }


def ensure_media_cached(
    media_paths: list[str],
    video_segments_by_path: Optional[dict[str, list[dict[str, Any]]]] = None,
    reuse_cache: bool = True,
    usage_tracker: Optional[UsageTracker] = None,
    client: Optional[genai.Client] = None,
) -> dict[str, dict[str, Any]]:
    """Ensure all non-empty media_paths are analyzed and cached in media_analysis.json."""
    normalized_unique: list[str] = []
    seen: set[str] = set()
    for raw in media_paths:
        if not raw or not str(raw).strip():
            continue
        norm = normalize_media_path(str(raw))
        if norm not in seen:
            seen.add(norm)
            normalized_unique.append(norm)

    if not normalized_unique:
        return {}

    seg_map: dict[str, list[dict[str, Any]]] = {}
    if video_segments_by_path:
        for k, v in video_segments_by_path.items():
            seg_map[normalize_media_path(k)] = v

    with _CACHE_LOCK:
        cache = _load_cache_unlocked() if reuse_cache else {}
        missing = [p for p in normalized_unique if p not in cache]

    if missing:
        active_client = client or genai.Client(
            api_key=config.GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=60000),
        )
        newly_analyzed: dict[str, dict[str, Any]] = {}
        for norm_path in missing:
            abs_path = _resolve_media_file(norm_path)
            if not abs_path.is_file():
                newly_analyzed[norm_path] = {
                    "media_path": norm_path,
                    "media_type": "missing",
                    "error": f"File not found: {abs_path}",
                }
                continue
            ext = abs_path.suffix.lower()
            if ext in (".jpg", ".jpeg", ".png", ".webp"):
                newly_analyzed[norm_path] = _analyze_image(
                    norm_path, abs_path, active_client, usage_tracker
                )
            elif ext in (".mp4", ".mov", ".webm"):
                newly_analyzed[norm_path] = _analyze_video(
                    norm_path,
                    abs_path,
                    seg_map.get(norm_path),
                    active_client,
                    usage_tracker,
                )
            else:
                newly_analyzed[norm_path] = {
                    "media_path": norm_path,
                    "media_type": ext,
                    "error": f"Unsupported media extension: {ext}",
                }

        with _CACHE_LOCK:
            latest_cache = _load_cache_unlocked() if reuse_cache else {}
            latest_cache.update(newly_analyzed)
            _save_cache_unlocked(latest_cache)
            cache = latest_cache

    return {p: cache[p] for p in normalized_unique if p in cache}


def prebuild_all_media_cache(
    reuse_cache: bool = True,
    usage_tracker: Optional[UsageTracker] = None,
) -> dict[str, dict[str, Any]]:
    """Pre-analyze all unique files in MEDIA_DIR with segment timestamp hints."""
    all_media_paths = [
        f"media/{p.relative_to(config.MEDIA_DIR).as_posix()}"
        for p in sorted(config.MEDIA_DIR.rglob("*"))
        if p.is_file()
    ]

    # Gather segment timestamps per media_path read-only from SQLite
    seg_hints_by_path: dict[str, list[dict[str, Any]]] = {}
    ads_conn = sqlite3.connect(f"file:{config.ADS_DB.as_posix()}?mode=ro", uri=True)
    del_conn = sqlite3.connect(f"file:{config.DELIVERY_REPORT_DB.as_posix()}?mode=ro", uri=True)
    vseg_conn = sqlite3.connect(
        f"file:{config.VIDEO_SEGMENT_METRICS_DB.as_posix()}?mode=ro", uri=True
    )
    try:
        ad_to_media = {
            row[0]: normalize_media_path(row[1])
            for row in ads_conn.execute("SELECT ad_id, media_path FROM ads WHERE media_path IS NOT NULL AND media_path != ''")
        }
        del_to_ad = {
            row[0]: row[1]
            for row in del_conn.execute("SELECT delivery_id, ad_id FROM delivery_report")
        }
        vseg_conn.row_factory = sqlite3.Row
        for row in vseg_conn.execute("SELECT * FROM video_segment_metrics"):
            d = dict(row)
            ad_id = del_to_ad.get(d["delivery_id"])
            mpath = ad_to_media.get(ad_id) if ad_id else None
            if mpath:
                seg_hints_by_path.setdefault(mpath, []).append(d)
    finally:
        ads_conn.close()
        del_conn.close()
        vseg_conn.close()

    return ensure_media_cached(
        media_paths=all_media_paths,
        video_segments_by_path=seg_hints_by_path,
        reuse_cache=reuse_cache,
        usage_tracker=usage_tracker,
    )
