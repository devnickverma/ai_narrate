#!/usr/bin/env python3
"""Style A 16:9 Motion Comic Pipeline.

Turns a manga or comic chapter (.cbz, .pdf, or image directory) into a
1920x1080 24fps landscape motion comic with panel-by-panel Ken Burns zoom,
multi-character local Kokoro-82M TTS, and dynamic BGM ducking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pymupdf
import soundfile as sf
from google import genai
from google.genai import types
from kokoro import KPipeline
from PIL import Image
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
WORK_ROOT = Path("/content/work_temp")
OUTPUT_ROOT = Path("/content/output")
DRIVE_BGM_DIR = Path("/content/drive/MyDrive/MangaDub/bgm")
DRIVE_OUTPUT_DIR = Path("/content/drive/MyDrive/MangaDub/output")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"]

VOICE_POOL = [
    "am_adam",
    "am_michael",
    "am_fenrir",
    "am_puck",
    "am_eric",
    "af_heart",
    "af_bella",
    "af_sarah",
    "af_nova",
    "bm_george",
    "bf_emma",
]
NARRATOR_VOICE = "bm_george"

SAMPLE_RATE = 24000
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
VIDEO_FPS = 24
CROSSFADE_SEC = 0.30
MIN_PANEL_SEC = 1.80
ZOOM_START = 1.00
ZOOM_END = 1.06


# ---------------------------------------------------------------------------
# Pydantic Schemas for Gemini Structured Output
# ---------------------------------------------------------------------------
class DialogueLine(BaseModel):
    speaker_hint: str = Field(description="Character name/role or 'Narrator'.")
    text: str = Field(description="Spoken, thought, or narrated text.")
    line_type: Literal["dialogue", "thought", "narration"] = Field(
        description="Whether the text is spoken dialogue, inner thought, or narration."
    )
    emotion: str = Field(
        description="Short emotion tag (e.g. neutral, angry, excited, sad, whispered, tense)."
    )


class PanelData(BaseModel):
    box_2d: list[int] = Field(
        description="Bounding box [ymin, xmin, ymax, xmax] in 0-1000 normalized coordinates."
    )
    lines: list[DialogueLine] = Field(
        default_factory=list,
        description="Ordered list of text lines inside this panel.",
    )
    scene_mood: Literal["action", "suspense", "calm", "sad"] = Field(
        description="Overall mood of the panel."
    )


class CharacterUpdate(BaseModel):
    name: str = Field(description="Consistent character name or role.")
    visual_cue: str = Field(
        description="Brief visual identifier (e.g. 'black spiky hair, dark jacket')."
    )


class SinglePageAnalysis(BaseModel):
    panels: list[PanelData] = Field(
        default_factory=list,
        description="Panels on this page in reading order.",
    )
    page_summary: str = Field(
        description="1-2 sentence summary of what happened on this page."
    )
    character_updates: list[CharacterUpdate] = Field(
        default_factory=list,
        description="Characters appearing on this page with brief visual cues.",
    )
    ending_tone: str = Field(
        description="Short description of the emotional tone/energy at the end of this page."
    )


class CastMember(BaseModel):
    speaker_id: str = Field(description="Normalized character ID (e.g. 'Narrator', 'Hero').")
    voice: str = Field(description="Assigned Kokoro-82M voice ID from the allowed pool.")


class DirectedLine(BaseModel):
    page_index: int
    panel_index: int
    line_index: int
    speaker_id: str
    voice: str
    clean_text: str
    speed: float = Field(description="Speaking speed between 0.90 and 1.15.")
    pause_after_sec: float = Field(description="Pause after line between 0.25 and 0.60.")


class CastDirectionResult(BaseModel):
    cast_bible: list[CastMember] = Field(default_factory=list)
    directed_lines: list[DirectedLine] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers & Progress Reporting
# ---------------------------------------------------------------------------
def natural_sort_key(text: str) -> list[int | str]:
    """Sort strings naturally (e.g. page_2 before page_10)."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def sanitize_stem(name: str) -> str:
    """Create a filesystem-safe stem for per-chapter cache isolation."""
    cleaned = re.sub(r"[^\w\-.]+", "_", name).strip("_")
    return cleaned or "chapter"


def format_eta(elapsed_sec: float, completed: int, total: int) -> str:
    """Format remaining ETA as mm:ss."""
    if completed <= 0 or total <= completed:
        return "00:00" if completed >= total else "--:--"
    rate = elapsed_sec / completed
    rem_sec = max(0, int(round(rate * (total - completed))))
    mins, secs = divmod(rem_sec, 60)
    return f"{mins:02d}:{secs:02d}"


def log_progress(
    label: str,
    completed: int,
    total: int,
    start_time: float | None = None,
    extra: str = "",
) -> None:
    """Print flushed progress line with percentage, remaining count, and optional ETA."""
    pct = int(round((completed / max(1, total)) * 100))
    remaining = max(0, total - completed)
    msg = f"      {label} {completed}/{total} | {pct:3d}% | Remaining: {remaining}"
    if start_time is not None:
        eta = format_eta(time.monotonic() - start_time, completed, total)
        msg += f" | ETA: {eta}"
    if extra:
        msg += f" | {extra}"
    print(msg, flush=True)


def run_cmd(cmd: list[str], desc: str) -> None:
    """Run a subprocess command and raise a clear error on failure."""
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{desc} failed (exit {proc.returncode}):\n{proc.stderr[-1500:]}")


def clamp_box_2d(box: list[int]) -> list[int]:
    """Clamp [ymin, xmin, ymax, xmax] to valid 0-1000 bounds."""
    if not isinstance(box, list) or len(box) != 4:
        return [0, 0, 1000, 1000]
    ymin, xmin, ymax, xmax = [max(0, min(1000, int(v))) for v in box]
    if ymax <= ymin + 10:
        ymin, ymax = 0, 1000
    if xmax <= xmin + 10:
        xmin, xmax = 0, 1000
    return [ymin, xmin, ymax, xmax]


def detect_video_encoder() -> list[str]:
    """Probe FFmpeg for working h264_nvenc GPU encoder; fall back to libx264."""
    try:
        enc_list = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if "h264_nvenc" in enc_list.stdout:
            test_proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=64x64:d=0.04",
                    "-frames:v",
                    "1",
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p4",
                    "-cq",
                    "20",
                    "-f",
                    "null",
                    "-",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if test_proc.returncode == 0:
                print("Video Encoder: GPU h264_nvenc (-preset p4 -cq 20)", flush=True)
                return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
    except Exception:
        pass
    print("Video Encoder: CPU libx264 (-preset fast -crf 20)", flush=True)
    return ["-c:v", "libx264", "-preset", "fast", "-crf", "20"]


# ---------------------------------------------------------------------------
# Stage 1: Page Extraction
# ---------------------------------------------------------------------------
def extract_pages(input_path: Path, pages_dir: Path, test_pages: int) -> list[Path]:
    """Extract pages from a folder, .cbz, or .pdf into pages_dir."""
    print(f"[1/5] Extracting pages from: {input_path}", flush=True)
    pages_dir.mkdir(parents=True, exist_ok=True)

    extracted: list[Path] = []
    if input_path.is_dir():
        candidates = sorted(
            [p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=lambda p: natural_sort_key(p.name),
        )
        if test_pages > 0:
            candidates = candidates[:test_pages]
        total = len(candidates)
        for idx, src in enumerate(candidates, start=1):
            dst = pages_dir / f"page_{idx:03d}{src.suffix.lower()}"
            if not dst.exists():
                shutil.copy2(src, dst)
            extracted.append(dst)
            log_progress("Page", idx, total)

    elif input_path.suffix.lower() == ".cbz":
        with zipfile.ZipFile(input_path, "r") as zf:
            members = [
                m
                for m in zf.namelist()
                if not m.endswith("/")
                and "__MACOSX" not in m
                and Path(m).suffix.lower() in IMAGE_EXTS
            ]
            members.sort(key=lambda m: natural_sort_key(Path(m).name))
            if test_pages > 0:
                members = members[:test_pages]
            total = len(members)
            for idx, member in enumerate(members, start=1):
                ext = Path(member).suffix.lower()
                dst = pages_dir / f"page_{idx:03d}{ext}"
                if not dst.exists():
                    with zf.open(member) as src_f, open(dst, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                extracted.append(dst)
                log_progress("Page", idx, total)

    elif input_path.suffix.lower() == ".pdf":
        doc = pymupdf.open(input_path)
        total = len(doc) if test_pages <= 0 else min(len(doc), test_pages)
        for idx in range(total):
            dst = pages_dir / f"page_{idx + 1:03d}.png"
            if not dst.exists():
                pix = doc[idx].get_pixmap(dpi=200)
                pix.save(str(dst))
            extracted.append(dst)
            log_progress("Page", idx + 1, total)
        doc.close()

    else:
        raise ValueError(f"Unsupported input format: {input_path}")

    if not extracted:
        raise RuntimeError(f"No readable pages found in {input_path}")

    print(f"      Prepared {len(extracted)} page(s).", flush=True)
    return extracted


# ---------------------------------------------------------------------------
# Stage 2: Page-by-Page Vision & Rolling History (Gemini)
# ---------------------------------------------------------------------------
def _call_gemini_single_page(
    client: genai.Client,
    page_path: Path,
    page_number: int,
    reading_order: str,
    story_history: list[str],
    known_characters: dict[str, str],
    previous_page_tail: dict | None,
) -> SinglePageAnalysis:
    order_desc = (
        "right-to-left, top-to-bottom (traditional Japanese manga order)"
        if reading_order == "rtl"
        else "left-to-right, top-to-bottom (western comic / manhwa order)"
    )

    history_block = (
        "\n".join(f"- {s}" for s in story_history[-8:])
        if story_history
        else "(Start of chapter — no prior pages yet.)"
    )
    chars_block = (
        "\n".join(f"- {name}: {cue}" for name, cue in known_characters.items())
        if known_characters
        else "(None established yet.)"
    )
    if previous_page_tail:
        tail_lines = "\n".join(
            f"  [{ln.get('line_type', 'dialogue')}] {ln.get('speaker_hint', 'Unknown')}: {ln.get('text', '')}"
            for ln in previous_page_tail.get("lines", [])
        ) or "  (No dialogue on previous page.)"
        tail_block = (
            f"Last scene_mood: {previous_page_tail.get('scene_mood', 'calm')}\n"
            f"Ending tone: {previous_page_tail.get('ending_tone', 'neutral')}\n"
            f"Last lines:\n{tail_lines}"
        )
    else:
        tail_block = "(First page of chapter.)"

    prompt = (
        f"You are analyzing Page {page_number} of a comic/manga chapter.\n"
        f"Reading order for panels and speech bubbles: {order_desc}.\n\n"
        "=== ROLLING STORY HISTORY (last up to 8 pages) ===\n"
        f"{history_block}\n\n"
        "=== KNOWN CHARACTERS ===\n"
        f"{chars_block}\n\n"
        "=== IMMEDIATELY PRECEDING PAGE TAIL ===\n"
        f"{tail_block}\n\n"
        "Instructions:\n"
        "1. Relate this page's panels and narration directly to the prior events in the story history.\n"
        "2. Reuse the exact established character names from KNOWN CHARACTERS as speaker_hint whenever a character reappears; only introduce a new name if a new character appears.\n"
        "3. Carry over the same narrative voice, emotional intensity, and scene_mood from the immediately preceding page tail unless the visuals clearly shift to a new scene.\n"
        "4. Detect every visual panel in strict reading order, returning box_2d as [ymin, xmin, ymax, xmax] normalized to 0-1000.\n"
        "5. Extract all text lines inside each panel in reading order: speech bubbles ('dialogue'), thought bubbles ('thought'), and narration/caption boxes ('narration'). Ignore tiny SFX unless plot-critical.\n"
        "6. Classify each panel's scene_mood as one of: 'action', 'suspense', 'calm', 'sad'.\n"
        "7. Provide page_summary (1-2 sentences), character_updates ({name, visual_cue} for characters on this page), and ending_tone."
    )

    img = Image.open(page_path).convert("RGB")
    try:
        contents: list[object] = [prompt, img]
        last_err: Exception | None = None
        for model_name in GEMINI_MODELS:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SinglePageAnalysis,
                        temperature=0.1,
                    ),
                )
                if resp.parsed is not None:
                    return resp.parsed
                return SinglePageAnalysis.model_validate_json(resp.text)
            except Exception as exc:
                last_err = exc
                print(f"      Gemini model {model_name} failed ({exc}); trying fallback...", flush=True)
        raise RuntimeError(f"All Gemini models failed: {last_err}")
    finally:
        img.close()


def _update_rolling_state(
    page_record: dict,
    story_history: list[str],
    known_characters: dict[str, str],
) -> dict:
    """Update rolling story_history, known_characters, and return new previous_page_tail."""
    summary = (page_record.get("page_summary") or "").strip()
    if summary:
        story_history.append(summary)

    for cu in page_record.get("character_updates", []):
        name = (cu.get("name") or "").strip()
        cue = (cu.get("visual_cue") or "").strip()
        if name and name not in known_characters:
            known_characters[name] = cue or "recurring character"
        elif name and cue and not known_characters.get(name):
            known_characters[name] = cue

    all_lines = [
        ln
        for pnl in page_record.get("panels", [])
        for ln in pnl.get("lines", [])
    ]
    last_mood = (
        page_record["panels"][-1].get("scene_mood", "calm")
        if page_record.get("panels")
        else "calm"
    )
    return {
        "lines": all_lines[-3:],
        "scene_mood": last_mood,
        "ending_tone": page_record.get("ending_tone", "neutral"),
    }


def analyze_pages_with_gemini(
    page_paths: list[Path],
    work_dir: Path,
    reading_order: str,
) -> list[dict]:
    """Run page-by-page Gemini vision analysis with rolling context & incremental caching."""
    print("[2/5] Running page-by-page vision & panel extraction with Gemini...", flush=True)
    cache_path = work_dir / "raw_pages.json"
    cached_by_name: dict[str, dict] = {}

    if cache_path.exists():
        try:
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
            if saved.get("reading_order") == reading_order:
                for item in saved.get("pages", []):
                    cached_by_name[item["page_name"]] = item
        except Exception:
            cached_by_name = {}

    story_history: list[str] = []
    known_characters: dict[str, str] = {}
    previous_page_tail: dict | None = None
    client: genai.Client | None = None

    total = len(page_paths)
    start_time = time.monotonic()

    for idx, page_path in enumerate(page_paths):
        if page_path.name in cached_by_name:
            page_record = cached_by_name[page_path.name]
            previous_page_tail = _update_rolling_state(
                page_record, story_history, known_characters
            )
            log_progress("Page", idx + 1, total, start_time, "cached")
            continue

        if client is None:
            api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not api_key:
                raise EnvironmentError("GEMINI_API_KEY is not set.")
            client = genai.Client(api_key=api_key)

        page_obj = _call_gemini_single_page(
            client=client,
            page_path=page_path,
            page_number=idx + 1,
            reading_order=reading_order,
            story_history=story_history,
            known_characters=known_characters,
            previous_page_tail=previous_page_tail,
        )

        panels_out: list[dict] = []
        if page_obj.panels:
            for pnl in page_obj.panels:
                panels_out.append(
                    {
                        "box_2d": clamp_box_2d(pnl.box_2d),
                        "scene_mood": pnl.scene_mood,
                        "lines": [ln.model_dump() for ln in pnl.lines],
                    }
                )
        else:
            panels_out.append(
                {
                    "box_2d": [0, 0, 1000, 1000],
                    "scene_mood": previous_page_tail["scene_mood"] if previous_page_tail else "calm",
                    "lines": [],
                }
            )

        page_record = {
            "page_name": page_path.name,
            "page_path": str(page_path),
            "panels": panels_out,
            "page_summary": page_obj.page_summary,
            "character_updates": [cu.model_dump() for cu in page_obj.character_updates],
            "ending_tone": page_obj.ending_tone,
        }
        cached_by_name[page_path.name] = page_record
        previous_page_tail = _update_rolling_state(
            page_record, story_history, known_characters
        )

        ordered_pages = [
            cached_by_name[p.name] for p in page_paths if p.name in cached_by_name
        ]
        cache_path.write_text(
            json.dumps(
                {"reading_order": reading_order, "pages": ordered_pages},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        log_progress("Page", idx + 1, total, start_time, f"{len(panels_out)} panel(s)")

    return [cached_by_name[p.name] for p in page_paths]


# ---------------------------------------------------------------------------
# Stage 3: Cast Bible & Script Direction (Gemini)
# ---------------------------------------------------------------------------
def direct_script_with_gemini(
    raw_pages: list[dict],
    work_dir: Path,
    reading_order: str,
) -> dict:
    """Normalize speakers, assign Kokoro voices, and clean dialogue via Gemini."""
    print("[3/5] Directing cast bible & script with Gemini...", flush=True)
    cache_path = work_dir / "directed_script.json"
    target_names = [p["page_name"] for p in raw_pages]

    if cache_path.exists():
        try:
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
            saved_names = [p["page_name"] for p in saved.get("pages", [])]
            if (
                saved.get("reading_order") == reading_order
                and len(saved_names) >= len(target_names)
                and saved_names[: len(target_names)] == target_names
            ):
                print("      Reusing cached script from directed_script.json.", flush=True)
                return {
                    "reading_order": reading_order,
                    "cast_bible": saved.get("cast_bible", {}),
                    "pages": saved["pages"][: len(target_names)],
                }
        except Exception:
            pass

    compact_lines = []
    for p_idx, page in enumerate(raw_pages):
        for pnl_idx, pnl in enumerate(page["panels"]):
            for l_idx, ln in enumerate(pnl.get("lines", [])):
                compact_lines.append(
                    {
                        "page_index": p_idx,
                        "panel_index": pnl_idx,
                        "line_index": l_idx,
                        "speaker_hint": ln.get("speaker_hint", "Unknown"),
                        "line_type": ln.get("line_type", "dialogue"),
                        "emotion": ln.get("emotion", "neutral"),
                        "text": ln.get("text", ""),
                    }
                )

    if not compact_lines:
        result = {"reading_order": reading_order, "cast_bible": {}, "pages": raw_pages}
        cache_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print("      No dialogue lines to direct.", flush=True)
        return result

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key)
    prompt = (
        "You are an expert voice director for a manga/comic motion-comic adaptation.\n"
        "Given the extracted comic lines below, you must:\n"
        "1. Normalize speaker_hint into consistent character IDs across the whole chapter (use 'Narrator' for narration).\n"
        f"2. Assign each character a distinct Kokoro-82M voice ONLY from this pool: {VOICE_POOL}.\n"
        f"   Always reserve '{NARRATOR_VOICE}' exclusively for 'Narrator'.\n"
        "3. Clean up broken comic hyphenation, OCR artifacts, and ALL-CAPS shouting into natural spoken English.\n"
        "4. Assign 'speed' (float between 0.90 and 1.15) and 'pause_after_sec' (float between 0.25 and 0.60) per line based on emotion.\n"
        "5. Return cast_bible (list of {speaker_id, voice}) and directed_lines (list of {page_index, panel_index, line_index, speaker_id, voice, clean_text, speed, pause_after_sec}) for EVERY input line.\n\n"
        f"INPUT LINES ({len(compact_lines)} total):\n"
        + json.dumps(compact_lines, ensure_ascii=False)
    )

    print(f"      Sending {len(compact_lines)} line(s) for cast & pacing direction...", flush=True)
    t0 = time.monotonic()
    parsed_result: CastDirectionResult | None = None
    last_err: Exception | None = None

    for model_name in GEMINI_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=CastDirectionResult,
                    temperature=0.2,
                ),
            )
            parsed_result = (
                resp.parsed
                if resp.parsed is not None
                else CastDirectionResult.model_validate_json(resp.text)
            )
            print(f"      Directed via {model_name} in {time.monotonic() - t0:.1f}s.", flush=True)
            break
        except Exception as exc:
            last_err = exc
            print(f"      Gemini model {model_name} failed ({exc}); trying fallback...", flush=True)

    if parsed_result is None:
        raise RuntimeError(f"All Gemini models failed in Stage 3: {last_err}")

    cast_bible: dict[str, str] = {}
    for member in parsed_result.cast_bible:
        spk = member.speaker_id.strip() or "Speaker"
        voice = member.voice.strip()
        if spk.lower() == "narrator":
            cast_bible[spk] = NARRATOR_VOICE
        elif voice in VOICE_POOL and voice != NARRATOR_VOICE:
            cast_bible[spk] = voice
        else:
            cast_bible[spk] = "am_adam"

    directed_lookup: dict[tuple[int, int, int], DirectedLine] = {
        (dl.page_index, dl.panel_index, dl.line_index): dl
        for dl in parsed_result.directed_lines
    }

    directed_pages = json.loads(json.dumps(raw_pages))
    for p_idx, page in enumerate(directed_pages):
        for pnl_idx, pnl in enumerate(page["panels"]):
            new_lines = []
            for l_idx, ln in enumerate(pnl.get("lines", [])):
                dl = directed_lookup.get((p_idx, pnl_idx, l_idx))
                spk = (dl.speaker_id if dl else None) or ln.get("speaker_hint") or "Speaker"
                if ln.get("line_type") == "narration":
                    spk = "Narrator"
                voice = (dl.voice if dl else None) or cast_bible.get(spk, "am_adam")
                if spk.lower() == "narrator":
                    voice = NARRATOR_VOICE
                elif voice not in VOICE_POOL:
                    voice = "am_adam"
                cast_bible.setdefault(spk, voice)

                clean_text = ((dl.clean_text if dl else None) or ln.get("text") or "").strip()
                if not clean_text:
                    continue
                speed = max(0.90, min(1.15, float(dl.speed if dl else 1.0)))
                pause_after = max(0.25, min(0.60, float(dl.pause_after_sec if dl else 0.35)))

                new_lines.append(
                    {
                        "speaker_id": spk,
                        "voice": voice,
                        "line_type": ln.get("line_type", "dialogue"),
                        "emotion": ln.get("emotion", "neutral"),
                        "text": clean_text,
                        "speed": round(speed, 2),
                        "pause_after_sec": round(pause_after, 2),
                    }
                )
            pnl["lines"] = new_lines

    result = {
        "reading_order": reading_order,
        "cast_bible": cast_bible,
        "pages": directed_pages,
    }
    cache_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      Cast bible ({len(cast_bible)} voices): {cast_bible}", flush=True)
    return result


# ---------------------------------------------------------------------------
# Stage 4: Local Multi-Voice TTS Synthesis (Kokoro-82M)
# ---------------------------------------------------------------------------
def _line_cache_path(work_dir: Path, index: int, ln: dict) -> Path:
    """Return content-hashed cache path line_{i}_{hash8}.wav for a directed line."""
    sig = f"{ln['voice']}|{ln['speed']:.2f}|{ln.get('line_type', 'dialogue')}|{ln['text']}"
    hash8 = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:8]
    return work_dir / f"line_{index}_{hash8}.wav"


def synthesize_tts(directed_script: dict, work_dir: Path) -> list[dict]:
    """Synthesize every line to work_dir/line_{i}_{hash8}.wav and attach durations."""
    print("[4/5] Synthesizing multi-voice TTS with Kokoro-82M...", flush=True)

    flat_lines: list[dict] = [
        ln
        for page in directed_script["pages"]
        for pnl in page["panels"]
        for ln in pnl.get("lines", [])
    ]

    total = len(flat_lines)
    if total == 0:
        print("      No dialogue lines found; skipping TTS synthesis.", flush=True)
        return directed_script["pages"]

    need_synth = any(
        not _line_cache_path(work_dir, i, ln).exists()
        or _line_cache_path(work_dir, i, ln).stat().st_size == 0
        for i, ln in enumerate(flat_lines)
    )

    pipe_a: KPipeline | None = None
    pipe_b: KPipeline | None = None
    if need_synth:
        pipe_a = KPipeline(lang_code="a")
        if any(ln["voice"].startswith("b") for ln in flat_lines):
            pipe_b = KPipeline(lang_code="b")

    start_time = time.monotonic()
    line_counter = 0
    for page in directed_script["pages"]:
        for pnl in page["panels"]:
            for ln in pnl.get("lines", []):
                wav_path = _line_cache_path(work_dir, line_counter, ln)
                if wav_path.exists() and wav_path.stat().st_size > 0:
                    status = "cached"
                else:
                    voice = ln["voice"]
                    pipeline = pipe_b if (voice.startswith("b") and pipe_b is not None) else pipe_a
                    assert pipeline is not None

                    chunks = []
                    for _, _, audio in pipeline(ln["text"], voice=voice, speed=ln["speed"]):
                        if audio is not None and len(audio) > 0:
                            chunks.append(np.asarray(audio, dtype=np.float32))

                    if chunks:
                        audio_arr = np.concatenate(chunks)
                    else:
                        audio_arr = np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)

                    if ln.get("line_type") == "thought":
                        raw_tmp = work_dir / f"_raw_line_{line_counter}.wav"
                        sf.write(str(raw_tmp), audio_arr, SAMPLE_RATE)
                        run_cmd(
                            [
                                "ffmpeg",
                                "-y",
                                "-i",
                                str(raw_tmp),
                                "-af",
                                "highpass=f=300,lowpass=f=3000,aecho=0.8:0.88:45:0.35",
                                "-ar",
                                str(SAMPLE_RATE),
                                str(wav_path),
                            ],
                            f"Thought filter for line {line_counter}",
                        )
                        raw_tmp.unlink(missing_ok=True)
                    else:
                        sf.write(str(wav_path), audio_arr, SAMPLE_RATE)
                    status = f"synthesized ({ln['voice']})"

                info = sf.info(str(wav_path))
                ln["wav_path"] = str(wav_path)
                ln["duration_sec"] = float(info.duration)
                line_counter += 1
                log_progress("Line", line_counter, total, start_time, status)

    return directed_script["pages"]


# ---------------------------------------------------------------------------
# Stage 5: 16:9 Landscape Motion Video & Audio Mix
# ---------------------------------------------------------------------------
def _prepare_panel_layers(page_bgr: np.ndarray, box_2d: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Create 1920x1080 blurred darkened background and fitted foreground panel."""
    h, w = page_bgr.shape[:2]

    scale_bg = max(VIDEO_WIDTH / w, VIDEO_HEIGHT / h)
    bg_w, bg_h = int(math.ceil(w * scale_bg)), int(math.ceil(h * scale_bg))
    bg_resized = cv2.resize(page_bgr, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
    x0 = (bg_w - VIDEO_WIDTH) // 2
    y0 = (bg_h - VIDEO_HEIGHT) // 2
    bg_crop = bg_resized[y0 : y0 + VIDEO_HEIGHT, x0 : x0 + VIDEO_WIDTH]
    bg_blur = cv2.GaussianBlur(bg_crop, (61, 61), 0)
    bg_dark = (bg_blur.astype(np.float32) * 0.30).astype(np.uint8)

    ymin, xmin, ymax, xmax = box_2d
    pad_y = int(0.02 * h)
    pad_x = int(0.02 * w)
    py1 = max(0, int((ymin / 1000.0) * h) - pad_y)
    px1 = max(0, int((xmin / 1000.0) * w) - pad_x)
    py2 = min(h, int((ymax / 1000.0) * h) + pad_y)
    px2 = min(w, int((xmax / 1000.0) * w) + pad_x)
    panel_crop = page_bgr[py1:py2, px1:px2]

    ph, pw = panel_crop.shape[:2]
    max_w = int(VIDEO_WIDTH * 0.92)
    max_h = int(VIDEO_HEIGHT * 0.92)
    fit_scale = min(max_w / max(pw, 1), max_h / max(ph, 1))
    fg_w = max(2, int(pw * fit_scale))
    fg_h = max(2, int(ph * fit_scale))
    fg_base = cv2.resize(panel_crop, (fg_w, fg_h), interpolation=cv2.INTER_LANCZOS4)

    return bg_dark, fg_base


def _render_ken_burns_clip(
    bg_dark: np.ndarray,
    fg_base: np.ndarray,
    duration_sec: float,
    out_mp4: Path,
    encoder_args: list[str],
) -> None:
    """Render a smooth 1.00x -> 1.06x zoom-in panel clip via FFmpeg rawvideo pipe."""
    total_frames = max(1, int(round(duration_sec * VIDEO_FPS)))
    fg_h, fg_w = fg_base.shape[:2]
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-r",
        str(VIDEO_FPS),
        "-i",
        "-",
        *encoder_args,
        "-pix_fmt",
        "yuv420p",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for f_idx in range(total_frames):
            t = f_idx / max(1, total_frames - 1)
            zoom = ZOOM_START + (ZOOM_END - ZOOM_START) * t

            zw = max(2, int(round(fg_w * zoom)))
            zh = max(2, int(round(fg_h * zoom)))
            zoomed = cv2.resize(fg_base, (zw, zh), interpolation=cv2.INTER_LINEAR)

            frame = bg_dark.copy()
            src_x0 = max(0, (zw - VIDEO_WIDTH) // 2)
            src_y0 = max(0, (zh - VIDEO_HEIGHT) // 2)
            copy_w = min(zw, VIDEO_WIDTH)
            copy_h = min(zh, VIDEO_HEIGHT)
            dst_x0 = max(0, (VIDEO_WIDTH - copy_w) // 2)
            dst_y0 = max(0, (VIDEO_HEIGHT - copy_h) // 2)

            frame[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = zoomed[
                src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
            ]
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()

    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        tmp_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg Ken Burns render failed for {out_mp4}:\n{stderr_out[-1000:]}")
    tmp_mp4.replace(out_mp4)


def _concat_with_crossfade(
    clip_paths: list[Path],
    panel_durations: list[float],
    out_mp4: Path,
    work_dir: Path,
    encoder_args: list[str],
) -> None:
    """Concatenate panel clips with 0.3s crossfades, chunked for large chapters."""
    if len(clip_paths) == 1:
        shutil.copy2(clip_paths[0], out_mp4)
        return

    def _xfade_group(paths: list[Path], durs: list[float], dst: Path) -> float:
        if len(paths) == 1:
            shutil.copy2(paths[0], dst)
            return durs[0]

        cmd = ["ffmpeg", "-y"]
        for p in paths:
            cmd.extend(["-i", str(p)])

        filter_parts = []
        offset = 0.0
        prev_label = "[0:v]"
        for i in range(1, len(paths)):
            offset += durs[i - 1]
            out_label = f"[v{i}]" if i < len(paths) - 1 else "[vout]"
            filter_parts.append(
                f"{prev_label}[{i}:v]xfade=transition=fade:duration={CROSSFADE_SEC:.3f}:offset={offset:.3f}{out_label}"
            )
            prev_label = out_label

        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[vout]",
                *encoder_args,
                "-pix_fmt",
                "yuv420p",
                str(dst),
            ]
        )
        run_cmd(cmd, f"Crossfade concat -> {dst.name}")
        return sum(durs)

    chunk_size = 15
    if len(clip_paths) <= chunk_size:
        print("      Crossfading Chunk 1/1...", flush=True)
        _xfade_group(clip_paths, panel_durations, out_mp4)
        return

    num_chunks = math.ceil(len(clip_paths) / chunk_size)
    chunk_paths: list[Path] = []
    chunk_durs: list[float] = []
    for c_idx, start_idx in enumerate(range(0, len(clip_paths), chunk_size), start=1):
        print(f"      Crossfading Chunk {c_idx}/{num_chunks}...", flush=True)
        sub_paths = clip_paths[start_idx : start_idx + chunk_size]
        sub_durs = panel_durations[start_idx : start_idx + chunk_size]
        chunk_mp4 = work_dir / f"_chunk_{c_idx}.mp4"
        total_d = _xfade_group(sub_paths, sub_durs, chunk_mp4)
        chunk_paths.append(chunk_mp4)
        chunk_durs.append(total_d)

    print("      Merging crossfaded chunks into master video...", flush=True)
    _xfade_group(chunk_paths, chunk_durs, out_mp4)


def _find_bgm_tracks() -> dict[str, Path]:
    """Scan Drive bgm/ folder for mood tracks (action, suspense, calm, sad)."""
    tracks: dict[str, Path] = {}
    if not DRIVE_BGM_DIR.exists():
        return tracks
    for mood in ("action", "suspense", "calm", "sad"):
        for ext in (".mp3", ".wav", ".m4a", ".ogg"):
            candidate = DRIVE_BGM_DIR / f"{mood}{ext}"
            if candidate.exists():
                tracks[mood] = candidate
                break
    return tracks


def _build_bgm_track(
    panel_timeline: list[tuple[float, str]],
    total_duration: float,
    bgm_tracks: dict[str, Path],
    out_wav: Path,
    work_dir: Path,
) -> bool:
    """Create a mood-matched BGM WAV spanning total_duration, or return False if none."""
    if not bgm_tracks:
        return False

    fallback_track = next(iter(bgm_tracks.values()))
    segments: list[tuple[str, float]] = []
    for dur, mood in panel_timeline:
        resolved_mood = mood if mood in bgm_tracks else "fallback"
        if segments and segments[-1][0] == resolved_mood:
            segments[-1] = (resolved_mood, segments[-1][1] + dur)
        else:
            segments.append((resolved_mood, dur))

    seg_wavs: list[Path] = []
    for idx, (mood_key, seg_dur) in enumerate(segments):
        src = bgm_tracks.get(mood_key, fallback_track)
        seg_wav = work_dir / f"_bgm_seg_{idx}.wav"
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                str(src),
                "-t",
                f"{seg_dur:.3f}",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                "-af",
                f"volume=0.35,afade=t=in:st=0:d=0.4,afade=t=out:st={max(0.0, seg_dur - 0.4):.3f}:d=0.4",
                str(seg_wav),
            ],
            f"BGM segment {idx}",
        )
        seg_wavs.append(seg_wav)

    if len(seg_wavs) == 1:
        shutil.copy2(seg_wavs[0], out_wav)
    else:
        concat_list = work_dir / "_bgm_concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p}'" for p in seg_wavs),
            encoding="utf-8",
        )
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-t",
                f"{total_duration:.3f}",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                str(out_wav),
            ],
            "Concatenate BGM segments",
        )
    return True


def render_motion_comic(
    pages: list[dict],
    work_dir: Path,
    chapter_stem: str,
    is_preview: bool,
    encoder_args: list[str],
) -> Path:
    """Render panel Ken Burns clips, stitch audio, duck BGM, and mux final MP4."""
    print("[5/5] Rendering 16:9 Ken Burns video & audio mix...", flush=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    panels_dir = work_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    panel_records: list[dict] = []
    for page in pages:
        page_bgr = cv2.imread(page["page_path"])
        if page_bgr is None:
            raise RuntimeError(f"Failed to read page image: {page['page_path']}")
        for pnl in page["panels"]:
            lines = pnl.get("lines", [])
            speech_dur = sum(ln["duration_sec"] + ln["pause_after_sec"] for ln in lines)
            panel_dur = max(MIN_PANEL_SEC, speech_dur)
            panel_records.append(
                {
                    "page_bgr": page_bgr,
                    "box_2d": pnl["box_2d"],
                    "scene_mood": pnl.get("scene_mood", "calm"),
                    "lines": lines,
                    "panel_dur": panel_dur,
                }
            )

    total_panels = len(panel_records)
    if total_panels == 0:
        raise RuntimeError("No panels to render.")

    clip_paths: list[Path] = []
    panel_durations: list[float] = []
    panel_timeline: list[tuple[float, str]] = []
    start_time = time.monotonic()

    for idx, rec in enumerate(panel_records):
        is_last = idx == total_panels - 1
        render_dur = rec["panel_dur"] + (0.0 if is_last else CROSSFADE_SEC)
        clip_path = panels_dir / f"panel_{idx:04d}.mp4"

        if clip_path.exists() and clip_path.stat().st_size > 0:
            status = "cached"
        else:
            bg_dark, fg_base = _prepare_panel_layers(rec["page_bgr"], rec["box_2d"])
            _render_ken_burns_clip(bg_dark, fg_base, render_dur, clip_path, encoder_args)
            status = f"rendered ({render_dur:.1f}s)"

        clip_paths.append(clip_path)
        panel_durations.append(rec["panel_dur"])
        panel_timeline.append((rec["panel_dur"], rec["scene_mood"]))
        log_progress("Panel", idx + 1, total_panels, start_time, status)

    master_video = work_dir / "master_video.mp4"
    _concat_with_crossfade(clip_paths, panel_durations, master_video, work_dir, encoder_args)

    total_duration = sum(panel_durations)
    total_samples = int(math.ceil(total_duration * SAMPLE_RATE)) + SAMPLE_RATE
    dialogue_buf = np.zeros(total_samples, dtype=np.float32)

    cursor_sec = 0.0
    for rec in panel_records:
        line_cursor = cursor_sec
        for ln in rec["lines"]:
            wav_data, _ = sf.read(ln["wav_path"], dtype="float32")
            if wav_data.ndim > 1:
                wav_data = wav_data.mean(axis=1)
            start_sample = int(round(line_cursor * SAMPLE_RATE))
            end_sample = min(len(dialogue_buf), start_sample + len(wav_data))
            if end_sample > start_sample:
                dialogue_buf[start_sample:end_sample] += wav_data[: end_sample - start_sample]
            line_cursor += ln["duration_sec"] + ln["pause_after_sec"]
        cursor_sec += rec["panel_dur"]

    dialogue_buf = np.clip(dialogue_buf[: int(round(total_duration * SAMPLE_RATE))], -1.0, 1.0)
    dialogue_wav = work_dir / "dialogue_track.wav"
    sf.write(str(dialogue_wav), dialogue_buf, SAMPLE_RATE)

    bgm_tracks = _find_bgm_tracks()
    bgm_wav = work_dir / "bgm_track.wav"
    final_audio = work_dir / "final_audio.wav"

    if _build_bgm_track(panel_timeline, total_duration, bgm_tracks, bgm_wav, work_dir):
        print("      Mixing dialogue + BGM with FFmpeg sidechaincompress ducking...", flush=True)
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(dialogue_wav),
                "-i",
                str(bgm_wav),
                "-filter_complex",
                "[0:a]aformat=channel_layouts=stereo,asplit=2[dlg][sc];"
                "[1:a][sc]sidechaincompress=threshold=0.02:ratio=3.5:attack=25:release=280[ducked];"
                "[dlg][ducked]amix=inputs=2:duration=first:normalize=0[aout]",
                "-map",
                "[aout]",
                "-ar",
                str(SAMPLE_RATE),
                str(final_audio),
            ],
            "BGM sidechain ducking mix",
        )
    else:
        print("      No BGM tracks found in Drive bgm/; using dialogue track only.", flush=True)
        shutil.copy2(dialogue_wav, final_audio)

    suffix = "_preview.mp4" if is_preview else "_motion_comic.mp4"
    final_mp4 = OUTPUT_ROOT / f"{chapter_stem}{suffix}"

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(master_video),
            "-i",
            str(final_audio),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(final_mp4),
        ],
        "Mux final video and audio",
    )

    if Path("/content/drive/MyDrive").exists():
        DRIVE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        drive_dst = DRIVE_OUTPUT_DIR / final_mp4.name
        shutil.copy2(final_mp4, drive_dst)
        print(f"      Auto-copied output to Google Drive: {drive_dst}", flush=True)

    print(f"Done! Output saved to: {final_mp4}", flush=True)
    return final_mp4


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="16:9 Style A Manga Motion Comic Pipeline")
    parser.add_argument("--input", required=True, help="Path to chapter folder, .cbz, or .pdf")
    parser.add_argument("--reading-order", choices=["rtl", "ltr"], default="rtl")
    parser.add_argument("--test-pages", type=int, default=0, help="0 = full chapter")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    encoder_args = detect_video_encoder()

    chapter_stem = sanitize_stem(input_path.stem)
    work_dir = WORK_ROOT / chapter_stem
    work_dir.mkdir(parents=True, exist_ok=True)

    page_paths = extract_pages(input_path, work_dir / "pages", args.test_pages)
    raw_pages = analyze_pages_with_gemini(page_paths, work_dir, args.reading_order)
    directed_script = direct_script_with_gemini(raw_pages, work_dir, args.reading_order)
    pages_with_audio = synthesize_tts(directed_script, work_dir)
    render_motion_comic(
        pages_with_audio,
        work_dir,
        chapter_stem,
        is_preview=(args.test_pages > 0),
        encoder_args=encoder_args,
    )


if __name__ == "__main__":
    main()
