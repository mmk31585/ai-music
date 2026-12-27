"""
Persian-aware forced alignment for trusted plain lyrics onto word timestamps.

Bridges the gap between ASR word-level timings (e.g. faster-whisper with
``word_timestamps=True`` and ``vad_filter=False``) and an official lyric sheet
without overwriting the official words with ASR mishearings.

Pure stdlib so it runs identically on both the slim Vercel API and the
Docker ML worker.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TimedWord:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class AlignedLine:
    start: float
    end: float
    text: str
    confidence: float
    anchored: bool


def normalize_for_align(text: str) -> str:
    """Normalize Persian/Arabic/Latin text for fuzzy alignment."""
    if not text:
        return ""
    s = text.lower()
    s = s.replace("\u200c", " ")  # ZWNJ -> space
    s = s.replace("ي", "ی").replace("ك", "ک").replace("ة", "ه").replace("ؤ", "و")
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    s = re.sub(r"[\u064b-\u065f\u0670]", "", s)  # strip diacritics
    s = re.sub(r"[^\w\s\u0600-\u06ff]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def format_lrc_timestamp(seconds: float) -> str:
    clamped = max(0.0, seconds)
    mins = int(clamped // 60)
    secs = clamped - mins * 60
    return f"[{mins:02d}:{secs:05.2f}]"


def align_lyrics_to_words(
    plain_lyrics: str,
    words: list[TimedWord],
    duration_seconds: float = 0.0,
    min_score: float = 0.42,
) -> list[AlignedLine]:
    """Monotonically anchor official lyric lines onto ASR word timestamps.

    Unmatched lines are smoothly interpolated between surrounding anchored
    lines so timestamps never jump backward or drift uncontrollably.
    """
    raw_lines = [ln.strip() for ln in plain_lyrics.splitlines() if ln.strip()]
    if not raw_lines:
        return []

    clean_words = [w for w in words if w.text.strip() and w.end >= w.start]
    if not clean_words:
        # No audio timings available -> proportional fallback across duration
        total = duration_seconds if duration_seconds > 20 else float(len(raw_lines) * 4 + 12)
        intro = min(8.0, total * 0.07)
        outro = min(6.0, total * 0.06)
        usable = max(float(len(raw_lines) * 1.5), total - intro - outro)
        step = usable / len(raw_lines)
        return [
            AlignedLine(
                start=intro + i * step,
                end=intro + (i + 1) * step,
                text=ln,
                confidence=0.0,
                anchored=False,
            )
            for i, ln in enumerate(raw_lines)
        ]

    norm_words = [normalize_for_align(w.text) for w in clean_words]
    n_words = len(clean_words)
    cursor = 0

    anchors: list[AlignedLine | None] = [None] * len(raw_lines)

    for line_idx, line in enumerate(raw_lines):
        norm_line = normalize_for_align(line)
        if not norm_line:
            continue
        target_tokens = norm_line.split()
        win_len = max(1, len(target_tokens))
        search_end = min(n_words, cursor + max(24, win_len * 5))

        best_score = 0.0
        best_span: tuple[int, int] | None = None

        for i in range(cursor, search_end):
            # Evaluate window sizes around target token length
            for span_len in range(max(1, win_len - 2), min(n_words - i, win_len + 3) + 1):
                j = i + span_len
                cand = " ".join(norm_words[i:j]).strip()
                if not cand:
                    continue
                ratio = difflib.SequenceMatcher(None, norm_line, cand).ratio()
                # Mild bias toward earlier monotonic matches
                penalty = min(0.08, (i - cursor) * 0.0025)
                score = ratio - penalty
                if score > best_score:
                    best_score = score
                    best_span = (i, j)

        if best_span is not None and best_score >= min_score:
            si, ej = best_span
            anchors[line_idx] = AlignedLine(
                start=clean_words[si].start,
                end=clean_words[ej - 1].end,
                text=line,
                confidence=round(min(1.0, best_score), 3),
                anchored=True,
            )
            cursor = max(cursor, ej)

    # Interpolate any unanchored lines monotonically between known anchors
    audio_start = clean_words[0].start
    audio_end = max(clean_words[-1].end, duration_seconds if duration_seconds > 0 else 0.0)
    results: list[AlignedLine] = []

    i = 0
    while i < len(raw_lines):
        if anchors[i] is not None:
            results.append(anchors[i])  # type: ignore[arg-type]
            i += 1
            continue

        # Find contiguous gap [i, j)
        j = i
        while j < len(raw_lines) and anchors[j] is None:
            j += 1

        prev_end = results[-1].end if results else audio_start
        next_start = anchors[j].start if j < len(raw_lines) and anchors[j] is not None else audio_end
        if next_start <= prev_end:
            next_start = prev_end + float(j - i) * 3.0

        gap_count = j - i
        step = (next_start - prev_end) / float(gap_count)
        for k in range(gap_count):
            t0 = prev_end + k * step
            t1 = prev_end + (k + 1) * step
            results.append(
                AlignedLine(
                    start=t0,
                    end=t1,
                    text=raw_lines[i + k],
                    confidence=0.2,
                    anchored=False,
                )
            )
        i = j

    return results


def render_aligned_lrc(lines: list[AlignedLine]) -> str:
    return "\n".join(f"{format_lrc_timestamp(ln.start)} {ln.text}" for ln in lines)
