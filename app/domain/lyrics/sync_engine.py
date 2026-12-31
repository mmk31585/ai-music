"""
Multi-tier audio-to-lyrics synchronization engine.

Waterfall:
  1. **Verified LRCLIB lookup** (with Persian/English normalization, version
     suffix stripping, strict multi-factor scoring, and optional mapping of
     official ``plain_text`` lines onto LRCLIB's exact timestamps).
  2. **Cloud ASR / local faster-whisper + global DP forced alignment** when
     ``audio_url`` is supplied and an ASR provider is available:
       - Groq Whisper (``GROQ_API_KEY``) — ``whisper-large-v3``
       - OpenAI Whisper (``OPENAI_API_KEY``) — ``whisper-1``
       - Deepgram (``DEEPGRAM_API_KEY``) — ``nova-2``
       - Local ``faster-whisper`` (when installed in Docker ML worker)
  3. **Real audio energy/silence envelope fallback** (pure Python WAV/MP3)
     when ``audio_url`` was downloaded but no ASR provider is configured or
     ASR failed — detects real duration, intro silence, outro fade, and
     instrumental breaks.
  4. **Stanza-aware text-weighted LRC fallback** when no audio analysis is
     available.

Uses only stdlib + ``httpx`` so it runs cleanly on Vercel Python 3.12
serverless with zero heavy ML dependencies.
"""

from __future__ import annotations

import difflib
import ipaddress
import logging
import os
import re
import tempfile
from urllib.parse import urlparse

import httpx

from app.config import Settings
from app.config import settings as default_settings
from app.domain.intelligence.schemas import LyricsSyncRequest, LyricsSyncResponse
from app.domain.lyrics.audio_envelope import (
    AudioEnvelope,
    analyze_audio_envelope,
    compute_active_regions,
)
from app.domain.lyrics.forced_aligner import (
    TimedWord,
    align_lyrics_to_words,
    alignment_stats,
    expand_segments_to_words,
    format_lrc_timestamp,
    normalize_for_align,
    render_aligned_lrc,
)

logger = logging.getLogger(__name__)

_LRC_LINE_RE = re.compile(r"^\s*\[(\d{1,3}):(\d{2}(?:\.\d{1,3})?)\]\s*(.*)$")
_VERSION_SUFFIX_RE = re.compile(
    r"\s*[\(\[](?:slowed|sped\s*up|reverb|live|acoustic|remix|instrumental|"
    r"demo|cover|official|video|audio|lyrics?|remaster(?:ed)?|version|ver\.?|"
    r"edit|radio\s*edit|extended|original|feat\.?[^\)\]]*|ft\.?[^\)\]]*)[^\)\]]*[\)\]]",
    re.IGNORECASE,
)
_FEAT_TAIL_RE = re.compile(r"\s+(?:feat\.?|ft\.?|featuring)\s+.*$", re.IGNORECASE)
_DIGIT_TRANSLATION = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_BLOCKED_METADATA_HOSTS = frozenset({"169.254.169.254", "metadata.google.internal"})


# ── Text helpers ───────────────────────────────────────────────────────


def _to_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def _norm_text(s: str) -> str:
    if not s:
        return ""
    s = s.lower().translate(_DIGIT_TRANSLATION)
    s = s.replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    s = re.sub(r"[\u064b-\u065f\u0670]", "", s)
    s = re.sub(r"[^\w\s\u0600-\u06ff]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _text_sim(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _lyrics_overlap(plain_a: str, plain_b: str) -> float:
    if not plain_a or not plain_b:
        return 0.0
    tokens_a = {w for w in _norm_text(plain_a).split() if len(w) > 2}
    tokens_b = {w for w in _norm_text(plain_b).split() if len(w) > 2}
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / float(max(1, min(len(tokens_a), len(tokens_b))))


def _clean_query_variant(text: str) -> str:
    if not text:
        return ""
    cleaned = text.translate(_DIGIT_TRANSLATION)
    cleaned = _VERSION_SUFFIX_RE.sub("", cleaned)
    cleaned = _FEAT_TAIL_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _build_query_variants(title: str, artist: str) -> list[tuple[str, str]]:
    variants: list[tuple[str, str]] = []
    for t, a in (
        (title.strip(), artist.strip()),
        (_clean_query_variant(title), _clean_query_variant(artist)),
        (_clean_query_variant(title), artist.strip()),
    ):
        if t and (t, a) not in variants:
            variants.append((t, a))
    return variants


# ── Tier 1: LRCLIB lookup & official-text timestamp mapping ────────────


def parse_lrc_lines(lrc_content: str) -> list[tuple[float, str]]:
    """Parse ``[mm:ss.xx] text`` lines into sorted ``(seconds, text)`` pairs."""
    parsed: list[tuple[float, str]] = []
    for raw in lrc_content.splitlines():
        m = _LRC_LINE_RE.match(raw)
        if not m:
            continue
        mins = int(m.group(1))
        secs = float(m.group(2))
        text = m.group(3).strip()
        if text:
            parsed.append((mins * 60.0 + secs, text))
    parsed.sort(key=lambda item: item[0])
    return parsed


def map_official_text_onto_lrc(
    synced_lrc: str,
    official_plain_text: str,
    min_match_ratio: float = 0.72,
) -> str:
    """Preserve clean official lyric spelling onto LRCLIB's exact timestamps.

    Only replaces text when the official lines match LRCLIB lines closely;
    otherwise returns the original ``synced_lrc`` untouched.
    """
    official_lines = [ln.strip() for ln in official_plain_text.splitlines() if ln.strip()]
    lrc_entries = parse_lrc_lines(synced_lrc)
    if not official_lines or not lrc_entries:
        return synced_lrc

    # Direct 1:1 mapping when line counts match and average similarity is strong
    if len(official_lines) == len(lrc_entries):
        sims = [
            difflib.SequenceMatcher(
                None,
                normalize_for_align(off),
                normalize_for_align(lrc_txt),
            ).ratio()
            for off, (_, lrc_txt) in zip(official_lines, lrc_entries)
        ]
        if sims and (sum(sims) / len(sims)) >= min_match_ratio and min(sims) >= 0.35:
            return "\n".join(
                f"{format_lrc_timestamp(ts)} {off}"
                for (ts, _), off in zip(lrc_entries, official_lines)
            )
        return synced_lrc

    # Tolerate small line-count differences (e.g., extra blank/ad-lib line) via SequenceMatcher
    if abs(len(official_lines) - len(lrc_entries)) > max(2, int(len(lrc_entries) * 0.15)):
        return synced_lrc

    norm_off = [normalize_for_align(ln) for ln in official_lines]
    norm_lrc = [normalize_for_align(txt) for _, txt in lrc_entries]
    sm = difflib.SequenceMatcher(None, norm_off, norm_lrc)
    mapped: list[str] = []
    matched_count = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for oi, li in zip(range(i1, i2), range(j1, j2)):
                mapped.append(f"{format_lrc_timestamp(lrc_entries[li][0])} {official_lines[oi]}")
                matched_count += 1
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for oi, li in zip(range(i1, i2), range(j1, j2)):
                sim = difflib.SequenceMatcher(None, norm_off[oi], norm_lrc[li]).ratio()
                if sim >= 0.55:
                    ts = format_lrc_timestamp(lrc_entries[li][0])
                    mapped.append(f"{ts} {official_lines[oi]}")
                    matched_count += 1
                else:
                    return synced_lrc
        else:
            # Structural mismatch — safer to keep original LRCLIB timestamps & text
            return synced_lrc

    if matched_count / float(len(lrc_entries)) >= min_match_ratio:
        return "\n".join(mapped)
    return synced_lrc


def score_lrclib_candidate(
    item: dict[str, object],
    title: str,
    artist: str,
    duration_seconds: int,
    plain_text: str,
) -> float:
    """Strictly score an LRCLIB track candidate so wrong songs are rejected."""
    cand_title = str(item.get("trackName") or "")
    cand_artist = str(item.get("artistName") or "")
    cand_dur = _to_float(item.get("duration"))
    cand_plain = str(item.get("plainLyrics") or item.get("syncedLyrics") or "")

    # Compare against both original and cleaned title/artist variants
    t_sim = max(_text_sim(title, cand_title), _text_sim(_clean_query_variant(title), cand_title))
    if t_sim < 0.45:
        return 0.0
    score = t_sim * 45.0

    if artist:
        a_sim = max(
            _text_sim(artist, cand_artist),
            _text_sim(_clean_query_variant(artist), cand_artist),
        )
        if a_sim < 0.45:
            return 0.0  # hard-reject wrong artist
        score += a_sim * 35.0
    else:
        score += 10.0

    if duration_seconds > 0 and cand_dur > 0:
        diff = abs(cand_dur - float(duration_seconds))
        if diff <= 2.0:
            score += 20.0
        elif diff <= 5.0:
            score += 12.0
        elif diff <= 10.0:
            score += 5.0
        elif diff > 30.0:
            return 0.0  # hard-reject radio edits / wrong versions / wrong songs
        elif diff > 15.0:
            score -= 45.0  # reject misaligned duration even if text matches

    if plain_text and cand_plain:
        overlap = _lyrics_overlap(plain_text, cand_plain)
        score += overlap * 25.0
        if overlap < 0.20:
            score -= 25.0

    return score


async def fetch_lrclib(
    title: str,
    artist: str,
    duration_seconds: int,
    plain_text: str = "",
    client: httpx.AsyncClient | None = None,
) -> tuple[str, str, float]:
    """Query LRCLIB ``/api/get`` and ``/api/search`` with strict Persian-aware scoring.

    Returns ``(synced_lrc, plain_lyrics, best_score)``.
    """
    headers = {"User-Agent": "MUSE-AI-Service/1.0 (https://music-three-coral.vercel.app)"}
    variants = _build_query_variants(title, artist)
    if not variants:
        return "", "", 0.0

    async def _run(http: httpx.AsyncClient) -> tuple[str, str, float]:
        best_synced = ("", "", 0.0)
        best_plain = ("", 0.0)

        # 1. Exact lookup across normalized variants
        for q_title, q_artist in variants:
            params: dict[str, str | int] = {"track_name": q_title}
            if q_artist:
                params["artist_name"] = q_artist
            if duration_seconds > 0:
                params["duration"] = duration_seconds
            try:
                res = await http.get("https://lrclib.net/api/get", params=params, headers=headers)
                if res.status_code == 200:
                    data = res.json()
                    if isinstance(data, dict):
                        sc = score_lrclib_candidate(
                            data, title, artist, duration_seconds, plain_text
                        )
                        synced = str(data.get("syncedLyrics") or "").strip()
                        plain = str(data.get("plainLyrics") or "").strip()
                        if sc >= 55.0 and synced:
                            return synced, plain, sc
                        if sc >= 55.0 and plain and sc > best_plain[1]:
                            best_plain = (plain, sc)
            except Exception as exc:
                logger.debug("LRCLIB /api/get failed for %s: %s", q_title, exc)

        # 2. Scored fuzzy search (stop early on strong match)
        seen_queries: set[str] = set()
        for q_title, q_artist in variants:
            query = f"{q_artist} {q_title}".strip() if q_artist else q_title
            if query in seen_queries:
                continue
            seen_queries.add(query)
            try:
                res = await http.get(
                    "https://lrclib.net/api/search", params={"q": query}, headers=headers
                )
                if res.status_code != 200:
                    continue
                items = res.json()
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    sc = score_lrclib_candidate(item, title, artist, duration_seconds, plain_text)
                    synced = str(item.get("syncedLyrics") or "").strip()
                    plain = str(item.get("plainLyrics") or "").strip()
                    if synced and sc > best_synced[2]:
                        best_synced = (synced, plain, sc)
                    if plain and sc > best_plain[1]:
                        best_plain = (plain, sc)
                if best_synced[0] and best_synced[2] >= 80.0:
                    break
            except Exception as exc:
                logger.debug("LRCLIB /api/search failed for %s: %s", query, exc)

        if best_synced[0] and best_synced[2] >= 65.0:
            return best_synced[0], best_synced[1], best_synced[2]
        if best_plain[0] and best_plain[1] >= 65.0:
            return "", best_plain[0], best_plain[1]
        return "", "", 0.0

    if client is not None:
        return await _run(client)
    async with httpx.AsyncClient(timeout=8.0, headers=headers) as owned:
        return await _run(owned)


# ── Audio download (with size guard & basic URL safety) ────────────────


def _is_safe_audio_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in _BLOCKED_METADATA_HOSTS:
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local:
            return False
    except ValueError:
        pass
    return True


def _infer_audio_filename(url: str, content_type: str) -> str:
    path = urlparse(url).path.lower()
    for ext in (".mp3", ".wav", ".m4a", ".mp4", ".ogg", ".flac", ".webm"):
        if path.endswith(ext):
            return f"audio{ext}"
    ct = content_type.lower()
    if "wav" in ct:
        return "audio.wav"
    if "ogg" in ct:
        return "audio.ogg"
    if "flac" in ct:
        return "audio.flac"
    if "mp4" in ct or "m4a" in ct or "aac" in ct:
        return "audio.m4a"
    if "webm" in ct:
        return "audio.webm"
    return "audio.mp3"


async def download_audio_bytes(
    audio_url: str,
    cfg: Settings,
    client: httpx.AsyncClient | None = None,
) -> tuple[bytes, str, str]:
    """Download audio bytes from ``audio_url`` enforcing ``cfg.audio_max_bytes``.

    Returns ``(audio_bytes, filename, content_type)``.
    """
    if not _is_safe_audio_url(audio_url):
        raise ValueError("Invalid or disallowed audio_url")

    async def _stream_download(http: httpx.AsyncClient) -> tuple[bytes, str, str]:
        async with http.stream("GET", audio_url, follow_redirects=True) as resp:
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "audio/mpeg").split(";")[0].strip()
            content_length = resp.headers.get("content-length")
            if (
                content_length
                and content_length.isdigit()
                and int(content_length) > cfg.audio_max_bytes
            ):
                raise ValueError(f"Audio exceeds max allowed size ({cfg.audio_max_bytes} bytes)")

            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes(chunk_size=65536):
                total += len(chunk)
                if total > cfg.audio_max_bytes:
                    raise ValueError(
                        f"Audio exceeds max allowed size ({cfg.audio_max_bytes} bytes)"
                    )
                chunks.append(chunk)
            filename = _infer_audio_filename(str(resp.url), content_type)
            return b"".join(chunks), filename, content_type

    if client is not None:
        return await _stream_download(client)
    async with httpx.AsyncClient(timeout=cfg.audio_download_timeout_seconds) as owned:
        return await _stream_download(owned)


# ── Tier 2: Cloud ASR providers & local faster-whisper ─────────────────


def _parse_openai_compatible_words(
    payload: dict[str, object],
) -> tuple[list[TimedWord], list[tuple[float, float, str]]]:
    """Parse word & segment timings from Groq/OpenAI ``verbose_json`` response."""
    words: list[TimedWord] = []
    raw_words = payload.get("words")
    if isinstance(raw_words, list):
        for item in raw_words:
            if not isinstance(item, dict):
                continue
            text = str(item.get("word") or item.get("text") or "").strip()
            if not text:
                continue
            start = float(item.get("start") or 0.0)
            end = float(item.get("end") or start)
            words.append(TimedWord(start=start, end=max(start, end), text=text))

    segments: list[tuple[float, float, str]] = []
    raw_segments = payload.get("segments")
    if isinstance(raw_segments, list):
        for seg in raw_segments:
            if not isinstance(seg, dict):
                continue
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            start = float(seg.get("start") or 0.0)
            end = float(seg.get("end") or start)
            segments.append((start, max(start, end), text))
            if not raw_words and isinstance(seg.get("words"), list):
                for sw in seg["words"]:
                    if not isinstance(sw, dict):
                        continue
                    wt = str(sw.get("word") or sw.get("text") or "").strip()
                    if wt:
                        ws = float(sw.get("start") or 0.0)
                        we = float(sw.get("end") or ws)
                        words.append(TimedWord(start=ws, end=max(ws, we), text=wt))

    if not words and segments:
        words = expand_segments_to_words(segments)
    return words, segments


def _parse_deepgram_words(
    payload: dict[str, object],
) -> tuple[list[TimedWord], list[tuple[float, float, str]]]:
    """Parse word timings from Deepgram ``/v1/listen`` response."""
    results = payload.get("results")
    if not isinstance(results, dict):
        return [], []
    channels = results.get("channels")
    if not isinstance(channels, list) or not channels or not isinstance(channels[0], dict):
        return [], []
    alts = channels[0].get("alternatives")
    if not isinstance(alts, list) or not alts or not isinstance(alts[0], dict):
        return [], []

    alt0 = alts[0]
    raw_words = alt0.get("words")
    words: list[TimedWord] = []
    if isinstance(raw_words, list):
        for item in raw_words:
            if not isinstance(item, dict):
                continue
            text = str(item.get("punctuated_word") or item.get("word") or "").strip()
            if not text:
                continue
            start = float(item.get("start") or 0.0)
            end = float(item.get("end") or start)
            words.append(TimedWord(start=start, end=max(start, end), text=text))

    segments: list[tuple[float, float, str]] = []
    if words:
        # Group Deepgram words into line-like segments on pauses >= 0.7s or ~8 words
        buf: list[TimedWord] = []
        for w in words:
            if buf and (w.start - buf[-1].end >= 0.7 or len(buf) >= 8):
                segments.append((buf[0].start, buf[-1].end, " ".join(x.text for x in buf)))
                buf = []
            buf.append(w)
        if buf:
            segments.append((buf[0].start, buf[-1].end, " ".join(x.text for x in buf)))
    return words, segments


def _render_segments_as_lrc(
    segments: list[tuple[float, float, str]], lead_in_seconds: float
) -> str:
    out: list[str] = []
    prev = -1.0
    for start, _end, text in segments:
        cleaned = text.strip()
        if not cleaned:
            continue
        ts = max(0.0, start - lead_in_seconds)
        if prev >= 0.0 and ts <= prev:
            ts = prev + 0.05
        out.append(f"{format_lrc_timestamp(ts)} {cleaned}")
        prev = ts
    return "\n".join(out)


async def _transcribe_openai_compatible(
    url: str,
    api_key: str,
    model: str,
    audio_bytes: bytes,
    filename: str,
    content_type: str,
    language: str,
    timeout: float,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[TimedWord], list[tuple[float, float, str]], float]:
    headers = {"Authorization": f"Bearer {api_key}"}
    # Use multipart list-of-tuples via `files=` (NOT `data=list[tuple]`, which
    # httpx encodes as a sync IteratorByteStream and breaks AsyncClient!).
    files: list[tuple[str, tuple[str | None, str | bytes] | tuple[str, bytes, str]]] = [
        ("model", (None, model)),
        ("response_format", (None, "verbose_json")),
        ("timestamp_granularities[]", (None, "word")),
        ("timestamp_granularities[]", (None, "segment")),
    ]
    if language and language.lower() != "auto":
        files.append(("language", (None, language)))
    files.append(("file", (filename, audio_bytes, content_type)))

    async def _post(http: httpx.AsyncClient) -> dict[str, object]:
        resp = await http.post(url, headers=headers, files=files)
        resp.raise_for_status()
        parsed = resp.json()
        return parsed if isinstance(parsed, dict) else {}

    if client is not None:
        payload = await _post(client)
    else:
        async with httpx.AsyncClient(timeout=timeout) as owned:
            payload = await _post(owned)

    words, segments = _parse_openai_compatible_words(payload)
    dur = _to_float(payload.get("duration"))
    return words, segments, dur


async def _transcribe_deepgram(
    api_key: str,
    model: str,
    audio_bytes: bytes,
    content_type: str,
    language: str,
    timeout: float,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[TimedWord], list[tuple[float, float, str]], float]:
    params: dict[str, str] = {"model": model, "smart_format": "true"}
    if language and language.lower() != "auto":
        params["language"] = language
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": content_type or "audio/mpeg",
    }

    async def _post(http: httpx.AsyncClient) -> dict[str, object]:
        resp = await http.post(
            "https://api.deepgram.com/v1/listen",
            params=params,
            headers=headers,
            content=audio_bytes,
        )
        resp.raise_for_status()
        parsed = resp.json()
        return parsed if isinstance(parsed, dict) else {}

    if client is not None:
        payload = await _post(client)
    else:
        async with httpx.AsyncClient(timeout=timeout) as owned:
            payload = await _post(owned)

    words, segments = _parse_deepgram_words(payload)
    metadata = payload.get("metadata")
    dur = float(metadata.get("duration") or 0.0) if isinstance(metadata, dict) else 0.0
    return words, segments, dur


def _transcribe_local_whisper(
    audio_bytes: bytes,
    filename: str,
    language: str,
    cfg: Settings,
) -> tuple[list[TimedWord], list[tuple[float, float, str]], float]:
    """Run local ``faster-whisper`` when installed (Docker ML worker only)."""
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    suffix = os.path.splitext(filename)[1] or ".mp3"
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        model = WhisperModel(
            cfg.whisper_model_size,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
        )
        seg_iter, info = model.transcribe(
            tmp_path,
            language=(
                language
                if language and language != "auto"
                else cfg.whisper_language_hint or None
            ),
            word_timestamps=True,
            vad_filter=False,
        )
        words: list[TimedWord] = []
        segments: list[tuple[float, float, str]] = []
        for seg in seg_iter:
            segments.append((float(seg.start), float(seg.end), str(seg.text or "").strip()))
            seg_words = getattr(seg, "words", None) or []
            for sw in seg_words:
                wt = str(getattr(sw, "word", "") or "").strip()
                if wt:
                    ws = float(getattr(sw, "start", seg.start))
                    we = float(getattr(sw, "end", ws))
                    words.append(TimedWord(start=ws, end=max(ws, we), text=wt))
        if not words and segments:
            words = expand_segments_to_words(segments)
        return words, segments, float(getattr(info, "duration", 0.0) or 0.0)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


async def transcribe_audio(
    audio_bytes: bytes,
    filename: str,
    content_type: str,
    language: str,
    cfg: Settings,
    client: httpx.AsyncClient | None = None,
) -> tuple[str, list[TimedWord], list[tuple[float, float, str]], float]:
    """Dispatch audio transcription to the configured ASR provider.

    Returns ``(provider_name, words, segments, duration_seconds)``.
    """
    provider = cfg.resolved_asr_provider()
    if not provider:
        return "", [], [], 0.0

    if provider == "groq":
        model = cfg.asr_model.strip() or "whisper-large-v3"
        words, segments, dur = await _transcribe_openai_compatible(
            url="https://api.groq.com/openai/v1/audio/transcriptions",
            api_key=cfg.groq_api_key.strip(),
            model=model,
            audio_bytes=audio_bytes,
            filename=filename,
            content_type=content_type,
            language=language,
            timeout=cfg.asr_timeout_seconds,
            client=client,
        )
        return "groq", words, segments, dur

    if provider == "openai":
        model = cfg.asr_model.strip() or "whisper-1"
        words, segments, dur = await _transcribe_openai_compatible(
            url="https://api.openai.com/v1/audio/transcriptions",
            api_key=cfg.openai_api_key.strip(),
            model=model,
            audio_bytes=audio_bytes,
            filename=filename,
            content_type=content_type,
            language=language,
            timeout=cfg.asr_timeout_seconds,
            client=client,
        )
        return "openai", words, segments, dur

    if provider == "deepgram":
        model = cfg.asr_model.strip() or "nova-2"
        words, segments, dur = await _transcribe_deepgram(
            api_key=cfg.deepgram_api_key.strip(),
            model=model,
            audio_bytes=audio_bytes,
            content_type=content_type,
            language=language,
            timeout=cfg.asr_timeout_seconds,
            client=client,
        )
        return "deepgram", words, segments, dur

    if provider == "local":
        words, segments, dur = _transcribe_local_whisper(audio_bytes, filename, language, cfg)
        return "local", words, segments, dur

    if provider == "tiny_asr":
        words, segments, dur = _transcribe_tiny_asr(audio_bytes, filename, language, cfg)
        return "tiny_asr", words, segments, dur

    return "", [], [], 0.0


def _transcribe_tiny_asr(
    audio_bytes: bytes,
    filename: str,
    language: str,
    cfg: Settings,
) -> tuple[list[TimedWord], list[tuple[float, float, str]], float]:
    """Run TinyASR adapter on audio bytes and normalize into TimedWord + segments."""
    from app.domain.lyrics.transcriber import TinyASRTranscriber

    suffix = os.path.splitext(filename or "audio.mp3")[1] or ".mp3"
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        adapter = TinyASRTranscriber(
            model_path=cfg.tiny_asr_model_path,
            cli_path=cfg.tiny_asr_cli_path,
            language_hint=language or cfg.tiny_asr_language or "fa",
        )
        result = adapter.transcribe(tmp_path, language=language or cfg.tiny_asr_language or "fa")

        words: list[TimedWord] = []
        segments: list[tuple[float, float, str]] = []
        for seg in result.segments:
            segments.append((seg.start, seg.end, seg.text))
            for w in seg.words:
                words.append(TimedWord(text=w.word, start=w.start, end=w.end))
        if not words and segments:
            words = expand_segments_to_words(segments)
        return words, segments, result.duration_seconds
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ── Tier 4 & Tier 5: Envelope-aware and text-weighted LRC fallbacks ────


def _parse_weighted_entries(plain_text: str) -> list[tuple[str, float]]:
    entries: list[tuple[str, float]] = []
    pending_break = False
    for ln in (raw.strip() for raw in plain_text.splitlines()):
        if not ln:
            pending_break = bool(entries)
            continue
        words = len(ln.split())
        weight = max(4.0, len(ln) * 0.65 + words * 2.2)
        if pending_break:
            weight += 6.0
            pending_break = False
        entries.append((ln, weight))
    return entries


def build_weighted_lrc(plain_text: str, duration_seconds: float) -> tuple[str, int]:
    """Generate stanza-aware weighted LRC timestamps from plain lyrics (no audio)."""
    entries = _parse_weighted_entries(plain_text)
    if not entries:
        return "", 0

    total_dur = float(duration_seconds) if duration_seconds > 20 else float(len(entries) * 4 + 16)
    intro = min(10.0, max(3.0, total_dur * 0.07))
    outro = min(8.0, max(3.0, total_dur * 0.06))
    usable = max(float(len(entries) * 1.8), total_dur - intro - outro)

    weight_sum = sum(w for _, w in entries)
    cursor = intro
    out_lines: list[str] = []
    for ln, w in entries:
        out_lines.append(f"{format_lrc_timestamp(cursor)} {ln}")
        cursor += usable * (w / weight_sum)
    return "\n".join(out_lines), len(out_lines)


def build_envelope_aligned_lrc(plain_text: str, envelope: AudioEnvelope) -> tuple[str, int]:
    """Place lyric lines across real active audio regions, skipping intro, outro, and breaks."""
    entries = _parse_weighted_entries(plain_text)
    if not entries:
        return "", 0

    regions = compute_active_regions(envelope)
    total_active = sum(max(0.1, end - start) for start, end in regions)
    if total_active <= 0.5:
        return build_weighted_lrc(plain_text, envelope.duration_seconds)

    weight_sum = sum(w for _, w in entries)
    out_lines: list[str] = []
    active_cursor = 0.0

    def _map_active_time(offset: float) -> float:
        remaining = offset
        for r_start, r_end in regions:
            r_len = max(0.1, r_end - r_start)
            if remaining <= r_len:
                return r_start + remaining
            remaining -= r_len
        return regions[-1][1]

    for ln, w in entries:
        ts = _map_active_time(active_cursor)
        out_lines.append(f"{format_lrc_timestamp(ts)} {ln}")
        active_cursor += total_active * (w / weight_sum)

    return "\n".join(out_lines), len(out_lines)


# ── Main orchestrator ──────────────────────────────────────────────────


async def sync_lyrics(
    req: LyricsSyncRequest,
    cfg: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> LyricsSyncResponse:
    """Execute the multi-tier lyrics synchronization waterfall."""
    active_cfg = cfg or default_settings
    title = req.title.strip()
    artist = req.artist.strip()
    plain_text = req.plain_text.strip()
    language = (req.language or "fa").strip()
    audio_url = req.audio_url.strip()

    asr_provider_ready = active_cfg.resolved_asr_provider()
    asr_configured = bool(asr_provider_ready)

    # ── Tier 1: Verified LRCLIB lookup ─────────────────────────────
    synced_from_web = ""
    plain_from_web = ""
    lrclib_score = 0.0
    if title:
        synced_from_web, plain_from_web, lrclib_score = await fetch_lrclib(
            title=title,
            artist=artist,
            duration_seconds=req.duration_seconds,
            plain_text=plain_text,
            client=http_client,
        )

    if synced_from_web:
        final_lrc = (
            map_official_text_onto_lrc(synced_from_web, plain_text)
            if plain_text
            else synced_from_web
        )
        line_count = sum(1 for ln in final_lrc.splitlines() if ln.strip())
        confidence = round(min(1.0, max(0.65, lrclib_score / 100.0)), 3)
        msg = (
            "Official plain lyrics mapped onto verified LRCLIB timestamps"
            if final_lrc != synced_from_web
            else "Verified synced LRC matched from LRCLIB"
        )
        return LyricsSyncResponse(
            content=final_lrc,
            source="lrclib",
            language=language,
            line_count=line_count,
            message=msg,
            confidence=confidence,
            anchored_ratio=1.0,
            audio_analyzed=False,
            asr_provider="",
            alignment_quality="exact_lrclib",
            asr_configured=asr_configured,
        )

    source_text = plain_text or plain_from_web

    # ── Download audio once if provided (shared by Tier 2 and Tier 4) ──
    audio_bytes: bytes | None = None
    audio_filename = ""
    audio_content_type = ""
    download_error = ""
    if audio_url:
        try:
            audio_bytes, audio_filename, audio_content_type = await download_audio_bytes(
                audio_url=audio_url,
                cfg=active_cfg,
                client=http_client,
            )
        except Exception as exc:
            download_error = str(exc)
            logger.warning("Audio download failed for lyrics sync: %s", exc)

    # ── Tier 2: Cloud/local ASR + global DP forced alignment ───────
    asr_error = ""
    if audio_bytes and asr_configured:
        try:
            provider_used, words, segments, asr_duration = await transcribe_audio(
                audio_bytes=audio_bytes,
                filename=audio_filename,
                content_type=audio_content_type,
                language=language,
                cfg=active_cfg,
                client=http_client,
            )
            effective_duration = max(float(req.duration_seconds), asr_duration)
            if words and source_text:
                aligned = align_lyrics_to_words(
                    plain_lyrics=source_text,
                    words=words,
                    duration_seconds=effective_duration,
                    lead_in_seconds=active_cfg.lyrics_lead_in_seconds,
                )
                lrc = render_aligned_lrc(aligned)
                anchored_ratio, avg_conf = alignment_stats(aligned)
                if lrc:
                    return LyricsSyncResponse(
                        content=lrc,
                        source="asr_forced_align",
                        language=language,
                        line_count=len(aligned),
                        message=f"Aligned official lyrics to real audio via {provider_used} ASR",
                        confidence=avg_conf,
                        anchored_ratio=anchored_ratio,
                        audio_analyzed=True,
                        asr_provider=provider_used,
                        alignment_quality="audio_word_aligned",
                        asr_configured=True,
                    )
            elif segments:
                lrc = _render_segments_as_lrc(segments, active_cfg.lyrics_lead_in_seconds)
                line_count = sum(1 for ln in lrc.splitlines() if ln.strip())
                if lrc:
                    return LyricsSyncResponse(
                        content=lrc,
                        source="asr_forced_align",
                        language=language,
                        line_count=line_count,
                        message=(
                            f"Generated synced lyrics directly from audio via {provider_used} ASR"
                        ),
                        confidence=0.65,
                        anchored_ratio=1.0,
                        audio_analyzed=True,
                        asr_provider=provider_used,
                        alignment_quality="audio_word_aligned",
                        asr_configured=True,
                    )
        except Exception as exc:
            asr_error = str(exc)
            logger.warning(
                "ASR transcription failed during lyrics sync (%s): %s",
                asr_provider_ready,
                exc,
            )

    # ── Tier 4: Real audio energy/silence envelope fallback ────────
    if audio_bytes and source_text:
        envelope = analyze_audio_envelope(
            audio_bytes=audio_bytes,
            filename=audio_filename,
            content_type=audio_content_type,
        )
        if envelope.analyzed:
            lrc, count = build_envelope_aligned_lrc(source_text, envelope)
            if lrc:
                reason_bits = [
                    f"Real {envelope.format.upper()} intro/outro/break envelope analyzed"
                    f" (intro={envelope.intro_seconds:.1f}s, outro={envelope.outro_seconds:.1f}s,"
                    f" breaks={len(envelope.breaks)})"
                ]
                if not asr_configured:
                    reason_bits.append(
                        "configure GROQ_API_KEY/OPENAI_API_KEY/DEEPGRAM_API_KEY"
                        " for exact word alignment"
                    )
                elif asr_error:
                    reason_bits.append(f"ASR fallback used after error: {asr_error}")
                return LyricsSyncResponse(
                    content=lrc,
                    source="audio_envelope_sync",
                    language=language,
                    line_count=count,
                    message="; ".join(reason_bits),
                    confidence=0.35,
                    anchored_ratio=0.0,
                    audio_analyzed=True,
                    asr_provider="",
                    alignment_quality="audio_envelope_estimated",
                    asr_configured=asr_configured,
                )

    # ── Tier 5: Stanza-aware text-weighted fallback ────────────────
    if source_text:
        lrc, count = build_weighted_lrc(source_text, req.duration_seconds)
        if lrc:
            if not audio_url:
                msg = (
                    "Stanza-aware weighted LRC generated (pass audio_url for real audio sync)"
                )
            elif download_error:
                msg = f"Audio download failed ({download_error}); used text-weighted fallback"
            elif not asr_configured:
                msg = (
                    "Stanza-aware weighted LRC generated (audio format unsupported for"
                    " pure-Python envelope; configure GROQ_API_KEY/OPENAI_API_KEY/"
                    "DEEPGRAM_API_KEY for word alignment)"
                )
            else:
                msg = "Stanza-aware weighted LRC generated (ASR unavailable)"
            return LyricsSyncResponse(
                content=lrc,
                source="estimated_sync",
                language=language,
                line_count=count,
                message=msg,
                confidence=0.15,
                anchored_ratio=0.0,
                audio_analyzed=False,
                asr_provider="",
                alignment_quality="text_estimated",
                asr_configured=asr_configured,
            )

    return LyricsSyncResponse(
        content="",
        source="none",
        language=language,
        line_count=0,
        message="No verified synced lyrics found and no plain text provided",
        confidence=0.0,
        anchored_ratio=0.0,
        audio_analyzed=False,
        asr_provider="",
        alignment_quality="none",
        asr_configured=asr_configured,
    )
