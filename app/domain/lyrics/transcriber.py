"""
Transcriber wrapper around faster-whisper.

Domain layer — no HTTP or Celery knowledge. This module provides:

- ``Transcriber`` class: wraps ``faster_whisper.WhisperModel`` with a clean
  interface and typed result dataclasses.
- ``get_transcriber()``: process-wide singleton accessor so the model is
  loaded exactly once per process.
- ``TranscriptionError``: custom exception that wraps any raw exception from
  faster-whisper / ctranslate2.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import subprocess
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from app.config import Settings

logger = logging.getLogger(__name__)


# ── Custom exceptions ──────────────────────────────────────────────────


class TranscriptionError(Exception):
    """Raised when transcription fails for any reason.

    Wraps the original exception as the cause so the chain is preserved::

        raise TranscriptionError("whisper crashed") from original_exc
    """


# ── Dataclasses ────────────────────────────────────────────────────────


@dataclass
class TranscriptWord:
    """A single word-level timing emitted by an ASR backend."""

    start: float
    end: float
    word: str
    probability: float = 1.0


@dataclass
class TranscriptSegment:
    """A single transcribed segment with precise timing."""

    start: float  # seconds
    end: float  # seconds
    text: str
    confidence: float  # avg_logprob normalized to 0-1
    words: list[TranscriptWord] = field(default_factory=list)


@dataclass
class TranscriptionResult:
    """Complete transcription output for one audio file."""

    segments: list[TranscriptSegment] = field(default_factory=list)
    detected_language: str = ""
    language_probability: float = 0.0
    duration_seconds: float = 0.0


class ASRTranscriber(Protocol):
    """Common interface implemented by Whisper and TinyASR adapters."""

    model_version: str

    def transcribe(self, audio_path: str, language: str | None = None) -> TranscriptionResult: ...


# ── Transcriber ────────────────────────────────────────────────────────


class Transcriber:
    """Wraps a faster-whisper model with a typed interface.

    The model is loaded *once* at construction time. Clients should use the
    module-level ``get_transcriber()`` singleton to avoid redundant loads.
    """

    def __init__(
        self,
        model_size: str,
        compute_type: str,
        device: str,
        language_hint: str | None = None,
    ) -> None:
        logger.info(
            "Loading Whisper model: size=%s device=%s compute=%s",
            model_size,
            device,
            compute_type,
        )
        self.model_version = model_size
        try:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
        except Exception as exc:
            raise TranscriptionError(
                f"Failed to load Whisper model '{model_size}' on {device}: {exc}"
            ) from exc
        self._language_hint = language_hint
        logger.info("Whisper model loaded successfully")

    def transcribe(self, audio_path: str, language: str | None = None) -> TranscriptionResult:
        """Transcribe an audio file and return typed results.

        Word-level timestamps are enabled (``word_timestamps=True``) because
        LRC formatting needs precise line timing.

        Args:
            audio_path: Path to an audio file readable by ffmpeg.
            language: Force a specific Whisper language (e.g. ``"fa"``).
                If ``None``, auto-detect — but for Persian tracks this often
                mis-detects as Arabic with smaller models, so the caller
                should pass the language from the DB when known.

        Returns:
            A ``TranscriptionResult`` with per-segment timing and text.

        Raises:
            TranscriptionError: If transcription fails for any reason.
        """
        try:
            # Use the caller-provided language, fall back to the hint from
            # settings, then finally let Whisper auto-detect.  The hint is
            # especially important for Persian (fa) which smaller Whisper
            # models frequently mis-classify as Arabic (ar).
            language = language or self._language_hint

            # NOTE: VAD filter is DISABLED for lyrics transcription.
            # Speech-based VAD (Voice Activity Detection) aggressively removes
            # sung portions because singing ≠ speech acoustically.  With a
            # 6m45s Persian track, VAD removed 6m13s of actual singing,
            # leaving only ~32s of noise → garbled output.
            #
            # For lyrics, let Whisper process the full audio and rely on its
            # built-in timestamp prediction for segment boundaries instead.
            segments_gen, info = self._model.transcribe(
                audio_path,
                language=language,
                word_timestamps=True,
                vad_filter=False,
            )

            segments_list = list(segments_gen)

            detected_language = getattr(info, "language", self._language_hint or "unknown")
            language_probability = getattr(info, "language_probability", 0.0)
            duration = getattr(info, "duration", 0.0)

            segments = [
                TranscriptSegment(
                    start=seg.start,
                    end=seg.end,
                    text=seg.text.strip(),
                    confidence=_normalize_logprob(seg.avg_logprob),
                )
                for seg in segments_list
            ]

            return TranscriptionResult(
                segments=segments,
                detected_language=detected_language,
                language_probability=language_probability,
                duration_seconds=duration,
            )

        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(
                f"Whisper transcription failed for '{audio_path}': {exc}"
            ) from exc


# ── Helpers ────────────────────────────────────────────────────────────


def _normalize_logprob(avg_logprob: float) -> float:
    """Convert Whisper's ``avg_logprob`` (roughly -20 to 0) to a 0-1 score.

    The mapping is heuristic:
      - -16.0 or lower → 0.0
      -   0.0          → 1.0
      - linear clamp in between.

    This is not a probability — it is a normalised confidence score suitable
    for the ``TranscriptSegment.confidence`` field.
    """
    # Typical range for decent transcriptions: -5 to 0
    # Clamp at -16 (very bad) to 0 (perfect)
    clamped = max(-16.0, min(0.0, avg_logprob))
    return (clamped + 16.0) / 16.0


class TinyASRTranscriber:
    """Lightweight CPU-only adapter for Telegram's TinyASR (~30-38 MiB/lang).

    Supports either:
      1. The ``tinyasr`` Python package (when installed in the worker env), or
      2. An external CLI binary configured via ``tiny_asr_cli_path`` emitting
         JSON with ``segments`` (``start``, ``end``, ``text``, optional ``words``).

    Intended for A/B benchmarking against faster-whisper and feeding word
    timings directly into the Persian-aware Viterbi ``forced_aligner``.
    """

    def __init__(
        self,
        model_path: str = "",
        cli_path: str = "",
        language_hint: str = "fa",
    ) -> None:
        self._model_path = model_path.strip()
        self._cli_path = cli_path.strip()
        self._language_hint = language_hint.strip() or "fa"
        self.model_version = f"tinyasr:{self._language_hint}"
        if not self._cli_path and importlib.util.find_spec("tinyasr") is None:
            raise TranscriptionError(
                "TinyASR is not installed and TINY_ASR_CLI_PATH is not configured."
            )

    def transcribe(self, audio_path: str, language: str | None = None) -> TranscriptionResult:
        lang = (language or self._language_hint or "fa").strip()
        if self._cli_path:
            return self._transcribe_via_cli(audio_path, lang)
        return self._transcribe_via_python(audio_path, lang)

    def _transcribe_via_cli(self, audio_path: str, language: str) -> TranscriptionResult:
        cmd = [self._cli_path, "--lang", language, "--json", audio_path]
        if self._model_path:
            cmd.extend(["--model", self._model_path])
        try:
            proc = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            payload = json.loads(proc.stdout or "{}")
        except Exception as exc:
            raise TranscriptionError(f"TinyASR CLI failed for '{audio_path}': {exc}") from exc

        raw_segments = payload.get("segments") or []
        segments: list[TranscriptSegment] = []
        max_end = 0.0
        for seg in raw_segments:
            start = float(seg.get("start", 0.0) or 0.0)
            end = float(seg.get("end", start) or start)
            text = str(seg.get("text", "") or "").strip()
            max_end = max(max_end, end)
            raw_words = seg.get("words") or []
            words = [
                TranscriptWord(
                    start=float(w.get("start", start) or start),
                    end=float(w.get("end", end) or end),
                    word=str(w.get("word", w.get("text", "")) or "").strip(),
                    probability=float(w.get("probability", 1.0) or 1.0),
                )
                for w in raw_words
                if str(w.get("word", w.get("text", "")) or "").strip()
            ]
            if text:
                segments.append(
                    TranscriptSegment(
                        start=start,
                        end=end,
                        text=text,
                        confidence=float(seg.get("confidence", 0.8) or 0.8),
                        words=words,
                    )
                )
        return TranscriptionResult(
            segments=segments,
            detected_language=str(payload.get("language") or language),
            language_probability=1.0,
            duration_seconds=float(payload.get("duration") or max_end),
        )

    def _transcribe_via_python(self, audio_path: str, language: str) -> TranscriptionResult:
        try:
            import tinyasr  # type: ignore[import-not-found]

            model = (
                tinyasr.load_model(self._model_path)
                if self._model_path and hasattr(tinyasr, "load_model")
                else tinyasr.Transcriber(language=language)
            )
            result = model.transcribe(audio_path)
        except Exception as exc:
            raise TranscriptionError(f"TinyASR failed for '{audio_path}': {exc}") from exc

        segments: list[TranscriptSegment] = []
        max_end = 0.0
        raw_segments = getattr(result, "segments", None) or (
            result.get("segments", []) if isinstance(result, dict) else []
        )
        for seg in raw_segments:
            get = (lambda k, d=None: seg.get(k, d)) if isinstance(seg, dict) else (lambda k, d=None: getattr(seg, k, d))
            start = float(get("start", 0.0) or 0.0)
            end = float(get("end", start) or start)
            text = str(get("text", "") or "").strip()
            max_end = max(max_end, end)
            if text:
                segments.append(
                    TranscriptSegment(
                        start=start,
                        end=end,
                        text=text,
                        confidence=float(get("confidence", 0.8) or 0.8),
                    )
                )
        return TranscriptionResult(
            segments=segments,
            detected_language=language,
            language_probability=1.0,
            duration_seconds=max_end,
        )


# ── Singleton accessor ─────────────────────────────────────────────────


_transcriber_instance: ASRTranscriber | None = None


def get_transcriber(settings: Settings) -> ASRTranscriber:
    """Return the process-wide ``ASRTranscriber`` singleton.

    Dispatches to ``TinyASRTranscriber`` when ``settings.asr_provider == "tiny_asr"``,
    otherwise loads the faster-whisper ``Transcriber``.
    """
    global _transcriber_instance  # noqa: PLW0603

    if _transcriber_instance is None:
        if (settings.asr_provider or "").strip().lower() == "tiny_asr":
            _transcriber_instance = TinyASRTranscriber(
                model_path=settings.tiny_asr_model_path,
                cli_path=settings.tiny_asr_cli_path,
                language_hint=settings.tiny_asr_language or settings.whisper_language_hint,
            )
        else:
            _transcriber_instance = Transcriber(
                model_size=settings.whisper_model_size,
                compute_type=settings.whisper_compute_type,
                device=settings.whisper_device,
                language_hint=settings.whisper_language_hint,
            )
    return _transcriber_instance
