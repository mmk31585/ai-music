"""Lyrics domain — transcription, forced alignment, normalisation, LRC formatting, scoring."""

from app.domain.lyrics.audio_envelope import (
    AudioEnvelope,
    analyze_audio_envelope,
    compute_active_regions,
)
from app.domain.lyrics.forced_aligner import (
    AlignedLine,
    TimedWord,
    align_lyrics_to_words,
    alignment_stats,
    expand_segments_to_words,
    format_lrc_timestamp,
    normalize_for_align,
    render_aligned_lrc,
)

__all__ = [
    "AlignedLine",
    "AudioEnvelope",
    "TimedWord",
    "align_lyrics_to_words",
    "alignment_stats",
    "analyze_audio_envelope",
    "compute_active_regions",
    "expand_segments_to_words",
    "format_lrc_timestamp",
    "normalize_for_align",
    "render_aligned_lrc",
]

try:
    from app.domain.lyrics.sync_engine import sync_lyrics

    __all__.append("sync_lyrics")
except ImportError:
    pass

try:
    from app.domain.lyrics.confidence import compute_overall_confidence
    from app.domain.lyrics.lrc_formatter import format_as_lrc
    from app.domain.lyrics.persian_normalizer import normalize_persian_text
    from app.domain.lyrics.service import (
        LyricsGenerationError,
        LyricsGenerationResult,
        LyricsGenerationService,
    )
    from app.domain.lyrics.transcriber import (
        Transcriber,
        TranscriptionError,
        TranscriptionResult,
        TranscriptSegment,
        get_transcriber,
    )

    __all__.extend(
        [
            "Transcriber",
            "TranscriptSegment",
            "TranscriptionError",
            "TranscriptionResult",
            "get_transcriber",
            "LyricsGenerationError",
            "LyricsGenerationResult",
            "LyricsGenerationService",
            "normalize_persian_text",
            "format_as_lrc",
            "compute_overall_confidence",
        ]
    )
except ImportError:
    # Slim serverless runtime (Vercel) does not install heavy faster-whisper ML deps.
    pass
