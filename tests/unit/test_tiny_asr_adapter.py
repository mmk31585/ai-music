"""Unit tests for the pluggable TinyASR adapter and Settings resolution."""

from __future__ import annotations

import json
import subprocess
from unittest.mock import patch

from app.config import Settings
from app.domain.lyrics.transcriber import TinyASRTranscriber


def test_settings_resolves_tiny_asr_with_cli_path() -> None:
    cfg = Settings(
        asr_provider="tiny_asr",
        tiny_asr_cli_path="/usr/local/bin/tinyasr-cli",
        tiny_asr_language="fa",
    )
    assert cfg.resolved_asr_provider() == "tiny_asr"


def test_settings_does_not_resolve_tiny_asr_without_backend() -> None:
    cfg = Settings(
        asr_provider="tiny_asr",
        tiny_asr_cli_path="",
    )
    with patch("app.config.importlib.util.find_spec", return_value=None):
        assert cfg.resolved_asr_provider() == ""


def test_tiny_asr_cli_parses_persian_segments_and_words() -> None:
    payload = {
        "language": "fa",
        "duration": 12.5,
        "segments": [
            {
                "start": 1.2,
                "end": 4.8,
                "text": "شب‌های تهران",
                "confidence": 0.91,
                "words": [
                    {"start": 1.2, "end": 2.4, "word": "شب‌های", "probability": 0.95},
                    {"start": 2.5, "end": 4.8, "word": "تهران", "probability": 0.89},
                ],
            }
        ],
    }
    fake_proc = subprocess.CompletedProcess(
        args=["tinyasr-cli"],
        returncode=0,
        stdout=json.dumps(payload, ensure_ascii=False),
        stderr="",
    )
    adapter = TinyASRTranscriber(cli_path="/usr/local/bin/tinyasr-cli", language_hint="fa")
    assert adapter.model_version == "tinyasr:fa"

    with patch("app.domain.lyrics.transcriber.subprocess.run", return_value=fake_proc):
        res = adapter.transcribe("/tmp/sample.mp3")

    assert res.detected_language == "fa"
    assert res.duration_seconds == 12.5
    assert len(res.segments) == 1
    assert res.segments[0].text == "شب‌های تهران"
    assert len(res.segments[0].words) == 2
    assert res.segments[0].words[0].word == "شب‌های"
