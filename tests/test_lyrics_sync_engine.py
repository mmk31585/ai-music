from __future__ import annotations

import io
import math
import struct
import wave

import httpx
import pytest

from app.config import Settings
from app.domain.intelligence.schemas import LyricsSyncRequest
from app.domain.lyrics.audio_envelope import analyze_audio_envelope
from app.domain.lyrics.sync_engine import (
    _is_safe_audio_url,
    map_official_text_onto_lrc,
    score_lrclib_candidate,
    sync_lyrics,
)


def _make_wav_bytes(segments: list[tuple[float, float]], sample_rate: int = 8000) -> bytes:
    """Create a synthetic mono 16-bit PCM WAV from ``(duration_sec, amplitude_0_1)`` segments."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = bytearray()
        phase = 0.0
        for dur, amp in segments:
            n = int(sample_rate * dur)
            for _ in range(n):
                val = int(amp * 28000 * math.sin(phase))
                samples += struct.pack("<h", val)
                phase += 2.0 * math.pi * 440.0 / sample_rate
        wf.writeframes(bytes(samples))
    return buf.getvalue()


def _make_mp3_frame(loud: bool) -> bytes:
    """Build a valid MPEG-1 Layer III 128 kbps 44.1 kHz stereo frame (417 bytes)."""
    # Header: sync=0xFFE, MPEG-1(3), Layer III(1), no CRC(1) -> 0xFF 0xFB
    # bitrate=128kbps(9), sr=44100(0), no pad(0), private(0) -> 0x90
    # stereo(0), ext(0), orig/copy/emph(0) -> 0x00
    header = bytes([0xFF, 0xFB, 0x90, 0x00])
    frame_len = 417
    side_len = 32
    payload_len = frame_len - 4 - side_len
    if not loud:
        side = b"\x00" * side_len
        payload = b"\x00" * payload_len
    else:
        # Populate non-zero side info (realistic high part2_3_length & global_gain) + varied payload
        side = bytes([0x00, 0x10, 0xAA, 0xCC, 0xD2, 0x55, 0x80, 0xEE] * 4)
        payload = bytes(((i * 73 + 19) & 0xFF) for i in range(payload_len))
    return header + side + payload


def _make_mp3_bytes(intro_sec: float, active_sec: float, outro_sec: float) -> bytes:
    """Build an ID3v2-tagged synthetic MP3 with silent intro, loud body, silent outro."""
    id3_payload = b"TIT2\x00\x00\x00\x05\x00\x00\x00Test"
    id3_header = b"ID3\x03\x00\x00" + bytes([0, 0, 0, len(id3_payload)])
    frame_dur = 1152.0 / 44100.0
    intro_frames = int(round(intro_sec / frame_dur))
    active_frames = int(round(active_sec / frame_dur))
    outro_frames = int(round(outro_sec / frame_dur))
    return (
        id3_header
        + id3_payload
        + _make_mp3_frame(False) * intro_frames
        + _make_mp3_frame(True) * active_frames
        + _make_mp3_frame(False) * outro_frames
    )


def _slim_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "groq_api_key": "",
        "openai_api_key": "",
        "deepgram_api_key": "",
        "asr_provider": "auto",
        "asr_model": "",
        "lyrics_lead_in_seconds": 0.15,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_lrclib_strict_scoring_rejects_wrong_artist_and_duration() -> None:
    good = {
        "trackName": "Shab Bekheir",
        "artistName": "Test Artist",
        "duration": 210,
        "plainLyrics": "hello night sky moonlight falling gently",
    }
    wrong_artist = {
        "trackName": "Shab Bekheir",
        "artistName": "Completely Different Singer",
        "duration": 210,
        "plainLyrics": "hello night sky moonlight falling gently",
    }
    wrong_duration = {
        "trackName": "Shab Bekheir",
        "artistName": "Test Artist",
        "duration": 140,
        "plainLyrics": "hello night sky moonlight falling gently",
    }
    plain = "hello night sky moonlight falling gently"

    assert score_lrclib_candidate(good, "Shab Bekheir (Slowed)", "Test Artist", 211, plain) >= 85.0
    assert score_lrclib_candidate(wrong_artist, "Shab Bekheir", "Test Artist", 210, plain) < 65.0
    assert score_lrclib_candidate(wrong_duration, "Shab Bekheir", "Test Artist", 210, plain) < 65.0


def test_lrclib_scoring_handles_non_numeric_and_string_duration() -> None:
    plain = "hello night sky moonlight falling gently"
    base: dict[str, object] = {
        "trackName": "Shab Bekheir",
        "artistName": "Test Artist",
        "plainLyrics": plain,
    }
    str_dur: dict[str, object] = {**base, "duration": "210.5"}
    bad_dur: dict[str, object] = {**base, "duration": "unknown"}
    bool_dur: dict[str, object] = {**base, "duration": True}

    assert score_lrclib_candidate(str_dur, "Shab Bekheir", "Test Artist", 211, plain) >= 85.0
    assert score_lrclib_candidate(bad_dur, "Shab Bekheir", "Test Artist", 210, plain) > 0.0
    assert score_lrclib_candidate(bool_dur, "Shab Bekheir", "Test Artist", 210, plain) == (
        score_lrclib_candidate(bad_dur, "Shab Bekheir", "Test Artist", 210, plain)
    )


def test_map_official_text_onto_lrclib_timestamps_preserves_spelling() -> None:
    lrclib_lrc = "[00:08.20] شب بخير ای شهر\n[00:14.55] باد مياد آروم"
    official = "شب بخیر ای شهر\nباد می‌آید آرام"

    mapped = map_official_text_onto_lrc(lrclib_lrc, official)
    assert mapped == "[00:08.20] شب بخیر ای شهر\n[00:14.55] باد می‌آید آرام"

    # Completely different lyrics must NOT overwrite timestamps
    unrelated = "completely unrelated text\nwith nothing in common"
    assert map_official_text_onto_lrc(lrclib_lrc, unrelated) == lrclib_lrc


@pytest.mark.asyncio
async def test_sync_lyrics_tier1_lrclib_maps_official_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "lrclib.net" and request.url.path == "/api/get":
            return httpx.Response(
                200,
                json={
                    "trackName": "Baroon",
                    "artistName": "Sina",
                    "duration": 180,
                    "syncedLyrics": "[00:10.00] بارون مياد آروم\n[00:16.50] من ميرم خونه",
                    "plainLyrics": "بارون مياد آروم\nمن ميرم خونه",
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp = await sync_lyrics(
            LyricsSyncRequest(
                title="Baroon (Slowed)",
                artist="Sina feat. Guest",
                plain_text="باران می‌آید آرام\nمن می‌روم خانه",
                duration_seconds=181,
                language="fa",
            ),
            cfg=_slim_settings(),
            http_client=client,
        )

    assert resp.source == "lrclib"
    assert resp.alignment_quality == "exact_lrclib"
    assert resp.anchored_ratio == 1.0
    assert resp.line_count == 2
    assert "[00:10.00] باران می‌آید آرام" in resp.content
    assert "[00:16.50] من می‌روم خانه" in resp.content


@pytest.mark.asyncio
async def test_sync_lyrics_tier2_groq_whisper_word_alignment() -> None:
    fake_audio = b"ID3" + b"\x00" * 100
    captured_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "lrclib.net":
            return httpx.Response(404)
        if request.url.host == "cdn.example.com":
            return httpx.Response(200, content=fake_audio, headers={"content-type": "audio/mpeg"})
        if request.url.host == "api.groq.com":
            body = request.content.decode("utf-8", errors="ignore")
            # Groq ASR defaults to whisper-large-v3 (not turbo) for higher Persian accuracy.
            if "whisper-large-v3-turbo" in body:
                captured_models.append("whisper-large-v3-turbo")
            elif "whisper-large-v3" in body:
                captured_models.append("whisper-large-v3")
            return httpx.Response(
                200,
                json={
                    "duration": 30.0,
                    "words": [
                        {"word": "شب", "start": 8.0, "end": 8.5},
                        {"word": "بخير", "start": 8.6, "end": 9.1},
                        {"word": "ای", "start": 9.2, "end": 9.5},
                        {"word": "شهر", "start": 9.6, "end": 10.2},
                        {"word": "باد", "start": 15.0, "end": 15.5},
                        {"word": "میاد", "start": 15.6, "end": 16.2},
                        {"word": "آروم", "start": 16.3, "end": 17.0},
                    ],
                },
            )
        return httpx.Response(500)

    cfg = _slim_settings(groq_api_key="gsk_test_placeholder", asr_provider="groq")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp = await sync_lyrics(
            LyricsSyncRequest(
                title="Track Not On LRCLIB",
                artist="Indie Artist",
                plain_text="شب بخیر ای شهر\nباد می‌آید آرام",
                duration_seconds=30,
                language="fa",
                audio_url="https://cdn.example.com/track.mp3",
            ),
            cfg=cfg,
            http_client=client,
        )

    assert captured_models == ["whisper-large-v3"]
    assert resp.source == "asr_forced_align"
    assert resp.alignment_quality == "audio_word_aligned"
    assert resp.asr_provider == "groq"
    assert resp.audio_analyzed is True
    assert resp.asr_configured is True
    assert resp.anchored_ratio == 1.0
    # 0.15s lead-in applied: 8.0 -> 7.85, 15.0 -> 14.85
    assert "[00:07.85] شب بخیر ای شهر" in resp.content
    assert "[00:14.85] باد می‌آید آرام" in resp.content


@pytest.mark.asyncio
async def test_sync_lyrics_tier2_openai_segment_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "lrclib.net":
            return httpx.Response(404)
        if request.url.host == "cdn.example.com":
            return httpx.Response(
                200, content=b"audio-bytes", headers={"content-type": "audio/mpeg"}
            )
        if request.url.host == "api.openai.com":
            return httpx.Response(
                200,
                json={
                    "duration": 25.0,
                    "segments": [
                        {"start": 6.0, "end": 9.0, "text": "hello midnight city"},
                        {"start": 12.0, "end": 15.0, "text": "lights are glowing soft"},
                    ],
                },
            )
        return httpx.Response(500)

    cfg = _slim_settings(openai_api_key="sk_test_placeholder", asr_provider="openai")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp = await sync_lyrics(
            LyricsSyncRequest(
                title="Midnight City Indie",
                artist="Anon",
                plain_text="hello midnight city\nlights are glowing soft",
                duration_seconds=25,
                language="en",
                audio_url="https://cdn.example.com/song.mp3",
            ),
            cfg=cfg,
            http_client=client,
        )

    assert resp.source == "asr_forced_align"
    assert resp.asr_provider == "openai"
    assert "[00:05.85] hello midnight city" in resp.content
    assert "[00:11.85] lights are glowing soft" in resp.content


@pytest.mark.asyncio
async def test_sync_lyrics_tier2_deepgram_word_alignment() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "lrclib.net":
            return httpx.Response(404)
        if request.url.host == "cdn.example.com":
            return httpx.Response(200, content=b"raw-audio", headers={"content-type": "audio/mpeg"})
        if request.url.host == "api.deepgram.com":
            assert request.headers.get("authorization") == "Token dg_test_placeholder"
            return httpx.Response(
                200,
                json={
                    "metadata": {"duration": 22.0},
                    "results": {
                        "channels": [
                            {
                                "alternatives": [
                                    {
                                        "words": [
                                            {"word": "dreams", "start": 5.0, "end": 5.5},
                                            {"word": "fade", "start": 5.6, "end": 6.0},
                                            {"word": "away", "start": 6.1, "end": 6.6},
                                            {"word": "morning", "start": 11.0, "end": 11.5},
                                            {"word": "comes", "start": 11.6, "end": 12.1},
                                        ]
                                    }
                                ]
                            }
                        ]
                    },
                },
            )
        return httpx.Response(500)

    cfg = _slim_settings(deepgram_api_key="dg_test_placeholder", asr_provider="deepgram")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp = await sync_lyrics(
            LyricsSyncRequest(
                title="Morning Indie",
                artist="Anon",
                plain_text="dreams fade away\nmorning comes",
                duration_seconds=22,
                language="en",
                audio_url="https://cdn.example.com/song.mp3",
            ),
            cfg=cfg,
            http_client=client,
        )

    assert resp.source == "asr_forced_align"
    assert resp.asr_provider == "deepgram"
    assert "[00:04.85] dreams fade away" in resp.content
    assert "[00:10.85] morning comes" in resp.content


def test_audio_envelope_wav_detects_intro_break_and_outro() -> None:
    wav_bytes = _make_wav_bytes(
        [
            (4.0, 0.0),   # 4s silent intro
            (5.0, 0.8),   # active verse 1
            (3.0, 0.0),   # 3s instrumental break
            (5.0, 0.85),  # active verse 2
            (3.0, 0.0),   # 3s silent outro
        ]
    )
    env = analyze_audio_envelope(wav_bytes, filename="track.wav", content_type="audio/wav")
    assert env.analyzed is True
    assert env.format == "wav"
    assert abs(env.duration_seconds - 20.0) < 0.2
    assert abs(env.intro_seconds - 4.0) < 0.5
    assert abs(env.outro_seconds - 3.0) < 0.5
    assert len(env.breaks) == 1
    assert abs(env.breaks[0][0] - 9.0) < 0.5
    assert abs(env.breaks[0][1] - 12.0) < 0.5


def test_audio_envelope_mp3_detects_intro_and_outro() -> None:
    mp3_bytes = _make_mp3_bytes(intro_sec=3.0, active_sec=6.0, outro_sec=2.5)
    env = analyze_audio_envelope(mp3_bytes, filename="track.mp3", content_type="audio/mpeg")
    assert env.analyzed is True
    assert env.format == "mp3"
    assert abs(env.duration_seconds - 11.5) < 0.3
    assert abs(env.intro_seconds - 3.0) < 0.5
    assert abs(env.outro_seconds - 2.5) < 0.5


@pytest.mark.asyncio
async def test_sync_lyrics_tier4_wav_envelope_when_no_asr_key() -> None:
    wav_bytes = _make_wav_bytes(
        [
            (6.0, 0.0),   # 6s intro
            (10.0, 0.8),  # active singing
            (4.0, 0.0),   # 4s outro
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "lrclib.net":
            return httpx.Response(404)
        if request.url.host == "cdn.example.com":
            return httpx.Response(200, content=wav_bytes, headers={"content-type": "audio/wav"})
        return httpx.Response(404)

    cfg = _slim_settings(asr_provider="none")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp = await sync_lyrics(
            LyricsSyncRequest(
                title="Local Indie Track",
                artist="Bedroom Artist",
                plain_text="line one starts after intro\nline two continues softly",
                duration_seconds=20,
                language="en",
                audio_url="https://cdn.example.com/demo.wav",
            ),
            cfg=cfg,
            http_client=client,
        )

    assert resp.source == "audio_envelope_sync"
    assert resp.alignment_quality == "audio_envelope_estimated"
    assert resp.audio_analyzed is True
    assert resp.asr_configured is False
    # First line should start around 6.0s (real intro!), not 1.5s
    first_ts = resp.content.splitlines()[0]
    assert first_ts.startswith("[00:06.") or first_ts.startswith("[00:05.")


@pytest.mark.asyncio
async def test_sync_lyrics_audio_size_guard_and_url_safety() -> None:
    assert _is_safe_audio_url("https://cdn.example.com/a.mp3") is True
    assert _is_safe_audio_url("http://169.254.169.254/latest/meta-data") is False
    assert _is_safe_audio_url("file:///etc/passwd") is False

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "lrclib.net":
            return httpx.Response(404)
        if request.url.host == "cdn.example.com":
            return httpx.Response(
                200,
                content=b"x" * 2048,
                headers={"content-type": "audio/mpeg", "content-length": "2048"},
            )
        return httpx.Response(404)

    cfg = _slim_settings(audio_max_bytes=512, asr_provider="none")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp = await sync_lyrics(
            LyricsSyncRequest(
                title="Too Big Audio",
                artist="Artist",
                plain_text="line one\nline two",
                duration_seconds=30,
                language="en",
                audio_url="https://cdn.example.com/huge.mp3",
            ),
            cfg=cfg,
            http_client=client,
        )

    assert resp.source == "estimated_sync"
    assert resp.audio_analyzed is False
    assert "max allowed size" in resp.message


@pytest.mark.asyncio
async def test_sync_lyrics_text_only_and_empty_fallbacks() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    cfg = _slim_settings(asr_provider="none")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        text_resp = await sync_lyrics(
            LyricsSyncRequest(
                title="No Audio Track",
                artist="Artist",
                plain_text="first line\n\nsecond line after break",
                duration_seconds=40,
                language="en",
            ),
            cfg=cfg,
            http_client=client,
        )
        empty_resp = await sync_lyrics(
            LyricsSyncRequest(title="Empty Track", artist="Artist", plain_text=""),
            cfg=cfg,
            http_client=client,
        )

    assert text_resp.source == "estimated_sync"
    assert text_resp.alignment_quality == "text_estimated"
    assert text_resp.audio_analyzed is False
    assert text_resp.line_count == 2

    assert empty_resp.source == "none"
    assert empty_resp.alignment_quality == "none"
    assert empty_resp.content == ""
    assert empty_resp.line_count == 0
