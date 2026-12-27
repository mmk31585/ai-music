"""
Pure-stdlib audio energy / silence envelope analyzer for WAV and MP3 streams.

Runs with zero native/C-extension dependencies so it works natively on Vercel
Python 3.12 serverless when no cloud ASR API key is configured.

For WAV: computes exact per-window RMS energy from PCM samples (8/16/24/32-bit).
For MP3: strips ID3v2/ID3v1 tags, parses MPEG-1/2/2.5 Layer III frame headers,
sums exact frame durations (handles CBR & VBR), and estimates per-frame activity
from ISO/IEC 11172-3 / 13818-3 side-info (``part2_3_length`` + ``global_gain``)
combined with frame bitrate and payload variance / uniform-padding detection.
"""

from __future__ import annotations

import io
import math
import struct
import wave
from dataclasses import dataclass, field

# MPEG bitrate tables (kbps) indexed by bitrate_index (0..15)
_MP3_BITRATES_V1_L3 = (
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0
)
_MP3_BITRATES_V2_L3 = (
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0
)

# Sample rate tables (Hz) indexed by sample_rate_index (0..3)
_MP3_SAMPLE_RATES = {
    3: (44100, 48000, 32000, 0),  # MPEG-1
    2: (22050, 24000, 16000, 0),  # MPEG-2
    0: (11025, 12000, 8000, 0),   # MPEG-2.5
}

_COMMON_FILL_BYTES = frozenset((0x00, 0x55, 0xAA, 0xFF))


@dataclass(frozen=True)
class AudioEnvelope:
    """Structural activity summary extracted directly from audio bytes."""

    analyzed: bool = False
    format: str = "unknown"
    duration_seconds: float = 0.0
    intro_seconds: float = 0.0
    outro_seconds: float = 0.0
    breaks: list[tuple[float, float]] = field(default_factory=list)
    bins: list[tuple[float, float]] = field(default_factory=list)
    bin_seconds: float = 0.25


def _detect_format(audio_bytes: bytes, filename: str = "", content_type: str = "") -> str:
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return "wav"
    if len(audio_bytes) >= 3 and audio_bytes[:3] == b"ID3":
        return "mp3"
    if len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0:
        return "mp3"
    lower_name = filename.lower()
    lower_ct = content_type.lower()
    if lower_name.endswith(".wav") or "wav" in lower_ct:
        return "wav"
    if lower_name.endswith(".mp3") or "mpeg" in lower_ct or "mp3" in lower_ct:
        return "mp3"
    return "unknown"


def analyze_audio_envelope(
    audio_bytes: bytes,
    filename: str = "",
    content_type: str = "",
    bin_seconds: float = 0.25,
) -> AudioEnvelope:
    """Analyze raw WAV or MP3 bytes into an intro/outro/breaks activity envelope."""
    if not audio_bytes:
        return AudioEnvelope()
    fmt = _detect_format(audio_bytes, filename=filename, content_type=content_type)
    if fmt == "wav":
        return _analyze_wav(audio_bytes, bin_seconds=bin_seconds)
    if fmt == "mp3":
        return _analyze_mp3(audio_bytes, bin_seconds=bin_seconds)
    return AudioEnvelope(analyzed=False, format=fmt)


def _read_bits(buf: bytes, bit_offset: int, bit_count: int) -> int:
    value = 0
    for k in range(bit_count):
        pos = bit_offset + k
        byte_idx = pos >> 3
        if byte_idx >= len(buf):
            return value << (bit_count - k)
        bit = (buf[byte_idx] >> (7 - (pos & 7))) & 1
        value = (value << 1) | bit
    return value


def _decode_synchsafe_int(b0: int, b1: int, b2: int, b3: int) -> int:
    return ((b0 & 0x7F) << 21) | ((b1 & 0x7F) << 14) | ((b2 & 0x7F) << 7) | (b3 & 0x7F)


def _strip_id3_tags(data: bytes) -> tuple[int, int]:
    """Return ``(start, end)`` slice bounds stripping ID3v2 header and ID3v1 tail."""
    start = 0
    end = len(data)
    if end >= 10 and data[:3] == b"ID3":
        flags = data[5]
        tag_size = _decode_synchsafe_int(data[6], data[7], data[8], data[9])
        footer = 10 if (flags & 0x10) else 0
        candidate = 10 + tag_size + footer
        if candidate < end:
            start = candidate
    if end - start >= 128 and data[end - 128 : end - 125] == b"TAG":
        end -= 128
    return start, end


def _payload_activity(payload: bytes) -> float:
    """Fast pure-Python payload entropy/non-fill proxy in [0.0, 1.0]."""
    if not payload:
        return 0.0
    # Sample up to 64 evenly spaced bytes for speed on large MP3s
    step = max(1, len(payload) // 64)
    sample = payload[::step]
    if not sample:
        return 0.0
    unique_bytes = set(sample)
    if len(unique_bytes) == 1:
        return 0.0
    fill_count = sum(1 for b in sample if b in _COMMON_FILL_BYTES)
    non_fill_ratio = 1.0 - (fill_count / len(sample))
    diversity = min(1.0, len(unique_bytes) / min(32.0, float(len(sample))))
    return 0.6 * non_fill_ratio + 0.4 * diversity


def _mp3_frame_energy(
    frame: bytes,
    version_id: int,
    protection_bit: int,
    channels: int,
    bitrate_kbps: int,
    is_vbr: bool,
) -> float:
    """Estimate frame loudness/activity in [0.0, 1.0] from MP3 side info + payload."""
    header_len = 4 + (2 if protection_bit == 0 else 0)
    if version_id == 3:  # MPEG-1 Layer III
        side_len = 17 if channels == 1 else 32
        granules = 2
        granule_bits = 59
        prefix_bits = 18 if channels == 1 else 20
    else:  # MPEG-2 / 2.5 Layer III
        side_len = 9 if channels == 1 else 17
        granules = 1
        granule_bits = 63
        prefix_bits = 9 if channels == 1 else 10

    body_start = header_len + side_len
    if body_start > len(frame):
        return 0.0

    side = frame[header_len:body_start]
    payload = frame[body_start:]
    payload_score = _payload_activity(payload)

    # Uniform-fill / pure-zero frame payload -> true silence
    if payload_score == 0.0 and not any(b for b in side):
        return 0.0

    # Parse ISO/IEC 11172-3 / 13818-3 part2_3_length (12 bits) & global_gain (8 bits)
    total_gain = 0.0
    total_p23 = 0.0
    blocks = granules * channels
    for b_idx in range(blocks):
        base = prefix_bits + b_idx * granule_bits
        if base + 29 <= len(side) * 8:
            p23 = _read_bits(side, base, 12)
            gg = _read_bits(side, base + 21, 8)
            total_p23 += p23
            total_gain += gg

    avg_gain = (total_gain / blocks) / 255.0 if blocks else 0.0
    avg_p23 = min(1.0, (total_p23 / blocks) / 2048.0) if blocks else 0.0
    bitrate_norm = min(1.0, bitrate_kbps / 320.0)

    # If payload is completely uniform fill bytes (e.g. LAME silence frames),
    # damp side-info noise heavily.
    if payload_score < 0.05:
        return min(0.05, 0.05 * avg_p23)

    if is_vbr:
        return min(1.0, 0.40 * payload_score + 0.30 * bitrate_norm + 0.15 * avg_gain + 0.15 * avg_p23)
    return min(1.0, 0.45 * payload_score + 0.30 * avg_gain + 0.25 * avg_p23)


def _parse_mp3_header(data: bytes, pos: int) -> tuple[int, int, int, int, int, int, int] | None:
    """Return ``(version_id, protection_bit, bitrate_kbps, sample_rate, samples, frame_len, channels)``."""
    if pos + 4 > len(data):
        return None
    b0, b1, b2, b3 = data[pos], data[pos + 1], data[pos + 2], data[pos + 3]
    if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
        return None
    version_id = (b1 >> 3) & 0x03
    layer = (b1 >> 1) & 0x03
    if version_id == 1 or layer != 1:  # reserved version or not Layer III
        return None
    protection_bit = b1 & 0x01
    bitrate_idx = (b2 >> 4) & 0x0F
    sr_idx = (b2 >> 2) & 0x03
    padding = (b2 >> 1) & 0x01
    channel_mode = (b3 >> 6) & 0x03
    channels = 1 if channel_mode == 3 else 2

    if bitrate_idx == 0 or bitrate_idx == 15 or sr_idx == 3:
        return None

    bitrate_kbps = (
        _MP3_BITRATES_V1_L3[bitrate_idx]
        if version_id == 3
        else _MP3_BITRATES_V2_L3[bitrate_idx]
    )
    sample_rate = _MP3_SAMPLE_RATES[version_id][sr_idx]
    if bitrate_kbps <= 0 or sample_rate <= 0:
        return None

    samples = 1152 if version_id == 3 else 576
    coeff = 144 if version_id == 3 else 72
    frame_len = (coeff * bitrate_kbps * 1000) // sample_rate + padding
    if frame_len < 24:
        return None
    return version_id, protection_bit, bitrate_kbps, sample_rate, samples, frame_len, channels


def _analyze_mp3(audio_bytes: bytes, bin_seconds: float = 0.25) -> AudioEnvelope:
    start, end = _strip_id3_tags(audio_bytes)
    pos = start
    frames: list[tuple[float, float, int, int, int, int, int, bytes]] = []
    bitrates: set[int] = set()
    time_cursor = 0.0

    # Sync to first valid frame (allowing junk bytes between tags and audio)
    while pos + 4 <= end:
        hdr = _parse_mp3_header(audio_bytes, pos)
        if hdr is None:
            pos += 1
            continue
        version_id, prot, bitrate_kbps, sample_rate, samples, frame_len, channels = hdr
        if pos + frame_len > end:
            break
        # Validate next frame sync when starting the stream to avoid false sync words
        if not frames and pos + frame_len + 4 <= end:
            if _parse_mp3_header(audio_bytes, pos + frame_len) is None:
                pos += 1
                continue

        frame_bytes = audio_bytes[pos : pos + frame_len]
        # Skip Xing / Info / VBRI metadata header frame from energy stats
        if not frames and (b"Xing" in frame_bytes[:64] or b"Info" in frame_bytes[:64] or b"VBRI" in frame_bytes[:64]):
            pos += frame_len
            continue

        frame_dur = samples / float(sample_rate)
        frames.append((time_cursor, frame_dur, version_id, prot, channels, bitrate_kbps, sample_rate, frame_bytes))
        bitrates.add(bitrate_kbps)
        time_cursor += frame_dur
        pos += frame_len

    if len(frames) < 4 or time_cursor <= 0.0:
        return AudioEnvelope(analyzed=False, format="mp3")

    is_vbr = len(bitrates) > 1
    num_bins = max(1, int(math.ceil(time_cursor / bin_seconds)))
    bin_sums = [0.0] * num_bins
    bin_counts = [0] * num_bins

    for t0, _dur, version_id, prot, channels, bitrate_kbps, _sr, frame_bytes in frames:
        energy = _mp3_frame_energy(frame_bytes, version_id, prot, channels, bitrate_kbps, is_vbr)
        idx = min(num_bins - 1, int(t0 / bin_seconds))
        bin_sums[idx] += energy
        bin_counts[idx] += 1

    raw_bins = [
        (i * bin_seconds, (bin_sums[i] / bin_counts[i]) if bin_counts[i] else 0.0)
        for i in range(num_bins)
    ]
    return _build_envelope_from_bins(raw_bins, duration=time_cursor, fmt="mp3", bin_seconds=bin_seconds)


def _pcm_rms(chunk: bytes, sampwidth: int) -> float:
    if not chunk:
        return 0.0
    if sampwidth == 1:
        # 8-bit unsigned PCM centered at 128
        sq_sum = 0.0
        for b in chunk:
            v = (b - 128) / 128.0
            sq_sum += v * v
        return math.sqrt(sq_sum / len(chunk))
    if sampwidth == 2:
        count = len(chunk) // 2
        if count <= 0:
            return 0.0
        samples = struct.unpack(f"<{count}h", chunk[: count * 2])
        sq_sum = sum((s / 32768.0) ** 2 for s in samples)
        return math.sqrt(sq_sum / count)
    if sampwidth == 3:
        count = len(chunk) // 3
        if count <= 0:
            return 0.0
        sq_sum = 0.0
        for i in range(0, count * 3, 3):
            raw = int.from_bytes(chunk[i : i + 3], byteorder="little", signed=True)
            v = raw / 8388608.0
            sq_sum += v * v
        return math.sqrt(sq_sum / count)
    if sampwidth == 4:
        count = len(chunk) // 4
        if count <= 0:
            return 0.0
        samples = struct.unpack(f"<{count}i", chunk[: count * 4])
        sq_sum = sum((s / 2147483648.0) ** 2 for s in samples)
        return math.sqrt(sq_sum / count)
    return 0.0


def _analyze_wav(audio_bytes: bytes, bin_seconds: float = 0.25) -> AudioEnvelope:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            if channels <= 0 or sampwidth <= 0 or framerate <= 0 or n_frames <= 0:
                return AudioEnvelope(analyzed=False, format="wav")
            duration = n_frames / float(framerate)
            frames_per_bin = max(1, int(framerate * bin_seconds))
            raw_bins: list[tuple[float, float]] = []
            read_frames = 0
            while read_frames < n_frames:
                chunk = wf.readframes(frames_per_bin)
                if not chunk:
                    break
                rms = _pcm_rms(chunk, sampwidth)
                raw_bins.append((read_frames / float(framerate), rms))
                read_frames += frames_per_bin
    except Exception:
        return AudioEnvelope(analyzed=False, format="wav")

    if not raw_bins or duration <= 0.0:
        return AudioEnvelope(analyzed=False, format="wav")
    return _build_envelope_from_bins(raw_bins, duration=duration, fmt="wav", bin_seconds=bin_seconds)


def _build_envelope_from_bins(
    raw_bins: list[tuple[float, float]],
    duration: float,
    fmt: str,
    bin_seconds: float,
) -> AudioEnvelope:
    values = [v for _, v in raw_bins]
    peak = max(values) if values else 0.0
    if peak <= 1e-6:
        # Entire clip is silence — still report exact duration accurately
        return AudioEnvelope(
            analyzed=True,
            format=fmt,
            duration_seconds=round(duration, 3),
            intro_seconds=0.0,
            outro_seconds=0.0,
            breaks=[],
            bins=[(round(t, 3), 0.0) for t, _ in raw_bins],
            bin_seconds=bin_seconds,
        )

    norm_bins = [(round(t, 3), round(v / peak, 4)) for t, v in raw_bins]
    norm_vals = [v for _, v in norm_bins]

    # Adaptive threshold relative to median active level so soft songs still work
    sorted_vals = sorted(v for v in norm_vals if v > 0.01)
    median_active = sorted_vals[len(sorted_vals) // 2] if sorted_vals else 0.5
    threshold = max(0.08, min(0.28, median_active * 0.25))

    # Require at least 2 consecutive active bins to avoid single click false starts
    def _is_active(idx: int) -> bool:
        return norm_vals[idx] >= threshold

    first_active_idx = 0
    found_start = False
    for i in range(len(norm_vals)):
        if _is_active(i) and (i + 1 >= len(norm_vals) or _is_active(i + 1) or norm_vals[i] >= threshold * 1.5):
            first_active_idx = i
            found_start = True
            break

    last_active_idx = len(norm_vals) - 1
    found_end = False
    for i in range(len(norm_vals) - 1, -1, -1):
        if _is_active(i) and (i - 1 < 0 or _is_active(i - 1) or norm_vals[i] >= threshold * 1.5):
            last_active_idx = i
            found_end = True
            break

    if not found_start or not found_end or last_active_idx < first_active_idx:
        return AudioEnvelope(
            analyzed=True,
            format=fmt,
            duration_seconds=round(duration, 3),
            intro_seconds=0.0,
            outro_seconds=0.0,
            breaks=[],
            bins=norm_bins,
            bin_seconds=bin_seconds,
        )

    intro_seconds = norm_bins[first_active_idx][0]
    active_end_sec = min(duration, norm_bins[last_active_idx][0] + bin_seconds)
    outro_seconds = max(0.0, duration - active_end_sec)

    # Detect sustained internal quiet breaks (>= 1.5s) between intro and outro
    min_break_bins = max(2, int(round(1.5 / bin_seconds)))
    breaks: list[tuple[float, float]] = []
    i = first_active_idx
    while i <= last_active_idx:
        if not _is_active(i):
            j = i
            while j <= last_active_idx and not _is_active(j):
                j += 1
            if j - i >= min_break_bins:
                b_start = norm_bins[i][0]
                b_end = min(active_end_sec, norm_bins[j - 1][0] + bin_seconds)
                if b_end - b_start >= 1.5:
                    breaks.append((round(b_start, 3), round(b_end, 3)))
            i = j
        else:
            i += 1

    return AudioEnvelope(
        analyzed=True,
        format=fmt,
        duration_seconds=round(duration, 3),
        intro_seconds=round(intro_seconds, 3),
        outro_seconds=round(outro_seconds, 3),
        breaks=breaks,
        bins=norm_bins,
        bin_seconds=bin_seconds,
    )


def compute_active_regions(envelope: AudioEnvelope) -> list[tuple[float, float]]:
    """Return sorted ``(start, end)`` active vocal/music spans excluding intro, outro, and breaks."""
    start = max(0.0, envelope.intro_seconds)
    end = max(start, envelope.duration_seconds - max(0.0, envelope.outro_seconds))
    if end <= start:
        return [(0.0, max(0.0, envelope.duration_seconds))]

    regions: list[tuple[float, float]] = []
    cursor = start
    for b_start, b_end in sorted(envelope.breaks):
        if b_start <= cursor or b_end >= end:
            continue
        if b_start > cursor:
            regions.append((cursor, b_start))
        cursor = max(cursor, b_end)
    if end > cursor:
        regions.append((cursor, end))
    return regions or [(start, end)]
