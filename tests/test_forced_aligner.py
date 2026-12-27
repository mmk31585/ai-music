from app.domain.lyrics.forced_aligner import (
    TimedWord,
    align_lyrics_to_words,
    alignment_stats,
    expand_segments_to_words,
    format_lrc_timestamp,
    normalize_for_align,
    render_aligned_lrc,
)


def test_align_persian_lyrics_preserves_official_text_and_order() -> None:
    words = [
        TimedWord(5.0, 5.6, "شب"),
        TimedWord(5.7, 6.2, "بخير"),
        TimedWord(6.3, 7.0, "ای"),
        TimedWord(7.1, 8.0, "شهر"),
        TimedWord(12.0, 12.5, "باد"),
        TimedWord(12.6, 13.2, "میاد"),
        TimedWord(13.3, 14.0, "آروم"),
    ]
    official = "شب بخیر ای شهر\nباد می‌آید آرام"

    aligned = align_lyrics_to_words(official, words, duration_seconds=20.0)
    assert len(aligned) == 2
    assert aligned[0].text == "شب بخیر ای شهر"
    assert aligned[1].text == "باد می‌آید آرام"
    assert aligned[0].start < aligned[1].start
    assert aligned[0].anchored is True
    assert aligned[1].anchored is True

    lrc = render_aligned_lrc(aligned)
    assert lrc.startswith("[00:05.00] شب بخیر ای شهر")
    assert format_lrc_timestamp(65.25) == "[01:05.25]"


def test_normalize_persian_colloquial_and_formal_forms() -> None:
    assert normalize_for_align("می‌روم") == normalize_for_align("میرم")
    assert normalize_for_align("می‌آید") == normalize_for_align("میاد")
    assert normalize_for_align("می روم") == normalize_for_align("میروم")
    assert normalize_for_align("است") == normalize_for_align("هست")
    assert normalize_for_align("باران آرام") == normalize_for_align("بارون آروم")
    assert normalize_for_align("شماره ۱۲۳") == normalize_for_align("شماره 123")
    assert normalize_for_align("ي ك ة") == normalize_for_align("ی ک ه")


def test_greedy_bug_regression_misheard_line_and_repeated_chorus_no_drift() -> None:
    """A misheard early line resembling a later chorus must NOT cascade drift."""
    def _make_line_words(start: float, tokens: list[str], step: float = 0.7) -> list[TimedWord]:
        out: list[TimedWord] = []
        t = start
        for tok in tokens:
            out.append(TimedWord(t, t + step - 0.1, tok))
            t += step
        return out

    words: list[TimedWord] = []
    # Verse 1 (0:10 - 0:26)
    words += _make_line_words(10.0, ["first", "morning", "light", "falls"])
    # Line 2 in audio is heavily garbled noise, nothing like official text,
    # except it happens to contain a word from the chorus at 2:10!
    words += _make_line_words(16.0, ["zzx", "echo", "qqv", "heartbeat"])
    words += _make_line_words(22.0, ["walking", "down", "the", "quiet", "road"])
    words += _make_line_words(28.0, ["holding", "on", "to", "every", "dream"])
    # Filler verse / bridge
    words += _make_line_words(45.0, ["silver", "clouds", "above", "the", "hill"])
    words += _make_line_words(65.0, ["waiting", "for", "the", "winter", "rain"])
    words += _make_line_words(90.0, ["memories", "are", "fading", "slow"])
    # Repeated chorus at 2:10 (130s)
    words += _make_line_words(130.0, ["tonight", "we", "shine", "echo", "heartbeat"])
    words += _make_line_words(136.0, ["forever", "young", "under", "the", "stars"])

    official = "\n".join(
        [
            "first morning light falls",
            "tonight we shine echo heartbeat",  # looks identical to chorus at 130s!
            "walking down the quiet road",
            "holding on to every dream",
            "silver clouds above the hill",
            "waiting for the winter rain",
            "memories are fading slow",
            "tonight we shine echo heartbeat",  # real chorus at 130s
            "forever young under the stars",
        ]
    )

    aligned = align_lyrics_to_words(official, words, duration_seconds=150.0)
    assert len(aligned) == 9

    # Lines 3, 4, 5 MUST remain locked to 22s, 28s, 45s — NOT pushed past 130s!
    assert abs(aligned[2].start - 22.0) < 0.2
    assert abs(aligned[3].start - 28.0) < 0.2
    assert abs(aligned[4].start - 45.0) < 0.2
    assert abs(aligned[5].start - 65.0) < 0.2
    assert abs(aligned[6].start - 90.0) < 0.2
    # And the REAL chorus at index 7 locks to 130s!
    assert abs(aligned[7].start - 130.0) < 0.2
    assert abs(aligned[8].start - 136.0) < 0.2

    # Strictly monotonic timestamps throughout
    for prev, curr in zip(aligned, aligned[1:]):
        assert curr.start >= prev.start


def test_lead_in_offset_is_applied_and_clamped_monotonic() -> None:
    words = [
        TimedWord(0.05, 0.4, "hello"),
        TimedWord(0.45, 0.8, "world"),
        TimedWord(5.0, 5.5, "second"),
        TimedWord(5.6, 6.0, "line"),
    ]
    aligned = align_lyrics_to_words(
        "hello world\nsecond line",
        words,
        duration_seconds=10.0,
        lead_in_seconds=0.15,
    )
    assert aligned[0].start == 0.0
    assert abs(aligned[1].start - 4.85) < 0.01


def test_segment_expansion_fallback_works_without_word_timestamps() -> None:
    words = expand_segments_to_words(
        [
            (4.0, 7.0, "من می‌روم به خانه"),
            (10.0, 14.0, "باران آرام می‌بارد"),
        ]
    )
    aligned = align_lyrics_to_words(
        "من میرم به خونه\nبارون آروم می‌بارد",
        words,
        duration_seconds=20.0,
    )
    assert len(aligned) == 2
    assert aligned[0].anchored is True
    assert aligned[1].anchored is True
    assert abs(aligned[0].start - 4.0) < 0.1
    assert abs(aligned[1].start - 10.0) < 0.1
    anchored_ratio, avg_conf = alignment_stats(aligned)
    assert anchored_ratio == 1.0
    assert avg_conf > 0.7


def test_no_words_returns_weighted_monotonic_fallback() -> None:
    official = "short\nthis is a significantly longer lyric line with many words"
    aligned = align_lyrics_to_words(official, [], duration_seconds=60.0)
    assert len(aligned) == 2
    assert all(not ln.anchored for ln in aligned)
    assert aligned[0].end - aligned[0].start < aligned[1].end - aligned[1].start
    assert aligned[0].start < aligned[1].start
