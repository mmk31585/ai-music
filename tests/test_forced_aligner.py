from app.domain.lyrics.forced_aligner import (
    TimedWord,
    align_lyrics_to_words,
    format_lrc_timestamp,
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

    lrc = render_aligned_lrc(aligned)
    assert lrc.startswith("[00:05.00] شب بخیر ای شهر")
    assert format_lrc_timestamp(65.25) == "[01:05.25]"
