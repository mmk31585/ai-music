"""Unit tests for Persian + Finglish + English query & mood intent parser."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.engines.intent import (
    PersianFinglishIntentParser,
    normalize_query_text,
    parse_music_intent,
)
from app.main import app


def test_normalize_query_text_persian_arabic_digits_zwnj() -> None:
    assert normalize_query_text("آهنگِ شبانه‌ی آرامِ دههٔ ۸۰") == "اهنگ شبانه ی ارام دهه 80"
    assert normalize_query_text("بي‌كلام   شاد!!!") == "بی کلام شاد"
    assert normalize_query_text("  Rap   Farsi — 1404 ") == "rap farsi 1404"


@pytest.mark.parametrize(
    ("query", "expected_moods", "expected_genres", "expected_activity", "expected_tod"),
    [
        ("shad", {"uplifting", "happy"}, set(), None, None),
        ("ghamgin", {"melancholic", "sad"}, set(), None, None),
        ("rap farsi", set(), {"hip-hop"}, None, None),
        ("pop irani", set(), {"persian-pop"}, None, None),
        ("sonati", {"calm", "nostalgic"}, {"traditional"}, None, None),
        ("تمرکز", {"calm", "focused"}, set(), "working", None),
        ("ورزش", {"energetic"}, set(), "workout", None),
        ("آهنگ شبانه آرام", {"calm", "late_night", "atmospheric"}, set(), None, "night"),
        ("ashegune", {"romantic"}, set(), None, None),
        ("bi kalam", {"instrumental", "calm"}, set(), None, None),
        ("party", {"party", "energetic", "uplifting"}, set(), "party", None),
    ],
)
def test_persian_and_finglish_core_queries(
    query: str,
    expected_moods: set[str],
    expected_genres: set[str],
    expected_activity: str | None,
    expected_tod: str | None,
) -> None:
    intent = parse_music_intent(query, language="fa")
    assert expected_moods.issubset(set(intent.mood)), f"{query!r}: got moods={intent.mood}"
    assert expected_genres.issubset(
        set(intent.desired_genres)
    ), f"{query!r}: got genres={intent.desired_genres}"
    assert intent.activity == expected_activity, f"{query!r}: got activity={intent.activity}"
    assert intent.time_of_day == expected_tod, f"{query!r}: got tod={intent.time_of_day}"
    assert intent.source == "heuristic_fallback"
    assert intent.confidence >= 0.6


def test_specific_energy_valence_and_avoid_constraints() -> None:
    bi_kalam = parse_music_intent("bi kalam aram baraye tamarkoz")
    assert "vocals" in bi_kalam.avoid
    assert "aggressive" in bi_kalam.avoid
    assert bi_kalam.intent == "focus"
    assert bi_kalam.target_energy.max <= 0.52

    shad = parse_music_intent("shad")
    assert shad.target_valence.min >= 0.65
    assert shad.target_energy.min >= 0.58

    ghamgin = parse_music_intent("ghamgin")
    assert ghamgin.target_valence.max <= 0.38
    assert "very_sad" not in ghamgin.avoid

    # Negation must NOT add sad to mood
    not_sad = parse_music_intent("ahang ghamgin nabashe, shad va taze")
    assert "very_sad" in not_sad.avoid
    assert "sad" not in not_sad.mood
    assert "melancholic" not in not_sad.mood
    assert "uplifting" in not_sad.mood
    assert "recently_played" in not_sad.avoid
    assert not_sad.discovery_level >= 0.8

    # Persian ZWNJ and Arabic-letter variants
    zwnj_intent = parse_music_intent("موسیقی بی‌کلام، ملايم و عاشقانه")
    assert "vocals" in zwnj_intent.avoid
    assert "romantic" in zwnj_intent.mood
    assert "calm" in zwnj_intent.mood
    assert "aggressive" in zwnj_intent.avoid

    # Night calm query energy should stay gentle
    night_calm = parse_music_intent("آهنگ شبانه آرام")
    assert night_calm.time_of_day == "night"
    assert night_calm.target_energy.max <= 0.48
    assert "شبانه" in night_calm.summary


def test_word_boundaries_prevent_false_genre_or_mood_matches() -> None:
    trap_intent = parse_music_intent("trap beats")
    assert "trap" in trap_intent.desired_genres
    assert "hip-hop" not in trap_intent.desired_genres

    shadow_intent = parse_music_intent("music about shadow and saddle")
    assert "uplifting" not in shadow_intent.mood
    assert "sad" not in shadow_intent.mood

    popular_intent = parse_music_intent("popular songs")
    assert "pop" not in popular_intent.desired_genres


def test_language_hint_detection_for_finglish_and_persian() -> None:
    assert parse_music_intent("rap farsi").language_hint == "fa"
    assert parse_music_intent("pop irani").language_hint == "fa"
    assert parse_music_intent("sonati").language_hint == "fa"
    assert parse_music_intent("آهنگ شبانه آرام").language_hint == "fa"
    assert parse_music_intent("I need calm songs for studying", language="en").language_hint == "en"


def test_compound_persian_genres_do_not_pollute_generic_tags() -> None:
    pop_ir = parse_music_intent("پاپ ایرانی شاد")
    assert pop_ir.desired_genres == ["persian-pop"]
    assert "uplifting" in pop_ir.mood

    class_ir = parse_music_intent("موسیقی کلاسیک ایرانی")
    assert class_ir.desired_genres == ["traditional"]

    rap_fa = parse_music_intent("رپ فارسی پرانرژی")
    assert rap_fa.desired_genres == ["hip-hop"]
    assert "energetic" in rap_fa.mood
    assert rap_fa.target_energy.min >= 0.60


def test_after_work_does_not_misclassify_as_working() -> None:
    intent = parse_music_intent("بعد از کار خسته‌ام، یه چیز آروم")
    assert intent.activity == "relaxing"
    assert intent.intent == "emotional_reset"


@pytest.mark.asyncio
async def test_async_parser_wrapper_and_empty_input() -> None:
    parser = PersianFinglishIntentParser()
    res = await parser.parse_intent("ashegune shabane")
    assert "romantic" in res.mood
    assert res.time_of_day == "night"

    empty = await parser.parse_intent("   ", language="fa")
    assert empty.source == "heuristic_fallback"
    assert empty.mood == []


def test_context_parse_endpoint_propagates_time_of_day_and_signals() -> None:
    client = TestClient(app)
    resp = client.post(
        "/internal/v1/context/parse",
        json={
            "user_id": "test-user",
            "session_id": "s-finglish",
            "message": "آهنگ شبانه آرام",
            "language": "fa",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["time_of_day"] == "night"
    assert body["language_hint"] == "fa"
    assert "calm" in body["mood"]
    assert "time:night" in body["matched_signals"]
