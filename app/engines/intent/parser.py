"""Deterministic Persian + Finglish + English music query & mood intent parser.

Handles natural search, mood explorer, and radio-seeding queries without heavy
ML dependencies (no ``hazm`` required), so it runs smoothly in slim serverless
and edge runtimes.
"""

from __future__ import annotations

import re
import unicodedata

from app.domain.intelligence.schemas import (
    EnergyRange,
    MusicIntent,
    TimeOfDay,
    ValenceRange,
)

# Arabic / Persian character normalization for resilient matching
_CHAR_TRANSLATION = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic yeh ي -> Persian ی
        "\u0649": "\u06cc",  # Alef maksura ى -> Persian ی
        "\u0643": "\u06a9",  # Arabic kaf ك -> Persian ک
        "\u0623": "\u0627",  # أ -> ا
        "\u0625": "\u0627",  # إ -> ا
        "\u0622": "\u0627",  # آ -> ا (matching copy only)
        "\u0671": "\u0627",  # ٱ -> ا
        "\u0629": "\u0647",  # ة -> ه
        "\u0640": "",  # Tatweel ـ
        "\u200c": " ",  # ZWNJ -> space for compound/phrase matching
        "\u200d": "",  # ZWJ
        "\ufeff": "",  # BOM
        # Persian & Arabic-Indic digits -> ASCII
        "\u06f0": "0",
        "\u06f1": "1",
        "\u06f2": "2",
        "\u06f3": "3",
        "\u06f4": "4",
        "\u06f5": "5",
        "\u06f6": "6",
        "\u06f7": "7",
        "\u06f8": "8",
        "\u06f9": "9",
        "\u0660": "0",
        "\u0661": "1",
        "\u0662": "2",
        "\u0663": "3",
        "\u0664": "4",
        "\u0665": "5",
        "\u0666": "6",
        "\u0667": "7",
        "\u0668": "8",
        "\u0669": "9",
    }
)

# Arabic diacritics (harakat, shadda, sukun, superscript alef)
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
# Punctuation turned into spaces (preserve & for r&b)
_PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06ff&]+")
_MULTISPACE_RE = re.compile(r"\s+")
_PERSIAN_SCRIPT_RE = re.compile(r"[\u0600-\u06ff]")

# Ordered negation / avoidance rules (matched & masked before positive mood extraction)
_AVOID_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "very_sad",
        (
            "خیلی غمگین نباش",
            "غمگین نباشه",
            "غمگین نباش",
            "غمگین نه",
            "نه غمگین",
            "بدون غم",
            "ناراحت نباشه",
            "ناراحت نباش",
            "ghamgin nabashe",
            "ghamgin nabash",
            "bi gham",
            "no sad",
            "not sad",
            "not too sad",
            "without sad",
            "avoid sad",
            "too sad",
        ),
    ),
    (
        "aggressive",
        (
            "خشن نباشه",
            "خشن نباش",
            "نه خشن",
            "سنگین نباشه",
            "سنگین نباش",
            "شلوغ نباشه",
            "شلوغ نباش",
            "پر سر و صدا نباشه",
            "پر سروصدا نباشه",
            "khashn nabashe",
            "khashn nabash",
            "sangin nabashe",
            "shologh nabashe",
            "not aggressive",
            "no aggressive",
            "no heavy",
            "not heavy",
            "no loud",
            "not loud",
            "no metal",
        ),
    ),
    (
        "high_intensity",
        (
            "تند نباشه",
            "تند نباش",
            "خیلی تند نباشه",
            "tond nabashe",
            "tond nabash",
            "not too fast",
            "not fast",
        ),
    ),
    (
        "recently_played",
        (
            "تکراری نباشه",
            "تکراری نباش",
            "تکراری نه",
            "همیشگی نباشه",
            "همیشگی نباش",
            "tekrari nabashe",
            "tekrari nabash",
            "not repetitive",
            "no repeats",
            "no repeat",
            "not heard before",
        ),
    ),
    (
        "vocals",
        (
            "بی کلام",
            "بیکلام",
            "بدون کلام",
            "بدون خواننده",
            "بدون صدا",
            "ساز تنها",
            "موسیقی متن",
            "bi kalam",
            "bikalam",
            "bedoon kalam",
            "bedun kalam",
            "bedoon khanande",
            "bedun khanande",
            "no vocals",
            "no vocal",
            "without vocals",
            "without vocal",
            "instrumental",
            "instrumentals",
        ),
    ),
    (
        "happy_negated",
        (
            "شاد نباشه",
            "شاد نباش",
            "خوب نیستم",
            "shad nabashe",
            "shad nabash",
            "not happy",
            "no happy",
        ),
    ),
)

# Finglish markers that indicate Persian language intent even in Latin script
_FINGLISH_MARKERS: frozenset[str] = frozenset(
    {
        "shad",
        "shadi",
        "ghamgin",
        "gham",
        "farsi",
        "irani",
        "sonati",
        "sonnati",
        "asil",
        "talfighi",
        "mahali",
        "ashegune",
        "asheghune",
        "asheghane",
        "ashegane",
        "eshgh",
        "eshg",
        "bi kalam",
        "bikalam",
        "bedoon kalam",
        "bedun kalam",
        "aram",
        "aroom",
        "arum",
        "aramesh",
        "molayem",
        "tamarkoz",
        "varzesh",
        "bashgah",
        "davidan",
        "tamrin",
        "ranandegi",
        "jade",
        "shab",
        "shabane",
        "shabune",
        "sobh",
        "sobhgahi",
        "ghorub",
        "ghoroub",
        "khab",
        "lalayi",
        "esterahat",
        "khaste",
        "khastam",
        "mehmooni",
        "mehmani",
        "jashn",
        "raghs",
        "dorehami",
        "tavalod",
        "delgir",
        "deltang",
        "deltangi",
        "tanha",
        "afsorde",
        "narahat",
        "gerye",
        "khatere",
        "khatereh",
        "ghadimi",
        "ghadim",
        "royayi",
        "fazasaz",
        "sinemayi",
        "donafare",
        "ehsasi",
        "khoshhal",
        "sarhal",
        "jadid",
        "taze",
        "motefavet",
        "tekrari",
        "dars",
        "motalee",
        "emtahan",
        "ghahve",
        "ahang",
        "mozik",
        "musighi",
        "moosighi",
        "khafan",
        "tond",
        "por energy",
        "por enerzhi",
        "enerzhi",
        "dahe 60",
        "dahe 70",
        "dahe 80",
        "persian pop",
        "persian rap",
        "persian classical",
    }
)

# Genre detection rules: ordered compound-first so "rap farsi" / "pop irani" match before
# generic "rap" / "pop" and "کلاسیک ایرانی" matches before generic "کلاسیک".
_GENRE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "persian-pop",
        (
            "پاپ ایرانی",
            "پاپ فارسی",
            "pop irani",
            "irani pop",
            "persian pop",
            "pop farsi",
            "farsi pop",
            "iranian pop",
        ),
    ),
    (
        "traditional",
        (
            "کلاسیک ایرانی",
            "موسیقی سنتی",
            "سنتی ایرانی",
            "persian classical",
            "iranian classical",
            "musighi sonati",
            "moosighi sonati",
            "traditional",
            "sonati",
            "sonnati",
            "سنتی",
            "اصیل",
            "سه تار",
            "کمانچه",
            "سنتور",
            "تار",
            "asil",
        ),
    ),
    (
        "hip-hop",
        (
            "رپ فارسی",
            "هیپ هاپ فارسی",
            "rap farsi",
            "farsi rap",
            "persian rap",
            "iranian rap",
            "hip hop farsi",
            "hiphop farsi",
            "هیپ هاپ",
            "هیپهاپ",
            "hip hop",
            "hiphop",
            "رپ",
            "rap",
        ),
    ),
    ("fusion", ("تلفیقی", "talfighi", "fusion")),
    (
        "folk",
        (
            "محلی",
            "فولک",
            "بومی",
            "کردی",
            "لری",
            "گیلکی",
            "اذری",
            "mahali",
            "folk",
            "kordi",
            "lori",
            "gilaki",
            "azari",
        ),
    ),
    ("lo-fi", ("لو فای", "لوفای", "lo fi", "lofi")),
    ("r&b", ("ار اند بی", "اراندبی", "r&b", "rnb")),
    (
        "electronic",
        (
            "الکترونیک",
            "تکنو",
            "هاوس",
            "ترنس",
            "electronic",
            "elektronik",
            "techno",
            "house",
            "trance",
            "edm",
            "synth",
        ),
    ),
    ("ambient", ("امبینت", "ambient")),
    ("indie", ("ایندی", "indie")),
    ("alternative", ("الترناتیو", "alternative", "alt rock")),
    ("rock", ("پست راک", "post rock", "راک", "rock", "rak")),
    ("classical", ("نئوکلاسیک", "neoclassical", "کلاسیک", "classical", "kelasik")),
    ("jazz", ("جز", "جاز", "jazz")),
    ("blues", ("بلوز", "blues")),
    ("metal", ("متال", "metal")),
    ("acoustic", ("اکوستیک", "گیتار", "acoustic", "akustik")),
    ("trap", ("ترپ", "trap")),
    ("soul", ("سول", "soul")),
    ("downtempo", ("داون تمپو", "downtempo")),
    ("pop", ("پاپ", "pop")),
)

# Default mood / energy hints when a user searches purely by genre (e.g. "sonati" or "rap farsi")
_GENRE_DEFAULTS: dict[str, tuple[list[str], tuple[float, float], tuple[float, float]]] = {
    "traditional": (["calm", "nostalgic"], (0.22, 0.58), (0.28, 0.68)),
    "hip-hop": (["energetic"], (0.52, 0.90), (0.35, 0.80)),
    "ambient": (["calm", "atmospheric"], (0.10, 0.42), (0.30, 0.68)),
    "lo-fi": (["calm", "focused"], (0.18, 0.48), (0.35, 0.72)),
    "metal": (["energetic", "aggressive"], (0.78, 1.0), (0.20, 0.60)),
}

# Context phrases like "بعد از کار" ("after work") must not trigger activity="working"
_AFTER_WORK_RE = re.compile(r"(بعد از کار|after work|bad az kar)")

_PERSIAN_GENRE_LABELS: dict[str, str] = {
    "persian-pop": "پاپ ایرانی",
    "pop": "پاپ",
    "hip-hop": "رپ و هیپ‌هاپ",
    "traditional": "سنتی",
    "fusion": "تلفیقی",
    "folk": "فولک و محلی",
    "lo-fi": "لوفای",
    "r&b": "آراندبی",
    "electronic": "الکترونیک",
    "ambient": "امبینت",
    "indie": "ایندی",
    "alternative": "آلترناتیو",
    "rock": "راک",
    "classical": "کلاسیک",
    "jazz": "جز",
    "blues": "بلوز",
    "metal": "متال",
    "acoustic": "آکوستیک",
    "trap": "ترپ",
    "soul": "سول",
    "downtempo": "داون‌تمپو",
}

_PERSIAN_MOOD_LABELS: dict[str, str] = {
    "calm": "آرام",
    "relaxed": "ریلکس",
    "uplifting": "شاد",
    "happy": "شاد",
    "melancholic": "غمگین",
    "sad": "غمگین",
    "romantic": "عاشقانه",
    "nostalgic": "نوستالژیک",
    "atmospheric": "اتمسفریک",
    "energetic": "پرانرژی",
    "focused": "تمرکز",
    "instrumental": "بی‌کلام",
    "party": "مهمانی",
    "late_night": "شبانه",
}


def normalize_query_text(text: str) -> str:
    """Normalize Persian, Arabic-variant, Finglish, and English queries for matching."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text)
    norm = norm.translate(_CHAR_TRANSLATION)
    norm = _DIACRITICS_RE.sub("", norm)
    norm = norm.lower()
    norm = _PUNCT_RE.sub(" ", norm)
    norm = _MULTISPACE_RE.sub(" ", norm).strip()
    return norm


def _has_term(text: str, term: str) -> bool:
    """Check whether ``term`` matches on clean token boundaries in normalized ``text``."""
    if not term or not text:
        return False
    # For both Latin/Finglish and Persian after punctuation->space normalization,
    # padding with spaces avoids false positives like "rap" in "trap" or "shad" in "shadow".
    padded = f" {text} "
    if f" {term} " in padded:
        return True
    # Allow common Persian/English morphological suffixes for multi-char Persian stems
    # (e.g., "نوستالژ" matches "نوستالژیک", "خسته‌ام" normalized to "خسته ام", "آهنگ" etc.)
    if _PERSIAN_SCRIPT_RE.search(term) and len(term) >= 4:
        return bool(re.search(rf"(?:^|\s){re.escape(term)}", text))
    # Handle hyphen/space-free Finglish compounds like "bikalam" vs "bi kalam"
    if " " not in term and len(term) >= 5 and re.fullmatch(r"[a-z0-9&]+", term):
        return bool(re.search(rf"\b{re.escape(term)}\b", text))
    return False


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(_has_term(text, term) for term in terms)


def _mask_terms(text: str, terms: tuple[str, ...]) -> tuple[str, bool]:
    """Remove matched terms from ``text`` so negated phrases don't trigger positive rules."""
    matched = False
    out = f" {text} "
    for term in terms:
        target = f" {term} "
        if target in out:
            matched = True
            out = out.replace(target, " ")
        elif _PERSIAN_SCRIPT_RE.search(term) and len(term) >= 4:
            new_out, count = re.subn(rf"(?:^|\s){re.escape(term)}\S*", " ", out)
            if count > 0:
                matched = True
                out = new_out
    return _MULTISPACE_RE.sub(" ", out).strip(), matched


def _detect_language_hint(raw_text: str, normalized: str, default_lang: str) -> str:
    if _PERSIAN_SCRIPT_RE.search(raw_text):
        return "fa"
    if any(_has_term(normalized, marker) for marker in _FINGLISH_MARKERS):
        return "fa"
    if re.search(r"\b(the|for|with|want|need|music|songs?|no|not|without|feeling)\b", normalized):
        return "en"
    return "fa" if default_lang.startswith("fa") else "en"


def parse_music_intent(message: str, language: str = "fa") -> MusicIntent:
    """Extract structured ``MusicIntent`` from Persian, Finglish, or English text."""
    text = normalize_query_text(message)
    if not text:
        return MusicIntent(
            source="heuristic_fallback",
            model_used="heuristic-v2",
            language_hint="fa" if language.startswith("fa") else "en",
            summary=(
                "پیشنهاد بر اساس حال‌وهوا و نیاز فعلی"
                if language.startswith("fa")
                else "Recommendations tailored to your current context"
            ),
        )

    lang_hint = _detect_language_hint(message, text, language)
    is_fa = lang_hint == "fa" or language.startswith("fa")

    moods: list[str] = []
    avoid: list[str] = []
    genres: list[str] = []
    signals: list[str] = []
    activity: str | None = None
    intent = "contextual_discovery"
    time_of_day: TimeOfDay | None = None
    e_min, e_max = 0.35, 0.70
    v_min, v_max = 0.35, 0.75
    discovery = 0.40

    # 1. Negations & avoidance constraints first (mask matched spans for positive parsing)
    positive_text = text
    happy_negated = False
    for avoid_key, phrases in _AVOID_RULES:
        positive_text, hit = _mask_terms(positive_text, phrases)
        if not hit:
            continue
        if avoid_key == "happy_negated":
            happy_negated = True
            v_max = min(v_max, 0.50)
            signals.append("negate:happy")
            continue
        if avoid_key not in avoid:
            avoid.append(avoid_key)
            signals.append(f"avoid:{avoid_key}")
        if avoid_key == "very_sad":
            v_min = max(v_min, 0.42)
        elif avoid_key == "aggressive":
            e_max = min(e_max, 0.65)
        elif avoid_key == "high_intensity":
            e_max = min(e_max, 0.62)
        elif avoid_key == "recently_played":
            discovery = max(discovery, 0.80)
        elif avoid_key == "vocals":
            if "instrumental" not in moods:
                moods.append("instrumental")
            if "calm" not in moods:
                moods.append("calm")

    # 2. Positive discovery / freshness cues
    if _has_any(
        positive_text,
        (
            "همیشگی",
            "متفاوت",
            "جدید",
            "تازه",
            "کشف",
            "jadid",
            "taze",
            "motefavet",
            "new",
            "discover",
            "different",
            "fresh",
        ),
    ):
        discovery = max(discovery, 0.80)
        if "recently_played" not in avoid:
            avoid.append("recently_played")
        signals.append("discovery:high")

    # 3. Time of day detection
    if _has_any(
        text,
        (
            "شبانه",
            "شب",
            "نصف شب",
            "اخر شب",
            "تاریکی",
            "night",
            "late night",
            "midnight",
            "nocturnal",
            "shab",
            "shabane",
            "shabune",
            "nesf shab",
            "akhar shab",
        ),
    ):
        time_of_day = "night"
        signals.append("time:night")
    elif _has_any(
        text,
        ("صبحگاهی", "صبح", "بیدار", "morning", "wake up", "sunrise", "sobh", "sobhgahi"),
    ):
        time_of_day = "morning"
        signals.append("time:morning")
    elif _has_any(
        text,
        ("غروب", "عصرگاهی", "شامگاه", "evening", "sunset", "dusk", "ghorub", "ghoroub"),
    ):
        time_of_day = "evening"
        signals.append("time:evening")
    elif _has_any(
        text,
        ("بعدازظهر", "بعد از ظهر", "ظهر", "عصر", "afternoon", "noon", "zohr", "asr", "bad az zohr"),
    ):
        time_of_day = "afternoon"
        signals.append("time:afternoon")

    # 4. Activities & primary intent (mask "after work" so it won't falsely map to "working")
    activity_text = _AFTER_WORK_RE.sub(" ", positive_text)
    activity_text = _MULTISPACE_RE.sub(" ", activity_text).strip()

    if _has_any(
        text,
        (
            "رانندگی شب",
            "رانندگی شبانه",
            "جاده شب",
            "جاده شبانه",
            "night drive",
            "night driving",
            "driving at night",
            "ranandegi shab",
            "jade shab",
        ),
    ):
        activity = "night_driving"
        intent = "night_drive"
        time_of_day = "night"
        moods.extend(["atmospheric", "cinematic"])
        e_min, e_max = 0.40, 0.72
        discovery = max(discovery, 0.65)
        signals.append("activity:night_driving")
    elif _has_any(
        activity_text,
        (
            "رانندگی",
            "جاده",
            "مسافرت",
            "سفر",
            "drive",
            "driving",
            "road trip",
            "ranandegi",
            "jade",
            "mosaferat",
            "safar",
        ),
    ):
        activity = "driving"
        moods.append("energetic")
        e_min, e_max = 0.55, 0.85
        signals.append("activity:driving")
    elif _has_any(
        activity_text,
        (
            "مطالعه",
            "درس",
            "امتحان",
            "study",
            "studying",
            "exam",
            "dars",
            "motalee",
            "emtahan",
        ),
    ):
        activity = "studying"
        intent = "focus"
        moods.extend(["calm", "focused"])
        e_min, e_max = 0.18, 0.48
        if "aggressive" not in avoid:
            avoid.append("aggressive")
        signals.append("activity:studying")
    elif _has_any(
        activity_text,
        (
            "تمرکز",
            "متمرکز",
            "کار",
            "کد زدن",
            "برنامه نویسی",
            "focus",
            "focused",
            "concentration",
            "work",
            "working",
            "coding",
            "programming",
            "deep work",
            "tamarkoz",
            "kar",
        ),
    ):
        activity = "working"
        intent = "focus"
        moods.extend(["calm", "focused"])
        e_min, e_max = 0.18, 0.48
        if "aggressive" not in avoid:
            avoid.append("aggressive")
        signals.append("activity:working")
    elif _has_any(
        activity_text,
        (
            "ورزش",
            "باشگاه",
            "دویدن",
            "تمرین",
            "فیتنس",
            "workout",
            "gym",
            "run",
            "running",
            "fitness",
            "training",
            "exercise",
            "varzesh",
            "bashgah",
            "davidan",
            "tamrin",
        ),
    ):
        activity = "workout"
        intent = "energetic_boost"
        moods.append("energetic")
        e_min, e_max = 0.72, 1.0
        v_min = max(v_min, 0.50)
        signals.append("activity:workout")
    elif _has_any(
        activity_text,
        (
            "مهمانی",
            "مهمونی",
            "پارتی",
            "جشن",
            "رقص",
            "دورهمی",
            "تولد",
            "بزن برقص",
            "party",
            "dance",
            "dancing",
            "club",
            "rave",
            "mehmooni",
            "mehmani",
            "jashn",
            "raghs",
            "dorehami",
            "tavalod",
            "bezn beraghs",
        ),
    ):
        activity = "party"
        intent = "energetic_boost"
        moods.extend(["party", "energetic", "uplifting"])
        e_min, e_max = 0.72, 1.0
        v_min, v_max = 0.60, 0.98
        signals.append("activity:party")
    elif _has_any(
        activity_text,
        (
            "خواب",
            "لالایی",
            "قبل خواب",
            "sleep",
            "sleeping",
            "bedtime",
            "lullaby",
            "khab",
            "lalayi",
        ),
    ):
        activity = "sleeping"
        intent = "emotional_reset"
        moods.extend(["calm", "relaxed"])
        e_min, e_max = 0.10, 0.38
        v_min, v_max = 0.25, 0.65
        signals.append("activity:sleeping")
    elif _has_any(
        activity_text,
        (
            "استراحت",
            "ارامش",
            "خسته",
            "relax",
            "relaxing",
            "rest",
            "tired",
            "exhausted",
            "unwind",
            "esterahat",
            "aramesh",
            "khaste",
            "khastam",
        ),
    ):
        activity = "relaxing"
        intent = "emotional_reset"
        moods.extend(["calm", "relaxed"])
        e_min, e_max = 0.15, 0.45
        signals.append("activity:relaxing")
    elif _has_any(
        activity_text,
        ("کافه", "قهوه", "چای", "cafe", "coffee", "tea", "ghahve", "chay"),
    ):
        activity = "cafe"
        intent = "comfort"
        moods.extend(["warm", "relaxed"])
        e_min, e_max = 0.25, 0.58
        signals.append("activity:cafe")

    # 5. Moods (Persian + Finglish + English on negation-masked text)
    if _has_any(
        positive_text,
        (
            "ارام",
            "اروم",
            "ملایم",
            "سکوت",
            "ریلکس",
            "لطیف",
            "ساکت",
            "دنج",
            "calm",
            "chill",
            "peaceful",
            "soft",
            "gentle",
            "relaxed",
            "mellow",
            "soothing",
            "aram",
            "aroom",
            "arum",
            "molayem",
            "denj",
            "latif",
        ),
    ):
        if "calm" not in moods:
            moods.append("calm")
        e_max = min(e_max, 0.52)
        if e_min > e_max:
            e_min = max(0.10, e_max - 0.25)
        if _has_any(positive_text, ("ملایم", "molayem", "soft", "gentle")):
            for tag in ("aggressive", "high_intensity"):
                if tag not in avoid:
                    avoid.append(tag)
        signals.append("mood:calm")

    if not happy_negated and _has_any(
        positive_text,
        (
            "شاد",
            "شادی",
            "خوشحال",
            "حال خوب",
            "سرحال",
            "happy",
            "uplifting",
            "joy",
            "joyful",
            "cheerful",
            "good mood",
            "upbeat",
            "shad",
            "shadi",
            "khoshhal",
            "sarhal",
            "hal khob",
            "hal khoob",
        ),
    ):
        moods.extend(["uplifting", "happy"])
        if intent == "contextual_discovery":
            intent = "energetic_boost"
        e_min = max(e_min, 0.58)
        e_max = max(e_max, 0.92)
        v_min = max(v_min, 0.65)
        v_max = max(v_max, 0.98)
        signals.append("mood:uplifting")

    if "very_sad" not in avoid and _has_any(
        positive_text,
        (
            "غمگین",
            "غم",
            "دلگیر",
            "افسرده",
            "تنها",
            "دلتنگ",
            "دلتنگی",
            "دپ",
            "گریه",
            "ناراحت",
            "sad",
            "melancholic",
            "melancholy",
            "depressed",
            "lonely",
            "heartbreak",
            "blue",
            "ghamgin",
            "gham",
            "delgir",
            "deltang",
            "deltangi",
            "tanha",
            "dep",
            "gerye",
            "afsorde",
            "narahat",
        ),
    ):
        moods.extend(["melancholic", "sad"])
        if intent == "contextual_discovery":
            intent = "emotional_reset"
        e_min = min(e_min, 0.18)
        e_max = min(e_max, 0.48)
        v_min, v_max = 0.08, 0.38
        signals.append("mood:melancholic")

    if _has_any(
        positive_text,
        (
            "عاشقانه",
            "رمانتیک",
            "عشق",
            "دونفره",
            "دو نفره",
            "احساسی",
            "love",
            "romantic",
            "romance",
            "ashegune",
            "asheghune",
            "asheghane",
            "ashegane",
            "ashegh",
            "eshgh",
            "eshg",
            "romantik",
            "ehsasi",
            "donafare",
        ),
    ):
        moods.append("romantic")
        if intent == "contextual_discovery":
            intent = "comfort"
        if activity not in ("workout", "party"):
            e_min = min(e_min, 0.25)
            e_max = min(e_max, 0.58)
        v_min = max(v_min, 0.35)
        v_max = max(v_max, 0.78)
        signals.append("mood:romantic")

    if _has_any(
        positive_text,
        (
            "نوستالژ",
            "قدیمی",
            "خاطره",
            "دهه 60",
            "دهه 70",
            "دهه 80",
            "nostalg",
            "retro",
            "oldies",
            "vintage",
            "memory",
            "memories",
            "nostal",
            "ghadimi",
            "ghadim",
            "khatere",
            "khatereh",
            "dahe 60",
            "dahe 70",
            "dahe 80",
        ),
    ):
        moods.append("nostalgic")
        signals.append("mood:nostalgic")

    if _has_any(
        positive_text,
        (
            "رویایی",
            "فضاساز",
            "اتمسفریک",
            "سینمایی",
            "خیالی",
            "dreamy",
            "atmospheric",
            "cinematic",
            "ethereal",
            "royayi",
            "fazasaz",
            "sinemayi",
        ),
    ):
        moods.append("atmospheric")
        signals.append("mood:atmospheric")

    if _has_any(
        positive_text,
        (
            "پرانرژی",
            "پر انرژی",
            "انرژی",
            "بمب",
            "تند",
            "هیجان",
            "پرشور",
            "خفن",
            "energetic",
            "energy",
            "high energy",
            "hype",
            "pump",
            "fast",
            "por energy",
            "por enerzhi",
            "enerzhi",
            "enrji",
            "tond",
            "khafan",
            "bomb",
        ),
    ):
        moods.append("energetic")
        e_min = max(e_min, 0.60)
        e_max = max(e_max, 0.95)
        signals.append("mood:energetic")

    if time_of_day == "night" and activity != "party":
        if "late_night" not in moods:
            moods.append("late_night")
        if "atmospheric" not in moods:
            moods.append("atmospheric")
        if activity is None and "energetic" not in moods and "uplifting" not in moods:
            e_min = min(e_min, 0.15)
            e_max = min(e_max, 0.48)

    # 6. Genres (compound-first so "rap farsi", "pop irani", "کلاسیک ایرانی" resolve accurately)
    genre_text = positive_text
    for genre_key, aliases in _GENRE_RULES:
        if genre_key == "pop" and "persian-pop" in genres:
            continue
        if genre_key == "classical" and "traditional" in genres and not _has_any(
            genre_text, ("نئوکلاسیک", "neoclassical", "kelasik")
        ):
            # Avoid adding Western "classical" when "کلاسیک ایرانی" matched "traditional"
            continue
        if _has_any(genre_text, aliases):
            if genre_key not in genres:
                genres.append(genre_key)
                signals.append(f"genre:{genre_key}")
            genre_text, _ = _mask_terms(genre_text, aliases)

    # Apply gentle genre defaults when user queried primarily by genre (no explicit mood/activity)
    if genres and not moods and activity is None:
        primary = genres[0]
        if primary in _GENRE_DEFAULTS:
            def_moods, (ge_min, ge_max), (gv_min, gv_max) = _GENRE_DEFAULTS[primary]
            moods.extend(def_moods)
            e_min, e_max = ge_min, ge_max
            v_min, v_max = gv_min, gv_max

    if not moods:
        moods = ["balanced"]

    # Normalize energy/valence ranges
    e_min = max(0.0, min(1.0, e_min))
    e_max = max(e_min, min(1.0, e_max))
    v_min = max(0.0, min(1.0, v_min))
    v_max = max(v_min, min(1.0, v_max))

    dedup_moods = list(dict.fromkeys(moods))
    dedup_avoid = list(dict.fromkeys(avoid))
    dedup_genres = list(dict.fromkeys(genres))
    dedup_signals = list(dict.fromkeys(signals))

    summary = _build_summary(
        is_fa=is_fa,
        activity=activity,
        intent=intent,
        moods=dedup_moods,
        genres=dedup_genres,
        time_of_day=time_of_day,
    )

    confidence = round(min(0.95, 0.58 + 0.08 * len(dedup_signals)), 2) if dedup_signals else 0.55

    return MusicIntent(
        intent=intent,
        activity=activity,
        mood=dedup_moods,
        target_energy=EnergyRange(min=round(e_min, 2), max=round(e_max, 2)),
        target_valence=ValenceRange(min=round(v_min, 2), max=round(v_max, 2)),
        discovery_level=round(discovery, 2),
        familiarity=round(1.0 - discovery, 2),
        avoid=dedup_avoid,
        desired_genres=dedup_genres,
        confidence=confidence,
        source="heuristic_fallback",
        model_used="heuristic-v2",
        summary=summary,
        time_of_day=time_of_day,
        language_hint=lang_hint,
        matched_signals=dedup_signals,
    )


def _build_summary(
    *,
    is_fa: bool,
    activity: str | None,
    intent: str,
    moods: list[str],
    genres: list[str],
    time_of_day: TimeOfDay | None,
) -> str:
    if activity == "night_driving":
        return (
            "فضای اتمسفریک برای رانندگی شبانه"
            if is_fa
            else "Atmospheric night driving mix"
        )
    if activity == "party":
        return (
            "آهنگ‌های پرانرژی برای مهمانی و جشن"
            if is_fa
            else "High-energy party and dance mix"
        )
    if activity == "workout":
        return (
            "آهنگ‌های پرانرژی برای ورزش و تمرین"
            if is_fa
            else "High-energy workout mix"
        )
    if intent == "focus":
        return "آرام و مناسب تمرکز" if is_fa else "Calm focus session"
    if activity in ("relaxing", "sleeping"):
        return "ملایم برای آرامش و رهایی از خستگی" if is_fa else "Calming reset mix"

    if is_fa:
        parts: list[str] = []
        if genres:
            parts.append("، ".join(_PERSIAN_GENRE_LABELS.get(g, g) for g in genres[:2]))
        mood_labels = [
            _PERSIAN_MOOD_LABELS[m]
            for m in moods
            if m in _PERSIAN_MOOD_LABELS
        ]
        if mood_labels:
            parts.append(" و ".join(dict.fromkeys(mood_labels[:2])))
        elif time_of_day == "night":
            parts.append("شبانه")
        if parts:
            return f"پیشنهاد {' — '.join(parts)}"
        return "پیشنهاد بر اساس حال‌وهوا و نیاز فعلی"

    en_parts: list[str] = []
    if genres:
        en_parts.append(", ".join(genres[:2]))
    clean_moods = [m.replace("_", " ") for m in moods if m != "balanced"]
    if clean_moods:
        en_parts.append(" & ".join(clean_moods[:2]))
    if en_parts:
        return f"Mix for {' — '.join(en_parts)}"
    return "Recommendations tailored to your current context"


class PersianFinglishIntentParser:
    """Async-friendly wrapper around ``parse_music_intent`` matching ``LLMProvider``."""

    async def parse_intent(self, message: str, language: str = "fa") -> MusicIntent:
        return parse_music_intent(message, language=language)
