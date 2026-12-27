from __future__ import annotations

import json
import logging
import os
from typing import Protocol

from app.config import settings
from app.domain.intelligence.schemas import EnergyRange, MusicIntent, ValenceRange

logger = logging.getLogger(__name__)

_INTENT_SYSTEM_PROMPT = """You are MUSE's Music Context & Intent Parser.
Convert the user's natural language request (Persian or English) into a structured JSON object
representing what they need RIGHT NOW (do NOT invent song names or track IDs).

Return ONLY valid JSON with these exact keys:
{
  "intent": "emotional_reset | focus | energetic_boost | night_drive | comfort | contextual_discovery",
  "activity": string or null,
  "mood": [strings like "calm", "nostalgic", "dreamy", "uplifting", "focused", "atmospheric", "relaxed"],
  "target_energy": {"min": 0.0-1.0, "max": 0.0-1.0},
  "target_valence": {"min": 0.0-1.0, "max": 0.0-1.0},
  "discovery_level": 0.0-1.0,
  "familiarity": 0.0-1.0,
  "avoid": [strings like "very_sad", "aggressive", "high_energy", "recently_played", "vocals"],
  "desired_genres": [strings],
  "confidence": 0.0-1.0,
  "summary": "short natural summary in the user's language"
}
"""


class LLMProvider(Protocol):
    async def parse_intent(self, message: str, language: str = "fa") -> MusicIntent:
        ...


class HeuristicFallbackParser:
    """Deterministic Persian + English intent extractor used when LLM is unavailable."""

    async def parse_intent(self, message: str, language: str = "fa") -> MusicIntent:
        text = message.lower().strip()
        moods: list[str] = []
        avoid: list[str] = []
        genres: list[str] = []
        activity: str | None = None
        intent = "contextual_discovery"
        e_min, e_max = 0.35, 0.70
        v_min, v_max = 0.35, 0.75
        discovery = 0.40

        # Activities
        if any(k in text for k in ("رانندگی شب", "night drive", "driving at night", "جاده شب")):
            activity = "night_driving"
            intent = "night_drive"
            moods.extend(["atmospheric", "cinematic"])
            e_min, e_max = 0.40, 0.72
            discovery = max(discovery, 0.65)
        elif any(k in text for k in ("رانندگی", "drive", "driving", "جاده")):
            activity = "driving"
            moods.append("energetic")
            e_min, e_max = 0.55, 0.85
        elif any(k in text for k in ("مطالعه", "درس", "study", "studying", "تمرکز", "focus", "کار")):
            activity = "studying" if any(k in text for k in ("مطالعه", "درس", "study")) else "working"
            intent = "focus"
            moods.extend(["calm", "focused"])
            e_min, e_max = 0.18, 0.48
            avoid.append("aggressive")
            if any(k in text for k in ("بی‌کلام", "بی کلام", "instrumental", "no vocal")):
                avoid.append("vocals")
        elif any(k in text for k in ("ورزش", "باشگاه", "workout", "gym", "run", "running", "دویدن")):
            activity = "workout"
            intent = "energetic_boost"
            moods.append("energetic")
            e_min, e_max = 0.72, 1.0
        elif any(k in text for k in ("خواب", "sleep", "استراحت", "relax", "خسته", "tired")):
            activity = "relaxing"
            intent = "emotional_reset"
            moods.extend(["calm", "relaxed"])
            e_min, e_max = 0.15, 0.45

        # Moods
        if any(k in text for k in ("آرام", "آروم", "calm", "chill", "peaceful", "ملایم")):
            if "calm" not in moods:
                moods.append("calm")
            e_max = min(e_max, 0.55)
        if any(k in text for k in ("شاد", "happy", "uplifting", "خوب", "پرانرژی")):
            moods.append("uplifting")
            v_min = max(v_min, 0.55)
            v_max = max(v_max, 0.90)
        if any(k in text for k in ("نوستالژ", "nostalg", "قدیمی", "خاطره")):
            moods.append("nostalgic")
        if any(k in text for k in ("رویا", "dreamy", "atmospheric", "فضاساز", "سینمایی", "cinematic")):
            moods.append("atmospheric")
        if any(k in text for k in ("پرانرژی", "انرژی", "energetic", "energy")):
            e_min = max(e_min, 0.55)
            e_max = max(e_max, 0.90)

        # Avoidance / negative constraints
        if any(k in text for k in ("غمگین نباش", "خیلی غمگین", "not sad", "no sad", "too sad")):
            avoid.append("very_sad")
            v_min = max(v_min, 0.42)
        if any(k in text for k in ("خشن نباش", "تند نباش", "not aggressive", "no heavy", "ملایم")):
            avoid.append("aggressive")
            avoid.append("high_intensity")
            e_max = min(e_max, 0.65)
        if any(k in text for k in ("تکراری نباش", "همیشگی", "متفاوت", "جدید", "new", "discover", "different", "fresh")):
            discovery = 0.80
            avoid.append("recently_played")

        # Genres
        genre_map = {
            "پاپ": "pop",
            "pop": "pop",
            "راک": "rock",
            "rock": "rock",
            "رپ": "hip-hop",
            "هیپ هاپ": "hip-hop",
            "hip hop": "hip-hop",
            "الکترونیک": "electronic",
            "electronic": "electronic",
            "ایندی": "indie",
            "indie": "indie",
            "سنتی": "traditional",
            "کلاسیک": "classical",
            "classical": "classical",
            "ambient": "ambient",
            "امبینت": "ambient",
            "jazz": "jazz",
            "جز": "jazz",
        }
        for key, val in genre_map.items():
            if key in text and val not in genres:
                genres.append(val)

        if not moods:
            moods = ["balanced"]

        summary = (
            "پیشنهاد بر اساس حال‌وهوا و نیاز فعلی"
            if language.startswith("fa")
            else "Recommendations tailored to your current context"
        )
        if activity == "night_driving":
            summary = "فضای اتمسفریک برای رانندگی شبانه" if language.startswith("fa") else "Atmospheric night driving mix"
        elif intent == "focus":
            summary = "آرام و مناسب تمرکز" if language.startswith("fa") else "Calm focus session"
        elif intent == "emotional_reset":
            summary = "ملایم برای رهایی از خستگی" if language.startswith("fa") else "Calming reset mix"

        return MusicIntent(
            intent=intent,
            activity=activity,
            mood=list(dict.fromkeys(moods)),
            target_energy=EnergyRange(min=round(e_min, 2), max=round(max(e_min, e_max), 2)),
            target_valence=ValenceRange(min=round(v_min, 2), max=round(max(v_min, v_max), 2)),
            discovery_level=round(discovery, 2),
            familiarity=round(1.0 - discovery, 2),
            avoid=list(dict.fromkeys(avoid)),
            desired_genres=genres,
            confidence=0.68,
            source="heuristic_fallback",
            model_used="heuristic-v1",
            summary=summary,
        )


class LiteLLMProvider:
    """LiteLLM adapter supporting OpenRouter, OpenAI, Gemini, Ollama, vLLM, etc."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 12.0,
        temperature: float = 0.2,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.temperature = temperature

    async def parse_intent(self, message: str, language: str = "fa") -> MusicIntent:
        import litellm

        kwargs: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _INTENT_SYSTEM_PROMPT},
                {"role": "user", "content": f"Language: {language}\nUser request: {message}"},
            ],
            "temperature": self.temperature,
            "timeout": self.timeout,
            "response_format": {"type": "json_object"},
        }
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["api_base"] = self.base_url

        response = await litellm.acompletion(**kwargs)
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)

        energy_raw = data.get("target_energy") or {}
        valence_raw = data.get("target_valence") or {}
        discovery = float(data.get("discovery_level", 0.4))
        discovery = max(0.0, min(1.0, discovery))
        familiarity = float(data.get("familiarity", 1.0 - discovery))
        familiarity = max(0.0, min(1.0, familiarity))

        return MusicIntent(
            intent=str(data.get("intent") or "contextual_discovery"),
            activity=data.get("activity"),
            mood=[str(m) for m in (data.get("mood") or [])],
            target_energy=EnergyRange(
                min=max(0.0, min(1.0, float(energy_raw.get("min", 0.3)))),
                max=max(0.0, min(1.0, float(energy_raw.get("max", 0.7)))),
            ),
            target_valence=ValenceRange(
                min=max(0.0, min(1.0, float(valence_raw.get("min", 0.3)))),
                max=max(0.0, min(1.0, float(valence_raw.get("max", 0.75)))),
            ),
            discovery_level=discovery,
            familiarity=familiarity,
            avoid=[str(a) for a in (data.get("avoid") or [])],
            desired_genres=[str(g) for g in (data.get("desired_genres") or [])],
            confidence=max(0.0, min(1.0, float(data.get("confidence", 0.85)))),
            source="llm",
            model_used=self.model,
            summary=str(data.get("summary") or ""),
        )


class LLMRouter:
    """Tries primary LiteLLM model, fallback LiteLLM models, then heuristic parser."""

    def __init__(
        self,
        providers: list[LLMProvider] | None = None,
        fallback: LLMProvider | None = None,
    ) -> None:
        self.providers = providers or []
        self.fallback = fallback or HeuristicFallbackParser()

    async def parse_intent(self, message: str, language: str = "fa") -> MusicIntent:
        for provider in self.providers:
            try:
                return await provider.parse_intent(message, language=language)
            except Exception as exc:
                logger.warning("LLM provider failed, trying next fallback: %s", exc)
        return await self.fallback.parse_intent(message, language=language)


def build_default_llm_router() -> LLMRouter:
    providers: list[LLMProvider] = []
    if settings.llm_enabled and settings.llm_model:
        # Resolve API key and base URL cleanly for external & local providers
        api_key = settings.llm_api_key or settings.openrouter_api_key or settings.openai_api_key or None
        base_url = settings.llm_base_url or (
            settings.ollama_base_url if settings.llm_model.startswith("ollama/") else None
        )
        if settings.openrouter_api_key and not os.environ.get("OPENROUTER_API_KEY"):
            os.environ["OPENROUTER_API_KEY"] = settings.openrouter_api_key

        models = [settings.llm_model, *settings.parsed_fallback_models()]
        for model in models:
            model_base = settings.ollama_base_url if model.startswith("ollama/") else base_url
            providers.append(
                LiteLLMProvider(
                    model=model,
                    api_key=api_key if not model.startswith("ollama/") else None,
                    base_url=model_base,
                    timeout=settings.llm_timeout_seconds,
                    temperature=settings.llm_temperature,
                )
            )
    return LLMRouter(providers=providers, fallback=HeuristicFallbackParser())
