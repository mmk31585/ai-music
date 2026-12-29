from __future__ import annotations

import json
import logging
import os
from typing import Protocol

from app.config import settings
from app.domain.intelligence.schemas import EnergyRange, MusicIntent, ValenceRange
from app.engines.intent.parser import parse_music_intent

logger = logging.getLogger(__name__)

_INTENT_SYSTEM_PROMPT = """You are MUSE's Music Context & Intent Parser.
Convert the user's natural language request (Persian or English) into a structured JSON object
representing what they need RIGHT NOW (do NOT invent song names or track IDs).

Return ONLY valid JSON with these exact keys:
{
  "intent": "emotional_reset|focus|energetic_boost|night_drive|comfort|contextual_discovery",
  "activity": string or null,
  "mood": [strings like "calm", "nostalgic", "dreamy", "uplifting", "focused", "relaxed"],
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
    """Deterministic Persian + Finglish + English intent extractor used when LLM is unavailable."""

    async def parse_intent(self, message: str, language: str = "fa") -> MusicIntent:
        return parse_music_intent(message, language=language)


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
        api_key = (
            settings.llm_api_key
            or settings.openrouter_api_key
            or settings.openai_api_key
            or None
        )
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
