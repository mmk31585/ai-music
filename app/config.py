import importlib.util
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ── App ──────────────────────────────────────────────────────────────
    app_name: str = "muse-ai-service"
    environment: str = "development"
    debug: bool = False

    # ── Shared Backend Database (uses `intelligence` schema, read-only on `public`) ──
    postgres_user: str = "muse"
    postgres_password: str = "muse"
    postgres_db: str = "muse"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    database_source: str = ""
    database_url: str = ""
    database_url_unpooled: str = ""
    db_schema: str = "intelligence"

    # ── Shared Backend Redis / Celery ────────────────────────────────────
    redis_addr: str = ""
    redis_password: str = ""
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = ""
    celery_result_backend: str = ""

    # ── Internal Service-to-Service Auth ─────────────────────────────────
    internal_api_token: str = ""
    ml_api_key: str = ""

    # ── LiteLLM / Hybrid LLM Router ──────────────────────────────────────
    # Supports any LiteLLM model string:
    #   External: "openrouter/google/gemini-2.0-flash-001", "openai/gpt-4o-mini", "gemini/gemini-2.0-flash"
    #   Local:    "ollama/qwen2.5:7b-instruct", "openai/local-model" (with LLM_BASE_URL)
    llm_enabled: bool = True
    llm_model: str = ""
    llm_fallback_models: str = ""
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_timeout_seconds: float = 12.0
    llm_temperature: float = 0.2
    openrouter_api_key: str = ""
    openai_api_key: str = ""
    groq_api_key: str = ""
    deepgram_api_key: str = ""
    ollama_base_url: str = ""

    # ── Cloud / Local ASR (for real audio-to-lyrics forced alignment) ────
    asr_provider: Literal["auto", "groq", "openai", "deepgram", "local", "tiny_asr", "none"] = "auto"
    asr_model: str = ""
    tiny_asr_model_path: str = ""
    tiny_asr_cli_path: str = ""
    tiny_asr_language: str = "fa"
    asr_timeout_seconds: float = 20.0
    audio_download_timeout_seconds: float = 10.0
    audio_max_bytes: int = 24 * 1024 * 1024  # 24 MB guard (under Groq/OpenAI 25 MB limit)
    lyrics_lead_in_seconds: float = 0.15

    # ── Storage mode ─────────────────────────────────────────────────────
    storage_mode: Literal["shared_volume", "presigned_url"] = "shared_volume"
    audio_shared_path: str = "/mnt/audio-uploads"

    # ── Whisper ──────────────────────────────────────────────────────────
    whisper_model_size: str = "medium"
    whisper_compute_type: str = "int8"
    whisper_device: str = "cpu"
    whisper_language_hint: str = "fa"

    # ── Audio Embedding (openl3) ─────────────────────────────────────────
    audio_embedding_model_variant: str = "mel256"
    audio_embedding_size: int = 512
    audio_embedding_device: str = "cpu"

    # ── Go backend callback ──────────────────────────────────────────────
    go_backend_callback_url: str = "http://localhost:8080/api/v1"
    webhook_hmac_secret: str = "dev-secret-change-in-production"

    # ── Cache & Context TTLs ─────────────────────────────────────────────
    recommendation_cache_ttl_seconds: int = 300
    context_session_ttl_seconds: int = 7200

    @model_validator(mode="after")
    def _normalize_shared_config(self) -> "Settings":
        # Reuse Go backend's DATABASE_SOURCE / DATABASE_URL if provided
        raw_db = self.database_url or self.database_source or self.database_url_unpooled
        if raw_db:
            if raw_db.startswith("postgres://"):
                self.database_url = raw_db.replace("postgres://", "postgresql+asyncpg://", 1)
            elif raw_db.startswith("postgresql://"):
                self.database_url = raw_db.replace("postgresql://", "postgresql+asyncpg://", 1)
            else:
                self.database_url = raw_db
        else:
            self.database_url = (
                f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
                f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
            )

        # Reuse Go backend's REDIS_ADDR / REDIS_PASSWORD if REDIS_URL isn't explicitly customized
        if self.redis_addr and self.redis_url == "redis://localhost:6379/0":
            auth = f":{self.redis_password}@" if self.redis_password else ""
            self.redis_url = f"redis://{auth}{self.redis_addr}/0"

        if not self.celery_broker_url:
            self.celery_broker_url = self.redis_url
        if not self.celery_result_backend:
            self.celery_result_backend = self.redis_url

        if not self.internal_api_token and self.ml_api_key:
            self.internal_api_token = self.ml_api_key

        return self

    def parsed_fallback_models(self) -> list[str]:
        return [m.strip() for m in self.llm_fallback_models.split(",") if m.strip()]

    def resolved_asr_provider(self) -> str:
        """Return the active ASR provider name, or empty string if none is available."""
        choice = (self.asr_provider or "auto").strip().lower()
        if choice == "none":
            return ""
        if choice == "groq":
            return "groq" if self.groq_api_key.strip() else ""
        if choice == "openai":
            return "openai" if self.openai_api_key.strip() else ""
        if choice == "deepgram":
            return "deepgram" if self.deepgram_api_key.strip() else ""
        if choice == "local":
            return "local" if importlib.util.find_spec("faster_whisper") is not None else ""
        if choice == "tiny_asr":
            has_tiny = bool(self.tiny_asr_cli_path.strip()) or (
                importlib.util.find_spec("tinyasr") is not None
            )
            return "tiny_asr" if has_tiny else ""

        # auto: prefer fast free-tier cloud Whisper first, then OpenAI, Deepgram, local ML worker
        if self.groq_api_key.strip():
            return "groq"
        if self.openai_api_key.strip():
            return "openai"
        if self.deepgram_api_key.strip():
            return "deepgram"
        if importlib.util.find_spec("faster_whisper") is not None:
            return "local"
        return ""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )


settings = Settings()
