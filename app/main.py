import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.internal_v1.routes import router as internal_v1_router
from app.config import settings

logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.app_name,
    description="MUSE Context-Aware Music Intelligence & Audio/ML service",
    version="0.2.0",
)

# ── CORS ───────────────────────────────────────────────────────────────
# Internal service: allow only the Go backend's origin.
_allowed_origin = (
    settings.go_backend_callback_url.rstrip("/").removesuffix("/api/v1").rstrip("/")
    if settings.go_backend_callback_url
    else "http://localhost:8080"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[_allowed_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Payload size limit middleware ──────────────────────────────────────
MAX_PAYLOAD_BYTES = 2_097_152  # 2 MB


@app.middleware("http")
async def limit_payload_size(request: Request, call_next):
    if request.method in ("POST", "PUT", "PATCH"):
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                content_length_value = int(content_length)
                if content_length_value < 0:
                    raise ValueError("negative content length")
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header"},
                )
            if content_length_value > MAX_PAYLOAD_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Request body too large (max 2 MB)"},
                )
    return await call_next(request)


# ── Root & Health ──────────────────────────────────────────────────────
@app.get("/", tags=["root"])
async def root() -> dict[str, object]:
    return {
        "service": settings.app_name,
        "version": "0.2.0",
        "status": "ok",
        "docs": "/docs",
        "health": "/internal/v1/health",
    }


@app.get("/api/v1/health", tags=["health"])
async def api_health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": settings.app_name,
        "schema": settings.db_schema,
        "llm_configured": bool(settings.llm_enabled and settings.llm_model),
    }


# ── Routers ────────────────────────────────────────────────────────────
# Always mount the lightweight MUSE Context-Aware Music Intelligence API.
app.include_router(internal_v1_router, prefix="/internal/v1")

# Mount legacy heavy audio/ML worker routes only when their dependencies
# (librosa, faster-whisper, celery, sqlalchemy, etc.) are installed.
# On Vercel serverless, these are intentionally omitted to keep cold starts
# fast and stay well within the 250 MB bundle limit.
try:
    from app.api.v1.router import api_router as legacy_api_router

    app.include_router(legacy_api_router, prefix="/api/v1")
except Exception as exc:
    logger.info("Legacy /api/v1 audio/ML routes disabled in this runtime: %s", exc)
