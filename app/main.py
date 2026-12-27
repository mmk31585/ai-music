from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.internal_v1.routes import router as internal_v1_router
from app.api.v1.router import api_router
from app.config import settings

app = FastAPI(
    title=settings.app_name,
    description="MUSE Context-Aware Music Intelligence & Audio/ML service",
    version="0.2.0",
)

# ── CORS ───────────────────────────────────────────────────────────────
# Internal service: allow only the Go backend's origin.
_allowed_origin = (
    settings.go_backend_callback_url.rstrip("/api/v1").rstrip("/")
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
        if content_length and int(content_length) > MAX_PAYLOAD_BYTES:
            return JSONResponse(
                status_code=413,
                content={"detail": "Request body too large (max 2 MB)"},
            )
    return await call_next(request)


# ── Routers ────────────────────────────────────────────────────────────
app.include_router(api_router, prefix="/api/v1")
app.include_router(internal_v1_router, prefix="/internal/v1")
