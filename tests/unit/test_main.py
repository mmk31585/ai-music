"""Unit tests for app.main CORS origin resolution and payload size middleware."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.main import MAX_PAYLOAD_BYTES, app

MAIN_PATH = Path(__file__).resolve().parents[2] / "app" / "main.py"


def _load_main_with_callback_url(callback_url: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load an isolated copy of app.main with the given go_backend_callback_url."""
    monkeypatch.setattr(settings, "go_backend_callback_url", callback_url)
    spec = importlib.util.spec_from_file_location("_test_app_main_isolated", MAIN_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("callback_url", "expected_origin"),
    [
        ("https://muse.app/api/v1", "https://muse.app"),
        ("https://muse.app/api/v1/", "https://muse.app"),
        ("https://muse.app/api/v1///", "https://muse.app"),
        ("https://api.muse.app/api/v1", "https://api.muse.app"),
        ("https://api.muse.app/api/v1/", "https://api.muse.app"),
        ("https://muse.app/", "https://muse.app"),
        ("http://localhost:8080/api/v1", "http://localhost:8080"),
        ("", "http://localhost:8080"),
    ],
)
@pytest.mark.asyncio
async def test_allowed_origin_preserves_host_suffix(
    callback_url: str,
    expected_origin: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CORS origin must strip only the /api/v1 suffix, not matching trailing characters."""
    module = _load_main_with_callback_url(callback_url, monkeypatch)
    assert module._allowed_origin == expected_origin

    transport = ASGITransport(app=module.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/", headers={"Origin": expected_origin})

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == expected_origin


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH"])
@pytest.mark.parametrize("bad_length", ["abc", "12.5", "NaN", "10, 20", "-1", "-1024"])
@pytest.mark.asyncio
async def test_malformed_content_length_returns_400(method: str, bad_length: str) -> None:
    """Malformed Content-Length headers on mutating requests must return HTTP 400."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.request(
            method,
            "/",
            headers={"Content-Length": bad_length},
        )

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid Content-Length header"}


@pytest.mark.asyncio
async def test_oversized_content_length_returns_413() -> None:
    """Content-Length exceeding MAX_PAYLOAD_BYTES must still return HTTP 413."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/",
            headers={"Content-Length": str(MAX_PAYLOAD_BYTES + 1)},
        )

    assert response.status_code == 413
    assert response.json() == {"detail": "Request body too large (max 2 MB)"}
