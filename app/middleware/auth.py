from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import API_KEY

_EXEMPT_EXACT = {"/", "/health", "/docs", "/redoc", "/openapi.json"}


class APIKeyMiddleware(BaseHTTPMiddleware):

    async def dispatch(self, request: Request, call_next):
        if not API_KEY:
            return await call_next(request)

        path = request.url.path

        if path in _EXEMPT_EXACT or path.startswith("/static"):
            return await call_next(request)
        if path.startswith("/docs") or path.startswith("/redoc") or path.startswith("/openapi"):
            return await call_next(request)

        if path.startswith("/ws/"):
            if request.query_params.get("api_key", "") == API_KEY:
                return await call_next(request)
            return JSONResponse({"detail": "Invalid or missing API key"}, status_code=401)

        auth_header = request.headers.get("Authorization", "")
        x_api_key   = request.headers.get("X-API-Key", "")

        if auth_header.lower().startswith("bearer "):
            provided_key = auth_header[7:].strip()
        elif x_api_key:
            provided_key = x_api_key.strip()
        else:
            provided_key = ""

        if provided_key == API_KEY:
            return await call_next(request)

        return JSONResponse(
            {"detail": "Invalid or missing API key. Pass 'Authorization: Bearer <key>' or 'X-API-Key: <key>'."},
            status_code=401,
        )
