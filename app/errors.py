"""Machine-readable errors. The server never sends translated sentences."""

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse


class AppError(Exception):
    def __init__(self, code: str, status: int = 400, **params: Any):
        super().__init__(code)
        self.code = code
        self.status = status
        self.params = params

    def body(self) -> dict:
        return {"error": {"code": self.code, "params": self.params}}


async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(exc.body(), status_code=exc.status)
