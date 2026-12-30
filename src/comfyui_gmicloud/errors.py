"""Typed exception hierarchy for GMI Cloud ComfyUI nodes."""

from __future__ import annotations

from typing import Literal


class GMIError(Exception):
    """Base error for all GMI Cloud connector failures.

    Error messages must never embed raw API keys.
    """


class GMIValidationError(GMIError):
    """Raised when user inputs or configuration fail validation before a network call."""


class GMIAuthError(GMIError):
    """Raised when GMI Cloud rejects authentication or authorization (HTTP 401/403)."""

    def __init__(self, message: str, *, status_code: int = 401) -> None:
        super().__init__(message)
        self.status_code = status_code


class GMIRateLimitError(GMIError):
    """Raised when GMI Cloud rate-limits a request (HTTP 429)."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
        self.request_id = request_id


class GMIApiError(GMIError):
    """Raised for non-2xx HTTP responses or transport failures from GMI Cloud APIs."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        request_id: str | None = None,
        body_excerpt: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id
        self.body_excerpt = body_excerpt


class GMINetworkError(GMIApiError):
    """Raised when an HTTP transport or network failure occurs before receiving a response."""

    def __init__(
        self,
        message: str,
        *,
        request_id: str | None = None,
        body_excerpt: str = "",
    ) -> None:
        super().__init__(
            message,
            status_code=None,
            request_id=request_id,
            body_excerpt=body_excerpt,
        )


class GMIJobFailedError(GMIError):
    """Raised when an asynchronous Request Queue job ends in failed or cancelled status."""

    def __init__(
        self,
        message: str,
        *,
        request_id: str,
        model: str,
        status: Literal["failed", "cancelled"] = "failed",
        detail: str = "",
    ) -> None:
        super().__init__(message)
        self.request_id = request_id
        self.model = model
        self.status = status
        self.detail = detail


class GMIJobTimeoutError(GMIError):
    """Raised when polling a Request Queue job exceeds max_wait_seconds."""

    def __init__(
        self,
        message: str,
        *,
        request_id: str,
        model: str,
        elapsed_seconds: float,
    ) -> None:
        super().__init__(message)
        self.request_id = request_id
        self.model = model
        self.elapsed_seconds = elapsed_seconds


class GMIProtocolError(GMIError):
    """Raised when a GMI Cloud API response violates the expected JSON or outcome contract."""
