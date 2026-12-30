"""Pure httpx transport clients for GMI Cloud Request Queue, Upload, LLM, and Router APIs."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Any, Literal, TypeVar
from urllib.parse import urljoin, urlparse

import httpx

from comfyui_gmicloud.credentials import (
    GMICredentials,
    ModelId,
    PublicMediaUrl,
    RequestId,
    validate_url,
)
from comfyui_gmicloud.decoders import (
    CancelledJob,
    FailedJob,
    JobState,
    LlmResult,
    PendingJob,
    SucceededJob,
    assert_never,
    decode_autoroute_response,
    decode_chat_completion,
    decode_job_state,
    decode_llm_models,
    decode_request_queue_models,
    decode_upload_url_response,
)
from comfyui_gmicloud.errors import (
    GMIApiError,
    GMIAuthError,
    GMIJobFailedError,
    GMIJobTimeoutError,
    GMIProtocolError,
    GMIRateLimitError,
    GMIValidationError,
)

UploadFileType = Literal["png", "jpeg", "jpg", "mp4", "mp3", "wav"]
RouterMode = Literal["cost", "balanced", "quality"]

_UPLOAD_MIME_TYPES: dict[UploadFileType, str] = {
    "png": "image/png",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "mp4": "video/mp4",
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
}

_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_TRANSIENT_STATUS_CODES = frozenset({502, 503, 504})
_MAX_REDIRECTS = 5
_MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024  # 512 MiB safety cap


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    default_port = 443 if scheme == "https" else 80
    port = parsed.port if parsed.port is not None else default_port
    return (scheme, host, port)


def _strip_sensitive_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {
        k: v for k, v in headers.items() if k.lower() not in ("authorization", "x-organization-id")
    }


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = float(value.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _safe_excerpt(response: httpx.Response, *, api_key: str, limit: int = 300) -> str:
    try:
        text = response.text
    except Exception:
        return ""
    redacted = text.replace(api_key, "***") if api_key else text
    compact = " ".join(redacted.split())
    if len(compact) > limit:
        return compact[:limit] + "..."
    return compact


def _raise_for_status(
    response: httpx.Response,
    *,
    api_key: str,
    context: str,
    request_id: str | None = None,
) -> None:
    status = response.status_code
    if 200 <= status < 300:
        return

    excerpt = _safe_excerpt(response, api_key=api_key)
    if status in (401, 403):
        raise GMIAuthError(
            f"GMI Cloud rejected credentials during {context} (HTTP {status}). "
            "Check GMI_API_KEY or GMICloudCredentials.",
            status_code=status,
        )
    if status == 429:
        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        hint = f" Retry after {retry_after:g}s." if retry_after is not None else ""
        raise GMIRateLimitError(
            f"GMI Cloud rate limit exceeded during {context} (HTTP 429).{hint}",
            retry_after_seconds=retry_after,
        )

    detail = f": {excerpt}" if excerpt else ""
    raise GMIApiError(
        f"GMI Cloud {context} failed with HTTP {status}{detail}",
        status_code=status,
        request_id=request_id,
        body_excerpt=excerpt,
    )


def _decode_json_body(response: httpx.Response, *, context: str) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise GMIProtocolError(
            f"GMI Cloud returned invalid JSON for {context} (HTTP {response.status_code})."
        ) from exc


_ClientT = TypeVar("_ClientT", bound="_BaseHttpClient")


class _BaseHttpClient:
    """Shared safe HTTP transport with manual cross-origin-safe redirects and retries."""

    def __init__(
        self,
        credentials: GMICredentials,
        *,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        max_idempotent_retries: int = 2,
    ) -> None:
        self._credentials = credentials
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(
                timeout=httpx.Timeout(credentials.timeout_seconds),
                follow_redirects=False,
            )
        )
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._max_retries = max(0, max_idempotent_retries)

    @property
    def credentials(self) -> GMICredentials:
        return self._credentials

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self: _ClientT) -> _ClientT:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def _request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json_body: Any = None,
        content: bytes | None = None,
        idempotent: bool,
        context: str,
    ) -> httpx.Response:
        validated_url = validate_url(
            url,
            allow_http=self._credentials.allow_insecure_http,
            field_name=f"{context} URL",
        )
        attempts = (self._max_retries + 1) if idempotent else 1
        last_exc: Exception | None = None

        for attempt in range(attempts):
            try:
                response = self._send_with_safe_redirects(
                    method=method,
                    url=validated_url,
                    headers=dict(headers or {}),
                    json_body=json_body,
                    content=content,
                    context=context,
                )
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    self._sleep(min(0.5 * (2**attempt), 4.0))
                    continue
                raise GMIApiError(
                    f"Network error during {context}: {exc.__class__.__name__}",
                    status_code=0,
                    body_excerpt=str(exc).replace(str(self._credentials.api_key), "***"),
                ) from exc

            if (
                idempotent
                and response.status_code in _TRANSIENT_STATUS_CODES
                and attempt + 1 < attempts
            ):
                self._sleep(min(0.5 * (2**attempt), 4.0))
                continue
            return response

        raise GMIApiError(
            f"Network error during {context}: {last_exc}",
            status_code=0,
        )

    def _send_with_safe_redirects(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        json_body: Any,
        content: bytes | None,
        context: str,
    ) -> httpx.Response:
        current_method = method
        current_url = url
        current_headers = dict(headers)
        current_json = json_body
        current_content = content

        for _ in range(_MAX_REDIRECTS + 1):
            response = self._client.request(
                current_method,
                current_url,
                headers=current_headers,
                json=current_json,
                content=current_content,
                follow_redirects=False,
            )
            if response.status_code not in _REDIRECT_STATUS_CODES:
                return response

            location = response.headers.get("Location")
            if not location:
                return response

            next_url = urljoin(current_url, location)
            try:
                next_url = validate_url(
                    next_url,
                    allow_http=self._credentials.allow_insecure_http,
                    field_name=f"{context} redirect target",
                )
            except GMIValidationError as exc:
                raise GMIProtocolError(f"Unsafe redirect during {context}: {exc}") from exc

            # Strip credentials whenever a redirect crosses scheme/host/port.
            if _origin(next_url) != _origin(current_url):
                current_headers = _strip_sensitive_headers(current_headers)

            if response.status_code == 303 and current_method not in ("GET", "HEAD"):
                current_method = "GET"
                current_json = None
                current_content = None

            current_url = next_url

        raise GMIProtocolError(f"Too many redirects during {context}.")


class RequestQueueClient(_BaseHttpClient):
    """Client for GMI Cloud Request Queue, Upload API, and artifact downloads."""

    def list_models(self) -> tuple[ModelId, ...]:
        url = f"{self._credentials.request_queue_base_url}/models"
        response = self._request(
            "GET",
            url,
            headers=self._credentials.auth_headers(),
            idempotent=True,
            context="list Request Queue models",
        )
        _raise_for_status(
            response,
            api_key=str(self._credentials.api_key),
            context="list Request Queue models",
        )
        return decode_request_queue_models(
            _decode_json_body(response, context="list Request Queue models")
        )

    def submit_request(
        self,
        model: ModelId,
        payload: Mapping[str, Any],
    ) -> JobState:
        url = f"{self._credentials.request_queue_base_url}/requests"
        headers = {
            **self._credentials.auth_headers(),
            "Content-Type": "application/json",
        }
        body = {"model": str(model), "payload": dict(payload)}
        # Paid job submission is non-idempotent: never blindly retry on 5xx/timeout.
        response = self._request(
            "POST",
            url,
            headers=headers,
            json_body=body,
            idempotent=False,
            context=f"submit job for {model}",
        )
        _raise_for_status(
            response,
            api_key=str(self._credentials.api_key),
            context=f"submit job for {model}",
        )
        return decode_job_state(
            _decode_json_body(response, context=f"submit job for {model}"),
            fallback_model=model,
        )

    def get_request(
        self,
        request_id: RequestId,
        *,
        fallback_model: ModelId | None = None,
    ) -> JobState:
        url = f"{self._credentials.request_queue_base_url}/requests/{request_id}"
        response = self._request(
            "GET",
            url,
            headers=self._credentials.auth_headers(),
            idempotent=True,
            context=f"poll job {request_id}",
        )
        _raise_for_status(
            response,
            api_key=str(self._credentials.api_key),
            context=f"poll job {request_id}",
            request_id=str(request_id),
        )
        return decode_job_state(
            _decode_json_body(response, context=f"poll job {request_id}"),
            fallback_model=fallback_model,
        )

    def submit_and_wait(
        self,
        model: ModelId,
        payload: Mapping[str, Any],
        *,
        poll_interval_seconds: float = 3.0,
        max_wait_seconds: float = 300.0,
        check_interrupted: Callable[[], None] | None = None,
    ) -> SucceededJob:
        """Submit a Request Queue job and poll until it succeeds, fails, or times out."""
        if poll_interval_seconds <= 0:
            raise GMIValidationError("poll_interval_seconds must be positive.")
        if max_wait_seconds <= 0:
            raise GMIValidationError("max_wait_seconds must be positive.")

        start = self._monotonic()
        state = self.submit_request(model, payload)
        current_interval = poll_interval_seconds
        max_interval = max(poll_interval_seconds, 10.0)

        while True:
            if isinstance(state, SucceededJob):
                if state.outcome is not None:
                    return state
                # Some models (e.g. minimax-tts-speech-2.8-hd) can return status='success'
                # on POST without inline outcome; perform one GET to fetch outcome.
                refreshed = self.get_request(state.request_id, fallback_model=model)
                if isinstance(refreshed, SucceededJob) and refreshed.outcome is not None:
                    return refreshed
                if isinstance(refreshed, FailedJob):
                    raise GMIJobFailedError(
                        f"GMI Cloud job {refreshed.request_id} ({refreshed.model}) failed: "
                        f"{refreshed.error_message}",
                        request_id=str(refreshed.request_id),
                        model=str(refreshed.model),
                        status="failed",
                        detail=refreshed.error_message,
                    )
                if isinstance(refreshed, CancelledJob):
                    raise GMIJobFailedError(
                        f"GMI Cloud job {refreshed.request_id} ({refreshed.model}) was cancelled.",
                        request_id=str(refreshed.request_id),
                        model=str(refreshed.model),
                        status="cancelled",
                    )
                raise GMIProtocolError(
                    f"GMI Cloud job {state.request_id} succeeded without an 'outcome' payload."
                )

            if isinstance(state, FailedJob):
                raise GMIJobFailedError(
                    f"GMI Cloud job {state.request_id} ({state.model}) failed: "
                    f"{state.error_message}",
                    request_id=str(state.request_id),
                    model=str(state.model),
                    status="failed",
                    detail=state.error_message,
                )

            if isinstance(state, CancelledJob):
                raise GMIJobFailedError(
                    f"GMI Cloud job {state.request_id} ({state.model}) was cancelled.",
                    request_id=str(state.request_id),
                    model=str(state.model),
                    status="cancelled",
                )

            if isinstance(state, PendingJob):
                if check_interrupted is not None:
                    check_interrupted()
                elapsed = self._monotonic() - start
                remaining = max_wait_seconds - elapsed
                if remaining <= 0:
                    raise GMIJobTimeoutError(
                        f"Timed out after {elapsed:.1f}s waiting for GMI Cloud job "
                        f"{state.request_id} ({state.model}, last status={state.status}).",
                        request_id=str(state.request_id),
                        model=str(state.model),
                        elapsed_seconds=elapsed,
                    )
                self._sleep(min(current_interval, remaining))
                if check_interrupted is not None:
                    check_interrupted()
                state = self.get_request(state.request_id, fallback_model=model)
                current_interval = min(current_interval * 1.25, max_interval)
                continue

            assert_never(state)

    def upload_bytes(
        self,
        data: bytes,
        file_type: UploadFileType,
    ) -> PublicMediaUrl:
        """Upload binary media via GMI Cloud's 2-step /upload-url presigned GCS flow."""
        if not data:
            raise GMIValidationError("Cannot upload empty media bytes.")
        mime_type = _UPLOAD_MIME_TYPES.get(file_type)
        if mime_type is None:
            raise GMIValidationError(f"Unsupported upload file_type: {file_type!r}")

        # Step 1: request presigned upload URL using GMI credentials.
        presign_url = f"{self._credentials.request_queue_base_url}/upload-url"
        presign_response = self._request(
            "POST",
            presign_url,
            headers={
                **self._credentials.auth_headers(),
                "Content-Type": "application/json",
            },
            json_body={"file_type": file_type},
            idempotent=True,
            context=f"request upload URL ({file_type})",
        )
        _raise_for_status(
            presign_response,
            api_key=str(self._credentials.api_key),
            context=f"request upload URL ({file_type})",
        )
        target = decode_upload_url_response(
            _decode_json_body(presign_response, context="request upload URL"),
            allow_insecure_http=self._credentials.allow_insecure_http,
        )

        # Step 2: PUT raw bytes to presigned GCS URL without Authorization headers.
        put_response = self._request(
            "PUT",
            target.upload_url,
            headers={"Content-Type": mime_type},
            content=data,
            idempotent=True,
            context=f"upload {file_type} bytes",
        )
        _raise_for_status(
            put_response,
            api_key=str(self._credentials.api_key),
            context=f"upload {file_type} bytes",
        )
        return target.public_url

    def download_bytes(self, url: PublicMediaUrl | str) -> bytes:
        """Download a generated media artifact without leaking GMI Authorization headers."""
        response = self._request(
            "GET",
            str(url),
            headers={},
            idempotent=True,
            context="download media artifact",
        )
        _raise_for_status(
            response,
            api_key=str(self._credentials.api_key),
            context="download media artifact",
        )
        raw = response.content
        if len(raw) > _MAX_DOWNLOAD_BYTES:
            raise GMIProtocolError(
                f"Downloaded media artifact exceeds {_MAX_DOWNLOAD_BYTES} byte safety limit."
            )
        if not raw:
            raise GMIProtocolError("Downloaded media artifact was empty.")
        return raw


class LlmClient(_BaseHttpClient):
    """Client for GMI Cloud OpenAI-compatible LLM API and GMI Router (/autoroute)."""

    def list_models(self) -> tuple[ModelId, ...]:
        url = f"{self._credentials.llm_base_url}/models"
        response = self._request(
            "GET",
            url,
            headers=self._credentials.auth_headers(),
            idempotent=True,
            context="list LLM models",
        )
        _raise_for_status(
            response,
            api_key=str(self._credentials.api_key),
            context="list LLM models",
        )
        return decode_llm_models(_decode_json_body(response, context="list LLM models"))

    def chat_completion(
        self,
        model: ModelId,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float | None = None,
    ) -> LlmResult:
        url = f"{self._credentials.llm_base_url}/chat/completions"
        body: dict[str, Any] = {
            "model": str(model),
            "messages": [dict(m) for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if top_p is not None:
            body["top_p"] = top_p

        response = self._request(
            "POST",
            url,
            headers={
                **self._credentials.auth_headers(),
                "Content-Type": "application/json",
            },
            json_body=body,
            idempotent=False,
            context=f"LLM chat completion ({model})",
        )
        _raise_for_status(
            response,
            api_key=str(self._credentials.api_key),
            context=f"LLM chat completion ({model})",
        )
        return decode_chat_completion(
            _decode_json_body(response, context=f"LLM chat completion ({model})"),
            fallback_model=str(model),
        )

    def autoroute(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        mode: RouterMode = "balanced",
    ) -> LlmResult:
        url = f"{self._credentials.router_base_url}/autoroute"
        body = {
            "messages": [dict(m) for m in messages],
            "mode": mode,
            "stream": False,
        }
        response = self._request(
            "POST",
            url,
            headers={
                **self._credentials.auth_headers(),
                "Content-Type": "application/json",
            },
            json_body=body,
            idempotent=False,
            context=f"GMI Router autoroute ({mode})",
        )
        _raise_for_status(
            response,
            api_key=str(self._credentials.api_key),
            context=f"GMI Router autoroute ({mode})",
        )
        return decode_autoroute_response(
            _decode_json_body(response, context=f"GMI Router autoroute ({mode})")
        )
