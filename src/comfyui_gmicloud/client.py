"""Pure httpx transport clients for GMI Cloud Request Queue, Upload, LLM, and Router APIs."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Any, Literal, NoReturn, TypeVar
from urllib.parse import quote, urljoin, urlparse

import httpx

from comfyui_gmicloud.credentials import (
    GMICredentials,
    ModelId,
    PublicMediaUrl,
    RequestId,
    validate_request_id,
    validate_url,
)
from comfyui_gmicloud.decoders import (
    CancelledJob,
    CompletedJob,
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
    GMINetworkError,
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
_DOWNLOAD_CHUNK_SIZE = 65536
_MAX_ERROR_EXCERPT_BYTES = 8192


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    default_port = 443 if scheme == "https" else 80
    port = parsed.port if parsed.port is not None else default_port
    return (scheme, host, port)


def _strip_headers(headers: Mapping[str, str], names: frozenset[str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in names}


_SENSITIVE_HEADERS = frozenset({"authorization", "x-organization-id"})
_BODY_HEADERS = frozenset({"content-type", "content-length"})


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = float(value.strip())
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0 else None


def _format_excerpt(text: str, *, api_key: str, limit: int = 300) -> str:
    redacted = text.replace(api_key, "***") if api_key else text
    compact = " ".join(redacted.split())
    if len(compact) > limit:
        return compact[:limit] + "..."
    return compact


def _safe_excerpt(response: httpx.Response, *, api_key: str, limit: int = 300) -> str:
    try:
        text = response.text
    except Exception:
        return ""
    return _format_excerpt(text, api_key=api_key, limit=limit)


def _read_bounded_excerpt(response: httpx.Response, *, api_key: str, limit: int = 300) -> str:
    buf = bytearray()
    try:
        for chunk in response.iter_bytes(chunk_size=1024):
            remaining = _MAX_ERROR_EXCERPT_BYTES - len(buf)
            if remaining <= 0:
                break
            buf.extend(chunk[:remaining])
            if len(buf) >= _MAX_ERROR_EXCERPT_BYTES:
                break
    except Exception:
        return ""
    return _format_excerpt(buf.decode("utf-8", errors="replace"), api_key=api_key, limit=limit)


def _raise_for_status(
    response: httpx.Response,
    *,
    api_key: str,
    context: str,
    request_id: str | None = None,
    excerpt: str | None = None,
) -> None:
    status = response.status_code
    if 200 <= status < 300:
        return

    body_excerpt = excerpt if excerpt is not None else _safe_excerpt(response, api_key=api_key)
    if status in (401, 403):
        raise GMIAuthError(
            f"GMI Cloud rejected credentials during {context} (HTTP {status}). "
            "Check GMI_API_KEY or GMICloudCredentials.",
            status_code=status,
        )
    if status == 429:
        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        hint = f" Retry after {retry_after:g}s." if retry_after is not None else ""
        rid_hint = f" (request_id={request_id})" if request_id else ""
        raise GMIRateLimitError(
            f"GMI Cloud rate limit exceeded during {context}{rid_hint} (HTTP 429).{hint}",
            retry_after_seconds=retry_after,
            request_id=request_id,
        )

    detail = f": {body_excerpt}" if body_excerpt else ""
    raise GMIApiError(
        f"GMI Cloud {context} failed with HTTP {status}{detail}",
        status_code=status,
        request_id=request_id,
        body_excerpt=body_excerpt,
    )


def _decode_json_body(response: httpx.Response, *, context: str) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise GMIProtocolError(
            f"GMI Cloud returned invalid JSON for {context} (HTTP {response.status_code})."
        ) from exc


def _build_network_error(
    exc: httpx.HTTPError,
    *,
    api_key: str,
    context: str,
    request_id: str | None = None,
) -> GMINetworkError:
    detail = _format_excerpt(str(exc), api_key=api_key)
    suffix = f": {detail}" if detail else ""
    return GMINetworkError(
        f"Network error during {context} ({exc.__class__.__name__}){suffix}",
        request_id=request_id,
        body_excerpt=detail,
    )


def _raise_for_terminal_failure(
    state: FailedJob | CancelledJob,
    *,
    api_key: str,
) -> NoReturn:
    if isinstance(state, FailedJob):
        safe_detail = (
            _format_excerpt(state.error_message, api_key=api_key)
            or "Job failed without a server error detail."
        )
        raise GMIJobFailedError(
            f"GMI Cloud job {state.request_id} ({state.model}) failed: {safe_detail}",
            request_id=str(state.request_id),
            model=str(state.model),
            status="failed",
            detail=safe_detail,
        )
    raise GMIJobFailedError(
        f"GMI Cloud job {state.request_id} ({state.model}) was cancelled.",
        request_id=str(state.request_id),
        model=str(state.model),
        status="cancelled",
    )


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

    def _next_redirect_state(
        self,
        response: httpx.Response,
        *,
        current_method: str,
        current_url: str,
        current_headers: dict[str, str],
        current_json: Any,
        current_content: bytes | None,
        context: str,
    ) -> tuple[str, str, dict[str, str], Any, bytes | None] | None:
        if response.status_code not in _REDIRECT_STATUS_CODES:
            return None
        location = response.headers.get("Location")
        if not location:
            return None

        next_url = urljoin(current_url, location)
        try:
            next_url = validate_url(
                next_url,
                allow_http=self._credentials.allow_insecure_http,
                field_name=f"{context} redirect target",
            )
        except GMIValidationError as exc:
            raise GMIProtocolError(f"Unsafe redirect during {context}: {exc}") from exc

        next_headers = dict(current_headers)
        if _origin(next_url) != _origin(current_url):
            next_headers = _strip_headers(next_headers, _SENSITIVE_HEADERS)

        next_method = current_method
        next_json = current_json
        next_content = current_content

        # RFC 9110: 303 rewrites non-GET/HEAD -> GET; 301/302 rewrite POST -> GET.
        should_rewrite_to_get = (
            response.status_code == 303 and current_method not in ("GET", "HEAD")
        ) or (response.status_code in (301, 302) and current_method == "POST")
        if should_rewrite_to_get:
            next_method = "GET"
            next_json = None
            next_content = None
            next_headers = _strip_headers(next_headers, _BODY_HEADERS)

        return next_method, next_url, next_headers, next_json, next_content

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
        request_id: str | None = None,
    ) -> httpx.Response:
        validated_url = validate_url(
            url,
            allow_http=self._credentials.allow_insecure_http,
            field_name=f"{context} URL",
        )
        attempts = (self._max_retries + 1) if idempotent else 1

        network_error: GMINetworkError | None = None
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
                if attempt + 1 < attempts:
                    self._sleep(min(0.5 * (2**attempt), 4.0))
                    continue
                # Raise outside the except block so neither __cause__ nor __context__
                # retains the raw httpx.HTTPError / Request carrying Authorization headers.
                network_error = _build_network_error(
                    exc,
                    api_key=str(self._credentials.api_key),
                    context=context,
                    request_id=request_id,
                )
                break

            if (
                idempotent
                and response.status_code in _TRANSIENT_STATUS_CODES
                and attempt + 1 < attempts
            ):
                self._sleep(min(0.5 * (2**attempt), 4.0))
                continue
            return response

        if network_error is not None:
            raise network_error
        raise AssertionError("Unreachable: attempts is always >= 1.")

    def _request_checked(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json_body: Any = None,
        content: bytes | None = None,
        idempotent: bool,
        context: str,
        request_id: str | None = None,
    ) -> httpx.Response:
        response = self._request(
            method,
            url,
            headers=headers,
            json_body=json_body,
            content=content,
            idempotent=idempotent,
            context=context,
            request_id=request_id,
        )
        _raise_for_status(
            response,
            api_key=str(self._credentials.api_key),
            context=context,
            request_id=request_id,
        )
        return response

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json_body: Any = None,
        idempotent: bool,
        context: str,
        request_id: str | None = None,
    ) -> Any:
        response = self._request_checked(
            method,
            url,
            headers=headers,
            json_body=json_body,
            idempotent=idempotent,
            context=context,
            request_id=request_id,
        )
        return _decode_json_body(response, context=context)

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
            redirect = self._next_redirect_state(
                response,
                current_method=current_method,
                current_url=current_url,
                current_headers=current_headers,
                current_json=current_json,
                current_content=current_content,
                context=context,
            )
            if redirect is None:
                return response
            current_method, current_url, current_headers, current_json, current_content = redirect

        raise GMIProtocolError(f"Too many redirects during {context}.")

    def _stream_download_once(
        self,
        url: str,
        *,
        context: str,
    ) -> tuple[int, bytes]:
        """Stream a GET artifact with safe redirects and strict pre-buffering byte cap.

        Returns ``(status_code, raw_bytes)`` where ``status_code`` may be a retryable
        transient 5xx so the caller can retry cleanly.
        """
        current_url = url
        current_headers: dict[str, str] = {}

        for _ in range(_MAX_REDIRECTS + 1):
            with self._client.stream(
                "GET",
                current_url,
                headers=current_headers,
                follow_redirects=False,
            ) as response:
                redirect = self._next_redirect_state(
                    response,
                    current_method="GET",
                    current_url=current_url,
                    current_headers=current_headers,
                    current_json=None,
                    current_content=None,
                    context=context,
                )
                if redirect is not None:
                    _, current_url, current_headers, _, _ = redirect
                    continue

                if response.status_code in _TRANSIENT_STATUS_CODES:
                    return response.status_code, b""

                if not (200 <= response.status_code < 300):
                    excerpt = _read_bounded_excerpt(
                        response, api_key=str(self._credentials.api_key)
                    )
                    _raise_for_status(
                        response,
                        api_key=str(self._credentials.api_key),
                        context=context,
                        excerpt=excerpt,
                    )

                raw_cl = response.headers.get("Content-Length")
                if raw_cl is not None:
                    try:
                        declared_len = int(raw_cl.strip())
                    except ValueError:
                        declared_len = -1
                    if declared_len > _MAX_DOWNLOAD_BYTES:
                        raise GMIProtocolError(
                            f"Media artifact Content-Length ({declared_len} bytes) exceeds "
                            f"{_MAX_DOWNLOAD_BYTES} byte safety limit."
                        )

                buf = bytearray()
                for chunk in response.iter_bytes(chunk_size=_DOWNLOAD_CHUNK_SIZE):
                    if len(buf) + len(chunk) > _MAX_DOWNLOAD_BYTES:
                        raise GMIProtocolError(
                            f"Downloaded media artifact exceeds {_MAX_DOWNLOAD_BYTES} byte "
                            "safety limit."
                        )
                    buf.extend(chunk)
                return response.status_code, bytes(buf)

        raise GMIProtocolError(f"Too many redirects during {context}.")


class RequestQueueClient(_BaseHttpClient):
    """Client for GMI Cloud Request Queue, Upload API, and artifact downloads."""

    def list_models(self) -> tuple[ModelId, ...]:
        data = self._request_json(
            "GET",
            f"{self._credentials.request_queue_base_url}/models",
            headers=self._credentials.auth_headers(),
            idempotent=True,
            context="list Request Queue models",
        )
        return decode_request_queue_models(data)

    def submit_request(
        self,
        model: ModelId,
        payload: Mapping[str, Any],
    ) -> JobState:
        # Paid job submission is non-idempotent: never blindly retry on 5xx/timeout.
        data = self._request_json(
            "POST",
            f"{self._credentials.request_queue_base_url}/requests",
            headers={**self._credentials.auth_headers(), "Content-Type": "application/json"},
            json_body={"model": str(model), "payload": dict(payload)},
            idempotent=False,
            context=f"submit job for {model}",
        )
        return decode_job_state(data, fallback_model=model)

    def get_request(
        self,
        request_id: RequestId,
        *,
        fallback_model: ModelId | None = None,
    ) -> JobState:
        valid_id = validate_request_id(str(request_id))
        encoded_id = quote(str(valid_id), safe="")
        data = self._request_json(
            "GET",
            f"{self._credentials.request_queue_base_url}/requests/{encoded_id}",
            headers=self._credentials.auth_headers(),
            idempotent=True,
            context=f"poll job {valid_id}",
            request_id=str(valid_id),
        )
        return decode_job_state(data, fallback_model=fallback_model)

    def _poll_with_rate_limit_backoff(
        self,
        *,
        request_id: RequestId,
        model: ModelId,
        start: float,
        max_wait_seconds: float,
        current_interval: float,
        max_interval: float,
        check_interrupted: Callable[[], None] | None,
    ) -> tuple[JobState, float]:
        interval = current_interval
        while True:
            try:
                state = self.get_request(request_id, fallback_model=model)
                return state, interval
            except GMIRateLimitError as exc:
                if check_interrupted is not None:
                    check_interrupted()
                remaining = max_wait_seconds - (self._monotonic() - start)
                if remaining <= 0:
                    raise
                wait = (
                    exc.retry_after_seconds
                    if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0
                    else interval
                )
                self._sleep(min(wait, remaining))
                if check_interrupted is not None:
                    check_interrupted()
                interval = min(interval * 1.25, max_interval)

    def submit_and_wait(
        self,
        model: ModelId,
        payload: Mapping[str, Any],
        *,
        poll_interval_seconds: float = 3.0,
        max_wait_seconds: float = 300.0,
        check_interrupted: Callable[[], None] | None = None,
    ) -> CompletedJob:
        """Submit a Request Queue job and poll until it succeeds, fails, or times out."""
        if not math.isfinite(poll_interval_seconds) or poll_interval_seconds <= 0:
            raise GMIValidationError("poll_interval_seconds must be a finite positive number.")
        if not math.isfinite(max_wait_seconds) or max_wait_seconds <= 0:
            raise GMIValidationError("max_wait_seconds must be a finite positive number.")

        start = self._monotonic()
        state = self.submit_request(model, payload)
        current_interval = poll_interval_seconds
        max_interval = max(poll_interval_seconds, 10.0)
        missing_outcome_polls = 0

        while True:
            if isinstance(state, SucceededJob):
                if state.outcome is not None:
                    return CompletedJob(
                        kind="completed",
                        request_id=state.request_id,
                        model=state.model,
                        outcome=state.outcome,
                    )
                if check_interrupted is not None:
                    check_interrupted()
                # Some models return status='success' on POST before outcome is hydrated;
                # perform one immediate GET, then retry with short backoff within max_wait_seconds.
                if missing_outcome_polls > 0:
                    elapsed = self._monotonic() - start
                    remaining = max_wait_seconds - elapsed
                    if remaining <= 0:
                        raise GMIProtocolError(
                            f"GMI Cloud job {state.request_id} succeeded without an 'outcome' "
                            "payload."
                        )
                    self._sleep(min(current_interval, remaining))
                    if check_interrupted is not None:
                        check_interrupted()
                    current_interval = min(current_interval * 1.25, max_interval)
                missing_outcome_polls += 1
                state, current_interval = self._poll_with_rate_limit_backoff(
                    request_id=state.request_id,
                    model=model,
                    start=start,
                    max_wait_seconds=max_wait_seconds,
                    current_interval=current_interval,
                    max_interval=max_interval,
                    check_interrupted=check_interrupted,
                )
                continue

            if isinstance(state, (FailedJob, CancelledJob)):
                _raise_for_terminal_failure(state, api_key=str(self._credentials.api_key))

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
                state, current_interval = self._poll_with_rate_limit_backoff(
                    request_id=state.request_id,
                    model=model,
                    start=start,
                    max_wait_seconds=max_wait_seconds,
                    current_interval=current_interval,
                    max_interval=max_interval,
                    check_interrupted=check_interrupted,
                )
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
        presign_json = self._request_json(
            "POST",
            f"{self._credentials.request_queue_base_url}/upload-url",
            headers={**self._credentials.auth_headers(), "Content-Type": "application/json"},
            json_body={"file_type": file_type},
            idempotent=True,
            context=f"request upload URL ({file_type})",
        )
        target = decode_upload_url_response(
            presign_json,
            allow_insecure_http=self._credentials.allow_insecure_http,
        )

        # Step 2: PUT raw bytes to presigned GCS URL without Authorization headers.
        self._request_checked(
            "PUT",
            target.upload_url,
            headers={"Content-Type": mime_type},
            content=data,
            idempotent=True,
            context=f"upload {file_type} bytes",
        )
        return target.public_url

    def download_bytes(self, url: PublicMediaUrl | str) -> bytes:
        """Stream-download a generated media artifact without leaking Authorization headers."""
        context = "download media artifact"
        validated_url = validate_url(
            str(url),
            allow_http=self._credentials.allow_insecure_http,
            field_name=f"{context} URL",
        )
        attempts = self._max_retries + 1

        network_error: GMINetworkError | None = None
        for attempt in range(attempts):
            try:
                status_code, raw = self._stream_download_once(validated_url, context=context)
            except httpx.HTTPError as exc:
                if attempt + 1 < attempts:
                    self._sleep(min(0.5 * (2**attempt), 4.0))
                    continue
                network_error = _build_network_error(
                    exc,
                    api_key=str(self._credentials.api_key),
                    context=context,
                )
                break

            if status_code in _TRANSIENT_STATUS_CODES:
                if attempt + 1 < attempts:
                    self._sleep(min(0.5 * (2**attempt), 4.0))
                    continue
                raise GMIApiError(
                    f"GMI Cloud {context} failed with HTTP {status_code}",
                    status_code=status_code,
                )

            if not raw:
                raise GMIProtocolError("Downloaded media artifact was empty.")
            return raw

        if network_error is not None:
            raise network_error
        raise AssertionError("Unreachable: attempts is always >= 1.")


class LlmClient(_BaseHttpClient):
    """Client for GMI Cloud OpenAI-compatible LLM API and GMI Router (/autoroute)."""

    def list_models(self) -> tuple[ModelId, ...]:
        data = self._request_json(
            "GET",
            f"{self._credentials.llm_base_url}/models",
            headers=self._credentials.auth_headers(),
            idempotent=True,
            context="list LLM models",
        )
        return decode_llm_models(data)

    def chat_completion(
        self,
        model: ModelId,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float | None = None,
    ) -> LlmResult:
        body: dict[str, Any] = {
            "model": str(model),
            "messages": [dict(m) for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if top_p is not None:
            body["top_p"] = top_p

        data = self._request_json(
            "POST",
            f"{self._credentials.llm_base_url}/chat/completions",
            headers={**self._credentials.auth_headers(), "Content-Type": "application/json"},
            json_body=body,
            idempotent=False,
            context=f"LLM chat completion ({model})",
        )
        return decode_chat_completion(data, fallback_model=str(model))

    def autoroute(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        mode: RouterMode = "balanced",
    ) -> LlmResult:
        data = self._request_json(
            "POST",
            f"{self._credentials.router_base_url}/autoroute",
            headers={**self._credentials.auth_headers(), "Content-Type": "application/json"},
            json_body={
                "messages": [dict(m) for m in messages],
                "mode": mode,
                "stream": False,
            },
            idempotent=False,
            context=f"GMI Router autoroute ({mode})",
        )
        return decode_autoroute_response(data)
