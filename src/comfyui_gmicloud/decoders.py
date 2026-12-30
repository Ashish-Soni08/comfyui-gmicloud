"""Boundary JSON decoders for GMI Cloud Request Queue, Upload, LLM, and Router APIs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

from comfyui_gmicloud.credentials import (
    ModelId,
    PublicMediaUrl,
    RequestId,
    validate_request_id,
    validate_url,
)
from comfyui_gmicloud.errors import GMIProtocolError, GMIValidationError

PendingStatus = Literal["dispatched", "queued", "processing"]
MediaType = Literal["image", "video", "audio"]

_PENDING_STATUSES: Mapping[str, PendingStatus] = {
    "dispatched": "dispatched",
    "queued": "queued",
    "processing": "processing",
}


def assert_never(value: NoReturn) -> NoReturn:
    """Exhaustiveness helper for discriminated union matching."""
    raise AssertionError(f"Unhandled union variant: {value!r}")


@dataclass(frozen=True, slots=True)
class PendingJob:
    kind: Literal["pending"]
    request_id: RequestId
    model: ModelId
    status: PendingStatus


@dataclass(frozen=True, slots=True)
class SucceededJob:
    kind: Literal["succeeded"]
    request_id: RequestId
    model: ModelId
    outcome: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class CompletedJob:
    """Terminal succeeded Request Queue job guaranteed to carry an outcome dict."""

    kind: Literal["completed"]
    request_id: RequestId
    model: ModelId
    outcome: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FailedJob:
    kind: Literal["failed"]
    request_id: RequestId
    model: ModelId
    error_message: str


@dataclass(frozen=True, slots=True)
class CancelledJob:
    kind: Literal["cancelled"]
    request_id: RequestId
    model: ModelId


JobState = PendingJob | SucceededJob | FailedJob | CancelledJob


@dataclass(frozen=True, slots=True)
class UploadTarget:
    upload_url: str
    public_url: PublicMediaUrl


@dataclass(frozen=True, slots=True)
class LlmResult:
    content: str
    model: ModelId
    task_type: str | None = None
    selected_mode: str | None = None
    recommendation_id: str | None = None


def _require_mapping(raw: Any, *, context: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise GMIProtocolError(f"Expected JSON object for {context}, got {type(raw).__name__}.")
    return raw


def _optional_str(mapping: Mapping[str, Any], key: str) -> str | None:
    val = mapping.get(key)
    if isinstance(val, str):
        cleaned = val.strip()
        return cleaned or None
    return None


def _extract_failure_reason(data: Mapping[str, Any]) -> str:
    containers: list[Mapping[str, Any]] = [data]
    outcome = data.get("outcome")
    if isinstance(outcome, Mapping):
        containers.append(outcome)

    for container in containers:
        for key in ("error_message", "error", "message", "detail"):
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, Mapping):
                for nested_key in ("message", "detail", "error"):
                    nested = _optional_str(val, nested_key)
                    if nested is not None:
                        return nested
    return "Job failed without a server error detail."


def decode_job_state(
    raw: Any,
    *,
    fallback_model: ModelId | None = None,
) -> JobState:
    """Decode a Request Queue submit or poll JSON body into a typed JobState."""
    data = _require_mapping(raw, context="Request Queue job response")

    raw_request_id = data.get("request_id")
    if not isinstance(raw_request_id, str) or not raw_request_id.strip():
        raise GMIProtocolError("Request Queue response is missing a valid 'request_id'.")
    try:
        request_id = validate_request_id(raw_request_id)
    except GMIValidationError as exc:
        raise GMIProtocolError(f"Request Queue response has unsafe 'request_id': {exc}") from exc

    raw_model = _optional_str(data, "model")
    if raw_model is not None:
        model = ModelId(raw_model)
    elif fallback_model is not None:
        model = fallback_model
    else:
        raise GMIProtocolError("Request Queue response is missing 'model'.")

    raw_status = _optional_str(data, "status")
    if raw_status is None:
        raise GMIProtocolError(f"Request Queue response for {request_id} is missing 'status'.")
    status = raw_status.lower()

    pending_status = _PENDING_STATUSES.get(status)
    if pending_status is not None:
        return PendingJob(
            kind="pending",
            request_id=request_id,
            model=model,
            status=pending_status,
        )
    if status == "success":
        raw_outcome = data.get("outcome")
        if raw_outcome is None:
            outcome: dict[str, Any] | None = None
        elif isinstance(raw_outcome, Mapping):
            outcome = dict(raw_outcome)
        else:
            raise GMIProtocolError(
                f"Request Queue response for {request_id} has invalid 'outcome' type "
                f"{type(raw_outcome).__name__}."
            )
        return SucceededJob(
            kind="succeeded",
            request_id=request_id,
            model=model,
            outcome=outcome,
        )
    if status == "failed":
        return FailedJob(
            kind="failed",
            request_id=request_id,
            model=model,
            error_message=_extract_failure_reason(data),
        )
    if status in ("cancelled", "canceled"):
        return CancelledJob(
            kind="cancelled",
            request_id=request_id,
            model=model,
        )

    raise GMIProtocolError(
        f"Unrecognized Request Queue status {raw_status!r} for request {request_id}."
    )


def decode_upload_url_response(
    raw: Any,
    *,
    allow_insecure_http: bool = False,
) -> UploadTarget:
    """Decode the Step-1 POST /upload-url response."""
    data = _require_mapping(raw, context="Upload API response")
    raw_upload_url = _optional_str(data, "upload_url")
    raw_public_url = _optional_str(data, "public_url")
    if raw_upload_url is None:
        raise GMIProtocolError("Upload API response is missing 'upload_url'.")
    if raw_public_url is None:
        raise GMIProtocolError("Upload API response is missing 'public_url'.")

    try:
        upload_url = validate_url(
            raw_upload_url,
            allow_http=allow_insecure_http,
            field_name="upload_url",
        )
        public_url = validate_url(
            raw_public_url,
            allow_http=allow_insecure_http,
            field_name="public_url",
        )
    except GMIValidationError as exc:
        raise GMIProtocolError(f"Upload API returned an invalid URL: {exc}") from exc

    return UploadTarget(upload_url=upload_url, public_url=PublicMediaUrl(public_url))


def _collect_url(
    raw_url: Any,
    *,
    seen: set[str],
    out: list[PublicMediaUrl],
    allow_insecure_http: bool,
) -> None:
    if not isinstance(raw_url, str) or not raw_url.strip():
        return
    try:
        valid = validate_url(
            raw_url,
            allow_http=allow_insecure_http,
            field_name="media_url",
        )
    except GMIValidationError as exc:
        raise GMIProtocolError(f"Outcome contains invalid media URL: {exc}") from exc
    if valid not in seen:
        seen.add(valid)
        out.append(PublicMediaUrl(valid))


def _collect_url_list(
    raw_items: Any,
    *,
    seen: set[str],
    out: list[PublicMediaUrl],
    allow_insecure_http: bool,
    type_filter: MediaType | None = None,
) -> None:
    if not isinstance(raw_items, list):
        return
    for item in raw_items:
        if isinstance(item, str):
            if type_filter is None:
                _collect_url(
                    item,
                    seen=seen,
                    out=out,
                    allow_insecure_http=allow_insecure_http,
                )
        elif isinstance(item, Mapping):
            item_type = _optional_str(item, "type")
            if type_filter is not None and (item_type is None or item_type.lower() != type_filter):
                continue
            _collect_url(
                item.get("url"),
                seen=seen,
                out=out,
                allow_insecure_http=allow_insecure_http,
            )


def extract_media_urls(
    outcome: Mapping[str, Any],
    *,
    allow_insecure_http: bool = False,
    expected_type: MediaType | None = None,
) -> tuple[PublicMediaUrl, ...]:
    """Extract media artifact URLs across all verified GMI Cloud outcome schemas.

    When ``expected_type`` is specified (``"image"``, ``"video"``, or ``"audio"``),
    matching typed fields (e.g. ``video_url`` and ``media`` entries with matching ``type``)
    are prioritized ahead of untyped or mismatched items so thumbnails never shadow
    the primary artifact.
    """
    seen: set[str] = set()
    urls: list[PublicMediaUrl] = []

    if expected_type is not None:
        # Priority 1: explicit typed keys and typed media[] entries.
        _collect_url(
            outcome.get(f"{expected_type}_url"),
            seen=seen,
            out=urls,
            allow_insecure_http=allow_insecure_http,
        )
        _collect_url_list(
            outcome.get(f"{expected_type}_urls"),
            seen=seen,
            out=urls,
            allow_insecure_http=allow_insecure_http,
        )
        _collect_url_list(
            outcome.get("media"),
            seen=seen,
            out=urls,
            allow_insecure_http=allow_insecure_http,
            type_filter=expected_type,
        )
        if urls:
            return tuple(urls)

    for key, is_list in (
        ("media_urls", True),
        ("media", True),
        ("video_url", False),
        ("audio_url", False),
        ("image_url", False),
        ("image_urls", True),
    ):
        raw_val = outcome.get(key)
        if is_list:
            _collect_url_list(raw_val, seen=seen, out=urls, allow_insecure_http=allow_insecure_http)
        else:
            _collect_url(raw_val, seen=seen, out=urls, allow_insecure_http=allow_insecure_http)

    if not urls:
        raise GMIProtocolError(
            "Succeeded Request Queue outcome contained no extractable media URLs."
        )
    return tuple(urls)


def _extract_message_content(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        cleaned = content.strip()
        if cleaned:
            return cleaned
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                text = _optional_str(item, "text")
                if text is not None:
                    parts.append(text)
        if parts:
            return "\n".join(parts)
    raise GMIProtocolError("LLM response message contains no text content.")


def decode_chat_completion(raw: Any, *, fallback_model: str) -> LlmResult:
    """Decode an OpenAI-compatible POST /v1/chat/completions response."""
    data = _require_mapping(raw, context="Chat completion response")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise GMIProtocolError("Chat completion response is missing 'choices'.")
    first_choice = _require_mapping(choices[0], context="chat completion choice")
    message = _require_mapping(first_choice.get("message"), context="choice message")
    content = _extract_message_content(message)

    model_str = _optional_str(data, "model") or fallback_model
    return LlmResult(content=content, model=ModelId(model_str))


def decode_autoroute_response(raw: Any) -> LlmResult:
    """Decode a GMI Router POST /autoroute response."""
    data = _require_mapping(raw, context="GMI Router autoroute response")

    raw_message = data.get("message")
    if isinstance(raw_message, Mapping):
        content = _extract_message_content(raw_message)
    else:
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            nested_msg = choices[0].get("message")
            if isinstance(nested_msg, Mapping):
                content = _extract_message_content(nested_msg)
            else:
                raise GMIProtocolError("Autoroute response is missing 'message'.")
        else:
            raise GMIProtocolError("Autoroute response is missing 'message'.")

    metadata = data.get("routing_metadata")
    meta_map: Mapping[str, Any] = metadata if isinstance(metadata, Mapping) else {}

    selected_model = _optional_str(meta_map, "selected_model") or _optional_str(data, "model")
    if selected_model is None:
        raise GMIProtocolError("Autoroute response is missing 'selected_model' / 'model'.")

    return LlmResult(
        content=content,
        model=ModelId(selected_model),
        task_type=_optional_str(meta_map, "task_type"),
        selected_mode=_optional_str(meta_map, "selected_mode"),
        recommendation_id=_optional_str(meta_map, "recommendation_id"),
    )


def decode_request_queue_models(raw: Any) -> tuple[ModelId, ...]:
    """Decode GET /models from the Request Queue API."""
    data = _require_mapping(raw, context="Request Queue models response")
    raw_ids = data.get("model_ids")
    if not isinstance(raw_ids, list):
        raise GMIProtocolError("Request Queue models response is missing 'model_ids' list.")
    return tuple(
        ModelId(item.strip()) for item in raw_ids if isinstance(item, str) and item.strip()
    )


def decode_llm_models(raw: Any) -> tuple[ModelId, ...]:
    """Decode GET /v1/models from the LLM Inference API."""
    data = _require_mapping(raw, context="LLM models response")
    entries = data.get("data")
    if not isinstance(entries, list):
        raise GMIProtocolError("LLM models response is missing 'data' list.")
    result: list[ModelId] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        raw_id = _optional_str(entry, "id")
        if raw_id is not None:
            result.append(ModelId(raw_id))
        else:
            fallback_obj = _optional_str(entry, "object")
            if fallback_obj is not None and fallback_obj != "model":
                result.append(ModelId(fallback_obj))
    return tuple(result)
