"""Branded domain primitives and boundary-validated GMI Cloud credentials."""

from __future__ import annotations

import ipaddress
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NewType
from urllib.parse import urlparse

from comfyui_gmicloud.errors import GMIValidationError

ApiKey = NewType("ApiKey", str)
OrgId = NewType("OrgId", str)
ModelId = NewType("ModelId", str)
RequestId = NewType("RequestId", str)
PublicMediaUrl = NewType("PublicMediaUrl", str)

DEFAULT_REQUEST_QUEUE_BASE_URL = "https://console.gmicloud.ai/api/v1/ie/requestqueue/apikey"
DEFAULT_LLM_BASE_URL = "https://api.gmi-serving.com/v1"
DEFAULT_ROUTER_BASE_URL = "https://console.gmicloud.ai/api/v1/ie/recommendation"

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,200}$")


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _has_unsafe_header_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) >= 0x7F for ch in value)


def validate_header_secret(value: str, *, field_name: str) -> str:
    """Validate that a header value is non-empty ASCII free of CR/LF/control characters."""
    if _has_unsafe_header_chars(value):
        raise GMIValidationError(
            f"{field_name} must contain only printable ASCII characters without control chars."
        )
    cleaned = value.strip()
    if not cleaned:
        raise GMIValidationError(f"{field_name} must not be empty.")
    return cleaned


def validate_optional_header_secret(value: str | None, *, field_name: str) -> str | None:
    """Validate an optional header value, rejecting unsafe chars even when whitespace-only."""
    if value is None:
        return None
    if _has_unsafe_header_chars(value):
        raise GMIValidationError(
            f"{field_name} must contain only printable ASCII characters without control chars."
        )
    cleaned = value.strip()
    return cleaned or None


def validate_request_id(value: str, *, field_name: str = "request_id") -> RequestId:
    """Validate a Request Queue request_id against a strict path-safe allowlist."""
    cleaned = value.strip()
    if not cleaned or cleaned in (".", "..") or not _REQUEST_ID_RE.fullmatch(cleaned):
        raise GMIValidationError(f"{field_name} contains invalid characters or length: {value!r}.")
    return RequestId(cleaned)


def validate_url(
    url: str,
    *,
    allow_http: bool = False,
    field_name: str = "url",
) -> str:
    """Validate an HTTP(S) URL at the boundary, rejecting unsafe schemes, hosts, and ports."""
    if _has_control_chars(url):
        raise GMIValidationError(f"{field_name} must not contain control characters or newlines.")
    cleaned = url.strip()
    if not cleaned:
        raise GMIValidationError(f"{field_name} must not be empty.")
    parsed = urlparse(cleaned)
    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if parsed.scheme.lower() not in allowed_schemes:
        expected = "https:// or http://" if allow_http else "https://"
        raise GMIValidationError(
            f"{field_name} must use {expected} (got scheme {parsed.scheme!r})."
        )
    hostname = parsed.hostname
    if not hostname:
        raise GMIValidationError(f"{field_name} must include a valid host.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise GMIValidationError(f"{field_name} has an invalid port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise GMIValidationError(f"{field_name} has an out-of-range port: {port}.")

    if not allow_http:
        try:
            ip = ipaddress.ip_address(hostname)
        except ValueError:
            ip = None
        if ip is not None and (
            ip.is_loopback
            or ip.is_private
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise GMIValidationError(
                f"{field_name} must not target loopback, private, or link-local IP addresses."
            )
    return cleaned


@dataclass(frozen=True, slots=True)
class GMICredentials:
    """Validated GMI Cloud credentials and endpoint configuration.

    Raw API keys are redacted from both repr() and str().
    """

    api_key: ApiKey
    org_id: OrgId | None = None
    request_queue_base_url: str = DEFAULT_REQUEST_QUEUE_BASE_URL
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    router_base_url: str = DEFAULT_ROUTER_BASE_URL
    timeout_seconds: float = 60.0
    allow_insecure_http: bool = False

    def __post_init__(self) -> None:
        cleaned_key = validate_header_secret(str(self.api_key), field_name="api_key")
        object.__setattr__(self, "api_key", ApiKey(cleaned_key))

        cleaned_org = validate_optional_header_secret(
            str(self.org_id) if self.org_id is not None else None,
            field_name="org_id",
        )
        object.__setattr__(self, "org_id", OrgId(cleaned_org) if cleaned_org is not None else None)

        for field_name in ("request_queue_base_url", "llm_base_url", "router_base_url"):
            raw_url = getattr(self, field_name)
            valid_url = validate_url(
                raw_url,
                allow_http=self.allow_insecure_http,
                field_name=field_name,
            ).rstrip("/")
            object.__setattr__(self, field_name, valid_url)

        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise GMIValidationError("timeout_seconds must be a finite positive number.")

    def __repr__(self) -> str:
        return f"GMICredentials(api_key='***', org_id={self.org_id!r})"

    def __str__(self) -> str:
        return self.__repr__()

    def auth_headers(self) -> dict[str, str]:
        """Return Authorization and optional X-Organization-ID headers."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if self.org_id is not None:
            headers["X-Organization-ID"] = str(self.org_id)
        return headers


def resolve_credentials(
    *,
    credentials: GMICredentials | None = None,
    api_key: str = "",
    org_id: str = "",
    env_var_name: str = "GMI_API_KEY",
    timeout_seconds: float = 60.0,
    environ: Mapping[str, str] | None = None,
) -> GMICredentials:
    """Resolve GMI Cloud credentials from an existing object, widget override, or environment."""
    if credentials is not None:
        return credentials

    env = os.environ if environ is None else environ
    cleaned_env_var = env_var_name.strip()
    if not cleaned_env_var:
        raise GMIValidationError("env_var_name must not be empty.")

    # Reject control/non-ASCII chars on explicit overrides before falling back to environment.
    explicit_key = validate_optional_header_secret(api_key, field_name="api_key")
    raw_key = explicit_key if explicit_key is not None else env.get(cleaned_env_var, "")
    if not raw_key or not raw_key.strip():
        raise GMIValidationError(
            f"Missing GMI Cloud API key. Set the {cleaned_env_var} environment variable "
            "or connect a GMICloudCredentials node."
        )

    explicit_org = validate_optional_header_secret(org_id, field_name="org_id")
    raw_org = explicit_org if explicit_org is not None else env.get("GMI_ORG_ID", "")
    resolved_org = OrgId(raw_org) if raw_org else None

    return GMICredentials(
        api_key=ApiKey(raw_key),
        org_id=resolved_org,
        timeout_seconds=timeout_seconds,
    )
