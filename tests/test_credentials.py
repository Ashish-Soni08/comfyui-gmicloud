"""Tests for credential resolution, redaction, and boundary validation."""

from __future__ import annotations

import pytest

from comfyui_gmicloud.credentials import (
    ApiKey,
    GMICredentials,
    OrgId,
    resolve_credentials,
    validate_request_id,
    validate_url,
)
from comfyui_gmicloud.errors import GMIValidationError


def test_resolve_from_env_and_org_id() -> None:
    env = {"GMI_API_KEY": "secret-from-env", "GMI_ORG_ID": "org-42"}
    creds = resolve_credentials(environ=env)
    assert creds.api_key == ApiKey("secret-from-env")
    assert creds.org_id == OrgId("org-42")
    assert creds.auth_headers() == {
        "Authorization": "Bearer secret-from-env",
        "X-Organization-ID": "org-42",
    }


def test_explicit_widget_key_overrides_env() -> None:
    env = {"GMI_API_KEY": "env-key", "GMI_ORG_ID": "env-org"}
    creds = resolve_credentials(api_key="widget-key", org_id="widget-org", environ=env)
    assert creds.api_key == ApiKey("widget-key")
    assert creds.org_id == OrgId("widget-org")


def test_custom_env_var_name() -> None:
    creds = resolve_credentials(
        env_var_name="CUSTOM_GMI_TOKEN",
        environ={"CUSTOM_GMI_TOKEN": "custom-secret"},
    )
    assert creds.api_key == ApiKey("custom-secret")
    assert creds.org_id is None
    assert creds.auth_headers() == {"Authorization": "Bearer custom-secret"}


def test_missing_api_key_raises_validation_error() -> None:
    with pytest.raises(GMIValidationError, match="GMI_API_KEY"):
        resolve_credentials(environ={})


def test_repr_and_str_redact_api_key() -> None:
    creds = GMICredentials(api_key=ApiKey("super-secret-token-999"), org_id=OrgId("org-1"))
    assert "super-secret-token-999" not in repr(creds)
    assert "super-secret-token-999" not in str(creds)
    assert "api_key='***'" in repr(creds)


@pytest.mark.parametrize(
    "bad_key",
    ["abc\r\nX-Injected: yes", "abc\ndef", "abc\x00def", "   ", "key-non-ascii-\u00e9"],
)
def test_rejects_control_chars_non_ascii_and_blank_api_key(bad_key: str) -> None:
    with pytest.raises(GMIValidationError):
        GMICredentials(api_key=ApiKey(bad_key))


def test_rejects_control_chars_and_non_ascii_in_org_id() -> None:
    with pytest.raises(GMIValidationError):
        GMICredentials(api_key=ApiKey("valid"), org_id=OrgId("org\nInjected"))
    with pytest.raises(GMIValidationError):
        GMICredentials(api_key=ApiKey("valid"), org_id=OrgId("org-\u00e9"))


def test_resolve_credentials_rejects_control_char_only_overrides_without_env_fallback() -> None:
    env = {"GMI_API_KEY": "valid-env-key", "GMI_ORG_ID": "valid-env-org"}
    with pytest.raises(GMIValidationError, match="api_key"):
        resolve_credentials(api_key="\r\n", environ=env)
    with pytest.raises(GMIValidationError, match="org_id"):
        resolve_credentials(org_id="\n", environ=env)


def test_rejects_non_https_urls_by_default() -> None:
    with pytest.raises(GMIValidationError, match="https://"):
        GMICredentials(
            api_key=ApiKey("valid"),
            request_queue_base_url="http://console.gmicloud.ai/api",
        )
    with pytest.raises(GMIValidationError, match="https://"):
        GMICredentials(
            api_key=ApiKey("valid"),
            llm_base_url="file:///etc/passwd",
        )


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://:443/foo",
        "https://evil.com:99999/foo",
        "https://evil.com:abc/foo",
        "https://127.0.0.1/secret",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.1/internal",
        "https://[::1]/secret",
    ],
)
def test_validate_url_rejects_empty_host_bad_port_and_private_ips(bad_url: str) -> None:
    with pytest.raises(GMIValidationError):
        validate_url(bad_url, allow_http=False)


def test_allows_http_only_when_explicitly_opted_in() -> None:
    creds = GMICredentials(
        api_key=ApiKey("valid"),
        request_queue_base_url="http://127.0.0.1:8080/rq/",
        llm_base_url="http://127.0.0.1:8080/v1/",
        router_base_url="http://127.0.0.1:8080/router/",
        allow_insecure_http=True,
    )
    assert creds.request_queue_base_url == "http://127.0.0.1:8080/rq"
    assert creds.llm_base_url == "http://127.0.0.1:8080/v1"
    assert creds.router_base_url == "http://127.0.0.1:8080/router"


@pytest.mark.parametrize("bad_timeout", [0.0, -5.0, float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_or_non_positive_timeout(bad_timeout: float) -> None:
    with pytest.raises(GMIValidationError, match="timeout_seconds"):
        GMICredentials(api_key=ApiKey("valid"), timeout_seconds=bad_timeout)


@pytest.mark.parametrize(
    "bad_rid",
    ["", "   ", ".", "..", "../../admin?x=1", "req/123", "req\\123", "req?a=1", "a" * 201],
)
def test_validate_request_id_rejects_unsafe_values(bad_rid: str) -> None:
    with pytest.raises(GMIValidationError):
        validate_request_id(bad_rid)
