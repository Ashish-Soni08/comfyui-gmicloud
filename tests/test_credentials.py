"""Tests for credential resolution, redaction, and boundary validation."""

from __future__ import annotations

import pytest

from comfyui_gmicloud.credentials import ApiKey, GMICredentials, OrgId, resolve_credentials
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
    ["abc\r\nX-Injected: yes", "abc\ndef", "abc\x00def", "   "],
)
def test_rejects_control_chars_and_blank_api_key(bad_key: str) -> None:
    with pytest.raises(GMIValidationError):
        GMICredentials(api_key=ApiKey(bad_key))


def test_rejects_control_chars_in_org_id() -> None:
    with pytest.raises(GMIValidationError):
        GMICredentials(api_key=ApiKey("valid"), org_id=OrgId("org\nInjected"))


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
