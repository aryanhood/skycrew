"""Unit tests for fail-fast, per-module scoped SkyCrew configuration loading."""

from __future__ import annotations

import pytest

from skycrew.config import (
    DEFAULT_LANGSMITH_ENDPOINT,
    SkyCrewConfigError,
    is_langsmith_enabled,
    load_config,
    load_executor_config,
    load_llm_config,
    load_optional_tracing_config,
    load_rag_config,
    load_tracing_config,
    load_vision_config,
    verify_langsmith_connection,
)


def _valid_env() -> dict[str, str]:
    return {
        "GEMINI_API_KEY": "test-gemini-key",
        "GEMINI_MODEL": "gemini-2.5-flash",
        "PINECONE_API_KEY": "test-pinecone-key",
        "PINECONE_INDEX": "skycrew-sops",
        "LANGSMITH_API_KEY": "test-langsmith-key",
        "LANGSMITH_PROJECT": "skycrew",
        "MAVSDK_ADDRESS": "udp://:14540",
    }


def test_missing_all_required_keys_fails_fast() -> None:
    """Offline-first defaults require GEMINI_API_KEY and MAVSDK_ADDRESS (local SOPs, opt-in LangSmith)."""
    with pytest.raises(SkyCrewConfigError) as exc_info:
        load_config(env={}, load_dotenv_file=False)

    msg = str(exc_info.value)
    assert "GEMINI_API_KEY" in msg
    assert "MAVSDK_ADDRESS" in msg
    assert "PINECONE_API_KEY" not in msg
    assert "LANGSMITH_API_KEY" not in msg


@pytest.mark.parametrize(
    "missing_key,extra_env",
    [
        ("GEMINI_API_KEY", {}),
        ("MAVSDK_ADDRESS", {}),
        ("PINECONE_API_KEY", {"SOP_STORE_BACKEND": "pinecone"}),
        ("LANGSMITH_API_KEY", {"LANGSMITH_TRACING": "true"}),
    ],
)
def test_missing_single_required_key_fails_fast(
    missing_key: str, extra_env: dict[str, str]
) -> None:
    env = _valid_env()
    env.update(extra_env)
    del env[missing_key]

    with pytest.raises(SkyCrewConfigError) as exc_info:
        load_config(env=env, load_dotenv_file=False)

    assert missing_key in str(exc_info.value)


def test_valid_env_loads_successfully() -> None:
    cfg = load_config(env=_valid_env(), load_dotenv_file=False)
    assert cfg.gemini_api_key == "test-gemini-key"
    assert cfg.sop_store_backend == "local"
    assert cfg.pinecone_index == "skycrew-sops"
    assert cfg.langsmith_project == "skycrew"
    assert cfg.mavsdk_address == "udp://:14540"
    assert cfg.max_altitude_m == 120.0
    assert cfg.min_battery_pct == 30.0


def test_offline_first_minimal_env_without_pinecone_or_langsmith() -> None:
    cfg = load_config(
        env={
            "GEMINI_API_KEY": "gem-key",
            "MAVSDK_ADDRESS": "udp://:14540",
        },
        load_dotenv_file=False,
    )
    assert cfg.sop_store_backend == "local"
    assert cfg.pinecone_api_key == ""
    assert cfg.langsmith_api_key == ""


def test_invalid_numeric_safety_threshold_fails_fast() -> None:
    env = _valid_env()
    env["SKYCREW_MAX_ALTITUDE_M"] = "not-a-number"

    with pytest.raises(SkyCrewConfigError, match="SKYCREW_MAX_ALTITUDE_M"):
        load_config(env=env, load_dotenv_file=False)


def test_inconsistent_safety_range_fails_fast() -> None:
    env = _valid_env()
    env["SKYCREW_HIGH_RISK_ALTITUDE_M"] = "150"
    env["SKYCREW_MAX_ALTITUDE_M"] = "120"

    with pytest.raises(SkyCrewConfigError, match="SKYCREW_HIGH_RISK_ALTITUDE_M"):
        load_config(env=env, load_dotenv_file=False)


def test_executor_config_requires_only_mavsdk_address() -> None:
    cfg = load_executor_config(env={"MAVSDK_ADDRESS": "udp://:14540"}, load_dotenv_file=False)
    assert cfg.mavsdk_address == "udp://:14540"
    assert cfg.safety.max_altitude_m == 120.0

    with pytest.raises(SkyCrewConfigError, match="MAVSDK_ADDRESS"):
        load_executor_config(env={}, load_dotenv_file=False)


def test_rag_config_requires_only_pinecone_key() -> None:
    cfg = load_rag_config(env={"PINECONE_API_KEY": "pc-key"}, load_dotenv_file=False)
    assert cfg.pinecone_api_key == "pc-key"
    assert cfg.pinecone_index == "skycrew-sops"

    with pytest.raises(SkyCrewConfigError, match="PINECONE_API_KEY"):
        load_rag_config(env={}, load_dotenv_file=False)


def test_llm_config_requires_only_gemini_key() -> None:
    cfg = load_llm_config(env={"GEMINI_API_KEY": "gem-key"}, load_dotenv_file=False)
    assert cfg.gemini_api_key == "gem-key"
    assert cfg.gemini_model == "gemini-2.5-flash"

    with pytest.raises(SkyCrewConfigError, match="GEMINI_API_KEY"):
        load_llm_config(env={}, load_dotenv_file=False)


def test_tracing_config_requires_only_langsmith_key() -> None:
    cfg = load_tracing_config(env={"LANGSMITH_API_KEY": "ls-key"}, load_dotenv_file=False)
    assert cfg.langsmith_api_key == "ls-key"
    assert cfg.langsmith_project == "skycrew"
    assert cfg.langsmith_endpoint == DEFAULT_LANGSMITH_ENDPOINT

    with pytest.raises(SkyCrewConfigError, match="LANGSMITH_API_KEY"):
        load_tracing_config(env={}, load_dotenv_file=False)


def test_optional_tracing_is_opt_in_and_validates_when_enabled() -> None:
    assert is_langsmith_enabled(env={}, load_dotenv_file=False) is False
    assert load_optional_tracing_config(env={}, load_dotenv_file=False) is None

    # Opted in via flag without key fails fast
    with pytest.raises(SkyCrewConfigError, match="LANGSMITH_API_KEY"):
        load_optional_tracing_config(env={"LANGSMITH_TRACING": "true"}, load_dotenv_file=False)

    # Explicitly providing key enables tracing
    cfg = load_optional_tracing_config(env={"LANGSMITH_API_KEY": "ls-key"}, load_dotenv_file=False)
    assert cfg is not None
    assert cfg.langsmith_api_key == "ls-key"


def test_tracing_config_reads_apac_endpoint_and_rejects_bad_url() -> None:
    cfg = load_tracing_config(
        env={
            "LANGSMITH_API_KEY": "ls-key",
            "LANGSMITH_ENDPOINT": "https://apac.api.smith.langchain.com/",
            "LANGSMITH_PROJECT": "Drone",
        },
        load_dotenv_file=False,
    )
    assert cfg.langsmith_endpoint == "https://apac.api.smith.langchain.com"
    assert cfg.langsmith_project == "Drone"

    with pytest.raises(SkyCrewConfigError, match="LANGSMITH_ENDPOINT"):
        load_tracing_config(
            env={
                "LANGSMITH_API_KEY": "ls-key",
                "LANGSMITH_ENDPOINT": "apac.api.smith.langchain.com",
            },
            load_dotenv_file=False,
        )


def test_verify_langsmith_connection_fails_loudly_on_region_mismatch_and_redacts_key() -> None:
    class _FailingClient:
        def list_projects(self, limit: int = 1):
            raise RuntimeError("403 Client Error: Forbidden (key=secret-abc-123)")

    cfg = load_tracing_config(
        env={
            "LANGSMITH_API_KEY": "secret-abc-123",
            "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
        },
        load_dotenv_file=False,
    )
    with pytest.raises(SkyCrewConfigError) as exc_info:
        verify_langsmith_connection(cfg, client=_FailingClient())

    msg = str(exc_info.value)
    assert "403 Client Error: Forbidden" in msg
    assert "apac.api.smith.langchain.com" in msg
    assert "secret-abc-123" not in msg
    assert "<REDACTED>" in msg


def test_load_config_scoped_required_subset_and_unknown_service() -> None:
    cfg = load_config(
        env={"MAVSDK_ADDRESS": "udp://:14540"},
        load_dotenv_file=False,
        required=("mavsdk",),
    )
    assert cfg.mavsdk_address == "udp://:14540"
    assert cfg.gemini_api_key == ""

    with pytest.raises(ValueError, match="Unknown service"):
        load_config(env={}, load_dotenv_file=False, required=("unknown",))  # type: ignore[arg-type]


def test_load_vision_config_port_8001_hint_and_timeout() -> None:
    with pytest.raises(SkyCrewConfigError, match="8001"):
        load_vision_config(env={"VISION_BACKEND": "aerial_vlm"}, load_dotenv_file=False)

    cfg = load_vision_config(
        env={
            "VISION_BACKEND": "aerial_vlm",
            "AERIAL_VLM_URL": "http://127.0.0.1:8001",
            "AERIAL_VLM_TIMEOUT_S": "90",
        },
        load_dotenv_file=False,
    )
    assert cfg.aerial_vlm_timeout_s == 90.0

    default_cfg = load_vision_config(env={}, load_dotenv_file=False)
    assert default_cfg.aerial_vlm_timeout_s == 60.0
