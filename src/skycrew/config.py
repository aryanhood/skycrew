"""Fail-fast, per-module configuration loader for SkyCrew.

Each module/command validates only the credentials it actually requires.
No silent fallbacks: missing required keys or invalid safety thresholds
raise SkyCrewConfigError immediately.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

ServiceName = Literal["llm", "pinecone", "langsmith", "mavsdk"]
ALL_SERVICES: tuple[ServiceName, ...] = ("llm", "pinecone", "langsmith", "mavsdk")
DEFAULT_LANGSMITH_ENDPOINT = "https://api.smith.langchain.com"


class SkyCrewConfigError(RuntimeError):
    """Raised when required SkyCrew credentials or safety limits are missing/invalid."""


@dataclass(frozen=True, slots=True)
class SafetyLimits:
    """Deterministic safety thresholds (LLM cannot override)."""

    max_altitude_m: float = 120.0
    min_battery_pct: float = 30.0
    high_risk_altitude_m: float = 80.0
    high_risk_battery_pct: float = 45.0
    max_wind_mps: float = 12.0


@dataclass(frozen=True, slots=True)
class LlmConfig:
    """Credentials for Planner LLM and Perception VLM."""

    gemini_api_key: str
    gemini_model: str


@dataclass(frozen=True, slots=True)
class RagConfig:
    """Credentials for Pinecone SOP RAG and persistent mission memory."""

    pinecone_api_key: str
    pinecone_index: str


@dataclass(frozen=True, slots=True)
class TracingConfig:
    """Credentials for LangSmith agent observability."""

    langsmith_api_key: str
    langsmith_project: str
    langsmith_endpoint: str = DEFAULT_LANGSMITH_ENDPOINT


@dataclass(frozen=True, slots=True)
class ExecutorConfig:
    """Configuration for MAVSDK PX4 SITL flight execution and safety limits."""

    mavsdk_address: str
    safety: SafetyLimits


@dataclass(frozen=True, slots=True)
class ApiConfig:
    """Credentials & bind settings for the SkyCrew FastAPI service."""

    api_key: str
    host: str = "0.0.0.0"
    port: int = 8000


@dataclass(frozen=True, slots=True)
class VisionConfig:
    """Vision backend selection: Gemini API (default) or remote AerialVLM service."""

    backend: Literal["gemini", "aerial_vlm"] = "gemini"
    aerial_vlm_url: str | None = None
    aerial_vlm_api_key: str | None = None
    aerial_vlm_timeout_s: float = 60.0


@dataclass(frozen=True, slots=True)
class SopStoreConfig:
    """SOP knowledge & mission memory backend selection: local SQLite FTS5 (default) or pinecone."""

    backend: Literal["pinecone", "local"] = "local"
    sops_dir: str | None = None
    local_db_path: str | None = None


@dataclass(frozen=True, slots=True)
class SkyCrewConfig:
    """Combined validated runtime configuration for full multi-agent runs."""

    gemini_api_key: str
    gemini_model: str
    pinecone_api_key: str
    pinecone_index: str
    langsmith_api_key: str
    langsmith_project: str
    mavsdk_address: str
    langsmith_endpoint: str = DEFAULT_LANGSMITH_ENDPOINT
    sop_store_backend: Literal["pinecone", "local"] = "local"
    max_altitude_m: float = 120.0
    min_battery_pct: float = 30.0
    high_risk_altitude_m: float = 80.0
    high_risk_battery_pct: float = 45.0
    max_wind_mps: float = 12.0


def _resolve_env(env: Mapping[str, str] | None, *, load_dotenv_file: bool) -> Mapping[str, str]:
    if env is not None:
        return env
    if load_dotenv_file:
        dotenv_path = Path.cwd() / ".env"
        if dotenv_path.exists():
            load_dotenv(dotenv_path=dotenv_path, override=False)
    return os.environ


def _get_str(source: Mapping[str, str], key: str, default: str = "") -> str:
    val = source.get(key)
    return val.strip() if val is not None and val.strip() else default


def _parse_float(
    raw: str | None,
    name: str,
    default: float,
    errors: list[str],
) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError:
        errors.append(f"- {name}: invalid numeric value '{raw}'")
        return default


def _raise_if_errors(errors: list[str]) -> None:
    if errors:
        joined = "\n".join(errors)
        raise SkyCrewConfigError(
            "SkyCrew cannot start — missing or invalid configuration (no silent fallbacks):\n"
            f"{joined}"
        )


def load_safety_limits(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> SafetyLimits:
    """Load and validate deterministic safety thresholds."""
    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    errors: list[str] = []

    max_altitude_m = _parse_float(
        source.get("SKYCREW_MAX_ALTITUDE_M"), "SKYCREW_MAX_ALTITUDE_M", 120.0, errors
    )
    min_battery_pct = _parse_float(
        source.get("SKYCREW_MIN_BATTERY_PCT"), "SKYCREW_MIN_BATTERY_PCT", 30.0, errors
    )
    high_risk_altitude_m = _parse_float(
        source.get("SKYCREW_HIGH_RISK_ALTITUDE_M"), "SKYCREW_HIGH_RISK_ALTITUDE_M", 80.0, errors
    )
    high_risk_battery_pct = _parse_float(
        source.get("SKYCREW_HIGH_RISK_BATTERY_PCT"), "SKYCREW_HIGH_RISK_BATTERY_PCT", 45.0, errors
    )
    max_wind_mps = _parse_float(
        source.get("SKYCREW_MAX_WIND_MPS"), "SKYCREW_MAX_WIND_MPS", 12.0, errors
    )

    if max_altitude_m <= 0:
        errors.append("- SKYCREW_MAX_ALTITUDE_M must be > 0")
    if not (0 < min_battery_pct <= 100):
        errors.append("- SKYCREW_MIN_BATTERY_PCT must be in (0, 100]")
    if high_risk_altitude_m <= 0 or high_risk_altitude_m > max_altitude_m:
        errors.append("- SKYCREW_HIGH_RISK_ALTITUDE_M must be in (0, SKYCREW_MAX_ALTITUDE_M]")
    if high_risk_battery_pct < min_battery_pct or high_risk_battery_pct > 100:
        errors.append("- SKYCREW_HIGH_RISK_BATTERY_PCT must be in [SKYCREW_MIN_BATTERY_PCT, 100]")
    if max_wind_mps <= 0:
        errors.append("- SKYCREW_MAX_WIND_MPS must be > 0")

    _raise_if_errors(errors)
    return SafetyLimits(
        max_altitude_m=max_altitude_m,
        min_battery_pct=min_battery_pct,
        high_risk_altitude_m=high_risk_altitude_m,
        high_risk_battery_pct=high_risk_battery_pct,
        max_wind_mps=max_wind_mps,
    )


def load_llm_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> LlmConfig:
    """Validate only LLM/VLM credentials (GEMINI_API_KEY, GEMINI_MODEL)."""
    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    errors: list[str] = []
    gemini_api_key = _get_str(source, "GEMINI_API_KEY")
    if not gemini_api_key:
        errors.append(
            "- GEMINI_API_KEY: required for Planner LLM and Perception VLM (no mock fallback)"
        )
    _raise_if_errors(errors)
    return LlmConfig(
        gemini_api_key=gemini_api_key,
        gemini_model=_get_str(source, "GEMINI_MODEL", "gemini-2.5-flash"),
    )


def load_rag_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> RagConfig:
    """Validate only Pinecone RAG credentials (PINECONE_API_KEY, PINECONE_INDEX)."""
    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    errors: list[str] = []
    pinecone_api_key = _get_str(source, "PINECONE_API_KEY")
    if not pinecone_api_key:
        errors.append(
            "- PINECONE_API_KEY: required for Pinecone SOP RAG and persistent memory (no local fallback)"
        )
    pinecone_index = _get_str(source, "PINECONE_INDEX", "skycrew-sops")
    if not pinecone_index:
        errors.append("- PINECONE_INDEX: required Pinecone index name")
    _raise_if_errors(errors)
    return RagConfig(pinecone_api_key=pinecone_api_key, pinecone_index=pinecone_index)


def _resolve_langsmith_endpoint(source: Mapping[str, str], errors: list[str]) -> str:
    raw = (
        _get_str(source, "LANGSMITH_ENDPOINT")
        or _get_str(source, "LANGCHAIN_ENDPOINT")
        or DEFAULT_LANGSMITH_ENDPOINT
    ).rstrip("/")
    if not (raw.startswith("https://") or raw.startswith("http://")):
        errors.append(
            f"- LANGSMITH_ENDPOINT: invalid URL '{raw}' (must start with https:// or http://)"
        )
    return raw


def _is_truthy(raw: str | None) -> bool:
    return raw is not None and raw.strip().lower() in {"1", "true", "yes"}


def is_langsmith_enabled(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> bool:
    """Return True when LangSmith tracing is explicitly enabled or an API key is configured."""
    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    return (
        _is_truthy(source.get("LANGSMITH_TRACING"))
        or _is_truthy(source.get("LANGCHAIN_TRACING_V2"))
        or bool(_get_str(source, "LANGSMITH_API_KEY"))
    )


def load_tracing_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> TracingConfig:
    """Validate LangSmith tracing credentials and endpoint."""
    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    errors: list[str] = []
    langsmith_api_key = _get_str(source, "LANGSMITH_API_KEY")
    if not langsmith_api_key:
        errors.append("- LANGSMITH_API_KEY: required when LangSmith tracing is enabled")
    langsmith_endpoint = _resolve_langsmith_endpoint(source, errors)
    _raise_if_errors(errors)
    return TracingConfig(
        langsmith_api_key=langsmith_api_key,
        langsmith_project=_get_str(source, "LANGSMITH_PROJECT", "skycrew"),
        langsmith_endpoint=langsmith_endpoint,
    )


def load_optional_tracing_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> TracingConfig | None:
    """Return validated TracingConfig when tracing is opted in, else None.

    Tracing is enabled only when `LANGSMITH_TRACING=true`, `LANGCHAIN_TRACING_V2=true`,
    or `LANGSMITH_API_KEY` is explicitly set. If tracing is opted in via flag without
    a key, fails fast via `load_tracing_config()`.
    """
    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    if not is_langsmith_enabled(source, load_dotenv_file=False):
        return None
    return load_tracing_config(source, load_dotenv_file=False)


def verify_langsmith_connection(cfg: TracingConfig, *, client: Any | None = None) -> None:
    """Verify LangSmith key matches the configured region endpoint; fail loudly on 403/errors."""
    if client is None:
        from langsmith import Client

        client = Client(api_key=cfg.langsmith_api_key, api_url=cfg.langsmith_endpoint)
    try:
        list(client.list_projects(limit=1))
    except Exception as exc:
        safe_err = str(exc)
        if cfg.langsmith_api_key:
            safe_err = safe_err.replace(cfg.langsmith_api_key, "<REDACTED>")
        raise SkyCrewConfigError(
            "LangSmith connection check failed (verify LANGSMITH_API_KEY matches "
            f"LANGSMITH_ENDPOINT='{cfg.langsmith_endpoint}'; US=api.smith.langchain.com, "
            f"EU=eu.api.smith.langchain.com, APAC=apac.api.smith.langchain.com). "
            f"Real error: {type(exc).__name__}: {safe_err}"
        ) from exc


def load_executor_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> ExecutorConfig:
    """Validate only MAVSDK simulator address and safety limits."""
    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    errors: list[str] = []
    mavsdk_address = _get_str(source, "MAVSDK_ADDRESS")
    if not mavsdk_address:
        errors.append(
            "- MAVSDK_ADDRESS: required for PX4 SITL connection, e.g. udp://:14540 (no simulated twin fallback)"
        )
    _raise_if_errors(errors)
    safety = load_safety_limits(source, load_dotenv_file=False)
    return ExecutorConfig(mavsdk_address=mavsdk_address, safety=safety)


def load_api_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> ApiConfig:
    """Validate API service auth key (SKYCREW_API_KEY fails fast if missing)."""
    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    errors: list[str] = []
    api_key = _get_str(source, "SKYCREW_API_KEY")
    if not api_key:
        errors.append(
            "- SKYCREW_API_KEY: required for FastAPI X-API-Key authentication (no unauthenticated fallback)"
        )
    host = _get_str(source, "SKYCREW_HOST", "0.0.0.0")
    raw_port = _get_str(source, "PORT", "8000")
    try:
        port = int(raw_port)
        if not (1 <= port <= 65535):
            errors.append("- PORT: must be in [1, 65535]")
    except ValueError:
        errors.append(f"- PORT: invalid integer '{raw_port}'")
        port = 8000
    _raise_if_errors(errors)
    return ApiConfig(api_key=api_key, host=host, port=port)


def load_vision_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> VisionConfig:
    """Validate VISION_BACKEND (gemini|aerial_vlm) and AERIAL_VLM_URL when aerial_vlm is selected."""
    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    errors: list[str] = []
    backend = _get_str(source, "VISION_BACKEND", "gemini").lower()
    if backend not in ("gemini", "aerial_vlm"):
        errors.append(
            f"- VISION_BACKEND: invalid value '{backend}'. Expected 'gemini' or 'aerial_vlm'."
        )
        _raise_if_errors(errors)
    aerial_vlm_url = _get_str(source, "AERIAL_VLM_URL") or None
    aerial_vlm_api_key = _get_str(source, "AERIAL_VLM_API_KEY") or None
    aerial_vlm_timeout_s = _parse_float(
        source.get("AERIAL_VLM_TIMEOUT_S"), "AERIAL_VLM_TIMEOUT_S", 60.0, errors
    )
    if aerial_vlm_timeout_s <= 0:
        errors.append("- AERIAL_VLM_TIMEOUT_S: must be > 0")
    if backend == "aerial_vlm":
        if not aerial_vlm_url:
            errors.append(
                "- AERIAL_VLM_URL: required when VISION_BACKEND=aerial_vlm (e.g. http://127.0.0.1:8001)"
            )
        elif not aerial_vlm_url.startswith(("http://", "https://")):
            errors.append(
                f"- AERIAL_VLM_URL: must start with http:// or https:// (got '{aerial_vlm_url}')"
            )
    _raise_if_errors(errors)
    return VisionConfig(
        backend=backend,  # type: ignore[arg-type]
        aerial_vlm_url=aerial_vlm_url.rstrip("/") if aerial_vlm_url else None,
        aerial_vlm_api_key=aerial_vlm_api_key,
        aerial_vlm_timeout_s=aerial_vlm_timeout_s,
    )


def load_sop_store_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> SopStoreConfig:
    """Validate SOP_STORE_BACKEND (local|pinecone) and optional local paths."""
    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    errors: list[str] = []
    backend = _get_str(source, "SOP_STORE_BACKEND", "local").lower()
    if backend not in ("pinecone", "local"):
        errors.append(
            f"- SOP_STORE_BACKEND: invalid value '{backend}'. Expected 'pinecone' or 'local'."
        )
    _raise_if_errors(errors)
    return SopStoreConfig(
        backend=backend,  # type: ignore[arg-type]
        sops_dir=_get_str(source, "SKYCREW_SOPS_DIR") or None,
        local_db_path=_get_str(source, "SKYCREW_LOCAL_SOP_DB") or None,
    )


def load_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
    required: Iterable[ServiceName] | None = None,
) -> SkyCrewConfig:
    """Load and validate configuration for the requested subset of services.

    When `required` is None, validates offline-first runtime defaults:
    - `llm` (`GEMINI_API_KEY`) and `mavsdk` (`MAVSDK_ADDRESS`) are required.
    - `pinecone` is required only when `SOP_STORE_BACKEND=pinecone` (default is `local`).
    - `langsmith` is opt-in and validated only when `LANGSMITH_TRACING=true`,
      `LANGCHAIN_TRACING_V2=true`, or `LANGSMITH_API_KEY` is explicitly set.
    Passing `required=(...)` explicitly validates every listed service strictly.
    """
    selected = tuple(ALL_SERVICES if required is None else required)
    unknown = [svc for svc in selected if svc not in ALL_SERVICES]
    if unknown:
        raise ValueError(f"Unknown service name(s) in required: {unknown}. Valid: {ALL_SERVICES}")

    source = _resolve_env(env, load_dotenv_file=load_dotenv_file)
    errors: list[str] = []

    gemini_api_key = _get_str(source, "GEMINI_API_KEY")
    gemini_model = _get_str(source, "GEMINI_MODEL", "gemini-2.5-flash")
    sop_store_backend = _get_str(source, "SOP_STORE_BACKEND", "local").lower()
    if sop_store_backend not in ("pinecone", "local"):
        errors.append(
            f"- SOP_STORE_BACKEND: invalid value '{sop_store_backend}'. Expected 'pinecone' or 'local'."
        )
    pinecone_api_key = _get_str(source, "PINECONE_API_KEY")
    pinecone_index = _get_str(source, "PINECONE_INDEX", "skycrew-sops")
    langsmith_api_key = _get_str(source, "LANGSMITH_API_KEY")
    langsmith_project = _get_str(source, "LANGSMITH_PROJECT", "skycrew")
    tracing_enabled = is_langsmith_enabled(source, load_dotenv_file=False)
    langsmith_endpoint = _resolve_langsmith_endpoint(source, errors)
    mavsdk_address = _get_str(source, "MAVSDK_ADDRESS")

    if "llm" in selected and not gemini_api_key:
        errors.append(
            "- GEMINI_API_KEY: required for Planner LLM and Perception VLM (no mock fallback)"
        )
    require_pinecone = "pinecone" in selected and not (
        required is None and sop_store_backend == "local"
    )
    if require_pinecone:
        if not pinecone_api_key:
            errors.append(
                "- PINECONE_API_KEY: required for Pinecone SOP RAG and persistent memory (no local fallback)"
            )
        if not pinecone_index:
            errors.append("- PINECONE_INDEX: required Pinecone index name")
    require_langsmith = "langsmith" in selected and (required is not None or tracing_enabled)
    if require_langsmith and not langsmith_api_key:
        errors.append("- LANGSMITH_API_KEY: required when LangSmith tracing is enabled")
    if "mavsdk" in selected and not mavsdk_address:
        errors.append(
            "- MAVSDK_ADDRESS: required for PX4 SITL connection, e.g. udp://:14540 (no simulated twin fallback)"
        )

    safety: SafetyLimits | None = None
    try:
        safety = load_safety_limits(source, load_dotenv_file=False)
    except SkyCrewConfigError as exc:
        # Append only the bullet lines from safety validation so all errors report together
        safety_lines = [line for line in str(exc).splitlines() if line.startswith("- ")]
        errors.extend(safety_lines)

    _raise_if_errors(errors)
    assert safety is not None

    return SkyCrewConfig(
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        pinecone_api_key=pinecone_api_key,
        pinecone_index=pinecone_index,
        langsmith_api_key=langsmith_api_key,
        langsmith_project=langsmith_project,
        langsmith_endpoint=langsmith_endpoint,
        mavsdk_address=mavsdk_address,
        sop_store_backend=sop_store_backend,  # type: ignore[arg-type]
        max_altitude_m=safety.max_altitude_m,
        min_battery_pct=safety.min_battery_pct,
        high_risk_altitude_m=safety.high_risk_altitude_m,
        high_risk_battery_pct=safety.high_risk_battery_pct,
        max_wind_mps=safety.max_wind_mps,
    )
