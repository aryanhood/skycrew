"""Real Gemini VLM Perception Agent on VisDrone aerial images + Pinecone memory write-back.

Zero silent fallbacks, zero silent JSON-repair retries:
- Transport retries (HTTP 429/503/timeout) use explicit exponential backoff.
- Malformed JSON or Pydantic validation failures are recorded as `valid_json=False`
  so `eval/vlm_bench.py` reports the honest invalid-output rate.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import io
import sys
import time
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from google import genai
from google.genai import types as genai_types
from langsmith import Client as LangSmithClient
from langsmith import traceable, tracing_context
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from skycrew.config import (
    LlmConfig,
    TracingConfig,
    load_llm_config,
    load_optional_tracing_config,
    load_vision_config,
    verify_langsmith_connection,
)
from skycrew.rag.local_store import SopStore, build_sop_store
from skycrew.rag.pinecone_store import _is_retryable_error
from skycrew.telemetry_cost import log_llm_usage

MAX_IMAGE_DIM = 1024

_VLM_PROMPT = """Inspect this aerial drone image and return ONLY a JSON object matching the schema.
Count visible objects carefully:
- people_count: pedestrians and standing/walking people
- vehicle_count: cars, vans, trucks, buses
- two_wheeler_count: bicycles, motorcycles, scooters, tricycles
- total_objects: sum of people_count + vehicle_count + two_wheeler_count
- lighting: "bright" for well-lit daytime, "darker" for dusk/night/dim/shadowed, or "uncertain"
- scene_summary: concise 1-sentence operational summary
- anomaly_detected: true if congestion, accident, obstruction, or safety hazard is visible, else false
- recommended_action: "CONTINUE", "INVESTIGATE", or "ALERT_OPERATOR"."""


class PerceptionError(RuntimeError):
    """Raised when VLM configuration, image loading, or transport fails."""


class VisDroneInspectionOutput(BaseModel):
    """Strict structured VLM output schema (validated without silent repair)."""

    people_count: int = Field(..., ge=0)
    vehicle_count: int = Field(..., ge=0)
    two_wheeler_count: int = Field(..., ge=0)
    total_objects: int = Field(..., ge=0)
    lighting: Literal["bright", "darker", "uncertain"]
    scene_summary: str = Field(..., min_length=3)
    anomaly_detected: bool
    recommended_action: Literal["CONTINUE", "INVESTIGATE", "INSPECT_AND_HOLD", "ALERT_OPERATOR"]


class PerceptionResult(BaseModel):
    """Full inspection record returned by PerceptionAgent."""

    image_name: str
    slice_name: str = ""
    valid_json: bool
    output: VisDroneInspectionOutput | None = None
    raw_text: str = ""
    validation_error: str | None = None
    latency_ms: float = 0.0
    resized_width: int
    resized_height: int
    memory_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class VisionModelCaller(Protocol):
    """Minimal VLM interface for real GeminiVisionCaller and unit-test doubles."""

    def inspect_bytes(
        self, image_bytes: bytes, mime_type: str = "image/jpeg"
    ) -> tuple[str, int | None, int | None]: ...


def get_process_rss_mb() -> float:
    """Return current Python client Resident Set Size (RSS) in MB (cross-platform)."""
    if sys.platform == "win32":

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        proc = kernel32.GetCurrentProcess()
        if kernel32.K32GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
        raise RuntimeError("K32GetProcessMemoryInfo failed to read process RSS.")
    if sys.platform == "darwin":
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(rss / (1024.0 * 1024.0), 2)
    if sys.platform.startswith("linux"):
        status_path = Path("/proc/self/status")
        if status_path.exists():
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / 1024.0, 2)


def prepare_image_bytes(
    image_path: Path, max_dim: int = MAX_IMAGE_DIM
) -> tuple[bytes, tuple[int, int]]:
    """Load an aerial image and resize deterministically to max side <= max_dim."""
    if not image_path.exists():
        raise PerceptionError(f"Aerial image not found: {image_path}")
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        size = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
        return buf.getvalue(), size


class GeminiVisionCaller:
    """Real remote Gemini multimodal caller (transport retries only, never JSON-repair)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout_s: float = 45.0,
        retry_delays_s: tuple[float, ...] = (15.0, 30.0, 60.0),
    ) -> None:
        if not api_key or not api_key.strip():
            raise PerceptionError("GEMINI_API_KEY is required for GeminiVisionCaller.")
        self._client = genai.Client(
            api_key=api_key.strip(),
            http_options=genai_types.HttpOptions(timeout=int(timeout_s * 1000)),
        )
        self.model = model
        self.retry_delays_s = retry_delays_s

    def inspect_bytes(
        self, image_bytes: bytes, mime_type: str = "image/jpeg"
    ) -> tuple[str, int | None, int | None]:
        last_exc: Exception | None = None
        attempts = len(self.retry_delays_s) + 1
        for idx in range(attempts):
            t0 = time.perf_counter()
            try:
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=[
                        genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                        _VLM_PROMPT,
                    ],
                    config=genai_types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=VisDroneInspectionOutput,
                        temperature=0.0,
                    ),
                )
                usage = getattr(resp, "usage_metadata", None)
                in_tok = getattr(usage, "prompt_token_count", None) if usage else None
                out_tok = getattr(usage, "candidates_token_count", None) if usage else None
                log_llm_usage(
                    component="perception_vlm",
                    model=self.model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return (resp.text or "").strip(), in_tok, out_tok
            except Exception as exc:
                last_exc = exc
                if idx >= len(self.retry_delays_s) or not _is_retryable_error(exc):
                    raise PerceptionError(f"Gemini VLM transport call failed: {exc}") from exc
                wait_s = self.retry_delays_s[idx]
                print(
                    f"[GeminiVisionCaller] Rate-limit/transient error; retrying in {wait_s:.0f}s ..."
                )
                time.sleep(wait_s)
        raise PerceptionError(f"Gemini VLM failed after retries: {last_exc}")


class AerialVlmOutput(BaseModel):
    """Structured aerial count output embedded in aerial-vlm /v1/triage responses."""

    model_config = ConfigDict(extra="ignore")

    people_count: int = Field(..., ge=0)
    vehicle_count: int = Field(..., ge=0)
    two_wheeler_count: int = Field(..., ge=0)
    total_objects: int = Field(..., ge=0)
    lighting: Literal["bright", "darker", "uncertain"]


class AerialVlmTriageOutput(BaseModel):
    """Schema expected from the remote aerial-vlm POST /v1/triage endpoint."""

    model_config = ConfigDict(extra="ignore")

    severity: Literal["CLEAR", "ADVISORY", "CRITICAL"]
    headline: str = Field(..., min_length=1)
    operator_action: str = Field(..., min_length=1)
    counts: AerialVlmOutput
    findings: list[dict[str, Any]] = Field(default_factory=list)


_TRIAGE_ACTION_MAP: dict[str, Literal["CONTINUE", "INVESTIGATE", "ALERT_OPERATOR"]] = {
    "CLEAR": "CONTINUE",
    "LOG_ONLY": "CONTINUE",
    "ADVISORY": "INVESTIGATE",
    "VERIFY_FEED": "INVESTIGATE",
    "CREATE_CMMS_WORK_ORDER": "INVESTIGATE",
    "CRITICAL": "ALERT_OPERATOR",
    "DISPATCH_SECURITY": "ALERT_OPERATOR",
    "ISOLATE_AND_DISPATCH_CREW": "ALERT_OPERATOR",
}


class RemoteAerialVlmClient:
    """VisionModelCaller that posts frames to an external aerial-vlm POST /v1/triage service."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        zone_type: str = "restricted_perimeter",
        timeout_s: float = 60.0,
        retry_delays_s: tuple[float, ...] = (1.0, 2.0, 4.0),
        http_client: httpx.Client | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned:
            raise PerceptionError("AERIAL_VLM_URL cannot be empty.")
        self.base_url = cleaned
        self.api_key = api_key.strip() if api_key and api_key.strip() else None
        self.zone_type = zone_type.strip() or "restricted_perimeter"
        self.timeout_s = float(timeout_s)
        self.retry_delays_s = retry_delays_s
        self._http_client = http_client

    def _post_triage(
        self,
        url: str,
        files: dict[str, Any],
        data: dict[str, str],
        headers: dict[str, str],
    ) -> httpx.Response:
        attempts = len(self.retry_delays_s) + 1
        last_exc: Exception | None = None
        for idx in range(attempts):
            try:
                if self._http_client is not None:
                    post_kwargs: dict[str, Any] = {
                        "files": files,
                        "data": data,
                        "headers": headers,
                    }
                    if not hasattr(self._http_client, "app"):
                        post_kwargs["timeout"] = self.timeout_s
                    resp = self._http_client.post(url, **post_kwargs)
                else:
                    with httpx.Client(timeout=self.timeout_s) as client:
                        resp = client.post(url, files=files, data=data, headers=headers)
            except httpx.TimeoutException as exc:
                last_exc = exc
                if idx < len(self.retry_delays_s):
                    time.sleep(self.retry_delays_s[idx])
                    continue
                raise PerceptionError(f"AerialVLM request timed out: {exc}") from exc
            except httpx.HTTPError as exc:
                raise PerceptionError(f"AerialVLM request failed: {exc}") from exc

            if resp.status_code == 503 and idx < len(self.retry_delays_s):
                delay = self.retry_delays_s[idx]
                retry_after = resp.headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        parsed_ra = float(retry_after)
                        if parsed_ra >= 0.0:
                            delay = min(delay, parsed_ra) if delay == 0.0 else min(parsed_ra, 10.0)
                    except ValueError:
                        pass
                time.sleep(delay)
                continue
            return resp
        raise PerceptionError(f"AerialVLM failed after retries: {last_exc}")

    def inspect_bytes(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        *,
        zone_type: str | None = None,
    ) -> tuple[str, int | None, int | None]:
        url = f"{self.base_url}/v1/triage"
        files = {"file": ("frame.jpg", image_bytes, mime_type)}
        data = {"zone_type": (zone_type or self.zone_type).strip() or "restricted_perimeter"}
        headers = {"X-API-Key": self.api_key} if self.api_key else {}
        t0 = time.perf_counter()
        resp = self._post_triage(url, files, data, headers)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # HTTP 422 from aerial-vlm signals malformed VLM JSON; return cleanly so
        # PerceptionAgent records valid_json=False instead of crashing.
        if resp.status_code == 422:
            return resp.text, None, None

        if resp.status_code < 200 or resp.status_code >= 300:
            raise PerceptionError(f"AerialVLM returned HTTP {resp.status_code}: {resp.text}")

        log_llm_usage(
            component="perception_aerial_vlm",
            model="aerial_vlm",
            input_tokens=0,
            output_tokens=0,
            latency_ms=latency_ms,
        )

        try:
            triage = AerialVlmTriageOutput.model_validate_json(resp.text)
        except (ValidationError, ValueError):
            return resp.text, None, None

        counts = triage.counts
        anomaly_detected = triage.severity != "CLEAR"
        recommended_action = _TRIAGE_ACTION_MAP.get(
            triage.severity,
            _TRIAGE_ACTION_MAP.get(triage.operator_action, "INVESTIGATE"),
        )
        scene_summary = (
            triage.headline
            if len(triage.headline.strip()) >= 3
            else (
                f"AerialVLM detected {counts.total_objects} objects "
                f"({counts.people_count} people, {counts.vehicle_count} vehicles, "
                f"{counts.two_wheeler_count} two-wheelers) in {counts.lighting} lighting."
            )
        )
        mapped = VisDroneInspectionOutput(
            people_count=counts.people_count,
            vehicle_count=counts.vehicle_count,
            two_wheeler_count=counts.two_wheeler_count,
            total_objects=counts.total_objects,
            lighting=counts.lighting,
            scene_summary=scene_summary,
            anomaly_detected=anomaly_detected,
            recommended_action=recommended_action,
        )
        return mapped.model_dump_json(), None, None


class PerceptionAgent:
    """Inspects aerial imagery with a real VLM and optionally persists mission memory."""

    def __init__(
        self,
        vision_caller: VisionModelCaller | None = None,
        store: SopStore | None = None,
        *,
        llm_cfg: LlmConfig | None = None,
        tracing_cfg: TracingConfig | None = None,
        langsmith_client: LangSmithClient | None = None,
        verify_tracing: bool = False,
    ) -> None:
        if vision_caller is None:
            vision_cfg = load_vision_config()
            if vision_cfg.backend == "aerial_vlm":
                assert vision_cfg.aerial_vlm_url is not None
                vision_caller = RemoteAerialVlmClient(
                    base_url=vision_cfg.aerial_vlm_url,
                    api_key=vision_cfg.aerial_vlm_api_key,
                    timeout_s=vision_cfg.aerial_vlm_timeout_s,
                )
            else:
                cfg = llm_cfg or load_llm_config()
                vision_caller = GeminiVisionCaller(
                    api_key=cfg.gemini_api_key, model=cfg.gemini_model
                )
        self.vision_caller = vision_caller
        self.store = store
        self._ls_project = "skycrew"
        self._ls_client = langsmith_client
        if self._ls_client is None and verify_tracing:
            t_cfg = tracing_cfg or load_optional_tracing_config()
            if t_cfg is not None:
                verify_langsmith_connection(t_cfg)
                self._ls_project = t_cfg.langsmith_project
                self._ls_client = LangSmithClient(
                    api_key=t_cfg.langsmith_api_key,
                    api_url=t_cfg.langsmith_endpoint,
                )

    def _inspect_impl(
        self,
        image_path: Path,
        *,
        mission_id: str | None = None,
        save_memory: bool = False,
        slice_name: str = "",
        max_dim: int = MAX_IMAGE_DIM,
    ) -> PerceptionResult:
        if save_memory and not mission_id:
            raise PerceptionError("mission_id is required when save_memory=True.")

        img_bytes, (w, h) = prepare_image_bytes(image_path, max_dim=max_dim)
        t0 = time.perf_counter()
        raw_text, in_tok, out_tok = self.vision_caller.inspect_bytes(
            img_bytes, mime_type="image/jpeg"
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Strict single-pass validation: zero silent JSON-repair retries
        parsed: VisDroneInspectionOutput | None = None
        valid_json = False
        validation_error: str | None = None
        try:
            parsed = VisDroneInspectionOutput.model_validate_json(raw_text)
            valid_json = True
        except (ValidationError, ValueError) as exc:
            validation_error = str(exc)

        memory_id: str | None = None
        if save_memory:
            if not valid_json or parsed is None:
                raise PerceptionError(
                    f"Refusing to write invalid VLM output to mission_memory: {validation_error}"
                )
            store = self.store or build_sop_store()
            summary = (
                f"Image={image_path.name} | people={parsed.people_count}, "
                f"vehicles={parsed.vehicle_count}, two_wheelers={parsed.two_wheeler_count}, "
                f"lighting={parsed.lighting}, anomaly={parsed.anomaly_detected}, "
                f"action={parsed.recommended_action} | {parsed.scene_summary}"
            )
            memory_id = store.save_mission_memory(
                mission_id=mission_id,  # type: ignore[arg-type]
                summary=summary,
                metadata={
                    "image_name": image_path.name,
                    "anomaly_detected": parsed.anomaly_detected,
                    "recommended_action": parsed.recommended_action,
                },
            )

        return PerceptionResult(
            image_name=image_path.name,
            slice_name=slice_name,
            valid_json=valid_json,
            output=parsed,
            raw_text=raw_text,
            validation_error=validation_error,
            latency_ms=latency_ms,
            resized_width=w,
            resized_height=h,
            memory_id=memory_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    def inspect_image(
        self,
        image_path: Path,
        *,
        mission_id: str | None = None,
        save_memory: bool = False,
        slice_name: str = "",
        max_dim: int = MAX_IMAGE_DIM,
    ) -> PerceptionResult:
        """Inspect an aerial image and emit a LangSmith trace if client is active."""
        if self._ls_client is not None:
            with tracing_context(
                client=self._ls_client,
                project_name=self._ls_project,
                enabled=True,
            ):
                fn = traceable(
                    run_type="chain",
                    name="skycrew_perception_agent",
                    project_name=self._ls_project,
                    client=self._ls_client,
                )(self._inspect_impl)
                return fn(
                    image_path,
                    mission_id=mission_id,
                    save_memory=save_memory,
                    slice_name=slice_name,
                    max_dim=max_dim,
                )
        return self._inspect_impl(
            image_path,
            mission_id=mission_id,
            save_memory=save_memory,
            slice_name=slice_name,
            max_dim=max_dim,
        )
