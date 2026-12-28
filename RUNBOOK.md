# SkyCrew Core Operational Runbook

> **Role:** Headless Autonomous Flight, Deterministic Safety & PX4 SITL Core Engine. The companion satellite map operator UI (`aryanhood/skycrew-ai`) is a private repository.

## 1. Prerequisites
- Python `3.12+` + isolated `.venv`:
  - Runtime: `pip install .` (or `pip install -r requirements-skycrew.txt`, which delegates to `pyproject.toml`)
  - Dev/test: `pip install -e ".[dev]"`
- Docker Desktop (for headless `px4io/px4-sitl:v1.18.0` SIH simulator & single-stage non-root `python:3.12-slim` SkyCrew Core container)
- `.env` file (git-ignored; optional in Docker Compose via `required: false`) containing:
  - `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-2.5-flash`) — not required for zero-LLM `/missions/grid`, `/missions/corridor`, or `/missions/{id}/export/*`
  - Optional vision backend: `VISION_BACKEND` (`gemini` or `aerial_vlm`), `AERIAL_VLM_URL` (e.g. `http://127.0.0.1:8001`, calls `POST /v1/triage`), `AERIAL_VLM_API_KEY`, `AERIAL_VLM_TIMEOUT_S` (default `60`)
  - SOP & mission memory backend: `SOP_STORE_BACKEND` (`local` default for zero-latency offline SQLite FTS5 over `knowledge/sops/SOP-*.md`, or `pinecone` for cloud Pinecone)
    - When `SOP_STORE_BACKEND=local` (default): no `PINECONE_API_KEY` needed (persists to `SKYCREW_LOCAL_SOP_DB`, default `data/local_sops.db`)
    - When `SOP_STORE_BACKEND=pinecone`: `PINECONE_API_KEY`, `PINECONE_INDEX=skycrew-sops`
  - Optional LangSmith tracing (opt-in): set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` + `LANGSMITH_ENDPOINT` (`https://apac.api.smith.langchain.com` for APAC, `https://eu.api.smith.langchain.com` for EU, or default US) + `LANGSMITH_PROJECT`
  - `SKYCREW_API_KEY` (required by FastAPI auth and Docker Compose; fails fast if omitted)
  - `SKYCREW_DB_PATH` (optional SQLite persistence file path for sites, missions, HITL checkpoints, and audit ledger; defaults to temp dir locally or `/app/data/flight_logs/skycrew.db` in Compose)
  - `MAVSDK_ADDRESS` (`udpout://px4:14580` inside Docker Compose)

> **Never** print, echo, or commit `.env` values. SkyCrew uses fail-fast validation (`src/skycrew/config.py`) with zero silent fallbacks. SkyCrew runs against PX4 SITL simulation only, not physical aircraft.

---

## 2. Start & Stop Locally (Docker Compose)

```powershell
# Ensure SKYCREW_API_KEY is set in .env or shell environment (Compose fails fast if unset)
docker compose up -d --build

# Optional: also start the local AerialVLM triage service on :8001
docker compose --profile vlm up -d

# Check root service descriptor, health & memory (< 4 GB total)
Invoke-RestMethod http://127.0.0.1:8000/
Invoke-RestMethod http://127.0.0.1:8000/health
docker stats --no-stream skycrew-px4 skycrew-app

# Stop cleanly
docker compose down
```

---

## 3. Running End-to-End Missions (CLI & API)

### CLI
Start PX4 first (`docker compose up -d px4`), then:

```powershell
# Interactive HITL approval prompt (--image and --sim-obstacle are optional)
docker compose run --rm skycrew `
  skycrew mission "Inspect north yard at 85m altitude" `
  --sim-obstacle `
  --image /app/data/visdrone/VisDrone2019-DET-val/images/<IMAGE>.jpg
```

Pass `--decision approve` or `--decision reject` for non-interactive runs.
- **Safety `BLOCKED`:** missions > 120m AGL, inside NFZs, outside boundary (including concave geofence leg exits), < 30% battery, or > 12 m/s wind abort immediately before HITL and never arm PX4. Fresh telemetry is re-checked before `arm()` after any HITL wait.
- **4D DAA Maneuvers, Rejoin & Resume:** converging obstacles evaluated via `dynamic-envelope` with live ENU velocity/heading, wind, temperature, and landing pads command `goto_location()` for `LATERAL_DETOUR_*`, `VERTICAL_CLIMB`, `ALTITUDE_STEP_DOWN`, and `DIVERT_ALTERNATE_PAD`, reserving `hold()` for `HOLD_YIELD`. Once `env.status != "AVOIDING"` (`CLEAR` or `TRACKING`), the executor verifies `compute_rejoin_leg()` before calling `start_mission()` (`DAA_RESUMED`), or triggers `AUTO_RTH_TRIGGERED` if rejoin is unsafe.
- **Dock-to-Dock Relay & Auto-RTH:** dock-to-dock relays fly to `landing_target` via `goto_location()`, wait for arrival within acceptance radius, then call `land()` and verify `ON_GROUND` + disarmed (`FAILED` on timeout, never silently `COMPLETED`). Mid-flight link loss, battery below threshold, or operator abort triggers `return_to_launch()`.

### Key API Endpoints (all require `X-API-Key` except `GET /` and `GET /health`)
- `GET /` — public JSON service descriptor (`skycrew-core`)
- `GET /health` — public health & RSS memory probe
- `GET /auth/check` — verify API key
- `POST /sops/query` — grounded SOP Q&A (uses `SOP_STORE_BACKEND=local` SQLite FTS5 by default, or `pinecone`)
- `GET /sites`, `POST /sites`, `POST /sites/{site_id}/activate`, `POST /sites/{site_id}/nfz`, `DELETE /sites/{site_id}/nfz/{nfz_name}` — site presets & dynamic NFZ management
- `POST /missions/plan-and-check` — plan & check against specified or active site airspace (honoring site `max_route_m`, `max_waypoints`, and real NFZs)
- `POST /missions/grid` — zero-LLM deterministic lawnmower thermal grid planner with optional `split_by_battery`, persisted for immediate export
- `POST /missions/corridor` — zero-LLM deterministic linear corridor planner (single or dual pass) with optional `split_by_battery`, persisted for immediate export
- `POST /missions` — start async mission (`mission_id` strictly validated against `^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$`, duplicate IDs checked in SQLite -> `409`, optional `sim_obstacle: true`, `image_base64` capped at 15 MiB -> `413`)
- `GET /missions`, `GET /missions/{mission_id}` — list and inspect missions (persisted in SQLite)
- `POST /missions/{mission_id}/decision` — approve or reject a paused HITL mission (persisted in SQLite across restarts; PX4 reconnects fresh on approval)
- `POST /missions/{mission_id}/abort` — trigger mid-flight operator abort via per-mission `threading.Event` (`AUTO_RTH_TRIGGERED`)
- `GET /missions/{mission_id}/export/{fmt}` — export to `kmz` / `wpml` (DJI WPML 1.0.2 `.kmz`), `qgc` (`.plan`), `wpl` (`QGC WPL 110`), `geojson`, or `ros2` (`nav_msgs/msg/Path`)
- `GET /audit/ledger`, `GET /audit/verify` — inspect and cryptographically verify the SHA-256 hash-chained SQLite audit ledger (`UNIQUE(prev_hash)` + `BEGIN IMMEDIATE`)

---

## 4. Running Tests, Evals & Load Test

```powershell
# Lint, format check & unit/integration test suite (119 tests, 0 Ruff errors)
ruff check src tests
ruff format --check src tests
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python -m pytest tests/skycrew -v

# Evals & bounded load test
.\.venv\Scripts\python eval/rag_eval.py --run-eval --delay-s 2.5
.\.venv\Scripts\python eval/vlm_bench.py --delay-s 4.0   # supports VISION_BACKEND=gemini or aerial_vlm
.\.venv\Scripts\python eval/load_test.py --base-url http://127.0.0.1:8000 --api-key <YOUR_SKYCREW_API_KEY> --sop-requests 30
```

---

## 5. Common Failures & Triage (see `docs/problems.md` for full log)

| Symptom | Cause | Action |
| :--- | :--- | :--- |
| `SkyCrewConfigError` on startup | Missing key in `.env` / Secrets Manager or invalid `SOP_STORE_BACKEND` | Populate required env var (default `SOP_STORE_BACKEND=local` needs no Pinecone key, and LangSmith is opt-in); never bypass validation |
| LangSmith `403 Forbidden` | Key region mismatches `LANGSMITH_ENDPOINT` | Set `LANGSMITH_ENDPOINT` to APAC/EU/US matching the token |
| `MavsdkFlightError: Timed out` | PX4 container not healthy or missing `-d` / `eth0` | Verify `px4` healthcheck is healthy and `entrypoint: ["/opt/px4/bin/px4"]` |
| `401 Unauthorized` on API routes | Missing or mismatched `X-API-Key` header | Pass `X-API-Key: $SKYCREW_API_KEY` |
| `422 Unprocessable Entity` on `POST /missions` | Invalid `mission_id` characters or length | Use `^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$` |
| `413` on `POST /missions` | Decoded `image_base64` exceeds 15 MiB | Resize/compress image before upload |
| `audit/verify` returns `valid: false` | Tampering or corruption in SQLite `audit_ledger` | Inspect `broken_seq`, isolate DB snapshot, restore verified backup |
| Gemini `429 RESOURCE_EXHAUSTED` | Free-tier RPM/RPD limit hit | Keep `--delay-s` >= 2.5s; resume from JSONL checkpoint |
| `504 Gateway Timeout` on AWS HTTPS `/sops/query` | API Gateway HTTP API hard **30s** integration timeout exceeded | Keep `SOP_STORE_BACKEND=local` to eliminate cross-region Pinecone hops; use async `POST /missions` + polling |

---

## 6. AWS Rollback Checklist
1. Revert ECS Fargate task definition / service to previous immutable ECR image tag in Terraform (`infra/aws/`).
2. Rotate compromised secrets in AWS Secrets Manager (`skycrew/prod/secrets`).
3. Check CloudWatch logs (`/ecs/skycrew` and `/aws/apigateway/skycrew-http-api`) + `/` + `/health` + `/metrics` + `/audit/verify` (`X-API-Key` required on `/metrics` and `/audit/verify`).
4. Remember **30s hard timeout** on the public API Gateway HTTP API (`*.execute-api.ap-south-1.amazonaws.com`); internal ALB (`internal = true`) is only reachable through the VPC Link. Note that `/tmp/skycrew_state.db` is ephemeral on Fargate unless backed by an EFS mount.
