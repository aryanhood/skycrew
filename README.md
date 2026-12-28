# SkyCrew Core

**Headless Autonomous Flight, Deterministic Safety & PX4 SITL Core Engine** powering the companion `aryanhood/skycrew-ai` platform *(private repository)*.

SkyCrew Core plans a drone mission from a plain-English request (or zero-LLM thermal grid/corridor geometry), checks it against deterministic safety rules, pauses for human approval on high-risk flights with SQLite-persisted HITL checkpoints, executes in PX4 SITL with real 4D Detect-and-Avoid (DAA) maneuvers and automatic Return-to-Launch (RTH), and optionally inspects aerial imagery via Gemini or an external `aerial-vlm` `/v1/triage` service.

> **Note on companion UI:** The interactive satellite map operator console (`aryanhood/skycrew-ai`) is currently a **private** repository. This public repository is the headless Python SDK, FastAPI service (`GET /` returns a JSON service descriptor; Swagger docs at `/docs`), CLI, and PX4 SITL flight engine.

[![CI](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml/badge.svg?branch=main)](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml)

![SkyCrew mission demo](docs/demo.gif)

## Honest Scope Disclosures

1. **Simulation & synthetic SOP corpus:** SkyCrew flies on the headless PX4 SITL simulator (`px4io/px4-sitl:v1.18.0`), **not** on a physical aircraft. The 65 SOP documents (`knowledge/sops/`) and 100 RAG evaluation queries are synthetic; simulated DAA obstacles injected with `--sim-obstacle` / `sim_obstacle=true` are explicitly labelled `simulated`.
2. **RAG evaluation scope:** The 96.0% Pinecone + Gemini SOP QA score is **a pipeline sanity check on AI-written questions, likely optimistic** — not a measure of real-world regulatory accuracy. All 4 misses (`Q-004`, `Q-013`, `Q-024`, `Q-031`) are preserved as misses without post-hoc tuning.
3. **VLM & camera simulation:** PX4 SIH has no simulated camera; the Perception Agent inspects a stored VisDrone2019-DET-val image (CC BY-NC-SA 3.0). Only 36 images were benchmarked; `"darker"` frames are brightness-sorted rather than true nighttime (and Gemini often labels darker frames `"bright"`), outputs vary across runs, dense crowds are systematically under-counted, and deterministic Safety **never** depends on the VLM.
4. **PX4 SIH battery & LangSmith proofs:** PX4 SIH simulated battery drains unrealistically fast, so the `--min-battery-rth 80` Auto-RTH run is explicitly labelled **threshold-triggered on simulated battery**, separate from the real mid-flight **operator-abort RTH** test (`POST /missions/{id}/abort` / `--operator-abort-after-s`). LangSmith traces are shown via screenshots only — raw LangSmith URLs and API keys are never pasted into this repo.

## Architecture & Capabilities

- **4-Agent LangGraph Orchestration (`src/skycrew/graph.py`):**
  1. **Planner Agent (`agents/planner.py`):** Enforces `search_sops` before `propose_mission_plan`, validates `sop_citations` strictly against retrieved SOP IDs, bounds waypoint count (`1 <= len(waypoints) <= 20`), recalls past mission memory, and proposes structured waypoints.
  2. **Deterministic Safety Gate (`agents/safety.py`):** Pure Python verification of altitude ceiling (`<= 120 m`), operational boundary (including concave geofence boundary-leg exit checks), No-Fly Zones (including segment-polygon crossings and dock-to-dock `landing_target` relay legs), battery floor, wind limit, GPS fix, telemetry link, and per-site low-risk envelopes (`max_route_m`, `max_waypoints`) — cannot be overridden by prompts. Re-verified on fresh pre-arm telemetry right before `arm()`.
  3. **Persistent HITL Approval (`interrupt()` + SQLite):** High-risk missions (`>= 80 m` AGL or low battery margin) close the PX4 client before pausing at `AWAITING_APPROVAL`, persist resume state to SQLite (`hitl_checkpoints`), and reconnect fresh to PX4 when an operator approves via `POST /missions/{id}/decision` (even across API restarts).
  4. **Executor Agent + 4D DAA + Dock-to-Dock Relay (`agents/executor.py`, `sim/mavsdk_client.py`):** Flies via MAVSDK (`goto_location`, `land()`, `upload_mission(..., capture_photos=True)`, wind override) with dynamic `estimate_mission_timeout_s`, ENU velocity/heading estimation, pinned `dynamic-envelope` (`drone-agent@044c7cc`) 4D CPA/TTC maneuvers (`LATERAL_DETOUR_*`, `VERTICAL_CLIMB`, `ALTITUDE_STEP_DOWN`, `DIVERT_ALTERNATE_PAD` via `goto_location()`, `HOLD_YIELD` via `hold()`), `compute_rejoin_leg()` verification on resume (`CLEAR` or `TRACKING`), dock-to-dock relay arrival + `land()`, landing-timeout failure enforcement, and `completed_waypoint_idx` checkpointing. Concise post-flight mission memory is persisted for all terminal flights (including image-less and `AUTO_RTH_TRIGGERED` / DAA flights).
  5. **Pluggable Perception (`agents/perception.py`):** Inspects aerial imagery via Google Gemini (`VISION_BACKEND=gemini`, default `gemini-2.5-flash`) or an external `aerial-vlm` HTTP service (`VISION_BACKEND=aerial_vlm`, `AERIAL_VLM_URL` default port `:8001`, calls `POST /v1/triage` with `zone_type`, configurable timeout default `60s`, bounded `503`/timeout retry/backoff, and clean `422` -> `valid_json=False` handling).
- **Deterministic Zero-LLM Mission Geometry Planners (`src/skycrew/planning/grid.py`, `api.py`):**
  - `POST /missions/grid` (`generate_grid_mission`): rotated ENU polygon-clipped boustrophedon (lawnmower) thermal grid planner with IEC TS 62446-3 GSD estimation (`<= 3.0 cm/px` at 25 m AGL).
  - `POST /missions/corridor` (`generate_corridor_mission`): single- and dual-pass linear corridor inspection planner for fences, pipelines, and transmission lines.
  - `split_mission_by_battery`: partitions multi-km surveys into safe single-battery legs (raising `ValueError` if any single waypoint round-trip exceeds `usable_range_m`) and persists plans so `GET /missions/{id}/export/kmz` works with **zero LLM keys**.
- **Offline-First SOP & Mission Memory Store (`SOP_STORE_BACKEND=local|pinecone`):**
  - `SOP_STORE_BACKEND=local` **(default, `src/skycrew/rag/local_store.py`)**: stdlib-only SQLite FTS5 / BM25 store over the 65 local `knowledge/sops/SOP-*.md` files + persistent local SQLite mission memory (`SKYCREW_LOCAL_SOP_DB`, default `data/local_sops.db`), shared across Planner, Perception, and RAG QA. Zero network latency (~0.15 ms/query) and no `PINECONE_API_KEY` required.
  - `SOP_STORE_BACKEND=pinecone` (`src/skycrew/rag/pinecone_store.py`): opt-in Pinecone Serverless vector index (`skycrew-sops`, 768-dim Gemini embeddings) for shared cloud archives.
  - **Opt-in LangSmith Tracing:** disabled by default so local/CI runs never crash without `LANGSMITH_API_KEY`; enable via `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY`.
- **Headless FastAPI Core Service (`src/skycrew/api.py`):** Public `GET /` and `GET /health`; every operational route requires `X-API-Key`. Includes narrowed `px4_lock` (never held during Planner LLM or Perception VLM), SQLite duplicate `mission_id` checks, terminal-mission memory eviction, `POST /missions/{id}/abort` wired to a per-mission `threading.Event`, 15 MiB upload cap (`413`), and lifespan cleanup.
- **SQLite Persistence & Tamper-Evident Audit Ledger (`src/skycrew/storage.py`):** Persists sites, missions, HITL checkpoints, and a SHA-256 hash-chained audit ledger (`PRAGMA busy_timeout=5000`, `BEGIN IMMEDIATE`, `UNIQUE(prev_hash)`, `GET /audit/ledger`, `GET /audit/verify`).
- **Unified Industrial Site Presets & Standards Exporters (`src/skycrew/sites/`, `exporters.py`):** 5 built-in presets (`px4_sitl_yard`, `rotterdam_refinery`, `bhadla_solar_rajasthan`, `mojave_solar`, `singapore_port`) with DiaB docks, RALP pads, dynamic NFZs, and `GET /missions/{id}/export/{fmt}` for DJI WPML 1.0.2 `.kmz` (`kmz`/`wpml`), QGroundControl `.plan` (`qgc`), MAVLink `QGC WPL 110` (`wpl`), RFC 7946 GeoJSON (`geojson`), and ROS 2 `nav_msgs/msg/Path` (`ros2`).

## Measured Results

| Check | Measured Result |
|---|---|
| Unit & integration test suite (`pytest tests/skycrew -v`) | **119 of 119 pass**, **0 Ruff lint/format errors** |
| Local SQLite FTS5 SOP store (`SOP_STORE_BACKEND=local`, default, 90 answerable queries) | **98.9% Recall@5** (89/90), **96.7% Recall@1** (87/90), **~0.15 ms/query**, zero network |
| Cloud Pinecone + Gemini SOP QA (100 synthetic test queries) | 96.0% correct, 100% Recall@5 *(pipeline sanity check on AI-written questions, likely optimistic; 4 misses preserved)* |
| Vision benchmark (36 VisDrone2019-DET-val images, Gemini) | 36 of 36 valid JSON answers, 94.92% presence recall *(sparse MAE 1.44–1.89; dense scenes under-counted)* |
| Simulator flights (PX4 SITL) | 30.15 m flight locally, 85.28 m flight on AWS ECS Fargate, 200 m request blocked before arming; threshold-triggered simulated-battery RTH + real operator-abort RTH |
| Container memory in Docker | 115.9 MiB combined (`skycrew-app` + `skycrew-px4`) |
| AWS health check load test | 50 of 50 requests answered (`200 OK`) |

## Quick Start (3 Steps)

1. Install from `pyproject.toml` and configure credentials (offline-first defaults: `SOP_STORE_BACKEND=local`, opt-in LangSmith):
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"
   cp .env.example .env
   ```
   Set `SKYCREW_API_KEY` (required by FastAPI & Docker Compose) and `GEMINI_API_KEY` (required for LLM planning/SOP QA; optional for zero-LLM `/missions/grid`, `/missions/corridor`, and KMZ export). Optionally enable Pinecone (`SOP_STORE_BACKEND=pinecone` + `PINECONE_API_KEY`), LangSmith (`LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY`), or AerialVLM (`VISION_BACKEND=aerial_vlm` + `AERIAL_VLM_URL=http://127.0.0.1:8001`).
2. Start PX4 SITL and the headless SkyCrew Core API (single-stage non-root `python:3.12-slim` container):
   ```bash
   docker compose up -d --build
   # Optional: include the local AerialVLM triage service on :8001
   # docker compose --profile vlm up -d
   ```
   Inspect the JSON service descriptor at `http://127.0.0.1:8000/` and OpenAPI docs at `http://127.0.0.1:8000/docs`.
3. Run a mission via CLI (optional `--image` and `--sim-obstacle` flags):
   ```bash
   skycrew mission "Fly a 1-waypoint inspection 30m north at 85m altitude and return home." --sim-obstacle
   ```
   Or trigger via the demo script:
   ```bash
   python scripts/live_demo.py http://127.0.0.1:8000 "Fly a 1-waypoint inspection 30m north at 85m altitude and return home."
   ```

## Screenshots

LangSmith trace of one mission *(screenshot only; no raw trace URLs or keys)*:
![LangSmith trace](docs/screenshots/langsmith-trace.png)

SkyCrew and PX4 running on AWS ECS Fargate:
![ECS running containers](docs/screenshots/ecs-running.png)

Logs from both containers in CloudWatch:
![CloudWatch logs](docs/screenshots/cloudwatch-logs.png)

## Licenses

Code: [MIT](LICENSE). Optional VisDrone2019-DET images (not stored in this repo): CC BY-NC-SA 3.0, non-commercial use only.

## Built With

Python 3.12, LangGraph, Gemini (`google-genai`), SQLite FTS5 / BM25, Pinecone, LangSmith, `dynamic-envelope` 4D DAA, MAVSDK, PX4 SITL, FastAPI, SQLite, Docker, Terraform, AWS ECS Fargate.
