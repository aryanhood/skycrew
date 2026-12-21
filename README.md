# SkyCrew Core

**Headless Autonomous Flight, Deterministic Safety & PX4 SITL Core Engine** powering the unified [`aryanhood/skycrew-ai`](https://github.com/aryanhood/skycrew-ai) platform.

SkyCrew Core plans a drone mission from a plain-English request, checks it against deterministic safety rules, pauses for human approval on high-risk flights, executes in PX4 SITL with a 4D Detect-and-Avoid (DAA) loop and automatic Return-to-Launch (RTH), and optionally inspects aerial imagery via Gemini or an external `aerial-vlm` service.

> **Looking for the satellite map operator UI?** Use the flagship web console at [`aryanhood/skycrew-ai`](https://github.com/aryanhood/skycrew-ai). This repository is the headless Python SDK, FastAPI service (`GET /` returns a JSON service descriptor; Swagger docs at `/docs`), CLI, and PX4 SITL flight engine.

[![CI](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml/badge.svg?branch=main)](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml)

![SkyCrew mission demo](docs/demo.gif)

> **Honest scope disclosure:** SkyCrew flies on the headless PX4 SITL simulator (`px4io/px4-sitl:v1.18.0`), **not** on a physical aircraft. The 65 SOP documents (`knowledge/sops/`) and 100 RAG evaluation queries are synthetic; simulated DAA obstacles injected with `--sim-obstacle` / `sim_obstacle=true` are explicitly labelled `simulated`.

## Architecture & Capabilities

- **4-Agent LangGraph Orchestration (`src/skycrew/graph.py`):**
  1. **Planner Agent (`agents/planner.py`):** Retrieves grounded procedures from 65 synthetic SOPs (`sops_airspace`) and past verified runs (`mission_memory`), then proposes structured waypoints.
  2. **Deterministic Safety Gate (`agents/safety.py`):** Pure Python verification of altitude ceiling (`<= 120 m`), operational boundary, No-Fly Zones (including segment-polygon crossings and dock-to-dock `landing_target` relay legs), battery floor, wind limit, GPS fix, telemetry link, and configurable per-site low-risk route/waypoint envelopes (`max_low_risk_route_m`, `max_low_risk_waypoints`) — cannot be overridden by prompts.
  3. **HITL Approval (`interrupt()`):** High-risk missions (`> 80 m` AGL or low battery margin) pause in LangGraph with `MemorySaver` until an operator explicitly approves or rejects via CLI or API.
  4. **Executor Agent + 4D DAA + Dock-to-Dock Relay (`agents/executor.py`, `sim/mavsdk_client.py`):** Flies via MAVSDK (`goto_location`, `upload_mission(..., capture_photos=True)` with `CameraAction.TAKE_PHOTO`, configurable anemometer/METAR `wind_mps` override) with dynamic `estimate_mission_timeout_s`, ENU velocity/heading estimation, pinned `dynamic-envelope` (`drone-agent@2011e4d`) 4D CPA/TTC avoidance (`DAA_HOLD` -> `DAA_RESUMED` via `start_mission()` when clear, or `AUTO_RTH_TRIGGERED`), dock-to-dock relay landing (`landing_target`), and `completed_waypoint_idx` checkpointing for multi-battery resume.
  5. **Pluggable Perception (`agents/perception.py`):** Inspects aerial imagery via Google Gemini (`VISION_BACKEND=gemini`, default `gemini-2.5-flash`) or an external `aerial-vlm` HTTP service (`VISION_BACKEND=aerial_vlm`, `AERIAL_VLM_URL`, optional `AERIAL_VLM_API_KEY`) with strict Pydantic validation and zero silent JSON-repair retries.
- **Deterministic Zero-LLM Mission Geometry Planners (`src/skycrew/planning/grid.py`):**
  - `generate_grid_mission`: rotated ENU polygon-clipped boustrophedon (lawnmower) thermal grid planner with IEC TS 62446-3 GSD estimation (`<= 3.0 cm/px` at 25 m AGL), distance, flight-time, and photo-count calculation.
  - `generate_corridor_mission`: single- and dual-pass linear corridor inspection planner for fences, pipelines, and transmission lines.
  - `split_mission_by_battery`: partitions utility-scale multi-km surveys into safe single-battery legs with RTH or dock-to-dock relay targets so missions resume cleanly at `completed_waypoint_idx + 1`.
- **Dual SOP & Mission Memory Store (`SOP_STORE_BACKEND=local|pinecone`):**
  - `SOP_STORE_BACKEND=local` (`src/skycrew/rag/local_store.py`): stdlib-only SQLite FTS5 / BM25 store over the 65 local `knowledge/sops/SOP-*.md` files + local SQLite/in-memory mission memory. Zero network latency (~0.15 ms/query) and no `PINECONE_API_KEY` required.
  - `SOP_STORE_BACKEND=pinecone` (default, `src/skycrew/rag/pinecone_store.py`): Pinecone Serverless vector index (`skycrew-sops`, 768-dim Gemini embeddings) for large multi-year fleet archives and shared cloud mission memory.
- **Headless FastAPI Core Service (`src/skycrew/api.py`):** Public JSON service descriptor at `GET /` and `GET /health`; every operational route requires `X-API-Key`. Includes regex-validated `mission_id` (`^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$`), 15 MiB upload cap (HTTP `413`), thread-safe lazy singletons, and lifespan shutdown cleanup of open flight clients.
- **SQLite Persistence & Tamper-Evident Audit Ledger (`src/skycrew/storage.py`):** Persists sites, missions, and a SHA-256 hash-chained audit ledger (`GET /audit/ledger`, `GET /audit/verify`).
- **Unified Industrial Site Presets & Dynamic NFZ Management (`src/skycrew/sites/`):** 5 built-in presets (`px4_sitl_yard`, `rotterdam_refinery`, `bhadla_solar_rajasthan` 2.4 km x 2.4 km DGCA DigitalSky YELLOW utility solar park, `mojave_solar`, `singapore_port`) with 3 surveyed DiaB docks, RALP pads, regulatory metadata, named assets, and runtime activation / NFZ add-delete endpoints (`/sites`, `/sites/{id}/activate`, `/sites/{id}/nfz`).
- **Standards Exporters (`src/skycrew/exporters.py`):** Export any mission via `GET /missions/{id}/export/{fmt}` to DJI WPML 1.0.2 `.kmz` (`kmz` / `wpml` with `wpmz/template.kml` & `wpmz/waylines.wpml`), QGroundControl `.plan` (`qgc`), MAVLink `QGC WPL 110` (`wpl`), RFC 7946 GeoJSON (`geojson`), or ROS 2 `nav_msgs/msg/Path` (`ros2`).

## Measured Results

| Check | Measured Result |
|---|---|
| Unit & integration test suite (`pytest tests/skycrew -v`) | **93 of 93 pass**, **0 Ruff lint errors** |
| Local SQLite FTS5 SOP store (`SOP_STORE_BACKEND=local`, 90 answerable queries) | **98.9% Recall@5** (89/90), **96.7% Recall@1** (87/90), **~0.15 ms/query**, zero network |
| Cloud Pinecone + Gemini SOP QA (100 synthetic test queries) | 96.0% correct, 100% Recall@5 |
| Vision benchmark (36 VisDrone2019-DET-val images, Gemini) | 36 of 36 valid JSON answers, 94.92% presence recall |
| Simulator flights (PX4 SITL) | 30.15 m flight locally, 85.28 m flight on AWS ECS Fargate, 200 m request blocked before arming |
| Container memory in Docker | 115.9 MiB combined (`skycrew-app` + `skycrew-px4`) |
| AWS health check load test | 50 of 50 requests answered (`200 OK`) |

## Quick Start (3 Steps)

1. Install and configure credentials (fail-fast — no silent fallbacks):
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements-skycrew.txt
   cp .env.example .env
   ```
   Populate `GEMINI_API_KEY`, `LANGSMITH_API_KEY`, and `SKYCREW_API_KEY` in `.env`. Set `SOP_STORE_BACKEND=local` for zero-latency offline SQLite FTS5 SOP search, or keep `SOP_STORE_BACKEND=pinecone` (default) and provide `PINECONE_API_KEY`. Optionally set `VISION_BACKEND=aerial_vlm`, `AERIAL_VLM_URL`, `AERIAL_VLM_API_KEY`, and `SKYCREW_DB_PATH`.
2. Start PX4 SITL and the headless SkyCrew Core API (single-stage non-root `python:3.12-slim` container):
   ```bash
   docker compose up -d --build
   ```
   Inspect the JSON service descriptor at `http://127.0.0.1:8000/` and OpenAPI docs at `http://127.0.0.1:8000/docs`.
3. Run a mission via CLI (optional `--image` and `--sim-obstacle` flags):
   ```bash
   pip install --no-deps .
   skycrew mission "Fly a 1-waypoint inspection 30m north at 85m altitude and return home." --sim-obstacle
   ```
   Or trigger via the demo script:
   ```bash
   python scripts/live_demo.py http://127.0.0.1:8000 "Fly a 1-waypoint inspection 30m north at 85m altitude and return home."
   ```

## Screenshots

LangSmith trace of one mission:
![LangSmith trace](docs/screenshots/langsmith-trace.png)

SkyCrew and PX4 running on AWS ECS Fargate:
![ECS running containers](docs/screenshots/ecs-running.png)

Logs from both containers in CloudWatch:
![CloudWatch logs](docs/screenshots/cloudwatch-logs.png)

## Licenses

Code: [MIT](LICENSE). Optional VisDrone2019-DET images (not stored in this repo): CC BY-NC-SA 3.0, non-commercial use only.

## Built With

Python 3.12, LangGraph, Gemini (`google-genai`), SQLite FTS5 / BM25, Pinecone, LangSmith, `dynamic-envelope` 4D DAA, MAVSDK, PX4 SITL, FastAPI, SQLite, Docker, Terraform, AWS ECS Fargate.
