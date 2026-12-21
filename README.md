# SkyCrew

SkyCrew plans a drone mission from a plain English request, checks it against deterministic safety rules, pauses for human approval on high-risk flights, executes in PX4 SITL with a 4D Detect-and-Avoid (DAA) loop and automatic Return-to-Launch (RTH), and optionally inspects aerial imagery via Gemini or an external `aerial-vlm` service.

[![CI](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml/badge.svg?branch=main)](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml)

![SkyCrew mission demo](docs/demo.gif)

> **Honest scope disclosure:** SkyCrew flies on the headless PX4 SITL simulator (`px4io/px4-sitl:v1.18.0`), **not** on a physical aircraft. The 65 SOP documents (`knowledge/sops/`) and 100 RAG evaluation queries are synthetic; simulated DAA obstacles injected with `--sim-obstacle` / `sim_obstacle=true` are explicitly labelled `simulated`.

## Architecture & Capabilities

- **4-Agent LangGraph Orchestration (`src/skycrew/graph.py`):**
  1. **Planner Agent (`agents/planner.py`):** Retrieves grounded procedures from 65 synthetic SOPs stored in Pinecone (`sops_airspace`) and past verified runs (`mission_memory`), then proposes structured waypoints.
  2. **Deterministic Safety Gate (`agents/safety.py`):** Pure Python verification of altitude ceiling (`<= 120 m`), operational boundary, No-Fly Zones (including segment-polygon crossings), battery floor, wind limit, GPS fix, and telemetry link — cannot be overridden by prompts.
  3. **HITL Approval (`interrupt()`):** High-risk missions (`> 80 m` AGL or low battery margin) pause in LangGraph with `MemorySaver` until an operator explicitly approves or rejects via CLI or API/UI.
  4. **Executor Agent + 4D DAA (`agents/executor.py`, `sim/mavsdk_client.py`):** Flies via MAVSDK with ENU velocity/heading estimation and pinned `dynamic-envelope` 4D CPA/TTC avoidance (`DAA_HOLD` -> `DAA_RESUMED` via `start_mission()` when clear, or `AUTO_RTH_TRIGGERED` on unsafe avoidance, hold failure, low battery, link loss, or operator abort).
  5. **Pluggable Perception (`agents/perception.py`):** Inspects aerial imagery via Google Gemini (`VISION_BACKEND=gemini`, default `gemini-2.5-flash`) or an external `aerial-vlm` HTTP service (`VISION_BACKEND=aerial_vlm`, `AERIAL_VLM_URL`, optional `AERIAL_VLM_API_KEY`) with strict Pydantic validation and zero silent JSON-repair retries.
- **Mission Control Web UI (`frontend/`):** React 19 + TypeScript + Vite single-page dashboard served at `/` from FastAPI (`GET /health`, `/`, and `/assets/*` are public; all operational API routes require `X-API-Key`).
- **SQLite Persistence & Tamper-Evident Audit Ledger (`src/skycrew/storage.py`):** Persists sites, missions, and a SHA-256 hash-chained audit ledger (`GET /audit/ledger`, `GET /audit/verify`).
- **Site Presets & Dynamic NFZ Management (`src/skycrew/sites/`):** 4 built-in presets (`px4_sitl_yard`, `rotterdam_refinery`, `mojave_solar`, `singapore_port`) with runtime activation and NFZ add/delete endpoints (`/sites`, `/sites/{id}/activate`, `/sites/{id}/nfz`).
- **Standards Exporters (`src/skycrew/exporters.py`):** Export any mission via `GET /missions/{id}/export/{fmt}` to QGroundControl `.plan` (`qgc`), MAVLink `QGC WPL 110` (`wpl`), RFC 7946 GeoJSON (`geojson`), or ROS 2 `nav_msgs/msg/Path` (`ros2`).
- **Security Hardening (`src/skycrew/api.py`):** Regex-validated `mission_id` (`^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$`) with path-traversal containment, 15 MiB image upload cap (HTTP `413`), thread-safe lazy singletons, and FastAPI lifespan shutdown cleanup of open flight clients.

## Measured Results

| Check | Measured Result |
|---|---|
| Unit & integration test suite | **78 of 78 pass**, **0 Ruff lint errors** |
| Mission Control Web UI build | React 19 + TypeScript + Vite (`tsc -b && vite build`) passes cleanly |
| Safety procedure search (100 synthetic test queries) | 96.0% correct, right document in top 5 (100% recall@5) |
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
   Populate `GEMINI_API_KEY`, `PINECONE_API_KEY`, `LANGSMITH_API_KEY`, and `SKYCREW_API_KEY` in `.env` (and optionally `VISION_BACKEND=aerial_vlm`, `AERIAL_VLM_URL`, `AERIAL_VLM_API_KEY`, `SKYCREW_DB_PATH`).
2. Start PX4 SITL and SkyCrew (builds the React UI + hardened non-root Python container):
   ```bash
   docker compose up -d --build
   ```
   Open the Mission Control Web UI at `http://127.0.0.1:8000/`.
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

Python 3.12, LangGraph, Gemini (`google-genai`), Pinecone, LangSmith, `dynamic-envelope` 4D DAA, MAVSDK, PX4 SITL, FastAPI, SQLite, React 19, TypeScript, Vite, Docker, Terraform, AWS ECS Fargate.
