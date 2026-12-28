# SkyCrew Core

[![CI](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml/badge.svg?branch=main)](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Headless autonomous drone flight engine for PX4 SITL. SkyCrew plans missions from plain English (or deterministic grid/corridor geometry), verifies them against pure-Python safety rules, pauses for human approval on high-risk flights, executes with 4D obstacle avoidance and auto-RTH, and optionally triages aerial imagery.

*This is the public Python SDK, FastAPI service (`/docs`), and CLI engine powering the companion satellite console (`aryanhood/skycrew-ai`, private).*

---

## Measured Results

| Check | Result |
|---|---|
| Test suite (`pytest tests/skycrew -v`) | **119 / 119 passed**, 0 Ruff lint or format errors |
| Local SOP search (`SQLite FTS5`, default) | **98.9% Recall@5** (89/90), **~0.15 ms/query**, offline |
| Cloud SOP QA (`Pinecone + Gemini`, 100 synthetic queries) | **96.0%** accurate, 100% Recall@5 |
| Aerial vision (`36` VisDrone frames, Gemini) | **36 / 36** valid JSON, 94.9% presence recall |
| PX4 SITL flights | **30.15 m** local, **85.28 m** on AWS ECS Fargate, 200 m blocked before arming |
| Docker footprint & load check | **115.9 MiB** combined (`app` + `px4`), 50 / 50 `/health` OK |

---

## Live Demo

![SkyCrew PX4 SITL mission demo](docs/demo.gif)

---

## Quick Start

```bash
# 1. Install and configure (offline-first: SQLite FTS5 SOPs, opt-in LangSmith)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # set SKYCREW_API_KEY (and GEMINI_API_KEY for LLM planning)

# 2. Start headless API (:8000) + PX4 SITL
docker compose up -d --build
# Optional local AerialVLM triage (:8001): docker compose --profile vlm up -d

# 3. Run a mission
docker compose exec skycrew skycrew mission "Fly a 1-waypoint inspection 30m north at 85m altitude and return home." --sim-obstacle
```

Swagger UI is available at `http://127.0.0.1:8000/docs`.

---

## Architecture & Capabilities

```mermaid
flowchart LR
  Req["Plain English / Grid"] --> Planner["Planner Agent"]
  Planner --> Safety["Deterministic Safety"]
  Safety -->|Blocked| Stop["Never Arms"]
  Safety -->|High Risk| HITL["SQLite HITL Pause"]
  Safety -->|Low Risk| Exec["Executor + 4D DAA"]
  HITL -->|Approved| Exec
  Exec --> Perc["Perception (Optional)"]
```

### LangGraph Pipeline (`src/skycrew/graph.py`)

| Stage | Module | Role |
|---|---|---|
| **Planner** | `agents/planner.py` | Searches 65 SOPs + past mission memory, cites only retrieved SOP IDs, and proposes bounded waypoints (`1–20`). |
| **Safety Gate** | `agents/safety.py` | Pure-Python checks (altitude `<= 120 m`, concave geofence & NFZ leg crossings, battery, wind, GPS, link, per-site limits) that prompts cannot override; re-verified right before arming. |
| **HITL Pause** | `graph.py`, `storage.py` | High-risk missions (`>= 80 m` AGL or low battery margin) close PX4, persist state to SQLite, and resume via `POST /missions/{id}/decision` even across restarts. |
| **Executor + 4D DAA** | `agents/executor.py` | Flies PX4 SITL via MAVSDK with `dynamic-envelope` (`drone-agent@044c7cc`) detours/diversion, rejoin verification, dock-to-dock relay `land()`, live abort, and auto-RTH. |
| **Perception** | `agents/perception.py` | Pluggable aerial inspection via Gemini or external `aerial-vlm` (`POST /v1/triage`, `:8001`) with strict Pydantic validation and zero silent JSON-repair retries. |

### Core Modules

- **Zero-LLM Planners (`planning/grid.py`):** `POST /missions/grid` (thermal lawnmower grids, IEC TS 62446-3 GSD) and `POST /missions/corridor` (pipelines/fences) with battery splitting—works with zero LLM keys.
- **Offline-First SOP & Memory (`rag/local_store.py`):** Defaults to local SQLite FTS5 (`data/local_sops.db`, `~0.15 ms/query`); Pinecone Serverless and LangSmith tracing are opt-in.
- **API & Audit Ledger (`api.py`, `storage.py`):** `X-API-Key` auth, async mission polling, `POST /missions/{id}/abort`, 15 MiB upload cap, and a SHA-256 hash-chained SQLite audit log (`/audit/verify`).
- **Sites & Exporters (`sites/`, `exporters.py`):** 5 industrial presets (PX4 yard, Rotterdam refinery, Bhadla & Mojave solar, Singapore port) with dynamic NFZs and exports to **DJI WPML `.kmz`**, **QGC `.plan`**, **MAVLink WPL 110**, **GeoJSON**, and **ROS 2 `Path`**.

<details>
<summary>Deployment & Trace Proofs (AWS ECS Fargate, CloudWatch, LangSmith)</summary>

**LangSmith mission trace** *(screenshot only; no raw trace URLs or keys)*:
![LangSmith trace](docs/screenshots/langsmith-trace.png)

**SkyCrew + PX4 running on AWS ECS Fargate:**
![ECS running containers](docs/screenshots/ecs-running.png)

**CloudWatch logs from both containers:**
![CloudWatch logs](docs/screenshots/cloudwatch-logs.png)

</details>

---

## Scope & Disclosures

- **Simulator only:** Runs on headless PX4 SITL (`v1.18.0`), not a physical aircraft; `--sim-obstacle` tracks are simulated.
- **Synthetic SOPs:** The 65 SOPs and 100 QA queries are synthetic (`96%` is a pipeline sanity check, not field regulatory accuracy; all 4 misses are kept).
- **Offline camera & VLM:** PX4 SIH has no camera; Perception replays 36 brightness-sorted VisDrone frames (dense crowds are under-counted; deterministic Safety never relies on VLM output).
- **Simulated battery:** PX4 SIH battery drains unrealistically fast; `--min-battery-rth 80` is threshold-triggered on simulated battery, separate from the real mid-flight operator-abort RTH test.

---

**Stack:** Python 3.12 · LangGraph · Gemini · SQLite FTS5 · `dynamic-envelope` · MAVSDK · PX4 SITL · FastAPI · Docker · Terraform · AWS ECS

**License:** [MIT](LICENSE)
