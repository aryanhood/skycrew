# SkyCrew Core

[![CI](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml/badge.svg?branch=main)](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml)

Flight engine of the [SkyCrew](https://github.com/aryanhood/aryanhood-skycrew-platform) platform. Turns an operator request into a safe, approved drone mission.

<p>
  <img src="docs/screenshots/live_mission_grid.png" width="49%" alt="Mission planning and thermal grid execution" />
  <img src="docs/screenshots/preflight_audit.png" width="49%" alt="Preflight safety gates and audit log" />
</p>

## Features

- Mission planning from plain English or grid/corridor templates
- Safety rules (geofence, altitude, battery, wind) that AI cannot override
- Human approval for high-risk flights
- Export to DJI, QGroundControl, MAVLink and ROS 2

## Quick Start

```bash
pip install -e ".[dev]"
cp .env.example .env
docker compose up -d --build
docker compose exec skycrew skycrew mission "Fly 30m north at 85m and return home." --sim-obstacle
```

API docs: `http://127.0.0.1:8000/docs`

**Stack:** Python, LangGraph, Gemini, FastAPI, MAVSDK, PX4 SITL, Docker, AWS

**License:** [MIT](LICENSE)
