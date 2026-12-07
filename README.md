# SkyCrew

SkyCrew plans a drone mission from a plain English request, checks it against fixed safety rules, asks a person to approve risky flights, and then flies it.

[![CI](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml/badge.svg?branch=main)](https://github.com/aryanhood/skycrew/actions/workflows/skycrew-ci.yml)

![SkyCrew mission demo](docs/demo.gif)

SkyCrew flies on the PX4 drone simulator, not on a real drone.

## How it works

A Planner reads 65 safety procedures stored in Pinecone and proposes waypoints. A Safety step written in plain Python checks altitude, geofence, no-fly zones, battery and wind. If the flight is risky, SkyCrew stops and waits for a person to answer yes or no. The Executor then flies the mission in PX4 and returns home on any fault or abort. A Vision step can describe a camera image with Gemini. LangSmith records every run.

## Results

| Check | Result |
|---|---|
| Unit tests | 58 of 58 pass, 0 lint errors |
| Safety procedure search (100 AI-written test questions) | 96.0% correct, right document in the top 5 every time |
| Vision on 36 VisDrone images | 36 of 36 valid answers, 94.92% presence recall |
| Simulator flights | 30.15 m flight locally, 85.28 m flight on AWS, 200 m request blocked before take-off |
| Memory in Docker | 115.9 MiB for both containers |
| AWS health check | 50 of 50 requests answered |

## Run it in 3 steps

1. Install and add your keys:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements-skycrew.txt
   cp .env.example .env
   ```
   Put `GEMINI_API_KEY`, `PINECONE_API_KEY`, `LANGSMITH_API_KEY` and `SKYCREW_API_KEY` in `.env`.
2. Start the simulator and SkyCrew:
   ```bash
   docker compose up -d --build
   ```
3. Send a mission:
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

## Built with

Python 3.12, LangGraph, Gemini, Pinecone, LangSmith, MAVSDK, PX4, FastAPI, Docker, Terraform, AWS ECS Fargate.
