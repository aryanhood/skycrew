"""Real Gemini VLM benchmark & slice bias evaluation on 36 VisDrone2019-DET-val images.

Rules:
- Uses real Gemini multimodal API (`save_memory=False` so benchmark never pollutes mission_memory).
- Zero silent JSON-repair retries: invalid JSON / schema mismatches are counted in invalid_json_rate_pct.
- Reports MAE, relative error %, signed bias, presence recall, p50/p95 latency, and client RSS RAM.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from skycrew.agents.perception import (
    PerceptionAgent,
    PerceptionResult,
    get_process_rss_mb,
)
from skycrew.config import load_llm_config, load_vision_config

SLICES = ("bright_sparse", "bright_crowded", "darker_sparse", "darker_crowded")


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    val = sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac
    return round(val, 2)


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def score_vlm_sample(item: dict[str, Any], result: PerceptionResult) -> dict[str, Any]:
    """Compare one VLM result against real VisDrone ground-truth counts."""
    gt = item["ground_truth"]
    gt_people = int(gt["people"])
    gt_vehicles = int(gt["vehicles"])
    gt_two = int(gt["two_wheelers"])
    gt_total = int(gt["total_objects"])

    row: dict[str, Any] = {
        "image_name": item["image_name"],
        "slice": item["slice"],
        "brightness": item["brightness"],
        "gt": gt,
        "valid_json": result.valid_json,
        "validation_error": result.validation_error,
        "latency_ms": result.latency_ms,
        "resized_size": [result.resized_width, result.resized_height],
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "raw_text": result.raw_text,
    }

    if not result.valid_json or result.output is None:
        return row

    out = result.output
    abs_err_total = abs(out.total_objects - gt_total)
    signed_err_total = out.total_objects - gt_total
    denom = max(gt_total, 1)
    rel_err_pct = (abs_err_total / denom) * 100.0
    signed_rel_pct = (signed_err_total / denom) * 100.0

    people_present_hit = (out.people_count > 0) if gt_people > 0 else None
    vehicle_present_hit = (out.vehicle_count > 0) if gt_vehicles > 0 else None

    row["pred"] = out.model_dump()
    row["metrics"] = {
        "abs_err_total": abs_err_total,
        "abs_err_people": abs(out.people_count - gt_people),
        "abs_err_vehicles": abs(out.vehicle_count - gt_vehicles),
        "abs_err_two_wheelers": abs(out.two_wheeler_count - gt_two),
        "signed_err_total": signed_err_total,
        "rel_err_pct": round(rel_err_pct, 2),
        "signed_rel_err_pct": round(signed_rel_pct, 2),
        "people_present_hit": people_present_hit,
        "vehicle_present_hit": vehicle_present_hit,
    }
    return row


def summarize_vlm_rows(
    rows: list[dict[str, Any]],
    *,
    client_rss_mb: float,
    manifest: dict[str, Any],
    inference_location: str = "remote (Google Gemini API); RAM measured is local Python client + Pillow image preprocessing only.",
) -> dict[str, Any]:
    """Compute overall + per-slice accuracy, bias, latency, and invalid-JSON metrics."""
    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(subset)
        valid = [r for r in subset if r["valid_json"]]
        invalid_cnt = total - len(valid)
        invalid_rate = round((invalid_cnt / total) * 100.0, 2) if total else 0.0

        latencies = sorted(float(r["latency_ms"]) for r in subset)
        people_hits = [r["metrics"]["people_present_hit"] for r in valid if r["metrics"]["people_present_hit"] is not None]
        veh_hits = [r["metrics"]["vehicle_present_hit"] for r in valid if r["metrics"]["vehicle_present_hit"] is not None]
        all_pres = people_hits + veh_hits
        pres_recall = round((sum(1 for h in all_pres if h) / len(all_pres)) * 100.0, 2) if all_pres else 0.0

        return {
            "images": total,
            "valid_json_count": len(valid),
            "invalid_json_count": invalid_cnt,
            "invalid_json_rate_pct": invalid_rate,
            "total_mae": _mean([float(r["metrics"]["abs_err_total"]) for r in valid]),
            "people_mae": _mean([float(r["metrics"]["abs_err_people"]) for r in valid]),
            "vehicle_mae": _mean([float(r["metrics"]["abs_err_vehicles"]) for r in valid]),
            "two_wheeler_mae": _mean([float(r["metrics"]["abs_err_two_wheelers"]) for r in valid]),
            "mean_relative_error_pct": _mean([float(r["metrics"]["rel_err_pct"]) for r in valid]),
            "signed_bias": _mean([float(r["metrics"]["signed_err_total"]) for r in valid]),
            "signed_relative_bias_pct": _mean([float(r["metrics"]["signed_rel_err_pct"]) for r in valid]),
            "presence_recall_pct": pres_recall,
            "p50_latency_ms": _percentile(latencies, 50.0),
            "p95_latency_ms": _percentile(latencies, 95.0),
        }

    by_slice = {
        sl: _agg([r for r in rows if r["slice"] == sl])
        for sl in SLICES
    }
    return {
        "inference_location": inference_location,
        "dataset_license": manifest.get("license", "CC BY-NC-SA 3.0"),
        "download_size_mb": manifest.get("download_size_mb"),
        "resize_max_dim": manifest.get("resize_max_dim", 1024),
        "client_rss_mb": client_rss_mb,
        "overall": _agg(rows),
        "by_slice": by_slice,
    }


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        done[row["image_name"]] = row
    return done


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SkyCrew Gemini VLM on 36 VisDrone images.")
    parser.add_argument("--manifest", type=Path, default=Path("eval/visdrone_subset_36.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("data/vlm_bench_checkpoint.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/vlm_bench_results.json"))
    parser.add_argument("--delay-s", type=float, default=4.0)
    args = parser.parse_args()

    vision_cfg = load_vision_config()
    if vision_cfg.backend == "aerial_vlm":
        llm_cfg = None
        model_label = f"aerial_vlm ({vision_cfg.aerial_vlm_url})"
        inference_note = (
            f"remote (AerialVLM at {vision_cfg.aerial_vlm_url}); "
            "RAM measured is local Python client + Pillow image preprocessing only."
        )
    else:
        llm_cfg = load_llm_config()
        model_label = llm_cfg.gemini_model
        inference_note = (
            "remote (Google Gemini API); "
            "RAM measured is local Python client + Pillow image preprocessing only."
        )

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    images_dir = Path(manifest["images_dir"])
    items: list[dict[str, Any]] = manifest["images"]

    print(
        f"[SkyCrew VLM Bench] Backend={vision_cfg.backend} | Model={model_label} | Images={len(items)} "
        f"| License={manifest['license']} | ResizeMax={manifest['resize_max_dim']}px"
    )
    print(f"[SkyCrew VLM Bench] {inference_note}")

    agent = PerceptionAgent(llm_cfg=llm_cfg, verify_tracing=False)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    done = _load_checkpoint(args.checkpoint)
    print(f"[SkyCrew VLM Bench] Resuming with {len(done)}/{len(items)} already checkpointed.")

    for idx, item in enumerate(items, start=1):
        name = item["image_name"]
        if name in done:
            continue
        res = agent.inspect_image(
            images_dir / name,
            save_memory=False,
            slice_name=item["slice"],
            max_dim=int(manifest.get("resize_max_dim", 1024)),
        )
        scored = score_vlm_sample(item, res)
        done[name] = scored
        with args.checkpoint.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(scored) + "\n")

        if scored["valid_json"]:
            p = scored["pred"]
            g = scored["gt"]
            print(
                f"  [{idx:02d}/{len(items)}] {name} ({item['slice']}) -> "
                f"pred={p['total_objects']} vs gt={g['total_objects']} | "
                f"lat={scored['latency_ms']:.0f}ms"
            )
        else:
            print(f"  [{idx:02d}/{len(items)}] {name} ({item['slice']}) -> INVALID_JSON: {scored['validation_error']}")

        if args.delay_s > 0 and idx < len(items):
            time.sleep(args.delay_s)

    ordered = [done[item["image_name"]] for item in items]
    rss_mb = get_process_rss_mb()
    summary = summarize_vlm_rows(
        ordered,
        client_rss_mb=rss_mb,
        manifest=manifest,
        inference_location=inference_note,
    )

    # Pick 3 representative sample cases across slices
    samples: list[dict[str, Any]] = []
    for target_slice in ("bright_sparse", "bright_crowded", "darker_crowded"):
        match = next((r for r in ordered if r["slice"] == target_slice), None)
        if match:
            samples.append(match)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "samples": samples, "results": ordered}, indent=2),
        encoding="utf-8",
    )

    print("\n=== VLM BENCHMARK SUMMARY (UNTUNED) ===")
    print(json.dumps(summary, indent=2))
    print("\n=== 3 SAMPLE CASES ===")
    for s in samples:
        print(
            f"- {s['image_name']} [{s['slice']}] | GT={s['gt']} | "
            f"Pred={s.get('pred')} | valid_json={s['valid_json']} | lat={s['latency_ms']}ms"
        )
    print(f"Saved detailed results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
