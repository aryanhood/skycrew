"""Unit tests for SkyCrew Phase 4 Perception Agent, VisDrone parser, and VLM benchmark math."""

from __future__ import annotations

from pathlib import Path

import pytest
from eval.vlm_bench import score_vlm_sample, summarize_vlm_rows
from PIL import Image
from scripts.prepare_visdrone_subset import parse_visdrone_annotation

from skycrew.agents.perception import (
    PerceptionAgent,
    PerceptionError,
    get_process_rss_mb,
    prepare_image_bytes,
)


class _FakeVisionCaller:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def inspect_bytes(self, image_bytes: bytes, mime_type: str = "image/jpeg"):
        self.calls += 1
        return self._responses.pop(0), 120, 45


class _FakeMemoryStore:
    def __init__(self) -> None:
        self.saved: list[tuple[str, str, dict]] = []

    def save_mission_memory(self, mission_id: str, summary: str, metadata=None) -> str:
        self.saved.append((mission_id, summary, metadata or {}))
        return mission_id


def _make_test_image(path: Path, size: tuple[int, int] = (2000, 1000)) -> Path:
    img = Image.new("RGB", size, color=(120, 140, 160))
    img.save(path, format="JPEG")
    return path


def test_parse_visdrone_annotation_filters_ignored_regions(tmp_path: Path) -> None:
    ann = tmp_path / "sample.txt"
    ann.write_text(
        "\n".join(
            [
                "10,20,30,40,0,1,0,0",  # ignored score=0
                "10,20,30,40,1,0,0,0",  # ignored class=0
                "10,20,30,40,1,11,0,0",  # ignored others=11
                "10,20,30,40,1,1,0,0",  # pedestrian -> people
                "10,20,30,40,1,2,0,0",  # people -> people
                "10,20,30,40,1,4,0,0",  # car -> vehicles
                "10,20,30,40,1,6,0,0",  # truck -> vehicles
                "10,20,30,40,1,10,0,0",  # motor -> two_wheelers
            ]
        ),
        encoding="utf-8",
    )
    gt = parse_visdrone_annotation(ann)
    assert gt == {"people": 2, "vehicles": 2, "two_wheelers": 1, "total_objects": 5}


def test_prepare_image_bytes_resizes_to_max_1024(tmp_path: Path) -> None:
    img_path = _make_test_image(tmp_path / "big.jpg", size=(2000, 1000))
    raw, (w, h) = prepare_image_bytes(img_path, max_dim=1024)
    assert len(raw) > 100
    assert w == 1024
    assert h == 512


def test_strict_pydantic_invalid_json_has_zero_silent_retries(tmp_path: Path) -> None:
    img_path = _make_test_image(tmp_path / "frame.jpg")
    caller = _FakeVisionCaller(["{not valid json"])
    store = _FakeMemoryStore()
    agent = PerceptionAgent(vision_caller=caller, store=store)  # type: ignore[arg-type]

    res = agent.inspect_image(img_path, save_memory=False)
    assert caller.calls == 1
    assert res.valid_json is False
    assert res.output is None
    assert res.validation_error is not None
    assert store.saved == []


def test_save_memory_false_vs_true(tmp_path: Path) -> None:
    img_path = _make_test_image(tmp_path / "frame.jpg")
    good_json = (
        '{"people_count": 3, "vehicle_count": 5, "two_wheeler_count": 1, '
        '"total_objects": 9, "lighting": "bright", '
        '"scene_summary": "Urban intersection with steady traffic.", '
        '"anomaly_detected": false, "recommended_action": "CONTINUE"}'
    )
    caller = _FakeVisionCaller([good_json, good_json])
    store = _FakeMemoryStore()
    agent = PerceptionAgent(vision_caller=caller, store=store)  # type: ignore[arg-type]

    r_bench = agent.inspect_image(img_path, save_memory=False)
    assert r_bench.valid_json is True
    assert r_bench.memory_id is None
    assert store.saved == []

    r_mission = agent.inspect_image(img_path, mission_id="msn-42", save_memory=True)
    assert r_mission.memory_id == "msn-42"
    assert len(store.saved) == 1
    assert store.saved[0][0] == "msn-42"

    with pytest.raises(PerceptionError, match="mission_id is required"):
        agent.inspect_image(img_path, save_memory=True)


def test_vlm_bench_metrics_and_slice_bias_math(tmp_path: Path) -> None:
    img_path = _make_test_image(tmp_path / "a.jpg")
    valid_json = (
        '{"people_count": 2, "vehicle_count": 8, "two_wheeler_count": 0, '
        '"total_objects": 10, "lighting": "darker", '
        '"scene_summary": "Dimly lit road with cars.", '
        '"anomaly_detected": false, "recommended_action": "CONTINUE"}'
    )
    caller = _FakeVisionCaller([valid_json, "bad json"])
    agent = PerceptionAgent(vision_caller=caller)

    item_ok = {
        "image_name": "a.jpg",
        "slice": "darker_crowded",
        "brightness": 42.0,
        "ground_truth": {"people": 4, "vehicles": 10, "two_wheelers": 6, "total_objects": 20},
    }
    item_bad = {
        "image_name": "b.jpg",
        "slice": "bright_sparse",
        "brightness": 180.0,
        "ground_truth": {"people": 1, "vehicles": 1, "two_wheelers": 0, "total_objects": 2},
    }
    row1 = score_vlm_sample(item_ok, agent.inspect_image(img_path, slice_name="darker_crowded"))
    row2 = score_vlm_sample(item_bad, agent.inspect_image(img_path, slice_name="bright_sparse"))
    summary = summarize_vlm_rows(
        [row1, row2],
        client_rss_mb=95.0,
        manifest={"license": "CC BY-NC-SA 3.0", "download_size_mb": 77.86, "resize_max_dim": 1024},
    )
    assert summary["overall"]["images"] == 2
    assert summary["overall"]["valid_json_count"] == 1
    assert summary["overall"]["invalid_json_count"] == 1
    assert summary["overall"]["invalid_json_rate_pct"] == 50.0
    assert summary["by_slice"]["darker_crowded"]["total_mae"] == 10.0
    assert summary["by_slice"]["darker_crowded"]["signed_bias"] == -10.0
    assert summary["by_slice"]["darker_crowded"]["mean_relative_error_pct"] == 50.0


def test_get_process_rss_mb_is_positive() -> None:
    rss = get_process_rss_mb()
    assert rss > 5.0


def test_get_process_rss_mb_macos_bytes_to_mb(monkeypatch: pytest.MonkeyPatch) -> None:
    import resource
    from types import SimpleNamespace

    monkeypatch.setattr("skycrew.agents.perception.sys.platform", "darwin")
    monkeypatch.setattr(
        resource,
        "getrusage",
        lambda _who: SimpleNamespace(ru_maxrss=100 * 1024 * 1024),
    )
    assert get_process_rss_mb() == 100.0
