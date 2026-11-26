"""Core architecture tests for The Heritage Short pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import logging
from pathlib import Path

import pytest

from pipeline.cache import StageCache
from pipeline.config import OUTPUT_PATHS, ROOT_DIR, ensure_output_dirs
from pipeline.key_pool import ApiKeyPool, QuotaExhaustedError
from pipeline.logger import RunLogger
from pipeline.validate import (
    StoryboardValidationError,
    main as validate_main,
    validate_storyboard,
    validate_storyboard_data,
)
from tests.fixtures import get_sample_storyboard


def _load_valid_storyboard() -> dict:
    return get_sample_storyboard()


def test_output_paths_configured(tmp_path: Path) -> None:
    expected = {
        "narration",
        "refs",
        "keyframes",
        "shots_wan",
        "shots",
        "music",
        "final",
    }
    assert set(OUTPUT_PATHS.keys()) == expected
    for name, path in OUTPUT_PATHS.items():
        assert path == ROOT_DIR / "outputs" / name

    created = ensure_output_dirs(base_dir=tmp_path)
    assert set(created.keys()) == expected
    for path in created.values():
        assert path.is_dir()


def test_storyboard_schema_valid_and_cli() -> None:
    data = validate_storyboard(ROOT_DIR / "storyboard.json")
    assert 3 <= len(data["shots"]) <= 15
    total_duration = sum(shot["duration_s"] for shot in data["shots"])
    assert total_duration > 0
    assert validate_main([str(ROOT_DIR / "storyboard.json")]) == 0


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["shots"][0].pop("reason"),
        lambda d: d["shots"][1].pop("use_reference"),
        lambda d: d["project"].pop("end_card_text"),
        lambda d: d["music"].pop("candidates_seeds"),
        lambda d: d.update({"shots": d["shots"][:2]}),  # < 3 shots
        lambda d: d["shots"].__setitem__(0, {**d["shots"][0], "extra_field": 123}),
        lambda d: d["shots"][1].update({"id": d["shots"][0]["id"]}),  # duplicate id
    ],
)
def test_storyboard_schema_rejects_invalid_inputs(mutator) -> None:
    bad = copy.deepcopy(_load_valid_storyboard())
    mutator(bad)
    with pytest.raises(StoryboardValidationError):
        validate_storyboard_data(bad)


def test_validate_cli_fails_on_bad_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_storyboard.json"
    bad = copy.deepcopy(_load_valid_storyboard())
    bad["shots"] = bad["shots"][:1]
    bad_file.write_text(json.dumps(bad), encoding="utf-8")
    assert validate_main([str(bad_file)]) == 1


def test_cache_hit_and_miss_when_one_shot_changes(tmp_path: Path) -> None:
    storyboard = _load_valid_storyboard()
    cache = StageCache()
    calls: list[str] = []

    def run_all_shots(sb: dict) -> dict[str, bool]:
        results: dict[str, bool] = {}
        for shot in sb["shots"]:
            out_file = tmp_path / "keyframes" / f"{shot['id']}.png"

            def produce(path: Path, s: dict = shot) -> None:
                calls.append(s["id"])
                path.write_bytes(f"img:{s['id']}:{s['seed']}".encode("utf-8"))

            res = cache.get_or_create(
                stage="keyframes",
                shot_id=shot["id"],
                output_path=out_file,
                inputs={
                    "style": sb["project"]["style_block"],
                    "shot": shot,
                },
                producer_fn=produce,
            )
            results[shot["id"]] = res.cache_hit
            assert res.meta_path.is_file()
        return results

    # First run: all 3 shots miss and produce artifacts + .meta.json
    first = run_all_shots(storyboard)
    assert first == {"shot_01": False, "shot_02": False, "shot_03": False}
    assert calls == ["shot_01", "shot_02", "shot_03"]

    # Second run unchanged: all 3 hit without calling producer
    calls.clear()
    second = run_all_shots(storyboard)
    assert second == {"shot_01": True, "shot_02": True, "shot_03": True}
    assert calls == []

    # Mutate only shot_02: shot_01 and shot_03 remain hits, shot_02 misses
    storyboard["shots"][1]["image_prompt"] += " Subtle golden dust motes."
    calls.clear()
    third = run_all_shots(storyboard)
    assert third == {"shot_01": True, "shot_02": False, "shot_03": True}
    assert calls == ["shot_02"]

    # Delete shot_03 output file while keeping .meta.json: must miss & regenerate
    (tmp_path / "keyframes" / "shot_03.png").unlink()
    calls.clear()
    fourth = run_all_shots(storyboard)
    assert fourth == {"shot_01": True, "shot_02": True, "shot_03": False}
    assert calls == ["shot_03"]


def test_key_pool_rotation_exponential_backoff_and_no_key_leak(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    keys = ["SECRET_GEMINI_KEY_ALPHA", "SECRET_GEMINI_KEY_BETA", "SECRET_GEMINI_KEY_GAMMA"]
    monkeypatch.setenv("GEMINI_API_KEYS", f" {keys[0]} , {keys[1]} , {keys[2]} ")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    sleep_delays: list[float] = []
    pool = ApiKeyPool(
        base_delay=0.5,
        max_delay=4.0,
        max_retries=4,
        sleep_fn=sleep_delays.append,
    )
    assert pool.slot_count == 3

    seen_keys: list[str] = []

    def flaky_call(api_key: str) -> str:
        seen_keys.append(api_key)
        if len(seen_keys) == 1:
            err = RuntimeError(f"HTTP 429 Too Many Requests for key {api_key}")
            setattr(err, "status_code", 429)
            raise err
        if len(seen_keys) == 2:
            raise RuntimeError(f"RESOURCE_EXHAUSTED: quota exceeded using {api_key}")
        return "ok-result"

    with caplog.at_level(logging.WARNING):
        result, winning_slot = pool.execute(flaky_call)

    assert result == "ok-result"
    assert winning_slot == 2
    assert seen_keys == keys
    assert sleep_delays == [0.5, 1.0]

    # Ensure raw keys never appear in repr or warning logs
    assert all(k not in repr(pool) for k in keys)
    log_text = caplog.text
    for k in keys:
        assert k not in log_text


def test_key_pool_fallback_single_key_and_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single_key = "SECRET_SINGLE_FALLBACK_KEY"
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", single_key)

    sleep_delays: list[float] = []
    pool = ApiKeyPool(
        base_delay=0.25,
        max_delay=1.0,
        max_retries=2,
        sleep_fn=sleep_delays.append,
    )
    assert pool.slot_count == 1

    def always_429(api_key: str) -> None:
        raise RuntimeError(f"429 quota exceeded for {api_key}")

    with pytest.raises(QuotaExhaustedError) as exc_info:
        pool.execute(always_429)

    assert sleep_delays == [0.25, 0.5]
    assert single_key not in str(exc_info.value)


def test_key_pool_non_quota_error_does_not_retry() -> None:
    pool = ApiKeyPool(keys=["KEY_ONE_TEST", "KEY_TWO_TEST"], sleep_fn=lambda _: None)
    attempts = 0

    def bad_request(_api_key: str) -> None:
        nonlocal attempts
        attempts += 1
        raise ValueError("Invalid prompt payload")

    with pytest.raises(ValueError, match="Invalid prompt payload"):
        pool.execute(bad_request)

    assert attempts == 1
    assert pool.current_slot == 0


def test_runs_jsonl_thread_safe_and_never_logs_raw_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_keys = ["RAW_TEST_KEY_0001", "RAW_TEST_KEY_0002"]
    cf_token = "RAW_CF_TOKEN_9999"
    monkeypatch.setenv("GEMINI_API_KEYS", ",".join(raw_keys))
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", cf_token)

    log_file = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=log_file)

    def write_entry(idx: int) -> None:
        logger.log(
            stage="keyframes",
            shot_id=f"shot_{idx:02d}",
            model="@cf/black-forest-labs/flux-2-klein-4b",
            params={
                "seed": 100 + idx,
                "leaked_header": f"Bearer {cf_token}",
                "nested": {"key": raw_keys[idx % 2]},
            },
            seed=100 + idx,
            latency_s=0.123,
            gpu_minutes=0.01,
            est_cost_usd=0.0005,
            key_slot=idx % 2,
            cache_hit=(idx % 2 == 0),
            status="error" if idx == 0 else "ok",
            error=f"429 error with {raw_keys[0]}" if idx == 0 else None,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write_entry, range(24)))

    raw_text = log_file.read_text(encoding="utf-8")
    for secret in (*raw_keys, cf_token):
        assert secret not in raw_text

    lines = raw_text.strip().splitlines()
    assert len(lines) == 24

    required_fields = {
        "timestamp",
        "stage",
        "shot_id",
        "model",
        "params",
        "seed",
        "latency_s",
        "gpu_minutes",
        "est_cost_usd",
        "key_slot",
        "cache_hit",
        "status",
        "error",
    }
    for line in lines:
        parsed = json.loads(line)
        assert required_fields.issubset(parsed.keys())
