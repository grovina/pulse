"""deploy/launch.sh will not start a run without a stated ceiling."""

import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "launch.sh"
ENV = {**os.environ, "PATH": os.environ["PATH"]}


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=ENV)


def _extract_json(stdout: str) -> dict:
    start = stdout.index("{")
    return json.loads(stdout[start:])


def test_refuses_without_max_hours() -> None:
    r = _run("--dry-run", "--", "--gcs-bucket=b")
    assert r.returncode != 0 and "--max-hours is required" in r.stderr
    assert "batch jobs submit" not in r.stdout


def test_refuses_a_bad_or_zero_ceiling_and_a_second_deadline() -> None:
    assert _run("--max-hours", "0", "--dry-run", "--").returncode != 0
    assert _run("--max-hours", "abc", "--dry-run", "--").returncode != 0
    r = _run("--max-hours", "4", "--dry-run", "--", "--deadline-hours=20")
    assert r.returncode != 0


def test_dry_run_prints_spot_batch_config_deadline_and_cost_bound() -> None:
    r = _run("--max-hours", "4", "--image-tag", "abc1234", "--dry-run", "--", "--gcs-bucket=b", "--n-epochs=3")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "15000s maxRunDuration" in out  # 4 h + 600 s
    assert "max cost about $0.17" in out  # (15000 / 3600) * $0.040/h
    cfg = _extract_json(out)
    task = cfg["taskGroups"][0]["taskSpec"]
    assert task["maxRunDuration"] == "15000s"
    assert task["maxRetryCount"] == 0
    container = task["runnables"][0]["container"]
    assert container["imageUri"].endswith("/trainer:abc1234")
    assert container["commands"] == ["--deadline-hours=4", "--gcs-bucket=b", "--n-epochs=3"]
    policy = cfg["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "e2-standard-4"
    assert policy["provisioningModel"] == "SPOT"


def test_on_demand_and_machine_type_overrides() -> None:
    r = _run("--max-hours", "2", "--machine-type", "n2-standard-4", "--on-demand", "--dry-run", "--", "--n-epochs=1")
    assert r.returncode == 0, r.stderr
    cfg = _extract_json(r.stdout)
    policy = cfg["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "n2-standard-4"
    assert policy["provisioningModel"] == "STANDARD"
