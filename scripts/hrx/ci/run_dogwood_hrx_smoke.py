#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Run one offline HRX benchmark against the current CI run's AWS package."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys


RUNNER_NAME = "dogwood-ggml-staging"
CACHE_ROOT = Path("/srv/loom-models/cache")
MODEL_NAME = "Qwen3-0.6B-Q4_K_M.gguf"
MODEL_SHA256 = "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"
KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
DRM_DEVICES = Path("/dev/dri")
DRM_SYSFS = Path("/sys/class/drm")
EXTRACTOR = Path(__file__).resolve().parents[1] / "package/extract_release_package.py"
# Runtime and Docker policy from hrx-systems-test at c9fdff7.
IMAGE = "docker.io/library/python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b"
CONTAINER_LABEL = "ggml-staging.dogwood-attempt"
LOOM_CONTAINER_LABEL = "hrx-systems-test.output"
BENCH_TIMEOUT_SECONDS = 300


def verified_model() -> Path:
    value = os.environ.get("DOGWOOD_GGUF_PATH", "")
    relative = Path(value)
    if not value or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Set DOGWOOD_GGUF_PATH to a file relative to {CACHE_ROOT}")
    cache = CACHE_ROOT.resolve()
    model = (cache / relative).resolve()
    if not model.is_relative_to(cache) or not model.is_file():
        raise ValueError(f"Cached GGUF missing or outside {cache}: {relative}")
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError(f"Cached GGUF SHA-256 mismatch for {relative}: {digest}")
    logging.info("Verified %s SHA-256 %s", MODEL_NAME, digest)
    return model


def gpu_options() -> list[str]:
    render_nodes = list(DRM_DEVICES.glob("renderD*"))
    gpu_nodes = [
        node for node in KFD_NODES.glob("[0-9]*")
        if int((node / "gpu_id").read_text()) > 0
    ]
    if len(render_nodes) != 1 or len(gpu_nodes) != 1:
        raise RuntimeError("Expected exactly one render node and one KFD GPU on Dogwood")

    # Match the KFD GPU to the sole render device before exposing it as HRX0.
    render = render_nodes[0]
    uevent = (DRM_SYSFS / render.name / "device/uevent").read_text()
    properties = dict(
        line.split(maxsplit=1) for line in (gpu_nodes[0] / "properties").read_text().splitlines()
    )
    if (
        "DRIVER=amdgpu" not in uevent.splitlines()
        or properties.get("gfx_target_version") != "110501"
        or render.name != f"renderD{properties.get('drm_render_minor')}"
    ):
        raise RuntimeError(f"Expected {render} to match the gfx1151 AMD KFD GPU")

    devices = (Path("/dev/kfd"), render)
    options = []
    for device in devices:
        if not device.is_char_device() or not os.access(device, os.R_OK | os.W_OK):
            raise PermissionError(f"Runner needs read/write access to {device}")
        options.extend(["--device", str(device)])
    for gid in sorted({device.stat().st_gid for device in devices}):
        options.extend(["--group-add", str(gid)])
    logging.info("Selected gfx1151 GPU at %s", render)
    return options


def list_container_names(filter_expression: str) -> list[str]:
    return subprocess.check_output([
        "docker", "container", "ls", "--all", "--filter", filter_expression, "--format", "{{.Names}}",
    ], text=True, timeout=10).splitlines()


def confirm_teardown(attempt: Path) -> None:
    if not (attempt / "container-requested").exists():
        return
    name_filter = f"name={attempt.name}"
    if attempt.name not in list_container_names(name_filter):
        return
    inspected = subprocess.run([
        "docker", "container", "inspect", attempt.name, "--format",
        '{{.Id}} {{index .Config.Labels "' + CONTAINER_LABEL + '"}}',
    ], capture_output=True, text=True, timeout=10)
    if inspected.returncode:
        # The container can exit and be auto-removed between listing and inspection.
        if attempt.name in list_container_names(name_filter):
            inspected.check_returncode()
        return
    details = inspected.stdout.split()
    if len(details) != 2 or details[1] != attempt.name:
        raise RuntimeError(f"Container {attempt.name} lacks the expected staging ownership label")
    subprocess.run(["docker", "container", "rm", "--force", details[0]], timeout=15)
    if attempt.name in list_container_names(name_filter):
        raise RuntimeError(f"Dogwood container still exists for {attempt.name}")


def validate_measurement(results: Path) -> None:
    rows = json.loads((results / "llama-bench.json").read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("Expected one llama-bench JSON row")
    row = rows[0]
    if (row.get("n_prompt"), row.get("n_gen"), row.get("n_depth"), row.get("devices")) != (128, 0, 0, "HRX0"):
        raise ValueError("Expected a pp128 row on HRX0")
    throughput = row.get("avg_ts")
    if type(throughput) not in (int, float) or not math.isfinite(throughput) or throughput <= 0:
        raise ValueError("Expected finite positive pp128 throughput")
    log = (results / "llama-bench.log").read_text(encoding="utf-8", errors="replace")
    if not re.search(r"offloaded [1-9]\d*/\d+ layers to GPU", log) or not re.search(
        r"\bHRX0\s+model buffer size\s*=", log
    ):
        raise ValueError("llama-bench log is missing evidence of HRX GPU offload")
    logging.info("pp128 on HRX0: %.2f tokens/s with GPU offload", throughput)


def run_smoke(attempt: Path, results: Path) -> None:
    observed_runner = os.environ.get("RUNNER_NAME")
    if observed_runner != RUNNER_NAME or os.getuid() == 0:
        raise RuntimeError(f"Expected the non-root {RUNNER_NAME} runner, got {observed_runner}")
    logging.info("Runner: %s", observed_runner)
    devices = gpu_options()
    model = verified_model()
    with (results / "extract.log").open("w", encoding="utf-8") as log:
        subprocess.run([
            sys.executable, "-I", str(EXTRACTOR),
            "--archive", str(attempt / "llama-cpp-linux-x86_64.tar.gz"),
            "--package-root-name", "llama.cpp-install",
            "--output-dir", str(attempt / "package"),
        ], check=True, stdout=log, stderr=subprocess.STDOUT)

    subprocess.run(["docker", "image", "inspect", IMAGE], check=True, stdout=subprocess.DEVNULL, timeout=10)
    scratch = attempt / "scratch"
    scratch.mkdir(mode=0o700)
    for child in ("home", "cache", "tmp"):
        (scratch / child).mkdir()
    model_mount = f"/model/{MODEL_NAME}"
    command = [
        "docker", "run", "--rm", "--pull=never", "--name", attempt.name, "--read-only",
        "--label", f"{CONTAINER_LABEL}={attempt.name}",
        "--platform", "linux/amd64", "--network", "none",
        "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--env", "HOME=/run/home", "--env", "XDG_CACHE_HOME=/run/cache",
        "--env", "TMPDIR=/run/tmp", "--env", "LOOM_SERVE_DIR=/run/loom",
        "--env", "PYTHONNOUSERSITE=1", "--env", "LD_LIBRARY_PATH=/package/lib",
        "--env", "ROCR_VISIBLE_DEVICES=0", *devices,
        "--mount", f"type=bind,src={attempt / 'package'},dst=/package,readonly",
        "--mount", f"type=bind,src={model},dst={model_mount},readonly",
        "--mount", f"type=bind,src={scratch},dst=/run", "--workdir", "/run",
        IMAGE, "/package/bin/llama-bench", "--offline", "-m", model_mount,
        "-dev", "HRX0", "-ngl", "99", "-p", "128", "-n", "0", "-d", "0",
        "-r", "1", "-o", "json", "-v",
    ]
    occupied = [
        *list_container_names(f"label={CONTAINER_LABEL}"),
        *list_container_names(f"label={LOOM_CONTAINER_LABEL}"),
    ]
    if occupied:
        raise RuntimeError(f"Dogwood still has staging or Loom test containers: {', '.join(occupied)}")
    with (results / "llama-bench.json").open("w") as stdout, (results / "llama-bench.log").open("w") as stderr:
        (attempt / "container-requested").touch()
        try:
            subprocess.run(command, check=True, timeout=BENCH_TIMEOUT_SECONDS, stdout=stdout, stderr=stderr)
        finally:
            # Killing the Docker CLI on timeout can leave its container running.
            confirm_teardown(attempt)
    validate_measurement(results)


def interrupt(_signum, _frame):
    raise KeyboardInterrupt("interrupted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleanup", action="store_true", help="Confirm teardown and remove this attempt")
    args = parser.parse_args()
    name = os.environ.get("DOGWOOD_ATTEMPT_NAME", "")
    if not re.fullmatch(r"dogwood-hrx-smoke-\d+-\d+", name):
        parser.error("Expected DOGWOOD_ATTEMPT_NAME to identify a single run attempt")
    attempt = Path(os.environ["RUNNER_TEMP"]) / name

    try:
        if args.cleanup:
            confirm_teardown(attempt)
            if attempt.exists():
                shutil.rmtree(attempt)
            print(f"Confirmed teardown and removed attempt files at {attempt}", flush=True)
        else:
            signal.signal(signal.SIGTERM, interrupt)
            results = attempt / "results"
            results.mkdir()
            logging.basicConfig(
                level=logging.INFO, format="%(message)s",
                handlers=[logging.StreamHandler(), logging.FileHandler(results / "launcher.log", encoding="utf-8")],
            )
            run_smoke(attempt, results)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        logging.error("Dogwood HRX smoke failed: %s", str(exc) or type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
