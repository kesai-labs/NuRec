# SPDX-License-Identifier: Apache-2.0
"""How reconstruct_clip.sh hands over its result, with stand-ins for NuRec, the aux tools and the labeler."""

import json
import os
import subprocess
import sys

from pathlib import Path

import numpy as np
import pytest

from PIL import Image


SCRIPT = Path(__file__).parent / "reconstruct_clip.sh"
STAND_IN = r"""
set -euo pipefail
echo "$*" >> "$CALLS"
value() { for a in "$@"; do [[ $a == "$KEY="* ]] && echo "${a#*=}" && return; done; }
after() { while [ $# -gt 0 ]; do [ "$1" = "$KEY" ] && echo "$2" && return; shift; done; }
case $1 in
  nurec-export) mkdir -p "$3/seq"; touch "$3/seq/seq.json"; echo "$3/seq/seq.json" ;;
  ncore-aux-data) touch "$(KEY=--output-dir value "$@")/seq.aux.lidar-sseg.zarr.itar" ;;
  main)
    d=$(KEY=out_dir value "$@")/clip; mkdir -p "$d/artifacts" "$d/val"
    echo full > "$d/artifacts/last.usdz"; echo "test/psnr: 27.5" > "$d/val/metrics.yaml" ;;
  export-parsed-config) touch "$(KEY=--output after "$@")" ;;
  compress-usdz) echo compact > "$(KEY=--output after "$@")" ;;
  render)
    [ "${FAIL_RENDER:-0}" = 0 ] || exit 1
    d=$(KEY=--output-dir after "$@"); mkdir -p "$d/ftcam_f0"; cp "$FRAME" "$d/ftcam_f0/000000.png"
    if [[ " $* " == *" --export-video "* ]]; then touch "$d/ftcam_f0.mp4"; eval "${AT_PREVIEW:-true}"; fi ;;
esac
"""
NVIDIA_SMI = """#!/bin/sh
case " $* " in *" -i 3 "*) echo 100 ;; *) echo 100; echo 9000 ;; esac
"""


@pytest.fixture
def run(tmp_path: Path):
    """Runs the script on clip "clip"; `at_preview` is shell code that runs during the last stage."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "nvidia-smi").write_text(NVIDIA_SMI)
    (tmp_path / "bin" / "nvidia-smi").chmod(0o755)
    (tmp_path / "stand_in.sh").write_text(STAND_IN)
    Image.fromarray(np.full((4, 4, 3), 128, dtype=np.uint8)).save(tmp_path / "frame.png")

    def _run(at_preview: str = "true", log: str = "20260716_143503_01", **extra: str) -> subprocess.CompletedProcess:
        stand_in = f"bash {tmp_path / 'stand_in.sh'}"
        env = {
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "RUN_NUREC": stand_in,
            "RUN_TOOLS": stand_in,
            "RUN_LABELER": stand_in,
            "RUN_PY": sys.executable,
            "WORK": str(tmp_path / "work"),
            "FRAME": str(tmp_path / "frame.png"),
            "CALLS": str(tmp_path / "calls.txt"),
            "COLOR_CORRECTION": "/color.json",
            "AT_PREVIEW": at_preview,
            "KEEP_WORK": "1",
            "CUDA_VISIBLE_DEVICES": "3",
            **extra,
        }
        args = ["clip", f"/logs/{log}", "0.000", "30.000", str(tmp_path / "out")]
        return subprocess.run([SCRIPT, *args], env=env, capture_output=True, text=True)

    return _run


def test_finished_folder_appears_and_a_second_run_leaves_it(run, tmp_path: Path) -> None:
    first = run()
    assert first.returncode == 0, first.stdout + first.stderr
    out = tmp_path / "out" / "clip"
    assert {p.name for p in out.iterdir()} == {
        "scene.usdz",
        "parsed.yaml",
        "validation.yaml",
        "compression.json",
        "preview.mp4",
        "timing.json",
        "commits.json",
        "log.txt",
    }
    assert list(json.loads((out / "timing.json").read_text())) == [
        "export",
        "aux",
        "train",
        "compact",
        "check",
        "preview",
    ]
    before = (out / "scene.usdz").stat().st_mtime_ns
    second = run()
    assert second.returncode == 0 and "finished already" in second.stdout
    assert (out / "scene.usdz").stat().st_mtime_ns == before


def test_the_task_that_loses_the_race_drops_its_copy(run, tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = run(at_preview=f"mkdir -p {out}/clip && echo winner > {out}/clip/scene.usdz")
    assert result.returncode == 0 and "finished by another task" in result.stdout
    assert (out / "clip" / "scene.usdz").read_text() == "winner\n"
    assert [p.name for p in out.iterdir()] == ["clip"]


def test_a_result_that_cannot_be_moved_is_a_failure(run, tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = run(at_preview=f"mkdir -p {out} && touch {out}/clip")  # a file in the way: mv fails, no other result
    assert result.returncode != 0
    assert "finished by another task" not in result.stdout


def test_gpu_memory_is_read_from_the_jobs_own_card(run, tmp_path: Path) -> None:
    assert run().returncode == 0
    samples = (tmp_path / "work" / "clip" / "samples.txt").read_text().splitlines()
    assert {line.split()[1] for line in samples} == {"100"}


@pytest.mark.parametrize("log, corrected", [("20261214_165659_01", True), ("20261214_165700_01", False)])
def test_colour_correction_stops_at_the_recordings_of_14_december_1657(
    run, tmp_path: Path, log: str, corrected: bool
) -> None:
    assert run(log=log).returncode == 0
    export = (tmp_path / "calls.txt").read_text().splitlines()[0]
    assert export.startswith("nurec-export") and ("--color-correction /color.json" in export) == corrected


def _calls(tmp_path: Path, command: str) -> list[str]:
    return [c for c in (tmp_path / "calls.txt").read_text().splitlines() if c.startswith(command)]


def test_training_validates_and_its_metrics_are_kept(run, tmp_path: Path) -> None:
    assert run().returncode == 0
    (train,) = _calls(tmp_path, "main")
    assert " mode=trainval " in f"{train} " and "exclude_every_n_frames" not in train
    assert (tmp_path / "out" / "clip" / "validation.yaml").read_text() == "test/psnr: 27.5\n"


def test_holdout_leaves_the_validated_frames_out_of_the_training(run, tmp_path: Path) -> None:
    assert run(HOLDOUT="10").returncode == 0
    for call in _calls(tmp_path, "main") + _calls(tmp_path, "export-parsed-config"):
        assert "+dataset.samplers.batch_sampler.camera_frame_sampler.exclude_every_n_frames=10" in call
        assert "dataset.val_camera_frame_step=10" in call
    assert json.loads((tmp_path / "out" / "clip" / "commits.json").read_text())["holdout"] == 10


def test_a_failed_check_and_preview_do_not_cost_the_scene(run, tmp_path: Path) -> None:
    result = run(FAIL_RENDER="1")
    out = tmp_path / "out" / "clip"
    assert result.returncode == 0, result.stdout + result.stderr
    assert (out / "scene.usdz").read_text() == "compact\n"
    assert (out / "failed_stages.txt").read_text() == "check\npreview\n"
    assert not (out / "compression.json").exists()


def test_only_the_jobs_own_leftover_copy_is_removed(run, tmp_path: Path) -> None:
    out = tmp_path / "out"
    for job in ("7", "8"):  # 7: this job, preempted while copying and started again; 8: another task, copying now
        (out / f".clip.partial.{job}").mkdir(parents=True)
        (out / f".clip.partial.{job}" / "half.usdz").touch()
    assert run(SLURM_JOB_ID="7").returncode == 0
    assert sorted(p.name for p in out.iterdir()) == [".clip.partial.8", "clip"]
    assert not (out / "clip" / "half.usdz").exists()


def test_commits_json_says_how_the_scene_was_made(run, tmp_path: Path) -> None:
    assert run(LEVEL="5").returncode == 0
    made = json.loads((tmp_path / "out" / "clip" / "commits.json").read_text())
    assert (made["compression_level"], made["color_correction"], made["holdout"]) == (5, "/color.json", None)
