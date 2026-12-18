# SPDX-License-Identifier: Apache-2.0
"""How reconstruct_clip.sh hands over its result, with stand-ins for NuRec, the aux tools and py123d's export."""

import json
import os
import subprocess
import sys

from pathlib import Path

import numpy as np
import pytest

from PIL import Image

from kesai.ego_masks_test import CLASSES, write_aux


CAMERAS = [f"ftcam_{c}" for c in ("f0", "l0", "r0", "l1", "r1", "l2", "r2", "b0")]
SCRIPT = Path(__file__).parent / "reconstruct_clip.sh"
STAND_IN = r"""
set -euo pipefail
echo "$*" >> "$CALLS"
value() { for a in "$@"; do [[ $a == "$KEY="* ]] && echo "${a#*=}" && return; done; }
after() { while [ $# -gt 0 ]; do [ "$1" = "$KEY" ] && echo "$2" && return; shift; done; }
case $1 in
  log_dir=*)
    id=$(KEY=config.sequence_id value "$@"); d=$(KEY=output_dir value "$@")/$id; mkdir -p "$d"; touch "$d/$id.json"
    eval "${AT_EXPORT:-true}" ;;
  ncore-aux-data) cp "$AUX"/*.itar "$(KEY=--output-dir value "$@")" ;;
  main)
    d=$(KEY=out_dir value "$@")/clip; mkdir -p "$d/val"
    if [ "$(KEY=mode value "$@")" = val ]; then echo "test/psnr: 21.0" > "$d/val/metrics.yaml"; exit 0; fi
    mkdir -p "$d/artifacts" "$d/checkpoints"; echo trained > "$d/checkpoints/last.ckpt"
    echo full > "$d/artifacts/last.usdz"; echo "test/psnr: 27.5" > "$d/val/metrics.yaml"; eval "${AT_TRAIN:-true}" ;;
  run-script)
    [ "${FAIL_MIRROR:-0}" = 0 ] || exit 1
    python3 - "${2%.py}.json" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
words = ["mirrored", open(a["input"]).read().strip(), a["layer"], str(a["max_pair_distance_m"])]
open(a["output"], "w").write(" ".join(words) + "\n")
PY
    ;;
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
    aux, frames = tmp_path / "aux", {camera: {"0": np.zeros((4, 4))} for camera in CAMERAS}
    aux.mkdir()
    write_aux(aux / "seq.aux.sseg.zarr.itar", "semantic_segmentation", frames, stuff_classes=CLASSES)
    write_aux(aux / "seq.aux.egomask.zarr.itar", "egomask", frames)

    def _run(
        at_preview: str = "true",
        log: str = "20260716_143503_01",
        duration_s: str = "30.000",
        clip: str = "clip",
        **extra: str,
    ) -> subprocess.CompletedProcess:
        stand_in = f"bash {tmp_path / 'stand_in.sh'}"
        env = {
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "RUN_NUREC": stand_in,
            "RUN_TOOLS": stand_in,
            "RUN_EXPORT": stand_in,
            "RUN_PY": sys.executable,
            "WORK": str(tmp_path / "work"),
            "FRAME": str(tmp_path / "frame.png"),
            "CALLS": str(tmp_path / "calls.txt"),
            "AUX": str(tmp_path / "aux"),
            "COLOR_CORRECTION": "/color.json",
            "AT_PREVIEW": at_preview,
            "KEEP_WORK": "1",
            "CUDA_VISIBLE_DEVICES": "3",
            "KESAI_COMMIT": "c0ffee",
            **extra,
        }
        args = [clip, f"/logs/{log}", "0.000", duration_s, str(tmp_path / "out")]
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
        "ego_masks",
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


SHARED_RAM = """
import os, time
pages = b"x" * (300 << 20)  # 300 MiB, written once: its children share these pages with it
for _ in range(5):
    if os.fork() == 0:
        break  # a child does not fork again
time.sleep(7)  # longer than the 5 s between two samples
"""


def test_ram_that_processes_share_is_counted_once(run, tmp_path: Path) -> None:
    # the training's 32 loader processes share most of their memory with it: counted once per process, job 15487
    # reported 174 GB of RAM in a job of 110 GB
    (tmp_path / "shared_ram.py").write_text(SHARED_RAM)
    assert run(AT_TRAIN=f"{sys.executable} {tmp_path / 'shared_ram.py'}").returncode == 0
    train = json.loads((tmp_path / "out" / "clip" / "timing.json").read_text())["train"]
    assert 300 <= train["peak_ram_mib"] < 600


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
    assert export.startswith("log_dir=") and (" config.color_correction=/color.json" in export) == corrected


def test_py123d_exports_the_clip_of_the_label_log(run, tmp_path: Path) -> None:
    result = run(clip="kesai-20260716_143503_01-00425015-030")
    assert result.returncode == 0, result.stdout + result.stderr
    (export,) = _calls(tmp_path, "log_dir=")
    sequence = "kesai-20260716_143503_01-00425015"  # it ends in a digit of the start time, which AlpaSim needs
    assert export.split()[:5] == [
        "log_dir=/logs/20260716_143503_01",
        f"output_dir={tmp_path}/work/kesai-20260716_143503_01-00425015-030/ncore",
        f"config.sequence_id={sequence}",
        "config.start_s=0.000",
        "config.duration_s=30.000",
    ]
    assert f" config.cameras=[{','.join(CAMERAS)}] " in export and "lidar_side_right]" in export
    assert " config.rolling_shutter_us=30559" in export  # our cameras' readout; py123d's default is a global shutter
    (train,) = _calls(tmp_path, "main")
    assert f"/ncore/{sequence}/{sequence}.json " in train


def _calls(tmp_path: Path, command: str) -> list[str]:
    return [c for c in (tmp_path / "calls.txt").read_text().splitlines() if c.startswith(command)]


def test_training_validates_and_its_metrics_are_kept(run, tmp_path: Path) -> None:
    assert run().returncode == 0
    (train,) = _calls(tmp_path, "main")
    assert " mode=trainval " in f"{train} " and "exclude_every_n_frames" not in train
    assert (tmp_path / "out" / "clip" / "validation.yaml").read_text() == "test/psnr: 27.5\n"


def test_training_leaves_out_our_own_car_in_every_camera(run, tmp_path: Path) -> None:
    assert run().returncode == 0
    (train,) = _calls(tmp_path, "main")
    (overrides,) = [a for a in train.split() if a.startswith("++dataset.camera_mask_overrides=")]
    masks = dict(item.split(":") for item in overrides.split("=", 1)[1].strip("{}").split(","))
    assert list(masks) == CAMERAS
    for camera, path in masks.items():
        assert Path(path).name == f"{camera}.png" and Path(path).exists()


@pytest.mark.parametrize("duration_s, step", [("30.000", 2), ("90.000", 2), ("90.100", 3), ("180.000", 4)])
def test_a_long_clip_starts_from_no_more_sweeps_than_90_seconds_have(
    run, tmp_path: Path, duration_s: str, step: int
) -> None:
    assert run(duration_s=duration_s).returncode == 0
    (train,) = _calls(tmp_path, "main")
    for layer in ("background", "road"):
        assert f" model.layers.{layer}.initialization.step_frame={step} " in f"{train} "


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


def test_mirror_score_validates_the_mirrored_checkpoint(run, tmp_path: Path) -> None:
    assert run(MIRROR_SCORE="1", HOLDOUT="10").returncode == 0
    work, out = tmp_path / "work" / "clip", tmp_path / "out" / "clip"
    # the tool goes into the work folder, the only folder of ours the container sees, and runs on the trained model
    assert _calls(tmp_path, "run-script") == [f"run-script {work}/mirror_vehicles.py"]
    assert (work / "mirror_vehicles.py").read_text() == (SCRIPT.parent / "mirror_vehicles.py").read_text()
    assert (work / "mirror.ckpt").read_text() == "mirrored trained dynamic_rigids 0.1\n"
    # then the training's validation, on the held-out frames, of the mirrored model
    train, mirror = _calls(tmp_path, "main")
    assert f" mode=val resume={work}/mirror.ckpt " in f"{mirror} " and f" out_dir={work}/mirror " in f"{mirror} "
    assert "exclude_every_n_frames=10" in mirror and "dataset.val_camera_frame_step=10" in mirror
    assert (out / "validation_mirror.yaml").read_text() == "test/psnr: 21.0\n"
    assert (out / "validation.yaml").read_text() == "test/psnr: 27.5\n"
    assert list(json.loads((out / "timing.json").read_text()))[-1] == "mirror"


def test_without_mirror_score_nothing_is_mirrored(run, tmp_path: Path) -> None:
    assert run().returncode == 0
    assert _calls(tmp_path, "run-script") == [] and len(_calls(tmp_path, "main")) == 1
    assert not (tmp_path / "out" / "clip" / "validation_mirror.yaml").exists()


def test_a_failed_mirror_score_costs_only_its_file(run, tmp_path: Path) -> None:
    result = run(MIRROR_SCORE="1", FAIL_MIRROR="1")
    out = tmp_path / "out" / "clip"
    assert result.returncode == 0, result.stdout + result.stderr
    assert (out / "scene.usdz").read_text() == "compact\n"
    assert (out / "failed_stages.txt").read_text() == "mirror\n"
    assert not (out / "validation_mirror.yaml").exists()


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
    assert made["kesai"] == "c0ffee"  # the checkout's scripts and presets; "nurec" is the image's code


def test_an_export_alone_goes_to_export_root_and_nothing_else_runs(run, tmp_path: Path) -> None:
    exports = tmp_path / "exports"
    result = run(EXPORT_ONLY="1", EXPORT_ROOT=str(exports), KEEP_WORK="0", AT_EXPORT="sleep 1")  # >= 1 sample
    assert result.returncode == 0, result.stdout + result.stderr
    assert [c.split()[0] for c in (tmp_path / "calls.txt").read_text().splitlines()] == [
        "log_dir=/logs/20260716_143503_01"
    ]
    assert sorted(p.name for p in exports.iterdir()) == ["clip"]  # no copy of it left half-way
    staged = exports / "clip"
    assert (staged / "ncore" / "clip" / "clip.json").exists()
    assert [line.split()[0] for line in (staged / "stages.txt").read_text().splitlines()] == ["export"]
    assert {line.split()[1] for line in (staged / "samples.txt").read_text().splitlines()} == {"0"}  # no GPU of its own
    assert "exported: " in (staged / "log.txt").read_text()
    assert not (tmp_path / "out").exists() and not (tmp_path / "work" / "clip").exists()
    again = run(EXPORT_ONLY="1", EXPORT_ROOT=str(exports))
    assert again.returncode == 0 and "exported already" in again.stdout
    assert len((tmp_path / "calls.txt").read_text().splitlines()) == 1


def test_a_staged_export_is_copied_not_exported_again_and_removed_with_the_scene(run, tmp_path: Path) -> None:
    exports = tmp_path / "exports"
    assert run(EXPORT_ONLY="1", EXPORT_ROOT=str(exports)).returncode == 0
    result = run(EXPORT_ROOT=str(exports))
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_calls(tmp_path, "log_dir=")) == 1  # the export job's only
    (train,) = _calls(tmp_path, "main")
    assert f"dataset.path={tmp_path}/work/clip/ncore/clip/clip.json " in train  # its own copy on the node's disk
    out = tmp_path / "out" / "clip"
    assert list(json.loads((out / "timing.json").read_text()))[:3] == ["export", "fetch", "aux"]
    assert "exported: " in (out / "log.txt").read_text()  # the export job's log comes first
    assert not (exports / "clip").exists()


def test_keep_export_leaves_the_staged_export_for_the_next_variant(run, tmp_path: Path) -> None:
    exports = tmp_path / "exports"
    assert run(EXPORT_ONLY="1", EXPORT_ROOT=str(exports)).returncode == 0
    assert run(EXPORT_ROOT=str(exports), KEEP_EXPORT="1").returncode == 0
    assert (exports / "clip" / "ncore" / "clip" / "clip.json").exists()


def test_a_failed_reconstruction_keeps_the_staged_export(run, tmp_path: Path) -> None:
    exports = tmp_path / "exports"
    assert run(EXPORT_ONLY="1", EXPORT_ROOT=str(exports)).returncode == 0
    assert run(EXPORT_ROOT=str(exports), AT_TRAIN="exit 1").returncode != 0
    assert (exports / "clip" / "ncore" / "clip" / "clip.json").exists()


def test_an_export_of_other_code_is_exported_again_and_replaces_the_old_one(run, tmp_path: Path) -> None:
    # e.g. a clip that failed on an exporter bug, sent again after the fix: its old export still waits
    exports = tmp_path / "exports"
    assert run(EXPORT_ONLY="1", EXPORT_ROOT=str(exports), PY123D_COMMIT="old").returncode == 0
    again = run(EXPORT_ONLY="1", EXPORT_ROOT=str(exports), PY123D_COMMIT="new")
    assert again.returncode == 0, again.stdout + again.stderr
    assert len(_calls(tmp_path, "log_dir=")) == 2
    assert (exports / "clip" / "export_id.txt").read_text().startswith("py123d new ")
    assert [p.name for p in exports.iterdir()] == ["clip"]
    assert run(EXPORT_ROOT=str(exports), PY123D_COMMIT="new").returncode == 0
    assert len(_calls(tmp_path, "log_dir=")) == 2  # the new one is used


def test_the_reconstruction_never_trains_on_an_export_of_other_labels(run, tmp_path: Path) -> None:
    exports = tmp_path / "exports"
    assert run(EXPORT_ONLY="1", EXPORT_ROOT=str(exports), log="20260716_143503_02").returncode == 0
    result = run(EXPORT_ROOT=str(exports))
    assert result.returncode == 0, result.stdout + result.stderr
    (_, own) = _calls(tmp_path, "log_dir=")
    assert own.startswith("log_dir=/logs/20260716_143503_01 ")
    assert "exporting here" in result.stdout
    assert (exports / "clip").exists()  # not its own: left for the task it belongs to


def test_a_reconstruction_that_finds_no_export_says_it_exports_itself(run, tmp_path: Path) -> None:
    result = run(EXPORT_ROOT=str(tmp_path / "exports"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "exporting here" in result.stdout and len(_calls(tmp_path, "log_dir=")) == 1


@pytest.mark.parametrize(
    "duration_s, scale", [("20.000", "1.00"), ("30.000", "1.00"), ("45.000", "1.50"), ("119.960", "4.00")]
)
def test_a_long_clip_trains_with_the_budget_of_its_30_second_pieces(
    run, tmp_path: Path, duration_s: str, scale: str
) -> None:
    assert run(duration_s=duration_s).returncode == 0
    for call in _calls(tmp_path, "main") + _calls(tmp_path, "export-parsed-config"):
        assert f" kesai_budget.scale={scale} " in f"{call} "
