# SPDX-License-Identifier: Apache-2.0
"""What reconstruct_array.sbatch hands to reconstruct_clip.sh, and which folders on the node it deletes."""

import os
import subprocess

from pathlib import Path

import pytest


SCRIPT = Path(__file__).parent / "reconstruct_array.sbatch"
REPO = Path(__file__).parents[1]


@pytest.fixture
def run(tmp_path: Path):
    """Runs array task 0 as job 7, with a stand-in for reconstruct_clip.sh and for squeue, which knows job 8."""
    (tmp_path / "submit" / "kesai").mkdir(parents=True)
    clip = tmp_path / "submit" / "kesai" / "reconstruct_clip.sh"
    clip.write_text(f'#!/bin/sh\nmkdir -p "$WORK"\nenv > {tmp_path}/env.txt\necho "$@" > {tmp_path}/args.txt\n')
    clip.chmod(0o755)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "squeue").write_text('#!/bin/sh\n[ -z "$SQUEUE_FAILS" ] || exit 1\nprintf "7\\n8\\n"\n')
    (tmp_path / "bin" / "squeue").chmod(0o755)
    (tmp_path / "bin" / "apptainer").write_text(f'#!/bin/sh\necho "$*" >> {tmp_path}/apptainer.txt\n')
    (tmp_path / "bin" / "apptainer").chmod(0o755)
    (tmp_path / "submit" / "kesai" / "reconstruct_array.sbatch").symlink_to(SCRIPT)
    checkout = ["git", "-C", str(tmp_path / "submit"), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(tmp_path / "submit")], check=True)  # the NuRec checkout, a stand-in
    subprocess.run([*checkout, "commit", "-q", "--allow-empty", "-m", "presets"], check=True)
    (tmp_path / "node").mkdir()
    weights = tmp_path / "sif" / "torch" / "hub" / "checkpoints" / "alexnet-owt-7be5be79.pth"
    weights.parent.mkdir(parents=True)
    weights.touch()
    for image in ("nurec-run", "nurec-tools"):
        (tmp_path / "sif" / f"{image}.sif.sha256").write_text(f"abc  {image}.sif\n")
    (tmp_path / "sif" / "nurec-commit.txt").write_text("1234\n")
    (tmp_path / "clips.tsv").write_text("clipA\t/labels/logA\t0.000\t30.000\n")

    def _run(script: Path = SCRIPT, **extra: str) -> subprocess.CompletedProcess:
        env = {
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "USER": os.environ.get("USER", "user"),
            "SLURM_SUBMIT_DIR": str(tmp_path / "submit"),
            "SLURM_ARRAY_TASK_ID": "0",
            "SLURM_JOB_ID": "7",
            "SLURM_CPUS_PER_TASK": "60",
            "NODE_TMP": str(tmp_path / "node"),
            "CLIPS": str(tmp_path / "clips.tsv"),
            "OUT_ROOT": str(tmp_path / "out"),
            "SIF_DIR": str(tmp_path / "sif"),
            "PY123D": str(REPO),
            **extra,
        }
        return subprocess.run(["bash", script], env=env, capture_output=True, text=True)

    return _run


def test_the_work_folder_is_the_jobs_own_whatever_the_shell_exports(run, tmp_path: Path) -> None:
    mine = tmp_path / "my_workspace"
    mine.mkdir()
    (mine / "thesis.tex").touch()
    result = run(WORK=str(mine))
    assert result.returncode == 0, result.stderr
    assert (mine / "thesis.tex").exists()
    assert f"WORK={tmp_path}/node/kesai-nurec-7\n" in (tmp_path / "env.txt").read_text()
    assert list((tmp_path / "node").iterdir()) == []  # its own folder is gone at the end
    assert (tmp_path / "args.txt").read_text() == f"clipA /labels/logA 0.000 30.000 {tmp_path}/out\n"


@pytest.mark.parametrize(
    "squeue_fails, left",
    [("", ["kesai-nurec-8", "other"]), ("1", ["kesai-nurec-6", "kesai-nurec-8", "other"])],
)
def test_folders_of_killed_jobs_are_removed_and_those_of_live_jobs_kept(
    run, tmp_path: Path, squeue_fails: str, left: list[str]
) -> None:
    for name in ("kesai-nurec-6", "kesai-nurec-8", "other"):  # 6 was killed; without squeue's answer nothing goes
        (tmp_path / "node" / name).mkdir()
    assert run(SQUEUE_FAILS=squeue_fails).returncode == 0
    assert sorted(p.name for p in (tmp_path / "node").iterdir()) == left


def test_nurec_runs_from_its_own_folder_in_the_image(run, tmp_path: Path) -> None:
    assert run().returncode == 0
    env = dict(line.split("=", 1) for line in (tmp_path / "env.txt").read_text().splitlines() if "=" in line)
    assert "--pwd /app/run.runfiles/_main " in env["RUN_NUREC"]


@pytest.mark.parametrize("cpus, threads", [("60", "40"), ("16", "16")])
def test_the_lidar_workers_fit_the_jobs_memory(run, tmp_path: Path, cpus: str, threads: str) -> None:
    assert run(SLURM_CPUS_PER_TASK=cpus).returncode == 0
    assert f"\nTHREADS={threads}\n" in (tmp_path / "env.txt").read_text()


def test_py123d_s_own_environment_exports(run, tmp_path: Path) -> None:
    assert run().returncode == 0
    env = dict(line.split("=", 1) for line in (tmp_path / "env.txt").read_text().splitlines() if "=" in line)
    assert env["RUN_EXPORT"] == f"{REPO}/.venv/bin/py123d-export-ncore"
    assert env["RUN_PY"] == f"{REPO}/.venv/bin/python"


def test_the_shells_python_packages_stay_out_of_the_job(run, tmp_path: Path) -> None:
    assert run(PYTHONPATH="/home/me/another_py123d/src").returncode == 0
    assert "PYTHONPATH" not in (tmp_path / "env.txt").read_text()


def test_a_missing_commit_stops_the_task(run, tmp_path: Path) -> None:
    (tmp_path / "sif" / "nurec-commit.txt").unlink()
    assert run().returncode != 0
    assert not (tmp_path / "args.txt").exists()


def _env(tmp_path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in (tmp_path / "env.txt").read_text().splitlines() if "=" in line)


@pytest.mark.parametrize("clip_fails", [False, True])
def test_nurec_runs_in_one_container_for_the_whole_job(run, tmp_path: Path, clip_fails: bool) -> None:
    # every new mount of the image starts with an empty file cache: about 4 s per NuRec start on the cluster
    if clip_fails:
        clip = tmp_path / "submit" / "kesai" / "reconstruct_clip.sh"
        clip.write_text(clip.read_text() + "exit 1\n")
    assert (run().returncode != 0) == clip_fails
    instance = "kesai-nurec-7-0"
    assert _env(tmp_path)["RUN_NUREC"] == f"apptainer run --pwd /app/run.runfiles/_main instance://{instance}"
    calls = (tmp_path / "apptainer.txt").read_text().splitlines()
    work, torch = f"{tmp_path}/node/kesai-nurec-7", f"{tmp_path}/sif/torch"
    presets = f"{tmp_path}/submit/configs/apps/kesai:/app/run.runfiles/_main/configs/apps/kesai:ro"
    image = f"{tmp_path}/sif/nurec-run.sif"
    assert f"instance start --nv --bind {work} --bind {torch} --bind {presets} {image} {instance}" in calls
    assert calls[-1] == f"instance stop {instance}"  # also after a failure


def test_the_checkouts_commit_goes_with_the_scene(run, tmp_path: Path) -> None:
    # the presets and the scripts come from the checkout, the NuRec code from the image (NUREC_COMMIT)
    assert run().returncode == 0
    head = subprocess.run(["git", "-C", str(tmp_path / "submit"), "rev-parse", "HEAD"], capture_output=True, text=True)
    assert _env(tmp_path)["KESAI_COMMIT"] == head.stdout.strip()


def test_the_container_reads_the_kesai_presets_of_the_checkout(run, tmp_path: Path) -> None:
    # the image keeps the presets of the commit it was built from (e472007 on the cluster): the budget per 30 s of
    # 6482ea9 would never reach the training, and commits.json would name a commit whose presets did not run
    assert run().returncode == 0
    start = [
        call for call in (tmp_path / "apptainer.txt").read_text().splitlines() if call.startswith("instance start")
    ]
    assert f"--bind {tmp_path}/submit/configs/apps/kesai:/app/run.runfiles/_main/configs/apps/kesai:ro" in start[0]


def test_the_export_array_exports_only_and_starts_no_container(run, tmp_path: Path) -> None:
    exports = SCRIPT.parent / "export_array.sbatch"
    assert run(script=exports).returncode != 0  # without EXPORT_ROOT the reconstructions would not find the exports
    result = run(script=exports, EXPORT_ROOT=str(tmp_path / "exports"))
    assert result.returncode == 0, result.stderr
    assert _env(tmp_path)["EXPORT_ONLY"] == "1"
    assert (tmp_path / "args.txt").read_text() == f"clipA /labels/logA 0.000 30.000 {tmp_path}/out\n"
    assert not (tmp_path / "apptainer.txt").exists()
    header = [line for line in exports.read_text().splitlines() if line.startswith("#SBATCH")]
    assert "#SBATCH --requeue" in header and not [line for line in header if "--gres" in line]
