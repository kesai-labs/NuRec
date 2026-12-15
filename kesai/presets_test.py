# SPDX-License-Identifier: Apache-2.0
"""Settings without which no KE:SAI clip finishes its training."""

from pathlib import Path

import yaml


PRESET = yaml.safe_load((Path(__file__).parents[1] / "configs/apps/kesai/car2sim_8cam_5lidar.yaml").read_text())


def test_no_lidar_firing_patterns() -> None:
    # NuRec looks for a sweep that keeps the rays without a return, KE:SAI logs have none, and it raises when it
    # saves the trained scene, before the checkpoint is written
    assert PRESET["checkpoint"]["artifact"]["firing_patterns"]["enabled"] is False


def test_the_gaussians_start_from_every_second_sweep() -> None:
    # all sweeps of 5 LiDARs over 30 s are 354 million points on the GPU at once: out of memory at 32 GB
    layers = PRESET["model"]["layers"]
    assert {name: layers[name]["initialization"]["step_frame"] for name in layers} == {"background": 2, "road": 2}
