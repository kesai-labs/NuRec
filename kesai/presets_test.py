# SPDX-License-Identifier: Apache-2.0
"""Settings without which no KE:SAI clip finishes its training."""

import os

from pathlib import Path

import pytest
import yaml

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


PRESET = yaml.safe_load((Path(__file__).parents[1] / "configs/apps/kesai/car2sim_8cam_5lidar.yaml").read_text())


def test_no_lidar_firing_patterns() -> None:
    # NuRec looks for a sweep that keeps the rays without a return, KE:SAI logs have none, and it raises when it
    # saves the trained scene, before the checkpoint is written
    assert PRESET["checkpoint"]["artifact"]["firing_patterns"]["enabled"] is False


def test_the_gaussians_start_from_every_second_sweep() -> None:
    # all sweeps of 5 LiDARs over 30 s are 354 million points on the GPU at once: out of memory at 32 GB
    layers = PRESET["model"]["layers"]
    assert {name: layers[name]["initialization"]["step_frame"] for name in ("background", "road")} == {
        "background": 2,
        "road": 2,
    }


def _compose(preset: str, *overrides: str):
    """The preset as NuRec composes it, with the two of NuRec's resolvers it uses (nurec/config/resolvers.py)."""
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("add", lambda a, b: a + b, replace=True)
    with initialize_config_dir(config_dir=os.fspath(Path(__file__).parents[1] / "configs"), version_base=None):
        return compose(config_name=f"apps/kesai/{preset}", overrides=list(overrides))


@pytest.mark.parametrize("preset, steps, gaussians", [("car2sim_8cam_5lidar", 30000, 2_000_000),
                                                      ("car2sim_8cam_5lidar_60k", 60000, 3_000_000)])  # fmt: skip
@pytest.mark.parametrize("scale", [1, 4])
def test_a_clip_gets_the_steps_and_gaussians_of_its_30_second_pieces(
    preset: str, steps: int, gaussians: int, scale: int
) -> None:
    # 120 s with the budget of 30 s: each training image was seen 3.5 times instead of 14, and the scene blurred
    cfg = _compose(preset, f"kesai_budget.scale={scale}")
    n = steps * scale
    assert cfg.dataset.n_samples_per_epoch == n
    assert cfg.model.post_processing.b.scheduler_decay_max_steps == n  # PPISP decays over the whole run
    add = cfg.model.strategy.add  # MCMC grows from 2/3 of the run until 5,000 steps past its end
    assert (add.max_n_gaussians, add.start_iteration, add.end_iteration) == (gaussians * scale, n * 2 // 3, n + 5000)
    assert cfg.model.strategy.relocate.end_iteration == n + 5000
    # MCMC grows the background only from 2/3 of the run and never the road: until then the starting counts are all
    # there is, spread over the whole drive (H10's counts per 30 s)
    layers = cfg.model.layers
    background, road = layers.background.initialization, layers.road.initialization
    assert (background.num_point_cloud_points, background.num_near_points, background.num_far_points) == (
        850_000 * scale,
        100_000 * scale,
        100_000 * scale,
    )
    assert (road.num_point_cloud_points, road.num_random_points) == (400_000 * scale, 100_000 * scale)
    assert layers.dynamic_rigids.fourier_freeze_until_step == 10000 * scale  # each vehicle's warm-up, as in 30 s


@pytest.mark.parametrize("preset", ["car2sim_8cam_5lidar", "car2sim_8cam_5lidar_60k"])
def test_vehicle_symmetry_is_off_until_its_benchmark_decides(preset: str) -> None:
    # kesai/vehicle_symmetry_design.md: it goes in only if the vehicles' hidden side scores 1 dB better and their seen
    # side at most 0.1 dB worse on the 120 s clip
    cfg = _compose(preset)
    symmetry = cfg.loss.vehicle_symmetry
    assert symmetry.lambda_ == 0
    assert symmetry.layer_name == "dynamic_rigids"
    # pairs found again after each relocation, which reuses rows, and only once relocations have started
    relocate = cfg.model.strategy.relocate
    assert symmetry.pair_every == relocate.frequency
    assert symmetry.start_step > relocate.start_iteration


def test_vehicle_symmetry_can_be_switched_on_from_the_command_line() -> None:
    cfg = _compose("car2sim_8cam_5lidar", "loss.vehicle_symmetry.lambda_=0.1")
    assert cfg.loss.vehicle_symmetry.lambda_ == 0.1
