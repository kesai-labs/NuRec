# SPDX-License-Identifier: Apache-2.0
"""Mirror pairs of vehicle Gaussians: each Gaussian with the one of its own vehicle nearest to its mirror image."""

import math

import torch

from nurec.libs.losses.models.vehicle_symmetry import covariances, mirror_pairs, mirror_rotations_wxyz


LIMIT_M = 0.1


def _half_vehicle(n: int = 40) -> torch.Tensor:
    """n points of one side of a vehicle, 0.3-1.0 m from its centre line and at least 0.25 m from each other, so the
    nearest point to a point's mirror image is that image itself."""
    xs, ys, zs = (-1.5, -0.75, 0.0, 0.75), (0.3, 0.65, 1.0), (0.2, 0.7, 1.2)
    return torch.tensor([[x, y, z] for x in xs for y in ys for z in zs])[:n]


def _vehicle() -> torch.Tensor:
    """A mirror-symmetric vehicle: rows k and k + n are mirror images of each other."""
    half = _half_vehicle()
    return torch.cat([half, half * torch.tensor([1.0, -1.0, 1.0])])


def _pairs(rows_i: torch.Tensor, rows_j: torch.Tensor) -> set[tuple[int, int]]:
    return set(zip(rows_i.tolist(), rows_j.tolist()))


def test_a_mirrored_vehicle_pairs_each_point_with_its_mirror() -> None:
    points = _vehicle()
    n = len(points) // 2
    pairs = mirror_pairs(points, torch.zeros(2 * n, dtype=torch.int64), 1, LIMIT_M)
    assert _pairs(pairs.i, pairs.j) == {(k, k + n) for k in range(n)} | {(k + n, k) for k in range(n)}
    assert pairs.plane_offsets.tolist() == [0.0]


def test_pairs_never_cross_vehicles() -> None:
    points = _vehicle()  # two vehicles in the same place, as two boxes' frames can be
    track_ids = torch.tensor([0] * len(points) + [1] * len(points))
    pairs = mirror_pairs(points.repeat(2, 1), track_ids, 2, LIMIT_M)
    assert len(pairs.i) == 2 * len(points)
    assert torch.equal(track_ids[pairs.i], track_ids[pairs.j])


def test_the_plane_of_a_vehicle_shifted_in_its_box_is_found() -> None:
    # 4 cm: the two sides of the shifted vehicle are 8 cm from each other's mirror images about the box's centre
    # line, within the limit; the start mirrors the LiDAR points about that line, so larger shifts start nowhere
    points = _vehicle() + torch.tensor([0.0, 0.04, 0.0])
    n = len(points) // 2
    pairs = mirror_pairs(points, torch.zeros(2 * n, dtype=torch.int64), 1, LIMIT_M)
    assert abs(pairs.plane_offsets[0].item() - 0.04) < 1e-5
    assert _pairs(pairs.i, pairs.j) == {(k, k + n) for k in range(n)} | {(k + n, k) for k in range(n)}


def test_points_without_a_counterpart_get_no_pair() -> None:
    # vehicle 0: one side only; vehicle 1: a whole vehicle
    one_side, whole = _half_vehicle(), _vehicle()
    track_ids = torch.tensor([0] * len(one_side) + [1] * len(whole))
    pairs = mirror_pairs(torch.cat([one_side, whole]), track_ids, 2, LIMIT_M)
    assert set(track_ids[pairs.i].tolist()) == {1}
    assert pairs.plane_offsets.tolist() == [0.0, 0.0]


def test_a_vehicle_with_one_gaussian_or_none_gives_no_pairs() -> None:
    # vehicle 0 has no Gaussian, vehicle 1 a single one off the centre line, vehicle 2 none either
    pairs = mirror_pairs(torch.tensor([[0.0, 0.5, 0.0]]), torch.tensor([1]), 3, LIMIT_M)
    assert pairs.i.numel() == 0 and pairs.j.numel() == 0
    assert pairs.plane_offsets.tolist() == [0.0, 0.0, 0.0]
    nothing = mirror_pairs(torch.zeros(0, 3), torch.zeros(0, dtype=torch.int64), 3, LIMIT_M)
    assert nothing.i.numel() == 0 and nothing.plane_offsets.tolist() == [0.0, 0.0, 0.0]


def test_the_mirror_of_a_rotation_turns_the_other_way() -> None:
    # 30 degrees about z, wxyz: mirrored left to right it is 30 degrees the other way about z
    half = math.radians(30) / 2
    q = torch.tensor([[math.cos(half), 0.0, 0.0, math.sin(half)]])
    torch.testing.assert_close(mirror_rotations_wxyz(q), torch.tensor([[math.cos(half), 0.0, 0.0, -math.sin(half)]]))


def test_a_mirrored_rotation_mirrors_the_covariance() -> None:
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(8, 4, generator=generator)
    scales = torch.rand(8, 3, generator=generator) + 0.1
    m = torch.diag(torch.tensor([1.0, -1.0, 1.0]))
    torch.testing.assert_close(covariances(mirror_rotations_wxyz(q), scales), m @ covariances(q, scales) @ m)


def test_the_covariance_holds_the_squared_scales_along_the_gaussians_axes() -> None:
    scales = torch.tensor([[0.5, 0.2, 0.1]])
    unrotated = torch.tensor([[2.0, 0.0, 0.0, 0.0]])  # not normalised: the identity once it is
    torch.testing.assert_close(covariances(unrotated, scales), torch.diag(torch.tensor([0.25, 0.04, 0.01]))[None])
    quarter_turn_about_z = torch.tensor([[math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]])
    torch.testing.assert_close(
        covariances(quarter_turn_about_z, scales), torch.diag(torch.tensor([0.04, 0.25, 0.01]))[None]
    )
