# SPDX-License-Identifier: Apache-2.0
"""Mirror pairs of vehicle Gaussians, for the vehicle_symmetry loss.

A vehicle's Gaussians sit in its box frame: origin at the box centre, y across the vehicle. Its mirror plane is
y = b, with b the vehicle's own offset, as a label box is not always centred on the vehicle. Each Gaussian is paired
with the Gaussian of the same vehicle nearest to its mirror image; pairs farther apart than a limit are left out, so
a part without a counterpart on the other side is not paired across the vehicle.
"""

from typing import NamedTuple

import torch

from nurec.utils.knn import knn_points


class MirrorPairs(NamedTuple):
    i: torch.Tensor  # [P] int64 rows
    j: torch.Tensor  # [P] int64 rows: the Gaussian nearest to the mirror image of row i
    plane_offsets: torch.Tensor  # [T] mirror plane y = b of each vehicle


def mirror_positions(positions: torch.Tensor, track_ids: torch.Tensor, plane_offsets: torch.Tensor) -> torch.Tensor:
    """Positions [N, 3] mirrored about their vehicle's plane: y -> 2 b - y."""
    y = 2 * plane_offsets[track_ids] - positions[:, 1]
    return torch.stack([positions[:, 0], y, positions[:, 2]], dim=1)


@torch.no_grad()
def mirror_pairs(
    positions: torch.Tensor, track_ids: torch.Tensor, n_tracks: int, max_distance_m: float, rounds: int = 2
) -> MirrorPairs:
    """Pairs each Gaussian with its vehicle's Gaussian nearest to its mirror image, within max_distance_m.

    Each round pairs about the current planes, then sets each vehicle's plane to the median of its pairs' midpoints
    (0 for a vehicle without pairs). The planes start at 0, the box's centre line, so a vehicle is found symmetric when
    its two sides lie within the limit of each other's mirror images about that line.
    """
    device = positions.device
    offsets = torch.zeros(n_tracks, dtype=positions.dtype, device=device)
    i = j = torch.zeros(0, dtype=torch.int64, device=device)
    if len(positions) == 0:
        return MirrorPairs(i, j, offsets)

    # one padded cloud per vehicle for knn_points: row order[k] is slot[k] of cloud sorted_ids[k]
    order = torch.argsort(track_ids, stable=True)
    sorted_ids = track_ids[order]
    counts = torch.bincount(sorted_ids, minlength=n_tracks)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(len(order), device=device) - starts[sorted_ids]
    clouds = positions.new_zeros(n_tracks, int(counts.max()), 3)
    clouds[sorted_ids, slot] = positions[order]

    for _ in range(rounds):
        queries = torch.zeros_like(clouds)
        queries[sorted_ids, slot] = mirror_positions(positions[order], sorted_ids, offsets)
        nearest = knn_points(queries, clouds, lengths1=counts, lengths2=counts, K=1)
        within = nearest.dists[sorted_ids, slot, 0] <= max_distance_m**2
        i = order[within]
        j = order[starts[sorted_ids[within]] + nearest.idx[sorted_ids, slot, 0][within]]

        offsets = torch.zeros_like(offsets)
        midpoints = (positions[i, 1] + positions[j, 1]) / 2
        paired_ids = track_ids[i]
        for track in torch.unique(paired_ids).tolist():
            offsets[track] = midpoints[paired_ids == track].median()

    return MirrorPairs(i, j, offsets)


def mirror_rotations_wxyz(rotations_wxyz: torch.Tensor) -> torch.Tensor:
    """The rotations of mirrored Gaussians: M R M for the mirror M = diag(1, -1, 1), (w, x, y, z) -> (w, -x, y, -z)."""
    return rotations_wxyz * rotations_wxyz.new_tensor([1.0, -1.0, 1.0, -1.0])


def covariances(rotations_wxyz: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Covariances [N, 3, 3] = R diag(scales^2) R^T, R from the normalised quaternions."""
    w, x, y, z = (rotations_wxyz / rotations_wxyz.norm(dim=-1, keepdim=True)).unbind(-1)
    rotation = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)
    return rotation @ torch.diag_embed(scales**2) @ rotation.transpose(-1, -2)
