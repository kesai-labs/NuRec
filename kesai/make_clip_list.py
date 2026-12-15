# SPDX-License-Identifier: Apache-2.0
"""The clip list of the KE:SAI reconstructions: one line per autolabelled clip, longest first, for the SLURM array
(task i takes line i + 1). Usage: make_clip_list.py LABEL_ROOT OUT.tsv [--min-speed-mps 1.0]

LABEL_ROOT holds the label logs of one autolabeler run, ``<LABEL_ROOT>/logs/<split>/<log>``. A label log's clip is
the span of its box frames. A line is ``clip_id  label_log  start_s  duration_s``; ``start_s`` counts from the log's
first ego pose, as ``labeler nurec-export`` takes it, and ``clip_id`` is the sequence id that export writes. A clip
is left out, with its reason in ``OUT.skipped.tsv``, if its labels have no ``box_attributes.parquet`` (labelled
before ``confident`` existed), if the car drives slower than ``--min-speed-mps`` on average, or if one of the 8 wide
cameras or 5 LiDARs has no frame for more than 0.5 s inside it. Runs in the autolabeler's environment (pyarrow).
"""

import argparse

from pathlib import Path

import numpy as np
import pyarrow as pa


CAMERAS = ("ftcam_f0", "ftcam_l0", "ftcam_r0", "ftcam_l1", "ftcam_r1", "ftcam_l2", "ftcam_r2", "ftcam_b0")
LIDARS = ("lidar_top", "lidar_front", "lidar_back", "lidar_side_left", "lidar_side_right")
MAX_GAP_US = 500_000


def _column(log: Path, table: str, column: str) -> np.ndarray:
    """One column of a log table, read from a memory map (a LiDAR table's point data is never loaded); a fixed-size
    list column comes as one row per entry."""
    with pa.memory_map(str(log / f"{table}.arrow")) as source:
        values = pa.ipc.open_file(source).read_all()[f"{table}.{column}"].combine_chunks()
    if pa.types.is_fixed_size_list(values.type):
        return values.flatten().to_numpy().reshape(len(values), values.type.list_size)
    return values.to_numpy()


def clip_of(log: Path, min_speed_mps: float) -> tuple[str, float, float] | str:
    """``(clip_id, start_s, duration_s)`` of a label log, or why it is left out."""
    if not (log / "box_attributes.parquet").exists():
        return "no box_attributes.parquet"
    frames = _column(log, "box_detections_se3", "timestamp_us")
    start, end = int(frames.min()), int(frames.max())
    ego_ts = _column(log, "ego_state_se3", "timestamp_us")
    position = _column(log, "ego_state_se3", "imu_se3")[:, :3]
    inside = (ego_ts >= start) & (ego_ts <= end)
    speed = np.linalg.norm(np.diff(position[inside], axis=0), axis=1).sum() / ((end - start) / 1e6)
    if speed < min_speed_mps:
        return f"mean speed {speed:.1f} m/s"
    for sensor in [f"camera.{c}" for c in CAMERAS] + [f"lidar.{lidar}" for lidar in LIDARS]:
        if not (log / f"{sensor}.arrow").exists():
            return f"no {sensor}"
        ts = _column(log, sensor, "timestamp_us")
        gap = np.diff(np.concatenate([[start], ts[(ts > start) & (ts < end)], [end]])).max()
        if gap > MAX_GAP_US:
            return f"{sensor}: {gap / 1e6:.1f} s without frames"
    start_s = (start - int(ego_ts[0])) / 1e6
    return f"kesai-{log.name}-{round(start_s * 1000):08d}", start_s, (end - start) / 1e6


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("label_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--min-speed-mps", type=float, default=1.0)
    args = parser.parse_args(argv)
    clips, skipped = [], []
    for log in sorted(args.label_root.glob("logs/*/*/box_detections_se3.arrow")):
        clip = clip_of(log.parent, args.min_speed_mps)
        if isinstance(clip, str):
            skipped.append(f"{log.parent}\t{clip}\n")
        else:
            clips.append((clip[2], f"{clip[0]}\t{log.parent}\t{clip[1]:.3f}\t{clip[2]:.3f}\n"))
    args.out.write_text("".join(line for _, line in sorted(clips, key=lambda c: -c[0])))
    args.out.with_suffix(".skipped.tsv").write_text("".join(skipped))
    print(f"{len(clips)} clips, {sum(d for d, _ in clips) / 3600:.1f} h -> {args.out}; {len(skipped)} left out")


if __name__ == "__main__":
    main()
