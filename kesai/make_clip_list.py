# SPDX-License-Identifier: Apache-2.0
"""The clip list of the KE:SAI reconstructions: one line per clip, longest first, for the SLURM array (task i takes
line i + 1). Usage: make_clip_list.py LABEL_ROOT OUT.tsv [--clip-s 60] [--min-speed-mps 1.0]

LABEL_ROOT holds the label logs of one ``labeler export --confident-only``, ``<LABEL_ROOT>/logs/<split>/<log>``. The
labelled part of a log, the span of its box frames, is cut evenly into the number of clips that brings them closest to
``--clip-s``: up to 1.5 times that length it stays whole, and a 600 s recording gives ten 60 s clips. A line is
``clip_id  label_log  start_s  duration_s``; ``start_s`` counts from the log's first ego pose, as py123d's NCore export
takes it, and ``clip_id`` is the name of the NCore sequence plus the clip's length in seconds.

Left out, with the reason in ``OUT.skipped.tsv``: labels without ``box_attributes.parquet`` or without its
``confident`` column (older recipes), or with unconfident tracks, which would all be reconstructed; clips in which the
car drives slower than ``--min-speed-mps`` on average, or in which one of the 8 wide cameras or 5 LiDARs has no frame
for more than 0.5 s. Runs in py123d's environment (pyarrow).
"""

import argparse

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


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


def clips_of(log: Path, clip_s: float, min_speed_mps: float) -> tuple[list[tuple[str, float, float]], list[str]]:
    """The clips ``(clip_id, start_s, duration_s)`` of a label log, and why the rest of it is left out."""
    if not (log / "box_attributes.parquet").exists():
        return [], ["no box_attributes.parquet"]
    if "confident" not in pq.read_schema(log / "box_attributes.parquet").names:
        return [], ["box_attributes.parquet without confident"]
    if not all(pq.read_table(log / "box_attributes.parquet", columns=["confident"])["confident"].to_pylist()):
        return [], ["unconfident tracks: export the labels with --confident-only"]
    frames = _column(log, "box_detections_se3", "timestamp_us")
    ego_ts = _column(log, "ego_state_se3", "timestamp_us")
    position = _column(log, "ego_state_se3", "imu_se3")[:, :3]
    sensors = {}
    for sensor in [f"camera.{c}" for c in CAMERAS] + [f"lidar.{lidar}" for lidar in LIDARS]:
        if not (log / f"{sensor}.arrow").exists():
            return [], [f"no {sensor}"]
        sensors[sensor] = _column(log, sensor, "timestamp_us")
    n_clips = max(1, round((frames.max() - frames.min()) / 1e6 / clip_s))
    cuts = np.linspace(frames.min(), frames.max(), n_clips + 1).round().astype(np.int64)
    clips, reasons = [], []
    for start, end in zip(cuts[:-1].tolist(), cuts[1:].tolist(), strict=True):
        start_s, duration_s = (start - int(ego_ts[0])) / 1e6, (end - start) / 1e6
        reason = _why_not(start, end, ego_ts, position, sensors, min_speed_mps)
        if reason:
            reasons.append(f"{start_s:.0f} s to {start_s + duration_s:.0f} s: {reason}")
        else:
            clip_id = f"kesai-{log.name}-{round(start_s * 1000):08d}-{round(duration_s):03d}"
            clips.append((clip_id, start_s, duration_s))
    return clips, reasons


def _why_not(start: int, end: int, ego_ts: np.ndarray, position: np.ndarray, sensors: dict[str, np.ndarray],
             min_speed_mps: float) -> str | None:  # fmt: skip
    """Why the clip between two times (microseconds) cannot be reconstructed, or None."""
    inside = (ego_ts >= start) & (ego_ts <= end)
    speed = np.linalg.norm(np.diff(position[inside], axis=0), axis=1).sum() / ((end - start) / 1e6)
    if speed < min_speed_mps:
        return f"mean speed {speed:.1f} m/s"
    for sensor, ts in sensors.items():
        gap = np.diff(np.concatenate([[start], ts[(ts > start) & (ts < end)], [end]])).max()
        if gap > MAX_GAP_US:
            return f"{sensor}: {gap / 1e6:.1f} s without frames"
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("label_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--clip-s", type=float, default=60.0)
    parser.add_argument("--min-speed-mps", type=float, default=1.0)
    args = parser.parse_args(argv)
    lines, skipped = [], []
    for boxes in sorted(args.label_root.glob("logs/*/*/box_detections_se3.arrow")):
        log = boxes.parent
        clips, reasons = clips_of(log, args.clip_s, args.min_speed_mps)
        lines += [(duration_s, f"{clip_id}\t{log}\t{start_s:.3f}\t{duration_s:.3f}\n")
                  for clip_id, start_s, duration_s in clips]  # fmt: skip
        skipped += [f"{log}\t{reason}\n" for reason in reasons]
    args.out.write_text("".join(line for _, line in sorted(lines, key=lambda x: -x[0])))
    args.out.with_suffix(".skipped.tsv").write_text("".join(skipped))
    print(f"{len(lines)} clips, {sum(d for d, _ in lines) / 3600:.1f} h -> {args.out}; {len(skipped)} left out")


if __name__ == "__main__":
    main()
