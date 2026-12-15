# SPDX-License-Identifier: Apache-2.0
"""The clip list of the KE:SAI reconstructions (``make_clip_list.py``): one line per autolabelled clip that can be
reconstructed, longest first; every other label log with its reason. Runs in the autolabeler's environment (pyarrow).
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from make_clip_list import main


CAMERAS = ("ftcam_f0", "ftcam_l0", "ftcam_r0", "ftcam_l1", "ftcam_r1", "ftcam_l2", "ftcam_r2", "ftcam_b0")
LIDARS = ("lidar_top", "lidar_front", "lidar_back", "lidar_side_left", "lidar_side_right")


def _write(path: Path, columns: dict[str, pa.Array]) -> None:
    table = pa.table(columns)
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)


def _label_log(root: Path, name: str, duration_s: float, speed_mps: float, gap_s: tuple[str, float] | None = None,
               attributes: bool = True) -> Path:  # fmt: skip
    """A label log whose recording starts 1 s before its box frames (10 Hz for ``duration_s``) and ends 1 s after
    them; the car drives straight at ``speed_mps``; ``gap_s``: a sensor without frames for 1 s from that time."""
    log = root / "logs" / "kesai_train" / name
    log.mkdir(parents=True)
    ego_us = np.arange(0, int((duration_s + 2) * 1e6) + 1, 10_000)
    imu = np.zeros((len(ego_us), 7))
    imu[:, 0] = speed_mps * ego_us / 1e6
    imu[:, 3] = 1.0
    _write(log / "ego_state_se3.arrow", {"ego_state_se3.timestamp_us": pa.array(ego_us),
                                        "ego_state_se3.imu_se3": pa.FixedSizeListArray.from_arrays(imu.ravel(), 7)})  # fmt: skip
    frames_us = np.arange(0, int((duration_s + 2) * 1e6) + 1, 100_000)
    for sensor in [f"camera.{c}" for c in CAMERAS] + [f"lidar.{lidar}" for lidar in LIDARS]:
        ts = frames_us
        if gap_s and gap_s[0] == sensor:
            ts = ts[(ts <= gap_s[1] * 1e6) | (ts >= (gap_s[1] + 1) * 1e6)]
        _write(log / f"{sensor}.arrow", {f"{sensor}.timestamp_us": pa.array(ts)})
    boxes_us = frames_us[(frames_us >= 1_000_000) & (frames_us <= (duration_s + 1) * 1e6)]
    _write(log / "box_detections_se3.arrow", {"box_detections_se3.timestamp_us": pa.array(boxes_us)})
    if attributes:
        pq.write_table(pa.table({"timestamp_us": pa.array(boxes_us), "track_token": ["a"] * len(boxes_us),
                                 "confident": [True] * len(boxes_us)}), log / "box_attributes.parquet")  # fmt: skip
    return log


def test_driving_clips_come_longest_first(tmp_path: Path) -> None:
    root = tmp_path / "labels"
    short = _label_log(root, "20260716_100000_01", 30.0, 8.0)
    long = _label_log(root, "20260716_110000_01", 60.0, 8.0)

    main([str(root), str(tmp_path / "clips.tsv")])

    assert [line.split("\t") for line in (tmp_path / "clips.tsv").read_text().splitlines()] == [
        ["kesai-20260716_110000_01-00001000", str(long), "1.000", "60.000"],
        ["kesai-20260716_100000_01-00001000", str(short), "1.000", "30.000"],
    ]
    assert (tmp_path / "clips.skipped.tsv").read_text() == ""


def test_a_standing_clip_a_sensor_gap_and_missing_attributes_are_left_out_with_their_reason(tmp_path: Path) -> None:
    root = tmp_path / "labels"
    standing = _label_log(root, "20260716_120000_01", 30.0, 0.2)
    gap = _label_log(root, "20260716_130000_01", 30.0, 8.0, gap_s=("camera.ftcam_l1", 10.0))
    unlabelled = _label_log(root, "20260716_140000_01", 30.0, 8.0, attributes=False)

    main([str(root), str(tmp_path / "clips.tsv")])

    assert (tmp_path / "clips.tsv").read_text() == ""
    skipped = dict(line.split("\t") for line in (tmp_path / "clips.skipped.tsv").read_text().splitlines())
    assert skipped == {
        str(standing): "mean speed 0.2 m/s",
        str(gap): "camera.ftcam_l1: 1.0 s without frames",
        str(unlabelled): "no box_attributes.parquet",
    }
