# SPDX-License-Identifier: Apache-2.0
"""Which pixels count as our own car, on aux archives written with ncore's own store."""

import io

from pathlib import Path

import numpy as np
import pytest

from PIL import Image

from kesai.ego_masks import main
from ncore.impl.data.stores import IndexedTarZarrStore


CLASSES = ["road", "egocar"]
H, W = 100, 200


def _png(image: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(image.astype(np.uint8)).save(out, format="png")
    return out.getvalue()


def write_aux(path: Path, group: str, cameras: dict[str, dict[str, np.ndarray]], **attributes) -> None:
    """An aux archive of one image per camera and frame, as NuRec's aux tool lays it out."""
    with IndexedTarZarrStore(str(path), mode="w") as store:
        root = store.create_root_group({"sequence_id": "clip"}).create_group("aux").create_group(group)
        for name, frames in cameras.items():
            camera = root.create_group(name, attributes=attributes)
            for key, image in frames.items():
                camera.create_bytes_array(key, _png(image), attributes={"format": "png"})
        store.consolidate()


@pytest.fixture
def mask(tmp_path: Path):
    """The mask of camera "cam" from its "own car" areas per frame and NuRec's own ego mask."""

    def _mask(own_car: list[list[tuple[slice, slice]]], estimated: tuple[slice, slice] | None = None) -> np.ndarray:
        frames = {}
        for i, areas in enumerate(own_car):
            labels = np.zeros((H, W))
            for area in areas:
                labels[area] = CLASSES.index("egocar")
            frames[str(1000 + i)] = labels
        ego = np.zeros((H, W))
        if estimated:
            ego[estimated] = 255
        write_aux(tmp_path / "clip.aux.sseg.zarr.itar", "semantic_segmentation", {"cam": frames}, stuff_classes=CLASSES)
        # "0" is the estimate over all frames, next to those of single frames
        estimates = {"cam": {"0": ego, "1000": np.full((H, W), 255)}}
        write_aux(tmp_path / "clip.aux.egomask.zarr.itar", "egomask", estimates)
        main([str(tmp_path), str(tmp_path / "masks"), "cam"])
        return np.asarray(Image.open(tmp_path / "masks" / "cam.png"))

    return _mask


BUMPER, OTHER = np.s_[80:100, 50:150], np.s_[0:20, 0:40]


def test_own_car_in_half_the_frames_is_masked_and_a_rarer_label_is_not(mask) -> None:
    result = mask([[BUMPER, OTHER], [BUMPER], [], []])  # every frame is read: 2 of 4 and 1 of 4
    assert (result[BUMPER] == 255).all() and (result[OTHER] == 0).all()


def test_an_area_inside_the_image_is_not_our_car(mask) -> None:  # our own car always reaches the image border
    assert (mask([[np.s_[40:60, 80:120]]]) == 0).all()


def test_nurecs_own_estimate_is_kept(mask) -> None:
    hood = np.s_[60:100, 0:200]
    assert (mask([[BUMPER]], estimated=hood)[hood] == 255).all()
