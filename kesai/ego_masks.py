# SPDX-License-Identifier: Apache-2.0
"""One mask of our own car per camera, for NuRec's dataset.camera_mask_overrides (PNG, 255 = our own car).

NuRec's own estimate finds only the hood in the front camera. The rear, corner and side cameras see the car too, and
without a mask the training builds it into the scene. A pixel is our own car where the camera segmentation says so in
at least half of the frames; only areas that reach the image border and cover more than 0.05% of it count. NuRec's
estimate is added. Usage: ego_masks.py SEQ_DIR OUT_DIR CAMERA... Runs in the autolabeler's environment.
"""

import io
import sys

from pathlib import Path

import numpy as np

from PIL import Image
from scipy import ndimage

from ncore.impl.data.nodes import Group
from ncore.impl.data.stores import IndexedTarZarrStore


FRAMES = 30  # read per camera, evenly over the clip


def _read(node: Group, key: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(node[key].read_bytes())))


def _store(seq_dir: Path, kind: str) -> IndexedTarZarrStore:
    return IndexedTarZarrStore(str(next(seq_dir.glob(f"*.aux.{kind}.zarr.itar"))), mode="r")


def own_car(seq_dir: Path, camera: str) -> np.ndarray:
    with _store(seq_dir, "sseg") as store:
        node = store.open_root_group()["aux"]["semantic_segmentation"][camera]
        label, frames = node.attrs["stuff_classes"].index("egocar"), node.keys()
        picked = np.unique(np.linspace(0, len(frames) - 1, FRAMES).astype(int))
        often = np.mean([_read(node, frames[i]) == label for i in picked], axis=0) >= 0.5
    areas, _ = ndimage.label(ndimage.grey_closing(often.astype(np.uint8), size=(15, 15)))
    border = np.concatenate([areas[0], areas[-1], areas[:, 0], areas[:, -1]])
    large = np.flatnonzero(np.bincount(areas.ravel()) > 0.0005 * areas.size)
    mask = np.isin(areas, np.setdiff1d(np.intersect1d(border, large), [0]))
    with _store(seq_dir, "egomask") as store:
        estimate = _read(store.open_root_group()["aux"]["egomask"][camera], "0")  # "0": over all frames
    return mask | (estimate > 0)


def main(argv: list[str] | None = None) -> None:
    seq_dir, out_dir, *cameras = argv if argv is not None else sys.argv[1:]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for camera in cameras:
        mask = own_car(Path(seq_dir), camera)
        Image.fromarray(mask.astype(np.uint8) * 255).save(Path(out_dir) / f"{camera}.png")
        print(f"{camera}: {mask.mean():.2%} of the image is our own car")


if __name__ == "__main__":
    main()
