# SPDX-License-Identifier: Apache-2.0
"""PSNR of two render folders (``compare_renders.py``): the compact scene's frames against the full scene's."""

import json

from pathlib import Path

import numpy as np
import pytest

from compare_renders import main
from PIL import Image


def _frames(root: Path, value: int, names: list[str]) -> None:
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((4, 6, 3), value, dtype=np.uint8)).save(root / name)


def test_psnr_over_all_frames_of_both_folders(tmp_path: Path) -> None:
    names = ["ftcam_f0/color/000.png", "ftcam_f0/color/010.png"]
    _frames(tmp_path / "compact", 110, names)
    _frames(tmp_path / "full", 100, names)

    main([str(tmp_path / "compact"), str(tmp_path / "full"), str(tmp_path / "check.json")])

    result = json.loads((tmp_path / "check.json").read_text())
    assert result["frames"] == 2
    assert result["psnr_db"] == pytest.approx(10 * np.log10(255**2 / 100))


def test_a_folder_without_frames_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "compact").mkdir()
    _frames(tmp_path / "full", 100, ["a.png"])
    with pytest.raises(FileNotFoundError, match="no PNG frames"):
        main([str(tmp_path / "compact"), str(tmp_path / "full"), str(tmp_path / "check.json")])
