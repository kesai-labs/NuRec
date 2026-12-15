# SPDX-License-Identifier: Apache-2.0
"""PSNR of the PNG frames of two render folders, matched by their path inside the folder (any depth): the compact
scene's renders against the full scene's, so the loss of the compression is known per clip. One PSNR over the pixels
of all frames. Usage: compare_renders.py PRED_DIR TARGET_DIR OUT.json. Runs in the autolabeler's environment.
"""

import json
import sys

from pathlib import Path

import numpy as np

from PIL import Image


def main(argv: list[str] | None = None) -> None:
    pred_dir, target_dir, out = (Path(a) for a in (argv if argv is not None else sys.argv[1:]))
    frames = sorted(p.relative_to(pred_dir) for p in pred_dir.rglob("*.png"))
    if not frames:
        raise FileNotFoundError(f"no PNG frames in {pred_dir}")
    mse = np.mean(
        [
            np.mean(
                (np.asarray(Image.open(pred_dir / f), np.float64) - np.asarray(Image.open(target_dir / f), np.float64))
                ** 2
            )
            for f in frames
        ]
    )
    result = {"frames": len(frames), "psnr_db": float(10 * np.log10(255.0**2 / max(mse, 1e-10)))}
    out.write_text(json.dumps(result, indent=2))
    print(f"{pred_dir} vs {target_dir}: {result['psnr_db']:.2f} dB over {len(frames)} frames")


if __name__ == "__main__":
    main()
