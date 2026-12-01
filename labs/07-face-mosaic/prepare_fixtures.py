#!/usr/bin/env python3
"""Make a small controlled clip with two appearances of a public-domain face."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png"
SHA256 = "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"
ROOT = Path(__file__).resolve().parents[2]


def prepare(output, original):
    source = original.read_bytes() if original else subprocess.check_output(
        ["curl", "-fLsS", "--retry", "2", URL]
    )
    if sha256(source).hexdigest() != SHA256:
        raise ValueError("Unexpected source image checksum.")
    with Image.open(BytesIO(source)) as photo:
        tile = photo.convert("RGB").crop((90, 26, 370, 306)).resize((360, 360), Image.Resampling.BILINEAR)

    def frame(location):
        canvas = Image.new("RGB", (640, 480), (31, 58, 81))
        if location is not None:
            canvas.paste(tile, location)
        return canvas

    output.mkdir(parents=True, exist_ok=True)
    frame((35, 60)).save(output / "face-demo.png")
    with TemporaryDirectory() as temp:
        temp = Path(temp)
        for index in range(16):
            location = (35, 60) if index in (0, 1) else (245, 60) if index in (6, 7) else None
            frame(location).save(temp / f"frame-{index:02d}.png")
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", "8",
             "-i", str(temp / "frame-%02d.png"), "-c:v", "libx264", "-g", "1",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / "face-demo.mp4")],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "app/lab-assets")
    parser.add_argument("--original", type=Path, help="Use a local copy of the pinned astronaut PNG")
    args = parser.parse_args()
    prepare(args.output, args.original)
