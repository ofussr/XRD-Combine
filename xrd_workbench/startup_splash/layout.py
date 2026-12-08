"""Draw the version and signature over the startup artwork."""
from pathlib import Path
from collections.abc import Callable
from dataclasses import dataclass
from math import floor

from PIL import Image, ImageDraw, ImageFont
from ..version import APP_VERSION


TITLE = "XRD Combine"
SIGNATURE = "Mi Mirushchenko"
ART_SIZE = (1536, 1024)
SPLASH_SIZE = (650, 433)


@dataclass(frozen=True)
class WindowArt:
    """Logical window size and a way to draw it at the display's pixel size."""

    size: tuple[int, int]
    draw: Callable[[tuple[int, int]], Image.Image]

    def render(self, scale: float = 1.0) -> Image.Image:
        w, h = self.size
        return self.draw((max(1, floor(w * scale + 0.5)), max(1, floor(h * scale + 0.5))))


def splash_image(asset: Path, *, version: str = APP_VERSION,
                 size: tuple[int, int] = SPLASH_SIZE) -> Image.Image:
    with Image.open(asset) as image:
        canvas = image.convert("RGB")
    if canvas.size != size:
        canvas = canvas.resize(size, Image.Resampling.LANCZOS)
    sx, sy = size[0] / ART_SIZE[0], size[1] / ART_SIZE[1]
    draw = ImageDraw.Draw(canvas)
    # Keep the version in the original position and draw at the final DPI.
    draw.text((round(66 * sx), round(755 * sy)), f"Version {version}", anchor="lt",
              fill="#101722", font=ImageFont.load_default(size=40 * sy))
    draw.text((size[0] - round(14 * sx), size[1] - round(14 * sy)), SIGNATURE, anchor="rb",
              fill="#646874", font=ImageFont.load_default(size=21 * sy))
    return canvas


def splash_art(asset: Path) -> WindowArt:
    return WindowArt(SPLASH_SIZE, lambda size: splash_image(asset, size=size))
