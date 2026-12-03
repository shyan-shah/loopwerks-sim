"""Drawing and video helpers for scripts/render_rack_video.py. Copied unchanged from the cell video renderer
(render_sim_video.py in the earlier end of line cell demo), which is not part of this repository."""
from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import ImageFont

CYAN, WHITE, STEEL, VOID, GRAPHITE, LINE = (77, 225, 255), (244, 246, 248), (138, 147, 163), (5, 6, 8), (21, 23, 28), (38, 42, 50)


def font(size: int, bold: bool = False):
    for name in (("consolab.ttf", "DejaVuSansMono-Bold.ttf") if bold else ("consola.ttf", "DejaVuSansMono.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def wrap(text: str, width: int) -> list[str]:
    out, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return out + [line] if line else out


def make_gif(mp4: Path, gif: Path, start_s: float, seconds: float = 10.0, width: int = 640, fps: int = 10) -> None:
    """Cut a short GIF from the finished video with ffmpeg. One palette pass, so the file stays small."""
    vf = (f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];"
          "[b][p]paletteuse=dither=bayer:bayer_scale=4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start_s:.2f}", "-t", f"{seconds:g}", "-i", str(mp4),
                    "-vf", vf, str(gif)], check=True)
