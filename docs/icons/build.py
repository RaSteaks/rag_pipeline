# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow"]
# ///
"""Render the page icons in Blender and pack them into static/.

    uv run docs/icons/build.py            all icons
    uv run docs/icons/build.py manager    only the ones named

An icon takes five renders. The big picture also supplies the 64, 128 and 256px frames. Smaller
frames have simpler models of their own, because a big picture shrunk that far turns to mush.
"""

import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
STATIC = HERE.parents[1] / "static"
BLENDER = (
    os.getenv("BLENDER")
    or shutil.which("blender")
    or "/Applications/Blender.app/Contents/MacOS/Blender"
)

# A page cut into slices. The first dict holds every setting; the others change some of them.
SLICES = {
    "shape": "slices",
    "size": 1024,
    "samples": 384,
    "view": 3,  # width of the picture in Blender units
    "center": [0, 0],
    "rotation": [22, 0, 24],
    "width": 1.6,
    "height": 2.2,
    "depth": 0.42,
    "fold": 0.46,
    "radius": 0.16,
    "cut_radius": 0.05,
    "bevel": 0.035,
    "heights": [0.36, 0.19, 0.25, 0.2],  # share of each slice, top to bottom
    "gap": 0.085,
    "slide": [0.42, -0.18, 0],  # how far the lit slice is pushed out
    "text": {"widths": [1, 0.6], "size": 0.07, "margin": 0.2, "bevel": 0.005},
    "roughness": 0.28,
    "transmission": 0.85,
    "subsurface": 0.35,
    "power": 26,  # light cast by the lit slice
    "ambient": 0.7,
    "lights": [620, 150, 420, 120],  # key, fill, back, front
    "back_size": 9,
}
SLICES_48 = SLICES | {
    "size": 768,
    "rotation": [20, 0, 20],
    "depth": 0.38,
    "fold": 0.52,
    "heights": [0.36, 0.2, 0.25, 0.19],
    "gap": 0.1,
    "text": None,
}
SLICES_32 = SLICES_48 | {
    "size": 640,
    "samples": 256,
    "depth": 0.34,
    "fold": 0.56,
    "heights": [0.4, 0.27, 0.33],
    "subsurface": 0.3,
    "power": 24,
    "lights": [600, 150, 400, 130],
}


def pixel_slices(size, width, slide, heights, gap, fold, radius, cut_radius, depth):
    """The page seen straight on and measured in icon pixels, so its edges land on the pixel grid."""
    unit = 3 / size
    height = (sum(heights) + gap * (len(heights) - 1)) * unit
    return SLICES_32 | {
        "size": 24 * size,
        "samples": 200,
        "center": [(size - width) / 2 * unit, height / 2 - (size / 2 - 1) * unit],
        "rotation": [0, 0, 0],
        "width": width * unit,
        "height": height,
        "depth": depth,
        "fold": fold * unit,
        "radius": radius * unit,
        "cut_radius": cut_radius * unit,
        "bevel": 0.04125,
        "heights": heights,
        "gap": gap * unit,
        "slide": [slide * unit, -0.225, 0],
        "subsurface": 0.28,
        "power": 17,
        "ambient": 0.66,
        "lights": [520, 150, 300, 170],
        "back_size": 8,
    }


SLICES_24 = pixel_slices(24, 18, 5, [8, 6, 6], 1, 6, 2, 0.6, 0.25)
SLICES_16 = pixel_slices(16, 12, 4, [5, 4, 4], 1, 4, 1.3, 0.35, 0.5625)


def stack(count, step, lift):
    """Positions of sheets standing behind one another, the second one drawn up."""
    return [[0, (i - (count - 1) / 2) * step, lift if i == 1 else 0] for i in range(count)]


# Whole pages in a row, one of them drawn up.
SHEETS = {
    "shape": "sheets",
    "size": 1024,
    "samples": 384,
    "view": 3.7,
    "center": [0, 0],
    "rotation": [18, 0, -40],
    "width": 1.5,
    "height": 1.8,
    "depth": 0.09,
    "fold": 0.42,
    "radius": 0.16,
    "bevel": 0.03,
    "positions": stack(4, 0.42, 0.62),
    "text": {
        "widths": [0.55, 1, 1, 0.7],
        "size": 0.075,
        "margin": 0.22,
        "top": 0.3,
        "step": 0.26,
        "bevel": 0.004,
    },
    "roughness": 0.3,
    "transmission": 0.75,
    "subsurface": 0.45,
    "power": 14,
    "ambient": 0.85,
    "lights": [520, 150, 300, 160],
    "back_size": 8,
}
SHEETS_48 = SHEETS | {
    "size": 768,
    "samples": 256,
    "rotation": [16, 0, -38],
    "depth": 0.11,
    "positions": stack(4, 0.44, 0.7),
    "text": SHEETS["text"] | {"widths": [0.55, 1, 1], "size": 0.1, "step": 0.28},
    "transmission": 0.74,
    "subsurface": 0.42,
    "power": 10,
    "ambient": 0.82,
}
SHEETS_32 = SHEETS_48 | {
    "size": 640,
    "rotation": [12, 0, -32],
    "depth": 0.14,
    "fold": 0.5,
    "positions": stack(3, 0.6, 0.8),
    "text": SHEETS["text"] | {"widths": [0.5, 1], "size": 0.13, "top": 0.34, "step": 0.34},
    "transmission": 0.72,
    "power": 8.5,
    "ambient": 0.8,
}


def pixel_sheets(size, side, corners, fold, radius, text):
    """Three square-on sheets given by their left and top pixel: front, lit, back."""
    unit = 3 / size
    return SHEETS_32 | {
        "size": 24 * size,
        "view": 3,
        "rotation": [0, 0, 0],
        "width": side * unit,
        "height": side * unit,
        "depth": 0.16,
        "fold": fold * unit,
        "radius": radius * unit,
        "bevel": 0.02,
        "positions": [
            [(left + side / 2 - size / 2) * unit, y, (size / 2 - top - side / 2) * unit]
            for (left, top), y in zip(corners, (-0.42, 0, 0.42))
        ],
        "text": {key: value if key == "widths" else value * unit for key, value in text.items()},
        "transmission": 0.74,
        "subsurface": 0.36,
        "power": 9,
        "ambient": 0.62,
        "lights": [520, 150, 300, 170],
    }


SHEETS_24 = pixel_sheets(
    24,
    15,
    [(0, 9), (4, 0), (9, 5)],
    4,
    1.8,
    {"widths": [0.56, 1], "size": 2, "margin": 3, "top": 3, "step": 3, "bevel": 0},
)
SHEETS_16 = pixel_sheets(
    16,
    10,
    [(0, 6), (3, 0), (6, 4)],
    3,
    1.2,
    {"widths": [0.5, 1], "size": 1, "margin": 2, "top": 2.5, "step": 2, "bevel": 0},
)

# "colors" run top to bottom or front to back, and None is the lit part. "lit" is its gradient from
# centre to edge, "spill" the light it casts, "flap" the folded corner and "world" the surroundings.
AMBER = ["#fff2b8", "#ffd04a", "#ffa726"]
ICONS = {
    "reader": {
        "file": "favicon.ico",
        "every": {"lit": AMBER, "spill": "#ffa03a", "flap": "#ffe3d8", "world": "#fff0ee"},
        1024: SLICES
        | {
            "colors": ["#ff7350", "#f2506a", None, "#8a4ae0"],
            "lit": ["#fff8d8", "#ffe07a", "#ffbd3a"],
            "ink": "#cf5a18",
        },
        48: SLICES_48 | {"colors": ["#ff6a48", "#ee4666", None, "#8444de"]},
        32: SLICES_32 | {"colors": ["#ff6040", None, "#7a3bdc"]},
        24: SLICES_24 | {"colors": ["#ff5a3a", None, "#7436dc"], "flap": "#ffc9b8"},
        16: SLICES_16 | {"colors": ["#ff5a3a", None, "#7436dc"], "flap": "#ffc9b8"},
    },
    "manager": {
        "file": "favicon-manager.ico",
        "every": {"lit": AMBER, "spill": "#ffa23a", "world": "#fff0ee", "ink": "#e2571c"},
        1024: SHEETS
        | {
            "colors": ["#ff6476", None, "#ee4a80", "#b8378f"],
            "lit": ["#fffbe0", "#ffe27a", "#ffbf36"],
        },
        48: SHEETS_48 | {"colors": ["#ff5562", None, "#e83c74", "#a02d88"]},
        32: SHEETS_32 | {"colors": ["#ff4f58", None, "#bb2a7c"]},
        24: SHEETS_24 | {"colors": ["#ff4148", None, "#b8246f"], "ink": "#d23c10"},
        16: SHEETS_16 | {"colors": ["#ff4148", None, "#b8246f"], "ink": "#d23c10"},
    },
    "login": {
        "file": "favicon-login.ico",
        "every": {
            "lit": ["#ffe9a6", "#ffc23c", "#ff9d2b"],
            "spill": "#ff7a2a",
            "flap": "#c9d2ff",
            "world": "#dfe4ff",
        },
        1024: SLICES | {"colors": ["#4a86ff", "#6670ff", None, "#6a52f0"], "ink": "#c4520f"},
        48: SLICES_48 | {"colors": ["#4a86ff", "#6670ff", None, "#6a52f0"]},
        32: SLICES_32 | {"colors": ["#3a76ff", None, "#6646f2"]},
        24: SLICES_24 | {"colors": ["#3570ff", None, "#5c3cf0"], "flap": "#a9bcff"},
        16: SLICES_16 | {"colors": ["#3570ff", None, "#5c3cf0"], "flap": "#a9bcff"},
    },
}


def render(settings, output, blend=None):
    settings = settings | {"output": str(output), "blend": blend and str(blend)}
    command = [BLENDER, "--factory-startup", "-b", "--python-exit-code", "1", "-P", HERE / "scene.py"]
    try:
        result = subprocess.run(
            [*command, "--", json.dumps(settings)],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError:
        sys.exit("找不到 Blender。请安装 3.6 版，或用环境变量 BLENDER 指定它的路径。")
    if result.returncode:
        sys.exit(f"Blender 渲染失败：\n{result.stdout[-2000:]}{result.stderr[-2000:]}")
    return Image.open(output).convert("RGBA")


def center(image, side=None, margin=0.0):
    """Cut out the subject and centre it on a square, by default as tight as the margin allows."""
    left, top, right, bottom = image.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
    width, height = right - left, bottom - top
    side = side or int(max(width, height) * (1 + margin))
    square = Image.new("RGBA", (side, side))
    square.paste(image.crop((left, top, right, bottom)), ((side - width) // 2, (side - height) // 2))
    return square


def shrink(image, size, method=Image.Resampling.LANCZOS, sharpen=0):
    # Premultiplied alpha keeps the invisible colour of empty pixels out of the edges.
    small = image.convert("RGBa").resize((size, size), method).convert("RGBA")
    if sharpen:
        alpha = small.getchannel("A")
        small = small.convert("RGB").filter(ImageFilter.UnsharpMask(0.6, sharpen, 0))
        small.putalpha(alpha)
    return small


def save_ico(frames, path):
    pictures = []
    for frame in frames:
        data = io.BytesIO()
        frame.save(data, "PNG", optimize=True)
        pictures.append(data.getvalue())
    offset = 6 + 16 * len(frames)
    header = struct.pack("<HHH", 0, 1, len(frames))
    for frame, data in zip(frames, pictures):
        side = frame.width % 256  # the format writes 256 as 0
        header += struct.pack("<BBBBHHII", side, side, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    path.write_bytes(header + b"".join(pictures))


def build(name):
    icon = ICONS[name]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        pictures = {}
        for size in (16, 24, 32, 48, 1024):
            print(f"{name}：渲染 {size}px", flush=True)
            blend = folder / f"{name}.blend" if size == 1024 else None
            pictures[size] = render(icon["every"] | icon[size], folder / f"{size}.png", blend)
        shutil.copyfile(folder / f"{name}.blend", HERE / f"{name}.blend")
    big = pictures[1024]
    center(big, big.width).save(HERE / f"{name}.png", optimize=True)
    frames = [
        shrink(pictures[16], 16, Image.Resampling.BOX),
        shrink(pictures[24], 24, Image.Resampling.BOX),
        shrink(center(pictures[32]), 32, sharpen=45),
        shrink(center(pictures[48]), 48, sharpen=30),
        shrink(center(big), 64, sharpen=30),
        shrink(center(big, margin=0.01), 128),
        shrink(center(big, margin=0.02), 256),
    ]
    save_ico(frames, STATIC / icon["file"])


if __name__ == "__main__":
    names = sys.argv[1:] or list(ICONS)
    unknown = [name for name in names if name not in ICONS]
    if unknown:
        sys.exit(f"没有这个图标：{'、'.join(unknown)}。可选：{'、'.join(ICONS)}。")
    for name in names:
        build(name)
