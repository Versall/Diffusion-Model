"""Assemble matched samples from three completed runs."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
METHODS = ("two", "one", "ddpm")
STEPS = (2, 3, 4, 5)


def compare(root, epoch, digit, seed):
    rows = []
    for n in STEPS:
        tiles = []
        for method in METHODS:
            name = f"epoch{epoch}_steps{n}_digit{digit}_seed{seed}.png"
            with Image.open(root / method / name) as im:
                tiles.append(im.convert("RGB"))
        rows.append(tiles)
    w, h = rows[0][0].size
    canvas = Image.new("RGB", (50+3*(w+12), 36+4*(h+12)), "#152032")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(("Two noise", "One noise", "DDPM")):
        left = 50+col*(w+12)
        draw.text((left, 10), label, fill="white")
        for row, n in enumerate(STEPS):
            top = 36+row*(h+12)
            draw.text((10, top+8), f"{n} NFE", fill="#86e4db")
            canvas.paste(rows[row][col], (left, top))
    dest = root / f"compare_epoch{epoch}_digit{digit}_seed{seed}.png"
    canvas.save(dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--digit", type=int, default=-1)
    args = parser.parse_args()
    compare(args.out, args.epoch, args.digit, args.seed)

