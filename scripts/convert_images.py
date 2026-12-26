#!/usr/bin/env python3
"""Convert lab photos under images/ from HEIC to JPEG or PNG, one file at a time."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HEIC_SUFFIXES = {".heic", ".heif"}
VIEWABLE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SKIP_NAMES = {"readme.md", ".ds_store"}


def find_heic(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in HEIC_SUFFIXES
    )


def destination_for(src: Path, fmt: str) -> Path:
    return src.with_suffix(".jpg" if fmt == "jpeg" else ".png")


def convert_with_pillow(src: Path, dst: Path, fmt: str, quality: int) -> None:
    from PIL import Image, ImageOps
    from pillow_heif import register_heif_opener

    register_heif_opener()
    with Image.open(src) as image:
        image = ImageOps.exif_transpose(image)
        if fmt == "jpeg":
            image.convert("RGB").save(
                dst, format="JPEG", quality=quality, optimize=True
            )
        else:
            image.save(dst, format="PNG", optimize=True)


def convert_with_sips(src: Path, dst: Path, fmt: str, quality: int) -> None:
    command = ["sips", "-s", "format", "jpeg" if fmt == "jpeg" else "png"]
    if fmt == "jpeg":
        command += ["-s", "formatOptions", str(quality)]
    command += [str(src), "--out", str(dst)]
    subprocess.run(command, check=True, capture_output=True, text=True)


def convert_one(src: Path, dst: Path, fmt: str, quality: int) -> str:
    try:
        convert_with_pillow(src, dst, fmt, quality)
        return "pillow-heif"
    except Exception as pillow_error:
        if shutil.which("sips"):
            convert_with_sips(src, dst, fmt, quality)
            return "sips"
        raise RuntimeError(f"Could not convert {src}: {pillow_error}") from pillow_error


def check_viewable(root: Path) -> int:
    problems: list[str] = []
    for path in find_heic(root):
        problems.append(f"HEIC still present: {path}")

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.lower() in SKIP_NAMES:
            continue
        if path.suffix.lower() not in VIEWABLE_SUFFIXES:
            problems.append(f"Not JPEG/PNG: {path}")

    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1

    print(f"OK: all photos under {root} are JPEG or PNG")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert HEIC lab photos to JPEG or PNG, one file at a time."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("images"),
        help="Folder of lab photos (default: images)",
    )
    parser.add_argument(
        "--format",
        choices=("jpeg", "png"),
        default="jpeg",
        help="Output format (default: jpeg)",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=85,
        help="JPEG quality from 1 to 100 (default: 85)",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete each HEIC file after its JPEG/PNG is written",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing JPEG/PNG for the same photo",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit with an error if any HEIC or non JPEG/PNG photo remains",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root
    if not root.is_dir():
        print(f"Image folder not found: {root}", file=sys.stderr)
        return 1

    if args.check:
        return check_viewable(root)

    heic_files = find_heic(root)
    if not heic_files:
        print("No HEIC files to convert.")
        return 0

    total = len(heic_files)
    print(f"Converting {total} HEIC file(s) one by one to {args.format.upper()}...")
    for index, src in enumerate(heic_files, start=1):
        dst = destination_for(src, args.format)
        print(f"[{index}/{total}] {src} -> {dst}", flush=True)

        if dst.exists() and not args.force:
            print(f"  skip: {dst} already exists")
        else:
            backend = convert_one(src, dst, args.format, args.quality)
            if not dst.exists() or dst.stat().st_size == 0:
                print(f"Conversion produced no output: {dst}", file=sys.stderr)
                return 1
            print(f"  wrote {dst.name} via {backend} ({dst.stat().st_size} bytes)")

        if args.replace:
            src.unlink()
            print(f"  removed {src.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
