"""Split side-by-side corn seed images into separate front and back images."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, UnidentifiedImageError


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "dataset joined"
DEFAULT_OUTPUT = PROJECT_DIR / "dataset"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def split_image(source: Path, front_path: Path, back_path: Path) -> None:
    """Split one image vertically at its center and save both halves."""
    with Image.open(source) as image:
        width, height = image.size
        if width < 2:
            raise ValueError(f"Image is too narrow to split: {width} pixel(s)")

        split_x = width // 2
        front = image.crop((0, 0, split_x, height))
        back = image.crop((split_x, 0, width, height))

        front_path.parent.mkdir(parents=True, exist_ok=True)
        back_path.parent.mkdir(parents=True, exist_ok=True)
        front.save(front_path)
        back.save(back_path)


def process_folder(input_dir: Path, output_dir: Path, overwrite: bool) -> tuple[int, int, int]:
    """Process supported images and return counts for split, skipped, and failed."""
    images = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    split_count = 0
    skipped_count = 0
    failed_count = 0

    for source in images:
        relative = source.relative_to(input_dir)
        destination = output_dir / relative.parent
        front_path = destination / f"{relative.stem}_front{relative.suffix}"
        back_path = destination / f"{relative.stem}_back{relative.suffix}"

        if not overwrite and (front_path.exists() or back_path.exists()):
            print(f"SKIP  {relative} (output already exists)")
            skipped_count += 1
            continue

        try:
            split_image(source, front_path, back_path)
            print(f"OK    {relative}")
            split_count += 1
        except (OSError, ValueError, UnidentifiedImageError) as error:
            print(f"ERROR {relative}: {error}")
            failed_count += 1

    return split_count, skipped_count, failed_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split each side-by-side corn seed image into front and back halves."
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Folder containing source images (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output folder (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace front/back files that already exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.is_dir():
        print(f"Input folder does not exist: {input_dir}")
        return 1

    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    split_count, skipped_count, failed_count = process_folder(
        input_dir, output_dir, args.overwrite
    )
    print(
        f"\nFinished: {split_count} split, "
        f"{skipped_count} skipped, {failed_count} failed."
    )
    return 1 if failed_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
