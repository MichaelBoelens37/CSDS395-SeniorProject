"""Composite each textile pattern onto the green shirt in every source photo."""

import argparse
from collections import deque
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageStat

SCRIPT_DIR = Path(__file__).resolve().parent
PHOTO_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
PATTERN_COUNT = 10
MASK_COMPONENT_SCALE = 8


def pattern_label(pattern_number: int) -> str:
    """Return the visible label for a numbered pattern."""
    _validate_pattern_number(pattern_number)
    return f"Pattern {pattern_number:02d}"


def output_filename(photo_path: Path, pattern_number: int) -> str:
    """Build an output filename that identifies its source photo and pattern."""
    _validate_pattern_number(pattern_number)
    return f"{photo_path.stem}_pattern_{pattern_number:02d}.png"


def _validate_pattern_number(pattern_number: int) -> None:
    if not 1 <= pattern_number <= PATTERN_COUNT:
        raise ValueError(f"Pattern number must be between 1 and {PATTERN_COUNT}.")


def _load_rgb(path: Path, description: str) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    try:
        with Image.open(path) as source:
            return source.convert("RGB")
    except OSError as error:
        raise OSError(f"Could not read {description} '{path}': {error}") from error


def _largest_component_mask(mask: Image.Image) -> Image.Image | None:
    width, height = mask.size
    small_width = max(1, width // MASK_COMPONENT_SCALE)
    small_height = max(1, height // MASK_COMPONENT_SCALE)
    small_mask = mask.resize(
        (small_width, small_height), Image.Resampling.NEAREST
    )
    pixels = small_mask.load()
    visited = bytearray(small_width * small_height)
    largest_count = 0
    largest_component: list[int] = []

    for y in range(small_height):
        for x in range(small_width):
            start = y * small_width + x
            if visited[start] or pixels[x, y] == 0:
                continue

            visited[start] = 1
            pending = deque([start])
            component = [start]
            count = 0
            while pending:
                current = pending.pop()
                current_x = current % small_width
                current_y = current // small_width
                count += 1

                for neighbor_y in range(
                    max(0, current_y - 1), min(small_height, current_y + 2)
                ):
                    for neighbor_x in range(
                        max(0, current_x - 1), min(small_width, current_x + 2)
                    ):
                        neighbor = neighbor_y * small_width + neighbor_x
                        if not visited[neighbor] and pixels[neighbor_x, neighbor_y]:
                            visited[neighbor] = 1
                            pending.append(neighbor)
                            component.append(neighbor)

            if count > largest_count:
                largest_count = count
                largest_component = component

    if largest_count < 4:
        return None
    component_pixels = bytearray(small_width * small_height)
    for index in largest_component:
        component_pixels[index] = 255
    connected = Image.frombytes(
        "L", (small_width, small_height), bytes(component_pixels)
    )
    return connected.resize(mask.size, Image.Resampling.NEAREST).filter(
        ImageFilter.MaxFilter(MASK_COMPONENT_SCALE * 2 + 1)
    )


def detect_green_shirt(
    image: Image.Image, source_path: Path | None = None
) -> Image.Image:
    """Return a binary mask for the largest bright-green region in a photo."""
    rgb_image = image.convert("RGB")
    hue, saturation, value = rgb_image.convert("HSV").split()
    hue_mask = hue.point(lambda channel: 255 if 30 <= channel <= 75 else 0)
    saturation_mask = saturation.point(lambda channel: 255 if channel >= 55 else 0)
    value_mask = value.point(lambda channel: 255 if channel >= 45 else 0)
    color_mask = ImageChops.multiply(
        ImageChops.multiply(hue_mask, saturation_mask), value_mask
    )

    connected_mask = _largest_component_mask(color_mask)
    if connected_mask is None:
        location = f" in '{source_path}'" if source_path is not None else ""
        raise ValueError(f"No green shirt mask found{location}.")

    shirt_mask = ImageChops.multiply(color_mask, connected_mask)
    if shirt_mask.getbbox() is None:
        location = f" in '{source_path}'" if source_path is not None else ""
        raise ValueError(f"No green shirt mask found{location}.")
    return shirt_mask


def _tile_pattern(pattern: Image.Image, size: tuple[int, int]) -> Image.Image:
    pattern = pattern.convert("RGB")
    tiled = Image.new("RGB", size)
    for y in range(0, size[1], pattern.height):
        for x in range(0, size[0], pattern.width):
            tiled.paste(pattern, (x, y))
    return tiled


def _label_geometry(
    image_size: tuple[int, int], pattern_number: int
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], int]:
    text = pattern_label(pattern_number)
    image_width, image_height = image_size
    font_size = max(14, min(48, image_width // 50))
    font = ImageFont.load_default(size=font_size)
    text_bounds = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox(
        (0, 0), text, font=font
    )
    padding = max(5, font_size // 3)
    margin_x = max(12, image_width // 100)
    margin_y = max(12, image_height // 100)
    label_width = text_bounds[2] - text_bounds[0] + padding * 2
    label_height = text_bounds[3] - text_bounds[1] + padding * 2
    return (
        (
            margin_x,
            margin_y,
            min(image_width, margin_x + label_width),
            min(image_height, margin_y + label_height),
        ),
        text_bounds,
        font_size,
    )


def _draw_pattern_label(
    image: Image.Image, pattern_number: int
) -> None:
    text = pattern_label(pattern_number)
    rectangle, text_bounds, font_size = _label_geometry(image.size, pattern_number)
    font = ImageFont.load_default(size=font_size)
    padding = max(5, font_size // 3)
    label_left, label_top = rectangle[:2]

    label = Image.new("RGB", image.size, (0, 0, 0))
    label_draw = ImageDraw.Draw(label)
    label_alpha = Image.new("L", image.size, 0)
    alpha_draw = ImageDraw.Draw(label_alpha)
    draw_rectangle = (
        rectangle[0],
        rectangle[1],
        rectangle[2] - 1,
        rectangle[3] - 1,
    )
    label_draw.rounded_rectangle(draw_rectangle, radius=padding, fill=(20, 20, 20))
    alpha_draw.rounded_rectangle(draw_rectangle, radius=padding, fill=255)
    label_draw.text(
        (
            label_left + padding - text_bounds[0],
            label_top + padding - text_bounds[1],
        ),
        text,
        font=font,
        fill=(255, 255, 255),
    )
    image.paste(label, (0, 0), label_alpha)


def composite_pattern(
    image: Image.Image,
    pattern: Image.Image,
    shirt_mask: Image.Image,
    pattern_number: int,
) -> Image.Image:
    """Apply a tiled, shade-modulated pattern and its label within the mask."""
    _validate_pattern_number(pattern_number)
    if shirt_mask.size != image.size:
        raise ValueError("Shirt mask dimensions must match the photo dimensions.")

    result = image.convert("RGB").copy()
    mask = shirt_mask.convert("L")
    if mask.getbbox() is None:
        raise ValueError("Cannot composite a pattern because the shirt mask is empty.")

    tiled_pattern = _tile_pattern(pattern, result.size)
    grayscale = result.convert("L")
    mean_shirt_brightness = ImageStat.Stat(grayscale, mask=mask).mean[0]
    if mean_shirt_brightness <= 0:
        raise ValueError("Cannot preserve shirt shading from a black shirt mask.")
    shading = grayscale.point(
        lambda channel: max(
            80, min(255, round(channel * 255 / mean_shirt_brightness))
        )
    )
    shaded_pattern = ImageChops.multiply(tiled_pattern, shading.convert("RGB"))
    result.paste(shaded_pattern, (0, 0), mask)
    _draw_pattern_label(result, pattern_number)
    return result


def _photo_paths(photo_directory: Path) -> list[Path]:
    if not photo_directory.is_dir():
        raise FileNotFoundError(f"Photo directory not found: {photo_directory}")
    photos = sorted(
        path
        for path in photo_directory.iterdir()
        if path.is_file() and path.suffix.lower() in PHOTO_EXTENSIONS
    )
    if not photos:
        raise FileNotFoundError(f"No photos found in: {photo_directory}")
    return photos


def _pattern_paths(pattern_directory: Path) -> dict[int, Path]:
    if not pattern_directory.is_dir():
        raise FileNotFoundError(f"Pattern directory not found: {pattern_directory}")

    patterns: dict[int, Path] = {}
    for number in range(1, PATTERN_COUNT + 1):
        path = pattern_directory / f"random_pattern_{number:02d}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Pattern {number:02d} not found: {path}")
        patterns[number] = path
    return patterns


def run_batch(
    photo_directory: Path, pattern_directory: Path, output_directory: Path
) -> list[Path]:
    """Create one output for every photo and each of the ten numbered patterns."""
    photo_directory = photo_directory.resolve()
    pattern_directory = pattern_directory.resolve()
    output_directory = output_directory.resolve()
    try:
        output_directory.relative_to(photo_directory)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"Output directory must not be inside the photo directory: "
            f"{output_directory}"
        )
    if output_directory == pattern_directory:
        raise ValueError(
            f"Output directory must be separate from pattern assets: "
            f"{output_directory}"
        )

    photos = _photo_paths(photo_directory)
    patterns = _pattern_paths(pattern_directory)
    protected_paths = {path.resolve() for path in photos}
    protected_paths.update(path.resolve() for path in patterns.values())
    output_paths = [
        output_directory / output_filename(photo, number)
        for photo in photos
        for number in patterns
    ]
    for output_path in output_paths:
        if output_path.resolve() in protected_paths:
            raise ValueError(f"Output would overwrite an input asset: {output_path}")

    loaded_patterns = {
        number: _load_rgb(path, f"Pattern {number:02d}")
        for number, path in patterns.items()
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    for photo_path in photos:
        photo = _load_rgb(photo_path, "Photo")
        shirt_mask = detect_green_shirt(photo, photo_path)
        for number, pattern in loaded_patterns.items():
            result = composite_pattern(photo, pattern, shirt_mask, number)
            output_path = output_directory / output_filename(photo_path, number)
            result.save(output_path, format="PNG")
            written_paths.append(output_path)
            print(f"Saved pattern {number:02d}: {output_path}")
    return written_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--photos",
        type=Path,
        default=SCRIPT_DIR / "baseimages",
        help="Directory containing source photos (default: patterncreation/baseimages)",
    )
    parser.add_argument(
        "--patterns",
        type=Path,
        default=SCRIPT_DIR,
        help="Directory containing random_pattern_01.png through _10.png",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "outputs",
        help="Output directory (default: patterncreation/outputs)",
    )
    args = parser.parse_args()

    try:
        outputs = run_batch(args.photos, args.patterns, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Created {len(outputs)} pattern composites in {args.output.resolve()}")


if __name__ == "__main__":
    main()
