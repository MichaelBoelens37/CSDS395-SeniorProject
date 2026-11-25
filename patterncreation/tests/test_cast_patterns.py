from pathlib import Path

import pytest
from PIL import Image

from patterncreation.castPatterns import (
    _label_geometry,
    composite_pattern,
    detect_green_shirt,
    output_filename,
    pattern_label,
    run_batch,
)


def test_composite_preserves_pixels_outside_shirt_mask() -> None:
    photo = Image.new("RGB", (200, 200), (120, 130, 140))
    mask = Image.new("L", photo.size, 0)
    mask.paste(255, (120, 120, 180, 180))
    pattern = Image.new("RGB", (12, 12), (200, 80, 40))

    result = composite_pattern(photo, pattern, mask, 3)
    label_bounds, _, _ = _label_geometry(photo.size, 3)

    for y in range(photo.height):
        for x in range(photo.width):
            in_label = (
                label_bounds[0] <= x < label_bounds[2]
                and label_bounds[1] <= y < label_bounds[3]
            )
            if mask.getpixel((x, y)) == 0 and not in_label:
                assert result.getpixel((x, y)) == photo.getpixel((x, y))


def test_shirt_mask_finds_green_region_and_rejects_gray_photo() -> None:
    photo = Image.new("RGB", (120, 100), (130, 130, 130))
    for y in range(20, 80):
        for x in range(20, 100):
            photo.putpixel((x, y), (190, 245, 20))
    for y in range(35, 65):
        for x in range(40, 65):
            photo.putpixel((x, y), (130, 130, 130))
    for y in range(45, 55):
        for x in range(47, 57):
            photo.putpixel((x, y), (190, 245, 20))

    mask = detect_green_shirt(photo)

    assert mask.getbbox() is not None
    assert mask.getpixel((30, 50)) == 255
    assert mask.getpixel((50, 50)) == 0
    assert mask.getpixel((10, 10)) == 0
    assert mask.getpixel((50, 40)) == 0
    with pytest.raises(ValueError, match="No green shirt mask found"):
        detect_green_shirt(Image.new("RGB", photo.size, (130, 130, 130)))


def test_pattern_label_and_output_filename_use_the_same_number() -> None:
    photo_path = Path("portrait.jpg")

    assert pattern_label(3) == "Pattern 03"
    assert output_filename(photo_path, 3) == "portrait_pattern_03.png"


def test_label_is_drawn_in_the_upper_left_corner() -> None:
    photo = Image.new("RGB", (200, 200), (120, 130, 140))
    mask = Image.new("L", photo.size, 0)
    mask.paste(255, (120, 120, 180, 180))
    pattern = Image.new("RGB", (12, 12), (200, 80, 40))

    result = composite_pattern(photo, pattern, mask, 3)
    label_bounds, _, _ = _label_geometry(photo.size, 3)
    label_center = (
        (label_bounds[0] + label_bounds[2]) // 2,
        (label_bounds[1] + label_bounds[3]) // 2,
    )

    assert label_bounds[0] < photo.width // 4
    assert label_bounds[1] < photo.height // 4
    assert result.getpixel(label_center) != photo.getpixel(label_center)


def test_batch_maps_each_pattern_to_its_labeled_output(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    patterns = tmp_path / "patterns"
    outputs = tmp_path / "outputs"
    photos.mkdir()
    patterns.mkdir()
    photo_path = photos / "portrait.png"
    photo = Image.new("RGB", (300, 240), (130, 130, 130))
    for y in range(30, 220):
        for x in range(60, 240):
            photo.putpixel((x, y), (190, 245, 20))
    photo.save(photo_path)
    colors = {}
    for number in range(1, 11):
        color = (number * 20, number * 15, number * 10)
        colors[number] = color
        Image.new("RGB", (16, 16), color).save(
            patterns / f"random_pattern_{number:02d}.png"
        )

    written = run_batch(photos, patterns, outputs)

    assert len(written) == 10
    for number, output_path in enumerate(written, start=1):
        assert output_path.name == output_filename(photo_path, number)
        assert pattern_label(number) == f"Pattern {number:02d}"
        with Image.open(output_path) as result:
            assert result.getpixel((150, 160)) == colors[number]


def test_batch_requires_all_ten_pattern_assets(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    patterns = tmp_path / "patterns"
    photos.mkdir()
    patterns.mkdir()
    Image.new("RGB", (20, 20), (100, 100, 100)).save(photos / "portrait.jpg")
    for number in range(1, 10):
        Image.new("RGB", (4, 4), (number, 0, 0)).save(
            patterns / f"random_pattern_{number:02d}.png"
        )

    with pytest.raises(FileNotFoundError, match="Pattern 10 not found"):
        run_batch(photos, patterns, tmp_path / "outputs")
