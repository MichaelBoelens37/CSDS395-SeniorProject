"""Generate a seamless, noisy abstract textile pattern as a PNG image."""

import argparse
import math
import random
import struct
import zlib
from pathlib import Path

Color = tuple[int, int, int]
NoiseMode = tuple[int, int, float, float]


def positive_int(value: str) -> int:
    """Parse a positive integer for an image dimension or repeat count."""
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def make_modes(rng: random.Random, count: int, max_frequency: int) -> list[NoiseMode]:
    """Create deterministic periodic noise components."""
    modes: list[NoiseMode] = []
    for _ in range(count):
        kx = rng.randint(1, max_frequency)
        ky = rng.randint(1, max_frequency)
        amplitude = rng.uniform(0.2, 1.0)
        phase = rng.uniform(0, math.tau)
        modes.append((kx, ky, amplitude, phase))
    scale = sum(mode[2] for mode in modes)
    return [(kx, ky, amplitude / scale, phase) for kx, ky, amplitude, phase in modes]


def noise(u: float, v: float, modes: list[NoiseMode]) -> float:
    """Sample smooth, tileable noise at normalized repeat-cell coordinates."""
    return sum(
        amplitude * math.sin(math.tau * (kx * u + ky * v) + phase)
        for kx, ky, amplitude, phase in modes
    )


def png_chunk(kind: bytes, data: bytes) -> bytes:
    payload = kind + data
    return (
        struct.pack(">I", len(data))
        + payload
        + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)
    )


def save_png(path: Path, width: int, height: int, pixels: bytearray) -> None:
    scanlines = b"".join(
        b"\x00" + pixels[y * width * 3 : (y + 1) * width * 3]
        for y in range(height)
    )
    image = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(scanlines))
        + png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(image)


def create_pattern(
    width: int, height: int, seed: int | None = None, repeats: int = 6
) -> bytearray:
    """Create a seamless repeating print with warped waves and fine noise."""
    rng = random.Random(seed)
    warp_x_modes = make_modes(rng, 8, 4)
    warp_y_modes = make_modes(rng, 8, 4)
    texture_modes = make_modes(rng, 12, 12)

    palettes: list[tuple[Color, Color, Color, Color]] = [
        ((20, 39, 54), (45, 91, 101), (207, 166, 111), (238, 218, 176)),
        ((47, 38, 66), (105, 73, 118), (208, 128, 99), (238, 202, 157)),
        ((31, 69, 53), (81, 126, 89), (196, 171, 104), (231, 216, 166)),
        ((40, 50, 71), (84, 117, 153), (190, 113, 96), (233, 207, 181)),
    ]
    dark, mid, light, accent = rng.choice(palettes)
    palette = (dark, mid, light, accent)
    pixels = bytearray(width * height * 3)
    warp_strength = rng.uniform(0.08, 0.17)
    wave_count = rng.randint(3, 6)
    cross_count = rng.randint(1, 3)

    for y in range(height):
        for x in range(width):
            cell_u = (x * repeats / width) % 1.0
            cell_v = (y * repeats / height) % 1.0

            warp_x = noise(cell_u, cell_v, warp_x_modes) * warp_strength
            warp_y = noise(cell_u, cell_v, warp_y_modes) * warp_strength
            u = (cell_u + warp_x) % 1.0
            v = (cell_v + warp_y) % 1.0

            wave = math.sin(math.tau * (wave_count * u + 0.7 * v))
            cross_wave = math.sin(math.tau * (cross_count * v - 1.4 * u) + 1.2)
            grain = noise(cell_u, cell_v, texture_modes)
            field = wave + 0.32 * cross_wave + 0.2 * grain

            if field < -0.45:
                color = palette[0]
            elif field < 0.35:
                color = palette[1]
            elif field < 0.95:
                color = palette[2]
            else:
                color = palette[3]

            texture = int(grain * 10)
            index = (y * width + x) * 3
            pixels[index] = max(0, min(255, color[0] + texture))
            pixels[index + 1] = max(0, min(255, color[1] + texture))
            pixels[index + 2] = max(0, min(255, color[2] + texture))

    return pixels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "random_pattern.png",
        help="Output filename prefix (default: next to this script)",
    )
    parser.add_argument(
        "--count",
        type=positive_int,
        default=10,
        help="Number of different images to generate (default: 10)",
    )
    parser.add_argument("--width", type=positive_int, default=1024)
    parser.add_argument("--height", type=positive_int, default=1024)
    parser.add_argument(
        "--repeats",
        type=positive_int,
        default=6,
        help="Number of motif repeats across both image dimensions",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed the batch for reproducible images; omit for random seeds",
    )
    args = parser.parse_args()

    seed_source = random.Random(args.seed) if args.seed is not None else random.SystemRandom()
    seeds: list[int] = []
    seen_seeds: set[int] = set()
    while len(seeds) < args.count:
        seed = seed_source.randrange(0, 2**32)
        if seed not in seen_seeds:
            seeds.append(seed)
            seen_seeds.add(seed)

    suffix = args.output.suffix or ".png"
    for index, seed in enumerate(seeds, start=1):
        output = (
            args.output
            if args.count == 1
            else args.output.with_name(f"{args.output.stem}_{index:02d}{suffix}")
        )
        pixels = create_pattern(args.width, args.height, seed, args.repeats)
        save_png(output, args.width, args.height, pixels)
        print(f"Saved {index}/{args.count}: {output} (seed {seed})")


if __name__ == "__main__":
    main()
