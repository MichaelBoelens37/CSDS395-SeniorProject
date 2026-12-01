"""Generate seamless, noisy abstract textile patterns as PNG images.

Each image picks a random motif family (or one you name with --style) and a random
palette, so a batch gives you varied prints rather than reseeds of one look.
Pure standard library: it writes the PNG by hand, no Pillow/numpy needed.
"""

import argparse
import math
import random
import struct
import zlib
from pathlib import Path

Color = tuple[int, int, int]
NoiseMode = tuple[int, int, float, float]

# Two families. ORGANIC = soft textile prints (muted palettes, 4 colour bands).
# SHARP = crisp, HIGH-CONTRAST black/white-style geometry, which disrupts YOLO far more.
ORGANIC_STYLES = ["waves", "blobs", "ikat", "lattice", "dots", "marble"]
SHARP_STYLES = ["vstripes", "hstripes", "diagstripes", "checker", "finecheck",
                "grid", "concentric", "zigzag", "hfnoise"]
STYLES = ORGANIC_STYLES + SHARP_STYLES

# Two-colour, maximum-contrast palettes used by the SHARP styles (RGB).
HC_PALETTES: list[tuple[Color, Color]] = [
    ((18, 18, 18), (242, 242, 242)),     # black / white
    ((242, 242, 242), (18, 18, 18)),     # white / black
    ((20, 20, 20), (230, 45, 45)),       # black / red
    ((245, 245, 245), (200, 25, 25)),    # white / red
    ((20, 22, 60), (240, 225, 40)),      # navy / yellow
    ((18, 18, 18), (40, 200, 110)),      # black / green
    ((25, 25, 25), (60, 150, 240)),      # black / blue
]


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


# More textile palettes (dark, mid, light, accent) for extra variety.
PALETTES: list[tuple[Color, Color, Color, Color]] = [
    ((20, 39, 54), (45, 91, 101), (207, 166, 111), (238, 218, 176)),
    ((47, 38, 66), (105, 73, 118), (208, 128, 99), (238, 202, 157)),
    ((31, 69, 53), (81, 126, 89), (196, 171, 104), (231, 216, 166)),
    ((40, 50, 71), (84, 117, 153), (190, 113, 96), (233, 207, 181)),
    ((26, 28, 34), (72, 78, 94), (150, 92, 86), (221, 199, 170)),   # charcoal / rust
    ((18, 52, 60), (38, 110, 110), (221, 143, 76), (245, 228, 190)),  # teal / amber
    ((54, 22, 34), (120, 52, 66), (196, 120, 110), (236, 205, 190)),  # wine / blush
    ((33, 45, 30), (92, 104, 60), (170, 158, 92), (226, 224, 180)),   # olive / moss
    ((28, 34, 58), (70, 80, 140), (150, 120, 196), (226, 214, 240)),  # indigo / violet
    ((60, 44, 20), (120, 92, 44), (196, 160, 96), (240, 224, 180)),   # sand / ochre
]


def _draw_style(rng: random.Random) -> dict:
    """Pre-draw per-image parameters for whichever motif we use (keeps the pixel loop fast)."""
    return {
        "wave_count": rng.randint(3, 6),
        "cross_count": rng.randint(1, 3),
        "stripes": rng.randint(2, 6),
        "stripe_axis": rng.random() < 0.5,
        "wobble": rng.uniform(1.0, 3.0),
        "lat_a": rng.randint(2, 5),
        "lat_b": rng.randint(2, 5),
        "dot_n": rng.randint(3, 6),
        "marble_freq": rng.randint(2, 5),
        "marble_turb": rng.uniform(3.5, 6.5),
        # SHARP params. Frequencies are kept EVEN so the crisp edges tile without a seam flip.
        "sfreq": 2 * rng.randint(2, 6),        # stripe frequency, 4..12
        "checker_n": 2 * rng.randint(2, 6),
        "fine_n": 2 * rng.randint(7, 13),      # fine checker, high frequency 14..26
        "grid_n": 2 * rng.randint(2, 5),
        "conc_n": rng.randint(5, 12),
        "zig_n": 2 * rng.randint(2, 5),
        "noise_n": 2 * rng.randint(10, 20),    # blocky high-frequency noise cell count
    }


def _field(style: str, u: float, v: float, grain: float, p: dict) -> float:
    """Return a scalar in roughly [-1.5, 1.5] that gets quantised into the 4 palette bands.
    Every motif is built from whole-number frequencies in u and v so the cell stays tileable."""
    if style == "waves":
        wave = math.sin(math.tau * (p["wave_count"] * u + v))
        cross = math.sin(math.tau * (p["cross_count"] * v - u) + 1.2)
        return wave + 0.32 * cross + 0.2 * grain
    if style == "blobs":
        # organic splotches (camouflage-like): mostly the smooth noise field
        return 1.5 * grain
    if style == "ikat":
        coord = u if p["stripe_axis"] else v
        return math.sin(math.tau * p["stripes"] * coord + p["wobble"] * grain) + 0.15 * grain
    if style == "lattice":
        diamond = abs(math.sin(math.tau * p["lat_a"] * u)) + abs(math.sin(math.tau * p["lat_b"] * v))
        return (diamond - 1.0) * 1.5 + 0.2 * grain
    if style == "dots":
        n = p["dot_n"]
        du = (u * n) % 1.0 - 0.5
        dv = (v * n) % 1.0 - 0.5
        dist = math.sqrt(du * du + dv * dv) * 2.0
        return (0.5 - dist) * 3.0 + 0.2 * grain
    if style == "marble":
        return math.sin(math.tau * p["marble_freq"] * u + p["marble_turb"] * grain) * 1.3
    raise ValueError(f"unknown style: {style}")


def _sharp_bit(style: str, u: float, v: float, p: dict) -> int:
    """Crisp high-contrast motifs. Returns 0 or 1 -> one of the two HC_PALETTES colours.
    Hard edges (no colour bands) make these far more disruptive to YOLO than the soft styles."""
    if style == "vstripes":
        return int(u * p["sfreq"]) % 2
    if style == "hstripes":
        return int(v * p["sfreq"]) % 2
    if style == "diagstripes":
        return int((u + v) * p["sfreq"]) % 2
    if style == "checker":
        n = p["checker_n"]
        return (int(u * n) + int(v * n)) % 2
    if style == "finecheck":
        n = p["fine_n"]
        return (int(u * n) + int(v * n)) % 2
    if style == "grid":
        n = p["grid_n"]
        return 0 if ((u * n) % 1.0 < 0.22 or (v * n) % 1.0 < 0.22) else 1
    if style == "concentric":
        d = math.hypot(u - 0.5, v - 0.5)
        return int(d * p["conc_n"] * 2) % 2
    if style == "zigzag":
        n = p["zig_n"]
        tri = abs(((u * n) % 1.0) - 0.5) * 2.0          # triangle wave -> chevrons
        return int(v * n + tri) % 2
    if style == "hfnoise":
        n = p["noise_n"]
        return (int(u * n) * 73856093 ^ int(v * n) * 19349663) & 1   # tileable per-cell hash
    raise ValueError(f"unknown sharp style: {style}")


def create_pattern(
    width: int,
    height: int,
    seed: int | None = None,
    repeats: int = 6,
    style: str = "random",
) -> tuple[bytearray, str]:
    """Create a seamless repeating print. Returns (pixels, style_used)."""
    rng = random.Random(seed)
    warp_x_modes = make_modes(rng, 8, 4)
    warp_y_modes = make_modes(rng, 8, 4)
    texture_modes = make_modes(rng, 12, 12)

    if style == "random":
        style = rng.choice(STYLES)
    params = _draw_style(rng)
    sharp = style in SHARP_STYLES

    palette = rng.choice(PALETTES)                 # soft styles: 4 muted bands
    ca, cb = rng.choice(HC_PALETTES)               # sharp styles: 2 high-contrast colours
    pixels = bytearray(width * height * 3)
    # sharp motifs stay crisper with a gentler warp; soft motifs can warp more
    warp_strength = rng.uniform(0.03, 0.08) if sharp else rng.uniform(0.08, 0.17)

    for y in range(height):
        for x in range(width):
            cell_u = (x * repeats / width) % 1.0
            cell_v = (y * repeats / height) % 1.0

            warp_x = noise(cell_u, cell_v, warp_x_modes) * warp_strength
            warp_y = noise(cell_u, cell_v, warp_y_modes) * warp_strength
            u = (cell_u + warp_x) % 1.0
            v = (cell_v + warp_y) % 1.0

            if sharp:
                color = ca if _sharp_bit(style, u, v, params) == 0 else cb
                r, g, b = color
            else:
                grain = noise(cell_u, cell_v, texture_modes)
                field = _field(style, u, v, grain, params)
                if field < -0.45:
                    color = palette[0]
                elif field < 0.35:
                    color = palette[1]
                elif field < 0.95:
                    color = palette[2]
                else:
                    color = palette[3]
                texture = int(grain * 10)
                r = max(0, min(255, color[0] + texture))
                g = max(0, min(255, color[1] + texture))
                b = max(0, min(255, color[2] + texture))

            index = (y * width + x) * 3
            pixels[index] = r
            pixels[index + 1] = g
            pixels[index + 2] = b

    return pixels, style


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
        "--style",
        choices=["random"] + STYLES,
        default="random",
        help="Motif family (default: random per image)",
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
        pixels, style = create_pattern(args.width, args.height, seed, args.repeats, args.style)
        save_png(output, args.width, args.height, pixels)
        print(f"Saved {index}/{args.count}: {output} (style {style}, seed {seed})")


if __name__ == "__main__":
    main()