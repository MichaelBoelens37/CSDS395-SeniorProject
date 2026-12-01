"""Run YOLO person detection across every generated pattern image."""

import argparse
import csv
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError as error:
    raise SystemExit(
        "Ultralytics is not installed for this Python interpreter.\n"
        "From the repository root, run:\n"
        "  .\\.venv\\Scripts\\Activate.ps1\n"
        "  python -m pip install -r patterncreation\\requirements.txt\n"
        "  python patterncreation\\tests\\patternPerformance.py"
    ) from error


SCRIPT_DIR = Path(__file__).resolve().parent
PATTERN_DIR = SCRIPT_DIR.parent
REPOSITORY_DIR = PATTERN_DIR.parent
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def analyze_image(model: YOLO, image_path: Path, confidence_threshold: float) -> list[float]:
    """Return YOLO confidence scores for all person detections in one image."""
    results = model(
        str(image_path),
        conf=confidence_threshold,
        classes=[0],
        verbose=False,
    )

    scores: list[float] = []
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        if class_id == 0:
            scores.append(float(box.conf[0]))
    return scores


def run_batch(
    image_directory: Path,
    model_path: Path,
    output_csv: Path,
    confidence_threshold: float = 0.25,
) -> dict[str, list[float]]:
    """Analyze each image in a directory and return scores keyed by filename."""
    image_directory = image_directory.resolve()
    model_path = model_path.resolve()
    output_csv = output_csv.resolve()

    if not image_directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_directory}")
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")

    image_paths = sorted(
        path
        for path in image_directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in: {image_directory}")

    model = YOLO(str(model_path))
    confidence_by_image: dict[str, list[float]] = {}

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image_name", "person_count", "confidence_scores"])

        for image_path in image_paths:
            scores = analyze_image(model, image_path, confidence_threshold)
            confidence_by_image[image_path.name] = scores
            writer.writerow(
                [
                    image_path.name,
                    len(scores),
                    ";".join(f"{score:.6f}" for score in scores),
                ]
            )
            print(
                f"{image_path.name}: "
                f"{len(scores)} person(s), "
                f"scores={[round(score, 6) for score in scores]}"
            )

    return confidence_by_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images",
        type=Path,
        default=PATTERN_DIR / "outputs",
        help="Directory containing generated pattern images",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=REPOSITORY_DIR / "backend" / "models" / "yolo11n.pt",
        help="Path to the YOLO model",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "pattern_confidence_results.csv",
        help="CSV file for confidence results",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum person-detection confidence (default: 0.25)",
    )
    args = parser.parse_args()

    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")

    try:
        results = run_batch(
            args.images,
            args.model,
            args.output,
            args.confidence,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(
        f"Analyzed {len(results)} images; "
        f"results saved to {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()