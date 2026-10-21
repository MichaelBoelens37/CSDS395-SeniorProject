"""Send a photo to a running backend's POST /api/detect and print the result.

Lets you test the detector without the phone app. From backend/, with the
server running:

    python scripts/detect_image.py path/to/photo.jpg --condition "black hoodie"

Uses only the standard library, so it runs in any Python 3.10+.
"""

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run person detection on one photo.")
    parser.add_argument("image", type=Path, help="JPEG or PNG file")
    parser.add_argument("--url", default="http://localhost:8000", help="Backend address")
    parser.add_argument("--condition", help="Test condition to record in the CSV")
    parser.add_argument("--session", default="manual", help="Session id to record in the CSV")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"{args.image} is not a file")

    payload = {
        "image_base64": base64.b64encode(args.image.read_bytes()).decode("ascii"),
        "session_id": args.session,
    }
    if args.condition:
        payload["condition"] = args.condition

    request = urllib.request.Request(
        f"{args.url.rstrip('/')}/api/detect",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        print(f"Server returned {error.code}: {error.read().decode('utf-8', 'replace')}")
        return 1
    except urllib.error.URLError as error:
        print(f"Could not reach {args.url}: {error.reason}. Is uvicorn running?")
        return 1

    print(
        f"{result['person_count']} person(s), {result['inference_ms']} ms, "
        f"image {result['image_width']}x{result['image_height']}, frame {result['frame_id']}"
    )
    for box in result["detections"]:
        print(f"  {box['confidence']:.2f}  ({box['x1']}, {box['y1']}) - ({box['x2']}, {box['y2']})")
    if not result["logged"]:
        print("Warning: the server could not write this result to its CSV.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
