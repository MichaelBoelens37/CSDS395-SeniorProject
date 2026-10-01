"""Run a live webcam face-detection smoke test with facenet-pytorch."""

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect faces from a webcam using MTCNN.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0).")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.9,
        help="Minimum detection confidence from 0 to 1 (default: 0.9).",
    )
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    try:
        import cv2
        import torch
        from facenet_pytorch import MTCNN
    except ImportError as error:
        print(f"Missing dependency: {error.name}. Install requirements.txt and try again.")
        return 1

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    detector = MTCNN(keep_all=True, device=device)
    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        print(f"Could not open camera {args.camera}. Try another index with --camera.")
        return 1

    print("Camera is running. Press Q or Esc to quit.")
    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a frame from the camera.")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes, probabilities = detector.detect(rgb_frame)
            detected_count = 0

            if boxes is not None and probabilities is not None:
                for box, probability in zip(boxes, probabilities):
                    if probability is None or probability < args.threshold:
                        continue

                    detected_count += 1
                    left, top, right, bottom = (int(value) for value in box)
                    cv2.rectangle(frame, (left, top), (right, bottom), (40, 210, 80), 2)
                    cv2.putText(
                        frame,
                        f"Face {probability:.2f}",
                        (left, max(top - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (40, 210, 80),
                        2,
                    )

            status = f"Face detected: {detected_count}" if detected_count else "No face detected"
            color = (40, 210, 80) if detected_count else (40, 40, 230)
            cv2.putText(frame, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("FaceNet face detection test", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())