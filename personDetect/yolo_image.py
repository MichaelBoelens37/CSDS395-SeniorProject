import cv2
from ultralytics import YOLO

import csv
from datetime import datetime

# Load our YOLO model
model = YOLO("yolo11n.pt")

csv_file = open("image_detection_results.csv", "a", newline="")
writer = csv.writer(csv_file)


if csv_file.tell() == 0:
    writer.writerow([
        "timestamp",
        "image_name",
        "person_detected",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2"
    ])

# Ask the user which image to analyze
image_path = input("Enter the image path: ").strip()

# Read the image
image = cv2.imread(image_path)

if image is None:
    print("Could not open image. Check the file path.")
    exit()



# Run YOLO on the image
results = model(image, conf=0.25, verbose=False)

person_found = False

# Go through each detected object
for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    # Only look for people (COCO class 0)
    if class_id == 0:
        person_found = True
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Draw a green rectangle around the person
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Display detection confidence
        cv2.putText(
            image,
            f"Person: {confidence:.2f}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        writer.writerow([
            datetime.now().isoformat(),
            image_path,
            True,
            confidence,
            x1,
            y1,
            x2,
            y2
        ])

        print(f"Person detected with confidence: {confidence:.2f}")

if not person_found:
    writer.writerow([
        datetime.now().isoformat(),
        image_path,
        False,
        "",
        "",
        "",
        "",
        "",
    ])
cv2.imshow("YOLO Image Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
csv_file.close()